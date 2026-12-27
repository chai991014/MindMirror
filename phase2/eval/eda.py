from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("tkAgg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf

from utils import (
    DEFAULT_EVAL_OUTPUT_DIR,
    DEFAULT_USER_DB_DIR,
    OCEAN_COLS,
    REPO_ROOT,
    deduplicate_scores_by_turn,
    filter_user_keys,
    read_json,
    read_jsonl,
    resolve_repo_path,
    save_json,
    setup_logger,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "output_dir": os.path.join(DEFAULT_EVAL_OUTPUT_DIR, "eda"),
    # Whitelist / Blacklist filter (same convention as Phase 2 evaluation):
    #   filter_mode="include" -> keep only user_keys
    #   filter_mode="exclude" -> drop user_keys
    #   filter_mode="all"     -> keep all users
    "filter_mode": "include",
    "user_keys": ["abcde", "cjy", "jy", "stephanie", "test"],
    "require_completed_questionnaire": True,
    "valid_turn_min_sec": 2.0,
    "clip_abs_threshold": 0.99,
    "silence_rms_dbfs_threshold": -45.0,
    "frame_ms": 25.0,
    "hop_ms": 10.0,
}

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.autolayout"] = True


def _resolve_audio_path(user_dir: Path, raw_path: Any) -> Path | None:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    if p.is_absolute() and p.exists():
        return p
    cand_repo = resolve_repo_path(p)
    if cand_repo.exists():
        return cand_repo
    cand_user = user_dir / p
    if cand_user.exists():
        return cand_user
    cand_audio = user_dir / "audio" / p.name
    if cand_audio.exists():
        return cand_audio
    return None


def _analyze_wav_quality(
    wav_path: Path,
    clip_thresh: float,
    silence_dbfs: float,
    frame_ms: float,
    hop_ms: float,
) -> dict[str, Any]:
    data, sr = sf.read(str(wav_path), always_2d=False)
    x = np.asarray(data, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if x.size == 0 or sr <= 0:
        return {
            "wav_exists": True,
            "wav_readable": False,
            "sr": sr,
            "duration_sec": 0.0,
            "rms_dbfs": np.nan,
            "peak_abs": np.nan,
            "clip_ratio_pct": np.nan,
            "silence_ratio_pct": np.nan,
            "noise_floor_dbfs": np.nan,
            "est_snr_db": np.nan,
        }

    duration_sec = float(x.size / sr)
    peak_abs = float(np.max(np.abs(x)))
    clip_ratio_pct = float(np.mean(np.abs(x) >= clip_thresh) * 100.0)
    rms_global = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms_global + 1e-12))

    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if x.size >= frame_len:
        n_frames = 1 + (x.size - frame_len) // hop_len
        idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
        frames = x[idx]
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    else:
        frame_db = np.array([rms_dbfs], dtype=np.float64)

    silence_ratio_pct = float(np.mean(frame_db < silence_dbfs) * 100.0)
    noise_floor_dbfs = float(np.percentile(frame_db, 10))
    speech_proxy_dbfs = float(np.percentile(frame_db, 90))
    est_snr_db = float(speech_proxy_dbfs - noise_floor_dbfs)

    return {
        "wav_exists": True,
        "wav_readable": True,
        "sr": int(sr),
        "duration_sec": duration_sec,
        "rms_dbfs": rms_dbfs,
        "peak_abs": peak_abs,
        "clip_ratio_pct": clip_ratio_pct,
        "silence_ratio_pct": silence_ratio_pct,
        "noise_floor_dbfs": noise_floor_dbfs,
        "est_snr_db": est_snr_db,
    }


def _count_feature_npz(user_dir: Path) -> int:
    feat_dir = user_dir / "features"
    if not feat_dir.exists():
        return 0
    return len(list(feat_dir.glob("*.npz")))


def run() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    db_path = resolve_repo_path(CONFIG["user_db_dir"])
    out_dir = resolve_repo_path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(out_dir / "logs", "EDA_Phase2")

    if not db_path.exists():
        raise FileNotFoundError(f"User DB directory not found: {db_path}")

    all_keys = [p.name for p in db_path.iterdir() if p.is_dir()]
    selected_keys = filter_user_keys(
        all_keys,
        filter_mode=CONFIG["filter_mode"],
        user_keys=CONFIG["user_keys"],
    )

    print("=" * 72)
    print(
        f" PHASE 2 DATA QUALITY EDA | mode={CONFIG['filter_mode']} | "
        f"matched={len(selected_keys)}/{len(all_keys)} "
    )
    print("=" * 72)

    subject_rows: list[dict[str, Any]] = []
    turn_rows_out: list[dict[str, Any]] = []
    target_records: list[dict[str, Any]] = []

    for key in selected_keys:
        user_dir = db_path / key
        q_path = user_dir / "questionnaire.json"
        t_path = user_dir / "turns.jsonl"
        s_path = user_dir / "scores.jsonl"
        u_path = user_dir / "user.json"

        q_exists = q_path.exists()
        q_data = read_json(q_path) if q_exists else {}
        q_completed = bool(q_data.get("completed", False))
        if CONFIG["require_completed_questionnaire"] and not q_completed:
            continue

        norm_scores = q_data.get("scores", {}).get("norm_0_to_1", {})
        user_meta = read_json(u_path) if u_path.exists() else {}
        lang = str(q_data.get("language") or user_meta.get("consent", {}).get("language") or "unknown")

        target_rec = {"session_key": key, "language": lang}
        has_all_targets = True
        for trait in OCEAN_COLS:
            val = norm_scores.get(trait, np.nan)
            fval = float(val) if val is not None else np.nan
            target_rec[trait] = fval
            if not np.isfinite(fval):
                has_all_targets = False
        if has_all_targets:
            target_records.append(target_rec)

        turns = read_jsonl(t_path)
        user_turns = [r for r in turns if r.get("turn_type") == "user_turn"]
        scores = deduplicate_scores_by_turn(read_jsonl(s_path)) if s_path.exists() else []
        n_npz = _count_feature_npz(user_dir)

        wav_missing = 0
        snr_list: list[float] = []
        rms_list: list[float] = []
        clip_list: list[float] = []
        sil_list: list[float] = []
        dur_list: list[float] = []
        valid_turn_cnt = 0

        for tr in user_turns:
            tid = str(tr.get("turn_id", ""))
            stage = str(tr.get("stage", "unknown"))
            flag = str(tr.get("audio_quality_flag") or "unknown")
            dur = float(tr.get("audio_duration_sec") or 0.0)
            dur_list.append(dur)
            if dur >= CONFIG["valid_turn_min_sec"]:
                valid_turn_cnt += 1

            wav_path = _resolve_audio_path(
                user_dir,
                tr.get("audio_path") or tr.get("wav_path") or tid,
            )
            if wav_path is None:
                wav_missing += 1
                turn_rows_out.append(
                    {
                        "session_key": key,
                        "language": lang,
                        "turn_id": tid,
                        "stage": stage,
                        "audio_quality_flag": flag,
                        "duration_sec": dur,
                        "wav_exists": False,
                        "rms_dbfs": np.nan,
                        "peak_abs": np.nan,
                        "clip_ratio_pct": np.nan,
                        "silence_ratio_pct": np.nan,
                        "noise_floor_dbfs": np.nan,
                        "est_snr_db": np.nan,
                    }
                )
                continue

            q_wav = _analyze_wav_quality(
                wav_path,
                clip_thresh=CONFIG["clip_abs_threshold"],
                silence_dbfs=CONFIG["silence_rms_dbfs_threshold"],
                frame_ms=CONFIG["frame_ms"],
                hop_ms=CONFIG["hop_ms"],
            )
            snr_list.append(q_wav["est_snr_db"])
            rms_list.append(q_wav["rms_dbfs"])
            clip_list.append(q_wav["clip_ratio_pct"])
            sil_list.append(q_wav["silence_ratio_pct"])
            turn_rows_out.append(
                {
                    "session_key": key,
                    "language": lang,
                    "turn_id": tid,
                    "stage": stage,
                    "audio_quality_flag": flag,
                    **q_wav,
                }
            )

        subject_rows.append(
            {
                "session_key": key,
                "language": lang,
                "q_completed": q_completed,
                "n_user_turns": len(user_turns),
                "n_valid_turns_ge_2s": valid_turn_cnt,
                "n_scored_turns": len(scores),
                "wav_missing": wav_missing,
                "total_audio_sec": float(np.sum(dur_list)) if dur_list else 0.0,
                "mean_snr_db": float(np.nanmean(snr_list)) if snr_list else np.nan,
                "p10_snr_db": float(np.nanpercentile(snr_list, 10)) if snr_list else np.nan,
                "mean_rms_dbfs": float(np.nanmean(rms_list)) if rms_list else np.nan,
                "max_clip_ratio_pct": float(np.nanmax(clip_list)) if clip_list else np.nan,
                "mean_silence_ratio_pct": float(np.nanmean(sil_list)) if sil_list else np.nan,
                "n_npz": n_npz,
            }
        )

    subj_df = pd.DataFrame(subject_rows)
    turns_df = pd.DataFrame(turn_rows_out)
    tgt_df = pd.DataFrame(target_records)

    subj_df.to_csv(out_dir / "eda_phase2_subjects.csv", index=False)
    turns_df.to_csv(out_dir / "eda_phase2_turns_quality.csv", index=False)
    if not tgt_df.empty:
        tgt_df.to_csv(out_dir / "eda_phase2_targets.csv", index=False)

    print(f"\n[1] Subjects analyzed: {len(subj_df)} | User turns: {len(turns_df)}")
    if not subj_df.empty:
        print(subj_df[["session_key", "language", "n_user_turns", "n_scored_turns", "n_npz", "wav_missing", "mean_snr_db", "mean_silence_ratio_pct"]].to_string(index=False))
    flag_summary: dict[str, int] = {}
    if not turns_df.empty and "audio_quality_flag" in turns_df.columns:
        flag_counts = turns_df["audio_quality_flag"].value_counts(dropna=False)
        flag_summary = {str(k): int(v) for k, v in flag_counts.items()}
        print("\n[2] audio_quality_flag counts:", flag_summary)

    snr_vals = turns_df["est_snr_db"].dropna() if not turns_df.empty else pd.Series(dtype=float)
    sil_vals = turns_df["silence_ratio_pct"].dropna() if not turns_df.empty else pd.Series(dtype=float)
    clip_vals = turns_df["clip_ratio_pct"].dropna() if not turns_df.empty else pd.Series(dtype=float)

    print("\n[3] Acoustic quality summary (turn-level):")
    print(f"  WAV missing : {int((~turns_df['wav_exists']).sum()) if not turns_df.empty else 0} / {len(turns_df)}")
    print(f"  Est SNR (dB): median={snr_vals.median() if len(snr_vals) else np.nan:.2f}, p10={np.percentile(snr_vals, 10) if len(snr_vals) else np.nan:.2f}")
    print(f"  Silence (%) : median={sil_vals.median() if len(sil_vals) else np.nan:.2f}, p90={np.percentile(sil_vals, 90) if len(sil_vals) else np.nan:.2f}")
    print(f"  Clip (%)    : max={clip_vals.max() if len(clip_vals) else np.nan:.4f}")

    # Plots
    if not tgt_df.empty and len(tgt_df) >= 2:
        corr = tgt_df[OCEAN_COLS].corr(method="pearson")
        plt.figure(figsize=(7, 5))
        sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", square=True)
        plt.title("Phase 2 BFI-44 Target Correlation (norm_0_to_1)")
        plt.savefig(out_dir / "target_correlation_matrix_phase2.png", dpi=200)
        plt.close()

    if len(snr_vals) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sns.histplot(snr_vals, bins=20, kde=True, ax=axes[0])
        axes[0].set_title("Estimated SNR (dB)")
        sns.histplot(sil_vals, bins=20, kde=True, ax=axes[1])
        axes[1].set_title("Silence Frame Ratio (%)")
        plt.savefig(out_dir / "acoustic_quality_phase2.png", dpi=200)
        plt.close()

    # Heuristic recommendation for Phase 3 denoise decision
    low_snr_pct = float(np.mean(snr_vals < 15.0) * 100.0) if len(snr_vals) else np.nan
    high_sil_pct = float(np.mean(sil_vals > 50.0) * 100.0) if len(sil_vals) else np.nan
    max_clip = float(clip_vals.max()) if len(clip_vals) else np.nan

    summary_payload = {
        "filter_mode": CONFIG["filter_mode"],
        "user_keys": CONFIG["user_keys"],
        "n_subjects": int(len(subj_df)),
        "n_user_turns": int(len(turns_df)),
        "audio_quality_flag_counts": flag_summary,
        "snr_db": {
            "median": float(snr_vals.median()) if len(snr_vals) else None,
            "p10": float(np.percentile(snr_vals, 10)) if len(snr_vals) else None,
            "pct_below_15db": low_snr_pct if np.isfinite(low_snr_pct) else None,
        },
        "silence_ratio_pct": {
            "median": float(sil_vals.median()) if len(sil_vals) else None,
            "p90": float(np.percentile(sil_vals, 90)) if len(sil_vals) else None,
            "pct_above_50": high_sil_pct if np.isfinite(high_sil_pct) else None,
        },
        "max_clip_ratio_pct": max_clip if np.isfinite(max_clip) else None,
        "denoise_decision_hint": (
            "recommended_paired_pyrnnoise_check"
            if (np.isfinite(low_snr_pct) and low_snr_pct >= 25.0)
            else "keep_raw_primary_or_light_check_only"
        ),
    }
    save_json(out_dir / "eda_phase2_summary.json", summary_payload)
    print(f"\n[✓] Saved Phase 2 EDA reports to: {out_dir}")


if __name__ == "__main__":
    run()
