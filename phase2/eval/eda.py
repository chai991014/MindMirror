from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")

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
# HARDCODED CONFIGURATION (aligned with Phase 2 core/config.py & audio_utils)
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
    "min_audio_sec": 0.5,
    "max_audio_sec": 30.0,
    "speech_hold_sec": 2.5,
    "tail_trim_ratio": 0.8,
    "clip_abs_threshold": 0.99,
    "silence_rms_dbfs_threshold": -45.0,
    "frame_ms": 25.0,
    "hop_ms": 10.0,
    # Adaptive boundary & trailing-silence parameters
    "speech_margin_db": 8.0,
    "min_speech_run_frames": 5,
    "end_speech_run_frames": 3,
    "tail_gap_sec": 1.5,        # trailing silence gap that ignores isolated post-speech bursts
    "tail_guard_sec": 0.4,      # protective buffer kept after detected speech end
    "tail_alert_sec": 2.5,      # reference threshold aligned with DEFAULT_SPEECH_HOLD_SEC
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


def _window_silence_pct(frame_db: np.ndarray, hop_sec: float, win_sec: float, thresh_db: float) -> float:
    if frame_db.size == 0 or win_sec <= 0.0:
        return np.nan
    n_win = max(1, int(round(win_sec / hop_sec)))
    sub = frame_db[-n_win:] if frame_db.size >= n_win else frame_db
    return float(np.mean(sub < thresh_db) * 100.0)


def _analyze_silence_boundaries(
    frame_db: np.ndarray,
    hop_ms: float,
    duration_sec: float,
    silence_dbfs: float,
    margin_db: float,
    min_start_frames: int,
    min_end_frames: int,
    tail_gap_sec: float,
    tail_guard_sec: float,
    tail_alert_sec: float,
) -> dict[str, Any]:
    if frame_db.size == 0 or duration_sec <= 0.0:
        return {
            "lead_silence_sec": np.nan,
            "interior_silence_ratio": np.nan,
            "tail_silence_sec": np.nan,
            "trailing_silence_sec": np.nan,
            "last_3s_silence_pct": np.nan,
            "last_5s_silence_pct": np.nan,
            "speech_span_sec": np.nan,
            "speech_thresh_dbfs": np.nan,
            "tail_excess_vs_hold_sec": np.nan,
            "est_trim_candidate_sec": np.nan,
            "tail_alert_flag": False,
        }

    hop_sec = max(1e-3, float(hop_ms) / 1000.0)
    # Use 20th percentile as a slightly less floor-clamped noise reference
    noise_floor = float(np.percentile(frame_db, 20))
    speech_thresh = max(noise_floor + float(margin_db), float(silence_dbfs))
    is_speech = frame_db >= speech_thresh
    is_low = frame_db < speech_thresh

    # 1) Lead thinking silence: first sustained speech run
    start_idx = None
    run = 0
    for i, flag in enumerate(is_speech):
        if flag:
            run += 1
            if run >= min_start_frames:
                start_idx = i - min_start_frames + 1
                break
        else:
            run = 0

    # 2) Trailing continuous silence from the very end of the clip
    trailing_low_frames = 0
    for i in range(len(is_low) - 1, -1, -1):
        if is_low[i]:
            trailing_low_frames += 1
        else:
            break
    trailing_silence_sec = float(min(duration_sec, trailing_low_frames * hop_sec))

    # 3) Speech end index: ignore isolated bursts after a long trailing silence gap
    gap_frames = max(1, int(round(float(tail_gap_sec) / hop_sec)))
    search_end = len(is_speech)
    if trailing_low_frames >= gap_frames:
        search_end = max(0, len(is_speech) - trailing_low_frames)

    end_idx = None
    run = 0
    for i in range(search_end - 1, -1, -1):
        if is_speech[i]:
            run += 1
            if run >= min_end_frames:
                end_idx = i + min_end_frames - 1
                break
        else:
            run = 0

    # Fallback if no sustained run found before gap
    if end_idx is None:
        run = 0
        for i in range(len(is_speech) - 1, -1, -1):
            if is_speech[i]:
                run += 1
                if run >= min_end_frames:
                    end_idx = i + min_end_frames - 1
                    break
            else:
                run = 0

    last_3s_sil = _window_silence_pct(frame_db, hop_sec, 3.0, speech_thresh)
    last_5s_sil = _window_silence_pct(frame_db, hop_sec, 5.0, speech_thresh)

    if start_idx is None or end_idx is None or end_idx < start_idx:
        return {
            "lead_silence_sec": float(duration_sec),
            "interior_silence_ratio": np.nan,
            "tail_silence_sec": trailing_silence_sec,
            "trailing_silence_sec": trailing_silence_sec,
            "last_3s_silence_pct": last_3s_sil,
            "last_5s_silence_pct": last_5s_sil,
            "speech_span_sec": 0.0,
            "speech_thresh_dbfs": speech_thresh,
            "tail_excess_vs_hold_sec": float(trailing_silence_sec - float(tail_alert_sec)),
            "est_trim_candidate_sec": float(max(0.0, trailing_silence_sec - float(tail_guard_sec))),
            "tail_alert_flag": bool(trailing_silence_sec >= float(tail_alert_sec)),
        }

    lead_sec = float(min(duration_sec, start_idx * hop_sec))
    tail_sec = float(max(0.0, duration_sec - min(duration_sec, (end_idx + 1) * hop_sec)))
    interior_frames = is_speech[start_idx : end_idx + 1]
    interior_sil_ratio = float(np.mean(~interior_frames) * 100.0) if interior_frames.size else np.nan
    speech_span_sec = float(max(0.0, duration_sec - lead_sec - tail_sec))
    tail_excess = float(tail_sec - float(tail_alert_sec))
    trim_candidate = float(max(0.0, tail_sec - float(tail_guard_sec)))

    return {
        "lead_silence_sec": lead_sec,
        "interior_silence_ratio": interior_sil_ratio,
        "tail_silence_sec": tail_sec,
        "trailing_silence_sec": trailing_silence_sec,
        "last_3s_silence_pct": last_3s_sil,
        "last_5s_silence_pct": last_5s_sil,
        "speech_span_sec": speech_span_sec,
        "speech_thresh_dbfs": speech_thresh,
        "tail_excess_vs_hold_sec": tail_excess,
        "est_trim_candidate_sec": trim_candidate,
        "tail_alert_flag": bool(tail_sec >= float(tail_alert_sec)),
    }


def _analyze_wav_quality(
    wav_path: Path,
    clip_thresh: float,
    silence_dbfs: float,
    frame_ms: float,
    hop_ms: float,
    margin_db: float,
    min_start_frames: int,
    min_end_frames: int,
    tail_gap_sec: float,
    tail_guard_sec: float,
    tail_alert_sec: float,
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
            "lead_silence_sec": np.nan,
            "interior_silence_ratio": np.nan,
            "tail_silence_sec": np.nan,
            "trailing_silence_sec": np.nan,
            "last_3s_silence_pct": np.nan,
            "last_5s_silence_pct": np.nan,
            "speech_span_sec": np.nan,
            "speech_thresh_dbfs": np.nan,
            "tail_excess_vs_hold_sec": np.nan,
            "est_trim_candidate_sec": np.nan,
            "tail_alert_flag": False,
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

    boundary = _analyze_silence_boundaries(
        frame_db=frame_db,
        hop_ms=hop_ms,
        duration_sec=duration_sec,
        silence_dbfs=silence_dbfs,
        margin_db=margin_db,
        min_start_frames=min_start_frames,
        min_end_frames=min_end_frames,
        tail_gap_sec=tail_gap_sec,
        tail_guard_sec=tail_guard_sec,
        tail_alert_sec=tail_alert_sec,
    )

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
        **boundary,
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
        lead_list: list[float] = []
        lead_ratio_list: list[float] = []
        interior_list: list[float] = []
        tail_list: list[float] = []
        trailing_list: list[float] = []
        trim_cand_list: list[float] = []
        tail_alert_cnt = 0
        valid_turn_cnt = 0
        long_turn_cnt = 0

        for tr in user_turns:
            tid = str(tr.get("turn_id", ""))
            stage = str(tr.get("stage", "unknown"))
            flag = str(tr.get("audio_quality_flag") or "unknown")
            dur = float(tr.get("audio_duration_sec") or 0.0)
            dur_list.append(dur)
            if dur >= CONFIG["valid_turn_min_sec"]:
                valid_turn_cnt += 1
            if flag == "unusually_long" or dur > CONFIG["max_audio_sec"]:
                long_turn_cnt += 1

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
                        "lead_silence_sec": np.nan,
                        "lead_silence_ratio_pct": np.nan,
                        "interior_silence_ratio": np.nan,
                        "tail_silence_sec": np.nan,
                        "trailing_silence_sec": np.nan,
                        "last_3s_silence_pct": np.nan,
                        "last_5s_silence_pct": np.nan,
                        "speech_span_sec": np.nan,
                        "speech_thresh_dbfs": np.nan,
                        "tail_excess_vs_hold_sec": np.nan,
                        "est_trim_candidate_sec": np.nan,
                        "tail_alert_flag": False,
                    }
                )
                continue

            q_wav = _analyze_wav_quality(
                wav_path,
                clip_thresh=CONFIG["clip_abs_threshold"],
                silence_dbfs=CONFIG["silence_rms_dbfs_threshold"],
                frame_ms=CONFIG["frame_ms"],
                hop_ms=CONFIG["hop_ms"],
                margin_db=CONFIG["speech_margin_db"],
                min_start_frames=CONFIG["min_speech_run_frames"],
                min_end_frames=CONFIG["end_speech_run_frames"],
                tail_gap_sec=CONFIG["tail_gap_sec"],
                tail_guard_sec=CONFIG["tail_guard_sec"],
                tail_alert_sec=CONFIG["tail_alert_sec"],
            )
            wav_dur = float(q_wav["duration_sec"])
            lead_sec = q_wav["lead_silence_sec"]
            lead_ratio_pct = (
                float(np.clip(lead_sec / wav_dur * 100.0, 0.0, 100.0))
                if (wav_dur > 0.0 and np.isfinite(lead_sec))
                else np.nan
            )

            snr_list.append(q_wav["est_snr_db"])
            rms_list.append(q_wav["rms_dbfs"])
            clip_list.append(q_wav["clip_ratio_pct"])
            sil_list.append(q_wav["silence_ratio_pct"])
            lead_list.append(lead_sec)
            lead_ratio_list.append(lead_ratio_pct)
            interior_list.append(q_wav["interior_silence_ratio"])
            tail_list.append(q_wav["tail_silence_sec"])
            trailing_list.append(q_wav["trailing_silence_sec"])
            trim_cand_list.append(q_wav["est_trim_candidate_sec"])
            if q_wav["tail_alert_flag"]:
                tail_alert_cnt += 1

            turn_rows_out.append(
                {
                    "session_key": key,
                    "language": lang,
                    "turn_id": tid,
                    "stage": stage,
                    "audio_quality_flag": flag,
                    **q_wav,
                    "lead_silence_ratio_pct": lead_ratio_pct,
                }
            )

        tail_gt_2s = int(np.sum(np.asarray(tail_list, dtype=float) >= 2.0)) if tail_list else 0
        tail_gt_5s = int(np.sum(np.asarray(tail_list, dtype=float) >= 5.0)) if tail_list else 0

        subject_rows.append(
            {
                "session_key": key,
                "language": lang,
                "q_completed": q_completed,
                "n_user_turns": len(user_turns),
                "n_valid_turns_ge_2s": valid_turn_cnt,
                "n_long_turns": long_turn_cnt,
                "n_scored_turns": len(scores),
                "wav_missing": wav_missing,
                "total_audio_sec": float(np.sum(dur_list)) if dur_list else 0.0,
                "mean_snr_db": float(np.nanmean(snr_list)) if snr_list else np.nan,
                "p10_snr_db": float(np.nanpercentile(snr_list, 10)) if snr_list else np.nan,
                "mean_rms_dbfs": float(np.nanmean(rms_list)) if rms_list else np.nan,
                "max_clip_ratio_pct": float(np.nanmax(clip_list)) if clip_list else np.nan,
                "mean_silence_ratio_pct": float(np.nanmean(sil_list)) if sil_list else np.nan,
                "mean_lead_silence_sec": float(np.nanmean(lead_list)) if lead_list else np.nan,
                "mean_lead_silence_ratio_pct": float(np.nanmean(lead_ratio_list)) if lead_ratio_list else np.nan,
                "mean_interior_silence_ratio": float(np.nanmean(interior_list)) if interior_list else np.nan,
                "mean_tail_silence_sec": float(np.nanmean(tail_list)) if tail_list else np.nan,
                "mean_trailing_silence_sec": float(np.nanmean(trailing_list)) if trailing_list else np.nan,
                "n_tail_ge_2s": tail_gt_2s,
                "n_tail_ge_5s": tail_gt_5s,
                "n_tail_alert": tail_alert_cnt,
                "mean_trim_candidate_sec": float(np.nanmean(trim_cand_list)) if trim_cand_list else np.nan,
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
        print(
            subj_df[
                [
                    "session_key",
                    "language",
                    "n_user_turns",
                    "n_long_turns",
                    "wav_missing",
                    "mean_snr_db",
                    "mean_lead_silence_sec",
                    "mean_lead_silence_ratio_pct",
                    "mean_interior_silence_ratio",
                    "mean_tail_silence_sec",
                    "n_tail_ge_2s",
                    "n_tail_ge_5s",
                ]
            ].to_string(index=False)
        )

    flag_summary: dict[str, int] = {}
    if not turns_df.empty and "audio_quality_flag" in turns_df.columns:
        flag_counts = turns_df["audio_quality_flag"].value_counts(dropna=False)
        flag_summary = {str(k): int(v) for k, v in flag_counts.items()}
        print("\n[2] audio_quality_flag counts:", flag_summary)

    readable_df = turns_df[turns_df["wav_exists"] == True] if not turns_df.empty else turns_df
    snr_vals = readable_df["est_snr_db"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    sil_vals = readable_df["silence_ratio_pct"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    clip_vals = readable_df["clip_ratio_pct"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    lead_vals = readable_df["lead_silence_sec"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    lead_ratio_vals = readable_df["lead_silence_ratio_pct"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    interior_vals = readable_df["interior_silence_ratio"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    tail_vals = readable_df["tail_silence_sec"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    trailing_vals = readable_df["trailing_silence_sec"].dropna() if not readable_df.empty else pd.Series(dtype=float)
    trim_vals = readable_df["est_trim_candidate_sec"].dropna() if not readable_df.empty else pd.Series(dtype=float)

    print("\n[3] Acoustic & boundary summary (readable turn-level):")
    print(f"  WAV missing : {int((~turns_df['wav_exists']).sum()) if not turns_df.empty else 0} / {len(turns_df)}")
    print(f"  Est SNR (dB): median={snr_vals.median() if len(snr_vals) else np.nan:.2f}, p10={np.percentile(snr_vals, 10) if len(snr_vals) else np.nan:.2f}")
    print(f"  Silence (%) : median={sil_vals.median() if len(sil_vals) else np.nan:.2f}, p90={np.percentile(sil_vals, 90) if len(sil_vals) else np.nan:.2f}")
    print(
        f"  Boundaries  : lead_med={lead_vals.median() if len(lead_vals) else np.nan:.2f}s, "
        f"interior_med={interior_vals.median() if len(interior_vals) else np.nan:.1f}%, "
        f"tail_med={tail_vals.median() if len(tail_vals) else np.nan:.2f}s, "
        f"tail_p90={np.percentile(tail_vals, 90) if len(tail_vals) else np.nan:.2f}s, "
        f"tail>=2s={int((tail_vals >= 2.0).sum()) if len(tail_vals) else 0}"
    )
    if len(lead_ratio_vals) > 0:
        print(
            f"  Lead ratio  : med={lead_ratio_vals.median():.1f}%, "
            f"p90={np.percentile(lead_ratio_vals, 90):.1f}%, "
            f">20%={np.mean(lead_ratio_vals > 20.0) * 100.0:.1f}%"
        )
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
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        sns.histplot(snr_vals, bins=20, kde=True, ax=axes[0])
        axes[0].set_title("Estimated SNR (dB, proxy)")
        sns.histplot(lead_vals, bins=20, kde=True, ax=axes[1])
        axes[1].set_title("Lead Thinking Silence (s)")
        sns.histplot(tail_vals, bins=20, kde=True, ax=axes[2])
        axes[2].set_title("Tail Silence (s, gap-aware)")
        plt.savefig(out_dir / "acoustic_quality_phase2.png", dpi=200)
        plt.close()

    low_snr_pct = float(np.mean(snr_vals < 15.0) * 100.0) if len(snr_vals) else np.nan
    high_sil_pct = float(np.mean(sil_vals > 50.0) * 100.0) if len(sil_vals) else np.nan
    tail_alert_pct = float(np.mean(tail_vals >= CONFIG["tail_alert_sec"]) * 100.0) if len(tail_vals) else np.nan
    max_clip = float(clip_vals.max()) if len(clip_vals) else np.nan

    hold_sec = float(CONFIG["speech_hold_sec"])
    trim_ratio = float(CONFIG["tail_trim_ratio"])
    skip_dur_sec = hold_sec * 1.2
    expected_trim_sec = hold_sec * trim_ratio

    tail_gt_pct = {
        "gt_0_5s": float(np.mean(tail_vals > 0.5) * 100.0) if len(tail_vals) else None,
        "gt_1_0s": float(np.mean(tail_vals > 1.0) * 100.0) if len(tail_vals) else None,
        "gt_2_5s": float(np.mean(tail_vals > 2.5) * 100.0) if len(tail_vals) else None,
    }

    if not readable_df.empty:
        dur_s = readable_df["duration_sec"].to_numpy(dtype=float)
        tail_s = readable_df["tail_silence_sec"].to_numpy(dtype=float)
        residual_tail = np.where(dur_s > skip_dur_sec, np.maximum(0.0, tail_s - expected_trim_sec), tail_s)
        residual_gt_guard_pct = float(np.mean(residual_tail > CONFIG["tail_guard_sec"]) * 100.0)
        residual_gt_hold_pct = float(np.mean(residual_tail > hold_sec) * 100.0)
    else:
        residual_gt_guard_pct = None
        residual_gt_hold_pct = None

    tail_alert_by_session = {
        str(row["session_key"]): {
            "n_tail_ge_2s": int(row["n_tail_ge_2s"]),
            "n_tail_ge_5s": int(row["n_tail_ge_5s"]),
            "n_tail_alert": int(row["n_tail_alert"]),
        }
        for _, row in subj_df.iterrows()
    }

    if len(tail_vals) > 0:
        print(
            f"  Tail gt %   : >0.5s={tail_gt_pct['gt_0_5s']:.1f}%, "
            f">1.0s={tail_gt_pct['gt_1_0s']:.1f}%, >2.5s={tail_gt_pct['gt_2_5s']:.1f}%"
        )

    summary_payload = {
        "filter_mode": CONFIG["filter_mode"],
        "user_keys": CONFIG["user_keys"],
        "n_subjects": int(len(subj_df)),
        "n_user_turns": int(len(turns_df)),
        "n_readable_wavs": int(len(readable_df)),
        "audio_quality_flag_counts": flag_summary,
        "phase2_trim_reference": {
            "speech_hold_sec": CONFIG["speech_hold_sec"],
            "tail_trim_ratio": CONFIG["tail_trim_ratio"],
            "min_audio_sec": CONFIG["min_audio_sec"],
            "max_audio_sec": CONFIG["max_audio_sec"],
            "tail_gap_sec": CONFIG["tail_gap_sec"],
            "tail_guard_sec": CONFIG["tail_guard_sec"],
            "tail_alert_sec": CONFIG["tail_alert_sec"],
        },
        "snr_db": {
            "median": float(snr_vals.median()) if len(snr_vals) else None,
            "p10": float(np.percentile(snr_vals, 10)) if len(snr_vals) else None,
            "pct_below_15db": low_snr_pct if np.isfinite(low_snr_pct) else None,
            "note": "proxy p90-p10; can inflate on near-zero digital silence frames",
        },
        "silence_ratio_pct": {
            "denominator": "readable_wavs",
            "median": float(sil_vals.median()) if len(sil_vals) else None,
            "p90": float(np.percentile(sil_vals, 90)) if len(sil_vals) else None,
            "pct_above_50": high_sil_pct if np.isfinite(high_sil_pct) else None,
        },
        "silence_boundaries": {
            "lead_median_sec": float(lead_vals.median()) if len(lead_vals) else None,
            "lead_ratio_pct": {
                "median": float(lead_ratio_vals.median()) if len(lead_ratio_vals) else None,
                "p90": float(np.percentile(lead_ratio_vals, 90)) if len(lead_ratio_vals) else None,
                "pct_gt_20": float(np.mean(lead_ratio_vals > 20.0) * 100.0) if len(lead_ratio_vals) else None,
                "pct_gt_30": float(np.mean(lead_ratio_vals > 30.0) * 100.0) if len(lead_ratio_vals) else None,
            },
            "interior_median_pct": float(interior_vals.median()) if len(interior_vals) else None,
            "tail_median_sec": float(tail_vals.median()) if len(tail_vals) else None,
            "tail_p90_sec": float(np.percentile(tail_vals, 90)) if len(tail_vals) else None,
            "trailing_median_sec": float(trailing_vals.median()) if len(trailing_vals) else None,
            "n_tail_ge_2s": int((tail_vals >= 2.0).sum()) if len(tail_vals) else 0,
            "n_tail_ge_5s": int((tail_vals >= 5.0).sum()) if len(tail_vals) else 0,
            "pct_tail_ge_alert": tail_alert_pct if np.isfinite(tail_alert_pct) else None,
            "trim_candidate_median_sec": float(trim_vals.median()) if len(trim_vals) else None,
            "tail_gt_pct": tail_gt_pct,
            "residual_after_hypothetical_trim_pct": {
                "gt_tail_guard": residual_gt_guard_pct,
                "gt_speech_hold": residual_gt_hold_pct,
            },
            "tail_alert_by_session": tail_alert_by_session,
        },
        "max_clip_ratio_pct": max_clip if np.isfinite(max_clip) else None,
        "denoise_decision_hint": (
            "recommended_paired_pyrnnoise_check"
            if (np.isfinite(low_snr_pct) and low_snr_pct >= 25.0)
            else "keep_raw_primary_or_light_check_only"
        ),
        "phase3_tail_trim_hint": (
            "recommended_offline_tail_trim_ablation"
            if (np.isfinite(tail_alert_pct) and tail_alert_pct >= 15.0)
            else "optional_tail_trim_check"
        ),
    }
    save_json(out_dir / "eda_phase2_summary.json", summary_payload)
    print(f"\n[✓] Saved Phase 2 EDA reports to: {out_dir}")


if __name__ == "__main__":
    run()
