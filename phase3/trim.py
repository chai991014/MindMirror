from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import soundfile as sf

from utils import (
    DEFAULT_PHASE1_CKPT_DIR,
    DEFAULT_PHASE3_CACHE_DIR,
    DEFAULT_USER_DB_DIR,
    OCEAN_COLS,
    REPO_ROOT,
    build_manifest,
    load_phase3_subjects,
    resolve_repo_path,
    save_json,
    setup_logger,
    verify_scaler_artifact,
    write_manifest,
)

# ==============================================================================
# HARDCODED CONFIGURATION (trim + Phase 2 feature_extractor for replay parity)
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "cache_dir": DEFAULT_PHASE3_CACHE_DIR,
    "ckpt_dir": DEFAULT_PHASE1_CKPT_DIR,
    "scaler_filename": "acoustic_scaler.joblib",
    "expected_scaler_sha256": None,
    "filter_mode": "all",  # [all, include, exclude]
    "user_keys": [],
    "require_completed_questionnaire": True,
    "require_completed_user_status": True,
    "require_complete_mirrornet": True,
    "variants": ["raw", "tail_trimmed", "head_tail_trimmed"],
    "extract_features": True,
    "linguistic_model_name": "intfloat/multilingual-e5-base",
    "device": None,  # None -> auto cuda/cpu inside MultimodalFeatureExtractor
    "text_max_length": 512,
    "min_audio_sec": 0.5,
    "frame_ms": 25.0,
    "hop_ms": 10.0,
    "silence_rms_dbfs_threshold": -45.0,
    "speech_margin_db": 8.0,
    "min_speech_run_frames": 5,
    "end_speech_run_frames": 3,
    "tail_gap_sec": 1.5,
    "tail_guard_sec": 0.4,
    "head_guard_sec": 0.25,
    "fade_ms": 15.0,
    "overwrite_wav": True,
    "overwrite_npz": True,
}


def _load_phase2_feature_extractor_class() -> Any:
    """Dynamically load MultimodalFeatureExtractor from Phase 2 with sys.modules registered."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    candidates = [
        REPO_ROOT / "phase2" / "core" / "feature_extractor.py",
        REPO_ROOT / "phase2" / "feature_extractor.py",
    ]
    module_name = "phase2.core.feature_extractor"
    for path in candidates:
        if path.exists():
            phase2_core_dir = str(path.parent)
            if phase2_core_dir not in sys.path:
                sys.path.insert(0, phase2_core_dir)
            spec = importlib.util.spec_from_file_location(module_name, str(path))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(module_name, None)
                    raise
                if hasattr(module, "MultimodalFeatureExtractor"):
                    return module.MultimodalFeatureExtractor

    from phase2.core.feature_extractor import MultimodalFeatureExtractor  # type: ignore

    return MultimodalFeatureExtractor


def _resolve_audio_path(user_dir: Path, raw_audio_path: Any, turn_id: str) -> Path | None:
    candidates: list[Path] = []
    if raw_audio_path:
        p = Path(str(raw_audio_path))
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(resolve_repo_path(p))
            candidates.append(user_dir / p)
            candidates.append(user_dir / "audio" / p.name)
    candidates.append(user_dir / "audio" / f"{turn_id}.wav")

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _compute_frame_db(x: np.ndarray, sr: int, frame_ms: float, hop_ms: float) -> np.ndarray:
    rms_global = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms_global + 1e-12))
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if x.size < frame_len:
        return np.array([rms_dbfs], dtype=np.float64)
    n_frames = 1 + (x.size - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    frames = x[idx]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(frame_rms + 1e-12)


def _detect_speech_bounds(
    x: np.ndarray,
    sr: int,
    cfg: dict[str, Any],
) -> tuple[int, int, float, float]:
    n_samples = int(x.size)
    if n_samples == 0 or sr <= 0:
        return 0, 0, 0.0, 0.0

    frame_db = _compute_frame_db(
        x=x,
        sr=sr,
        frame_ms=float(cfg["frame_ms"]),
        hop_ms=float(cfg["hop_ms"]),
    )
    hop_sec = max(1e-3, float(cfg["hop_ms"]) / 1000.0)
    hop_samples = max(1, int(round(sr * hop_sec)))

    noise_floor = float(np.percentile(frame_db, 20))
    speech_thresh = max(noise_floor + float(cfg["speech_margin_db"]), float(cfg["silence_rms_dbfs_threshold"]))
    is_speech = frame_db >= speech_thresh
    is_low = ~is_speech

    min_start = max(1, int(cfg["min_speech_run_frames"]))
    min_end = max(1, int(cfg["end_speech_run_frames"]))

    start_idx: int | None = None
    run = 0
    for i, flag in enumerate(is_speech):
        if flag:
            run += 1
            if run >= min_start:
                start_idx = i - min_start + 1
                break
        else:
            run = 0

    trailing_low_frames = 0
    for i in range(len(is_low) - 1, -1, -1):
        if is_low[i]:
            trailing_low_frames += 1
        else:
            break

    gap_frames = max(1, int(round(float(cfg["tail_gap_sec"]) / hop_sec)))
    search_end = len(is_speech)
    if trailing_low_frames >= gap_frames:
        search_end = max(0, len(is_speech) - trailing_low_frames)

    end_idx: int | None = None
    run = 0
    for i in range(search_end - 1, -1, -1):
        if is_speech[i]:
            run += 1
            if run >= min_end:
                end_idx = i + min_end - 1
                break
        else:
            run = 0

    if end_idx is None:
        run = 0
        for i in range(len(is_speech) - 1, -1, -1):
            if is_speech[i]:
                run += 1
                if run >= min_end:
                    end_idx = i + min_end - 1
                    break
            else:
                run = 0

    if start_idx is None or end_idx is None or end_idx < start_idx:
        return 0, n_samples, float(n_samples / sr), 0.0

    start_sample = int(np.clip(start_idx * hop_samples, 0, n_samples))
    end_sample = int(np.clip((end_idx + 1) * hop_samples, start_sample, n_samples))
    return start_sample, end_sample, float(start_sample / sr), float((n_samples - end_sample) / sr)


def _apply_short_fade(seg: np.ndarray, sr: int, fade_ms: float) -> np.ndarray:
    n_fade = min(int(round(sr * fade_ms / 1000.0)), seg.size // 4)
    if n_fade <= 1:
        return seg
    out = seg.copy()
    ramp_in = np.linspace(0.0, 1.0, n_fade, dtype=out.dtype)
    ramp_out = np.linspace(1.0, 0.0, n_fade, dtype=out.dtype)
    out[:n_fade] *= ramp_in
    out[-n_fade:] *= ramp_out
    return out


def _trim_waveform(
    x: np.ndarray,
    sr: int,
    variant: str,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    n_samples = int(x.size)
    orig_sec = float(n_samples / sr)
    min_samples = max(1, int(round(float(cfg["min_audio_sec"]) * sr)))

    if variant == "raw":
        return x, {
            "fallback": False,
            "reason": "",
            "orig_sec": orig_sec,
            "trimmed_sec": orig_sec,
            "removed_sec": 0.0,
            "lead_detected_sec": 0.0,
            "tail_detected_sec": 0.0,
        }

    start_sample, end_sample, lead_sec, tail_sec = _detect_speech_bounds(x, sr, cfg)
    tail_guard_samples = int(round(float(cfg["tail_guard_sec"]) * sr))
    head_guard_samples = int(round(float(cfg["head_guard_sec"]) * sr))

    cut_start = 0
    cut_end = min(n_samples, end_sample + tail_guard_samples)
    if variant == "head_tail_trimmed":
        cut_start = max(0, start_sample - head_guard_samples)
    elif variant != "tail_trimmed":
        raise ValueError(f"Unsupported trim variant: {variant}")

    if cut_end <= cut_start or (cut_end - cut_start) < min_samples:
        return x, {
            "fallback": True,
            "reason": "below_min_audio_sec",
            "orig_sec": orig_sec,
            "trimmed_sec": orig_sec,
            "removed_sec": 0.0,
            "lead_detected_sec": lead_sec,
            "tail_detected_sec": tail_sec,
        }

    trimmed = _apply_short_fade(x[cut_start:cut_end], sr=sr, fade_ms=float(cfg["fade_ms"]))
    trimmed_sec = float(trimmed.size / sr)
    return trimmed, {
        "fallback": False,
        "reason": "",
        "orig_sec": orig_sec,
        "trimmed_sec": trimmed_sec,
        "removed_sec": float(max(0.0, orig_sec - trimmed_sec)),
        "lead_detected_sec": lead_sec,
        "tail_detected_sec": tail_sec,
    }


def _extract_turn_text(turn_map: dict[str, dict[str, Any]], turn_id: str, row: dict[str, Any]) -> str:
    t_row = turn_map.get(turn_id, {})
    for src in (t_row, row):
        for k in ("transcript", "text", "asr_text", "utterance"):
            val = src.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def build_phase2_extractor(cfg: dict[str, Any]) -> Any:
    extractor_cls = _load_phase2_feature_extractor_class()
    return extractor_cls(
        model_name=str(cfg["linguistic_model_name"]),
        device=cfg.get("device"),
        max_length=int(cfg["text_max_length"]),
    )


def run_trim_and_extract_variant(
    variant: str,
    cfg: dict[str, Any] | None = None,
    extractor: Any | None = None,
) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    normalized_variant = variant.strip().lower()
    if normalized_variant not in {"raw", "tail_trimmed", "head_tail_trimmed"}:
        raise ValueError(f"Unsupported trim variant: {variant}")

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    cache_root = resolve_repo_path(active_cfg["cache_dir"])
    out_dir = cache_root / "trimmed" / normalized_variant
    audio_out_root = out_dir / "audio"
    feat_out_root = out_dir / "features"
    audio_out_root.mkdir(parents=True, exist_ok=True)
    feat_out_root.mkdir(parents=True, exist_ok=True)

    scaler_path = resolve_repo_path(active_cfg["ckpt_dir"]) / str(active_cfg["scaler_filename"])
    _, scaler_sha256 = verify_scaler_artifact(
        scaler_path,
        expected_sha256=active_cfg.get("expected_scaler_sha256"),
    )

    if bool(active_cfg["extract_features"]) and extractor is None:
        extractor = build_phase2_extractor(active_cfg)

    subjects = load_phase3_subjects(
        user_db_dir=active_cfg["user_db_dir"],
        filter_mode=str(active_cfg["filter_mode"]),
        user_keys=active_cfg["user_keys"],
        require_completed_questionnaire=bool(active_cfg["require_completed_questionnaire"]),
        require_completed_user_status=bool(active_cfg["require_completed_user_status", True]),
        require_complete_mirrornet=bool(active_cfg["require_complete_mirrornet"]),
    )
    if not subjects:
        raise RuntimeError("No valid Phase 3 subjects matched filter criteria.")

    turn_records: list[dict[str, Any]] = []
    missing_wav_count = 0
    missing_npz_count = 0
    fallback_count = 0
    removed_secs: list[float] = []
    orig_secs: list[float] = []
    trimmed_secs: list[float] = []

    for subj in subjects:
        key = str(subj["session_key"])
        user_dir: Path = subj["user_dir"]
        turn_map = {
            str(r.get("turn_id") or "").strip(): r
            for r in subj.get("turn_rows", [])
            if str(r.get("turn_id") or "").strip()
        }
        subj_audio_dir = audio_out_root / key
        subj_feat_dir = feat_out_root / key
        subj_audio_dir.mkdir(parents=True, exist_ok=True)
        subj_feat_dir.mkdir(parents=True, exist_ok=True)

        seen_turns: set[str] = set()
        for row in subj["score_rows"]:
            tid = str(row.get("turn_id") or "").strip()
            if not tid or tid in seen_turns:
                continue
            seen_turns.add(tid)

            wav_path = _resolve_audio_path(user_dir, row.get("audio_path"), tid)
            if wav_path is None:
                missing_wav_count += 1
                missing_npz_count += 1
                turn_records.append(
                    {"session_key": key, "turn_id": tid, "wav_exists": False, "reason": "wav_missing"}
                )
                continue

            data, sr = sf.read(str(wav_path), always_2d=False)
            x = np.asarray(data, dtype=np.float32)
            if x.ndim > 1:
                x = np.mean(x, axis=-1).astype(np.float32)
            trimmed_x, meta = _trim_waveform(x, sr=int(sr), variant=normalized_variant, cfg=active_cfg)

            out_wav = subj_audio_dir / f"{tid}.wav"
            if bool(active_cfg["overwrite_wav"]) or not out_wav.exists():
                sf.write(str(out_wav), trimmed_x, int(sr))

            out_npz = subj_feat_dir / f"{tid}.npz"
            t_feat_ms = 0.0
            if bool(active_cfg["extract_features"]) and extractor is not None:
                if bool(active_cfg["overwrite_npz"]) or not out_npz.exists():
                    text = _extract_turn_text(turn_map, tid, row)
                    u_a, u_l, t_feat_ms, _ = extractor.extract(out_wav, text)
                    np.savez(out_npz, u_a=u_a, u_l=u_l)
            elif not out_npz.exists():
                missing_npz_count += 1

            if meta["fallback"]:
                fallback_count += 1
            removed_secs.append(float(meta["removed_sec"]))
            orig_secs.append(float(meta["orig_sec"]))
            trimmed_secs.append(float(meta["trimmed_sec"]))

            turn_records.append(
                {
                    "session_key": key,
                    "turn_id": tid,
                    "wav_exists": True,
                    "source_wav": str(wav_path),
                    "trimmed_wav": str(out_wav),
                    "feature_npz": str(out_npz),
                    "t_feat_ms": float(t_feat_ms),
                    **meta,
                }
            )

    trim_summary = {
        "trim_mode": normalized_variant,
        "tail_guard_sec": float(active_cfg["tail_guard_sec"]),
        "head_guard_sec": float(active_cfg["head_guard_sec"]) if normalized_variant == "head_tail_trimmed" else 0.0,
        "min_audio_sec": float(active_cfg["min_audio_sec"]),
        "n_turns_total": len(turn_records),
        "n_missing_wav": missing_wav_count,
        "n_missing_npz": missing_npz_count,
        "fallback_count": fallback_count,
        "fallback_rate_pct": float(fallback_count / max(len(turn_records), 1) * 100.0),
        "total_orig_sec": float(np.sum(orig_secs)) if orig_secs else 0.0,
        "total_trimmed_sec": float(np.sum(trimmed_secs)) if trimmed_secs else 0.0,
        "total_removed_sec": float(np.sum(removed_secs)) if removed_secs else 0.0,
        "median_removed_sec": float(np.median(removed_secs)) if removed_secs else 0.0,
        "p90_removed_sec": float(np.percentile(removed_secs, 90)) if removed_secs else 0.0,
    }

    records_path = out_dir / "trim_records.jsonl"
    with open(records_path, "w", encoding="utf-8") as f:
        for rec in turn_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_json(out_dir / "trim_summary.json", trim_summary)

    manifest = build_manifest(
        mode=f"trim_and_extract_{normalized_variant}",
        n_subjects=len(subjects),
        n_turns_used=len(turn_records) - missing_wav_count,
        missing_npz_count=missing_npz_count,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_multimodal_feature_extractor",
        filter_mode=str(active_cfg["filter_mode"]),
        trim_mode=normalized_variant,
        tail_guard_sec=float(active_cfg["tail_guard_sec"]),
        fallback_count=fallback_count,
        extra={
            "head_guard_sec": trim_summary["head_guard_sec"],
            "linguistic_model_name": str(active_cfg["linguistic_model_name"]),
            "ocean_cols_ref": list(OCEAN_COLS),
            "trim_summary": trim_summary,
            "artifacts": {
                "audio_dir": str(audio_out_root),
                "features_dir": str(feat_out_root),
                "trim_records_jsonl": str(records_path),
                "trim_summary_json": str(out_dir / "trim_summary.json"),
            },
        },
    )
    manifest_path = write_manifest(out_dir / f"{normalized_variant}_manifest.json", manifest)
    print(
        f"[✓] Phase 3 trim+extract ({normalized_variant}) -> {out_dir} | "
        f"removed={trim_summary['total_removed_sec']:.1f}s | fallbacks={fallback_count}"
    )
    return manifest_path


def run_all_trims_and_extract() -> None:
    cache_root = resolve_repo_path(CONFIG["cache_dir"])
    setup_logger(cache_root / "logs", "TrimExtract_Phase3")

    extractor = build_phase2_extractor(CONFIG) if bool(CONFIG["extract_features"]) else None
    for variant in CONFIG["variants"]:
        run_trim_and_extract_variant(str(variant), CONFIG, extractor=extractor)


if __name__ == "__main__":
    run_all_trims_and_extract()
