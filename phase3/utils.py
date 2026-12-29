from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

OCEAN_COLS: list[str] = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER_DB_DIR = REPO_ROOT / "phase2/user_db/users"
DEFAULT_PHASE1_OUTPUT_DIR = REPO_ROOT / "output/phase1_outputs"
DEFAULT_PHASE1_CKPT_DIR = DEFAULT_PHASE1_OUTPUT_DIR / "checkpoints"
DEFAULT_PHASE1_EVAL_DIR = DEFAULT_PHASE1_OUTPUT_DIR / "evaluation"
DEFAULT_PHASE3_OUTPUT_DIR = REPO_ROOT / "output/phase3_outputs/20261230_0348"
DEFAULT_PHASE3_CACHE_DIR = DEFAULT_PHASE3_OUTPUT_DIR / "cache"
DEFAULT_PHASE3_EVAL_DIR = DEFAULT_PHASE3_OUTPUT_DIR / "evaluation"

INPUT_CLIP_BOUNDARY: None = None  # Explicit provenance: no input clipping (input_clip: null)


class DualLogger:
    def __init__(self, filename: str | Path) -> None:
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()


def setup_logger(output_dir: str | Path, file_name: str) -> str:
    out_path = resolve_repo_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = out_path / f"log_{file_name}_{timestamp}.txt"
    sys.stdout = DualLogger(log_file_path)
    return str(log_file_path)


def resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPO_ROOT / path


def file_sha256(path: str | Path) -> str:
    target = resolve_repo_path(path)
    if not target.exists():
        raise FileNotFoundError(f"File not found for SHA-256: {target}")
    digest = hashlib.sha256()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    target = resolve_repo_path(path)
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = resolve_repo_path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            if isinstance(item, dict):
                rows.append(item)
    return rows


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = resolve_repo_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target


def save_dataframe(path: str | Path, df: pd.DataFrame) -> Path:
    target = resolve_repo_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def normalize_user_key(raw_key: str | None) -> str:
    return (raw_key or "").strip().lower()


def filter_user_keys(
    all_keys: list[str],
    filter_mode: str = "exclude",
    user_keys: list[str] | None = None,
) -> list[str]:
    target_set = {normalize_user_key(k) for k in (user_keys or []) if normalize_user_key(k)}
    mode = (filter_mode or "exclude").strip().lower()
    normalized_keys = sorted({normalize_user_key(k) for k in all_keys if normalize_user_key(k)})
    if mode == "include":
        if not target_set:
            return normalized_keys
        return [k for k in normalized_keys if k in target_set]
    if mode == "exclude":
        return [k for k in normalized_keys if k not in target_set]
    if mode == "all":
        return normalized_keys
    raise ValueError(f"Unsupported filter_mode: {filter_mode}")


def deduplicate_scores_by_turn(score_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_turn: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in score_rows:
        if row.get("scored") is False:
            continue
        turn_id = str(row.get("turn_id") or "").strip()
        if not turn_id:
            continue
        if turn_id not in by_turn:
            order.append(turn_id)
        by_turn[turn_id] = row
    return [by_turn[tid] for tid in order]


def load_turns_map(turns_path: str | Path) -> dict[str, dict[str, Any]]:
    turn_rows = read_jsonl(turns_path)
    turn_map: dict[str, dict[str, Any]] = {}
    for row in turn_rows:
        tid = str(row.get("turn_id") or "").strip()
        if tid:
            turn_map[tid] = row
    return turn_map


def extract_ocean_vector(mapping: dict[str, Any] | None) -> np.ndarray:
    vec = np.full(len(OCEAN_COLS), np.nan, dtype=np.float32)
    if not isinstance(mapping, dict):
        return vec
    for idx, trait in enumerate(OCEAN_COLS):
        val = mapping.get(trait, np.nan)
        if val is not None:
            vec[idx] = float(val)
    return vec


def verify_scaler_artifact(
    scaler_path: str | Path,
    expected_sha256: str | None = None,
) -> tuple[Any, str]:
    resolved = resolve_repo_path(scaler_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Acoustic scaler not found: {resolved}")
    actual_sha = file_sha256(resolved)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"Scaler SHA-256 mismatch for {resolved}: "
            f"expected={expected_sha256}, actual={actual_sha}"
        )
    scaler = joblib.load(resolved)
    return scaler, actual_sha


def has_complete_mirrornet_payload(row: dict[str, Any]) -> bool:
    preds = row.get("predictions")
    if not isinstance(preds, dict):
        return False
    mirror_pred = extract_ocean_vector(preds.get("mirrornet"))
    if not np.all(np.isfinite(mirror_pred)):
        return False
    alpha = extract_ocean_vector(row.get("alpha_t"))
    return bool(np.all(np.isfinite(alpha)))


def load_phase3_subjects(
    user_db_dir: str | Path = DEFAULT_USER_DB_DIR,
    filter_mode: str = "exclude",
    user_keys: list[str] | None = None,
    require_completed_questionnaire: bool = True,
    require_completed_user_status: bool = True,
    require_complete_mirrornet: bool = True,
) -> list[dict[str, Any]]:
    db_path = resolve_repo_path(user_db_dir)
    if not db_path.exists():
        raise FileNotFoundError(f"User DB directory not found: {db_path}")

    all_keys = [p.name for p in db_path.iterdir() if p.is_dir()]
    selected_keys = filter_user_keys(all_keys, filter_mode=filter_mode, user_keys=user_keys)

    subjects: list[dict[str, Any]] = []
    for key in selected_keys:
        user_dir = db_path / key
        q_path = user_dir / "questionnaire.json"
        s_path = user_dir / "scores.jsonl"
        t_path = user_dir / "turns.jsonl"
        u_path = user_dir / "user.json"

        if not (q_path.exists() and s_path.exists()):
            continue

        q_data = read_json(q_path)
        if require_completed_questionnaire and not bool(q_data.get("completed", False)):
            continue

        norm_scores = q_data.get("scores", {}).get("norm_0_to_1", {})
        y_true = extract_ocean_vector(norm_scores)
        if not np.all(np.isfinite(y_true)):
            continue

        score_rows = deduplicate_scores_by_turn(read_jsonl(s_path))
        if not score_rows:
            continue

        turn_rows = read_jsonl(t_path)
        turn_map = load_turns_map(t_path)
        user_meta = read_json(u_path) if u_path.exists() else {}

        if require_completed_user_status:
            user_status = str(user_meta.get("status") or "").strip().lower()
            if user_status != "completed":
                continue

        valid_rows = [
            r for r in score_rows
            if (not require_complete_mirrornet) or has_complete_mirrornet_payload(r)
        ]
        if not valid_rows:
            continue

        final_row = valid_rows[-1]
        preds_by_model = final_row.get("predictions", {})
        mirror_pred = extract_ocean_vector(preds_by_model.get("mirrornet"))
        acoustic_pred = extract_ocean_vector(preds_by_model.get("unimodal_acoustic_lgbm"))
        alpha_final = extract_ocean_vector(final_row.get("alpha_t"))

        joined_scores: list[dict[str, Any]] = []
        for r in valid_rows:
            tid = str(r.get("turn_id") or "").strip()
            t_meta = turn_map.get(tid, {})
            merged = dict(r)
            merged["stage"] = t_meta.get("stage", r.get("stage", "unknown"))
            merged["turn_type"] = t_meta.get("turn_type", r.get("turn_type", "user_turn"))
            merged["language"] = (
                t_meta.get("language")
                or q_data.get("language")
                or user_meta.get("consent", {}).get("language")
                or ""
            )
            merged["audio_path"] = t_meta.get("audio_path")
            merged["audio_duration_sec"] = t_meta.get("audio_duration_sec", r.get("audio_duration_sec"))
            merged["audio_quality_flag"] = t_meta.get("audio_quality_flag")
            joined_scores.append(merged)

        language = str(
            q_data.get("language")
            or user_meta.get("consent", {}).get("language")
            or next((str(r.get("language") or "") for r in joined_scores if r.get("language")), "")
        ).strip().lower()

        subjects.append(
            {
                "session_key": key,
                "user_dir": user_dir,
                "language": language,
                "n_scored_turns": len(joined_scores),
                "final_turn_id": str(final_row.get("turn_id") or ""),
                "c_turns": int(final_row.get("c_turns", len(joined_scores))),
                "c_weight_sec": float(final_row.get("c_weight_sec", 0.0)),
                "y_true": y_true,
                "pred_mirrornet": mirror_pred,
                "pred_acoustic_lgbm": acoustic_pred,
                "alpha_final": alpha_final,
                "score_rows": joined_scores,
                "turn_rows": turn_rows,
                "user_meta": user_meta,
            }
        )

    return subjects


def build_manifest(
    *,
    mode: str,
    n_subjects: int,
    n_turns_used: int,
    missing_npz_count: int,
    scaler_path: str | Path,
    scaler_sha256: str,
    xai_stats_source: str,
    filter_mode: str,
    trim_mode: str = "none",
    tail_guard_sec: float | None = None,
    fallback_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "filter_mode": filter_mode,
        "trim_mode": str(trim_mode),
        "tail_guard_sec": tail_guard_sec,
        "fallback_count": int(fallback_count),
        "ocean_cols": list(OCEAN_COLS),
        "n_subjects": int(n_subjects),
        "n_turns_used": int(n_turns_used),
        "missing_npz_count": int(missing_npz_count),
        "scaler_path": str(scaler_path),
        "scaler_sha256": str(scaler_sha256),
        "xai_stats_source": str(xai_stats_source),
        "input_clip": INPUT_CLIP_BOUNDARY,
        "output_clip": [0.0, 1.0],
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(manifest_path: str | Path, manifest: dict[str, Any]) -> Path:
    return save_json(manifest_path, manifest)


def verify_manifest(
    manifest_path: str | Path,
    *,
    expected_mode: str | None = None,
    expected_trim_mode: str | None = None,
    expected_n_subjects: int | None = None,
    expected_scaler_sha256: str | None = None,
    expected_filter_mode: str | None = None,
) -> dict[str, Any]:
    resolved = resolve_repo_path(manifest_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Manifest not found: {resolved}")
    manifest = read_json(resolved)

    if manifest.get("ocean_cols") != OCEAN_COLS:
        raise ValueError(f"Manifest ocean_cols mismatch: {manifest.get('ocean_cols')}")
    if manifest.get("input_clip") is not None:
        raise ValueError(f"Manifest input_clip must be null, got: {manifest.get('input_clip')}")
    if expected_mode and manifest.get("mode") != expected_mode:
        raise ValueError(
            f"Manifest mode mismatch: expected={expected_mode}, actual={manifest.get('mode')}"
        )
    if expected_n_subjects is not None and int(manifest.get("n_subjects", -1)) != int(expected_n_subjects):
        raise ValueError(
            f"Manifest n_subjects mismatch: expected={expected_n_subjects}, actual={manifest.get('n_subjects')}"
        )
    if expected_filter_mode and manifest.get("filter_mode") != expected_filter_mode:
        raise ValueError(
            f"Manifest filter_mode mismatch: expected={expected_filter_mode}, actual={manifest.get('filter_mode')}"
        )
    if expected_scaler_sha256 and str(manifest.get("scaler_sha256", "")).lower() != expected_scaler_sha256.strip().lower():
        raise ValueError(
            f"Manifest scaler_sha256 mismatch: expected={expected_scaler_sha256}, actual={manifest.get('scaler_sha256')}"
        )
    if expected_trim_mode and manifest.get("trim_mode") != expected_trim_mode:
        raise ValueError(
            f"Manifest trim_mode mismatch: expected={expected_trim_mode}, actual={manifest.get('trim_mode')}"
        )
    return manifest


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return float("nan")
    xm = x[mask]
    ym = y[mask]
    if float(np.std(xm)) < 1e-12 or float(np.std(ym)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(xm, ym)[0, 1])


def _compute_trait_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    signed_bias = float(np.mean(diff))
    pred_std = float(np.std(y_pred))
    true_std = float(np.std(y_true))
    std_ratio = float(pred_std / true_std) if true_std > 1e-12 else float("nan")
    r_val = _safe_pearson(y_pred, y_true)
    return {
        "mae": mae,
        "signed_bias": signed_bias,
        "pred_std": pred_std,
        "true_std": true_std,
        "std_ratio": std_ratio,
        "pearson_r": r_val,
    }


def _compute_5x5_corr(pred_mat: np.ndarray, true_mat: np.ndarray) -> pd.DataFrame:
    data: dict[str, list[float]] = {}
    for j, t_pred in enumerate(OCEAN_COLS):
        col_vals: list[float] = []
        for k, _t_true in enumerate(OCEAN_COLS):
            col_vals.append(_safe_pearson(pred_mat[:, j], true_mat[:, k]))
        data[t_pred] = col_vals
    df = pd.DataFrame(data, index=[f"true_{t}" for t in OCEAN_COLS])
    df.columns = [f"pred_{t}" for t in OCEAN_COLS]
    return df


def _compute_icc3_1(matrix: np.ndarray) -> float:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return float("nan")
    n, k = arr.shape
    mean_subj = np.mean(arr, axis=1, keepdims=True)
    mean_stage = np.mean(arr, axis=0, keepdims=True)
    grand_mean = float(np.mean(arr))

    ss_total = float(np.sum((arr - grand_mean) ** 2))
    ss_rows = float(k * np.sum((mean_subj - grand_mean) ** 2))
    ss_cols = float(n * np.sum((mean_stage - grand_mean) ** 2))
    ss_error = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / max(n - 1, 1)
    ms_error = ss_error / max((n - 1) * (k - 1), 1)
    denom = ms_rows + (k - 1) * ms_error
    if denom <= 1e-12:
        return float("nan")
    return float((ms_rows - ms_error) / denom)
