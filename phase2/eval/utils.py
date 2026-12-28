from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

OCEAN_COLS: list[str] = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_USER_DB_DIR = REPO_ROOT / "phase2/user_db/users"
DEFAULT_EVAL_OUTPUT_DIR = REPO_ROOT / "output/phase2_outputs/evaluation/debug"


def resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPO_ROOT / path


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


def read_json(path: str | Path) -> dict[str, Any]:
    p = resolve_repo_path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def filter_user_keys(
    all_keys: list[str],
    filter_mode: str = "exclude",
    user_keys: list[str] | None = None,
) -> list[str]:
    target_set = {k.strip() for k in (user_keys or []) if k.strip()}
    mode = filter_mode.strip().lower()
    if mode == "include":
        if not target_set:
            return sorted(all_keys)
        return sorted([k for k in all_keys if k in target_set])
    if mode == "exclude":
        return sorted([k for k in all_keys if k not in target_set])
    if mode == "all":
        return sorted(all_keys)
    raise ValueError(f"Unsupported filter_mode: {filter_mode}")


def deduplicate_scores_by_turn(score_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_turn: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in score_rows:
        if row.get("scored") is False:
            continue
        turn_id = str(row.get("turn_id", "")).strip()
        if not turn_id:
            continue
        if turn_id not in by_turn:
            order.append(turn_id)
        by_turn[turn_id] = row
    return [by_turn[tid] for tid in order]


def extract_ocean_vector(mapping: dict[str, Any] | None) -> np.ndarray:
    vec = np.zeros(len(OCEAN_COLS), dtype=np.float32)
    if not isinstance(mapping, dict):
        return vec
    for idx, trait in enumerate(OCEAN_COLS):
        val = mapping.get(trait, np.nan)
        vec[idx] = float(val) if val is not None else np.nan
    return vec


def load_phase2_subjects(
    user_db_dir: str | Path,
    filter_mode: str = "exclude",
    user_keys: list[str] | None = None,
    require_completed_questionnaire: bool = True,
    require_completed_user_status: bool = True,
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
        turn_map = {str(r.get("turn_id", "")): r for r in turn_rows}
        user_meta = read_json(u_path) if u_path.exists() else {}

        if require_completed_user_status:
            user_status = str(user_meta.get("status") or "").strip().lower()
            if user_status != "completed":
                continue

        final_row = score_rows[-1]
        preds_by_model = final_row.get("predictions", {})
        mirror_pred = extract_ocean_vector(preds_by_model.get("mirrornet"))
        acoustic_pred = extract_ocean_vector(preds_by_model.get("unimodal_acoustic_lgbm"))
        alpha_final = extract_ocean_vector(final_row.get("alpha_t"))
        if not (np.all(np.isfinite(mirror_pred)) and np.all(np.isfinite(acoustic_pred))):
            continue
        t_feat_vals, t_inf_vals, t_total_vals, rtf_vals = [], [], [], []
        lat_mirror_vals, lat_acoustic_vals = [], []
        stage_turns: dict[str, int] = {}
        stage_audio_sec: dict[str, float] = {}
        quality_flags: dict[str, int] = {}
        sessions_seen: set[str] = set()

        for row in score_rows:
            if row.get("session_id"):
                sessions_seen.add(str(row["session_id"]))
            if row.get("t_feat_ms") is not None:
                t_feat_vals.append(float(row["t_feat_ms"]))
            if row.get("t_inf_ms") is not None:
                t_inf_vals.append(float(row["t_inf_ms"]))
            if row.get("t_total_ms") is not None:
                t_total_vals.append(float(row["t_total_ms"]))

            lats = row.get("latencies_ms") or {}
            if lats.get("mirrornet") is not None:
                lat_mirror_vals.append(float(lats["mirrornet"]))
            if lats.get("unimodal_acoustic_lgbm") is not None:
                lat_acoustic_vals.append(float(lats["unimodal_acoustic_lgbm"]))

            c_weight_sec = row.get("c_weight_sec")
            t_total_ms = row.get("t_total_ms")
            if c_weight_sec is not None and float(c_weight_sec) > 1e-9 and t_total_ms is not None:
                rtf_vals.append(float(t_total_ms) / (float(c_weight_sec) * 1000.0))
            elif row.get("rtf") is not None:
                rtf_vals.append(float(row["rtf"]))

        for t_row in turn_rows:
            if t_row.get("turn_type") != "user_turn":
                continue
            stage = str(t_row.get("stage", "unknown"))
            dur = float(t_row.get("audio_duration_sec") or 0.0)
            flag = str(t_row.get("audio_quality_flag") or "unknown")
            stage_turns[stage] = stage_turns.get(stage, 0) + 1
            stage_audio_sec[stage] = stage_audio_sec.get(stage, 0.0) + dur
            quality_flags[flag] = quality_flags.get(flag, 0) + 1

        subjects.append(
            {
                "session_key": key,
                "language": q_data.get("language", user_meta.get("consent", {}).get("language", "")),
                "n_scored_turns": len(score_rows),
                "n_sessions": len(sessions_seen),
                "final_turn_id": final_row.get("turn_id"),
                "c_turns": int(final_row.get("c_turns", len(score_rows))),
                "c_weight_sec": float(final_row.get("c_weight_sec", 0.0)),
                "y_true": y_true,
                "pred_mirrornet": mirror_pred,
                "pred_acoustic_lgbm": acoustic_pred,
                "alpha_final": alpha_final,
                "t_feat_ms": t_feat_vals,
                "t_inf_ms": t_inf_vals,
                "t_total_ms": t_total_vals,
                "rtf_cumulative": rtf_vals,
                "lat_mirrornet_ms": lat_mirror_vals,
                "lat_acoustic_lgbm_ms": lat_acoustic_vals,
                "stage_turns": stage_turns,
                "stage_audio_sec": stage_audio_sec,
                "quality_flags": quality_flags,
                "final_turn_type": turn_map.get(str(final_row.get("turn_id", "")), {}).get("turn_type"),
            }
        )

    return subjects


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = resolve_repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_dataframe(path: str | Path, df: pd.DataFrame) -> None:
    p = resolve_repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
