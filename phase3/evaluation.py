from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (
    DEFAULT_PHASE1_CKPT_DIR,
    DEFAULT_PHASE3_CACHE_DIR,
    DEFAULT_PHASE3_EVAL_DIR,
    DEFAULT_USER_DB_DIR,
    INPUT_CLIP_BOUNDARY,
    OCEAN_COLS,
    REPO_ROOT,
    build_manifest,
    extract_ocean_vector,
    load_phase3_subjects,
    read_json,
    read_jsonl,
    resolve_repo_path,
    save_dataframe,
    save_json,
    setup_logger,
    verify_manifest,
    verify_scaler_artifact,
    write_manifest,
)

# ==============================================================================
# HARDCODED CONFIGURATION (Phase 3 offline evaluation - MirrorNet focus)
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "ckpt_dir": DEFAULT_PHASE1_CKPT_DIR,
    "cache_dir": DEFAULT_PHASE3_CACHE_DIR,
    "eval_dir": DEFAULT_PHASE3_EVAL_DIR,
    "filter_mode": "include",  # formal run: "exclude"; debug: "include"
    "user_keys": ["abcde", "cjy", "jy", "stephanie", "test"],
    "require_completed_questionnaire": True,
    "require_complete_mirrornet": True,
    "scaler_filename": "acoustic_scaler.joblib",
    "expected_scaler_sha256": None,
    "ckpt_filename": "mirrornet.pt",
    "trim_variants": ["raw", "tail_trimmed", "head_tail_trimmed"],
    "run_replay_for_missing_variants": True,
    "dpi": 200,
}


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
    """Two-way mixed, single-measure consistency ICC(3,1) over (n_subjects, k_stages)."""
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


def _load_inference_engine_class() -> Any:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    phase3_dir = str(Path(__file__).resolve().parent)
    if phase3_dir not in sys.path:
        sys.path.insert(0, phase3_dir)
    from inference import InferenceEngine  # type: ignore

    return InferenceEngine


def _build_engine(cfg: dict[str, Any]) -> Any:
    InferenceEngine = _load_inference_engine_class()
    engine_cfg = {
        "user_db_dir": cfg["user_db_dir"],
        "ckpt_dir": cfg["ckpt_dir"],
        "cache_dir": cfg["cache_dir"],
        "filter_mode": cfg["filter_mode"],
        "user_keys": cfg["user_keys"],
        "require_completed_questionnaire": cfg["require_completed_questionnaire"],
        "require_complete_mirrornet": cfg["require_complete_mirrornet"],
        "scaler_filename": cfg["scaler_filename"],
        "expected_scaler_sha256": cfg.get("expected_scaler_sha256"),
        "ckpt_filename": cfg["ckpt_filename"],
    }
    return InferenceEngine(engine_cfg)


def _load_affected_turn_keys(cache_dir: Path, variant: str) -> set[str]:
    """Return turn keys where trimming actually occurred (wav exists, no fallback, removed_sec > 0)."""
    records_path = cache_dir / "trimmed" / variant / "trim_records.jsonl"
    if not records_path.exists():
        return set()
    affected: set[str] = set()
    for rec in read_jsonl(records_path):
        if rec.get("wav_exists") is False:
            continue
        if bool(rec.get("fallback", False)):
            continue
        if float(rec.get("removed_sec", 0.0) or 0.0) > 0.0:
            key = str(rec.get("session_key") or "").strip()
            tid = str(rec.get("turn_id") or "").strip()
            if key and tid:
                affected.add(f"{key}::{tid}")
    return affected


def _collect_turn_features_from_trimmed_cache(
    engine: Any,
    subjects: list[dict[str, Any]],
    variant: str,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, int]:
    feat_root = cache_dir / "trimmed" / variant / "features"
    if not feat_root.exists():
        raise FileNotFoundError(f"Trimmed feature directory not found: {feat_root}")

    records: list[dict[str, Any]] = []
    ua_scaled_list: list[np.ndarray] = []
    ul_list: list[np.ndarray] = []
    y_true_list: list[np.ndarray] = []
    missing_npz_count = 0

    for subj in subjects:
        key = str(subj["session_key"])
        y_true = np.asarray(subj["y_true"], dtype=np.float32)
        seen_turns: set[str] = set()
        for row in subj["score_rows"]:
            tid = str(row.get("turn_id") or "").strip()
            if not tid or tid in seen_turns:
                continue
            seen_turns.add(tid)

            npz_path = feat_root / key / f"{tid}.npz"
            if not npz_path.exists():
                missing_npz_count += 1
                continue

            with np.load(npz_path) as npz:
                ua_raw = np.nan_to_num(
                    np.asarray(npz["u_a"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                ).reshape(1, -1)
                ul_raw = np.nan_to_num(
                    np.asarray(npz["u_l"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                ).reshape(-1)

            ua_scaled = np.nan_to_num(
                np.asarray(engine.scaler.transform(ua_raw), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )[0]
            records.append(
                {
                    "session_key": key,
                    "turn_id": tid,
                    "stage": row.get("stage", "unknown"),
                    "language": row.get("language", subj["language"]),
                    "y_true": {t: float(y_true[j]) for j, t in enumerate(OCEAN_COLS)},
                }
            )
            ua_scaled_list.append(ua_scaled)
            ul_list.append(ul_raw)
            y_true_list.append(y_true)

    if not records:
        raise RuntimeError(f"No valid NPZ features found under trimmed variant '{variant}'.")

    return (
        records,
        np.stack(ua_scaled_list, axis=0),
        np.stack(ul_list, axis=0),
        np.stack(y_true_list, axis=0),
        missing_npz_count,
    )


def _run_replay_for_variant(
    engine: Any,
    subjects: list[dict[str, Any]],
    variant: str,
    cache_dir: Path,
    filter_mode: str,
) -> Path:
    out_dir = cache_dir / f"replay_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    trim_manifest_path = cache_dir / "trimmed" / variant / f"{variant}_manifest.json"
    trim_manifest = read_json(trim_manifest_path) if trim_manifest_path.exists() else {}
    trim_summary = (
        trim_manifest.get("trim_summary", {}) if isinstance(trim_manifest.get("trim_summary"), dict) else {}
    )

    records, ua_scaled, ul, y_true, missing_npz_count = _collect_turn_features_from_trimmed_cache(
        engine=engine,
        subjects=subjects,
        variant=variant,
        cache_dir=cache_dir,
    )
    y_hat, y_a, y_l, alpha_t = engine._forward_pair(ua_scaled, ul)
    share_diag = engine._compute_share_diagnostics(ua_scaled, ul, alpha_t)

    pred_path = out_dir / "predictions.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            row_out = {
                **rec,
                "trim_variant": variant,
                "y_hat": {t: float(y_hat[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "y_a": {t: float(y_a[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "y_l": {t: float(y_l[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "alpha_t": {t: float(alpha_t[i, j]) for j, t in enumerate(OCEAN_COLS)},
            }
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    summary_payload = {
        "trim_variant": variant,
        "checkpoint_path": str(engine.ckpt_path),
        "checkpoint_sha256": engine.ckpt_sha256,
        "share_diagnostics": share_diag,
        "trim_summary": trim_summary,
    }
    save_json(out_dir / "summary.json", summary_payload)

    manifest = build_manifest(
        mode="inference_replay",
        n_subjects=len(subjects),
        n_turns_used=len(records),
        missing_npz_count=missing_npz_count,
        scaler_path=engine.scaler_path,
        scaler_sha256=engine.scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=filter_mode,
        trim_mode=variant,
        tail_guard_sec=trim_summary.get("tail_guard_sec"),
        fallback_count=int(trim_summary.get("fallback_count", 0)),
        extra={
            "variant_name": variant,
            "checkpoint_sha256": engine.ckpt_sha256,
            "z_max_abs": share_diag["z_max_abs"],
            "z_p99_abs": share_diag["z_p99_abs"],
            "mean_norm_a": share_diag["mean_norm_a"],
            "mean_norm_l": share_diag["mean_norm_l"],
            "artifacts": {
                "predictions_jsonl": str(pred_path),
                "summary_json": str(out_dir / "summary.json"),
            },
        },
    )
    write_manifest(out_dir / "manifest.json", manifest)
    return pred_path


def _load_subjects_with_guardrail(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    filter_mode = str(cfg["filter_mode"]).strip().lower()
    subjects = load_phase3_subjects(
        user_db_dir=cfg["user_db_dir"],
        filter_mode=filter_mode,
        user_keys=cfg["user_keys"],
        require_completed_questionnaire=bool(cfg["require_completed_questionnaire"]),
        require_complete_mirrornet=bool(cfg["require_complete_mirrornet"]),
    )
    if not subjects:
        raise RuntimeError(f"No valid Phase 3 subjects found (filter_mode={filter_mode}).")
    return subjects


# ==============================================================================
# 1. ON-DEMAND / PARITY REPLAY ENTRY
# ==============================================================================
def run_replay(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    cache_dir = resolve_repo_path(active_cfg["cache_dir"])
    eval_dir = resolve_repo_path(active_cfg["eval_dir"])
    setup_logger(eval_dir / "logs", "Eval_Phase3_replay")

    subjects = _load_subjects_with_guardrail(active_cfg)
    engine = _build_engine(active_cfg)

    outputs: dict[str, Path] = {}
    for variant in active_cfg["trim_variants"]:
        v = str(variant).strip().lower()
        outputs[v] = _run_replay_for_variant(
            engine=engine,
            subjects=subjects,
            variant=v,
            cache_dir=cache_dir,
            filter_mode=str(active_cfg["filter_mode"]),
        )
    print(f"[✓] Replay complete for variants: {list(outputs.keys())}")
    return outputs


# ==============================================================================
# 2. SECTION 4.3: GRANULARITY (Turn / Stage / Session, cumulative snapshot)
# ==============================================================================
def run_granularity(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "granularity"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_granularity")

    subjects = _load_subjects_with_guardrail(active_cfg)
    scaler_path = resolve_repo_path(active_cfg["ckpt_dir"]) / str(active_cfg["scaler_filename"])
    _, scaler_sha256 = verify_scaler_artifact(scaler_path, active_cfg.get("expected_scaler_sha256"))

    turn_records: list[dict[str, Any]] = []
    stage_records: list[dict[str, Any]] = []
    session_true: list[np.ndarray] = []
    session_pred: list[np.ndarray] = []
    icc_matrix_rows: list[list[float]] = []

    stage_order = ["stage_1", "stage_2", "stage_3", "stage_4"]
    for subj in subjects:
        y_true = np.asarray(subj["y_true"], dtype=np.float64)
        session_true.append(y_true)
        session_pred.append(np.asarray(subj["pred_mirrornet"], dtype=np.float64))

        by_stage: dict[str, list[np.ndarray]] = {}
        for r in subj["score_rows"]:
            pred_vec = extract_ocean_vector(r.get("predictions", {}).get("mirrornet")).astype(np.float64)
            stage_name = str(r.get("stage") or "unknown")
            by_stage.setdefault(stage_name, []).append(pred_vec)
            turn_records.append(
                {
                    "session_key": subj["session_key"],
                    "turn_id": r.get("turn_id"),
                    "stage": stage_name,
                    "mae": float(np.mean(np.abs(pred_vec - y_true))),
                    "signed_bias": float(np.mean(pred_vec - y_true)),
                }
            )

        subj_stage_maes: list[float] = []
        for st, vecs in by_stage.items():
            snap_vec = vecs[-1]
            stage_records.append(
                {
                    "session_key": subj["session_key"],
                    "stage": st,
                    "mae": float(np.mean(np.abs(snap_vec - y_true))),
                    "signed_bias": float(np.mean(snap_vec - y_true)),
                }
            )
        for st in stage_order:
            if st in by_stage:
                subj_stage_maes.append(float(np.mean(np.abs(by_stage[st][-1] - y_true))))
        if len(subj_stage_maes) == len(stage_order):
            icc_matrix_rows.append(subj_stage_maes)

    turn_df = pd.DataFrame(turn_records)
    stage_df = pd.DataFrame(stage_records)
    sess_true_mat = np.stack(session_true, axis=0)
    sess_pred_mat = np.stack(session_pred, axis=0)
    corr_5x5 = _compute_5x5_corr(sess_pred_mat, sess_true_mat)
    corr_5x5.to_csv(eval_dir / "phase3_session_5x5_corr_mirrornet.csv")

    summary_rows = [
        {
            "granularity": "turn_cumulative",
            "n_units": len(turn_df),
            "mae_mean": float(turn_df["mae"].mean()) if not turn_df.empty else float("nan"),
            "mae_sd": float(turn_df["mae"].std()) if not turn_df.empty else float("nan"),
            "signed_bias_mean": float(turn_df["signed_bias"].mean()) if not turn_df.empty else float("nan"),
            "icc3_1": float("nan"),
        },
        {
            "granularity": "stage_cumulative",
            "n_units": len(stage_df),
            "mae_mean": float(stage_df["mae"].mean()) if not stage_df.empty else float("nan"),
            "mae_sd": float(stage_df["mae"].std()) if not stage_df.empty else float("nan"),
            "signed_bias_mean": float(stage_df["signed_bias"].mean()) if not stage_df.empty else float("nan"),
            "icc3_1": _compute_icc3_1(np.array(icc_matrix_rows, dtype=np.float64)) if icc_matrix_rows else float("nan"),
        },
        {
            "granularity": "session_final_snapshot",
            "n_units": len(subjects),
            "mae_mean": float(np.mean(np.abs(sess_pred_mat - sess_true_mat))),
            "mae_sd": float(np.std(np.mean(np.abs(sess_pred_mat - sess_true_mat), axis=1))),
            "signed_bias_mean": float(np.mean(sess_pred_mat - sess_true_mat)),
            "icc3_1": float("nan"),
        },
    ]
    out_csv = save_dataframe(eval_dir / "phase3_granularity_summary.csv", pd.DataFrame(summary_rows))

    manifest = build_manifest(
        mode="eval_granularity",
        n_subjects=len(subjects),
        n_turns_used=len(turn_df),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_native_scores_jsonl",
        filter_mode=str(active_cfg["filter_mode"]),
        extra={"snapshot_basis": "cumulative_state_snapshot"},
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] Granularity evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 3. SECTION 4.4: CROSS-LINGUAL COMPARISON (en vs. zh, MirrorNet)
# ==============================================================================
def run_by_lang(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "by_lang"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_by_lang")

    subjects = _load_subjects_with_guardrail(active_cfg)
    scaler_path = resolve_repo_path(active_cfg["ckpt_dir"]) / str(active_cfg["scaler_filename"])
    _, scaler_sha256 = verify_scaler_artifact(scaler_path, active_cfg.get("expected_scaler_sha256"))

    rows_out: list[dict[str, Any]] = []
    for lang in ("en", "zh"):
        subset = [s for s in subjects if str(s.get("language") or "").lower().startswith(lang)]
        if not subset:
            continue
        y_true_mat = np.stack([s["y_true"] for s in subset], axis=0).astype(np.float64)
        y_pred_mat = np.stack([s["pred_mirrornet"] for s in subset], axis=0).astype(np.float64)
        alpha_mat = np.stack([s["alpha_final"] for s in subset], axis=0).astype(np.float64)

        per_trait = [_compute_trait_metrics(y_pred_mat[:, j], y_true_mat[:, j]) for j in range(len(OCEAN_COLS))]
        corr_5x5 = _compute_5x5_corr(y_pred_mat, y_true_mat)
        corr_5x5.to_csv(eval_dir / f"phase3_5x5_corr_{lang}_mirrornet.csv")

        rows_out.append(
            {
                "language": lang,
                "n_subjects": len(subset),
                "mae_mean": float(np.mean([m["mae"] for m in per_trait])),
                "signed_bias_mean": float(np.mean([m["signed_bias"] for m in per_trait])),
                "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in per_trait])),
                "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in per_trait])),
                "alpha_t_mean": float(np.mean(alpha_mat)),
            }
        )

    out_csv = save_dataframe(eval_dir / "phase3_by_lang_summary.csv", pd.DataFrame(rows_out))
    manifest = build_manifest(
        mode="eval_by_lang",
        n_subjects=len(subjects),
        n_turns_used=sum(int(s["n_scored_turns"]) for s in subjects),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_native_scores_jsonl",
        filter_mode=str(active_cfg["filter_mode"]),
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] By-language evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 4. SECTION 4.5: LOSO ROBUSTNESS & INFLUENCE (MirrorNet, full N retained)
# ==============================================================================
def run_loso(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "loso"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_loso")

    subjects = _load_subjects_with_guardrail(active_cfg)
    scaler_path = resolve_repo_path(active_cfg["ckpt_dir"]) / str(active_cfg["scaler_filename"])
    _, scaler_sha256 = verify_scaler_artifact(scaler_path, active_cfg.get("expected_scaler_sha256"))

    n = len(subjects)
    y_true_mat = np.stack([s["y_true"] for s in subjects], axis=0).astype(np.float64)
    y_pred_mat = np.stack([s["pred_mirrornet"] for s in subjects], axis=0).astype(np.float64)
    subj_mae = np.mean(np.abs(y_pred_mat - y_true_mat), axis=1)
    full_mae = float(np.mean(subj_mae))

    leave_one_maes: list[float] = []
    influence_rows: list[dict[str, Any]] = []
    for i, s in enumerate(subjects):
        mask = np.arange(n) != i
        loo_mae = float(np.mean(subj_mae[mask]))
        delta_i = float(loo_mae - full_mae)
        leave_one_maes.append(loo_mae)
        influence_rows.append(
            {
                "session_key": s["session_key"],
                "language": s["language"],
                "subject_mae": float(subj_mae[i]),
                "loo_mae": loo_mae,
                "delta_i": delta_i,
                "abs_delta_i": abs(delta_i),
            }
        )

    inf_df = pd.DataFrame(influence_rows).sort_values("abs_delta_i", ascending=False)
    save_dataframe(eval_dir / "phase3_loso_influence.csv", inf_df)

    loo_arr = np.asarray(leave_one_maes, dtype=np.float64)
    summary_df = pd.DataFrame(
        [
            {
                "n_subjects": n,
                "full_mae": full_mae,
                "loo_mean": float(np.mean(loo_arr)),
                "loo_sd": float(np.std(loo_arr)),
                "loo_min": float(np.min(loo_arr)),
                "loo_max": float(np.max(loo_arr)),
                "max_abs_delta": float(np.max(np.abs(loo_arr - full_mae))),
            }
        ]
    )
    out_csv = save_dataframe(eval_dir / "phase3_loso_summary.csv", summary_df)

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * n)), dpi=int(active_cfg["dpi"]))
    y_pos = np.arange(len(inf_df))
    ax.hlines(y=y_pos, xmin=0.0, xmax=inf_df["delta_i"].to_numpy())
    ax.plot(inf_df["delta_i"].to_numpy(), y_pos, "o")
    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    labels = [f"{r.session_key} ({r.language or 'na'})" for r in inf_df.itertuples()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Δ_i = LOO MAE - Full MAE")
    ax.set_title("LOSO Influence Plot (MirrorNet)")
    fig.tight_layout()
    fig.savefig(eval_dir / "phase3_loso_influence.png")
    plt.close(fig)

    manifest = build_manifest(
        mode="eval_loso",
        n_subjects=n,
        n_turns_used=sum(int(s["n_scored_turns"]) for s in subjects),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_native_scores_jsonl",
        filter_mode=str(active_cfg["filter_mode"]),
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] LOSO evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 5. SECTION 4.6: PAIRED BOUNDARY TRIMMING COMPARISON (Raw / Tail / HeadTail)
# ==============================================================================
def run_trim_eval(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    cache_dir = resolve_repo_path(active_cfg["cache_dir"])
    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "trim_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_trim")

    subjects = _load_subjects_with_guardrail(active_cfg)
    scaler_path = resolve_repo_path(active_cfg["ckpt_dir"]) / str(active_cfg["scaler_filename"])
    _, scaler_sha256 = verify_scaler_artifact(scaler_path, active_cfg.get("expected_scaler_sha256"))

    variants = ["raw", "tail_trimmed", "head_tail_trimmed"]
    variant_rows: dict[str, dict[str, dict[str, Any]]] = {}
    variant_manifests: dict[str, dict[str, Any]] = {}

    engine: Any | None = None
    for v in variants:
        replay_dir = cache_dir / f"replay_{v}"
        pred_path = replay_dir / "predictions.jsonl"
        manifest_path = replay_dir / "manifest.json"
        if (not pred_path.exists() or not manifest_path.exists()) and bool(
            active_cfg["run_replay_for_missing_variants"]
        ):
            if engine is None:
                engine = _build_engine(active_cfg)
            pred_path = _run_replay_for_variant(
                engine=engine,
                subjects=subjects,
                variant=v,
                cache_dir=cache_dir,
                filter_mode=str(active_cfg["filter_mode"]),
            )
        manifest = verify_manifest(
            manifest_path,
            expected_mode="inference_replay",
            expected_trim_mode=v,
            expected_n_subjects=len(subjects),
            expected_scaler_sha256=scaler_sha256,
            expected_filter_mode=str(active_cfg["filter_mode"]),
        )
        variant_manifests[v] = manifest
        rows = read_jsonl(pred_path)
        variant_rows[v] = {
            f"{r.get('session_key')}::{r.get('turn_id')}": r
            for r in rows
            if r.get("session_key") and r.get("turn_id")
        }

    common_keys = sorted(
        set(variant_rows["raw"].keys())
        & set(variant_rows["tail_trimmed"].keys())
        & set(variant_rows["head_tail_trimmed"].keys())
    )
    if not common_keys:
        raise RuntimeError(
            "No overlapping turns across raw, tail_trimmed, and head_tail_trimmed replay outputs."
        )

    tail_affected = _load_affected_turn_keys(cache_dir, "tail_trimmed")
    head_tail_affected = _load_affected_turn_keys(cache_dir, "head_tail_trimmed")

    tail_keys = [k for k in common_keys if k in tail_affected]
    head_tail_keys = [k for k in common_keys if k in head_tail_affected]

    scopes: list[tuple[str, list[str]]] = [("pooled", common_keys)]
    if tail_keys:
        scopes.append(("tail_affected_turns", tail_keys))
    if head_tail_keys:
        scopes.append(("head_tail_affected_turns", head_tail_keys))

    summary_rows: list[dict[str, Any]] = []
    for scope_name, selected_keys in scopes:
        raw_pred = np.array(
            [extract_ocean_vector(variant_rows["raw"][k].get("y_hat")) for k in selected_keys],
            dtype=np.float64,
        )
        raw_alpha = np.array(
            [extract_ocean_vector(variant_rows["raw"][k].get("alpha_t")) for k in selected_keys],
            dtype=np.float64,
        )
        for v in variants:
            y_true_mat = np.array(
                [extract_ocean_vector(variant_rows[v][k].get("y_true")) for k in selected_keys],
                dtype=np.float64,
            )
            y_pred_mat = np.array(
                [extract_ocean_vector(variant_rows[v][k].get("y_hat")) for k in selected_keys],
                dtype=np.float64,
            )
            alpha_mat = np.array(
                [extract_ocean_vector(variant_rows[v][k].get("alpha_t")) for k in selected_keys],
                dtype=np.float64,
            )

            per_trait = [
                _compute_trait_metrics(y_pred_mat[:, j], y_true_mat[:, j]) for j in range(len(OCEAN_COLS))
            ]

            summary_rows.append(
                {
                    "scope": scope_name,
                    "variant": v,
                    "n_turns": len(selected_keys),
                    "mae_mean": float(np.mean([m["mae"] for m in per_trait])),
                    "signed_bias_mean": float(np.mean([m["signed_bias"] for m in per_trait])),
                    "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in per_trait])),
                    "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in per_trait])),
                    "alpha_t_mean": float(np.mean(alpha_mat)),
                    "delta_mae_vs_raw": float(
                        np.mean(np.abs(y_pred_mat - y_true_mat)) - np.mean(np.abs(raw_pred - y_true_mat))
                    ),
                    "delta_alpha_vs_raw": float(np.mean(alpha_mat - raw_alpha)),
                    "fallback_count": int(variant_manifests[v].get("fallback_count", 0)),
                    "tail_guard_sec": variant_manifests[v].get("tail_guard_sec"),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = save_dataframe(eval_dir / "phase3_trim_paired_summary.csv", summary_df)

    pooled_df = summary_df[summary_df["scope"] == "pooled"]
    if not pooled_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=int(active_cfg["dpi"]))
        axes[0].bar(pooled_df["variant"], pooled_df["mae_mean"])
        axes[0].set_title("Paired Replay MAE (MirrorNet)")
        axes[0].set_ylabel("MAE")
        axes[1].bar(pooled_df["variant"], pooled_df["alpha_t_mean"])
        axes[1].set_title("Mean Gate Weight α_t")
        axes[1].set_ylabel("α_t")
        fig.tight_layout()
        fig.savefig(eval_dir / "phase3_trim_paired_comparison.png")
        plt.close(fig)

    manifest = build_manifest(
        mode="eval_trim_paired",
        n_subjects=len(subjects),
        n_turns_used=len(common_keys),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source=variant_manifests["raw"].get("xai_stats_source", "replay_manifest"),
        filter_mode=str(active_cfg["filter_mode"]),
        trim_mode="paired_raw_tail_head_tail",
        extra={
            "affected_turn_counts": {
                "pooled": len(common_keys),
                "tail_affected_turns": len(tail_keys),
                "head_tail_affected_turns": len(head_tail_keys),
            },
            "artifacts": {"summary_csv": str(out_csv)},
        },
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] Trim evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 6. SECTION 4.7.1: XAI SHARE DIAGNOSTICS (independent output + provenance)
# ==============================================================================
def run_xai_share(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    cache_dir = resolve_repo_path(active_cfg["cache_dir"])
    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "xai_share"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_xai_share")

    subjects = _load_subjects_with_guardrail(active_cfg)
    engine = _build_engine(active_cfg)

    replay_dir = cache_dir / "replay_raw"
    summary_path = replay_dir / "summary.json"
    if not summary_path.exists():
        _run_replay_for_variant(
            engine=engine,
            subjects=subjects,
            variant="raw",
            cache_dir=cache_dir,
            filter_mode=str(active_cfg["filter_mode"]),
        )

    summary_data = read_json(summary_path)
    share_diag = summary_data.get("share_diagnostics", {})
    per_trait = share_diag.get("per_trait", {})

    rows: list[dict[str, Any]] = []
    for trait in OCEAN_COLS:
        t_info = per_trait.get(trait, {})
        rows.append(
            {
                "trait": trait,
                "mean_alpha_t": float(t_info.get("mean_alpha_t", np.nan)),
                "acoustic_share_pct": float(t_info.get("acoustic_share_pct", np.nan)),
                "linguistic_share_pct": float(t_info.get("linguistic_share_pct", np.nan)),
            }
        )
    out_csv = save_dataframe(eval_dir / "phase3_xai_share_by_trait.csv", pd.DataFrame(rows))

    provenance_payload = {
        "input_clip": INPUT_CLIP_BOUNDARY,
        "xai_stats_source": engine.xai_stats_source,
        "scaler_path": str(engine.scaler_path),
        "scaler_sha256": engine.scaler_sha256,
        "z_max_abs": share_diag.get("z_max_abs"),
        "z_p99_abs": share_diag.get("z_p99_abs"),
        "mean_norm_a": share_diag.get("mean_norm_a"),
        "mean_norm_l": share_diag.get("mean_norm_l"),
        "overall": share_diag.get("overall", {}),
    }
    save_json(eval_dir / "phase3_xai_share_provenance.json", provenance_payload)

    manifest_raw = read_json(replay_dir / "manifest.json")
    manifest = build_manifest(
        mode="eval_xai_share",
        n_subjects=int(manifest_raw.get("n_subjects", len(subjects))),
        n_turns_used=int(manifest_raw.get("n_turns_used", 0)),
        missing_npz_count=int(manifest_raw.get("missing_npz_count", 0)),
        scaler_path=engine.scaler_path,
        scaler_sha256=engine.scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=str(active_cfg["filter_mode"]),
        extra={
            "z_max_abs": share_diag.get("z_max_abs"),
            "z_p99_abs": share_diag.get("z_p99_abs"),
            "mean_norm_a": share_diag.get("mean_norm_a"),
            "mean_norm_l": share_diag.get("mean_norm_l"),
            "artifacts": {"share_csv": str(out_csv)},
        },
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] XAI share evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 7. SECTION 4.7.2: END-TO-END ZEROING PERTURBATION (independent output)
# ==============================================================================
def run_xai_zeroing(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    cache_dir = resolve_repo_path(active_cfg["cache_dir"])
    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "xai_zeroing"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_xai_zeroing")

    subjects = _load_subjects_with_guardrail(active_cfg)
    engine = _build_engine(active_cfg)
    engine.run("zeroing")

    zero_dir = cache_dir / "zeroing"
    summary_data = read_json(zero_dir / "summary.json")
    z_summary = summary_data.get("zeroing_summary", {})

    rows: list[dict[str, Any]] = []
    for trait in OCEAN_COLS + ["overall"]:
        info = z_summary.get(trait, {})
        rows.append(
            {
                "trait": trait,
                "delta_y_acoustic": float(info.get("delta_y_acoustic", np.nan)),
                "delta_y_linguistic": float(info.get("delta_y_linguistic", np.nan)),
                "delta_mae": float(info.get("delta_mae", np.nan)),
                "delta_alpha_t": float(info.get("delta_alpha_t", np.nan)),
                "output_clip": "[0.0, 1.0]",
            }
        )
    out_csv = save_dataframe(eval_dir / "phase3_xai_zeroing_summary.csv", pd.DataFrame(rows))

    manifest_z = read_json(zero_dir / "manifest.json")
    manifest = build_manifest(
        mode="eval_xai_zeroing",
        n_subjects=int(manifest_z.get("n_subjects", len(subjects))),
        n_turns_used=int(manifest_z.get("n_turns_used", 0)),
        missing_npz_count=int(manifest_z.get("missing_npz_count", 0)),
        scaler_path=engine.scaler_path,
        scaler_sha256=engine.scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=str(active_cfg["filter_mode"]),
        extra={"artifacts": {"zeroing_csv": str(out_csv)}},
    )
    write_manifest(eval_dir / "manifest.json", manifest)
    print(f"[✓] XAI zeroing evaluation saved to: {out_csv}")
    return out_csv


def main(arg: str = "all") -> None:
    key = (arg or "all").strip().lower()
    dispatch = {
        "replay": run_replay,
        "trim": run_trim_eval,
        "granularity": run_granularity,
        "by_lang": run_by_lang,
        "loso": run_loso,
        "xai_share": run_xai_share,
        "xai_zeroing": run_xai_zeroing,
    }
    if key == "all":
        for fn in (
            run_granularity,
            run_by_lang,
            run_loso,
            run_xai_share,
            run_xai_zeroing,
            run_trim_eval,
        ):
            fn(CONFIG)
        return
    if key not in dispatch:
        raise ValueError(f"Unsupported evaluation step: {arg}")
    dispatch[key](CONFIG)


if __name__ == "__main__":
    main("replay")
