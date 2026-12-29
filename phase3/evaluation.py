from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from plot import (
    _save_by_lang_corr_plot,
    _save_granularity_plots,
    _save_loso_influence_plot,
    _save_replay_plots,
    _save_trim_plots,
    _save_xai_share_comparison_plot,
    _save_xai_zeroing_comparison_plot,
)
from utils import (
    DEFAULT_PHASE1_CKPT_DIR,
    DEFAULT_PHASE1_EVAL_DIR,
    DEFAULT_PHASE3_CACHE_DIR,
    DEFAULT_PHASE3_EVAL_DIR,
    DEFAULT_USER_DB_DIR,
    INPUT_CLIP_BOUNDARY,
    OCEAN_COLS,
    REPO_ROOT,
    _compute_5x5_corr,
    _compute_icc3_1,
    _compute_trait_metrics,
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
# HARDCODED CONFIGURATION (Phase 3 offline evaluation)
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "ckpt_dir": DEFAULT_PHASE1_CKPT_DIR,
    "cache_dir": DEFAULT_PHASE3_CACHE_DIR,
    "eval_dir": DEFAULT_PHASE3_EVAL_DIR,
    "phase1_summary_csv": DEFAULT_PHASE1_EVAL_DIR / "phase1_summary_metrics.csv",
    "phase1_full_eval_json": DEFAULT_PHASE1_EVAL_DIR / "phase1_full_evaluation.json",
    "filter_mode": "all",  # [all, include, exclude]
    "user_keys": [],
    "require_completed_questionnaire": True,
    "require_completed_user_status": True,
    "require_complete_mirrornet": True,
    "scaler_filename": "acoustic_scaler.joblib",
    "expected_scaler_sha256": None,
    "ckpt_filename": "mirrornet.pt",
    "model_names": [
        "unimodal_acoustic_lgbm",
        "unimodal_linguistic_lgbm",
        "decision_late_fusion",
        "early_concat_xgb",
        "bottleneck_mlp",
        "mirrornet",
    ],
    "trim_variants": ["raw", "tail_trimmed", "head_tail_trimmed"],
    "run_replay_for_missing_variants": True,
    "force_replay": True,
    "dpi": 200,
}


def _normalize_stage_key(raw_stage: Any) -> str:
    text = str(raw_stage or "unknown").strip().lower()
    m = re.search(r"stage[_\s-]*([1-4])\b", text)
    if m:
        return f"stage_{m.group(1)}"
    return text or "unknown"


def _weighted_slice_mean(
    ua_raw: np.ndarray,
    ul_raw: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    w_sum = float(np.sum(w))
    mean_a = np.sum(ua_raw.astype(np.float64) * w[:, None], axis=0) / w_sum
    mean_l = np.sum(ul_raw.astype(np.float64) * w[:, None], axis=0) / w_sum
    return mean_a.astype(np.float32), mean_l.astype(np.float32)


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
        "require_completed_user_status": cfg.get("require_completed_user_status", True),
        "require_complete_mirrornet": cfg["require_complete_mirrornet"],
        "scaler_filename": cfg["scaler_filename"],
        "expected_scaler_sha256": cfg.get("expected_scaler_sha256"),
        "ckpt_filename": cfg["ckpt_filename"],
    }
    return InferenceEngine(engine_cfg)


def _load_affected_turn_keys(cache_dir: Path, variant: str) -> set[str]:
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


def _run_trimmed_variant_replay(
    engine: Any,
    variant: str,
    cache_dir: Path,
    filter_mode: str,
) -> Path:
    trim_dir = cache_dir / "trimmed" / variant
    feat_root = trim_dir / "features"
    if not feat_root.exists():
        raise FileNotFoundError(f"Trimmed feature directory not found: {feat_root}")
    trim_manifest_path = trim_dir / f"{variant}_manifest.json"
    trim_manifest = read_json(trim_manifest_path) if trim_manifest_path.exists() else {}
    trim_summary = (
        trim_manifest.get("trim_summary", {}) if isinstance(trim_manifest.get("trim_summary"), dict) else {}
    )
    return engine.run(
        "replay_variant",
        feature_subdir="features",
        feature_root_override=feat_root,
        variant_name=variant,
        trim_meta=trim_summary,
    )


def _load_subjects_with_guardrail(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    filter_mode = str(cfg["filter_mode"]).strip().lower()
    subjects = load_phase3_subjects(
        user_db_dir=cfg["user_db_dir"],
        filter_mode=filter_mode,
        user_keys=cfg["user_keys"],
        require_completed_questionnaire=bool(cfg["require_completed_questionnaire"]),
        require_completed_user_status=bool(cfg.get("require_completed_user_status", True)),
        require_complete_mirrornet=bool(cfg["require_complete_mirrornet"]),
    )
    if not subjects:
        raise RuntimeError(f"No valid Phase 3 subjects found (filter_mode={filter_mode}).")
    return subjects


def _extract_session_final_predictions(
    subjects: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    model_names: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    by_session: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = str(r.get("session_key") or "").strip()
        if key:
            by_session.setdefault(key, []).append(r)

    subj_order = [str(s["session_key"]) for s in subjects if str(s["session_key"]) in by_session]
    if not subj_order:
        raise RuntimeError("No overlapping subjects between load_phase3_subjects and replay predictions.")

    valid_model_keys: list[str] = []
    for mk in model_names:
        if all(
            any(isinstance(r.get("predictions"), dict) and mk in r["predictions"] for r in by_session[key])
            for key in subj_order
        ):
            valid_model_keys.append(mk)

    subj_map = {str(s["session_key"]): s for s in subjects}
    y_true_list: list[np.ndarray] = []
    preds_by_model: dict[str, list[np.ndarray]] = {mk: [] for mk in valid_model_keys}

    for key in subj_order:
        subj = subj_map[key]
        final_row = by_session[key][-1]
        y_true_list.append(np.asarray(subj["y_true"], dtype=np.float64))
        for mk in valid_model_keys:
            vec = extract_ocean_vector(final_row.get("predictions", {}).get(mk)).astype(np.float64)
            preds_by_model[mk].append(vec)

    y_true_mat = np.stack(y_true_list, axis=0)
    preds_out = {mk: np.stack(preds_by_model[mk], axis=0) for mk in valid_model_keys}
    return y_true_mat, preds_out


# ==============================================================================
# 1. SECTION 4.1: 6-MODEL OFFLINE REPLAY & PHASE 1 CROSS-COMPARISON
# ==============================================================================
def run_replay(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    cache_dir = resolve_repo_path(active_cfg["cache_dir"])
    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "replay_all_models"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_replay_all_models")

    subjects = _load_subjects_with_guardrail(active_cfg)
    engine = _build_engine(active_cfg)

    replay_dir = cache_dir / "replay_all_models"
    pred_path = replay_dir / "predictions.jsonl"
    manifest_path = replay_dir / "manifest.json"
    if bool(active_cfg.get("force_replay", True)) or (not pred_path.exists() or not manifest_path.exists()):
        pred_path = engine.run("replay", feature_subdir="features")

    manifest_r = verify_manifest(
        manifest_path,
        expected_mode="inference_replay",
        expected_n_subjects=len(subjects),
        expected_scaler_sha256=engine.scaler_sha256,
        expected_filter_mode=str(active_cfg["filter_mode"]),
    )

    rows = read_jsonl(pred_path)
    if not rows:
        raise RuntimeError(f"No replay predictions found in {pred_path}")

    model_names = list(active_cfg["model_names"])
    y_true_sess, preds_sess_by_model = _extract_session_final_predictions(
        subjects=subjects,
        rows=rows,
        model_names=model_names,
    )

    summary_rows: list[dict[str, Any]] = []
    per_trait_rows: list[dict[str, Any]] = []
    for mk, y_pred_sess in preds_sess_by_model.items():
        per_trait = [
            _compute_trait_metrics(y_pred_sess[:, j], y_true_sess[:, j]) for j in range(len(OCEAN_COLS))
        ]
        for j, trait in enumerate(OCEAN_COLS):
            m = per_trait[j]
            per_trait_rows.append(
                {
                    "model_key": mk,
                    "trait": trait,
                    "aggregation": "cumulative_features_session_final",
                    "n_subjects": int(y_true_sess.shape[0]),
                    "n_turns_source": len(rows),
                    "mae": m["mae"],
                    "signed_bias": m["signed_bias"],
                    "pred_std": m["pred_std"],
                    "true_std": m["true_std"],
                    "std_ratio": m["std_ratio"],
                    "pearson_r": m["pearson_r"],
                }
            )
        summary_rows.append(
            {
                "model_key": mk,
                "aggregation": "cumulative_features_session_final",
                "n_subjects": int(y_true_sess.shape[0]),
                "n_turns_source": len(rows),
                "mae_mean": float(np.mean([m["mae"] for m in per_trait])),
                "signed_bias_mean": float(np.mean([m["signed_bias"] for m in per_trait])),
                "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in per_trait])),
                "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in per_trait])),
                "pred_std_mean": float(np.mean([m["pred_std"] for m in per_trait])),
                "true_std_mean": float(np.mean([m["true_std"] for m in per_trait])),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    per_trait_df = pd.DataFrame(per_trait_rows)
    out_csv = save_dataframe(eval_dir / "phase3_replay_all_models_summary.csv", summary_df)
    per_trait_csv = save_dataframe(eval_dir / "phase3_replay_per_trait_metrics.csv", per_trait_df)

    merged_df: pd.DataFrame | None = None
    p1_csv = resolve_repo_path(active_cfg["phase1_summary_csv"])
    if p1_csv.exists():
        p1_df = pd.read_csv(p1_csv)
        rename_map = {
            "test_mae": "p1_test_mae",
            "test_signed_bias": "p1_test_signed_bias",
            "test_std_ratio": "p1_test_std_ratio",
            "test_pearson_r": "p1_test_pearson_r",
        }
        keep_cols = ["model_key"] + [c for c in rename_map if c in p1_df.columns]
        merged_df = summary_df.merge(p1_df[keep_cols].rename(columns=rename_map), on="model_key", how="left")
        if "p1_test_mae" in merged_df.columns:
            merged_df["delta_mae_p3_minus_p1"] = merged_df["mae_mean"] - merged_df["p1_test_mae"]
        if "p1_test_pearson_r" in merged_df.columns:
            merged_df["delta_r_p3_minus_p1"] = merged_df["pearson_r_mean"] - merged_df["p1_test_pearson_r"]
        save_dataframe(eval_dir / "phase3_replay_vs_phase1.csv", merged_df)

    plot_artifacts = _save_replay_plots(
        eval_dir=eval_dir,
        model_names=model_names,
        per_trait_df=per_trait_df,
        comp_df=merged_df,
        dpi=int(active_cfg["dpi"]),
    )

    manifest = build_manifest(
        mode="eval_replay_all_models",
        n_subjects=int(y_true_sess.shape[0]),
        n_turns_used=int(manifest_r.get("n_turns_used", len(rows))),
        missing_npz_count=int(manifest_r.get("missing_npz_count", 0)),
        scaler_path=engine.scaler_path,
        scaler_sha256=engine.scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=str(active_cfg["filter_mode"]),
        extra={
            "aggregation": "cumulative_features_session_final",
            "artifacts": {
                "summary_csv": str(out_csv),
                "per_trait_csv": str(per_trait_csv),
                **plot_artifacts,
            },
        },
    )
    write_manifest(eval_dir / "manifest_replay_all_models.json", manifest)
    print(f"[✓] 6-model cumulative replay evaluation saved to: {out_csv}")
    return out_csv


# ==============================================================================
# 2. SECTION 4.3: GRANULARITY + STAGE-WISE XAI & ZEROING DIAGNOSTICS
# ==============================================================================
def run_granularity(cfg: dict[str, Any] | None = None) -> Path:
    active_cfg = dict(CONFIG)
    if cfg:
        active_cfg.update(cfg)

    eval_dir = resolve_repo_path(active_cfg["eval_dir"]) / "granularity"
    eval_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(eval_dir / "logs", "Eval_Phase3_granularity")

    subjects = _load_subjects_with_guardrail(active_cfg)
    engine = _build_engine(active_cfg)
    scaler_path = engine.scaler_path
    scaler_sha256 = engine.scaler_sha256

    records, ua_raw, ul_raw, _y_true_turns, missing_npz_count = engine._collect_turn_features(
        subjects,
        feature_subdir="features",
    )

    stage_order = ["stage_1", "stage_2", "stage_3", "stage_4"]
    subj_map = {str(s["session_key"]): s for s in subjects}

    turn_indices_by_subj: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        turn_indices_by_subj.setdefault(str(rec["session_key"]), []).append(i)

    # 1. raw_turn
    ua_turn_scaled = np.asarray(engine.scaler.transform(ua_raw), dtype=np.float32)
    y_hat_turn, _, _, _ = engine._forward_pair(ua_turn_scaled, ul_raw)
    turn_true_mat = np.array(
        [[rec["y_true"][t] for t in OCEAN_COLS] for rec in records],
        dtype=np.float64,
    )
    raw_turn_metrics = [
        _compute_trait_metrics(y_hat_turn[:, j], turn_true_mat[:, j]) for j in range(len(OCEAN_COLS))
    ]

    # 2. raw_stage (+ native alpha_t, norm diagnostics & zeroing perturbation)
    raw_stage_rows: list[dict[str, Any]] = []
    raw_stage_pred_list: list[np.ndarray] = []
    raw_stage_true_list: list[np.ndarray] = []
    raw_mae_icc_rows: list[list[float]] = []
    pred_icc_by_trait_rows: dict[str, list[list[float]]] = {t: [] for t in OCEAN_COLS}

    for key, idxs in turn_indices_by_subj.items():
        y_true = np.asarray(subj_map[key]["y_true"], dtype=np.float64)
        by_stage: dict[str, list[int]] = {}
        for idx in idxs:
            st_norm = _normalize_stage_key(records[idx].get("stage"))
            by_stage.setdefault(st_norm, []).append(idx)

        stage_slice_a: list[np.ndarray] = []
        stage_slice_l: list[np.ndarray] = []
        stage_keys_present: list[str] = []
        for st_norm, st_idxs in by_stage.items():
            w_arr = np.array([records[i]["turn_weight_sec"] for i in st_idxs], dtype=np.float64)
            ma, ml = _weighted_slice_mean(ua_raw[st_idxs], ul_raw[st_idxs], w_arr)
            stage_slice_a.append(ma)
            stage_slice_l.append(ml)
            stage_keys_present.append(st_norm)

        sa_scaled = np.asarray(engine.scaler.transform(np.stack(stage_slice_a, axis=0)), dtype=np.float32)
        sl_arr = np.stack(stage_slice_l, axis=0)
        sy_hat, ya_base, yl_base, s_alpha = engine._forward_pair(sa_scaled, sl_arr)

        y_true_slices = np.broadcast_to(y_true[None, :], sy_hat.shape).astype(np.float64)
        base_mae_slices = np.mean(np.abs(sy_hat.astype(np.float64) - y_true_slices), axis=1)

        zeros_a = np.zeros_like(sa_scaled)
        hat_no_a, ya_no_a, _, alpha_no_a = engine._forward_pair(zeros_a, sl_arr)
        mae_no_a = np.mean(np.abs(hat_no_a.astype(np.float64) - y_true_slices), axis=1)

        zeros_l = np.zeros_like(sl_arr)
        hat_no_l, _, yl_no_l, alpha_no_l = engine._forward_pair(sa_scaled, zeros_l)
        mae_no_l = np.mean(np.abs(hat_no_l.astype(np.float64) - y_true_slices), axis=1)

        norm_a_arr = np.sum(sa_scaled ** 2, axis=1) / float(max(sa_scaled.shape[1], 1))
        if engine.xai_stats is not None:
            ul_mean = engine.xai_stats["u_l_mean"]
            ul_std = engine.xai_stats["u_l_std"]
            ul_z = (sl_arr - ul_mean) / (ul_std + engine.eps)
            norm_l_arr = np.sum(ul_z ** 2, axis=1) / float(max(ul_z.shape[1], 1))
        else:
            norm_l_arr = np.sum(sl_arr ** 2, axis=1) / float(max(sl_arr.shape[1], 1))

        stage_mae_by_key: dict[str, float] = {}
        stage_pred_by_key: dict[str, np.ndarray] = {}
        for k_i, st_norm in enumerate(stage_keys_present):
            pred_vec = sy_hat[k_i].astype(np.float64)
            alpha_vec = s_alpha[k_i].astype(np.float64)
            raw_stage_pred_list.append(pred_vec)
            raw_stage_true_list.append(y_true)
            mae_val = float(np.mean(np.abs(pred_vec - y_true)))
            stage_mae_by_key[st_norm] = mae_val
            stage_pred_by_key[st_norm] = pred_vec

            d_ya_vec = ya_no_a[k_i].astype(np.float64) - ya_base[k_i].astype(np.float64)
            d_yl_vec = yl_no_l[k_i].astype(np.float64) - yl_base[k_i].astype(np.float64)
            d_mae_a = float(mae_no_a[k_i] - base_mae_slices[k_i])
            d_mae_l = float(mae_no_l[k_i] - base_mae_slices[k_i])
            d_mae = float(0.5 * (d_mae_a + d_mae_l))
            d_alpha_a = alpha_no_a[k_i].astype(np.float64) - alpha_vec
            d_alpha_l = alpha_no_l[k_i].astype(np.float64) - alpha_vec
            d_alpha = float(np.mean(0.5 * (d_alpha_a + d_alpha_l)))

            row_dict: dict[str, Any] = {
                "session_key": key,
                "stage": st_norm,
                "n_turns": len(by_stage[st_norm]),
                "mae": mae_val,
                "signed_bias": float(np.mean(pred_vec - y_true)),
                "norm_a": float(norm_a_arr[k_i]),
                "norm_l": float(norm_l_arr[k_i]),
                "alpha_mean": float(np.mean(alpha_vec)),
                "delta_y_acoustic": float(np.mean(d_ya_vec)),
                "delta_y_linguistic": float(np.mean(d_yl_vec)),
                "delta_mae_acoustic_zero": d_mae_a,
                "delta_mae_linguistic_zero": d_mae_l,
                "delta_mae": d_mae,
                "delta_alpha_t": d_alpha,
            }
            for j, trait in enumerate(OCEAN_COLS):
                row_dict[f"pred_{trait}"] = float(pred_vec[j])
                row_dict[f"alpha_{trait}"] = float(alpha_vec[j])
                row_dict[f"delta_ya_{trait}"] = float(d_ya_vec[j])
                row_dict[f"delta_yl_{trait}"] = float(d_yl_vec[j])
            raw_stage_rows.append(row_dict)

        if all(st in stage_mae_by_key for st in stage_order):
            raw_mae_icc_rows.append([stage_mae_by_key[st] for st in stage_order])
            for j, trait in enumerate(OCEAN_COLS):
                pred_icc_by_trait_rows[trait].append([stage_pred_by_key[st][j] for st in stage_order])

    raw_stage_df = pd.DataFrame(raw_stage_rows)
    stage_detail_csv = save_dataframe(eval_dir / "phase3_granularity_raw_stage_detail.csv", raw_stage_df)

    stage_xai_rows: list[dict[str, Any]] = []
    if not raw_stage_df.empty:
        for st_norm in stage_order:
            sub = raw_stage_df[raw_stage_df["stage"] == st_norm]
            if sub.empty:
                continue
            rec_xai: dict[str, Any] = {
                "stage": st_norm,
                "n_slices": int(len(sub)),
                "mae_mean": float(sub["mae"].mean()),
                "mae_sd": float(sub["mae"].std()),
                "norm_a_mean": float(sub["norm_a"].mean()),
                "norm_a_median": float(sub["norm_a"].median()),
                "norm_l_mean": float(sub["norm_l"].mean()),
                "alpha_mean": float(sub["alpha_mean"].mean()),
                "delta_y_acoustic": float(sub["delta_y_acoustic"].mean()),
                "delta_y_linguistic": float(sub["delta_y_linguistic"].mean()),
                "delta_mae_acoustic_zero": float(sub["delta_mae_acoustic_zero"].mean()),
                "delta_mae_linguistic_zero": float(sub["delta_mae_linguistic_zero"].mean()),
                "delta_mae": float(sub["delta_mae"].mean()),
                "delta_alpha_t": float(sub["delta_alpha_t"].mean()),
            }
            for trait in OCEAN_COLS:
                col = f"alpha_{trait}"
                rec_xai[f"{col}_mean"] = float(sub[col].mean())
                rec_xai[f"{col}_sd"] = float(sub[col].std())
                rec_xai[f"delta_ya_{trait}"] = float(sub[f"delta_ya_{trait}"].mean())
                rec_xai[f"delta_yl_{trait}"] = float(sub[f"delta_yl_{trait}"].mean())
            stage_xai_rows.append(rec_xai)
    stage_xai_df = pd.DataFrame(stage_xai_rows)
    stage_xai_csv = save_dataframe(eval_dir / "phase3_granularity_stage_xai.csv", stage_xai_df)

    raw_stage_pred_mat = np.stack(raw_stage_pred_list, axis=0)
    raw_stage_true_mat = np.stack(raw_stage_true_list, axis=0)
    raw_stage_metrics = [
        _compute_trait_metrics(raw_stage_pred_mat[:, j], raw_stage_true_mat[:, j])
        for j in range(len(OCEAN_COLS))
    ]

    mae_icc_val = (
        _compute_icc3_1(np.array(raw_mae_icc_rows, dtype=np.float64)) if raw_mae_icc_rows else float("nan")
    )
    pred_icc_by_trait: dict[str, float] = {
        trait: (
            _compute_icc3_1(np.array(pred_icc_by_trait_rows[trait], dtype=np.float64))
            if pred_icc_by_trait_rows[trait]
            else float("nan")
        )
        for trait in OCEAN_COLS
    }
    pred_icc_vals = [v for v in pred_icc_by_trait.values() if np.isfinite(v)]
    pred_icc_mean = float(np.mean(pred_icc_vals)) if pred_icc_vals else float("nan")

    # 3. raw_session
    sess_order = [str(s["session_key"]) for s in subjects if str(s["session_key"]) in turn_indices_by_subj]
    sess_slice_a: list[np.ndarray] = []
    sess_slice_l: list[np.ndarray] = []
    sess_true_raw_list: list[np.ndarray] = []
    for key in sess_order:
        idxs = turn_indices_by_subj[key]
        w_arr = np.array([records[i]["turn_weight_sec"] for i in idxs], dtype=np.float64)
        ma, ml = _weighted_slice_mean(ua_raw[idxs], ul_raw[idxs], w_arr)
        sess_slice_a.append(ma)
        sess_slice_l.append(ml)
        sess_true_raw_list.append(np.asarray(subj_map[key]["y_true"], dtype=np.float64))

    sess_a_scaled = np.asarray(engine.scaler.transform(np.stack(sess_slice_a, axis=0)), dtype=np.float32)
    sess_l_arr = np.stack(sess_slice_l, axis=0)
    y_hat_sess_raw, _, _, _ = engine._forward_pair(sess_a_scaled, sess_l_arr)
    sess_true_raw_mat = np.stack(sess_true_raw_list, axis=0)
    raw_sess_metrics = [
        _compute_trait_metrics(y_hat_sess_raw[:, j], sess_true_raw_mat[:, j])
        for j in range(len(OCEAN_COLS))
    ]
    corr_5x5_session = _compute_5x5_corr(y_hat_sess_raw.astype(np.float64), sess_true_raw_mat)
    corr_5x5_csv = eval_dir / "phase3_session_5x5_corr_raw_slice_mirrornet.csv"
    corr_5x5_session.to_csv(corr_5x5_csv)

    icc_trait_cols = {f"pred_icc3_1_{t}": pred_icc_by_trait[t] for t in OCEAN_COLS}
    nan_trait_cols = {f"pred_icc3_1_{t}": float("nan") for t in OCEAN_COLS}

    summary_rows = [
        {
            "granularity": "raw_turn",
            "n_units": len(records),
            "mae_mean": float(np.mean([m["mae"] for m in raw_turn_metrics])),
            "mae_sd": float(np.std(np.mean(np.abs(y_hat_turn - turn_true_mat), axis=1))),
            "signed_bias_mean": float(np.mean([m["signed_bias"] for m in raw_turn_metrics])),
            "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in raw_turn_metrics])),
            "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in raw_turn_metrics])),
            "pred_icc3_1_mean": float("nan"),
            **nan_trait_cols,
            "mae_icc3_1": float("nan"),
        },
        {
            "granularity": "raw_stage",
            "n_units": len(raw_stage_df),
            "mae_mean": float(np.mean([m["mae"] for m in raw_stage_metrics])),
            "mae_sd": float(raw_stage_df["mae"].std()) if not raw_stage_df.empty else float("nan"),
            "signed_bias_mean": float(np.mean([m["signed_bias"] for m in raw_stage_metrics])),
            "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in raw_stage_metrics])),
            "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in raw_stage_metrics])),
            "pred_icc3_1_mean": pred_icc_mean,
            **icc_trait_cols,
            "mae_icc3_1": mae_icc_val,
        },
        {
            "granularity": "raw_session",
            "n_units": len(sess_order),
            "mae_mean": float(np.mean([m["mae"] for m in raw_sess_metrics])),
            "mae_sd": float(np.std(np.mean(np.abs(y_hat_sess_raw - sess_true_raw_mat), axis=1))),
            "signed_bias_mean": float(np.mean([m["signed_bias"] for m in raw_sess_metrics])),
            "pearson_r_mean": float(np.nanmean([m["pearson_r"] for m in raw_sess_metrics])),
            "std_ratio_mean": float(np.nanmean([m["std_ratio"] for m in raw_sess_metrics])),
            "pred_icc3_1_mean": float("nan"),
            **nan_trait_cols,
            "mae_icc3_1": float("nan"),
        },
    ]
    out_csv = save_dataframe(eval_dir / "phase3_granularity_summary.csv", pd.DataFrame(summary_rows))

    plot_artifacts = _save_granularity_plots(
        eval_dir=eval_dir,
        summary_rows=summary_rows,
        corr_5x5_session=corr_5x5_session,
        raw_stage_df=raw_stage_df,
        stage_order=stage_order,
        pred_icc_mean=pred_icc_mean,
        mae_icc_val=mae_icc_val,
        dpi=int(active_cfg["dpi"]),
    )

    manifest = build_manifest(
        mode="eval_granularity",
        n_subjects=len(subjects),
        n_turns_used=len(records),
        missing_npz_count=missing_npz_count,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=str(active_cfg["filter_mode"]),
        extra={
            "snapshot_basis": "independent_raw_slice",
            "artifacts": {
                "summary_csv": str(out_csv),
                "raw_stage_detail_csv": str(stage_detail_csv),
                "stage_xai_csv": str(stage_xai_csv),
                "session_5x5_raw_csv": str(corr_5x5_csv),
                "granularity_errorbar_png": plot_artifacts["granularity_errorbar_png"],
                "stage_distribution_png": plot_artifacts["stage_distribution_png"],
                "stage_xai_png": plot_artifacts["stage_xai_png"],
                "stage_zeroing_png": plot_artifacts.get("stage_zeroing_png", ""),
                "session_5x5_raw_png": plot_artifacts["session_5x5_raw_png"],
            },
        },
    )
    write_manifest(eval_dir / "manifest_granularity.json", manifest)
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
    corr_by_lang: dict[str, tuple[int, pd.DataFrame]] = {}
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
        corr_by_lang[lang] = (len(subset), corr_5x5)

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
    plot_path = _save_by_lang_corr_plot(eval_dir, corr_by_lang, dpi=int(active_cfg["dpi"]))
    manifest = build_manifest(
        mode="eval_by_lang",
        n_subjects=len(subjects),
        n_turns_used=sum(int(s["n_scored_turns"]) for s in subjects),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_native_scores_jsonl",
        filter_mode=str(active_cfg["filter_mode"]),
        extra={"artifacts": {"summary_csv": str(out_csv), **({"by_lang_5x5_png": plot_path} if plot_path else {})}},
    )
    write_manifest(eval_dir / "manifest_by_lang.json", manifest)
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

    inf_png = _save_loso_influence_plot(eval_dir, inf_df, n_subjects=n, dpi=int(active_cfg["dpi"]))
    inf_csv = eval_dir / "phase3_loso_influence.csv"

    manifest = build_manifest(
        mode="eval_loso",
        n_subjects=n,
        n_turns_used=sum(int(s["n_scored_turns"]) for s in subjects),
        missing_npz_count=0,
        scaler_path=scaler_path,
        scaler_sha256=scaler_sha256,
        xai_stats_source="phase2_native_scores_jsonl",
        filter_mode=str(active_cfg["filter_mode"]),
        extra={
            "artifacts": {
                "summary_csv": str(out_csv),
                "influence_csv": str(inf_csv),
                "influence_png": str(inf_png),
            }
        },
    )
    write_manifest(eval_dir / "manifest_loso.json", manifest)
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
            pred_path = _run_trimmed_variant_replay(
                engine=engine,
                variant=v,
                cache_dir=cache_dir,
                filter_mode=str(active_cfg["filter_mode"]),
            )
        manifest = verify_manifest(
            manifest_path,
            expected_mode="inference_replay_variant",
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

    trim_plots = _save_trim_plots(eval_dir, summary_df, dpi=int(active_cfg["dpi"]))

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
            "artifacts": {
                "summary_csv": str(out_csv),
                **trim_plots,
            },
        },
    )
    write_manifest(eval_dir / "manifest_trim_eval.json", manifest)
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

    replay_dir = cache_dir / "replay_all_models"
    summary_path = replay_dir / "summary.json"
    if not summary_path.exists():
        engine.run("replay", feature_subdir="features")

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

    comp_rows: list[dict[str, Any]] = []
    artifacts_extra: dict[str, str] = {"share_csv": str(out_csv)}
    p1_json_path = resolve_repo_path(active_cfg["phase1_full_eval_json"])
    if p1_json_path.exists():
        p1_xai = read_json(p1_json_path).get("mirrornet", {}).get("forward_xai_test", {})
        for r in rows:
            trait = r["trait"]
            p1_t = p1_xai.get(trait, {})
            p1_a = float(p1_t.get("acoustic_share_pct", np.nan))
            p3_a = float(r["acoustic_share_pct"])
            p1_l = float(p1_t.get("linguistic_share_pct", np.nan))
            p3_l = float(r["linguistic_share_pct"])
            comp_rows.append(
                {
                    "trait": trait,
                    "p1_mean_alpha_t": float(p1_t.get("mean_alpha_t", np.nan)),
                    "p3_mean_alpha_t": float(r["mean_alpha_t"]),
                    "p1_acoustic_share_pct": p1_a,
                    "p3_acoustic_share_pct": p3_a,
                    "delta_acoustic_share_pp": p3_a - p1_a,
                    "p1_linguistic_share_pct": p1_l,
                    "p3_linguistic_share_pct": p3_l,
                    "delta_linguistic_share_pp": p3_l - p1_l,
                }
            )
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows)
            comp_csv = save_dataframe(eval_dir / "phase3_xai_share_vs_phase1.csv", comp_df)
            artifacts_extra["vs_phase1_csv"] = str(comp_csv)
            plot_png = _save_xai_share_comparison_plot(eval_dir, comp_df, dpi=int(active_cfg["dpi"]))
            if plot_png:
                artifacts_extra["vs_phase1_png"] = plot_png

    manifest_r = read_json(replay_dir / "manifest.json")
    provenance_payload = {
        "input_clip": INPUT_CLIP_BOUNDARY,
        "xai_stats_source": engine.xai_stats_source,
        "scaler_path": str(engine.scaler_path),
        "scaler_sha256": engine.scaler_sha256,
        "n_subjects": int(manifest_r.get("n_subjects", len(subjects))),
        "n_turns_used": int(manifest_r.get("n_turns_used", 0)),
        "missing_npz_count": int(manifest_r.get("missing_npz_count", 0)),
        "z_max_abs": share_diag.get("z_max_abs"),
        "z_p99_abs": share_diag.get("z_p99_abs"),
        "mean_norm_a": share_diag.get("mean_norm_a"),
        "mean_norm_l": share_diag.get("mean_norm_l"),
        "overall": share_diag.get("overall", {}),
    }
    save_json(eval_dir / "phase3_xai_share_provenance.json", provenance_payload)

    manifest = build_manifest(
        mode="eval_xai_share",
        n_subjects=int(manifest_r.get("n_subjects", len(subjects))),
        n_turns_used=int(manifest_r.get("n_turns_used", 0)),
        missing_npz_count=int(manifest_r.get("missing_npz_count", 0)),
        scaler_path=engine.scaler_path,
        scaler_sha256=engine.scaler_sha256,
        xai_stats_source=engine.xai_stats_source,
        filter_mode=str(active_cfg["filter_mode"]),
        extra={
            "z_max_abs": share_diag.get("z_max_abs"),
            "z_p99_abs": share_diag.get("z_p99_abs"),
            "mean_norm_a": share_diag.get("mean_norm_a"),
            "mean_norm_l": share_diag.get("mean_norm_l"),
            "artifacts": artifacts_extra,
        },
    )
    write_manifest(eval_dir / "manifest_xai_share.json", manifest)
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

    artifacts_extra: dict[str, str] = {"zeroing_csv": str(out_csv)}
    p1_json_path = resolve_repo_path(active_cfg["phase1_full_eval_json"])
    if p1_json_path.exists():
        p1_z = read_json(p1_json_path).get("mirrornet", {}).get("zeroing_xai_test", {})
        comp_rows: list[dict[str, Any]] = []
        for r in rows:
            trait = r["trait"]
            p1_t = p1_z.get(trait, {})
            comp_rows.append(
                {
                    "trait": trait,
                    "p1_delta_y_acoustic": float(p1_t.get("delta_y_acoustic", np.nan)),
                    "p3_delta_y_acoustic": float(r["delta_y_acoustic"]),
                    "p1_delta_y_linguistic": float(p1_t.get("delta_y_linguistic", np.nan)),
                    "p3_delta_y_linguistic": float(r["delta_y_linguistic"]),
                    "p1_delta_mae": float(p1_t.get("delta_mae", np.nan)),
                    "p3_delta_mae": float(r["delta_mae"]),
                    "p1_delta_alpha_t": float(p1_t.get("delta_alpha_t", np.nan)),
                    "p3_delta_alpha_t": float(r["delta_alpha_t"]),
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        comp_csv = save_dataframe(eval_dir / "phase3_xai_zeroing_vs_phase1.csv", comp_df)
        artifacts_extra["vs_phase1_csv"] = str(comp_csv)
        plot_png = _save_xai_zeroing_comparison_plot(eval_dir, comp_df, dpi=int(active_cfg["dpi"]))
        if plot_png:
            artifacts_extra["vs_phase1_png"] = plot_png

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
        extra={"artifacts": artifacts_extra},
    )
    write_manifest(eval_dir / "manifest_xai_zeroing.json", manifest)
    print(f"[✓] XAI zeroing evaluation saved to: {out_csv}")
    return out_csv


def main(arg: str = "all") -> None:
    key = (arg or "all").strip().lower()
    dispatch = {
        "replay": run_replay,
        "granularity": run_granularity,
        "by_lang": run_by_lang,
        "loso": run_loso,
        "trim": run_trim_eval,
        "xai_share": run_xai_share,
        "xai_zeroing": run_xai_zeroing,
    }
    if key == "all":
        for fn in (
            run_replay,
            run_granularity,
            run_by_lang,
            run_loso,
            run_trim_eval,
            run_xai_share,
            run_xai_zeroing,
        ):
            fn(CONFIG)
        return
    if key not in dispatch:
        raise ValueError(f"Unsupported evaluation step: {arg}")
    dispatch[key](CONFIG)


if __name__ == "__main__":
    main()
