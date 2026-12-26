# phase2/eval/evaluation.py
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

from utils import (
    DEFAULT_EVAL_OUTPUT_DIR,
    DEFAULT_USER_DB_DIR,
    OCEAN_COLS,
    load_phase2_subjects,
    resolve_repo_path,
    save_dataframe,
    save_json,
    setup_logger,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "output_dir": DEFAULT_EVAL_OUTPUT_DIR,
    # Dev/test batch (N=5):
    #   Testing -> filter_mode="include", user_keys=["abcde", "cjy", "jy", "stephanie", "test"]
    #   Formal  -> filter_mode="exclude", user_keys=["abcde", "cjy", "jy", "stephanie", "test"]
    "filter_mode": "include",
    "user_keys": ["abcde", "cjy", "jy", "stephanie", "test"],
    "require_completed_questionnaire": True,
    "models": [
        ("mirrornet", "pred_mirrornet", "MirrorNet"),
        ("unimodal_acoustic_lgbm", "pred_acoustic_lgbm", "Unimodal Acoustic (LightGBM)"),
    ],
    "bfi44_alpha": None,
}


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    r_val, _ = pearsonr(y_true, y_pred)
    return float(r_val) if np.isfinite(r_val) else float("nan")


def compute_trait_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, dict[str, float]]:
    per_trait: dict[str, dict[str, float]] = {}
    for idx, trait in enumerate(OCEAN_COLS):
        yt = targets[:, idx]
        yp = preds[:, idx]
        mae = float(mean_absolute_error(yt, yp))
        bias = float(np.mean(yp - yt))
        r_val = safe_pearson(yt, yp)
        pred_std = float(np.std(yp))
        targ_std = float(np.std(yt))
        std_ratio = float(pred_std / targ_std) if targ_std > 1e-12 else float("nan")
        per_trait[trait] = {
            "mae": mae,
            "signed_bias": bias,
            "pearson_r": r_val,
            "pred_std": pred_std,
            "targ_std": targ_std,
            "std_ratio": std_ratio,
        }
    return per_trait


def compute_5x5_matrix(preds: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    n = preds.shape[0]
    mat = np.full((len(OCEAN_COLS), len(OCEAN_COLS)), np.nan, dtype=np.float64)
    if n >= 2:
        for i in range(len(OCEAN_COLS)):
            for j in range(len(OCEAN_COLS)):
                mat[i, j] = safe_pearson(preds[:, i], targets[:, j])
    return pd.DataFrame(
        mat,
        index=[f"pred_{t}" for t in OCEAN_COLS],
        columns=[f"true_{t}" for t in OCEAN_COLS],
    )


def compute_guarded_r_dis(
    preds: np.ndarray,
    targets: np.ndarray,
    bfi44_alpha: dict[str, float] | None,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {t: None for t in OCEAN_COLS}
    if preds.shape[0] < 10 or not bfi44_alpha:
        return out
    for idx, trait in enumerate(OCEAN_COLS):
        r_xy = safe_pearson(preds[:, idx], targets[:, idx])
        r_yy = bfi44_alpha.get(trait)
        even = preds[0::2, idx]
        odd = preds[1::2, idx]
        m = min(len(even), len(odd))
        r_xx = safe_pearson(even[:m], odd[:m]) if m >= 2 else float("nan")
        if (
            np.isfinite(r_xy)
            and np.isfinite(r_xx)
            and r_xx > 0.05
            and r_yy is not None
            and r_yy > 0.0
        ):
            out[trait] = float(r_xy / np.sqrt(r_xx * r_yy))
    return out


def summarize_latency(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def _normalize_lang(raw_lang: Any) -> str:
    lang = str(raw_lang or "").strip().lower()
    if lang.startswith("en"):
        return "en"
    if lang.startswith("zh") or "cn" in lang:
        return "zh"
    return lang or "unknown"


def _evaluate_model_rows(
    cohort_subjects: list[dict[str, Any]],
    models: list[tuple[str, str, str]],
    cohort_scope: str,
    language_tag: str,
    out_dir: Any,
    bfi44_alpha: dict[str, float] | None,
    save_5x5_prefix: str | None = None,
    print_table: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y_true = np.stack([s["y_true"] for s in cohort_subjects], axis=0)
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for model_key, pred_field, display_name in models:
        y_pred = np.stack([s[pred_field] for s in cohort_subjects], axis=0)
        trait_metrics = compute_trait_metrics(y_pred, y_true)
        guarded_r_dis = compute_guarded_r_dis(y_pred, y_true, bfi44_alpha)

        if print_table:
            print("=" * 57)
            print(f" PHASE 2 EVALUATION | {display_name} ({cohort_scope}, {language_tag}, N={len(cohort_subjects)}) ")
            print("=" * 57)
            print(f"{'Trait':<18} | {'MAE':>8} | {'Bias':>8} | {'r':>8} | {'StdRatio':>8}")
            print("-" * 57)

        for trait in OCEAN_COLS:
            m = trait_metrics[trait]
            if print_table:
                print(
                    f"{trait:<18} | {m['mae']:8.4f} | {m['signed_bias']:+8.4f} | "
                    f"{m['pearson_r']:8.4f} | {m['std_ratio']:8.4f}"
                )
            rows.append(
                {
                    "scope": cohort_scope,
                    "language": language_tag,
                    "n_subjects": len(cohort_subjects),
                    "model_key": model_key,
                    "display_name": display_name,
                    "trait": trait,
                    **m,
                    "guarded_r_dis": guarded_r_dis[trait],
                }
            )

        if save_5x5_prefix and len(cohort_subjects) >= 2:
            corr_5x5 = compute_5x5_matrix(y_pred, y_true)
            corr_5x5.reset_index().rename(columns={"index": "pred_trait"}).to_csv(
                out_dir / f"{save_5x5_prefix}_{model_key}.csv", index=False
            )

        def _safe_nanmean(vals: list[float]) -> float | None:
            arr = np.asarray(vals, dtype=np.float64)
            return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else None

        summaries[model_key] = {
            "n_subjects": len(cohort_subjects),
            "display_name": display_name,
            "mean_mae": _safe_nanmean([trait_metrics[t]["mae"] for t in OCEAN_COLS]),
            "mean_signed_bias": _safe_nanmean([trait_metrics[t]["signed_bias"] for t in OCEAN_COLS]),
            "mean_pearson_r": _safe_nanmean([trait_metrics[t]["pearson_r"] for t in OCEAN_COLS]),
            "mean_std_ratio": _safe_nanmean([trait_metrics[t]["std_ratio"] for t in OCEAN_COLS]),
        }

        s_m = summaries[model_key]
        mean_mae = s_m["mean_mae"] if s_m["mean_mae"] is not None else float("nan")
        mean_bias = s_m["mean_signed_bias"] if s_m["mean_signed_bias"] is not None else float("nan")
        mean_r = s_m["mean_pearson_r"] if s_m["mean_pearson_r"] is not None else float("nan")
        mean_sr = s_m["mean_std_ratio"] if s_m["mean_std_ratio"] is not None else float("nan")

        if print_table:
            print("-" * 57)
            print(
                f"{'mean (5-trait)':<18} | {mean_mae:8.4f} | {mean_bias:+8.4f} | "
                f"{mean_r:8.4f} | {mean_sr:8.4f}"
            )

        rows.append(
            {
                "scope": cohort_scope,
                "language": language_tag,
                "n_subjects": len(cohort_subjects),
                "model_key": model_key,
                "display_name": display_name,
                "trait": "mean",
                "mae": mean_mae,
                "signed_bias": mean_bias,
                "pearson_r": mean_r,
                "pred_std": float("nan"),
                "targ_std": float("nan"),
                "std_ratio": mean_sr,
                "guarded_r_dis": None,
            }
        )

    return rows, summaries


def run() -> None:
    out_dir = resolve_repo_path(CONFIG["output_dir"])
    setup_logger(out_dir / "logs", "Evaluation_Phase2")

    subjects = load_phase2_subjects(
        user_db_dir=CONFIG["user_db_dir"],
        filter_mode=CONFIG["filter_mode"],
        user_keys=CONFIG["user_keys"],
        require_completed_questionnaire=CONFIG["require_completed_questionnaire"],
    )
    if not subjects:
        raise RuntimeError("No valid Phase 2 subjects matched the filter criteria.")

    per_trait_rows, model_summaries = _evaluate_model_rows(
        cohort_subjects=subjects,
        models=CONFIG["models"],
        cohort_scope="pooled",
        language_tag="all",
        out_dir=out_dir,
        bfi44_alpha=CONFIG["bfi44_alpha"],
        save_5x5_prefix="phase2_5x5_corr",
        print_table=True,
    )

    by_lang_rows: list[dict[str, Any]] = []
    by_lang_summaries: dict[str, Any] = {}
    lang_groups: dict[str, list[dict[str, Any]]] = {}
    for s in subjects:
        lang_groups.setdefault(_normalize_lang(s.get("language")), []).append(s)

    for lang in sorted(lang_groups.keys()):
        grp = lang_groups[lang]
        grp_rows, grp_summary = _evaluate_model_rows(
            cohort_subjects=grp,
            models=CONFIG["models"],
            cohort_scope="by_language",
            language_tag=lang,
            out_dir=out_dir,
            bfi44_alpha=None,  # 小分组不做 guarded_r_dis
            save_5x5_prefix=f"phase2_5x5_corr_{lang}" if len(grp) >= 2 else None,
            print_table=True,
        )
        by_lang_rows.extend(grp_rows)
        by_lang_summaries[lang] = grp_summary

    all_t_feat = [v for s in subjects for v in s["t_feat_ms"]]
    all_t_inf = [v for s in subjects for v in s["t_inf_ms"]]
    all_t_total = [v for s in subjects for v in s["t_total_ms"]]
    all_rtf_cum = [v for s in subjects for v in s["rtf_cumulative"]]
    all_lat_mirror = [v for s in subjects for v in s.get("lat_mirrornet_ms", [])]
    all_lat_acoustic = [v for s in subjects for v in s.get("lat_acoustic_lgbm_ms", [])]

    latency_summary = {
        "n_subjects": len(subjects),
        "session_keys": [s["session_key"] for s in subjects],
        "scoring_mode": "dual_model_cumulative",
        "t_feat_ms": summarize_latency(all_t_feat),
        "t_inf_ms_dual_model": summarize_latency(all_t_inf),
        "latencies_ms": {
            "mirrornet": summarize_latency(all_lat_mirror),
            "unimodal_acoustic_lgbm": summarize_latency(all_lat_acoustic),
        },
        "t_total_ms_dual_model": summarize_latency(all_t_total),
        "rtf_cumulative": summarize_latency(all_rtf_cum),
        "model_summaries": model_summaries,
        "model_summaries_by_language": by_lang_summaries,
    }

    print("\n--- SHARED DUAL-MODEL RUNTIME & CUMULATIVE RTF SUMMARY ---")
    for k in ["t_feat_ms", "t_inf_ms_dual_model", "t_total_ms_dual_model", "rtf_cumulative"]:
        st = latency_summary[k]
        print(f"  {k:<24}: mean={st['mean']}, median={st['median']}, p95={st['p95']}")
    print(f"  {'lat_mirrornet_ms':<24}: {latency_summary['latencies_ms']['mirrornet']}")
    print(f"  {'lat_acoustic_lgbm_ms':<24}: {latency_summary['latencies_ms']['unimodal_acoustic_lgbm']}")

    subject_rows: list[dict[str, Any]] = []
    for s in subjects:
        row: dict[str, Any] = {
            "session_key": s["session_key"],
            "language": s["language"],
            "n_sessions": s["n_sessions"],
            "n_scored_turns": s["n_scored_turns"],
            "c_turns": s["c_turns"],
            "c_weight_sec": s["c_weight_sec"],
            "final_turn_id": s["final_turn_id"],
            "mean_t_feat_ms": float(np.mean(s["t_feat_ms"])) if s["t_feat_ms"] else None,
            "mean_t_inf_ms_dual": float(np.mean(s["t_inf_ms"])) if s["t_inf_ms"] else None,
            "mean_t_total_ms_dual": float(np.mean(s["t_total_ms"])) if s["t_total_ms"] else None,
            "rtf_cumulative": float(np.mean(s["rtf_cumulative"])) if s["rtf_cumulative"] else None,
        }
        for idx, trait in enumerate(OCEAN_COLS):
            yt = float(s["y_true"][idx])
            pm = float(s["pred_mirrornet"][idx])
            pa = float(s["pred_acoustic_lgbm"][idx])
            row[f"true_{trait}"] = yt
            row[f"pred_mirrornet_{trait}"] = pm
            row[f"err_mirrornet_{trait}"] = pm - yt
            row[f"pred_acoustic_lgbm_{trait}"] = pa
            row[f"err_acoustic_lgbm_{trait}"] = pa - yt
            row[f"alpha_{trait}"] = float(s["alpha_final"][idx])
        subject_rows.append(row)

    save_dataframe(out_dir / "phase2_per_trait_metrics.csv", pd.DataFrame(per_trait_rows))
    if by_lang_rows:
        save_dataframe(
            out_dir / "phase2_per_trait_metrics_by_lang.csv",
            pd.DataFrame(by_lang_rows),
        )
    save_dataframe(out_dir / "phase2_subject_metrics.csv", pd.DataFrame(subject_rows))
    save_json(out_dir / "phase2_latency_summary.json", latency_summary)

    print(f"\n[✓] Saved dual-model Phase 2 artifacts to: {out_dir}")


if __name__ == "__main__":
    run()
