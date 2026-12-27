import csv
import json
import math
import os
from typing import Any
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils import (
    DEFAULT_OUTPUT_DIR,
    OCEAN_COLS,
    load_model_predictions,
    set_seed,
    setup_logger,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
OUTPUT_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "phase1_outputs")
SEED = 42

MODEL_SPECS = [
    ("unimodal_acoustic_lgbm", "Unimodal Acoustic (LightGBM)"),
    ("unimodal_linguistic_lgbm", "Unimodal Linguistic (LightGBM)"),
    ("decision_late_fusion", "Decision-Level Late Fusion (0.5 A + 0.5 L)"),
    ("early_concat_xgb", "Early Concatenation Feature Tree (XGBoost)"),
    ("bottleneck_mlp", "Acoustic-Lexical Bottleneck MLP"),
    ("mirrornet", "MirrorNet (Proposed)"),
]

ZEROING_KEYS = ("delta_y_acoustic", "delta_y_linguistic", "delta_mae", "delta_alpha_t")


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    r_val, _ = pearsonr(y_true, y_pred)
    return float(r_val) if np.isfinite(r_val) else 0.0


def evaluate_split(preds: np.ndarray, targets: np.ndarray, ocean_cols: list[str]) -> dict[str, Any]:
    per_trait = {}
    for idx, trait in enumerate(ocean_cols):
        yt = targets[:, idx]
        yp = preds[:, idx]
        mse = float(mean_squared_error(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        acc_1_minus_mae = float(1.0 - mae)
        r2 = float(r2_score(yt, yp))
        pearson_r = safe_pearson(yt, yp)
        pred_std = float(np.std(yp))
        targ_std = float(np.std(yt))
        per_trait[trait] = {
            "mse": mse,
            "mae": mae,
            "1_minus_mae": acc_1_minus_mae,
            "r2": r2,
            "pearson_r": pearson_r,
            "pred_std": pred_std,
            "targ_std": targ_std,
            "std_ratio": float(pred_std / targ_std) if targ_std > 1e-12 else 0.0,
        }

    overall = {
        "mse": float(np.mean([per_trait[t]["mse"] for t in ocean_cols])),
        "mae": float(np.mean([per_trait[t]["mae"] for t in ocean_cols])),
        "signed_bias": float(np.mean(preds - targets)),
        "1_minus_mae": float(np.mean([per_trait[t]["1_minus_mae"] for t in ocean_cols])),
        "r2": float(np.mean([per_trait[t]["r2"] for t in ocean_cols])),
        "pearson_r": float(np.mean([per_trait[t]["pearson_r"] for t in ocean_cols])),
        "pred_std": float(np.mean([per_trait[t]["pred_std"] for t in ocean_cols])),
        "targ_std": float(np.mean([per_trait[t]["targ_std"] for t in ocean_cols])),
        "std_ratio": float(np.mean([per_trait[t]["std_ratio"] for t in ocean_cols])),
    }
    return {"overall": overall, "per_trait": per_trait}


def _strict_mean_trait_dict(payload: dict[str, Any], keys: tuple[str, ...], source_name: str) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key in keys:
        vals: list[float] = []
        for t in OCEAN_COLS:
            row = payload.get(t)
            if not isinstance(row, dict) or key not in row or row[key] is None:
                raise ValueError(f"Missing '{key}' for trait '{t}' in {source_name}")
            val = float(row[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite '{key}' for trait '{t}' in {source_name}: {val}")
            vals.append(val)
        summary[key] = float(np.mean(vals))
    return summary


def _extract_mirrornet_forward_xai(meta: dict[str, Any]) -> dict[str, Any] | None:
    payload = meta.get("forward_xai_test")
    if not isinstance(payload, dict) or not payload:
        return None
    out = {t: payload[t] for t in OCEAN_COLS if isinstance(payload.get(t), dict)}
    if len(out) != len(OCEAN_COLS):
        return None
    out["overall"] = (
        dict(payload["overall"])
        if isinstance(payload.get("overall"), dict)
        else _strict_mean_trait_dict(
            out,
            ("mean_alpha_t", "acoustic_share_pct", "linguistic_share_pct"),
            "forward_xai_test",
        )
    )
    return out


def _extract_mirrornet_zeroing_xai(meta: dict[str, Any]) -> dict[str, Any] | None:
    payload = meta.get("zeroing_xai_test")
    if not isinstance(payload, dict) or not payload:
        return None
    out = {t: payload[t] for t in OCEAN_COLS if isinstance(payload.get(t), dict)}
    if len(out) != len(OCEAN_COLS):
        return None
    out["overall"] = (
        dict(payload["overall"])
        if isinstance(payload.get("overall"), dict)
        else _strict_mean_trait_dict(out, ZEROING_KEYS, "zeroing_xai_test")
    )
    return out


def run():
    set_seed(SEED)
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    setup_logger(log_dir, "Evaluation_Phase1")

    eval_dir = os.path.join(OUTPUT_DIR, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    print("=" * 80)
    print(" UNIFIED PHASE 1 EVALUATION (ALL 6 MODELS ON VAL & TEST) ")
    print("=" * 80)

    loaded_models = []
    reference_val_targets = None
    reference_test_targets = None

    for model_key, display_name in MODEL_SPECS:
        bundle = load_model_predictions(OUTPUT_DIR, model_key)
        val_preds = np.asarray(bundle["val_preds"], dtype=np.float32)
        test_preds = np.asarray(bundle["test_preds"], dtype=np.float32)
        val_targets = np.asarray(bundle["val_targets"], dtype=np.float32)
        test_targets = np.asarray(bundle["test_targets"], dtype=np.float32)
        cols = list(bundle["ocean_cols"]) if len(bundle["ocean_cols"]) > 0 else OCEAN_COLS

        assert cols == OCEAN_COLS, f"Trait order mismatch for {model_key}: {cols}"
        assert val_preds.shape == val_targets.shape and val_preds.shape[1] == 5, (
            f"Invalid val_preds shape for {model_key}: {val_preds.shape}"
        )
        assert test_preds.shape == test_targets.shape and test_preds.shape[1] == 5, (
            f"Invalid test_preds shape for {model_key}: {test_preds.shape}"
        )

        if reference_val_targets is None:
            reference_val_targets = val_targets
            reference_test_targets = test_targets
        else:
            assert np.allclose(val_targets, reference_val_targets, atol=1e-6), (
                f"Val targets mismatch for {model_key}"
            )
            assert np.allclose(test_targets, reference_test_targets, atol=1e-6), (
                f"Test targets mismatch for {model_key}"
            )

        meta_path = os.path.join(OUTPUT_DIR, "predictions", f"meta_{model_key}.json")
        meta: dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        val_metrics = evaluate_split(val_preds, val_targets, OCEAN_COLS)
        test_metrics = evaluate_split(test_preds, test_targets, OCEAN_COLS)

        loaded_models.append(
            {
                "model_key": model_key,
                "display_name": display_name,
                "val": val_metrics,
                "test": test_metrics,
                "meta": meta,
            }
        )

    print("\n--- TEST SET SUMMARY (MEAN ACROSS 5 OCEAN TRAITS) ---")
    header = (
        f"{'Model':<46} | {'MSE':>8} | {'MAE':>8} | {'Bias':>9} | {'1-MAE':>8} | "
        f"{'R2':>8} | {'r':>8} | {'PredStd':>8} | {'StdRatio':>9}"
    )
    print(header)
    print("-" * len(header))

    summary_rows = []
    for item in loaded_models:
        ov_t = item["test"]["overall"]
        ov_v = item["val"]["overall"]
        print(
            f"{item['display_name']:<46} | {ov_t['mse']:8.5f} | {ov_t['mae']:8.5f} | "
            f"{ov_t['signed_bias']:+9.5f} | {ov_t['1_minus_mae']:8.5f} | {ov_t['r2']:8.4f} | "
            f"{ov_t['pearson_r']:8.4f} | {ov_t['pred_std']:8.5f} | {ov_t['std_ratio']:9.3f}"
        )
        summary_rows.append(
            {
                "model_key": item["model_key"],
                "display_name": item["display_name"],
                "val_mse": ov_v["mse"],
                "val_mae": ov_v["mae"],
                "val_signed_bias": ov_v["signed_bias"],
                "val_1_minus_mae": ov_v["1_minus_mae"],
                "val_r2": ov_v["r2"],
                "val_pearson_r": ov_v["pearson_r"],
                "test_mse": ov_t["mse"],
                "test_mae": ov_t["mae"],
                "test_signed_bias": ov_t["signed_bias"],
                "test_1_minus_mae": ov_t["1_minus_mae"],
                "test_r2": ov_t["r2"],
                "test_pearson_r": ov_t["pearson_r"],
                "test_pred_std": ov_t["pred_std"],
                "test_targ_std": ov_t["targ_std"],
                "test_std_ratio": ov_t["std_ratio"],
            }
        )

    mn_item = next((m for m in loaded_models if m["model_key"] == "mirrornet"), None)
    forward_xai = _extract_mirrornet_forward_xai(mn_item["meta"]) if mn_item else None
    if forward_xai:
        print("\n--- MIRRORNET FORWARD XAI ATTRIBUTION (TEST SET, alpha_t x norm) ---")
        for trait in OCEAN_COLS:
            xai_t = forward_xai.get(trait, {})
            print(
                f"  {trait:<18} | mean_alpha_t: {xai_t.get('mean_alpha_t', float('nan')):.4f} | "
                f"Acoustic Share: {xai_t.get('acoustic_share_pct', float('nan')):5.1f}% | "
                f"Linguistic Share: {xai_t.get('linguistic_share_pct', float('nan')):5.1f}%"
            )
        ov_f = forward_xai["overall"]
        print("-" * 78)
        print(
            f"  {'mean (5-trait)':<18} | mean_alpha_t: {ov_f['mean_alpha_t']:.4f} | "
            f"Acoustic Share: {ov_f['acoustic_share_pct']:5.1f}% | "
            f"Linguistic Share: {ov_f['linguistic_share_pct']:5.1f}%"
        )

    zeroing_xai = _extract_mirrornet_zeroing_xai(mn_item["meta"]) if mn_item else None
    if zeroing_xai:
        print("\n--- MIRRORNET ZEROING PERTURBATION XAI (TEST SET, clip=[0.0, 1.0]) ---")
        for trait in OCEAN_COLS:
            row = zeroing_xai[trait]
            print(
                f"  {trait:<18} | d_y_A: {row['delta_y_acoustic']:+.5f} | "
                f"d_y_L: {row['delta_y_linguistic']:+.5f} | "
                f"d_MAE: {row['delta_mae']:+.5f} | "
                f"d_alpha_t: {row['delta_alpha_t']:+.5f}"
            )
        ov_z = zeroing_xai["overall"]
        print("-" * 92)
        print(
            f"  {'mean (5-trait)':<18} | d_y_A: {ov_z['delta_y_acoustic']:+.5f} | "
            f"d_y_L: {ov_z['delta_y_linguistic']:+.5f} | "
            f"d_MAE: {ov_z['delta_mae']:+.5f} | "
            f"d_alpha_t: {ov_z['delta_alpha_t']:+.5f}"
        )
    else:
        print("\n[INFO] MirrorNet zeroing perturbation XAI anchor not found or incomplete in meta_mirrornet.json.")

    summary_csv_path = os.path.join(eval_dir, "phase1_summary_metrics.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    per_trait_csv_path = os.path.join(eval_dir, "phase1_per_trait_metrics.csv")
    per_trait_rows = []
    for item in loaded_models:
        for split_name in ["val", "test"]:
            for trait in OCEAN_COLS:
                m = item[split_name]["per_trait"][trait]
                per_trait_rows.append(
                    {
                        "model_key": item["model_key"],
                        "display_name": item["display_name"],
                        "split": split_name,
                        "trait": trait,
                        **m,
                    }
                )
    with open(per_trait_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_trait_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_trait_rows)

    full_json_path = os.path.join(eval_dir, "phase1_full_evaluation.json")
    serializable_results: dict[str, Any] = {}
    for item in loaded_models:
        entry: dict[str, Any] = {
            "display_name": item["display_name"],
            "val": item["val"],
            "test": item["test"],
        }
        if item["model_key"] == "mirrornet":
            if forward_xai is not None:
                entry["forward_xai_test"] = forward_xai
            if zeroing_xai is not None:
                entry["zeroing_xai_test"] = zeroing_xai
        serializable_results[item["model_key"]] = entry

    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\n[✓] Saved summary CSV  : {summary_csv_path}")
    print(f"[✓] Saved per-trait CSV: {per_trait_csv_path}")
    print(f"[✓] Saved full JSON    : {full_json_path}")


if __name__ == "__main__":
    run()
