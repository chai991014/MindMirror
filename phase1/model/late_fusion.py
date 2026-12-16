import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from phase1.utils import (
    DEFAULT_OUTPUT_DIR,
    OCEAN_COLS,
    load_model_predictions,
    save_model_predictions,
    set_seed,
    setup_logger,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
OUTPUT_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "phase1_outputs")
ACOUSTIC_MODEL_NAME = "unimodal_acoustic_lgbm"
LINGUISTIC_MODEL_NAME = "unimodal_linguistic_lgbm"
ACOUSTIC_WEIGHT = 0.5
LINGUISTIC_WEIGHT = 0.5
SEED = 42


def run():
    set_seed(SEED)
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    setup_logger(log_dir, "Decision_Level_Late_Fusion")

    print("=" * 65)
    print(" RUNNING DECISION-LEVEL LATE FUSION BASELINE (0.5 * y_A + 0.5 * y_L) ")
    print("=" * 65)

    ac_data = load_model_predictions(OUTPUT_DIR, ACOUSTIC_MODEL_NAME)
    ling_data = load_model_predictions(OUTPUT_DIR, LINGUISTIC_MODEL_NAME)

    val_preds_A = np.asarray(ac_data["val_preds"], dtype=np.float32)
    test_preds_A = np.asarray(ac_data["test_preds"], dtype=np.float32)
    val_preds_L = np.asarray(ling_data["val_preds"], dtype=np.float32)
    test_preds_L = np.asarray(ling_data["test_preds"], dtype=np.float32)

    y_val = np.asarray(ac_data["val_targets"], dtype=np.float32)
    y_test = np.asarray(ac_data["test_targets"], dtype=np.float32)

    assert val_preds_A.shape == val_preds_L.shape == y_val.shape, "Val shapes mismatch across unimodal outputs."
    assert test_preds_A.shape == test_preds_L.shape == y_test.shape, "Test shapes mismatch across unimodal outputs."
    assert np.allclose(y_val, ling_data["val_targets"], atol=1e-6), "Val targets mismatch between acoustic and linguistic."
    assert np.allclose(y_test, ling_data["test_targets"], atol=1e-6), "Test targets mismatch between acoustic and linguistic."

    val_preds = np.clip(ACOUSTIC_WEIGHT * val_preds_A + LINGUISTIC_WEIGHT * val_preds_L, 0.0, 1.0).astype(np.float32)
    test_preds = np.clip(ACOUSTIC_WEIGHT * test_preds_A + LINGUISTIC_WEIGHT * test_preds_L, 0.0, 1.0).astype(np.float32)

    print(f"[✓] Loaded {ACOUSTIC_MODEL_NAME} & {LINGUISTIC_MODEL_NAME}")
    print(f"[✓] OCEAN targets -> {OCEAN_COLS} (val: {y_val.shape}, test: {y_test.shape})")

    per_trait_val = {}
    for idx, trait in enumerate(OCEAN_COLS):
        v_mse = float(mean_squared_error(y_val[:, idx], val_preds[:, idx]))
        v_mae = float(mean_absolute_error(y_val[:, idx], val_preds[:, idx]))
        per_trait_val[trait] = {"val_mse": v_mse, "val_mae": v_mae}
        print(f"    - {trait:<18} | Val MSE: {v_mse:.5f} | Val MAE: {v_mae:.5f}")

    overall_val_mse = float(mean_squared_error(y_val, val_preds))
    overall_val_mae = float(mean_absolute_error(y_val, val_preds))
    print(f"[✓] Overall Val MSE: {overall_val_mse:.5f} | Overall Val MAE: {overall_val_mae:.5f}")

    model_tag = "decision_late_fusion"
    meta = {
        "model_name": model_tag,
        "fusion_type": "decision_level_averaging",
        "acoustic_model": ACOUSTIC_MODEL_NAME,
        "linguistic_model": LINGUISTIC_MODEL_NAME,
        "weights": {"acoustic": ACOUSTIC_WEIGHT, "linguistic": LINGUISTIC_WEIGHT},
        "seed": SEED,
        "ocean_cols": OCEAN_COLS,
        "overall_val_mse": overall_val_mse,
        "overall_val_mae": overall_val_mae,
        "per_trait_val": per_trait_val,
    }
    pred_path = save_model_predictions(
        output_dir=OUTPUT_DIR,
        model_name=model_tag,
        val_preds=val_preds,
        test_preds=test_preds,
        val_targets=y_val,
        test_targets=y_test,
        val_video_ids=ac_data["val_video_ids"],
        test_video_ids=ac_data["test_video_ids"],
        extra_meta=meta,
    )
    print(f"[✓] Saved predictions: {pred_path}")


if __name__ == "__main__":
    run()
