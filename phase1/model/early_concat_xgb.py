import os
import pickle
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from phase1.utils import (
    DEFAULT_FEATURE_DIR,
    DEFAULT_OUTPUT_DIR,
    OCEAN_COLS,
    load_phase1_data,
    save_model_predictions,
    set_seed,
    setup_logger,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
FEATURE_DIR = DEFAULT_FEATURE_DIR
OUTPUT_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "phase1_outputs")
SCALE_ACOUSTIC = True  # Fit StandardScaler strictly on train split via load_phase1_data
NORMALIZE_LEXICAL = False
SEED = 42

# XGBoost settings
XGB_N_ESTIMATORS = 500
XGB_LEARNING_RATE = 0.03
XGB_MAX_DEPTH = 6
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_EARLY_STOPPING_ROUNDS = 30


def fit_predict_trait(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
):
    if not HAS_XGB:
        raise ImportError("xgboost is required for the early concatenation feature tree baseline. Please install xgboost.")

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LEARNING_RATE,
        max_depth=XGB_MAX_DEPTH,
        subsample=XGB_SUBSAMPLE,
        colsample_bytree=XGB_COLSAMPLE_BYTREE,
        early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_pred = np.clip(model.predict(X_val), 0.0, 1.0).astype(np.float32)
    test_pred = np.clip(model.predict(X_test), 0.0, 1.0).astype(np.float32)
    return model, val_pred, test_pred


def run():
    set_seed(SEED)
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    setup_logger(log_dir, "Early_Concat_Feature_Tree_xgb")

    print("=" * 65)
    print(" TRAINING EARLY CONCATENATION FEATURE TREE BASELINE (XGBOOST) ")
    print("=" * 65)

    data = load_phase1_data(
        feature_dir=FEATURE_DIR,
        output_dir=OUTPUT_DIR,
        scale_acoustic=SCALE_ACOUSTIC,
        normalize_lexical=NORMALIZE_LEXICAL,
    )
    splits = data["splits"]

    X_train = np.concatenate([splits["train"]["u_A"], splits["train"]["u_L"]], axis=1).astype(np.float32)
    y_train = splits["train"]["y"]
    X_val = np.concatenate([splits["val"]["u_A"], splits["val"]["u_L"]], axis=1).astype(np.float32)
    y_val = splits["val"]["y"]
    X_test = np.concatenate([splits["test"]["u_A"], splits["test"]["u_L"]], axis=1).astype(np.float32)
    y_test = splits["test"]["y"]

    print(f"[✓] Concatenated shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")
    print(f"[✓] OCEAN targets       -> {OCEAN_COLS} (shape: {y_train.shape[1]})")

    val_preds = np.zeros_like(y_val, dtype=np.float32)
    test_preds = np.zeros_like(y_test, dtype=np.float32)
    models_by_trait = {}
    per_trait_val = {}

    for idx, trait in enumerate(OCEAN_COLS):
        model, v_pred, t_pred = fit_predict_trait(
            X_train=X_train,
            y_train=y_train[:, idx],
            X_val=X_val,
            y_val=y_val[:, idx],
            X_test=X_test,
            seed=SEED + idx,
        )
        val_preds[:, idx] = v_pred
        test_preds[:, idx] = t_pred
        models_by_trait[trait] = model

        v_mse = float(mean_squared_error(y_val[:, idx], v_pred))
        v_mae = float(mean_absolute_error(y_val[:, idx], v_pred))
        per_trait_val[trait] = {"val_mse": v_mse, "val_mae": v_mae}
        print(f"    - {trait:<18} | Val MSE: {v_mse:.5f} | Val MAE: {v_mae:.5f}")

    overall_val_mse = float(mean_squared_error(y_val, val_preds))
    overall_val_mae = float(mean_absolute_error(y_val, val_preds))
    print(f"[✓] Overall Val MSE: {overall_val_mse:.5f} | Overall Val MAE: {overall_val_mae:.5f}")

    ckpt_dir = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    model_tag = "early_concat_xgb"
    ckpt_path = os.path.join(ckpt_dir, f"{model_tag}.pkl")
    with open(ckpt_path, "wb") as f:
        pickle.dump(models_by_trait, f)

    meta = {
        "model_name": model_tag,
        "fusion_type": "early_concatenation_tabular_tree",
        "regressor": "xgboost",
        "input_dim": int(X_train.shape[1]),
        "scale_acoustic": SCALE_ACOUSTIC,
        "seed": SEED,
        "ocean_cols": OCEAN_COLS,
        "overall_val_mse": overall_val_mse,
        "overall_val_mae": overall_val_mae,
        "per_trait_val": per_trait_val,
        "checkpoint_path": ckpt_path,
    }
    pred_path = save_model_predictions(
        output_dir=OUTPUT_DIR,
        model_name=model_tag,
        val_preds=val_preds,
        test_preds=test_preds,
        val_targets=y_val,
        test_targets=y_test,
        val_video_ids=splits["val"]["video_ids"],
        test_video_ids=splits["test"]["video_ids"],
        extra_meta=meta,
    )
    print(f"[✓] Saved checkpoint : {ckpt_path}")
    print(f"[✓] Saved predictions: {pred_path}")


if __name__ == "__main__":
    run()
