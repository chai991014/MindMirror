import hashlib
import json
import os
import random
import sys
from datetime import datetime
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

OCEAN_COLS: list[str] = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE_DIR = os.path.join(ROOT_DIR, "dataset")
DEFAULT_LOCAL_DIR = os.path.join(DEFAULT_BASE_DIR, "dataset_local")
DEFAULT_FEATURE_DIR = os.path.join(DEFAULT_LOCAL_DIR, "features")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "output")


class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def setup_logger(output_dir, file_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)
    log_file_path = os.path.join(output_dir, f"log_{file_name}_{timestamp}.txt")
    sys.stdout = DualLogger(log_file_path)
    return log_file_path


def set_seed(seed: int = 42) -> None:
    """Sets random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_ocean_targets(payload: dict[str, Any]) -> np.ndarray:
    """Extracts target matrix of shape (N, 5) in OCEAN_COLS order, excluding 'interview'."""
    targets = payload["targets"]
    if isinstance(targets, torch.Tensor):
        targets_np = targets.detach().cpu().numpy().astype(np.float32)
    else:
        targets_np = np.asarray(targets, dtype=np.float32)

    raw_cols = payload.get("target_cols")
    if raw_cols is not None:
        col_list = list(raw_cols)
        missing = [c for c in OCEAN_COLS if c not in col_list]
        if missing:
            raise ValueError(f"Missing required target columns: {missing}")
        indices = [col_list.index(c) for c in OCEAN_COLS]
        return targets_np[:, indices]

    if targets_np.ndim == 2 and targets_np.shape[1] == len(OCEAN_COLS):
        return targets_np

    raise ValueError(
        f"Ambiguous targets shape {targets_np.shape} without explicit target_cols matching OCEAN_COLS."
    )


def _to_float32_array(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(x, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def load_phase1_data(
    feature_dir: str = DEFAULT_FEATURE_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    scale_acoustic: bool = True,
    normalize_lexical: bool = False,
) -> dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    splits_data: dict[str, dict[str, Any]] = {}

    for split_name in ["train", "val", "test"]:
        pt_path = os.path.join(feature_dir, f"features_{split_name}.pt")
        if not os.path.exists(pt_path):
            raise FileNotFoundError(f"Feature file not found: {pt_path}")

        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        u_a = _to_float32_array(payload["u_A"])
        u_l = _to_float32_array(payload["u_L"])
        y = _select_ocean_targets(payload)

        splits_data[split_name] = {
            "u_A": u_a,
            "u_L": u_l,
            "y": y,
            "video_ids": list(payload.get("video_ids", [])),
            "parent_video_ids": list(payload.get("parent_video_ids", [])),
            "egemaps_names": list(payload.get("egemaps_names", [])),
        }

    acoustic_scaler: StandardScaler | None = None
    scaler_path: str | None = None
    scaler_sha256: str | None = None
    if scale_acoustic:
        acoustic_scaler = StandardScaler()
        train_scaled = acoustic_scaler.fit_transform(splits_data["train"]["u_A"])
        splits_data["train"]["u_A"] = np.nan_to_num(
            train_scaled, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)
        for split_name in ["val", "test"]:
            scaled = acoustic_scaler.transform(splits_data[split_name]["u_A"])
            splits_data[split_name]["u_A"] = np.nan_to_num(
                scaled, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)

        ckpt_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        scaler_path = os.path.join(ckpt_dir, "acoustic_scaler.joblib")
        joblib.dump(acoustic_scaler, scaler_path)
        scaler_sha256 = _file_sha256(scaler_path)

    if normalize_lexical:
        for split_name in ["train", "val", "test"]:
            u_l = splits_data[split_name]["u_L"]
            norms = np.linalg.norm(u_l, axis=1, keepdims=True)
            splits_data[split_name]["u_L"] = (u_l / np.maximum(norms, 1e-12)).astype(np.float32)

    return {
        "splits": splits_data,
        "ocean_cols": OCEAN_COLS,
        "acoustic_scaler": acoustic_scaler,
        "scaler_path": scaler_path,
        "scaler_sha256": scaler_sha256,
        "output_dir": output_dir,
    }


def save_model_predictions(
    output_dir: str,
    model_name: str,
    val_preds: np.ndarray,
    test_preds: np.ndarray,
    val_targets: np.ndarray,
    test_targets: np.ndarray,
    val_video_ids: list[str] | None = None,
    test_video_ids: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    """Saves aligned val/test predictions and targets for unified Phase 1 evaluation."""
    model_dir = os.path.join(output_dir, "predictions")
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, f"preds_{model_name}.npz")

    np.savez(
        save_path,
        val_preds=np.asarray(val_preds, dtype=np.float32),
        test_preds=np.asarray(test_preds, dtype=np.float32),
        val_targets=np.asarray(val_targets, dtype=np.float32),
        test_targets=np.asarray(test_targets, dtype=np.float32),
        ocean_cols=np.asarray(OCEAN_COLS),
        val_video_ids=np.asarray(val_video_ids if val_video_ids is not None else []),
        test_video_ids=np.asarray(test_video_ids if test_video_ids is not None else []),
    )

    if extra_meta is not None:
        meta_path = os.path.join(model_dir, f"meta_{model_name}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(extra_meta, f, indent=2)

    return save_path


def load_model_predictions(output_dir: str, model_name: str) -> dict[str, Any]:
    """Loads saved prediction artifacts for a given model name."""
    pred_path = os.path.join(output_dir, "predictions", f"preds_{model_name}.npz")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"Prediction file not found for '{model_name}': {pred_path}")

    data = np.load(pred_path, allow_pickle=True)
    return {
        "val_preds": data["val_preds"],
        "test_preds": data["test_preds"],
        "val_targets": data["val_targets"],
        "test_targets": data["test_targets"],
        "ocean_cols": list(data["ocean_cols"]),
        "val_video_ids": list(data["val_video_ids"]),
        "test_video_ids": list(data["test_video_ids"]),
    }
