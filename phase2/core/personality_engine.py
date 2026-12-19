from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional
import threading
import joblib
import numpy as np
import torch

from phase1.model.mirrornet import MirrorNet
from phase1.utils import OCEAN_COLS

OCEAN_TRAITS = tuple(OCEAN_COLS)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHECKPOINT_DIR = Path("output/phase1_outputs/checkpoints")
_ENGINE_LOCK = threading.Lock()
_DEFAULT_ENGINE: Optional[PersonalityEngine] = None


def _resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPO_ROOT / path


def get_personality_engine(
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    device: Optional[str] = None,
) -> PersonalityEngine:
    global _DEFAULT_ENGINE
    with _ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = PersonalityEngine(checkpoint_dir=checkpoint_dir, device=device)
        return _DEFAULT_ENGINE


@dataclass
class ModelPrediction:
    scores: Dict[str, float]
    t_inf_ms: float


@dataclass
class PersonalityInferenceResult:
    predictions: Dict[str, Dict[str, float]]
    latencies_ms: Dict[str, float]
    t_inf_ms: float
    alpha_t: Dict[str, float] = field(default_factory=dict)


def _clip_ocean_dict(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    return {
        trait: float(arr[i]) if i < arr.shape[0] else 0.5
        for i, trait in enumerate(OCEAN_TRAITS)
    }


class PersonalityEngine:
    def __init__(
        self,
        checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_dir = _resolve_repo_path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.acoustic_scaler = self._load_acoustic_scaler()
        self.xai_stats: Dict[str, Any] = {}
        self.registry: Dict[
            str,
            Callable[[np.ndarray, np.ndarray], tuple[Dict[str, float], Optional[Dict[str, Any]]]],
        ] = {}

        self._mirrornet: Optional[MirrorNet] = None
        self._acoustic_lgbm: Any = None

        self._load_models()

    def _load_acoustic_scaler(self) -> Any:
        scaler_path = self.checkpoint_dir / "acoustic_scaler.joblib"
        if not scaler_path.exists():
            raise FileNotFoundError(f"Missing acoustic scaler at: {scaler_path}")
        return joblib.load(scaler_path)

    def _scale_acoustic(self, u_a: np.ndarray) -> np.ndarray:
        arr = np.asarray(u_a, dtype=np.float32).reshape(1, -1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = self.acoustic_scaler.transform(arr)
        return np.nan_to_num(np.asarray(scaled, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _load_models(self) -> None:
        missing_paths: list[Path] = []

        mirror_path = self.checkpoint_dir / "mirrornet.pt"
        if mirror_path.exists():
            ckpt = torch.load(mirror_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict):
                state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
                raw_xai = ckpt.get("xai_stats")
                if isinstance(raw_xai, dict):
                    self.xai_stats = raw_xai
                model_cfg = ckpt.get("config", {})
            else:
                ckpt = {}
                state_dict = ckpt
                model_cfg = {}

            model = MirrorNet(
                acoustic_dim=int(ckpt.get("acoustic_dim", model_cfg.get("acoustic_dim", 88))),
                linguistic_dim=int(ckpt.get("linguistic_dim", model_cfg.get("linguistic_dim", 768))),
                latent_dim=int(ckpt.get("latent_dim", model_cfg.get("latent_dim", 256))),
                head_hidden_dim=int(ckpt.get("head_hidden_dim", model_cfg.get("head_hidden_dim", 64))),
                head_dropout=float(ckpt.get("head_dropout", model_cfg.get("head_dropout", 0.35))),
                num_traits=int(ckpt.get("num_traits", model_cfg.get("num_traits", len(OCEAN_TRAITS)))),
            ).to(self.device)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            self._mirrornet = model
            self.registry["mirrornet"] = self._predict_mirrornet
        else:
            missing_paths.append(mirror_path)

        lgbm_path = self.checkpoint_dir / "unimodal_acoustic_lgbm.pkl"
        if lgbm_path.exists():
            self._acoustic_lgbm = joblib.load(lgbm_path)
            self.registry["unimodal_acoustic_lgbm"] = self._predict_acoustic_lgbm
        else:
            missing_paths.append(lgbm_path)

        if missing_paths:
            missing_str = ", ".join(str(p) for p in missing_paths)
            raise FileNotFoundError(f"Missing required scoring checkpoint(s): {missing_str}")

        if not self.registry:
            raise RuntimeError("No scoring models registered after loading checkpoints.")

    def register_model(
        self,
        name: str,
        predictor: Callable[[np.ndarray, np.ndarray], tuple[Dict[str, float], Optional[Dict[str, Any]]]],
    ) -> None:
        self.registry[name] = predictor

    def _predict_mirrornet(
        self,
        u_a_scaled: np.ndarray,
        u_l: np.ndarray,
    ) -> tuple[Dict[str, float], Optional[Dict[str, Any]]]:
        assert self._mirrornet is not None
        t_a = torch.from_numpy(u_a_scaled).to(self.device)
        t_l = torch.from_numpy(np.asarray(u_l, dtype=np.float32).reshape(1, -1)).to(self.device)

        with torch.inference_mode():
            preds_raw, alpha_mat = self._mirrornet(t_a, t_l)

        preds_np = preds_raw.squeeze(0).detach().cpu().numpy()
        alpha_np = alpha_mat.squeeze(0).detach().cpu().numpy()
        scores = _clip_ocean_dict(preds_np)
        alpha_dict = {
            trait: float(alpha_np[i]) if i < alpha_np.shape[0] else 0.5
            for i, trait in enumerate(OCEAN_TRAITS)
        }
        return scores, alpha_dict

    def _predict_acoustic_lgbm(
        self,
        u_a_scaled: np.ndarray,
        u_l: np.ndarray,
    ) -> tuple[Dict[str, float], Optional[Dict[str, Any]]]:
        del u_l
        if isinstance(self._acoustic_lgbm, dict):
            vals = [
                float(np.asarray(self._acoustic_lgbm[trait].predict(u_a_scaled)).reshape(-1)[0])
                for trait in OCEAN_TRAITS
            ]
            pred_arr = np.asarray(vals, dtype=np.float32)
        else:
            raw_pred = self._acoustic_lgbm.predict(u_a_scaled)
            pred_arr = np.asarray(raw_pred, dtype=np.float32)
            if pred_arr.ndim == 2:
                pred_arr = pred_arr[0]
        return _clip_ocean_dict(pred_arr), None

    def predict(self, u_a: np.ndarray, u_l: np.ndarray) -> PersonalityInferenceResult:
        u_a_scaled = self._scale_acoustic(u_a)
        u_l_clean = np.nan_to_num(
            np.asarray(u_l, dtype=np.float32).reshape(1, -1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        predictions: Dict[str, Dict[str, float]] = {}
        latencies_ms: Dict[str, float] = {}
        alpha_payload: Dict[str, float] = {}

        t_all_start = time.perf_counter()
        for model_name, predictor in self.registry.items():
            t0 = time.perf_counter()
            scores, alpha_dict = predictor(u_a_scaled, u_l_clean)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            predictions[model_name] = scores
            latencies_ms[model_name] = round(float(dt_ms), 3)
            if model_name == "mirrornet" and alpha_dict:
                alpha_payload = alpha_dict

        t_inf_ms = (time.perf_counter() - t_all_start) * 1000.0
        return PersonalityInferenceResult(
            predictions=predictions,
            latencies_ms=latencies_ms,
            t_inf_ms=round(float(t_inf_ms), 3),
            alpha_t=alpha_payload,
        )
