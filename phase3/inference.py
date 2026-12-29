from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from utils import (
    DEFAULT_PHASE1_CKPT_DIR,
    DEFAULT_PHASE3_CACHE_DIR,
    DEFAULT_USER_DB_DIR,
    OCEAN_COLS,
    REPO_ROOT,
    build_manifest,
    file_sha256,
    load_phase3_subjects,
    resolve_repo_path,
    save_json,
    setup_logger,
    verify_scaler_artifact,
    write_manifest,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
CONFIG: dict[str, Any] = {
    "user_db_dir": DEFAULT_USER_DB_DIR,
    "ckpt_dir": DEFAULT_PHASE1_CKPT_DIR,
    "cache_dir": DEFAULT_PHASE3_CACHE_DIR,
    "filter_mode": "all",   # [all, include, exclude]
    "user_keys": [],
    "trim_variant": "raw",  # [raw, tail_trimmed, head_tail_trimmed]
    "require_completed_questionnaire": True,
    "require_completed_user_status": True,
    "require_complete_mirrornet": True,
    "min_valid_turn_sec": 2.0,
    "scaler_filename": "acoustic_scaler.joblib",
    "expected_scaler_sha256": None,
    "ckpt_filename": "mirrornet.pt",
    "model_specs": [
        ("unimodal_acoustic_lgbm", "Unimodal Acoustic (LightGBM)", "unimodal_acoustic_lgbm.pkl"),
        ("unimodal_linguistic_lgbm", "Unimodal Linguistic (LightGBM)", "unimodal_linguistic_lgbm.pkl"),
        ("decision_late_fusion", "Decision-Level Late Fusion (0.5 A + 0.5 L)", None),
        ("early_concat_xgb", "Early Concatenation Feature Tree (XGBoost)", "early_concat_xgb.pkl"),
        ("bottleneck_mlp", "Acoustic-Lexical Bottleneck MLP", "bottleneck_mlp.pt"),
        ("mirrornet", "MirrorNet (Proposed)", "mirrornet.pt"),
    ],
    "late_fusion_acoustic_weight": 0.5,
    "late_fusion_linguistic_weight": 0.5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "eps": 1e-8,
    "output_clip_min": 0.0,
    "output_clip_max": 1.0,
}


def _to_float32_clean(arr: Any) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "mirrornet_state_dict"):
            if isinstance(ckpt.get(key), dict):
                return ckpt[key]
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    raise ValueError("Unable to extract state_dict from checkpoint.")


def _load_phase1_mirrornet_class() -> Any:
    candidates = [
        REPO_ROOT / "phase1" / "model" / "mirrornet.py",
        REPO_ROOT / "phase1" / "mirrornet.py",
        REPO_ROOT / "mirrornet.py",
    ]
    module_name = "phase1.mirrornet"
    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location(module_name, str(path))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(module_name, None)
                    raise
                if hasattr(module, "MirrorNet"):
                    return module.MirrorNet
    return None


class BottleneckMLPModel(nn.Module):
    def __init__(self, in_dim: int, h1: int = 512, h2: int = 256, out_dim: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MirrorNetFallback(nn.Module):
    def __init__(
        self,
        acoustic_dim: int = 88,
        linguistic_dim: int = 768,
        latent_dim: int = 256,
        head_hidden_dim: int = 64,
        head_dropout: float = 0.35,
        num_traits: int = 5,
    ) -> None:
        super().__init__()
        self.proj_a = nn.Sequential(
            nn.Linear(acoustic_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.proj_l = nn.Sequential(
            nn.Linear(linguistic_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        gate_in_dim = latent_dim * 2
        self.gate_nets = nn.ModuleList([nn.Linear(gate_in_dim, 1) for _ in range(num_traits)])
        self.head_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(latent_dim, head_hidden_dim),
                    nn.LayerNorm(head_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(head_dropout),
                    nn.Linear(head_hidden_dim, 1),
                )
                for _ in range(num_traits)
            ]
        )
        self.num_traits = num_traits

    def forward(self, u_a: torch.Tensor, u_l: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_a = self.proj_a(u_a)
        h_l = self.proj_l(u_l)
        joint_h = torch.cat([h_a, h_l], dim=-1)
        alphas = []
        preds = []
        for idx in range(self.num_traits):
            alpha_t = torch.sigmoid(self.gate_nets[idx](joint_h)).squeeze(-1)
            z_t = alpha_t.unsqueeze(-1) * h_a + (1.0 - alpha_t.unsqueeze(-1)) * h_l
            preds.append(self.head_nets[idx](z_t).squeeze(-1))
            alphas.append(alpha_t)
        return torch.stack(preds, dim=-1), torch.stack(alphas, dim=-1)


class InferenceEngine:
    """Offline inference engine for Phase 3 (6-model cumulative replay, replay_variant, zeroing)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.cfg = dict(CONFIG)
        if config:
            self.cfg.update(config)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        self.device = torch.device(str(self.cfg["device"]))
        self.ckpt_dir = resolve_repo_path(self.cfg["ckpt_dir"])
        self.cache_dir = resolve_repo_path(self.cfg["cache_dir"])
        self.eps = float(self.cfg["eps"])
        self.clip_min = float(self.cfg["output_clip_min"])
        self.clip_max = float(self.cfg["output_clip_max"])
        self.min_valid_turn_sec = float(self.cfg["min_valid_turn_sec"])

        scaler_path = self.ckpt_dir / str(self.cfg["scaler_filename"])
        self.scaler, self.scaler_sha256 = verify_scaler_artifact(
            scaler_path,
            expected_sha256=self.cfg.get("expected_scaler_sha256"),
        )
        self.scaler_path = scaler_path

        ckpt_path = self.ckpt_dir / str(self.cfg["ckpt_filename"])
        if not ckpt_path.exists():
            raise FileNotFoundError(f"MirrorNet checkpoint not found: {ckpt_path}")
        self.ckpt_path = ckpt_path
        self.ckpt_sha256 = file_sha256(ckpt_path)

        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.xai_stats, self.xai_stats_source = self._load_xai_stats(raw_ckpt)
        self.model = self._build_and_load_mirrornet(raw_ckpt).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.tabular_models: dict[str, dict[str, Any]] = {}
        self.bottleneck_model: BottleneckMLPModel | None = None
        self.model_artifacts: dict[str, dict[str, Any]] = {}
        self._load_all_six_models()

    def _load_xai_stats(self, raw_ckpt: Any) -> tuple[dict[str, np.ndarray] | None, str]:
        if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("xai_stats"), dict):
            stats = raw_ckpt["xai_stats"]
            required = ("u_a_mean", "u_a_std", "u_l_mean", "u_l_std")
            if all(k in stats for k in required):
                return (
                    {k: _to_float32_clean(stats[k]) for k in required},
                    f"checkpoint:{self.ckpt_path.name}:xai_stats",
                )
        sidecar = self.ckpt_dir / "xai_stats.json"
        if sidecar.exists():
            with open(sidecar, "r", encoding="utf-8") as f:
                data = json.load(f)
            required = ("u_a_mean", "u_a_std", "u_l_mean", "u_l_std")
            if isinstance(data, dict) and all(k in data for k in required):
                return (
                    {k: _to_float32_clean(data[k]) for k in required},
                    f"sidecar:{sidecar.name}",
                )
        return None, "missing_xai_stats"

    def _build_and_load_mirrornet(self, raw_ckpt: Any) -> nn.Module:
        state_dict = _extract_state_dict(raw_ckpt)
        ac_dim = int(getattr(self.scaler, "n_features_in_", 88))
        li_dim = int(raw_ckpt.get("linguistic_dim", 768)) if isinstance(raw_ckpt, dict) else 768
        latent_dim = int(raw_ckpt.get("latent_dim", 256)) if isinstance(raw_ckpt, dict) else 256
        head_hidden = int(raw_ckpt.get("head_hidden_dim", 64)) if isinstance(raw_ckpt, dict) else 64
        head_dropout = float(raw_ckpt.get("head_dropout", 0.35)) if isinstance(raw_ckpt, dict) else 0.35

        mirror_cls = _load_phase1_mirrornet_class()
        if mirror_cls is not None:
            model = mirror_cls(
                acoustic_dim=ac_dim,
                linguistic_dim=li_dim,
                latent_dim=latent_dim,
                head_hidden_dim=head_hidden,
                head_dropout=head_dropout,
                num_traits=len(OCEAN_COLS),
            )
            model.load_state_dict(state_dict, strict=False)
            return model

        model = MirrorNetFallback(
            acoustic_dim=ac_dim,
            linguistic_dim=li_dim,
            latent_dim=latent_dim,
            head_hidden_dim=head_hidden,
            head_dropout=head_dropout,
            num_traits=len(OCEAN_COLS),
        )
        model.load_state_dict(state_dict, strict=False)
        return model

    def _load_all_six_models(self) -> None:
        for model_key, display_name, ckpt_name in self.cfg["model_specs"]:
            if ckpt_name is None:
                self.model_artifacts[model_key] = {
                    "display_name": display_name,
                    "checkpoint_path": None,
                    "checkpoint_sha256": None,
                    "loaded": True,
                }
                continue

            ckpt_path = self.ckpt_dir / str(ckpt_name)
            if not ckpt_path.exists():
                self.model_artifacts[model_key] = {
                    "display_name": display_name,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_sha256": None,
                    "loaded": False,
                }
                continue

            sha = file_sha256(ckpt_path)
            if model_key == "mirrornet":
                self.model_artifacts[model_key] = {
                    "display_name": display_name,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_sha256": sha,
                    "loaded": True,
                }
            elif model_key == "bottleneck_mlp":
                raw_bn = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                bn_model = BottleneckMLPModel(
                    in_dim=int(raw_bn.get("in_dim", int(getattr(self.scaler, "n_features_in_", 88)) + 768)),
                    h1=int(raw_bn.get("h1", 512)),
                    h2=int(raw_bn.get("h2", 256)),
                    out_dim=int(raw_bn.get("out_dim", len(OCEAN_COLS))),
                    dropout=float(raw_bn.get("dropout", 0.2)),
                ).to(self.device)
                bn_model.load_state_dict(_extract_state_dict(raw_bn), strict=False)
                bn_model.eval()
                for p in bn_model.parameters():
                    p.requires_grad_(False)
                self.bottleneck_model = bn_model
                self.model_artifacts[model_key] = {
                    "display_name": display_name,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_sha256": sha,
                    "loaded": True,
                }
            else:
                with open(ckpt_path, "rb") as f:
                    models_by_trait = pickle.load(f)
                if isinstance(models_by_trait, dict):
                    self.tabular_models[model_key] = models_by_trait
                    self.model_artifacts[model_key] = {
                        "display_name": display_name,
                        "checkpoint_path": str(ckpt_path),
                        "checkpoint_sha256": sha,
                        "loaded": True,
                    }

    def _forward_pair(
        self,
        u_a_scaled: np.ndarray,
        u_l: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ta = torch.from_numpy(_to_float32_clean(u_a_scaled)).to(self.device)
        tl = torch.from_numpy(_to_float32_clean(u_l)).to(self.device)
        with torch.no_grad():
            outputs = self.model(ta, tl)
            if isinstance(outputs, (tuple, list)) and len(outputs) == 4:
                y_hat, y_a, y_l, alpha_t = outputs
            elif isinstance(outputs, (tuple, list)) and len(outputs) == 2:
                y_hat, alpha_t = outputs
                y_a, y_l = y_hat, y_hat
            elif isinstance(outputs, dict):
                y_hat = outputs["y_hat"]
                y_a = outputs.get("y_a", y_hat)
                y_l = outputs.get("y_l", y_hat)
                alpha_t = outputs.get("alpha_t", torch.full_like(y_hat, 0.5))
            else:
                y_hat = outputs
                y_a = y_hat
                y_l = y_hat
                alpha_t = torch.full_like(y_hat, 0.5)

        y_hat_np = np.clip(_to_float32_clean(y_hat.cpu().numpy()), self.clip_min, self.clip_max)
        y_a_np = np.clip(_to_float32_clean(y_a.cpu().numpy()), self.clip_min, self.clip_max)
        y_l_np = np.clip(_to_float32_clean(y_l.cpu().numpy()), self.clip_min, self.clip_max)
        alpha_np = np.clip(_to_float32_clean(alpha_t.cpu().numpy()), 0.0, 1.0)
        return y_hat_np, y_a_np, y_l_np, alpha_np

    def _predict_tabular_dict(self, model_key: str, X: np.ndarray) -> np.ndarray | None:
        models_by_trait = self.tabular_models.get(model_key)
        if not models_by_trait:
            return None
        preds = np.zeros((X.shape[0], len(OCEAN_COLS)), dtype=np.float32)
        for idx, trait in enumerate(OCEAN_COLS):
            estimator = models_by_trait.get(trait)
            if estimator is None:
                return None
            preds[:, idx] = _to_float32_clean(estimator.predict(X))
        return np.clip(preds, self.clip_min, self.clip_max)

    def _predict_all_six_models(
        self,
        ua_scaled: np.ndarray,
        ul: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        preds_by_model: dict[str, np.ndarray] = {}

        y_mn, _, _, alpha_t = self._forward_pair(ua_scaled, ul)
        preds_by_model["mirrornet"] = y_mn

        y_ac = self._predict_tabular_dict("unimodal_acoustic_lgbm", ua_scaled)
        if y_ac is not None:
            preds_by_model["unimodal_acoustic_lgbm"] = y_ac

        y_li = self._predict_tabular_dict("unimodal_linguistic_lgbm", ul)
        if y_li is not None:
            preds_by_model["unimodal_linguistic_lgbm"] = y_li

        X_cat = np.concatenate([ua_scaled, ul], axis=1).astype(np.float32)
        y_xgb = self._predict_tabular_dict("early_concat_xgb", X_cat)
        if y_xgb is not None:
            preds_by_model["early_concat_xgb"] = y_xgb

        if self.bottleneck_model is not None:
            with torch.no_grad():
                bn_out = self.bottleneck_model(torch.from_numpy(X_cat).to(self.device)).cpu().numpy()
            preds_by_model["bottleneck_mlp"] = np.clip(_to_float32_clean(bn_out), self.clip_min, self.clip_max)

        if y_ac is not None and y_li is not None:
            w_a = float(self.cfg["late_fusion_acoustic_weight"])
            w_l = float(self.cfg["late_fusion_linguistic_weight"])
            preds_by_model["decision_late_fusion"] = np.clip(
                _to_float32_clean(w_a * y_ac + w_l * y_li), self.clip_min, self.clip_max
            )

        return preds_by_model, alpha_t

    def _compute_share_diagnostics(
        self,
        ua_scaled_mat: np.ndarray,
        ul_mat: np.ndarray,
        alpha_mat: np.ndarray,
    ) -> dict[str, Any]:
        z_max_abs = float(np.max(np.abs(ua_scaled_mat))) if ua_scaled_mat.size else 0.0
        z_p99_abs = float(np.percentile(np.abs(ua_scaled_mat), 99)) if ua_scaled_mat.size else 0.0
        norm_a = np.sum(ua_scaled_mat ** 2, axis=1) / float(max(ua_scaled_mat.shape[1], 1))

        if self.xai_stats is not None:
            ul_mean = self.xai_stats["u_l_mean"]
            ul_std = self.xai_stats["u_l_std"]
            ul_z = (ul_mat - ul_mean) / (ul_std + self.eps)
            norm_l = np.sum(ul_z ** 2, axis=1) / float(max(ul_z.shape[1], 1))
        else:
            norm_l = np.sum(ul_mat ** 2, axis=1) / float(max(ul_mat.shape[1], 1))

        per_trait: dict[str, dict[str, float]] = {}
        for idx, trait in enumerate(OCEAN_COLS):
            alpha_t = alpha_mat[:, idx]
            score_a = alpha_t * norm_a
            score_l = (1.0 - alpha_t) * norm_l
            denom = np.maximum(score_a + score_l, self.eps)
            ac_share = float(np.mean((score_a / denom) * 100.0))
            ling_share = float(100.0 - ac_share)
            per_trait[trait] = {
                "mean_alpha_t": float(np.mean(alpha_t)),
                "acoustic_share_pct": ac_share,
                "linguistic_share_pct": ling_share,
            }

        overall = {
            "mean_alpha_t": float(np.mean([per_trait[t]["mean_alpha_t"] for t in OCEAN_COLS])),
            "acoustic_share_pct": float(np.mean([per_trait[t]["acoustic_share_pct"] for t in OCEAN_COLS])),
            "linguistic_share_pct": float(np.mean([per_trait[t]["linguistic_share_pct"] for t in OCEAN_COLS])),
        }
        return {
            "z_max_abs": z_max_abs,
            "z_p99_abs": z_p99_abs,
            "mean_norm_a": float(np.mean(norm_a)),
            "mean_norm_l": float(np.mean(norm_l)),
            "per_trait": per_trait,
            "overall": overall,
        }

    def _turn_weight(self, dur_raw: Any) -> float:
        try:
            dur = float(dur_raw)
        except (TypeError, ValueError):
            dur = 0.0
        return max(dur, self.min_valid_turn_sec) if dur > 0.0 else self.min_valid_turn_sec

    def _collect_turn_features(
        self,
        subjects: list[dict[str, Any]],
        feature_subdir: str = "features",
        feature_root_override: Path | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, int]:
        records: list[dict[str, Any]] = []
        ua_raw_list: list[np.ndarray] = []
        ul_raw_list: list[np.ndarray] = []
        y_true_list: list[np.ndarray] = []
        missing_npz_count = 0

        for subj in subjects:
            user_dir: Path = subj["user_dir"]
            key = str(subj["session_key"])
            y_true: np.ndarray = subj["y_true"]
            seen_turns: set[str] = set()
            for row in subj["score_rows"]:
                tid = str(row.get("turn_id") or "").strip()
                if not tid or tid in seen_turns:
                    continue
                seen_turns.add(tid)

                npz_path = (
                    (feature_root_override / key / f"{tid}.npz")
                    if feature_root_override is not None
                    else (user_dir / feature_subdir / f"{tid}.npz")
                )
                if not npz_path.exists():
                    missing_npz_count += 1
                    continue

                with np.load(npz_path) as npz:
                    ua_raw = _to_float32_clean(npz["u_a"]).reshape(-1)
                    ul_raw = _to_float32_clean(npz["u_l"]).reshape(-1)

                dur = row.get("audio_duration_sec", row.get("c_weight_sec"))
                w = self._turn_weight(dur)

                records.append(
                    {
                        "session_key": key,
                        "turn_id": tid,
                        "stage": row.get("stage", "unknown"),
                        "language": row.get("language", subj["language"]),
                        "audio_quality_flag": row.get("audio_quality_flag"),
                        "audio_duration_sec": float(dur) if dur is not None else None,
                        "turn_weight_sec": float(w),
                        "y_true": {t: float(y_true[j]) for j, t in enumerate(OCEAN_COLS)},
                    }
                )
                ua_raw_list.append(ua_raw)
                ul_raw_list.append(ul_raw)
                y_true_list.append(y_true)

        if not records:
            raise RuntimeError(f"No valid turn NPZ features found under '{feature_subdir}'.")

        return (
            records,
            np.stack(ua_raw_list, axis=0),
            np.stack(ul_raw_list, axis=0),
            np.stack(y_true_list, axis=0),
            missing_npz_count,
        )

    def _compute_cumulative_features_per_session(
        self,
        records: list[dict[str, Any]],
        ua_raw: np.ndarray,
        ul_raw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int], list[float]]:
        c_ua_raw = np.zeros_like(ua_raw, dtype=np.float32)
        c_ul_raw = np.zeros_like(ul_raw, dtype=np.float32)
        c_turns_list: list[int] = []
        c_weight_list: list[float] = []

        session_indices: dict[str, list[int]] = {}
        for i, rec in enumerate(records):
            session_indices.setdefault(str(rec["session_key"]), []).append(i)

        for idxs in session_indices.values():
            w_sum = 0.0
            acc_a: np.ndarray | None = None
            acc_l: np.ndarray | None = None
            for count, idx in enumerate(idxs, start=1):
                w = float(records[idx]["turn_weight_sec"])
                acc_a = ua_raw[idx] * w if acc_a is None else acc_a + ua_raw[idx] * w
                acc_l = ul_raw[idx] * w if acc_l is None else acc_l + ul_raw[idx] * w
                w_sum += w
                denom = max(w_sum, 1e-6)
                c_ua_raw[idx] = _to_float32_clean(acc_a / denom)
                c_ul_raw[idx] = _to_float32_clean(acc_l / denom)
                c_turns_list.append(count)
                c_weight_list.append(round(w_sum, 3))

        c_ua_scaled = _to_float32_clean(self.scaler.transform(c_ua_raw))
        return c_ua_scaled, c_ul_raw, c_turns_list, c_weight_list

    def run(
        self,
        mode: str,
        *,
        feature_subdir: str = "features",
        feature_root_override: Path | None = None,
        variant_name: str | None = None,
        trim_meta: dict[str, Any] | None = None,
    ) -> Path:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"replay", "replay_variant", "zeroing"}:
            raise ValueError(f"Unsupported inference mode: {mode}")

        tag = (variant_name or str(self.cfg.get("trim_variant") or "raw")).strip().lower()
        if normalized_mode == "replay":
            mode_dir = self.cache_dir / "replay_all_models"
        elif normalized_mode == "replay_variant":
            mode_dir = self.cache_dir / f"replay_{tag}"
        else:
            mode_dir = self.cache_dir / "zeroing"
        mode_dir.mkdir(parents=True, exist_ok=True)

        subjects = load_phase3_subjects(
            user_db_dir=self.cfg["user_db_dir"],
            filter_mode=self.cfg["filter_mode"],
            user_keys=self.cfg["user_keys"],
            require_completed_questionnaire=self.cfg["require_completed_questionnaire"],
            require_completed_user_status=bool(self.cfg.get("require_completed_user_status", True)),
            require_complete_mirrornet=self.cfg["require_complete_mirrornet"],
        )
        if not subjects:
            raise RuntimeError("No valid Phase 3 subjects matched filter criteria.")

        records, ua_raw, ul_raw, y_true, missing_npz_count = self._collect_turn_features(
            subjects,
            feature_subdir=feature_subdir,
            feature_root_override=feature_root_override,
        )

        extra_payload: dict[str, Any] = {
            "mode": normalized_mode,
            "checkpoint_path": str(self.ckpt_path),
            "checkpoint_sha256": self.ckpt_sha256,
            "feature_subdir": feature_subdir,
            "model_artifacts": self.model_artifacts,
            "min_valid_turn_sec": self.min_valid_turn_sec,
        }
        rows_out: list[dict[str, Any]] = []

        if normalized_mode == "replay":
            c_ua_scaled, c_ul_raw, c_turns_list, c_weight_list = self._compute_cumulative_features_per_session(
                records=records,
                ua_raw=ua_raw,
                ul_raw=ul_raw,
            )
            preds_by_model, alpha_t = self._predict_all_six_models(c_ua_scaled, c_ul_raw)
            share_diag = self._compute_share_diagnostics(c_ua_scaled, c_ul_raw, alpha_t)
            extra_payload["scoring_mode"] = "cumulative"
            extra_payload["share_diagnostics"] = share_diag
            extra_payload["models_evaluated"] = list(preds_by_model.keys())

            for i, rec in enumerate(records):
                model_preds_row = {
                    mk: {t: float(mat[i, j]) for j, t in enumerate(OCEAN_COLS)}
                    for mk, mat in preds_by_model.items()
                }
                rows_out.append(
                    {
                        **rec,
                        "scoring_mode": "cumulative",
                        "c_turns": c_turns_list[i],
                        "c_weight_sec": c_weight_list[i],
                        "predictions": model_preds_row,
                        "alpha_t": {t: float(alpha_t[i, j]) for j, t in enumerate(OCEAN_COLS)},
                    }
                )
        else:
            ua_scaled = _to_float32_clean(self.scaler.transform(ua_raw))
            y_hat, y_a, y_l, alpha_t = self._forward_pair(ua_scaled, ul_raw)
            share_diag = self._compute_share_diagnostics(ua_scaled, ul_raw, alpha_t)
            extra_payload["share_diagnostics"] = share_diag
            if trim_meta:
                extra_payload["trim_summary"] = trim_meta

            for i, rec in enumerate(records):
                rows_out.append(
                    {
                        **rec,
                        "trim_variant": tag,
                        "y_hat": {t: float(y_hat[i, j]) for j, t in enumerate(OCEAN_COLS)},
                        "y_a": {t: float(y_a[i, j]) for j, t in enumerate(OCEAN_COLS)},
                        "y_l": {t: float(y_l[i, j]) for j, t in enumerate(OCEAN_COLS)},
                        "alpha_t": {t: float(alpha_t[i, j]) for j, t in enumerate(OCEAN_COLS)},
                    }
                )

            if normalized_mode == "zeroing":
                base_mae_per_trait = np.mean(np.abs(y_hat - y_true), axis=0)

                zeros_a = np.zeros_like(ua_scaled)
                hat_no_a, ya_no_a, _, alpha_no_a = self._forward_pair(zeros_a, ul_raw)
                mae_no_a = np.mean(np.abs(hat_no_a - y_true), axis=0)

                zeros_l = np.zeros_like(ul_raw)
                hat_no_l, _, yl_no_l, alpha_no_l = self._forward_pair(ua_scaled, zeros_l)
                mae_no_l = np.mean(np.abs(hat_no_l - y_true), axis=0)

                zeroing_summary: dict[str, dict[str, float]] = {}
                for j, trait in enumerate(OCEAN_COLS):
                    d_ya = float(np.mean(y_a[:, j] - ya_no_a[:, j]))
                    d_yl = float(np.mean(y_l[:, j] - yl_no_l[:, j]))
                    d_mae = float(
                        0.5 * ((mae_no_a[j] - base_mae_per_trait[j]) + (mae_no_l[j] - base_mae_per_trait[j]))
                    )
                    d_alpha_a = float(np.mean(alpha_t[:, j] - alpha_no_a[:, j]))
                    d_alpha_l = float(np.mean(alpha_t[:, j] - alpha_no_l[:, j]))
                    zeroing_summary[trait] = {
                        "delta_y_acoustic": d_ya,
                        "delta_y_linguistic": d_yl,
                        "delta_mae_acoustic_zero": float(mae_no_a[j] - base_mae_per_trait[j]),
                        "delta_mae_linguistic_zero": float(mae_no_l[j] - base_mae_per_trait[j]),
                        "delta_mae": d_mae,
                        "delta_alpha_t_acoustic_zero": d_alpha_a,
                        "delta_alpha_t_linguistic_zero": d_alpha_l,
                        "delta_alpha_t": float(0.5 * (d_alpha_a + d_alpha_l)),
                    }
                zeroing_summary["overall"] = {
                    "delta_y_acoustic": float(np.mean([zeroing_summary[t]["delta_y_acoustic"] for t in OCEAN_COLS])),
                    "delta_y_linguistic": float(np.mean([zeroing_summary[t]["delta_y_linguistic"] for t in OCEAN_COLS])),
                    "delta_mae": float(np.mean([zeroing_summary[t]["delta_mae"] for t in OCEAN_COLS])),
                    "delta_alpha_t": float(np.mean([zeroing_summary[t]["delta_alpha_t"] for t in OCEAN_COLS])),
                }
                extra_payload["zeroing_summary"] = zeroing_summary

        predictions_path = mode_dir / "predictions.jsonl"
        with open(predictions_path, "w", encoding="utf-8") as f:
            for r in rows_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        save_json(mode_dir / "summary.json", extra_payload)

        trim_info = trim_meta or {}
        manifest = build_manifest(
            mode=f"inference_{normalized_mode}",
            n_subjects=len(subjects),
            n_turns_used=len(records),
            missing_npz_count=missing_npz_count,
            scaler_path=self.scaler_path,
            scaler_sha256=self.scaler_sha256,
            xai_stats_source=self.xai_stats_source,
            filter_mode=str(self.cfg["filter_mode"]),
            trim_mode=str(trim_info.get("trim_mode", tag if normalized_mode == "replay_variant" else "none")),
            tail_guard_sec=trim_info.get("tail_guard_sec"),
            fallback_count=int(trim_info.get("fallback_count", 0)),
            extra={
                "scoring_mode": "cumulative" if normalized_mode == "replay" else "per_turn",
                "min_valid_turn_sec": self.min_valid_turn_sec,
                "variant_name": tag if normalized_mode == "replay_variant" else "six_models",
                "feature_subdir": feature_subdir,
                "checkpoint_sha256": self.ckpt_sha256,
                "z_max_abs": share_diag["z_max_abs"],
                "z_p99_abs": share_diag["z_p99_abs"],
                "mean_norm_a": share_diag["mean_norm_a"],
                "mean_norm_l": share_diag["mean_norm_l"],
                "artifacts": {
                    "predictions_jsonl": str(predictions_path),
                    "summary_json": str(mode_dir / "summary.json"),
                },
            },
        )
        write_manifest(mode_dir / "manifest.json", manifest)
        return predictions_path


def run_engine(
    mode: str = "replay",
    *,
    feature_subdir: str = "features",
    variant_name: str | None = None,
    trim_meta: dict[str, Any] | None = None,
) -> Path:
    cache_dir = resolve_repo_path(CONFIG["cache_dir"])
    setup_logger(cache_dir / "logs", f"Inference_Phase3_{mode}")
    engine = InferenceEngine(CONFIG)
    out_path = engine.run(
        mode,
        feature_subdir=feature_subdir,
        variant_name=variant_name,
        trim_meta=trim_meta,
    )
    print(f"[✓] Phase 3 inference ({mode}) saved to: {out_path}")
    return out_path


if __name__ == "__main__":
    run_engine("replay")
