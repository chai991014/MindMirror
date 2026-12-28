from __future__ import annotations

import json
from pathlib import Path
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
    "filter_mode": "include",                   # include / exclude
    "user_keys": ["abcde", "cjy", "jy", "stephanie", "test"],
    "trim_variant": "raw",                      # raw | tail_trimmed | head_tail_trimmed
    "require_completed_questionnaire": True,
    "require_complete_mirrornet": True,
    "scaler_filename": "acoustic_scaler.joblib",
    "expected_scaler_sha256": None,
    "ckpt_filename": "mirrornet.pt",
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
    raise ValueError("Unable to extract state_dict from mirrornet.pt checkpoint.")


class MirrorNetFallback(nn.Module):
    """Fallback architecture when full model class is not imported from repo."""

    def __init__(self, acoustic_dim: int, linguistic_dim: int, hidden_dim: int = 128, num_traits: int = 5) -> None:
        super().__init__()
        self.acoustic_head = nn.Sequential(
            nn.Linear(acoustic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_traits),
        )
        self.linguistic_head = nn.Sequential(
            nn.Linear(linguistic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_traits),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(acoustic_dim + linguistic_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_traits),
            nn.Sigmoid(),
        )

    def forward(
        self,
        u_a: torch.Tensor,
        u_l: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_a = torch.sigmoid(self.acoustic_head(u_a))
        y_l = torch.sigmoid(self.linguistic_head(u_l))
        alpha_t = self.gate_net(torch.cat([u_a, u_l], dim=-1))
        y_hat = alpha_t * y_a + (1.0 - alpha_t) * y_l
        return y_hat, y_a, y_l, alpha_t


class InferenceEngine:
    """Frozen-checkpoint offline inference engine for Phase 3 (replay, zeroing)."""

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
        self.model = self._build_and_load_model(raw_ckpt).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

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

    def _build_and_load_model(self, raw_ckpt: Any) -> nn.Module:
        state_dict = _extract_state_dict(raw_ckpt)
        try:
            from models.mirrornet import MirrorNet  # type: ignore

            model_cfg = raw_ckpt.get("model_config", {}) if isinstance(raw_ckpt, dict) else {}
            model = MirrorNet(**model_cfg) if isinstance(model_cfg, dict) and model_cfg else MirrorNet()
            model.load_state_dict(state_dict, strict=False)
            return model
        except Exception:
            ac_dim = int(getattr(self.scaler, "n_features_in_", 88))
            li_dim = 768
            for k, v in state_dict.items():
                if "linguistic" in k and v.ndim == 2:
                    li_dim = int(v.shape[1])
                    break
            model = MirrorNetFallback(acoustic_dim=ac_dim, linguistic_dim=li_dim, num_traits=len(OCEAN_COLS))
            model.load_state_dict(state_dict, strict=False)
            return model

    def _forward_pair(
        self,
        u_a_scaled: np.ndarray,
        u_l: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Explicit invariant: no input clipping (input_clip: null).
        ta = torch.from_numpy(_to_float32_clean(u_a_scaled)).to(self.device)
        tl = torch.from_numpy(_to_float32_clean(u_l)).to(self.device)
        with torch.no_grad():
            outputs = self.model(ta, tl)
            if isinstance(outputs, (tuple, list)) and len(outputs) == 4:
                y_hat, y_a, y_l, alpha_t = outputs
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

    def _collect_turn_features(
        self,
        subjects: list[dict[str, Any]],
        feature_subdir: str = "features",
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, int]:
        records: list[dict[str, Any]] = []
        ua_scaled_list: list[np.ndarray] = []
        ul_list: list[np.ndarray] = []
        y_true_list: list[np.ndarray] = []
        missing_npz_count = 0

        for subj in subjects:
            user_dir: Path = subj["user_dir"]
            y_true: np.ndarray = subj["y_true"]
            seen_turns: set[str] = set()
            for row in subj["score_rows"]:
                tid = str(row.get("turn_id") or "").strip()
                if not tid or tid in seen_turns:
                    continue
                seen_turns.add(tid)

                npz_path = user_dir / feature_subdir / f"{tid}.npz"
                if not npz_path.exists():
                    missing_npz_count += 1
                    continue

                with np.load(npz_path) as npz:
                    ua_raw = _to_float32_clean(npz["u_a"]).reshape(1, -1)
                    ul_raw = _to_float32_clean(npz["u_l"]).reshape(-1)

                ua_scaled = _to_float32_clean(self.scaler.transform(ua_raw))[0]
                records.append(
                    {
                        "session_key": subj["session_key"],
                        "turn_id": tid,
                        "stage": row.get("stage", "unknown"),
                        "language": row.get("language", subj["language"]),
                        "audio_quality_flag": row.get("audio_quality_flag"),
                    }
                )
                ua_scaled_list.append(ua_scaled)
                ul_list.append(ul_raw)
                y_true_list.append(y_true)

        if not records:
            raise RuntimeError(f"No valid turn NPZ features found under '{feature_subdir}'.")

        return (
            records,
            np.stack(ua_scaled_list, axis=0),
            np.stack(ul_list, axis=0),
            np.stack(y_true_list, axis=0),
            missing_npz_count,
        )

    def run(
        self,
        mode: str,
        *,
        feature_subdir: str = "features",
        variant_name: str | None = None,
        trim_meta: dict[str, Any] | None = None,
    ) -> Path:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"replay", "zeroing"}:
            raise ValueError(f"Unsupported inference mode: {mode} (only replay/zeroing are supported)")

        tag = (variant_name or str(self.cfg.get("trim_variant") or "raw")).strip().lower()
        mode_dir = (
            self.cache_dir / f"replay_{tag}"
            if normalized_mode == "replay"
            else self.cache_dir / normalized_mode
        )
        mode_dir.mkdir(parents=True, exist_ok=True)

        subjects = load_phase3_subjects(
            user_db_dir=self.cfg["user_db_dir"],
            filter_mode=self.cfg["filter_mode"],
            user_keys=self.cfg["user_keys"],
            require_completed_questionnaire=self.cfg["require_completed_questionnaire"],
            require_complete_mirrornet=self.cfg["require_complete_mirrornet"],
        )
        if not subjects:
            raise RuntimeError("No valid Phase 3 subjects matched filter criteria.")

        records, ua_scaled, ul, y_true, missing_npz_count = self._collect_turn_features(
            subjects,
            feature_subdir=feature_subdir,
        )

        y_hat, y_a, y_l, alpha_t = self._forward_pair(ua_scaled, ul)
        share_diag = self._compute_share_diagnostics(ua_scaled, ul, alpha_t)

        rows_out: list[dict[str, Any]] = []
        for i, rec in enumerate(records):
            item: dict[str, Any] = {
                **rec,
                "y_hat": {t: float(y_hat[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "y_a": {t: float(y_a[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "y_l": {t: float(y_l[i, j]) for j, t in enumerate(OCEAN_COLS)},
                "alpha_t": {t: float(alpha_t[i, j]) for j, t in enumerate(OCEAN_COLS)},
            }
            rows_out.append(item)

        extra_payload: dict[str, Any] = {
            "checkpoint_path": str(self.ckpt_path),
            "checkpoint_sha256": self.ckpt_sha256,
            "feature_subdir": feature_subdir,
            "share_diagnostics": share_diag,
        }

        if normalized_mode == "zeroing":
            base_mae_per_trait = np.mean(np.abs(y_hat - y_true), axis=0)

            zeros_a = np.zeros_like(ua_scaled)
            hat_no_a, ya_no_a, yl_no_a, alpha_no_a = self._forward_pair(zeros_a, ul)
            mae_no_a = np.mean(np.abs(hat_no_a - y_true), axis=0)

            zeros_l = np.zeros_like(ul)
            hat_no_l, ya_no_l, yl_no_l, alpha_no_l = self._forward_pair(ua_scaled, zeros_l)
            mae_no_l = np.mean(np.abs(hat_no_l - y_true), axis=0)

            zeroing_summary: dict[str, dict[str, float]] = {}
            for j, trait in enumerate(OCEAN_COLS):
                d_ya = float(np.mean(ya_no_a[:, j] - y_a[:, j]))
                d_yl = float(np.mean(yl_no_l[:, j] - y_l[:, j]))
                d_mae = float(np.mean((mae_no_a[j] - base_mae_per_trait[j]) + (mae_no_l[j] - base_mae_per_trait[j])) * 0.5)
                d_alpha_a = float(np.mean(alpha_no_a[:, j] - alpha_t[:, j]))
                d_alpha_l = float(np.mean(alpha_no_l[:, j] - alpha_t[:, j]))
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
            trim_mode=str(trim_info.get("trim_mode", tag if normalized_mode == "replay" else "none")),
            tail_guard_sec=trim_info.get("tail_guard_sec"),
            fallback_count=int(trim_info.get("fallback_count", 0)),
            extra={
                "variant_name": tag,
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
