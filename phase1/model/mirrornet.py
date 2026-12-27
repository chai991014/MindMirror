import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from phase1.utils import (
    DEFAULT_FEATURE_DIR,
    DEFAULT_OUTPUT_DIR,
    OCEAN_COLS,
    load_phase1_data,
    save_model_predictions,
    set_seed,
    setup_logger,
)

# ==============================================================================
# HARDCODED CONFIGURATION
# ==============================================================================
FEATURE_DIR = DEFAULT_FEATURE_DIR
OUTPUT_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "phase1_outputs")
SCALE_ACOUSTIC = True
NORMALIZE_LEXICAL = False
SEED = 42

# Architecture dimensions
ACOUSTIC_DIM = 88
LINGUISTIC_DIM = 768
LATENT_DIM = 256
HEAD_HIDDEN_DIM = 64
HEAD_DROPOUT = 0.35

# Composite loss & annealed gate warmup settings
LAMBDA_MSE = 1.0
LAMBDA_CCC = 0.05
LAMBDA_GATE_MAX = 0.05
E_WARM = 5
CCC_EPS = 1e-7
GATE_EPS = 1e-6

# Training settings
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 15


class TraitRegressorHead(nn.Module):
    """2-layer non-linear MLP bottleneck (256 -> 64 -> 1) for a single OCEAN trait."""

    def __init__(self, in_dim: int = 256, hidden_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.block(z_t).squeeze(-1)


class MirrorNet(nn.Module):
    """
    Multimodal Intrinsically Regulated Regression for OCEAN Recognition Network.
    - Dual-stream harmonisation projectors (88-D -> 256-D, 768-D -> 256-D)
    - 5 trait-dedicated soft-gating networks over [h_A || h_L] in R^512
    - 5 isolated non-linear regression heads (256 -> 64 -> 1)
    """

    def __init__(
        self,
        acoustic_dim: int = 88,
        linguistic_dim: int = 768,
        latent_dim: int = 256,
        head_hidden_dim: int = 64,
        head_dropout: float = 0.35,
        num_traits: int = 5,
    ):
        super().__init__()
        self.acoustic_dim = acoustic_dim
        self.linguistic_dim = linguistic_dim
        self.latent_dim = latent_dim
        self.num_traits = num_traits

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
                TraitRegressorHead(
                    in_dim=latent_dim,
                    hidden_dim=head_hidden_dim,
                    dropout=head_dropout,
                )
                for _ in range(num_traits)
            ]
        )

    def forward(self, u_a: torch.Tensor, u_l: torch.Tensor):
        h_a = self.proj_a(u_a)
        h_l = self.proj_l(u_l)
        joint_h = torch.cat([h_a, h_l], dim=-1)

        alphas = []
        trait_preds = []
        for idx in range(self.num_traits):
            alpha_t = torch.sigmoid(self.gate_nets[idx](joint_h)).squeeze(-1)
            alpha_exp = alpha_t.unsqueeze(-1)
            z_t = alpha_exp * h_a + (1.0 - alpha_exp) * h_l
            y_t = self.head_nets[idx](z_t)
            alphas.append(alpha_t)
            trait_preds.append(y_t)

        preds_raw = torch.stack(trait_preds, dim=-1)
        alpha_mat = torch.stack(alphas, dim=-1)
        return preds_raw, alpha_mat


def ccc_loss_per_trait(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Computes mean (1 - CCC) across the 5 OCEAN traits over a batch."""
    pred_mean = preds.mean(dim=0, keepdim=True)
    targ_mean = targets.mean(dim=0, keepdim=True)

    pred_cent = preds - pred_mean
    targ_cent = targets - targ_mean

    cov = (pred_cent * targ_cent).mean(dim=0)
    pred_var = (pred_cent ** 2).mean(dim=0)
    targ_var = (targ_cent ** 2).mean(dim=0)

    denom = pred_var + targ_var + (pred_mean.squeeze(0) - targ_mean.squeeze(0)) ** 2 + eps
    ccc = (2.0 * cov) / denom
    return (1.0 - ccc).mean()


def gate_polarisation_penalty(alpha_mat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Regularises gate alpha_t around 0.5 during warmup."""
    a = torch.clamp(alpha_mat, min=eps, max=1.0 - eps)
    per_entry = a * torch.log(a) + (1.0 - a) * torch.log(1.0 - a) + np.log(2.0)
    return per_entry.mean()


def get_annealed_gate_weight(epoch: int, lambda_max: float, e_warm: int) -> float:
    if e_warm <= 0 or epoch > e_warm:
        return 0.0
    return float(lambda_max * max(0.0, 1.0 - (epoch / float(e_warm))))


def compute_forward_xai_shares(
    alpha_mat: np.ndarray,
    u_a_raw: np.ndarray,
    u_l_raw: np.ndarray,
    u_a_mean: np.ndarray,
    u_a_std: np.ndarray,
    u_l_mean: np.ndarray,
    u_l_std: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, dict[str, float]]:
    """Standardised-norm calibrated forward XAI attribution."""
    u_a_z = (u_a_raw - u_a_mean) / (u_a_std + eps)
    u_l_z = (u_l_raw - u_l_mean) / (u_l_std + eps)

    norm_a = np.sum(u_a_z ** 2, axis=1) / float(u_a_raw.shape[1])
    norm_l = np.sum(u_l_z ** 2, axis=1) / float(u_l_raw.shape[1])

    summary = {}
    for idx, trait in enumerate(OCEAN_COLS):
        alpha_t = alpha_mat[:, idx]
        alpha_A = alpha_t * norm_a
        alpha_L = (1.0 - alpha_t) * norm_l
        denom = np.maximum(alpha_A + alpha_L, eps)
        ac_share_pct = float(np.mean((alpha_A / denom) * 100.0))
        ling_share_pct = float(100.0 - ac_share_pct)
        summary[trait] = {
            "mean_alpha_t": float(np.mean(alpha_t)),
            "acoustic_share_pct": ac_share_pct,
            "linguistic_share_pct": ling_share_pct,
        }
    return summary


def compute_zeroing_xai_and_bias(
    model: MirrorNet,
    u_a_t: torch.Tensor,
    u_l_t: torch.Tensor,
    y_true: np.ndarray,
    base_preds: np.ndarray,
    base_alpha: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """End-to-end zeroing perturbation XAI anchor and signed prediction bias."""
    zeros_a = torch.zeros_like(u_a_t)
    zeros_l = torch.zeros_like(u_l_t)

    with torch.inference_mode():
        no_a_raw, no_a_alpha = model(zeros_a, u_l_t)
        no_l_raw, _ = model(u_a_t, zeros_l)

    no_a_pred = np.clip(no_a_raw.cpu().numpy(), 0.0, 1.0).astype(np.float32)
    no_l_pred = np.clip(no_l_raw.cpu().numpy(), 0.0, 1.0).astype(np.float32)
    no_a_alpha_np = no_a_alpha.cpu().numpy()

    zeroing_xai: dict[str, dict[str, float]] = {}
    signed_bias: dict[str, float] = {}

    for idx, trait in enumerate(OCEAN_COLS):
        base_mae = float(mean_absolute_error(y_true[:, idx], base_preds[:, idx]))
        no_a_mae = float(mean_absolute_error(y_true[:, idx], no_a_pred[:, idx]))
        zeroing_xai[trait] = {
            "delta_y_acoustic": float(np.mean(base_preds[:, idx] - no_a_pred[:, idx])),
            "delta_y_linguistic": float(np.mean(base_preds[:, idx] - no_l_pred[:, idx])),
            "delta_mae": float(no_a_mae - base_mae),
            "delta_alpha_t": float(np.mean(no_a_alpha_np[:, idx] - base_alpha[:, idx])),
        }
        signed_bias[trait] = float(np.mean(base_preds[:, idx] - y_true[:, idx]))

    return zeroing_xai, signed_bias


def run():
    set_seed(SEED)
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    setup_logger(log_dir, "MirrorNet")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(f" TRAINING MIRRORNET | Device: {device} ")
    print("=" * 65)

    data = load_phase1_data(
        feature_dir=FEATURE_DIR,
        output_dir=OUTPUT_DIR,
        scale_acoustic=SCALE_ACOUSTIC,
        normalize_lexical=NORMALIZE_LEXICAL,
    )
    splits = data["splits"]

    u_a_train = splits["train"]["u_A"]
    u_l_train = splits["train"]["u_L"]
    y_train = splits["train"]["y"]

    u_a_val = splits["val"]["u_A"]
    u_l_val = splits["val"]["u_L"]
    y_val = splits["val"]["y"]

    u_a_test = splits["test"]["u_A"]
    u_l_test = splits["test"]["u_L"]
    y_test = splits["test"]["y"]

    print(f"[✓] Acoustic shapes   -> train: {u_a_train.shape}, val: {u_a_val.shape}, test: {u_a_test.shape}")
    print(f"[✓] Linguistic shapes -> train: {u_l_train.shape}, val: {u_l_val.shape}, test: {u_l_test.shape}")
    print(f"[✓] OCEAN targets     -> {OCEAN_COLS} (shape: {y_train.shape[1]})")

    u_a_mean = np.mean(u_a_train, axis=0, keepdims=True).astype(np.float32)
    u_a_std = np.std(u_a_train, axis=0, keepdims=True).astype(np.float32)
    u_l_mean = np.mean(u_l_train, axis=0, keepdims=True).astype(np.float32)
    u_l_std = np.std(u_l_train, axis=0, keepdims=True).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(u_a_train),
            torch.from_numpy(u_l_train),
            torch.from_numpy(y_train),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    model = MirrorNet(
        acoustic_dim=u_a_train.shape[1],
        linguistic_dim=u_l_train.shape[1],
        latent_dim=LATENT_DIM,
        head_hidden_dim=HEAD_HIDDEN_DIM,
        head_dropout=HEAD_DROPOUT,
        num_traits=len(OCEAN_COLS),
    ).to(device)

    mse_criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    ckpt_dir = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    model_tag = "mirrornet"
    ckpt_path = os.path.join(ckpt_dir, f"{model_tag}.pt")

    u_a_val_t = torch.from_numpy(u_a_val).to(device)
    u_l_val_t = torch.from_numpy(u_l_val).to(device)
    u_a_test_t = torch.from_numpy(u_a_test).to(device)
    u_l_test_t = torch.from_numpy(u_l_test).to(device)

    best_val_mse = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        lambda_gate_curr = get_annealed_gate_weight(epoch, LAMBDA_GATE_MAX, E_WARM)

        train_total_losses = []
        train_mse_losses = []
        train_ccc_losses = []

        for ba, bl, by in train_loader:
            ba, bl, by = ba.to(device), bl.to(device), by.to(device)
            optimizer.zero_grad()

            preds_raw, alpha_mat = model(ba, bl)
            loss_mse = mse_criterion(preds_raw, by)
            loss_ccc = ccc_loss_per_trait(preds_raw, by, eps=CCC_EPS)
            loss_gate = gate_polarisation_penalty(alpha_mat, eps=GATE_EPS)

            loss_total = (
                LAMBDA_MSE * loss_mse
                + LAMBDA_CCC * loss_ccc
                + lambda_gate_curr * loss_gate
            )
            loss_total.backward()
            optimizer.step()

            train_total_losses.append(float(loss_total.item()))
            train_mse_losses.append(float(loss_mse.item()))
            train_ccc_losses.append(float(loss_ccc.item()))

        model.eval()
        with torch.no_grad():
            val_raw, _ = model(u_a_val_t, u_l_val_t)
            val_pred_epoch = np.clip(val_raw.cpu().numpy(), 0.0, 1.0).astype(np.float32)
            val_mse_epoch = float(mean_squared_error(y_val, val_pred_epoch))

        scheduler.step(val_mse_epoch)

        if val_mse_epoch < best_val_mse - 1e-6:
            best_val_mse = val_mse_epoch
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "acoustic_dim": u_a_train.shape[1],
                    "linguistic_dim": u_l_train.shape[1],
                    "latent_dim": LATENT_DIM,
                    "head_hidden_dim": HEAD_HIDDEN_DIM,
                    "head_dropout": HEAD_DROPOUT,
                    "num_traits": len(OCEAN_COLS),
                    "xai_stats": {
                        "u_a_mean": u_a_mean,
                        "u_a_std": u_a_std,
                        "u_l_mean": u_l_mean,
                        "u_l_std": u_l_std,
                    },
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or epochs_no_improve == 0:
            print(
                f"    Epoch {epoch:02d}/{EPOCHS:02d} | Train Total: {np.mean(train_total_losses):.5f} "
                f"(MSE: {np.mean(train_mse_losses):.5f}, CCC: {np.mean(train_ccc_losses):.5f}, "
                f"w_gate: {lambda_gate_curr:.4f}) | Val MSE: {val_mse_epoch:.5f} | "
                f"Best: {best_val_mse:.5f} (ep {best_epoch})"
            )

        if epochs_no_improve >= PATIENCE:
            print(f"[*] Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        val_raw, val_alpha = model(u_a_val_t, u_l_val_t)
        test_raw, test_alpha = model(u_a_test_t, u_l_test_t)

        val_preds = np.clip(val_raw.cpu().numpy(), 0.0, 1.0).astype(np.float32)
        test_preds = np.clip(test_raw.cpu().numpy(), 0.0, 1.0).astype(np.float32)
        val_alpha_np = val_alpha.cpu().numpy()
        test_alpha_np = test_alpha.cpu().numpy()

    xai_val = compute_forward_xai_shares(
        val_alpha_np, u_a_val, u_l_val, u_a_mean, u_a_std, u_l_mean, u_l_std
    )
    xai_test = compute_forward_xai_shares(
        test_alpha_np, u_a_test, u_l_test, u_a_mean, u_a_std, u_l_mean, u_l_std
    )
    zeroing_xai_test, signed_bias = compute_zeroing_xai_and_bias(
        model=model,
        u_a_t=u_a_test_t,
        u_l_t=u_l_test_t,
        y_true=y_test,
        base_preds=test_preds,
        base_alpha=test_alpha_np,
    )

    per_trait_val = {}
    for idx, trait in enumerate(OCEAN_COLS):
        v_mse = float(mean_squared_error(y_val[:, idx], val_preds[:, idx]))
        v_mae = float(mean_absolute_error(y_val[:, idx], val_preds[:, idx]))
        per_trait_val[trait] = {"val_mse": v_mse, "val_mae": v_mae}
        print(
            f"    - {trait:<18} | Val MSE: {v_mse:.5f} | Val MAE: {v_mae:.5f} | "
            f"Val AcShare: {xai_val[trait]['acoustic_share_pct']:5.1f}% | "
            f"Val LingShare: {xai_val[trait]['linguistic_share_pct']:5.1f}%"
        )

    print("\n--- TEST ZEROING PERTURBATION XAI & SIGNED BIAS (clip=[0.0, 1.0]) ---")
    for trait in OCEAN_COLS:
        z = zeroing_xai_test[trait]
        print(
            f"    - {trait:<18} | d_y_A: {z['delta_y_acoustic']:+.5f} | "
            f"d_y_L: {z['delta_y_linguistic']:+.5f} | d_MAE: {z['delta_mae']:+.5f} | "
            f"d_alpha_t: {z['delta_alpha_t']:+.5f} | bias: {signed_bias[trait]:+.5f}"
        )

    overall_val_mse = float(mean_squared_error(y_val, val_preds))
    overall_val_mae = float(mean_absolute_error(y_val, val_preds))
    print(f"\n[✓] Best Epoch: {best_epoch} | Overall Val MSE: {overall_val_mse:.5f} | Overall Val MAE: {overall_val_mae:.5f}")

    meta = {
        "model_name": model_tag,
        "architecture": "MirrorNet",
        "dimensions": {
            "acoustic_in": int(u_a_train.shape[1]),
            "linguistic_in": int(u_l_train.shape[1]),
            "latent": LATENT_DIM,
            "head_hidden": HEAD_HIDDEN_DIM,
            "head_dropout": HEAD_DROPOUT,
        },
        "loss_weights": {
            "lambda_mse": LAMBDA_MSE,
            "lambda_ccc": LAMBDA_CCC,
            "lambda_gate_max": LAMBDA_GATE_MAX,
            "e_warm": E_WARM,
        },
        "best_epoch": best_epoch,
        "scale_acoustic": SCALE_ACOUSTIC,
        "seed": SEED,
        "ocean_cols": OCEAN_COLS,
        "overall_val_mse": overall_val_mse,
        "overall_val_mae": overall_val_mae,
        "per_trait_val": per_trait_val,
        "forward_xai_val": xai_val,
        "forward_xai_test": xai_test,
        "zeroing_xai_test": zeroing_xai_test,
        "zeroing_xai_clip": [0.0, 1.0],
        "signed_bias": signed_bias,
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
