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

# Bottleneck MLP settings (matches report: 856 -> 512 -> 256 -> 5)
HIDDEN_DIM_1 = 512
HIDDEN_DIM_2 = 256
DROPOUT = 0.2
BATCH_SIZE = 128
EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 12


class AcousticLexicalBottleneckMLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int, dropout: float):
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


def run():
    set_seed(SEED)
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    setup_logger(log_dir, "Acoustic_Lexical_Bottleneck_MLP")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(f" TRAINING ACOUSTIC-LEXICAL BOTTLENECK MLP | Device: {device} ")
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

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = AcousticLexicalBottleneckMLP(
        in_dim=X_train.shape[1],
        h1=HIDDEN_DIM_1,
        h2=HIDDEN_DIM_2,
        out_dim=len(OCEAN_COLS),
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    ckpt_dir = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    model_tag = "bottleneck_mlp"
    ckpt_path = os.path.join(ckpt_dir, f"{model_tag}.pt")

    best_val_mse = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    X_val_t = torch.from_numpy(X_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_raw = model(X_val_t).cpu().numpy()
            val_pred_epoch = np.clip(val_raw, 0.0, 1.0).astype(np.float32)
            val_mse_epoch = float(mean_squared_error(y_val, val_pred_epoch))

        scheduler.step(val_mse_epoch)
        train_mse_epoch = float(np.mean(train_losses))

        if val_mse_epoch < best_val_mse - 1e-6:
            best_val_mse = val_mse_epoch
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "in_dim": X_train.shape[1],
                    "h1": HIDDEN_DIM_1,
                    "h2": HIDDEN_DIM_2,
                    "out_dim": len(OCEAN_COLS),
                    "dropout": DROPOUT,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or epochs_no_improve == 0:
            print(
                f"    Epoch {epoch:02d}/{EPOCHS:02d} | Train MSE: {train_mse_epoch:.5f} | "
                f"Val MSE: {val_mse_epoch:.5f} | Best: {best_val_mse:.5f} (ep {best_epoch})"
            )

        if epochs_no_improve >= PATIENCE:
            print(f"[*] Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        val_preds = np.clip(model(X_val_t).cpu().numpy(), 0.0, 1.0).astype(np.float32)
        test_preds = np.clip(model(X_test_t).cpu().numpy(), 0.0, 1.0).astype(np.float32)

    per_trait_val = {}
    for idx, trait in enumerate(OCEAN_COLS):
        v_mse = float(mean_squared_error(y_val[:, idx], val_preds[:, idx]))
        v_mae = float(mean_absolute_error(y_val[:, idx], val_preds[:, idx]))
        per_trait_val[trait] = {"val_mse": v_mse, "val_mae": v_mae}
        print(f"    - {trait:<18} | Val MSE: {v_mse:.5f} | Val MAE: {v_mae:.5f}")

    overall_val_mse = float(mean_squared_error(y_val, val_preds))
    overall_val_mae = float(mean_absolute_error(y_val, val_preds))
    print(f"[✓] Best Epoch: {best_epoch} | Overall Val MSE: {overall_val_mse:.5f} | Overall Val MAE: {overall_val_mae:.5f}")

    meta = {
        "model_name": model_tag,
        "fusion_type": "acoustic_lexical_bottleneck_mlp",
        "architecture": [X_train.shape[1], HIDDEN_DIM_1, HIDDEN_DIM_2, len(OCEAN_COLS)],
        "best_epoch": best_epoch,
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
