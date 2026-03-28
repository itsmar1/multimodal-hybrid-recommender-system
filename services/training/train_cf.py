
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import time

from config import CF, MODELS_DIR
from models.cf.matrix_factorization import SGDMatrixFactorization, ALSMatrixFactorization
from services.data.data_loader import prepare_data, RatingsDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)




# Evaluation helpers
def rmse(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def mae(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(np.abs(preds - targets)))


def evaluate_sgd(
    model: SGDMatrixFactorization,
    df,
    device: torch.device,
    batch_size: int = 4096,
) -> dict:
    """Evaluate SGD model on a ratings DataFrame. Returns RMSE and MAE."""
    model.eval()
    dataset = RatingsDataset(df)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_targets = [], []
    with torch.no_grad():
        for users, items, ratings in loader:
            users, items = users.to(device), items.to(device)
            preds = model(users, items).cpu().numpy()
            preds = np.clip(preds, 1.0, 5.0)
            all_preds.append(preds)
            all_targets.append(ratings.numpy())

    preds   = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return {"rmse": rmse(preds, targets), "mae": mae(preds, targets)}


# SGD Trainer
def train_sgd(data: dict):
    """Full SGD training loop with per-epoch val evaluation."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[SGD] Device: {device}")

    # Global mean rating (used as bias in the model)
    global_mean = float(data["train"]["rating"].mean())

    model = SGDMatrixFactorization(
        n_users = data["n_users"],
        n_items = data["n_items"],
        n_factors = data["n_factors"],
        global_mean = global_mean,
        init_std = CF["init_std"]
    ).to(device)

    embed_params = list(model.P.parameters()) + list(model.Q.parameters())
    bias_params = list(model.user_bias.parameters()) + list(model.item_bias.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": embed_params, "weight_decay": CF["sgd_reg"]},
            {"params": bias_params, "weight_decay": 0.0}
        ],
        lr=CF["sgd_lr"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.MSELoss()

    train_dataset = RatingsDataset(data["train"])
    train_loader = DataLoader(
        train_dataset,
        batch_size = CF["sgd_batch_size"],
        shuffle=True,
        num_workers=0
    )

    history = []
    best_val = float("inf")
    best_epoch = -1
    best_state = None

    logger.info(f"[SGD] Training | factors={CF['n_factors']} | lr={CF['sgd_lr']} | λ={CF['sgd_reg']}")

    for epoch in range(1, CF["sgd_epochs"] + 1):
        model.train()
        t0 = time.time()
        epoch_loss = 0.0

        for users, items, ratings in train_loader:
            users, items, ratings = users.to(device), items.to(device), ratings.to(device)
            optimizer.zero_grad()
            preds = model(users, items)
            loss = criterion(preds, ratings)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        train_loss = epoch_loss / len(train_dataset)

        val_metrics = evaluate_sgd(model, data["val"], device)
        val_rmse = val_metrics["rmse"]

        history.append({"epoch": epoch, "train_mse": train_loss, **val_metrics})

        logger.info(
            f"[SGD] epoch={epoch:02d}/{CF['sgd_epochs']} | "
            f"train_mse={train_loss:.4f} | "
            f"val_rmse={val_rmse:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.5f} | "
            f"t={time.time() - t0:.1f}s"
        )

        # Save best checkpoint
        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    logger.info(f"[SGD] Best val_rmse={best_val:.4f} @ epoch {best_epoch}")

    # Restore best weights
    model.load_state_dict(best_state)

    # Persist
    save_path = MODELS_DIR / f"sgd_mf_f{CF['n_factors']}_rmse{best_val:.4f}.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(save_path)

    return model

