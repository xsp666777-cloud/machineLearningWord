from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .config import TrainConfig
from .dataset import TimeSeriesWindowDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def split_train_val(dataset: TimeSeriesWindowDataset, val_ratio: float) -> Tuple[Subset, Subset]:
    n = len(dataset)
    val_size = max(1, int(n * val_ratio))
    train_size = n - val_size
    if train_size <= 0:
        raise ValueError("Training set is too small after validation split.")
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, n))
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: TrainConfig,
    checkpoint_path: Path,
    seed: int,
) -> Dict[str, object]:
    set_seed(seed)
    device = get_device(config.device)
    model = model.to(device)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = TimeSeriesWindowDataset(X_train, y_train)
    train_ds, val_ds = split_train_val(dataset, config.val_ratio)
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, config.patience // 3)
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            bad_epochs += 1

        if bad_epochs >= config.patience:
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metadata = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "device": str(device),
        "train_config": asdict(config),
        "history": history,
    }
    checkpoint_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def predict(model: nn.Module, X: np.ndarray, batch_size: int, device_name: str = "auto") -> np.ndarray:
    device = get_device(device_name)
    model = model.to(device)
    model.eval()
    loader = DataLoader(
        TimeSeriesWindowDataset(X, np.zeros((len(X), 1), dtype=np.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            pred = model(xb).detach().cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    return {"MSE": mse, "MAE": mae}
