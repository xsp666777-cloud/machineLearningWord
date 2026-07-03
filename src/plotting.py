from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_prediction_curve(
    dates: Iterable,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
    max_points: Optional[int] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dates = np.asarray(list(dates))
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if max_points is not None and len(y_true) > max_points:
        dates = dates[:max_points]
        y_true = y_true[:max_points]
        y_pred = y_pred[:max_points]

    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_true, label="Ground Truth", linewidth=2.0)
    plt.plot(dates, y_pred, label="Prediction", linewidth=1.8)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Global active power")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_model_comparison(
    dates: Iterable,
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    output_path: Path,
    title: str,
    max_points: Optional[int] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dates = np.asarray(list(dates))
    y_true = np.asarray(y_true).reshape(-1)
    predictions = {name: np.asarray(values).reshape(-1) for name, values in predictions.items()}

    if max_points is not None and len(y_true) > max_points:
        dates = dates[:max_points]
        y_true = y_true[:max_points]
        predictions = {name: values[:max_points] for name, values in predictions.items()}

    plt.figure(figsize=(13, 5.5))
    plt.plot(dates, y_true, label="Ground Truth", linewidth=2.4, color="black")
    for name, values in predictions.items():
        plt.plot(dates, values, label=name, linewidth=1.7)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Global active power")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()
