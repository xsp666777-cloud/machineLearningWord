from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import DataConfig, ModelConfig, ROOT_DIR, TrainConfig
from src.data_processing import (
    build_daily_dataset,
    inverse_target,
    prepare_window_data,
    summarize_daily,
)
from src.models.improved_model import CNNTransformerForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.transformer_model import TransformerForecaster
from src.plotting import plot_model_comparison, plot_prediction_curve
from src.training import compute_metrics, predict, set_seed, train_model


MODEL_NAMES = ["lstm", "transformer", "improved"]
HORIZONS = [90, 365]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run household power forecasting experiments.")
    parser.add_argument("--model", choices=["all"] + MODEL_NAMES, default="all")
    parser.add_argument("--horizon", choices=["all", "90", "365"], default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-test-windows", type=int, default=None)
    parser.add_argument("--no-comparison-plots", action="store_true")
    return parser.parse_args()


def selected_models(name: str) -> List[str]:
    return MODEL_NAMES if name == "all" else [name]


def selected_horizons(name: str) -> List[int]:
    return HORIZONS if name == "all" else [int(name)]


def build_model(
    model_name: str,
    input_dim: int,
    horizon: int,
    model_config: ModelConfig,
):
    if model_name == "lstm":
        return LSTMForecaster(
            input_dim=input_dim,
            horizon=horizon,
            hidden_size=model_config.lstm_hidden_size,
            num_layers=model_config.lstm_num_layers,
            dropout=model_config.lstm_dropout,
        )
    if model_name == "transformer":
        return TransformerForecaster(
            input_dim=input_dim,
            horizon=horizon,
            d_model=model_config.transformer_d_model,
            nhead=model_config.transformer_nhead,
            num_layers=model_config.transformer_num_layers,
            dim_feedforward=model_config.transformer_dim_feedforward,
            dropout=model_config.transformer_dropout,
        )
    if model_name == "improved":
        return CNNTransformerForecaster(
            input_dim=input_dim,
            horizon=horizon,
            d_model=model_config.improved_d_model,
            nhead=model_config.improved_nhead,
            num_layers=model_config.improved_num_layers,
            dim_feedforward=model_config.improved_dim_feedforward,
            dropout=model_config.improved_dropout,
            conv_kernel=model_config.improved_conv_kernel,
        )
    raise ValueError(f"Unknown model: {model_name}")


def limit_windows(data, max_train: Optional[int], max_test: Optional[int]):
    if max_train is not None and len(data.X_train) > max_train:
        data.X_train = data.X_train[-max_train:]
        data.y_train = data.y_train[-max_train:]
    if max_test is not None and len(data.X_test) > max_test:
        data.X_test = data.X_test[-max_test:]
        data.y_test = data.y_test[-max_test:]
        data.test_dates = data.test_dates[-max_test:]
    return data


def make_jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {key: make_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [make_jsonable(value) for value in obj]
    if isinstance(obj, tuple):
        return [make_jsonable(value) for value in obj]
    return obj


def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def run_single_experiment(
    model_name: str,
    horizon: int,
    seed: int,
    window_data,
    train_config: TrainConfig,
    model_config: ModelConfig,
) -> Dict[str, object]:
    set_seed(seed)
    input_dim = len(window_data.feature_cols)
    model = build_model(model_name, input_dim, horizon, model_config)

    ckpt_path = (
        ROOT_DIR / "checkpoints" / f"{model_name}_h{horizon}_seed{seed}.pt"
    )
    metadata = train_model(
        model,
        window_data.X_train,
        window_data.y_train,
        train_config,
        ckpt_path,
        seed,
    )

    pred_scaled = predict(
        model,
        window_data.X_test,
        batch_size=train_config.batch_size,
        device_name=train_config.device,
    )
    y_pred = inverse_target(window_data.target_scaler, pred_scaled)
    y_true = inverse_target(window_data.target_scaler, window_data.y_test)
    metrics = compute_metrics(y_true, y_pred)

    plot_idx = -1
    figure_path = (
        ROOT_DIR
        / "results"
        / "figures"
        / f"{model_name}_h{horizon}_seed{seed}.png"
    )
    plot_prediction_curve(
        dates=window_data.test_dates[plot_idx],
        y_true=y_true[plot_idx],
        y_pred=y_pred[plot_idx],
        output_path=figure_path,
        title=f"{model_name.upper()} horizon={horizon} seed={seed}",
    )

    pred_dir = ROOT_DIR / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "date": pd.to_datetime(window_data.test_dates[plot_idx]),
            "ground_truth": y_true[plot_idx].reshape(-1),
            "prediction": y_pred[plot_idx].reshape(-1),
        }
    )
    pred_df.to_csv(
        pred_dir / f"{model_name}_h{horizon}_seed{seed}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result = {
        "model": model_name,
        "horizon": horizon,
        "seed": seed,
        "MSE": metrics["MSE"],
        "MAE": metrics["MAE"],
        "best_val_loss": metadata["best_val_loss"],
        "best_epoch": metadata["best_epoch"],
        "epochs_ran": metadata["epochs_ran"],
        "figure": str(figure_path.relative_to(ROOT_DIR)),
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR)),
    }
    return result


def aggregate_results(results: List[Dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    summary = (
        df.groupby(["model", "horizon"])
        .agg(
            MSE_mean=("MSE", "mean"),
            MSE_std=("MSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            best_epoch_mean=("best_epoch", "mean"),
            runs=("seed", "count"),
        )
        .reset_index()
    )
    return summary


def create_comparison_plots(horizons: List[int], seed: int) -> None:
    pred_dir = ROOT_DIR / "results" / "predictions"
    fig_dir = ROOT_DIR / "results" / "figures"
    for horizon in horizons:
        frames = {}
        for model_name in MODEL_NAMES:
            path = pred_dir / f"{model_name}_h{horizon}_seed{seed}.csv"
            if not path.exists():
                print(f"Skip comparison plot for horizon={horizon}: missing {path}")
                frames = {}
                break
            frames[model_name] = pd.read_csv(path, parse_dates=["date"])
        if not frames:
            continue

        base = frames["lstm"]
        output_path = fig_dir / f"comparison_h{horizon}_seed{seed}.png"
        plot_model_comparison(
            dates=base["date"].values,
            y_true=base["ground_truth"].values,
            predictions={
                "LSTM": frames["lstm"]["prediction"].values,
                "Transformer": frames["transformer"]["prediction"].values,
                "CNN+Transformer": frames["improved"]["prediction"].values,
            },
            output_path=output_path,
            title=f"Model Comparison, horizon={horizon}, seed={seed}",
        )
        print(f"Saved comparison plot to {output_path}")


def main() -> None:
    args = parse_args()
    run_models = selected_models(args.model)
    run_horizons = selected_horizons(args.horizon)

    data_config = DataConfig()
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )
    model_config = ModelConfig()

    if args.smoke_test:
        train_config = replace(train_config, epochs=1, patience=1, batch_size=min(16, args.batch_size))
        if args.max_train_windows is None:
            args.max_train_windows = 64
        if args.max_test_windows is None:
            args.max_test_windows = 8

    daily = build_daily_dataset(data_config, force=args.force_preprocess)
    info = summarize_daily(daily)
    print("Daily dataset:", info)
    print("Train config:", asdict(train_config))

    all_results: List[Dict[str, object]] = []
    metrics_dir = ROOT_DIR / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        metrics_dir / "run_config.json",
        {
            "data": asdict(data_config),
            "train": asdict(train_config),
            "model": asdict(model_config),
            "daily_summary": info,
            "args": vars(args),
        },
    )

    total_runs = len(run_horizons) * len(run_models) * len(args.seeds)
    print(
        f"Experiment plan: models={run_models}, horizons={run_horizons}, "
        f"seeds={args.seeds}, total_runs={total_runs}"
    )

    for horizon in run_horizons:
        window_data = prepare_window_data(daily, data_config, horizon)
        window_data = limit_windows(window_data, args.max_train_windows, args.max_test_windows)
        print(
            f"horizon={horizon}: X_train={window_data.X_train.shape}, "
            f"y_train={window_data.y_train.shape}, X_test={window_data.X_test.shape}, "
            f"y_test={window_data.y_test.shape}"
        )

        for model_name in run_models:
            for seed in args.seeds:
                print(f"Running model={model_name}, horizon={horizon}, seed={seed}")
                result = run_single_experiment(
                    model_name=model_name,
                    horizon=horizon,
                    seed=seed,
                    window_data=window_data,
                    train_config=train_config,
                    model_config=model_config,
                )
                all_results.append(result)
                pd.DataFrame(all_results).to_csv(
                    metrics_dir / "all_runs.csv", index=False, encoding="utf-8-sig"
                )
                print(
                    f"  MSE={result['MSE']:.4f}, MAE={result['MAE']:.4f}, "
                    f"best_epoch={result['best_epoch']}"
                )

    summary = aggregate_results(all_results)
    summary_path = metrics_dir / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nSaved metrics to {summary_path}")

    if not args.no_comparison_plots and run_models == MODEL_NAMES:
        create_comparison_plots(run_horizons, seed=args.seeds[0])


if __name__ == "__main__":
    main()
