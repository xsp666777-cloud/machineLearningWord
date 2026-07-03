from dataclasses import dataclass, field
from pathlib import Path
from typing import List


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class DataConfig:
    power_path: Path = ROOT_DIR / "household_power_consumption.txt"
    weather_path: Path = ROOT_DIR / "MENSQ_92_previous-1950-2024.csv"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    processed_path: Path = ROOT_DIR / "data" / "processed" / "daily_power_weather.csv"
    train_ratio: float = 0.8
    input_len: int = 90
    target_col: str = "global_active_power"
    preferred_weather_station: str = "SURESNES"
    weather_cols: List[str] = field(
        default_factory=lambda: ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]
    )


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 80
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 12
    val_ratio: float = 0.15
    num_workers: int = 0
    grad_clip: float = 1.0
    device: str = "auto"


@dataclass
class ModelConfig:
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    transformer_d_model: int = 128
    transformer_nhead: int = 4
    transformer_num_layers: int = 3
    transformer_dim_feedforward: int = 256
    transformer_dropout: float = 0.15
    improved_d_model: int = 128
    improved_nhead: int = 4
    improved_num_layers: int = 3
    improved_dim_feedforward: int = 256
    improved_dropout: float = 0.15
    improved_conv_kernel: int = 5
