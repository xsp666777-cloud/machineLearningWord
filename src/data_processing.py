from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import DataConfig


POWER_RENAME = {
    "Global_active_power": "global_active_power",
    "Global_reactive_power": "global_reactive_power",
    "Voltage": "voltage",
    "Global_intensity": "global_intensity",
    "Sub_metering_1": "sub_metering_1",
    "Sub_metering_2": "sub_metering_2",
    "Sub_metering_3": "sub_metering_3",
}


@dataclass
class WindowData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_dates: np.ndarray
    feature_cols: List[str]
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    daily: pd.DataFrame


def _safe_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def preprocess_power_data(power_path: Path) -> pd.DataFrame:
    usecols = [
        "Date",
        "Time",
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    power = pd.read_csv(
        power_path,
        sep=";",
        usecols=usecols,
        na_values="?",
        low_memory=False,
    )
    power = power.rename(columns=POWER_RENAME)
    value_cols = list(POWER_RENAME.values())
    power = _safe_numeric(power, value_cols)

    power["datetime"] = pd.to_datetime(
        power["Date"] + " " + power["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    power = power.drop(columns=["Date", "Time"]).dropna(subset=["datetime"])
    power = power.sort_values("datetime").set_index("datetime")

    # Interpolate minute-level gaps before daily aggregation.
    power[value_cols] = power[value_cols].interpolate(method="time", limit_direction="both")

    # In the original UCI data, active power is kW per minute and sub-metering is Wh.
    power["sub_metering_remainder"] = (
        power["global_active_power"] * 1000.0 / 60.0
        - power["sub_metering_1"]
        - power["sub_metering_2"]
        - power["sub_metering_3"]
    )

    daily = pd.DataFrame(
        {
            "global_active_power": power["global_active_power"].resample("D").sum(),
            "global_reactive_power": power["global_reactive_power"].resample("D").sum(),
            "sub_metering_1": power["sub_metering_1"].resample("D").sum(),
            "sub_metering_2": power["sub_metering_2"].resample("D").sum(),
            "sub_metering_3": power["sub_metering_3"].resample("D").sum(),
            "sub_metering_remainder": power["sub_metering_remainder"].resample("D").sum(),
            "voltage": power["voltage"].resample("D").mean(),
            "global_intensity": power["global_intensity"].resample("D").mean(),
        }
    )
    daily = daily.reset_index().rename(columns={"datetime": "date"})
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")

    feature_cols = [col for col in daily.columns if col != "date"]
    daily[feature_cols] = daily[feature_cols].interpolate(limit_direction="both")
    return daily


def _select_weather_station(weather: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    period = weather[(weather["AAAAMM"] >= 200612) & (weather["AAAAMM"] <= 201011)].copy()
    if period.empty:
        raise ValueError("Weather file does not contain the assignment period 200612-201011.")

    preferred = period[
        period["NOM_USUEL"].astype(str).str.upper().str.contains(
            config.preferred_weather_station.upper(), na=False
        )
    ]
    if not preferred.empty:
        return preferred.copy()

    quality_cols = ["RR", "NBJRR1", "NBJRR5", "NBJRR10"]
    station_scores = (
        period.groupby(["NUM_POSTE", "NOM_USUEL"], dropna=False)[quality_cols]
        .count()
        .min(axis=1)
        .sort_values(ascending=False)
    )
    best_station = station_scores.index[0]
    selected = period[
        (period["NUM_POSTE"] == best_station[0]) & (period["NOM_USUEL"] == best_station[1])
    ]
    return selected.copy()


def preprocess_weather_data(weather_path: Path, config: DataConfig) -> pd.DataFrame:
    cols = ["NUM_POSTE", "NOM_USUEL", "AAAAMM"] + config.weather_cols
    weather = pd.read_csv(weather_path, sep=";", usecols=cols, low_memory=False)
    weather = _safe_numeric(weather, ["AAAAMM"] + config.weather_cols)
    weather = weather.dropna(subset=["AAAAMM"])
    weather["AAAAMM"] = weather["AAAAMM"].astype(int)

    selected = _select_weather_station(weather, config)
    selected = selected.sort_values("AAAAMM").drop_duplicates("AAAAMM", keep="first")

    selected["year_month"] = pd.to_datetime(
        selected["AAAAMM"].astype(str), format="%Y%m", errors="coerce"
    )
    selected = selected[["year_month", "NUM_POSTE", "NOM_USUEL"] + config.weather_cols]

    # The assignment states RR is recorded in tenths of millimetres.
    # The downloaded data may already look decimal; applying the requested conversion
    # keeps the pipeline aligned with the assignment statement.
    selected["RR"] = selected["RR"] / 10.0
    for col in config.weather_cols:
        selected[col] = pd.to_numeric(selected[col], errors="coerce")

    selected[config.weather_cols] = selected[config.weather_cols].interpolate(
        limit_direction="both"
    )
    selected[config.weather_cols] = selected[config.weather_cols].fillna(0.0)
    return selected


def build_daily_dataset(config: DataConfig, force: bool = False) -> pd.DataFrame:
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    if config.processed_path.exists() and not force:
        daily = pd.read_csv(config.processed_path, parse_dates=["date", "year_month"])
        return daily

    power_daily = preprocess_power_data(config.power_path)
    weather = preprocess_weather_data(config.weather_path, config)

    power_daily["year_month"] = power_daily["date"].dt.to_period("M").dt.to_timestamp()
    daily = power_daily.merge(weather, on="year_month", how="left")
    daily = daily.sort_values("date").reset_index(drop=True)

    weather_cols = config.weather_cols
    daily[weather_cols] = daily[weather_cols].interpolate(limit_direction="both").fillna(0.0)
    daily["weather_station"] = daily["NOM_USUEL"].fillna(method="ffill").fillna(method="bfill")
    daily["weather_station_id"] = daily["NUM_POSTE"].fillna(method="ffill").fillna(method="bfill")
    daily = daily.drop(columns=["NOM_USUEL", "NUM_POSTE"])

    numeric_cols = daily.select_dtypes(include=[np.number]).columns.tolist()
    daily[numeric_cols] = daily[numeric_cols].replace([np.inf, -np.inf], np.nan)
    daily[numeric_cols] = daily[numeric_cols].interpolate(limit_direction="both").fillna(0.0)

    daily.to_csv(config.processed_path, index=False, encoding="utf-8-sig")
    return daily


def get_feature_columns(daily: pd.DataFrame, target_col: str) -> List[str]:
    excluded = {"date", "year_month", "weather_station", "weather_station_id"}
    cols = [
        col
        for col in daily.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(daily[col])
    ]
    if target_col not in cols:
        raise ValueError(f"Target column {target_col!r} not found in daily dataset.")
    return cols


def create_windows(
    values: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray,
    input_len: int,
    horizon: int,
    start_min: int,
    start_max: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, y_dates = [], [], []
    for start in range(start_min, start_max + 1):
        input_end = start + input_len
        output_end = input_end + horizon
        if output_end > len(values):
            break
        X.append(values[start:input_end])
        y.append(target[input_end:output_end])
        y_dates.append(dates[input_end:output_end])
    if not X:
        raise ValueError(
            f"No windows generated for input_len={input_len}, horizon={horizon}, "
            f"start_min={start_min}, start_max={start_max}, data_len={len(values)}."
        )
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(y_dates)


def prepare_window_data(
    daily: pd.DataFrame,
    config: DataConfig,
    horizon: int,
) -> WindowData:
    daily = daily.sort_values("date").reset_index(drop=True).copy()
    feature_cols = get_feature_columns(daily, config.target_col)
    target_idx = feature_cols.index(config.target_col)

    n = len(daily)
    requested_split_idx = int(n * config.train_ratio)
    latest_target_start = n - horizon
    split_idx = min(requested_split_idx, latest_target_start)
    if split_idx <= config.input_len + horizon:
        raise ValueError(
            f"Not enough daily rows ({n}) for input_len={config.input_len} and horizon={horizon}."
        )
    min_test_start = max(0, split_idx - config.input_len)

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    train_features_raw = daily.loc[: split_idx - 1, feature_cols].values
    train_target_raw = daily.loc[: split_idx - 1, [config.target_col]].values
    feature_scaler.fit(train_features_raw)
    target_scaler.fit(train_target_raw)

    features_scaled = feature_scaler.transform(daily[feature_cols].values).astype(np.float32)
    target_scaled = target_scaler.transform(daily[[config.target_col]].values).reshape(-1).astype(
        np.float32
    )
    dates = daily["date"].values

    train_start_max = split_idx - config.input_len - horizon
    test_start_max = n - config.input_len - horizon

    X_train, y_train, _ = create_windows(
        features_scaled,
        target_scaled,
        dates,
        config.input_len,
        horizon,
        0,
        train_start_max,
    )
    X_test, y_test, test_dates = create_windows(
        features_scaled,
        target_scaled,
        dates,
        config.input_len,
        horizon,
        min_test_start,
        test_start_max,
    )

    # Ensure the target column appears in the input; the index is useful for diagnostics.
    _ = target_idx
    return WindowData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_dates=test_dates,
        feature_cols=feature_cols,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        daily=daily,
    )


def inverse_target(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    original_shape = values.shape
    restored = scaler.inverse_transform(values.reshape(-1, 1)).reshape(original_shape)
    return restored


def summarize_daily(daily: pd.DataFrame) -> Dict[str, object]:
    return {
        "rows": len(daily),
        "start_date": str(daily["date"].min().date()),
        "end_date": str(daily["date"].max().date()),
        "weather_station": str(daily["weather_station"].dropna().iloc[0])
        if "weather_station" in daily and daily["weather_station"].notna().any()
        else "unknown",
    }
