from __future__ import annotations

import numpy as np
import pandas as pd

from karachi_forecast.domain.schemas import ALL_TARGET_COLUMNS, PRIMARY_TARGETS

_CORE_SIGNAL_COLS = [
    "aqi",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "rain_probability_pct",
    "uv_index",
    "wind_speed_kmh",
    "pm2_5",
]


def _dew_point_c(temp_c: pd.Series, humidity_pct: pd.Series) -> pd.Series:
    rh = humidity_pct.clip(lower=1.0, upper=100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def _heat_index_c(temp_c: pd.Series, humidity_pct: pd.Series) -> pd.Series:
    # Steadman/NOAA approximation valid across Karachi warm conditions
    tf = temp_c * 9.0 / 5.0 + 32.0
    rh = humidity_pct.clip(0.0, 100.0)
    hi_f = (
        -42.379
        + 2.04901523 * tf
        + 10.14333127 * rh
        - 0.22475541 * tf * rh
        - 0.00683783 * (tf**2)
        - 0.05481717 * (rh**2)
        + 0.00122874 * (tf**2) * rh
        + 0.00085282 * tf * (rh**2)
        - 0.00000199 * (tf**2) * (rh**2)
    )
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    return np.where(temp_c >= 26.7, hi_c, temp_c)


def build_feature_matrix(
    imputed_df: pd.DataFrame,
    include_targets: bool = True,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Create calendar encodings, lags, rate-of-change, rolling windows, and 24h-shifted targets."""
    df = imputed_df.sort_values("timestamp_utc").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(df["timestamp_utc"], utc=True)
    ts_pkt = ts_utc.dt.tz_convert("Asia/Karachi")

    df["timestamp_utc"] = ts_utc
    extra: dict[str, pd.Series | np.ndarray] = {}
    hour_pkt = ts_pkt.dt.hour
    dow = ts_pkt.dt.day_of_week
    month = ts_pkt.dt.month

    extra["hour_pkt"] = hour_pkt
    extra["day_of_week"] = dow
    extra["month"] = month
    extra["is_weekend"] = (dow >= 5).astype(int)

    extra["hour_sin"] = np.sin(2.0 * np.pi * hour_pkt / 24.0)
    extra["hour_cos"] = np.cos(2.0 * np.pi * hour_pkt / 24.0)
    extra["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    extra["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    extra["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    extra["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    wind_rad = np.deg2rad(df["wind_direction_deg"])
    wind_dir_sin = np.sin(wind_rad)
    wind_dir_cos = np.cos(wind_rad)
    extra["wind_dir_sin"] = wind_dir_sin
    extra["wind_dir_cos"] = wind_dir_cos
    extra["wind_u"] = -df["wind_speed_kmh"] * wind_dir_sin
    extra["wind_v"] = -df["wind_speed_kmh"] * wind_dir_cos

    extra["dew_point_c"] = _dew_point_c(df["temperature_c"], df["humidity_pct"])
    extra["heat_index_c"] = _heat_index_c(df["temperature_c"], df["humidity_pct"])
    extra["pm25_pm10_ratio"] = (df["pm2_5"] / df["pm10"].replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.5)

    for col in _CORE_SIGNAL_COLS:
        for lag in (1, 3, 6, 12, 24):
            extra[f"{col}_lag_{lag}h"] = df[col].shift(lag)
        for roc in (1, 3, 6):
            extra[f"{col}_roc_{roc}h"] = df[col] - df[col].shift(roc)
        extra[f"{col}_roll_mean_6h"] = df[col].rolling(window=6, min_periods=1).mean()
        extra[f"{col}_roll_mean_24h"] = df[col].rolling(window=24, min_periods=1).mean()
        extra[f"{col}_roll_std_24h"] = df[col].rolling(window=24, min_periods=1).std().fillna(0.0)

    # Wind direction cyclical lags for circular dynamics
    for lag in (1, 6, 24):
        extra[f"wind_dir_sin_lag_{lag}h"] = wind_dir_sin.shift(lag)
        extra[f"wind_dir_cos_lag_{lag}h"] = wind_dir_cos.shift(lag)

    if include_targets:
        for col in PRIMARY_TARGETS:
            extra[f"target_{col}"] = df[col].shift(-horizon_hours)
        extra["target_wind_dir_sin"] = wind_dir_sin.shift(-horizon_hours)
        extra["target_wind_dir_cos"] = wind_dir_cos.shift(-horizon_hours)

    return pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)


def get_model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric predictor columns excluding timestamps, target shifts, and raw source redundancy."""
    excluded_prefixes = ("target_", "owm_", "aqicn_", "openmeteo_")
    # source-availability columns differ between backfill and live rows
    excluded_exact = {"timestamp_utc", "aqi_source_spread", "active_sources_count"}
    cols: list[str] = []
    for col in df.columns:
        if col in excluded_exact or col.startswith(excluded_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def split_training_and_inference(feature_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows with valid 24h-shifted targets from the newest 24h inference-only window."""
    has_targets = feature_df[ALL_TARGET_COLUMNS].notna().all(axis=1)
    # Require 24h lookback features to avoid cold-start NaNs in lags
    feature_cols = get_model_feature_columns(feature_df)
    has_features = feature_df[feature_cols].notna().all(axis=1)

    train_df = feature_df[has_targets & has_features].copy().reset_index(drop=True)
    inference_df = feature_df[~has_targets & has_features].copy().reset_index(drop=True)
    if inference_df.empty:
        # If series is very short, keep latest valid feature rows
        inference_df = feature_df[has_features].tail(24).copy().reset_index(drop=True)
    return train_df, inference_df
