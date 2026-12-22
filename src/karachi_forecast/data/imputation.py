from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Monthly Karachi daytime/mean climatology fallback (Tier 3 cold-start guard)
_KARACHI_MONTHLY_CLIMATOLOGY: dict[int, dict[str, float]] = {
    1: {"aqi": 158.0, "temperature_c": 19.0, "humidity_pct": 52.0, "precipitation_mm": 0.0, "rain_probability_pct": 5.0, "uv_index": 2.5, "wind_speed_kmh": 12.0, "wind_direction_deg": 45.0, "surface_pressure_hpa": 1017.0, "cloud_cover_pct": 15.0, "pm2_5": 65.0, "pm10": 135.0, "no2": 36.0, "o3": 42.0},
    2: {"aqi": 145.0, "temperature_c": 21.5, "humidity_pct": 54.0, "precipitation_mm": 0.0, "rain_probability_pct": 5.0, "uv_index": 3.0, "wind_speed_kmh": 14.0, "wind_direction_deg": 240.0, "surface_pressure_hpa": 1015.0, "cloud_cover_pct": 15.0, "pm2_5": 58.0, "pm10": 125.0, "no2": 32.0, "o3": 46.0},
    3: {"aqi": 130.0, "temperature_c": 25.5, "humidity_pct": 58.0, "precipitation_mm": 0.0, "rain_probability_pct": 5.0, "uv_index": 3.8, "wind_speed_kmh": 16.0, "wind_direction_deg": 250.0, "surface_pressure_hpa": 1012.0, "cloud_cover_pct": 12.0, "pm2_5": 48.0, "pm10": 115.0, "no2": 28.0, "o3": 50.0},
    4: {"aqi": 115.0, "temperature_c": 29.0, "humidity_pct": 63.0, "precipitation_mm": 0.0, "rain_probability_pct": 3.0, "uv_index": 4.2, "wind_speed_kmh": 18.0, "wind_direction_deg": 255.0, "surface_pressure_hpa": 1009.0, "cloud_cover_pct": 10.0, "pm2_5": 42.0, "pm10": 110.0, "no2": 24.0, "o3": 48.0},
    5: {"aqi": 102.0, "temperature_c": 31.5, "humidity_pct": 69.0, "precipitation_mm": 0.0, "rain_probability_pct": 3.0, "uv_index": 4.5, "wind_speed_kmh": 22.0, "wind_direction_deg": 255.0, "surface_pressure_hpa": 1005.0, "cloud_cover_pct": 15.0, "pm2_5": 36.0, "pm10": 105.0, "no2": 20.0, "o3": 44.0},
    6: {"aqi": 92.0, "temperature_c": 32.0, "humidity_pct": 74.0, "precipitation_mm": 0.0, "rain_probability_pct": 12.0, "uv_index": 4.4, "wind_speed_kmh": 24.0, "wind_direction_deg": 250.0, "surface_pressure_hpa": 1000.0, "cloud_cover_pct": 35.0, "pm2_5": 32.0, "pm10": 95.0, "no2": 18.0, "o3": 38.0},
    7: {"aqi": 82.0, "temperature_c": 30.5, "humidity_pct": 79.0, "precipitation_mm": 0.2, "rain_probability_pct": 35.0, "uv_index": 3.8, "wind_speed_kmh": 25.0, "wind_direction_deg": 245.0, "surface_pressure_hpa": 999.0, "cloud_cover_pct": 60.0, "pm2_5": 28.0, "pm10": 85.0, "no2": 16.0, "o3": 32.0},
    8: {"aqi": 80.0, "temperature_c": 29.5, "humidity_pct": 80.0, "precipitation_mm": 0.2, "rain_probability_pct": 32.0, "uv_index": 3.6, "wind_speed_kmh": 23.0, "wind_direction_deg": 245.0, "surface_pressure_hpa": 1001.0, "cloud_cover_pct": 60.0, "pm2_5": 26.0, "pm10": 80.0, "no2": 16.0, "o3": 30.0},
    9: {"aqi": 95.0, "temperature_c": 29.5, "humidity_pct": 75.0, "precipitation_mm": 0.0, "rain_probability_pct": 10.0, "uv_index": 3.9, "wind_speed_kmh": 19.0, "wind_direction_deg": 250.0, "surface_pressure_hpa": 1006.0, "cloud_cover_pct": 30.0, "pm2_5": 34.0, "pm10": 92.0, "no2": 21.0, "o3": 38.0},
    10: {"aqi": 132.0, "temperature_c": 28.5, "humidity_pct": 63.0, "precipitation_mm": 0.0, "rain_probability_pct": 4.0, "uv_index": 3.5, "wind_speed_kmh": 13.0, "wind_direction_deg": 255.0, "surface_pressure_hpa": 1011.0, "cloud_cover_pct": 10.0, "pm2_5": 50.0, "pm10": 120.0, "no2": 30.0, "o3": 48.0},
    11: {"aqi": 164.0, "temperature_c": 24.5, "humidity_pct": 53.0, "precipitation_mm": 0.0, "rain_probability_pct": 3.0, "uv_index": 2.8, "wind_speed_kmh": 10.0, "wind_direction_deg": 40.0, "surface_pressure_hpa": 1015.0, "cloud_cover_pct": 8.0, "pm2_5": 70.0, "pm10": 145.0, "no2": 38.0, "o3": 45.0},
    12: {"aqi": 170.0, "temperature_c": 20.5, "humidity_pct": 50.0, "precipitation_mm": 0.0, "rain_probability_pct": 4.0, "uv_index": 2.4, "wind_speed_kmh": 11.0, "wind_direction_deg": 45.0, "surface_pressure_hpa": 1017.0, "cloud_cover_pct": 12.0, "pm2_5": 74.0, "pm10": 150.0, "no2": 40.0, "o3": 42.0},
}

IMPUTED_TARGET_COLS = [
    "aqi",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "rain_probability_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg",
    "surface_pressure_hpa",
    "cloud_cover_pct",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
]


def _circular_interpolate(series: pd.Series, limit: int) -> pd.Series:
    rad = np.deg2rad(pd.to_numeric(series, errors="coerce"))
    sin_s = np.sin(rad).interpolate(method="linear", limit=limit, limit_area="inside")
    cos_s = np.cos(rad).interpolate(method="linear", limit=limit, limit_area="inside")
    interp_deg = (np.rad2deg(np.arctan2(sin_s, cos_s)) + 360.0) % 360.0
    return series.where(series.notna(), interp_deg)


def impute_weather_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply documented 3-tier missing-value imputation on fused hourly observations.

    Tier 1: Linear interpolation (<= 3h gap; circular for wind direction).
    Tier 2: Trailing 14-day same-hour-of-day median (4h-24h gap).
    Tier 3: Karachi monthly climatology fallback (> 24h outage or cold start).
    """
    out = df.sort_values("timestamp_utc").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(out["timestamp_utc"], utc=True)
    ts_pkt = ts_utc.dt.tz_convert("Asia/Karachi")

    missing_before = {col: int(out[col].isna().sum()) for col in IMPUTED_TARGET_COLS if col in out.columns}
    missing_mask_any = pd.Series(False, index=out.index)
    missing_count_row = pd.Series(0, index=out.index)

    for col in IMPUTED_TARGET_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        is_na = out[col].isna()
        missing_mask_any = missing_mask_any | is_na
        missing_count_row = missing_count_row + is_na.astype(int)

    # Tier 1: Short gap linear interpolation (<= 3 hours)
    for col in IMPUTED_TARGET_COLS:
        if col == "wind_direction_deg":
            out[col] = _circular_interpolate(out[col], limit=3)
        elif col == "precipitation_mm":
            out[col] = out[col].interpolate(method="linear", limit=3, limit_area="inside").clip(lower=0.0)
        else:
            out[col] = out[col].interpolate(method="linear", limit=3, limit_area="inside")

    # Tier 2: Diurnal same-hour rolling 14-day median (336h)
    hour_key = ts_pkt.dt.hour
    for col in IMPUTED_TARGET_COLS:
        if not out[col].isna().any():
            continue
        diurnal_median = (
            out.groupby(hour_key)[col]
            .transform(lambda s: s.rolling(window=14, min_periods=1).median())
        )
        out[col] = out[col].fillna(diurnal_median)
        if out[col].isna().any():
            global_hour_med = out.groupby(hour_key)[col].transform("median")
            out[col] = out[col].fillna(global_hour_med)

    # Tier 3: Monthly Karachi climatology fallback
    months = ts_pkt.dt.month
    for col in IMPUTED_TARGET_COLS:
        if not out[col].isna().any():
            continue
        clim = months.map(lambda m: _KARACHI_MONTHLY_CLIMATOLOGY[int(m)][col])
        out[col] = out[col].fillna(clim)

    # Physical night-time UV constraint in Karachi (PKT 19:00..05:00)
    night_mask = (ts_pkt.dt.hour >= 19) | (ts_pkt.dt.hour <= 5)
    out.loc[night_mask & missing_mask_any, "uv_index"] = 0.0

    # Clamp physical bounds
    out["aqi"] = out["aqi"].clip(0.0, 500.0)
    out["humidity_pct"] = out["humidity_pct"].clip(0.0, 100.0)
    out["rain_probability_pct"] = out["rain_probability_pct"].clip(0.0, 100.0)
    out["precipitation_mm"] = out["precipitation_mm"].clip(0.0, 300.0)
    out["uv_index"] = out["uv_index"].clip(0.0, 16.0)
    out["wind_speed_kmh"] = out["wind_speed_kmh"].clip(0.0, 200.0)
    out["wind_direction_deg"] = out["wind_direction_deg"] % 360.0

    out["imputed_flag"] = missing_mask_any.astype(int)
    out["imputed_feature_count"] = missing_count_row.astype(int)

    summary = {
        "rows_total": int(len(out)),
        "rows_with_any_imputation": int(missing_mask_any.sum()),
        "missing_before_by_column": missing_before,
        "missing_after_total": int(sum(out[col].isna().sum() for col in IMPUTED_TARGET_COLS)),
    }
    return out, summary
