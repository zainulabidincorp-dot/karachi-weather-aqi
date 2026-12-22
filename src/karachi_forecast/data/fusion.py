from __future__ import annotations

import numpy as np
import pandas as pd

_SOURCE_COLUMNS = [
    "owm_temp_c",
    "owm_humidity_pct",
    "owm_pressure_hpa",
    "owm_wind_speed_kmh",
    "owm_wind_dir_deg",
    "owm_precip_mm",
    "owm_rain_prob_pct",
    "owm_cloud_cover_pct",
    "owm_pm2_5",
    "owm_pm10",
    "owm_no2",
    "owm_o3",
    "owm_so2",
    "owm_co",
    "owm_aqi_epa",
    "aqicn_aqi",
    "aqicn_pm25_subindex",
    "aqicn_pm10_subindex",
    "aqicn_temp_c",
    "aqicn_humidity_pct",
    "aqicn_pressure_hpa",
    "aqicn_wind_speed_kmh",
    "openmeteo_temp_c",
    "openmeteo_humidity_pct",
    "openmeteo_precip_mm",
    "openmeteo_rain_prob_pct",
    "openmeteo_uv_index",
    "openmeteo_wind_speed_kmh",
    "openmeteo_wind_dir_deg",
    "openmeteo_pressure_hpa",
    "openmeteo_cloud_cover_pct",
    "openmeteo_pm2_5",
    "openmeteo_pm10",
    "openmeteo_no2",
    "openmeteo_o3",
    "openmeteo_so2",
    "openmeteo_co",
    "openmeteo_aqi_epa",
]


def _weighted_blend(df: pd.DataFrame, col_weights: list[tuple[str, float]]) -> pd.Series:
    """Weighted average across available non-null columns per row."""
    num = pd.Series(0.0, index=df.index, dtype="float64")
    den = pd.Series(0.0, index=df.index, dtype="float64")
    for col, weight in col_weights:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        mask = vals.notna()
        num = num.where(~mask, num + vals.fillna(0.0) * weight)
        den = den.where(~mask, den + weight)
    result = num / den.replace(0.0, np.nan)
    return result


def _circular_wind_blend(df: pd.DataFrame, col_weights: list[tuple[str, float]]) -> pd.Series:
    """Vector-average wind bearings in degrees to avoid 359/1 wrap-around bias."""
    sin_sum = pd.Series(0.0, index=df.index, dtype="float64")
    cos_sum = pd.Series(0.0, index=df.index, dtype="float64")
    weight_sum = pd.Series(0.0, index=df.index, dtype="float64")

    for col, weight in col_weights:
        if col not in df.columns:
            continue
        deg = pd.to_numeric(df[col], errors="coerce")
        mask = deg.notna()
        rad = np.deg2rad(deg.fillna(0.0))
        sin_sum = sin_sum.where(~mask, sin_sum + np.sin(rad) * weight)
        cos_sum = cos_sum.where(~mask, cos_sum + np.cos(rad) * weight)
        weight_sum = weight_sum.where(~mask, weight_sum + weight)

    angle_rad = np.arctan2(sin_sum, cos_sum)
    angle_deg = (np.rad2deg(angle_rad) + 360.0) % 360.0
    return angle_deg.where(weight_sum > 0.0, np.nan)


def fuse_hourly_sources(
    owm_df: pd.DataFrame | None = None,
    aqicn_df: pd.DataFrame | None = None,
    openmeteo_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Time-align multi-source payloads to a continuous hourly UTC index and fuse metrics."""
    frames = [f.copy() for f in (owm_df, aqicn_df, openmeteo_df) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()

    for frame in frames:
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.floor("h")

    min_ts = min(f["timestamp_utc"].min() for f in frames)
    max_ts = max(f["timestamp_utc"].max() for f in frames)
    grid = pd.DataFrame({"timestamp_utc": pd.date_range(min_ts, max_ts, freq="1h", tz="UTC")})

    merged = grid
    for frame in frames:
        deduped = frame.drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc")
        # Avoid overlapping non-key columns
        new_cols = ["timestamp_utc"] + [c for c in deduped.columns if c != "timestamp_utc" and c not in merged.columns]
        merged = merged.merge(deduped[new_cols], on="timestamp_utc", how="left")

    for col in _SOURCE_COLUMNS:
        if col not in merged.columns:
            merged[col] = np.nan

    # Canonical fused observations
    merged["aqi"] = _weighted_blend(
        merged,
        [("aqicn_aqi", 0.55), ("owm_aqi_epa", 0.30), ("openmeteo_aqi_epa", 0.15)],
    ).clip(0.0, 500.0)

    merged["temperature_c"] = _weighted_blend(
        merged,
        [("owm_temp_c", 0.55), ("openmeteo_temp_c", 0.35), ("aqicn_temp_c", 0.10)],
    )
    merged["humidity_pct"] = _weighted_blend(
        merged,
        [("owm_humidity_pct", 0.55), ("openmeteo_humidity_pct", 0.35), ("aqicn_humidity_pct", 0.10)],
    ).clip(0.0, 100.0)
    merged["precipitation_mm"] = _weighted_blend(
        merged,
        [("owm_precip_mm", 0.50), ("openmeteo_precip_mm", 0.50)],
    ).clip(0.0, 300.0)
    merged["rain_probability_pct"] = _weighted_blend(
        merged,
        [("owm_rain_prob_pct", 0.50), ("openmeteo_rain_prob_pct", 0.50)],
    ).clip(0.0, 100.0)
    merged["uv_index"] = pd.to_numeric(merged["openmeteo_uv_index"], errors="coerce").clip(0.0, 16.0)
    merged["wind_speed_kmh"] = _weighted_blend(
        merged,
        [("owm_wind_speed_kmh", 0.55), ("openmeteo_wind_speed_kmh", 0.35), ("aqicn_wind_speed_kmh", 0.10)],
    ).clip(0.0, 200.0)
    merged["wind_direction_deg"] = _circular_wind_blend(
        merged,
        [("owm_wind_dir_deg", 0.55), ("openmeteo_wind_dir_deg", 0.45)],
    )

    merged["surface_pressure_hpa"] = _weighted_blend(
        merged,
        [("owm_pressure_hpa", 0.55), ("openmeteo_pressure_hpa", 0.35), ("aqicn_pressure_hpa", 0.10)],
    )
    merged["cloud_cover_pct"] = _weighted_blend(
        merged,
        [("owm_cloud_cover_pct", 0.50), ("openmeteo_cloud_cover_pct", 0.50)],
    ).clip(0.0, 100.0)

    merged["pm2_5"] = _weighted_blend(merged, [("owm_pm2_5", 0.60), ("openmeteo_pm2_5", 0.40)])
    merged["pm10"] = _weighted_blend(merged, [("owm_pm10", 0.60), ("openmeteo_pm10", 0.40)])
    merged["no2"] = _weighted_blend(merged, [("owm_no2", 0.60), ("openmeteo_no2", 0.40)])
    merged["o3"] = _weighted_blend(merged, [("owm_o3", 0.60), ("openmeteo_o3", 0.40)])

    aqi_sources = merged[["aqicn_aqi", "owm_aqi_epa", "openmeteo_aqi_epa"]].apply(pd.to_numeric, errors="coerce")
    merged["aqi_source_spread"] = (aqi_sources.max(axis=1) - aqi_sources.min(axis=1)).fillna(0.0)
    merged["active_sources_count"] = (
        merged["owm_temp_c"].notna().astype(int)
        + merged["aqicn_aqi"].notna().astype(int)
        + merged["openmeteo_temp_c"].notna().astype(int)
    )

    return merged.sort_values("timestamp_utc").reset_index(drop=True)
