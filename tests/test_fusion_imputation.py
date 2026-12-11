import numpy as np
import pandas as pd

from karachi_forecast.data.fusion import fuse_hourly_sources
from karachi_forecast.data.imputation import impute_weather_dataframe


def test_circular_wind_fusion_avoids_wraparound():
    ts = pd.date_range("2026-10-01T00:00:00Z", periods=3, freq="1h")
    owm = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "owm_temp_c": [30.0, 31.0, 32.0],
            "owm_wind_dir_deg": [350.0, 355.0, 10.0],
            "owm_aqi_epa": [110.0, 120.0, 130.0],
        }
    )
    meteo = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "openmeteo_temp_c": [29.0, 30.0, 31.0],
            "openmeteo_wind_dir_deg": [10.0, 5.0, 350.0],
            "openmeteo_aqi_epa": [100.0, 115.0, 125.0],
        }
    )
    fused = fuse_hourly_sources(owm_df=owm, openmeteo_df=meteo)
    assert len(fused) == 3
    # Mean of 350 and 10 must be near 0/360, never 180
    first_dir = fused.loc[0, "wind_direction_deg"]
    assert first_dir < 15.0 or first_dir > 345.0
    assert fused.loc[0, "aqi_source_spread"] == 10.0


def test_three_tier_imputation_fills_all_gaps():
    ts = pd.date_range("2026-10-01T00:00:00Z", periods=72, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "aqi": np.linspace(100.0, 140.0, 72),
            "temperature_c": 28.0 + 4.0 * np.sin(np.arange(72) * 2 * np.pi / 24),
            "humidity_pct": 65.0,
            "precipitation_mm": 0.0,
            "rain_probability_pct": 10.0,
            "uv_index": 3.0,
            "wind_speed_kmh": 15.0,
            "wind_direction_deg": 240.0,
            "surface_pressure_hpa": 1012.0,
            "cloud_cover_pct": 20.0,
            "pm2_5": 42.0,
            "pm10": 95.0,
            "no2": 25.0,
            "o3": 40.0,
        }
    )
    # Short gap (2h), medium gap (8h), and night UV gap
    df.loc[5:6, "temperature_c"] = np.nan
    df.loc[30:37, "aqi"] = np.nan
    df.loc[15, "uv_index"] = np.nan  # 15 UTC = 20 PKT (night)

    imputed, summary = impute_weather_dataframe(df)
    assert summary["missing_after_total"] == 0
    assert summary["rows_with_any_imputation"] >= 10
    assert imputed.loc[15, "uv_index"] == 0.0
    assert 20.0 <= imputed.loc[5, "temperature_c"] <= 35.0
