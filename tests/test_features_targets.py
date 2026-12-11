import numpy as np
import pandas as pd

from karachi_forecast.data.features import build_feature_matrix, split_training_and_inference
from karachi_forecast.data.imputation import impute_weather_dataframe


def test_targets_shift_24h_and_newest_24h_isolated():
    n = 100
    ts = pd.date_range("2026-10-01T00:00:00Z", periods=n, freq="1h")
    raw = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "aqi": np.arange(n, dtype=float) + 50.0,
            "temperature_c": 27.0 + np.sin(np.arange(n) * 2 * np.pi / 24),
            "humidity_pct": 60.0,
            "precipitation_mm": 0.0,
            "rain_probability_pct": 5.0,
            "uv_index": 2.0,
            "wind_speed_kmh": 14.0,
            "wind_direction_deg": 245.0,
            "surface_pressure_hpa": 1012.0,
            "cloud_cover_pct": 10.0,
            "pm2_5": 35.0,
            "pm10": 80.0,
            "no2": 22.0,
            "o3": 38.0,
        }
    )
    imputed, _ = impute_weather_dataframe(raw)
    feats = build_feature_matrix(imputed, include_targets=True)
    train_df, inf_df = split_training_and_inference(feats)

    # First 24 rows lack 24h lags; last 24 rows lack 24h targets -> 52 trainable rows, 24 inference rows
    assert len(train_df) == 52
    assert len(inf_df) == 24
    assert inf_df["target_aqi"].isna().all()
    assert np.isclose(train_df.loc[0, "target_aqi"], train_df.loc[0, "aqi"] + 24.0)
