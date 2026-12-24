import numpy as np
import pandas as pd

from karachi_forecast.data.features import build_feature_matrix
from karachi_forecast.data.imputation import impute_weather_dataframe
from karachi_forecast.modeling.evaluation import circular_wind_metrics, time_series_split
from karachi_forecast.modeling.trainer import run_training_pipeline
from karachi_forecast.store.local_store import LocalStore


def _make_synthetic_karachi_df(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ts = pd.date_range("2026-09-01T00:00:00Z", periods=n, freq="1h")
    hours = np.arange(n, dtype=float)
    diurnal = np.sin(2.0 * np.pi * hours / 24.0)
    raw = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "aqi": np.clip(120.0 + 25.0 * diurnal + rng.normal(0, 4.0, n), 0, 500),
            "temperature_c": 29.0 + 4.5 * diurnal + rng.normal(0, 0.5, n),
            "humidity_pct": np.clip(65.0 - 12.0 * diurnal + rng.normal(0, 2.0, n), 15, 98),
            "precipitation_mm": np.where(rng.random(n) > 0.92, rng.uniform(0.2, 3.0, n), 0.0),
            "rain_probability_pct": np.clip(15.0 + 10.0 * np.cos(2 * np.pi * hours / 24.0), 0, 100),
            "uv_index": np.clip(5.0 * np.maximum(0.0, diurnal), 0, 12),
            "wind_speed_kmh": np.clip(16.0 + 5.0 * diurnal + rng.normal(0, 1.0, n), 0, 60),
            "wind_direction_deg": (245.0 + 15.0 * diurnal + rng.normal(0, 5.0, n)) % 360.0,
            "surface_pressure_hpa": 1011.0 + rng.normal(0, 1.0, n),
            "cloud_cover_pct": np.clip(25.0 + rng.normal(0, 8.0, n), 0, 100),
            "pm2_5": np.clip(45.0 + 12.0 * diurnal + rng.normal(0, 3.0, n), 2, 250),
            "pm10": np.clip(105.0 + 20.0 * diurnal + rng.normal(0, 5.0, n), 5, 400),
            "no2": np.clip(28.0 + 8.0 * diurnal, 2, 150),
            "o3": np.clip(42.0 + 10.0 * diurnal, 5, 180),
        }
    )
    imputed, _ = impute_weather_dataframe(raw)
    return build_feature_matrix(imputed, include_targets=True)


def test_time_split_respects_purge_gap():
    df = _make_synthetic_karachi_df(160)
    tr, va = time_series_split(df, val_fraction=0.2, purge_hours=24)
    gap = (va["timestamp_utc"].min() - tr["timestamp_utc"].max()).total_seconds() / 3600.0
    assert gap >= 24.0


def test_circular_wind_metrics_small_error_across_zero():
    metrics = circular_wind_metrics(np.array([358.0, 2.0]), np.array([1.0, 359.0]))
    assert metrics["mae"] < 4.0


def test_training_pipeline_and_champion_gating(tmp_path):
    store = LocalStore(tmp_path / "data", tmp_path / "artifacts")
    feats = _make_synthetic_karachi_df(160)
    store.save_features(feats)

    res = run_training_pipeline(store=store, val_fraction=0.2)
    assert res["train_rows"] > 40
    assert res["val_rows"] >= 20
    champ_aqi = store.get_champion_metadata("aqi")
    assert champ_aqi is not None
    assert champ_aqi["metrics"]["rmse"] >= 0.0

    # Register an artificially superior champion; next training run must NOT downgrade it
    best_rmse = champ_aqi["metrics"]["rmse"]
    store.register_model(
        target="aqi",
        model_name="synthetic_oracle",
        artifact_path=champ_aqi["artifact_path"],
        metrics={"rmse": 0.0001, "mae": 0.0001, "r2": 0.9999, "baseline_rmse": 10.0, "val_start": 20260901.0},
        feature_columns=champ_aqi["feature_columns"],
        is_champion=True,
    )
    run_training_pipeline(store=store, val_fraction=0.2)
    assert store.get_champion_metadata("aqi")["model_name"] == "synthetic_oracle"
    assert best_rmse > 0.0001
