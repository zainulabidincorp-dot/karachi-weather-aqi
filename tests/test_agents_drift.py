import numpy as np
import pandas as pd

from karachi_forecast.agents.drift import compute_psi, evaluate_data_drift, evaluate_model_drift
from karachi_forecast.agents.graph import run_agent_cycle
from karachi_forecast.config import Settings
from karachi_forecast.data.features import build_feature_matrix
from karachi_forecast.data.imputation import impute_weather_dataframe
from karachi_forecast.domain.hazards import evaluate_metric_hazards
from karachi_forecast.modeling.trainer import run_training_pipeline
from karachi_forecast.store.local_store import LocalStore


def _make_synthetic_karachi_df(n: int = 160) -> pd.DataFrame:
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


def test_fixed_hazard_rules_cover_all_six_metrics():
    summary = {
        "aqi": {"max": 215.0, "min": 90.0, "mean": 155.0},
        "temperature_c": {"max": 42.5, "min": 29.0, "mean": 36.0},
        "precipitation_mm": {"max": 12.0, "min": 0.0, "mean": 2.0},
        "rain_probability_pct": {"max": 85.0, "min": 10.0, "mean": 45.0},
        "humidity_pct": {"max": 88.0, "min": 50.0, "mean": 70.0},
        "uv_index": {"max": 11.2, "min": 0.0, "mean": 4.5},
        "wind_speed_kmh": {"max": 52.0, "min": 12.0, "mean": 28.0},
    }
    findings = evaluate_metric_hazards(summary)
    metrics_triggered = {f.metric for f in findings}
    assert {"aqi", "temperature_c", "precipitation_mm", "humidity_pct", "uv_index", "wind_speed_kmh"} <= metrics_triggered


def test_psi_detects_distribution_shift():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"aqi": rng.normal(100, 10, 200), "temperature_c": rng.normal(28, 2, 200)})
    shifted = pd.DataFrame({"aqi": rng.normal(190, 12, 48), "temperature_c": rng.normal(28, 2, 48)})
    assert compute_psi(ref["aqi"].to_numpy(), shifted["aqi"].to_numpy()) > 0.25
    events = evaluate_data_drift(ref, shifted)
    by_metric = {e.metric: e for e in events}
    assert by_metric["aqi"].is_drifted is True
    assert by_metric["temperature_c"].is_drifted is False


def test_full_langgraph_agent_cycle_with_fallback_logging(tmp_path):
    settings = Settings(
        groq_api_key="",  # Force fallback path and verify failure/fallback logging
        storage_backend="local",
        local_data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    store = LocalStore(settings.local_data_dir, settings.artifacts_dir)
    feats = _make_synthetic_karachi_df(160)
    store.save_raw_observations(feats)
    store.save_features(feats)
    run_training_pipeline(store=store, val_fraction=0.2)

    state = run_agent_cycle(store=store, settings=settings)
    assert len(state["forecast_rows"]) == 24 * 8
    assert state["weather_report"]
    assert set(["general_public", "sensitive_groups", "outdoor_workers"]) <= set(state["alerts_payload"].keys())

    calls_df = store.load_agent_call_logs()
    failures_df = store.load_agent_failure_logs()
    assert len(calls_df) == 2
    assert len(failures_df) == 2
    assert not store.load_forecast_ledger().empty
    assert not store.load_drift_events().empty

    # Verify model drift catches degraded ledger predictions
    degraded_ledger = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "issued_at_utc": "2026-10-01T00:00:00Z",
                "target_timestamp_utc": f"2026-10-02T{h:02d}:00:00Z",
                "horizon_h": h + 1,
                "metric": "aqi",
                "model_name": "ridge",
                "model_version": "v1",
                "predicted_value": 450.0,
                "actual_value": 100.0,
            }
            for h in range(16)
        ]
    )
    md_events = evaluate_model_drift(degraded_ledger, store)
    assert any(e.metric == "aqi" and e.is_drifted for e in md_events)
