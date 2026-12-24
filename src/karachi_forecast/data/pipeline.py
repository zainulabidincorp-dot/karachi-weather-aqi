from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from karachi_forecast.config import Settings, get_settings
from karachi_forecast.data.clients import AQICNClient, OpenMeteoClient, OpenWeatherClient
from karachi_forecast.data.features import build_feature_matrix
from karachi_forecast.data.fusion import fuse_hourly_sources
from karachi_forecast.data.imputation import impute_weather_dataframe
from karachi_forecast.store.base import FeatureStoreBackend

logger = logging.getLogger(__name__)


def run_hourly_feature_pipeline(
    store: FeatureStoreBackend,
    settings: Settings | None = None,
    lookback_hours: int = 72,
) -> dict[str, Any]:
    """Ingest latest multi-source observations, fuse, impute, engineer features, and persist."""
    cfg = settings or get_settings()
    owm = OpenWeatherClient(cfg.openweather_api_key, cfg.city_lat, cfg.city_lon)
    aqicn = AQICNClient(cfg.aqicn_api_token, cfg.city_lat, cfg.city_lon)
    meteo = OpenMeteoClient(cfg.city_lat, cfg.city_lon)

    owm_df = owm.fetch_current_hourly()
    aqicn_df = aqicn.fetch_current_hourly()
    meteo_df = meteo.fetch_recent_and_current(past_days=3)

    existing_raw = store.load_raw_observations()
    fused_new = fuse_hourly_sources(owm_df=owm_df, aqicn_df=aqicn_df, openmeteo_df=meteo_df)
    if fused_new.empty and existing_raw.empty:
        raise RuntimeError("No observations fetched from any source and no existing raw history in store.")

    if not existing_raw.empty and not fused_new.empty:
        combined = pd.concat([existing_raw, fused_new], ignore_index=True)
        combined["timestamp_utc"] = pd.to_datetime(combined["timestamp_utc"], utc=True).dt.floor("h")
        combined = combined.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
    elif not existing_raw.empty:
        combined = existing_raw.copy()
    else:
        combined = fused_new.copy()

    # Keep tail window for feature computation, then merge back
    imputed_df, imputation_summary = impute_weather_dataframe(combined)
    feature_df = build_feature_matrix(imputed_df, include_targets=True)

    store.save_raw_observations(combined)
    store.save_features(feature_df)

    latest_ts = pd.to_datetime(feature_df["timestamp_utc"], utc=True).max()
    logger.info("Hourly pipeline finished up to %s (%d rows)", latest_ts, len(feature_df))
    return {
        "latest_timestamp_utc": str(latest_ts),
        "raw_rows": int(len(combined)),
        "feature_rows": int(len(feature_df)),
        "new_rows_fetched": int(len(fused_new)),
        "imputation": imputation_summary,
    }


def run_historical_backfill(
    store: FeatureStoreBackend,
    days: int = 120,
    settings: Settings | None = None,
    end_date_utc: datetime | None = None,
) -> dict[str, Any]:
    """Backfill historical hourly weather & air-quality data through the same feature pipeline."""
    cfg = settings or get_settings()
    end_dt = (end_date_utc or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    meteo = OpenMeteoClient(cfg.city_lat, cfg.city_lon)
    owm = OpenWeatherClient(cfg.openweather_api_key, cfg.city_lat, cfg.city_lon)

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    meteo_hist = meteo.fetch_history(start_date=start_str, end_date=end_str)
    # Include forecast endpoint for the last 48h where archive lags by ~2 days
    meteo_recent = meteo.fetch_recent_and_current(past_days=4)
    if not meteo_hist.empty and not meteo_recent.empty:
        meteo_all = pd.concat([meteo_hist, meteo_recent], ignore_index=True)
        meteo_all = meteo_all.drop_duplicates(subset=["timestamp_utc"], keep="last").sort_values("timestamp_utc")
    else:
        meteo_all = meteo_hist if not meteo_hist.empty else meteo_recent

    owm_hist = owm.fetch_air_pollution_history(start_utc=start_dt, end_utc=end_dt)

    if owm.configured and owm_hist.empty:
        raise RuntimeError("OpenWeather pollution history is empty; live AQI would not match training data.")

    fused = fuse_hourly_sources(owm_df=owm_hist, openmeteo_df=meteo_all)
    if fused.empty:
        raise RuntimeError("Historical backfill returned zero rows from Open-Meteo / OpenWeather.")

    imputed_df, imputation_summary = impute_weather_dataframe(fused)
    feature_df = build_feature_matrix(imputed_df, include_targets=True)

    store.save_raw_observations(fused)
    store.save_features(feature_df)

    logger.info("Backfill complete: %d hourly records (%s -> %s)", len(feature_df), start_str, end_str)
    return {
        "start_date": start_str,
        "end_date": end_str,
        "total_rows": int(len(feature_df)),
        "trainable_rows": int(feature_df["target_aqi"].notna().sum()),
        "inference_only_rows": int(feature_df["target_aqi"].isna().sum()),
        "imputation": imputation_summary,
    }
