from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from karachi_forecast.domain.epa_aqi import aqi_category
from karachi_forecast.domain.schemas import PRIMARY_TARGETS
from karachi_forecast.store.base import FeatureStoreBackend

_EDA_METRICS = PRIMARY_TARGETS + ["pm2_5", "pm10", "surface_pressure_hpa"]


def compute_eda_summary(feature_df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics, diurnal cycles, correlations, and EPA AQI breakdown."""
    if feature_df.empty:
        return {}

    df = feature_df.copy()
    ts_pkt = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert("Asia/Karachi")
    df["hour_pkt"] = ts_pkt.dt.hour

    stats: dict[str, dict[str, float]] = {}
    for col in _EDA_METRICS:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        stats[col] = {
            "count": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "p25": round(float(s.quantile(0.25)), 3),
            "median": round(float(s.median()), 3),
            "p75": round(float(s.quantile(0.75)), 3),
            "max": round(float(s.max()), 3),
            "skew": round(float(s.skew()), 3) if len(s) > 2 else 0.0,
        }

    # Diurnal profiles (0-23 PKT)
    diurnal_cols = [c for c in PRIMARY_TARGETS if c in df.columns]
    diurnal = (
        df.groupby("hour_pkt")[diurnal_cols]
        .mean(numeric_only=True)
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    # Pearson correlation matrix across core meteorological/pollutant variables
    corr_cols = [c for c in PRIMARY_TARGETS + ["pm2_5", "pm10"] if c in df.columns]
    corr_df = df[corr_cols].corr(numeric_only=True).round(3).fillna(0.0)
    correlation = {
        "columns": list(corr_df.columns),
        "matrix": corr_df.values.tolist(),
    }

    # US-EPA AQI category distribution
    aqi_series = pd.to_numeric(df.get("aqi"), errors="coerce").dropna()
    cat_counts: dict[str, int] = {}
    for val in aqi_series:
        label, _ = aqi_category(float(val))
        cat_counts[label] = cat_counts.get(label, 0) + 1

    imputed_rows = int(df["imputed_flag"].sum()) if "imputed_flag" in df.columns else 0
    return {
        "total_hours": int(len(df)),
        "start_utc": str(pd.to_datetime(df["timestamp_utc"], utc=True).min()),
        "end_utc": str(pd.to_datetime(df["timestamp_utc"], utc=True).max()),
        "imputed_rows": imputed_rows,
        "imputed_pct": round(100.0 * imputed_rows / max(1, len(df)), 2),
        "summary_stats": stats,
        "diurnal_profile": diurnal,
        "correlation": correlation,
        "aqi_category_counts": cat_counts,
    }


def generate_eda_artifacts(store: FeatureStoreBackend, output_dir: Path | None = None) -> dict[str, Any]:
    df = store.load_features()
    summary = compute_eda_summary(df)
    target_dir = Path(output_dir) if output_dir else Path("artifacts") / "eda"
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
