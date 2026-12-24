"""Use the 24h persistence forecast whenever a champion model cannot be trusted."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FALLBACK_NAME = "persistence_fallback"
_UNSAFE_MODELS = {"sarimax"}  # forecasts from the end of its training window, not from the inputs
_MIN_SCORED_HOURS = 12


def _loses_to_persistence(ledger: pd.DataFrame, metric: str, version) -> bool:
    if ledger.empty or "actual_value" not in ledger.columns:
        return False
    rows = ledger[(ledger["metric"] == metric) & ledger["actual_value"].notna()].copy()
    rows["target"] = pd.to_datetime(rows["target_timestamp_utc"], utc=True, format="ISO8601")
    actuals = rows.drop_duplicates("target", keep="last").set_index("target")["actual_value"].astype(float)
    mine = rows[rows["model_version"] == version].drop_duplicates("target", keep="last")
    previous = actuals.reindex(mine["target"] - pd.Timedelta(hours=24)).to_numpy()
    actual = mine["actual_value"].to_numpy(dtype=float)
    valid = np.isfinite(previous)
    if valid.sum() < _MIN_SCORED_HOURS:
        return False
    model_mae = np.abs(mine["predicted_value"].to_numpy(dtype=float) - actual)[valid].mean()
    return bool(model_mae > np.abs(previous - actual)[valid].mean())


def safe_predict(store, metric: str, inputs: pd.DataFrame, feature_cols: list[str], ledger: pd.DataFrame):
    """Return (predictions, model_name, model_version) for one metric."""
    persistence = pd.to_numeric(inputs[metric], errors="coerce").to_numpy(dtype=float)
    try:
        model, meta = store.load_champion_model(metric)
        name, version = meta["model_name"], meta["version"]
        if name in _UNSAFE_MODELS:
            reason = f"{name} is not safe for live forecasts"
        elif _loses_to_persistence(ledger, metric, version):
            reason = f"{name} {version} is losing to persistence on live data"
        else:
            preds = np.asarray(model.predict(inputs[meta.get("feature_columns", feature_cols)]), dtype=float)
            if len(preds) == len(inputs) and np.isfinite(preds).all():
                return preds, name, version
            reason = "model returned invalid values"
    except Exception as exc:
        reason = f"model failed: {exc}"
    logger.warning("Fallback for %s: %s", metric, reason)
    return persistence, FALLBACK_NAME, "fallback"
