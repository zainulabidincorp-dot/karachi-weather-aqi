from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

from karachi_forecast.config import Settings
from karachi_forecast.domain.schemas import PRIMARY_TARGETS, DriftEventRecord
from karachi_forecast.store.base import FeatureStoreBackend

logger = logging.getLogger(__name__)

MONITORED_DRIFT_FEATURES = [
    "aqi",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "rain_probability_pct",
    "uv_index",
    "wind_speed_kmh",
    "pm2_5",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using adaptive quantile bins with Laplace smoothing."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 20 or len(act) < 5:
        return 0.0

    # Keep >= ~8 expected observations per bin in the live sample to prevent empty-bin variance
    effective_bins = max(4, min(bins, len(act) // 8))
    quantiles = np.linspace(0.0, 1.0, effective_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    n_bins = len(edges) - 1
    exp_pct = (exp_counts + 0.5) / (len(exp) + 0.5 * n_bins)
    act_pct = (act_counts + 0.5) / (len(act) + 0.5 * n_bins)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_data_drift(
    reference_df: pd.DataFrame,
    live_df: pd.DataFrame,
    psi_threshold: float = 0.25,
    ks_pvalue_threshold: float = 0.005,
) -> list[DriftEventRecord]:
    """Compare recent live window against training reference using PSI + KS two-sample test."""
    now_iso = datetime.now(timezone.utc).isoformat()
    events: list[DriftEventRecord] = []

    if reference_df.empty or live_df.empty:
        return events

    for col in MONITORED_DRIFT_FEATURES:
        if col not in reference_df.columns or col not in live_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        live_vals = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) < 30 or len(live_vals) < 12:
            continue

        psi = compute_psi(ref_vals, live_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, live_vals)
        # Flag only when distribution shift is materially large (PSI >= threshold)
        # or statistically significant with meaningful KS distance (> 0.25)
        is_drifted = bool(psi >= psi_threshold or (ks_p < ks_pvalue_threshold and ks_stat >= 0.30))
        action = "request_retrain_and_alert" if is_drifted else "none"
        events.append(
            DriftEventRecord(
                event_id=f"dd-{col}-{uuid.uuid4().hex[:8]}",
                timestamp_utc=now_iso,
                metric=col,
                drift_type="data_drift",
                score=round(psi, 4),
                threshold=psi_threshold,
                is_drifted=is_drifted,
                action_taken=action,
            )
        )
    return events


def evaluate_model_drift(
    ledger_df: pd.DataFrame,
    store: FeatureStoreBackend,
    ratio_threshold: float = 1.35,
    min_realized_points: int = 12,
) -> list[DriftEventRecord]:
    """Compare recent realized forecast RMSE against champion model validation RMSE."""
    now_iso = datetime.now(timezone.utc).isoformat()
    events: list[DriftEventRecord] = []
    if ledger_df.empty or "actual_value" not in ledger_df.columns:
        return events

    realized = ledger_df[ledger_df["actual_value"].notna()].copy()
    if realized.empty:
        return events

    for target in PRIMARY_TARGETS:
        sub = realized[realized["metric"] == target].tail(72)
        if len(sub) < min_realized_points:
            continue

        meta_key = "wind_dir_sin" if target == "wind_direction_deg" else target
        champ = store.get_champion_metadata(meta_key)
        if not champ:
            continue
        baseline_val_rmse = float(champ.get("metrics", {}).get("rmse", 0.0))
        if baseline_val_rmse <= 1e-6:
            continue

        if target == "wind_direction_deg":
            diff = (
                pd.to_numeric(sub["predicted_value"], errors="coerce")
                - pd.to_numeric(sub["actual_value"], errors="coerce")
                + 180.0
            ) % 360.0 - 180.0
            live_rmse = float(np.sqrt(np.mean(diff**2)))
        else:
            err = pd.to_numeric(sub["predicted_value"], errors="coerce") - pd.to_numeric(
                sub["actual_value"], errors="coerce"
            )
            live_rmse = float(np.sqrt(np.mean(err**2)))

        ratio = live_rmse / baseline_val_rmse
        is_drifted = bool(ratio >= ratio_threshold)
        events.append(
            DriftEventRecord(
                event_id=f"md-{target}-{uuid.uuid4().hex[:8]}",
                timestamp_utc=now_iso,
                metric=target,
                drift_type="model_drift",
                score=round(ratio, 4),
                threshold=ratio_threshold,
                is_drifted=is_drifted,
                action_taken="request_retrain_and_alert" if is_drifted else "none",
            )
        )
    return events


def trigger_github_retrain_dispatch(settings: Settings) -> dict[str, Any]:
    """Dispatch training_pipeline.yml via GitHub Actions REST API when configured."""
    if not settings.github_token or not settings.github_repository:
        return {"dispatched": False, "reason": "GITHUB_TOKEN or GITHUB_REPOSITORY not set"}

    url = f"https://api.github.com/repos/{settings.github_repository}/actions/workflows/training_pipeline.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {settings.github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        resp = requests.post(url, headers=headers, json={"ref": "main", "inputs": {"reason": "drift_detected"}}, timeout=15)
        if resp.status_code in (200, 201, 204):
            return {"dispatched": True, "status_code": resp.status_code}
        return {"dispatched": False, "status_code": resp.status_code, "detail": resp.text[:200]}
    except Exception as exc:
        logger.warning("GitHub retrain dispatch failed: %s", exc)
        return {"dispatched": False, "reason": str(exc)}
