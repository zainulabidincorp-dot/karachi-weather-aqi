from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def time_series_split(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    purge_hours: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation split with a 24h purge gap to prevent target overlap."""
    ordered = df.sort_values("timestamp_utc").reset_index(drop=True)
    n = len(ordered)
    if n < 72:
        split_idx = max(1, int(n * (1.0 - val_fraction)))
        return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()

    val_size = max(24, int(n * val_fraction))
    train_end = max(24, n - val_size - purge_hours)
    val_start = train_end + purge_hours
    return ordered.iloc[:train_end].copy(), ordered.iloc[val_start:].copy()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    if not mask.any():
        return {"rmse": float("inf"), "mae": float("inf"), "r2": float("-inf")}
    y_t = y_t[mask]
    y_p = y_p[mask]
    rmse = float(root_mean_squared_error(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if np.var(y_t) > 1e-12 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def circular_wind_metrics(true_deg: np.ndarray, pred_deg: np.ndarray) -> dict[str, float]:
    """Evaluate 0-360 degree wind bearings using shortest angular difference."""
    diff = (np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float) + 180.0) % 360.0 - 180.0
    rmse = float(math.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    # Cosine skill score analogous to R2 for directional vectors
    rad_t = np.deg2rad(true_deg)
    rad_p = np.deg2rad(pred_deg)
    r2_cos = float(r2_score(np.cos(rad_t), np.cos(rad_p))) if np.var(np.cos(rad_t)) > 1e-12 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2_cos}
