from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from karachi_forecast.data.features import get_model_feature_columns, split_training_and_inference
from karachi_forecast.domain.schemas import PRIMARY_TARGETS, TARGET_BOUNDS
from karachi_forecast.modeling.baseline import Persistence24hBaseline
from karachi_forecast.modeling.classical import RandomForestForecaster, ResidualForecaster, RidgeForecaster
from karachi_forecast.modeling.deep import LSTMForecaster
from karachi_forecast.modeling.evaluation import (
    circular_wind_metrics,
    regression_metrics,
    time_series_split,
)
from karachi_forecast.modeling.statistical import SarimaxForecaster
from karachi_forecast.store.base import FeatureStoreBackend

logger = logging.getLogger(__name__)

_DIRECT_SCALAR_TARGETS = [t for t in PRIMARY_TARGETS if t != "wind_direction_deg"]
_RESIDUAL_TARGETS = {"temperature_c", "humidity_pct", "wind_dir_sin", "wind_dir_cos"}


def _clip_target(target: str, values: np.ndarray) -> np.ndarray:
    lo, hi = TARGET_BOUNDS.get(target, (-1e9, 1e9))
    return np.clip(values, lo, hi)


def _train_candidates_for_column(
    target_col_name: str,
    base_col_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, tuple[Any, np.ndarray, dict[str, float]]]:
    use_residual = base_col_name in _RESIDUAL_TARGETS

    def _wrap(est: Any) -> Any:
        return ResidualForecaster(base_col_name, est) if use_residual else est

    candidates: dict[str, Any] = {
        "persistence_24h": Persistence24hBaseline(base_col_name),
        "sarimax": SarimaxForecaster(target_col=base_col_name),
        "ridge": _wrap(RidgeForecaster()),
        "random_forest": _wrap(RandomForestForecaster()),
        "lstm": _wrap(LSTMForecaster()),
    }

    results: dict[str, tuple[Any, np.ndarray, dict[str, float]]] = {}
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_val)
        if base_col_name in TARGET_BOUNDS:
            preds = _clip_target(base_col_name, preds)
        metrics = regression_metrics(y_val.to_numpy(dtype=float), preds)
        results[name] = (estimator, preds, metrics)
    return results


def run_training_pipeline(
    store: FeatureStoreBackend,
    val_fraction: float = 0.2,
) -> dict[str, Any]:
    """Fetch features from store, train multi-family models, compare vs baseline, and promote champions."""
    feature_df = store.load_features()
    if feature_df.empty:
        raise RuntimeError("Feature store is empty. Run backfill or hourly ingestion first.")

    train_ready_df, _ = split_training_and_inference(feature_df)
    if len(train_ready_df) < 60:
        raise RuntimeError(f"Insufficient training rows ({len(train_ready_df)}); need at least 60.")

    feature_cols = get_model_feature_columns(train_ready_df)
    train_split, val_split = time_series_split(train_ready_df, val_fraction=val_fraction, purge_hours=24)

    X_train = train_split[feature_cols]
    X_val = val_split[feature_cols]

    # Stored with every model as YYYYMMDD so the registry records its date ranges
    periods = {
        f"{name}_{edge}": float(pd.to_datetime(part["timestamp_utc"], utc=True).agg(func).strftime("%Y%m%d"))
        for name, part in (("train", train_split), ("val", val_split))
        for edge, func in (("start", "min"), ("end", "max"))
    }

    periods["data_rev"] = 2.0

    summary_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 1) Direct scalar targets (AQI, temp, precip_mm, rain_prob, humidity, uv, wind_speed)
        for target in _DIRECT_SCALAR_TARGETS:
            y_train = train_split[f"target_{target}"]
            y_val = val_split[f"target_{target}"]

            candidates = _train_candidates_for_column(
                target_col_name=f"target_{target}",
                base_col_name=target,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            )

            baseline_rmse = candidates["persistence_24h"][2]["rmse"]
            trainable_models = {k: v for k, v in candidates.items() if k not in ("persistence_24h", "sarimax")}
            best_name = min(trainable_models, key=lambda k: trainable_models[k][2]["rmse"])
            best_model, _, best_metrics = trainable_models[best_name]

            current_champ = store.get_champion_metadata(target)
            if current_champ and current_champ.get("model_name") == "sarimax":
                current_champ = None
            if current_champ and "data_rev" not in current_champ.get("metrics", {}):
                current_champ = None
            current_rmse = float(current_champ["metrics"]["rmse"]) if current_champ else float("inf")
            promote = best_metrics["rmse"] < current_rmse

            if promote:
                best_model.fit(train_ready_df[feature_cols], train_ready_df[f"target_{target}"])

            for model_name, (estimator, _, metrics) in candidates.items():
                artifact_file = tmp_path / f"{target}_{model_name}.joblib"
                joblib.dump(estimator, artifact_file)
                is_champ = bool(promote and model_name == best_name)
                enriched = {
                    **metrics,
                    **periods,
                    "baseline_rmse": baseline_rmse,
                    "beats_baseline": float(metrics["rmse"] < baseline_rmse),
                }
                version = store.register_model(
                    target=target,
                    model_name=model_name,
                    artifact_path=str(artifact_file),
                    metrics=enriched,
                    feature_columns=feature_cols,
                    is_champion=is_champ,
                )
                summary_rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "version": version,
                        "rmse": round(metrics["rmse"], 4),
                        "mae": round(metrics["mae"], 4),
                        "r2": round(metrics["r2"], 4),
                        "baseline_rmse": round(baseline_rmse, 4),
                        "promoted": is_champ,
                    }
                )

        # 2) Circular wind direction modeled via target_wind_dir_sin & target_wind_dir_cos
        sin_candidates = _train_candidates_for_column(
            target_col_name="target_wind_dir_sin",
            base_col_name="wind_dir_sin",
            X_train=X_train,
            y_train=train_split["target_wind_dir_sin"],
            X_val=X_val,
            y_val=val_split["target_wind_dir_sin"],
        )
        cos_candidates = _train_candidates_for_column(
            target_col_name="target_wind_dir_cos",
            base_col_name="wind_dir_cos",
            X_train=X_train,
            y_train=train_split["target_wind_dir_cos"],
            X_val=X_val,
            y_val=val_split["target_wind_dir_cos"],
        )

        true_deg = val_split["target_wind_direction_deg"].to_numpy(dtype=float)
        dir_evals: dict[str, dict[str, float]] = {}
        for model_name in sin_candidates:
            sin_pred = sin_candidates[model_name][1]
            cos_pred = cos_candidates[model_name][1]
            deg_pred = (np.rad2deg(np.arctan2(sin_pred, cos_pred)) + 360.0) % 360.0
            dir_evals[model_name] = circular_wind_metrics(true_deg, deg_pred)

        dir_baseline_rmse = dir_evals["persistence_24h"]["rmse"]
        trainable_dir = {k: v for k, v in dir_evals.items() if k not in ("persistence_24h", "sarimax")}
        best_dir_name = min(trainable_dir, key=lambda k: trainable_dir[k]["rmse"])

        champ_sin = store.get_champion_metadata("wind_dir_sin")
        if champ_sin and champ_sin.get("model_name") == "sarimax":
            champ_sin = None
        if champ_sin and "data_rev" not in champ_sin.get("metrics", {}):
            champ_sin = None
        current_dir_rmse = float(champ_sin["metrics"]["rmse"]) if champ_sin else float("inf")
        promote_dir = dir_evals[best_dir_name]["rmse"] < current_dir_rmse

        if promote_dir:
            for part, comp in (("sin", sin_candidates), ("cos", cos_candidates)):
                comp[best_dir_name][0].fit(train_ready_df[feature_cols], train_ready_df[f"target_wind_dir_{part}"])

        for model_name, metrics in dir_evals.items():
            is_champ = bool(promote_dir and model_name == best_dir_name)
            enriched = {
                **metrics,
                **periods,
                "baseline_rmse": dir_baseline_rmse,
                "beats_baseline": float(metrics["rmse"] < dir_baseline_rmse),
            }
            for comp_name, comp_dict in (("wind_dir_sin", sin_candidates), ("wind_dir_cos", cos_candidates)):
                est = comp_dict[model_name][0]
                artifact_file = tmp_path / f"{comp_name}_{model_name}.joblib"
                joblib.dump(est, artifact_file)
                store.register_model(
                    target=comp_name,
                    model_name=model_name,
                    artifact_path=str(artifact_file),
                    metrics=enriched,
                    feature_columns=feature_cols,
                    is_champion=is_champ,
                )
            summary_rows.append(
                {
                    "target": "wind_direction_deg",
                    "model": model_name,
                    "version": "v_pair",
                    "rmse": round(metrics["rmse"], 4),
                    "mae": round(metrics["mae"], 4),
                    "r2": round(metrics["r2"], 4),
                    "baseline_rmse": round(dir_baseline_rmse, 4),
                    "promoted": is_champ,
                }
            )

    return {
        "train_rows": int(len(train_split)),
        "val_rows": int(len(val_split)),
        "feature_count": int(len(feature_cols)),
        "benchmarks": summary_rows,
    }
