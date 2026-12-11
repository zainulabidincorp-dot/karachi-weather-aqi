from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from karachi_forecast.data.features import get_model_feature_columns, split_training_and_inference
from karachi_forecast.domain.schemas import PRIMARY_TARGETS
from karachi_forecast.modeling.classical import RandomForestForecaster, RidgeForecaster
from karachi_forecast.store.base import FeatureStoreBackend

logger = logging.getLogger(__name__)
logging.getLogger("shap").setLevel(logging.WARNING)


def explain_target_model(
    store: FeatureStoreBackend,
    target: str,
    top_k: int = 12,
    background_size: int = 60,
) -> dict[str, Any]:
    """Compute global/local SHAP attributions and local LIME explanation for a champion model."""
    feature_df = store.load_features()
    train_df, inference_df = split_training_and_inference(feature_df)
    if train_df.empty or inference_df.empty:
        raise RuntimeError("Insufficient rows in feature store for explainability.")

    meta_key = "wind_dir_sin" if target == "wind_direction_deg" else target
    model, meta = store.load_champion_model(meta_key)
    feature_cols: list[str] = meta.get("feature_columns") or get_model_feature_columns(train_df)

    bg_df = train_df[feature_cols].tail(min(len(train_df), 250)).copy()
    sample_bg = bg_df.sample(n=min(len(bg_df), background_size), random_state=42)
    explain_row = inference_df[feature_cols].tail(1).copy()

    # SHAP attribution
    shap_values_local: np.ndarray
    if isinstance(model, RandomForestForecaster):
        explainer = shap.TreeExplainer(model.model)
        sv = explainer.shap_values(sample_bg.to_numpy(dtype=float))
        sv_local = explainer.shap_values(explain_row.to_numpy(dtype=float))
        shap_matrix = np.asarray(sv, dtype=float)
        shap_values_local = np.asarray(sv_local, dtype=float).reshape(-1)
    elif isinstance(model, RidgeForecaster):
        scaler = model.pipeline.named_steps["scaler"]
        ridge = model.pipeline.named_steps["model"]
        bg_scaled = scaler.transform(sample_bg.to_numpy(dtype=float))
        row_scaled = scaler.transform(explain_row.to_numpy(dtype=float))
        explainer = shap.LinearExplainer(ridge, bg_scaled)
        shap_matrix = np.asarray(explainer.shap_values(bg_scaled), dtype=float)
        shap_values_local = np.asarray(explainer.shap_values(row_scaled), dtype=float).reshape(-1)
    else:
        # Model-agnostic KernelExplainer for SARIMAX / LSTM / baseline
        bg_summary = shap.kmeans(sample_bg.to_numpy(dtype=float), min(15, len(sample_bg)))

        def _predict_np(arr: np.ndarray) -> np.ndarray:
            frame = pd.DataFrame(arr, columns=feature_cols)
            return np.asarray(model.predict(frame), dtype=float)

        explainer = shap.KernelExplainer(_predict_np, bg_summary)
        eval_slice = sample_bg.tail(min(20, len(sample_bg))).to_numpy(dtype=float)
        shap_matrix = np.asarray(explainer.shap_values(eval_slice, nsamples=60), dtype=float)
        shap_values_local = np.asarray(
            explainer.shap_values(explain_row.to_numpy(dtype=float), nsamples=80),
            dtype=float,
        ).reshape(-1)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:top_k]
    shap_global = [
        {
            "feature": feature_cols[i],
            "mean_abs_shap": round(float(mean_abs_shap[i]), 5),
            "local_shap": round(float(shap_values_local[i]), 5),
            "feature_value": round(float(explain_row.iloc[0, i]), 4),
        }
        for i in top_idx
    ]

    # LIME local tabular explanation
    def _lime_predict(arr: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(arr, columns=feature_cols)
        return np.asarray(model.predict(frame), dtype=float)

    lime_explainer = LimeTabularExplainer(
        training_data=bg_df.to_numpy(dtype=float),
        feature_names=feature_cols,
        mode="regression",
        random_state=42,
    )
    lime_exp = lime_explainer.explain_instance(
        data_row=explain_row.iloc[0].to_numpy(dtype=float),
        predict_fn=_lime_predict,
        num_features=top_k,
        num_samples=500,
    )
    lime_local = [
        {"rule": rule, "weight": round(float(weight), 5)}
        for rule, weight in lime_exp.as_list()
    ]

    return {
        "target": target,
        "model_name": meta["model_name"],
        "model_version": meta["version"],
        "predicted_value": round(float(_lime_predict(explain_row.to_numpy(dtype=float))[0]), 3),
        "shap_top_features": shap_global,
        "lime_local_explanation": lime_local,
    }


def generate_all_explanations(store: FeatureStoreBackend, output_dir: Path | None = None) -> dict[str, Any]:
    targets = [t for t in PRIMARY_TARGETS if t != "wind_direction_deg"] + ["wind_direction_deg"]
    results: dict[str, Any] = {}
    for target in targets:
        try:
            results[target] = explain_target_model(store, target=target)
        except Exception as exc:
            logger.warning("Explainability failed for %s: %s", target, exc)
    target_dir = Path(output_dir) if output_dir else Path("artifacts") / "explainability"
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "explanations.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results
