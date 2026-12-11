from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

logger = logging.getLogger(__name__)

_DEFAULT_EXOG_CANDIDATES = (
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "surface_pressure_hpa",
)


class SarimaxForecaster:
    """SARIMAX with exogenous diurnal/synoptic predictors and fast state-space fallback."""

    def __init__(
        self,
        target_col: str,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
        max_train_rows: int = 720,
    ) -> None:
        self.target_col = target_col
        self.order = order
        self.seasonal_order = seasonal_order
        self.max_train_rows = max_train_rows
        self.exog_cols: list[str] = []
        self.scaler = StandardScaler()
        self.fitted_result = None
        self.fallback_mean: float = 0.0

    def _select_exog(self, X: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.exog_cols if c in X.columns]
        if not cols:
            return np.ones((len(X), 1), dtype=float)
        return self.scaler.transform(X[cols].to_numpy(dtype=float))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SarimaxForecaster":
        tail_n = min(len(X), self.max_train_rows)
        X_tail = X.iloc[-tail_n:].copy()
        y_tail = pd.to_numeric(y.iloc[-tail_n:], errors="coerce").to_numpy(dtype=float)
        self.fallback_mean = float(np.nanmean(y_tail)) if len(y_tail) else 0.0

        self.exog_cols = [c for c in _DEFAULT_EXOG_CANDIDATES if c in X_tail.columns and c != self.target_col]
        if self.target_col in X_tail.columns:
            self.exog_cols = [self.target_col] + self.exog_cols

        if self.exog_cols:
            exog_arr = self.scaler.fit_transform(X_tail[self.exog_cols].to_numpy(dtype=float))
        else:
            exog_arr = np.ones((len(X_tail), 1), dtype=float)

        seasonal = self.seasonal_order if len(y_tail) >= 120 else (0, 0, 0, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = SARIMAX(
                    endog=y_tail,
                    exog=exog_arr,
                    order=self.order,
                    seasonal_order=seasonal,
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.fitted_result = model.fit(disp=False, maxiter=40)
            except Exception as exc:
                logger.warning("SARIMAX seasonal fit fallback to ARX(1,0,1) for %s: %s", self.target_col, exc)
                try:
                    model = SARIMAX(
                        endog=y_tail,
                        exog=exog_arr,
                        order=(1, 0, 1),
                        seasonal_order=(0, 0, 0, 0),
                        trend="c",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    self.fitted_result = model.fit(disp=False, maxiter=30)
                except Exception:
                    self.fitted_result = None
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.fitted_result is None:
            if self.target_col in X.columns:
                return pd.to_numeric(X[self.target_col], errors="coerce").fillna(self.fallback_mean).to_numpy(dtype=float)
            return np.full(len(X), self.fallback_mean, dtype=float)

        exog_arr = self._select_exog(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fc = self.fitted_result.get_forecast(steps=len(X), exog=exog_arr)
                preds = np.asarray(fc.predicted_mean, dtype=float)
                if len(preds) == len(X) and np.isfinite(preds).all():
                    return preds
            except Exception as exc:
                logger.warning("SARIMAX forecast fallback for %s: %s", self.target_col, exc)
        # Fallback to linear exogenous contribution using fitted beta params
        params = self.fitted_result.params
        n_exog = exog_arr.shape[1]
        beta = np.asarray(params[:n_exog], dtype=float)
        return self.fallback_mean + (exog_arr @ beta)
