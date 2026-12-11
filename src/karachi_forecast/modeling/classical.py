from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class RidgeForecaster:
    """Standardized Ridge regression with built-in alpha selection."""

    def __init__(self, alphas: tuple[float, ...] = (1.0, 10.0, 50.0, 200.0, 500.0, 1000.0)) -> None:
        self.alphas = alphas
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=alphas)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeForecaster":
        self.pipeline.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X.to_numpy(dtype=float))


class ResidualForecaster:
    """Predicts 24h delta over current observation to stay anchored across seasonal shifts."""

    def __init__(self, base_col: str, estimator) -> None:
        self.base_col = base_col
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ResidualForecaster":
        base = pd.to_numeric(X[self.base_col], errors="coerce").to_numpy(dtype=float)
        delta = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float) - base
        self.estimator.fit(X, pd.Series(delta, index=y.index))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base = pd.to_numeric(X[self.base_col], errors="coerce").to_numpy(dtype=float)
        return base + self.estimator.predict(X)


class RandomForestForecaster:
    """Random Forest regressor tuned for tabular meteorological lag features."""

    def __init__(
        self,
        n_estimators: int = 180,
        max_depth: int = 14,
        min_samples_leaf: int = 3,
        random_state: int = 42,
    ) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestForecaster":
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.to_numpy(dtype=float))
