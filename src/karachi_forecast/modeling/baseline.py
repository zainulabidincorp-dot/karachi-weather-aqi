from __future__ import annotations

import numpy as np
import pandas as pd


class Persistence24hBaseline:
    """Naive baseline predicting t+24h as the observed value at t."""

    def __init__(self, source_column: str) -> None:
        self.source_column = source_column

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Persistence24hBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.source_column not in X.columns:
            raise KeyError(f"Baseline source column '{self.source_column}' missing from features.")
        return pd.to_numeric(X[self.source_column], errors="coerce").to_numpy(dtype=float)
