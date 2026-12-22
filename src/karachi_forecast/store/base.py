from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class FeatureStoreBackend(ABC):
    """Unified interface over Hopsworks Feature Store + Model Registry and local mirror."""

    @abstractmethod
    def save_raw_observations(self, df: pd.DataFrame) -> None: ...

    @abstractmethod
    def load_raw_observations(self) -> pd.DataFrame: ...

    @abstractmethod
    def save_features(self, df: pd.DataFrame) -> None: ...

    @abstractmethod
    def load_features(self) -> pd.DataFrame: ...

    @abstractmethod
    def append_forecast_ledger(self, records: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def load_forecast_ledger(self) -> pd.DataFrame: ...

    @abstractmethod
    def backfill_ledger_actuals(self, observations_df: pd.DataFrame) -> int: ...

    @abstractmethod
    def append_agent_call_logs(self, records: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def load_agent_call_logs(self) -> pd.DataFrame: ...

    @abstractmethod
    def append_drift_events(self, records: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def load_drift_events(self) -> pd.DataFrame: ...

    @abstractmethod
    def save_agent_state(self, state: dict[str, Any]) -> None: ...

    @abstractmethod
    def load_agent_state(self) -> dict[str, Any]: ...

    @abstractmethod
    def save_analytics_artifact(self, name: str, payload: dict[str, Any]) -> None: ...

    @abstractmethod
    def load_analytics_artifact(self, name: str) -> dict[str, Any]: ...

    @abstractmethod
    def register_model(
        self,
        target: str,
        model_name: str,
        artifact_path: str,
        metrics: dict[str, float],
        feature_columns: list[str],
        is_champion: bool,
    ) -> str: ...

    @abstractmethod
    def get_champion_metadata(self, target: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def load_champion_model(self, target: str) -> tuple[Any, dict[str, Any]]: ...

    @abstractmethod
    def list_model_benchmarks(self) -> pd.DataFrame: ...
