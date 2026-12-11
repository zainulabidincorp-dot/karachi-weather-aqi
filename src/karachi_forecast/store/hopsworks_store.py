from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from karachi_forecast.config import Settings
from karachi_forecast.store.base import FeatureStoreBackend
from karachi_forecast.store.local_store import LocalStore

logger = logging.getLogger(__name__)


class HopsworksStore(FeatureStoreBackend):
    """Hopsworks Feature Store + Model Registry adapter with local mirror fallback.

    Keeps a synchronized local mirror so CI, Streamlit dashboards, and offline tests remain
    responsive without duplicating schema logic.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mirror = LocalStore(settings.local_data_dir, settings.artifacts_dir)
        self._project = None
        self._fs = None
        self._mr = None

    def _connect(self) -> tuple[Any, Any, Any]:
        if self._project is not None:
            return self._project, self._fs, self._mr
        import hopsworks

        self._project = hopsworks.login(
            api_key_value=self.settings.hopsworks_api_key,
            project=self.settings.hopsworks_project,
            host=self.settings.hopsworks_host,
        )
        self._fs = self._project.get_feature_store()
        self._mr = self._project.get_model_registry()
        return self._project, self._fs, self._mr

    def _upsert_fg(self, name: str, df: pd.DataFrame, primary_key: list[str], event_time: str | None) -> None:
        if df.empty:
            return
        try:
            _, fs, _ = self._connect()
            fg = fs.get_or_create_feature_group(
                name=name,
                version=1,
                primary_key=primary_key,
                event_time=event_time,
                online_enabled=False,
                description=f"Karachi forecasting store table: {name}",
            )
            fg.insert(df, write_options={"wait_for_job": False})
        except Exception as exc:
            logger.warning("Hopsworks feature group insert '%s' failed (mirror kept): %s", name, exc)

    def _read_fg(self, name: str) -> pd.DataFrame:
        try:
            _, fs, _ = self._connect()
            fg = fs.get_feature_group(name=name, version=1)
            return fg.read()
        except Exception as exc:
            logger.warning("Hopsworks feature group read '%s' fell back to local mirror: %s", name, exc)
            return pd.DataFrame()

    def save_raw_observations(self, df: pd.DataFrame) -> None:
        self.mirror.save_raw_observations(df)
        payload = df.copy()
        payload["ts_key"] = pd.to_datetime(payload["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        self._upsert_fg("karachi_raw_observations", payload, primary_key=["ts_key"], event_time="timestamp_utc")

    def load_raw_observations(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_raw_observations")
        if not remote.empty:
            return remote.drop(columns=["ts_key"], errors="ignore")
        return self.mirror.load_raw_observations()

    def save_features(self, df: pd.DataFrame) -> None:
        self.mirror.save_features(df)
        payload = df.copy()
        payload["ts_key"] = pd.to_datetime(payload["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        self._upsert_fg("karachi_weather_features", payload, primary_key=["ts_key"], event_time="timestamp_utc")

    def load_features(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_weather_features")
        if not remote.empty:
            return remote.drop(columns=["ts_key"], errors="ignore")
        return self.mirror.load_features()

    def append_forecast_ledger(self, records: list[dict[str, Any]]) -> None:
        self.mirror.append_forecast_ledger(records)
        if records:
            df = pd.DataFrame(records)
            df["ledger_pk"] = (
                df["run_id"].astype(str) + "_" + df["target_timestamp_utc"].astype(str) + "_" + df["metric"].astype(str)
            )
            self._upsert_fg("karachi_forecast_ledger", df, primary_key=["ledger_pk"], event_time=None)

    def load_forecast_ledger(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_forecast_ledger")
        if not remote.empty:
            return remote.drop(columns=["ledger_pk"], errors="ignore")
        return self.mirror.load_forecast_ledger()

    def backfill_ledger_actuals(self, observations_df: pd.DataFrame) -> int:
        return self.mirror.backfill_ledger_actuals(observations_df)

    def append_agent_call_logs(self, records: list[dict[str, Any]]) -> None:
        self.mirror.append_agent_call_logs(records)
        if records:
            df = pd.DataFrame(records)
            self._upsert_fg("karachi_agent_call_log", df, primary_key=["call_id"], event_time=None)
            failures = df[df["status"].isin(["error", "fallback"])]
            if not failures.empty:
                self._upsert_fg("karachi_agent_failure_log", failures, primary_key=["call_id"], event_time=None)

    def load_agent_call_logs(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_agent_call_log")
        if not remote.empty:
            return remote
        return self.mirror.load_agent_call_logs()

    def append_drift_events(self, records: list[dict[str, Any]]) -> None:
        self.mirror.append_drift_events(records)
        if records:
            self._upsert_fg("karachi_drift_log", pd.DataFrame(records), primary_key=["event_id"], event_time=None)

    def load_drift_events(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_drift_log")
        if not remote.empty:
            return remote
        return self.mirror.load_drift_events()

    def save_agent_state(self, state: dict[str, Any]) -> None:
        self.mirror.save_agent_state(state)

    def load_agent_state(self) -> dict[str, Any]:
        return self.mirror.load_agent_state()

    def register_model(
        self,
        target: str,
        model_name: str,
        artifact_path: str,
        metrics: dict[str, float],
        feature_columns: list[str],
        is_champion: bool,
    ) -> str:
        version = self.mirror.register_model(
            target=target,
            model_name=model_name,
            artifact_path=artifact_path,
            metrics=metrics,
            feature_columns=feature_columns,
            is_champion=is_champion,
        )
        if is_champion:
            try:
                _, _, mr = self._connect()
                reg_name = f"karachi_{target}_champion"
                model_meta = mr.python.create_model(
                    name=reg_name,
                    metrics={k: float(v) for k, v in metrics.items() if v is not None},
                    description=f"Champion {model_name} for {target} (24h forecast)",
                )
                model_meta.save(str(Path(artifact_path).parent))
            except Exception as exc:
                logger.warning("Hopsworks model registry upload failed for %s: %s", target, exc)
        return version

    def get_champion_metadata(self, target: str) -> dict[str, Any] | None:
        return self.mirror.get_champion_metadata(target)

    def load_champion_model(self, target: str) -> tuple[Any, dict[str, Any]]:
        return self.mirror.load_champion_model(target)

    def list_model_benchmarks(self) -> pd.DataFrame:
        return self.mirror.list_model_benchmarks()


def create_store(settings: Settings) -> FeatureStoreBackend:
    if settings.use_hopsworks:
        return HopsworksStore(settings)
    return LocalStore(settings.local_data_dir, settings.artifacts_dir)
