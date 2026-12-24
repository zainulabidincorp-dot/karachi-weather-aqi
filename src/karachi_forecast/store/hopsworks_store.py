from __future__ import annotations

import json
import logging
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from karachi_forecast.config import Settings
from karachi_forecast.store.base import FeatureStoreBackend
from karachi_forecast.store.local_store import LocalStore

logger = logging.getLogger(__name__)


def _match_schema(df: pd.DataFrame, features: Any) -> pd.DataFrame:
    """Cast columns to the types an existing feature group already uses."""
    out = df.copy()
    for feature in features or []:
        if feature.name not in out.columns:
            continue
        if feature.type in ("bigint", "int"):
            out[feature.name] = pd.to_numeric(out[feature.name], errors="coerce").round().astype("Int64")
        elif feature.type in ("double", "float"):
            out[feature.name] = pd.to_numeric(out[feature.name], errors="coerce").astype("float64")
    return out


class HopsworksStore(FeatureStoreBackend):
    """Hopsworks Feature Store + Model Registry adapter with local mirror fallback.

    Persists features, ledger, monitoring logs, agent state, analytics summaries, and
    champion models in Hopsworks so stateless GitHub Actions runners and Streamlit
    Community Cloud share one source of truth.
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

        try:
            self._project = hopsworks.login(
                api_key_value=self.settings.hopsworks_api_key,
                project=self.settings.hopsworks_project,
                host=self.settings.hopsworks_host,
            )
        except Exception:
            self._project = hopsworks.login(
                api_key_value=self.settings.hopsworks_api_key,
                project=self.settings.hopsworks_project.lower(),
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
                time_travel_format="HUDI",
                description=f"Karachi forecasting store table: {name}",
            )
            fg.insert(_match_schema(df, fg.features), write_options={"wait_for_job": False})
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
            for col in ("prompt", "response", "error_message"):
                if col in df.columns:
                    df[col] = df[col].astype(str).str.slice(0, 60000)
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
        compact = {k: v for k, v in state.items() if k != "forecast_rows"}
        row = {
            "state_key": "latest",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "payload_json": json.dumps(compact, default=str),
        }
        self._upsert_fg("karachi_agent_state", pd.DataFrame([row]), primary_key=["state_key"], event_time=None)

    def load_agent_state(self) -> dict[str, Any]:
        remote = self._read_fg("karachi_agent_state")
        if not remote.empty and "payload_json" in remote.columns:
            latest = remote.sort_values("updated_at_utc").iloc[-1]
            try:
                return json.loads(str(latest["payload_json"]))
            except Exception:
                pass
        return self.mirror.load_agent_state()

    def save_analytics_artifact(self, name: str, payload: dict[str, Any]) -> None:
        self.mirror.save_analytics_artifact(name, payload)
        row = {
            "artifact_name": name,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "payload_json": json.dumps(payload, default=str),
        }
        self._upsert_fg("karachi_analytics_cache", pd.DataFrame([row]), primary_key=["artifact_name"], event_time=None)

    def load_analytics_artifact(self, name: str) -> dict[str, Any]:
        remote = self._read_fg("karachi_analytics_cache")
        if not remote.empty and "artifact_name" in remote.columns:
            sub = remote[remote["artifact_name"] == name]
            if not sub.empty:
                try:
                    return json.loads(str(sub.sort_values("updated_at_utc").iloc[-1]["payload_json"]))
                except Exception:
                    pass
        return self.mirror.load_analytics_artifact(name)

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
        bench_row = {
            "bench_pk": f"{target}_{model_name}_{version}",
            "target": target,
            "model_name": model_name,
            "version": version,
            "rmse": float(metrics.get("rmse", 0.0)),
            "mae": float(metrics.get("mae", 0.0)),
            "r2": float(metrics.get("r2", 0.0)),
            "baseline_rmse": float(metrics.get("baseline_rmse", 0.0)),
            "is_champion": bool(is_champion),
            "feature_columns_json": json.dumps(feature_columns),
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._upsert_fg("karachi_model_benchmarks", pd.DataFrame([bench_row]), primary_key=["bench_pk"], event_time=None)

        if is_champion:
            try:
                _, _, mr = self._connect()
                reg_name = f"karachi_{target}_champion"
                with tempfile.TemporaryDirectory() as upload_dir:
                    up_path = Path(upload_dir)
                    shutil.copy2(artifact_path, up_path / "model.joblib")
                    with (up_path / "metadata.json").open("w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "target": target,
                                "model_name": model_name,
                                "version": version,
                                "metrics": metrics,
                                "feature_columns": feature_columns,
                            },
                            fh,
                            indent=2,
                        )
                    model_meta = mr.python.create_model(
                        name=reg_name,
                        metrics={k: float(v) for k, v in metrics.items() if v is not None},
                        description=f"Champion {model_name} for {target} (24h forecast)",
                    )
                    model_meta.save(str(up_path))
            except Exception as exc:
                logger.warning("Hopsworks model registry upload failed for %s: %s", target, exc)
        return version

    def get_champion_metadata(self, target: str) -> dict[str, Any] | None:
        try:
            _, _, mr = self._connect()
            models = mr.get_models(name=f"karachi_{target}_champion")
            if not models:
                return None
        except Exception:
            pass
        local_meta = self.mirror.get_champion_metadata(target)
        if local_meta is not None:
            return local_meta
        df = self.list_model_benchmarks()
        if df.empty:
            return None
        champs = df[(df["target"] == target) & (df["is_champion"] == True)]  # noqa: E712
        if champs.empty:
            return None
        latest = champs.sort_values("registered_at_utc").iloc[-1]
        return {
            "target": target,
            "model_name": latest["model_name"],
            "version": latest["version"],
            "metrics": {
                "rmse": float(latest["rmse"]),
                "mae": float(latest["mae"]),
                "r2": float(latest["r2"]),
                "baseline_rmse": float(latest["baseline_rmse"]),
            },
            "feature_columns": json.loads(str(latest["feature_columns_json"]))
            if "feature_columns_json" in latest
            else [],
            "is_champion": True,
        }

    def load_champion_model(self, target: str) -> tuple[Any, dict[str, Any]]:
        try:
            return self.mirror.load_champion_model(target)
        except FileNotFoundError:
            _, _, mr = self._connect()
            reg_name = f"karachi_{target}_champion"
            models = mr.get_models(name=reg_name)
            if not models:
                raise FileNotFoundError(f"No model named '{reg_name}' found in Hopsworks Model Registry.")
            model_meta = max(models, key=lambda m: getattr(m, "version", 0))
            dl_dir = Path(model_meta.download())
            model_file = dl_dir / "model.joblib"
            if not model_file.exists():
                joblibs = list(dl_dir.glob("*.joblib"))
                if not joblibs:
                    raise FileNotFoundError(f"Downloaded Hopsworks model '{reg_name}' has no .joblib artifact.")
                model_file = joblibs[0]
            model = joblib.load(model_file)
            meta_file = dl_dir / "metadata.json"
            if meta_file.exists():
                with meta_file.open("r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            else:
                meta = self.get_champion_metadata(target) or {"target": target, "model_name": "hopsworks", "version": "v1"}
            return model, meta

    def list_model_benchmarks(self) -> pd.DataFrame:
        remote = self._read_fg("karachi_model_benchmarks")
        if not remote.empty:
            return remote.drop(columns=["bench_pk"], errors="ignore")
        return self.mirror.list_model_benchmarks()


def create_store(settings: Settings) -> FeatureStoreBackend:
    if settings.use_hopsworks:
        return HopsworksStore(settings)
    return LocalStore(settings.local_data_dir, settings.artifacts_dir)
