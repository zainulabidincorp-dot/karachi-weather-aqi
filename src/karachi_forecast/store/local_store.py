from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from karachi_forecast.store.base import FeatureStoreBackend


class LocalStore(FeatureStoreBackend):
    """Parquet + JSON store used for local development, CI artifacts, and Hopsworks mirror."""

    def __init__(self, data_dir: Path, artifacts_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self.models_dir = self.artifacts_dir / "models"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._raw_path = self.data_dir / "raw_observations.parquet"
        self._features_path = self.data_dir / "features.parquet"
        self._ledger_path = self.data_dir / "forecast_ledger.parquet"
        self._agent_calls_path = self.data_dir / "agent_call_log.parquet"
        self._agent_failures_path = self.data_dir / "agent_failure_log.parquet"
        self._drift_path = self.data_dir / "drift_log.parquet"
        self._state_path = self.artifacts_dir / "agent_shared_state.json"
        self._registry_path = self.models_dir / "registry.json"

    @staticmethod
    def _read_parquet(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    @staticmethod
    def _append_parquet(path: Path, records: list[dict[str, Any]], dedupe_col: str | None = None) -> None:
        if not records:
            return
        new_df = pd.DataFrame(records)
        if path.exists():
            old_df = pd.read_parquet(path)
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df
        if dedupe_col and dedupe_col in combined.columns:
            combined = combined.drop_duplicates(subset=[dedupe_col], keep="last")
        combined.to_parquet(path, index=False)

    def save_raw_observations(self, df: pd.DataFrame) -> None:
        out = df.copy()
        out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
        out = out.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
        out.to_parquet(self._raw_path, index=False)

    def load_raw_observations(self) -> pd.DataFrame:
        return self._read_parquet(self._raw_path)

    def save_features(self, df: pd.DataFrame) -> None:
        out = df.copy()
        out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
        out = out.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
        out.to_parquet(self._features_path, index=False)

    def load_features(self) -> pd.DataFrame:
        return self._read_parquet(self._features_path)

    def append_forecast_ledger(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        new_df = pd.DataFrame(records)
        if self._ledger_path.exists():
            old_df = pd.read_parquet(self._ledger_path)
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.drop_duplicates(
            subset=["run_id", "target_timestamp_utc", "metric", "model_name"],
            keep="last",
        )
        combined.to_parquet(self._ledger_path, index=False)

    def load_forecast_ledger(self) -> pd.DataFrame:
        return self._read_parquet(self._ledger_path)

    def backfill_ledger_actuals(self, observations_df: pd.DataFrame) -> int:
        ledger = self.load_forecast_ledger()
        if ledger.empty or observations_df.empty:
            return 0
        obs = observations_df.copy()
        obs["timestamp_utc_str"] = pd.to_datetime(obs["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        ledger["target_ts_norm"] = pd.to_datetime(ledger["target_timestamp_utc"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

        updated_count = 0
        for metric in ledger["metric"].unique():
            if metric not in obs.columns:
                continue
            lookup = obs.set_index("timestamp_utc_str")[metric].to_dict()
            mask = (ledger["metric"] == metric) & (ledger["actual_value"].isna())
            mapped = ledger.loc[mask, "target_ts_norm"].map(lookup)
            newly_filled = mapped.notna()
            if newly_filled.any():
                ledger.loc[mask, "actual_value"] = mapped.combine_first(ledger.loc[mask, "actual_value"])
                updated_count += int(newly_filled.sum())

        ledger = ledger.drop(columns=["target_ts_norm"])
        ledger.to_parquet(self._ledger_path, index=False)
        return updated_count

    def append_agent_call_logs(self, records: list[dict[str, Any]]) -> None:
        self._append_parquet(self._agent_calls_path, records, dedupe_col="call_id")
        failures = [r for r in records if r.get("status") in ("error", "fallback")]
        if failures:
            self._append_parquet(self._agent_failures_path, failures, dedupe_col="call_id")

    def load_agent_call_logs(self) -> pd.DataFrame:
        return self._read_parquet(self._agent_calls_path)

    def load_agent_failure_logs(self) -> pd.DataFrame:
        return self._read_parquet(self._agent_failures_path)

    def append_drift_events(self, records: list[dict[str, Any]]) -> None:
        self._append_parquet(self._drift_path, records, dedupe_col="event_id")

    def load_drift_events(self) -> pd.DataFrame:
        return self._read_parquet(self._drift_path)

    def save_agent_state(self, state: dict[str, Any]) -> None:
        with self._state_path.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, default=str)

    def load_agent_state(self) -> dict[str, Any]:
        if not self._state_path.exists():
            return {}
        with self._state_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def save_analytics_artifact(self, name: str, payload: dict[str, Any]) -> None:
        out_dir = self.artifacts_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"{name}.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    def load_analytics_artifact(self, name: str) -> dict[str, Any]:
        # Support both <name>/<name>.json and legacy filenames (eda_summary.json, explanations.json)
        candidates = [
            self.artifacts_dir / name / f"{name}.json",
            self.artifacts_dir / "eda" / "eda_summary.json" if name == "eda" else self.artifacts_dir / "explainability" / "explanations.json",
        ]
        for path in candidates:
            if path.exists():
                with path.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
        return {}

    def _load_registry(self) -> dict[str, Any]:
        if not self._registry_path.exists():
            return {"champions": {}, "history": []}
        with self._registry_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _save_registry(self, registry: dict[str, Any]) -> None:
        with self._registry_path.open("w", encoding="utf-8") as fh:
            json.dump(registry, fh, indent=2)

    def register_model(
        self,
        target: str,
        model_name: str,
        artifact_path: str,
        metrics: dict[str, float],
        feature_columns: list[str],
        is_champion: bool,
    ) -> str:
        registry = self._load_registry()
        version_num = sum(1 for item in registry["history"] if item["target"] == target) + 1
        version = f"v{version_num}"
        target_dir = self.models_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(artifact_path)
        dest_path = target_dir / f"{model_name}_{version}{src_path.suffix}"
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)

        entry = {
            "target": target,
            "model_name": model_name,
            "version": version,
            "artifact_path": str(dest_path),
            "metrics": metrics,
            "feature_columns": feature_columns,
            "is_champion": is_champion,
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        registry["history"].append(entry)
        if is_champion:
            registry["champions"][target] = entry
        self._save_registry(registry)
        return version

    def get_champion_metadata(self, target: str) -> dict[str, Any] | None:
        registry = self._load_registry()
        return registry.get("champions", {}).get(target)

    def load_champion_model(self, target: str) -> tuple[Any, dict[str, Any]]:
        meta = self.get_champion_metadata(target)
        if not meta:
            raise FileNotFoundError(f"No champion model registered for target '{target}'.")
        model = joblib.load(meta["artifact_path"])
        return model, meta

    def list_model_benchmarks(self) -> pd.DataFrame:
        registry = self._load_registry()
        history = registry.get("history", [])
        if not history:
            return pd.DataFrame()
        rows = []
        for item in history:
            m = item.get("metrics", {})
            rows.append(
                {
                    "target": item["target"],
                    "model_name": item["model_name"],
                    "version": item["version"],
                    "rmse": m.get("rmse"),
                    "mae": m.get("mae"),
                    "r2": m.get("r2"),
                    "baseline_rmse": m.get("baseline_rmse"),
                    "is_champion": item.get("is_champion", False),
                    "registered_at_utc": item.get("registered_at_utc"),
                }
            )
        return pd.DataFrame(rows)
