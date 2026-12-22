from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.agents.graph import run_agent_cycle
from karachi_forecast.analytics.eda import generate_eda_artifacts
from karachi_forecast.analytics.explainability import generate_all_explanations
from karachi_forecast.config import get_settings
from karachi_forecast.data.features import split_training_and_inference
from karachi_forecast.data.pipeline import run_historical_backfill
from karachi_forecast.modeling.trainer import run_training_pipeline
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    settings = get_settings()
    store = create_store(settings)
    if store.get_champion_metadata("aqi") is None:
        logging.info("No champion models found in store; running initial backfill and training.")
        existing = store.load_features()
        train_ready = len(split_training_and_inference(existing)[0]) if not existing.empty else 0
        if train_ready < 100:
            run_historical_backfill(store=store, days=90, settings=settings)
        run_training_pipeline(store=store, val_fraction=0.2)
        eda = generate_eda_artifacts(store=store, output_dir=settings.artifacts_dir / "eda")
        store.save_analytics_artifact("eda", eda)
        expl = generate_all_explanations(store=store, output_dir=settings.artifacts_dir / "explainability")
        store.save_analytics_artifact("explainability", expl)

    state = run_agent_cycle(store=store, settings=settings)
    compact = {
        "run_id": state.get("run_id"),
        "issued_at_pkt": state.get("issued_at_pkt"),
        "forecast_summary": state.get("forecast_summary"),
        "overall_alert_level": state.get("alerts_payload", {}).get("overall_level"),
        "new_alert_triggered": state.get("new_alert_triggered"),
        "retrain_requested": state.get("retrain_requested"),
        "retrain_dispatch_result": state.get("retrain_dispatch_result"),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
