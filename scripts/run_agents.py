from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.agents.graph import run_agent_cycle
from karachi_forecast.config import get_settings
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    settings = get_settings()
    store = create_store(settings)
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
