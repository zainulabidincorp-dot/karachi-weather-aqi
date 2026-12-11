from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.config import get_settings
from karachi_forecast.data.pipeline import run_hourly_feature_pipeline
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    settings = get_settings()
    store = create_store(settings)
    summary = run_hourly_feature_pipeline(store=store, settings=settings)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
