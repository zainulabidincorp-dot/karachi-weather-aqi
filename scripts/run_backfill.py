from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.config import get_settings
from karachi_forecast.data.pipeline import run_historical_backfill
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill historical Karachi hourly weather & AQI features.")
    parser.add_argument("--days", type=int, default=120, help="Number of past days to backfill (default: 120).")
    args = parser.parse_args()

    settings = get_settings()
    store = create_store(settings)
    summary = run_historical_backfill(store=store, days=args.days, settings=settings)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
