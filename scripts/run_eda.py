from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.analytics.eda import generate_eda_artifacts
from karachi_forecast.analytics.explainability import generate_all_explanations
from karachi_forecast.config import get_settings
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    settings = get_settings()
    store = create_store(settings)
    eda = generate_eda_artifacts(store=store, output_dir=settings.artifacts_dir / "eda")
    expl = generate_all_explanations(store=store, output_dir=settings.artifacts_dir / "explainability")
    print(json.dumps({"eda_total_hours": eda.get("total_hours"), "explained_targets": list(expl.keys())}, indent=2))


if __name__ == "__main__":
    main()
