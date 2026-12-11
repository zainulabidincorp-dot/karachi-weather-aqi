from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karachi_forecast.analytics.eda import generate_eda_artifacts
from karachi_forecast.analytics.explainability import generate_all_explanations
from karachi_forecast.config import get_settings
from karachi_forecast.modeling.trainer import run_training_pipeline
from karachi_forecast.store.hopsworks_store import create_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-family models and refresh analytics artifacts.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Chronological validation fraction.")
    parser.add_argument("--skip-explain", action="store_true", help="Skip SHAP/LIME artifact regeneration.")
    args = parser.parse_args()

    settings = get_settings()
    store = create_store(settings)
    result = run_training_pipeline(store=store, val_fraction=args.val_fraction)
    generate_eda_artifacts(store=store, output_dir=settings.artifacts_dir / "eda")
    if not args.skip_explain:
        generate_all_explanations(store=store, output_dir=settings.artifacts_dir / "explainability")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
