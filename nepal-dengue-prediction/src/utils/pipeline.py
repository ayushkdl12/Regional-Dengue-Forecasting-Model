"""Pipeline orchestration utility.

Provides ``run_preprocessing_pipeline()`` which orchestrates
the data cleaner and feature engineer with progress bars,
logging, and exception handling.
"""

import logging
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.pipeline")

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"


def run_preprocessing_pipeline() -> None:
    """Run the full preprocessing and feature-engineering pipeline."""
    logger.info("=" * 60)
    logger.info("Starting preprocessing pipeline")
    logger.info("=" * 60)

    from src.preprocessing.cleaner import DataCleaner
    from src.feature_engineering.engineer import FeatureEngineer

    with tqdm(desc="Step 1: Cleaning data", unit="step") as pbar:
        cleaner = DataCleaner()
        merged = cleaner.run()
        pbar.update(1)

    if merged.empty:
        logger.error("No cleaned data — aborting feature engineering")
        return

    with tqdm(desc="Step 2: Feature engineering", unit="step") as pbar:
        engineer = FeatureEngineer()
        engineered = engineer.run(merged)
        pbar.update(1)

    logger.info("Pipeline complete — %d rows in feature-engineered dataset", len(engineered))
    logger.info("Output: %s", PROCESSED_DIR / "feature_engineered_data.csv")