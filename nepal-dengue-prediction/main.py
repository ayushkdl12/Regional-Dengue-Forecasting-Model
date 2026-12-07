"""
Nepal Dengue Outbreak Prediction System
========================================

A research-grade machine learning pipeline for predicting dengue outbreaks
in all 77 districts of Nepal using historical case data, weather, population,
and environmental factors (2000-2025).

Usage:
    python main.py --mode full       # Run the complete pipeline
    python main.py --mode collect     # Data collection only
    python main.py --mode preprocess  # Cleaning + feature engineering
    python main.py --mode eda         # Exploratory data analysis
    python main.py --mode train       # Train all ML/DL models
    python main.py --mode evaluate    # Model evaluation + XAI
    python main.py --mode forecast    # Forecasting
    python main.py --mode dashboard   # Launch Streamlit dashboard
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("dengue-prediction")


def main():
    parser = argparse.ArgumentParser(
        description="Nepal Dengue Outbreak Prediction System"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "collect", "preprocess", "eda", "train",
                 "evaluate", "forecast", "dashboard"],
        default="full",
        help="Pipeline mode to run",
    )
    args = parser.parse_args()

    if args.mode in ("full", "collect"):
        from src.data_collection import DataCollector
        collector = DataCollector()
        collector.run_all()

    if args.mode in ("full", "preprocess"):
        from src.utils.pipeline import run_preprocessing_pipeline
        run_preprocessing_pipeline()

    if args.mode in ("full", "eda"):
        from src.evaluation.eda import run_eda
        run_eda()

    if args.mode in ("full", "train"):
        from src.training.ml_trainer import train_all_ml_models
        from src.training.dl_trainer import train_all_dl_models
        train_all_ml_models()
        train_all_dl_models()

    if args.mode in ("full", "evaluate"):
        from src.evaluation.evaluator import run_evaluation
        from src.evaluation.explainable_ai import run_xai
        run_evaluation()
        run_xai()

    if args.mode in ("full", "forecast"):
        from src.forecasting.forecaster import run_forecasting
        run_forecasting()

    if args.mode == "dashboard":
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run",
                        str(ROOT / "src" / "dashboard" / "app.py")])


if __name__ == "__main__":
    main()
