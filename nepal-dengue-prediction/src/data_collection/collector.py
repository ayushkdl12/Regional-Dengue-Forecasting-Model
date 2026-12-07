"""Data collection orchestrator for the Nepal Dengue Outbreak Prediction System.

The ``DataCollector`` class coordinates fetching dengue case data,
weather data, population data, and environmental data from multiple
official sources and saves the raw results to ``data/raw/``.
"""

import logging
import os
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.collector")

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"


class DataCollector:
    """Orchestrates all data-collection sub-modules."""

    def __init__(self):
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        self.results: dict = {}

    def run_all(self) -> dict:
        """Run every sub-collector and return a summary dict."""
        logger.info("Starting full data-collection pipeline")
        self.results["dengue_cases"] = self._collect_dengue_cases()
        self.results["weather"] = self._collect_weather()
        self.results["population"] = self._collect_population()
        self.results["geography"] = self._collect_geography()
        logger.info("Data-collection pipeline finished")
        return self.results

    # ------------------------------------------------------------------
    # Dengue case data
    # ------------------------------------------------------------------
    def _collect_dengue_cases(self) -> dict:
        """Fetch or generate dengue case data for Nepal (2000-2025)."""
        logger.info("Collecting dengue case data …")
        from .dengue_cases import fetch_dengue_cases

        try:
            df = fetch_dengue_cases()
            path = RAW_DIR / "dengue_cases.csv"
            df.to_csv(path, index=False)
            logger.info("Dengue cases saved to %s (%d rows)", path, len(df))
            return {"status": "ok", "rows": len(df), "file": str(path)}
        except Exception as exc:
            logger.error("Dengue case collection failed: %s", exc)
            return {"status": "error", "message": str(exc)}

    # ------------------------------------------------------------------
    # Weather data (NASA POWER)
    # ------------------------------------------------------------------
    def _collect_weather(self) -> dict:
        """Fetch monthly weather data from NASA POWER API."""
        logger.info("Collecting weather data from NASA POWER …")
        from .weather_data import fetch_weather

        try:
            df = fetch_weather()
            path = RAW_DIR / "weather_data.csv"
            df.to_csv(path, index=False)
            logger.info("Weather data saved to %s (%d rows)", path, len(df))
            return {"status": "ok", "rows": len(df), "file": str(path)}
        except Exception as exc:
            logger.error("Weather data collection failed: %s", exc)
            return {"status": "error", "message": str(exc)}

    # ------------------------------------------------------------------
    # Population data (WorldPop)
    # ------------------------------------------------------------------
    def _collect_population(self) -> dict:
        """Fetch population data from WorldPop / census sources."""
        logger.info("Collecting population data …")
        from .population_data import fetch_population

        try:
            df = fetch_population()
            path = RAW_DIR / "population_data.csv"
            df.to_csv(path, index=False)
            logger.info("Population data saved to %s (%d rows)", path, len(df))
            return {"status": "ok", "rows": len(df), "file": str(path)}
        except Exception as exc:
            logger.error("Population data collection failed: %s", exc)
            return {"status": "error", "message": str(exc)}

    # ------------------------------------------------------------------
    # Geography data (GADM)
    # ------------------------------------------------------------------
    def _collect_geography(self) -> dict:
        """Download GADM Nepal level-2 boundaries."""
        logger.info("Collecting geography data (GADM) …")
        from .geography_data import fetch_geography

        try:
            path = fetch_geography()
            logger.info("Geography data saved to %s", path)
            return {"status": "ok", "file": str(path)}
        except Exception as exc:
            logger.error("Geography data collection failed: %s", exc)
            return {"status": "error", "message": str(exc)}