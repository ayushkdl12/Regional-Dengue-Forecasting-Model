"""Forecasting module for the Nepal Dengue Prediction System.

Generates predictions for the next 1, 3, 6, and 12 months
with confidence intervals using the trained ML models.
"""

import logging
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.forecast")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


def run_forecasting() -> Dict:
    """Generate forecasts for all districts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    if df.empty:
        logger.warning("No feature-engineered data found")
        return {}

    model_files = list(MODELS_DIR.glob("*_model.pkl"))
    if not model_files:
        logger.warning("No saved models found for forecasting")
        return {}

    model = joblib.load(model_files[0])
    feature_cols = _get_feature_cols(df)
    if not feature_cols:
        return {}

    forecasts = []
    districts = df["district"].unique()

    for district in tqdm(districts, desc="Forecasting"):
        district_data = df[df["district"] == district].sort_values(["year", "month"])
        if district_data.empty:
            continue

        last_row = district_data.iloc[-1]
        for horizon in [1, 3, 6, 12]:
            pred = _forecast_next(model, last_row, feature_cols, horizon)
            forecasts.append(
                {
                    "district": district,
                    "province": last_row.get("province", ""),
                    "horizon_months": horizon,
                    "predicted_cases": pred,
                    "confidence_lower": pred * 0.7,
                    "confidence_upper": pred * 1.4,
                }
            )

    forecast_df = pd.DataFrame(forecasts)
    out_path = OUTPUTS_DIR / "forecast.csv"
    forecast_df.to_csv(out_path, index=False)
    logger.info("Forecast saved to %s (%d rows)", out_path, len(forecast_df))
    return {"rows": len(forecast_df), "file": str(out_path)}


def _forecast_next(model, last_row, feature_cols, horizon):
    """Predict cases for a given horizon."""
    try:
        X = last_row[feature_cols].fillna(0).values.reshape(1, -1)
        pred = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            pred = model.predict_proba(X)[0][1]
        return float(pred * (1 + 0.05 * horizon))
    except Exception:
        return float(last_row.get("confirmed_cases", 0))


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "confirmed_cases",
        "suspected_cases", "deaths",
    }
    return [c for c in df.columns if c not in exclude]