"""Ablation study module for the Nepal Dengue Prediction System.

Demonstrates the incremental value of each feature category by
training models on progressively expanded feature subsets:
  1. Cases-only (baseline)
  2. + Lag features
  3. + Rolling features
  4. + Climate features
  5. + Temporal/seasonal features
  6. + Interaction features
  7. Full feature set (all of the above)

This addresses the research question: does each feature engineering
component contribute measurably to prediction performance?
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logger = logging.getLogger("dengue-prediction.ablation")

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "outbreak_next",
        "confirmed_cases", "suspected_cases", "deaths",
        "outbreak_threshold", "cases_per_100k",
    }
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    return [c for c in numeric_cols if c not in exclude]


def _categorize_features(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, List[str]]:
    """Categorize features into groups for ablation study."""
    categories = {
        "baseline_cases": [],       # Current-level case-derived features (if any leakage-free)
        "lag_features": [],         # cases_lag_*, *_lag_*
        "rolling_features": [],     # *_rolling_*, *_ema_*
        "climate_features": [],     # avg_temp, max_temp, min_temp, rainfall, etc.
        "temporal_features": [],    # month_sin, month_cos, monsoon_indicator, season_encoded, quarter
        "interaction_features": [], # *_x_*
        "statistical_features": [], # cases_velocity, cases_zscore, cases_seasonal_anomaly
        "derived_climate": [],      # diurnal_temp_range, vapor_pressure
    }

    for feat in feature_cols:
        if "lag" in feat:
            categories["lag_features"].append(feat)
        elif "rolling" in feat or "ema" in feat:
            categories["rolling_features"].append(feat)
        elif "_x_" in feat:
            categories["interaction_features"].append(feat)
        elif feat in ("month_sin", "month_cos", "monsoon_indicator",
                       "season_encoded", "quarter"):
            categories["temporal_features"].append(feat)
        elif feat in ("cases_velocity", "cases_zscore",
                        "cases_seasonal_anomaly", "temp_anomaly_3m",
                        "temp_anomaly_12m", "cum_rainfall_2m", "cum_rainfall_3m"):
            categories["statistical_features"].append(feat)
        elif feat in ("diurnal_temp_range", "diurnal_temp_range_lag_1",
                        "diurnal_temp_range_lag_3", "diurnal_temp_range_lag_12",
                        "vapor_pressure", "vapor_pressure_lag_1",
                        "vapor_pressure_lag_3", "vapor_pressure_lag_12",
                        "cases_per_100k_lag_1", "cases_per_100k_lag_3",
                        "cases_per_100k_lag_12"):
            categories["derived_climate"].append(feat)
        elif feat in ("avg_temp", "max_temp", "min_temp", "rainfall",
                        "humidity", "wind_speed", "solar_radiation",
                        "elevation", "population", "population_density",
                        "urban_population"):
            categories["climate_features"].append(feat)

    return categories


def run_ablation_study() -> Dict:
    """Run ablation study comparing progressively expanded feature sets."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    feature_cols = _get_feature_cols(df)
    df = df.sort_values("date").reset_index(drop=True)

    X = df[feature_cols].fillna(0).values
    y = df["outbreak_next"].fillna(0).astype(int).values

    split_idx = int(len(X) * 0.8)
    tscv = TimeSeriesSplit(n_splits=5)

    categories = _categorize_features(df, feature_cols)

    # Define feature subsets (cumulative)
    subsets = [
        ("1_baseline", categories["rolling_features"][:0]),  # Empty — use cases lag_1 only
        ("2_lag_only", [f for f in feature_cols if "lag_1" in f]),
        ("3_lag_rolling", [f for f in feature_cols if "lag_1" in f or "rolling_" in f]),
        ("4_lag_rolling_climate", [f for f in feature_cols
                                   if "lag_1" in f or "rolling_" in f
                                   or f in categories["climate_features"]]),
        ("5_add_temporal", [f for f in feature_cols
                            if "lag_1" in f or "rolling_" in f
                            or f in categories["climate_features"]
                            or f in categories["temporal_features"]]),
        ("6_add_interactions", [f for f in feature_cols
                                if "lag_1" in f or "rolling_" in f
                                or f in categories["climate_features"]
                                or f in categories["temporal_features"]
                                or "cases_lag1_x" in f or "rainfall_lag1_x" in f
                                or "humidity_lag1_x" in f or "pop_density_x" in f
                                or "temp_x_humidity_lag1" in f
                                or "vapor_pressure_x" in f or "urban_pop_x" in f
                                or "cum_rainfall" in f]),
        ("7_full_set", feature_cols),
    ]

    # Fix baseline: use only cases_lag_1 (pure baseline — previous month only)
    cases_lag1 = [f for f in feature_cols if f == "cases_lag_1"]
    subsets[0] = ("1_baseline_cases_lag1", cases_lag1)

    results = {"n_features_total": len(feature_cols), "subsets": []}

    for name, feats in tqdm(subsets, desc="Ablation study"):
        if not feats:
            results["subsets"].append({
                "name": name, "n_features": 0,
                "cv_auc_mean": None, "cv_auc_std": None,
                "test_auc": None, "error": "No features",
            })
            continue

        idx = [feature_cols.index(f) for f in feats if f in feature_cols]
        X_sub = X[:, idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_sub[:split_idx])
        X_test = scaler.transform(X_sub[split_idx:])

        cv_aucs = []
        for train_idx, val_idx in tscv.split(X_train):
            if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
                cv_aucs.append(0.5)
                continue
            try:
                clf = XGBClassifier(
                    n_estimators=100, learning_rate=0.05, max_depth=5,
                    random_state=42, n_jobs=-1, eval_metric="logloss",
                )
                clf.fit(X_train[train_idx], y[train_idx])
                probs = clf.predict_proba(X_train[val_idx])[:, 1]
                try:
                    auc_val = roc_auc_score(y[val_idx], probs)
                    if np.isnan(auc_val) or np.isinf(auc_val):
                        cv_aucs.append(0.5)
                    else:
                        cv_aucs.append(float(auc_val))
                except ValueError:
                    cv_aucs.append(0.5)
            except Exception:
                cv_aucs.append(0.5)

        clf = XGBClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=5,
            random_state=42, n_jobs=-1, eval_metric="logloss",
        )
        clf.fit(X_train, y[:split_idx])
        probs = clf.predict_proba(X_test)[:, 1]
        try:
            test_auc = float(roc_auc_score(y[split_idx:], probs))
        except ValueError:
            test_auc = 0.5

        entry = {
            "name": name,
            "n_features": len(feats),
            "cv_auc_mean": round(float(np.mean(cv_aucs)), 4),
            "cv_auc_std": round(float(np.std(cv_aucs)), 4),
            "test_auc": round(test_auc, 4),
        }
        results["subsets"].append(entry)
        logger.info("%s — %d features: CV AUC=%.4f±%.4f, Test AUC=%.4f",
                     name, len(feats), entry["cv_auc_mean"],
                     entry["cv_auc_std"], test_auc)

    # Save results
    path = OUTPUTS_DIR / "ablation_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Ablation results saved to %s", path)

    return results


if __name__ == "__main__":
    run_ablation_study()
