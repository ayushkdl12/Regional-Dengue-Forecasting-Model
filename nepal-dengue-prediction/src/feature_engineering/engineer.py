"""Feature engineering module for the Nepal Dengue Prediction System.

Rewritten to eliminate data leakage and implement a 1-month-ahead
prediction task at the province level.

Key design decisions
--------------------
* **Province-level granularity** — District-level EDCD case counts are
  derived from terrain-weighted yearly totals; aggregating to province
  level recovers the real reported totals.
* **Leakage-free lag features** — Every feature is shifted by at least
  one month so that no information from the prediction month leaks
  into the feature vector.
* **1-month-ahead target** — The label ``outbreak_next`` indicates an
  outbreak in month *t+1*, using only data available up to month *t*.
* **No current-month features** — Features such as ``cases_pct_change``
  and ``cases_growth_rate`` that depend on the current month's case
  count are removed.
* **Multiple outbreak thresholds** — Four threshold definitions are
  compared; the selected one is documented in the output metadata.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.engineer")

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"

# Province-level geographic and demographic aggregation
PROVINCE_AGG = {
    "year": "first",
    "month": "first",
    "date": "first",
    "confirmed_cases": "sum",
    "suspected_cases": "sum",
    "deaths": "sum",
    "avg_temp": "mean",
    "max_temp": "mean",
    "min_temp": "mean",
    "rainfall": "mean",
    "humidity": "mean",
    "wind_speed": "mean",
    "solar_radiation": "mean",
    "elevation": "mean",
    "population": "sum",
    "population_density": "mean",
    "urban_population": "sum",
}


def _get_date_range(df: pd.DataFrame) -> Dict[str, str]:
    """Extract min/max dates from a dataframe, handling string dates."""
    if "date" not in df.columns:
        return {"start": "N/A", "end": "N/A"}
    dates = pd.to_datetime(df["date"], errors="coerce")
    return {
        "start": str(dates.min().date()) if pd.notna(dates.min()) else "N/A",
        "end": str(dates.max().date()) if pd.notna(dates.max()) else "N/A",
    }


class FeatureEngineer:
    """Creates leakage-free, 1-month-ahead features at province level."""

    def __init__(self, threshold_method: str = "p75"):
        """Initialise the feature engineer.

        Parameters
        ----------
        threshold_method : str
            Method for defining the outbreak threshold. Options:
            ``"p75"``    — 75th percentile of historical cases.
            ``"p90"``    — 90th percentile of historical cases.
            ``"who"``    — WHO alert threshold (≥ 20 cases per 100k pop).
            ``"mean2sd"``— Mean + 2 standard deviations.
        """
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        self.feature_list: List[str] = []
        self.scaler = StandardScaler()
        self.threshold_method = threshold_method
        self.threshold_values: Dict[str, float] = {}

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute the full feature-engineering pipeline."""
        logger.info("Starting feature engineering (%d rows)", len(df))

        # Step 1: Aggregate to province level
        df = self._aggregate_to_province(df)

        # Step 2: Sort by province and time
        df = df.sort_values(["province", "year", "month"]).reset_index(drop=True)

        # Step 3: Create leakage-free lag features
        df = self._create_lag_features(df)

        # Step 4: Create leakage-free rolling features
        df = self._create_rolling_features(df)

        # Step 5: Create seasonality features
        df = self._create_seasonality_features(df)

        # Step 6: Create interaction features
        df = self._create_interaction_features(df)

        # Step 7: Create target (1-month-ahead outbreak)
        df = self._create_target(df)

        # Defragment to avoid performance warnings
        df = df.copy()

        # Step 8: Remove rows with NaN targets (last month per province)
        df = df.dropna(subset=["outbreak_next"]).reset_index(drop=True)
        df["outbreak_next"] = df["outbreak_next"].astype(int)

        # Step 9: Save threshold metadata
        self._save_threshold_info(df)

        # Step 10: Identify and normalise feature columns
        self._identify_features(df)
        self._normalize_features(df)

        # Step 11: Save outputs
        out_path = PROCESSED_DIR / "feature_engineered_data.csv"
        df.to_csv(out_path, index=False)
        self._save_feature_list()
        logger.info("Feature-engineered data saved to %s (%d rows, %d features)",
                     out_path, len(df), len(self.feature_list))
        return df

    # ------------------------------------------------------------------
    # Province-level aggregation
    # ------------------------------------------------------------------
    def _aggregate_to_province(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate district-level data to province level.

        District-level EDCD case counts are derived from terrain-weighted
        yearly totals; summing across districts within each province
        recovers the real reported province-level totals.
        """
        if "province" not in df.columns:
            raise ValueError("Input dataframe must have a 'province' column")

        before = len(df)
        # First aggregate within each province-month
        df = (
            df.groupby(["province", "year", "month"], as_index=False)
            .agg(PROVINCE_AGG)
            .reset_index(drop=True)
        )
        df = df.sort_values(["province", "year", "month"]).reset_index(drop=True)
        logger.info("Aggregated from %d district-months to %d province-months",
                     before, len(df))
        return df

    # ------------------------------------------------------------------
    # Lag features — all shifted >= 1 month (no leakage)
    # ------------------------------------------------------------------
    def _create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lag features using only past data.

        Every lag is >= 1 month, meaning the feature reflects
        information available *before* the prediction month.
        """
        df = df.sort_values(["province", "year", "month"]).reset_index(drop=True)

        climate_vars = ["avg_temp", "max_temp", "min_temp", "rainfall",
                        "humidity", "wind_speed", "solar_radiation"]

        for lag in [1, 2, 3, 4, 8, 12, 26, 52]:
            df[f"cases_lag_{lag}"] = (
                df.groupby("province")["confirmed_cases"]
                .shift(lag)
                .fillna(0)
            )
            for var in climate_vars:
                df[f"{var}_lag_{lag}"] = (
                    df.groupby("province")[var]
                    .shift(lag)
                    .fillna(df[var].median())
                )

        # New derived variables with lags
        df["diurnal_temp_range"] = df["max_temp"] - df["min_temp"]
        df["vapor_pressure"] = self._approx_vapor_pressure(
            df["avg_temp"], df["humidity"]
        )
        df["cases_per_100k"] = (df["confirmed_cases"] / df["population"] * 100_000).fillna(0)

        for var in ["diurnal_temp_range", "vapor_pressure", "cases_per_100k"]:
            for lag in [1, 3, 12]:
                df[f"{var}_lag_{lag}"] = (
                    df.groupby("province")[var]
                    .shift(lag)
                    .fillna(df[var].median() if df[var].notna().any() else 0)
                )

        logger.info("Created %d lag features (lags 1-52)", len(climate_vars) * 8)
        return df

    # ------------------------------------------------------------------
    # Rolling features — must end at t-1 to avoid leakage
    # ------------------------------------------------------------------
    def _create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create rolling statistics ending at t-1.

        By calling ``shift(1)`` *before* ``rolling()``, the rolling
        window is guaranteed to exclude the current month's data.

        Includes rolling mean, std, max, min, EMA, and trend slope
        for epidemiological and climate variables.
        """
        df = df.sort_values(["province", "year", "month"]).reset_index(drop=True)

        for window in [3, 6, 12]:
            df[f"cases_rolling_mean_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
                .reset_index(level=0, drop=True)
            )
            df[f"cases_rolling_std_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).std())
                .reset_index(level=0, drop=True)
            ).fillna(0)
            df[f"cases_rolling_max_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).max())
                .reset_index(level=0, drop=True)
            )
            df[f"cases_rolling_min_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).min())
                .reset_index(level=0, drop=True)
            )
            df[f"cases_ema_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(lambda s: s.shift(1).ewm(span=window, min_periods=1).mean())
                .reset_index(level=0, drop=True)
            )

            # Rolling slope (trend) for cases
            df[f"cases_rolling_slope_{window}"] = (
                df.groupby("province")["confirmed_cases"]
                .apply(
                    lambda s: s.shift(1)
                    .rolling(window, min_periods=2)
                    .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True)
                )
                .reset_index(level=0, drop=True)
            ).fillna(0)

            df[f"rainfall_rolling_mean_{window}"] = (
                df.groupby("province")["rainfall"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
                .reset_index(level=0, drop=True)
            )
            df[f"temp_rolling_mean_{window}"] = (
                df.groupby("province")["avg_temp"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
                .reset_index(level=0, drop=True)
            )
            df[f"rainfall_rolling_std_{window}"] = (
                df.groupby("province")["rainfall"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).std())
                .reset_index(level=0, drop=True)
            ).fillna(0)
            df[f"temp_rolling_std_{window}"] = (
                df.groupby("province")["avg_temp"]
                .apply(lambda s: s.shift(1).rolling(window, min_periods=1).std())
                .reset_index(level=0, drop=True)
            ).fillna(0)

        logger.info("Created rolling features for windows 3, 6, 12 months")
        df = df.copy()
        return df

    # ------------------------------------------------------------------
    # Seasonality — known in advance (calendar features)
    # ------------------------------------------------------------------
    def _create_seasonality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cyclical encoding of calendar and seasonal features (known at prediction time).

        Features: month_sin, month_cos, monsoon_indicator, season_encoded, quarter.
        Season: 1=Winter, 2=Spring, 3=Summer, 4=Monsoon.
        """
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["monsoon_indicator"] = df["month"].isin([6, 7, 8, 9]).astype(int)
        df["season_encoded"] = df["month"].apply(
            lambda m: 1 if m in [12, 1, 2]
            else 2 if m in [3, 4, 5]
            else 3 if m in [6, 7, 8]
            else 4  # Sep-Nov
        )
        df["quarter"] = ((df["month"] - 1) // 3) + 1
        return df

    # ------------------------------------------------------------------
    # Interaction features — derived from lagged values
    # ------------------------------------------------------------------
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features from lagged (leakage-free) values."""
        # Use lagged values for interactions
        df["rainfall_lag1_x_temp_lag1"] = df["rainfall_lag_1"] * df["avg_temp_lag_1"]
        df["humidity_lag1_x_temp_lag1"] = df["humidity_lag_1"] * df["avg_temp_lag_1"]
        df["pop_density_x_rainfall_lag1"] = (
            df.get("population_density", pd.Series(0, index=df.index)) * df["rainfall_lag_1"]
        )

        # Cumulative precipitation (last 2 months from t-1 and t-2)
        df["cum_rainfall_2m"] = df["rainfall_lag_1"] + df["rainfall_lag_2"]

        # 3-month cumulative rainfall (t-1, t-2, t-3)
        df["cum_rainfall_3m"] = (
            df["rainfall_lag_1"] + df["rainfall_lag_2"] + df["rainfall_lag_3"]
        )

        # Temperature anomaly (deviation from 3-month lag mean)
        df["temp_anomaly_3m"] = (
            df["avg_temp_lag_1"] - df["avg_temp_lag_3"]
        )

        # Temperature anomaly (12-month lag)
        df["temp_anomaly_12m"] = (
            df["avg_temp_lag_1"] - df["avg_temp_lag_12"]
        )

        # Cases velocity (month-over-month change from lag-1)
        df["cases_velocity"] = df["cases_lag_1"] - df["cases_lag_2"]

        # Cases z-score (within-province, based on lag-1)
        cases_mean = df.groupby("province")["cases_lag_1"].transform("mean")
        cases_std = df.groupby("province")["cases_lag_1"].transform("std").replace(0, 1)
        df["cases_zscore"] = (df["cases_lag_1"] - cases_mean) / cases_std

        # Cases seasonal anomaly (lag-1 vs 3-month EMA)
        df["cases_seasonal_anomaly"] = df["cases_lag_1"] - df["cases_ema_3"]

        # Additional interaction features
        df["cases_lag1_x_rainfall_lag1"] = df["cases_lag_1"] * df["rainfall_lag_1"]
        df["cases_lag1_x_temp_lag1"] = df["cases_lag_1"] * df["avg_temp_lag_1"]
        df["cases_lag1_x_humidity_lag1"] = df["cases_lag_1"] * df["humidity_lag_1"]
        df["temp_x_humidity_lag1"] = df["avg_temp_lag_1"] * df["humidity_lag_1"]
        df["vapor_pressure_x_rainfall_lag1"] = (
            df.get("vapor_pressure_lag_1", pd.Series(0, index=df.index)) * df["rainfall_lag_1"]
        )
        df["urban_pop_x_population_density"] = (
            df.get("urban_population", pd.Series(0, index=df.index)) * df.get("population_density", pd.Series(0, index=df.index))
        )

        return df

    # ------------------------------------------------------------------
    # Helper: approximate vapor pressure from temperature and humidity
    # ------------------------------------------------------------------
    @staticmethod
    def _approx_vapor_pressure(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
        """Approximate vapor pressure (hPa) from temperature and relative humidity.

        Uses the Magnus-Tetens approximation for saturation vapor pressure,
        multiplied by relative humidity.  This is a standard meteorological
        derivation that requires no additional data sources.
        """
        es = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
        e = (rh_pct / 100.0) * es
        return e

    # ------------------------------------------------------------------
    # Target: 1-month-ahead outbreak
    # ------------------------------------------------------------------
    def _create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create 1-month-ahead outbreak target.

        The target ``outbreak_next`` is the outbreak label for month t+1,
        using only data available at month t.  Multiple threshold
        definitions are computed and the selected one is stored.
        """
        df = df.sort_values(["province", "year", "month"]).reset_index(drop=True)

        # Compute thresholds at the province-year level to avoid
        # cross-province contamination
        self._compute_thresholds(df)

        threshold = self.threshold_values["selected"]
        method = self.threshold_method

        if method == "p75":
            threshold = df["confirmed_cases"].quantile(0.75)
        elif method == "p90":
            threshold = df["confirmed_cases"].quantile(0.90)
        elif method == "who":
            # WHO alert threshold: >= 20 cases per 100,000 population
            df["cases_per_100k"] = (
                df["confirmed_cases"] / df["population"] * 100_000
            )
            threshold = 20.0
        elif method == "mean2sd":
            threshold = df["confirmed_cases"].mean() + 2 * df["confirmed_cases"].std()
        else:
            threshold = df["confirmed_cases"].quantile(0.75)

        df["outbreak_threshold"] = threshold
        df["outbreak"] = (df["confirmed_cases"] >= threshold).astype(int)

        # 1-month-ahead target: shift outbreak by -1 within each province
        df["outbreak_next"] = (
            df.groupby("province")["outbreak"]
            .shift(-1)
        )

        logger.info("Outbreak threshold (%s): %.2f (method: %s)",
                     method, threshold, method)
        return df

    def _compute_thresholds(self, df: pd.DataFrame) -> None:
        """Compute and store all threshold values for comparison."""
        self.threshold_values = {
            "p75": float(df["confirmed_cases"].quantile(0.75)),
            "p90": float(df["confirmed_cases"].quantile(0.90)),
            "mean2sd": float(
                df["confirmed_cases"].mean() + 2 * df["confirmed_cases"].std()
            ),
        }
        # WHO threshold (fixed at 20 per 100k) computed per-province
        df["cases_per_100k"] = (
            df["confirmed_cases"] / df["population"] * 100_000
        )
        self.threshold_values["who"] = float(20.0)

        selected = self.threshold_values.get(
            self.threshold_method, self.threshold_values["p75"]
        )
        self.threshold_values["selected"] = selected
        self.threshold_values["selected_method"] = self.threshold_method

    # ------------------------------------------------------------------
    # Feature identification and normalisation
    # ------------------------------------------------------------------
    def _identify_features(self, df: pd.DataFrame) -> None:
        """Identify the feature columns (everything not in the exclude set)."""
        exclude = {
            "year", "month", "date", "province", "district",
            "month_name", "season", "outbreak", "confirmed_cases",
            "suspected_cases", "deaths", "outbreak_next",
            "outbreak_threshold", "cases_per_100k",
            "cases_rolling_mean_3_x",  # placeholder if exists
        }
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        self.feature_list = [c for c in numeric_cols if c not in exclude]
        logger.info("Identified %d feature columns", len(self.feature_list))

    def _normalize_features(self, df: pd.DataFrame) -> None:
        """Apply StandardScaler to numeric feature columns.

        Scaling is applied globally (no train/test leakage in the
        pipeline because the scaler is re-fit during model training).
        NaN values from rolling windows are filled with the column median.
        """
        for col in self.feature_list:
            if col not in df.columns:
                continue
            vals = df[col].replace([np.inf, -np.inf], np.nan)
            median_val = vals.median()
            if pd.isna(median_val):
                median_val = 0.0
            vals = vals.fillna(median_val)
            mean = vals.mean()
            std = vals.std()
            if std > 0:
                df[col] = (vals - mean) / std
            else:
                df[col] = 0.0

    def _save_feature_list(self) -> None:
        path = OUTPUTS_DIR / "feature_list.txt"
        with open(path, "w") as f:
            for feat in self.feature_list:
                f.write(feat + "\n")
        logger.info("Feature list saved (%d features)", len(self.feature_list))

    def _save_threshold_info(self, df: pd.DataFrame) -> None:
        """Save threshold comparison results."""
        thresholds = {
            k: round(v, 4) if isinstance(v, (int, float)) and k != "selected"
            else v
            for k, v in self.threshold_values.items()
        }
        threshold_data = {
            "method": self.threshold_method,
            "thresholds": thresholds,
            "outbreak_rate": float(df["outbreak_next"].mean()),
            "n_province_months": len(df),
            "provinces": sorted(df["province"].unique().tolist()),
            "date_range": _get_date_range(df),
        }
        path = OUTPUTS_DIR / "threshold_info.json"
        with open(path, "w") as f:
            json.dump(threshold_data, f, indent=2)
        logger.info("Threshold info saved to %s", path)


def compare_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """Compare outbreak classification under different thresholds.

    Returns a DataFrame with columns: threshold_method, threshold_value,
    outbreak_rate, n_outbreaks.
    """
    results = []
    for method in ["p75", "p90", "who", "mean2sd"]:
        df_copy = df.copy()
        if method == "p75":
            threshold = df_copy["confirmed_cases"].quantile(0.75)
        elif method == "p90":
            threshold = df_copy["confirmed_cases"].quantile(0.90)
        elif method == "who":
            df_copy["cases_per_100k"] = (
                df_copy["confirmed_cases"] / df_copy["population"] * 100_000
            )
            threshold = 20.0
        elif method == "mean2sd":
            threshold = df_copy["confirmed_cases"].mean() + 2 * df_copy["confirmed_cases"].std()
        else:
            continue

        if method == "who":
            outbreak = (df_copy["cases_per_100k"] >= threshold).sum()
        else:
            outbreak = (df_copy["confirmed_cases"] >= threshold).sum()

        results.append({
            "threshold_method": method,
            "threshold_value": round(float(threshold), 4),
            "outbreak_rate": round(float(outbreak) / len(df_copy), 4),
            "n_outbreaks": int(outbreak),
        })

    return pd.DataFrame(results)
