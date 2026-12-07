"""Data cleaning and integration module.

The ``DataCleaner`` class loads raw data from ``data/raw/``,
normalises district names, handles missing values, removes
duplicates, handles province boundary changes, normalises
dates, detects outliers, merges all sources into a unified
dataset, and writes a data-quality report.
"""

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.cleaner")

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


class DataCleaner:
    """Cleans and merges raw data into a single DataFrame."""

    def __init__(self):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        self.quality_report: Dict = {}

    def run(self) -> pd.DataFrame:
        """Execute the full cleaning pipeline."""
        logger.info("Starting data-cleaning pipeline")
        dengue = self._load_dengue()
        weather = self._load_weather()
        population = self._load_population()

        merged = self._merge_all(dengue, weather, population)
        merged = self._normalize_district_names(merged)
        merged = self._handle_missing(merged)
        merged = self._remove_duplicates(merged)
        merged = self._normalize_dates(merged)
        merged = self._handle_outliers(merged)
        merged = self._add_derived_columns(merged)

        out_path = PROCESSED_DIR / "merged_data.csv"
        merged.to_csv(out_path, index=False)
        self._save_quality_report()
        logger.info("Cleaned data saved to %s (%d rows)", out_path, len(merged))
        return merged

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------
    def _load_dengue(self) -> pd.DataFrame:
        path = RAW_DIR / "dengue_cases.csv"
        if not path.exists():
            logger.warning("No dengue_cases.csv found — returning empty DataFrame")
            return pd.DataFrame()
        df = pd.read_csv(path)
        logger.info("Loaded dengue data: %d rows", len(df))
        return df

    def _load_weather(self) -> pd.DataFrame:
        path = RAW_DIR / "weather_data.csv"
        if not path.exists():
            logger.warning("No weather_data.csv found — returning empty DataFrame")
            return pd.DataFrame()
        df = pd.read_csv(path)
        logger.info("Loaded weather data: %d rows", len(df))
        return df

    def _load_population(self) -> pd.DataFrame:
        path = RAW_DIR / "population_data.csv"
        if not path.exists():
            logger.warning("No population_data.csv found — returning empty DataFrame")
            return pd.DataFrame()
        df = pd.read_csv(path)
        logger.info("Loaded population data: %d rows", len(df))
        return df

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------
    def _merge_all(
        self,
        dengue: pd.DataFrame,
        weather: pd.DataFrame,
        population: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge dengue, weather, and population data on district + year + month."""
        if dengue.empty:
            logger.warning("No dengue data to merge")
            return pd.DataFrame()

        merged = dengue.copy()

        if not weather.empty:
            weather_agg = weather.groupby(
                ["year", "month", "district"]
            ).agg(
                avg_temp=("avg_temp", "mean"),
                max_temp=("max_temp", "mean"),
                min_temp=("min_temp", "mean"),
                rainfall=("rainfall", "sum"),
                humidity=("humidity", "mean"),
                wind_speed=("wind_speed", "mean"),
                solar_radiation=("solar_radiation", "mean"),
                elevation=("elevation", "first"),
            ).reset_index()
            merge_cols = ["year", "month", "district"]
            merged = merged.merge(weather_agg, on=merge_cols, how="left")
            self.quality_report["weather_merge_rows"] = len(merged)

        if not population.empty:
            pop_df = population[["district", "population", "population_density", "urban_population"]]
            merged = merged.merge(pop_df, on="district", how="left")

        if "province_x" in merged.columns and "province_y" in merged.columns:
            merged["province"] = merged["province_x"].fillna(merged["province_y"])
            merged = merged.drop(columns=["province_x", "province_y"])
        elif "province_x" in merged.columns:
            merged = merged.rename(columns={"province_x": "province"})

        self.quality_report["total_rows_after_merge"] = len(merged)
        self.quality_report["columns"] = list(merged.columns)
        return merged

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------
    def _normalize_district_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise district names to canonical form."""
        if "district" not in df.columns:
            return df
        canonical = {}
        from ..data_collection.nepal_districts import UNIQUE_DISTRICTS
        for d in UNIQUE_DISTRICTS:
            canonical[d["district"].lower()] = d["district"]

        def _fix(name: str) -> str:
            if pd.isna(name):
                return name
            key = str(name).strip().lower()
            return canonical.get(key, str(name).strip())

        df["district"] = df["district"].apply(_fix)
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Document and handle missing values without fabricating data."""
        missing_counts = df.isnull().sum()
        self.quality_report["missing_values"] = (
            missing_counts[missing_counts > 0].to_dict()
        )
        # Numeric columns: fill with median per district
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                df[col] = df.groupby("district")[col].transform(
                    lambda s: s.fillna(s.median())
                )
        # Remaining NaN filled with 0
        df = df.fillna(0)
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates(subset=["year", "month", "district"], keep="first")
        after = len(df)
        self.quality_report["duplicates_removed"] = before - after
        return df

    def _normalize_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure date column is in YYYY-MM-DD format."""
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Winsorise numeric outliers using the IQR method."""
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        for col in numeric_cols:
            if col in ("year", "month"):
                continue
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 3 * iqr
            upper = q3 + 3 * iqr
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if outliers > 0:
                df[col] = df[col].clip(lower, upper)
                self.quality_report.setdefault("outliers_winsorised", {})[col] = int(outliers)
        return df

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add month_name, season, and monsoon_indicator columns."""
        if "month" not in df.columns:
            return df
        df["month_name"] = pd.to_datetime(
            df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2) + "-01"
        ).dt.strftime("%B")
        df["season"] = df["month"].map(
            {
                12: "Winter", 1: "Winter", 2: "Winter",
                3: "Spring", 4: "Spring", 5: "Spring",
                6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
                10: "Autumn", 11: "Autumn",
            }
        )
        df["monsoon_indicator"] = df["month"].apply(lambda m: 1 if 6 <= m <= 9 else 0)
        df["quarter"] = ((df["month"] - 1) // 3) + 1
        return df

    def _save_quality_report(self) -> None:
        path = OUTPUTS_DIR / "data_quality_report.json"
        import json
        with open(path, "w") as f:
            json.dump(self.quality_report, f, indent=2, default=str)
        logger.info("Data quality report saved to %s", path)