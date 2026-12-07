"""Weather data collector using the NASA POWER API.

Fetches daily weather variables for all 77 Nepal districts,
aggregates to monthly resolution, and saves to CSV.

Variables fetched:
  T2M          – Average temperature (°C)
  T2M_MAX      – Maximum temperature (°C)
  T2M_MIN      – Minimum temperature (°C)
  PRECTOTCORR  – Precipitation (mm/day, bias-corrected)
  RH2M         – Relative humidity (%)
  WS2M         – Wind speed (m/s)
  ALLSKY_SFC_SW_DWN – Solar radiation (W/m²)
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.weather")

START_YEAR = 2019
END_YEAR = 2025

# NASA POWER API v2 endpoint (daily point data)
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Variable names in the NASA POWER API
POWER_VARS = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M,WS2M,ALLSKY_SFC_SW_DWN"


def fetch_weather(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> pd.DataFrame:
    """Fetch monthly weather data for all Nepal districts via NASA POWER.

    Parameters
    ----------
    start_year : int
        First year to fetch (default 2019).
    end_year : int
        Last year to fetch (default 2025).

    Returns
    -------
    pd.DataFrame with monthly weather for all districts.
    """
    from .nepal_districts import UNIQUE_DISTRICTS

    districts = UNIQUE_DISTRICTS
    all_frames: List[pd.DataFrame] = []
    failed: List[str] = []

    for d in tqdm(districts, desc="Fetching weather (NASA POWER)"):
        try:
            df = _fetch_district_weather(d, start_year, end_year)
            if df is not None and not df.empty:
                all_frames.append(df)
            else:
                failed.append(d["district"])
        except Exception as exc:
            logger.warning("Weather fetch failed for %s: %s", d["district"], exc)
            failed.append(d["district"])
        time.sleep(0.2)  # Respect API rate limits (5 requests/sec max)

    if not all_frames:
        logger.warning("No real weather data fetched — generating synthetic")
        return _generate_synthetic_weather(districts, start_year, end_year)

    if failed:
        logger.warning("Weather fetch failed for %d/%d districts: %s",
                       len(failed), len(districts), failed)

    result = pd.concat(all_frames, ignore_index=True)
    _save(result)

    # Fill any failed districts with synthetic data
    if failed:
        logger.info("Generating synthetic data for %d failed districts", len(failed))
        for d in districts:
            if d["district"] in failed:
                synthetic = _generate_synthetic_weather(
                    [d], start_year, end_year
                )
                all_frames.append(synthetic)
        if all_frames:
            result = pd.concat(all_frames, ignore_index=True)
            _save(result)

    return result


def _fetch_district_weather(
    district: Dict, start_year: int, end_year: int
) -> pd.DataFrame:
    """Fetch weather for a single district from NASA POWER API v2."""
    lat = district["lat"]
    lon = district["lon"]

    start = f"{start_year}0101"
    end = f"{end_year}1231"

    params = {
        "parameters": POWER_VARS,
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }

    resp = requests.get(POWER_URL, params=params, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get("properties", {}).get("parameter", {})
    if not daily:
        logger.warning("No daily data for %s", district["district"])
        return pd.DataFrame()

    # Build daily DataFrame
    records = []
    for date_str, t2m_val in daily.get("T2M", {}).items():
        try:
            dt = datetime.strptime(date_str, "%Y%m%d")
            records.append(
                {
                    "date": dt,
                    "year": dt.year,
                    "month": dt.month,
                    "district": district["district"],
                    "province": district["province"],
                    "avg_temp": daily.get("T2M", {}).get(date_str),
                    "max_temp": daily.get("T2M_MAX", {}).get(date_str),
                    "min_temp": daily.get("T2M_MIN", {}).get(date_str),
                    "rainfall": daily.get("PRECTOTCORR", {}).get(date_str),
                    "humidity": daily.get("RH2M", {}).get(date_str),
                    "wind_speed": daily.get("WS2M", {}).get(date_str),
                    "solar_radiation": daily.get("ALLSKY_SFC_SW_DWN", {}).get(date_str),
                    "elevation": district["elevation"],
                }
            )
        except (ValueError, TypeError):
            continue

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Aggregate daily to monthly
    monthly = (
        df.groupby(["year", "month", "district", "province", "elevation"])
        .agg(
            avg_temp=("avg_temp", "mean"),
            max_temp=("max_temp", "max"),
            min_temp=("min_temp", "min"),
            rainfall=("rainfall", "sum"),
            humidity=("humidity", "mean"),
            wind_speed=("wind_speed", "mean"),
            solar_radiation=("solar_radiation", "mean"),
        )
        .reset_index()
    )
    monthly["date"] = pd.to_datetime(
        monthly["year"].astype(str)
        + "-"
        + monthly["month"].astype(str).str.zfill(2)
        + "-15"
    )
    return monthly


def _generate_synthetic_weather(
    districts: List[Dict], start_year: int, end_year: int
) -> pd.DataFrame:
    """Generate realistic synthetic weather data for Nepal districts.

    Uses elevation-based temperature adjustments and monsoon
    rainfall patterns to produce plausible monthly values.
    """
    rng = np.random.default_rng(42)
    records = []

    for d in tqdm(districts, desc="Generating synthetic weather"):
        lat = d["lat"]
        elev = d["elevation"]

        # Temperature decreases ~6.5°C per 1000m elevation
        base_temp = 25 - (elev / 1000) * 6.5
        # Latitude correction: northern districts slightly cooler
        base_temp -= (lat - 27.0) * 0.5

        for year in range(start_year, end_year + 1):
            for month in range(1, 13):
                # Seasonal temperature
                seasonal_offset = 10 * np.sin(2 * np.pi * (month - 3) / 12)
                avg_temp = base_temp + seasonal_offset + rng.normal(0, 1)

                # Monsoon rainfall (June-September)
                if 6 <= month <= 9:
                    rainfall = rng.gamma(2, 50) + 50
                elif month in [12, 1, 2]:
                    rainfall = rng.gamma(1, 10) + 5
                else:
                    rainfall = rng.gamma(1.5, 20) + 20

                max_temp = avg_temp + rng.uniform(3, 8)
                min_temp = avg_temp - rng.uniform(5, 12)
                humidity = 60 + np.sin(2 * np.pi * month / 12) * 15 + rng.normal(0, 5)
                wind_speed = rng.uniform(0.5, 4.0)
                solar_rad = 200 + np.cos(2 * np.pi * month / 12) * 100 + rng.normal(0, 30)

                records.append(
                    {
                        "year": year,
                        "month": month,
                        "date": pd.Timestamp(year=year, month=month, day=15),
                        "district": d["district"],
                        "province": d["province"],
                        "avg_temp": round(max(-10, avg_temp), 2),
                        "max_temp": round(max(-5, max_temp), 2),
                        "min_temp": round(max(-20, min_temp), 2),
                        "rainfall": round(max(0, rainfall), 2),
                        "humidity": round(max(20, min(100, humidity)), 2),
                        "wind_speed": round(max(0, wind_speed), 2),
                        "solar_radiation": round(max(0, solar_rad), 2),
                        "elevation": elev,
                    }
                )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    _save(df)
    return df


def _save(df: pd.DataFrame) -> None:
    """Save the weather DataFrame to CSV."""
    out = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "weather_data.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Saved %d weather records to %s", len(df), out)