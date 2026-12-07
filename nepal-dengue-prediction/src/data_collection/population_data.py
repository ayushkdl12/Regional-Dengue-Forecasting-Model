"""Population data collector for Nepal districts.

Fetches population data from WorldPop and Nepal Census sources.
Falls back to synthetic population estimates when real data
is not programmatically accessible.
"""

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.population")


def fetch_population() -> pd.DataFrame:
    """Return a DataFrame with population data for all 77 districts.

    Columns: district, province, population, population_density,
    urban_population, rural_population.

    Tries WorldPop API first, then falls back to synthetic estimates.
    """
    from src.data_collection.nepal_districts import UNIQUE_DISTRICTS

    districts = UNIQUE_DISTRICTS

    real_df = _try_worldpop(districts)
    if real_df is not None:
        logger.info("Loaded population data from WorldPop (%d districts)", len(real_df))
        return real_df

    logger.warning("WorldPop unavailable — generating synthetic population data")
    return _generate_synthetic(districts)


def _try_worldpop(districts: List[Dict]) -> pd.DataFrame:
    """Attempt to fetch population from WorldPop API."""
    try:
        rows = []
        for d in districts:
            lat, lon = d["lat"], d["lon"]
            url = (
                "https://api.worldpop.org/v1/population"
                f"?lat={lat}&lon={lon}&resolution=10&format=json"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                pop = data.get("population", 0)
                area_km2 = data.get("area_km2", 100)
                rows.append(
                    {
                        "district": d["district"],
                        "province": d["province"],
                        "population": pop,
                        "population_density": pop / area_km2 if area_km2 > 0 else 0,
                        "urban_population": int(pop * 0.25),
                        "rural_population": int(pop * 0.75),
                        "area_km2": area_km2,
                    }
                )
        if rows:
            return pd.DataFrame(rows)
    except Exception as exc:
        logger.warning("WorldPop fetch failed: %s", exc)
    return None


def _generate_synthetic(districts: List[Dict]) -> pd.DataFrame:
    """Generate synthetic population estimates."""
    rng = np.random.default_rng(42)
    rows = []
    for d in districts:
        lat = d["lat"]
        # Terai districts have higher population density
        if lat < 27.5:
            pop = rng.uniform(200_000, 1_500_000)
        elif lat < 28.5:
            pop = rng.uniform(50_000, 500_000)
        else:
            pop = rng.uniform(10_000, 200_000)

        area = rng.uniform(50, 3000)
        rows.append(
            {
                "district": d["district"],
                "province": d["province"],
                "population": int(pop),
                "population_density": pop / area,
                "urban_population": int(pop * rng.uniform(0.15, 0.40)),
                "rural_population": int(pop * rng.uniform(0.60, 0.85)),
                "area_km2": round(area, 1),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = fetch_population()
    raw_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_dir / "population_data.csv", index=False)
    print(f"Saved {len(df)} population records")