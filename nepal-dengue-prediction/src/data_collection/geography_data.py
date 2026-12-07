"""Geography data collector: GADM Nepal district boundaries.

Downloads Nepal administrative boundaries (level 2 = districts)
from GADM and saves them as GeoJSON for use with GeoPandas,
Folium, and the Streamlit dashboard.
"""

import logging
from pathlib import Path

import geopandas as gpd
import requests

logger = logging.getLogger("dengue-prediction.geography")

GADM_URL = (
    "https://biogeo.ucdavis.edu/data/gadm/gadm4.1/shp/"
    "gadm41_NPL_shp.zip"
)


def fetch_geography() -> str:
    """Download GADM Nepal level-2 boundaries and save as GeoJSON.

    Returns
    -------
    str
        Path to the saved GeoJSON file.
    """
    root = Path(__file__).resolve().parent.parent.parent
    geo_dir = root / "data" / "external"
    geo_dir.mkdir(parents=True, exist_ok=True)

    zip_path = geo_dir / "gadm41_NPL_shp.zip"
    shp_path = geo_dir / "gadm41_NPL_shp" / "gadm41_NPL_2.shp"
    geojson_path = geo_dir / "nepal_districts.geojson"

    if not shp_path.exists():
        try:
            _download_gadm(zip_path)
        except Exception as exc:
            logger.warning("GADM download failed: %s", exc)
            return _create_fallback_geojson(root)

    if shp_path.exists():
        gdf = gpd.read_file(shp_path)
        gdf.to_file(geojson_path, driver="GeoJSON")
        logger.info("Saved district boundaries to %s", geojson_path)
    else:
        logger.warning("GADM shapefile not found; using district coordinates only")
        geojson_path = _create_fallback_geojson(root)

    return str(geojson_path)


def _download_gadm(zip_path: Path) -> None:
    """Download the GADM Nepal zip file."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading GADM Nepal boundaries …")
    resp = requests.get(GADM_URL, timeout=120)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)
    logger.info("Downloaded GADM zip to %s", zip_path)


def _create_fallback_geojson(root: Path) -> str:
    """Create a minimal GeoJSON from district coordinates."""
    from src.data_collection.nepal_districts import UNIQUE_DISTRICTS

    features = []
    for d in UNIQUE_DISTRICTS:
        feature = {
            "type": "Feature",
            "properties": {
                "district": d["district"],
                "province": d["province"],
                "elevation": d["elevation"],
            },
            "geometry": {
                "type": "Point",
                "coordinates": [d["lon"], d["lat"]],
            },
        }
        features.append(feature)

    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }

    geojson_path = root / "data" / "external" / "nepal_districts.geojson"
    geojson_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with open(geojson_path, "w") as f:
        json.dump(geojson, f)

    logger.info("Saved fallback GeoJSON to %s", geojson_path)
    return str(geojson_path)