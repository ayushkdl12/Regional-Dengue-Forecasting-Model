"""Earth Engine data fetching utilities.

Provides functions to initialize EE, authenticate, and fetch raster and
vector data (imagery, image collections, feature collections) for a region
of interest.
"""

import csv
import ee
import geemap
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any


def initialize_earth_engine(project: str = None):
    """Initialize the Earth Engine API.

    In Google Cloud environments (GCE, Cloud Shell) this uses Application
    Default Credentials automatically.  In local environments it falls back
    to the interactive ``earthengine authenticate`` flow.

    Parameters
    ----------
    project : str, optional
        Earth Engine Cloud Project ID.  When ``None`` the function attempts
        to discover it from the environment (metadata server, ``CLOUDSDK_PROJECT``
        env var, or ``gcloud config get-value project``).
    """
    if project is None:
        project = _discover_project()

    try:
        from google.auth import default as _default
        creds, _ = _default(scopes=["https://www.googleapis.com/auth/earthengine"])
        ee.Initialize(credentials=creds, project=project)
        return
    except Exception:
        pass

    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def _discover_project() -> str:
    """Attempt to discover the active GCP project ID from common sources."""
    import os
    import subprocess

    env_val = os.environ.get("CLOUDSDK_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if env_val:
        return env_val

    try:
        result = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True, text=True, timeout=10,
        )
        pid = result.stdout.strip()
        if pid and pid != "(unset)":
            return pid
    except Exception:
        pass

    try:
        import urllib.request
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.read().decode().strip()
    except Exception:
        pass

    raise RuntimeError(
        "Could not discover a Google Cloud project. "
        "Pass it explicitly: initialize_earth_engine(project='your-project-id')"
    )


def define_geometry_from_geojson(path: str) -> ee.Geometry:
    """Create an ``ee.Geometry`` from a GeoJSON file on disk."""
    with open(path, "r") as f:
        geojson = json.load(f)

    geom_type = geojson["type"]
    coords = geojson["coordinates"]

    if geom_type == "Point":
        return ee.Geometry.Point(coords)
    elif geom_type == "Polygon":
        return ee.Geometry.Polygon(coords)
    elif geom_type == "MultiPolygon":
        return ee.Geometry.MultiPolygon(coords)
    elif geom_type == "LineString":
        return ee.Geometry.LineString(coords)
    else:
        raise ValueError(f"Unsupported geometry type: {geom_type}")


def create_default_roi() -> ee.Geometry:
    """Return a default ROI covering a small area near San Francisco."""
    return ee.Geometry.Rectangle([-122.60, 37.70, -122.35, 37.85])


def fetch_image_collection(
    collection_id: str,
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    band_names: Optional[List[str]] = None,
    cloud_cover_max: float = 20.0,
    max_images: int = 50,
) -> Tuple[ee.ImageCollection, List[Dict[str, Any]]]:
    """Fetch and filter an ``ImageCollection`` from Earth Engine.

    Parameters
    ----------
    collection_id : str
        Earth Engine collection asset id, e.g. ``"LANDSAT/LC08/C02/T1_L2"``.
    roi : ee.Geometry
        Region of interest to spatially filter.
    start_date, end_date : str
        ISO date strings (``YYYY-MM-DD``).
    band_names : list, optional
        Bands to select from the collection.
    cloud_cover_max : float
        Maximum ``CLOUD_COVER`` (Landsat-style metadata) allowed per image.
    max_images : int
        Maximum number of image properties to return in the summary list.

    Returns
    -------
    (collection, image_properties) : (ee.ImageCollection, list)
        The filtered ImageCollection and a list of dictionaries containing
        properties of the first ``max_images`` images.
    """
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(roi)
        .filter(ee.Filter.lt("CLOUD_COVER", cloud_cover_max))
    )

    if band_names:
        collection = collection.select(band_names)

    properties_list = _extract_image_properties(collection, max_images)
    return collection, properties_list


def _extract_image_properties(collection: ee.ImageCollection, limit: int) -> List[Dict[str, Any]]:
    """Return a plain-Python list of image property dicts from a collection."""
    info = collection.toList(limit).getInfo()
    results = []
    for item in info:
        props = item.get("properties", {})
        results.append({
            "id": item.get("id"),
            "properties": props,
        })
    return results


def fetch_single_image(
    collection_id: str,
    roi: ee.Geometry,
    date: str,
    band_names: Optional[List[str]] = None,
    cloud_cover_max: float = 20.0,
    quality_bands: Optional[Dict[str, float]] = None,
) -> ee.Image:
    """Fetch the best single image from a collection for a given date.

    ``quality_bands`` is an optional dict mapping band names to their quality
    thresholds (e.g. ``{"pixel_qa": 1}``); images are sorted by mean quality
    band value so the lowest (best) value is selected.
    """
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(date, date)
        .filterBounds(roi)
        .filter(ee.Filter.lt("CLOUD_COVER", cloud_cover_max))
    )

    if quality_bands:
        for band, threshold in quality_bands.items():
            collection = collection.filter(ee.Filter.lt(band, threshold))

    if band_names:
        collection = collection.select(band_names)

    image = collection.sort("CLOUD_COVER").first()
    return ee.Image(image)


def compute_median_composite(
    collection: ee.ImageCollection,
    band_names: Optional[List[str]] = None,
) -> ee.Image:
    """Create a cloud-free median composite from an ImageCollection."""
    if band_names:
        collection = collection.select(band_names)
    return collection.median()


def fetch_feature_collection(
    asset_id: str,
    roi: Optional[ee.Geometry] = None,
    filter_property: Optional[Tuple[str, Any]] = None,
) -> Tuple[ee.FeatureCollection, List[Dict[str, Any]]]:
    """Fetch a FeatureCollection (table) from Earth Engine.

    Parameters
    ----------
    asset_id : str
        Full asset id of the feature collection.
    roi : ee.Geometry, optional
        Spatial filter bounding geometry.
    filter_property : (str, value), optional
        If provided, filters the collection on ``property == value``.
    """
    fc = ee.FeatureCollection(asset_id)

    if roi is not None:
        fc = fc.filterBounds(roi)

    if filter_property is not None:
        key, value = filter_property
        fc = fc.filter(ee.Filter.eq(key, value))

    count = fc.size().getInfo()
    features = fc.toList(count).getInfo()

    result = []
    for feat in features:
        result.append({
            "id": feat.get("id"),
            "properties": feat.get("properties", {}),
            "geometry": feat.get("geometry"),
        })

    return fc, result


def export_image(
    image: ee.Image,
    roi: ee.Geometry,
    filename: str,
    scale: int = 30,
    crs: str = None,
) -> str:
    """Download an ``ee.Image`` to disk as a GeoTIFF.

    Internally geemap downloads a zipped GeoTIFF and extracts it, so the
    final file on disk is a plain ``.tif``.

    Returns the local file path of the downloaded file.
    """
    path = os.path.abspath(filename)
    if not path.endswith(".tif"):
        path += ".tif"

    geemap.ee_export_image(
        image,
        filename=path,
        scale=scale,
        region=roi,
        crs=crs,
        file_per_band=False,
        format="ZIPPED_GEO_TIFF",
        unzip=True,
    )
    return path


def export_image_collection(
    collection: ee.ImageCollection,
    roi: ee.Geometry,
    folder: str,
    scale: int = 30,
    crs: str = None,
    max_images: int = 100,
) -> List[str]:
    """Download individual images from a collection to a local folder.

    Returns a list of downloaded file paths.
    """
    os.makedirs(folder, exist_ok=True)
    image_list = collection.toList(max_images)
    n = ee.List(image_list).size().getInfo()
    downloaded = []

    for i in range(n):
        img = ee.Image(image_list.get(i))
        name = img.get("system:index").getInfo()
        filename = os.path.join(folder, f"{name}.tif")
        downloaded.append(
            export_image(img, roi, filename, scale=scale, crs=crs)
        )

    return downloaded


def get_dataset_metadata(collection_id: str) -> Dict[str, Any]:
    """Retrieve metadata for an Earth Engine collection or image."""
    return ee.data.getAsset(collection_id)


def list_asset_children(asset_id: str) -> List[Dict[str, Any]]:
    """Recursively list all images within an Earth Engine ImageCollection."""
    assets = ee.data.listAssets({"parent": asset_id})
    images = []
    for asset in assets.get("assets", []):
        if asset["type"] == "imageCollection":
            images.extend(list_asset_children(asset["id"]))
        elif asset["type"] == "image":
            images.append(asset)
    return images


def compute_time_series(
    collection: ee.ImageCollection,
    roi: ee.Geometry,
    band_name: str,
    reduce_region_kwargs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Compute a mean time series for a single band over ``roi``.

    Returns a list of ``{date, value}`` dicts sorted by date.
    """
    if reduce_region_kwargs is None:
        reduce_region_kwargs = {}

    def _reduce(img):
        stats = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=reduce_region_kwargs.get("scale", 30),
            maxPixels=reduce_region_kwargs.get("maxPixels", 1e9),
        )
        mean_val = stats.get(band_name)
        return ee.Feature(None, {
            "date": img.get("system:time_start"),
            "value": mean_val,
        })

    features = collection.map(_reduce).getInfo()
    timeseries = []
    for feat in features.get("features", []):
        props = feat.get("properties", {})
        date_ms = props.get("date")
        value = props.get("value")
        if date_ms is not None:
            d = datetime.fromtimestamp(date_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            timeseries.append({"date": d, "value": value})

    timeseries.sort(key=lambda x: x["date"])
    return timeseries


def export_image_properties_csv(
    image_properties: List[Dict[str, Any]],
    filename: str,
    extra_property_keys: Optional[List[str]] = None,
) -> str:
    """Write image-collection properties to a CSV file.

    Each row corresponds to one image.  Columns always include ``id``; any
    additional property keys found in every image are also written as
    columns.  Extra keys from ``extra_property_keys`` are added as columns
    when present.

    Returns the path to the written CSV file.
    """
    path = os.path.abspath(filename)
    if not path.endswith(".csv"):
        path += ".csv"

    key_set = {"id"}
    if extra_property_keys:
        key_set.update(extra_property_keys)

    for p in image_properties:
        key_set.update(p.get("properties", {}).keys())

    columns = ["id"] + sorted(key_set - {"id"})

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for p in image_properties:
            props = p.get("properties", {})
            row = [p.get("id")]
            for col in columns[1:]:
                val = props.get(col, "")
                row.append(val)
            writer.writerow(row)

    return path


def export_time_series_csv(
    timeseries: List[Dict[str, Any]],
    filename: str,
) -> str:
    """Write a computed time series to a CSV file.

    The list must contain dicts with ``"date"`` and ``"value"`` keys, as
    produced by :func:`compute_time_series`.

    Returns the path to the written CSV file.
    """
    path = os.path.abspath(filename)
    if not path.endswith(".csv"):
        path += ".csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "value"])
        for entry in timeseries:
            writer.writerow([entry["date"], entry["value"]])

    return path


def main():
    """Example end-to-end workflow: fetch Landsat, build a composite, export."""
    initialize_earth_engine(project="vibrant-mind-504511-t0")
    roi = create_default_roi()

    collection_id = "LANDSAT/LC08/C02/T1_L2"
    start = "2020-01-01"
    end = "2020-12-31"
    bands = ["SR_B2", "SR_B3", "SR_B4"]

    collection, props = fetch_image_collection(
        collection_id=collection_id,
        roi=roi,
        start_date=start,
        end_date=end,
        band_names=bands,
        cloud_cover_max=20.0,
        max_images=20,
    )

    print(f"Fetched {len(props)} images from {collection_id}")
    for p in props:
        print(f"  Image ID: {p['id']}")

    props_csv = export_image_properties_csv(
        image_properties=props,
        filename="landsat_image_metadata.csv",
        extra_property_keys=["CLOUD_COVER", "SYSTEM:TIME_START"],
    )
    print(f"Image metadata exported to: {props_csv}")

    composite = compute_median_composite(collection)
    composite_vis = composite.select(["SR_B2", "SR_B3", "SR_B4"])

    filepath = export_image(
        image=composite_vis,
        roi=roi,
        filename="landsat_median_composite.tif",
        scale=30,
    )
    print(f"Exported composite to: {filepath}")

    ts_collection, _ = fetch_image_collection(
        collection_id=collection_id,
        roi=roi,
        start_date=start,
        end_date=end,
        band_names=["ST_B10"],
        cloud_cover_max=20.0,
        max_images=100,
    )
    timeseries = compute_time_series(
        collection=ts_collection,
        roi=roi,
        band_name="ST_B10",
        reduce_region_kwargs={"scale": 30},
    )
    print("Time series (first 5 entries):")
    for entry in timeseries[:5]:
        print(f"  {entry}")

    ts_csv = export_time_series_csv(
        timeseries=timeseries,
        filename="landsat_temperature_timeseries.csv",
    )
    print(f"Time series exported to: {ts_csv}")


if __name__ == "__main__":
    main()
