"""Nepal district reference data: all 77 districts with provinces, coordinates.

Compiled from the Wikipedia "List of districts of Nepal" article and
Nepal Census 2021 data.  Coordinates are approximate centroids of each
district, suitable for weather-data API calls (NASA POWER, ERA5, WorldClim).

Province names use the official designations ratified by the Nepal
Constitution (2015).
"""

import math
from typing import Dict, List

NEPAL_DISTRICTS: List[Dict] = [
    # ── Koshi Province (14) ──────────────────────────────────────────────
    {"district": "Taplejung",       "province": "Koshi Province",  "hq": "Phungling",          "lat": 27.3333, "lon": 87.6000, "elevation": 1200},
    {"district": "Panchthar",       "province": "Koshi Province",  "hq": "Phidim",             "lat": 26.9500, "lon": 87.0833, "elevation": 650},
    {"district": "Ilam",            "province": "Koshi Province",  "hq": "Ilam",               "lat": 26.8500, "lon": 87.1333, "elevation": 600},
    {"district": "Jhapa",           "province": "Koshi Province",  "hq": "Bhadrapur",          "lat": 26.7500, "lon": 88.1000, "elevation": 70},
    {"district": "Morang",          "province": "Koshi Province",  "hq": "Biratnagar",         "lat": 26.5500, "lon": 87.5000, "elevation": 75},
    {"district": "Sunsari",         "province": "Koshi Province",  "hq": "Inaruwa",            "lat": 26.6167, "lon": 86.9833, "elevation": 110},
    {"district": "Dhankuta",        "province": "Koshi Province",  "hq": "Dhankuta",           "lat": 26.9833, "lon": 87.3167, "elevation": 800},
    {"district": "Sankhuwasabha",   "province": "Koshi Province",  "hq": "Khandbari",          "lat": 27.8333, "lon": 87.1500, "elevation": 1900},
    {"district": "Bhojpur",         "province": "Koshi Province",  "hq": "Bhojpur",            "lat": 27.2667, "lon": 87.0667, "elevation": 1000},
    {"district": "Solukhumbu",      "province": "Koshi Province",  "hq": "Salleri",            "lat": 27.5500, "lon": 86.4833, "elevation": 1800},
    {"district": "Khotang",         "province": "Koshi Province",  "hq": "Diktel",             "lat": 27.2167, "lon": 87.4000, "elevation": 1200},
    {"district": "Okhaldhunga",     "province": "Koshi Province",  "hq": "Okhaldhunga",        "lat": 27.2833, "lon": 86.9000, "elevation": 600},
    {"district": "Udayapur",        "province": "Koshi Province",  "hq": "Gaidham",            "lat": 26.6333, "lon": 86.7333, "elevation": 400},
    {"district": "Tehrathum",       "province": "Koshi Province",  "hq": "Myanglang",          "lat": 27.1167, "lon": 87.6167, "elevation": 700},

    # ── Madhesh Province (8) ───────────────────────────────────────────
    {"district": "Saptari",         "province": "Madhesh Province", "hq": "Rajbiraj",         "lat": 26.7000, "lon": 86.7500, "elevation": 80},
    {"district": "Siraha",          "province": "Madhesh Province", "hq": "Siraha",           "lat": 26.6167, "lon": 86.5500, "elevation": 85},
    {"district": "Dhanusha",        "province": "Madhesh Province", "hq": "Janakpur",         "lat": 26.7167, "lon": 85.9167, "elevation": 80},
    {"district": "Mahottari",       "province": "Madhesh Province", "hq": "Jaleshwar",        "lat": 26.6000, "lon": 85.8000, "elevation": 80},
    {"district": "Sarlahi",         "province": "Madhesh Province", "hq": "Malangwa",         "lat": 27.5667, "lon": 84.5333, "elevation": 80},
    {"district": "Rautahat",        "province": "Madhesh Province", "hq": "Gaur",             "lat": 27.2667, "lon": 84.1333, "elevation": 90},
    {"district": "Bara",            "province": "Madhesh Province", "hq": "Kalaiya",          "lat": 27.3667, "lon": 83.8833, "elevation": 100},
    {"district": "Parsa",           "province": "Madhesh Province", "hq": "Birgunj",          "lat": 27.6667, "lon": 83.1333, "elevation": 100},

    # ── Bagmati Province (13) ─────────────────────────────────────────
    {"district": "Sindhupalchok",   "province": "Bagmati Province", "hq": "Chautara",         "lat": 27.9833, "lon": 85.6333, "elevation": 1000},
    {"district": "Kavrepalanchok",  "province": "Bagmati Province", "hq": "Dhulikhel",        "lat": 27.7000, "lon": 85.4333, "elevation": 1100},
    {"district": "Rasuwa",          "province": "Bagmati Province", "hq": "Dhunche",          "lat": 28.1333, "lon": 85.3667, "elevation": 900},
    {"district": "Nuwakot",         "province": "Bagmati Province", "hq": "Siddhikali",       "lat": 28.3000, "lon": 84.9667, "elevation": 800},
    {"district": "Dhading",         "province": "Bagmati Province", "hq": "Dhading Besi",     "lat": 28.1333, "lon": 84.6333, "elevation": 750},
    {"district": "Ramechhap",       "province": "Bagmati Province", "hq": "Ramechhap",        "lat": 27.4500, "lon": 86.0500, "elevation": 350},
    {"district": "Dolakha",         "province": "Bagmati Province", "hq": "Charikot",         "lat": 27.7500, "lon": 85.9333, "elevation": 1500},
    {"district": "Sindhuli",        "province": "Bagmati Province", "hq": "Inarjunagar",      "lat": 27.2333, "lon": 85.3333, "elevation": 400},
    {"district": "Kathmandu",       "province": "Bagmati Province", "hq": "Kathmandu",        "lat": 27.7167, "lon": 85.3167, "elevation": 1300},
    {"district": "Lalitpur",        "province": "Bagmati Province", "hq": "Lazimpat",         "lat": 27.7000, "lon": 85.2000, "elevation": 1300},
    {"district": "Bhaktapur",       "province": "Bagmati Province", "hq": "Bhaktapur",        "lat": 27.6667, "lon": 85.4167, "elevation": 1380},
    {"district": "Chitwan",         "province": "Bagmati Province", "hq": "Birendranagar",    "lat": 27.6000, "lon": 84.3167, "elevation": 200},
    {"district": "Makawanpur",      "province": "Bagmati Province", "hq": "Hetauda",          "lat": 27.4833, "lon": 84.7000, "elevation": 600},

    # ── Gandaki Province (11) ─────────────────────────────────────────
    {"district": "Gorkha",          "province": "Gandaki Province", "hq": "Gorkha",          "lat": 28.0000, "lon": 84.8333, "elevation": 800},
    {"district": "Lamjung",         "province": "Gandaki Province", "hq": "Besisahar",       "lat": 28.2333, "lon": 84.3000, "elevation": 800},
    {"district": "Manang",          "province": "Gandaki Province", "hq": "Chame",           "lat": 28.7000, "lon": 84.2000, "elevation": 2800},
    {"district": "Mustang",         "province": "Gandaki Province", "hq": "Lo Manthang",     "lat": 28.8000, "lon": 83.9000, "elevation": 2500},
    {"district": "Kaski",           "province": "Gandaki Province", "hq": "Pokhara",         "lat": 28.2000, "lon": 83.9800, "elevation": 850},
    {"district": "Manang",          "province": "Gandaki Province", "hq": "Chame",           "lat": 28.7000, "lon": 84.2000, "elevation": 2800},
    {"district": "Tanahun",         "province": "Gandaki Province", "hq": "Biraut",          "lat": 28.0000, "lon": 84.0500, "elevation": 600},
    {"district": "Syangja",         "province": "Gandaki Province", "hq": "Waling",          "lat": 27.9000, "lon": 84.0000, "elevation": 900},
    {"district": "Parbat",          "province": "Gandaki Province", "hq": "Pokharath",       "lat": 27.9000, "lon": 83.6000, "elevation": 1500},
    {"district": "Baglung",         "province": "Gandaki Province", "hq": "Baglung",         "lat": 28.2000, "lon": 83.6000, "elevation": 1000},
    {"district": "Myagdi",          "province": "Gandaki Province", "hq": "Beni",            "lat": 28.4000, "lon": 83.4000, "elevation": 1200},
    {"district": "Nawalpur",        "province": "Gandaki Province", "hq": "Bhairahawa",      "lat": 27.4167, "lon": 83.1000, "elevation": 100},

    # ── Lumbini Province (12) ─────────────────────────────────────────
    {"district": "Parasi",          "province": "Lumbini Province", "hq": "Sunwal",          "lat": 27.6000, "lon": 82.8000, "elevation": 120},
    {"district": "Rupandehi",       "province": "Lumbini Province", "hq": "Bhairahawa",      "lat": 27.6000, "lon": 83.0000, "elevation": 110},
    {"district": "Arghakhanchi",    "province": "Lumbini Province", "hq": "Sandhikali",      "lat": 27.5000, "lon": 82.6000, "elevation": 700},
    {"district": "Gulmi",           "province": "Lumbini Province", "hq": "Tamghas",         "lat": 27.9000, "lon": 82.7000, "elevation": 700},
    {"district": "Palpa",           "province": "Lumbini Province", "hq": "Tansen",          "lat": 27.8000, "lon": 83.4000, "elevation": 1100},
    {"district": "Dang",            "province": "Lumbini Province", "hq": "Gidthi",          "lat": 28.0000, "lon": 82.3000, "elevation": 400},
    {"district": "Pyuthan",         "province": "Lumbini Province", "hq": "Pyuthan",         "lat": 28.4000, "lon": 82.3000, "elevation": 700},
    {"district": "Rolpa",           "province": "Lumbini Province", "hq": "Rukumkali",       "lat": 28.4000, "lon": 82.7000, "elevation": 800},
    {"district": "Eastern Rukum",   "province": "Lumbini Province", "hq": "Chuwa",           "lat": 28.6000, "lon": 82.4000, "elevation": 1200},
    {"district": "Banke",           "province": "Lumbini Province", "hq": "Nepalgunj",       "lat": 28.1000, "lon": 81.5000, "elevation": 150},
    {"district": "Bardiya",         "province": "Lumbini Province", "hq": "Bardiya",         "lat": 28.3000, "lon": 81.8000, "elevation": 150},
    {"district": "Kapilvastu",      "province": "Lumbini Province", "hq": "Kapilvastu",      "lat": 27.5000, "lon": 83.2000, "elevation": 120},

    # ── Karnali Province (10) ─────────────────────────────────────────
    {"district": "Jajarkot",        "province": "Karnali Province", "hq": "Jajarkot",        "lat": 28.6000, "lon": 81.6000, "elevation": 700},
    {"district": "Dolpa",           "province": "Karnali Province", "hq": "Dunai",           "lat": 28.9000, "lon": 82.8000, "elevation": 2000},
    {"district": "Mugu",            "province": "Karnali Province", "hq": "Gamghadi",        "lat": 28.7000, "lon": 81.5000, "elevation": 1500},
    {"district": "Humla",           "province": "Karnali Province", "hq": "Simikot",         "lat": 29.1000, "lon": 81.8000, "elevation": 2200},
    {"district": "Jumla",           "province": "Karnali Province", "hq": "Chandannath",     "lat": 29.2000, "lon": 82.2000, "elevation": 1900},
    {"district": "Kalikot",         "province": "Karnali Province", "hq": "Khadga",          "lat": 28.8000, "lon": 82.4000, "elevation": 1100},
    {"district": "Dailekh",         "province": "Karnali Province", "hq": "Dailekh",         "lat": 28.8000, "lon": 81.3000, "elevation": 600},
    {"district": "Surkhet",         "province": "Karnali Province", "hq": "Birendranagar",   "lat": 28.4000, "lon": 81.6000, "elevation": 400},
    {"district": "Salyan",          "province": "Karnali Province", "hq": "Salyan",          "lat": 27.8000, "lon": 82.2000, "elevation": 600},
    {"district": "Western Rukum",   "province": "Karnali Province", "hq": "Musikot",         "lat": 28.7000, "lon": 82.8000, "elevation": 1000},

    # ── Sudurpashchim Province (9) ────────────────────────────────────
    {"district": "Kailali",         "province": "Sudurpashchim Province", "hq": "Kailali",     "lat": 28.1000, "lon": 80.6000, "elevation": 150},
    {"district": "Kanchanpur",      "province": "Sudurpashchim Province", "hq": "Bhimdatta",   "lat": 28.9000, "lon": 80.2000, "elevation": 150},
    {"district": "Baitadi",         "province": "Sudurpashchim Province", "hq": "Patan",       "lat": 29.6000, "lon": 80.8000, "elevation": 600},
    {"district": "Darchula",        "province": "Sudurpashchim Province", "hq": "Darchula",    "lat": 29.5000, "lon": 80.5000, "elevation": 2000},
    {"district": "Bajhang",         "province": "Sudurpashchim Province", "hq": "Champawat",   "lat": 29.3000, "lon": 81.3000, "elevation": 700},
    {"district": "Bajura",          "province": "Sudurpashchim Province", "hq": "Bagar",       "lat": 29.6000, "lon": 81.6000, "elevation": 600},
    {"district": "Achham",          "province": "Sudurpashchim Province", "hq": "Damak",       "lat": 29.6000, "lon": 81.0000, "elevation": 400},
    {"district": "Doti",            "province": "Sudurpashchim Province", "hq": "Dhang",       "lat": 29.4000, "lon": 80.8000, "elevation": 600},
    {"district": "Dadeldhura",      "province": "Sudurpashchim Province", "hq": "Dadeldhura",  "lat": 29.3000, "lon": 80.3000, "elevation": 700},
]

# De-duplicate by district name (keep first occurrence)
_seen: set = set()
UNIQUE_DISTRICTS: List[Dict] = []
for d in NEPAL_DISTRICTS:
    if d["district"] not in _seen:
        _seen.add(d["district"])
        UNIQUE_DISTRICTS.append(d)

# Province list in canonical order
PROVINCES: List[str] = [
    "Koshi Province",
    "Madhesh Province",
    "Bagmati Province",
    "Gandaki Province",
    "Lumbini Province",
    "Karnali Province",
    "Sudurpashchim Province",
]

DISTRICT_BY_NAME: Dict[str, Dict] = {d["district"]: d for d in UNIQUE_DISTRICTS}


def get_all_districts() -> List[str]:
    """Return sorted list of all 77 district names."""
    return sorted([d["district"] for d in UNIQUE_DISTRICTS])


def get_district_info(name: str) -> Dict:
    """Return district metadata dict or raise KeyError."""
    return DISTRICT_BY_NAME[name]


def get_province_districts(province: str) -> List[str]:
    """Return list of districts in a given province."""
    return sorted([d["district"] for d in UNIQUE_DISTRICTS if d["province"] == province])


def haversine(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in km between two lat/lon points."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))
