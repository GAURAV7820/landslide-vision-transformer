"""
100% Real Indian Mountain Case-Study Multi-Temporal Ingestion
(Microsoft Planetary Computer STAC + Open-Meteo ERA5 + OpenStreetMap Overpass API)

Downloads REAL 4-window multi-temporal satellite stacks (Sentinel-1 SAR RTC + Sentinel-2 L2A + Copernicus DEM),
real 15-day cumulative ERA5 rainfall, and real OpenStreetMap roads & buildings for documented Indian
landslide corridors in Uttarakhand (Himalayas) and Kerala (Western Ghats).
"""
import datetime
import json
import math
import os
import sys
import numpy as np
import requests
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from pyproj import Transformer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.osm_exposure import fetch_real_osm_vectors

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"

INDIA_CASE_STUDIES = [
    {
        "folder": "India_Rudraprayag_NH107",
        "patch_id": "india_rudraprayag_nh107_2023",
        "description": "Rudraprayag / NH-107 Mandakini Valley (Uttarakhand, India - Monsoon 2023)",
        "bbox": [79.015, 30.445, 79.045, 30.475],  # [min_lon, min_lat, max_lon, max_lat]
        "event_date": "2023-08-14",
        "windows": [
            ("2023-01-15", "2023-03-15"),  # T1: Winter / T-6M Baseline
            ("2023-04-15", "2023-06-10"),  # T2: Pre-Monsoon / T-3M
            ("2023-06-15", "2023-08-10"),  # T3: Monsoon Build-up
            ("2023-08-20", "2023-10-30"),  # T4: Post-Trigger Assessment
        ],
    },
    {
        "folder": "India_Joshimath_Chamoli",
        "patch_id": "india_joshimath_chamoli_2023",
        "description": "Joshimath / NH-7 Alaknanda Slope (Chamoli, Uttarakhand, India)",
        "bbox": [79.545, 30.542, 79.575, 30.572],
        "event_date": "2023-08-10",
        "windows": [
            ("2023-01-15", "2023-03-15"),
            ("2023-04-15", "2023-06-10"),
            ("2023-06-15", "2023-08-05"),
            ("2023-08-20", "2023-10-30"),
        ],
    },
    {
        "folder": "India_Uttarkashi_Bhagirathi",
        "patch_id": "india_uttarkashi_bhagirathi_2023",
        "description": "Uttarkashi / NH-34 Bhagirathi Corridor (Uttarakhand, India)",
        "bbox": [78.425, 30.715, 78.455, 30.745],
        "event_date": "2023-08-15",
        "windows": [
            ("2023-01-15", "2023-03-15"),
            ("2023-04-15", "2023-06-10"),
            ("2023-06-15", "2023-08-10"),
            ("2023-08-20", "2023-10-30"),
        ],
    },
    {
        "folder": "India_Wayanad_Meppadi",
        "patch_id": "india_wayanad_meppadi_2024",
        "description": "Wayanad / Mundakkai-Chooralmala (Kerala, India - July 30, 2024 Disaster)",
        "bbox": [76.145, 11.452, 76.175, 11.482],
        "event_date": "2024-07-30",
        "windows": [
            ("2023-12-01", "2024-02-15"),  # T1: Dry Season Baseline
            ("2024-03-01", "2024-05-15"),  # T2: Pre-Monsoon
            ("2024-05-20", "2024-07-25"),  # T3: Impending Monsoon Precursor
            ("2024-08-05", "2024-11-15"),  # T4: Post-July 30 Trigger Assessment
        ],
    },
]


_TOKEN_CACHE = {}


def _get_sas_token(collection):
    if collection not in _TOKEN_CACHE:
        r = requests.get(f"{SAS_URL}/{collection}", timeout=20).json()
        _TOKEN_CACHE[collection] = r["token"]
    return _TOKEN_CACHE[collection]


def _sign_url(href, collection):
    tok = _get_sas_token(collection)
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{tok}"


def _read_cog_bbox(href, collection, bbox_wgs84, out_shape=(256, 256), band_idx=1):
    """Reads exact WGS84 [min_lon, min_lat, max_lon, max_lat] window from remote COG via HTTP range requests."""
    signed = _sign_url(href, collection)
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    with rasterio.open(signed) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xmin, ymin = tr.transform(min_lon, min_lat)
        xmax, ymax = tr.transform(max_lon, max_lat)
        # Recompute exact corners in case axis flip
        x0, x1 = min(xmin, xmax), max(xmin, xmax)
        y0, y1 = min(ymin, ymax), max(ymin, ymax)
        win = from_bounds(x0, y0, x1, y1, src.transform)
        arr = src.read(band_idx, window=win, out_shape=out_shape, boundless=True, resampling=Resampling.bilinear)
        return arr.astype(np.float32)


def _search_best_stac_item(collection, bbox_wgs84, start_date, end_date, max_cloud=40):
    body = {
        "collections": [collection],
        "bbox": bbox_wgs84,
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": 15,
    }
    if collection == "sentinel-2-l2a":
        body["query"] = {"eo:cloud_cover": {"lt": max_cloud}}
    resp = requests.post(STAC_URL, json=body, timeout=25).json()
    feats = resp.get("features", [])
    if not feats and collection == "sentinel-2-l2a":
        # Relax cloud limit if monsoon season had heavy cover
        body["query"] = {"eo:cloud_cover": {"lt": 85}}
        feats = requests.post(STAC_URL, json=body, timeout=25).json().get("features", [])
    if not feats:
        return None
    if collection == "sentinel-2-l2a":
        feats.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    return feats[0]


def _fetch_real_era5_rainfall(lat, lon, dates_str_list):
    dates_list = [datetime.datetime.strptime(d, "%Y-%m-%d").date() for d in dates_str_list]
    start_d = (min(dates_list) - datetime.timedelta(days=15)).strftime("%Y-%m-%d")
    end_d = max(dates_list).strftime("%Y-%m-%d")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_d}&end_date={end_d}&daily=precipitation_sum&timezone=UTC"
    )
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            daily = resp.json().get("daily", {})
            rmap = {d: (float(v) if v is not None else 0.0) for d, v in zip(daily.get("time", []), daily.get("precipitation_sum", []))}
            out = []
            for td in dates_list:
                s = sum(rmap.get((td - datetime.timedelta(days=k)).strftime("%Y-%m-%d"), 0.0) for k in range(15))
                out.append(round(s, 2))
            return out, "Open-Meteo ERA5 Historical Reanalysis"
    except Exception:
        pass
    return [0.0, 0.0, 0.0, 0.0], "Open-Meteo ERA5 Unavailable"


def ingest_india_case_studies(processed_dir="./data/processed"):
    print("=" * 75)
    print(" 100% REAL INDIAN HIMALAYAN & WESTERN GHATS VALIDATION INGESTION")
    print("=" * 75)

    out_base = os.path.join(processed_dir, "test_india")
    os.makedirs(out_base, exist_ok=True)
    saved = 0

    for cfg in INDIA_CASE_STUDIES:
        folder = cfg["folder"]
        bbox = cfg["bbox"]  # [min_lon, min_lat, max_lon, max_lat]
        min_lon, min_lat, max_lon, max_lat = bbox
        c_lat = 0.5 * (min_lat + max_lat)
        c_lon = 0.5 * (min_lon + max_lon)

        out_dir = os.path.join(out_base, folder)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[*] Fetching real Indian multi-temporal stack: {cfg['description']}...")

        # 1. Copernicus 30m DEM
        dem_feats = requests.post(STAC_URL, json={"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 1}, timeout=20).json().get("features", [])
        if not dem_feats:
            print(f"    Skipping {folder}: DEM not found.")
            continue
        dem_256 = _read_cog_bbox(dem_feats[0]["assets"]["data"]["href"], "cop-dem-glo-30", bbox, (256, 256))
        dem_256 = np.clip(np.where(np.isfinite(dem_256), dem_256, np.nanmedian(dem_256)), 0.0, 8800.0)
        # Pixel size ~ (lat span * 111km) / 256
        px_m = max(5.0, ((max_lat - min_lat) * 111320.0) / 256.0)
        dz_dy, dz_dx = np.gradient(dem_256, px_m)
        slope_256 = np.degrees(np.arctan(np.hypot(dz_dy, dz_dx))).astype(np.float32)

        tensor = np.zeros((11, 4, 256, 256), dtype=np.float32)
        s2_dates = []
        s1_dates = []

        valid_windows = True
        for t, (w_start, w_end) in enumerate(cfg["windows"]):
            s2_item = _search_best_stac_item("sentinel-2-l2a", bbox, w_start, w_end)
            s1_item = _search_best_stac_item("sentinel-1-rtc", bbox, w_start, w_end)
            if s2_item is None or s1_item is None:
                print(f"    Missing STAC item in window {w_start}..{w_end} for {folder}")
                valid_windows = False
                break

            s2_dt = s2_item["properties"]["datetime"][:10]
            s1_dt = s1_item["properties"]["datetime"][:10]
            s2_dates.append(s2_dt)
            s1_dates.append(s1_dt)

            # Read Sentinel-1 RTC linear power -> convert to dB
            vv_lin = _read_cog_bbox(s1_item["assets"]["vv"]["href"], "sentinel-1-rtc", bbox, (256, 256))
            vh_lin = _read_cog_bbox(s1_item["assets"]["vh"]["href"], "sentinel-1-rtc", bbox, (256, 256))
            vv_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(vv_lin), vv_lin, 0.05), 1e-4, 10.0))
            vh_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(vh_lin), vh_lin, 0.015), 1e-4, 10.0))
            tensor[0, t] = np.clip(vv_db, -35.0, 5.0)
            tensor[1, t] = np.clip(vh_db, -40.0, 2.0)

            # Sentinel-2 Baseline 04.00+ offset (-1000 DN) harmonized with Sen12Landslides
            for ch_idx, band_name in [(2, "B02"), (3, "B03"), (4, "B04"), (5, "B08"), (6, "B11"), (7, "B12")]:
                raw_b = _read_cog_bbox(s2_item["assets"][band_name]["href"], "sentinel-2-l2a", bbox, (256, 256))
                # Post-Jan 2022 ESA Baseline 04.00 offset correction
                refl = np.maximum(raw_b - 1000.0, 0.0) / 10000.0
                tensor[ch_idx, t] = np.clip(refl, 0.0, 1.0)

            tensor[8, t] = slope_256
            tensor[10, t] = dem_256 / 1000.0
            print(f"    Window {t+1}: S2={s2_dt}, S1={s1_dt} OK")

        if not valid_windows:
            continue

        # Real ERA5 rainfall & Real OSM Overpass vectors
        rain_15d, rain_source = _fetch_real_era5_rainfall(c_lat, c_lon, s2_dates)
        for t in range(4):
            tensor[9, t] = rain_15d[t]

        osm_data = fetch_real_osm_vectors(min_lat, min_lon, max_lat, max_lon, h=256, w=256, timeout=20)
        print(f"    Real Rainfall (15d mm): {rain_15d} | Real OSM: {len(osm_data['highways'])} roads, {len(osm_data['buildings'])} buildings")

        meta = {
            "catchment": folder,
            "s2_dates": s2_dates,
            "s1_dates": s1_dates,
            "event_date": cfg["event_date"],
            "center_lat": float(c_lat),
            "center_lon": float(c_lon),
            "bbox": [float(min_lat), float(min_lon), float(max_lat), float(max_lon)],
            "rain_15d_mm": rain_15d,
            "rain_source": rain_source,
            "has_gt_mask": False,
            "osm": osm_data,
        }

        save_path = os.path.join(out_dir, f"{cfg['patch_id']}.npz")
        np.savez_compressed(
            save_path,
            tensor=tensor,
            mask=np.zeros((256, 256), dtype=np.float32),
            label=np.float32(-1.0),  # Unlabeled live Indian validation target
            has_gt_mask=np.bool_(False),
            metadata_json=json.dumps(meta),
            data_source="Microsoft Planetary Computer (Real Indian Sentinel-1 RTC + Sentinel-2 L2A + Copernicus DEM) + ERA5 + Real OSM",
        )
        saved += 1
        print(f"    Saved real Indian validation tensor: {save_path}")

    print(f"\nCompleted Real Indian Case Study Ingestion! Total saved: {saved}")
    return saved


if __name__ == "__main__":
    base_processed = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed"))
    ingest_india_case_studies(processed_dir=base_processed)
