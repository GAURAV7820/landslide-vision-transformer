"""
100% Real Indian Mountain Multi-Temporal Ingestion
(Microsoft Planetary Computer STAC + Open-Meteo ERA5 + OpenStreetMap API)

Downloads REAL 5-window multi-temporal satellite stacks (Sentinel-1 SAR RTC + Sentinel-2 L2A + Copernicus DEM),
real 15-day cumulative ERA5 rainfall, and real OpenStreetMap roads & buildings for Indian mountain regions:
1. Kodagu District, Western Ghats (Karnataka - August 2018 Monsoon Storm, 217 verified polygons):
   - West Kodagu (lon <= 75.705): train/Catchment_D_India_Kodagu_West (40 patches: 22 pos + 18 neg)
   - East Kodagu (lon >= 75.720): test_holdout/India_Kodagu_East_Holdout (28 unseen patches: 18 pos + 10 neg)
   - Classic 6 benchmark sites: test_india/India_Kodagu_WesternGhats
2. Southern Sikkim, Eastern Himalayas (Zenodo 8169506, 2017-2018 verified landslide polygons):
   - test_holdout/India_Sikkim_Himalayas (unseen Himalayan landslide + stable mountain control patches)
"""
import csv
import io
import json
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds as tf_from_bounds
from rasterio.warp import reproject
from pyproj import Transformer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data_pipeline.preprocessing import fetch_era5_rainfall_15d
from src.utils.osm_exposure import fetch_real_osm_vectors

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"

KODAGU_SHP_URL = (
    "https://raw.githubusercontent.com/Arpithaachaiah6/"
    "Landslide-inventory-for-the-2018-storm-event-of-Kodagu-in-the-Western-Ghats/"
    "main/Landslide_polygons.shp"
)
SIKKIM_SHP_URL = "https://zenodo.org/api/records/8169506/files/Google_Earth_landslides_polygon_21Dec2021.shp/content"
SIKKIM_CSV_URL = "https://zenodo.org/api/records/8169506/files/Google_Earth_landslides_polygon_21Dec2021.csv/content"
GSI_UK_ZIP_URL = "https://data.bharatlas.com/environment/gsi-landslide-inventory/GSI_Landslide_Inventory.shp.zip"

GSI_UK_2018_WINDOWS = [
    ("2018-01-15", "2018-03-20"),
    ("2018-03-25", "2018-05-25"),
    ("2018-06-01", "2018-07-15"),
    ("2018-07-16", "2018-08-20"),
    ("2018-09-25", "2018-11-30"),
]

KODAGU_WINDOWS = [
    ("2018-01-01", "2018-03-15"),  # T-6M: Winter dry baseline
    ("2018-03-20", "2018-05-25"),  # T-3M: Pre-Monsoon baseline
    ("2018-06-01", "2018-07-20"),  # T-1M: Early Monsoon build-up (~1M pre)
    ("2018-07-21", "2018-08-15"),  # T-1W: Peak Pre-Event Monsoon (< 2018-08-16)
    ("2018-09-10", "2018-12-30"),  # T5: Post-August 2018 scar verification
]

SIKKIM_2017_WINDOWS = [
    ("2017-01-01", "2017-03-15"),
    ("2017-03-20", "2017-05-25"),
    ("2017-06-01", "2017-07-20"),
    ("2017-07-21", "2017-09-15"),
    ("2017-10-15", "2018-01-15"),
]

INDIA_CASE_STUDIES = [
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_makkanduru_2018",
        "description": "Kodagu / Makkanduru 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.746, 12.4535, 75.762, 12.4695],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_madikeri_2018",
        "description": "Kodagu / Madikeri West 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.724, 12.460, 75.740, 12.476],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_hattihole_2018",
        "description": "Kodagu / Hattihole North 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.748, 12.484, 75.764, 12.500],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_west_ridge_2018",
        "description": "Kodagu / Western Slope Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.4987, 12.4229, 75.5147, 12.4389],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_south_forest_2018",
        "description": "Kodagu / Southern Forest Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.5487, 12.3979, 75.5647, 12.4139],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_southeast_hills_2018",
        "description": "Kodagu / Southeast Slope Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.7737, 12.3979, 75.7897, 12.4139],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": KODAGU_WINDOWS,
    },
]


_TOKEN_CACHE = {}
_STAC_CACHE = {}
_ERA5_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _get_sas_token(collection, force_refresh=False):
    with _CACHE_LOCK:
        entry = _TOKEN_CACHE.get(collection)
        now = time.time()
        if force_refresh or not entry or (now - entry[1]) > 300:
            r = requests.get(f"{SAS_URL}/{collection}", timeout=20).json()
            _TOKEN_CACHE[collection] = (r["token"], now)
        return _TOKEN_CACHE[collection][0]


def _sign_url(href, collection, force_refresh=False):
    tok = _get_sas_token(collection, force_refresh=force_refresh)
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{tok}"


def _read_cog_bbox(href, collection, bbox_wgs84, out_shape=(256, 256), band_idx=1, resampling=Resampling.bilinear, region_bbox=None):
    """Reads exact WGS84 [min_lon, min_lat, max_lon, max_lat] window from remote COG via HTTP range requests."""
    _ = region_bbox
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    for attempt in range(2):
        signed = _sign_url(href, collection, force_refresh=(attempt > 0))
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                with rasterio.open(signed) as src:
                    tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    xmin, ymin = tr.transform(min_lon, min_lat)
                    xmax, ymax = tr.transform(max_lon, max_lat)
                    x0, x1 = min(xmin, xmax), max(xmin, xmax)
                    y0, y1 = min(ymin, ymax), max(ymin, ymax)
                    win = from_bounds(x0, y0, x1, y1, src.transform)
                    arr = src.read(band_idx, window=win, out_shape=out_shape, boundless=True, resampling=resampling)
                    return arr.astype(np.float32)
        except Exception:
            with _CACHE_LOCK:
                _TOKEN_CACHE.pop(collection, None)
            if attempt == 1:
                raise


def _read_shp_polygons(shp_url):
    """Parses genuine ESRI Shapefile Polygon/PolygonZ/PolygonM rings into GeoJSON Polygon dicts."""
    shp_bytes = requests.get(shp_url, timeout=60).content
    pos = 100
    polys = []
    while pos + 8 <= len(shp_bytes):
        _, clen = struct.unpack(">ii", shp_bytes[pos : pos + 8])
        pos += 8
        rec = shp_bytes[pos : pos + clen * 2]
        pos += clen * 2
        if len(rec) < 4:
            continue
        if struct.unpack("<i", rec[:4])[0] not in (5, 15, 25):
            continue
        _, _, _, _, npa, npt = struct.unpack("<4d2i", rec[4:44])
        parts = list(struct.unpack(f"<{npa}i", rec[44 : 44 + 4 * npa]))
        off = 44 + 4 * npa
        pts = struct.unpack(f"<{npt * 2}d", rec[off : off + 16 * npt])
        rings = []
        for idx, s in enumerate(parts):
            e = parts[idx + 1] if idx + 1 < npa else npt
            ring = [[pts[2 * k], pts[2 * k + 1]] for k in range(s, e)]
            if len(ring) >= 3:
                if ring[0] != ring[-1]:
                    ring.append(ring[0])
                rings.append(ring)
        if rings:
            polys.append({"type": "Polygon", "coordinates": rings})
    return polys


def _search_stac_candidates(collection, region_key, search_bbox, start_date, end_date):
    key = (region_key, collection, start_date, end_date)
    with _CACHE_LOCK:
        if key in _STAC_CACHE:
            return _STAC_CACHE[key]
    body = {
        "collections": [collection],
        "bbox": search_bbox,
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": 100,
    }
    feats = requests.post(STAC_URL, json=body, timeout=25).json().get("features", [])
    if collection == "sentinel-2-l2a":
        feats.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    with _CACHE_LOCK:
        _STAC_CACHE[key] = feats
    return feats


def _bbox_overlaps_item(item, bbox):
    ib = item.get("bbox")
    if not ib or len(ib) < 4:
        return True
    return not (bbox[2] <= ib[0] or bbox[0] >= ib[2] or bbox[3] <= ib[1] or bbox[1] >= ib[3])


def _search_best_stac_item(collection, bbox_wgs84, start_date, end_date, region_key=None, region_bbox=None):
    """Finds STAC scene with >=95% non-zero bbox coverage and lowest local cloud fraction."""
    if region_key and region_bbox:
        feats = [f for f in _search_stac_candidates(collection, region_key, region_bbox, start_date, end_date) if _bbox_overlaps_item(f, bbox_wgs84)]
    else:
        feats = _search_stac_candidates(collection, f"pt_{bbox_wgs84[0]:.3f}_{bbox_wgs84[1]:.3f}", bbox_wgs84, start_date, end_date)
    if not feats:
        return None

    if collection == "sentinel-1-rtc":
        for feat in feats[:4]:
            try:
                vv = _read_cog_bbox(feat["assets"]["vv"]["href"], collection, bbox_wgs84, (32, 32), region_bbox=region_bbox)
                if float((np.isfinite(vv) & (vv > 0)).mean()) >= 0.90:
                    return feat
            except Exception:
                continue
        return feats[0]

    best_feat = None
    best_score = (999.0, 999.0)
    for feat in feats[:4]:
        try:
            b04 = _read_cog_bbox(feat["assets"]["B04"]["href"], collection, bbox_wgs84, (32, 32), region_bbox=region_bbox)
            valid_frac = float((b04 > 0).mean())
            if valid_frac < 0.95:
                continue
            scl = _read_cog_bbox(feat["assets"]["SCL"]["href"], collection, bbox_wgs84, (32, 32), resampling=Resampling.nearest, region_bbox=region_bbox)
            local_cloud = float(np.isin(scl.astype(np.int32), [0, 3, 8, 9, 10]).mean())
            if local_cloud < 0.08:
                return feat
            score = (local_cloud, feat["properties"].get("eo:cloud_cover", 100.0))
            if score < best_score:
                best_score = score
                best_feat = feat
        except Exception:
            continue
    return best_feat if best_feat is not None else feats[0]


def _fetch_era5_cached(lat, lon, s2_dates):
    key = (round(lat, 2), round(lon, 2), tuple(s2_dates))
    with _CACHE_LOCK:
        if key in _ERA5_CACHE:
            return _ERA5_CACHE[key]
    res = fetch_era5_rainfall_15d(lat, lon, s2_dates)
    with _CACHE_LOCK:
        _ERA5_CACHE[key] = res
    return res


def _bboxes_overlap(b1, b2, pad=0.002):
    return not (b1[2] + pad <= b2[0] or b1[0] - pad >= b2[2] or b1[3] + pad <= b2[1] or b1[1] - pad >= b2[3])


def _build_and_save_patch(
    out_dir,
    patch_id,
    folder_name,
    bbox,
    windows,
    event_date,
    polys,
    gt_reference,
    region_key,
    region_bbox,
    cached_osm=None,
    min_pos_px=20,
    has_gt=True,
    fixed_label=None,
):
    save_path = os.path.join(out_dir, f"{patch_id}.npz")
    if os.path.exists(save_path):
        return True

    min_lon, min_lat, max_lon, max_lat = bbox
    c_lat = 0.5 * (min_lat + max_lat)
    c_lon = 0.5 * (min_lon + max_lon)

    dem_feats = _search_stac_candidates("cop-dem-glo-30", region_key, region_bbox, "2021-01-01", "2022-01-01")
    if not dem_feats:
        dem_feats = requests.post(STAC_URL, json={"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 2}, timeout=20).json().get("features", [])
    dem_cand = [f for f in dem_feats if _bbox_overlaps_item(f, bbox)]
    if not dem_cand:
        print(f"    Skipping {patch_id}: DEM not found.")
        return False

    dem_256 = None
    for df in dem_cand:
        try:
            arr_d = _read_cog_bbox(df["assets"]["data"]["href"], "cop-dem-glo-30", bbox, (256, 256), region_bbox=region_bbox)
            if np.isfinite(arr_d).mean() >= 0.8:
                dem_256 = arr_d
                break
        except Exception:
            continue
    if dem_256 is None:
        print(f"    Skipping {patch_id}: DEM read failed.")
        return False
    dem_256 = np.clip(np.where(np.isfinite(dem_256), dem_256, np.nanmedian(dem_256)), 0.0, 8800.0)
    px_m = max(5.0, ((max_lat - min_lat) * 111320.0) / 256.0)
    dz_dy, dz_dx = np.gradient(dem_256, px_m)
    slope_256 = np.degrees(np.arctan(np.hypot(dz_dy, dz_dx))).astype(np.float32)

    tensor = np.zeros((11, len(windows), 256, 256), dtype=np.float32)
    def _fetch_window(t_idx, w_start, w_end):
        s2_item = _search_best_stac_item("sentinel-2-l2a", bbox, w_start, w_end, region_key=region_key, region_bbox=region_bbox)
        s1_item = _search_best_stac_item("sentinel-1-rtc", bbox, w_start, w_end, region_key=region_key, region_bbox=region_bbox)
        if s2_item is None or s1_item is None:
            raise RuntimeError(f"missing STAC item in window {w_start}..{w_end}")

        baseline_str = str(s2_item["properties"].get("s2:processing_baseline", "04.00"))
        try:
            dn_offset = 1000.0 if float(baseline_str) >= 4.0 else 0.0
        except ValueError:
            dn_offset = 0.0

        band_jobs = {
            "vv": (s1_item["assets"]["vv"]["href"], "sentinel-1-rtc"),
            "vh": (s1_item["assets"]["vh"]["href"], "sentinel-1-rtc"),
        }
        for _, bname in [(2, "B02"), (3, "B03"), (4, "B04"), (5, "B08"), (6, "B11"), (7, "B12")]:
            band_jobs[bname] = (s2_item["assets"][bname]["href"], "sentinel-2-l2a")

        band_res = {}
        with ThreadPoolExecutor(max_workers=4) as bex:
            fmap = {bex.submit(_read_cog_bbox, href, coll, bbox, (256, 256)): k for k, (href, coll) in band_jobs.items()}
            for fut in as_completed(fmap):
                band_res[fmap[fut]] = fut.result()

        vv_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(band_res["vv"]), band_res["vv"], 0.05), 1e-4, 10.0))
        vh_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(band_res["vh"]), band_res["vh"], 0.015), 1e-4, 10.0))
        w_slice = np.zeros((11, 256, 256), dtype=np.float32)
        w_slice[0] = np.clip(vv_db, -35.0, 5.0)
        w_slice[1] = np.clip(vh_db, -40.0, 2.0)
        for ch_idx, bname in [(2, "B02"), (3, "B03"), (4, "B04"), (5, "B08"), (6, "B11"), (7, "B12")]:
            w_slice[ch_idx] = np.clip(np.maximum(band_res[bname] - dn_offset, 0.0) / 10000.0, 0.0, 1.0)
        w_slice[8] = slope_256
        w_slice[10] = dem_256 / 1000.0
        return t_idx, s2_item["properties"]["datetime"][:10], s1_item["properties"]["datetime"][:10], w_slice

    s2_dates = [None] * len(windows)
    s1_dates = [None] * len(windows)
    try:
        with ThreadPoolExecutor(max_workers=len(windows)) as wex:
            futs = [wex.submit(_fetch_window, t, ws, we) for t, (ws, we) in enumerate(windows)]
            for fut in as_completed(futs):
                t_idx, d2, d1, w_slice = fut.result()
                s2_dates[t_idx] = d2
                s1_dates[t_idx] = d1
                tensor[:, t_idx] = w_slice
    except Exception as exc:
        print(f"    Skipping {patch_id} (window COG read failed: {exc})")
        return False

    rain_15d, rain_source = _fetch_era5_cached(c_lat, c_lon, s2_dates)
    for t in range(len(windows)):
        tensor[9, t] = rain_15d[t]

    if cached_osm is not None:
        osm_data = cached_osm
    else:
        time.sleep(0.25)
        osm_data = fetch_real_osm_vectors(min_lat, min_lon, max_lat, max_lon, h=256, w=256, timeout=20)

    if has_gt and polys:
        tf = tf_from_bounds(min_lon, min_lat, max_lon, max_lat, 256, 256)
        mask_256 = rasterize([(g, 1) for g in polys], out_shape=(256, 256), transform=tf, fill=0, dtype=np.uint8).astype(np.float32)
        scar_px = int(mask_256.sum())
        label_val = 1.0 if scar_px >= min_pos_px else 0.0
    else:
        mask_256 = np.zeros((256, 256), dtype=np.float32)
        scar_px = 0
        label_val = float(fixed_label if fixed_label is not None else 0.0)
    if label_val < 0.5:
        event_date = ""

    meta = {
        "catchment": folder_name,
        "s2_dates": s2_dates,
        "s1_dates": s1_dates,
        "event_date": event_date,
        "center_lat": float(c_lat),
        "center_lon": float(c_lon),
        "bbox": [float(min_lat), float(min_lon), float(max_lat), float(max_lon)],
        "rain_15d_mm": rain_15d,
        "rain_source": rain_source,
        "has_gt_mask": has_gt,
        "gt_reference": gt_reference,
        "osm": osm_data,
    }

    np.savez_compressed(
        save_path,
        tensor=tensor,
        mask=mask_256,
        label=np.float32(label_val),
        has_gt_mask=np.bool_(has_gt),
        metadata_json=json.dumps(meta),
        data_source=f"Microsoft Planetary Computer (Sentinel-1 RTC + Sentinel-2 L2A + COP-DEM) + ERA5 + Real OSM + {gt_reference}",
    )
    print(f"    Saved {folder_name}/{patch_id}.npz | label={int(label_val)} | scar_px={scar_px} | rain={rain_15d}", flush=True)
    return True


def ingest_kodagu_train_and_holdout(processed_dir="./data/processed", kodagu_polys=None):
    if kodagu_polys is None:
        kodagu_polys = _read_shp_polygons(KODAGU_SHP_URL)

    kodagu_region_bbox = [75.44, 12.37, 75.85, 12.71]
    reserved_test_india = [cfg["bbox"] for cfg in INDIA_CASE_STUDIES]
    step = 0.016

    west_pos, west_neg = [], []
    east_pos, east_neg = [], []

    for lat in np.arange(12.39, 12.69 - step, step):
        for lon in np.arange(75.46, 75.83 - step, step):
            bbox = [round(float(lon), 5), round(float(lat), 5), round(float(lon + step), 5), round(float(lat + step), 5)]
            tf = tf_from_bounds(*bbox, 256, 256)
            m = rasterize([(g, 1) for g in kodagu_polys], out_shape=(256, 256), transform=tf, fill=0, dtype=np.uint8)
            px = int(m.sum())
            if bbox[2] <= 75.705:
                if any(_bboxes_overlap(bbox, tb, pad=0.004) for tb in reserved_test_india):
                    continue
                if px >= 100:
                    west_pos.append((px, bbox))
                elif px == 0:
                    west_neg.append(bbox)
            elif bbox[0] >= 75.720:
                if px >= 100:
                    east_pos.append((px, bbox))
                elif px == 0:
                    east_neg.append(bbox)

    west_pos.sort(key=lambda x: x[0], reverse=True)
    east_pos.sort(key=lambda x: x[0], reverse=True)

    # Spatially distribute stable negative tiles evenly across West & East Kodagu
    rng = np.random.default_rng(42)
    west_neg_idx = np.linspace(0, len(west_neg) - 1, min(18, len(west_neg)), dtype=int)
    east_neg_idx = np.linspace(0, len(east_neg) - 1, min(10, len(east_neg)), dtype=int)
    _ = rng

    train_dir = os.path.join(processed_dir, "train", "Catchment_D_India_Kodagu_West")
    holdout_dir = os.path.join(processed_dir, "test_holdout", "India_Kodagu_East_Holdout")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(holdout_dir, exist_ok=True)

    print(f"\n[*] Ingesting West Kodagu Train (lon <= 75.705): {min(22, len(west_pos))} pos + {len(west_neg_idx)} neg...")
    saved_tr = 0
    for i, (px, bbox) in enumerate(west_pos[:22]):
        pid = f"india_kodagu_west_pos_{i:02d}"
        if _build_and_save_patch(
            train_dir, pid, "Catchment_D_India_Kodagu_West", bbox, KODAGU_WINDOWS,
            "2018-08-16", kodagu_polys, "Kodagu 2018 Storm Polygon Inventory (Western Ghats, India)",
            "kodagu_2018", kodagu_region_bbox, min_pos_px=20,
        ):
            saved_tr += 1

    for i, n_idx in enumerate(west_neg_idx):
        bbox = west_neg[int(n_idx)]
        pid = f"india_kodagu_west_neg_{i:02d}"
        if _build_and_save_patch(
            train_dir, pid, "Catchment_D_India_Kodagu_West", bbox, KODAGU_WINDOWS,
            "", kodagu_polys, "Kodagu 2018 Storm Polygon Inventory (Western Ghats, India)",
            "kodagu_2018", kodagu_region_bbox, min_pos_px=20,
        ):
            saved_tr += 1

    print(f"\n[*] Ingesting East Kodagu Unseen Hold-Out (lon >= 75.720): {min(18, len(east_pos))} pos + {len(east_neg_idx)} neg...")
    saved_te = 0
    for i, (px, bbox) in enumerate(east_pos[:18]):
        pid = f"india_kodagu_east_pos_{i:02d}"
        if _build_and_save_patch(
            holdout_dir, pid, "India_Kodagu_East_Holdout", bbox, KODAGU_WINDOWS,
            "2018-08-16", kodagu_polys, "Kodagu 2018 Storm Polygon Inventory (Western Ghats, India)",
            "kodagu_2018", kodagu_region_bbox, min_pos_px=20,
        ):
            saved_te += 1

    for i, n_idx in enumerate(east_neg_idx):
        bbox = east_neg[int(n_idx)]
        pid = f"india_kodagu_east_neg_{i:02d}"
        if _build_and_save_patch(
            holdout_dir, pid, "India_Kodagu_East_Holdout", bbox, KODAGU_WINDOWS,
            "", kodagu_polys, "Kodagu 2018 Storm Polygon Inventory (Western Ghats, India)",
            "kodagu_2018", kodagu_region_bbox, min_pos_px=20,
        ):
            saved_te += 1

    return saved_tr, saved_te


def ingest_sikkim_himalayas_holdout(processed_dir="./data/processed"):
    print("\n[*] Loading Southern Sikkim Himalayan Landslide Inventory (Zenodo 8169506)...")
    sikkim_polys = _read_shp_polygons(SIKKIM_SHP_URL)
    csv_txt = requests.get(SIKKIM_CSV_URL, timeout=30).text
    rows = list(csv.DictReader(io.StringIO(csv_txt)))
    recent_polys = []
    recent_bboxes = []
    for i, row in enumerate(rows):
        if i >= len(sikkim_polys):
            break
        desc = row.get("descriptio", "")
        if "2017" in desc or "2018" in desc:
            coords = sikkim_polys[i]["coordinates"][0]
            xs = [pt[0] for pt in coords]
            ys = [pt[1] for pt in coords]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            recent_polys.append(sikkim_polys[i])
            recent_bboxes.append((cx, cy))

    step = 0.016
    half = step * 0.5
    chosen_pos = []
    for cx, cy in recent_bboxes:
        bbox = [round(cx - half, 5), round(cy - half, 5), round(cx + half, 5), round(cy + half, 5)]
        if any(_bboxes_overlap(bbox, b, pad=0.002) for _, b in chosen_pos):
            continue
        tf = tf_from_bounds(*bbox, 256, 256)
        m = rasterize([(g, 1) for g in recent_polys], out_shape=(256, 256), transform=tf, fill=0, dtype=np.uint8)
        px = int(m.sum())
        if px >= 12:
            chosen_pos.append((px, bbox))

    # Pick 4 clean 0-slide Himalayan control tiles across Sikkim (0 polygons from entire 255-poly shapefile)
    neg_candidates = []
    for lat in np.arange(27.18, 27.52, 0.035):
        for lon in np.arange(88.25, 88.68, 0.045):
            bbox = [round(float(lon), 5), round(float(lat), 5), round(float(lon + step), 5), round(float(lat + step), 5)]
            if any(_bboxes_overlap(bbox, b, pad=0.006) for _, b in chosen_pos):
                continue
            tf = tf_from_bounds(*bbox, 256, 256)
            m = rasterize([(g, 1) for g in sikkim_polys], out_shape=(256, 256), transform=tf, fill=0, dtype=np.uint8)
            if int(m.sum()) == 0:
                neg_candidates.append(bbox)

    chosen_neg = [neg_candidates[i] for i in np.linspace(0, len(neg_candidates) - 1, min(4, len(neg_candidates)), dtype=int)]
    sikkim_region_bbox = [88.20, 27.15, 88.72, 27.58]
    out_dir = os.path.join(processed_dir, "test_holdout", "India_Sikkim_Himalayas")
    os.makedirs(out_dir, exist_ok=True)

    print(f"    Selected {len(chosen_pos)} Sikkim 2017-2018 landslide tiles + {len(chosen_neg)} stable Himalayan controls.")
    saved_sk = 0
    for i, (px, bbox) in enumerate(chosen_pos):
        pid = f"india_sikkim_pos_{i:02d}"
        if _build_and_save_patch(
            out_dir, pid, "India_Sikkim_Himalayas", bbox, SIKKIM_2017_WINDOWS,
            "2017-09-20", recent_polys, "Southern Sikkim Multi-Temporal Inventory (Zenodo 8169506, India)",
            "sikkim_2017", sikkim_region_bbox, min_pos_px=12,
        ):
            saved_sk += 1

    for i, bbox in enumerate(chosen_neg):
        pid = f"india_sikkim_neg_{i:02d}"
        if _build_and_save_patch(
            out_dir, pid, "India_Sikkim_Himalayas", bbox, SIKKIM_2017_WINDOWS,
            "", sikkim_polys, "Southern Sikkim Multi-Temporal Inventory (Zenodo 8169506, India)",
            "sikkim_2017", sikkim_region_bbox, min_pos_px=12,
        ):
            saved_sk += 1

    return saved_sk


def ingest_india_case_studies(processed_dir="./data/processed", force_refresh_case_studies=False):
    print("=" * 75)
    print(" 100% REAL INDIAN MOUNTAIN INGESTION (WESTERN GHATS + HIMALAYAS)")
    print("=" * 75)

    out_base = os.path.join(processed_dir, "test_india")
    os.makedirs(out_base, exist_ok=True)

    print("[*] Loading published 2018 Kodagu storm landslide polygon shapefile...")
    kodagu_polys = _read_shp_polygons(KODAGU_SHP_URL)
    print(f"    Loaded {len(kodagu_polys)} verified Kodagu 2018 polygons.")
    saved = 0
    kodagu_region_bbox = [75.44, 12.37, 75.85, 12.71]

    for cfg in INDIA_CASE_STUDIES:
        out_dir = os.path.join(out_base, cfg["folder"])
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f"{cfg['patch_id']}.npz")
        if os.path.exists(save_path) and not force_refresh_case_studies:
            saved += 1
            continue
        if _build_and_save_patch(
            out_dir,
            cfg["patch_id"],
            cfg["folder"],
            cfg["bbox"],
            cfg["windows"],
            cfg["event_date"],
            kodagu_polys,
            "Kodagu 2018 Storm Landslide Polygon Inventory (Western Ghats, Karnataka)",
            "kodagu_2018",
            kodagu_region_bbox,
            min_pos_px=20,
        ):
            saved += 1

    tr_cnt, te_cnt = ingest_kodagu_train_and_holdout(processed_dir=processed_dir, kodagu_polys=kodagu_polys)
    sk_cnt = ingest_sikkim_himalayas_holdout(processed_dir=processed_dir)
    uk_cnt = ingest_uttarakhand_gsi_2018(processed_dir=processed_dir)
    print(f"\nCompleted Indian Mountain Ingestion! CaseStudies={saved}, KodaguTrain={tr_cnt}, KodaguHoldout={te_cnt}, SikkimHoldout={sk_cnt}, UttarakhandGSI={uk_cnt}")
    return saved + tr_cnt + te_cnt + sk_cnt + uk_cnt


def ingest_uttarakhand_gsi_2018(processed_dir="./data/processed"):
    """Ingests Official Geological Survey of India (GSI) 2018 Uttarakhand slides (West cls-train + East holdout)."""
    import struct, zipfile
    print("\n[*] Ingesting Official GSI Uttarakhand 2018 inventory (Chamoli, Bageshwar, Pauri, Pithoragarh)...")
    zf = zipfile.ZipFile(io.BytesIO(requests.get(GSI_UK_ZIP_URL, timeout=30).content))
    dbf = zf.read("GSI_Landslide_Inventory.dbf")
    num_rec, hdr_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields, pos = [], 32
    while pos < hdr_len - 1 and dbf[pos] != 0x0D:
        fields.append((dbf[pos:pos + 11].split(b"\x00")[0].decode("utf-8", "ignore"), dbf[pos + 16]))
        pos += 32

    all_uk_pts, ev_2018 = [], []
    off = hdr_len
    for _ in range(num_rec):
        rec = dbf[off:off + rec_len]
        off += rec_len
        if rec[0:1] == b"*":
            continue
        p, row = 1, {}
        for fn, fl in fields:
            row[fn] = rec[p:p + fl].decode("utf-8", "ignore").strip()
            p += fl
        if "uttarakhand" not in row.get("STATE", "").lower():
            continue
        lat, lon = float(row.get("LATITUDE") or 0), float(row.get("LONGITUDE") or 0)
        if not (28.9 <= lat <= 31.35 and 77.75 <= lon <= 80.55):
            continue
        all_uk_pts.append((lon, lat))
        if not any(int(float(row.get(k) or 0)) == 2018 for k in ("REACTIVATI", "REACTIVA_1", "REACTIVA_2")):
            continue
        area = float(row.get("LS_AREA") or 0)
        lng, wid = float(row.get("LENGTH") or 0), float(row.get("WIDTH") or 0)
        ev_2018.append((area, lng, wid, row.get("DISTRICT", ""), lat, lon, row.get("SLIDE_NAME", "")))

    ev_2018.sort(key=lambda z: (-z[0], -z[1], -z[2]))
    half = 0.008
    pos_kept, all_bbs = [], []
    for ev in ev_2018:
        bb = [round(ev[5] - half, 5), round(ev[4] - half, 5), round(ev[5] + half, 5), round(ev[4] + half, 5)]
        if any(_bboxes_overlap(bb, b, pad=0.004) for b in all_bbs):
            continue
        all_bbs.append(bb)
        pos_kept.append((ev, bb))
        if len(pos_kept) >= 24:
            break

    uk_box = [78.60, 29.20, 80.45, 30.80]
    dem_feats = _search_stac_candidates("cop-dem-glo-30", "uk_gsi_2018", uk_box, "2021-01-01", "2022-01-01")
    rng = np.random.default_rng(123)
    samples = []
    for i, (ev, bb) in enumerate(pos_kept):
        samples.append((ev[5], 1.0, f"india_uk_gsi_pos_{i:02d}", bb, f"GSI Official Inventory 2018 ({ev[3]}: {ev[6] or 'slide'}, L={ev[1]:.0f}m W={ev[2]:.0f}m)", ev[3]))
    neg_idx = 0
    for i, (ev, _) in enumerate(pos_kept):
        for _ in range(40):
            nlon = ev[5] + float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.16))
            nlat = ev[4] + float(rng.choice([-1, 1]) * rng.uniform(0.04, 0.14))
            if not (29.2 <= nlat <= 30.8 and 78.5 <= nlon <= 80.4):
                continue
            if any(abs(nlon - px) < 0.025 and abs(nlat - py) < 0.025 for px, py in all_uk_pts):
                continue
            nbb = [round(nlon - half, 5), round(nlat - half, 5), round(nlon + half, 5), round(nlat + half, 5)]
            if any(_bboxes_overlap(nbb, b, pad=0.004) for b in all_bbs):
                continue
            ok_slp = False
            for df in dem_feats:
                if _bbox_overlaps_item(df, nbb):
                    try:
                        arr = _read_cog_bbox(df["assets"]["data"]["href"], "cop-dem-glo-30", nbb, (64, 64))
                        if np.isfinite(arr).mean() >= 0.8:
                            arr = np.where(np.isfinite(arr), arr, np.nanmedian(arr))
                            dy, dx = np.gradient(arr, (0.016 * 111320.0) / 64.0)
                            if 10.0 <= float(np.degrees(np.arctan(np.hypot(dy, dx))).mean()) <= 26.0:
                                ok_slp = True
                                break
                    except Exception:
                        pass
            if ok_slp:
                all_bbs.append(nbb)
                samples.append((nlon, 0.0, f"india_uk_gsi_neg_{neg_idx:02d}", nbb, f"GSI Zero-Slide Stable Uttarakhand Control ({ev[3]})", ev[3]))
                neg_idx += 1
                break

    samples.sort(key=lambda x: x[0])
    tr_cls_dir = os.path.join(processed_dir, "train_cls", "Catchment_E_India_Uttarakhand_GSI_West")
    ho_dir = os.path.join(processed_dir, "test_holdout", "India_Uttarakhand_GSI_East_Holdout")
    os.makedirs(tr_cls_dir, exist_ok=True)
    os.makedirs(ho_dir, exist_ok=True)
    saved = 0
    east_pos, east_neg = [], []
    for idx, (clon, lbl, pid, bb, gt_ref, dist) in enumerate(samples):
        split_dir = tr_cls_dir if idx < len(samples) // 2 else ho_dir
        cname = "Catchment_E_India_Uttarakhand_GSI_West" if idx < len(samples) // 2 else "India_Uttarakhand_GSI_East_Holdout"
        clat = 0.5 * (bb[1] + bb[3])
        reg = [round(clon - 0.15, 2), round(clat - 0.15, 2), round(clon + 0.15, 2), round(clat + 0.15, 2)]
        if _build_and_save_patch(split_dir, pid, cname, bb, GSI_UK_2018_WINDOWS, "2018-08-20" if lbl > 0.5 else "", None, gt_ref, f"gsi_uk_{idx}", reg, has_gt=False, fixed_label=lbl):
            saved += 1
            if idx >= len(samples) // 2:
                (east_pos if lbl > 0.5 else east_neg).append((os.path.join(ho_dir, f"{pid}.npz"), dist))

    live_dir = os.path.join(processed_dir, "test_india", "India_Uttarakhand_GSI_2018")
    os.makedirs(live_dir, exist_ok=True)
    if east_pos and east_neg:
        seen_d, chosen_p = set(), []
        for fp, dist in east_pos:
            if dist not in seen_d:
                seen_d.add(dist)
                chosen_p.append((fp, dist))
        for fp, dist in east_pos:
            if len(chosen_p) >= 3:
                break
            if all(fp != x[0] for x in chosen_p):
                chosen_p.append((fp, dist))
        for i, (fp, dist) in enumerate(chosen_p[:3]):
            d = np.load(fp, allow_pickle=True)
            pl = {k: d[k] for k in d.files}
            mt = json.loads(str(d["metadata_json"]))
            mt["catchment"] = "India_Uttarakhand_GSI_2018"
            pl["metadata_json"] = np.array(json.dumps(mt))
            np.savez_compressed(os.path.join(live_dir, f"india_uk_gsi_{dist.lower().replace(' ', '_')}_pos_{i:02d}_2018.npz"), **pl)
        for out_i, src_idx in enumerate(np.linspace(0, len(east_neg) - 1, min(3, len(east_neg)), dtype=int)):
            d = np.load(east_neg[int(src_idx)][0], allow_pickle=True)
            pl = {k: d[k] for k in d.files}
            mt = json.loads(str(d["metadata_json"]))
            mt["catchment"] = "India_Uttarakhand_GSI_2018"
            pl["metadata_json"] = np.array(json.dumps(mt))
            np.savez_compressed(os.path.join(live_dir, f"india_uk_gsi_stable_control_{out_i:02d}_2018.npz"), **pl)
    return saved


if __name__ == "__main__":
    base_processed = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed"))
    ingest_india_case_studies(processed_dir=base_processed)
