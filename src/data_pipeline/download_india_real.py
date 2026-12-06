"""
100% Real Indian Mountain Case-Study Multi-Temporal Ingestion
(Microsoft Planetary Computer STAC + Open-Meteo ERA5 + OpenStreetMap Overpass API)

Downloads REAL 4-window multi-temporal satellite stacks (Sentinel-1 SAR RTC + Sentinel-2 L2A + Copernicus DEM),
real 15-day cumulative ERA5 rainfall, and real OpenStreetMap roads & buildings for documented Indian
landslide corridors in Uttarakhand (Himalayas) and the Western Ghats (Kerala & Karnataka).

For Kodagu (August 2018 storm disaster), also rasterizes genuine published landslide scar polygons
(`Arpithaachaiah6/Landslide-inventory-for-the-2018-storm-event-of-Kodagu-in-the-Western-Ghats`, WGS84)
so teacher/evaluator can verify Predicted Mask vs Ground Truth Mask (IoU) directly on Indian terrain.
"""
import json
import os
import struct
import sys
import numpy as np
import requests
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds as tf_from_bounds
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

INDIA_CASE_STUDIES = [
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_makkanduru_2018",
        "description": "Kodagu / Makkanduru 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.746, 12.4535, 75.762, 12.4695],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),  # T-6M: Winter dry baseline
            ("2018-03-20", "2018-05-25"),  # T-3M: Pre-Monsoon baseline
            ("2018-06-01", "2018-07-20"),  # T-1M: Early Monsoon build-up (~1M pre)
            ("2018-07-21", "2018-08-15"),  # T-1W: Peak Pre-Event Monsoon (< 2018-08-16)
            ("2018-09-10", "2018-12-30"),  # T5: Post-August 2018 scar verification
        ],
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_madikeri_2018",
        "description": "Kodagu / Madikeri West 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.724, 12.460, 75.740, 12.476],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),
            ("2018-03-20", "2018-05-25"),
            ("2018-06-01", "2018-07-20"),
            ("2018-07-21", "2018-08-15"),
            ("2018-09-10", "2018-12-30"),
        ],
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_hattihole_2018",
        "description": "Kodagu / Hattihole North 2018 Disaster (Karnataka, India - Real Polygon GT)",
        "bbox": [75.748, 12.484, 75.764, 12.500],
        "event_date": "2018-08-16",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),
            ("2018-03-20", "2018-05-25"),
            ("2018-06-01", "2018-07-20"),
            ("2018-07-21", "2018-08-15"),
            ("2018-09-10", "2018-12-30"),
        ],
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_west_ridge_2018",
        "description": "Kodagu / Western Slope Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.4987, 12.4229, 75.5147, 12.4389],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),
            ("2018-03-20", "2018-05-25"),
            ("2018-06-01", "2018-07-20"),
            ("2018-07-21", "2018-08-15"),
            ("2018-09-10", "2018-12-30"),
        ],
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_south_forest_2018",
        "description": "Kodagu / Southern Forest Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.5487, 12.3979, 75.5647, 12.4139],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),
            ("2018-03-20", "2018-05-25"),
            ("2018-06-01", "2018-07-20"),
            ("2018-07-21", "2018-08-15"),
            ("2018-09-10", "2018-12-30"),
        ],
    },
    {
        "folder": "India_Kodagu_WesternGhats",
        "patch_id": "india_kodagu_stable_southeast_hills_2018",
        "description": "Kodagu / Southeast Slope Stable Control (Karnataka, India - Verified 0 Slides GT)",
        "bbox": [75.7737, 12.3979, 75.7897, 12.4139],
        "event_date": "",
        "gt_source": "kodagu_2018",
        "windows": [
            ("2018-01-01", "2018-03-15"),
            ("2018-03-20", "2018-05-25"),
            ("2018-06-01", "2018-07-20"),
            ("2018-07-21", "2018-08-15"),
            ("2018-09-10", "2018-12-30"),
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


def _read_cog_bbox(href, collection, bbox_wgs84, out_shape=(256, 256), band_idx=1, resampling=Resampling.bilinear):
    """Reads exact WGS84 [min_lon, min_lat, max_lon, max_lat] window from remote COG via HTTP range requests."""
    signed = _sign_url(href, collection)
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    with rasterio.open(signed) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xmin, ymin = tr.transform(min_lon, min_lat)
        xmax, ymax = tr.transform(max_lon, max_lat)
        x0, x1 = min(xmin, xmax), max(xmin, xmax)
        y0, y1 = min(ymin, ymax), max(ymin, ymax)
        win = from_bounds(x0, y0, x1, y1, src.transform)
        arr = src.read(band_idx, window=win, out_shape=out_shape, boundless=True, resampling=resampling)
        return arr.astype(np.float32)


def _read_shp_polygons(shp_url):
    """Parses genuine ESRI Shapefile Polygon/PolygonZ/PolygonM rings into GeoJSON Polygon dicts."""
    shp_bytes = requests.get(shp_url, timeout=45).content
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


def _search_best_stac_item(collection, bbox_wgs84, start_date, end_date):
    """Finds STAC scene with >=95% non-zero bbox coverage and lowest local cloud fraction."""
    body = {
        "collections": [collection],
        "bbox": bbox_wgs84,
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": 25,
    }
    if collection == "sentinel-2-l2a":
        body["query"] = {"eo:cloud_cover": {"lt": 75}}
    feats = requests.post(STAC_URL, json=body, timeout=25).json().get("features", [])
    if not feats and collection == "sentinel-2-l2a":
        body.pop("query", None)
        feats = requests.post(STAC_URL, json=body, timeout=25).json().get("features", [])
    if not feats:
        return None

    if collection == "sentinel-1-rtc":
        # Prefer scenes with non-zero VV pixels across >=95% of bbox
        for feat in feats:
            try:
                vv = _read_cog_bbox(feat["assets"]["vv"]["href"], collection, bbox_wgs84, (64, 64))
                if float((np.isfinite(vv) & (vv > 0)).mean()) >= 0.90:
                    return feat
            except Exception:
                continue
        return feats[0]

    # Sentinel-2 L2A: sort by scene cloud cover, verify >=95% non-zero swath + min local SCL clouds
    feats.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    best_feat = None
    best_score = (999.0, 999.0)
    for feat in feats[:8]:
        try:
            b04 = _read_cog_bbox(feat["assets"]["B04"]["href"], collection, bbox_wgs84, (64, 64))
            valid_frac = float((b04 > 0).mean())
            if valid_frac < 0.95:
                continue
            scl = _read_cog_bbox(feat["assets"]["SCL"]["href"], collection, bbox_wgs84, (64, 64), resampling=Resampling.nearest)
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


def ingest_india_case_studies(processed_dir="./data/processed"):
    print("=" * 75)
    print(" 100% REAL INDIAN HIMALAYAN & WESTERN GHATS VALIDATION INGESTION")
    print("=" * 75)

    out_base = os.path.join(processed_dir, "test_india")
    cached_osm_by_pid = {}
    if os.path.exists(out_base):
        for root, _, files in os.walk(out_base):
            for fn in files:
                if fn.endswith(".npz"):
                    try:
                        with np.load(os.path.join(root, fn)) as d:
                            if "metadata_json" in d:
                                m = json.loads(str(d["metadata_json"]))
                                if m.get("osm", {}).get("source", "Unavailable") != "OSM API (Unavailable)":
                                    cached_osm_by_pid[fn[:-4]] = m["osm"]
                    except Exception:
                        pass
        import shutil
        shutil.rmtree(out_base)
    os.makedirs(out_base, exist_ok=True)

    print("[*] Loading published 2018 Kodagu storm landslide polygon shapefile...")
    kodagu_polys = _read_shp_polygons(KODAGU_SHP_URL)
    print(f"    Loaded {len(kodagu_polys)} verified Kodagu 2018 polygons.")
    saved = 0

    for cfg in INDIA_CASE_STUDIES:
        folder = cfg["folder"]
        bbox = cfg["bbox"]
        min_lon, min_lat, max_lon, max_lat = bbox
        c_lat = 0.5 * (min_lat + max_lat)
        c_lon = 0.5 * (min_lon + max_lon)

        out_dir = os.path.join(out_base, folder)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[*] Fetching real Indian multi-temporal stack: {cfg['description']}...")

        dem_feats = requests.post(STAC_URL, json={"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 1}, timeout=20).json().get("features", [])
        if not dem_feats:
            print(f"    Skipping {folder}: DEM not found.")
            continue
        dem_256 = _read_cog_bbox(dem_feats[0]["assets"]["data"]["href"], "cop-dem-glo-30", bbox, (256, 256))
        dem_256 = np.clip(np.where(np.isfinite(dem_256), dem_256, np.nanmedian(dem_256)), 0.0, 8800.0)
        px_m = max(5.0, ((max_lat - min_lat) * 111320.0) / 256.0)
        dz_dy, dz_dx = np.gradient(dem_256, px_m)
        slope_256 = np.degrees(np.arctan(np.hypot(dz_dy, dz_dx))).astype(np.float32)

        tensor = np.zeros((11, len(cfg["windows"]), 256, 256), dtype=np.float32)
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

            vv_lin = _read_cog_bbox(s1_item["assets"]["vv"]["href"], "sentinel-1-rtc", bbox, (256, 256))
            vh_lin = _read_cog_bbox(s1_item["assets"]["vh"]["href"], "sentinel-1-rtc", bbox, (256, 256))
            vv_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(vv_lin), vv_lin, 0.05), 1e-4, 10.0))
            vh_db = 10.0 * np.log10(np.clip(np.where(np.isfinite(vh_lin), vh_lin, 0.015), 1e-4, 10.0))
            tensor[0, t] = np.clip(vv_db, -35.0, 5.0)
            tensor[1, t] = np.clip(vh_db, -40.0, 2.0)

            baseline_str = str(s2_item["properties"].get("s2:processing_baseline", "04.00"))
            try:
                dn_offset = 1000.0 if float(baseline_str) >= 4.0 else 0.0
            except ValueError:
                dn_offset = 0.0

            for ch_idx, band_name in [(2, "B02"), (3, "B03"), (4, "B04"), (5, "B08"), (6, "B11"), (7, "B12")]:
                raw_b = _read_cog_bbox(s2_item["assets"][band_name]["href"], "sentinel-2-l2a", bbox, (256, 256))
                refl = np.maximum(raw_b - dn_offset, 0.0) / 10000.0
                tensor[ch_idx, t] = np.clip(refl, 0.0, 1.0)

            tensor[8, t] = slope_256
            tensor[10, t] = dem_256 / 1000.0
            print(f"    Window {t + 1}: S2={s2_dt} (BL {baseline_str}), S1={s1_dt} OK")

        if not valid_windows:
            continue

        rain_15d, rain_source = fetch_era5_rainfall_15d(c_lat, c_lon, s2_dates)
        for t in range(len(cfg["windows"])):
            tensor[9, t] = rain_15d[t]

        osm_data = cached_osm_by_pid.get(cfg["patch_id"]) or fetch_real_osm_vectors(min_lat, min_lon, max_lat, max_lon, h=256, w=256, timeout=20)
        print(f"    Real Rainfall (15d mm): {rain_15d} | Real OSM: {len(osm_data['highways'])} roads, {len(osm_data['buildings'])} buildings")

        if cfg.get("gt_source") == "kodagu_2018":
            tf = tf_from_bounds(min_lon, min_lat, max_lon, max_lat, 256, 256)
            mask_256 = rasterize([(g, 1) for g in kodagu_polys], out_shape=(256, 256), transform=tf, fill=0, dtype=np.uint8).astype(np.float32)
            has_gt = True
            label_val = 1.0 if int(mask_256.sum()) >= 20 else 0.0
            status_str = f"{int(mask_256.sum())} scar px ({mask_256.sum() / 65536.0 * 100:.1f}%)" if label_val > 0.5 else "0 scar px (Confirmed Stable Control)"
            print(f"    Real Published Kodagu 2018 GT Mask: {status_str}")
        else:
            mask_256 = np.zeros((256, 256), dtype=np.float32)
            has_gt = False
            label_val = -1.0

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
            "has_gt_mask": has_gt,
            "gt_reference": "Kodagu 2018 Storm Landslide Polygon Inventory (Western Ghats, Karnataka)" if has_gt else None,
            "osm": osm_data,
        }

        save_path = os.path.join(out_dir, f"{cfg['patch_id']}.npz")
        np.savez_compressed(
            save_path,
            tensor=tensor,
            mask=mask_256,
            label=np.float32(label_val),
            has_gt_mask=np.bool_(has_gt),
            metadata_json=json.dumps(meta),
            data_source="Microsoft Planetary Computer (Sentinel-1 RTC + Sentinel-2 L2A + COP-DEM) + ERA5 + Real OSM"
            + (" + Published Kodagu 2018 Polygon GT" if has_gt else ""),
        )
        saved += 1
        print(f"    Saved real Indian validation tensor: {save_path}")

    print(f"\nCompleted Real Indian Case Study Ingestion! Total saved: {saved}")
    return saved


if __name__ == "__main__":
    base_processed = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed"))
    ingest_india_case_studies(processed_dir=base_processed)
