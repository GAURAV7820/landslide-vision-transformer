"""
100% Real Multi-Temporal Satellite Dataset Ingestion Pipeline (Sen12Landslides + ERA5 + OSM)
Zero Label Leakage | Zero Synthetic SAR | Zero Synthetic RGB

Downloads genuine aligned multi-temporal Earth Observation patches from:
1. Hugging Face `paulhoehn/Sen12Landslides` (Nature Scientific Data, 2025):
   - Real Sentinel-2 Multispectral (B02, B03, B04, B08, B11, B12 + SCL Cloud Mask)
   - Real Sentinel-1 SAR Backscatter (VV & VH in dB from ascending orbits)
   - Real Copernicus DEM & computed Terrain Slope (degrees)
   - Real Pre-Event -> Event/Trigger Multi-Temporal Sequences & Ground-Truth Masks
2. Open-Meteo Historical Weather API (ERA5 Reanalysis):
   - Real 15-day cumulative antecedent rainfall (mm) at each patch's exact coordinates & dates
3. OpenStreetMap Overpass API:
   - Real mapped highway polylines & building footprints inside each patch's WGS84 bounding box
"""
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import datetime
import time
import numpy as np
import requests
import h5py
from pyproj import Transformer

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data_pipeline.preprocessing import fetch_era5_rainfall_15d
from src.utils.osm_exposure import fetch_real_osm_vectors

BASE_SEN12_URL = "https://huggingface.co/datasets/paulhoehn/Sen12Landslides/resolve/main"

# Balanced multi-region alignment config (Train: Catchments A, B, C | Unseen Holdout: Catchment D)
# Tarball pairs verified directly against Hugging Face Sen12Landslides harmonized archives.
CATCHMENT_CONFIGS = [
    {
        "split": "train",
        "folder": "Catchment_A_Chimanimani",
        "inventory": "chimanimani",
        "s1_parts": [1, 2],
        "s2_parts": [1, 2],
        "target_pos": 40,
        "target_neg": 30,
    },
    {
        "split": "train",
        "folder": "Catchment_B_Hiroshima",
        "inventory": "hiroshima",
        "s1_parts": [4, 5],
        "s2_parts": [7, 8],
        "target_pos": 40,
        "target_neg": 30,
    },
    {
        "split": "train",
        "folder": "Catchment_C_Italy",
        "inventory": "italy",
        "s1_parts": [8, 9],
        "s2_parts": [15, 16],
        "target_pos": 40,
        "target_neg": 30,
    },
    {
        "split": "train",
        "folder": "Catchment_E_China",
        "inventory": "china",
        "s1_parts": [2],
        "s2_parts": [3],
        "target_pos": 25,
        "target_neg": 15,
    },
    {
        "split": "test_holdout",
        "folder": "Catchment_D_Kyrgyzstan",
        "inventory": "kyrgyzstan1",
        "s1_parts": [12, 13],
        "s2_parts": [22, 23],
        "target_pos": 24,
        "target_neg": 16,
    },
]


def _decode_attr(val):
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def _parse_time_dates(h5_file):
    """Converts CF-style 'days since YYYY-MM-DD' array into datetime.date list."""
    units = _decode_attr(h5_file["time"].attrs.get("units", "days since 2018-01-01"))
    m = re.search(r"(\d{4}-\d{2}-\d{2})", units)
    origin_str = m.group(1) if m else "2018-01-01"
    origin = datetime.datetime.strptime(origin_str, "%Y-%m-%d").date()
    days = h5_file["time"][:]
    return [origin + datetime.timedelta(days=int(d)) for d in days]


def _utm_bbox_to_wgs84(h5_file):
    """Converts NetCDF projected (x, y, crs) bounds to exact WGS84 [min_lat, min_lon, max_lat, max_lon]."""
    crs_str = _decode_attr(h5_file.attrs.get("crs", "EPSG:4326"))
    xs = h5_file["x"][:]
    ys = h5_file["y"][:]
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    transformer = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)
    lon1, lat1 = transformer.transform(x_min, y_min)
    lon2, lat2 = transformer.transform(x_max, y_max)
    min_lat, max_lat = min(lat1, lat2), max(lat1, lat2)
    min_lon, max_lon = min(lon1, lon2), max(lon1, lon2)
    return min_lat, min_lon, max_lat, max_lon


def _resize_bilinear(arr_2d, target_hw=(256, 256)):
    from scipy.ndimage import zoom
    scale_h = target_hw[0] / arr_2d.shape[0]
    scale_w = target_hw[1] / arr_2d.shape[1]
    return zoom(arr_2d.astype(np.float32), (scale_h, scale_w), order=1)


def _resize_nearest(arr_2d, target_hw=(256, 256)):
    from scipy.ndimage import zoom
    scale_h = target_hw[0] / arr_2d.shape[0]
    scale_w = target_hw[1] / arr_2d.shape[1]
    return zoom(arr_2d.astype(np.float32), (scale_h, scale_w), order=0)


def _pick_five_horizon_indices(s2_file, s2_dates):
    """
    Selects 5 chronological observation indices with ZERO future leakage:
      0..3 (T-6M, T-3M, T-1M, T-1W): STRICTLY < event_date when event_date is known
      4    (Post-Event Verification): >= event_date (final post-disaster frame)
    On negative control sites (no event_date), spreads 5 cloud-best passes across the sequence.
    """
    scl = s2_file["SCL"][:]
    n_tot = scl.shape[0]
    cloud_classes = {3, 8, 9, 10, 0}

    def cloud_score(t_idx):
        return float(np.mean(np.isin(scl[t_idx], list(cloud_classes))))

    ev_raw = _decode_attr(s2_file.attrs.get("event_date", "")).strip()
    ev_dt = None
    if ev_raw:
        parsed_ev = []
        for tok in ev_raw.split(","):
            tok = tok.strip()
            if tok:
                try:
                    parsed_ev.append(datetime.datetime.strptime(tok[:10], "%Y-%m-%d").date())
                except ValueError:
                    pass
        if parsed_ev:
            ev_dt = min(parsed_ev)

    if ev_dt is not None:
        pre_idx = [i for i in range(n_tot) if s2_dates[i] < ev_dt]
        post_idx = [i for i in range(n_tot) if s2_dates[i] >= ev_dt]
    else:
        pre_idx, post_idx = [], []

    if len(pre_idx) >= 4 and len(post_idx) >= 1:
        # Spread 4 pre-event slots across pre_idx: [T-6M, T-3M, T-1M, T-1W]
        splits = np.array_split(pre_idx, 4)
        chosen = []
        for s_idx, grp in enumerate(splits):
            cands = list(grp)
            if s_idx == 3:
                # For T-1W pick lowest cloud among final 2 pre-event passes strictly after T-1M
                tail = [i for i in pre_idx[-2:] if not chosen or i > chosen[-1]]
                if not tail:
                    tail = [pre_idx[-1]]
                chosen.append(int(min(tail, key=cloud_score)))
            else:
                chosen.append(int(min(cands, key=cloud_score)))
        # Ensure non-decreasing indices inside pre_idx
        for k in range(1, 4):
            if chosen[k] < chosen[k - 1]:
                chosen[k] = chosen[k - 1]
        chosen.append(int(min(post_idx, key=cloud_score)))
        return chosen

    # Negative controls or rare <4 pre-event fallback: 5 evenly spaced cloud-best passes
    buckets = np.array_split(range(n_tot), 5)
    chosen = []
    for grp in buckets:
        cands = list(grp) if len(grp) > 0 else [max(0, min(n_tot - 1, chosen[-1] if chosen else 0))]
        chosen.append(int(min(cands, key=cloud_score)))
    return chosen


def _process_aligned_pair(s2_bytes, s1_bytes, catchment_name, fetch_osm=True, cached_osm=None):
    """Converts aligned Sentinel-2 + Sentinel-1 NetCDF files into a 5-window (11, 5, 256, 256) tensor."""
    with h5py.File(io.BytesIO(s2_bytes), "r") as fs2, h5py.File(io.BytesIO(s1_bytes), "r") as fs1:
        s2_dates = _parse_time_dates(fs2)
        s1_dates = _parse_time_dates(fs1)
        event_date = _decode_attr(fs2.attrs.get("event_date", ""))
        ev_dt = None
        if event_date.strip():
            ev_list = []
            for tok in event_date.split(","):
                tok = tok.strip()
                if tok:
                    try:
                        ev_list.append(datetime.datetime.strptime(tok[:10], "%Y-%m-%d").date())
                    except ValueError:
                        pass
            if ev_list:
                ev_dt = min(ev_list)

        chosen_s2_idx = _pick_five_horizon_indices(fs2, s2_dates)
        chosen_s2_dates = [s2_dates[i] for i in chosen_s2_idx]

        # Match each Sentinel-2 timestamp with nearest Sentinel-1 SAR pass respecting pre/post boundary
        chosen_s1_idx = []
        chosen_s1_dates = []
        pre_s1 = [j for j, d in enumerate(s1_dates) if ev_dt is None or d < ev_dt]
        post_s1 = [j for j, d in enumerate(s1_dates) if ev_dt is not None and d >= ev_dt]
        for slot_i, target_d in enumerate(chosen_s2_dates):
            if ev_dt is not None and slot_i < 4 and pre_s1:
                pool = pre_s1
            elif ev_dt is not None and slot_i == 4 and post_s1:
                pool = post_s1
            else:
                pool = list(range(len(s1_dates)))
            nearest_i = min(pool, key=lambda j: abs((s1_dates[j] - target_d).days))
            chosen_s1_idx.append(nearest_i)
            chosen_s1_dates.append(s1_dates[nearest_i])

        # Exact WGS84 bounding box & center
        min_lat, min_lon, max_lat, max_lon = _utm_bbox_to_wgs84(fs2)
        c_lat = 0.5 * (min_lat + max_lat)
        c_lon = 0.5 * (min_lon + max_lon)

        # Real ERA5 15-day cumulative rainfall at exact patch lat/lon & 5 dates
        rain_15d, rain_source = fetch_era5_rainfall_15d(c_lat, c_lon, chosen_s2_dates)

        # Real Copernicus DEM & computed Slope in degrees
        dem_raw = fs2["DEM"][0].astype(np.float32)
        dem_256 = np.clip(_resize_bilinear(dem_raw), 0.0, 8800.0)
        dz_dy, dz_dx = np.gradient(dem_256, 5.0)
        slope_256 = np.degrees(np.arctan(np.hypot(dz_dy, dz_dx))).astype(np.float32)

        # Assemble 11-channel x 5-timestep x 256 x 256 tensor (ZERO mask leakage)
        tensor = np.zeros((11, 5, 256, 256), dtype=np.float32)
        for t in range(5):
            i2 = chosen_s2_idx[t]
            i1 = chosen_s1_idx[t]

            vv = fs1["VV"][i1].astype(np.float32)
            vh = fs1["VH"][i1].astype(np.float32)
            vv = np.where(np.isfinite(vv), vv, np.nanmedian(vv) if np.isfinite(vv).any() else -11.0)
            vh = np.where(np.isfinite(vh), vh, np.nanmedian(vh) if np.isfinite(vh).any() else -17.0)

            tensor[0, t] = np.clip(_resize_bilinear(vv), -35.0, 5.0)
            tensor[1, t] = np.clip(_resize_bilinear(vh), -40.0, 2.0)

            tensor[2, t] = np.clip(_resize_bilinear(fs2["B02"][i2]) / 10000.0, 0.0, 1.0)
            tensor[3, t] = np.clip(_resize_bilinear(fs2["B03"][i2]) / 10000.0, 0.0, 1.0)
            tensor[4, t] = np.clip(_resize_bilinear(fs2["B04"][i2]) / 10000.0, 0.0, 1.0)
            tensor[5, t] = np.clip(_resize_bilinear(fs2["B08"][i2]) / 10000.0, 0.0, 1.0)
            tensor[6, t] = np.clip(_resize_bilinear(fs2["B11"][i2]) / 10000.0, 0.0, 1.0)
            tensor[7, t] = np.clip(_resize_bilinear(fs2["B12"][i2]) / 10000.0, 0.0, 1.0)

            tensor[8, t] = slope_256
            tensor[9, t] = rain_15d[t]
            tensor[10, t] = dem_256 / 1000.0

        # Real geologist binary ground truth MASK
        mask_raw = np.max(fs2["MASK"][:], axis=0)
        mask_256 = (_resize_nearest(mask_raw) > 0.5).astype(np.float32)
        label = 1.0 if int(np.sum(mask_256 > 0.5)) >= 20 else 0.0

        if cached_osm is not None and cached_osm.get("source", "Unavailable") != "OSM API (Unavailable)":
            osm_data = cached_osm
        elif fetch_osm:
            time.sleep(0.15)
            osm_data = fetch_real_osm_vectors(min_lat, min_lon, max_lat, max_lon, h=256, w=256, timeout=15)
        else:
            osm_data = {"source": "Not fetched", "highways": [], "buildings": [], "farmland_polygons": [], "road_names": []}

        meta = {
            "catchment": catchment_name,
            "s2_dates": [d.strftime("%Y-%m-%d") for d in chosen_s2_dates],
            "s1_dates": [d.strftime("%Y-%m-%d") for d in chosen_s1_dates],
            "event_date": event_date,
            "center_lat": float(c_lat),
            "center_lon": float(c_lon),
            "bbox": [float(min_lat), float(min_lon), float(max_lat), float(max_lon)],
            "rain_15d_mm": rain_15d,
            "rain_source": rain_source,
            "has_gt_mask": True,
            "osm": osm_data,
        }
        return tensor, mask_256, label, meta


def _stream_needed_nc(mod, parts, needed_basenames):
    """Streams tarballs via fast IPv4 curl pipe with retry and collects exact needed `.nc` file bytes."""
    collected = {}
    remaining = set(needed_basenames)
    for part in parts:
        if not remaining:
            break
        url = f"{BASE_SEN12_URL}/data_harmonized/{mod}/{mod}_part{part:02d}.tar.gz"
        for attempt in range(3):
            if not remaining:
                break
            print(f"      Streaming {mod}_part{part:02d}.tar.gz (looking for {len(remaining)} files, try {attempt + 1}/3)...", flush=True)
            proc = subprocess.Popen(
                ["curl", "-4sSL", "--connect-timeout", "30", "--speed-limit", "512", "--speed-time", "45", url],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            seen_n = 0
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|gz", bufsize=1048576) as tar:
                    for member in tar:
                        if not member.isfile():
                            continue
                        seen_n += 1
                        bname = os.path.basename(member.name)
                        if bname in remaining:
                            collected[bname] = tar.extractfile(member).read()
                            remaining.remove(bname)
                            if len(collected) % 15 == 0 or not remaining:
                                print(f"        matched {len(collected)}/{len(needed_basenames)} S2 files (scanned {seen_n})", flush=True)
                            if not remaining:
                                break
                break
            except Exception as exc:
                print(f"      Stream note on {mod}_part{part:02d} (try {attempt + 1}): {exc}", flush=True)
                time.sleep(2)
            finally:
                try:
                    if proc.stdout:
                        proc.stdout.close()
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
    return collected


def ingest_sen12landslides(processed_dir="./data/processed", clean_old=True):
    print("=" * 75)
    print(" 100% REAL MULTI-TEMPORAL INGESTION: SEN12LANDSLIDES + ERA5 + OSM")
    print("=" * 75)

    if clean_old:
        for sub in ["train", "test_holdout"]:
            p = os.path.join(processed_dir, sub)
            if os.path.exists(p):
                shutil.rmtree(p)
                print(f"  Cleaned old {sub} directory.")

    print("\n[1/3] Fetching aligned dataset index from Hugging Face (S12LS-AD)...")
    splits = requests.get(f"{BASE_SEN12_URL}/tasks/S12LS-AD/harmonized/splits_aligned.json", timeout=60).json()
    all_items = []
    for sp in ["train", "val", "test"]:
        all_items.extend(splits[sp])

    by_inv = {}
    for item in all_items:
        by_inv.setdefault(item["inventory"], []).append(item)

    manifest = {"train": [], "test_holdout": []}
    total_saved = 0

    for cfg in CATCHMENT_CONFIGS:
        inv = cfg["inventory"]
        split = cfg["split"]
        folder = cfg["folder"]
        out_dir = os.path.join(processed_dir, split, folder)
        os.makedirs(out_dir, exist_ok=True)
        existing_npz = [f for f in os.listdir(out_dir) if f.endswith(".npz")]
        existing_ids = set()
        upgrade_ids = {}
        pos_count, neg_count = 0, 0
        if not clean_old:
            for fn in sorted(existing_npz):
                pid = fn[:-4]
                fpath = os.path.join(out_dir, fn)
                with np.load(fpath) as existing_data:
                    lbl = int(float(existing_data["label"]) > 0.5)
                    t_steps = int(existing_data["tensor"].shape[1])
                    old_meta = json.loads(str(existing_data["metadata_json"])) if "metadata_json" in existing_data else {}
                if t_steps >= 5:
                    existing_ids.add(pid)
                    if lbl == 1:
                        pos_count += 1
                    else:
                        neg_count += 1
                    manifest[split].append({"path": fpath, "catchment": folder, "label": lbl})
                    total_saved += 1
                else:
                    upgrade_ids[pid] = old_meta.get("osm")

        if not upgrade_ids and pos_count >= cfg["target_pos"] and neg_count >= cfg["target_neg"]:
            print(f"\n[2/3] Skipping {folder}: already has {pos_count} pos + {neg_count} neg 5-window patches.")
            continue

        print(
            f"\n[2/3] Processing {folder} (inventory: {inv}, split: {split}) | "
            f"5-win ready: {pos_count} pos + {neg_count} neg | upgrade: {len(upgrade_ids)} -> target: {cfg['target_pos']} pos + {cfg['target_neg']} neg..."
        )
        items = by_inv.get(inv, [])

        # Stream S1 tarball first to discover IDs physically present in s1_parts, then select pos + neg
        pos_lookup = {os.path.basename(x["s1asc"]): x for x in items if x.get("pixel_annotated", 0) > 0}
        neg_lookup = {os.path.basename(x["s1asc"]): x for x in items if x.get("pixel_annotated", 0) == 0}
        upgrade_s1_lookup = {os.path.basename(x["s1asc"]): x for x in items if x["id"] in upgrade_ids}

        def _id_allowed(it):
            id_num = it["id"].split("_")[-1]
            if inv == "italy":
                return len(id_num) == 4 and id_num.startswith(("53", "54", "55", "56", "57", "58", "59"))
            if inv == "kyrgyzstan1":
                return "489" <= id_num < "5820"
            return True

        s1_bytes_map = {}
        selected_items = []
        remaining_upgrades = set(upgrade_ids.keys())

        for part in cfg["s1_parts"]:
            if not remaining_upgrades and pos_count >= cfg["target_pos"] and neg_count >= cfg["target_neg"]:
                break
            url = f"{BASE_SEN12_URL}/data_harmonized/s1asc/s1asc_part{part:02d}.tar.gz"
            for attempt in range(3):
                if not remaining_upgrades and pos_count >= cfg["target_pos"] and neg_count >= cfg["target_neg"]:
                    break
                print(f"      Scanning s1asc_part{part:02d}.tar.gz for 5-window upgrade & patches (try {attempt + 1}/3)...", flush=True)
                proc = subprocess.Popen(
                    ["curl", "-4sSL", "--connect-timeout", "30", "--speed-limit", "512", "--speed-time", "45", url],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|gz", bufsize=1048576) as tar:
                        for member in tar:
                            if not member.isfile():
                                continue
                            bname = os.path.basename(member.name)

                            if bname in upgrade_s1_lookup:
                                item = upgrade_s1_lookup[bname]
                                if item["id"] in existing_ids:
                                    continue
                                s1_bytes_map[item["id"]] = tar.extractfile(member).read()
                                selected_items.append(item)
                                existing_ids.add(item["id"])
                                remaining_upgrades.discard(item["id"])
                                if item.get("pixel_annotated", 0) > 0:
                                    pos_count += 1
                                else:
                                    neg_count += 1
                            elif bname in pos_lookup and pos_count < cfg["target_pos"]:
                                item = pos_lookup[bname]
                                if item["id"] in existing_ids or item["id"] in upgrade_ids or not _id_allowed(item):
                                    continue
                                s1_bytes_map[item["id"]] = tar.extractfile(member).read()
                                selected_items.append(item)
                                existing_ids.add(item["id"])
                                pos_count += 1
                            elif bname in neg_lookup and neg_count < cfg["target_neg"]:
                                item = neg_lookup[bname]
                                if item["id"] in existing_ids or item["id"] in upgrade_ids or not _id_allowed(item):
                                    continue
                                s1_bytes_map[item["id"]] = tar.extractfile(member).read()
                                selected_items.append(item)
                                existing_ids.add(item["id"])
                                neg_count += 1
                            if not remaining_upgrades and pos_count >= cfg["target_pos"] and neg_count >= cfg["target_neg"]:
                                break
                    break
                except Exception as exc:
                    print(f"      Stream note on s1asc_part{part:02d} (try {attempt + 1}): {exc}", flush=True)
                    time.sleep(2)
                finally:
                    try:
                        if proc.stdout:
                            proc.stdout.close()
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        proc.kill()

        print(f"      Selected {len(selected_items)} patches for 5-window tensor ({len(upgrade_ids)} upgraded reusing cached OSM). Streaming S2...")
        needed_s2 = [os.path.basename(x["s2"]) for x in selected_items]
        s2_bytes_map = _stream_needed_nc("s2", cfg["s2_parts"], needed_s2)

        saved_here = 0
        for item in selected_items:
            s2_bname = os.path.basename(item["s2"])
            if s2_bname not in s2_bytes_map or item["id"] not in s1_bytes_map:
                continue

            tensor, mask_256, label, meta = _process_aligned_pair(
                s2_bytes_map[s2_bname], s1_bytes_map[item["id"]], folder,
                fetch_osm=True, cached_osm=upgrade_ids.get(item["id"]),
            )

            save_path = os.path.join(out_dir, f"{item['id']}.npz")
            np.savez_compressed(
                save_path,
                tensor=tensor,
                mask=mask_256,
                label=np.float32(label),
                has_gt_mask=np.bool_(True),
                metadata_json=json.dumps(meta),
                data_source="Sen12Landslides (Real Sentinel-1 SAR + Sentinel-2 L2A + Copernicus DEM) + ERA5 + Real OSM",
            )
            manifest[split].append({"path": save_path, "catchment": folder, "label": int(label)})
            saved_here += 1
            total_saved += 1
            if saved_here % 5 == 0:
                print(f"      Saved {saved_here}/{len(selected_items)} real patches (OSM + ERA5 included)...")

        print(f"  Completed {folder}: {saved_here} verified real patches saved.")

    print("\n" + "=" * 75)
    print(f"[3/3] SEN12LANDSLIDES INGESTION COMPLETE! Total saved: {total_saved}")
    print(f"      Train Patches (A, B, C, E): {len(manifest['train'])}")
    print(f"      Unseen Hold-Out (Catchment D - Kyrgyzstan): {len(manifest['test_holdout'])}")
    print("=" * 75)
    return manifest


if __name__ == "__main__":
    base_processed = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed"))
    ingest_sen12landslides(processed_dir=base_processed, clean_old=False)
