"""
Populates GENUINE OpenStreetMap highways & building footprints via Overpass API
into saved `.npz` satellite patches using each patch's exact WGS84 bounding box.
"""
import glob
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.osm_exposure import fetch_real_osm_vectors


def backfill_osm(data_dir="./data/processed", subdirs=("test_india", "train", "test_holdout")):
    files = []
    for sd in subdirs:
        files.extend(sorted(glob.glob(os.path.join(data_dir, sd, "*", "*.npz"))))

    print(f"Checking {len(files)} real satellite patches for OpenStreetMap vector alignment...")
    updated = 0
    for idx, fp in enumerate(files):
        d = dict(np.load(fp))
        if "metadata_json" not in d:
            continue
        meta = json.loads(str(d["metadata_json"]))
        osm = meta.get("osm", {})
        src_str = osm.get("source", "")
        if "Real OpenStreetMap" in src_str and osm.get("error") is None:
            continue

        bbox = meta.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        min_lat, min_lon, max_lat, max_lon = bbox
        osm_real = fetch_real_osm_vectors(min_lat, min_lon, max_lat, max_lon, h=256, w=256, timeout=20)
        if osm_real.get("error") is None:
            meta["osm"] = osm_real
            d["metadata_json"] = json.dumps(meta)
            np.savez_compressed(fp, **d)
            updated += 1
            print(
                f"  [{idx+1}/{len(files)}] {os.path.basename(fp)}: "
                f"{len(osm_real['highways'])} real roads, {len(osm_real['buildings'])} real buildings"
            )
        else:
            print(f"  [{idx+1}/{len(files)}] {os.path.basename(fp)}: Overpass note: {osm_real.get('error')}")
        time.sleep(1.1)

    print(f"Completed OSM backfill! Updated {updated} patches with genuine OpenStreetMap geometries.")


if __name__ == "__main__":
    sd = tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("test_india", "train", "test_holdout")
    base_data = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    backfill_osm(base_data, subdirs=sd)
