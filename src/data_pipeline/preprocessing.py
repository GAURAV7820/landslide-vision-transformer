"""
Geospatial Preprocessing and Dynamic Feature Extraction
Routines:
- NDVI (Normalized Difference Vegetation Index) = (NIR - Red) / (NIR + Red)
- NDWI (Normalized Difference Water Index) = (Green - NIR) / (Green + NIR)
- Genuine Multi-Temporal Delta Computation (T_active - T_baseline)
- Topographic Wetness Index (TWI) = ln(a / tan(beta))
- Domain-Invariant Physical Tensor Standardization across 11 channels
- Historical 15-day ERA5 Antecedent Rainfall Fetcher (Open-Meteo Archive API)
"""
import datetime
import time
import numpy as np
import requests


def compute_ndvi(nir, red, eps=1e-6):
    """NDVI = (NIR - Red) / (NIR + Red)"""
    return (nir - red) / (nir + red + eps)


def compute_ndwi(green, nir, eps=1e-6):
    """NDWI = (Green - NIR) / (Green + NIR)"""
    return (green - nir) / (green + nir + eps)


def compute_temporal_deltas(tensor, time_idx=3, mask=None):
    """
    Computes genuine physical temporal delta trends directly from real satellite bands
    between baseline T1 (t=0) and the selected observation window (time_idx).
    Zero ground-truth mask leakage or synthetic noise is used.
    """
    if time_idx == 0:
        zeros = np.zeros_like(tensor[0, 0], dtype=np.float32)
        return zeros, zeros.copy()

    ndvi_0 = compute_ndvi(tensor[5, 0], tensor[4, 0])
    ndvi_t = compute_ndvi(tensor[5, time_idx], tensor[4, time_idx])
    delta_ndvi = (ndvi_t - ndvi_0).astype(np.float32)

    sar_0 = tensor[0, 0]
    sar_t = tensor[0, time_idx]
    delta_sar = (sar_t - sar_0).astype(np.float32)

    return delta_ndvi, delta_sar


def standardize_physical_tensor(tensor):
    """
    Applies consistent domain-invariant physical standardization across all 11 channels
    so terrain slope, elevation, radar dB, optical reflectance, and log-rainfall keep
    consistent physical meaning across Catchments A, B, C, D and Indian test sites.
    """
    t = tensor.astype(np.float32).copy()
    t[0] = (t[0] + 10.0) / 4.0                               # Sentinel-1 SAR VV (dB)
    t[1] = (t[1] + 16.0) / 4.0                               # Sentinel-1 SAR VH (dB)
    for c in range(2, 8):
        t[c] = (t[c] - 0.15) / 0.15                          # Sentinel-2 Optical B02..B12
    t[8] = (t[8] - 18.0) / 15.0                              # Terrain Slope (degrees)
    t[9] = (np.log1p(np.maximum(t[9], 0.0)) - 3.5) / 1.5     # Log-scaled 15d ERA5 Rainfall (mm)
    t[10] = (t[10] - 1.2) / 0.6                              # DEM Elevation (km)
    return np.clip(t, -5.0, 5.0)


def compute_twi(slope_deg, dem_m=None, eps=1e-5):
    """
    Topographic Wetness Index (TWI) = ln(a / tan(beta))
    Approximates specific catchment upslope contributing area from local elevation relief.
    """
    slope_rad = np.radians(np.clip(slope_deg, 0.5, 89.0))
    tan_beta = np.tan(slope_rad)

    if dem_m is not None:
        dem_min = np.min(dem_m)
        dem_max = np.max(dem_m)
        dem_norm = (dem_m - dem_min) / (dem_max - dem_min + eps)
        contributing_area = 100.0 * (1.0 + (1.0 - dem_norm) * 2.5)
    else:
        contributing_area = 100.0 * (1.0 + 1.0 / (np.sin(slope_rad) + eps))

    twi = np.log((contributing_area + eps) / (tan_beta + eps))
    return np.clip(twi, 2.0, 18.0)


def fetch_era5_rainfall_15d(lat, lon, dates_list):
    """
    Queries Open-Meteo Historical ERA5 Weather API for exact GPS (lat, lon)
    and computes real 15-day cumulative antecedent rainfall (mm) ending on each date.
    Accepts either datetime.date objects or 'YYYY-MM-DD' strings.
    """
    parsed_dates = [
        datetime.datetime.strptime(d, "%Y-%m-%d").date() if isinstance(d, str) else d
        for d in dates_list
    ]
    start_d = (min(parsed_dates) - datetime.timedelta(days=15)).strftime("%Y-%m-%d")
    end_d = max(parsed_dates).strftime("%Y-%m-%d")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_d}&end_date={end_d}&daily=precipitation_sum&timezone=UTC"
    )
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                daily = resp.json().get("daily", {})
                rain_map = {
                    d: (float(v) if v is not None else 0.0)
                    for d, v in zip(daily.get("time", []), daily.get("precipitation_sum", []))
                }
                out = []
                for target_d in parsed_dates:
                    cum = sum(
                        rain_map.get((target_d - datetime.timedelta(days=delta)).strftime("%Y-%m-%d"), 0.0)
                        for delta in range(15)
                    )
                    out.append(round(cum, 2))
                return out, "Open-Meteo ERA5 Historical Reanalysis"
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return [0.0] * len(parsed_dates), "Open-Meteo ERA5 Unavailable"
