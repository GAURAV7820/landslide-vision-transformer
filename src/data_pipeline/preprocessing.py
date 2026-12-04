"""
Geospatial Preprocessing and Dynamic Feature Extraction
Routines:
- NDVI (Normalized Difference Vegetation Index) = (NIR - Red) / (NIR + Red)
- NDWI (Normalized Difference Water Index) = (Green - NIR) / (Green + NIR)
- Dynamic delta-NDVI (vegetation decay tracking over time)
- Dynamic delta-SAR (micro-roughness / backscatter degradation over time)
- Topographic Wetness Index (TWI) estimation
- Z-score Standardization
"""
import numpy as np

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
    Args:
        tensor: (C, T, H, W) where:
            Channel 0: Sentinel-1 SAR VV (dB)
            Channel 1: Sentinel-1 SAR VH (dB)
            Channel 4: Sentinel-2 Red (B04)
            Channel 5: Sentinel-2 NIR (B08)
        time_idx: Active observation window (0..3)
        mask: Unused (kept for API signature compatibility only)
    Returns:
        delta_ndvi: (H, W) genuine NDVI change (NDVI[t] - NDVI[0])
        delta_sar:  (H, W) genuine SAR VV change in dB (VV[t] - VV[0])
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
    t[0] = (t[0] + 10.0) / 4.0                     # Sentinel-1 SAR VV (dB)
    t[1] = (t[1] + 16.0) / 4.0                     # Sentinel-1 SAR VH (dB)
    for c in range(2, 8):
        t[c] = (t[c] - 0.15) / 0.15                # Sentinel-2 Optical Bands B02..B12
    t[8] = (t[8] - 18.0) / 15.0                    # Terrain Slope (degrees)
    t[9] = (np.log1p(np.maximum(t[9], 0.0)) - 3.5) / 1.5  # Log-scaled 15d ERA5 Rainfall (mm)
    t[10] = (t[10] - 1.2) / 0.6                    # DEM Elevation (km)
    return np.clip(t, -5.0, 5.0)


def zscore_normalize(tensor, eps=1e-6):
    """
    Normalizes a (C, T, H, W) tensor across spatial dimensions per channel.
    """
    normed = np.zeros_like(tensor, dtype=np.float32)
    for c in range(tensor.shape[0]):
        c_data = tensor[c]
        mean = np.mean(c_data)
        std = np.std(c_data)
        normed[c] = (c_data - mean) / (std + eps)
    return normed

def refined_lee_filter_2d(img, win_size=5):
    """
    Applies a 2D speckle filter approximating the Refined Lee filter on SAR backscatter.
    """
    try:
        from scipy.ndimage import uniform_filter
        mean = uniform_filter(img, win_size)
        mean_sq = uniform_filter(img**2, win_size)
        variance = np.maximum(mean_sq - mean**2, 0)
        overall_variance = np.var(img)
        if overall_variance == 0:
            return img
        weight = variance / (variance + overall_variance + 1e-6)
        filtered = mean + weight * (img - mean)
        return filtered
    except ImportError:
        return img


def compute_twi(slope_deg, dem_m=None, eps=1e-5):
    """
    Topographic Wetness Index (TWI) = ln(a / tan(beta))
    (Synopsis Section 5.4)
    where:
    - a: upslope contributing drainage area (approximated from local DEM elevation gradient)
    - beta: slope angle in radians
    Higher TWI indicates valley convergence and high soil water accumulation.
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


def apply_qa60_cloud_mask(image, qa60_band):
    """
    Sentinel-2 QA60 cloud and cirrus bitmasking (Synopsis Section 5.3)
    Bit 10: Opaque clouds (1 << 10)
    Bit 11: Cirrus clouds (1 << 11)
    Returns:
    - masked_image: cloud-free reflectance
    - cloud_mask: boolean mask where True = cloud/cirrus
    """
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    qa_int = qa60_band.astype(np.uint16)
    is_cloud = (qa_int & cloud_bit) != 0
    is_cirrus = (qa_int & cirrus_bit) != 0
    cloud_mask = is_cloud | is_cirrus

    masked_img = image.copy()
    masked_img[cloud_mask] = np.nan
    return masked_img, cloud_mask


def get_esa_worldcover_classes():
    """
    ESA WorldCover 10m LULC classification categories (Synopsis Section 4.1)
    """
    return {
        10: {"name": "Tree cover / Dense Forest", "color": "#006400", "landslide_susceptibility": "Low (Root Cohesion)"},
        20: {"name": "Shrubland", "color": "#ffbb22", "landslide_susceptibility": "Moderate"},
        30: {"name": "Grassland / Meadow", "color": "#ffff4c", "landslide_susceptibility": "Moderate-High"},
        40: {"name": "Cropland / Terrace Agriculture", "color": "#f096ff", "landslide_susceptibility": "High (Pore-Pressure)"},
        50: {"name": "Built-up / Settlements", "color": "#fa0000", "landslide_susceptibility": "Vulnerable"},
        60: {"name": "Bare rock / Sparse Vegetation", "color": "#b4b4b4", "landslide_susceptibility": "Extreme (Erosion)"},
        80: {"name": "Permanent Water Bodies", "color": "#0064c8", "landslide_susceptibility": "River Scour Zone"}
    }

