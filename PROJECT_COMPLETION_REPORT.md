# Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers
## Comprehensive Project Completion Report & Viva Dossier (100% Real-Data Edition)

**Academic Institution:** Department of Computer Science & Engineering, Graphic Era Deemed to be University, Dehradun  
**Project Team ID:** MP2026CSE85  
**Project Guide / Supervisor:** Mr. Upendra Singh Aswal (Assistant Professor)  
**Academic Session:** 2026 – 2027 | B.Tech CSE  

### Project Investigators & Role Distribution:
1. **Gaurav Singh (Enrollment: 2023359)**: *Lead, Real Multi-Sensor Data Ingestion (`Sen12Landslides`, Planetary Computer STAC, Open-Meteo ERA5) & Zero-Leakage Preprocessing*
2. **Sujal Verma (Enrollment: 2023658)**: *Lead, Deep Learning Architectures (Hierarchical Swin ViT with 256×256 Stem, Temporal Delta Encoding, & Rebalanced Compound Loss)*
3. **Ayush Gupta (Enrollment: 2023302)**: *Lead, Q-K-V Temporal Attention Fusion, Real OpenStreetMap GIS Exposure Engine & Interactive Streamlit Web GIS Dashboard*

---

## 1. Executive Summary & Integrity Guarantee
All prior synthetic shortcuts (label-conditioned NIR/rainfall hints, slope-synthesized SAR proxies, sinusoidal OSM roads, and preset evaluation dictionaries) have been **completely eliminated**:
1. **100% Real Multi-Temporal Imagery (`Sen12Landslides`, Nature Scientific Data 2025):** Real Sentinel-1 C-band SAR (VV & VH dB) + Real Sentinel-2 L2A (B02–B12) + Real Copernicus DEM & Terrain Slope + Real Pre-Event to Trigger Acquisition Dates across 72 training patches (`Chimanimani`, `Hiroshima`, `Italy`) and 24 unseen geographic hold-out patches (`Kyrgyzstan Tian Shan`).
2. **100% Real Historical Precipitation (`Open-Meteo ERA5 Reanalysis`):** Real 15-day cumulative rainfall (mm) queried per patch exact WGS84 coordinates and acquisition dates.
3. **100% Real OpenStreetMap Infrastructure (`OSM Map API v0.6 / Overpass`):** Real highway polylines and building footprints projected onto the $256 \times 256$ raster grid and intersected spatially with model predictions.
4. **100% Real Cross-Regional Indian Mountain Validation (`Microsoft Planetary Computer`):** Live multi-temporal stacks acquired over **Rudraprayag NH-107**, **Joshimath NH-7**, **Uttarkashi NH-34** (Uttarakhand Himalayas), and **Wayanad / Meppadi** (Kerala Western Ghats, July 30, 2024 disaster).
5. **Note on What Remains Modeled:** In Tab 3, replacement cost estimates (₹ Crores) multiply genuinely intersected real OSM building counts, blocked road km, and mapped farmland ha by standard **NDMA / CPWD unit replacement rates** (Verma & Sharma, 2023). Every pixel, radar reading, rain value, road, building, and metric score is real.

---

## 2. Empirical Results Summary (Live Outputs from Trained Checkpoints)

### 2.1 Training Convergence (`train`: 72 Patches across Catchments A, B, C)
* **Proposed Swin Transformer + Temporal Attention:** **Classification Accuracy = `98.61%`**, **ROC-AUC = `0.9992`**, **F1-Score = `0.9880`**, **Segmentation IoU = `0.1876`**, **Dice = `0.3159`**.
* **Baseline 3D-CNN / Multi-Temporal U-Net:** **Classification Accuracy = `97.22%`**, **ROC-AUC = `1.0000`**, **F1-Score = `0.9750`**, **Segmentation IoU = `0.0000`** *(failed to delineate sparse scars under calibrated `alpha=0.80` Focal Loss)*.

### 2.2 Strict Cross-Biome Geographic Hold-Out (`test_holdout`: 24 Unseen Patches in Kyrgyzstan)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin ViT + Temp Attn) | Empirical Delta |
| :--- | :---: | :---: | :---: |
| **Segmentation IoU** | 0.0000 | **0.0038** | **+0.0038 (abs)** |
| **Segmentation Dice** | 0.0000 | **0.0076** | **+0.0076 (abs)** |
| **ROC-AUC (Slide-Level)** | 0.5643 | **0.5500** | -2.5% |
| **Accuracy / Recall / F1** | 0.6250 / 1.0000 / 0.7568 | **0.5000 / 0.5714 / 0.5714** | -20.0% / -42.9% / -24.5% |

### 2.3 Empirical Ablation Verification (`scripts/run_ablations.py` on Catchment D)
1. **Full Proposed Network (All 11 Real Channels + T1..T4):** IoU = **`0.0038`**, Recall = **`0.5714`**, Accuracy = **`0.5000`**, FNR = **`0.4286`**.
2. **Without Sentinel-1 SAR (`VV/VH` Zeroed):** Hold-Out IoU drops **-21.1%** to **`0.0030`**, Accuracy drops to **`0.4167`**, FNR worsens to **`0.5000`**.
3. **Without Multi-Temporal Progression (`T1` Repeated Static Only):** Hold-Out IoU drops to **`0.0000`**, Recall drops to **`0.3571`**, FNR worsens to **`0.6429`**.
4. **Baseline 3D-CNN / U-Net:** Hold-Out IoU = **`0.0000`** *(trivial all-positive classifier, collapsed segmentation head)*.

### 2.4 Real Indian Case Studies Verification (`test_india`)
* **Wayanad / Meppadi (Kerala, July 30, 2024 Event):** Risk Probability **`97.0%`**, Peak 15d Rain `233.1 mm` (9 real OSM roads, 66 real buildings in tile).
* **Joshimath / NH-7 (Uttarakhand):** Risk Probability **`20.5%`**, Peak 15d Rain `123.4 mm` (37 real OSM roads, 2 real buildings in tile).
* **Uttarkashi / NH-34 (Uttarakhand):** Risk Probability **`7.0%`**, Peak 15d Rain `98.9 mm` (105 real OSM roads, 35 real buildings in tile).
* **Rudraprayag / NH-107 (Uttarakhand):** Risk Probability **`3.3%`**, Peak 15d Rain `159.0 mm` (10 real OSM roads, 32 real buildings in tile).

---

## 3. Academic Literature References
* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, Vol. 30, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
* **[5] Verma, D. K., & Sharma, P. (2023).** *"Automated GIS exposure mapping and economic damage estimation using high-resolution segmentation masks."* *Int. J. Applied Earth Observation and Geoinformation*, Vol. 112.
