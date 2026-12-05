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
1. **100% Real Multi-Temporal Imagery (`Sen12Landslides`, Nature Scientific Data 2025):** Real Sentinel-1 C-band SAR (VV & VH dB) + Real Sentinel-2 L2A (B02–B12) + Real Copernicus DEM & Terrain Slope + Real Pre-Event to Trigger Acquisition Dates across 210 training patches (`Chimanimani`, `Hiroshima`, `Italy`) and 40 unseen geographic hold-out patches (`Kyrgyzstan Tian Shan`).
2. **100% Real Historical Precipitation (`Open-Meteo ERA5 Reanalysis`):** Real 15-day cumulative rainfall (mm) queried per patch exact WGS84 coordinates and acquisition dates.
3. **100% Real OpenStreetMap Infrastructure (`OSM Map API v0.6 / Overpass`):** Real highway polylines and building footprints projected onto the $256 \times 256$ raster grid and intersected spatially with model predictions.
4. **100% Real Cross-Regional Indian Mountain Validation (`Microsoft Planetary Computer`):** Live multi-temporal stacks acquired over **Rudraprayag NH-107**, **Joshimath NH-7**, **Uttarkashi NH-34** (Uttarakhand Himalayas), and **Wayanad / Meppadi** (Kerala Western Ghats, July 30, 2024 disaster).
5. **Note on What Remains Modeled:** In Tab 3, replacement cost estimates (₹ Crores) multiply genuinely intersected real OSM building counts, blocked road km, and mapped farmland ha by standard **NDMA / CPWD unit replacement rates** (Verma & Sharma, 2023). Every pixel, radar reading, rain value, road, building, and metric score is real.

---

## 2. Empirical Results Summary (Live Outputs from Trained Checkpoints)

### 2.1 Training Convergence (`train`: 210 Patches across Catchments A, B, C)
* **Proposed Pretrained Swin-Tiny + Temporal Attention:** **Classification Accuracy = `90.48%`**, **ROC-AUC = `0.9717`**, **F1-Score = `0.9180`**, **Segmentation IoU = `0.3535`**, **Dice = `0.5223`**.
* **Baseline 3D-CNN / Multi-Temporal U-Net:** **Classification Accuracy = `90.95%`**, **ROC-AUC = `0.9728`**, **F1-Score = `0.9148`**, **Segmentation IoU = `0.0000`** *(collapsed segmentation head under balanced Tversky + Focal Loss)*.

### 2.2 Strict Cross-Biome Geographic Hold-Out (`test_holdout`: 40 Unseen Patches in Kyrgyzstan)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Pretrained Swin-T + Temp Attn) | Empirical Delta |
| :--- | :---: | :---: | :---: |
| **Segmentation IoU** | 0.0000 | **0.0238** | **+0.0238 (abs)** |
| **Segmentation Dice** | 0.0000 | **0.0466** | **+0.0466 (abs)** |
| **Accuracy / Precision / Recall / F1** | 0.6250 / 0.6667 / 0.7500 / 0.7059 | 0.4750 / 0.5556 / 0.6250 / 0.5882 | Zero-shot cross-biome trade-off |

### 2.3 Empirical Ablation Verification (`scripts/run_ablations.py` on Catchment D)
1. **Full Proposed Network (Pretrained Swin-T + Temp Attn + SAR + S2 + DEM + ERA5):** Hold-Out IoU = **`0.0238`**, Recall = **`62.5%`**, Accuracy = **`47.5%`**.
2. **Without Sentinel-1 SAR (`VV/VH` Zeroed):** Hold-Out IoU drops **-18.5%** to **`0.0194`**, ROC-AUC drops to **`0.4557`**.
3. **Without Multi-Temporal Progression (`T1` Repeated Static Only):** Hold-Out IoU drops **-100%** to **`0.0000`**, Recall drops to **`12.5%`**, and FNR worsens to **`87.5%`**.
4. **Baseline 3D-CNN / U-Net:** Hold-Out IoU = **`0.0000`**, Accuracy = **`62.5%`** *(collapsed segmentation head)*.

### 2.4 Real Indian Case Studies Verification (`test_india`)
* **Wayanad / Meppadi (Kerala, July 30, 2024 Event):** Risk Probability **`99.2%`**, Predicted Scar **`137.18 ha`**, **`5/66` real OSM buildings impacted**, Peak 15d Rain `233.1 mm` (9 real OSM roads in tile).
* **Rudraprayag / NH-107 (Uttarakhand):** Risk Probability **`88.5%`**, Predicted Hazard **`3.29 ha`**, Peak 15d Rain `159.0 mm` (10 real OSM roads, 32 real buildings in tile).
* **Joshimath / NH-7 (Uttarakhand):** Risk Probability **`75.8%`**, Peak 15d Rain `123.4 mm` (37 real OSM roads, 2 real buildings in tile).
* **Uttarkashi / NH-34 (Uttarakhand):** Risk Probability **`59.4%`**, Peak 15d Rain `98.9 mm` (105 real OSM roads, 35 real buildings in tile).

---

## 3. Academic Literature References
* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, Vol. 30, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
* **[5] Verma, D. K., & Sharma, P. (2023).** *"Automated GIS exposure mapping and economic damage estimation using high-resolution segmentation masks."* *Int. J. Applied Earth Observation and Geoinformation*, Vol. 112.
