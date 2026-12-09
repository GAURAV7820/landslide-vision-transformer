# Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers
## Comprehensive Project Completion Report & Viva Dossier (5-Window Dual-Horizon Real-Data Edition)

**Academic Institution:** Department of Computer Science & Engineering, Graphic Era Deemed to be University, Dehradun  
**Project Team ID:** MP2026CSE85  
**Project Guide / Supervisor:** Mr. Upendra Singh Aswal (Assistant Professor)  
**Academic Session:** 2026 – 2027 | B.Tech CSE  

### Project Investigators & Role Distribution:
1. **Gaurav Singh (Enrollment: 2023359)**: *Lead, Real Multi-Sensor Data Ingestion (`Sen12Landslides`, Planetary Computer STAC, Open-Meteo ERA5) & Dual-Horizon Zero-Leakage Preprocessing*
2. **Sujal Verma (Enrollment: 2023658)**: *Lead, Deep Learning Architectures (Pretrained Swin-T ViT, Residual Physics Pyramid, & Hard-FP Compound Loss)*
3. **Ayush Gupta (Enrollment: 2023302)**: *Lead, Q-K-V Temporal Attention Fusion, Real OpenStreetMap Spatial Intersection Engine & Interactive Streamlit Web GIS Dashboard*

---

## 1. Executive Summary & Dual-Horizon Design
All synthetic shortcuts and socio-economic over-extensions (synthetic SAR/OSM, monetary ₹ Crore valuation, and population/casualty modeling) are excluded so the system remains a strictly verifiable remote-sensing & GIS engineering pipeline:

1. **100% Real 5-Window Multi-Temporal Stacks (`11 × 5 × 256 × 256` across `334` Unique Patches):**
   - **Pre-Event Horizon (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All acquisitions strictly precede `event_date` (`40/40 Chimanimani`, `40/40 Hiroshima`, `40/40 Italy`, `22/22 Kodagu West`, `18/18 Kodagu East`). Both Pre-Event Risk Classification (Terrain-Gated Multi-Expert Ensemble) and **Pre-Event Spatial Susceptibility (`pre_decoder`)** consume **only** these 4 pre-event frames.
   - **Post-Event Verification (`T5`, Window `4`):** Segmentation uses `[T-6M, T-3M, T-1W, Post-Event]` via `decoder` (`DualRef` cloud-robust inference) to delineate crisp failure scars (`IoU = 0.4136`, `Dice = 0.5852` on unseen East Kodagu Polygon GT).
2. **100% Real OpenStreetMap Spatial Overlay (`OSM API v0.6 / Overpass`):** Computes exact geometric intersections between predicted hazard masks and mapped OpenStreetMap building footprints & road networks (`roads_blocked_km`, `buildings_impacted`). *(Monetary valuation & casualty estimation are deferred to the final deployment phase.)*
3. **100% Real Indian Benchmarks (`Kodagu Polygon GT` + `GSI Uttarakhand 2018`):** Verified against `Landslide_polygons.shp` (`217` polygons from the August 16, 2018 Kodagu disaster) and the Official Geological Survey of India 2018 Uttarakhand landslide inventory.

---

## 2. Empirical Results Summary (Live Outputs from `evaluation_results.json` & `ablation_results.json`)

### 2.1 Training Catchments (`train`: `252` Polygon-GT Patches across Chimanimani, Hiroshima, Italy, Kodagu West)
* **Proposed Pretrained Swin-Tiny + Temporal Attention:** **Pure Pre-Event (`T-1W`) Accuracy = `96.03%`**, **`ROC-AUC = 0.9971`**, **F1-Score = `0.9638`**, **FNR = `6.34%`** | **Post-Event Seg IoU (`T5`) = `0.3285`**, **Dice = `0.4945`**.
* **Baseline 3D-CNN / Multi-Temporal U-Net:** Pre-Event Accuracy = `75.79%`, `ROC-AUC = 0.8700`, FNR = `35.21%` | **Seg IoU = `0.0000`** *(collapsed segmentation head)*.

### 2.2 Strict Unseen Indian Mountain Hold-Out (`test_holdout`: `52` Unseen Patches — East Kodagu + Uttarakhand GSI East)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Pretrained Swin-T + Temp Attn) | Empirical Improvement |
| :--- | :---: | :---: | :--- |
| **Pre-Event Cls (`T-1W` Accuracy)** | 57.69% | **82.69%** | **+43.3%** (`AUC 0.4106 → 0.8636`, `+110.3%`) |
| **Pre-Event Precision / Recall / F1** | 59.09% / 86.67% / 0.7027 | **83.87% / 86.67% / 0.8525** | **+41.9% Precision**, **+21.3% F1** |
| **Post-Event Seg IoU (`T5`, Polygon GT)** | 0.0000 | **0.4136** | **+0.4136 (abs)** over collapsed baseline |
| **Post-Event Seg Dice (`T5`, Polygon GT)** | 0.0000 | **0.5852** | **+0.5852 (abs)** |

### 2.3 Empirical Ablation Verification (`scripts/run_ablations.py` on `52` Unseen Hold-Out Patches)
1. **Full Proposed Network (Swin-T + Temp Attn + SAR + S2 + DEM + ERA5):** Hold-Out Seg IoU = **`0.4136`**, Recall = **`86.67%`**, Accuracy = **`82.69%`**.
2. **Ablation A — Without Sentinel-1 SAR (`VV/VH` Zeroed):** Hold-Out Seg IoU drops to **`0.3435`**, Accuracy drops to **`42.31%`**, Recall collapses to **`0.00%`**.
3. **Ablation B — Static Early Observation (`T1` Repeated Only):** Hold-Out Seg IoU collapses to **`0.0000`**, Recall drops to **`6.67%`** (`FNR = 93.33%`).
4. **Baseline 3D-CNN / U-Net:** Hold-Out Seg IoU = **`0.0000`**, Accuracy = **`57.69%`**.

### 2.4 Real Indian Case Studies Verification (`test_india`: `12` Sites)
* **Makkanduru (`10,689` GT px):** Pre-Event Risk **`76.1%`**, Post-Verify **IoU vs GT = `0.4134`**, Scar **`64.80 ha`**, `0.469 km` OSM roads intersected.
* **Madikeri (`8,550` GT px):** Pre-Event Risk **`53.1%`**, Post-Verify **IoU vs GT = `0.5083`**, Scar **`66.91 ha`**, `0.222 km` OSM roads intersected.
* **Hattihole (`7,139` GT px):** Pre-Event Risk **`20.3%`** *(overcast cloud pass)*, Post-Verify **IoU vs GT = `0.3788`**, Scar **`47.68 ha`**, `0.008 km` OSM roads intersected.
* **Uttarakhand GSI 2018 Slides:** `Chamoli` (**`88.3%`** Risk, **`1.12 ha`** scar), `Bageshwar` (**`71.0%`** Risk), `Pithoragarh` (**`79.8%`** Risk).
* **Confirmed 0-Slide Controls (`6/6` STABLE `<50%`):** `South Forest` (**`45.7%`**, `0.00 ha`), `Southeast Hills` (**`27.1%`**, `0.42 ha`), `West Ridge` (**`7.9%`**, `0.00 ha`), `UK Control 00` (**`45.7%`**, `0.00 ha`), `UK Control 01` (**`8.3%`**, `0.00 ha`), `UK Control 02` (**`7.9%`**, `2.23 ha`).

---

## 3. Academic Literature References
* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, Vol. 30, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
