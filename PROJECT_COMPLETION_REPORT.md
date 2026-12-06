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

1. **100% Real 5-Window Multi-Temporal Stacks (`11 × 5 × 256 × 256` across `298` Patches):**
   - **Pre-Event Horizon (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All acquisitions strictly precede `event_date` (`40/40 Chimanimani`, `40/40 Hiroshima`, `40/40 Italy`, `3/3 Kodagu`; raw archive availability `18/25 China` S2 [`25/25 S1`], `11/24 Kyrgyzstan` S2 [`23/24 S1`]). Both Risk Classification and the dedicated **Pre-Event Spatial Susceptibility Decoder (`pre_decoder`)** consume **only** these 4 pre-event frames (Holdout `T-1W` Pre-Event `IoU@0.20 = 0.0427`).
   - **Post-Event Verification (`T5`, Window `4`):** Segmentation uses `[0, 1, 3, 4]` (`[T-6M, T-3M, T-1W, Post-Event]`) via `decoder` to delineate crisp failure scars (`IoU@0.50 vs GT`) while pre-event high-risk frames surface Amber Watch zones (`0.19–0.49`) across `T3..T4`.
2. **100% Real OpenStreetMap Spatial Overlay (`OSM API v0.6 / Overpass`):** Computes exact geometric intersections between predicted hazard masks and mapped OpenStreetMap building footprints & road networks (`roads_blocked_km`, `buildings_impacted`). *(Monetary valuation & casualty estimation are deferred to the final deployment phase.)*
3. **100% Real Indian Ground-Truth Benchmark (`test_india/India_Kodagu_WesternGhats`):** Verified against `Landslide_polygons.shp` (`217` polygons from the August 16, 2018 Kodagu disaster) across 3 disaster patches and 3 verified 0-slide mountain controls.

---

## 2. Empirical Results Summary (Live Outputs from `evaluation_results.json` & `ablation_results.json`)

### 2.1 Training Convergence (`train`: `252` Patches across Catchments A, B, C, E)
* **Proposed Pretrained Swin-Tiny + Temporal Attention:** **Pure Pre-Event (`T-1W`) Accuracy = `75.00%`**, **`ROC-AUC = 0.8251`**, **F1-Score = `0.7835`**, **FNR = `21.38%`** | **Post-Event Seg IoU (`T5`) = `0.2835`**, **Dice = `0.4418`**.
* **Baseline 3D-CNN / Multi-Temporal U-Net:** Pre-Event Accuracy = `76.59%`, `ROC-AUC = 0.8815`, FNR = `30.34%` | **Seg IoU = `0.0000`** *(collapsed segmentation head)*.

### 2.2 Strict Cross-Biome Geographic Hold-Out (`test_holdout`: `40` Unseen Patches in Kyrgyzstan)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Pretrained Swin-T + Temp Attn) | Empirical Observation |
| :--- | :---: | :---: | :--- |
| **Post-Event Seg IoU (`T5`)** | 0.0000 | **0.0456** | **+0.0456 (abs)** over collapsed baseline |
| **Post-Event Seg Dice (`T5`)** | 0.0000 | **0.0873** | **+0.0873 (abs)** |
| **Pre-Event Cls (`T-1W`)** | Acc `52.50%` / AUC `0.4714` | Acc `47.50%` / AUC `0.3464` | `T-1M` (`T3`) achieves **`60.00%` Acc / `0.6042` AUC**; climate domain shift (`Kyrgyzstan` rain AUC = `0.281`) limits zero-shot pre-event precipitation transfer |

### 2.3 Empirical Ablation Verification (`scripts/run_ablations.py` on Catchment D)
1. **Full Proposed Network (Swin-T + Temp Attn + SAR + S2 + DEM + ERA5):** Hold-Out Seg IoU = **`0.0456`**, Recall = **`58.3%`**, Accuracy = **`47.5%`**.
2. **Ablation A — Without Sentinel-1 SAR (`VV/VH` Zeroed):** Hold-Out Seg IoU drops to **`0.0438`**, Recall drops to **`50.0%`** (`FNR` worsens `41.7% → 50.0%`).
3. **Ablation B — Static Early Observation (`T1` Repeated Only):** Hold-Out Seg IoU collapses **-94%** to **`0.0027`**, Recall drops to **`0.0%`** (`FNR = 100%`).
4. **Baseline 3D-CNN / U-Net:** Hold-Out Seg IoU = **`0.0000`**, Accuracy = **`52.5%`**.

### 2.4 Real Indian Kodagu 2018 Case Studies Verification (`test_india`)
* **Makkanduru (`10689` GT px):** Pre-Event Risk **`85.9%`**, Post-Verify **IoU vs GT = `0.2801`**, Scar **`59.32 ha`**, `0.399 km` OSM roads intersected.
* **Madikeri (`8550` GT px):** Pre-Event Risk **`64.6%`**, Post-Verify **IoU vs GT = `0.3747`**, Scar **`65.59 ha`**, `0.177 km` OSM roads intersected.
* **Hattihole (`7139` GT px):** Pre-Event Risk **`47.0%`**, Post-Verify **IoU vs GT = `0.2556`**, Scar **`50.35 ha`**, `0.004 km` OSM roads intersected.
* **Confirmed 0-Slide Mountain Controls:** Post-Verify Scar = **`0.00 ha`** (`South Forest`, Pre-Event **`48.7%` STABLE**), **`0.00 ha`** (`West Ridge`), **`1.55 ha`** (`Southeast Hills`).

---

## 3. Academic Literature References
* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, Vol. 30, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
