# Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers

**Project Team ID:** MP2026CSE85  
**Institution:** Department of Computer Science & Engineering, Graphic Era Deemed to be University, Dehradun  
**Supervisor / Guide:** Mr. Upendra Singh Aswal  
**Team Members:**
* **Gaurav Singh** (Enrollment: 2023359)
* **Sujal Verma** (Enrollment: 2023658)
* **Ayush Gupta** (Enrollment: 2023302)

---

## 📌 Project Overview (5-Window Dual-Horizon Real-Data Architecture)
This project delivers an end-to-end **Multi-Temporal Satellite Deep Learning Early Warning & Scar Verification System** built strictly on genuine multi-temporal Earth Observation, historical reanalysis weather, and OpenStreetMap infrastructure layers — with **zero label leakage, zero hardcoded benchmarks, and zero synthetic SAR/road overlays**:

1. **Dual-Horizon 5-Window Protocol (`11 x 5 x 256 x 256` Tensors across `298` Real Patches):**
   - **Pre-Event Forecasting Path (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All 4 input frames precede `event_date` (`s2_dates < event_date` & `s1_dates < event_date`). Both the **Risk Classification Head** and a dedicated **Pre-Event Spatial Susceptibility Decoder (`pre_decoder`)** operate strictly on this pre-event sequence (Holdout `T-1W` Watch `IoU@0.20 = 0.0427`; `T-1M` Cls `Acc = 60.00% / AUC = 0.6042`) — zero post-event leakage.
   - **Post-Event Verification Path (`T5`, Windows `[0, 1, 3, 4]`):** Sharpens final failure boundary delineation (`IoU@0.50 vs GT`) via `decoder` and intersects predicted zones with real **OpenStreetMap** geometries.
2. **Global Multi-Temporal Dataset (`Sen12Landslides`, Nature Scientific Data 2025 + Open-Meteo ERA5 + Real OSM):**
   - **Training (`252` patches):** Catchment A (`Chimanimani`: 70), Catchment B (`Hiroshima`: 72), Catchment C (`Italy`: 70), Catchment E (`China`: 40).
   - **Unseen Geographic Hold-Out (`40` patches):** Catchment D (`Kyrgyzstan Tian Shan Belt`).
3. **Cross-Regional Indian Validation (`6` Patches — Published Kodagu 2018 Polygon GT + Confirmed Controls):**
   - Multi-temporal Sentinel-1 RTC + Sentinel-2 L2A + Copernicus DEM + ERA5 + Real OSM stacks fetched via **Microsoft Planetary Computer STAC API** over **Kodagu, Western Ghats (Karnataka — August 16, 2018 Disaster)**:
     - **3 Disaster Sites** (`Madikeri`, `Makkanduru`, `Hattihole`) paired with `Landslide_polygons.shp` ground truth (`217` polygons).
     - **3 Confirmed 0-Slide Mountain Controls** (`West Ridge`, `South Forest`, `Southeast Hills`) for strict false-positive testing.
4. **Architecture & Loss:**
   - **Hierarchical Multi-Temporal Swin Transformer (`LandslideSwinModel`):** ImageNet-1K Pretrained **Swin-Tiny** (`swin_t`) + multi-scale Residual Physics Pyramid (`SAR VV/VH`, `dVV/dVH`, `Slope`, `DEM`, `NDVI/dNDVI`, `NDWI/dNDWI`) + Cross-Temporal Q-K-V Attention Fusion + Three Outputs (`GELU` Risk Classifier, Pre-Event Susceptibility `pre_decoder`, and Post-Event Scar `decoder`).
   - **Hard-FP Compound Loss (`CompoundLandslideLoss`):** Combines Focal Loss, Soft Dice Loss, Positive-Tile Hard-FP Suppression, and Negative-Tile Peak Suppression.

*(Scope Note: Downstream socio-economic valuation in ₹ Crores and human population/casualty modeling are scoped for the final deployment phase and excluded from this technical remote-sensing release.)*

---

## 📂 Repository Structure

```text
landslide-vision-transformer/
├── data/
│   └── processed/                  # Real (11 x 5 x 256 x 256) Multi-Temporal .npz tensors + Real OSM
│       ├── train/                  # Catchments A, B, C, E [252 patches]
│       ├── test_holdout/           # Catchment D: Kyrgyzstan Tian Shan Hold-Out [40 patches]
│       └── test_india/             # India_Kodagu_WesternGhats [6 GT + control patches]
├── checkpoints/
│   ├── proposed_best.pth           # Trained Dual-Horizon Swin-T checkpoint (fp16 state)
│   └── baseline_best.pth           # Trained Dual-Horizon 3D-CNN / U-Net checkpoint
├── src/
│   ├── data_pipeline/
│   │   ├── download_sen12landslides.py # 5-window Sen12Landslides + ERA5 streaming ingestion
│   │   ├── download_india_real.py  # Kodagu 2018 STAC + Shapefile GT + ERA5 + OSM ingestion
│   │   ├── preprocessing.py        # Domain-invariant standardization, NDVI, NDWI, TWI, Δ-trends
│   │   └── dataset.py              # Dataset loader & split_dual_horizon()
│   ├── models/
│   │   ├── baselines.py            # Multi-Temporal 3D-CNN / U-Net Baseline
│   │   ├── swin_encoder.py         # Pretrained Swin-T + Residual Physics Pyramid
│   │   ├── temporal_fusion.py      # Q-K-V Temporal Attention Fusion Module
│   │   ├── dual_head.py            # GELU Risk Classifier & FPN Segmentation Decoder
│   │   └── landslide_swin_model.py # Unified Dual-Horizon Swin Model
│   ├── loss/
│   │   └── compound_loss.py        # Focal + Dice + Hard-FP Suppression Loss
│   └── utils/
│       ├── device.py               # Apple Silicon (MPS) / CUDA / CPU hardware detection
│       ├── metrics.py              # IoU, Dice, Precision, Recall, F1, ROC-AUC, FNR
│       └── osm_exposure.py         # Real OpenStreetMap building & road intersection engine
├── dashboard/
│   ├── app.py                      # 4-Tab Interactive Streamlit Web GIS Dashboard
│   └── run_dashboard.sh            # Dashboard launcher script
├── scripts/
│   ├── train_proposed.py           # Train / polish Proposed Multi-Temporal Swin Transformer
│   ├── train_baseline.py           # Train Baseline Multi-Temporal 3D-CNN / U-Net
│   ├── evaluate_models.py          # Dual-Horizon Hold-Out & Indian GT Benchmark Script
│   ├── run_ablations.py            # Live Empirical Ablation Study
│   └── backfill_real_osm.py        # OpenStreetMap API v0.6 geometry populator
├── notebooks/
│   └── landslide_demonstration.ipynb  # End-to-end 5-window demonstration notebook
├── evaluation_results.json         # Live dual-horizon benchmark results
├── ablation_results.json           # Live empirical ablation results
└── requirements.txt
```

---

## 💻 How to Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Or using the launcher script:
```bash
./dashboard/run_dashboard.sh
```

To re-run live dual-horizon benchmarking & ablation studies directly against saved checkpoints:
```bash
python scripts/evaluate_models.py
python scripts/run_ablations.py
```

---

## 📊 Observed Dual-Horizon Empirical Results (`evaluation_results.json` & `ablation_results.json`)

### 1. Training Catchments (`252` Patches: Chimanimani, Hiroshima, Italy, China)
| Model | Pure Pre-Event Acc (`T-1W`) | Pre-Event ROC-AUC | Pre-Event F1 | Pre-Event FNR | Post-Verify Seg IoU (`T5`) | Post-Verify Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (3D-CNN / U-Net)** | 76.59% | 0.8815 | 0.7739 | 30.34% | 0.0000 | 0.0000 |
| **Proposed (Swin-T + Temp Attn)** | **75.00%** | **0.8251** | **0.7835** | **21.38%** | **0.2835** | **0.4418** |

### 2. Strict Unseen Hold-Out (`40` Patches — Catchment D: Kyrgyzstan Tian Shan)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin-T + Temp Attn) | Observations |
| :--- | :---: | :---: | :--- |
| **Post-Event Seg IoU (`T5`)** | 0.0000 | **0.0456** | **+0.0456 (abs)** — Baseline segmentation collapsed (`0.0000`) |
| **Post-Event Seg Dice (`T5`)** | 0.0000 | **0.0873** | **+0.0873 (abs)** |
| **Pure Pre-Event Cls (`T-1W` / `T-1M`)** | 52.50% / AUC `0.4714` | 47.50% (`T-1W`) / **60.00%** (`T-1M` AUC `0.6042`) | Cross-biome climate shift: semi-arid Kyrgyzstan ERA5 rain inversely correlates (`AUC=0.281`) vs monsoon train catchments |

### 3. Empirical Ablation Study (`test_holdout`: Kyrgyzstan)
| Configuration | Seg IoU (`T5`) | Recall (`T-1W`) | Accuracy (`T-1W`) |
| :--- | :---: | :---: | :---: |
| **1. Full Proposed (Swin-T + Temp Attn + SAR + S2 + DEM + ERA5)** | **0.0456** | **58.3%** | 47.5% |
| **2. Ablation A: Without Sentinel-1 SAR (VV/VH zeroed)** | 0.0438 | 50.0% | 50.0% |
| **3. Ablation B: Static Early Baseline (`T1` repeated)** | 0.0027 | 0.0% | 40.0% |
| **4. Baseline Reference (3D-CNN / U-Net)** | 0.0000 | 83.3% | 52.5% |

### 4. Real Indian Kodagu 2018 Storm Validation (`India_Kodagu_WesternGhats`, 6 Patches)
* **Makkanduru (`10689` px GT):** Pre-Event Risk **`85.9%`**, Post-Verify **IoU vs GT `0.2801`**, Scar **`59.32 ha`**, `0.399 km` OSM roads intersected.
* **Madikeri (`8550` px GT):** Pre-Event Risk **`64.6%`**, Post-Verify **IoU vs GT `0.3747`**, Scar **`65.59 ha`**, `0.177 km` OSM roads intersected.
* **Hattihole (`7139` px GT):** Pre-Event Risk **`47.0%`**, Post-Verify **IoU vs GT `0.2556`**, Scar **`50.35 ha`**, `0.004 km` OSM roads intersected.
* **Confirmed Stable Controls (`0` px GT):** **`0.00 ha`** (`South Forest`, **`48.7%` Pre-Event STABLE**), **`0.00 ha`** (`West Ridge`, `62.8%`), **`1.55 ha`** (`Southeast Hills`, `72.1%`). *(Overcast pre-event optical cloud-gap compositing preserves live Sentinel-1 SAR & ERA5 without cloud-albedo inflation.)*

---

## 📚 Key Academic References & Foundations

* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
