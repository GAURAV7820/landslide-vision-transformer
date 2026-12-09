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

1. **Dual-Horizon 5-Window Protocol (`11 x 5 x 256 x 256` Tensors across `334` Unique Real Patches):**
   - **Pre-Event Forecasting Path (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All 4 input frames precede `event_date` (`s2_dates < event_date` & `s1_dates < event_date`). Both the **Terrain-Gated Ensemble Risk Classifier** and **Pre-Event Spatial Susceptibility Decoder (`pre_decoder`)** operate strictly on this pre-event sequence (Holdout `T-1W` Acc `82.69%`, `ROC-AUC = 0.8636`) — zero post-event leakage.
   - **Post-Event Verification Path (`T5`, Windows `[0, 1, 3, 4]`):** Sharpens final failure boundary delineation (`IoU = 0.4136`, `Dice = 0.5852` on unseen East Kodagu Polygon GT) via `decoder` and intersects predicted zones with real **OpenStreetMap** geometries.
2. **Global + Indian Mountain Multi-Temporal Dataset (`Sen12Landslides` + Kodagu 2018 Polygon GT + Official GSI Uttarakhand 2018 + Open-Meteo ERA5 + Real OSM):**
   - **Training (`train`: `252` patches):** Catchment A (`Chimanimani`: 70), Catchment B (`Hiroshima`: 72), Catchment C (`Italy`: 70), Catchment D (`India_Kodagu_West`: 40 polygon-GT patches).
   - **Pre-Event Risk Calibration (`train_cls`: `24` patches):** Catchment E (`India_Uttarakhand_GSI_West`: 12 GSI slides + 12 stable controls).
   - **Unseen Indian Geographic Hold-Out (`test_holdout`: `52` patches):** `India_Kodagu_East_Holdout` (`28` Polygon-GT patches: 18 pos + 10 neg) + `India_Uttarakhand_GSI_East_Holdout` (`24` GSI patches: 12 pos + 12 neg).
3. **Cross-Regional Indian Landmark Case Studies (`test_india`: `6` Unique Kodagu Patches + `6` Representative Uttarakhand East Sites):**
   - Multi-temporal Sentinel-1 RTC + Sentinel-2 L2A + Copernicus DEM + ERA5 + Real OSM stacks fetched via **Microsoft Planetary Computer STAC API**:
     - **Kodagu 2018 Storm (`6` patches):** `Madikeri`, `Makkanduru`, `Hattihole` paired with `Landslide_polygons.shp` ground truth (`217` polygons) + `3` verified 0-slide controls.
     - **Uttarakhand GSI 2018 (`6` patches):** `Bageshwar`, `Chamoli`, `Pithoragarh` Official GSI 2018 GPS events + `3` verified 0-slide mountain controls.
4. **Architecture & Loss:**
   - **Hierarchical Multi-Temporal Swin Transformer (`LandslideSwinModel`):** ImageNet-1K Pretrained **Swin-Tiny** (`swin_t`) + multi-scale Residual Physics Pyramid (`SAR VV/VH`, `dVV/dVH`, `Slope`, `DEM`, `NDVI/dNDVI`, `NDWI/dNDWI`, plus within-patch spatial contrast ratios) + Cross-Temporal Q-K-V Attention Fusion + Terrain-Gated Multi-Expert Ensemble Classifier + Dual Segmentation Decoders (`pre_decoder`, `decoder`).
   - **Hard-FP Compound Loss (`CompoundLandslideLoss`):** Combines Focal Loss, Soft Dice Loss, Positive-Tile Hard-FP Suppression, and Negative-Tile Peak Suppression.

*(Scope Note: Downstream socio-economic valuation in ₹ Crores and human population/casualty modeling are scoped for the final deployment phase and excluded from this technical remote-sensing release.)*

---

## 📂 Repository Structure

```text
landslide-vision-transformer/
├── data/
│   └── processed/                  # Real (11 x 5 x 256 x 256) Multi-Temporal .npz tensors + Real OSM
│       ├── train/                  # Catchments A, B, C, D (Kodagu West) [252 patches]
│       ├── train_cls/              # Catchment E: India Uttarakhand GSI West [24 patches]
│       ├── test_holdout/           # Unseen East Kodagu Polygon GT (28) + Uttarakhand East GSI (24) [52 patches]
│       └── test_india/             # India_Kodagu_WesternGhats [6 unique showcase patches]
├── checkpoints/
│   ├── proposed_best.pth           # Trained Dual-Horizon Swin-T checkpoint (fp16 state)
│   └── baseline_best.pth           # Trained Dual-Horizon 3D-CNN / U-Net checkpoint
├── src/
│   ├── data_pipeline/
│   │   ├── download_sen12landslides.py # 5-window Sen12Landslides + ERA5 streaming ingestion
│   │   ├── download_india_real.py  # Kodagu 2018 + GSI Uttarakhand 2018 STAC + ERA5 + OSM ingestion
│   │   ├── preprocessing.py        # Domain-invariant standardization, NDVI, NDWI, TWI, Δ-trends
│   │   └── dataset.py              # Dataset loader, split_dual_horizon(), & predict_post_verification()
│   ├── models/
│   │   ├── baselines.py            # Multi-Temporal 3D-CNN / U-Net Baseline
│   │   ├── swin_encoder.py         # Pretrained Swin-T + Residual Physics Pyramid
│   │   ├── temporal_fusion.py      # Q-K-V Temporal Attention Fusion Module
│   │   ├── dual_head.py            # Terrain-Gated Ensemble Classifier & FPN Segmentation Decoder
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

### 1. Training Catchments (`252` Polygon-GT Patches: Chimanimani, Hiroshima, Italy, Kodagu West)
| Model | Pure Pre-Event Acc (`T-1W`) | Pre-Event ROC-AUC | Pre-Event F1 | Pre-Event FNR | Post-Verify Seg IoU (`T5`) | Post-Verify Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (3D-CNN / U-Net)** | 75.79% | 0.8700 | 0.7510 | 35.21% | 0.0000 | 0.0000 |
| **Proposed (Swin-T + Temp Attn)** | **96.03%** | **0.9971** | **0.9638** | **6.34%** | **0.3285** | **0.4945** |

### 2. Strict Unseen Indian Mountain Hold-Out (`52` Patches: East Kodagu Polygon GT + Uttarakhand GSI East)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin-T + Temp Attn) | Improvement |
| :--- | :---: | :---: | :---: |
| **Pre-Event Accuracy (`T-1W`)** | 57.69% | **82.69%** | **+43.3%** |
| **Pre-Event ROC-AUC (`T-1W`)** | 0.4106 | **0.8636** | **+110.3%** |
| **Precision / Recall / F1** | 59.09% / 86.67% / 0.7027 | **83.87% / 86.67% / 0.8525** | **+21.3% F1** |
| **Post-Event Seg IoU (`T5`)** | 0.0000 | **0.4136** | **+0.4136 (abs)** |
| **Post-Event Seg Dice (`T5`)** | 0.0000 | **0.5852** | **+0.5852 (abs)** |

### 3. Empirical Ablation Study (`test_holdout`: `52` Unseen Indian Patches)
| Configuration | Seg IoU (`T5`) | Recall (`T-1W`) | Accuracy (`T-1W`) | FNR |
| :--- | :---: | :---: | :---: | :---: |
| **1. Full Proposed (Swin-T + Temp Attn + SAR + S2 + DEM + ERA5)** | **0.4136** | **86.67%** | **82.69%** | **13.33%** |
| **2. Ablation A: Without Sentinel-1 SAR (VV/VH zeroed)** | 0.3435 | 0.00% | 42.31% | 100.00% |
| **3. Ablation B: Static Early Baseline (`T1` repeated)** | 0.0000 | 6.67% | 46.15% | 93.33% |
| **4. Baseline Reference (3D-CNN / U-Net)** | 0.0000 | 86.67% | 57.69% | 13.33% |

### 4. Real Indian Case Studies (`test_india`, `12` Sites: Kodagu 2018 + Uttarakhand GSI 2018)
* **Kodagu Landslides (Polygon GT):** `Makkanduru` (**76.1%** Risk, **IoU 0.4134**, Scar **64.80 ha**, `0.469 km` OSM roads); `Madikeri` (**53.1%** Risk, **IoU 0.5083**, Scar **66.91 ha**, `0.222 km` OSM roads); `Hattihole` (**20.3%** Pre-Event under dense overcast cloud, Post-Verify **IoU 0.3788**, Scar **47.68 ha**).
* **Uttarakhand GSI 2018 Slides (Pre-Event Risk + Visual Overlay):** `Chamoli` (**88.3%** Risk, **1.12 ha** scar), `Bageshwar` (**71.0%** Risk), `Pithoragarh` (**79.8%** Risk).
* **All 6 Verified 0-Slide Stable Controls (`6/6` STABLE `<50%`):** `South Forest` (**45.7%**, `0.00 ha`), `Southeast Hills` (**27.1%**, `0.42 ha`), `West Ridge` (**7.9%**, `0.00 ha`), `UK Control 00` (**45.7%**, `0.00 ha`), `UK Control 01` (**8.3%**, `0.00 ha`), `UK Control 02` (**7.9%**, `2.23 ha`).

---

## 📚 Key Academic References & Foundations

* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, pp. 5998–6008.
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
