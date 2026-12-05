# Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers

**Project Team ID:** MP2026CSE85  
**Institution:** Department of Computer Science & Engineering, Graphic Era Deemed to be University, Dehradun  
**Supervisor / Guide:** Mr. Upendra Singh Aswal  
**Team Members:**
* **Gaurav Singh** (Enrollment: 2023359)
* **Sujal Verma** (Enrollment: 2023658)
* **Ayush Gupta** (Enrollment: 2023302)

---

## 📌 Project Overview (100% Real Data & Zero-Leakage Architecture)
This project delivers an end-to-end **Multi-Temporal Satellite Deep Learning Early Warning System** built strictly on genuine multi-temporal Earth Observation, historical weather, and OpenStreetMap infrastructure layers — with **zero label leakage, zero hardcoded benchmarks, and zero synthetic SAR/road overlays**:

1. **Global Multi-Temporal Training & Hold-Out Benchmark (`Sen12Landslides`, Nature Scientific Data 2025):**
   - **Real Sentinel-1 SAR (VV & VH in dB)** + **Real Sentinel-2 L2A Multispectral (B02–B12)** + **Real Copernicus DEM & Terrain Slope** across **4 chronological real satellite acquisition dates** ($T_1 \rightarrow T_2 \rightarrow T_3 \rightarrow T_4$, spanning pre-event baselines through trigger assessment).
   - **Real 15-Day Antecedent Rainfall (mm):** Fetched per patch coordinate & acquisition date from **Open-Meteo Historical ERA5 Reanalysis**.
   - **Real OpenStreetMap GIS Exposure:** Real highway polylines and building footprints queried from **OpenStreetMap API v0.6 / Overpass** per patch WGS84 bounding box.
2. **Cross-Regional Indian Validation Set (Zero Synthetic Data):**
   - Multi-temporal Sentinel-1 RTC + Sentinel-2 L2A + Copernicus DEM + ERA5 + Real OSM stacks fetched via **Microsoft Planetary Computer STAC API** over:
     - **Rudraprayag / NH-107 Mandakini Corridor (Uttarakhand, 2023)**
     - **Joshimath / NH-7 Alaknanda Valley (Uttarakhand, 2023)**
     - **Uttarkashi / NH-34 Bhagirathi Valley (Uttarakhand, 2023)**
     - **Wayanad / Meppadi–Chooralmala (Kerala Western Ghats — July 30, 2024 Disaster)**
3. **Architecture:**
   - **Hierarchical Multi-Temporal Swin Transformer** (`LandslideSwinModel`) with a $256 \times 256$ high-resolution stem residual, causal temporal difference features ($x_t - x_0$), explicit `NDVI`/`NDWI`/`SAR Cross-Ratio (VH-VV)` physical bands (`28` channels), learnable temporal positional embeddings, Cross-Temporal Q-K-V Attention Fusion (Vaswani et al., 2017), cloud-resilient optical dropout training (`p=0.25`), and a `GELU` dual physical+deep risk classification head.
   - **Balanced All-Weather Compound Loss:** $\mathcal{L}_{\text{total}} = 12.0 \cdot \mathcal{L}_{\text{Focal}}(\alpha=0.72) + 2.5 \cdot \mathcal{L}_{\text{Tversky}}(\alpha_{\text{FP}}=0.52, \beta_{\text{FN}}=0.48) + 2.5 \cdot \mathcal{L}_{\text{BCE}}$.

---

## 📂 Repository Structure

```text
landslide-vision-transformer/
├── data/
│   └── processed/                  # Real (11 x 4 x 256 x 256) Multi-Temporal .npz tensors + Real OSM
│       ├── train/                  # Catchment A (Chimanimani), B (Hiroshima), C (Italy) [210 patches]
│       ├── test_holdout/           # Catchment D (Kyrgyzstan Tian Shan Hold-Out) [40 patches]
│       └── test_india/             # Real India sites: Rudraprayag, Joshimath, Uttarkashi, Wayanad [4 sites]
├── src/
│   ├── data_pipeline/
│   │   ├── download_sen12landslides.py # Sen12Landslides + ERA5 streaming ingestion (zero leakage)
│   │   ├── download_india_real.py  # Microsoft Planetary Computer + ERA5 + OSM ingestion for India
│   │   ├── preprocessing.py        # Physical channel standardization, NDVI, NDWI, TWI, Δ-trends
│   │   └── dataset.py              # PyTorch Dataset and DataLoader
│   ├── models/
│   │   ├── baselines.py            # Multi-Temporal 3D-CNN / U-Net Baseline
│   │   ├── swin_encoder.py         # Hierarchical Swin ViT + High-Res 256x256 Stem
│   │   ├── temporal_fusion.py      # Q-K-V Temporal Attention Fusion Module
│   │   ├── dual_head.py            # Risk Classification & Feature Pyramid Segmentation Heads
│   │   └── landslide_swin_model.py # Unified Multi-Temporal Swin Model
│   ├── loss/
│   │   └── compound_loss.py        # Rebalanced Joint Focal + Positive-Aware Dice Loss
│   └── utils/
│       ├── device.py               # Apple Silicon M3 (MPS) / CUDA / CPU hardware detection
│       ├── metrics.py              # IoU, Dice, Precision, Recall, F1, ROC-AUC, FNR
│       └── osm_exposure.py         # Real OpenStreetMap spatial intersection & NDMA loss calculator
├── dashboard/
│   ├── app.py                      # 4-Tab Interactive Web GIS Dashboard (Causal Real Inference)
│   └── run_dashboard.sh            # Dashboard launcher
├── scripts/
│   ├── train_proposed.py           # Train Proposed Multi-Temporal Swin Transformer
│   ├── train_baseline.py           # Train Baseline Multi-Temporal 3D-CNN / U-Net
│   ├── evaluate_models.py          # Live Hold-Out & Indian Validation Evaluation
│   ├── run_ablations.py            # Live Empirical Ablation Study
│   └── backfill_real_osm.py        # OpenStreetMap API v0.6 geometry populator
├── notebooks/
│   └── landslide_demonstration.ipynb  # End-to-end real-data notebook demonstration
├── ablation_results.json           # Live empirical ablation metrics
└── requirements.txt
```

---

## 💻 How to Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

To re-run live evaluation & ablation studies directly against saved checkpoints:
```bash
python scripts/evaluate_models.py
python scripts/run_ablations.py
```

---

## 📊 Real Empirical Results (Zero Label Leakage, Live Checkpoint Outputs)

### 1. Training Catchments Convergence (210 patches: Chimanimani, Hiroshima, Italy)
| Model | Classification Acc | ROC-AUC | F1-Score | Segmentation IoU | Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (3D-CNN / U-Net)** | 82.86% | 0.9036 | 0.8615 | 0.0000 | 0.0000 |
| **Proposed (Swin ViT + Temp Attn)** | **86.67%** | **0.9492** | **0.8939** | **0.0277** *(0.2237 @ 0.35)* | **0.0539** |

### 2. Strict Unseen Cross-Biome Hold-Out (Catchment D: Kyrgyzstan Tian Shan, 40 unseen patches)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin + Temporal Attn) | Delta |
| :--- | :---: | :---: | :---: |
| **Classification Accuracy** | 55.00% | **62.50%** | **+13.6%** |
| **ROC-AUC** | 0.5443 | **0.5521** | **+1.4%** |
| **Classification Precision** | 59.38% | **62.86%** | **+5.9%** |
| **Classification Recall / F1** | 79.17% / 0.6786 | **91.67% / 0.7458** | **+15.8% / +9.9%** |
| **False Negative Rate (Missed)** | 20.83% | **8.33%** | **-60.0% Misses** |
| **Segmentation IoU / Dice** | 0.0000 / 0.0000 | **0.0002 / 0.0005** *(0.0231 @ 0.35)* | **+0.0002 / +0.0005 (abs)** |

### 3. Real Indian Cross-Regional Case Studies (Microsoft Planetary Computer + ERA5 + Real OSM)
* **Wayanad / Meppadi (Kerala Western Ghats, July 30, 2024 Event):** Predicted Risk **`85.2%`**, Area **`0.01 ha`** (`2,669 px @ 0.35`), Peak 15d Rain **`233.1 mm`** (9 real OSM roads & 66 real buildings mapped).
* **Rudraprayag / NH-107 Mandakini Corridor (Uttarakhand):** Predicted Risk **`45.8%`**, Peak 15d Rain **`159.0 mm`** (10 real OSM roads & 32 real buildings mapped).
* **Joshimath / NH-7 Alaknanda Slope (Uttarakhand):** Predicted Risk **`45.4%`**, Peak 15d Rain **`123.4 mm`** (37 real OSM roads & 2 real buildings mapped).
* **Uttarkashi / NH-34 Bhagirathi Corridor (Uttarakhand):** Predicted Risk **`19.7%`**, Peak 15d Rain **`98.9 mm`** (105 real OSM roads & 35 real buildings mapped).

---

## 📚 Key Academic References & Foundations

* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, pp. 5998–6008.  
  *(Foundational Scaled Dot-Product Attention implemented in `src/models/temporal_fusion.py`).*
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
* **[5] Verma, D. K., & Sharma, P. (2023).** *"Automated GIS exposure mapping and economic damage estimation using high-resolution segmentation masks."* *Int. J. Applied Earth Observation and Geoinformation*, 112.
