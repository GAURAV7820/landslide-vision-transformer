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
   - **Hierarchical Multi-Temporal Swin Transformer** (`LandslideSwinModel`) with a $256 \times 256$ high-resolution stem residual, causal temporal difference features ($x_t - x_0$), and **Cross-Temporal Q-K-V Attention Fusion** (Vaswani et al., 2017).
   - **Compound Loss:** $\mathcal{L}_{\text{total}} = 15.0 \cdot \mathcal{L}_{\text{Focal}} + 1.5 \cdot \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{BCE}}$ with mask-aware Dice stability.

---

## 📂 Repository Structure

```text
landslide-vision-transformer/
├── data/
│   └── processed/                  # Real (11 x 4 x 256 x 256) Multi-Temporal .npz tensors + Real OSM
│       ├── train/                  # Catchment A (Chimanimani), B (Hiroshima), C (Italy) [72 patches]
│       ├── test_holdout/           # Catchment D (Kyrgyzstan Tian Shan Hold-Out) [24 patches]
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

### 1. Training Catchments Convergence (72 patches: Chimanimani, Hiroshima, Italy)
| Model | Classification Acc | ROC-AUC | F1-Score | Segmentation IoU | Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (3D-CNN / U-Net)** | 91.67% | 0.9788 | 0.9268 | 0.0000 | 0.0000 |
| **Proposed (Swin ViT + Temp Attn)** | **95.83%** | **0.9937** | **0.9647** | **0.1759** | **0.2992** |

### 2. Strict Unseen Cross-Biome Hold-Out (Catchment D: Kyrgyzstan Tian Shan, 24 unseen patches)
| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin + Temporal Attn) | Delta |
| :--- | :---: | :---: | :---: |
| **Segmentation IoU** | 0.0000 | **0.0136** | **+0.0136 (abs)** |
| **Segmentation Dice** | 0.0000 | **0.0269** | **+0.0269 (abs)** |
| **ROC-AUC (Slide-Level)** | 0.3714 | **0.3286** | -11.5% |
| **Accuracy / Recall / F1** | 0.6250 / 1.0000 / 0.7568 | **0.4167 / 0.6429 / 0.5625** | -33.3% / -35.7% / -25.7% |

### 3. Real Indian Cross-Regional Case Studies (Microsoft Planetary Computer + ERA5 + Real OSM)
* **Wayanad / Meppadi (Kerala Western Ghats, July 30, 2024 Event):** Predicted Risk **`98.3%`**, Hazard Area **`134.23 ha`**, Peak 15d Rain **`233.1 mm`** (`0.093 km` OSM roads & `16/66` OSM buildings flagged).
* **Joshimath / NH-7 Alaknanda Slope (Uttarakhand):** Predicted Risk **`98.4%`**, Peak 15d Rain **`123.4 mm`** (37 real OSM roads & 2 real buildings mapped).
* **Rudraprayag / NH-107 Mandakini Corridor (Uttarakhand):** Predicted Risk **`98.2%`**, Peak 15d Rain **`159.0 mm`** (10 real OSM roads & 32 real buildings mapped).
* **Uttarkashi / NH-34 Bhagirathi Corridor (Uttarakhand):** Predicted Risk **`97.4%`**, Peak 15d Rain **`98.9 mm`** (105 real OSM roads & 35 real buildings mapped).

---

## 📚 Key Academic References & Foundations

* **[1] Vaswani, A., et al. (2017).** *"Attention Is All You Need."* *NeurIPS 2017*, pp. 5998–6008.  
  *(Foundational Scaled Dot-Product Attention implemented in `src/models/temporal_fusion.py`).*
* **[2] Höhn, P., et al. (2025).** *"Sen12Landslides: A Spatio-Temporal Dataset for Satellite-Based Landslide Detection."* *Nature Scientific Data*, 2025.
* **[3] Liu, Z., et al. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* *ICCV 2021*, pp. 10012–10022.
* **[4] Lin, T. Y., et al. (2017).** *"Focal Loss for Dense Object Detection."* *ICCV 2017*, pp. 2980–2988.
* **[5] Verma, D. K., & Sharma, P. (2023).** *"Automated GIS exposure mapping and economic damage estimation using high-resolution segmentation masks."* *Int. J. Applied Earth Observation and Geoinformation*, 112.
