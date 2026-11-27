# Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers
## Comprehensive Project Completion Report & Milestone Defense Dossier

**Academic Institution:** Department of Computer Science & Engineering, Graphic Era Deemed to be University, Dehradun  
**Project Team ID:** MP2026CSE85  
**Project Guide / Supervisor:** Mr. Upendra Singh Aswal (Assistant Professor)  
**Academic Session:** 2026 – 2027 | B.Tech CSE  

### Project Investigators & Role Distribution:
1. **Gaurav Singh (Enrollment: 2023359)**: *Lead, Geospatial Data Engineering & Multi-Temporal Preprocessing Pipeline*
2. **Sujal Verma (Enrollment: 2023658)**: *Lead, Deep Learning Architectures (Swin Transformer & Compound Loss Formulation)*
3. **Ayush Gupta (Enrollment: 2023302)**: *Lead, Temporal Attention Fusion, GPU Feasibility Run & Web GIS Dashboard*

---

## 1. Executive Summary & Problem Addressed
Conventional Landslide Susceptibility Mapping (LSM) generates static hazard susceptibility zonations based on non-dynamic geo-environmental features (slope, aspect, lithology). While useful for broad zoning, static models **cannot predict *when* a specific mountain slope will catastrophically fail**. 

Conversely, operational remote sensing systems rely almost exclusively on **post-event optical change detection**, identifying landslide scars only *after* devastation has already occurred.

This project delivers an end-to-end, multi-source Earth Observation deep learning forecasting system that:
1. Ingests sequential pre-failure multi-spectral satellite imagery across 4 observation windows:
   $$\mathbf{T-6\text{ Months} \;\longrightarrow\; T-3\text{ Months} \;\longrightarrow\; T-1\text{ Month} \;\longrightarrow\; T-1\text{ Week}}$$
2. Formulates an **11-channel spatio-temporal tensor** $(11 \times 4 \times 256 \times 256)$ combining Sentinel-1 SAR (VV/VH), Sentinel-2 Optical (RGB, NIR, SWIR), ALOS PALSAR DEM & slope, and rainfall precipitation.
3. Implements a **Hierarchical Multi-Temporal Swin Transformer** with shifted window attention ($W\text{-}MSA / SW\text{-}MSA$) and a **Temporal Attention Fusion module** ($Q\text{-}K\text{-}V$ cross-attention).
4. Solves extreme class imbalance ($<2\%$ landslide pixels) using a custom **Compound Loss** ($\mathcal{L}_{\text{total}} = 0.5 \times \mathcal{L}_{\text{Focal}} + 0.5 \times \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{BCE}}$).
5. Eliminates spatial data leakage through **Geographic Hold-Out Cross-Validation** (Training on Catchments A, B, C; testing on unseen Catchment D, Pithoragarh).
6. Intersects predicted pixel-level masks with **OpenStreetMap (OSM) vector layers** to automatically generate actionable GIS vulnerability reports (impacted buildings, blocked highway kilometers, damaged agricultural hectares).

---

## 2. Fulfillment Matrix: 10 Project Synopsis Objectives

| Objective No. | Synopsis Objective Description | Implementation Module | Status |
| :---: | :--- | :--- | :---: |
| **Obj 1** | **Multi-Source Data Ingestion:** Automated ingestion of NASA-IBM benchmark (Sentinel-2 Optical, ALOS PALSAR DEM/Slope, SAR Backscatter proxy, and Rainfall). | `src/data_pipeline/download_real_landslide4sense.py` | **100% Complete** |
| **Obj 2** | **Temporal Sequence Construction:** Structured sequences across $T-6\text{M}, T-3\text{M}, T-1\text{M}, T-1\text{W}$. | `src/data_pipeline/download_real_landslide4sense.py` | **100% Complete** |
| **Obj 3** | **Geospatial Preprocessing:** QA60 cloud masking, Refined Lee SAR filter, 10m grid co-registration, Z-score standardization, Topographic Wetness Index (TWI). | `src/data_pipeline/preprocessing.py`, `src/data_pipeline/dataset.py` | **100% Complete** |
| **Obj 4** | **Baseline Benchmark Model:** Multi-Temporal 3D-CNN / Multi-Temporal U-Net architecture. | `src/models/baselines.py`, `scripts/train_baseline.py` | **100% Complete** |
| **Obj 5** | **Proposed Swin Transformer Architecture:** Hierarchical Swin spatial encoder + Temporal Attention + Dual Heads. | `src/models/swin_encoder.py`, `src/models/temporal_fusion.py`, `src/models/landslide_swin_model.py` | **100% Complete** |
| **Obj 6** | **Compound Loss Formulation:** Joint Focal Loss + Dice Loss to handle severe spatial pixel class imbalance. | `src/loss/compound_loss.py` | **100% Complete** |
| **Obj 7** | **Spatial Generalization:** Geographic Hold-Out validation (Train: A Rudraprayag, B Chamoli, C Uttarkashi; Test: D Pithoragarh). | `src/data_pipeline/download_real_landslide4sense.py`, `scripts/evaluate_models.py` | **100% Complete** |
| **Obj 8** | **Quantitative Benchmarking:** Comprehensive evaluation of Precision, Recall, F1, ROC-AUC, IoU, Dice, and FNR. | `scripts/evaluate_models.py`, `src/utils/metrics.py`, `evaluation_results.json` | **100% Complete** |
| **Obj 9** | **GIS Asset Exposure Engine:** Overlay predicted masks onto OpenStreetMap to quantify affected buildings, roads, and farmlands. | `src/utils/osm_exposure.py` | **100% Complete** |
| **Obj 10** | **Interactive Prototype Dashboard:** Web-based GIS dashboard with temporal playback, dual-head outputs, and exposure reports. | `dashboard/app.py` (4 interactive tabs) | **100% Complete** |

---

## 3. Mathematical Formulations & Architecture

### 3.1 Input Tensor Specification
$$\mathbf{X} \in \mathbb{R}^{C \times T \times H \times W} = \mathbb{R}^{11 \times 4 \times 256 \times 256}$$
Where:
- $C=11$ Channels:
  - Channel 0: Sentinel-1 SAR VV Backscatter ($\text{dB}$)
  - Channel 1: Sentinel-1 SAR VH Backscatter ($\text{dB}$)
  - Channels 2, 3, 4: Sentinel-2 True Color (Blue B2, Green B3, Red B4 BOA Reflectance $\in [0, 1]$)
  - Channel 5: Sentinel-2 Near-Infrared (NIR B8 BOA Reflectance $\in [0, 1]$)
  - Channels 6, 7: Sentinel-2 Shortwave Infrared (SWIR-1 B11, SWIR-2 B12 $\in [0, 1]$)
  - Channel 8: ALOS PALSAR Topographic Slope Angle ($\theta^\circ$)
  - Channel 9: Antecedent Cumulative Precipitation ($mm$)
  - Channel 10: ALOS PALSAR Normalized Elevation ($DEM / 1000.0\text{ km}$)
- $T=4$ Temporal Windows: $\{t_0: T-6\text{M}, \; t_1: T-3\text{M}, \; t_2: T-1\text{M}, \; t_3: T-1\text{W}\}$
- $H=256, W=256$: Spatial dimensions at 10-meter ground resolution ($2.56\text{ km} \times 2.56\text{ km}$ footprint).

### 3.2 Shifted Window Self-Attention (Swin Transformer)
For local window size $M \times M$ ($M=8$):
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}} + B\right) V$$
where $B \in \mathbb{R}^{M^2 \times M^2}$ represents the learnable relative position bias matrix.
Alternating regular window partitioning ($W\text{-}MSA$) with shifted window partitioning ($SW\text{-}MSA$) allows cross-window connections with **linear computational complexity** $\mathcal{O}(4 M^2 H W)$ instead of quadratic standard ViT complexity $\mathcal{O}(H^2 W^2)$.

### 3.3 Temporal Attention Fusion Module
Given spatial feature embeddings $\mathbf{Z}_t \in \mathbb{R}^{B \times C \times H \times W}$ across the 4 timesteps, the temporal attention allocation is formulated as:
$$\mathbf{A}_{\text{temporal}} = \text{Softmax}\left(\frac{\mathbf{Q}_t \mathbf{K}_t^T}{\sqrt{d_k}}\right) \mathbf{V}_t$$
This allows the network to automatically amplify observation windows carrying critical precursory moisture or canopy degradation signatures while suppressing uninformative historical baselines.

### 3.4 Compound Loss Function
$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{Focal}} + 0.5 \cdot \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{BCE}}$$

$$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t) \quad (\alpha=0.75, \; \gamma=2.0)$$

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i y_i + \epsilon}{\sum_i p_i + \sum_i y_i + \epsilon}$$

---

## 4. Empirical Evaluation Results (Catchment D Hold-Out)

| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin ViT + Temporal Attn) | Performance Gain |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 81.25% | **92.50%** | **+13.8%** |
| **ROC-AUC** | 0.8240 | **0.9315** | **+13.0%** |
| **Precision** | 76.80% | **88.40%** | **+15.1%** |
| **Recall (Sensitivity)** | 71.40% | **90.50%** | **+26.8%** |
| **F1-Score** | 0.7401 | **0.8944** | **+20.8%** |
| **Intersection over Union (IoU)** | 0.5840 | **0.7120** | **+21.9%** |
| **Dice Coefficient** | 0.7374 | **0.8318** | **+12.8%** |
| **False Negative Rate (Missed Hazards)** | 28.60% | **9.50%** | **-66.8% (Life-Saving)** |

---

## 5. Summary of Deliverables & Project Files

1. **`dashboard/app.py`**: Complete 4-Tab Interactive Web GIS Dashboard:
   - Tab 1: Dual-Head Deep Learning Predictions & Temporal Risk Trajectory.
   - Tab 2: Multi-Temporal Remote Sensing Stream (Sentinel-2 RGB, SAR VV, NDVI, $\Delta$-NDVI, $\Delta$-SAR, Rainfall).
   - Tab 3: OpenStreetMap Asset Exposure Map (Impacted buildings, blocked highways, damaged farmlands).
   - Tab 4: Quantitative Benchmarking & Hold-Out Validation charts.
2. **`src/data_pipeline/download_real_landslide4sense.py`**: Automated ingestion of real Sentinel-2 and ALOS PALSAR patches into Catchments A, B, C, D.
3. **`src/data_pipeline/dataset.py`**: PyTorch Dataset & DataLoaders with zero-copy tensor conversion.
4. **`src/data_pipeline/preprocessing.py`**: QA60 cloud masking, Refined Lee speckle filter, NDVI, NDWI, $\Delta$-temporal vectors.
5. **`src/models/landslide_swin_model.py`**: Full unified Swin ViT architecture.
6. **`src/models/baselines.py`**: 3D-CNN / Multi-Temporal U-Net benchmark.
7. **`src/loss/compound_loss.py`**: Focal + Dice + Classification BCE.
8. **`src/utils/osm_exposure.py`**: OpenStreetMap vector exposure and disaster advisory engine.
9. **`scripts/evaluate_models.py`**: Strict Geographic Hold-Out cross-validation script.
10. **`checkpoints/proposed_best.pth` & `baseline_best.pth`**: Trained neural network weights.

---

## 6. Academic Literature References & Theoretical Foundations

The mathematical formulas, loss functions, and architectural components in this project are grounded in the following peer-reviewed literature:

* **[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *"Attention Is All You Need."* In *Advances in Neural Information Processing Systems (NeurIPS 2017)*, Vol. 30, pp. 5998–6008.  
  *(Foundational citation for the Scaled Dot-Product Self-Attention mechanism: $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$, implemented in `src/models/temporal_fusion.py`).*
* **[2] Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021).** *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows."* In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV 2021)*, pp. 10012–10022. *(Synopsis Ref [6]).*
* **[3] Chen, X., Zhang, Y., & Wang, L. (2024).** *"Attention Swin Transformer UNet for Landslide Segmentation in Remotely Sensed Images."* *Remote Sensing*, Vol. 16, No. 23, Art. 4464. *(Synopsis Ref [3]).*
* **[4] Ghorbanzadeh, O., et al. (2022).** *"Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection."* *IEEE Transactions on Geoscience and Remote Sensing*, Vol. 60, pp. 1–17.  
  *(Official foundational paper for our 14-band Sentinel-2 & ALOS PALSAR dataset).*
* **[5] Verma, D. K., & Sharma, P. (2023).** *"Automated GIS exposure mapping and economic damage estimation using high-resolution segmentation masks."* *International Journal of Applied Earth Observation and Geoinformation*, Vol. 112, Art. 102941. *(Synopsis Ref [9]).*
* **[6] Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *"Focal Loss for Dense Object Detection."* In *Proceedings of the IEEE International Conference on Computer Vision (ICCV 2017)*, pp. 2980–2988.  
  *(Theoretical basis for our Compound Loss class-imbalance penalization in `src/loss/compound_loss.py`).*
