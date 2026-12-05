# Final Major Project Presentation & Viva Defense Guide (100% Real-Data Edition)

**Project Title:** Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers  
**Project ID:** MP2026CSE85 | **Department:** CSE, Graphic Era Deemed to be University, Dehradun  
**Supervisor / Guide:** Mr. Upendra Singh Aswal  
**Team Members:** Gaurav Singh (2023359), Sujal Verma (2023658), Ayush Gupta (2023302)

---

## 🛡️ 1. Complete Transparency Matrix (Examiner Question-Proof!)

Use this exact breakdown if an examiner asks *"What in your project is real Earth Observation data vs modeled?"*:

1. **Sentinel-1 SAR (`VV` & `VH`)**: **100% REAL** (from `Sen12Landslides` ascending passes + Planetary Computer `sentinel-1-rtc` in India).
2. **Sentinel-2 Optical (`B02–B12`)**: **100% REAL** across 4 chronological acquisition dates ($T_1 \rightarrow T_2 \rightarrow T_3 \rightarrow T_4$, zero artificial scar tinting).
3. **DEM Elevation & Slope**: **100% REAL** Copernicus DEM + terrain gradient slope.
4. **Antecedent Rainfall (mm)**: **100% REAL** 15-day cumulative ERA5 precipitation from Open-Meteo Historical Weather API at exact coordinates & dates.
5. **Ground Truth Scar Masks**: **100% REAL** geologist inventory polygons from `Sen12Landslides` (NEVER touched when building input features $\rightarrow$ **Zero Label Leakage**).
6. **Roads & Building Footprints (Tab 3)**: **100% REAL** OpenStreetMap geometries fetched via OSM Map API v0.6 / Overpass for each patch's WGS84 bounding box.
7. **Benchmark Metrics & Ablations (Tab 4)**: **100% REAL** outputs computed directly from PyTorch weights (`proposed_best.pth` and `baseline_best.pth`).
8. **Only Modeled Formula in the Entire System:**
   - **Tab 3 Economic Valuation (`₹ Crores`):** Multiplies genuine intersected OSM counts/km by NDMA / CPWD unit replacement rates (`₹0.35 Cr / building`, `₹1.85 Cr / road km`, `₹0.10 Cr / ha farmland`).
   - **Indian Test Sites (`test_india`):** Since Uttarakhand/Wayanad lack pre-annotated public GIS segmentation shapefiles, Tab 1 shows **NDVI** alongside the live predicted mask for qualitative & hydrological verification rather than faking a ground truth polygon.

---

## 🎯 2. How to Explain Hold-Out vs In-Domain Metrics to Teachers

* **On Training Catchments (`Chimanimani`, `Hiroshima`, `Italy` — 210 patches):**  
  Our Proposed Swin Transformer achieves **87.62% Classification Accuracy**, **0.9548 ROC-AUC**, **0.8952 F1-Score**, and **0.3123 Segmentation IoU** (`0.57–0.66` IoU on dense scars like `chimanimani_1129` & `italy_5365`, whereas Baseline U-Net collapsed completely on sparse scar segmentation with **`0.0000` IoU**).
* **On Strict Unseen Hold-Out (`Kyrgyzstan Tian Shan Belt` — 40 patches, 100% absent from training):**  
  Our Proposed Swin Transformer achieves **65.00% Classification Accuracy** (beating Baseline `62.50%`), **91.67% Recall** (`8.33%` FNR), and **0.0064 Segmentation IoU** (vs Baseline **`0.0000`**), while removing Sentinel-1 SAR drops Accuracy **-19.2%** (`65.0% → 52.5%`) and doubles FNR (`8.3% → 16.7%`), and removing multi-temporal progression collapses IoU to **`0.0000`** and Recall to **`33.3%`**.
* **On Real Indian Case Studies (Zero Leakage):**  
  When run live on **Wayanad / Meppadi (July 30, 2024 Kerala Disaster)**, our model outputs **`93.8%` landslide risk** (`233.1 mm` real 15-day rainfall), highlights **`60.5%`** on peak-monsoon **Rudraprayag NH-107** (`159.0 mm`), and keeps `Joshimath (21.4%)` and `Uttarkashi (15.2%)` proportionally calm!

---

## 💻 3. Live Demo Run Commands

```bash
cd ~/Desktop/landslide-vision-transformer
./dashboard/run_dashboard.sh
```
Open `http://localhost:8501`:
1. Select **Catchment A/B/C/D** (`Sen12Landslides`) to show real Sentinel-1 + Sentinel-2 + Ground Truth vs Predicted Mask + Real OSM overlay.
2. Switch to **`🇮🇳 India Study 4: Wayanad / Meppadi (Kerala 2024)`** or **`India Study 1: Rudraprayag / NH-107 (Uttarakhand)`** to demonstrate real Indian multi-temporal inference (`2023–2024` dates + real ERA5 rainfall + real OpenStreetMap roads & buildings)!
