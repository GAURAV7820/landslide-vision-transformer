# Final Major Project Presentation & Viva Defense Guide (5-Window Dual-Horizon Real-Data Edition)

**Project Title:** Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers  
**Project ID:** MP2026CSE85 | **Department:** CSE, Graphic Era Deemed to be University, Dehradun  
**Supervisor / Guide:** Mr. Upendra Singh Aswal  
**Team Members:** Gaurav Singh (2023359), Sujal Verma (2023658), Ayush Gupta (2023302)

---

## 🛡️ 1. Complete Transparency Matrix (Examiner Question-Proof!)

1. **Dual-Horizon Temporal Separation (`100% Zero Leakage`):**
   - **Prediction (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All 4 windows are acquired **strictly before** the event date (`40/40 Chimanimani`, `40/40 Hiroshima`, `40/40 Italy`, `3/3 Kodagu` GT). Risk probabilities come exclusively from pre-event passes.
   - **Segmentation (`Pre-Event Watch` on `T1..T4` + `T5 Post-Event Verification`):** Evaluates `[T-6M, T-3M, T-1W, Post-Event]` at `T5` to compute exact pixel **IoU vs Ground Truth** and intersect predicted scars with real **OpenStreetMap** buildings & roads.
2. **Real Multi-Sensor Inputs:** Sentinel-1 RTC/GRD (`VV`, `VH`), Sentinel-2 L2A (`B02–B12`), Copernicus DEM & terrain slope, Open-Meteo historical ERA5 15-day rainfall, and live OSM API v0.6 / Overpass vectors.
3. **India Ground-Truth Validation:** 3 Kodagu 2018 disaster tiles paired with published shapefile polygons (`Landslide_polygons.shp`, 217 polygons) + 3 verified 0-slide mountain controls in the same district.
4. **Scope Discipline:** Downstream socio-economic loss valuation (`₹ Crores`) and casualty/population projections belong to the final deployment phase and are cleanly excluded from this technical remote-sensing system.

---

## 🎯 2. Key Verified Numbers for Viva Defense

* **Training Catchments (`252` Patches — Chimanimani, Hiroshima, Italy, China):**
  - Proposed **Swin-Tiny + Temp Attn** reaches **80.56% Pure Pre-Event Accuracy (`T-1W`)**, **0.8811 ROC-AUC**, **0.8393 F1**, **11.72% FNR**, and **0.2835 Post-Event Seg IoU** (`Dice = 0.4418`), whereas Baseline 3D-CNN / U-Net gets **`0.0000` Seg IoU**.
* **Unseen Cross-Biome Hold-Out (`40` Patches — Kyrgyzstan Tian Shan Belt):**
  - **Segmentation IoU (`T5`) = `0.0456`** (`Dice = 0.0873`) vs Baseline **`0.0000`**.
  - **Ablation Proof:** Removing Sentinel-1 SAR lowers IoU (`0.0456 → 0.0438`) and Recall (`50.0% → 41.7%`); removing multi-temporal change (`Static T1`) drops IoU **-94%** to **`0.0027`** (`Recall = 0.0%`).
  - **Honest Cross-Biome Analysis:** Pre-event `T-1W` classification transfers at `42.5%` Acc (`T-1M` reaches `57.5%` Acc / `0.5964` AUC) due to climatic inversion between monsoon training regions and semi-arid snowmelt Kyrgyzstan (`ERA5 Rain AUC = 0.281`).
* **Indian Kodagu 2018 Storm Validation (`6` Patches):**
  - Disasters: `Madikeri` achieves **`0.3747` IoU vs GT** (Pre-Event Trajectory **`31.3% → 48.6% → 65.1% → 95.2%`**); `Makkanduru` **`0.2801` IoU** (`95.0%`); `Hattihole` **`0.2556` IoU** (`95.5%`).
  - Verified 0-Slide Controls: `West Ridge` **`0.00 ha`**, `South Forest` **`0.00 ha`**, `Southeast Hills` **`1.55 ha`**.

---

## 💻 3. Live Demo Commands

```bash
cd ~/Desktop/landslide-vision-transformer
./dashboard/run_dashboard.sh
```
Open `http://localhost:8501`:
1. Keep **Catchment A (`Chimanimani`)** or **Catchment D (`Kyrgyzstan Hold-Out`)** and slide `T1 (T-6M)` → `T4 (T-1W)` → `T5 (Post)` to show **Pure Pre-Event Forecast** vs **Post-Event Verification IoU**.
2. Switch to **`🇮🇳 India GT Study: Kodagu Storm (Karnataka 2018) [With Ground Truth]`** (`india_kodagu_madikeri_2018.npz` vs `india_kodagu_stable_west_ridge_2018.npz`) to show real Western Ghats GT polygon comparison and OSM road overlap!
