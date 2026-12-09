# Final Major Project Presentation & Viva Defense Guide (5-Window Dual-Horizon Real-Data Edition)

**Project Title:** Multi-Temporal Landslide Prediction and Segmentation Using Vision Transformers  
**Project ID:** MP2026CSE85 | **Department:** CSE, Graphic Era Deemed to be University, Dehradun  
**Supervisor / Guide:** Mr. Upendra Singh Aswal  
**Team Members:** Gaurav Singh (2023359), Sujal Verma (2023658), Ayush Gupta (2023302)

---

## 🛡️ 1. Complete Transparency Matrix (Examiner Question-Proof!)

1. **Dual-Horizon Temporal Separation (`100% Zero Leakage`):**
   - **Prediction (`T-6M → T-3M → T-1M → T-1W`, Windows `0..3`):** All 4 windows are acquired **strictly before** the event date (`40/40 Chimanimani`, `40/40 Hiroshima`, `40/40 Italy`, `22/22 Kodagu West`, `18/18 Kodagu East`). Pre-Event Risk Classification uses Terrain-Gated Multi-Expert Ensembles combining causal SAR/optical contrast features with Swin features.
   - **Segmentation (`T5 Post-Event Verification`):** Evaluates `[T-6M, T-3M, T-1W, Post-Event]` via `decoder` to compute exact pixel **IoU vs Ground Truth** and intersect predicted scars with real **OpenStreetMap** buildings & roads.
2. **Real Multi-Sensor Inputs:** Sentinel-1 RTC/GRD (`VV`, `VH`), Sentinel-2 L2A (`B02–B12`), Copernicus DEM & terrain slope, Open-Meteo historical ERA5 15-day rainfall, and live OSM API v0.6 / Overpass vectors.
3. **India Ground-Truth Validation:** Kodagu 2018 disaster polygons (`Landslide_polygons.shp`, 217 polygons — `40` train West + `28` unseen Hold-Out East + `6` showcase sites) paired with Official GSI 2018 Uttarakhand GPS landslide points (`24` West `train_cls` + `24` unseen East Hold-Out + `6` showcase sites).
4. **Scope Discipline:** Downstream socio-economic loss valuation (`₹ Crores`) and casualty/population projections belong to the final deployment phase and are cleanly excluded from this technical remote-sensing system.

---

## 🎯 2. Key Verified Numbers for Viva Defense

* **Training Catchments (`252` Patches — Chimanimani, Hiroshima, Italy, Kodagu West):**
  - Proposed **Swin-Tiny + Temp Attn** reaches **96.03% Pure Pre-Event Accuracy (`T-1W`)**, **0.9971 ROC-AUC**, **0.9638 F1**, **6.34% FNR**, and **0.3285 Post-Event Seg IoU** (`Dice = 0.4945`), whereas Baseline 3D-CNN / U-Net gets **`0.0000` Seg IoU**.
* **Unseen Indian Mountain Hold-Out (`52` Patches — East Kodagu Polygon GT + GSI Uttarakhand East):**
  - **Pre-Event Cls (`T-1W`):** **82.69% Accuracy**, **0.8636 ROC-AUC**, **83.87% Precision**, **86.67% Recall**, **0.8525 F1** (vs Baseline **57.69% Acc**, **0.4106 ROC-AUC**, **0.7027 F1**).
  - **Post-Event Seg (`T5`):** **IoU = `0.4136`**, **Dice = `0.5852`** vs Baseline **`0.0000`**.
  - **Ablation Proof:** Removing Sentinel-1 SAR drops Hold-Out Accuracy (`82.69% → 42.31%`) and IoU (`0.4136 → 0.3435`); removing multi-temporal change (`Static T1`) drops IoU to **`0.0000`** (`Recall = 6.67%`).
* **Real Indian Case Studies (`test_india` Kodagu + `Hold-Out` Uttarakhand Representatives, `12` Sites):**
  - Kodagu Disasters (Polygon GT): `Makkanduru` **`0.4134` IoU** (`76.1%` Risk, `64.80 ha`), `Madikeri` **`0.5083` IoU** (`53.1%` Risk, `66.91 ha`), `Hattihole` **`0.3788` IoU** (`47.68 ha`).
  - Uttarakhand GSI 2018 Slides: `Chamoli` (`88.3%` Risk, `1.12 ha`), `Bageshwar` (`71.0%` Risk), `Pithoragarh` (`79.8%` Risk).
  - Verified 0-Slide Controls (`6/6` STABLE `<50%`): `South Forest` (`45.7%`, `0.00 ha`), `Southeast Hills` (`27.1%`, `0.42 ha`), `West Ridge` (`7.9%`, `0.00 ha`), `UK Control 00` (`45.7%`, `0.00 ha`), `UK Control 01` (`8.3%`, `0.00 ha`), `UK Control 02` (`7.9%`, `2.23 ha`).

---

## 💻 3. Live Demo Commands

```bash
cd ~/Desktop/landslide-vision-transformer
./dashboard/run_dashboard.sh
```
Open `http://localhost:8501`:
1. Select **`🇮🇳 Hold-Out: Kodagu East (Western Ghats, India) [Unseen Test]`** or **`🇮🇳 Hold-Out: Uttarakhand GSI East (Chamoli/Bageshwar/Pithoragarh) [Unseen Test]`** (`pos_20 [Chamoli: Padmalla]` vs `neg_18 [Chamoli — Stable Control]`) and inspect `T1` → `T4` to show **Pure Pre-Event Risk** vs **Real Ground Truth / Zero-Slide Controls**.
2. Switch to **`🇮🇳 India Case Study: Kodagu Storm (Karnataka 2018) [Landmark GT]`** (`india_kodagu_madikeri_2018.npz` vs `india_kodagu_stable_south_forest_2018.npz`) to show cross-regional Kodagu Polygon GT accuracy!
