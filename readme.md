# TerrainScope

Aerial terrain classification and unsupervised parameter optimization tool that maps satellite and aerial RGB imagery to 14 **CORINE Land Cover** classes using classical computer vision and unsupervised machine learning.

> CVIP Project — Sem 6 | Arjun Sharma, Ansh Deshwal, Archi, and Aryan Deshpande

---

## 1. Introduction

**TerrainScope** analyzes raw RGB aerial and satellite images without requiring labeled ground-truth masks. It combines multi-scale wavelet texture descriptors, spectral indices, texture-gated Watershed water segmentation, Sato-ridge + Probabilistic Hough road and bridge extraction, and K-Means over-clustering inside an interactive Streamlit application.

Instead of relying on static per-image guesswork, TerrainScope automatically optimizes key pipeline parameters for each uploaded scene and reports the winning parameter set alongside classification maps, coverage analytics, and exportable artifacts.

---

## 2. Goal of the Project

The goal of TerrainScope is to produce clean, interpretable, reproducible **14-class CORINE land cover maps** from unconstrained RGB aerial imagery while solving three classical computer-vision failure modes:

1. **Urban vs. Bare Soil Confusion:** Warm-toned urban stonework and bare soil share similar red-blue indices (`NDI_RB`). TerrainScope uses 2-level Discrete Wavelet Transform (DWT) energy ratios (`E_ratio = log(1 + E_high / E_low)`) to separate periodic urban facades from smooth soil.
2. **Dark/Turbid Water & Urban Shadow Bleed:** Naive blue-ratio water detectors fail on dark olive-green rivers, harbors, and lagoons, while naive darkness thresholds flood into shadowed city alleys. TerrainScope uses stabilized spectral ratios and local texture gating in Watershed segmentation to capture clear and turbid water while blocking urban flood bleed.
3. **Noisy Hough Road Hallucinations & Missed Bridges:** Standard Sobel-percentile Hough road detectors fire on building roofs, seawalls, and boat wakes, and miss bridges or diagonal avenues. TerrainScope uses multi-scale Sato tubular filtering, 1-px skeletonization, perpendicular normal checks, and collinear deduplication to extract clean road segments and preserve bridges over water.

---

## 3. Technologies Used

- **Language & Core Numerics:** Python, NumPy, SciPy, Pandas
- **Computer Vision & Image Processing:** OpenCV (`opencv-python-headless` for `HoughLinesP`, morphological filtering, dilation), scikit-image (`watershed`, `sato`, `skeletonize`), PyWavelets (`pywt.dwt2`), Pillow
- **Machine Learning & Metrics:** scikit-learn (`StandardScaler`, `KMeans`, `MiniBatchKMeans`, `silhouette_score`, `calinski_harabasz_score`)
- **Frontend & Visualization:** Streamlit (`st.status`, live telemetry, interactive sidebar controls), Plotly (`plotly.express`, `plotly.graph_objects`)

---

## 4. Project Architecture

```text
+-------------------------------------------------------------------+
|                        terrainscope.py                            |
|  Streamlit Frontend | Live 4-Stage Telemetry | Charts & Exports   |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                     terrainscope_engine.py                        |
|                                                                   |
|  [Stage 1] Texture-Gated Watershed Water Optimizer                |
|            (clear + dark/turbid seeds, Sobel ridges, hole filter) |
|                               |                                   |
|  [Stage 2] DWT Wavelet Basis & K-Means Optimizer                  |
|            (9-D features: NDIs + HSV + DWT -> Chord-Elbow R^2)    |
|                               |                                   |
|  [Stage 3] Sato-Ridge + Hough Road & Bridge Optimizer             |
|            (tubeness -> skeleton -> HoughLinesP -> normal check)  |
|                               |                                   |
|  [Stage 4] Full-Resolution K-Means -> 14 CORINE Classes           |
|            (centroid mapping + water & road/bridge overrides)     |
+-------------------------------------------------------------------+
```

### Repository Files
- `terrainscope.py` — Streamlit UI, Auto-Tune / Manual mode switch, live 4-stage "Model at Work" progress monitor, parameter summary tables, visualizations, and PNG/CSV/JSON exports.
- `terrainscope_engine.py` — Core computer vision pipeline, 9-feature extractor, Watershed water segmenter, Sato + Hough road/bridge detector, K-Means CORINE mapper, and `run_auto_tune` optimizer.
- `requirements.txt` — Python package dependencies.
- `images/` — Sample aerial/satellite test imagery (`1.jpeg`, `2.jpg`, `3.jpeg`).

---

## 5. Metrics Chosen, Why, and How They Are Calculated

Because arbitrary uploaded aerial images have no pixel-level ground-truth segmentation masks, standard supervised metrics like mIoU cannot be computed at inference time. Instead, TerrainScope uses **unsupervised domain-specific quality metrics** for each stage, explicitly designed to prevent degenerate failure modes (such as water flooding into urban shadows, `k=30` always winning inertia, or Hough lines hallucinating across rooftops).

### Stage 1: Watershed Water Metrics
- **Metrics Chosen:** `water_shore_align`, `water_homogeneity`, `separation`, `stability`, and composite `water_score`
- **Why Chosen:** Pure pixel-count or dark-area maximization causes Watershed to bleed into shadowed alleys (`80.52%` on Venice) or miss dark green bays (`35.74%` on Tokyo). Measuring shoreline gradient strength and internal water smoothness directly verifies that the flooded mask stops at real coastlines and remains smooth inside.
- **How Calculated:**
  - `shore_align = clip(mean(G[rim]) / (1.6 * mean(G[land]) + eps), 0, 1)` where `G` is Sobel gradient magnitude and `rim` is the 1-px outer boundary of the water mask.
  - `homog = clip(1 - mean(local_std[water]) / 0.055, 0, 1)` using 3x3 grayscale standard deviation (`local_std`).
  - `separation = clip(2.5 * |mean(gray[land]) - mean(gray[water])| + 2.0 * |mean(NDI_RB[land]) - mean(NDI_RB[water])|, 0, 1)`.
  - `stability = clip(1 - max(0, (water_area / seed_area) - 2.2) / 4.0, 0.15, 1)` penalizing runaway flooding beyond 2.2x initial seed area.
  - `water_score = 0.32 * shore_align + 0.36 * homog + 0.18 * separation + 0.14 * stability`.

### Stage 2: DWT Wavelet Basis Metrics
- **Metrics Chosen:** `ratio_spread`, `coherence`, `std(E_ratio)`, `E_high` IQR, and composite `wavelet_score`
- **Why Chosen:** A wavelet basis must maximize contrast between structured urban facades and smooth soil/water (`E_ratio`) without amplifying isolated 1-px aliasing noise.
- **How Calculated:**
  - `ratio_spread = P90(E_ratio) - P10(E_ratio)` (dynamic range across textured vs. smooth regions).
  - `coherence = clip(std(gaussian_filter(E_ratio, sigma=2.0)) / (std(E_ratio) + eps), 0, 1)` (measures whether high-energy regions form coherent spatial blocks rather than single-pixel spikes).
  - `wavelet_score = 0.40 * min(1, ratio_spread / 0.45) + 0.30 * coherence + 0.20 * min(1, std(E_ratio) / 0.18) + 0.10 * min(1, (P90(E_high) - P25(E_high)) / 0.30)`.

### Stage 3: K-Means Feature Replication & Clustering Metrics
- **Metrics Chosen:** `feature_recon_r2`, `elbow_gain` (Chord-Elbow), `silhouette`, `calinski_harabasz`, and composite `kmeans_score`
- **Why Chosen:** Raw K-Means inertia decreases monotonically with `k`, so inertia alone would trivially pick `k=30` on every image. Pairing **Feature Replication $R^2$** with the **Chord-Elbow** (maximum gain above the `k=10` to `k=30` chord) and **Silhouette Score** selects the natural structural complexity of each scene (`k=15` for water-heavy Tokyo vs. `k=25` for intricate Venice).
- **How Calculated (evaluated on an 8,000-pixel standardized sample; Silhouette on 1,400 pixels):**
  - `feature_recon_r2 = clip(1 - inertia(k) / inertia(1), 0, 1)` (fraction of 9-D feature variance replicated by the `k` centroids).
  - `elbow_gain = max(0, R^2(k) - chord(k))` where `chord(k)` linearly interpolates `(10, R^2(10))` to `(30, R^2(30))`.
  - `silhouette = mean((b - a) / max(a, b))` and `calinski_harabasz = (SSB / (k - 1)) / (SSW / (N - k))`.
  - `kmeans_score = 0.45 * norm(elbow_gain) + 0.35 * norm(R^2) + 0.20 * norm(silhouette)`.

### Stage 4: Hough Road & Bridge Metrics
- **Metrics Chosen:** `road_precision`, `density`, `len_score`, `bridge_bonus`, and composite `road_score`
- **Why Chosen:** Counting raw Hough lines rewards false constellations across building roofs and shorelines. Scoring per-segment Sato ridge support alongside land-normalized coverage sanity and bridge connectivity prevents both empty masks and dense rooftop clutter.
- **How Calculated:**
  - `road_precision = mean(0.6 * ridge_hit + 0.4 * min(1, 2.5 * mean(tube_score)))` over all kept segments, where `ridge_hit` is the fraction of points along the segment directly touching undilated Sato ridges.
  - `density` peaks around `2.4%` of land area (`1 - |land_road_pct - 2.4| / 6.0` within `0.3%-5.5%`) and penalizes under-detection (`< 0.3%`) or noisy over-detection (`> 5.5%`).
  - `len_score = clip((mean_segment_length - 20) / 45, 0.2, 1.0)` and `bridge_bonus = min(0.08, 0.04 * bridge_count)` for verified land-to-land segments crossing water.
  - `road_score = 0.45 * road_precision + 0.35 * density + 0.20 * len_score + bridge_bonus`.

---

## 6. Metric Values Achieved

Measured with `run_auto_tune(..., acknowledge_bridges=True)` on the three sample images (resized to max dimension 512 px):

| Image | Auto-Selected Parameters | Water Score (Align / Homog) | Feature Replication R^2 (Sil / CH) | Road Score (Precision) | Roads / Bridges | Runtime |
|---|---|---|---|---|---|---|
| `images/1.jpeg` (Venice, 512x512) | `k=25`, `haar`, `seed=0.04`, `turbid_g=0.25`, `min_px=200`, `ridge=73%`, `len=32`, `gap=6`, `votes=26`, `w=1` | `0.8017` (`0.5687` / `0.8475`) | `0.8731` (`0.1969` / `2182.8`) | `0.8644` (`0.9244`) | `67` segs / `0` bridges | `21.64s` |
| `images/2.jpg` (Tokyo Bay, 288x512) | `k=15`, `haar`, `seed=0.04`, `turbid_g=0.32`, `min_px=400`, `ridge=77%`, `len=32`, `gap=4`, `votes=20`, `w=1` | `0.9424` (`0.9148` / `0.9261`) | `0.8867` (`0.4146` / `4319.3`) | `0.9532` (`0.9960`) | `8` segs / `2` bridges | `12.54s` |
| `images/3.jpeg` (NYC East River, 362x512) | `k=20`, `haar`, `seed=0.04`, `turbid_g=0.32`, `min_px=400`, `ridge=73%`, `len=32`, `gap=6`, `votes=26`, `w=1` | `0.8107` (`0.6625` / `0.8753`) | `0.8223` (`0.2226` / `1917.6`) | `0.9042` (`0.9435`) | `30` segs / `5` bridges | `12.74s` |

### Baseline Comparison (Water Coverage Recovery)
- **Venice (`1.jpeg`):** Baseline Watershed flooded into shadowed city blocks (`80.52%` water); texture-gated Auto-Tune reduced false urban flooding to `44.67%` water.
- **Tokyo Bay (`2.jpg`):** Baseline Watershed missed dark green bay water (`35.74%` water); stabilized dark-water seeding recovered `72.64%` water (`water_score = 0.9424`).
- **NYC East River (`3.jpeg`):** Baseline Watershed missed half the river (`9.74%` water); brightness-gated background markers and dark-water seeding recovered `19.34%` water while preserving 5 bridge segments.

---

## 7. Phases of the Project

### Phase 1: Manual Feature & Parameter Selection
- Engineered the **9-feature per-pixel descriptor** (`NDI_GR`, `NDI_BG`, `NDI_RB`, Brightness, HSV Saturation, HSV Value, and 2-level DWT `E_high`, `E_low`, `E_ratio`).
- Built initial marker-based Watershed water segmentation, Probabilistic Hough road detection, K-Means over-clustering (`k=10-30`) mapped to 14 CORINE classes, and manual Streamlit sidebar sliders.

### Phase 2: Automatic Parameter Selection & Pipeline Fixes (Current)
- Fixed Hough road detection by replacing raw Sobel percentile edge blobs and the buggy `angle_deg` filter with **multi-scale Sato tubeness filtering**, **1-px skeletonization**, **perpendicular normal bridge validation**, and **collinear segment deduplication**.
- Fixed Watershed dark-water ratio blow-up and urban alley flooding via stabilized denominators and 3x3 local texture gating.
- Built the **4-stage unsupervised Auto-Tune engine** (`run_auto_tune`) that automatically selects `k`, `wavelet`, Watershed thresholds, and Hough road/bridge settings per image and outputs them in the UI and JSON export.
- Added the live **"Model at Work"** Streamlit monitor with stage stepper, trial telemetry metrics, and real-time `R^2(k)` search curves.

### Phase 3: Supervised Generalization & Geospatial Scale-Up (Planned Progression)
- **Supervised Semantic Segmentation:** Fine-tune a pretrained segmentation backbone (such as SegFormer or U-Net with Cross-Entropy + Dice loss) on high-resolution labeled aerial datasets (OpenEarthMap / LoveDA / DeepGlobe Roads) to eliminate RGB single-pixel heuristics in shadowed urban canyons.
- **Full-Resolution Tiled Inference & GIS Export:** Replace 512 px downscaling with overlapping sliding-window inference and GeoTIFF/GeoJSON coordinate export.
- **Temporal Change Detection:** Compare before/after imagery to quantify flood inundation, construction, and vegetation loss.

---

## Installation & Usage

```bash
pip install -r requirements.txt
streamlit run terrainscope.py
```

Upload a `.jpg`, `.jpeg`, `.png`, `.tif`, or `.tiff` image, choose **Auto-Tune (Recommended)** or **Manual Parameters**, and click **Auto-Tune & Run TerrainScope**.

---

## CORINE 14-Class Palette

| ID | Class | Hex Colour |
|---|---|---|
| 0 | Continuous Urban Fabric | `#c0392b` |
| 1 | Discontinuous Urban Fabric | `#e67e22` |
| 2 | Industrial / Commercial | `#95a5a6` |
| 3 | Road / Rail Networks | `#2c3e50` |
| 4 | Airports | `#bdc3c7` |
| 5 | Arable Land | `#f1c40f` |
| 6 | Permanent Crops | `#d4ac0d` |
| 7 | Pastures | `#27ae60` |
| 8 | Mixed Agricultural | `#82e0aa` |
| 9 | Broad-leaved Forest | `#1e8449` |
| 10 | Coniferous Forest | `#145a32` |
| 11 | Shrubland / Transitional | `#a9cce3` |
| 12 | Beaches / Bare Soil | `#f0b27a` |
| 13 | Water Bodies | `#2980b9` |
