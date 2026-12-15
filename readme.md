<div align = "center">

# TerrainScope 🧿

Aerial terrain classification tool that maps satellite/aerial RGB imagery to 14 **CORINE Land Cover** classes using unsupervised machine learning and classical computer vision.
</div>

> CVIP Project — Sem 6 | Arjun Sharma, Ansh Deshwal, Aryan Deshpande, Archi

---

## Features

- **K-Means Clustering** — over-clusters pixels (k = 10–30) then maps each centroid to the nearest CORINE class
- **9-Feature Pixel Descriptor** — NDI_GR, NDI_BG, NDI_RB, Brightness, HSV Saturation, HSV Value, DWT E_high, E_low, E_ratio
- **Discrete Wavelet Transform (DWT) Texture** — 2-level `db4` decomposition; E_ratio discriminates urban facades from bare soil (the "Haussmann limestone fix")
- **Watershed Water Segmentation** — marker-based flood from clear-water and turbid-river seeds; gradient ridges stop the flood at shorelines
- **Hough Transform Road Detection** — probabilistic line detection painted onto a road mask before clustering
- **14 CORINE Classes** — Continuous Urban, Forests, Water Bodies, Arable Land, Airports, and more
- **Interactive Streamlit UI** — sidebar controls for all algorithm parameters, debug overlays, and PNG/CSV export

---

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run terrainscope.py
```

Then upload a satellite or aerial RGB image (`.jpg`, `.png`, `.tif`).  
Images larger than 512 px on the longest side are auto-resized for performance.

---

## Sidebar Controls

| Section | Parameter | Description |
|---|---|---|
| K-Means | Clusters k | 10–30; higher = finer granularity |
| K-Means | Random seed | Reproducibility |
| K-Means | DWT Wavelet | `db4` recommended; alternatives: `db2`, `haar`, `sym4`, `coif2` |
| Watershed | Seed threshold (NDI_BG) | Lower = more aggressive water seeding |
| Watershed | Min water area (px²) | Removes small bleed fragments |
| Hough Roads | Min line length | Shorter = detects more/smaller road segments |
| Hough Roads | Max line gap | Gap tolerance between collinear segments |
| Hough Roads | Road width | Painted width of detected lines |
| Debug | DWT Energy Maps | Shows E_high, E_low, E_ratio greyscale layers |
| Debug | Watershed Mask | White = water pixels |
| Debug | Hough Road Mask | White = detected road lines |

---

## CORINE Classes

| ID | Class | Colour |
|---|---|---|
| 0 | Continuous Urban Fabric | ![#c0392b](https://placehold.co/12x12/c0392b/c0392b.png) `#c0392b` |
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

---

## Output

- **Classification map** — side-by-side with the input image, colour-coded by CORINE class
- **Coverage bar chart** — Plotly horizontal bar chart sorted by coverage %
- **Statistics table** — Class, Coverage (%), Pixel count
- **Export** — Download classification map as PNG or statistics as CSV

---
