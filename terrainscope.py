# TerrainScope Aerial Terrain Mapping
# Authors: Arjun Sharma, Ansh Deshwal, Archi and Aryan Deshpande
# pip install -r requirements.txt
# To run: streamlit run terrainscope.py
# ─────────────────────────────────────────────────────────────────────────────

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import pywt
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ══════════════════════════════════════════════════════════════════════════════
#  CORINE LAND COVER PALETTE  (14 classes)
# ══════════════════════════════════════════════════════════════════════════════

CORINE = {
    0:  ("Continuous Urban Fabric",      "#c0392b"),
    1:  ("Discontinuous Urban Fabric",   "#e67e22"),
    2:  ("Industrial / Commercial",      "#95a5a6"),
    3:  ("Road / Rail Networks",         "#2c3e50"),
    4:  ("Airports",                     "#bdc3c7"),
    5:  ("Arable Land",                  "#f1c40f"),
    6:  ("Permanent Crops",              "#d4ac0d"),
    7:  ("Pastures",                     "#27ae60"),
    8:  ("Mixed Agricultural",           "#82e0aa"),
    9:  ("Broad-leaved Forest",          "#1e8449"),
    10: ("Coniferous Forest",            "#145a32"),
    11: ("Shrubland / Transitional",     "#a9cce3"),
    12: ("Beaches / Bare Soil",          "#f0b27a"),
    13: ("Water Bodies",                 "#2980b9"),
}

_CLASS_NAMES = [v[0] for v in CORINE.values()]
_CLASS_HEX   = [v[1] for v in CORINE.values()]
_CLASS_RGB   = [tuple(int(h.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
                for h in _CLASS_HEX]


# ══════════════════════════════════════════════════════════════════════════════
#  DWT TEXTURE  
# ══════════════════════════════════════════════════════════════════════════════

def compute_wavelet_texture(img_array: np.ndarray, wavelet: str = "db4"):
    """
    2-level 2D Discrete Wavelet Transform texture analysis.

    Sub-band layout:
        Level-1 details  (cH1, cV1, cD1)  → fine-structure energy (E_high)
            Urban: building edges, window grids → HIGH
            Bare soil: aperiodic grain          → LOW

        Level-2 approximation (cA2)        → smooth-region energy (E_low)
            Soil / water / crops: broad homogeneous patches → HIGH

        E_ratio = log(E_high / E_low)
            This is the Haussmann limestone fix:
            Limestone & soil share NDI_RB ≈ 0.08 (same warm colour).
            But limestone facades score HIGH E_ratio (periodic window grids),
            while bare soil scores LOW E_ratio (aperiodic texture) — broken tie.

    Returns three (H, W) float32 arrays normalised to [0, 1].
    """
    gray = np.mean(img_array, axis=2).astype(np.float32) / 255.0
    H, W = gray.shape
    eps  = 1e-9

    cA1, (cH1, cV1, cD1) = pywt.dwt2(gray, wavelet)
    cA2, (_,   _,   _  ) = pywt.dwt2(cA1,  wavelet)

    E_high = cH1**2 + cV1**2 + cD1**2
    E_low  = cA2**2

    def _up(arr):
        return ndimage.zoom(arr, (H / arr.shape[0], W / arr.shape[1]), order=1)

    E_high_up = _up(E_high)
    E_low_up  = _up(E_low)
    ratio_up  = np.log1p(E_high_up / (E_low_up + eps))

    def _norm(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + eps)

    return _norm(E_high_up), _norm(E_low_up), _norm(ratio_up)


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (9 features per pixel)
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(img_array: np.ndarray, wavelet: str = "db4"):
    """
    Builds the full feature stack that feeds into K-Means.

    Index  Feature        Description
    ─────  ─────────────  ──────────────────────────────────────────────────────
      0    NDI_GR         (G-R)/(G+R)  — vegetation signal
      1    NDI_BG         (B-G)/(B+G)  — water signal
      2    NDI_RB         (R-B)/(R+B)  — warmth proxy (soil & urban tie here)
      3    Brightness     (R+G+B)/3    — overall luminance
      4    Saturation     HSV-S        — colour purity (limestone ≈ grey, soil warm)
      5    Value          HSV-V        — max channel  (airport paving discriminator)
      6    DWT E_high     Level-1 detail energy (fine structure)
      7    DWT E_low      Level-2 approx energy (smooth regions)
      8    DWT E_ratio    log(E_high/E_low)      (urban vs. soil discriminator)

    Returns
    -------
    feature_matrix : ndarray  (H*W, 9)
    (H, W)         : image dimensions
    """
    img = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    H, W    = R.shape
    eps     = 1e-6

    ndi_gr = (G - R) / (G + R + eps)
    ndi_bg = (B - G) / (B + G + eps)
    ndi_rb = (R - B) / (R + B + eps)

    brightness = (R + G + B) / 3.0
    max_c      = np.max(img, axis=2)
    min_c      = np.min(img, axis=2)
    saturation = (max_c - min_c) / (max_c + eps)
    value      = max_c

    E_high, E_low, E_ratio = compute_wavelet_texture(img_array, wavelet)

    stack = np.stack(
        [ndi_gr, ndi_bg, ndi_rb, brightness, saturation,
         value, E_high, E_low, E_ratio],
        axis=2,
    )
    return stack.reshape(H * W, 9), (H, W)


# ══════════════════════════════════════════════════════════════════════════════
#  WATERSHED WATER BODY SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_watershed_water(
    img_array:   np.ndarray,
    seed_thresh: float = 0.10,
    min_area_px: int   = 300,
) -> np.ndarray:
    """
    Marker-based Watershed for water detection.

    Algorithm
    ─────────
    1. SEED    Two categories of high-confidence water pixels:
                 a) Clear water  — strongly blue (NDI_BG > seed_thresh), dark, cool.
                    Catches: lakes, ocean, clear rivers.
                 b) Turbid water — dark + desaturated + not warm.  [FIX v6.2]
                    Catches: Seine, Thames, Nile — rivers that fail NDI_BG test
                    because sediment makes them greenish-grey, not blue.

    2. TERRAIN  Sobel gradient magnitude = topographic elevation for the flood.
                Smooth water surface → low gradient (valley).
                Coastline / riverbank → steep gradient (ridge = flood dam).

    3. FLOOD    scipy/skimage watershed floods uphill from seeds; the gradient
                ridge at every shoreline stops the flood exactly there.

    4. CLEAN    Connected-component filter removes bleed fragments < min_area_px.
                binary_fill_holes plugs turbid interior patches.

    Returns
    -------
    water_mask : ndarray  uint8, 1 = water, 0 = land
    """
    img     = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray    = (R + G + B) / 3.0
    eps     = 1e-6

    ndi_bg = (B - G) / (B + G + eps)
    ndi_rb = (R - B) / (R + B + eps)
    max_c  = np.max(img, axis=2)
    min_c  = np.min(img, axis=2)
    sat    = (max_c - min_c) / (max_c + eps)

    # ── Seed category A: clear water ──────────────────────────────────────
    clear_water = (ndi_bg > seed_thresh) & (ndi_rb < 0.0) & (gray < 0.55)

    # ── Seed category B: turbid / sediment-laden rivers  [FIX] ───────────
    # Seine / Thames signature: dark overall, very low colour saturation, not warm.
    # Must be distinct from building shadows — those have steep local gradients,
    # which the watershed barrier handles, but we pre-filter with sat < 0.16.
    turbid_water = (gray < 0.38) & (sat < 0.16) & (ndi_rb < 0.04)

    sure_water = clear_water | turbid_water
    sure_bg    = (ndi_rb > 0.08) | (gray > 0.72)

    # ── Gradient image (watershed elevation) ──────────────────────────────
    sx       = ndimage.sobel(gray, axis=1)
    sy       = ndimage.sobel(gray, axis=0)
    gradient = np.hypot(sx, sy)
    g_norm   = (gradient / (gradient.max() + eps) * 255).astype(np.uint8)

    # ── Marker map: 0=unknown, positive=water seeds, bg_id=background ─────
    labeled_seeds, _ = ndimage.label(sure_water)
    markers          = labeled_seeds.astype(np.int32)
    bg_id            = markers.max() + 1
    markers[sure_bg] = bg_id

    # ── Watershed flood ────────────────────────────────────────────────────
    try:
        from skimage.segmentation import watershed as sk_watershed
        ws      = sk_watershed(g_norm, markers)
        flooded = (ws != bg_id) & (ws > 0)
    except ImportError:
        # Pure-scipy iterative morphological fallback
        candidate  = (ndi_bg > seed_thresh * 0.4) & (ndi_rb < 0.06) & (gray < 0.70)
        flood_zone = candidate & (gradient / (gradient.max() + eps) < 0.15)
        flooded    = sure_water.copy()
        for _ in range(120):
            grown = ndimage.binary_dilation(flooded) & flood_zone
            if np.array_equal(grown, flooded):
                break
            flooded = grown

    # ── Connectivity cleanup ───────────────────────────────────────────────
    lbl, n = ndimage.label(flooded)
    sizes  = ndimage.sum(flooded, lbl, range(1, n + 1))
    clean  = np.zeros_like(flooded, dtype=bool)
    for i, sz in enumerate(sizes):
        if sz >= min_area_px:
            clean[lbl == i + 1] = True

    return ndimage.binary_fill_holes(clean).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  HOUGH TRANSFORM ROAD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def compute_road_map(
    img_array:       np.ndarray,
    min_line_length: int = 50,
    max_line_gap:    int = 6,
    road_width_px:   int = 2,
) -> np.ndarray:
    """
    Probabilistic Hough Transform road detection.

    Mathematical principle
    ──────────────────────
    Each Canny edge pixel votes in (ρ, θ) accumulator space.  Peaks =
    lines shared by many edge pixels.  HoughLinesP returns explicit
    (x1,y1)→(x2,y2) segments — starts from 1-pixel skeleton, not a blob.

    Key fixes vs. original
    ──────────────────────
    - sigma 1.2 → 2.0   : suppress building-facade edge noise before Canny
    - Canny hi/lo 91/77 → 93/82 : stricter thresholds, fewer spurious edges
    - Hough threshold 35 → 72   : require 72 colinear votes (was 35)
    - minLineLength  25 → 50    : reject short cornice / window-row fragments
    - Angle filter             : discard near-45° short diagonals from
                                 building corners; keep axis-aligned roads
                                 and long Haussmann boulevards only
    - road_width_px  3 → 2      : thinner final dilation mask

    Returns
    -------
    road_mask : ndarray  uint8 (H, W), 255 = road, 0 = background
    """
    gray = np.mean(img_array, axis=2).astype(np.float32)
    H, W = gray.shape
    road_mask = np.zeros((H, W), dtype=np.uint8)

    # ── Contrast enhancement ──────────────────────────────────────────────
    smoothed   = ndimage.gaussian_filter(gray, sigma=2.0)       # was 1.2
    local_mean = ndimage.uniform_filter(smoothed, size=21)       # was 15
    enhanced   = np.clip(smoothed - local_mean * 0.50, 0, 255)

    # ── Canny-style edge detection ────────────────────────────────────────
    sx        = ndimage.sobel(enhanced, axis=1)
    sy        = ndimage.sobel(enhanced, axis=0)
    magnitude = np.hypot(sx, sy)
    hi_t      = np.percentile(magnitude, 93)                    # was 91
    lo_t      = np.percentile(magnitude, 82)                    # was 77
    strong    = magnitude >= hi_t
    weak      = (magnitude >= lo_t) & ~strong
    edges     = (strong | (weak & ndimage.binary_dilation(strong))).astype(np.uint8) * 255

    # ── Probabilistic Hough Transform ─────────────────────────────────────
    try:
        import cv2
        lines = cv2.HoughLinesP(
            edges,
            rho           = 1,
            theta         = np.pi / 180.0,
            threshold     = 72,              # was 35
            minLineLength = min_line_length,  # was 25
            maxLineGap    = max_line_gap,
        )

        if lines is not None:
            for seg in lines:
                x1, y1, x2, y2 = seg[0]
                dx, dy = x2 - x1, y2 - y1
                length    = np.hypot(dx, dy)
                angle_deg = abs(np.degrees(np.arctan2(dy, dx + 1e-9)))

                # Accept axis-aligned roads (H/V boulevards) freely.
                # Accept long diagonals (Haussmann) only if > 80px.
                # Reject short diagonals — these are building-corner artefacts.
                is_axis_aligned  = (angle_deg < 25) or (angle_deg > 65)
                is_long_diagonal = (length > 80) and (25 <= angle_deg <= 65)

                if is_axis_aligned or is_long_diagonal:
                    cv2.line(road_mask, (x1, y1), (x2, y2), 255, 1)

    except ImportError:
        try:
            from skimage.transform import probabilistic_hough_line
            from skimage.draw import line as sk_line
            segs = probabilistic_hough_line(
                edges > 127,
                threshold   = 72,
                line_length = min_line_length,
                line_gap    = max_line_gap,
            )
            for (x0, y0), (x1, y1) in segs:
                rr, cc = sk_line(y0, x0, y1, x1)
                road_mask[np.clip(rr, 0, H-1), np.clip(cc, 0, W-1)] = 255
        except ImportError:
            st.warning("Install opencv-python or scikit-image for road detection.")
            return road_mask

    road_mask = (
        ndimage.binary_dilation(road_mask > 0, iterations=road_width_px)
        .astype(np.uint8) * 255
    )
    return road_mask


# ══════════════════════════════════════════════════════════════════════════════
#  K-MEANS CENTROID → CORINE MAPPING
# ══════════════════════════════════════════════════════════════════════════════

def _centroid_to_corine(c: np.ndarray) -> int:
    """
    Maps a K-Means centroid feature vector to a CORINE class ID.
    Called ONCE per cluster, not per pixel — operates on stable averages.

    Feature layout  (matches extract_features index order):
        c[0]=NDI_GR  c[1]=NDI_BG  c[2]=NDI_RB  c[3]=brightness
        c[4]=sat     c[5]=value   c[6]=E_high   c[7]=E_low   c[8]=E_ratio

    Fixes vs. original
    ──────────────────
    - Urban thresholds lowered: ratio > 0.38 (was 0.55), hi_e > 0.28 (was 0.42)
      Rationale: db4 on 512px RGB Haussmann buildings realistically gives
      E_ratio 0.25–0.45, not 0.55+. Old thresholds were never reachable.

    - Turbid water rule added: catches Seine-type rivers via dark + desaturated
      signature rather than NDI_BG (which fails for greenish-brown water).

    - Urban fallback: bright non-green centroids now map to Discontinuous Urban
      instead of Shrubland (class 11). In dense city imagery, the prior for a
      bright, non-vegetation, non-soil cluster is urban, not shrubland.
    """
    ndi_gr = c[0]; ndi_bg = c[1]; ndi_rb = c[2]
    bright = c[3]; sat    = c[4]; val    = c[5]
    hi_e   = c[6]; lo_e   = c[7]; ratio  = c[8]

    # ── Water ──────────────────────────────────────────────────────────────
    # Clear water: strongly blue, cool, dark
    if ndi_bg > 0.08 and ndi_rb < 0.02 and bright < 0.55:
        return 13
    # Turbid/murky rivers (Seine, Thames): dark + desaturated + not warm [FIX]
    if bright < 0.36 and sat < 0.18 and ndi_rb < 0.04 and ndi_gr < 0.06:
        return 13

    # ── Vegetation ─────────────────────────────────────────────────────────
    if ndi_gr > 0.12:
        if hi_e > 0.35:   return 9    # Broad-leaved Forest
        if ratio > 0.45:  return 10   # Coniferous Forest
        return 7                      # Pastures / Urban Parks
    if ndi_gr > 0.05:
        return 8 if hi_e < 0.25 else 6   # Mixed Agri / Permanent Crops

    # ── Urban vs. Bare Soil (DWT energy ratio) — core fix ─────────────────
    # Old: ratio > 0.55, hi_e > 0.42  →  never reached for Paris imagery
    # New: ratio > 0.38, hi_e > 0.28  →  calibrated to db4 on 512px RGB
    if ratio > 0.38 and hi_e > 0.28:
        if bright > 0.55:  return 0   # Continuous Urban Fabric
        if bright > 0.35:  return 1   # Discontinuous Urban Fabric
        return 2                      # Industrial / Commercial

    # Bare soil: warm colour + DWT-smooth (low fine-structure energy)
    if ndi_rb > 0.04 and lo_e > 0.44 and hi_e < 0.28:
        return 12   # Beaches / Bare Soil

    # Airports: extremely bright, near-grey
    if bright > 0.70 and sat < 0.10:
        return 4

    # ── Urban prior fallback [FIX] ─────────────────────────────────────────
    # In dense city imagery, bright non-green non-soil clusters are urban,
    # NOT shrubland. Old code returned 11 here — wrong prior for cities.
    if bright > 0.28 and ndi_gr < 0.05:
        return 1    # Discontinuous Urban

    if ndi_gr > 0.0 and bright > 0.25:
        return 5    # Arable Land

    return 11       # Shrubland (true fallback for dark, desaturated, rural)


# ══════════════════════════════════════════════════════════════════════════════
#  K-MEANS PIXEL CLASSIFICATION  
# ══════════════════════════════════════════════════════════════════════════════

def classify_pixels(
    img_array:    np.ndarray,
    water_mask:   np.ndarray | None = None,
    road_mask:    np.ndarray | None = None,
    n_clusters:   int = 20,
    random_state: int = 42,
    wavelet:      str = "db4",
    _progress          = None,
) -> np.ndarray:
    """
    K-Means replaces the brittle if/else threshold cascade.

    Pipeline
    ────────
    1. extract_features()    → 9-feature vector per pixel (DWT + spectral)
    2. StandardScaler        → zero-mean / unit-variance normalisation
    3. KMeans(k=n_clusters)  → over-cluster (k=20 > 14 CORINE classes)
                               Extra clusters let the algorithm separate
                               shadowed vs. lit urban, dense vs. sparse
                               forest, etc., before collapsing to 14.
    4. inverse_transform     → centroids back to natural feature units
    5. _centroid_to_corine() → map each cluster → CORINE class (once per cluster)
    6. Vectorised remap      → apply to all pixels in one pass
    7. Override              → watershed water and Hough roads take priority
    """
    def _upd(v, msg):
        if _progress:
            _progress(v, msg)

    _upd(0.05, "Building 9-feature stack (NDIs + DWT texture)…")
    feat_matrix, (H, W) = extract_features(img_array, wavelet)

    _upd(0.30, "Normalising feature space…")
    scaler = StandardScaler()
    X      = scaler.fit_transform(feat_matrix)

    _upd(0.42, f"K-Means clustering  k={n_clusters}…")
    km     = KMeans(n_clusters=n_clusters, random_state=random_state,
                    n_init=10, max_iter=300)
    labels = km.fit_predict(X)

    _upd(0.80, "Mapping cluster centroids → CORINE classes…")
    centroids_raw = scaler.inverse_transform(km.cluster_centers_)
    cluster_map   = {i: _centroid_to_corine(centroids_raw[i])
                     for i in range(n_clusters)}

    corine_flat    = np.vectorize(cluster_map.__getitem__)(labels)
    classification = corine_flat.reshape(H, W).astype(np.uint8)

    # Specialist detector overrides (highest priority)
    if water_mask is not None:
        classification[water_mask.astype(bool)] = 13
    if road_mask is not None:
        classification[road_mask > 127] = 3

    _upd(1.0, "Done.")
    return classification


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def classification_to_rgb(cmap: np.ndarray) -> np.ndarray:
    H, W = cmap.shape
    rgb  = np.zeros((H, W, 3), dtype=np.uint8)
    for cid, col in enumerate(_CLASS_RGB):
        rgb[cmap == cid] = col
    return rgb


def class_stats(cmap: np.ndarray) -> pd.DataFrame:
    total = cmap.size
    rows  = []
    for cid, (name, color) in CORINE.items():
        n = int((cmap == cid).sum())
        if n:
            rows.append({"Class": name, "ID": cid,
                         "Pixels": n,
                         "Coverage (%)": round(100 * n / total, 2),
                         "Color": color})
    return (pd.DataFrame(rows)
              .sort_values("Coverage (%)", ascending=False)
              .reset_index(drop=True))


def wavelet_debug_images(img_array: np.ndarray, wavelet: str):
    hi, lo, ratio = compute_wavelet_texture(img_array, wavelet)
    to8 = lambda a: Image.fromarray((a * 255).astype(np.uint8), "L")
    return to8(hi), to8(lo), to8(ratio)


# ══════════════════════════════════════════════════════════════════════════════
#  STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="TerrainScope ",
    page_icon="👾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title(" TerrainScope")
    st.caption("Image processing engine")
    st.caption("By Arjun Sharma, Ansh Deshwal, Archi and Aryan Deshpande, For CVIP Jackfruit project")
    st.divider()

    st.subheader("① K-Means  ")
    n_clusters  = st.slider("Clusters k", 10, 30, 20, 2,
                            help="Over-cluster for granularity; each centroid maps to one of 14 CORINE classes.")
    kmeans_seed = st.number_input("Random seed", value=42, step=1)
    wavelet_opt = st.selectbox("DWT Wavelet ",
                               ["db4", "db2", "haar", "sym4", "coif2"], 0,
                               help="db4 recommended for natural imagery.")
    st.divider()

    st.subheader("② Watershed Water  ")
    seed_thresh  = st.slider("Deep-water seed threshold  (NDI_BG)",
                             0.05, 0.35, 0.10, 0.01,   # default 0.10 (was 0.12)
                             help="Lower = more aggressive seeding. 0.10 works better for turbid rivers.")
    min_water_px = st.slider("Min water-body area (px²)", 50, 2000, 300, 50,
                             help="Bleed fragments smaller than this are removed.")
    st.divider()

    st.subheader("③ Hough Roads ")
    enable_hough = st.checkbox("Enable Hough Road Detection", value=True)
    if enable_hough:
        min_line = st.slider("Min line length (px)", 10, 120, 50)  # default 50 (was 25)
        max_gap  = st.slider("Max line gap (px)", 2, 30, 6)        # default 6  (was 8)
        road_w   = st.slider("Road width (px)", 1, 8, 2)           # default 2  (was 3)
    else:
        min_line = max_gap = road_w = None
    st.divider()

    st.subheader("Debug Layers")
    show_dwt   = st.checkbox("Show DWT Energy Maps")
    show_water = st.checkbox("Show Watershed Mask")
    show_roads = st.checkbox("Show Hough Road Mask")


# ── Main ──────────────────────────────────────────────────────────────────────
st.header("Aerial Terrain Classification based on CORINE 14-Class")

uploaded = st.file_uploader(
    "Upload satellite / aerial RGB image",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
)

if uploaded is None:
    st.info(" Upload a satellite image to begin.")
    st.stop()


# ── Load & resize ─────────────────────────────────────────────────────────────
pil_orig = Image.open(uploaded).convert("RGB")
H0, W0   = np.array(pil_orig).shape[:2]
MAX_DIM  = 512

if max(H0, W0) > MAX_DIM:
    scale  = MAX_DIM / max(H0, W0)
    pil_rs = pil_orig.resize((int(W0 * scale), int(H0 * scale)), Image.LANCZOS)
    img    = np.array(pil_rs)
    st.caption(f"Resized {W0}×{H0} → {img.shape[1]}×{img.shape[0]} for performance.")
else:
    img = np.array(pil_orig)

H, W = img.shape[:2]


# ── DWT debug maps  ──────────────────────────────────
if show_dwt:
    with st.expander(" DWT Energy Maps  ", expanded=True):
        hi_img, lo_img, r_img = wavelet_debug_images(img, wavelet_opt)
        c1, c2, c3 = st.columns(3)
        c1.image(hi_img, caption="E_high  (Level-1 details)\nBright = edges, building grids, roads",
                 use_container_width=True)
        c2.image(lo_img, caption="E_low   (Level-2 approx)\nBright = smooth regions: soil, water",
                 use_container_width=True)
        c3.image(r_img,  caption="log(E_high / E_low)  E_ratio\nBright = URBAN  |  Dark = Soil / Water",
                 use_container_width=True)


# ── Run ───────────────────────────────────────────────────────────────────────
if st.button(" Run TerrainScope", type="primary", use_container_width=True):

    prog   = st.progress(0.0)
    status = st.empty()

    def _cb(v, msg):
        prog.progress(float(v))
        status.markdown(f"⚙️ `{msg}`")

    # Step A — Watershed water segmentation
    _cb(0.05, "Watershed: seeding clear + turbid water markers…")
    water_mask = compute_watershed_water(img, seed_thresh, min_water_px)

    # Step B — Hough road detection
    road_mask = None
    if enable_hough:
        _cb(0.20, "Hough Transform: detecting road line segments…")
        road_mask = compute_road_map(img, min_line, max_gap, road_w)

    # Step C — K-Means classification
    _cb(0.35, "K-Means: building feature stack + clustering…")
    result = classify_pixels(
        img,
        water_mask   = water_mask,
        road_mask    = road_mask,
        n_clusters   = n_clusters,
        random_state = int(kmeans_seed),
        wavelet      = wavelet_opt,
        _progress    = _cb,
    )

    prog.progress(1.0)
    status.success(" Classification complete.")

    # ── Display ───────────────────────────────────────────────────────────
    result_rgb = classification_to_rgb(result)
    result_pil = Image.fromarray(result_rgb)

    st.subheader("Results")
    col_in, col_out = st.columns(2)
    col_in.image(img,         caption="Input: Satellite Image",
                 use_container_width=True)
    col_out.image(result_pil, caption="Output: CORINE Classification",
                  use_container_width=True)

    # Optional debug masks
    if show_water:
        st.subheader(" Watershed Water Mask")
        st.image(Image.fromarray(water_mask * 255, "L"),
                 caption="White = Watershed-detected water bodies", width=340)
    if show_roads and road_mask is not None:
        st.subheader(" Hough Road Mask")
        st.image(Image.fromarray(road_mask, "L"),
                 caption="White = Hough line segments (roads)", width=340)

    # ── Statistics ────────────────────────────────────────────────────────
    st.subheader("Land Cover Statistics")
    df = class_stats(result)

    col_chart, col_table = st.columns([1.6, 1])
    with col_chart:
        fig = px.bar(
            df, x="Coverage (%)", y="Class", orientation="h",
            color="Class",
            color_discrete_map={r["Class"]: r["Color"] for _, r in df.iterrows()},
            title="CORINE Class Coverage (%)",
            height=max(320, len(df) * 38),
        )
        fig.update_layout(
            showlegend=False,
            yaxis={"categoryorder": "total ascending"},
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_table:
        st.dataframe(
            df[["Class", "Coverage (%)", "Pixels"]]
              .style.background_gradient(subset=["Coverage (%)"], cmap="YlOrRd"),
            use_container_width=True,
            height=max(320, len(df) * 38),
        )

    # ── Export ────────────────────────────────────────────────────────────
    st.subheader("Export")
    import io
    ex1, ex2 = st.columns(2)

    buf = io.BytesIO()
    result_pil.save(buf, format="PNG")
    ex1.download_button(
        " Classification Map (PNG)",
        buf.getvalue(),
        "terrainscope.png",
        "image/png",
    )
    ex2.download_button(
        " Statistics (CSV)",
        df[["Class", "Coverage (%)", "Pixels"]].to_csv(index=False).encode(),
        "terrainscope_stats.csv",
        "text/csv",
    )