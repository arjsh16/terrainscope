"""
TerrainScope Engine — Computer Vision, Unsupervised Clustering & Auto-Tune Optimizer.

Pure computational backend (no Streamlit dependency) implementing:
- 2-level DWT texture analysis (compute_wavelet_texture)
- 9-feature pixel stack extraction (extract_features)
- Texture-aware Watershed water segmentation (compute_watershed_water)
- Sato-ridge + Hough Transform road & bridge detection (compute_road_map)
- K-Means over-clustering → 14 CORINE classes (classify_pixels)
- Unsupervised Auto-Tune optimizer (run_auto_tune)
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from dataclasses import dataclass, field
import time
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import pywt
from PIL import Image
from scipy import ndimage
from skimage.filters import sato
from skimage.morphology import skeletonize
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler


# ══════════════════════════════════════════════════════════════════════════════
#  CORINE LAND COVER PALETTE  (14 classes)
# ══════════════════════════════════════════════════════════════════════════════

CORINE: dict[int, tuple[str, str]] = {
    0:  ("Continuous Urban Fabric",    "#c0392b"),
    1:  ("Discontinuous Urban Fabric", "#e67e22"),
    2:  ("Industrial / Commercial",    "#95a5a6"),
    3:  ("Road / Rail Networks",       "#2c3e50"),
    4:  ("Airports",                   "#bdc3c7"),
    5:  ("Arable Land",                "#f1c40f"),
    6:  ("Permanent Crops",            "#d4ac0d"),
    7:  ("Pastures",                   "#27ae60"),
    8:  ("Mixed Agricultural",         "#82e0aa"),
    9:  ("Broad-leaved Forest",        "#1e8449"),
    10: ("Coniferous Forest",          "#145a32"),
    11: ("Shrubland / Transitional",   "#a9cce3"),
    12: ("Beaches / Bare Soil",        "#f0b27a"),
    13: ("Water Bodies",               "#2980b9"),
}

_CLASS_RGB = [
    tuple(int(h.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    for _, h in CORINE.values()
]

WAVELET_CANDIDATES = ["db4", "db2", "haar", "sym4", "coif2"]


# ══════════════════════════════════════════════════════════════════════════════
#  DWT TEXTURE & 9-FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def compute_wavelet_texture(
    img_array: np.ndarray, wavelet: str = "db4"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-level 2D Discrete Wavelet Transform texture analysis returning (E_high, E_low, E_ratio)."""
    gray = np.mean(img_array, axis=2).astype(np.float32) / 255.0
    H, W = gray.shape
    eps = 1e-9

    cA1, (cH1, cV1, cD1) = pywt.dwt2(gray, wavelet)
    cA2, _ = pywt.dwt2(cA1, wavelet)

    E_high = cH1**2 + cV1**2 + cD1**2
    E_low = cA2**2

    def _up(arr: np.ndarray) -> np.ndarray:
        return ndimage.zoom(arr, (H / arr.shape[0], W / arr.shape[1]), order=1)

    E_high_up = _up(E_high)
    E_low_up = _up(E_low)
    ratio_up = np.log1p(E_high_up / (E_low_up + eps))

    def _norm(x: np.ndarray) -> np.ndarray:
        lo, hi = float(x.min()), float(x.max())
        return ((x - lo) / (hi - lo + eps)).astype(np.float32)

    return _norm(E_high_up), _norm(E_low_up), _norm(ratio_up)


def extract_features(
    img_array: np.ndarray, wavelet: str = "db4"
) -> tuple[np.ndarray, tuple[int, int]]:
    """Build the 9-feature per-pixel matrix (H*W, 9) for K-Means clustering."""
    img = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    H, W = R.shape
    eps = 1e-6

    ndi_gr = (G - R) / (G + R + eps)
    ndi_bg = (B - G) / (B + G + eps)
    ndi_rb = (R - B) / (R + B + eps)

    brightness = (R + G + B) / 3.0
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    saturation = (max_c - min_c) / (max_c + eps)
    value = max_c

    E_high, E_low, E_ratio = compute_wavelet_texture(img_array, wavelet)

    stack = np.stack(
        [ndi_gr, ndi_bg, ndi_rb, brightness, saturation, value, E_high, E_low, E_ratio],
        axis=2,
    )
    return stack.reshape(H * W, 9), (H, W)


# ══════════════════════════════════════════════════════════════════════════════
#  WATERSHED WATER BODY SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def _prepare_water_context(img_array: np.ndarray) -> dict[str, np.ndarray]:
    """Precompute stabilized spectral, local-texture, and Sobel gradient maps once."""
    img = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = (R + G + B) / 3.0
    eps = 1e-6

    # Stabilized ratios prevent 8-bit quantization blow-up in ultra-dark shadowed water
    ndi_bg = (B - G) / (B + G + 0.08)
    ndi_rb = (R - B) / (R + B + 0.12)
    ndi_gr = (G - R) / (G + R + 0.08)
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    chroma = max_c - min_c
    sat = chroma / (max_c + 0.08)

    mu = ndimage.uniform_filter(gray, size=3)
    mu2 = ndimage.uniform_filter(gray * gray, size=3)
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    sx = ndimage.sobel(gray, axis=1)
    sy = ndimage.sobel(gray, axis=0)
    gradient = np.hypot(sx, sy)
    g_norm = (gradient / (gradient.max() + eps) * 255).astype(np.uint8)

    return {
        "R": R,
        "B": B,
        "gray": gray,
        "ndi_bg": ndi_bg,
        "ndi_rb": ndi_rb,
        "ndi_gr": ndi_gr,
        "chroma": chroma,
        "sat": sat,
        "local_std": local_std,
        "gradient": gradient,
        "g_norm": g_norm,
    }


def _watershed_from_context(
    ctx: dict[str, np.ndarray],
    seed_thresh: float = 0.06,
    min_area_px: int = 250,
    turbid_gray_max: float = 0.32,
    turbid_sat_max: float = 0.35,
    smooth_thresh: float = 0.032,
    bg_texture_thresh: float = 0.060,
) -> tuple[np.ndarray, np.ndarray]:
    """Run marker-based Watershed using precomputed image context; returns (water_mask, sure_water)."""
    gray = ctx["gray"]
    ndi_bg = ctx["ndi_bg"]
    ndi_rb = ctx["ndi_rb"]
    ndi_gr = ctx["ndi_gr"]
    sat = ctx["sat"]
    chroma = ctx["chroma"]
    local_std = ctx["local_std"]
    R, B = ctx["R"], ctx["B"]

    clear_water = (
        (ndi_bg > seed_thresh)
        & (ndi_rb < 0.02)
        & (gray < 0.58)
        & (local_std < smooth_thresh * 1.5)
    )
    dark_smooth_water = (
        (gray < 0.16)
        & ((R - B) < 0.055)
        & (local_std < smooth_thresh * 0.75)
    )
    turbid_water = (
        (gray < turbid_gray_max)
        & (ndi_rb < 0.05)
        & (local_std < smooth_thresh)
        & ((sat < turbid_sat_max) | (ndi_gr > 0.03) | (chroma < 0.07))
    )
    sure_water = clear_water | turbid_water | dark_smooth_water

    sure_bg = (
        ((ndi_rb > 0.07) & (gray > 0.14))
        | ((R - B) > 0.06)
        | (gray > 0.62)
        | (local_std > bg_texture_thresh)
    ) & ~sure_water

    if not sure_water.any():
        return np.zeros_like(gray, dtype=np.uint8), sure_water

    labeled_seeds, _ = ndimage.label(sure_water)
    markers = labeled_seeds.astype(np.int32)
    bg_id = int(markers.max()) + 1
    markers[sure_bg] = bg_id

    try:
        from skimage.segmentation import watershed as sk_watershed

        ws = sk_watershed(ctx["g_norm"], markers)
        flooded = (ws != bg_id) & (ws > 0)
    except ImportError:
        candidate = (ndi_bg > seed_thresh * 0.4) & (ndi_rb < 0.06) & (gray < 0.70)
        flood_zone = candidate & (ctx["local_std"] < smooth_thresh * 1.5)
        flooded = sure_water.copy()
        for _ in range(120):
            grown = ndimage.binary_dilation(flooded) & flood_zone
            if np.array_equal(grown, flooded):
                break
            flooded = grown

    lbl, n = ndimage.label(flooded)
    clean = np.zeros_like(flooded, dtype=bool)
    if n > 0:
        sizes = ndimage.sum(flooded, lbl, range(1, n + 1))
        for i, sz in enumerate(sizes):
            if sz >= min_area_px:
                clean[lbl == i + 1] = True

    # Fill only small interior holes (< min_area_px) so narrow bridges & islands stay intact
    filled = ndimage.binary_fill_holes(clean)
    holes = filled & ~clean
    hlbl, hn = ndimage.label(holes)
    if hn > 0:
        hsizes = ndimage.sum(holes, hlbl, range(1, hn + 1))
        for i, sz in enumerate(hsizes):
            if sz < min_area_px:
                clean[hlbl == i + 1] = True

    return clean.astype(np.uint8), sure_water


def compute_watershed_water(
    img_array: np.ndarray,
    seed_thresh: float = 0.06,
    min_area_px: int = 250,
    turbid_gray_max: float = 0.32,
    turbid_sat_max: float = 0.35,
    smooth_thresh: float = 0.032,
    bg_texture_thresh: float = 0.060,
) -> np.ndarray:
    """Marker-based Watershed water body segmentation (handles clear, teal, and dark turbid water)."""
    ctx = _prepare_water_context(img_array)
    mask, _ = _watershed_from_context(
        ctx,
        seed_thresh=seed_thresh,
        min_area_px=min_area_px,
        turbid_gray_max=turbid_gray_max,
        turbid_sat_max=turbid_sat_max,
        smooth_thresh=smooth_thresh,
        bg_texture_thresh=bg_texture_thresh,
    )
    return mask


# ══════════════════════════════════════════════════════════════════════════════
#  SATO-RIDGE + HOUGH TRANSFORM ROAD & BRIDGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _prepare_road_context(
    img_array: np.ndarray, water_mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Precompute multi-scale Sato tubeness, spectral priors, and water geometry once."""
    img = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray_f = (R + G + B) / 3.0
    H, W = gray_f.shape

    ndi_gr = (G - R) / (G + R + 0.08)
    ndi_rb = (R - B) / (R + B + 0.08)
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    sat = (max_c - min_c) / (max_c + 0.08)

    road_color_ok = (sat < 0.42) & (ndi_gr < 0.12) & (ndi_rb < 0.24)
    bridge_color_ok = (sat < 0.48) & (ndi_gr < 0.12)

    dark_tubes = sato(gray_f, sigmas=[1.2, 2.0, 3.0], black_ridges=True, mode="reflect")
    bright_tubes = sato(gray_f, sigmas=[1.5, 2.5, 4.0], black_ridges=False, mode="reflect")

    def _norm01(x: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(x, 99.5))
        return np.clip(x / (hi + 1e-6), 0.0, 1.0).astype(np.float32)

    dark_n = _norm01(dark_tubes)
    bright_n = _norm01(bright_tubes)

    if water_mask is not None and water_mask.any():
        w_bool = water_mask.astype(bool)
        w_u8 = water_mask.astype(np.uint8)
        w_dil1 = cv2.dilate(w_u8, np.ones((3, 3), np.uint8)) > 0
        w_ero1 = cv2.erode(w_u8, np.ones((3, 3), np.uint8)) > 0
        shore_rim = w_dil1 & ~w_ero1
        deep_water = cv2.erode(w_u8, np.ones((5, 5), np.uint8)) > 0
        near_water = cv2.dilate(w_u8, np.ones((15, 15), np.uint8)) > 0
    else:
        w_bool = np.zeros((H, W), dtype=bool)
        shore_rim = np.zeros((H, W), dtype=bool)
        deep_water = np.zeros((H, W), dtype=bool)
        near_water = np.zeros((H, W), dtype=bool)

    w_med = float(np.median(gray_f[w_bool])) if w_bool.any() else 0.15

    tube_land = np.maximum(dark_n, 0.50 * bright_n)
    tube_bridge = np.maximum(dark_n, 1.00 * bright_n)
    tube_score = np.where(near_water, tube_bridge, tube_land)

    bridge_cand = w_bool & (gray_f > w_med + 0.03) & bridge_color_ok & (tube_score > 0.12)
    land_ok = np.where(near_water, bridge_color_ok, road_color_ok)
    land_tube = np.where((~w_bool & land_ok) | bridge_cand, tube_score, 0.0)

    return {
        "gray_f": gray_f,
        "H": H,
        "W": W,
        "w_bool": w_bool,
        "w_med": w_med,
        "shore_rim": shore_rim,
        "deep_water": deep_water,
        "land_ok": land_ok,
        "tube_score": tube_score,
        "land_tube": land_tube,
    }


def _roads_from_context(
    ctx: dict[str, Any],
    min_line_length: int = 24,
    max_line_gap: int = 5,
    hough_threshold: int = 22,
    road_width_px: int = 2,
    ridge_pct: int = 75,
    acknowledge_bridges: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Extract validated road and bridge line segments from precomputed Sato context."""
    H, W = ctx["H"], ctx["W"]
    gray_f = ctx["gray_f"]
    w_bool = ctx["w_bool"]
    w_med = ctx["w_med"]
    shore_rim = ctx["shore_rim"]
    deep_water = ctx["deep_water"]
    land_ok = ctx["land_ok"]
    land_tube = ctx["land_tube"]

    nz = land_tube[land_tube > 0]
    if nz.size == 0:
        return np.zeros((H, W), dtype=np.uint8), []

    thresh = float(np.percentile(nz, ridge_pct))
    binary_ridges = land_tube >= thresh

    lbl, n = ndimage.label(binary_ridges)
    if n > 0:
        sizes = ndimage.sum(binary_ridges, lbl, range(1, n + 1))
        keep = np.zeros_like(binary_ridges)
        for i, sz in enumerate(sizes):
            if sz >= 12:
                keep[lbl == i + 1] = True
        binary_ridges = keep

    if not binary_ridges.any():
        return np.zeros((H, W), dtype=np.uint8), []

    skel = skeletonize(binary_ridges).astype(np.uint8) * 255
    skel_vote = cv2.dilate(skel, np.ones((3, 3), np.uint8))

    lines = cv2.HoughLinesP(
        skel_vote,
        rho=1,
        theta=np.pi / 180.0,
        threshold=int(hough_threshold),
        minLineLength=int(min_line_length),
        maxLineGap=int(max_line_gap),
    )

    road_mask = np.zeros((H, W), dtype=np.uint8)
    bridge_mask = np.zeros((H, W), dtype=np.uint8)
    if lines is None:
        return road_mask, []

    segs = []
    for seg in lines:
        x1, y1, x2, y2 = seg.reshape(-1)
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length >= min_line_length:
            segs.append((length, int(x1), int(y1), int(x2), int(y2)))
    segs.sort(reverse=True)

    ridge_tol = cv2.dilate(binary_ridges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    kept_meta: list[dict[str, Any]] = []

    def _near_land_or_edge(px: int, py: int) -> bool:
        if px <= 6 or px >= W - 7 or py <= 6 or py >= H - 7:
            return True
        y0, y1_ = max(0, py - 10), min(H, py + 11)
        x0, x1_ = max(0, px - 10), min(W, px + 11)
        return bool((~w_bool[y0:y1_, x0:x1_]).any())

    for length, x1, y1, x2, y2 in segs:
        n_pts = max(16, int(length))
        xs = np.clip(np.round(np.linspace(x1, x2, n_pts)).astype(int), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n_pts)).astype(int), 0, H - 1)

        ridge_hit = float(ridge_tol[ys, xs].mean())
        skel_hit = float((skel_vote[ys, xs] > 0).mean())
        if ridge_hit < 0.72 or skel_hit < 0.55:
            continue

        dx, dy = x2 - x1, y2 - y1
        nx = -dy / (length + 1e-6)
        ny = dx / (length + 1e-6)
        xp = np.clip(np.round(xs + 7.0 * nx).astype(int), 0, W - 1)
        yp = np.clip(np.round(ys + 7.0 * ny).astype(int), 0, H - 1)
        xm = np.clip(np.round(xs - 7.0 * nx).astype(int), 0, W - 1)
        ym = np.clip(np.round(ys - 7.0 * ny).astype(int), 0, H - 1)

        water_both_sides = float((w_bool[yp, xp] & w_bool[ym, xm]).mean())
        water_one_side_only = float((w_bool[yp, xp] ^ w_bool[ym, xm]).mean())

        water_frac = float(w_bool[ys, xs].mean())
        shore_frac = float(shore_rim[ys, xs].mean())
        color_frac = float(land_ok[ys, xs].mean())

        is_bridge = (water_both_sides > 0.25) or (water_frac > 0.15)
        if is_bridge:
            if not acknowledge_bridges:
                continue
            if water_both_sides < 0.20 and water_one_side_only > 0.45:
                continue
            if not (_near_land_or_edge(x1, y1) and _near_land_or_edge(x2, y2)):
                continue
            on_water = w_bool[ys, xs]
            deck_bright = (
                float((gray_f[ys[on_water], xs[on_water]] > w_med + 0.03).mean())
                if on_water.any()
                else 1.0
            )
            land_span = float((~w_bool[ys, xs]).mean())
            if land_span < 0.25 and deck_bright < 0.45:
                continue
            if color_frac < 0.45:
                continue
        else:
            if shore_frac > 0.30 and water_one_side_only > 0.40:
                continue
            if color_frac < 0.55:
                continue
            if float(np.std(gray_f[ys, xs])) > 0.17:
                continue

        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0)
        duplicate = False
        for k in kept_meta:
            d_ang = min(abs(ang - k["ang"]), 180.0 - abs(ang - k["ang"]))
            if d_ang < 12.0:
                kdx, kdy = k["x2"] - k["x1"], k["y2"] - k["y1"]
                denom = np.hypot(kdx, kdy) + 1e-6
                perp = np.abs(kdy * (xs - k["x1"]) - kdx * (ys - k["y1"])) / denom
                if float((perp < 4.5).mean()) > 0.60:
                    t = ((xs - k["x1"]) * kdx + (ys - k["y1"]) * kdy) / (denom * denom)
                    if float(((t >= -0.05) & (t <= 1.05)).mean()) > 0.55:
                        duplicate = True
                        break
        if duplicate:
            continue

        kept_meta.append(
            {
                "length": length,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "ang": ang,
                "is_bridge": is_bridge,
                "ridge_hit": ridge_hit,
                "tube_mean": float(ctx["tube_score"][ys, xs].mean()),
            }
        )
        target = bridge_mask if is_bridge else road_mask
        cv2.line(target, (x1, y1), (x2, y2), 255, thickness=max(1, int(road_width_px)))

    if w_bool.any():
        road_mask[deep_water] = 0
    return np.maximum(road_mask, bridge_mask), kept_meta


def compute_road_map(
    img_array: np.ndarray,
    water_mask: np.ndarray | None = None,
    min_line_length: int = 24,
    max_line_gap: int = 5,
    hough_threshold: int = 22,
    road_width_px: int = 2,
    ridge_pct: int = 75,
    acknowledge_bridges: bool = True,
) -> np.ndarray:
    """
    Sato-ridge + Probabilistic Hough Transform road & bridge detector.

    Replaces the raw Sobel percentile edges (which suffered from thick non-NMS
    blobs, shoreline false positives, dark-road clipping, and a broken angle
    filter) with multi-scale Sato tubular filtering + 1-px skeletonization +
    segment-level appearance, bridge, and collinearity validation.
    """
    ctx = _prepare_road_context(img_array, water_mask=water_mask)
    mask, _ = _roads_from_context(
        ctx,
        min_line_length=min_line_length,
        max_line_gap=max_line_gap,
        hough_threshold=hough_threshold,
        road_width_px=road_width_px,
        ridge_pct=ridge_pct,
        acknowledge_bridges=acknowledge_bridges,
    )
    return mask


# ══════════════════════════════════════════════════════════════════════════════
#  K-MEANS CENTROID → CORINE MAPPING & PIXEL CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def _centroid_to_corine(c: np.ndarray) -> int:
    """Map a raw 9-D cluster centroid vector to one of 14 CORINE class IDs."""
    ndi_gr, ndi_bg, ndi_rb = c[0], c[1], c[2]
    bright, sat, _ = c[3], c[4], c[5]
    hi_e, lo_e, ratio = c[6], c[7], c[8]

    if ndi_bg > 0.08 and ndi_rb < 0.02 and bright < 0.55:
        return 13
    if bright < 0.36 and sat < 0.18 and ndi_rb < 0.04 and ndi_gr < 0.06:
        return 13

    if ndi_gr > 0.12:
        if hi_e > 0.35:
            return 9
        if ratio > 0.45:
            return 10
        return 7
    if ndi_gr > 0.05:
        return 8 if hi_e < 0.25 else 6

    if ratio > 0.38 and hi_e > 0.28:
        if bright > 0.55:
            return 0
        if bright > 0.35:
            return 1
        return 2
    if ratio > 0.30 and hi_e > 0.20 and ndi_gr < 0.04:
        return 2
    # Shadowed dense urban canyons (dark, low chroma/greenness, moderate texture)
    if bright <= 0.28 and ndi_gr < 0.03 and sat < 0.22 and hi_e > 0.14:
        return 2

    if ndi_rb > 0.04 and lo_e > 0.44 and hi_e < 0.28:
        return 12

    if bright > 0.70 and sat < 0.10:
        return 4

    if bright > 0.28 and ndi_gr < 0.05:
        return 1

    if ndi_gr > 0.0 and bright > 0.25:
        return 5

    return 11


def _map_labels_to_corine(
    labels: np.ndarray,
    centers_scaled: np.ndarray,
    scaler: StandardScaler,
    H: int,
    W: int,
    water_mask: np.ndarray | None = None,
    road_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Remap cluster labels to CORINE IDs and apply water/road overrides."""
    centroids_raw = scaler.inverse_transform(centers_scaled)
    n_clusters = centers_scaled.shape[0]
    lut = np.array([_centroid_to_corine(centroids_raw[i]) for i in range(n_clusters)], dtype=np.uint8)
    classification = lut[labels].reshape(H, W)

    if water_mask is not None:
        classification[water_mask.astype(bool)] = 13
    if road_mask is not None:
        classification[road_mask > 127] = 3
    return classification


def classify_pixels(
    img_array: np.ndarray,
    water_mask: np.ndarray | None = None,
    road_mask: np.ndarray | None = None,
    n_clusters: int = 20,
    random_state: int = 42,
    wavelet: str = "db4",
    _progress: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """Over-cluster 9-D pixel descriptors via K-Means and map centroids to 14 CORINE classes."""
    def _upd(v: float, msg: str) -> None:
        if _progress:
            _progress(v, msg)

    _upd(0.05, "Building 9-feature stack (NDIs + DWT texture)…")
    feat_matrix, (H, W) = extract_features(img_array, wavelet)

    _upd(0.30, "Normalising feature space…")
    scaler = StandardScaler()
    X = scaler.fit_transform(feat_matrix)

    _upd(0.45, f"K-Means clustering k={n_clusters}…")
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300)
    labels = km.fit_predict(X)

    _upd(0.85, "Mapping cluster centroids → CORINE classes…")
    classification = _map_labels_to_corine(
        labels, km.cluster_centers_, scaler, H, W, water_mask=water_mask, road_mask=road_mask
    )
    _upd(1.0, "Done.")
    return classification


# ══════════════════════════════════════════════════════════════════════════════
#  AUTO-TUNE PARAMETER OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AutoTuneResult:
    """Stores optimal parameters, quality metrics, trial histories, and final outputs."""

    best_params: dict[str, Any]
    metrics: dict[str, float]
    water_trials: list[dict[str, Any]] = field(default_factory=list)
    wavelet_trials: list[dict[str, Any]] = field(default_factory=list)
    kmeans_trials: list[dict[str, Any]] = field(default_factory=list)
    road_trials: list[dict[str, Any]] = field(default_factory=list)
    water_mask: np.ndarray | None = None
    road_mask: np.ndarray | None = None
    classification: np.ndarray | None = None
    bridge_count: int = 0
    road_segment_count: int = 0
    elapsed_s: float = 0.0


def _score_water_mask(
    ctx: dict[str, np.ndarray], mask: np.ndarray, sure_water: np.ndarray
) -> dict[str, float]:
    """Unsupervised quality score for a candidate water segmentation mask."""
    w = mask.astype(bool)
    frac = float(w.mean())
    if frac < 0.005:
        # Check whether obvious smooth dark/blue pixels exist that shouldn't be missed
        potential = float(
            ((ctx["gray"] < 0.25) & (ctx["local_std"] < 0.025) & (ctx["ndi_rb"] < 0.04)).mean()
        )
        score = 0.35 if potential < 0.02 else max(0.05, 0.35 - potential * 1.5)
        return {"score": round(score, 4), "shore_align": 0.0, "homog": 0.0, "water_pct": round(frac * 100, 2)}

    if frac > 0.90:
        return {"score": 0.10, "shore_align": 0.0, "homog": 0.0, "water_pct": round(frac * 100, 2)}

    # 1. Shoreline gradient alignment (coastlines sit on strong gradient ridges)
    w_u8 = mask.astype(np.uint8)
    rim = (cv2.dilate(w_u8, np.ones((3, 3), np.uint8)) > 0) & ~w
    grad = ctx["gradient"]
    land_grad = float(np.mean(grad[~w])) + 1e-6
    shore_grad = float(np.mean(grad[rim])) if rim.any() else 0.0
    shore_align = float(np.clip(shore_grad / (land_grad * 1.6 + 1e-6), 0.0, 1.0))

    # 2. Intra-water texture smoothness vs land
    water_std = float(np.mean(ctx["local_std"][w]))
    homog = float(np.clip(1.0 - water_std / 0.055, 0.0, 1.0))

    # 3. Spectral + texture separation between water and land
    sep_gray = abs(float(np.mean(ctx["gray"][~w])) - float(np.mean(ctx["gray"][w])))
    sep_rb = abs(float(np.mean(ctx["ndi_rb"][~w])) - float(np.mean(ctx["ndi_rb"][w])))
    separation = float(np.clip((sep_gray * 2.5 + sep_rb * 2.0), 0.0, 1.0))

    # 4. Seed-to-flood expansion stability (penalize runaway flooding > 4x seeds)
    seed_frac = float(sure_water.mean()) + 1e-6
    expansion = frac / seed_frac
    stability = float(np.clip(1.0 - max(0.0, expansion - 2.2) / 4.0, 0.15, 1.0))

    score = 0.32 * shore_align + 0.36 * homog + 0.18 * separation + 0.14 * stability
    return {
        "score": round(float(score), 4),
        "shore_align": round(shore_align, 4),
        "homog": round(homog, 4),
        "water_pct": round(frac * 100, 2),
    }


def _score_wavelet(img_array: np.ndarray, wavelet: str) -> dict[str, float]:
    """Score how cleanly a DWT basis separates structured urban/edge zones from smooth regions."""
    hi, lo, ratio = compute_wavelet_texture(img_array, wavelet)
    spread = float(np.percentile(ratio, 90) - np.percentile(ratio, 10))
    std_r = float(np.std(ratio)) + 1e-6
    # Spatial coherence of E_ratio: real urban blocks retain variance after mild smoothing;
    # noisy 1-px spikes (e.g., Haar aliasing) collapse under smoothing.
    ratio_smooth = ndimage.gaussian_filter(ratio, sigma=2.0)
    coherence = float(np.clip(np.std(ratio_smooth) / std_r, 0.0, 1.0))
    hi_iqr = float(np.percentile(hi, 90) - np.percentile(hi, 25))
    score = (
        0.40 * min(1.0, spread / 0.45)
        + 0.30 * coherence
        + 0.20 * min(1.0, std_r / 0.18)
        + 0.10 * min(1.0, hi_iqr / 0.30)
    )
    return {
        "wavelet": wavelet,
        "score": round(float(score), 4),
        "ratio_spread": round(spread, 4),
        "coherence": round(coherence, 4),
    }


def _score_road_candidate(
    ctx: dict[str, Any], mask: np.ndarray, meta: list[dict[str, Any]]
) -> dict[str, float]:
    """Unsupervised quality score for a candidate road & bridge mask."""
    road_px = mask > 127
    frac = float(road_px.mean())
    n_segs = len(meta)
    n_bridges = sum(1 for m in meta if m["is_bridge"])

    if n_segs == 0 or frac < 0.0005:
        return {
            "score": 0.12,
            "precision": 0.0,
            "road_pct": round(frac * 100, 2),
            "segments": 0,
            "bridges": 0,
        }

    # 1. Mean Sato ridge + spectral alignment across kept segments
    precision = float(np.mean([m["ridge_hit"] * 0.6 + min(1.0, m["tube_mean"] * 2.5) * 0.4 for m in meta]))

    # 2. Network coverage balance (target ~0.8%–4.5% of image, scaled down if image is mostly water)
    land_frac = float((~ctx["w_bool"]).mean()) + 1e-6
    land_road_pct = 100.0 * frac / land_frac
    if land_road_pct < 0.3:
        density = land_road_pct / 0.3 * 0.5
    elif land_road_pct <= 5.5:
        density = 1.0 - abs(land_road_pct - 2.4) / 6.0
    else:
        density = max(0.1, 1.0 - (land_road_pct - 5.5) / 5.0)

    # 3. Mean segment length coherence + bridge recognition bonus
    mean_len = float(np.mean([m["length"] for m in meta]))
    len_score = float(np.clip((mean_len - 20.0) / 45.0, 0.2, 1.0))
    bridge_bonus = min(0.08, 0.04 * n_bridges)

    score = 0.45 * precision + 0.35 * density + 0.20 * len_score + bridge_bonus
    return {
        "score": round(float(score), 4),
        "precision": round(precision, 4),
        "road_pct": round(frac * 100, 2),
        "segments": n_segs,
        "bridges": n_bridges,
    }


def run_auto_tune(
    img_array: np.ndarray,
    random_state: int = 42,
    acknowledge_bridges: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> AutoTuneResult:
    """
    Search for the optimal Watershed, DWT Wavelet, K-Means k, and Hough Road
    parameters for the input image using unsupervised CV/clustering metrics,
    then run full-resolution classification with the winning parameters.
    """
    t0 = time.perf_counter()

    def _emit(payload: dict[str, Any]) -> None:
        if on_event:
            on_event(payload)

    # ── STAGE 1: Watershed Water Search ─────────────────────────────────────
    water_ctx = _prepare_water_context(img_array)
    water_grid = [
        {"seed_thresh": st, "turbid_gray_max": tg, "turbid_sat_max": ts, "min_area_px": ma}
        for st in (0.04, 0.08, 0.14)
        for (tg, ts) in ((0.25, 0.22), (0.32, 0.35), (0.38, 0.42))
        for ma in (200, 400)
    ]
    # Trim to 6 diverse representative configs for fast interactive runtime
    water_configs = [
        water_grid[0], water_grid[3], water_grid[4],
        water_grid[8], water_grid[10], water_grid[15],
    ]

    best_water_score = -1.0
    best_water_cfg = water_configs[0]
    best_water_mask = None
    best_water_metrics: dict[str, float] = {}
    water_trials: list[dict[str, Any]] = []

    for idx, cfg in enumerate(water_configs):
        wm, sw = _watershed_from_context(
            water_ctx,
            seed_thresh=cfg["seed_thresh"],
            min_area_px=cfg["min_area_px"],
            turbid_gray_max=cfg["turbid_gray_max"],
            turbid_sat_max=cfg["turbid_sat_max"],
        )
        m = _score_water_mask(water_ctx, wm, sw)
        trial = {**cfg, **m}
        water_trials.append(trial)
        if m["score"] > best_water_score:
            best_water_score = m["score"]
            best_water_cfg = cfg
            best_water_mask = wm
            best_water_metrics = m
        _emit({
            "stage": 1,
            "stage_name": "Watershed Water Search",
            "progress": 0.05 + 0.22 * ((idx + 1) / len(water_configs)),
            "trial_label": f"seed={cfg['seed_thresh']}, turbid_g={cfg['turbid_gray_max']}, min_px={cfg['min_area_px']}",
            "trial_score": m["score"],
            "best_label": f"seed={best_water_cfg['seed_thresh']}, turbid_g={best_water_cfg['turbid_gray_max']}, min_px={best_water_cfg['min_area_px']}",
            "best_score": best_water_score,
            "trial": trial,
        })

    # ── STAGE 2: DWT Wavelet & K-Means k Search ─────────────────────────────
    wavelet_trials: list[dict[str, Any]] = []
    best_wavelet = "db4"
    best_wavelet_score = -1.0
    for idx, wav in enumerate(WAVELET_CANDIDATES):
        wm_s = _score_wavelet(img_array, wav)
        wavelet_trials.append(wm_s)
        if wm_s["score"] > best_wavelet_score:
            best_wavelet_score = wm_s["score"]
            best_wavelet = wav
        _emit({
            "stage": 2,
            "stage_name": "DWT Wavelet & K-Means Search",
            "progress": 0.27 + 0.06 * ((idx + 1) / len(WAVELET_CANDIDATES)),
            "trial_label": f"wavelet={wav}",
            "trial_score": wm_s["score"],
            "best_label": f"wavelet={best_wavelet}",
            "best_score": best_wavelet_score,
            "trial": wm_s,
        })

    feat_matrix, (H, W) = extract_features(img_array, best_wavelet)
    scaler = StandardScaler()
    X_full = scaler.fit_transform(feat_matrix)

    rng = np.random.default_rng(random_state)
    n_total = X_full.shape[0]
    n_sub = min(8000, n_total)
    sub_idx = rng.choice(n_total, size=n_sub, replace=False) if n_total > n_sub else np.arange(n_total)
    X_sub = X_full[sub_idx]

    # Baseline variance (k=1 inertia on subsample) for reconstruction R^2
    inertia_1 = float(np.sum((X_sub - X_sub.mean(axis=0)) ** 2)) + 1e-6

    k_candidates = [10, 12, 15, 18, 20, 22, 25, 28, 30]
    raw_k_records: list[dict[str, Any]] = []
    mbk_centers: dict[int, np.ndarray] = {}

    for idx, k in enumerate(k_candidates):
        mbk = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            batch_size=2048,
            n_init=2,
            max_iter=80,
        )
        sub_labels = mbk.fit_predict(X_sub)
        mbk_centers[k] = mbk.cluster_centers_
        recon_r2 = float(np.clip(1.0 - float(mbk.inertia_) / inertia_1, 0.0, 1.0))

        sil_n = min(1400, n_sub)
        sil = float(silhouette_score(X_sub[:sil_n], sub_labels[:sil_n]))
        ch = float(calinski_harabasz_score(X_sub, sub_labels))

        rec = {
            "k": k,
            "recon_r2": round(recon_r2, 4),
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 1),
        }
        raw_k_records.append(rec)
        _emit({
            "stage": 2,
            "stage_name": "DWT Wavelet & K-Means Search",
            "progress": 0.33 + 0.30 * ((idx + 1) / len(k_candidates)),
            "trial_label": f"k={k} (R²={recon_r2:.3f}, sil={sil:.3f})",
            "trial_score": round(recon_r2, 4),
            "best_label": "evaluating…",
            "best_score": round(max(r["recon_r2"] for r in raw_k_records), 4),
            "trial": rec,
        })

    # Chord-Elbow (Kneedle) on the R²(k) image-replication curve + Silhouette balance
    r2_vals = np.array([r["recon_r2"] for r in raw_k_records], dtype=np.float32)
    k_vals = np.array([r["k"] for r in raw_k_records], dtype=np.float32)
    k_span = (k_vals - k_vals[0]) / (k_vals[-1] - k_vals[0] + 1e-6)
    chord = r2_vals[0] + k_span * (r2_vals[-1] - r2_vals[0])
    elbow_gain = np.maximum(0.0, r2_vals - chord)
    elbow_norm = elbow_gain / (elbow_gain.max() + 1e-6)

    sil_vals = np.array([r["silhouette"] for r in raw_k_records], dtype=np.float32)
    sil_norm = (sil_vals - sil_vals.min()) / (sil_vals.max() - sil_vals.min() + 1e-6)
    r2_norm = (r2_vals - r2_vals.min()) / (r2_vals.max() - r2_vals.min() + 1e-6)

    kmeans_trials: list[dict[str, Any]] = []
    best_k = 20
    best_k_score = -1.0
    best_k_metrics: dict[str, Any] = {}

    for i, rec in enumerate(raw_k_records):
        score = float(0.45 * float(elbow_norm[i]) + 0.35 * float(r2_norm[i]) + 0.20 * float(sil_norm[i]))
        trial = {**rec, "elbow_gain": round(float(elbow_gain[i]), 4), "score": round(score, 4)}
        kmeans_trials.append(trial)
        if score > best_k_score:
            best_k_score = score
            best_k = rec["k"]
            best_k_metrics = trial

    _emit({
        "stage": 2,
        "stage_name": "DWT Wavelet & K-Means Search",
        "progress": 0.64,
        "trial_label": f"Selected k={best_k}, wavelet={best_wavelet}",
        "trial_score": best_k_score,
        "best_label": f"k={best_k}, wavelet={best_wavelet}",
        "best_score": best_k_score,
        "trial": best_k_metrics,
    })

    # ── STAGE 3: Hough Road & Bridge Search ─────────────────────────────────
    road_ctx = _prepare_road_context(img_array, water_mask=best_water_mask)
    road_configs = [
        {"ridge_pct": rp, "min_line_length": mll, "max_line_gap": mlg, "hough_threshold": ht, "road_width_px": rw}
        for rp in (73, 77, 81)
        for mll in (22, 32)
        for (mlg, ht) in ((4, 20), (6, 26))
        for rw in (1, 2)
    ]
    # Sample 10 well-spread candidates
    step = max(1, len(road_configs) // 10)
    road_configs = road_configs[::step][:10]

    best_road_score = -1.0
    best_road_cfg = road_configs[0]
    best_road_mask = np.zeros((H, W), dtype=np.uint8)
    best_road_meta: list[dict[str, Any]] = []
    best_road_metrics: dict[str, Any] = {}
    road_trials: list[dict[str, Any]] = []

    for idx, cfg in enumerate(road_configs):
        rm, meta = _roads_from_context(
            road_ctx,
            min_line_length=cfg["min_line_length"],
            max_line_gap=cfg["max_line_gap"],
            hough_threshold=cfg["hough_threshold"],
            road_width_px=cfg["road_width_px"],
            ridge_pct=cfg["ridge_pct"],
            acknowledge_bridges=acknowledge_bridges,
        )
        m = _score_road_candidate(road_ctx, rm, meta)
        trial = {**cfg, **m}
        road_trials.append(trial)
        if m["score"] > best_road_score:
            best_road_score = m["score"]
            best_road_cfg = cfg
            best_road_mask = rm
            best_road_meta = meta
            best_road_metrics = m
        _emit({
            "stage": 3,
            "stage_name": "Hough Road & Bridge Optimization",
            "progress": 0.64 + 0.18 * ((idx + 1) / len(road_configs)),
            "trial_label": f"ridge_pct={cfg['ridge_pct']}, len={cfg['min_line_length']}, gap={cfg['max_line_gap']}, w={cfg['road_width_px']}",
            "trial_score": m["score"],
            "best_label": f"ridge_pct={best_road_cfg['ridge_pct']}, len={best_road_cfg['min_line_length']}, w={best_road_cfg['road_width_px']}",
            "best_score": best_road_score,
            "trial": trial,
        })

    # ── STAGE 4: Final Full-Image K-Means & CORINE Mapping ──────────────────
    _emit({
        "stage": 4,
        "stage_name": "Final Full-Image Classification",
        "progress": 0.86,
        "trial_label": f"Fitting full KMeans(k={best_k}) on {H*W:,} pixels…",
        "trial_score": best_k_score,
        "best_label": f"k={best_k}, wavelet={best_wavelet}",
        "best_score": best_k_score,
        "trial": None,
    })

    km_final = KMeans(
        n_clusters=best_k,
        init=mbk_centers[best_k],
        n_init=1,
        max_iter=150,
    )
    full_labels = km_final.fit_predict(X_full)
    classification = _map_labels_to_corine(
        full_labels,
        km_final.cluster_centers_,
        scaler,
        H,
        W,
        water_mask=best_water_mask,
        road_mask=best_road_mask,
    )

    inertia_full_1 = float(np.sum((X_full - X_full.mean(axis=0)) ** 2)) + 1e-6
    final_r2 = float(np.clip(1.0 - float(km_final.inertia_) / inertia_full_1, 0.0, 1.0))

    best_params = {
        "n_clusters": best_k,
        "wavelet": best_wavelet,
        "random_state": random_state,
        "seed_thresh": best_water_cfg["seed_thresh"],
        "turbid_gray_max": best_water_cfg["turbid_gray_max"],
        "turbid_sat_max": best_water_cfg["turbid_sat_max"],
        "min_water_px": best_water_cfg["min_area_px"],
        "ridge_pct": best_road_cfg["ridge_pct"],
        "min_line_length": best_road_cfg["min_line_length"],
        "max_line_gap": best_road_cfg["max_line_gap"],
        "hough_threshold": best_road_cfg["hough_threshold"],
        "road_width_px": best_road_cfg["road_width_px"],
        "acknowledge_bridges": acknowledge_bridges,
    }
    metrics = {
        "water_score": best_water_metrics.get("score", 0.0),
        "water_shore_align": best_water_metrics.get("shore_align", 0.0),
        "water_homogeneity": best_water_metrics.get("homog", 0.0),
        "wavelet_score": round(best_wavelet_score, 4),
        "kmeans_score": best_k_metrics.get("score", 0.0),
        "feature_recon_r2": round(final_r2, 4),
        "silhouette": best_k_metrics.get("silhouette", 0.0),
        "calinski_harabasz": best_k_metrics.get("calinski_harabasz", 0.0),
        "road_score": best_road_metrics.get("score", 0.0),
        "road_precision": best_road_metrics.get("precision", 0.0),
    }

    elapsed = round(time.perf_counter() - t0, 2)
    _emit({
        "stage": 4,
        "stage_name": "Final Full-Image Classification",
        "progress": 1.0,
        "trial_label": f"Completed in {elapsed:.2f}s",
        "trial_score": round(final_r2, 4),
        "best_label": f"k={best_k}, {best_wavelet}",
        "best_score": best_k_score,
        "trial": None,
    })

    return AutoTuneResult(
        best_params=best_params,
        metrics=metrics,
        water_trials=water_trials,
        wavelet_trials=wavelet_trials,
        kmeans_trials=kmeans_trials,
        road_trials=road_trials,
        water_mask=best_water_mask,
        road_mask=best_road_mask,
        classification=classification,
        bridge_count=sum(1 for m in best_road_meta if m["is_bridge"]),
        road_segment_count=len(best_road_meta),
        elapsed_s=elapsed,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def classification_to_rgb(cmap: np.ndarray) -> np.ndarray:
    """Convert a (H, W) CORINE ID map into an RGB uint8 visualization image."""
    H, W = cmap.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for cid, col in enumerate(_CLASS_RGB):
        rgb[cmap == cid] = col
    return rgb


def class_stats(cmap: np.ndarray) -> pd.DataFrame:
    """Compute per-class pixel counts and coverage percentages sorted descending."""
    total = cmap.size
    rows = []
    for cid, (name, color) in CORINE.items():
        n = int((cmap == cid).sum())
        if n:
            rows.append({
                "Class": name,
                "ID": cid,
                "Pixels": n,
                "Coverage (%)": round(100 * n / total, 2),
                "Color": color,
            })
    return (
        pd.DataFrame(rows)
        .sort_values("Coverage (%)", ascending=False)
        .reset_index(drop=True)
    )


def wavelet_debug_images(
    img_array: np.ndarray, wavelet: str
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return grayscale PIL debug images for DWT E_high, E_low, and E_ratio."""
    hi, lo, ratio = compute_wavelet_texture(img_array, wavelet)
    to8 = lambda a: Image.fromarray((a * 255).astype(np.uint8), "L")
    return to8(hi), to8(lo), to8(ratio)
