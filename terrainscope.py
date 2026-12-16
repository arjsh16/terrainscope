# TerrainScope Aerial Terrain Mapping
# Authors: Arjun Sharma, Ansh Deshwal, Archi, Aryan Deshpande
# pip install -r requirements.txt
# To run: streamlit run terrainscope.py
# ─────────────────────────────────────────────────────────────────────────────

import io
import json
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from terrainscope_engine import (
    WAVELET_CANDIDATES,
    AutoTuneResult,
    class_stats,
    classification_to_rgb,
    classify_pixels,
    compute_road_map,
    compute_watershed_water,
    run_auto_tune,
    wavelet_debug_images,
)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & HELPERS
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="TerrainScope",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_stage_stepper(active_stage: int, done: bool = False) -> str:
    """Build a compact 4-stage pipeline status banner."""
    stages = [
        (1, "Watershed Search"),
        (2, "DWT & K-Means Search"),
        (3, "Hough Road & Bridge Search"),
        (4, "Final Classification"),
    ]
    parts = []
    for idx, label in stages:
        if done or idx < active_stage:
            parts.append(f"**[DONE] {idx}. {label}**")
        elif idx == active_stage:
            parts.append(f"**[RUNNING] {idx}. {label}**")
        else:
            parts.append(f"[PENDING] {idx}. {label}")
    return " -> ".join(parts)


def _format_params_table(params: dict, metrics: dict) -> pd.DataFrame:
    """Format winning Auto-Tune parameters and quality metrics for display."""
    rows = [
        {"Stage": "K-Means", "Parameter": "Clusters (k)", "Selected Value": str(params["n_clusters"]),
         "Quality Signal": f"R²={metrics['feature_recon_r2']:.4f} | Sil={metrics['silhouette']:.3f}"},
        {"Stage": "DWT Texture", "Parameter": "Wavelet Basis", "Selected Value": params["wavelet"],
         "Quality Signal": f"Texture Score={metrics['wavelet_score']:.4f}"},
        {"Stage": "Watershed", "Parameter": "Clear Seed (NDI_BG)", "Selected Value": f"{params['seed_thresh']:.2f}",
         "Quality Signal": f"Water Score={metrics['water_score']:.4f}"},
        {"Stage": "Watershed", "Parameter": "Turbid Gray / Sat Max",
         "Selected Value": f"{params['turbid_gray_max']:.2f} / {params['turbid_sat_max']:.2f}",
         "Quality Signal": f"Shore Align={metrics['water_shore_align']:.3f}"},
        {"Stage": "Watershed", "Parameter": "Min Water Area (px²)", "Selected Value": str(params["min_water_px"]),
         "Quality Signal": f"Homogeneity={metrics['water_homogeneity']:.3f}"},
        {"Stage": "Hough Roads", "Parameter": "Sato Ridge Percentile", "Selected Value": f"{params['ridge_pct']}%",
         "Quality Signal": f"Road Score={metrics['road_score']:.4f}"},
        {"Stage": "Hough Roads", "Parameter": "Min Line Len / Max Gap",
         "Selected Value": f"{params['min_line_length']} px / {params['max_line_gap']} px",
         "Quality Signal": f"Precision={metrics['road_precision']:.3f}"},
        {"Stage": "Hough Roads", "Parameter": "Hough Threshold / Width",
         "Selected Value": f"{params['hough_threshold']} votes / {params['road_width_px']} px",
         "Quality Signal": f"Bridges={'Enabled' if params['acknowledge_bridges'] else 'Off'}"},
    ]
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

last_tuned: dict = st.session_state.get("last_tuned_params", {})

with st.sidebar:
    st.title("TerrainScope")
    st.caption("Image processing & Auto-Tune engine")
    st.caption("By Arjun Sharma, Ansh Deshwal, Archi and Aryan Deshpande - CVIP Project")
    st.divider()

    mode = st.radio(
        "Model Mode",
        ["Auto-Tune (Recommended)", "Manual Parameters"],
        index=0,
        help="Auto-Tune searches Watershed, DWT, K-Means k, and Hough Road/Bridge values for each image.",
    )
    is_auto = mode.startswith("Auto-Tune")
    st.divider()

    if is_auto:
        st.subheader("Auto-Tune Settings")
        acknowledge_bridges = st.checkbox(
            "Acknowledge Bridges over Water",
            value=True,
            help="Detects linear bridges/causeways connecting land across water while rejecting shorelines & boat wakes.",
        )
        kmeans_seed = int(st.number_input("Random seed", value=42, step=1))
        st.info(
            "The optimizer evaluates:\n"
            "- **Watershed**: `seed_thresh`, `turbid_gray_max`, `turbid_sat_max`, `min_water_px`\n"
            "- **DWT + K-Means**: `wavelet` & optimal `k` (10-30)\n"
            "- **Hough Roads**: `ridge_pct`, `min_line_length`, `max_line_gap`, `hough_threshold`, `road_width_px`"
        )
    else:
        st.subheader("1. K-Means")
        n_clusters = st.slider(
            "Clusters k", 10, 30, int(last_tuned.get("n_clusters", 20)), 2,
            help="Over-cluster for granularity; each centroid maps to one of 14 CORINE classes.",
        )
        kmeans_seed = int(st.number_input("Random seed", value=int(last_tuned.get("random_state", 42)), step=1))
        default_wav = last_tuned.get("wavelet", "db4")
        wav_idx = WAVELET_CANDIDATES.index(default_wav) if default_wav in WAVELET_CANDIDATES else 0
        wavelet_opt = st.selectbox(
            "DWT Wavelet", WAVELET_CANDIDATES, wav_idx,
            help="db4 recommended for natural imagery.",
        )
        st.divider()

        st.subheader("2. Watershed Water")
        seed_thresh = st.slider(
            "Clear-water seed threshold (NDI_BG)",
            0.02, 0.35, float(last_tuned.get("seed_thresh", 0.06)), 0.01,
        )
        turbid_gray_max = st.slider(
            "Turbid water max brightness",
            0.15, 0.45, float(last_tuned.get("turbid_gray_max", 0.32)), 0.01,
        )
        turbid_sat_max = st.slider(
            "Turbid water max saturation",
            0.10, 0.50, float(last_tuned.get("turbid_sat_max", 0.35)), 0.01,
        )
        min_water_px = st.slider(
            "Min water-body area (px²)", 50, 2000, int(last_tuned.get("min_water_px", 250)), 50,
        )
        st.divider()

        st.subheader("3. Hough Roads & Bridges")
        enable_hough = st.checkbox("Enable Hough Road Detection", value=True)
        if enable_hough:
            acknowledge_bridges = st.checkbox(
                "Acknowledge Bridges over Water",
                value=bool(last_tuned.get("acknowledge_bridges", True)),
            )
            ridge_pct = st.slider("Sato ridge percentile", 65, 88, int(last_tuned.get("ridge_pct", 75)), 1)
            min_line = st.slider("Min line length (px)", 12, 100, int(last_tuned.get("min_line_length", 24)), 2)
            max_gap = st.slider("Max line gap (px)", 2, 20, int(last_tuned.get("max_line_gap", 5)), 1)
            hough_thresh = st.slider("Hough vote threshold", 10, 60, int(last_tuned.get("hough_threshold", 22)), 2)
            road_w = st.slider("Road width (px)", 1, 6, int(last_tuned.get("road_width_px", 2)), 1)
        else:
            acknowledge_bridges = False
            ridge_pct = min_line = max_gap = hough_thresh = road_w = None

    st.divider()
    st.subheader("Debug Layers")
    show_dwt = st.checkbox("Show DWT Energy Maps")
    show_water = st.checkbox("Show Watershed Mask")
    show_roads = st.checkbox("Show Hough Road & Bridge Mask")
    show_search = st.checkbox("Show Auto-Tune Search Curves", value=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN WORKSPACE
# ══════════════════════════════════════════════════════════════════════════════

st.header("Aerial Terrain Classification based on CORINE 14-Class")

uploaded = st.file_uploader(
    "Upload satellite / aerial RGB image",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
)

if uploaded is None:
    st.info("Upload a satellite or aerial image to begin.")
    st.stop()

# Load & resize
pil_orig = Image.open(uploaded).convert("RGB")
H0, W0 = np.array(pil_orig).shape[:2]
MAX_DIM = 512

if max(H0, W0) > MAX_DIM:
    scale = MAX_DIM / max(H0, W0)
    pil_rs = pil_orig.resize((int(W0 * scale), int(H0 * scale)), Image.LANCZOS)
    img = np.array(pil_rs)
    st.caption(f"Resized {W0}×{H0} → {img.shape[1]}×{img.shape[0]} for interactive performance.")
else:
    img = np.array(pil_orig)

H, W = img.shape[:2]
img_key = f"{uploaded.name}_{H}x{W}_{uploaded.size}"

active_wavelet = (
    st.session_state.get("last_tuned_params", {}).get("wavelet", "db4")
    if is_auto
    else wavelet_opt
)
if show_dwt:
    with st.expander(f"DWT Energy Maps ({active_wavelet})", expanded=False):
        hi_img, lo_img, r_img = wavelet_debug_images(img, active_wavelet)
        c1, c2, c3 = st.columns(3)
        c1.image(hi_img, caption="E_high (Level-1 details)\nBright = edges, facades, roads", use_container_width=True)
        c2.image(lo_img, caption="E_low (Level-2 approx)\nBright = smooth soil, water", use_container_width=True)
        c3.image(r_img, caption="log(E_high / E_low) E_ratio\nBright = URBAN | Dark = Soil / Water", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL EXECUTION WITH LIVE "MODEL AT WORK" TELEMETRY
# ══════════════════════════════════════════════════════════════════════════════

run_label = "Auto-Tune & Run TerrainScope" if is_auto else "Run TerrainScope (Manual)"
if st.button(run_label, type="primary", use_container_width=True):
    if is_auto:
        with st.status("Model at Work - Optimizing TerrainScope Parameters...", expanded=True) as status_box:
            stepper_ph = st.empty()
            prog_bar = st.progress(0.0)
            m1, m2, m3 = st.columns(3)
            stage_metric_ph = m1.empty()
            trial_metric_ph = m2.empty()
            best_metric_ph = m3.empty()
            live_chart_ph = st.empty()
            log_ph = st.empty()

            k_history: list[dict] = []
            stage_logs: list[str] = []
            run_state = {"last_stage": 0}
            t_start = time.perf_counter()

            def _on_event(ev: dict) -> None:
                st_idx = ev["stage"]
                stepper_ph.markdown(_render_stage_stepper(st_idx))
                prog_bar.progress(float(ev["progress"]))

                elapsed_now = time.perf_counter() - t_start
                stage_metric_ph.metric("Active Stage", f"{st_idx}/4 - {ev['stage_name']}", f"{elapsed_now:.1f}s elapsed")
                trial_metric_ph.metric("Evaluating Candidate", ev["trial_label"], f"Score: {ev['trial_score']:.4f}")
                best_metric_ph.metric("Best So Far", ev["best_label"], f"Best: {ev['best_score']:.4f}")

                prev_stage = run_state["last_stage"]
                if st_idx != prev_stage and prev_stage != 0:
                    stage_logs.append(f"[OK] Stage {prev_stage} locked in ({elapsed_now:.1f}s)")
                    log_ph.markdown(" | ".join(stage_logs))
                run_state["last_stage"] = st_idx

                tr = ev.get("trial")
                if st_idx == 2 and isinstance(tr, dict) and "k" in tr:
                    k_history.append(tr)
                    kdf = pd.DataFrame(k_history)
                    fig_live = go.Figure()
                    fig_live.add_trace(
                        go.Scatter(
                            x=kdf["k"], y=kdf["recon_r2"],
                            mode="lines+markers", name="Feature Replication R²",
                            line=dict(color="#2ecc71", width=2.5),
                        )
                    )
                    fig_live.update_layout(
                        title="Live K-Means Image Feature Replication Curve (R² vs k)",
                        xaxis_title="Clusters (k)", yaxis_title="Replication R²",
                        height=220, margin=dict(l=20, r=20, t=35, b=20),
                        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa",
                    )
                    live_chart_ph.plotly_chart(fig_live, use_container_width=True)

            auto_res: AutoTuneResult = run_auto_tune(
                img,
                random_state=kmeans_seed,
                acknowledge_bridges=acknowledge_bridges,
                on_event=_on_event,
            )
            stepper_ph.markdown(_render_stage_stepper(4, done=True))
            status_box.update(
                label=f"Auto-Tune Complete in {auto_res.elapsed_s:.2f}s - "
                      f"Selected k={auto_res.best_params['n_clusters']}, "
                      f"wavelet={auto_res.best_params['wavelet']}, "
                      f"R²={auto_res.metrics['feature_recon_r2']:.3f}",
                state="complete",
                expanded=False,
            )

        st.session_state["last_tuned_params"] = auto_res.best_params
        st.session_state["run_payload"] = {
            "img_key": img_key,
            "mode": "auto",
            "auto_res": auto_res,
            "water_mask": auto_res.water_mask,
            "road_mask": auto_res.road_mask,
            "classification": auto_res.classification,
        }
    else:
        with st.status("Model at Work - Running Manual Pipeline...", expanded=True) as status_box:
            prog = st.progress(0.0)
            msg_ph = st.empty()

            def _cb(v: float, msg: str) -> None:
                prog.progress(float(v))
                msg_ph.markdown(f"`[RUNNING] {msg}`")

            _cb(0.05, "Watershed: seeding clear + turbid water markers...")
            water_mask = compute_watershed_water(
                img,
                seed_thresh=seed_thresh,
                min_area_px=min_water_px,
                turbid_gray_max=turbid_gray_max,
                turbid_sat_max=turbid_sat_max,
            )

            road_mask = None
            if enable_hough:
                _cb(0.25, "Hough Transform: extracting Sato ridges & road/bridge lines...")
                road_mask = compute_road_map(
                    img,
                    water_mask=water_mask,
                    min_line_length=min_line,
                    max_line_gap=max_gap,
                    hough_threshold=hough_thresh,
                    road_width_px=road_w,
                    ridge_pct=ridge_pct,
                    acknowledge_bridges=acknowledge_bridges,
                )

            _cb(0.40, "K-Means: building 9-feature stack + clustering...")
            result = classify_pixels(
                img,
                water_mask=water_mask,
                road_mask=road_mask,
                n_clusters=n_clusters,
                random_state=kmeans_seed,
                wavelet=wavelet_opt,
                _progress=_cb,
            )
            prog.progress(1.0)
            status_box.update(label="Manual Classification Complete", state="complete", expanded=False)

        st.session_state["run_payload"] = {
            "img_key": img_key,
            "mode": "manual",
            "auto_res": None,
            "water_mask": water_mask,
            "road_mask": road_mask,
            "classification": result,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  RESULTS & OPTIMAL PARAMETER OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════

payload = st.session_state.get("run_payload")
if not payload or payload.get("img_key") != img_key:
    st.stop()

water_mask = payload["water_mask"]
road_mask = payload["road_mask"]
result = payload["classification"]
auto_res: AutoTuneResult | None = payload.get("auto_res")

if auto_res is not None:
    st.subheader("Optimal Model Parameters Selected")
    bp = auto_res.best_params
    mt = auto_res.metrics

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Optimal K", bp["n_clusters"], f"R² = {mt['feature_recon_r2']:.3f}")
    k2.metric("DWT Wavelet", bp["wavelet"], f"Score = {mt['wavelet_score']:.3f}")
    k3.metric("Water Seed / Turbid", f"{bp['seed_thresh']:.2f} / {bp['turbid_gray_max']:.2f}",
              f"Align = {mt['water_shore_align']:.2f}")
    k4.metric("Road Ridge / Min Len", f"{bp['ridge_pct']}% / {bp['min_line_length']} px",
              f"Prec = {mt['road_precision']:.2f}")
    k5.metric("Roads & Bridges", f"{auto_res.road_segment_count} segs",
              f"{auto_res.bridge_count} bridges")

    with st.expander("Full Auto-Tuned Parameter Table & Quality Scores", expanded=True):
        params_df = _format_params_table(bp, mt)
        st.dataframe(params_df, use_container_width=True, hide_index=True)

    if show_search:
        with st.expander("Auto-Tune Search Diagnostics (K-Means Curve, Watershed & Road Trials)", expanded=False):
            c_left, c_right = st.columns(2)
            kdf = pd.DataFrame(auto_res.kmeans_trials)
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=kdf["k"], y=kdf["recon_r2"], mode="lines+markers", name="Replication R²"))
            fig_k.add_trace(go.Scatter(x=kdf["k"], y=kdf["score"], mode="lines+markers", name="Composite Score"))
            fig_k.add_vline(x=bp["n_clusters"], line_dash="dash", line_color="#f1c40f",
                            annotation_text=f"Selected k={bp['n_clusters']}")
            fig_k.update_layout(
                title="K-Means Selection (Chord-Elbow + Silhouette + R²)",
                xaxis_title="k", yaxis_title="Score",
                height=300, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa",
            )
            c_left.plotly_chart(fig_k, use_container_width=True)

            wdf = pd.DataFrame(auto_res.wavelet_trials)
            fig_w = px.bar(wdf, x="wavelet", y="score", title="Wavelet Basis Texture Score", height=300)
            fig_w.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa")
            c_right.plotly_chart(fig_w, use_container_width=True)

            t1, t2 = st.columns(2)
            t1.caption("Watershed Candidate Trials")
            t1.dataframe(pd.DataFrame(auto_res.water_trials), use_container_width=True, height=220)
            t2.caption("Hough Road & Bridge Candidate Trials")
            t2.dataframe(pd.DataFrame(auto_res.road_trials), use_container_width=True, height=220)

# ── Visual Comparison ─────────────────────────────────────────────────────────
result_rgb = classification_to_rgb(result)
result_pil = Image.fromarray(result_rgb)

st.subheader("Results")
col_in, col_out = st.columns(2)
col_in.image(img, caption="Input: Satellite / Aerial Image", use_container_width=True)
col_out.image(result_pil, caption="Output: CORINE 14-Class Classification", use_container_width=True)

if show_water or (show_roads and road_mask is not None):
    d1, d2 = st.columns(2)
    if show_water:
        d1.subheader("Watershed Water Mask")
        d1.image(Image.fromarray(water_mask * 255, "L"),
                 caption="White = Watershed-detected water bodies", use_container_width=True)
    if show_roads and road_mask is not None:
        d2.subheader("Hough Road & Bridge Mask")
        d2.image(Image.fromarray(road_mask, "L"),
                 caption="White = Sato + Hough road & bridge segments", use_container_width=True)

# ── Statistics ────────────────────────────────────────────────────────────────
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

# ── Export ────────────────────────────────────────────────────────────────────
st.subheader("Export")
ex_cols = st.columns(3 if auto_res is not None else 2)

buf = io.BytesIO()
result_pil.save(buf, format="PNG")
ex_cols[0].download_button(
    "Classification Map (PNG)",
    buf.getvalue(),
    "terrainscope.png",
    "image/png",
)
ex_cols[1].download_button(
    "Statistics (CSV)",
    df[["Class", "Coverage (%)", "Pixels"]].to_csv(index=False).encode(),
    "terrainscope_stats.csv",
    "text/csv",
)
if auto_res is not None:
    tuned_export = json.dumps(
        {"best_params": auto_res.best_params, "metrics": auto_res.metrics},
        indent=2,
    ).encode()
    ex_cols[2].download_button(
        "Optimal Parameters (JSON)",
        tuned_export,
        "terrainscope_params.json",
        "application/json",
    )
