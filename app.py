# app.py — TraceWise Root-Cause Analysis Console
# Run:  python -m streamlit run app.py

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import config
from dataset import load_cases
from runner import run_sequential, run_parallel
from evaluate import accuracy, parity, speedup, efficiency, median_time
from scoring import score_case

st.set_page_config(page_title="TraceWise Console", layout="wide",
                   initial_sidebar_state="expanded")

# Clean, flat, engineering-tool styling (no glossy cards or AI-looking gradients)
st.markdown("""
<style>
.stApp {
    background-color: #f4f5f7;
    color: #1f2328;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}
h1, h2, h3 {
    color: #1f2328;
    font-weight: 600;
    letter-spacing: -0.01em;
}
.mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.metric-row {
    display: flex;
    gap: 12px;
    margin: 12px 0 18px 0;
}
.metric-box {
    flex: 1;
    background: #ffffff;
    border: 1px solid #d0d7de;
    padding: 10px 14px;
}
.metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #57606a;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.metric-val {
    font-size: 20px;
    font-weight: 600;
    color: #1f2328;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    margin-top: 2px;
}
.svc-card {
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-left: 4px solid #8c959f;
    padding: 8px 10px;
    margin-bottom: 4px;
}
.svc-high  { border-left-color: #cf222e; }
.svc-mid   { border-left-color: #9a6700; }
.svc-ok    { border-left-color: #1a7f37; }
.svc-name  { font-weight: 600; font-size: 13px; color: #1f2328; }
.svc-sub   { font-size: 11px; color: #57606a; font-family: monospace; }
div.stButton > button {
    border-radius: 3px;
    border: 1px solid #d0d7de;
    background: #ffffff;
    color: #1f2328;
    font-size: 12px;
    padding: 3px 10px;
    height: 28px;
}
div.stButton > button:hover {
    border-color: #0969da;
    color: #0969da;
    background: #f6f8fa;
}
hr {
    border: none;
    border-top: 1px solid #d0d7de;
    margin: 1.2rem 0;
}
</style>
""", unsafe_allow_html=True)

st.title("TraceWise")
st.caption("Parallel Root-Cause Detection · RCAEval RE1 (Metrics-Only) · CSC 418")

@st.cache_data(show_spinner=False)
def get_data():
    cases, meta = load_cases()
    return cases, meta

try:
    cases, meta = get_data()
except Exception as e:
    st.error(f"Dataset load failed: {e}")
    st.stop()

st.markdown(
    f"<span class='mono' style='font-size:12px;color:#57606a'>"
    f"DATASET: {meta['n_cases']} cases | {meta['n_services']} services | "
    f"{meta['has_truth']} labeled</span>",
    unsafe_allow_html=True
)

with st.sidebar:
    st.subheader("Run Configuration")
    workers = st.multiselect("Worker counts", [2, 4, 8, 16], default=[2, 4])
    repeats = st.slider("Repeats (median)", 1, 5, 2)
    run_btn = st.button("Run Benchmark", type="primary", use_container_width=True)

# =========================================================
# CASE INSPECTION
# =========================================================
st.markdown("---")
st.subheader("1. Case Inspection")

if "svc_pick" not in st.session_state:
    st.session_state["svc_pick"] = None

case_names = [c["name"] for c in cases]
chosen = st.selectbox("Failure case", case_names[:200])
case = cases[case_names.index(chosen)]
case_df = case["df"]
service_cols = case["service_cols"]

by_service = {}
for c, s in service_cols.items():
    by_service.setdefault(s, []).append(c)

num = case_df[list(service_cols.keys())].apply(pd.to_numeric, errors="coerce")
n = len(num)
base = num.iloc[: max(1, int(n * 0.3))]
fault = num.iloc[-max(1, int(n * 0.3)):]

svc_activity = {}
for svc, cols in by_service.items():
    vals = []
    for c in cols:
        b = base[c].dropna()
        f = fault[c].dropna()
        if len(b) < 2 or len(f) < 2:
            continue
        bm, bs = float(b.mean()), float(b.std())
        fm = float(f.mean())
        if bs <= 1e-6:
            bs = 1e-6
        vals.append(abs(fm - bm) / bs)
    svc_activity[svc] = float(np.mean(vals)) if vals else 0.0

_, ranked = score_case(case)
truth = case.get("truth")

service_list = sorted(svc_activity.keys(),
                      key=lambda s: svc_activity[s], reverse=True)

st.markdown("<span class='mono' style='font-size:12px'>SERVICE ANOMALY MATRIX</span>",
            unsafe_allow_html=True)

cols_per_row = 5
for i in range(0, len(service_list), cols_per_row):
    row = service_list[i:i + cols_per_row]
    row_cols = st.columns(cols_per_row)
    for j, svc in enumerate(row):
        a = svc_activity[svc]
        if a >= 2.0:
            cls = "svc-high"
        elif a >= 0.75:
            cls = "svc-mid"
        else:
            cls = "svc-ok"
        with row_cols[j]:
            st.markdown(
                f"<div class='svc-card {cls}'>"
                f"<div class='svc-name'>{svc}</div>"
                f"<div class='svc-sub'>z={a:.2f}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if st.button("Inspect", key=f"btn_{svc}"):
                st.session_state["svc_pick"] = svc

if st.session_state["svc_pick"] not in by_service:
    st.session_state["svc_pick"] = service_list[0]
svc_pick = st.session_state["svc_pick"]

col_chart, col_rank = st.columns([3, 2])

with col_chart:
    st.markdown(
        f"<span class='mono' style='font-size:12px'>METRICS: {svc_pick}</span>",
        unsafe_allow_html=True
    )
    cols = by_service.get(svc_pick, [])
    if cols:
        fig = go.Figure()
        x_axis = case_df["time"] if "time" in case_df.columns else case_df.index
        for c in cols:
            fig.add_trace(go.Scatter(
                x=x_axis,
                y=pd.to_numeric(case_df[c], errors="coerce"),
                mode="lines", name=c,
                line=dict(width=1.5),
            ))
        fig.update_layout(
            height=280,
            margin=dict(t=10, b=10, l=10, r=10),
            legend=dict(orientation="h", y=-0.25),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#f4f5f7",
            font=dict(color="#1f2328", size=11),
            xaxis=dict(gridcolor="#eaeef2"),
            yaxis=dict(gridcolor="#eaeef2"),
        )
        st.plotly_chart(fig, use_container_width=True)

with col_rank:
    st.markdown("<span class='mono' style='font-size:12px'>RANKING (TOP 5)</span>",
                unsafe_allow_html=True)
    ranked_df = pd.DataFrame(ranked[:5], columns=["Service", "Score"])
    ranked_df.insert(0, "#", range(1, len(ranked_df) + 1))
    st.dataframe(ranked_df, use_container_width=True, hide_index=True)

    if truth is not None:
        if st.button("Reveal Ground Truth"):
            top1 = ranked[0][0] if ranked else None
            top3 = [s for s, _ in ranked[:3]]
            if truth == top1:
                st.success(f"GROUND TRUTH: {truth} — ranked #1")
            elif truth in top3:
                st.info(f"GROUND TRUTH: {truth} — in top 3")
            else:
                st.warning(f"GROUND TRUTH: {truth} — missed top 3")

# =========================================================
# BENCHMARK RESULTS
# =========================================================
st.markdown("---")
st.subheader("2. Execution Benchmark")

prev = None
if os.path.exists(config.RESULTS_FILE):
    try:
        with open(config.RESULTS_FILE) as f:
            prev = json.load(f)
    except Exception:
        prev = None

if prev is not None and not run_btn:
    seq_t = prev["sequential"]["time"]
    seq_acc = prev["sequential"]["accuracy"]
    parallel_rows = prev["parallel"]
else:
    parallel_rows = []
    seq_t = None
    seq_acc = None

if run_btn:
    with st.spinner("Running sequential baseline..."):
        seq_times, seq_results = [], None
        for _ in range(repeats):
            out, dt = run_sequential(cases)
            seq_times.append(dt)
            seq_results = out
        seq_t = median_time(seq_times)
        seq_acc = {k: accuracy(seq_results, cases, k) for k in config.TOP_K_ACCURACY}

    prog = st.progress(0, text="Running parallel workers...")
    parallel_rows = []
    for i, w in enumerate(workers):
        times, results = [], None
        for _ in range(repeats):
            out, dt = run_parallel(cases, w)
            times.append(dt)
            results = out
        med = median_time(times)
        sp = speedup(seq_t, med)
        eff = efficiency(sp, w)
        acc = {k: accuracy(results, cases, k) for k in config.TOP_K_ACCURACY}
        par = parity(seq_results, results)
        parallel_rows.append({
            "workers": w, "time": med, "speedup": sp, "efficiency": eff,
            "top1": acc.get(1, float("nan")),
            "top3": acc.get(3, float("nan")),
            "parity": par,
        })
        prog.progress((i + 1) / max(1, len(workers)), text=f"workers={w} done")
    prog.empty()

    report = {
        "dataset": {k: v for k, v in meta.items() if k != "files"},
        "sequential": {"time": seq_t, "accuracy": seq_acc},
        "parallel": parallel_rows,
    }
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(config.RESULTS_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

if seq_t is not None:
    best = max(parallel_rows, key=lambda r: r["speedup"]) if parallel_rows else None
    best_str = f"{best['speedup']:.2f}x @ {best['workers']}w" if best else "—"

    st.markdown(f"""
    <div class='metric-row'>
        <div class='metric-box'>
            <div class='metric-label'>Sequential Time</div>
            <div class='metric-val'>{seq_t:.2f}s</div>
        </div>
        <div class='metric-box'>
            <div class='metric-label'>Top-1 Accuracy</div>
            <div class='metric-val'>{seq_acc.get(1,0)*100:.1f}%</div>
        </div>
        <div class='metric-box'>
            <div class='metric-label'>Top-3 Accuracy</div>
            <div class='metric-val'>{seq_acc.get(3,0)*100:.1f}%</div>
        </div>
        <div class='metric-box'>
            <div class='metric-label'>Best Speedup</div>
            <div class='metric-val'>{best_str}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if parallel_rows:
        colA, colB = st.columns(2)

        with colA:
            st.markdown("<span class='mono' style='font-size:12px'>SPEEDUP vs WORKERS</span>",
                        unsafe_allow_html=True)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=[r["workers"] for r in parallel_rows],
                y=[r["speedup"] for r in parallel_rows],
                mode="lines+markers", name="Measured",
                line=dict(color="#0969da", width=2),
            ))
            fig2.add_trace(go.Scatter(
                x=[r["workers"] for r in parallel_rows],
                y=[r["workers"] for r in parallel_rows],
                mode="lines", name="Ideal linear",
                line=dict(dash="dash", color="#8c959f"),
            ))
            fig2.update_layout(
                height=280,
                margin=dict(t=10, b=20, l=10, r=10),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#f4f5f7",
                font=dict(color="#1f2328", size=11),
                xaxis=dict(title="Workers", gridcolor="#eaeef2"),
                yaxis=dict(title="Speedup", gridcolor="#eaeef2"),
            )
            st.plotly_chart(fig2, use_container_width=True)

        with colB:
            st.markdown("<span class='mono' style='font-size:12px'>PARALLEL EFFICIENCY</span>",
                        unsafe_allow_html=True)
            fig3 = go.Figure(go.Bar(
                x=[f"{r['workers']}w" for r in parallel_rows],
                y=[r["efficiency"] for r in parallel_rows],
                marker_color="#57606a",
                text=[f"{r['efficiency']*100:.0f}%" for r in parallel_rows],
                textposition="outside",
            ))
            fig3.update_layout(
                height=280,
                margin=dict(t=10, b=20, l=10, r=10),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#f4f5f7",
                font=dict(color="#1f2328", size=11),
                yaxis=dict(title="Efficiency", range=[0, 1.1], gridcolor="#eaeef2"),
            )
            st.plotly_chart(fig3, use_container_width=True)

        st.markdown("<span class='mono' style='font-size:12px'>BENCHMARK TABLE</span>",
                    unsafe_allow_html=True)
        view = pd.DataFrame(parallel_rows)
        view.columns = ["Workers", "Time (s)", "Speedup", "Efficiency",
                        "Top-1", "Top-3", "Parity"]
        st.dataframe(view.style.format({
            "Time (s)": "{:.3f}", "Speedup": "{:.2f}x",
            "Efficiency": "{:.2f}", "Top-1": "{:.3f}", "Top-3": "{:.3f}",
        }), use_container_width=True, hide_index=True)

        if all(r["parity"] for r in parallel_rows):
            st.success("Parity check passed: parallel ranking matches sequential.")
        else:
            st.warning("Parity mismatch detected.")