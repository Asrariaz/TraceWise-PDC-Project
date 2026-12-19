# app.py — TraceWise Frontend Dashboard (Streamlit)
# Run:  streamlit run app.py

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


st.set_page_config(page_title="TraceWise", layout="wide", page_icon="🔍")

st.title("🔍 TraceWise — Parallel Root-Cause Detection")
st.caption("CSC 418 · Parallel & Distributed Computing · RCAEval RE1 (Metrics-Only)")


with st.sidebar:
    st.header("⚙️ Configuration")
    workers = st.multiselect("Worker counts", [2, 4, 8, 16], default=[2, 4])
    repeats = st.slider("Repeats (median)", 1, 5, 2)
    run_btn = st.button("🚀 Run Benchmark", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def get_data():
    cases, meta = load_cases()
    return cases, meta


try:
    cases, meta = get_data()
except Exception as e:
    st.error(f"Dataset load fail: {e}")
    st.stop()

st.success(
    f"✅ Loaded **{meta['n_cases']}** cases · "
    f"{meta['n_services']} services · "
    f"{meta['has_truth']} with ground truth"
)

if run_btn:
    with st.spinner("Running sequential baseline..."):
        seq_times, seq_results = [], None
        for _ in range(repeats):
            out, dt = run_sequential(cases)
            seq_times.append(dt)
            seq_results = out
        seq_med = median_time(seq_times)
        seq_acc = {k: accuracy(seq_results, cases, k) for k in config.TOP_K_ACCURACY}

    parallel_rows = []
    prog = st.progress(0, text="Running parallel workers...")
    for i, w in enumerate(workers):
        times, results = [], None
        for _ in range(repeats):
            out, dt = run_parallel(cases, w)
            times.append(dt)
            results = out
        med = median_time(times)
        sp = speedup(seq_med, med)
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
        "sequential": {"time": seq_med, "accuracy": seq_acc},
        "parallel": parallel_rows,
    }
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(config.RESULTS_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

    st.subheader("📊 Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sequential Time", f"{seq_med:.3f}s")
    c2.metric("Top-1 Accuracy", f"{seq_acc.get(1, 0)*100:.1f}%")
    c3.metric("Top-3 Accuracy", f"{seq_acc.get(3, 0)*100:.1f}%")
    if parallel_rows:
        best = max(parallel_rows, key=lambda r: r["speedup"])
        c4.metric("Best Speedup", f"{best['speedup']:.2f}x",
                  f"@ {best['workers']} workers")

    if parallel_rows:
        st.subheader("⏱️ Execution Time Comparison")
        fig1 = go.Figure()
        fig1.add_bar(name="Sequential", x=["Sequential"], y=[seq_med],
                     marker_color="#636EFA")
        fig1.add_bar(name="Parallel",
                     x=[f"{r['workers']} workers" for r in parallel_rows],
                     y=[r["time"] for r in parallel_rows],
                     marker_color="#EF553B")
        fig1.update_layout(yaxis_title="Time (s)", height=380)
        st.plotly_chart(fig1, use_container_width=True)

        colA, colB = st.columns(2)
        with colA:
            st.subheader("🚀 Speedup vs Workers")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=[r["workers"] for r in parallel_rows],
                y=[r["speedup"] for r in parallel_rows],
                mode="lines+markers", name="Measured",
                line=dict(color="#00CC96", width=3)))
            fig2.add_trace(go.Scatter(
                x=[r["workers"] for r in parallel_rows],
                y=[r["workers"] for r in parallel_rows],
                mode="lines", name="Ideal (linear)",
                line=dict(dash="dash", color="gray")))
            fig2.update_layout(xaxis_title="Workers", yaxis_title="Speedup",
                               height=350)
            st.plotly_chart(fig2, use_container_width=True)

        with colB:
            st.subheader("📈 Parallel Efficiency")
            fig3 = go.Figure(go.Bar(
                x=[f"{r['workers']}w" for r in parallel_rows],
                y=[r["efficiency"] for r in parallel_rows],
                marker_color="#AB63FA",
                text=[f"{r['efficiency']*100:.1f}%" for r in parallel_rows],
                textposition="outside"))
            fig3.update_layout(yaxis_title="Efficiency", yaxis_range=[0, 1.1],
                               height=350)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("🎯 Diagnostic Quality & Parity")
        df_view = pd.DataFrame(parallel_rows)
        df_view.columns = ["Workers", "Time (s)", "Speedup", "Efficiency",
                           "Top-1 Acc", "Top-3 Acc", "Parity"]
        st.dataframe(df_view.style.format({
            "Time (s)": "{:.3f}", "Speedup": "{:.2f}x",
            "Efficiency": "{:.2f}", "Top-1 Acc": "{:.3f}",
            "Top-3 Acc": "{:.3f}",
        }), use_container_width=True)

        if all(r["parity"] for r in parallel_rows):
            st.success("✅ Parity = TRUE — parallel ranking identical to sequential.")
        else:
            st.warning("⚠️ Parity mismatch detected — check scoring logic.")

st.subheader("🔎 Inspect a Single Case Ranking")
case_names = [c["name"] for c in cases]
chosen = st.selectbox("Pick a case", case_names[:200])
case = cases[case_names.index(chosen)]
_, ranked = score_case(case)

ranked_df = pd.DataFrame(ranked, columns=["Service", "Suspicion Score"])
ranked_df.insert(0, "Rank", range(1, len(ranked_df) + 1))
st.dataframe(ranked_df, use_container_width=True)

if case.get("truth"):
    if ranked and case["truth"] == ranked[0][0]:
        st.success(f"✅ Ground truth `{case['truth']}` — predicted #1 (CORRECT)")
    elif case["truth"] in [s for s, _ in ranked[:3]]:
        st.info(f"ℹ️ Ground truth `{case['truth']}` — found in Top-3")
    else:
        st.warning(f"❌ Ground truth `{case['truth']}` — not in Top-3")