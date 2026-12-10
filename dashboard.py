"""Monitoring dashboard (R16) -- Streamlit, reads the SQLite/Parquet result store.

Run:  streamlit run dashboard.py -- --results results
(reads the ``results`` directory by default; you can set the EDGECHAIN_RESULTS
environment variable).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edgechain_rl.storage.store import ResultStore  # noqa: E402


def _results_dir() -> str:
    args = sys.argv[1:]
    if "--results" in args:
        return args[args.index("--results") + 1]
    return os.environ.get("EDGECHAIN_RESULTS", "results")


st.set_page_config(page_title="EdgeChain-RL", layout="wide")
st.title("EdgeChain-RL -- Monitoring simulation")
root = _results_dir()
if not Path(root, "results.db").exists():
    st.warning(f"No result store found at '{root}'. Please run `python -m edgechain_rl simulate` or `evaluate`.")
    st.stop()

store = ResultStore(root)
m = store.metrics(wide=True)
runs = store.runs()
st.caption(f"{len(runs)} runs in {store.db}")

scenarios = sorted(m["scenario"].unique())
sc = st.selectbox("Scenario", scenarios, key="scenario")
g = m[m.scenario == sc]
cols = [c for c in ["total_reward", "tx_finalized", "samples_trained", "client_round_rate", "inf_on_time_rate_high",
                    "inf_on_time_rate_low", "lat_finalize_slots", "util_cpu_mean", "util_bw_C", "switches"]
        if c in g.columns]
st.subheader("Policy comparison (average over seeds)")
summary = g.groupby("policy")[cols].mean().round(3)
st.dataframe(summary)
st.bar_chart(summary["total_reward"])

st.subheader("Time series for a single run")
r = runs[(runs.scenario == sc) & (runs.ts_path != "")]
if r.empty:
    st.info("No time series saved for this scenario.")
    st.stop()
rid = st.selectbox("Run", r["run_id"].tolist(), key="run")
ts = store.timeseries(rid)
st.markdown("**CPU allocation by role (share of node capacity working)**")
st.area_chart(ts.set_index("t")[["alloc_F_V", "alloc_F_L", "alloc_F_I", "alloc_F_A"]])
st.markdown("**Bandwidth: allocation and usage**")
st.line_chart(ts.set_index("t")[["bw_U", "bw_I", "bw_C", "bw_used_I", "bw_used_C"]])
st.markdown("**Queues**")
st.line_chart(ts.set_index("t")[["Q_tot", "P_tot", "IQ_high", "IQ_low"]])
st.markdown("**Tasks processed per slot**")
st.line_chart(ts.set_index("t")[["finalized", "inf_served_high", "inf_served_low"]])
st.markdown("**Reward per slot**")
st.line_chart(ts.set_index("t")[["r"]])
blocks = store.blocks(rid, chain="fl")
st.caption(f"FL sidechain ledger for this run: {len(blocks)} blocks")
