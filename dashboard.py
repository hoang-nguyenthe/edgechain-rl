"""Dashboard theo dõi (R16) — Streamlit, đọc kho kết quả SQLite/Parquet.

Chạy:  streamlit run dashboard.py -- --results results
(mặc định đọc thư mục ``results``; có thể đặt biến môi trường EDGECHAIN_RESULTS).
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
st.title("EdgeChain-RL — theo dõi mô phỏng")
root = _results_dir()
if not Path(root, "results.db").exists():
    st.warning(f"Chưa có kho kết quả tại '{root}'. Hãy chạy `python -m edgechain_rl simulate` hoặc `evaluate`.")
    st.stop()

store = ResultStore(root)
m = store.metrics(wide=True)
runs = store.runs()
st.caption(f"{len(runs)} lần chạy trong {store.db}")

scenarios = sorted(m["scenario"].unique())
sc = st.selectbox("Kịch bản", scenarios, key="scenario")
g = m[m.scenario == sc]
cols = [c for c in ["total_reward", "tx_finalized", "samples_trained", "client_round_rate", "inf_on_time_rate_high",
                    "inf_on_time_rate_low", "lat_finalize_slots", "util_cpu_mean", "util_bw_C", "switches"]
        if c in g.columns]
st.subheader("So sánh chính sách (trung bình theo seed)")
summary = g.groupby("policy")[cols].mean().round(3)
st.dataframe(summary)
st.bar_chart(summary["total_reward"])

st.subheader("Chuỗi thời gian một lần chạy")
r = runs[(runs.scenario == sc) & (runs.ts_path != "")]
if r.empty:
    st.info("Kịch bản này chưa có chuỗi thời gian được lưu.")
    st.stop()
rid = st.selectbox("Lần chạy", r["run_id"].tolist(), key="run")
ts = store.timeseries(rid)
st.markdown("**Phân bổ CPU theo vai trò (tỉ lệ năng lực node làm việc)**")
st.area_chart(ts.set_index("t")[["alloc_F_V", "alloc_F_L", "alloc_F_I", "alloc_F_A"]])
st.markdown("**Băng thông: cấp phát và sử dụng**")
st.line_chart(ts.set_index("t")[["bw_U", "bw_I", "bw_C", "bw_used_I", "bw_used_C"]])
st.markdown("**Hàng đợi**")
st.line_chart(ts.set_index("t")[["Q_tot", "P_tot", "IQ_high", "IQ_low"]])
st.markdown("**Tác vụ xử lý mỗi slot**")
st.line_chart(ts.set_index("t")[["finalized", "inf_served_high", "inf_served_low"]])
st.markdown("**Phần thưởng mỗi slot**")
st.line_chart(ts.set_index("t")[["r"]])
blocks = store.blocks(rid, chain="fl")
st.caption(f"Sổ cái FL sidechain của lần chạy: {len(blocks)} block")
