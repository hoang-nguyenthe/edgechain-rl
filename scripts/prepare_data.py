"""Chuẩn bị dữ liệu hiệu chỉnh cho thư mục data/ (chạy một lần).

1. Trích chuỗi đếm 1 giây của 10 nguồn mạng TON_IoT (kind = network / network_attack) từ
   arrival_traces.parquet (đã tiền xử lý ở giai đoạn hiệu chỉnh trước), cắt về cửa sổ chung của
   chiến dịch tấn công [1556021415, 1556549129] và lưu thành data/ton_iot_network_1s.parquet
   (mỗi cột một nguồn, mỗi dòng một giây).
2. Đo thời gian SHA-256 trên lô dữ liệu (dùng cho chi phí "kiểm băm lô" trong c^V) và ghi
   data/hash_cost.csv.

Cách chạy:  python scripts/prepare_data.py <đường_dẫn_arrival_traces.parquet>
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
T0, T1 = 1556021415, 1556549129  # cửa sổ chung (giây epoch) của các nguồn mạng


def build_trace(src: str) -> pd.DataFrame:
    df = pd.read_parquet(src, columns=["source", "kind", "t_epoch", "count"])
    df = df[df["kind"].isin(["network", "network_attack"])]
    df = df[(df["t_epoch"] >= T0) & (df["t_epoch"] <= T1)]
    T = T1 - T0 + 1
    cols = {}
    for name, g in df.groupby("source"):
        c = np.bincount((g["t_epoch"] - T0).to_numpy(), weights=g["count"].to_numpy(), minlength=T)
        cols[name] = c.astype(np.int32)
    return pd.DataFrame(cols)


def measure_hash(kappa: int = 32, sample_bytes: int = 1024, reps: int = 20000) -> dict:
    buf = os.urandom(kappa * sample_bytes)
    for _ in range(1000):
        hashlib.sha256(buf).digest()
    t = time.perf_counter()
    for _ in range(reps):
        hashlib.sha256(buf).digest()
    us = (time.perf_counter() - t) / reps * 1e6
    return {"bytes": kappa * sample_bytes, "sha256_us": us, "us_per_kib": us / (kappa * sample_bytes / 1024),
            "machine": platform.machine(), "processor": platform.processor() or "arm"}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        tr = build_trace(sys.argv[1])
        tr.to_parquet(DATA / "ton_iot_network_1s.parquet", compression="zstd", index=False)
        print("trace", tr.shape, "mean/s", tr.mean().round(3).to_dict())
    h = measure_hash()
    pd.DataFrame([h]).to_csv(DATA / "hash_cost.csv", index=False)
    print("hash", h)
