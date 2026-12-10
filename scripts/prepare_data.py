"""Prepare calibration data for the data/ directory (run once).

1. Extract 1-second count sequences for 10 TON_IoT network sources (kind = network / network_attack)
   from arrival_traces.parquet (already preprocessed in the prior calibration stage), trim to the
   common window of the attack campaign [1556021415, 1556549129] and save as
   data/ton_iot_network_1s.parquet (one column per source, one row per second).
2. Measure SHA-256 time on a data batch (used for the "batch hash check" cost in c^V) and write
   data/hash_cost.csv.

Usage:  python scripts/prepare_data.py <path_to_arrival_traces.parquet>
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
T0, T1 = 1556021415, 1556549129  # common window (epoch seconds) of the network sources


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
