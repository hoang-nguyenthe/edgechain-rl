"""Measured crypto cost (R4): signature verification time and transaction size by signature scheme.

Source: data/pqc_benchmark.csv (liboqs 0.15 / OpenSSL on Apple M1 Pro, median of 20,000 verifications)
and data/hash_cost.csv (SHA-256 of kappa sample batches, measured with scripts/prepare_data.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict

import pandas as pd

from ..config import DATA_DIR


@dataclass(frozen=True)
class SchemeCost:
    """Parameters of a signature scheme (units: microseconds on M1 core, bytes)."""
    name: str
    verify_us: float       # median verification time for one signature
    sig_bytes: int         # signature size
    pk_bytes: int          # public key size
    tx_bytes: int          # transaction size on the wire (232 B metadata + signature)
    pq_secure: bool        # post-quantum secure?


@lru_cache(maxsize=None)
def load_schemes(path: str = str(DATA_DIR / "pqc_benchmark.csv")) -> Dict[str, SchemeCost]:
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        out[r["scheme"]] = SchemeCost(name=r["scheme"], verify_us=float(r["verify_us_median"]),
                                      sig_bytes=int(r["sig_bytes"]), pk_bytes=int(r["pk_bytes"]),
                                      tx_bytes=int(r["tx_bytes_on_wire"]), pq_secure=bool(r["pq_secure"]))
    return out


def get_scheme(name: str) -> SchemeCost:
    s = load_schemes()
    if name not in s:
        raise KeyError(f"signature scheme not found in pqc_benchmark.csv: {name}; available: {sorted(s)}")
    return s[name]


@lru_cache(maxsize=None)
def hash_us_per_kib(path: str = str(DATA_DIR / "hash_cost.csv")) -> float:
    return float(pd.read_csv(path)["us_per_kib"].iloc[0])


def verify_cost_s(scheme: str, kappa: int, sample_bytes: int) -> float:
    """c^V (seconds, M1 core) for one tx: signature verification + hashing to check a batch of kappa samples (C4)."""
    s = get_scheme(scheme)
    return (s.verify_us + hash_us_per_kib() * kappa * sample_bytes / 1024.0) * 1e-6


@lru_cache(maxsize=None)
def train_cost_s(batch: int = 16, path: str = str(DATA_DIR / "train_cost.csv")) -> float:
    """c^L (seconds, M1 core) for one sample, one epoch (MLP 71-64-32-10, torch CPU, measured)."""
    df = pd.read_csv(path)
    row = df[df["batch"] == batch]
    if row.empty:
        raise KeyError(f"no batch={batch} in train_cost.csv")
    return float(row["train_us_per_sample_median"].iloc[0]) * 1e-6
