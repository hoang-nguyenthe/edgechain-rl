"""Chi phí mật mã đo thật (R4): thời gian verify chữ ký và kích thước tx theo lược đồ chữ ký.

Nguồn: data/pqc_benchmark.csv (liboqs 0.15 / OpenSSL trên Apple M1 Pro, trung vị 20 000 lần verify)
và data/hash_cost.csv (SHA-256 lô κ mẫu, đo bằng scripts/prepare_data.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict

import pandas as pd

from ..config import DATA_DIR


@dataclass(frozen=True)
class SchemeCost:
    """Thông số một lược đồ chữ ký (đơn vị: micro-giây trên lõi M1, byte)."""
    name: str
    verify_us: float       # trung vị thời gian verify một chữ ký
    sig_bytes: int         # kích thước chữ ký
    pk_bytes: int          # kích thước khóa công khai
    tx_bytes: int          # kích thước tx trên đường truyền (metadata 232 B + chữ ký)
    pq_secure: bool        # an toàn hậu lượng tử?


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
        raise KeyError(f"lược đồ chữ ký không có trong pqc_benchmark.csv: {name}; có: {sorted(s)}")
    return s[name]


@lru_cache(maxsize=None)
def hash_us_per_kib(path: str = str(DATA_DIR / "hash_cost.csv")) -> float:
    return float(pd.read_csv(path)["us_per_kib"].iloc[0])


def verify_cost_s(scheme: str, kappa: int, sample_bytes: int) -> float:
    """c^V (giây lõi M1) cho một tx: verify chữ ký + băm kiểm tra lô κ mẫu (C4)."""
    s = get_scheme(scheme)
    return (s.verify_us + hash_us_per_kib() * kappa * sample_bytes / 1024.0) * 1e-6


@lru_cache(maxsize=None)
def train_cost_s(batch: int = 16, path: str = str(DATA_DIR / "train_cost.csv")) -> float:
    """c^L (giây lõi M1) cho một mẫu, một epoch (MLP 71-64-32-10, torch CPU, đo thật)."""
    df = pd.read_csv(path)
    row = df[df["batch"] == batch]
    if row.empty:
        raise KeyError(f"không có batch={batch} trong train_cost.csv")
    return float(row["train_us_per_sample_median"].iloc[0]) * 1e-6
