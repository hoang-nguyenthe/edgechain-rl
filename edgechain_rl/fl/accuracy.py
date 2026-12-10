"""Mô hình accuracy CHỈ để đánh giá (R22) — không nằm trong hàm mục tiêu/phần thưởng.

Hiệu chỉnh từ thí nghiệm FL thật trên TON_IoT (data/acc_drift_fit.csv, mô hình M3, target=mean, acc_cur):
    acc(D) = a0 + (a − a0) · D^h / (D^h + κ_acc^h)
    D_eff(r) = γ_D · (1 − ω·1[drift tại r]) · D_eff(r−1) + s · (mẫu mới train của client hoàn thành round r)
Drift: mỗi ``drift_every`` round (TON_IoT: 8 round/pha tấn công). s quy đổi mẫu mô phỏng → đơn vị fit sao cho
train toàn bộ dữ liệu đến ở tải cấu hình ứng với ``acc_ref_samples`` (mặc định 3000, giữa hai điểm A=2000 và
A=4000 của thí nghiệm hiệu chỉnh). Theo dataset notes, R² ngoài mẫu theo cấu hình ≈ 0.75: đây là mô hình đánh
giá xu hướng, không dự đoán từng round.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ..config import DATA_DIR


@lru_cache(maxsize=None)
def load_fit(path: str = str(DATA_DIR / "acc_drift_fit.csv"), model: str = "M3", metric: str = "acc_cur") -> dict:
    df = pd.read_csv(path)
    row = df[(df["target"] == "mean") & (df["metric"] == metric) & (df["model"] == model)].iloc[0]
    return {k: float(row[k]) for k in ("a", "a0", "gamma_D", "omega", "h", "kappa")}


class AccuracyModel:
    def __init__(self, drift_every: int, scale: float, params: dict | None = None):
        self.p = dict(params or load_fit())
        self.drift_every = drift_every
        self.scale = scale
        self.D_eff = 0.0
        self.acc = self.value(0.0)

    def value(self, D: float) -> float:
        p = self.p
        if D <= 0:
            return p["a0"]
        x = D ** p["h"]
        return p["a0"] + (p["a"] - p["a0"]) * x / (x + p["kappa"] ** p["h"])

    def on_round(self, r: int, fresh_samples: float) -> float:
        drift = self.drift_every > 0 and r > 0 and r % self.drift_every == 0
        self.D_eff = self.p["gamma_D"] * (1 - self.p["omega"] * drift) * self.D_eff + self.scale * fresh_samples
        self.acc = self.value(self.D_eff)
        return self.acc
