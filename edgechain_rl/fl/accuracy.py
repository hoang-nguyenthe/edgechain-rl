"""Accuracy model used ONLY for evaluation (R22) -- not part of the objective function/reward.

Calibrated from real FL experiments on TON_IoT (data/acc_drift_fit.csv, model M3, target=mean, acc_cur):
    acc(D) = a0 + (a - a0) * D^h / (D^h + kappa_acc^h)
    D_eff(r) = gamma_D * (1 - omega*1[drift at r]) * D_eff(r-1) + s * (new training samples of client completing round r)
Drift: every ``drift_every`` rounds (TON_IoT: 8 rounds/attack phase). s converts simulated samples to fit units so that
training on the full dataset arriving under the configured load corresponds to ``acc_ref_samples`` (default 3000, between the two
calibration experiment points A=2000 and A=4000). Per the dataset notes, out-of-sample R^2 per configuration is approx. 0.75: this is a
trend-evaluation model, not a per-round predictor.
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
