"""Randomize training scenarios (spec §3.4): load level, burstiness, hot shards, inference bursts,
signature scheme. Evaluation scenarios S1-S5 lie within this distribution but use a separate evaluation seed."""
from __future__ import annotations

import numpy as np

from ..config import Config, with_overrides


def make_randomizer(base: Config, horizon: int = 400):
    def sample(rng: np.random.Generator) -> Config:
        hot = bool(rng.random() < 0.35)
        burst = bool(rng.random() < 0.35)
        ov = {
            "name": "train_random",
            "time.horizon": int(horizon),
            "workload.process": str(rng.choice(["poisson", "mmpp", "trace"])),
            "workload.load": float(rng.uniform(0.5, 1.2)),
            "workload.rate_tx": None,
            "workload.hot.enabled": hot,
            "workload.hot.mult": float(rng.uniform(2.0, 4.0)),
            "workload.hot.period": int(rng.choice([50, 100, 200])),
            "inference.process": "burst" if burst else "poisson",
            "inference.burst_mult": float(rng.uniform(3.0, 8.0)),
            "inference.rate": float(base.inference.rate * rng.uniform(0.7, 1.4)),
            "chain.scheme": "ECDSA-P256" if rng.random() < 0.2 else base.chain.scheme,
            "chain.merkle": False,
        }
        return with_overrides(base, **ov)
    return sample
