"""Workload generation (R9, R10): IoT transactions by source and inference requests by priority class.

The entire arrival sequence for a run is pre-generated from a seed (separate ``np.random.Generator``), so:
* it does not depend on the policy -> fair comparison (same seed = same sample path for every policy);
* the policy at slot t only sees tx that arrived before t (C16: no knowledge of future load).

Transaction process:
* ``poisson``: constant intensity;
* ``mmpp``: shared 2-state ON/OFF Markov chain (bursty), normalized so the mean equals the nominal load;
* ``trace``: replay a 1 s TON_IoT trace (10 network sources, same time window), smoothed and normalized;
* optional ``hot``: one hot shard (multiplier ``mult``) changes randomly every ``period`` slots.
Inference requests: two-class Poisson; ``burst``: the high-priority class bursts (x burst_mult) via a Markov chain.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import resolve_path


def client_of_source(Z: int, I: int) -> np.ndarray:
    """Source z belongs to client i(z) = floor(z*I/Z) (each client has Z/I consecutive sources)."""
    return (np.arange(Z) * I) // Z


def shard_of_source(Z: int, K: int) -> np.ndarray:
    """Source z is routed to shard phi(z) = z mod K (sources of a client are spread across multiple shards)."""
    return np.arange(Z) % K


@lru_cache(maxsize=4)
def _load_trace(path: str) -> np.ndarray:
    df = pd.read_parquet(resolve_path(path))
    arr = df.to_numpy(dtype=float)
    keep = arr.mean(axis=0) > 0.01                      # drop sources with almost no traffic
    return arr[:, keep]


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


@lru_cache(maxsize=16)
def _active_offsets(path: str, length: int, step: int = 30, min_active: float = 0.5) -> np.ndarray:
    """Offsets (in ``step`` s steps) where a window of length ``length`` falls within a segment of the trace that
    has traffic: >= min_active fraction of seconds with tx (the TON_IoT trace has long gaps between capture
    sessions)."""
    tr = _load_trace(path)
    act = (tr.sum(axis=1) > 0).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(act)])
    offs = np.arange(0, len(act) - length, step)
    frac = (cs[offs + length] - cs[offs]) / length
    good = offs[frac >= min_active]
    return good if len(good) else offs


def trace_multipliers(path: str, T: int, Z: int, rng: np.random.Generator, smooth: int, cap: float,
                      floor: float = 0.25) -> np.ndarray:
    """Intensity multipliers (T, Z) from the trace: the same time offset for every source (bursts correlated
    as in the real data), source z uses column z mod num_columns. Per column: smooth, normalize x = c/mean(c),
    blend in a floor m = floor + (1-floor)*x (so sparse sources still have baseline traffic), then iterate
    "clip to cap -> renormalize to mean 1" to get mean = 1 and max <= cap."""
    tr = _load_trace(path)
    span = tr.shape[0]
    offs = _active_offsets(path, T + 2 * smooth)
    off = int(offs[rng.integers(len(offs))]) if len(offs) else int(rng.integers(0, max(span - T - 2 * smooth, 1)))
    out = np.ones((T, Z))
    for z in range(Z):
        col = tr[off: off + T + 2 * smooth, z % tr.shape[1]]
        col = _smooth(col, smooth)[smooth: smooth + T]
        if len(col) < T or col.mean() <= 0:
            continue
        m = floor + (1.0 - floor) * col / col.mean()
        for _ in range(50):
            m = np.minimum(m, cap)
            m = m / m.mean()
            if m.max() <= cap + 1e-9:
                break
        out[:, z] = np.minimum(m, cap)
    return out


def markov_onoff(T: int, p_on_off: float, p_off_on: float, rng: np.random.Generator, start_on: bool) -> np.ndarray:
    s = np.zeros(T, dtype=bool)
    cur = start_on
    u = rng.random(T)
    for t in range(T):
        s[t] = cur
        cur = (u[t] >= p_on_off) if cur else (u[t] < p_off_on)
    return s


class Workload:
    """Pre-generated arrival sequence for T slots: ``tx[t, z]`` and ``inf[t, p]`` (p=0 high, p=1 low)."""

    def __init__(self, cfg, rate_tx: float, T: int, seed: int):
        w, inf, K = cfg.workload, cfg.inference, cfg.chain.K
        rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        rng_inf = np.random.default_rng(np.random.SeedSequence([seed, 202]))
        self.T, self.Z, self.K = T, w.Z, K
        self.rate_tx = float(rate_tx)
        base = np.full(w.Z, self.rate_tx * cfg.time.delta / w.Z)
        mult = np.ones((T, w.Z))
        if w.process == "mmpp":
            on = markov_onoff(T, w.mmpp_p_on_off, w.mmpp_p_off_on, rng, bool(rng.random() < 0.5))
            pi_on = w.mmpp_p_off_on / (w.mmpp_p_on_off + w.mmpp_p_off_on)
            scale = 1.0 / (pi_on * w.mmpp_on + (1 - pi_on) * w.mmpp_off)
            mult *= np.where(on, w.mmpp_on, w.mmpp_off)[:, None] * scale
        elif w.process == "trace":
            mult *= trace_multipliers(w.trace_path, T, w.Z, rng, w.trace_smooth, w.trace_cap)
        self.hot_shard = np.full(T, -1, dtype=np.int64)
        if w.hot.enabled:
            shard = shard_of_source(w.Z, K)
            for t0 in range(0, T, w.hot.period):
                hs = int(rng.integers(K))
                self.hot_shard[t0:t0 + w.hot.period] = hs
                mult[t0:t0 + w.hot.period, shard == hs] *= w.hot.mult
        self.intensity = base[None, :] * mult
        self.tx = rng.poisson(self.intensity).astype(np.int64)
        # inference
        lam_h = inf.rate * inf.high_frac * cfg.time.delta
        lam_l = inf.rate * (1 - inf.high_frac) * cfg.time.delta
        self.burst = np.zeros(T, dtype=bool)
        if inf.process == "burst":
            self.burst = markov_onoff(T, inf.burst_p_end, inf.burst_p_start, rng_inf, False)
        lam_high = np.where(self.burst, lam_h * inf.burst_mult, lam_h)
        self.inf = np.stack([rng_inf.poisson(lam_high), rng_inf.poisson(np.full(T, lam_l))], axis=1).astype(np.int64)
