"""FL round (R13, C9-C11).

A round lasts T_R slots, position tau = t mod T_R:
    [0, T_train)            TRAIN phase   -- client trains on admitted samples (counted into trained_r);
    [T_train, t_dl)         UPLOAD phase  -- client that has trained >= m_min sends update L^M bits, sharing bandwidth omega^U*W;
    [t_dl, t_dl+T_agg)      AGG phase     -- AGG node aggregates |J_r| updates (c^agg per update);
    [T_R-T_c, T_R)          COMMIT phase  -- FL sidechain writes |J_r|+1 records (PBFT, FL committee).
J_r = clients that finished uploading before t_dl (C10) and have trained >= m_min (C9). Round is valid if |J_r| >= M_min, AGG
finishes and the FL block is written within T_c slots (C11) -> zeta_{i,r}=1 for i in J_r.
Every registered client participates (z_{i,r} = 1) -- full-client FedAvg.
"""
from __future__ import annotations

import numpy as np

TRAIN, UPLOAD, AGG, COMMIT = "train", "upload", "agg", "commit"
PHASES = (TRAIN, UPLOAD, AGG, COMMIT)


class RoundManager:
    def __init__(self, cfg, L_M: float, c_agg: float):
        t = cfg.time
        self.T_R = t.T_R
        self.T_train = t.T_R - t.n_up - t.T_agg - t.T_c
        self.t_dl = t.T_R - t.T_agg - t.T_c
        self.t_commit = t.T_R - t.T_c
        self.n_up = t.n_up
        self.delta = t.delta
        self.I = cfg.workload.I
        self.m_min = cfg.fl.m_min
        self.M_min = cfg.fl.M_min
        self.L_M = L_M
        self.c_agg = c_agg
        self.z = np.ones(self.I, dtype=bool)
        self.n_rounds = 0
        self.n_success = 0
        self.reset_round(0)

    def reset_round(self, r: int) -> None:
        self.r = r
        self.trained = np.zeros(self.I, dtype=np.int64)
        self.ready = np.zeros(self.I, dtype=bool)
        self.up_left = np.zeros(self.I)
        self.J = np.zeros(self.I, dtype=bool)
        self.agg_work = 0.0
        self.agg_done = False
        self.commit_progress = 0.0
        self.committed = False

    # ------------------------------------------------------------------ schedule
    def tau(self, t: int) -> int:
        return t % self.T_R

    def phase(self, t: int) -> str:
        x = self.tau(t)
        if x < self.T_train:
            return TRAIN
        if x < self.t_dl:
            return UPLOAD
        if x < self.t_commit:
            return AGG
        return COMMIT

    def is_round_end(self, t: int) -> bool:
        return self.tau(t) == self.T_R - 1

    # ------------------------------------------------------------------ events
    def start_upload(self) -> None:
        """Start of upload phase: clients with enough m_min (C9) start sending updates."""
        self.ready = self.trained >= self.m_min
        self.up_left = np.where(self.ready, self.L_M, 0.0)

    def upload(self, bits: float) -> float:
        """Split ``bits`` evenly among clients still uploading (water-filling). Returns bits used."""
        used = 0.0
        left = bits
        active = self.up_left > 0
        while left > 1e-9 and active.any():
            share = left / active.sum()
            give = np.where(active, np.minimum(self.up_left, share), 0.0)
            self.up_left -= give
            used += give.sum()
            left -= give.sum()
            active = self.up_left > 1e-9
        self.up_left[self.up_left <= 1e-9] = 0.0
        return used

    def close_upload(self) -> None:
        """At t_dl deadline (C10): J = clients that were ready and finished sending."""
        self.J = self.ready & (self.up_left <= 0)

    def upload_floor_bits(self, t: int) -> float:
        """Minimum bits/slot needed so every ready client finishes sending in time (for mask/safety layer C10)."""
        if self.phase(t) != UPLOAD:
            return 0.0
        remaining_slots = self.t_dl - self.tau(t)
        return float(self.up_left.sum()) / max(remaining_slots, 1)

    def agg_needed(self) -> float:
        """AGG work (edge-core-seconds) for the current updates."""
        n = int(self.J.sum()) if self.J.any() else int(self.ready.sum())
        return self.c_agg * max(n, 1)

    def aggregate(self, cpu_seconds: float) -> None:
        if self.J.sum() < self.M_min:
            return
        self.agg_work += cpu_seconds
        if self.agg_work + 1e-12 >= self.c_agg * self.J.sum():
            self.agg_done = True

    def wants_commit(self) -> bool:
        return self.agg_done and not self.committed and self.J.sum() >= self.M_min

    def commit_step(self, block_time_s: float) -> bool:
        """Commit progress on the FL chain during one slot: add Delta/tau_0. Returns True if just finished writing."""
        if not self.wants_commit():
            return False
        if np.isfinite(block_time_s) and block_time_s > 0:
            self.commit_progress += self.delta / block_time_s
        if self.commit_progress >= 1.0 - 1e-12:
            self.committed = True
            return True
        return False

    def finish_round(self) -> np.ndarray:
        """End of round: returns zeta_{i,r} and moves to a new round."""
        zeta = self.J & self.committed
        self.n_rounds += 1
        self.n_success += int(zeta.any())
        return zeta
