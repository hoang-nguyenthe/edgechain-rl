"""Vòng FL (R13, C9–C11).

Một round dài T_R slot, vị trí τ = t mod T_R:
    [0, T_train)            pha TRAIN   — client train mẫu đã admit (đếm vào trained_r);
    [T_train, t_dl)         pha UPLOAD  — client đã train ≥ m_min gửi update L^M bit, chia băng thông ω^U·W;
    [t_dl, t_dl+T_agg)      pha AGG     — node AGG tổng hợp |J_r| update (c^agg mỗi update);
    [T_R−T_c, T_R)          pha COMMIT  — FL sidechain ghi |J_r|+1 bản ghi (PBFT, ủy ban FL).
J_r = client upload xong trước t_dl (C10) và đã train ≥ m_min (C9). Round hợp lệ nếu |J_r| ≥ M_min, AGG xong
và block FL được ghi trong T_c slot (C11) → ζ_{i,r}=1 với i ∈ J_r.
Mọi client đăng ký đều tham gia (z_{i,r} = 1) — FedAvg đầy đủ client.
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

    # ------------------------------------------------------------------ lịch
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

    # ------------------------------------------------------------------ sự kiện
    def start_upload(self) -> None:
        """Đầu pha upload: client đủ m_min (C9) bắt đầu gửi update."""
        self.ready = self.trained >= self.m_min
        self.up_left = np.where(self.ready, self.L_M, 0.0)

    def upload(self, bits: float) -> float:
        """Chia đều ``bits`` cho các client còn đang upload (water-filling). Trả về bit đã dùng."""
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
        """Hết hạn t_dl (C10): J = client đã sẵn sàng và gửi xong."""
        self.J = self.ready & (self.up_left <= 0)

    def upload_floor_bits(self, t: int) -> float:
        """Số bit/slot tối thiểu để mọi client sẵn sàng gửi kịp hạn (cho mặt nạ/lớp an toàn C10)."""
        if self.phase(t) != UPLOAD:
            return 0.0
        remaining_slots = self.t_dl - self.tau(t)
        return float(self.up_left.sum()) / max(remaining_slots, 1)

    def agg_needed(self) -> float:
        """Công việc AGG (giây-lõi-biên) cho các update hiện có."""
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
        """Tiến độ ghi FL chain trong một slot: thêm Δ/τ_0. Trả về True nếu vừa ghi xong."""
        if not self.wants_commit():
            return False
        if np.isfinite(block_time_s) and block_time_s > 0:
            self.commit_progress += self.delta / block_time_s
        if self.commit_progress >= 1.0 - 1e-12:
            self.committed = True
            return True
        return False

    def finish_round(self) -> np.ndarray:
        """Cuối round: trả về ζ_{i,r} và chuyển sang round mới."""
        zeta = self.J & self.committed
        self.n_rounds += 1
        self.n_success += int(zeta.any())
        return zeta
