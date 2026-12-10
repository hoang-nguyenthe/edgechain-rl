"""Năng lực danh định θ_nom (tx/s) — dùng để (1) quy đổi tải ρ thành tốc độ đến, (2) chuẩn hóa quan sát và
phần thưởng, (3) tính phân bổ danh định cho baseline FIXED. Chỉ phụ thuộc cấu hình (không phụ thuộc seed).

θ_nom = min(θ_cons, θ_cpu):
* θ_cons: năng lực finalize của K shard khi consensus nhận ω^C_ref = 1 − ω^U_ref − ω^I_nom băng thông
  (mỗi ủy ban tối đa R_node);
* θ_cpu: CPU còn lại sau suy luận danh định, chia cho chi phí ống dẫn mỗi tx
  c^V + κ·E·c^L·T_R/T_train (train chỉ diễn ra trong T_train slot của round).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..chain.consensus import shard_capacity
from ..chain.crypto_cost import get_scheme
from ..tasks import TaskCosts


@dataclass(frozen=True)
class Nominal:
    theta: float            # năng lực ống dẫn danh định (tx/s)
    theta_cons: float       # tx/s
    theta_cpu: float        # tx/s
    lam_tx: float           # tốc độ đến tx đã cấu hình (tx/s), chưa gồm hệ số shard nóng
    lam_mean: float         # tốc độ đến trung bình kỳ vọng (gồm hệ số shard nóng (K−1+mult)/K)
    workers: int            # số node làm việc (ngoài ủy ban)
    workers_F: float        # tổng F kỳ vọng của node làm việc
    F_V: float              # F cần cho verify ở tốc độ lam_tx
    F_L: float              # F cần cho train (trong pha train) ở lam_tx
    F_I: float              # F cần cho suy luận danh định
    omega_I: float          # tỉ lệ băng thông suy luận danh định
    omega_C: float          # tỉ lệ băng thông consensus tham chiếu
    T_train: int


def train_slots(cfg) -> int:
    t = cfg.time
    return t.T_R - t.n_up - t.T_agg - t.T_c


def nominal(cfg) -> Nominal:
    c, n, w, inf = cfg.chain, cfg.nodes, cfg.workload, cfg.inference
    costs = TaskCosts.from_config(cfg)
    sch = get_scheme(c.scheme)
    W = cfg.bandwidth.W_mbps * 1e6
    workers = n.N - c.K * c.m - c.m_fl
    meanF = float(np.dot(n.F_levels, n.F_probs))
    workers_F = workers * meanF
    omega_I = min(0.5, inf.rate * costs.b_I / W)
    omega_C = max(0.1, 1.0 - cfg.bandwidth.omega_U_ref - omega_I)
    bw_shard = min(n.R_node_mbps * 1e6, omega_C * W / c.K)
    mu = shard_capacity(sch, c.m, c.block_size, bw_shard, meanF * costs.sigma, c.tau_lat, c.vote_header_bytes,
                        cfg.time.delta)
    theta_cons = c.K * mu / cfg.time.delta
    T_tr = train_slots(cfg)
    F_I = inf.rate * costs.c_I
    per_tx = costs.c_V + w.kappa * costs.c_L * cfg.time.T_R / T_tr
    theta_cpu = max(workers_F - F_I, 0.0) / per_tx
    theta = min(theta_cons, theta_cpu)
    lam = float(w.rate_tx) if w.rate_tx is not None else w.load * theta
    hot = (c.K - 1 + w.hot.mult) / c.K if w.hot.enabled else 1.0
    lam_mean = lam * hot
    return Nominal(theta=theta, theta_cons=theta_cons, theta_cpu=theta_cpu, lam_tx=lam, lam_mean=lam_mean,
                   workers=workers, workers_F=workers_F, F_V=lam_mean * costs.c_V,
                   F_L=lam_mean * w.kappa * costs.c_L * cfg.time.T_R / T_tr,
                   F_I=F_I, omega_I=omega_I, omega_C=omega_C, T_train=T_tr)
