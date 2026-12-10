"""Nominal capacity θ_nom (tx/s) -- used to (1) convert load ρ into arrival rate, (2) normalize observations and
rewards, (3) compute the nominal allocation for the FIXED baseline. Depends only on configuration (not on seed).

θ_nom = min(θ_cons, θ_cpu):
* θ_cons: finalize capacity of K shards when consensus receives ω^C_ref = 1 − ω^U_ref − ω^I_nom bandwidth
  (each committee capped at R_node);
* θ_cpu: remaining CPU after nominal inference, divided by the per-tx pipeline cost
  c^V + κ·E·c^L·T_R/T_train (training only occurs during T_train slots of the round).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..chain.consensus import shard_capacity
from ..chain.crypto_cost import get_scheme
from ..tasks import TaskCosts


@dataclass(frozen=True)
class Nominal:
    theta: float            # nominal pipeline capacity (tx/s)
    theta_cons: float       # tx/s
    theta_cpu: float        # tx/s
    lam_tx: float           # configured arrival rate (tx/s), excluding the hot-shard factor
    lam_mean: float         # expected mean arrival rate (including hot-shard factor (K−1+mult)/K)
    workers: int            # number of worker nodes (excluding committee)
    workers_F: float        # total expected F of worker nodes
    F_V: float              # F required for verification at rate lam_tx
    F_L: float              # F required for training (during the train phase) at lam_tx
    F_I: float              # F required for nominal inference
    omega_I: float          # nominal inference bandwidth ratio
    omega_C: float          # reference consensus bandwidth ratio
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
