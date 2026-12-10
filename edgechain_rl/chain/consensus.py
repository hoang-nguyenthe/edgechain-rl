"""PBFT block timing model (C5) and bandwidth allocation between consensus chains.

A block with n tx on a chain with a committee of m nodes:
    tau(n) = 3*tau_lat                                   (pre-prepare, prepare, commit)
         + [ (m-1)*n*s_tx + 2*m*(m-1)*s_vote ]*8 / B      (leader broadcasts PQC tx + signed votes)
         + (2m-1)*c_sig / (F_c*sigma)                     (verifying vote signatures on the slowest committee node)
B = committee bandwidth (bit/s) = min(R_node, the share of omega^C*W allocated).
Finalization capacity per slot: mu = b*Delta / tau(b) (tx/slot). Large PQC tx size -> large tau -> small mu.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .crypto_cost import SchemeCost


def block_time(scheme: SchemeCost, m: int, n_tx: float, bw_bps: float, Fc_eff: float, tau_lat: float,
               vote_header_bytes: int, tx_bytes: float | None = None) -> float:
    """Time (s) for a committee of m nodes to reach consensus on a block of n_tx transactions. inf if no bandwidth."""
    if bw_bps <= 0 or Fc_eff <= 0:
        return math.inf
    s_tx = scheme.tx_bytes if tx_bytes is None else tx_bytes
    s_vote = vote_header_bytes + scheme.sig_bytes
    bits = ((m - 1) * n_tx * s_tx + 2 * m * (m - 1) * s_vote) * 8.0
    t_cpu = (2 * m - 1) * scheme.verify_us * 1e-6 / Fc_eff
    return 3 * tau_lat + bits / bw_bps + t_cpu


def shard_capacity(scheme: SchemeCost, m: int, b: int, bw_bps: float, Fc_eff: float, tau_lat: float,
                   vote_header_bytes: int, delta: float) -> float:
    """mu_s: maximum number of tx finalizable in one slot with a full block of b tx (C5)."""
    tau = block_time(scheme, m, b, bw_bps, Fc_eff, tau_lat, vote_header_bytes)
    return 0.0 if not math.isfinite(tau) else b * delta / tau


def bw_needed_for(scheme: SchemeCost, m: int, n_tx: float, b: int, Fc_eff: float, tau_lat: float,
                  vote_header_bytes: int, delta: float) -> float:
    """Bandwidth (bit/s) sufficient to finalize n_tx in one slot (inverse of shard_capacity)."""
    if n_tx <= 0:
        return 0.0
    blocks = n_tx / b
    s_vote = vote_header_bytes + scheme.sig_bytes
    bits_per_block = ((m - 1) * b * scheme.tx_bytes + 2 * m * (m - 1) * s_vote) * 8.0
    t_fixed = 3 * tau_lat + (2 * m - 1) * scheme.verify_us * 1e-6 / Fc_eff
    t_avail = delta / blocks - t_fixed
    if t_avail <= 0:
        return math.inf
    return bits_per_block / t_avail


def waterfill(total: float, demands: Sequence[float], cap: float) -> np.ndarray:
    """Allocate ``total`` among chains according to demand, each chain capped at ``cap``; the remainder is
    split evenly among chains that still have room (work-conserving). Returns an array of allocated shares
    (same units as total)."""
    d = np.minimum(np.asarray(demands, dtype=float), cap)
    n = len(d)
    out = np.zeros(n)
    if n == 0 or total <= 0:
        return out
    remaining = total
    active = np.ones(n, dtype=bool)
    # round 1: satisfy demand in max-min fair style
    while remaining > 1e-12 and active.any():
        share = remaining / active.sum()
        need = d - out
        give = np.where(active, np.minimum(need, share), 0.0)
        out += give
        remaining -= give.sum()
        active &= (d - out) > 1e-12
        if give.sum() <= 1e-12:
            break
    # round 2: distribute remainder evenly up to cap (unused bandwidth can still help reduce tau)
    room = cap - out
    while remaining > 1e-12 and (room > 1e-12).any():
        idx = room > 1e-12
        share = remaining / idx.sum()
        give = np.where(idx, np.minimum(room, share), 0.0)
        out += give
        remaining -= give.sum()
        room = cap - out
    return out
