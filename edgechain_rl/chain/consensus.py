"""Mô hình thời gian block PBFT (C5) và chia băng thông consensus giữa các chuỗi.

Một block có n tx trên chuỗi có ủy ban m node:
    τ(n) = 3·τ_lat                                   (pre-prepare, prepare, commit)
         + [ (m-1)·n·s_tx + 2·m·(m-1)·s_vote ]·8 / B  (leader phát tán tx PQC + phiếu bầu có chữ ký)
         + (2m-1)·c_sig / (F_c·σ)                     (kiểm chữ ký phiếu trên node chậm nhất ủy ban)
B = băng thông của ủy ban (bit/s) = min(R_node, phần ω^C·W được chia).
Năng lực finalize mỗi slot: μ = b·Δ / τ(b) (tx/slot).  Kích thước tx PQC lớn → τ lớn → μ nhỏ.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .crypto_cost import SchemeCost


def block_time(scheme: SchemeCost, m: int, n_tx: float, bw_bps: float, Fc_eff: float, tau_lat: float,
               vote_header_bytes: int, tx_bytes: float | None = None) -> float:
    """Thời gian (s) để ủy ban m node đồng thuận một block n_tx giao dịch. inf nếu không có băng thông."""
    if bw_bps <= 0 or Fc_eff <= 0:
        return math.inf
    s_tx = scheme.tx_bytes if tx_bytes is None else tx_bytes
    s_vote = vote_header_bytes + scheme.sig_bytes
    bits = ((m - 1) * n_tx * s_tx + 2 * m * (m - 1) * s_vote) * 8.0
    t_cpu = (2 * m - 1) * scheme.verify_us * 1e-6 / Fc_eff
    return 3 * tau_lat + bits / bw_bps + t_cpu


def shard_capacity(scheme: SchemeCost, m: int, b: int, bw_bps: float, Fc_eff: float, tau_lat: float,
                   vote_header_bytes: int, delta: float) -> float:
    """μ_s: số tx tối đa finalize được trong một slot với block đầy b tx (C5)."""
    tau = block_time(scheme, m, b, bw_bps, Fc_eff, tau_lat, vote_header_bytes)
    return 0.0 if not math.isfinite(tau) else b * delta / tau


def bw_needed_for(scheme: SchemeCost, m: int, n_tx: float, b: int, Fc_eff: float, tau_lat: float,
                  vote_header_bytes: int, delta: float) -> float:
    """Băng thông (bit/s) đủ để finalize n_tx trong một slot (nghịch đảo của shard_capacity)."""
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
    """Chia ``total`` cho các chuỗi theo nhu cầu, mỗi chuỗi tối đa ``cap``; phần dư chia đều cho chuỗi
    còn chỗ (bảo toàn công việc). Trả về mảng phần được cấp (cùng đơn vị với total)."""
    d = np.minimum(np.asarray(demands, dtype=float), cap)
    n = len(d)
    out = np.zeros(n)
    if n == 0 or total <= 0:
        return out
    remaining = total
    active = np.ones(n, dtype=bool)
    # vòng 1: đáp ứng nhu cầu theo kiểu max-min fair
    while remaining > 1e-12 and active.any():
        share = remaining / active.sum()
        need = d - out
        give = np.where(active, np.minimum(need, share), 0.0)
        out += give
        remaining -= give.sum()
        active &= (d - out) > 1e-12
        if give.sum() <= 1e-12:
            break
    # vòng 2: phần dư chia đều tới trần cap (băng thông không dùng vẫn có thể giúp giảm τ)
    room = cap - out
    while remaining > 1e-12 and (room > 1e-12).any():
        idx = room > 1e-12
        share = remaining / idx.sum()
        give = np.where(idx, np.minimum(room, share), 0.0)
        out += give
        remaining -= give.sum()
        room = cap - out
    return out
