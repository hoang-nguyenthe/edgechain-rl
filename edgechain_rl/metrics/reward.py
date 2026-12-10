"""Hàm lợi ích của người vận hành u(t) (R12, đặc tả §2.3) — cùng một hàm cho RL và mọi baseline.

u(t) = w_V·Σ_s κ·G_s(t)                       (dữ liệu IoT finalize trên từng shard → shard trong mục tiêu)
     + w_L·Σ_i U_i(t)                          (mẫu đã admit được train)
     + Σ_p w_I^p·S^p(t)                        (suy luận đúng hạn theo lớp ưu tiên)
     + w_U·Σ_i ζ_{i,r}·1{cuối round}           (update ghi trên FL sidechain → sidechain trong mục tiêu)
     − λ_X·(κ·Σ_s X^Q_s(t) + Σ_i X^D_i(t))     (tx/mẫu hết hạn; tx quy đổi thành κ mẫu để cùng đơn vị)
     − Σ_p λ_I^p·M^p(t)                        (suy luận trễ hạn)
     − λ_R·Σ_i z_{i,r}(1−ζ_{i,r})·1{cuối round} (client tham gia nhưng không hoàn thành)
     − η·sw(t)                                 (số node đổi vai trò)
Phần thưởng RL: r_t = u(t) / u_scale. Accuracy KHÔNG có trong u (R22).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class SlotOutcome:
    G: np.ndarray                       # tx finalize theo shard
    U: np.ndarray                       # mẫu train theo client
    served: np.ndarray                  # [cao, thấp] phục vụ đúng hạn
    missed: np.ndarray                  # [cao, thấp] trễ hạn
    XQ: int = 0                         # tx hết hạn (Q và P)
    XD: int = 0                         # mẫu đã admit hết hạn
    sw: int = 0                         # số lần đổi vai trò
    round_end: bool = False
    zeta: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


def utility(o: SlotOutcome, rw, kappa: int) -> Dict[str, float]:
    """Trả về dict các thành phần và tổng ``u``."""
    c = {
        "u_verify": rw.w_V * kappa * float(np.sum(o.G)),
        "u_train": rw.w_L * float(np.sum(o.U)),
        "u_infer": rw.w_I_high * float(o.served[0]) + rw.w_I_low * float(o.served[1]),
        "u_round": rw.w_U * float(np.sum(o.zeta)) if o.round_end else 0.0,
        "p_expire": -rw.lam_X * (kappa * float(o.XQ) + float(o.XD)),
        "p_miss": -(rw.lam_I_high * float(o.missed[0]) + rw.lam_I_low * float(o.missed[1])),
        "p_round": -rw.lam_R * float(np.sum(o.z & ~o.zeta)) if o.round_end else 0.0,
        "p_switch": -rw.eta * float(o.sw),
    }
    c["u"] = float(sum(c.values()))
    return c


def default_u_scale(cfg, theta: float) -> float:
    """u_scale = giá trị finalize toàn bộ năng lực danh định trong một slot (r_t ~ O(1))."""
    if cfg.reward.u_scale:
        return float(cfg.reward.u_scale)
    return max(1.0, cfg.reward.w_V * cfg.workload.kappa * theta * cfg.time.delta)
