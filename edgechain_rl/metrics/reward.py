"""Operator utility function u(t) (R12, spec §2.3) -- the same function for RL and all baselines.

u(t) = w_V*Sum_s kappa*G_s(t)                 (IoT data finalized per shard -> shard in objective)
     + w_L*Sum_i U_i(t)                        (admitted samples trained)
     + Sum_p w_I^p*S^p(t)                      (on-time inference by priority class)
     + w_U*Sum_i zeta_{i,r}*1{end of round}    (updates written on FL sidechain -> sidechain in objective)
     - lambda_X*(kappa*Sum_s X^Q_s(t) + Sum_i X^D_i(t))  (expired tx/samples; tx converted to kappa samples for unit consistency)
     - Sum_p lambda_I^p*M^p(t)                 (late inference)
     - lambda_R*Sum_i z_{i,r}(1-zeta_{i,r})*1{end of round}  (client participated but did not complete)
     - eta*sw(t)                               (number of nodes that switched roles)
Reward RL: r_t = u(t) / u_scale. Accuracy is NOT part of u (R22).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class SlotOutcome:
    G: np.ndarray                       # finalized tx per shard
    U: np.ndarray                       # trained samples per client
    served: np.ndarray                  # [high, low] served on time
    missed: np.ndarray                  # [high, low] missed deadline
    XQ: int = 0                         # expired tx (Q and P)
    XD: int = 0                         # expired admitted samples
    sw: int = 0                         # number of role switches
    round_end: bool = False
    zeta: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


def utility(o: SlotOutcome, rw, kappa: int) -> Dict[str, float]:
    """Return a dict of components and the total ``u``."""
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
    """u_scale = value of finalizing full nominal capacity in one slot (r_t ~ O(1))."""
    if cfg.reward.u_scale:
        return float(cfg.reward.u_scale)
    return max(1.0, cfg.reward.w_V * cfg.workload.kappa * theta * cfg.time.delta)
