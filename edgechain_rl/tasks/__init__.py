"""Task types and resource costs for each type (R2, R10).

Four task types share the node's CPU and bandwidth W:
* VERIFY — verify tx (PQC signature + batch hash) of a shard;     CPU c^V per tx.
* TRAIN  — local training for client i;                        CPU E*c^L per sample.
* AGG    — aggregate the final model of the round;                           CPU c^agg per update.
* INFER  — inference, 2 priority levels (high/low);                    CPU c^I + bandwidth b^I per request.
Node role (one role per slot, C1): IDLE, VERIFY, TRAIN, INFER, AGG, CONSENSUS.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from ..chain.crypto_cost import get_scheme, train_cost_s, verify_cost_s


class Role(IntEnum):
    IDLE = 0
    VERIFY = 1
    TRAIN = 2
    INFER = 3
    AGG = 4
    CONSENSUS = 5


class TaskType(IntEnum):
    VERIFY = 1
    TRAIN = 2
    INFER = 3
    AGG = 4


class Priority(IntEnum):
    HIGH = 0
    LOW = 1


@dataclass(frozen=True)
class TaskCosts:
    """Cost per unit of work in edge-core-seconds (divided by sigma) and bits."""
    c_V: float          # one tx (verify)
    c_L: float          # one sample x E epochs (train)
    c_I: float          # one inference request
    c_agg: float        # one update (aggregation)
    b_I: float          # I/O bits per inference request
    L_M: float          # bits per model update (FL upload)
    sigma: float        # edge core speed / reference core speed

    @classmethod
    def from_config(cls, cfg) -> "TaskCosts":
        sg = cfg.nodes.core_speed
        cV = verify_cost_s(cfg.chain.scheme, cfg.workload.kappa, cfg.chain.sample_bytes) / sg
        cL = cfg.fl.local_epochs * train_cost_s(cfg.fl.train_batch) / sg
        sig = get_scheme(cfg.chain.scheme)
        # FL update: float32 parameters + client signature (same scheme)
        L_M = (cfg.fl.model_params * 32 + sig.sig_bytes * 8)
        return cls(c_V=cV, c_L=cL, c_I=cfg.inference.c_I_ms * 1e-3 / sg, c_agg=cfg.fl.c_agg_ms * 1e-3 / sg,
                   b_I=cfg.inference.b_I_mbit * 1e6, L_M=float(L_M), sigma=sg)
