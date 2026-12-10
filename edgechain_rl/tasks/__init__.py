"""Loại tác vụ và chi phí tài nguyên của từng loại (R2, R10).

Bốn loại tác vụ dùng chung CPU của node và băng thông W:
* VERIFY — xác minh tx (chữ ký PQC + băm lô) của một shard;     CPU c^V mỗi tx.
* TRAIN  — huấn luyện cục bộ cho client i;                        CPU E·c^L mỗi mẫu.
* AGG    — tổng hợp mô hình cuối round;                           CPU c^agg mỗi update.
* INFER  — suy luận, 2 lớp ưu tiên (cao/thấp);                    CPU c^I + băng thông b^I mỗi yêu cầu.
Vai trò node (một vai trò mỗi slot, C1): IDLE, VERIFY, TRAIN, INFER, AGG, CONSENSUS.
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
    """Chi phí mỗi đơn vị công việc tính bằng giây-lõi-biên (đã chia σ) và bit."""
    c_V: float          # một tx (verify)
    c_L: float          # một mẫu × E epoch (train)
    c_I: float          # một yêu cầu suy luận
    c_agg: float        # một update (aggregation)
    b_I: float          # bit I/O mỗi yêu cầu suy luận
    L_M: float          # bit một update mô hình (upload FL)
    sigma: float        # tốc độ lõi biên / lõi đo

    @classmethod
    def from_config(cls, cfg) -> "TaskCosts":
        sg = cfg.nodes.core_speed
        cV = verify_cost_s(cfg.chain.scheme, cfg.workload.kappa, cfg.chain.sample_bytes) / sg
        cL = cfg.fl.local_epochs * train_cost_s(cfg.fl.train_batch) / sg
        sig = get_scheme(cfg.chain.scheme)
        # update FL: tham số float32 + chữ ký của client (cùng lược đồ)
        L_M = (cfg.fl.model_params * 32 + sig.sig_bytes * 8)
        return cls(c_V=cV, c_L=cL, c_I=cfg.inference.c_I_ms * 1e-3 / sg, c_agg=cfg.fl.c_agg_ms * 1e-3 / sg,
                   b_I=cfg.inference.b_I_mbit * 1e6, L_M=float(L_M), sigma=sg)
