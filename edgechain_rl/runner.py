"""Chạy một chính sách trên một kịch bản/seed và trả về kết quả (dùng chung cho CLI, thí nghiệm, kiểm thử)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .sim.simulator import Simulator


@dataclass
class RunResult:
    policy: str
    seed: int
    summary: Dict[str, float]
    timeseries: pd.DataFrame
    ledger_rows: List[Dict] = field(default_factory=list)
    wall_s: float = 0.0


def run_episode(cfg, policy, seed: int, record: bool = True, ledger: bool = True,
                horizon: Optional[int] = None, policy_name: Optional[str] = None) -> RunResult:
    """``policy``: đối tượng có ``reset(sim, seed)`` và ``act(sim) -> SlotAction`` (baseline hoặc tác tử RL)."""
    t0 = time.perf_counter()
    sim = Simulator(cfg, seed=seed, record=record, ledger=ledger, horizon=horizon)
    policy.reset(sim, seed)
    while not sim.done:
        sim.step(policy.act(sim))
    name = policy_name or getattr(policy, "name", type(policy).__name__)
    return RunResult(policy=name, seed=seed, summary=sim.summary(), timeseries=sim.timeseries(),
                     ledger_rows=sim.ledger_rows(), wall_s=time.perf_counter() - t0)
