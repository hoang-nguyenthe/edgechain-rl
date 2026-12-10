"""Allocation (R6, R7, R8): ratio-level actions -> concrete role of each node.

The agent (or baseline) picks a ``SlotAction``: node ratio for {VERIFY, TRAIN, INFER}, mode for splitting
verifiers across shards, and bandwidth ratio (omega^U, omega^I, omega^C). The scheduler determines ``dispatch``
turning this into variables x_{n,s}, y_{n,i}, v_n, g_n, respecting:
* C1 - each node has exactly one role; a consensus node does not take any other role;
* C2 - eligibility (verify shard permitted, train client has data access, AGG strong enough);
* C3 - a node that changes role type is locked for h slots (does not serve); changing shard/client within
  the same role type does not lock it.
  Counting rule for sw(t): from slot 1 onward EVERY role-type change (including entering/leaving the
  consensus committee on epoch rotation) counts as one switch; a node entering the committee is not
  locked (it does not serve tasks). Slot 0 is the initial role assignment and does not count;
* prefer keeping the previous role (reduce the number of switches); AGG is assigned automatically in the
  final window of the round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..tasks import Role
from .queues import largest_remainder

SHARD_MODES = ("backlog", "oldest", "arrival")
# integer constants (faster than accessing the Enum inside the loop)
_IDLE, _V, _L, _I, _A, _C = (int(r) for r in (Role.IDLE, Role.VERIFY, Role.TRAIN, Role.INFER, Role.AGG, Role.CONSENSUS))
WORK_ROLES = (_V, _L, _I)


@dataclass
class SlotAction:
    """Action for each slot. ``cpu``: weights (V, L, I) >= 0 (normalized); ``bw``: (omega^U, omega^I, omega^C)."""
    cpu: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    shard_mode: int = 0
    bw: Tuple[float, float, float] = (0.05, 0.15, 0.80)

    def cpu_fractions(self) -> np.ndarray:
        w = np.clip(np.asarray(self.cpu, dtype=float), 0, None)
        return w / w.sum() if w.sum() > 0 else np.full(3, 1 / 3)

    def bw_shares(self) -> np.ndarray:
        b = np.clip(np.asarray(self.bw, dtype=float), 0, None)
        return b / b.sum() if b.sum() > 1 else b             # C12: omega^U + omega^I + omega^C <= 1


@dataclass
class DispatchContext:
    """Information observable at slot t used by the scheduler (no looking into the future - C16)."""
    t: int
    Q_shard: np.ndarray          # tx waiting for verification per shard
    oldest_shard: np.ndarray     # age of the oldest tx per shard (-1 if empty)
    arr_ema_shard: np.ndarray    # moving average arrival rate per shard
    D_client: np.ndarray         # samples already admitted per client
    deficit: np.ndarray          # shortfall against m_min per client
    m_min: int
    train_cap_per_F: float       # samples/slot for one unit of F when TRAIN
    training_phase: bool
    agg_F_needed: float          # F capacity needed for AGG (0 if outside the AGG window)
    initial: bool = False        # first slot: role assignment does not count as a switch


@dataclass
class Assignment:
    role: np.ndarray
    target: np.ndarray
    lock_until: np.ndarray
    serving: np.ndarray
    switches: int = 0
    counts: dict = field(default_factory=dict)


def _shard_weights(mode: int, ctx: DispatchContext) -> np.ndarray:
    name = SHARD_MODES[int(mode) % len(SHARD_MODES)]
    if name == "backlog":
        w = ctx.Q_shard.astype(float)
    elif name == "oldest":
        w = np.where(ctx.Q_shard > 0, ctx.oldest_shard + 1.0, 0.0)
    else:
        w = ctx.arr_ema_shard.astype(float)
    return w if w.sum() > 0 else np.ones_like(w, dtype=float)


def dispatch(pool, role_prev: np.ndarray, target_prev: np.ndarray, lock_prev: np.ndarray,
             action: SlotAction, ctx: DispatchContext, h: int) -> Assignment:
    """Pure function (does not mutate inputs): returns the new assignment for slot ctx.t."""
    t = ctx.t
    N = pool.N
    role = role_prev.copy()
    target = target_prev.copy()
    lock = lock_prev.copy()
    switches = 0

    def set_role(n: int, r: int, tgt: int = -1) -> None:
        nonlocal switches
        if role[n] != r:
            if not ctx.initial:                 # first slot: initial role assignment is free
                switches += 1
                if r != _C:         # a node entering the committee does not serve tasks, so no lock needed
                    lock[n] = t + h
            role[n] = r
        target[n] = tgt

    # --- consensus committee (C1, C15)
    com = pool.committee
    for n in np.nonzero(com >= 0)[0]:
        set_role(int(n), _C, int(com[n]))
    workers = np.nonzero(com < 0)[0]
    locked = {int(n) for n in workers if lock[n] > t}           # currently switching role: keep the new role
    free = [int(n) for n in workers if int(n) not in locked]

    # --- automatic AGG (C11, C2: elig_A)
    agg_nodes = []
    if ctx.agg_F_needed > 0:
        have = sum(pool.F[n] for n in locked if role[n] == _A)
        cand = [n for n in free if pool.elig_A[n]]
        cand.sort(key=lambda n: (role_prev[n] != _A, -pool.F[n], n))
        for n in cand:
            if have >= ctx.agg_F_needed:
                break
            agg_nodes.append(n)
            have += pool.F[n]
        for n in agg_nodes:
            set_role(n, _A, -1)
    agg_set = set(agg_nodes)
    rest = [n for n in free if n not in agg_set]

    # --- number of nodes per role type according to ratio (largest remainder)
    frac = action.cpu_fractions()
    quota = dict(zip(WORK_ROLES, largest_remainder(frac, len(rest))))
    chosen = {}
    for n in rest:                                              # keep previous role if quota remains
        r = int(role_prev[n]) if role_prev[n] in WORK_ROLES else None
        if r is not None and quota[r] > 0:
            chosen[n] = r
            quota[r] -= 1
    left = [n for n in rest if n not in chosen]
    left_v = sorted(left, key=lambda n: (pool.F[n], -pool.elig_V[n].sum(), n))   # verify is cheap -> weak node
    for n in left_v:
        if quota[_V] <= 0:
            break
        chosen[n] = _V
        quota[_V] -= 1
    for r in (_L, _I):
        for n in left:
            if n in chosen:
                continue
            if quota[r] <= 0:
                break
            chosen[n] = r
            quota[r] -= 1
    for n in rest:                                              # (fallback) leftover -> INFER
        set_role(n, chosen.get(n, _I), -1)

    serving = np.zeros(N, dtype=bool)
    serving[workers] = lock[workers] <= t

    # --- split verifiers across shards according to mode (C2: elig_V)
    for n in workers:                                           # node currently locked: any valid target (C2)
        if not serving[n] and role[n] == _V:
            s0 = int(target_prev[n])
            target[n] = s0 if 0 <= s0 < pool.K and pool.elig_V[n, s0] else int(np.argmax(pool.elig_V[n]))
        elif not serving[n] and role[n] == _L:
            i0 = int(target_prev[n])
            target[n] = i0 if 0 <= i0 < pool.I and pool.elig_L[n, i0] else int(np.argmax(pool.elig_L[n]))
    rest_set = set(rest)
    v_nodes = [n for n in rest_set if role[n] == _V and serving[n]]
    v_nodes.sort()
    if v_nodes:
        w = _shard_weights(action.shard_mode, ctx)
        desired = largest_remainder(w, len(v_nodes))
        got = np.zeros(len(w), dtype=np.int64)
        pending = []
        for n in v_nodes:                                        # keep previous shard if still needed & allowed
            s = int(target_prev[n]) if role_prev[n] == _V else -1
            if 0 <= s < len(w) and pool.elig_V[n, s] and got[s] < desired[s]:
                target[n] = s
                got[s] += 1
            else:
                pending.append(n)
        for n in pending:
            el = np.nonzero(pool.elig_V[n])[0]
            need = desired[el] - got[el]
            s = int(el[np.argmax(need)]) if need.max() > 0 else int(el[np.argmax(w[el])])
            target[n] = s
            got[s] += 1

    # --- assign trainers to clients based on (m_min shortfall x available data) (C2: elig_L)
    l_nodes = sorted([n for n in rest_set if role[n] == _L and serving[n]], key=lambda n: (-pool.F[n], n))
    if l_nodes:
        remaining = ctx.D_client.astype(float).copy()
        boost = 1.0 + ctx.deficit / max(ctx.m_min, 1)
        for n in l_nodes:
            el = np.nonzero(pool.elig_L[n])[0]
            score = np.maximum(remaining[el], 0) * boost[el]
            if score.max() > 0:
                i = int(el[np.argmax(score)])
            else:
                i = int(el[np.argmax(ctx.deficit[el] + ctx.D_client[el])])
            target[n] = i
            remaining[i] -= pool.F[n] * ctx.train_cap_per_F

    counts = {r.name: int(np.sum(role == int(r))) for r in Role}
    return Assignment(role=role, target=target, lock_until=lock, serving=serving, switches=switches, counts=counts)


def check_assignment(pool, a: Assignment, t: int, h: Optional[int] = None) -> None:
    """Check C1-C2 (and C3 if h is known); raises AssertionError on violation."""
    com = pool.committee
    # C1: a consensus node only does consensus; each node has exactly one role (role array has one value/node)
    assert np.all((com >= 0) == (a.role == Role.CONSENSUS)), "C1: wrong consensus role"
    # C2: eligibility
    for n in np.nonzero(a.role == Role.VERIFY)[0]:
        assert pool.elig_V[n, a.target[n]], f"C2: node {n} verify shard not permitted"
    for n in np.nonzero(a.role == Role.TRAIN)[0]:
        assert pool.elig_L[n, a.target[n]], f"C2: node {n} train client not permitted"
    for n in np.nonzero(a.role == Role.AGG)[0]:
        assert pool.elig_A[n], f"C2: node {n} not eligible for AGG"
    # C3: a locked node does not serve
    assert not np.any(a.serving & (a.lock_until > t)), "C3: locked node still serving"
    assert not np.any(a.serving & (com >= 0)), "C1: consensus node serving another role"
