"""T-ALLOC-*: node allocation (R6, R7): single role, eligibility, role switch lock, AGG, consensus."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgechain_rl.config import load_config, with_overrides
from edgechain_rl.sim.allocation import DispatchContext, SlotAction, check_assignment, dispatch
from edgechain_rl.sim.nodes import NodePool, vrf_score
from edgechain_rl.tasks import Role


def _ctx(t=1, agg=0.0, initial=False, K=4, I=8):
    return DispatchContext(t=t, Q_shard=np.array([100, 0, 50, 10][:K], float), oldest_shard=np.array([3, -1, 1, 0][:K], float),
                           arr_ema_shard=np.ones(K), D_client=np.arange(I, dtype=float) * 100,
                           deficit=np.full(I, 500.0), m_min=1000, train_cap_per_F=3000, training_phase=True,
                           agg_F_needed=agg, initial=initial)


@pytest.fixture
def pool():
    p = NodePool(load_config("S1"))
    p.select_committees(0, 0)
    return p


def _start(pool):
    N = pool.N
    return np.zeros(N, np.int64), np.full(N, -1, np.int64), np.zeros(N, np.int64)


def test_T_ALLOC_01_pool_and_committees(pool):
    assert pool.N == 40 and sorted(set(pool.F)) == [0.5, 1.0, 2.0]
    assert np.sum(pool.committee >= 0) == 4 * 4 + 4 and len(pool.workers()) == 20
    for k in range(5):
        assert len(pool.committee_members(k)) == 4          # C15: each committee m = 4 = 3f+1
    assert pool.elig_V.any(axis=1).all() and pool.elig_L.sum(axis=1).tolist() == [2] * 40
    c0 = pool.committee.copy()
    pool.select_committees(1, 0)
    assert not np.array_equal(c0, pool.committee)           # rotate committee per epoch
    assert vrf_score(0, 1, 3) == vrf_score(0, 1, 3)


def test_T_ALLOC_02_low_cpu_committee_policy():
    p = NodePool(with_overrides(load_config("S1"), **{"chain.committee_policy": "low_cpu"}))
    p.select_committees(0, 0)
    assert p.F[p.committee >= 0].max() <= p.F[p.committee < 0].min()


def test_T_ALLOC_03_one_role_and_eligibility(pool):
    r, tg, lk = _start(pool)
    a = dispatch(pool, r, tg, lk, SlotAction(cpu=(1, 2, 2)), _ctx(t=0, initial=True), h=1)
    check_assignment(pool, a, 0)
    w = pool.committee < 0
    assert a.counts["VERIFY"] + a.counts["TRAIN"] + a.counts["INFER"] == w.sum()
    assert a.counts["CONSENSUS"] == 20 and a.switches == 0 and a.serving[w].all()
    assert (a.counts["VERIFY"], a.counts["TRAIN"], a.counts["INFER"]) == (4, 8, 8)


def test_T_ALLOC_switch_lock_and_count(pool):
    r, tg, lk = _start(pool)
    a0 = dispatch(pool, r, tg, lk, SlotAction(cpu=(1, 2, 2)), _ctx(t=0, initial=True), h=1)
    a1 = dispatch(pool, a0.role, a0.target, a0.lock_until, SlotAction(cpu=(1, 2, 2)), _ctx(t=1), h=1)
    assert a1.switches == 0 and np.array_equal(a1.role, a0.role)          # keep old role
    a2 = dispatch(pool, a1.role, a1.target, a1.lock_until, SlotAction(cpu=(0, 1, 4)), _ctx(t=2), h=2)
    moved = a2.role != a1.role
    assert a2.switches == moved.sum() > 0
    assert not a2.serving[moved].any() and (a2.lock_until[moved] == 4).all()   # lock h = 2 slots (C3)
    check_assignment(pool, a2, 2)
    a3 = dispatch(pool, a2.role, a2.target, a2.lock_until, SlotAction(cpu=(1, 2, 2)), _ctx(t=3), h=2)
    assert np.array_equal(a3.role[moved], a2.role[moved])                   # still locked: keep new role
    assert not a3.serving[moved].any()
    a4 = dispatch(pool, a3.role, a3.target, a3.lock_until, SlotAction(cpu=(0, 1, 4)), _ctx(t=4), h=2)
    assert a4.serving[moved].all()


def test_T_ALLOC_switch_into_consensus_counted(pool):
    """After slot 0, every role type change counts as sw (including joining committee on epoch rotation), but does not lock."""
    r, tg, lk = _start(pool)
    a0 = dispatch(pool, r, tg, lk, SlotAction(), _ctx(t=0, initial=True), h=1)
    old = pool.committee.copy()
    pool.select_committees(1, 0)
    a1 = dispatch(pool, a0.role, a0.target, a0.lock_until, SlotAction(), _ctx(t=1), h=1)
    joined = (pool.committee >= 0) & (old < 0)
    assert joined.any() and (a1.role[joined] == Role.CONSENSUS).all()
    assert a1.switches >= joined.sum() and (a1.lock_until[joined] <= 1).all()


def test_T_ALLOC_04_agg_reserved_eligible(pool):
    r, tg, lk = _start(pool)
    a = dispatch(pool, r, tg, lk, SlotAction(), _ctx(t=0, agg=2.5, initial=True), h=1)
    ag = a.role == Role.AGG
    assert ag.any() and pool.F[ag].sum() >= 2.5 and pool.elig_A[ag].all()
    check_assignment(pool, a, 0)


def test_T_ALLOC_05_shard_modes_follow_signal(pool):
    r, tg, lk = _start(pool)
    a = dispatch(pool, r, tg, lk, SlotAction(cpu=(1, 0, 0), shard_mode=0), _ctx(t=0, initial=True), h=1)
    v = (a.role == Role.VERIFY) & a.serving
    per = np.bincount(a.target[v], minlength=4)
    assert per[0] >= per[2] >= per[3] and per[0] > per[1]          # follows backlog Q = [100, 0, 50, 10]


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.floats(0, 5), st.floats(0, 5), st.floats(0, 5), st.integers(0, 2),
                          st.floats(0, 3)), min_size=1, max_size=12), st.integers(0, 3))
def test_T_ALLOC_06_property_constraints_hold(seq, h):
    pool = NodePool(load_config("S1"))
    pool.select_committees(0, 1)
    r, tg, lk = _start(pool)
    for t, (v, l, i, mode, agg) in enumerate(seq):
        a = dispatch(pool, r, tg, lk, SlotAction(cpu=(v, l, i), shard_mode=mode), _ctx(t=t, agg=agg, initial=t == 0), h)
        check_assignment(pool, a, t)
        assert (a.role >= 0).all() and len(a.role) == pool.N
        r, tg, lk = a.role, a.target, a.lock_until


def test_T_ALLOC_07_check_assignment_detects_violation(pool):
    r, tg, lk = _start(pool)
    a = dispatch(pool, r, tg, lk, SlotAction(), _ctx(t=0, initial=True), h=1)
    bad = np.nonzero(a.role == Role.TRAIN)[0][0]
    a.target[bad] = int(np.nonzero(~pool.elig_L[bad])[0][0])
    with pytest.raises(AssertionError):
        check_assignment(pool, a, 0)
