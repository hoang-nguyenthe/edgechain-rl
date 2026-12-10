"""T-SIM-queue (FIFO age-based queue, C6/C14) and T-GATE-* (admission gate, C7, R5)."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgechain_rl.sim.gate import AdmissionGate
from edgechain_rl.sim.queues import AgeQueue, largest_remainder


@settings(max_examples=100, deadline=None)
@given(w=st.lists(st.integers(0, 50), min_size=1, max_size=10), total=st.integers(0, 200))
def test_T_SIM_01_largest_remainder_sums(w, total):
    w = np.array(w)
    out = largest_remainder(w, total)
    assert out.min() >= 0 and out.sum() == total
    cap = w.copy()
    out2 = largest_remainder(w, min(total, int(cap.sum())), cap=cap)
    assert np.all(out2 <= cap) and out2.sum() == min(total, int(cap.sum()))


def test_T_SIM_02_agequeue_fifo_and_ttl():
    q = AgeQueue(2, 3)
    q.add(np.array([5, 1]))          # age 0
    q.age_step()
    q.add(np.array([2, 2]))
    taken = q.take_oldest([0, 1], 6)  # take age 1 first (6 items), then age 0
    assert taken[:, 1].tolist() == [5, 1] and taken.sum() == 6
    assert q.head.tolist() == [5, 1]
    q.age_step()
    q.age_step()
    assert q.total() == 4 and q.oldest_age() == 2
    assert q.age_step().tolist() == [2, 2]          # items of age L-1 = 2 expire
    assert q.total() == 0 and q.head.tolist() == [7, 3] and q.tail.tolist() == [7, 3]
    assert q.oldest_age() == -1
    with pytest.raises(ValueError):
        AgeQueue(1, 0)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.tuples(st.lists(st.integers(0, 9), min_size=3, max_size=3), st.integers(0, 15)),
                min_size=1, max_size=25))
def test_T_SIM_03_queue_conservation_and_contiguity(ops):
    """Conservation: added = remaining + taken + expired; head always = tail - remaining count (continuous FIFO)."""
    q = AgeQueue(3, 4)
    added = taken = expired = 0
    for arr, n in ops:
        t = q.take_oldest([0, 1, 2], n)
        taken += int(t.sum())
        expired += int(q.age_step().sum())
        q.add(np.array(arr))
        added += sum(arr)
        assert np.all(q.tail - q.head == q.totals())
    assert added == q.total() + taken + expired


def test_T_SIM_04_take_per_owner():
    q = AgeQueue(2, 3)
    q.add(np.array([4, 4]))
    q.age_step()
    q.add(np.array([4, 0]))
    t = q.take_per_owner(np.array([6, 1]))
    assert t.sum(axis=1).tolist() == [6, 1] and t[0, 1] == 4


def test_T_GATE_01_only_finalized_data_trainable():
    g = AdmissionGate(I=2, L_D=3, client_of_source=np.array([0, 0, 1]), kappa=32)
    U, _ = g.train(np.array([1e6, 1e6]))
    assert U.sum() == 0                                   # nothing finalized yet -> nothing to train
    adm = g.admit(np.array([1, 2, 1]))                    # tx finalize by source
    assert adm.tolist() == [96, 32]
    U, _ = g.train(np.array([50, 100]))
    assert U.tolist() == [50, 32]
    assert np.all(g.trained_cum <= g.admitted_cum)


def test_T_GATE_02_admitted_data_expires_after_LD():
    g = AdmissionGate(I=1, L_D=2, client_of_source=np.array([0]), kappa=10)
    g.admit(np.array([1]))
    assert g.expire().sum() == 0
    assert g.expire().sum() == 10
    U, _ = g.train(np.array([100]))
    assert U.sum() == 0 and g.expired_cum[0] == 10


@settings(max_examples=50, deadline=None)
@given(st.lists(st.tuples(st.lists(st.integers(0, 5), min_size=3, max_size=3),
                          st.lists(st.integers(0, 300), min_size=2, max_size=2)), min_size=1, max_size=30))
def test_T_GATE_03_invariant_trained_le_admitted(steps):
    g = AdmissionGate(I=2, L_D=4, client_of_source=np.array([0, 1, 1]), kappa=32)
    for fin, cap in steps:
        g.train(np.array(cap, float))
        g.admit(np.array(fin))
        g.expire()
        assert np.all(g.trained_cum + g.expired_cum + g.available() == g.admitted_cum)
        assert np.all(g.trained_cum <= g.admitted_cum)
