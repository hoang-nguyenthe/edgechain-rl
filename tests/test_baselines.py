"""T-BASE-*: baseline RANDOM / FIXED / GREEDY (+ LYAPUNOV reference) per spec definition §4 (R18)."""
import numpy as np
import pytest

from edgechain_rl.baselines import FixedPolicy, GreedyPolicy, LyapunovPolicy, RandomPolicy, make_policy
from edgechain_rl.rl.actions import bw_options
from edgechain_rl.sim.allocation import SlotAction
from edgechain_rl.sim.simulator import Simulator


def test_T_BASE_01_fixed_is_constant_and_nominal(small_cfg):
    sim = Simulator(small_cfg, seed=0)
    p = FixedPolicy()
    p.reset(sim)
    acts = []
    while not sim.done:
        a = p.act(sim)
        acts.append((a.cpu, a.bw))
        sim.step(a)
    assert len(set(acts)) == 1
    f = np.asarray(acts[0][0])
    assert f.sum() == pytest.approx(1) and f[1] > f[0] and f[2] > f[0]     # TRAIN/INFER heavier than VERIFY
    assert sum(acts[0][1]) == pytest.approx(1)


def test_T_BASE_02_random_valid_and_reproducible(small_cfg):
    def seq(seed):
        sim = Simulator(small_cfg, seed=0)
        p = RandomPolicy()
        p.reset(sim, seed)
        out = []
        for _ in range(30):
            a = p.act(sim)
            assert tuple(a.bw) in [tuple(o) for o in bw_options(small_cfg)]
            assert a.bw[0] >= sim.bw_floor()[0] - 1e-12
            out.append(a.cpu)
            sim.step(a)
        return out
    assert seq(1) == seq(1) and seq(1) != seq(2)


def test_T_BASE_03_greedy_follows_backlog_times_priority(small_cfg):
    sim = Simulator(small_cfg, seed=0)
    sim.Q.q[:] = 0
    sim.gate.D.q[:] = 0
    sim.IQ[0].q[:] = 0
    sim.IQ[1].q[:] = 0
    sim.IQ[0].add(np.array([400]))                       # only inference backlog with high priority
    a = GreedyPolicy().act(sim)
    f = a.cpu_fractions()
    assert f[2] == pytest.approx(1.0)
    sim2 = Simulator(small_cfg, seed=0)
    sim2.IQ[0].q[:] = 0
    sim2.IQ[1].q[:] = 0
    sim2.Q.add(np.full(24, 200))                          # large verify backlog
    f2 = GreedyPolicy().act(sim2).cpu_fractions()
    assert f2[0] > 0


def test_T_BASE_04_lyapunov_and_factory(small_cfg):
    sim = Simulator(small_cfg, seed=0)
    p = LyapunovPolicy()
    p.reset(sim)
    a = p.act(sim)
    assert isinstance(a, SlotAction)
    assert any(np.allclose(a.cpu_fractions(), b.cpu_fractions()) and a.bw == b.bw for b in p.table)
    assert make_policy("fixed").name == "FIXED"
    with pytest.raises(KeyError):
        make_policy("oracle")


def test_T_BASE_05_policies_not_crippled(small_cfg):
    """Do not weaken baselines: FIXED and GREEDY must beat RANDOM on the same seed."""
    from edgechain_rl.runner import run_episode
    r = {n: run_episode(small_cfg, make_policy(n), 0, ledger=False).summary["total_reward"]
         for n in ("RANDOM", "FIXED", "GREEDY")}
    assert r["FIXED"] > r["RANDOM"] and r["GREEDY"] > r["RANDOM"]
