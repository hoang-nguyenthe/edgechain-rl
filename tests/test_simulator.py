"""T-SIM-* (simulator, R1), T-TASK-* (R2), T-BW-* (R8), T-FL-* (R13), T-PRIO-* (R10), T-REW-* (R12),
T-ACC-* (R22), T-MET-* (R19), T-EXT-* (R21) and determinism."""
import math

import numpy as np
import pytest

from edgechain_rl.baselines import FixedPolicy, make_policy
from edgechain_rl.chain.consensus import shard_capacity
from edgechain_rl.config import load_config, with_overrides
from edgechain_rl.fl.accuracy import AccuracyModel, load_fit
from edgechain_rl.fl.rounds import AGG, COMMIT, TRAIN, UPLOAD, RoundManager
from edgechain_rl.metrics.reward import SlotOutcome, default_u_scale, utility
from edgechain_rl.runner import run_episode
from edgechain_rl.sim.allocation import SlotAction
from edgechain_rl.sim.capacity import nominal
from edgechain_rl.sim.simulator import Simulator
from edgechain_rl.tasks import Role, TaskCosts


def _run(cfg, action, seed=0, **kw):
    sim = Simulator(cfg, seed=seed, **kw)
    while not sim.done:
        sim.step(action if not callable(action) else action(sim))
    return sim


FIX = SlotAction(cpu=(0.1, 0.55, 0.35), shard_mode=0, bw=(0.05, 0.2, 0.75))


def test_T_SIM_10_tx_conservation(small_cfg):
    sim = _run(small_cfg, FIX)
    s = sim.summary()
    arrived = int(sim.wl.tx[: sim.horizon + 1].sum())
    assert arrived == sim.Q.total() + sim.P.total() + s["tx_finalized"] + s["tx_expired"]
    n_inf = int(sim.wl.inf[: sim.horizon + 1].sum())
    assert n_inf == (s["inf_on_time_high"] + s["inf_on_time_low"] + s["inf_missed_high"] + s["inf_missed_low"]
                     + sim.IQ[0].total() + sim.IQ[1].total())


def test_T_SIM_11_ledger_matches_finalized_and_valid(small_cfg):
    sim = _run(small_cfg, FIX)
    assert sum(lg.n_tx() for lg in sim.chains.shards) == sim.summary()["tx_finalized"]
    assert all(r.ok for r in sim.chains.verify_all())
    assert sim.chains.fl.height == sim.summary()["rounds_success"]
    # each block ≤ b tx; FL block writes |J|+1 records
    assert max(b.n_tx for lg in sim.chains.shards for b in lg.blocks) <= small_cfg.chain.block_size
    for b in sim.chains.fl.blocks:
        assert b.body[-1]["type"] == "aggregate" and b.n_tx == b.body[-1]["n_updates"] + 1


def test_T_SIM_12_determinism_and_common_random_numbers(small_cfg):
    a = _run(small_cfg, FIX, seed=5).summary()
    b = _run(small_cfg, FIX, seed=5).summary()
    assert a == b
    s1 = Simulator(small_cfg, seed=5)
    s2 = Simulator(small_cfg, seed=5)
    for _ in range(20):
        s1.step(FIX)
        s2.step(SlotAction(cpu=(1, 0, 4), bw=(0.0, 0.5, 0.5)))
    assert np.array_equal(s1.wl.tx, s2.wl.tx)          # load does not depend on policy (C16)


def test_T_SIM_13_step_after_done_raises(small_cfg):
    sim = _run(with_overrides(small_cfg, **{"time.horizon": 3}), FIX)
    with pytest.raises(RuntimeError):
        sim.step(FIX)


def test_T_SIM_14_finalization_bounded_by_consensus_capacity(small_cfg):
    """C5: G_s ≤ μ_s with very small consensus bandwidth."""
    act = SlotAction(cpu=(0.2, 0.4, 0.4), bw=(0.05, 0.5, 0.45))
    cfg = with_overrides(small_cfg, **{"nodes.R_node_mbps": 2.0})
    sim = _run(cfg, act)
    ts = sim.timeseries()
    c = sim.costs
    mu = shard_capacity(sim.scheme, cfg.chain.m, cfg.chain.block_size, 2e6, 2.0 * c.sigma, cfg.chain.tau_lat,
                        cfg.chain.vote_header_bytes, cfg.time.delta)
    for s in range(sim.K):
        assert ts[f"fin_s{s}"].max() <= math.floor(mu + 1e-9)


def test_T_SIM_15_verification_bounded_by_cpu(small_cfg):
    """C4: no VERIFY node → no tx gets verified/finalized."""
    sim = _run(small_cfg, SlotAction(cpu=(0, 1, 1), bw=(0.05, 0.2, 0.75)))
    assert sim.summary()["tx_finalized"] == 0 and sim.summary()["samples_trained"] == 0


def test_T_TASK_01_all_task_types_processed(small_cfg):
    s = _run(small_cfg, FIX).summary()
    assert s["tx_finalized"] > 0 and s["samples_trained"] > 0
    assert s["inf_on_time_high"] > 0 and s["inf_on_time_low"] > 0 and s["aggregations"] > 0


def test_T_TASK_02_costs_scale_with_core_speed():
    a = TaskCosts.from_config(load_config("S1"))
    b = TaskCosts.from_config(with_overrides(load_config("S1"), **{"nodes.core_speed": 0.25}))
    assert b.c_V == pytest.approx(a.c_V / 2) and b.c_L == pytest.approx(a.c_L / 2)
    assert a.L_M == 7018 * 32 + 2420 * 8


def test_T_BW_01_shares_and_inference_bandwidth_limit(small_cfg):
    act = SlotAction(cpu=(0.1, 0.1, 0.8), bw=(0.05, 0.05, 0.9))
    sim = _run(small_cfg, act)
    ts = sim.timeseries()
    assert ((ts.bw_U + ts.bw_I + ts.bw_C) <= 1 + 1e-9).all()                       # C12
    cap = 0.05 * sim.W * small_cfg.time.delta / sim.costs.b_I
    assert (ts.inf_served_high + ts.inf_served_low).max() <= math.floor(cap + 1e-9)  # inference bandwidth limit


def test_T_BW_02_safety_layer_projects_upload_floor(small_cfg):
    sim = Simulator(small_cfg, seed=0)
    while sim.phase() != UPLOAD:
        sim.step(FIX)
    assert sim.rounds.ready.any()
    fl = sim.bw_floor()
    assert fl[0] > 0
    a = sim.project_action(SlotAction(cpu=(1, 1, 1), bw=(0.0, 0.6, 0.4)))
    assert a.bw[0] >= fl[0] - 1e-12 and sum(a.bw) <= 1 + 1e-9
    b = sim.project_action(SlotAction(bw=(0.5, 0.5, 0.5)))            # sum > 1 → normalized (C12)
    assert sum(b.bw) <= 1 + 1e-9


def test_T_FL_01_round_schedule():
    rm = RoundManager(load_config("S1"), L_M=1e5, c_agg=0.1)
    phases = [rm.phase(t) for t in range(20)]
    assert phases.count(TRAIN) == 16 and phases.count(UPLOAD) == 2 and phases.count(AGG) == 1
    assert phases[-1] == COMMIT and rm.is_round_end(19) and not rm.is_round_end(18)


def test_T_FL_02_min_data_and_deadline():
    rm = RoundManager(load_config("S1"), L_M=1e5, c_agg=0.1)
    rm.trained[:] = [16000] * 5 + [100] * 3                 # 3 clients below m_min (C9)
    rm.start_upload()
    assert rm.ready.sum() == 5 and rm.upload_floor_bits(16) == pytest.approx(5e5 / 2)
    rm.upload(3e5)                                           # only 3 clients enough (split evenly → no one finishes)
    rm.close_upload()
    assert rm.J.sum() == 0                                   # C10: not finished uploading before deadline
    rm2 = RoundManager(load_config("S1"), L_M=1e5, c_agg=0.1)
    rm2.trained[:] = 16000
    rm2.start_upload()
    rm2.upload(8e5)
    rm2.close_upload()
    assert rm2.J.all()
    rm2.aggregate(0.5)
    assert not rm2.agg_done
    rm2.aggregate(0.5)
    assert rm2.agg_done and rm2.wants_commit()
    assert not rm2.commit_step(2.0) and rm2.commit_step(2.0)  # τ_0 = 2Δ → needs 2 slots
    assert rm2.finish_round().all() and rm2.n_success == 1


def test_T_FL_03_below_M_min_round_invalid():
    rm = RoundManager(load_config("S1"), L_M=1e5, c_agg=0.1)
    rm.trained[:3] = 16000
    rm.start_upload()
    rm.upload(1e9)
    rm.close_upload()
    rm.aggregate(100)
    assert rm.J.sum() == 3 and not rm.agg_done and not rm.finish_round().any()


def test_T_FL_04_no_training_no_success_and_penalty(small_cfg):
    sim = _run(small_cfg, SlotAction(cpu=(0.2, 0, 0.8), bw=(0.05, 0.2, 0.75)))
    s, ts = sim.summary(), sim.timeseries()
    assert s["rounds_success"] == 0 and s["rounds"] == 3
    assert ts["p_round"].sum() == pytest.approx(-3 * 8 * small_cfg.reward.lam_R)


def test_T_FL_05_fixed_policy_completes_rounds(small_cfg):
    s = _run(small_cfg, FIX).summary()
    assert s["rounds_success"] == 3 and s["client_round_rate"] > 0.5


def test_T_PRIO_02_high_priority_served_first(small_cfg):
    sim = Simulator(small_cfg, seed=0)
    sim.IQ[0].q[:] = 0
    sim.IQ[1].q[:] = 0
    sim.IQ[0].add(np.array([5]))
    sim.IQ[1].add(np.array([500]))
    act = SlotAction(cpu=(0.0, 0.0, 1.0), bw=(0.0, 0.05, 0.95))     # I/O capacity: 20 requests
    info = sim.step(act)
    assert info["inf_served_high"] == 5 and info["inf_served_low"] == 15


def test_T_REW_01_utility_formula_by_hand():
    rw = load_config("S1").reward
    o = SlotOutcome(G=np.array([2, 3]), U=np.array([100, 0]), served=np.array([1, 2]), missed=np.array([1, 0]),
                    XQ=1, XD=10, sw=2, round_end=True, zeta=np.array([True, False]), z=np.array([True, True]))
    c = utility(o, rw, kappa=32)
    exp = (1 * 32 * 5 + 100 + 1200 * 1 + 200 * 2 + 16000 * 1 - 0.5 * (32 + 10) - 1200 * 1 - 16000 * 1 - 1000 * 2)
    assert c["u"] == pytest.approx(exp)
    assert c["u_verify"] == 160 and c["u_round"] == 16000 and c["p_round"] == -16000
    o.round_end = False
    assert utility(o, rw, 32)["u_round"] == 0 and utility(o, rw, 32)["p_round"] == 0


def test_T_REW_02_shard_and_sidechain_terms_drive_reward(small_cfg):
    """Shard (G_s) and sidechain (ζ writes to FL chain) appear in the objective: each term has a nonzero value."""
    ts = _run(small_cfg, FIX).timeseries()
    assert ts.u_verify.sum() > 0 and ts.u_round.sum() > 0
    assert np.allclose(ts.r, ts.u / default_u_scale(small_cfg, nominal(small_cfg).theta))
    cfg2 = with_overrides(small_cfg, **{"reward.u_scale": 10.0})
    assert default_u_scale(cfg2, 1.0) == 10.0


def test_T_ACC_01_accuracy_not_in_reward(small_cfg):
    a = _run(small_cfg, FIX)
    b = Simulator(small_cfg, seed=0)
    b.acc = AccuracyModel(8, 1e-9)                           # completely different accuracy model
    while not b.done:
        b.step(FIX)
    assert a.summary()["total_reward"] == b.summary()["total_reward"]
    assert a.summary()["acc_final"] != b.summary()["acc_final"]


def test_T_ACC_02_accuracy_model_shape():
    p = load_fit()
    assert 0 < p["a0"] < 0.2 and p["kappa"] > 0
    m = AccuracyModel(drift_every=8, scale=1.0)
    assert m.acc == pytest.approx(p["a0"])
    accs = [m.on_round(r, 500) for r in range(8)]
    assert all(np.diff(accs) > 0) and accs[-1] < 1
    after_drift = m.on_round(8, 0)
    assert after_drift < accs[-1]                            # drift wipes out most of the knowledge (ω ≈ 0.99)


def test_T_MET_01_summary_consistent_with_timeseries(small_cfg):
    sim = _run(small_cfg, FIX)
    s, ts = sim.summary(), sim.timeseries()
    assert s["tx_finalized"] == ts.finalized.sum() and s["samples_trained"] == ts.trained.sum()
    assert s["total_reward"] == pytest.approx(ts.r.sum()) and s["switches"] == ts.switches.sum()
    for k in ["client_round_rate", "inf_on_time_rate_high", "inf_on_time_rate_low", "util_cpu_mean", "util_bw_C"]:
        assert 0 <= s[k] <= 1
    assert s["lat_finalize_slots"] >= 1 and s["lat_inf_high_slots"] == 1.0
    cols = {"util_cpu_V", "util_cpu_L", "util_cpu_I", "bw_used_C", "Q_tot", "P_tot", "IQ_high", "n_V", "alloc_F_L"}
    assert cols <= set(ts.columns)
    assert ((ts.alloc_F_V + ts.alloc_F_L + ts.alloc_F_I + ts.alloc_F_A) <= 1 + 1e-9).all()


@pytest.mark.parametrize("K,m", [(1, 4), (2, 4), (6, 4), (4, 7)])
def test_T_EXT_01_shard_and_committee_sweep_runs(small_cfg, K, m):
    cfg = with_overrides(small_cfg, **{"chain.K": K, "chain.m": m, "time.horizon": 40})
    sim = Simulator(cfg, seed=0)
    pol = FixedPolicy()
    pol.reset(sim)
    while not sim.done:
        sim.step(pol.act(sim))
    assert all(r.ok for r in sim.chains.verify_all()) and len(sim.chains.shards) == K
    assert (sim.pool.committee >= 0).sum() == K * m + cfg.chain.m_fl


def test_T_EXT_02_sharding_raises_consensus_capacity_until_bandwidth_bound():
    base = load_config("S1")
    th = {K: nominal(with_overrides(base, **{"chain.K": K})).theta_cons for K in (1, 2, 4, 6)}
    assert th[1] < th[2] < th[4]                       # sharding increases consensus throughput
    assert th[6] <= th[4] * 1.05                       # when shared bandwidth is the bottleneck, adding shards doesn't help
    assert nominal(with_overrides(base, **{"chain.m": 7})).theta_cons < nominal(base).theta_cons


def test_T_EXT_03_committee_rotation_epoch(small_cfg):
    cfg = with_overrides(small_cfg, **{"time.T_E": 20})
    sim = Simulator(cfg, seed=0)
    c0 = sim.pool.committee.copy()
    for _ in range(20):
        sim.step(FIX)
    assert sim.pool.epoch == 1 and not np.array_equal(c0, sim.pool.committee)
    sim.step(FIX)                                     # first slot of new epoch: roles update according to new committee
    assert (sim.role[sim.pool.committee >= 0] == Role.CONSENSUS).all()
    assert not (sim.role[sim.pool.committee < 0] == Role.CONSENSUS).any()


def test_T_SIM_16_runner_and_policies(small_cfg):
    for name in ["RANDOM", "FIXED", "GREEDY", "LYAPUNOV"]:
        r = run_episode(small_cfg, make_policy(name), 1, ledger=False)
        assert r.summary["slots"] == 60 and len(r.timeseries) == 60 and r.policy == name
