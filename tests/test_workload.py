"""T-WL-* (dynamic, uneven, unpredictable load -- R9) and T-PRIO-* (priority classes -- R10)."""
import numpy as np
import pytest

from edgechain_rl.workload.arrivals import (Workload, client_of_source, markov_onoff, shard_of_source,
                                            trace_multipliers)


def test_T_WL_01_mapping_sources():
    c = client_of_source(24, 8)
    s = shard_of_source(24, 4)
    assert np.bincount(c).tolist() == [3] * 8 and np.bincount(s).tolist() == [6] * 4
    assert all(len(set(s[c == i])) > 1 for i in range(8))    # one client's data spread across multiple shards


def test_T_WL_02_poisson_mean_and_determinism(cfg_factory):
    cfg = cfg_factory(**{"time.horizon": 2000})
    a = Workload(cfg, 800.0, 2000, seed=3)
    b = Workload(cfg, 800.0, 2000, seed=3)
    c = Workload(cfg, 800.0, 2000, seed=4)
    assert np.array_equal(a.tx, b.tx) and np.array_equal(a.inf, b.inf)
    assert not np.array_equal(a.tx, c.tx)
    assert a.tx.sum(axis=1).mean() == pytest.approx(800, rel=0.02)
    assert a.inf.sum(axis=1).mean() == pytest.approx(cfg.inference.rate, rel=0.05)


@pytest.mark.parametrize("proc", ["mmpp", "trace"])
def test_T_WL_03_bursty_processes_keep_mean_but_vary_more(cfg_factory, proc):
    cfg = cfg_factory(**{"workload.process": proc})
    poi = Workload(cfg_factory(), 800.0, 3000, seed=1).tx.sum(axis=1)
    bur = Workload(cfg, 800.0, 3000, seed=1).tx.sum(axis=1)
    assert bur.mean() == pytest.approx(800, rel=0.25)
    assert bur.std() > 2 * poi.std()


def test_T_WL_04_trace_multipliers_normalized(cfg_factory):
    rng = np.random.default_rng(0)
    m = trace_multipliers("data/ton_iot_network_1s.parquet", 500, 24, rng, 5, 6.0)
    assert m.shape == (500, 24) and np.allclose(m.mean(axis=0), 1.0, atol=1e-6) and m.max() <= 6.0 + 1e-9
    assert m.min() > 0


def test_T_WL_05_hot_shard(cfg_factory):
    cfg = cfg_factory(**{"workload.hot.enabled": True, "workload.hot.mult": 4.0, "workload.hot.period": 50})
    w = Workload(cfg, 800.0, 400, seed=2)
    sh = shard_of_source(24, 4)
    for t0 in range(0, 400, 50):
        hs = w.hot_shard[t0]
        per = np.array([w.intensity[t0, sh == s].sum() for s in range(4)])
        assert per[hs] == pytest.approx(4 * per[(hs + 1) % 4])


def test_T_WL_06_markov_onoff():
    s = markov_onoff(10000, 0.1, 0.1, np.random.default_rng(0), True)
    assert 0.4 < s.mean() < 0.6
    assert markov_onoff(5, 0.0, 0.0, np.random.default_rng(0), True).all()


def test_T_PRIO_01_two_classes_and_bursts(cfg_factory):
    cfg = cfg_factory(**{"inference.process": "burst", "inference.burst_mult": 6.0})
    w = Workload(cfg, 800.0, 3000, seed=0)
    assert w.inf.shape[1] == 2
    hi_burst = w.inf[w.burst, 0].mean()
    hi_calm = w.inf[~w.burst, 0].mean()
    assert w.burst.any() and hi_burst > 4 * hi_calm
    assert w.inf[:, 1].mean() == pytest.approx(cfg.inference.rate * 0.7, rel=0.1)   # low-priority class does not burst
