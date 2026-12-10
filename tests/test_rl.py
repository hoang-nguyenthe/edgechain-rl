"""T-RL-*: Gymnasium environment, action masks, reward, PPO/DQN learning (R11, R14)."""
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from edgechain_rl.baselines import RandomPolicy
from edgechain_rl.config import with_overrides
from edgechain_rl.rl.actions import (action_mask, bw_options, bw_valid, decode, discrete_table, encode_nearest,
                                     nvec)
from edgechain_rl.rl.env import DiscreteActionEnv, EdgeChainEnv, build_obs, obs_dim
from edgechain_rl.rl.scenarios import make_randomizer
from edgechain_rl.runner import run_episode
from edgechain_rl.sim.allocation import SlotAction, check_assignment


def test_T_RL_01_env_checker(small_cfg):
    env = EdgeChainEnv(small_cfg, horizon=40)
    check_env(env, warn=False)
    check_env(DiscreteActionEnv(EdgeChainEnv(small_cfg, horizon=40)), warn=False)
    o, info = env.reset(seed=3)
    assert o.shape == (obs_dim(small_cfg),) and env.observation_space.contains(o)
    assert list(env.action_space.nvec) == nvec(small_cfg) == [6, 6, 6, 3, 15, 2]
    assert nvec(small_cfg, hold=False) == [6, 6, 6, 3, 15]


def test_T_RL_02_randomized_scenarios_and_seed_separation(small_cfg):
    env = EdgeChainEnv(small_cfg, scenario_fn=make_randomizer(small_cfg, 40), horizon=40)
    names, seeds = set(), set()
    for k in range(6):
        _, info = env.reset(seed=k)
        seeds.add(info["seed"])
        names.add((env.sim.cfg.workload.process, round(env.sim.cfg.workload.load, 3)))
    assert len(names) > 1
    assert min(seeds) >= 1_000_000                       # training seeds are separated from evaluation seeds (0..9)


def test_T_RL_03_masks_never_allow_constraint_violation(small_cfg):
    """For every state encountered, every action allowed by the mask: (a) does not require the bandwidth
    safety layer to adjust it (C10-C12 already satisfied), (b) satisfies node assignment C1-C3."""
    env = EdgeChainEnv(small_cfg, horizon=60)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    opts = bw_options(small_cfg)
    saw_masked = False
    while not env.sim.done:
        m = env.action_masks()
        o = 3 * small_cfg.rl.cpu_levels + 3                    # position of the bandwidth mask segment
        bw_m = m[o:o + len(opts)]
        assert len(m) == sum(nvec(small_cfg))
        saw_masked |= not bw_m.all()
        floor = env.sim.bw_floor()
        for k in np.nonzero(bw_m)[0]:
            a = decode(small_cfg, [1, 1, 1, 0, k, 0])
            assert np.allclose(env.sim.project_action(a).bw, a.bw_shares())
            assert opts[k][0] >= floor[0] - 1e-12 and opts[k][2] >= floor[2] - 1e-12
            assert sum(opts[k]) <= 1 + 1e-9
        valid = [np.nonzero(m[o:o + n])[0] for o, n in zip(np.cumsum([0] + nvec(small_cfg)[:-1]), nvec(small_cfg))]
        act = [int(rng.choice(v)) for v in valid]
        env.step(act)
        check_assignment(env.sim.pool, _last_assignment(env.sim), env.sim.t - 1)
    assert saw_masked                                    # the mask actually excludes options during the upload phase


def _last_assignment(sim):
    from edgechain_rl.sim.allocation import Assignment
    return Assignment(role=sim.role, target=sim.target, lock_until=sim.lock, serving=sim.serving)


def test_T_RL_04_reward_is_scaled_utility(small_cfg):
    env = EdgeChainEnv(small_cfg, horizon=30)
    env.reset(seed=1)
    for _ in range(30):
        o, r, term, trunc, info = env.step(env.action_space.sample())
        assert r == pytest.approx(info["u"] / env.sim.u_scale)
    assert term and not trunc


def test_T_RL_05_action_codecs(small_cfg):
    a = decode(small_cfg, [0, 0, 0, 2, 3])
    assert np.allclose(a.cpu_fractions(), 1 / 3) and a.shard_mode == 2
    t = discrete_table(small_cfg)
    assert 30 < len(t) < 200 and all(len(x) == 6 for x in t) and sum(x[5] for x in t) == len(small_cfg.rl.bw_I_levels)
    held = decode(small_cfg, [5, 0, 0, 0, 3, 1], prev_cpu=(0.2, 0.5, 0.3))
    assert np.allclose(held.cpu_fractions(), [0.2, 0.5, 0.3])           # "hold" dimension uses the previous ratios
    assert np.allclose(decode(small_cfg, [5, 0, 0, 0, 3, 0], prev_cpu=(0.2, 0.5, 0.3)).cpu_fractions(), [1, 0, 0])
    assert len(action_mask(small_cfg, np.zeros(3), hold=False)) == 6 + 6 + 6 + 3 + 15
    e = encode_nearest(small_cfg, SlotAction(cpu=(0.1, 0.5, 0.4), bw=(0.05, 0.2, 0.75)))
    assert np.allclose(decode(small_cfg, e).cpu_fractions(), [0.1, 0.5, 0.4], atol=0.05) and e[4] == 7
    assert bw_valid(small_cfg, np.array([0.9, 0, 0.9])).all()       # no option is sufficient -> nothing is blocked
    assert action_mask(small_cfg, np.zeros(3)).all()


def test_T_RL_06_short_ppo_training_beats_random(small_cfg, tmp_path):
    """PPO learns: after a short training run, the (deterministic) reward is higher than RANDOM on the same seed."""
    from edgechain_rl.rl.agents import RLPolicy, train_ppo
    cfg = with_overrides(small_cfg, **{"chain.merkle": False})
    path = train_ppo(cfg, str(tmp_path / "ppo"), total_steps=6000, n_envs=2, horizon=60, subproc=False,
                     save_every=3000, hyper={"n_steps": 120, "batch_size": 120, "n_epochs": 5, "learning_rate": 1e-3})
    assert (tmp_path / "ppo" / "vecnormalize.pkl").exists() and (tmp_path / "ppo" / "learning_curve.csv").exists()
    assert list((tmp_path / "ppo" / "checkpoints").glob("*.zip"))
    pol = RLPolicy(path, "ppo")
    rl = np.mean([run_episode(cfg, pol, s, ledger=False).summary["total_reward"] for s in (0, 1)])
    rnd = np.mean([run_episode(cfg, RandomPolicy(), s, ledger=False).summary["total_reward"] for s in (0, 1)])
    assert rl > rnd


def test_T_RL_07_dqn_trains_and_acts(small_cfg, tmp_path):
    from edgechain_rl.rl.agents import RLPolicy, train_dqn
    cfg = with_overrides(small_cfg, **{"chain.merkle": False})
    path = train_dqn(cfg, str(tmp_path / "dqn"), total_steps=600, n_envs=1, horizon=60, subproc=False,
                     hyper={"learning_starts": 100, "buffer_size": 1000})
    r = run_episode(cfg, RLPolicy(path, "dqn"), 0, ledger=False)
    assert r.summary["slots"] == 60
    with pytest.raises(ValueError):
        RLPolicy(path, "a2c")


def test_T_RL_08_observation_reacts_to_load(small_cfg):
    lo = EdgeChainEnv(with_overrides(small_cfg, **{"workload.load": 0.3}), horizon=40)
    hi = EdgeChainEnv(with_overrides(small_cfg, **{"workload.load": 1.5}), horizon=40)
    for e in (lo, hi):
        e.reset(seed=0)
        for _ in range(10):
            e.step([1, 1, 1, 0, 7, 0])
    assert build_obs(hi.sim, trend=False)[-5:-2].sum() > build_obs(lo.sim, trend=False)[-5:-2].sum()  # node demand
    assert len(build_obs(hi.sim, trend=True)) == obs_dim(small_cfg, True) == obs_dim(small_cfg, False) + 4


def test_T_RL_09_potential_shaping_telescopes(small_cfg):
    """Potential-based shaping: with gamma = 1, total shaped reward = total true reward - Phi(s0) (Phi at the
    end = 0), so the optimal policy is unchanged; Monitor/evaluation uses the true reward."""
    from edgechain_rl.rl.env import ShapingWrapper, round_potential
    env = EdgeChainEnv(small_cfg, horizon=60)
    w = ShapingWrapper(env, gamma=1.0)
    w.reset(seed=2)
    phi0 = round_potential(env.sim)
    true = shaped = 0.0
    done = False
    while not done:
        _, r, done, _, info = w.step([1, 3, 2, 0, 7, 0])
        shaped += r
        true += info["u"] / env.sim.u_scale
    assert shaped == pytest.approx(true - phi0, rel=1e-9, abs=1e-9)
    assert round_potential(env.sim) >= 0


def test_T_RL_10_residual_mode_decoding(small_cfg):
    from edgechain_rl.rl.actions import residual_multipliers
    m = residual_multipliers(5)
    assert m[2] == pytest.approx(1.0) and m[0] == pytest.approx(0.5) and m[-1] == pytest.approx(2.0)
    cfg = with_overrides(small_cfg, **{"rl.action_mode": "residual", "rl.cpu_levels": 5})
    a = decode(cfg, [2, 2, 2, 0, 0, 0], nominal_cpu=(0.1, 0.5, 0.4))
    assert np.allclose(a.cpu_fractions(), [0.1, 0.5, 0.4])
    with pytest.raises(ValueError):
        with_overrides(small_cfg, **{"rl.action_mode": "x"})
