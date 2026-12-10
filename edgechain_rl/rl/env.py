"""Gymnasium environment for the allocation agent (R11, spec §3).

State (normalized vector, clipped to [0, obs_clip]):
* round phase (one-hot 4) and position within the round;
* per shard (padded to K_max): Q_s, P_s, age of oldest tx, arrival rate slip (normalized by theta_nom/K);
* per client: D_i, samples trained/m_min, upload-ready flag;
* inference: queue and arrival rate per priority class;
* resources: node ratio by role, locked nodes, bandwidth and CPU ratio of the previous action;
* FL progress: missing upload fraction, number of ready clients, AGG done, FL chain committed;
* signature scheme: tx size, verify time;
* demand converted to node units (added in loop 2): nodes needed for VERIFY/TRAIN/INFER divided by number of
  worker nodes, consensus pressure (pending tx / finalize capacity with current omega^C), required inference
  bandwidth.
Action: MultiDiscrete (rl/actions.py) with ``action_masks()`` for MaskablePPO.
Reward: r_t = u(t)/u_scale -- the same function used to evaluate every policy.
"""
from __future__ import annotations

from typing import Callable, Optional

import gymnasium as gym
import numpy as np

from ..fl.rounds import PHASES
from ..sim.simulator import Simulator
from ..tasks import Role
from .actions import action_mask, decode, discrete_table, nvec


def obs_dim(cfg, trend: bool | None = None) -> int:
    trend = cfg.rl.obs_trend if trend is None else trend
    return 5 + 4 * cfg.rl.K_max + 3 * cfg.workload.I + 4 + 11 + 4 + 2 + 5 + (4 if trend else 0)


def build_obs(sim: Simulator, trend: bool | None = None) -> np.ndarray:
    cfg = sim.cfg
    K, Km, I = sim.K, cfg.rl.K_max, sim.I
    th = max(sim.nom.theta * cfg.time.delta, 1.0)           # nominal tx/slot
    per_shard = th / K
    kappa = cfg.workload.kappa
    r = sim.rounds
    ph = sim.phase()
    v = [float(ph == p) for p in PHASES] + [r.tau(sim.t) / r.T_R]
    sh = np.zeros((4, Km))
    sh[0, :K] = sim.Q_shard() / per_shard
    sh[1, :K] = sim.P_shard() / per_shard
    sh[2, :K] = (sim.oldest_shard("Q") + 1) / cfg.chain.L_max
    sh[3, :K] = sim.arr_ema / per_shard
    v += list(sh.ravel())
    D = sim.gate.available() / (kappa * th / I)
    v += list(D / 10.0) + list(r.trained / max(cfg.fl.m_min, 1)) + list(r.ready.astype(float))
    inf = cfg.inference
    lam_h = max(inf.rate * inf.high_frac * cfg.time.delta, 1e-6)
    lam_l = max(inf.rate * (1 - inf.high_frac) * cfg.time.delta, 1e-6)
    v += [sim.IQ[0].total() / lam_h, sim.IQ[1].total() / lam_l, sim.inf_ema[0] / lam_h, sim.inf_ema[1] / lam_l]
    workers = sim.pool.committee < 0
    nw = max(workers.sum(), 1)
    v += [np.sum(sim.role == ro) / nw for ro in (Role.VERIFY, Role.TRAIN, Role.INFER, Role.AGG)]
    v += [np.sum(workers & (sim.lock > sim.t)) / nw]
    v += list(sim.last_bw) + list(sim.last_cpu)
    v += [r.up_left.sum() / max(I * sim.costs.L_M, 1), r.ready.sum() / I, float(r.agg_done), float(r.committed)]
    v += [sim.scheme.tx_bytes / 5000.0, sim.scheme.verify_us / 1000.0]
    # demand expressed in node units (feature that helps map state -> near-linear ratio)
    c, delta = sim.costs, cfg.time.delta
    Fw = float(sim.pool.F[workers].mean()) * delta
    need_V = (sim.Q.total() + sim.arr_ema.sum()) * c.c_V / Fw
    need_L = (kappa * sim.fin_ema * cfg.time.T_R / r.T_train + sim.gate.D.total() / cfg.fl.L_D) * c.c_L / Fw
    need_I = (sim.IQ[0].total() + sim.IQ[1].total() + sim.inf_ema.sum()) * c.c_I / Fw
    cons = (sim.P.total() + sim.arr_ema.sum()) / max(sim.finalize_capacity(float(sim.last_bw[2]) or 0.7), 1.0)
    bwI = sim.inf_ema.sum() * c.b_I / (sim.W * delta)
    v += [need_V / nw, need_L / nw, need_I / nw, cons / 5.0, bwI]
    if cfg.rl.obs_trend if trend is None else trend:
        # trend (loop 6): fast EMA - slow EMA, m_min deficit pressure over remaining train slots
        left = max(r.T_train - r.tau(sim.t), 0) if ph == "train" else 0
        deficit = sim.deficit() / max(cfg.fl.m_min, 1)
        v += [1.0 + (sim.arr_ema.sum() - sim.arr_ema_slow.sum()) / th,
              1.0 + (sim.inf_ema[0] - sim.inf_ema_slow[0]) / lam_h / 3.0,
              float(deficit.mean()) * r.T_train / max(left, 1) / r.T_train if left else float(deficit.mean()),
              float((deficit > 0).mean())]
    out = np.clip(np.asarray(v, dtype=np.float32), 0.0, cfg.rl.obs_clip)
    return out


class EdgeChainEnv(gym.Env):
    """One episode = one simulation run of ``horizon`` slots. ``scenario_fn(rng) -> Config`` (optional) randomizes
    the scenario each episode; otherwise the fixed ``cfg`` is used. Episode seed comes from ``seeds`` (round-robin)
    or is generated from the env's rng (keeps train/eval seeds separate)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg, scenario_fn: Optional[Callable] = None, seeds=None, ledger: bool = False,
                 horizon: Optional[int] = None, seed_offset: int = 1_000_000):
        super().__init__()
        self.base_cfg = cfg
        self.scenario_fn = scenario_fn
        self.seeds = list(seeds) if seeds is not None else None
        self.ledger = ledger
        self.horizon = horizon
        self.seed_offset = seed_offset
        self._ep = 0
        self.action_space = gym.spaces.MultiDiscrete(nvec(cfg))
        self.observation_space = gym.spaces.Box(0.0, cfg.rl.obs_clip, shape=(obs_dim(cfg),), dtype=np.float32)
        self._rng = np.random.default_rng(seed_offset)
        self.sim: Optional[Simulator] = None

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed + self.seed_offset)
        cfg = self.scenario_fn(self._rng) if self.scenario_fn else self.base_cfg
        if self.seeds:
            ep_seed = int(self.seeds[self._ep % len(self.seeds)])
        else:
            ep_seed = int(self._rng.integers(self.seed_offset, 2 * self.seed_offset))
        self._ep += 1
        self.sim = Simulator(cfg, seed=ep_seed, record=False, ledger=self.ledger, horizon=self.horizon,
                             strict=False)
        from ..baselines import nominal_split
        self.nominal_cpu = nominal_split(self.sim)[0]
        return build_obs(self.sim), {"seed": ep_seed, "scenario": cfg.name}

    def step(self, action):
        info = self.sim.step(decode(self.sim.cfg, action, self.sim.last_cpu, self.nominal_cpu))
        obs = build_obs(self.sim) if not self.sim.done else np.zeros(self.observation_space.shape, np.float32)
        return obs, float(info["r"]), bool(self.sim.done), False, {"u": info["u"]}

    def action_masks(self) -> np.ndarray:
        return action_mask(self.sim.cfg, self.sim.bw_floor())


def round_potential(sim: Simulator) -> float:
    """Potential Phi(s) = (w_U + lambda_R)/u_scale * sum_i min(trained_i/m_min, 1): progress of the current round.
    Shaping F = gamma*Phi(s') - Phi(s) (Ng, Harada & Russell 1999) does not change the optimal policy; it spreads
    the end-of-round reward/penalty across the train slots to reduce advantage estimation variance."""
    rw = sim.cfg.reward
    prog = np.minimum(sim.rounds.trained / max(sim.cfg.fl.m_min, 1), 1.0).sum()
    return (rw.w_U + rw.lam_R) / sim.u_scale * float(prog)


class ShapingWrapper(gym.Wrapper):
    """Adds potential-based shaping to the reward (training only; placed OUTSIDE Monitor so the learning curve
    records the true reward)."""

    def __init__(self, env, gamma: float):
        super().__init__(env)
        self.gamma = gamma

    def reset(self, **kw):
        out = super().reset(**kw)
        self._phi = round_potential(self.env.unwrapped.sim)
        return out

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        sim = self.env.unwrapped.sim
        phi = 0.0 if (term or trunc) else round_potential(sim)
        r_s = r + self.gamma * phi - self._phi
        self._phi = phi
        return obs, r_s, term, trunc, info


class DiscreteActionEnv(gym.Wrapper):
    """Wrapper for DQN: Discrete(n) -> MultiDiscrete vector in ``discrete_table``. DQN (sb3) does not support
    masking; actions violating the bandwidth floor are corrected by the simulator's shared safety layer."""

    def __init__(self, env: EdgeChainEnv):
        super().__init__(env)
        self.table = discrete_table(env.base_cfg)   # based on the original config (rl.hold_action decides length)
        self.action_space = gym.spaces.Discrete(len(self.table))

    def step(self, action):
        return self.env.step(self.table[int(action)])
