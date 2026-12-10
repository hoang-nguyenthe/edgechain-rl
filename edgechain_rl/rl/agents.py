"""RL agents (R11, R14): masked PPO (sb3-contrib MaskablePPO, primary) and DQN (sb3, secondary).

* ``train_ppo`` / ``train_dqn``: train on randomized scenarios, multiple parallel envs, periodic checkpoint
  saving and learning curve (learning_curve.csv: step, episode reward).
* ``RLPolicy``: wraps a trained model as a policy with the same interface as the baseline (``act(sim)``),
  deterministic actions (deterministic=True) during evaluation.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config, config_to_dict
from .actions import action_mask, decode, discrete_table
from .env import DiscreteActionEnv, EdgeChainEnv, ShapingWrapper, build_obs
from .scenarios import make_randomizer


def _make_env_fn(cfg: Config, rank: int, horizon: int, discrete: bool, seed: int, gamma: float = 0.99):
    def _f():
        from stable_baselines3.common.monitor import Monitor
        env = EdgeChainEnv(cfg, scenario_fn=make_randomizer(cfg, horizon), horizon=horizon,
                           seed_offset=1_000_000 + 10_000 * rank + seed)
        env.reset(seed=seed * 100 + rank)
        if discrete:
            env = DiscreteActionEnv(env)
        env = Monitor(env)
        if cfg.rl.shaping:
            env = ShapingWrapper(env, gamma)
        return env
    return _f


def _vec_env(cfg, n_envs: int, horizon: int, discrete: bool, seed: int, subproc: bool, gamma: float = 0.99):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    fns = [_make_env_fn(cfg, i, horizon, discrete, seed, gamma) for i in range(n_envs)]
    if subproc and n_envs > 1:
        return SubprocVecEnv(fns, start_method="spawn")
    return DummyVecEnv(fns)


def _curve_callback(path: Path):
    from stable_baselines3.common.callbacks import BaseCallback

    class CurveLogger(BaseCallback):
        """Write the reward of each completed episode (from Monitor) to CSV."""

        def _on_training_start(self) -> None:
            self.fh = open(path, "w", newline="")
            self.w = csv.writer(self.fh)
            self.w.writerow(["timesteps", "episode_reward", "episode_len", "wall_s"])
            self.t0 = time.time()

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                ep = info.get("episode")
                if ep:
                    self.w.writerow([self.num_timesteps, ep["r"], ep["l"], round(time.time() - self.t0, 1)])
            self.fh.flush()
            return True

        def _on_training_end(self) -> None:
            self.fh.close()

    return CurveLogger()


def train_ppo(cfg: Config, out_dir: str, total_steps: int = 400_000, n_envs: int = 8, horizon: int = 400,
              seed: int = 0, subproc: bool = True, save_every: int = 50_000, hyper: Optional[dict] = None,
              init_from: Optional[str] = None, normalize: bool = True):
    """Train MaskablePPO. ``normalize``: running normalization of observations/reward (VecNormalize), stats
    saved to vecnormalize.pkl next to the model. Returns the path of the final model."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import VecNormalize

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp = dict(learning_rate=3e-4, n_steps=400, batch_size=800, n_epochs=10, gamma=0.99, gae_lambda=0.95,
              ent_coef=0.01, clip_range=0.2, policy_kwargs=dict(net_arch=[128, 128]))
    hp.update(hyper or {})
    env = _vec_env(cfg, n_envs, horizon, False, seed, subproc, hp["gamma"])
    if normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=hp["gamma"])
    if init_from:
        model = MaskablePPO.load(init_from, env=env, **{k: v for k, v in hp.items() if k != "policy_kwargs"})
    else:
        model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **hp)
    cbs = CallbackList([CheckpointCallback(max(save_every // n_envs, 1), str(out / "checkpoints"), name_prefix="ppo"),
                        _curve_callback(out / "learning_curve.csv")])
    model.learn(total_timesteps=total_steps, callback=cbs)
    path = out / "ppo_final.zip"
    model.save(path)
    if normalize:
        env.save(str(out / "vecnormalize.pkl"))
    (out / "train_meta.json").write_text(json.dumps({"algo": "MaskablePPO", "steps": total_steps, "n_envs": n_envs,
                                                     "horizon": horizon, "seed": seed, "hyper": {k: str(v) for k, v in hp.items()},
                                                     "base_config": config_to_dict(cfg)}, indent=1, default=str))
    env.close()
    return str(path)


def train_dqn(cfg: Config, out_dir: str, total_steps: int = 200_000, n_envs: int = 4, horizon: int = 400,
              seed: int = 0, subproc: bool = True, save_every: int = 50_000, hyper: Optional[dict] = None):
    """Train DQN on the discretized action set (secondary)."""
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = _vec_env(cfg, n_envs, horizon, True, seed, subproc, (hyper or {}).get("gamma", 0.98))
    hp = dict(learning_rate=5e-4, buffer_size=100_000, learning_starts=5_000, batch_size=256, gamma=0.98,
              train_freq=4, target_update_interval=2_000, exploration_fraction=0.3, exploration_final_eps=0.03,
              policy_kwargs=dict(net_arch=[128, 128]))
    hp.update(hyper or {})
    model = DQN("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **hp)
    cbs = CallbackList([CheckpointCallback(max(save_every // n_envs, 1), str(out / "checkpoints"), name_prefix="dqn"),
                        _curve_callback(out / "learning_curve.csv")])
    model.learn(total_timesteps=total_steps, callback=cbs)
    path = out / "dqn_final.zip"
    model.save(path)
    (out / "train_meta.json").write_text(json.dumps({"algo": "DQN", "steps": total_steps, "n_envs": n_envs,
                                                     "horizon": horizon, "seed": seed, "hyper": {k: str(v) for k, v in hp.items()},
                                                     "base_config": config_to_dict(cfg)}, indent=1, default=str))
    env.close()
    return str(path)


class RLPolicy:
    """Policy from a trained model (PPO or DQN), usable with ``runner.run_episode``."""

    def __init__(self, model_path: str, algo: str = "ppo", name: Optional[str] = None, deterministic: bool = True):
        self.algo = algo.lower()
        self.name = name or self.algo.upper()
        self.deterministic = deterministic
        if self.algo == "ppo":
            from sb3_contrib import MaskablePPO
            self.model = MaskablePPO.load(model_path, device="cpu")
        elif self.algo == "dqn":
            from stable_baselines3 import DQN
            self.model = DQN.load(model_path, device="cpu")
        else:
            raise ValueError(algo)
        self.table = None
        self.obs_rms = None
        from pathlib import Path as _P
        meta = _P(model_path).parent / "train_meta.json"
        self.mode = "absolute"                            # action mode used during training
        self.trend = False
        if meta.exists():
            bc = json.loads(meta.read_text()).get("base_config", {})
            self.mode = bc.get("rl", {}).get("action_mode", "absolute")
            self.trend = bool(bc.get("rl", {}).get("obs_trend", False))   # old models: no trend feature
        vn = _P(model_path).parent / "vecnormalize.pkl"
        if vn.exists():                                   # observation normalization stats from training
            import pickle
            with open(vn, "rb") as fh:
                v = pickle.load(fh)
            self.obs_rms, self.clip_obs, self.eps = v.obs_rms, v.clip_obs, v.epsilon

    def _norm(self, obs):
        if self.obs_rms is None:
            return obs
        return np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps), -self.clip_obs,
                       self.clip_obs).astype(np.float32)

    def reset(self, sim, seed: int = 0) -> None:
        from ..baselines import nominal_split
        self.nominal_cpu = nominal_split(sim)[0]
        if self.algo == "dqn":
            self.table = discrete_table(sim.cfg)
        else:                                             # compatibility with old models without the "hold" dimension
            self.hold = len(self.model.action_space.nvec) > 5

    def act(self, sim):
        obs = self._norm(build_obs(sim, trend=self.trend))
        if self.algo == "ppo":
            a, _ = self.model.predict(obs, deterministic=self.deterministic,
                                      action_masks=action_mask(sim.cfg, sim.bw_floor(), hold=self.hold))
            return decode(sim.cfg, a, sim.last_cpu, self.nominal_cpu, self.mode)
        a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return decode(sim.cfg, self.table[int(a)], sim.last_cpu, self.nominal_cpu, self.mode)
