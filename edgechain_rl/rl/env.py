"""Môi trường Gymnasium cho tác tử phân bổ (R11, đặc tả §3).

Trạng thái (vector chuẩn hóa, cắt trong [0, obs_clip]):
* pha round (one-hot 4) và vị trí trong round;
* mỗi shard (đệm tới K_max): Q_s, P_s, tuổi tx cũ nhất, tốc độ đến trượt (chuẩn hóa theo θ_nom/K);
* mỗi client: D_i, mẫu đã train/m_min, cờ sẵn sàng upload;
* suy luận: hàng đợi và tốc độ đến theo lớp ưu tiên;
* tài nguyên: tỉ lệ node theo vai trò, node đang khóa, băng thông và tỉ lệ CPU của hành động trước;
* tiến độ FL: phần upload còn thiếu, số client sẵn sàng, AGG xong, đã ghi FL chain;
* lược đồ chữ ký: kích thước tx, thời gian verify;
* nhu cầu quy đổi ra số node (đã thêm ở vòng lặp 2): số node cần cho VERIFY/TRAIN/INFER chia cho số node làm
  việc, áp lực consensus (tx chờ / năng lực finalize với ω^C hiện tại), băng thông suy luận cần thiết.
Hành động: MultiDiscrete (rl/actions.py) với ``action_masks()`` cho MaskablePPO.
Phần thưởng: r_t = u(t)/u_scale — đúng hàm dùng để đánh giá mọi chính sách.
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
    th = max(sim.nom.theta * cfg.time.delta, 1.0)           # tx/slot danh định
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
    # nhu cầu theo đơn vị node (đặc trưng giúp ánh xạ trạng thái → tỉ lệ gần tuyến tính)
    c, delta = sim.costs, cfg.time.delta
    Fw = float(sim.pool.F[workers].mean()) * delta
    need_V = (sim.Q.total() + sim.arr_ema.sum()) * c.c_V / Fw
    need_L = (kappa * sim.fin_ema * cfg.time.T_R / r.T_train + sim.gate.D.total() / cfg.fl.L_D) * c.c_L / Fw
    need_I = (sim.IQ[0].total() + sim.IQ[1].total() + sim.inf_ema.sum()) * c.c_I / Fw
    cons = (sim.P.total() + sim.arr_ema.sum()) / max(sim.finalize_capacity(float(sim.last_bw[2]) or 0.7), 1.0)
    bwI = sim.inf_ema.sum() * c.b_I / (sim.W * delta)
    v += [need_V / nw, need_L / nw, need_I / nw, cons / 5.0, bwI]
    if cfg.rl.obs_trend if trend is None else trend:
        # xu hướng (vòng lặp 6): EMA nhanh − EMA chậm, áp lực thiếu hụt m_min trên số slot train còn lại
        left = max(r.T_train - r.tau(sim.t), 0) if ph == "train" else 0
        deficit = sim.deficit() / max(cfg.fl.m_min, 1)
        v += [1.0 + (sim.arr_ema.sum() - sim.arr_ema_slow.sum()) / th,
              1.0 + (sim.inf_ema[0] - sim.inf_ema_slow[0]) / lam_h / 3.0,
              float(deficit.mean()) * r.T_train / max(left, 1) / r.T_train if left else float(deficit.mean()),
              float((deficit > 0).mean())]
    out = np.clip(np.asarray(v, dtype=np.float32), 0.0, cfg.rl.obs_clip)
    return out


class EdgeChainEnv(gym.Env):
    """Một episode = một lần mô phỏng ``horizon`` slot. ``scenario_fn(rng) -> Config`` (tùy chọn) ngẫu nhiên hóa
    kịch bản mỗi episode; nếu không có thì dùng ``cfg`` cố định. Seed episode lấy từ ``seeds`` (vòng lặp) hoặc
    sinh từ rng của env (tách biệt seed huấn luyện/đánh giá)."""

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
    """Thế năng Φ(s) = (w_U + λ_R)/u_scale · Σ_i min(trained_i/m_min, 1): tiến độ round hiện tại.
    Shaping F = γΦ(s') − Φ(s) (Ng, Harada & Russell 1999) không đổi chính sách tối ưu; nó trải thưởng/phạt cuối
    round lên các slot train để giảm phương sai ước lượng lợi thế."""
    rw = sim.cfg.reward
    prog = np.minimum(sim.rounds.trained / max(sim.cfg.fl.m_min, 1), 1.0).sum()
    return (rw.w_U + rw.lam_R) / sim.u_scale * float(prog)


class ShapingWrapper(gym.Wrapper):
    """Cộng shaping dựa trên thế năng vào phần thưởng (chỉ dùng khi huấn luyện; đặt NGOÀI Monitor để đường cong
    học ghi phần thưởng thật)."""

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
    """Bọc cho DQN: Discrete(n) → vector MultiDiscrete trong ``discrete_table``. DQN (sb3) không hỗ trợ mặt nạ,
    hành động vi phạm sàn băng thông được lớp an toàn chung của bộ mô phỏng hiệu chỉnh."""

    def __init__(self, env: EdgeChainEnv):
        super().__init__(env)
        self.table = discrete_table(env.base_cfg)   # theo cấu hình gốc (rl.hold_action quyết định độ dài)
        self.action_space = gym.spaces.Discrete(len(self.table))

    def step(self, action):
        return self.env.step(self.table[int(action)])
