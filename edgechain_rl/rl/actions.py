"""Không gian hành động của tác tử (đặc tả §3.2) và mặt nạ hành động.

MultiDiscrete [L, L, L, 3, n_bw]:
* 3 chiều đầu: mức trọng số CPU cho {VERIFY, TRAIN, INFER} ∈ {0..L−1}, chuẩn hóa tổng = 1 (cả ba bằng 0 →
  chia đều);
* chiều 4: chế độ chia verifier giữa shard {backlog, oldest, arrival};
* chiều 5: chỉ số phương án băng thông (ω^U, ω^I, ω^C=1−ω^U−ω^I) — C12 thỏa mãn theo cấu trúc;
* chiều 6 (nếu ``rl.hold_action``): 1 = giữ nguyên tỉ lệ CPU của slot trước (bỏ qua 3 chiều đầu) — giúp tác tử
  tránh dao động giữa các mức gần nhau gây chuyển vai trò không cần thiết.
Mặt nạ: loại phương án băng thông có ω^U < sàn hạn upload (C10) hoặc ω^C < sàn ghi FL chain (C11).
DQN dùng tập rời rạc nhỏ hơn: các tổ hợp mức CPU {1,3,5} × 5 phương án băng thông, chế độ shard = backlog.
"""
from __future__ import annotations

import itertools
from typing import List, Tuple

import numpy as np

from ..sim.allocation import SHARD_MODES, SlotAction


def bw_options(cfg) -> List[Tuple[float, float, float]]:
    return [(u, i, round(1.0 - u - i, 6)) for u in cfg.rl.bw_U_levels for i in cfg.rl.bw_I_levels]


def nvec(cfg, hold: bool | None = None) -> List[int]:
    L = cfg.rl.cpu_levels
    hold = cfg.rl.hold_action if hold is None else hold
    return [L, L, L, len(SHARD_MODES), len(bw_options(cfg))] + ([2] if hold else [])


def residual_multipliers(L: int) -> np.ndarray:
    """Hệ số nhân chế độ residual: 2^((k−c)/2), k = 0..L−1, c = (L−1)/2 → mức giữa = 1 (đúng danh định)."""
    return 2.0 ** ((np.arange(L) - (L - 1) / 2) / 2)


def decode(cfg, a, prev_cpu=None, nominal_cpu=None, mode: str | None = None) -> SlotAction:
    """Vector MultiDiscrete → SlotAction. Chế độ residual: tỉ lệ CPU = danh định × hệ số nhân theo mức."""
    a = np.asarray(a, dtype=np.int64)
    opts = bw_options(cfg)
    mode = mode or cfg.rl.action_mode
    if mode == "residual" and nominal_cpu is not None:
        cpu = np.asarray(nominal_cpu, float) * residual_multipliers(cfg.rl.cpu_levels)[a[:3]]
    else:
        w = a[:3].astype(float)
        cpu = w if w.sum() > 0 else np.ones(3)
    if len(a) > 5 and a[5] == 1 and prev_cpu is not None and np.sum(prev_cpu) > 0:
        cpu = np.asarray(prev_cpu, dtype=float)              # giữ tỉ lệ CPU cũ
    return SlotAction(cpu=tuple(cpu), shard_mode=int(a[3]), bw=opts[int(a[4])])


def bw_valid(cfg, floor: np.ndarray) -> np.ndarray:
    """Mặt nạ phương án băng thông theo sàn (ω^U, ·, ω^C)."""
    opts = np.asarray(bw_options(cfg))
    ok = (opts[:, 0] >= floor[0] - 1e-12) & (opts[:, 2] >= floor[2] - 1e-12)
    return ok if ok.any() else np.ones(len(opts), dtype=bool)   # không phương án nào đủ → lớp an toàn xử lý


def action_mask(cfg, floor: np.ndarray, hold: bool | None = None) -> np.ndarray:
    """Mặt nạ ghép (bool) cho MultiDiscrete theo định dạng sb3-contrib MaskablePPO."""
    L = cfg.rl.cpu_levels
    hold = cfg.rl.hold_action if hold is None else hold
    parts = [np.ones(L, bool)] * 3 + [np.ones(len(SHARD_MODES), bool), bw_valid(cfg, floor)]
    if hold:
        parts.append(np.ones(2, bool))
    return np.concatenate(parts)


def discrete_table(cfg) -> List[np.ndarray]:
    """Tập hành động rời rạc cho DQN (mỗi phần tử là một vector MultiDiscrete)."""
    L = cfg.rl.cpu_levels
    lv = sorted({1, (L - 1) // 2 + 1, L - 1} if L > 2 else {1})
    opts = bw_options(cfg)
    # 5 phương án băng thông đại diện: ω^U = 0.05 (hoặc mức giữa) với các mức ω^I
    u_mid = cfg.rl.bw_U_levels[min(1, len(cfg.rl.bw_U_levels) - 1)]
    bw_idx = [k for k, o in enumerate(opts) if abs(o[0] - u_mid) < 1e-9]
    seen, table = set(), []
    for w in itertools.product(lv, lv, lv):
        key = tuple(np.round(np.asarray(w) / sum(w), 4))
        if key in seen:
            continue
        seen.add(key)
        for b in bw_idx:
            table.append(np.array([w[0], w[1], w[2], 0, b] + ([0] if cfg.rl.hold_action else []), dtype=np.int64))
    if cfg.rl.hold_action:                                    # "giữ CPU cũ" với từng phương án băng thông
        table += [np.array([1, 1, 1, 0, b, 1], dtype=np.int64) for b in bw_idx]
    return table


def encode_nearest(cfg, act: SlotAction, mask_bw: np.ndarray | None = None) -> np.ndarray:
    """Hành động liên tục → vector MultiDiscrete gần nhất (dùng cho nhân bản hành vi/kiểm thử)."""
    L = cfg.rl.cpu_levels
    f = act.cpu_fractions()
    best, best_err = None, np.inf
    for w in itertools.product(range(L), repeat=3):
        ww = np.asarray(w, float)
        if ww.sum() == 0:
            continue
        err = np.abs(ww / ww.sum() - f).sum()
        if err < best_err - 1e-12:
            best, best_err = ww, err
    opts = np.asarray(bw_options(cfg))
    d = np.abs(opts - np.asarray(act.bw_shares())).sum(axis=1)
    if mask_bw is not None:
        d = np.where(mask_bw, d, np.inf)
    return np.array([*best.astype(int), int(act.shard_mode), int(np.argmin(d))], dtype=np.int64)
