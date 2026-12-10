"""Agent action space (spec §3.2) and action mask.

MultiDiscrete [L, L, L, 3, n_bw]:
* first 3 dimensions: CPU weight level for {VERIFY, TRAIN, INFER} in {0..L-1}, normalized to sum = 1 (if
  all three are 0, split evenly);
* dimension 4: verifier split mode across shards {backlog, oldest, arrival};
* dimension 5: bandwidth option index (omega^U, omega^I, omega^C = 1 - omega^U - omega^I) -- C12 is
  satisfied by construction;
* dimension 6 (if ``rl.hold_action``): 1 = keep the CPU ratio from the previous slot (ignore the first 3
  dimensions) -- helps the agent avoid oscillating between nearby levels causing unnecessary role switches.
Mask: drop bandwidth options with omega^U below the upload floor (C10) or omega^C below the FL chain
write floor (C11).
DQN uses a smaller discrete set: CPU level combinations {1,3,5} x 5 bandwidth options, shard mode = backlog.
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
    """Residual mode multiplier: 2^((k-c)/2), k = 0..L-1, c = (L-1)/2 -> middle level = 1 (exactly nominal)."""
    return 2.0 ** ((np.arange(L) - (L - 1) / 2) / 2)


def decode(cfg, a, prev_cpu=None, nominal_cpu=None, mode: str | None = None) -> SlotAction:
    """MultiDiscrete vector -> SlotAction. Residual mode: CPU ratio = nominal * level multiplier."""
    a = np.asarray(a, dtype=np.int64)
    opts = bw_options(cfg)
    mode = mode or cfg.rl.action_mode
    if mode == "residual" and nominal_cpu is not None:
        cpu = np.asarray(nominal_cpu, float) * residual_multipliers(cfg.rl.cpu_levels)[a[:3]]
    else:
        w = a[:3].astype(float)
        cpu = w if w.sum() > 0 else np.ones(3)
    if len(a) > 5 and a[5] == 1 and prev_cpu is not None and np.sum(prev_cpu) > 0:
        cpu = np.asarray(prev_cpu, dtype=float)              # keep old CPU ratio
    return SlotAction(cpu=tuple(cpu), shard_mode=int(a[3]), bw=opts[int(a[4])])


def bw_valid(cfg, floor: np.ndarray) -> np.ndarray:
    """Bandwidth option mask based on floor (omega^U, ., omega^C)."""
    opts = np.asarray(bw_options(cfg))
    ok = (opts[:, 0] >= floor[0] - 1e-12) & (opts[:, 2] >= floor[2] - 1e-12)
    return ok if ok.any() else np.ones(len(opts), dtype=bool)   # no option is sufficient -> handled by safety layer


def action_mask(cfg, floor: np.ndarray, hold: bool | None = None) -> np.ndarray:
    """Combined mask (bool) for MultiDiscrete following sb3-contrib MaskablePPO format."""
    L = cfg.rl.cpu_levels
    hold = cfg.rl.hold_action if hold is None else hold
    parts = [np.ones(L, bool)] * 3 + [np.ones(len(SHARD_MODES), bool), bw_valid(cfg, floor)]
    if hold:
        parts.append(np.ones(2, bool))
    return np.concatenate(parts)


def discrete_table(cfg) -> List[np.ndarray]:
    """Discrete action set for DQN (each element is a MultiDiscrete vector)."""
    L = cfg.rl.cpu_levels
    lv = sorted({1, (L - 1) // 2 + 1, L - 1} if L > 2 else {1})
    opts = bw_options(cfg)
    # 5 representative bandwidth options: omega^U = 0.05 (or middle level) with each omega^I level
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
    if cfg.rl.hold_action:                                    # "keep old CPU" with each bandwidth option
        table += [np.array([1, 1, 1, 0, b, 1], dtype=np.int64) for b in bw_idx]
    return table


def encode_nearest(cfg, act: SlotAction, mask_bw: np.ndarray | None = None) -> np.ndarray:
    """Continuous action -> nearest MultiDiscrete vector (used for behavior cloning/testing)."""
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
