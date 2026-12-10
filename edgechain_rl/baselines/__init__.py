"""Baseline policies (R18, spec §4) - same interface ``act(sim) -> SlotAction`` as the RL agent.

* RANDOM  : each slot picks random CPU ratios (Dirichlet(1,1,1)), random shard mode and bandwidth
            option from the valid set (respecting the C10/C11 mask).
* FIXED   : CPU ratios proportional to nominal demand (F_V, F_L, F_I computed once from config), fixed bandwidth
            omega^U = 0.05, omega^I = 1.5 x nominal omega^I, omega^C = the remainder.
* GREEDY  : each slot assigns free nodes one by one (strongest first) to the task type with the largest
            remaining (backlog x priority), subtracting backlog by the node's capacity, until nodes run out;
            picks the bandwidth option for the largest immediate service value. Myopic: ignores switching cost,
            round deadline, pipeline delay.
* LYAPUNOV: (reference) one-step drift-plus-penalty over the discrete action set: max V*u_hat(a) + sum_k Q_k*mu_k(a)
            - eta*sw(a), with virtual queue for m_min shortfall.
All policies go through the same safety layer ``Simulator.project_action`` and the same utility function.
"""
from __future__ import annotations

from typing import Dict, Type

import numpy as np

from ..rl.actions import bw_options, bw_valid, decode, discrete_table
from ..sim.allocation import SlotAction
from ..fl.rounds import TRAIN
from ..tasks import Role


class Policy:
    name = "base"

    def reset(self, sim, seed: int = 0) -> None:  # pragma: no cover - default no-op
        pass

    def act(self, sim) -> SlotAction:  # pragma: no cover
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "RANDOM"

    def reset(self, sim, seed: int = 0) -> None:
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 303]))

    def act(self, sim) -> SlotAction:
        cfg = sim.cfg
        valid = np.nonzero(bw_valid(cfg, sim.bw_floor()))[0]
        b = bw_options(cfg)[int(self.rng.choice(valid))]
        return SlotAction(cpu=tuple(self.rng.dirichlet(np.ones(3))), shard_mode=int(self.rng.integers(3)), bw=b)


def nominal_split(sim, headroom: float = 1.2):
    """Nominal allocation (computed once from config): CPU ratios (V, L, I) and bandwidth (omega^U, omega^I, omega^C).
    VERIFY is assigned by NODE COUNT with ``headroom`` margin (the coordinator assigns VERIFY to the weakest node),
    with the remainder split between TRAIN/INFER according to nominal demand F."""
    n = sim.nom
    nw = max(n.workers - 1, 1)                       # subtract 1 node reserved for periodic AGG
    Fmin = float(min(sim.cfg.nodes.F_levels))
    nV = min(max(1, int(np.ceil(headroom * n.F_V / Fmin))), nw - 2)
    rest = nw - nV
    nL = rest * n.F_L / max(n.F_L + n.F_I, 1e-9)
    cpu = (nV / nw, nL / nw, (rest - nL) / nw)
    wI = min(0.5, 1.5 * n.omega_I)
    return cpu, (0.05, wI, 1.0 - 0.05 - wI)


class FixedPolicy(Policy):
    """Fixed allocation based on nominal load (computed once, including expected hot-shard factor); see ``nominal_split``."""
    name = "FIXED"

    def reset(self, sim, seed: int = 0) -> None:
        self.cpu, self.bw = nominal_split(sim)

    def act(self, sim) -> SlotAction:
        return SlotAction(cpu=self.cpu, shard_mode=0, bw=self.bw)


def _free_worker_F(sim) -> np.ndarray:
    """F of worker nodes available for allocation this slot (not locked, not in committee), strongest first."""
    pool = sim.pool
    free = (pool.committee < 0) & (sim.lock <= sim.t)
    F = np.sort(pool.F[free])[::-1]
    need = sim.agg_F_needed(sim.t)          # the strongest node will be taken for AGG
    while need > 0 and len(F):
        need -= F[0]
        F = F[1:]
    return F


class GreedyPolicy(Policy):
    name = "GREEDY"

    def act(self, sim) -> SlotAction:
        cfg, c, rw = sim.cfg, sim.costs, sim.cfg.reward
        kappa, delta = cfg.workload.kappa, cfg.time.delta
        # backlog (in work units) and value per unit
        backlog = {Role.VERIFY: float(sim.Q.total()),
                   Role.TRAIN: float(sim.gate.available().sum()) if sim.phase() == TRAIN else 0.0,
                   Role.INFER: None}
        iq = [float(sim.IQ[0].total()), float(sim.IQ[1].total())]
        unit = {Role.VERIFY: delta / c.c_V, Role.TRAIN: delta / c.c_L, Role.INFER: delta / c.c_I}
        value = {Role.VERIFY: kappa * rw.w_V, Role.TRAIN: rw.w_L}
        counts = {Role.VERIFY: 0, Role.TRAIN: 0, Role.INFER: 0}

        def score(r):
            if r == Role.INFER:
                return iq[0] * rw.w_I_high + iq[1] * rw.w_I_low
            return backlog[r] * value[r]

        for F in _free_worker_F(sim):
            r = max(counts, key=lambda k: (score(k), -int(k)))
            if score(r) <= 0:
                r = Role.INFER                      # no backlog left: let the node serve inference
            counts[r] += 1
            cap = F * unit[r]
            if r == Role.INFER:
                take = min(iq[0], cap)
                iq[0] -= take
                iq[1] = max(0.0, iq[1] - (cap - take))
            else:
                backlog[r] = max(0.0, backlog[r] - cap)
        cpu = np.array([counts[Role.VERIFY], counts[Role.TRAIN], counts[Role.INFER]], dtype=float)
        if cpu.sum() == 0:
            cpu = np.ones(3)
        # bandwidth: valid option with the largest immediate service value
        opts = bw_options(cfg)
        valid = bw_valid(cfg, sim.bw_floor())
        nI = sim.IQ[0].total(), sim.IQ[1].total()
        cpu_I = sum(_free_worker_F(sim)[:counts[Role.INFER]]) * unit[Role.INFER] if counts[Role.INFER] else 0.0
        best, best_v = None, -np.inf
        for k, (u, i, cc) in enumerate(opts):
            if not valid[k]:
                continue
            fin = sim.finalize_capacity(cc)
            n_inf = min(cpu_I, i * sim.W * delta / c.b_I)
            sh = min(nI[0], n_inf)
            sl = min(nI[1], n_inf - sh)
            v = fin * kappa * rw.w_V + sh * rw.w_I_high + sl * rw.w_I_low
            if v > best_v + 1e-9 or (abs(v - best_v) <= 1e-9 and best is not None and cc > opts[best][2]):
                best, best_v = k, v
        return SlotAction(cpu=tuple(cpu), shard_mode=0, bw=opts[best])


class LyapunovPolicy(Policy):
    """One-step drift-plus-penalty (reference "solver"). Queues: Q (tx), P (tx), D (samples), inference
    (requests), virtual queue H_i = m_min shortfall * (position in round)/T_train. Score of candidate action a:
        V*[w_V * kappa*fin(a) + w_L*train(a) + sum_p w_I^p*serve_p(a)] + sum_k Q_k*mu_k(a) - eta*sw(a)
    where mu_k(a) is the estimated service capacity (no lookahead simulation)."""
    name = "LYAPUNOV"

    def __init__(self, V: float = 1.0):
        self.V = V

    def reset(self, sim, seed: int = 0) -> None:
        self.table = [decode(sim.cfg, a[:5]) for a in discrete_table(sim.cfg) if len(a) < 6 or a[5] == 0]

    def act(self, sim) -> SlotAction:
        cfg, c, rw = sim.cfg, sim.costs, sim.cfg.reward
        kappa, delta = cfg.workload.kappa, cfg.time.delta
        Fs = _free_worker_F(sim)
        Ftot = float(Fs.sum())
        Qn, Pn = float(sim.Q.total()), float(sim.P.total())
        D = float(sim.gate.available().sum())
        iq = [float(sim.IQ[0].total()), float(sim.IQ[1].total())]
        tau = sim.rounds.tau(sim.t)
        H = float(sim.deficit().sum()) * (tau + 1) / max(sim.rounds.T_train, 1)
        training = sim.phase() == TRAIN
        prev = np.asarray(sim.last_cpu, dtype=float)
        floor = sim.bw_floor()
        fin_cache: Dict[float, float] = {}
        best, best_s = None, -np.inf
        for a in self.table:
            f = a.cpu_fractions()
            bw = np.maximum(np.asarray(a.bw), floor)
            if bw.sum() > 1 + 1e-9:
                continue
            capV = f[0] * Ftot * delta / c.c_V
            capL = f[1] * Ftot * delta / c.c_L if training else 0.0
            capI = min(f[2] * Ftot * delta / c.c_I, bw[1] * sim.W * delta / c.b_I)
            if bw[2] not in fin_cache:
                fin_cache[bw[2]] = sim.finalize_capacity(bw[2])
            fin = fin_cache[bw[2]]
            v_ = min(Qn, capV)
            l_ = min(D, capL)
            sh = min(iq[0], capI)
            sl = min(iq[1], capI - sh)
            util = rw.w_V * kappa * fin + rw.w_L * l_ + rw.w_I_high * sh + rw.w_I_low * sl
            drift = (Qn * v_ + Pn * fin + D * l_ + H * l_ / max(cfg.fl.m_min, 1)
                     + iq[0] * sh * rw.w_I_high / max(rw.w_V * kappa, 1) + iq[1] * sl * rw.w_I_low / max(rw.w_V * kappa, 1))
            sw = 0.5 * np.abs(f - prev).sum() * len(Fs)
            s = self.V * util + drift / max(sim.nom.theta * delta, 1) - rw.eta * sw
            if s > best_s:
                best, best_s = a, s
        return best


POLICIES: Dict[str, Type[Policy]] = {"RANDOM": RandomPolicy, "FIXED": FixedPolicy, "GREEDY": GreedyPolicy,
                                     "LYAPUNOV": LyapunovPolicy}


def make_policy(name: str) -> Policy:
    key = name.upper()
    if key not in POLICIES:
        raise KeyError(f"no such baseline {name}; available: {sorted(POLICIES)}")
    return POLICIES[key]()
