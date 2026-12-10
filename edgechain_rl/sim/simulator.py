"""Discrete-time simulator (R1-R10, R13, C1-C16).

Order within a slot t (shared by all policies):
 1. The policy observes the state at the start of the slot (already including tx/requests arrived through the
    end of slot t-1) and chooses a ``SlotAction``.
 2. Safety layer: raise omega^U/omega^C to the minimum needed for the upload deadline (C10) / FL chain commit
    (C11) if necessary; C12 normalizes.
 3. The dispatcher assigns node roles (C1-C3); locks role-type changes for h slots.
 4. FINALIZE: each shard finalizes G_s <= min(P_s, mu_s) tx (C5) -- a chained hash block is written to the ledger.
 5. VERIFY: V_s = min(Q_s, Sum x_{n,s}F_nDelta/c^V) tx move from Q to P (C4, C6). (P(t+1)=P-G+V: tx just
    verified but not finalized in the same slot.)
 6. TRAIN (only during the round's train phase): U_i <= min(D_i, Sum y_{n,i}F_nDelta/(E c^L)) (C7, C8).
 7. INFER: serve the high-priority class first, bounded by CPU and bandwidth omega^I W (C13).
 8. Admission gate: kappa samples per just-finalized tx into D_i (C7).
 9. FL round events: upload (C10), AGG (C11), write FL chain block, compute zeta at round end (C9-C11).
10. TTL expiry (C14); expired inference requests; new tx/request arrivals (C6, C16).
11. Compute u(t) (Sec. 2.3) and record the timeseries.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..chain.consensus import block_time, bw_needed_for, shard_capacity, waterfill
from ..chain.crypto_cost import get_scheme
from ..chain.ledger import ChainSet
from ..fl.accuracy import AccuracyModel
from ..fl.rounds import AGG, COMMIT, TRAIN, UPLOAD, RoundManager
from ..metrics.reward import SlotOutcome, default_u_scale, utility
from ..tasks import Role, TaskCosts
from ..workload.arrivals import Workload, client_of_source, shard_of_source
from .allocation import DispatchContext, SlotAction, check_assignment, dispatch
from .capacity import nominal
from .gate import AdmissionGate
from .nodes import NodePool
from .queues import AgeQueue


class Simulator:
    """Simulates one scenario. ``record=True`` stores the timeseries; ``strict=True`` checks constraints each slot."""

    def __init__(self, cfg, seed: int = 0, record: bool = True, ledger: bool = True, strict: bool = True,
                 horizon: Optional[int] = None):
        self.cfg = cfg
        self.costs = TaskCosts.from_config(cfg)
        self.scheme = get_scheme(cfg.chain.scheme)
        self.nom = nominal(cfg)
        self.u_scale = default_u_scale(cfg, self.nom.theta)
        self.record = record
        self.use_ledger = ledger
        self.strict = strict
        self.horizon = int(horizon or cfg.time.horizon)
        self.pool = NodePool(cfg)
        w = cfg.workload
        self.Z, self.K, self.I = w.Z, cfg.chain.K, w.I
        self.shard_of = shard_of_source(self.Z, self.K)
        self.client_of = client_of_source(self.Z, self.I)
        self.sources_of_shard = [np.nonzero(self.shard_of == s)[0] for s in range(self.K)]
        self.W = cfg.bandwidth.W_mbps * 1e6
        self.R_node = cfg.nodes.R_node_mbps * 1e6
        self.train_cap_per_F = cfg.time.delta / self.costs.c_L   # samples/slot for F = 1
        self.reset(seed)

    # ================================================================== initialization
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        cfg = self.cfg
        T = self.horizon
        self.wl = Workload(cfg, self.nom.lam_tx, T + 1, self.seed)
        self.Q = AgeQueue(self.Z, cfg.chain.L_max)
        self.P = AgeQueue(self.Z, cfg.chain.L_max)
        self.gate = AdmissionGate(self.I, cfg.fl.L_D, self.client_of, cfg.workload.kappa)
        self.IQ = [AgeQueue(1, cfg.inference.deadline_high), AgeQueue(1, cfg.inference.deadline_low)]
        self.rounds = RoundManager(cfg, self.costs.L_M, self.costs.c_agg)
        scale = cfg.fl.acc_ref_samples / max(self.nom.lam_tx * cfg.workload.kappa * cfg.time.T_R * cfg.time.delta, 1)
        self.acc = AccuracyModel(cfg.fl.drift_every, scale)
        self.chains = ChainSet(self.K, merkle=cfg.chain.merkle) if self.use_ledger else None
        N = self.pool.N
        self.role = np.full(N, int(Role.IDLE), dtype=np.int64)
        self.target = np.full(N, -1, dtype=np.int64)
        self.lock = np.zeros(N, dtype=np.int64)
        self.serving = np.zeros(N, dtype=bool)
        self.pool.select_committees(0, self.seed)
        self.t = 0
        self.arr_ema = np.zeros(self.K)
        self.inf_ema = np.zeros(2)
        self.arr_ema_slow = np.zeros(self.K)
        self.inf_ema_slow = np.zeros(2)
        self.fin_ema = 0.0
        self.last_bw = np.array([0.0, 0.0, 0.0])
        self.last_cpu = np.full(3, 1 / 3)
        self.fresh_round = np.zeros(self.I)
        self.rows: List[Dict] = []
        self.totals: Dict[str, float] = {}
        self.acc_hist: List[float] = []
        self._arrive(0)                                   # tx/requests "arriving before slot 0"
        self._begin_slot()

    @property
    def done(self) -> bool:
        return self.t >= self.horizon

    # ================================================================== state utilities
    def Q_shard(self) -> np.ndarray:
        return np.bincount(self.shard_of, weights=self.Q.totals(), minlength=self.K)

    def P_shard(self) -> np.ndarray:
        return np.bincount(self.shard_of, weights=self.P.totals(), minlength=self.K)

    def oldest_shard(self, which: str = "Q") -> np.ndarray:
        q = self.Q if which == "Q" else self.P
        return np.array([q.oldest_age(self.sources_of_shard[s]) for s in range(self.K)], dtype=float)

    def phase(self) -> str:
        return self.rounds.phase(self.t)

    def deficit(self) -> np.ndarray:
        return np.maximum(self.cfg.fl.m_min - self.rounds.trained, 0).astype(float)

    def agg_F_needed(self, t: int) -> float:
        """Capacity F needed for AGG: reserved h slots before the AGG window (to allow role switching in time)."""
        r = self.rounds
        tau = r.tau(t)
        h = self.cfg.nodes.switch_lock
        if r.t_dl - h <= tau < r.t_commit and r.ready.any():
            return r.agg_needed() / (self.cfg.time.T_agg * self.cfg.time.delta)
        return 0.0

    # ------------------------------------------------------------------ minimum bandwidth (C10, C11)
    def bw_floor(self) -> np.ndarray:
        """Minimum omega^U, omega^C ratios in the current slot so as not to violate C10/C11 (if feasible)."""
        cfg = self.cfg
        fU = self.rounds.upload_floor_bits(self.t) / (self.W * cfg.time.delta)
        fC = 0.0
        if self.phase() == COMMIT and self.rounds.wants_commit():
            n = int(self.rounds.J.sum()) + 1
            left = self.rounds.t_commit + cfg.time.T_c - self.rounds.tau(self.t)
            need = 1.0 - self.rounds.commit_progress
            Fc = self.pool.committee_Fc(self.K) * self.costs.sigma
            bps = bw_needed_for(self.scheme, cfg.chain.m_fl, n, max(n, 1), Fc, cfg.chain.tau_lat,
                                cfg.chain.vote_header_bytes, cfg.time.delta * left / max(need, 1e-9))
            fC = min(bps, self.R_node) / self.W
        return np.array([min(fU, 1.0), 0.0, min(fC, 1.0)])

    def project_action(self, a: SlotAction) -> SlotAction:
        """Common safety layer for every policy: ensures omega >= C10/C11 floor and Sum omega <= 1 (C12)."""
        bw = a.bw_shares().copy()
        fl = self.bw_floor()
        bw = np.maximum(bw, fl)
        excess = bw.sum() - 1.0
        if excess > 1e-12:
            for k in (1, 2, 0):                       # reduce omega^I first, then omega^C, then omega^U (not below floor)
                room = bw[k] - fl[k]
                d = min(room, excess)
                bw[k] -= d
                excess -= d
                if excess <= 1e-12:
                    break
        return SlotAction(cpu=tuple(a.cpu_fractions()), shard_mode=int(a.shard_mode), bw=tuple(bw))

    def finalize_capacity(self, omega_C: float) -> float:
        """Number of tx that can be finalized in the current slot if consensus gets ratio ``omega_C`` (preview,
        does not change state) -- used by the GREEDY/LYAPUNOV baselines."""
        cfg, pool = self.cfg, self.pool
        Pk = self.P_shard()
        Fc = [pool.committee_Fc(s) * self.costs.sigma for s in range(self.K)]
        dem = np.array([bw_needed_for(self.scheme, cfg.chain.m, Pk[s], cfg.chain.block_size, Fc[s],
                                      cfg.chain.tau_lat, cfg.chain.vote_header_bytes, cfg.time.delta)
                        for s in range(self.K)])
        dem = np.where(np.isfinite(dem), dem, self.R_node)
        bws = waterfill(omega_C * self.W, dem, self.R_node)
        tot = 0.0
        for s in range(self.K):
            mu = shard_capacity(self.scheme, cfg.chain.m, cfg.chain.block_size, bws[s], Fc[s], cfg.chain.tau_lat,
                                cfg.chain.vote_header_bytes, cfg.time.delta)
            tot += min(Pk[s], math.floor(mu + 1e-9))
        return float(tot)

    def context(self) -> DispatchContext:
        return DispatchContext(t=self.t, Q_shard=self.Q_shard(), oldest_shard=self.oldest_shard("Q"),
                               arr_ema_shard=self.arr_ema.copy(), D_client=self.gate.available().astype(float),
                               deficit=self.deficit(), m_min=self.cfg.fl.m_min, train_cap_per_F=self.train_cap_per_F,
                               training_phase=self.phase() == TRAIN, agg_F_needed=self.agg_F_needed(self.t),
                               initial=(self.t == 0))

    # ================================================================== main loop
    def _begin_slot(self) -> None:
        """Phase transition at the start of a slot (before the policy observes it): rotate committees, start
        round/upload."""
        t = self.t
        if t >= self.horizon:
            return
        cfg = self.cfg
        if t > 0 and cfg.time.T_E > 0 and t % cfg.time.T_E == 0:
            self.pool.select_committees(t // cfg.time.T_E, self.seed)
        tau = self.rounds.tau(t)
        if tau == 0 and t > 0:
            self.rounds.reset_round(t // cfg.time.T_R)
            self.fresh_round[:] = 0
        if tau == self.rounds.T_train:
            self.rounds.start_upload()

    def _arrive(self, t: int) -> np.ndarray:
        A = self.wl.tx[t]
        self.Q.add(A)
        self.IQ[0].add(np.array([self.wl.inf[t, 0]]))
        self.IQ[1].add(np.array([self.wl.inf[t, 1]]))
        a_sh = np.bincount(self.shard_of, weights=A, minlength=self.K)
        self.arr_ema = 0.8 * self.arr_ema + 0.2 * a_sh
        self.inf_ema = 0.8 * self.inf_ema + 0.2 * self.wl.inf[t]
        self.arr_ema_slow = 0.95 * self.arr_ema_slow + 0.05 * a_sh          # slow EMA (~20 slots)
        self.inf_ema_slow = 0.95 * self.inf_ema_slow + 0.05 * self.wl.inf[t]
        return A

    def step(self, action: SlotAction) -> Dict[str, float]:
        """Simulates one slot with ``action``. Returns an info dict (including u and r)."""
        if self.done:
            raise RuntimeError("simulation horizon already reached")
        cfg, t, pool, costs = self.cfg, self.t, self.pool, self.costs
        delta, kappa = cfg.time.delta, cfg.workload.kappa
        phase = self.phase()

        # ---- 2. bandwidth safety layer + 3. role dispatch
        a = self.project_action(action)
        bw = np.asarray(a.bw)
        asg = dispatch(pool, self.role, self.target, self.lock, a, self.context(), cfg.nodes.switch_lock)
        if self.strict:
            check_assignment(pool, asg, t)
            assert bw.sum() <= 1 + 1e-9 and np.all(bw >= 0), "C12"
        self.role, self.target, self.lock, self.serving = asg.role, asg.target, asg.lock_until, asg.serving
        F = pool.F
        srv = self.serving

        # ---- 4. FINALIZE per shard (C5) -- consensus bandwidth split by demand, capped at R_node
        BC = bw[2] * self.W
        B0 = 0.0
        if phase == COMMIT and self.rounds.wants_commit():
            B0 = min(self.R_node, BC)
        Pk = self.P_shard()
        demand = np.array([bw_needed_for(self.scheme, cfg.chain.m, Pk[s], cfg.chain.block_size,
                                         pool.committee_Fc(s) * costs.sigma, cfg.chain.tau_lat,
                                         cfg.chain.vote_header_bytes, delta) for s in range(self.K)])
        demand = np.where(np.isfinite(demand), demand, self.R_node)
        bw_shard = waterfill(BC - B0, demand, self.R_node)
        G = np.zeros(self.K, dtype=np.int64)
        fin_src = np.zeros(self.Z, dtype=np.int64)
        lat_fin = 0.0
        bw_used_C = 0.0
        for s in range(self.K):
            mu = shard_capacity(self.scheme, cfg.chain.m, cfg.chain.block_size, bw_shard[s],
                                pool.committee_Fc(s) * costs.sigma, cfg.chain.tau_lat, cfg.chain.vote_header_bytes,
                                delta)
            cap = int(math.floor(mu + 1e-9))
            if cap <= 0 or Pk[s] <= 0:
                continue
            src = self.sources_of_shard[s]
            heads = self.P.head[src].copy()
            taken = self.P.take_oldest(src, cap)
            per_src = taken.sum(axis=1)
            G[s] = int(per_src.sum())
            fin_src[src] += per_src
            lat_fin += float((taken * (np.arange(self.P.L) + 1)).sum())
            bw_used_C += min(bw_shard[s], demand[s])
            if self.chains is not None and G[s] > 0:
                self._write_shard_blocks(s, src, heads, per_src)

        # ---- 5. VERIFY (C4): Q -> P, preserving age from time of creation
        cap_V = np.zeros(self.K)
        vmask = (self.role == Role.VERIFY) & srv
        np.add.at(cap_V, self.target[vmask], F[vmask] * delta / costs.c_V)
        V = np.zeros(self.K, dtype=np.int64)
        for s in range(self.K):
            n = int(math.floor(cap_V[s] + 1e-9))
            if n <= 0:
                continue
            src = self.sources_of_shard[s]
            taken = self.Q.take_oldest(src, n)
            if taken.any():
                moved = np.zeros_like(self.P.q)
                moved[src] = taken
                self.P.add(None, ages=moved)
                V[s] = int(taken.sum())

        # ---- 6. TRAIN (C7, C8) only during the train phase
        U = np.zeros(self.I, dtype=np.int64)
        lat_adm = 0.0
        lmask = (self.role == Role.TRAIN) & srv
        cap_L = np.zeros(self.I)
        np.add.at(cap_L, self.target[lmask], F[lmask] * delta / costs.c_L)
        if phase == TRAIN:
            U, lat_adm = self.gate.train(cap_L)
            self.rounds.trained += U
            self.fresh_round += U

        # ---- 7. INFER (C13)
        imask = (self.role == Role.INFER) & srv
        cpu_I = float(F[imask].sum() * delta / costs.c_I)
        bw_I = bw[1] * self.W * delta / costs.b_I
        n_inf = int(math.floor(min(cpu_I, bw_I) + 1e-9))
        served = np.zeros(2, dtype=np.int64)
        lat_inf = np.zeros(2)
        for p in (0, 1):
            if n_inf <= 0:
                break
            tk = self.IQ[p].take_oldest([0], n_inf)
            served[p] = int(tk.sum())
            lat_inf[p] = float((tk * (np.arange(self.IQ[p].L) + 1)).sum())
            n_inf -= served[p]

        # ---- 8. admission gate (after train: data finalized at t becomes usable from t+1)
        self.gate.admit(fin_src)
        self.fin_ema = 0.8 * self.fin_ema + 0.2 * float(G.sum())

        # ---- 9. FL round events
        bw_used_U = 0.0
        if phase == UPLOAD:
            bw_used_U = self.rounds.upload(bw[0] * self.W * delta)
            if self.rounds.tau(t) == self.rounds.t_dl - 1:
                self.rounds.close_upload()
        amask = (self.role == Role.AGG) & srv
        if phase == AGG:
            self.rounds.aggregate(float(F[amask].sum() * delta))
        committed_now = False
        if phase == COMMIT and self.rounds.wants_commit():
            n_rec = int(self.rounds.J.sum()) + 1
            tau0 = block_time(self.scheme, cfg.chain.m_fl, n_rec, B0, pool.committee_Fc(self.K) * costs.sigma,
                              cfg.chain.tau_lat, cfg.chain.vote_header_bytes,
                              tx_bytes=cfg.chain.record_bytes + self.scheme.sig_bytes)
            committed_now = self.rounds.commit_step(tau0)
            bw_used_C += B0
            if committed_now and self.chains is not None:
                self._write_fl_block()
        round_end = self.rounds.is_round_end(t)
        zeta = np.zeros(self.I, dtype=bool)
        acc_now = self.acc.acc
        if round_end:
            zeta = self.rounds.finish_round()
            fresh = float(self.fresh_round[zeta].sum())
            acc_now = self.acc.on_round(self.rounds.r, fresh)
            self.acc_hist.append(acc_now)

        # ---- 10. TTL expiry (C14), inference timeouts, new arrivals
        XQ_src = self.Q.age_step() + self.P.age_step()
        XD = self.gate.expire()
        missed = np.array([int(self.IQ[0].age_step().sum()), int(self.IQ[1].age_step().sum())])
        A = self._arrive(t + 1)

        # ---- 11. utility u(t)
        out = SlotOutcome(G=G, U=U, served=served, missed=missed, XQ=int(XQ_src.sum()), XD=int(XD.sum()),
                          sw=asg.switches, round_end=round_end, zeta=zeta, z=self.rounds.z.copy())
        comp = utility(out, cfg.reward, kappa)
        comp["r"] = comp["u"] / self.u_scale
        self.last_bw = bw
        self.last_cpu = np.asarray(a.cpu)

        info = self._slot_row(t, phase, comp, G, V, U, served, missed, out, A, fin_src, lat_fin, lat_adm,
                              lat_inf, bw, bw_used_U, bw_used_C, cap_V, cap_L, cpu_I, zeta, round_end, acc_now)
        self._accumulate(info)
        if self.record:
            self.rows.append(info)
        self.t += 1
        self._begin_slot()
        return info

    # ================================================================== ledger
    def _write_shard_blocks(self, s: int, src: np.ndarray, heads: np.ndarray, per_src: np.ndarray) -> None:
        """Splits the just-finalized tx of shard s into blocks of <= b tx, written to the shard ledger."""
        b = self.cfg.chain.block_size
        ranges = [[int(z), int(h), int(c)] for z, h, c in zip(src, heads, per_src) if c > 0]
        lg = self.chains.shards[s]
        members = self.pool.committee_members(s)
        body: List[List[int]] = []
        room = b
        for z, h, c in ranges:
            while c > 0:
                k = min(c, room)
                body.append([z, h, k])
                h += k
                c -= k
                room -= k
                if room == 0:
                    lg.new_block(self.t, body, int(members[lg.height % len(members)]))
                    body, room = [], b
        if body:
            lg.new_block(self.t, body, int(members[lg.height % len(members)]))

    def _write_fl_block(self) -> None:
        r = self.rounds
        recs = []
        for i in np.nonzero(r.J)[0]:
            mh = hashlib_hex(f"model|{self.seed}|{r.r}|{i}|{int(r.trained[i])}")
            recs.append({"type": "update", "round": int(r.r), "client": int(i), "n_samples": int(r.trained[i]),
                         "model_hash": mh})
        agg = hashlib_hex("agg|" + "|".join(x["model_hash"] for x in recs))
        recs.append({"type": "aggregate", "round": int(r.r), "n_updates": len(recs), "model_hash": agg})
        members = self.pool.committee_members(self.K)
        self.chains.fl.new_block(self.t, recs, int(members[self.chains.fl.height % len(members)]))

    # ================================================================== metrics recording
    def _slot_row(self, t, phase, comp, G, V, U, served, missed, out, A, fin_src, lat_fin, lat_adm, lat_inf, bw,
                  bw_used_U, bw_used_C, cap_V, cap_L, cpu_I, zeta, round_end, acc_now) -> Dict[str, float]:
        role, F, srv = self.role, self.pool.F, self.serving
        wF = float(F[self.pool.committee < 0].sum())
        costs, delta = self.costs, self.cfg.time.delta
        busy_V = float(V.sum() * costs.c_V / delta)
        busy_L = float(U.sum() * costs.c_L / delta)
        busy_I = float(served.sum() * costs.c_I / delta)
        row = {
            "t": t, "phase": phase, "u": comp["u"], "r": comp["r"],
            **{k: v for k, v in comp.items() if k not in ("u", "r")},
            "n_V": int(np.sum(role == Role.VERIFY)), "n_L": int(np.sum(role == Role.TRAIN)),
            "n_I": int(np.sum(role == Role.INFER)), "n_A": int(np.sum(role == Role.AGG)),
            "n_cons": int(np.sum(role == Role.CONSENSUS)), "n_locked": int(np.sum(~srv & (self.pool.committee < 0))),
            "alloc_F_V": float(F[(role == Role.VERIFY)].sum() / wF), "alloc_F_L": float(F[(role == Role.TRAIN)].sum() / wF),
            "alloc_F_I": float(F[(role == Role.INFER)].sum() / wF), "alloc_F_A": float(F[(role == Role.AGG)].sum() / wF),
            "util_cpu_V": busy_V / wF, "util_cpu_L": busy_L / wF, "util_cpu_I": busy_I / wF,
            "util_cpu": (busy_V + busy_L + busy_I) / wF,
            "bw_U": float(bw[0]), "bw_I": float(bw[1]), "bw_C": float(bw[2]),
            "bw_used_U": bw_used_U / (self.W * delta), "bw_used_I": float(served.sum() * costs.b_I / (self.W * delta)),
            "bw_used_C": bw_used_C / self.W,
            "arrivals_tx": int(A.sum()), "verified": int(V.sum()), "finalized": int(G.sum()),
            "trained": int(U.sum()), "admitted": int(fin_src.sum() * self.cfg.workload.kappa),
            "expired_tx": out.XQ, "expired_samples": out.XD,
            "inf_arr_high": int(self.wl.inf[t + 1, 0]), "inf_arr_low": int(self.wl.inf[t + 1, 1]),
            "inf_served_high": int(served[0]), "inf_served_low": int(served[1]),
            "inf_missed_high": int(missed[0]), "inf_missed_low": int(missed[1]),
            "lat_fin_sum": lat_fin, "lat_adm_sum": lat_adm, "lat_inf_high_sum": float(lat_inf[0]),
            "lat_inf_low_sum": float(lat_inf[1]),
            "Q_tot": self.Q.total(), "P_tot": self.P.total(), "D_tot": int(self.gate.D.total()),
            "IQ_high": self.IQ[0].total(), "IQ_low": self.IQ[1].total(),
            "switches": int(out.sw), "round_end": bool(round_end), "round_clients_ok": int(zeta.sum()),
            "round_success": bool(round_end and zeta.any()), "acc": float(acc_now),
            "hot_shard": int(self.wl.hot_shard[t]) if t < len(self.wl.hot_shard) else -1,
        }
        Qs, Ps = self.Q_shard(), self.P_shard()
        for s in range(self.K):
            row[f"fin_s{s}"] = int(G[s])
            row[f"Q_s{s}"] = int(Qs[s])
            row[f"P_s{s}"] = int(Ps[s])
        return row

    _SUM_KEYS = ("u", "r", "u_verify", "u_train", "u_infer", "u_round", "p_expire", "p_miss", "p_round", "p_switch",
                 "arrivals_tx", "verified", "finalized", "trained", "admitted", "expired_tx", "expired_samples",
                 "inf_served_high", "inf_served_low", "inf_missed_high", "inf_missed_low", "switches",
                 "round_clients_ok", "lat_fin_sum", "lat_adm_sum", "lat_inf_high_sum", "lat_inf_low_sum",
                 "util_cpu", "util_cpu_V", "util_cpu_L", "util_cpu_I", "bw_used_U", "bw_used_I", "bw_used_C")

    def _accumulate(self, row: Dict[str, float]) -> None:
        for k in self._SUM_KEYS:
            self.totals[k] = self.totals.get(k, 0.0) + float(row[k])
        self.totals["round_success"] = self.totals.get("round_success", 0) + int(row["round_success"])
        self.totals["rounds"] = self.totals.get("rounds", 0) + int(row["round_end"])

    # ================================================================== results
    def timeseries(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> Dict[str, float]:
        """Aggregate metrics for a single run (R19)."""
        s = self.totals
        T = max(self.t, 1)
        div = lambda a, b: float(a) / float(b) if b else float("nan")
        n_inf_h = s.get("inf_served_high", 0) + s.get("inf_missed_high", 0)
        n_inf_l = s.get("inf_served_low", 0) + s.get("inf_missed_low", 0)
        return {
            "slots": T, "total_reward": s.get("r", 0.0), "total_utility": s.get("u", 0.0),
            "tx_arrived": s.get("arrivals_tx", 0), "tx_finalized": s.get("finalized", 0),
            "tx_expired": s.get("expired_tx", 0), "samples_admitted": s.get("admitted", 0),
            "samples_trained": s.get("trained", 0), "samples_expired": s.get("expired_samples", 0),
            "rounds": s.get("rounds", 0), "rounds_success": s.get("round_success", 0),
            "client_rounds_ok": s.get("round_clients_ok", 0),
            "client_round_rate": div(s.get("round_clients_ok", 0), s.get("rounds", 0) * self.I),
            "aggregations": self.rounds.n_success,
            "inf_on_time_high": s.get("inf_served_high", 0), "inf_on_time_low": s.get("inf_served_low", 0),
            "inf_missed_high": s.get("inf_missed_high", 0), "inf_missed_low": s.get("inf_missed_low", 0),
            "inf_on_time_rate_high": div(s.get("inf_served_high", 0), n_inf_h),
            "inf_on_time_rate_low": div(s.get("inf_served_low", 0), n_inf_l),
            "lat_finalize_slots": div(s.get("lat_fin_sum", 0), s.get("finalized", 0)),
            "lat_admission_slots": div(s.get("lat_adm_sum", 0), s.get("trained", 0)),
            "lat_inf_high_slots": div(s.get("lat_inf_high_sum", 0), s.get("inf_served_high", 0)),
            "lat_inf_low_slots": div(s.get("lat_inf_low_sum", 0), s.get("inf_served_low", 0)),
            "util_cpu_mean": s.get("util_cpu", 0) / T, "util_cpu_V": s.get("util_cpu_V", 0) / T,
            "util_cpu_L": s.get("util_cpu_L", 0) / T, "util_cpu_I": s.get("util_cpu_I", 0) / T,
            "util_bw_U": s.get("bw_used_U", 0) / T, "util_bw_I": s.get("bw_used_I", 0) / T,
            "util_bw_C": s.get("bw_used_C", 0) / T,
            "switches": s.get("switches", 0),
            "acc_final": self.acc_hist[-1] if self.acc_hist else float(self.acc.acc),
            "acc_mean": float(np.mean(self.acc_hist)) if self.acc_hist else float(self.acc.acc),
        }

    def ledger_rows(self) -> List[Dict]:
        return self.chains.blocks_as_rows() if self.chains is not None else []


def hashlib_hex(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()
