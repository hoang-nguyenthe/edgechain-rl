"""EXPLORATORY (post-hoc), Appendix E protocol.
E1: FIXED-mis - nominal_split on a misspecified cost model, applied in the real environment (S1-S4, seed 1000-1009).
E2: S6 - S1 + node failures + backhaul degradation (seed 1000-1019).
Usage: python run_exploratory.py E1|E2|check [--workers N]"""
import argparse, dataclasses, sys, time
from pathlib import Path
EV = Path(__file__).resolve().parents[1]
REPO = EV / "edgechain_rl_repo"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(EV / "scripts"))
import numpy as np
import pandas as pd

PARAMS = ["c_V", "c_L", "c_I", "W", "tx_size"]
_cache = {}


# ------------------------------------------------------------------ E1
class FixedMis:
    """FIXED (algorithm unchanged) with nominal input from a misspecified cost model: f = {param: factor}."""
    def __init__(self, f, name):
        self.f, self.name = f, name

    def reset(self, sim, seed=0):
        from types import SimpleNamespace
        from edgechain_rl.baselines import nominal_split
        n, f = sim.nom, self.f
        mis = dataclasses.replace(
            n, F_V=n.F_V * f.get("c_V", 1.0), F_L=n.F_L * f.get("c_L", 1.0), F_I=n.F_I * f.get("c_I", 1.0),
            # omega^I = rho_I * b^I / W, capped at 0.5 like capacity.nominal; effective W error divides omega^I
            omega_I=min(0.5, sim.cfg.inference.rate * sim.costs.b_I / (sim.W * f.get("W", 1.0))),
            # tx size only feeds into theta_cons (unused by FIXED); keep the real lambda
            theta_cons=n.theta_cons / f.get("tx_size", 1.0))
        self.cpu, self.bw = nominal_split(SimpleNamespace(nom=mis, cfg=sim.cfg))

    def act(self, sim):
        from edgechain_rl.sim.allocation import SlotAction
        return SlotAction(cpu=self.cpu, shard_mode=0, bw=self.bw)


def e1_configs():
    C = [("exact", 0.0, {})]
    for p in PARAMS:
        for k in (0.6, 0.8, 1.2, 1.4):
            C.append((f"{p}x{k}", abs(k - 1), {p: k}))
    rng = np.random.default_rng(2027)
    for e in (0.2, 0.4):
        for d in range(20):
            C.append((f"joint{e}_d{d:02d}", e, {p: float(rng.uniform(1 - e, 1 + e)) for p in PARAMS}))
    return C


# ------------------------------------------------------------------ E2
def s6_schedule(cfg, seed, horizon):
    N = cfg.nodes.N
    rng = np.random.default_rng(np.random.SeedSequence([seed, 606]))
    fail = rng.random((horizon, N)) < 0.002
    rep = rng.integers(40, 61, size=(horizon, N))
    rng2 = np.random.default_rng(np.random.SeedSequence([seed, 707]))
    w0 = int(rng2.integers(100, 401))
    return fail, rep, (w0, w0 + 100)


def run_s6(cfg, policy, seed, pname):
    """Episode loop like runner.run_episode, plus S6 dynamics applied at the start of each slot (before the policy observes)."""
    from edgechain_rl.sim.simulator import Simulator
    sim = Simulator(cfg, seed=seed, record=False, ledger=False)
    H = sim.horizon
    fail, rep, (wa, wb) = s6_schedule(cfg, seed, H)
    DEAD = cfg.chain.K + 1
    W0 = sim.W
    down_until = np.zeros(cfg.nodes.N, dtype=np.int64)
    events = {"fail": 0, "dead_slots": 0}

    def apply(t):
        com = sim.pool.committee
        com[com == DEAD] = -1                                   # restore first (committee rotation may have overwritten)
        if t < H:
            new = fail[t] & (down_until <= t) & (com < 0)
            down_until[new] = t + rep[t][new]
            events["fail"] += int(new.sum())
        dead = (down_until > t) & (com < 0)
        com[dead] = DEAD
        events["dead_slots"] += int(dead.sum())
        sim.W = W0 * (0.6 if wa <= t < wb else 1.0)

    apply(0)
    policy.reset(sim, seed)
    while not sim.done:
        sim.step(policy.act(sim))
        apply(sim.t)
    s = sim.summary()
    s.update({"s6_failures": events["fail"], "s6_dead_node_slots": events["dead_slots"], "s6_w_start": wa})
    return s


# ------------------------------------------------------------------ worker
def job(j):
    import torch
    torch.set_num_threads(1)
    from edgechain_rl.config import load_config
    from edgechain_rl.runner import run_episode
    from run_eval import get_policy
    cfg = load_config(j["base"])
    if j["kind"] == "E1":
        pol = FixedMis(j["f"], j["cfgname"])
        res = run_episode(cfg, pol, j["seed"], record=False, ledger=False, policy_name="FIXED-mis").summary
        row = {"group": "E1", "scenario": j["base"], "policy": "FIXED-mis", "mis_config": j["cfgname"],
               "err_size": j["err"], **{f"f_{p}": j["f"].get(p, 1.0) for p in PARAMS}}
    else:
        pol = _cache.get(j["policy"]) or _cache.setdefault(j["policy"], get_policy(j["policy"]))
        res = run_s6(cfg, pol, j["seed"], j["policy"])
        row = {"group": "E2", "scenario": "S6", "policy": j["policy"]}
    row["seed"] = j["seed"]; row.update(res)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    import multiprocessing as mp
    if a.what == "check":                                    # quick S6 sanity check with strict=True
        from edgechain_rl.config import load_config, with_overrides
        from edgechain_rl.sim import simulator as S
        orig = S.Simulator.__init__
        def init(self, *x, **k):
            k["strict"] = True; orig(self, *x, **k)
        S.Simulator.__init__ = init
        from run_eval import get_policy
        for p in ["FIXED", "GREEDY", "RANDOM", "PPO-s1", "LYAPUNOV"]:
            s = run_s6(load_config("S1"), get_policy(p), 1000, p)
            print(p, round(s["total_reward"], 1), s["s6_failures"], s["s6_dead_node_slots"], s["switches"])
        sys.exit()
    J = []
    if a.what == "E1":
        for name, err, f in e1_configs():
            for sc in ["S1", "S2", "S3", "S4"]:
                for sd in range(1000, 1010):
                    J.append({"kind": "E1", "base": sc, "cfgname": name, "err": err, "f": f, "seed": sd})
    else:
        for p in ["PPO-s1", "PPO-s2", "PPO-s3", "FIXED", "GREEDY", "LYAPUNOV", "RANDOM"]:
            for sd in range(1000, 1020):
                J.append({"kind": "E2", "base": "S1", "policy": p, "seed": sd})
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(job, J, chunksize=4)
    pd.DataFrame(rows).to_csv(EV / "results" / f"{a.what}.csv", index=False)
    print(a.what, len(rows), f"{time.time()-t0:.0f}s")
