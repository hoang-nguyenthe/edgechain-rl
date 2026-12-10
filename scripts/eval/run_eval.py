"""Final evaluation according to eval_protocol.md. Usage: python run_eval.py <group> [--workers N]
group: main | K | m | pqc | load | all. Result: results/<group>.csv (one row per run)."""
import argparse, os, sys, time
from pathlib import Path
EV = Path(__file__).resolve().parents[1]
REPO = EV / "edgechain_rl_repo"
sys.path.insert(0, str(REPO))
import pandas as pd

TEST_SEEDS = list(range(1000, 1020))
EXT_SEEDS = list(range(1000, 1010))
PPO_AGENTS = ["PPO-s1", "PPO-s2", "PPO-s3"]
RATE07, RATE10 = 807.379, 1153.398
_cache = {}


def get_policy(name):
    from edgechain_rl.experiments import build_policy
    if name.startswith("PPO-s"):
        from edgechain_rl.rl.agents import RLPolicy
        k = name.split("-s")[1]
        return RLPolicy(str(EV / "runs" / f"ppo_s{k}" / "ppo_final.zip"), algo="ppo", name=name)
    if name == "DQN":
        from edgechain_rl.rl.agents import RLPolicy
        return RLPolicy(str(REPO / "models" / "dqn" / "dqn_final.zip"), algo="dqn", name="DQN")
    if name == "FIXED-0.7":
        return Fixed07()
    return build_policy(name)


class Fixed07:
    """FIXED with allocation computed at rho = 0.7 (static deployment), kept unchanged at every load level (only used in the load sweep)."""
    name = "FIXED-0.7"

    def reset(self, sim, seed=0):
        from edgechain_rl.baselines import nominal_split
        from edgechain_rl.config import with_overrides
        from edgechain_rl.sim.simulator import Simulator
        c07 = with_overrides(sim.cfg, **{"workload.load": 0.7, "workload.rate_tx": None})
        self.cpu, self.bw = nominal_split(Simulator(c07, seed=seed, record=False, ledger=False))

    def act(self, sim):
        from edgechain_rl.sim.allocation import SlotAction
        return SlotAction(cpu=self.cpu, shard_mode=0, bw=self.bw)


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from edgechain_rl.config import load_config, with_overrides
    from edgechain_rl.runner import run_episode
    cfg = load_config(job["base"])
    if job.get("ov"):
        cfg = with_overrides(cfg, **job["ov"])
    pol = _cache.get(job["policy"])
    if pol is None:
        pol = _cache[job["policy"]] = get_policy(job["policy"])
    t0 = time.perf_counter()
    res = run_episode(cfg, pol, int(job["seed"]), record=False, ledger=False, policy_name=job["policy"])
    row = {"group": job["group"], "scenario": job["scenario"], "policy": job["policy"], "seed": job["seed"],
           "K": cfg.chain.K, "m": cfg.chain.m, "scheme": cfg.chain.scheme, "committee_policy": cfg.chain.committee_policy,
           "load": cfg.workload.load, "rate_tx": cfg.workload.rate_tx, "wall_s": time.perf_counter() - t0}
    row.update(res.summary)
    return row


def jobs_for(group):
    J = []
    def add(scn, base, pols, seeds, ov=None):
        for p in pols:
            for s in seeds:
                J.append({"group": group, "scenario": scn, "base": base, "policy": p, "seed": s, "ov": ov or {}})
    if group == "main":
        for sc in ["S1", "S2", "S3", "S4", "S5"]:
            add(sc, sc, PPO_AGENTS + ["DQN", "RANDOM", "FIXED", "GREEDY", "LYAPUNOV"], TEST_SEEDS)
    elif group == "K":
        for rate, tag in [(RATE07, "r0.7"), (RATE10, "r1.0")]:
            for K in [1, 2, 3, 4, 6, 8]:
                add(f"K{K}_{tag}", "S1", ["FIXED"] + PPO_AGENTS, EXT_SEEDS,
                    {"chain.K": K, "chain.m": 4, "workload.rate_tx": rate, "name": f"S1_K{K}_{tag}"})
    elif group == "m":
        for K, m in [(1, 7), (2, 7), (3, 7), (4, 7), (1, 10), (2, 10), (3, 10)]:
            add(f"K{K}_m{m}", "S1", ["FIXED"] + PPO_AGENTS, EXT_SEEDS,
                {"chain.K": K, "chain.m": m, "workload.rate_tx": RATE07, "name": f"S1_K{K}_m{m}"})
        for m in [4, 7]:
            add(f"K4_m{m}_lowcpu", "S1", ["FIXED"] + PPO_AGENTS, EXT_SEEDS,
                {"chain.K": 4, "chain.m": m, "chain.committee_policy": "low_cpu", "workload.rate_tx": RATE07,
                 "name": f"S1_K4_m{m}_lowcpu"})
    elif group == "pqc":
        for sch in ["ECDSA-P256", "Falcon-512", "ML-DSA-44", "SLH-DSA-SHA2-128f", "SLH-DSA-SHA2-128s"]:
            add(sch, "S1", ["FIXED"] + PPO_AGENTS, EXT_SEEDS,
                {"chain.scheme": sch, "workload.rate_tx": RATE07, "name": f"S1_{sch}"})
    elif group == "load":
        for rho in [0.5, 0.7, 0.9, 1.1, 1.3]:
            add(f"rho{rho}", "S1", PPO_AGENTS + ["FIXED", "FIXED-0.7", "GREEDY", "RANDOM"], EXT_SEEDS,
                {"workload.load": rho, "name": f"S1_rho{rho}"})
    else:
        raise ValueError(group)
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    groups = ["main", "K", "m", "pqc", "load"] if a.group == "all" else [a.group]
    out = EV / "results"
    out.mkdir(exist_ok=True)
    import multiprocessing as mp
    for g in groups:
        J = jobs_for(g)
        J.sort(key=lambda j: j["policy"])          # same policy adjacent -> takes advantage of cache
        if a.limit:
            J = J[: a.limit]
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.workers) as pool:
            rows = pool.map(run_job, J, chunksize=5)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{g}.csv", index=False)
        print(f"{g}: {len(df)} runs in {time.time()-t0:.0f}s", flush=True)
