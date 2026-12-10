"""Resource regime check: demand / capacity for each resource at nominal load.

Purpose: demonstrate that with default parameters, BOTH compute and communication are tight
constraints (topic: "limited compute and communication resources"). Uses configuration only -
does not use policy comparison results.

Run:  python scripts/regime_check.py [S1] [--load 0.7 1.0] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgechain_rl.chain.consensus import bw_needed_for, shard_capacity  # noqa: E402
from edgechain_rl.chain.crypto_cost import get_scheme  # noqa: E402
from edgechain_rl.config import load_config, with_overrides  # noqa: E402
from edgechain_rl.sim.capacity import nominal  # noqa: E402
from edgechain_rl.tasks import TaskCosts  # noqa: E402


def regime_table(cfg, loads=(0.7, 1.0)) -> pd.DataFrame:
    rows = []
    for rho in loads:
        c = with_overrides(cfg, **{"workload.load": rho, "workload.rate_tx": None})
        n = nominal(c)
        k = TaskCosts.from_config(c)
        sch = get_scheme(c.chain.scheme)
        lam = n.lam_tx
        W = c.bandwidth.W_mbps * 1e6
        meanF = n.workers_F / n.workers
        Fc = meanF * k.sigma
        # consensus bandwidth needed to finalize lambda tx/s (per shard lambda/K, R_node cap per committee)
        per_shard = bw_needed_for(sch, c.chain.m, lam / c.chain.K, c.chain.block_size, Fc, c.chain.tau_lat,
                                  c.chain.vote_header_bytes, c.time.delta)
        cons_need = c.chain.K * per_shard
        cons_cap = min(c.chain.K * c.nodes.R_node_mbps * 1e6, W)
        up_need = c.workload.I * k.L_M / (c.time.n_up * c.time.delta)      # within the upload window
        inf_need = c.inference.rate * k.b_I
        one_verifier = 0.5 * c.time.delta / k.c_V                           # weakest node F=0.5
        mmin_F_slots = c.fl.m_min * k.c_L                                    # node-slot (F=1) for m_min samples
        rows += [
            {"load": rho, "resource": "CPU-verify", "demand": n.F_V, "capacity": n.workers_F, "unit": "edge cores"},
            {"load": rho, "resource": "CPU-train", "demand": n.F_L, "capacity": n.workers_F, "unit": "edge cores"},
            {"load": rho, "resource": "CPU-infer", "demand": n.F_I, "capacity": n.workers_F, "unit": "edge cores"},
            {"load": rho, "resource": "CPU-total (V+L+I)", "demand": n.F_V + n.F_L + n.F_I, "capacity": n.workers_F,
             "unit": "edge cores"},
            {"load": rho, "resource": "BW-consensus", "demand": cons_need / 1e6, "capacity": cons_cap / 1e6,
             "unit": "Mb/s"},
            {"load": rho, "resource": "BW-upload (upload window)", "demand": up_need / 1e6, "capacity": W / 1e6,
             "unit": "Mb/s"},
            {"load": rho, "resource": "BW-inference", "demand": inf_need / 1e6, "capacity": W / 1e6, "unit": "Mb/s"},
            {"load": rho, "resource": "BW-total (C+I+U average)",
             "demand": (cons_need + inf_need + up_need * c.time.n_up / c.time.T_R) / 1e6, "capacity": W / 1e6,
             "unit": "Mb/s"},
        ]
        rows[-8]["note"] = f"1 verifier F=0.5: {one_verifier:.0f} tx/slot; λ/K = {lam / c.chain.K:.0f} tx/slot/shard"
        rows[-7]["note"] = f"m_min = {c.fl.m_min} samples need {mmin_F_slots:.1f} node-slot (F=1)"
        mu = shard_capacity(sch, c.chain.m, c.chain.block_size, c.nodes.R_node_mbps * 1e6, Fc, c.chain.tau_lat,
                            c.chain.vote_header_bytes, c.time.delta)
        rows[-4]["note"] = f"μ_shard max {mu:.0f} tx/slot (R_node); λ = {lam:.0f} tx/s; θ_nom = {n.theta:.0f}"
    df = pd.DataFrame(rows)
    df["demand/capacity"] = df["demand"] / df["capacity"]
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="S1")
    ap.add_argument("--load", nargs="+", type=float, default=[0.7, 1.0])
    ap.add_argument("--csv")
    a = ap.parse_args()
    t = regime_table(load_config(a.config), a.load)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    if a.csv:
        t.to_csv(a.csv, index=False)
