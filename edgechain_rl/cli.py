"""Command-line interface (R15-R17): ``python -m edgechain_rl <command> ...``

Commands:
  config         view/check/export configuration (merge defaults + YAML + --set)
  simulate       run one policy on one scenario, save time series + ledger to the results store
  train          train a PPO (main) or DQN (secondary) agent
  evaluate       compare multiple policies x scenarios x seeds, export CSV and mean +/- CI95 table
  sweep          (R21 extension) sweep number of shards K and committee size m
  report         generate a self-contained HTML report from the results store
  verify-ledger  check ledger integrity (chained hash + Merkle) of a run; --tamper-demo illustrates
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
from pathlib import Path
from typing import List, Optional

import yaml


def _parse_sets(items: Optional[List[str]]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set needs key=value form: {it}")
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def _cfg(args):
    from .config import load_config, with_overrides
    cfg = load_config(args.config)
    sets = _parse_sets(getattr(args, "set", None))
    return with_overrides(cfg, **sets) if sets else cfg


def _models(args) -> dict:
    m = {}
    if getattr(args, "ppo_model", None):
        m["PPO"] = args.ppo_model
    if getattr(args, "dqn_model", None):
        m["DQN"] = args.dqn_model
    return m


def cmd_config(args) -> int:
    from .config import config_hash, config_to_dict, save_config
    from .sim.capacity import nominal
    cfg = _cfg(args)
    if args.out:
        save_config(cfg, args.out)
        print(f"wrote {args.out}")
    else:
        print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False, allow_unicode=True))
    n = nominal(cfg)
    print(f"# config_hash={config_hash(cfg)}  θ_nom={n.theta:.1f} tx/s (consensus {n.theta_cons:.1f}, CPU "
          f"{n.theta_cpu:.1f})  λ={n.lam_tx:.1f} tx/s  worker nodes={n.workers}")
    return 0


def cmd_simulate(args) -> int:
    from .experiments import build_policy
    from .runner import run_episode
    from .storage.store import ResultStore
    cfg = _cfg(args)
    pol = build_policy(args.policy, _models(args))
    res = run_episode(cfg, pol, args.seed, record=True, ledger=not args.no_ledger, horizon=args.horizon,
                      policy_name=args.policy.upper())
    rid = ResultStore(args.results).save_run(cfg, res, save_ledger=not args.no_ledger)
    s = res.summary
    print(f"run_id={rid}  ({res.wall_s:.1f} s)")
    keys = ["total_reward", "total_utility", "tx_finalized", "samples_trained", "rounds_success", "rounds",
            "client_round_rate", "inf_on_time_rate_high", "inf_on_time_rate_low", "lat_finalize_slots",
            "util_cpu_mean", "util_bw_C", "switches", "acc_final"]
    for k in keys:
        print(f"  {k:24s} {s[k]:.4g}")
    return 0


def cmd_train(args) -> int:
    from .config import load_config
    from .rl.agents import train_dqn, train_ppo
    cfg = _cfg(args) if args.config else load_config("train_random")
    fn = train_ppo if args.algo == "ppo" else train_dqn
    path = fn(cfg, args.out, total_steps=args.steps, n_envs=args.n_envs, horizon=args.horizon, seed=args.seed,
              subproc=not args.no_subproc)
    print(f"model: {path}")
    return 0


def cmd_evaluate(args) -> int:
    from .experiments import aggregate, evaluate, paired_diff
    from .storage.store import ResultStore
    store = ResultStore(args.results)
    seeds = list(range(args.seeds)) if args.seed_list is None else [int(x) for x in args.seed_list.split(",")]
    df = evaluate(args.scenarios, args.policies, seeds, models=_models(args), store=store,
                  ledger=args.ledger, record=not args.no_timeseries, overrides=_parse_sets(args.set))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    agg = aggregate(df, ["total_reward", "total_utility", "tx_finalized", "samples_trained", "client_round_rate",
                         "inf_on_time_rate_high", "switches"])
    print(agg[["scenario", "policy", "n_seeds", "total_reward_mean", "total_reward_ci95"]].to_string(index=False))
    pols = [p.upper() for p in args.policies]
    if "PPO" in pols:
        for b in [p for p in pols if p != "PPO"]:
            pdf = paired_diff(df, "PPO", b)
            if len(pdf):
                print(pdf.round(3).to_string(index=False))
    print(f"wrote {args.out}")
    return 0


def cmd_sweep(args) -> int:
    from .config import with_overrides
    from .experiments import evaluate
    from .storage.store import ResultStore
    base = _cfg(args)
    store = ResultStore(args.results)
    frames = []
    for K in args.K:
        for m in args.m:
            try:
                cfg = with_overrides(base, **{"chain.K": K, "chain.m": m, "name": f"{base.name}_K{K}_m{m}"})
            except ValueError as e:
                print(f"skipping K={K}, m={m}: {e}")
                continue
            df = evaluate([cfg], args.policies, range(args.seeds), store=store, record=False)
            df["K"], df["m"] = K, m
            frames.append(df)
    import pandas as pd
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(out.groupby(["K", "m", "policy"])[["total_utility", "tx_finalized", "samples_trained"]].mean().round(1))
    return 0


def cmd_report(args) -> int:
    from .report.html import build_report
    path = build_report(args.results, args.out, title=args.title)
    print(f"wrote {path}")
    return 0


def cmd_verify_ledger(args) -> int:
    from .chain.ledger import summarize, verify_rows
    from .storage.store import ResultStore
    store = ResultStore(args.results)
    rid = args.run_id
    if rid is None:
        runs = store.runs()
        rid = None
        for r in reversed(runs.sort_values("created_at")["run_id"].tolist()):
            if store.blocks(r, chain="fl"):
                rid = r
                break
        if rid is None:
            print("no run with a ledger found")
            return 1
    rows = store.blocks(rid)
    ok, text = summarize(verify_rows(rows))
    print(f"run_id={rid}\n{text}\n=> {'INTEGRITY OK' if ok else 'TAMPERING DETECTED'}")
    if args.tamper_demo and rows:
        bad = copy.deepcopy(rows)
        i = next(k for k, b in enumerate(bad) if b["kind"] == "iot" and b["n_tx"] > 0)
        bad[i]["body"][0][2] = int(bad[i]["body"][0][2]) - 1           # remove 1 tx from the block
        ok2, text2 = summarize(verify_rows(bad))
        print("\n[tampering demo] modified block body", bad[i]["chain"], "height", bad[i]["height"])
        print(text2, "\n=>", "INTEGRITY OK" if ok2 else "TAMPERING DETECTED")
    return 0 if ok else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="edgechain_rl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_cfg(sp, default="S1"):
        sp.add_argument("--config", "-c", default=default, help="scenario name (S1..S5) or YAML file")
        sp.add_argument("--set", nargs="*", help="overrides, e.g. chain.K=8 workload.load=0.9")

    sp = sub.add_parser("config", help="view/check/export configuration")
    add_cfg(sp)
    sp.add_argument("--out", help="write full configuration to YAML")
    sp.set_defaults(fn=cmd_config)

    sp = sub.add_parser("simulate", help="run one policy")
    add_cfg(sp)
    sp.add_argument("--policy", "-p", default="FIXED")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--horizon", type=int, default=None)
    sp.add_argument("--results", default="results")
    sp.add_argument("--ppo-model")
    sp.add_argument("--dqn-model")
    sp.add_argument("--no-ledger", action="store_true")
    sp.set_defaults(fn=cmd_simulate)

    sp = sub.add_parser("train", help="train PPO/DQN")
    sp.add_argument("--config", "-c", default=None)
    sp.add_argument("--set", nargs="*")
    sp.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    sp.add_argument("--steps", type=int, default=200_000)
    sp.add_argument("--n-envs", type=int, default=8)
    sp.add_argument("--horizon", type=int, default=400)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="models/ppo")
    sp.add_argument("--no-subproc", action="store_true")
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("evaluate", help="compare policies")
    sp.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4", "S5"])
    sp.add_argument("--policies", nargs="+", default=["RANDOM", "FIXED", "GREEDY"])
    sp.add_argument("--seeds", type=int, default=10)
    sp.add_argument("--seed-list", default=None)
    sp.add_argument("--set", nargs="*")
    sp.add_argument("--ppo-model")
    sp.add_argument("--dqn-model")
    sp.add_argument("--results", default="results")
    sp.add_argument("--out", default="results/evaluation.csv")
    sp.add_argument("--ledger", action="store_true", help="also write the ledger (slower)")
    sp.add_argument("--no-timeseries", action="store_true")
    sp.set_defaults(fn=cmd_evaluate)

    sp = sub.add_parser("sweep", help="sweep K and m (extension)")
    add_cfg(sp)
    sp.add_argument("--K", nargs="+", type=int, default=[1, 2, 4, 6])
    sp.add_argument("--m", nargs="+", type=int, default=[4, 7])
    sp.add_argument("--policies", nargs="+", default=["FIXED", "GREEDY"])
    sp.add_argument("--seeds", type=int, default=3)
    sp.add_argument("--results", default="results")
    sp.add_argument("--out", default="results/sweep.csv")
    sp.set_defaults(fn=cmd_sweep)

    sp = sub.add_parser("report", help="HTML report")
    sp.add_argument("--results", default="results")
    sp.add_argument("--out", default="results/report.html")
    sp.add_argument("--title", default="EdgeChain-RL Simulation Report")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("verify-ledger", help="check ledger integrity")
    sp.add_argument("--results", default="results")
    sp.add_argument("--run-id", default=None)
    sp.add_argument("--tamper-demo", action="store_true")
    sp.set_defaults(fn=cmd_verify_ledger)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)
