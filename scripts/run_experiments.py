"""Run all project experiments and generate tables/figures (R16-R19, R21, R23).

1. Validation gate: S2, S3 x {PPO, RANDOM, FIXED, GREEDY} x seed 0-4  -> validation_results.csv
2. Main experiment: S1-S5 x {PPO, DQN, LYAPUNOV, FIXED, GREEDY, RANDOM} x seed 0-9 (store + time series)
3. Extension R21: sweep K in {1,2,4,6} x m in {4,7} (FIXED, GREEDY; 3 seeds) -> sweep_K_m.csv
4. HTML report (results/report.html) + separate PNG figures in results/figures/.

Run:  python scripts/run_experiments.py --ppo models/ppo/ppo_final.zip --dqn models/dqn/dqn_final.zip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgechain_rl.config import load_config, with_overrides  # noqa: E402
from edgechain_rl.experiments import aggregate, evaluate, paired_diff  # noqa: E402
from edgechain_rl.report import figures  # noqa: E402
from edgechain_rl.report.html import build_report  # noqa: E402
from edgechain_rl.storage.store import ResultStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", required=True)
    ap.add_argument("--dqn", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--skip", nargs="*", default=[], help="skip step: gate main sweep report")
    a = ap.parse_args()
    out = Path(a.results)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    models = {"PPO": a.ppo}
    if a.dqn:
        models["DQN"] = a.dqn
    store = ResultStore(str(out))

    if "gate" not in a.skip:
        g = evaluate(["S2", "S3"], ["PPO", "RANDOM", "FIXED", "GREEDY"], range(5), models=models, record=False)
        g.to_csv(out / "validation_results.csv", index=False)
        print(aggregate(g, ["total_reward"]).round(2).to_string(index=False))
        for b in ("FIXED", "GREEDY", "RANDOM"):
            print(paired_diff(g, "PPO", b).round(2).to_string(index=False))

    if "main" not in a.skip:
        pols = ["PPO"] + (["DQN"] if a.dqn else []) + ["LYAPUNOV", "FIXED", "GREEDY", "RANDOM"]
        m = evaluate(["S1", "S2", "S3", "S4", "S5"], pols, range(a.seeds), models=models, store=store, record=True)
        m.to_csv(out / "main_results.csv", index=False)
        agg = aggregate(m, ["total_reward", "total_utility", "tx_finalized", "samples_trained", "client_round_rate",
                            "inf_on_time_rate_high", "inf_on_time_rate_low", "lat_finalize_slots", "util_cpu_mean",
                            "util_bw_C", "switches", "acc_mean"])
        agg.to_csv(out / "main_summary.csv", index=False)
        pd.concat([paired_diff(m, "PPO", b) for b in pols if b != "PPO"]).to_csv(out / "paired_ppo.csv", index=False)
        # full ledger for one run per scenario (integrity evidence)
        evaluate(["S1", "S2", "S3", "S4", "S5"], ["PPO"], [0], models=models, store=store, ledger=True, record=True)

    if "sweep" not in a.skip:
        base = load_config("S1")
        frames = []
        for K in (1, 2, 4, 6):
            for mm in (4, 7):
                try:
                    cfg = with_overrides(base, **{"chain.K": K, "chain.m": mm, "name": f"S1_K{K}_m{mm}"})
                except ValueError:
                    continue
                d = evaluate([cfg], ["FIXED", "GREEDY"], range(3), record=False)
                d["K"], d["m"] = K, mm
                frames.append(d)
        sw = pd.concat(frames, ignore_index=True)
        sw.to_csv(out / "sweep_K_m.csv", index=False)

    if "report" not in a.skip:
        # all figures are regenerated from saved data (main_results.csv + SQLite/Parquet store)
        m = pd.read_csv(out / "main_results.csv")
        for metric, lab, fname in [("total_reward", "Total reward", "fig_reward.png"),
                                   ("tx_finalized", "Tx finalized", "fig_finalized.png"),
                                   ("samples_trained", "Samples trained", "fig_trained.png")]:
            fig = figures.fig_metric_by_scenario(m, metric, lab, lab)
            fig.savefig(out / "figures" / fname, bbox_inches="tight")
        for sc in ("S3", "S4"):
            figures.fig_tasks(m, sc).savefig(out / "figures" / f"fig_tasks_{sc}.png", bbox_inches="tight")
        runs = store.runs()
        for sc, pol in [("S3", "PPO"), ("S3", "FIXED"), ("S4", "PPO"), ("S4", "FIXED")]:
            r = runs[(runs.scenario == sc) & (runs.policy == pol) & (runs.seed == 0)]
            if len(r):
                ts = pd.read_parquet(r.iloc[0].ts_path)
                figures.fig_timeseries(ts, f"{sc}, {pol}, seed 0").savefig(
                    out / "figures" / f"fig_ts_{sc}_{pol}.png", bbox_inches="tight")
        curves = {}
        for p, name in [(Path(a.ppo).parent / "learning_curve.csv", "PPO")] + (
                [(Path(a.dqn).parent / "learning_curve.csv", "DQN")] if a.dqn else []):
            if p.exists():
                curves[name] = pd.read_csv(p)
        if curves:
            figures.fig_learning_curve(curves).savefig(out / "figures" / "fig_learning_curve.png", bbox_inches="tight")
        build_report(str(out), str(out / "report.html"), title="EdgeChain-RL - Experimental Results", curves=curves,
                     ts_scenarios=("S3", "S4"))
        print("report:", out / "report.html")


if __name__ == "__main__":
    main()
