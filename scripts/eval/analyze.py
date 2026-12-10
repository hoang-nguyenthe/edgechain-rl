"""Aggregate results: raw CSV, summary table (mean +/- CI95), Wilcoxon + Holm test, LaTeX tables."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
EV = Path(__file__).resolve().parents[1]
R, OUT = EV / "results", EV / "out"
OUT.mkdir(exist_ok=True)
SC = ["S1", "S2", "S3", "S4", "S5"]
POL_ORDER = ["PPO", "PPO-s1", "PPO-s2", "PPO-s3", "FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]
METRICS = ["total_reward", "total_utility", "tx_arrived", "tx_finalized", "tx_expired", "samples_admitted", "samples_trained",
           "samples_expired", "rounds_success", "client_rounds_ok", "client_round_rate", "aggregations",
           "inf_on_time_high", "inf_on_time_low", "inf_on_time_rate_high", "inf_on_time_rate_low", "miss_rate_high",
           "miss_rate_low", "lat_finalize_slots", "lat_admission_slots", "lat_inf_high_slots", "lat_inf_low_slots",
           "util_cpu_V", "util_cpu_L", "util_cpu_I", "util_cpu_mean", "util_bw_C", "util_bw_U", "util_bw_I", "switches",
           "acc_mean", "acc_final"]


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (n - r) * p[i])); adj[i] = run
    return adj


def derive(d):
    d = d.copy()
    d["miss_rate_high"] = d.inf_missed_high / (d.inf_on_time_high + d.inf_missed_high)
    d["miss_rate_low"] = d.inf_missed_low / (d.inf_on_time_low + d.inf_missed_low)
    return d


def add_ppo_mean(d):
    """PPO = average of 3 agents (s1, s2, s3) per (scenario, test seed)."""
    p = d[d.policy.isin(["PPO-s1", "PPO-s2", "PPO-s3"])]
    if p.empty:
        return d
    num = [c for c in d.select_dtypes("number").columns if c != "seed"]
    pm = p.groupby(["group", "scenario", "seed"])[num].mean().reset_index()
    meta = p.groupby(["group", "scenario", "seed"])[["scheme", "committee_policy"]].first().reset_index()
    pm = pm.merge(meta, on=["group", "scenario", "seed"]); pm["policy"] = "PPO"
    return pd.concat([d, pm], ignore_index=True)


def summarize(d, metrics=METRICS):
    rows = []
    for (g, sc, pol), x in d.groupby(["group", "scenario", "policy"], sort=False):
        r = {"group": g, "scenario": sc, "policy": pol, "n_seeds": x.seed.nunique()}
        for c in ("K", "m", "scheme", "committee_policy", "load", "rate_tx"):
            r[c] = x[c].iloc[0]
        for mtr in metrics:
            r[f"{mtr}_mean"] = float(x[mtr].mean()); r[f"{mtr}_ci95"] = ci(x[mtr])
        rows.append(r)
    return pd.DataFrame(rows)


def paired(d, a, b, scen, metric="total_reward", family=None):
    rows = []
    for sc in scen:
        g = d[d.scenario == sc]
        pa = g[g.policy == a].set_index("seed")[metric]; pb = g[g.policy == b].set_index("seed")[metric]
        idx = pa.index.intersection(pb.index); dd = (pa[idx] - pb[idx]).to_numpy()
        if len(dd) == 0:
            continue
        w = stats.wilcoxon(dd) if np.any(dd != 0) else None
        rows.append(dict(family=family or f"{a} vs {b}", metric=metric, scenario=sc, a=a, b=b, n=len(dd),
                         mean_a=pa[idx].mean(), mean_b=pb[idx].mean(), diff_mean=dd.mean(), diff_ci95=ci(dd),
                         rel_pct=100 * dd.mean() / abs(pb[idx].mean()), wins_a=int((dd > 0).sum()),
                         ties=int((dd == 0).sum()), losses_a=int((dd < 0).sum()),
                         wilcoxon_W=(w.statistic if w else np.nan), p=(w.pvalue if w else 1.0)))
    r = pd.DataFrame(rows)
    if len(r):
        r["p_holm"] = holm(r.p.values)
    return r


# ---------------- data ----------------
raw = pd.concat([pd.read_csv(R / f"{g}.csv") for g in ["main", "K", "m", "pqc", "load"]]
                + [pd.read_csv(R / "supp_orig.csv")], ignore_index=True)
for c in ("K", "m", "scheme", "committee_policy", "load", "rate_tx"):
    if c not in raw:
        raw[c] = np.nan
raw.loc[raw.group == "supp", ["K", "m", "scheme", "committee_policy"]] = [4, 4, "", "vrf"]
raw = derive(raw)
raw.to_csv(OUT / "results_eval.csv", index=False)
D = add_ppo_mean(raw)

summ = summarize(D)
summ["policy"] = pd.Categorical(summ.policy, POL_ORDER + ["FIXED-0.7", "PPO-orig"], ordered=True)
summ = summ.sort_values(["group", "scenario", "policy"])
summ[summ.group == "main"].to_csv(OUT / "summary_main.csv", index=False)
summ[summ.group != "main"].to_csv(OUT / "summary_ext.csv", index=False)

# ---------------- tests ----------------
main = D[D.group.isin(["main", "supp"])]
T = []
for b in ["FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]:
    T.append(paired(main, "PPO", b, SC).assign(group="main"))
for s in ["PPO-s1", "PPO-s2", "PPO-s3"]:
    T.append(paired(main, s, "FIXED", SC).assign(group="main_per_agent"))
T.append(paired(main, "PPO-orig", "FIXED", SC).assign(group="supp_original_model"))
L = D[D.group == "load"]; LS = [f"rho{r}" for r in (0.5, 0.7, 0.9, 1.1, 1.3)]
for b in ["FIXED", "FIXED-0.7", "GREEDY", "RANDOM"]:
    T.append(paired(L, "PPO", b, LS).assign(group="ext_load"))
K = D[D.group == "K"]; KS = [f"K{k}_r{r}" for r in ("0.7", "1.0") for k in (1, 2, 3, 4, 6, 8)]
T.append(paired(K, "PPO", "FIXED", KS, metric="total_utility").assign(group="ext_K"))
Mm = D[D.group == "m"]
T.append(paired(Mm, "PPO", "FIXED", list(dict.fromkeys(Mm.scenario)), metric="total_utility").assign(group="ext_m"))
P = D[D.group == "pqc"]; PS = ["ECDSA-P256", "Falcon-512", "ML-DSA-44", "SLH-DSA-SHA2-128f", "SLH-DSA-SHA2-128s"]
T.append(paired(P, "PPO", "FIXED", PS, metric="total_utility").assign(group="ext_pqc"))
# committee selection policy: low_cpu - vrf (FIXED and PPO), K = 4
cp = pd.concat([K[K.scenario == "K4_r0.7"].assign(scenario="K4_m4"), Mm[Mm.scenario == "K4_m7"],
                Mm[Mm.scenario == "K4_m4_lowcpu"].assign(scenario="K4_m4"), Mm[Mm.scenario == "K4_m7_lowcpu"].assign(scenario="K4_m7")])
for pol in ["FIXED", "PPO"]:
    x = cp[cp.policy == pol].copy(); x["policy"] = x.committee_policy
    T.append(paired(x, "low_cpu", "vrf", ["K4_m4", "K4_m7"], metric="total_utility",
                    family=f"{pol}: low_cpu vs vrf").assign(group="ext_committee"))
T = pd.concat(T, ignore_index=True)
T.to_csv(OUT / "stats_tests.csv", index=False)

# ---------------- LaTeX table ----------------
NAME = {"PPO": "PPO (avg of 3 seeds)", "PPO-s1": "PPO-s1", "PPO-s2": "PPO-s2", "PPO-s3": "PPO-s3", "FIXED": "FIXED",
        "LYAPUNOV": "LYAPUNOV", "GREEDY": "GREEDY", "DQN": "DQN", "RANDOM": "RANDOM", "FIXED-0.7": "FIXED-0.7"}
sm = summ[summ.group == "main"].set_index(["scenario", "policy"])


def fmt(m, c, d=1):
    return f"{m:.{d}f} $\\pm$ {c:.{d}f}"


def best_bold(vals, s):
    return s


lines = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Total reward (mean $\pm$ 95\% CI, 20 test seeds 1000--1019). Bold: highest per scenario. "
         r"Bottom part: paired difference PPO $-$ baseline (\%); (+) significantly higher, (=) not significantly different, ($-$) significantly lower "
         r"(Wilcoxon, Holm over 5 scenarios, $\alpha=0.05$).}",
         r"\label{tab:main}", r"\begin{tabular}{lccccc}", r"\toprule",
         r"Policy & S1 & S2 & S3 & S4 & S5 \\", r"\midrule"]
best = {sc: sm.loc[sc]["total_reward_mean"].drop(["PPO-s1", "PPO-s2", "PPO-s3"], errors="ignore").idxmax() for sc in SC}
for pol in ["PPO", "PPO-s1", "PPO-s2", "PPO-s3", "FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]:
    cells = []
    for sc in SC:
        r = sm.loc[(sc, pol)]
        s = fmt(r.total_reward_mean, r.total_reward_ci95)
        cells.append(f"\\textbf{{{s}}}" if best[sc] == pol else s)
    lines.append(f"{NAME[pol]} & " + " & ".join(cells) + r" \\")
    if pol == "PPO-s3":
        lines.append(r"\midrule")
lines.append(r"\midrule")
tm = T[T.group == "main"]
for b in ["FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]:
    x = tm[tm.b == b]
    cells = []
    for sc in SC:
        r = x[x.scenario == sc].iloc[0]
        tag = "+" if (r.p_holm < .05 and r.diff_mean > 0) else ("$-$" if (r.p_holm < .05 and r.diff_mean < 0) else "=")
        cells.append(f"{r.rel_pct:+.1f}\\% ({tag})".replace("+", "+", 1).replace("-", "$-$", 1) if r.rel_pct < 0 else f"+{r.rel_pct:.1f}\\% ({tag})")
    lines.append(f"PPO vs {b} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_main.tex").write_text("\n".join(lines) + "\n")

# detail table: one table per scenario (policy x metric)
DET = [("tx_finalized", "Finalized tx (k)", 1e-3, 0), ("samples_trained", "Trained samples (M)", 1e-6, 2),
       ("rounds_success", "Successful FL rounds", 1, 1), ("aggregations", "Aggregations", 1, 1), ("client_round_rate", "Client completion rate", 1, 3), ("inf_on_time_rate_high", "On-time (high priority)", 1, 3),
       ("inf_on_time_rate_low", "On-time (low priority)", 1, 3), ("lat_finalize_slots", "Finalize latency", 1, 2),
       ("lat_admission_slots", "Admission latency", 1, 2), ("samples_expired", "Expired samples (k)", 1e-3, 0),
       ("tx_expired", "Expired tx (k)", 1e-3, 1), ("miss_rate_high", "Inference miss rate (high priority)", 1, 3),
       ("util_cpu_V", "CPU verify", 1, 3), ("util_cpu_L", "CPU train", 1, 3), ("util_cpu_I", "CPU inference", 1, 3),
       ("util_bw_C", "BW consensus", 1, 3), ("util_bw_U", "BW upload", 1, 3), ("util_bw_I", "BW inference", 1, 3),
       ("switches", "Role switches", 1, 0), ("acc_mean", "Estimated acc.", 1, 3)]
out = []
DPOL = ["PPO", "FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]
for sc in SC:
    out += [r"\begin{table}[t]", r"\centering", r"\footnotesize",
            f"\\caption{{Detailed metrics, scenario {sc} (mean over 20 seeds; 95\\% CI in summary\\_main.csv). "
            f"PPO: average of 3 agents. Latency in slots (1 slot = 1 s).}}",
            f"\\label{{tab:detail-{sc}}}", r"\begin{tabular}{l" + "r" * len(DPOL) + "}", r"\toprule",
            "Metric & " + " & ".join(DPOL) + r" \\", r"\midrule"]
    for c, h, sc_, d in DET:
        out.append(f"{h} & " + " & ".join(f"{sm.loc[(sc, pol)][c + '_mean'] * sc_:.{d}f}" for pol in DPOL) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(OUT / "tab_detail.tex").write_text("\n".join(out))

# test table
out = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
       r"\caption{Pairwise comparison of PPO (avg of 3 agents) with each baseline: total reward difference (\%), number of seeds won/20, "
       r"Holm-adjusted Wilcoxon $p$ over 5 scenarios.}", r"\label{tab:stats}",
       r"\begin{tabular}{llrrr}", r"\toprule", r"Compared to & Scenario & Difference & Wins & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
for b in ["FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]:
    x = tm[tm.b == b]
    for i, r in enumerate(x.itertuples()):
        out.append(f"{b if i == 0 else ''} & {r.scenario} & {r.rel_pct:+.1f}\\% & {r.wins_a}/{r.n} & {r.p_holm:.3g} \\\\")
    out.append(r"\midrule" if b != "RANDOM" else r"\bottomrule")
out += [r"\end{tabular}", r"\end{table}"]
(OUT / "tab_stats.tex").write_text("\n".join(out).replace("+-", "$-$").replace("-", "$-$").replace("\\$-$", "-") + "\n")

# extension table
se = summ[summ.group != "main"].set_index(["group", "scenario", "policy"])


def g(grp, sc, pol, c):
    return se.loc[(grp, sc, pol)][c + "_mean"]


tk = T[T.group == "ext_K"].set_index("scenario")
out = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\caption{Number of shards $K$ ($m=4$, fixed absolute arrival rate; 10 seeds). Total utility (millions), finalized tx (k). "
       r"PPO trained at $K=4$: PPO columns are generalization results.}", r"\label{tab:ext-K}",
       r"\begin{tabular}{lrrrrrr}", r"\toprule",
       r" & \multicolumn{3}{c}{807 tx/s ($\rho=0.7$)} & \multicolumn{3}{c}{1153 tx/s ($\rho=1.0$)} \\",
       r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
       r"$K$ & FIXED & PPO & Tx (FIXED) & FIXED & PPO & Tx (FIXED) \\", r"\midrule"]
for k in (1, 2, 3, 4, 6, 8):
    c = []
    for rr in ("0.7", "1.0"):
        sc = f"K{k}_r{rr}"
        c += [f"{g('K', sc, 'FIXED', 'total_utility') / 1e6:.1f}", f"{g('K', sc, 'PPO', 'total_utility') / 1e6:.1f}",
              f"{g('K', sc, 'FIXED', 'tx_finalized') / 1e3:.0f}"]
    out.append(f"{k} & " + " & ".join(c) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ext_K.tex").write_text("\n".join(out) + "\n")

out = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\caption{Committee size $m$ and committee selection policy (807 tx/s; 10 seeds). Total utility (millions) for FIXED / PPO; "
       r"empty cell: violates C15 ($Km+m_{fl}\ge N$).}", r"\label{tab:ext-m}",
       r"\begin{tabular}{lccc}", r"\toprule", r"$K$ & $m=4$ & $m=7$ & $m=10$ \\", r"\midrule"]
def mcell(sc, grp):
    try:
        return f"{g(grp, sc, 'FIXED', 'total_utility') / 1e6:.1f} / {g(grp, sc, 'PPO', 'total_utility') / 1e6:.1f}"
    except KeyError:
        return "--"
for k in (1, 2, 3, 4):
    out.append(f"{k} (VRF) & {mcell(f'K{k}_r0.7', 'K')} & {mcell(f'K{k}_m7', 'm')} & {mcell(f'K{k}_m10', 'm')} \\\\")
out.append(f"4 (low\\_cpu) & {mcell('K4_m4_lowcpu', 'm')} & {mcell('K4_m7_lowcpu', 'm')} & -- \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ext_m.tex").write_text("\n".join(out) + "\n")

out = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
       r"\caption{Signature schemes at the same arrival rate 807 tx/s (S1; FIXED; 10 seeds). PPO: total utility (generalized to Falcon, SLH-DSA).}",
       r"\label{tab:ext-pqc}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
       r"Scheme & Signature (B) & $\theta_{\mathrm{nom}}$ (tx/s) & BW consensus & Finalized tx (k) & Round OK & Utility & Utility PPO \\",
       r"\midrule"]
sys.path.insert(0, str(EV / "edgechain_rl_repo"))
from edgechain_rl.config import load_config, with_overrides
from edgechain_rl.sim.simulator import Simulator
bench = pd.read_csv(EV / "edgechain_rl_repo" / "data" / "pqc_benchmark.csv").set_index("scheme")
theta = {}
for sch in PS:
    c = with_overrides(load_config("S1"), **{"chain.scheme": sch, "workload.rate_tx": 807.379})
    theta[sch] = Simulator(c, seed=0, record=False, ledger=False).nom.theta
    out.append(f"{sch} & {int(bench.loc[sch, 'sig_bytes'])} & {theta[sch]:.0f} & {g('pqc', sch, 'FIXED', 'util_bw_C') * 100:.1f}\\% & "
               f"{g('pqc', sch, 'FIXED', 'tx_finalized') / 1e3:.0f} & {g('pqc', sch, 'FIXED', 'rounds_success'):.0f}/30 & "
               f"{g('pqc', sch, 'FIXED', 'total_utility') / 1e6:.1f}M & {g('pqc', sch, 'PPO', 'total_utility') / 1e6:.1f}M \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ext_pqc.tex").write_text("\n".join(out) + "\n")
pd.Series(theta, name="theta_nom").to_csv(OUT / "pqc_theta_nom.csv")

tl = T[T.group == "ext_load"]
out = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\caption{Load sweep $\rho$ (Poisson as in S1; 10 seeds): mean total reward. Last row: PPO vs FIXED (\%, $p_{\mathrm{Holm}}$).}",
       r"\label{tab:ext-load}", r"\begin{tabular}{lrrrrr}", r"\toprule",
       r"Policy & $\rho=0.5$ & 0.7 & 0.9 & 1.1 & 1.3 \\", r"\midrule"]
for pol in ["PPO", "FIXED", "FIXED-0.7", "GREEDY", "RANDOM"]:
    out.append(f"{NAME[pol].replace(' (avg of 3 seeds)', '')} & " + " & ".join(f"{g('load', s, pol, 'total_reward'):.0f}" for s in LS) + r" \\")
out.append(r"\midrule")
x = tl[tl.b == "FIXED"].set_index("scenario")
out.append("PPO vs FIXED & " + " & ".join(f"{x.loc[s, 'rel_pct']:+.1f}\\% ({x.loc[s, 'p_holm']:.2g})" for s in LS) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ext_load.tex").write_text("\n".join(out).replace("+-", "-") + "\n")
print("done", len(raw), "raw rows;", len(T), "tests")
