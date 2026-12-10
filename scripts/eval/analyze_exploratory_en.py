"""(EN) Supplementary experiments E1 and E2: English-labeled figures only."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
EV = Path("ev") if Path("ev/out").exists() else Path(__file__).resolve().parents[1]
R, OUT = EV / "results", EV / "out"; FIG = OUT / "figures"
try:
    apply_figure_style(sizes=(9, 8, 7))          # noqa: F821
except NameError:
    mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "pdf.fonttype": 42})
ACC, GREY, DARK = "#1f5fa8", "#b5b5b5", "#6e6e6e"
W = 6.3
SC4 = ["S1", "S2", "S3", "S4"]


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (n - r) * p[i])); adj[i] = run
    return adj


main = pd.read_csv(R / "main.csv")
e1 = pd.read_csv(R / "E1.csv"); e2 = pd.read_csv(R / "E2.csv")

# ---------------- E1 ----------------
m10 = main[main.seed.between(1000, 1009)]
ppo10 = m10[m10.policy.str.startswith("PPO-s")].groupby(["scenario", "seed"]).total_reward.mean().rename("ppo")
ex = e1[e1.mis_config == "exact"].set_index(["scenario", "seed"]).total_reward.rename("exact")
e1 = e1.join(ex, on=["scenario", "seed"]).join(ppo10, on=["scenario", "seed"])
e1["rel_exact_pct"] = 100 * (e1.total_reward / e1.exact - 1)
e1["minus_ppo"] = e1.total_reward - e1.ppo
g = e1.groupby(["scenario", "mis_config"]).agg(err_size=("err_size", "first"), reward_mean=("total_reward", "mean"),
                                                 rel_exact_pct=("rel_exact_pct", "mean"), fixmis_minus_ppo=("minus_ppo", "mean"),
                                                 **{f"f_{p}": (f"f_{p}", "first") for p in ["c_V", "c_L", "c_I", "W", "tx_size"]}).reset_index()
g["below_ppo"] = g.fixmis_minus_ppo < 0
g.to_csv(OUT / "exploratory_E1_summary.csv", index=False)
ppo_rel = (100 * (ppo10 / ex - 1)).groupby("scenario").mean()

# ---------------- E2 ----------------
num = [c for c in e2.select_dtypes("number").columns if c != "seed"]
p = e2[e2.policy.str.startswith("PPO-s")].groupby("seed")[num].mean().reset_index()
p["policy"], p["group"], p["scenario"] = "PPO", "E2", "S6"
E2 = pd.concat([e2, p], ignore_index=True)
E2["miss_rate_high"] = E2.inf_missed_high / (E2.inf_on_time_high + E2.inf_missed_high)
E2["miss_rate_low"] = E2.inf_missed_low / (E2.inf_on_time_low + E2.inf_missed_low)
POL = ["PPO", "PPO-s1", "PPO-s2", "PPO-s3", "FIXED", "LYAPUNOV", "GREEDY", "RANDOM"]
MET = ["total_reward", "total_utility", "tx_finalized", "tx_expired", "samples_trained", "samples_expired", "rounds_success",
       "client_round_rate", "aggregations", "inf_on_time_rate_high", "inf_on_time_rate_low", "miss_rate_high", "miss_rate_low",
       "lat_finalize_slots", "lat_admission_slots", "util_cpu_V", "util_cpu_L", "util_cpu_I", "util_cpu_mean", "util_bw_C",
       "util_bw_U", "util_bw_I", "switches", "acc_mean", "s6_failures", "s6_dead_node_slots"]
srows = []
for pol in POL:
    x = E2[E2.policy == pol]
    r = {"scenario": "S6", "policy": pol, "n_seeds": x.seed.nunique()}
    for mtr in MET:
        r[f"{mtr}_mean"] = float(x[mtr].mean()); r[f"{mtr}_ci95"] = ci(x[mtr])
    srows.append(r)
S6sum = pd.DataFrame(srows); S6sum.to_csv(OUT / "exploratory_S6_summary.csv", index=False)

M1 = main[main.scenario == "S1"]
s1 = {pol: M1[M1.policy == pol].set_index("seed").total_reward for pol in ["FIXED", "GREEDY", "LYAPUNOV", "RANDOM"]}
s1["PPO"] = M1[M1.policy.str.startswith("PPO-s")].groupby("seed").total_reward.mean()
s6 = {pol: E2[E2.policy == pol].set_index("seed").total_reward for pol in POL}
T = []
for b in ["FIXED", "LYAPUNOV", "GREEDY", "RANDOM"]:
    d = (s6["PPO"] - s6[b]).to_numpy()
    T.append(dict(family=f"PPO vs {b}", group="exploratory_S6", scenario="S6", metric="total_reward", a="PPO", b=b, n=len(d),
                  diff_mean=d.mean(), diff_ci95=ci(d), rel_pct=100 * d.mean() / s6[b].mean(), wins_a=int((d > 0).sum()),
                  p=stats.wilcoxon(d).pvalue))
T = pd.DataFrame(T); T["p_holm"] = holm(T.p.values)
drop = []
for pol in ["PPO", "FIXED", "LYAPUNOV", "GREEDY", "RANDOM"]:
    d = 100 * (s6[pol] / s1[pol].loc[s6[pol].index] - 1)
    drop.append(dict(policy=pol, s6_vs_s1_pct=d.mean(), ci95=ci(d)))
drop = pd.DataFrame(drop)
did = (s6["PPO"] - s6["FIXED"]) - (s1["PPO"] - s1["FIXED"]).loc[s6["PPO"].index]
T2 = pd.DataFrame([dict(family="(PPO−FIXED)_S6 − (PPO−FIXED)_S1", group="exploratory_S6", scenario="S6−S1",
                        metric="total_reward", a="PPO", b="FIXED", n=len(did), diff_mean=did.mean(), diff_ci95=ci(did),
                        rel_pct=np.nan, wins_a=int((did > 0).sum()), p=stats.wilcoxon(did).pvalue, p_holm=np.nan)])
pd.concat([T, T2], ignore_index=True).to_csv(OUT / "exploratory_stats.csv", index=False)
drop.to_csv(OUT / "exploratory_S6_vs_S1.csv", index=False)

# ---------------- Figure E1 ----------------
fig, axes = plt.subplots(1, 4, figsize=(W, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
rng = np.random.default_rng(0)
for ax, sc in zip(axes, SC4):
    for k, e in enumerate([0.0, 0.2, 0.4]):
        y = g[(g.scenario == sc) & (g.mis_config.str.startswith("joint") if e > 0 else (g.mis_config == "exact")) & (g.err_size == e)].rel_exact_pct
        xs = k + rng.uniform(-0.12, 0.12, len(y)) if len(y) > 1 else np.array([k])
        ax.scatter(xs, y, s=9, color=GREY, zorder=2, lw=0)
        ax.plot([k - 0.22, k + 0.22], [np.median(y)] * 2, color=DARK, lw=1.6, zorder=3)
    ax.axhline(ppo_rel[sc], color=ACC, lw=1.4, zorder=1)
    ax.axhline(0, color="k", lw=0.5, zorder=0)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0", "±20%", "±40%"]); ax.set_title(f"({'abcd'[SC4.index(sc)]}) {sc}", loc="center")
    ax.set_xlim(-0.5, 2.5)
axes[0].set_ylabel("FIXED (mis-estimated model)\nrelative to exact FIXED (%)")
axes[-1].text(2.55, ppo_rel["S4"], "PPO", color=ACC, va="center", fontsize=8)
fig.supxlabel("Joint cost-model error (20 draws; bar: median; 10 seeds)", fontsize=9, y=-0.06)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"figE1_fixed_model_error_en.{ext}", bbox_inches="tight")
plt.close(fig)

# ---------------- Figure E2 ----------------
P5 = ["PPO", "FIXED", "LYAPUNOV", "GREEDY", "RANDOM"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"wspace": 0.45})
a = axes[0]
m = [s6[p_].mean() for p_ in P5]; c = [ci(s6[p_]) for p_ in P5]; y = np.arange(5)[::-1]
a.barh(y, m, xerr=c, color=[ACC if p_ == "PPO" else GREY for p_ in P5], height=0.65, error_kw=dict(lw=0.7, capsize=1.5))
for yi, v in zip(y, m):
    a.text(v * 0.5, yi, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white")
a.set_yticks(y); a.set_yticklabels(P5); a.set_xlabel("S6 total reward (mean ± 95% CI, 20 seeds)")
a.set_title("(a) Total reward", loc="left"); a.set_xlim(0, 1450)
b = axes[1]
d = drop.set_index("policy").loc[P5]
b.barh(y, d.s6_vs_s1_pct, xerr=d.ci95, color=[ACC if p_ == "PPO" else GREY for p_ in P5], height=0.65,
       error_kw=dict(lw=0.7, capsize=1.5))
for yi, v, cc in zip(y, d.s6_vs_s1_pct, d.ci95):
    b.text(0.3, yi, f"{v:.1f}%", ha="left", va="center", fontsize=7.5)
b.axvline(0, color="k", lw=0.8); b.set_yticks(y); b.set_yticklabels(P5)
b.set_xlabel("Change relative to S1, same seeds (%)"); b.set_title("(b) Change relative to S1", loc="left"); b.set_xlim(-14, 3.5)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"figE2_S6_nonstationary_en.{ext}", bbox_inches="tight")
plt.close(fig)

pd.concat([e1.assign(group="E1"), E2], ignore_index=True).to_csv(OUT / "results_exploratory.csv", index=False)
# LaTeX table: produced in Vietnamese by analyze_exploratory.py
