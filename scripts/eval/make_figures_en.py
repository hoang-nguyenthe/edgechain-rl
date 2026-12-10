"""(EN) Result figures from saved data (results/*.csv, out/summary_*.csv). Run in a kernel that has loaded figure-style
(apply_figure_style); if unavailable, use equivalent rcParams."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
EV = Path("ev") if Path("ev/out").exists() else Path(__file__).resolve().parents[1]
OUT, R = EV / "out", EV / "results"
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
try:
    apply_figure_style(sizes=(9, 8, 7))          # noqa: F821  (figure-style kernel helper)
except NameError:
    mpl.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
ACC, GREY, DARK = "#1f5fa8", "#b5b5b5", "#6e6e6e"
W = 6.3
SC = ["S1", "S2", "S3", "S4", "S5"]
SCN = {"S1": "S1 stationary", "S2": "S2 TON_IoT trace", "S3": "S3 overload + hot shard", "S4": "S4 inference burst",
       "S5": "S5 ECDSA"}
POLS = ["PPO", "FIXED", "LYAPUNOV", "GREEDY", "DQN", "RANDOM"]
sm = pd.read_csv(OUT / "summary_main.csv").set_index(["scenario", "policy"])
se = pd.read_csv(OUT / "summary_ext.csv").set_index(["group", "scenario", "policy"])
T = pd.read_csv(OUT / "stats_tests.csv")
saved = []


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}_en.{ext}", bbox_inches="tight")
    plt.close(fig); saved.append(name)


def col(p):
    return ACC if p.startswith("PPO") else GREY


# 1. Learning curve
fig, ax = plt.subplots(figsize=(W, 2.6))
bins = np.arange(0, 400_001, 20_000)
curves = []
for s in (1, 2, 3):
    lc = pd.read_csv(EV / "runs" / f"ppo_s{s}" / "learning_curve.csv")
    lc["b"] = np.digitize(lc.timesteps, bins)
    g = lc.groupby("b").episode_reward.mean()
    curves.append(g.reindex(range(1, len(bins))))
C = pd.concat(curves, axis=1)
x = bins[1:] / 1000
for k in range(3):
    ax.plot(x, C.iloc[:, k], color=ACC, lw=0.6, alpha=0.35)
ax.plot(x, C.mean(axis=1), color=ACC, lw=2)
ax.fill_between(x, C.min(axis=1), C.max(axis=1), color=ACC, alpha=0.15, lw=0)
ax.set_xlabel("Training steps (thousands)"); ax.set_ylabel("Episode reward (400 slots)")
ax.text(x[-1], C.mean(axis=1).iloc[-1], "  Mean of 3 agents", color=ACC, va="center", fontsize=8)
ax.set_xlim(0, 480); ax.margins(y=0.05)
save(fig, "fig1_learning_curve")

# 2. Total reward by policy, one panel per scenario
fig, axes = plt.subplots(1, 5, figsize=(W, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, sc in zip(axes, SC):
    m = [sm.loc[(sc, p), "total_reward_mean"] for p in POLS]; c = [sm.loc[(sc, p), "total_reward_ci95"] for p in POLS]
    y = np.arange(len(POLS))[::-1]
    ax.barh(y, m, xerr=c, color=[col(p) for p in POLS], height=0.7, error_kw=dict(lw=0.7, capsize=1.5, ecolor="#333"))
    for yi, v in zip(y, m):
        ax.text(v * 0.5, yi, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                color="white" if True else "k")
    ax.set_title(f"({'abcde'[SC.index(sc)]}) {sc}", loc="center")
    ax.set_xlim(0, 1550); ax.set_xticks([0, 1000])
axes[0].set_yticks(np.arange(len(POLS))[::-1]); axes[0].set_yticklabels(POLS)
fig.supxlabel("Total reward (mean ± 95% CI, 20 seeds)", fontsize=9, y=-0.06)
save(fig, "fig2_reward_main")

# 3. Tasks processed by type: PPO versus FIXED (%), S3 and S4
TASKS = [("tx_finalized", "Finalized transactions"), ("samples_trained", "Trained samples"), ("client_rounds_ok", "Clients completing FL rounds"),
         ("inf_on_time_high", "On-time inference (high)"), ("inf_on_time_low", "On-time inference (low)")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, sc in zip(axes, ["S3", "S4"]):
    v = [100 * (sm.loc[(sc, "PPO"), f"{t}_mean"] / sm.loc[(sc, "FIXED"), f"{t}_mean"] - 1) for t, _ in TASKS]
    y = np.arange(len(TASKS))[::-1]
    ax.barh(y, v, color=ACC, height=0.6)
    ax.axvline(0, color="k", lw=0.8)
    for yi, vi in zip(y, v):
        ax.text(vi + (1.5 if vi >= 0 else -1.5), yi, f"{vi:+.1f}%", va="center", ha="left" if vi >= 0 else "right", fontsize=7.5)
    ax.set_title(f"({'ab'[['S3', 'S4'].index(sc)]}) {sc}", loc="left"); ax.set_xlim(-60, 60)
axes[0].set_yticks(np.arange(len(TASKS))[::-1]); axes[0].set_yticklabels([n for _, n in TASKS])
fig.supxlabel("PPO relative to FIXED (%, mean of 20 seeds)", fontsize=9, y=-0.05)
save(fig, "fig3_tasks_S3_S4")

# 4. Inference deadline-miss rate by priority, S4
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, (k, name) in zip(axes, [("miss_rate_high", "(a) High priority"), ("miss_rate_low", "(b) Low priority")]):
    m = [100 * sm.loc[("S4", p), f"{k}_mean"] for p in POLS]; c = [100 * sm.loc[("S4", p), f"{k}_ci95"] for p in POLS]
    y = np.arange(len(POLS))[::-1]
    ax.barh(y, m, xerr=c, color=[col(p) for p in POLS], height=0.65, error_kw=dict(lw=0.7, capsize=1.5))
    for yi, v, ci_ in zip(y, m, c):
        ax.text(v + ci_ + 1.5, yi, f"{v:.0f}%", va="center", fontsize=7.5)
    ax.set_title(name, loc="left"); ax.set_xlim(0, 100)
axes[0].set_yticks(np.arange(len(POLS))[::-1]); axes[0].set_yticklabels(POLS)
fig.supxlabel("Deadline-miss rate, S4 (%, mean ± 95% CI; lower is better)", fontsize=9, y=-0.05)
save(fig, "fig4_deadline_S4")

# 5. Resource utilization by role/purpose, S4, PPO vs FIXED
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"wspace": 0.35})
for ax, keys, title in [(axes[0], [("util_cpu_V", "Verification"), ("util_cpu_L", "Training"), ("util_cpu_I", "Inference")], "(a) CPU by role"),
                        (axes[1], [("util_bw_C", "Consensus"), ("util_bw_U", "FL upload"), ("util_bw_I", "Inference")], "(b) Bandwidth by use")]:
    x = np.arange(len(keys)); w = 0.38
    for j, (p, cc) in enumerate([("PPO", ACC), ("FIXED", GREY)]):
        v = [100 * sm.loc[("S4", p), f"{k}_mean"] for k, _ in keys]
        ax.bar(x + (j - 0.5) * w, v, w, color=cc, label=p)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * w, vi + 1, f"{vi:.1f}" if vi < 1 else f"{vi:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys]); ax.set_title(title, loc="left"); ax.set_ylim(0, 70)
    ax.set_ylabel("Utilization (% of capacity)")
axes[0].legend(frameon=False, loc="upper left")
save(fig, "fig5_utilisation_S4")

# 6. S4 time series, seed 1000 (full episode): high-priority inference load, CPU share for inference, cumulative deadline misses
ts = pd.read_csv(R / "ts_S4_seed1000.csv")
f = ts[ts.policy == "FIXED"].set_index("t")
fig, axes = plt.subplots(3, 1, figsize=(W, 4.6), sharex=True, gridspec_kw={"hspace": 0.38})
fig.align_ylabels(axes)
axes[0].fill_between(f.index, f.inf_arr_high.values, color=GREY, lw=0, step="mid")
axes[0].set_ylabel("High-priority\nrequests per slot")
for p, cc, lw in [("FIXED", DARK, 1.0), ("PPO-s1", ACC, 1.0)]:
    lab_ = "PPO (agent 1)" if p == "PPO-s1" else p
    g = ts[ts.policy == p].set_index("t")
    share = g.alloc_F_I / (g.alloc_F_V + g.alloc_F_L + g.alloc_F_I + g.alloc_F_A).replace(0, np.nan)
    axes[1].plot(share.index, 100 * share.rolling(10, min_periods=1).mean(), color=cc, lw=lw)
    axes[1].text(f.index.max() + 5, 100 * share.iloc[-60:].mean(), lab_, color=cc, va="center", fontsize=8)
    cm = g.inf_missed_high.cumsum()
    axes[2].plot(cm.index, cm.values / 1000, color=cc, lw=1.4)
    axes[2].text(f.index.max() + 5, cm.iloc[-1] / 1000, lab_, color=cc, va="center", fontsize=8)
axes[1].set_ylabel("CPU share for\ninference (%)")
axes[2].set_ylabel("Cumulative missed\nrequests (thousands)"); axes[2].set_xlabel("Slot (s)")
axes[2].set_xlim(0, f.index.max() + 95)
for k_, ax_ in enumerate(axes):
    ax_.set_title(f"({'abc'[k_]})", loc="left")
save(fig, "fig6_timeseries_S4")

# 7. K sweep
fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), sharey=True, gridspec_kw={"wspace": 0.08})
Ks = [1, 2, 3, 4, 6, 8]
for ax, rr, lab in [(axes[0], "0.7", "(a) 807 transactions/s (ρ = 0.7)"), (axes[1], "1.0", "(b) 1153 transactions/s (ρ = 1.0)")]:
    for p, cc in [("FIXED", DARK), ("PPO", ACC)]:
        v = [se.loc[("K", f"K{k}_r{rr}", p), "total_utility_mean"] / 1e6 for k in Ks]
        ax.plot(range(len(Ks)), v, "o-", color=cc, lw=1.5, ms=4)
        ax.text(len(Ks) - 0.85, v[-1], p, color=cc, va="center", fontsize=8)
    ax.set_xticks(range(len(Ks))); ax.set_xticklabels(Ks); ax.set_xlabel("Number of shards K (m = 4)"); ax.set_title(lab, loc="left")
    ax.set_xlim(-0.3, len(Ks) - 0.2)
axes[0].set_ylabel("Total utility (millions)")
save(fig, "fig7_sweep_K")

# 8. m sweep (K = 3) and committee selection policy (K = 4)
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.3, "width_ratios": [1.2, 1]})
a = axes[0]
ms = [4, 7, 10]; keys = [("K", "K3_r0.7"), ("m", "K3_m7"), ("m", "K3_m10")]
v = [se.loc[(g_, s_, "FIXED"), "total_utility_mean"] / 1e6 for g_, s_ in keys]
a.bar(range(3), v, color=GREY, width=0.6)
for i, vi in enumerate(v):
    a.text(i, vi + 0.8, f"{vi:.1f}", ha="center", fontsize=7.5)
a.set_xticks(range(3)); a.set_xticklabels([f"m = {x}" for x in ms]); a.set_ylabel("FIXED total utility (millions)")
a.set_title("(a) Committee size (K = 3)", loc="left"); a.set_ylim(0, 72)
b = axes[1]
pairs = [("m = 4", ("K", "K4_r0.7"), ("m", "K4_m4_lowcpu")), ("m = 7", ("m", "K4_m7"), ("m", "K4_m7_lowcpu"))]
w = 0.38
for i, (lab, kv, kl) in enumerate(pairs):
    for j, (k_, cc, nm) in enumerate([(kv, DARK, "VRF"), (kl, GREY, "Weakest nodes first")]):
        val = se.loc[(k_[0], k_[1], "FIXED"), "total_utility_mean"] / 1e6
        b.bar(i + (j - 0.5) * w, val, w, color=cc, label=nm if i == 0 else None)
        b.text(i + (j - 0.5) * w, val + 0.8, f"{val:.1f}", ha="center", fontsize=7.5)
b.set_xticks([0, 1]); b.set_xticklabels([p[0] for p in pairs]); b.set_title("(b) Committee selection (K = 4)", loc="left")
b.set_ylim(0, 72); b.legend(frameon=False, loc="upper right", ncol=1)
save(fig, "fig8_sweep_m_committee")

# 9. Signature schemes
SCH = ["ECDSA-P256", "Falcon-512", "ML-DSA-44", "SLH-DSA-SHA2-128s", "SLH-DSA-SHA2-128f"]
SCHN = ["ECDSA-P256", "Falcon-512", "ML-DSA-44", "SLH-DSA-SHA2-\n128s", "SLH-DSA-SHA2-\n128f"]
fig, axes = plt.subplots(2, 1, figsize=(W, 3.4), sharex=True, gridspec_kw={"hspace": 0.35})
for ax, k, sc_, lab, fmt in [(axes[0], "util_bw_C", 100, "Share of total\nbandwidth (%)", "{:.0f}%"),
                             (axes[1], "tx_finalized", 1e-3, "Transactions\n(thousands)", "{:.0f}")]:
    v = [se.loc[("pqc", s, "FIXED"), f"{k}_mean"] * sc_ for s in SCH]
    ax.bar(range(5), v, color=[ACC if s == "ML-DSA-44" else GREY for s in SCH], width=0.65)
    for i, vi in enumerate(v):
        ax.text(i, vi * 1.02 + (1 if k == "util_bw_C" else 5), fmt.format(vi), ha="center", fontsize=7.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(SCHN, rotation=0, ha="center"); ax.set_ylabel(lab)
    ax.set_ylim(0, max(v) * 1.18)
axes[0].set_title("(a) Consensus bandwidth", loc="left"); axes[1].set_title("(b) Finalized transactions in 600 s", loc="left")
save(fig, "fig9_pqc_schemes")

# 10. Load sweep
fig, ax = plt.subplots(figsize=(W, 2.6))
rhos = [0.5, 0.7, 0.9, 1.1, 1.3]
for p, cc, ls in [("PPO", ACC, "-"), ("FIXED", DARK, "-"), ("FIXED-0.7", DARK, ":"), ("GREEDY", GREY, "-"), ("RANDOM", GREY, "--")]:
    v = [se.loc[("load", f"rho{r}", p), "total_reward_mean"] for r in rhos]
    c = [se.loc[("load", f"rho{r}", p), "total_reward_ci95"] for r in rhos]
    ax.errorbar(rhos, v, yerr=c, color=cc, ls=ls, marker="o", ms=3.5, lw=1.4, capsize=2)
    dy = {"FIXED": 28, "PPO": -25}.get(p, 0)
    if p != "FIXED-0.7":
        ax.text(1.33, v[-1] + dy, "FIXED; FIXED static at ρ = 0.7 (dotted)" if p == "FIXED" else p, color=cc, va="center", fontsize=8)
ax.set_xlabel("Load ρ (relative to nominal capacity)"); ax.set_ylabel("Total reward (mean ± 95% CI, 10 seeds)")
ax.set_xlim(0.45, 1.85); ax.set_xticks(rhos)
save(fig, "fig10_load_sweep")
print(saved)
