"""Figures generated from saved data (R16, R19, R23) — none drawn by hand/AI.

Minimal style: one accent color for the RL agent, grey for baseline, values printed on bars, small multiples
per scenario; each figure states n seeds and the 95% confidence interval.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT = "#1f6fb2"
GREYS = {"FIXED": "#6e6e6e", "GREEDY": "#9a9a9a", "LYAPUNOV": "#b8b8b8", "RANDOM": "#d4d4d4", "DQN": "#7fa7c9"}
POLICY_ORDER = ["PPO", "DQN", "LYAPUNOV", "FIXED", "GREEDY", "RANDOM"]
ROLE_COLORS = {"VERIFY": "#c26b2a", "TRAIN": "#1f6fb2", "INFER": "#5b9e5b", "AGG": "#8a5fb0"}


def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110,
                         "savefig.dpi": 150, "axes.titlelocation": "left"})


def policy_color(p: str) -> str:
    return ACCENT if p == "PPO" else GREYS.get(p, "#888888")


def _ordered(pols: Sequence[str]) -> List[str]:
    return [p for p in POLICY_ORDER if p in pols] + sorted(p for p in pols if p not in POLICY_ORDER)


def _ci95(x: np.ndarray) -> float:
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def fig_metric_by_scenario(df: pd.DataFrame, metric: str, xlabel: str, title: str, fmt: str = "{:.0f}"):
    """Small multiples: one panel per scenario, horizontal bars of mean ± CI95 by policy."""
    style()
    scs = list(dict.fromkeys(df["scenario"]))
    fig, axes = plt.subplots(1, len(scs), figsize=(2.4 * len(scs) + 0.6, 0.42 * df["policy"].nunique() + 1.1),
                             squeeze=False)
    for j, (ax, sc) in enumerate(zip(axes[0], scs)):
        g = df[df.scenario == sc]
        pols = _ordered(g["policy"].unique())
        means = [g[g.policy == p][metric].mean() for p in pols]
        cis = [_ci95(g[g.policy == p][metric].to_numpy()) for p in pols]
        y = np.arange(len(pols))[::-1]
        ax.barh(y, means, xerr=cis, color=[policy_color(p) for p in pols], height=0.65,
                error_kw=dict(ecolor="#333333", lw=0.8, capsize=2))
        for yy, m, c in zip(y, means, cis):
            ax.text(m + c + 0.02 * max(abs(np.nanmax(means)), 1e-9), yy, fmt.format(m), va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(pols if j == 0 else [])
        ax.set_title(sc)
        lo = min(0, np.nanmin(means))
        ax.set_xlim(lo, np.nanmax(np.asarray(means) + np.asarray(cis)) * 1.3 if np.nanmax(means) > 0 else 1)
        ax.set_xlabel(xlabel)
    n = df.groupby(["scenario", "policy"]).size().min()
    fig.suptitle(f"{title} (mean ± 95% CI, n = {n} seeds)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_tasks(df: pd.DataFrame, scenario: str):
    """Number of tasks processed by type (one scenario)."""
    style()
    g = df[df.scenario == scenario]
    pols = _ordered(g["policy"].unique())
    items = [("tx_finalized", "Tx finalized (thousands)", 1e-3), ("samples_trained", "Samples trained (millions)", 1e-6),
             ("client_round_rate", "Client round completion rate", 1.0),
             ("inf_on_time_rate_high", "High-priority inference on-time rate", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(10, 0.42 * len(pols) + 1.1))
    for j, (ax, (m, lab, sc)) in enumerate(zip(axes, items)):
        vals = [g[g.policy == p][m].mean() * sc for p in pols]
        y = np.arange(len(pols))[::-1]
        ax.barh(y, vals, color=[policy_color(p) for p in pols], height=0.65)
        for yy, v in zip(y, vals):
            ax.text(v, yy, f" {v:.2f}" if sc == 1.0 else f" {v:.0f}", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(pols if j == 0 else [])
        ax.set_xlabel(lab)
        ax.set_xlim(0, max(vals) * 1.3 if max(vals) > 0 else 1)
    fig.suptitle(f"Tasks processed by type — {scenario} (mean of {g.groupby('policy').size().min()} seeds)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_timeseries(ts: pd.DataFrame, label: str, t_max: Optional[int] = 200):
    """CPU allocation by role, bandwidth by purpose, and queues over time (single run)."""
    style()
    d = ts if t_max is None else ts[ts.t < t_max]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
    ax = axes[0]
    ys = [d.alloc_F_V, d.alloc_F_L, d.alloc_F_I, d.alloc_F_A]
    ax.stackplot(d.t, ys, colors=[ROLE_COLORS[k] for k in ("VERIFY", "TRAIN", "INFER", "AGG")], alpha=0.85,
                 labels=["VERIFY", "TRAIN", "INFER", "AGG"])
    ax.plot(d.t, d.util_cpu, color="black", lw=0.8, label="actual CPU used")
    ax.set_ylabel("Fraction of node CPU working")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.22))
    ax = axes[1]
    ax.stackplot(d.t, [d.bw_U, d.bw_I, d.bw_C], colors=["#8a5fb0", "#5b9e5b", "#c26b2a"], alpha=0.35,
                 labels=["allocated: FL upload", "allocated: inference I/O", "allocated: consensus"])
    ax.plot(d.t, d.bw_used_C, color="#c26b2a", lw=0.9, label="used: consensus")
    ax.plot(d.t, d.bw_used_I, color="#2f6b2f", lw=0.9, label="used: inference")
    ax.set_ylabel("Fraction of bandwidth W")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.22))
    ax = axes[2]
    ax.plot(d.t, d.Q_tot, color="#c26b2a", lw=0.9, label="tx waiting verify (Q)")
    ax.plot(d.t, d.P_tot, color="#7a4a1f", lw=0.9, label="tx waiting finalize (P)")
    ax.plot(d.t, d.D_tot / 32.0, color=ACCENT, lw=0.9, label="samples admitted /κ (D)")
    ax.set_ylabel("Queue (tx)")
    ax.set_xlabel("Slot (1 s)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle(f"Time evolution — {label}", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_learning_curve(curves: Dict[str, pd.DataFrame], window: int = 40):
    """Learning curve: episode reward (rolling mean) over training steps."""
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, (name, c) in enumerate(curves.items()):
        c = c.sort_values("timesteps")
        ax.plot(c.timesteps, c.episode_reward, color=ACCENT if i == 0 else "#999999", alpha=0.15, lw=0.6)
        ax.plot(c.timesteps, c.episode_reward.rolling(window, min_periods=1).mean(),
                color=ACCENT if i == 0 else "#666666", lw=1.6, label=name)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Episode reward (400 slots)")
    ax.legend(loc="lower right")
    ax.set_title("Learning curve on randomized scenario")
    fig.tight_layout()
    return fig
