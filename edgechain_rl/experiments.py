"""Evaluate multiple policies x scenarios x seeds (R18, R19) and report mean +/- 95% CI statistics."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .baselines import make_policy
from .config import Config, load_config
from .runner import run_episode
from .storage.store import ResultStore

EVAL_SEEDS = list(range(10))          # evaluation seeds (kept separate from training seeds >= 1,000,000)


def build_policy(name: str, models: Optional[Dict[str, str]] = None):
    """'RANDOM'/'FIXED'/'GREEDY'/'LYAPUNOV' or 'PPO'/'DQN' (requires a model path in ``models``)."""
    key = name.upper()
    if key in ("PPO", "DQN"):
        from .rl.agents import RLPolicy
        if not models or key not in models:
            raise ValueError(f"model path required for {key}")
        return RLPolicy(models[key], algo=key.lower(), name=key)
    return make_policy(key)


def evaluate(scenarios: Iterable, policies: Iterable[str], seeds: Iterable[int], models: Optional[Dict[str, str]] = None,
             store: Optional[ResultStore] = None, ledger: bool = False, record: bool = True,
             overrides: Optional[Dict] = None) -> pd.DataFrame:
    """Run every combination; return a metrics table (one row per run). Saves to ``store`` if provided."""
    from .config import with_overrides
    rows: List[Dict] = []
    for sc in scenarios:
        cfg: Config = sc if isinstance(sc, Config) else load_config(sc)
        if overrides:
            cfg = with_overrides(cfg, **overrides)
        for pname in policies:
            pol = build_policy(pname, models)
            for seed in seeds:
                res = run_episode(cfg, pol, int(seed), record=record or store is not None, ledger=ledger,
                                  policy_name=pname.upper())
                if store is not None:
                    store.save_run(cfg, res, save_timeseries=record, save_ledger=ledger)
                rows.append({"scenario": cfg.name, "policy": pname.upper(), "seed": int(seed), **res.summary})
    return pd.DataFrame(rows)


def ci95(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def aggregate(df: pd.DataFrame, metrics: Iterable[str] = ("total_reward",)) -> pd.DataFrame:
    """Mean and 95% CI half-width (t distribution) grouped by (scenario, policy)."""
    out = []
    for (sc, pol), g in df.groupby(["scenario", "policy"], sort=False):
        row = {"scenario": sc, "policy": pol, "n_seeds": len(g)}
        for m in metrics:
            row[f"{m}_mean"] = float(g[m].mean())
            row[f"{m}_ci95"] = ci95(g[m])
        out.append(row)
    return pd.DataFrame(out)


def paired_diff(df: pd.DataFrame, a: str, b: str, metric: str = "total_reward") -> pd.DataFrame:
    """Paired difference by seed (a - b) for each scenario, with 95% CI and count of seed wins for a."""
    out = []
    for sc, g in df.groupby("scenario", sort=False):
        pa = g[g.policy == a].set_index("seed")[metric]
        pb = g[g.policy == b].set_index("seed")[metric]
        common = pa.index.intersection(pb.index)
        if len(common) == 0:
            continue
        d = (pa[common] - pb[common]).to_numpy()
        out.append({"scenario": sc, "a": a, "b": b, "n": len(d), "diff_mean": float(d.mean()), "diff_ci95": ci95(d),
                    "a_wins": int((d > 0).sum()), "rel_pct": float(100 * d.mean() / abs(pb[common].mean()))})
    return pd.DataFrame(out)
