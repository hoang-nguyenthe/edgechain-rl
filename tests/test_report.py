"""T-MET-* (CI95 statistics, paired comparison) and T-SYS-* plots generated from data (R19, R23)."""
import numpy as np
import pandas as pd
import pytest

from edgechain_rl.experiments import aggregate, build_policy, ci95, paired_diff
from edgechain_rl.report import figures


def _df():
    rng = np.random.default_rng(0)
    rows = []
    for sc in ("S1", "S3"):
        for pol, mu in (("PPO", 10.0), ("FIXED", 9.0), ("GREEDY", 7.0)):
            for s in range(5):
                rows.append({"scenario": sc, "policy": pol, "seed": s, "total_reward": mu + rng.normal(0, 0.1),
                             "tx_finalized": 1000 + s, "samples_trained": 1e6, "client_round_rate": 0.9,
                             "inf_on_time_rate_high": 0.95})
    return pd.DataFrame(rows)


def test_T_MET_02_ci_and_paired_difference():
    assert ci95([1.0]) != ci95([1.0])                       # n < 2 -> NaN
    assert ci95([1, 2, 3]) == pytest.approx(2.4841, rel=1e-3)
    d = _df()
    a = aggregate(d, ["total_reward"])
    assert set(a.policy) == {"PPO", "FIXED", "GREEDY"} and (a.n_seeds == 5).all()
    p = paired_diff(d, "PPO", "FIXED")
    assert (p.a_wins == 5).all() and p.diff_mean.between(0.8, 1.2).all() and (p.rel_pct > 0).all()
    assert paired_diff(d, "PPO", "DQN").empty
    with pytest.raises(ValueError):
        build_policy("PPO", {})


def test_T_SYS_08_figures_render(tmp_path):
    d = _df()
    for fig in (figures.fig_metric_by_scenario(d, "total_reward", "R", "R"), figures.fig_tasks(d, "S3")):
        fig.savefig(tmp_path / "a.png")
    curve = pd.DataFrame({"timesteps": np.arange(0, 5000, 100), "episode_reward": np.linspace(0, 10, 50)})
    figures.fig_learning_curve({"PPO": curve, "DQN": curve}).savefig(tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 1000
    assert figures.policy_color("PPO") == figures.ACCENT and figures.policy_color("X") == "#888888"
