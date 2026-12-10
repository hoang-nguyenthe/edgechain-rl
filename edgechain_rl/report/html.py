"""Self-contained HTML report (R16): metrics table + figures (PNG embedded as base64) generated from the SQLite/Parquet result store."""
from __future__ import annotations

import base64
import datetime as dt
import io
from pathlib import Path
from typing import Optional

import pandas as pd
from jinja2 import Template

from ..experiments import aggregate
from ..storage.store import ResultStore
from . import figures

TEMPLATE = Template("""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>{{ title }}</title>
<style>body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:24px auto;color:#222}
h1{font-size:22px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd}
table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}
th{background:#f3f3f3}img{max-width:100%}.cap{font-size:12px;color:#555}</style></head><body>
<h1>{{ title }}</h1><p class="cap">Generated at {{ now }} from {{ db }} — {{ n_runs }} runs. All figures are plotted automatically
from the stored data.</p>
<h2>1. Total reward by policy</h2>{{ fig_reward }}
<p class="cap">Reward = Σ_t u(t)/u_scale (same utility function for all policies). Error bars: 95% CI (t-distribution).</p>
{{ table_reward }}
{% if fig_tasks %}<h2>2. Tasks processed</h2>{% for f in fig_tasks %}{{ f }}{% endfor %}{% endif %}
<h2>3. Detailed metrics (averaged over seeds)</h2>{{ table_detail }}
{% if fig_ts %}<h2>4. Resource usage tracking over time</h2>{% for f in fig_ts %}{{ f }}{% endfor %}{% endif %}
{% if fig_curve %}<h2>5. RL agent learning curve</h2>{{ fig_curve }}{% endif %}
<h2>Run list</h2>{{ table_runs }}
</body></html>""")

DETAIL = ["total_reward", "total_utility", "tx_finalized", "tx_expired", "samples_trained", "client_round_rate",
          "inf_on_time_rate_high", "inf_on_time_rate_low", "lat_finalize_slots", "lat_admission_slots",
          "util_cpu_mean", "util_bw_C", "util_bw_I", "switches", "acc_mean"]


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def build_report(results: str, out: str, title: str = "Simulation report", curves: Optional[dict] = None,
                 ts_scenarios=("S2", "S3"), ts_policies=("PPO", "FIXED", "GREEDY")) -> str:
    store = ResultStore(results)
    m = store.metrics(wide=True)
    runs = store.runs()
    if m.empty:
        raise ValueError("result store is empty — run simulate/evaluate first")
    agg = aggregate(m, ["total_reward"])
    t_reward = agg.round(2).to_html(index=False)
    cols = [c for c in DETAIL if c in m.columns]
    t_detail = m.groupby(["scenario", "policy"])[cols].mean().round(3).reset_index().to_html(index=False)
    fig_tasks = [_img(figures.fig_tasks(m, sc)) for sc in dict.fromkeys(m["scenario"])
                 if sc in ts_scenarios and m[m.scenario == sc].policy.nunique() > 1]
    fig_ts = []
    for sc in ts_scenarios:
        for pol in ts_policies:
            r = runs[(runs.scenario == sc) & (runs.policy == pol) & (runs.ts_path != "")].sort_values("seed")
            if len(r):
                fig_ts.append(_img(figures.fig_timeseries(pd.read_parquet(r.iloc[0].ts_path),
                                                          f"{sc}, {pol}, seed {r.iloc[0].seed}")))
    if curves is None:
        curves = {}
        for p in sorted(Path(results).glob("**/learning_curve.csv")):
            curves[p.parent.name] = pd.read_csv(p)
    fig_curve = _img(figures.fig_learning_curve(curves)) if curves else ""
    html = TEMPLATE.render(title=title, now=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), db=str(store.db),
                           n_runs=len(runs),
                           fig_reward=_img(figures.fig_metric_by_scenario(m, "total_reward", "Total reward",
                                                                          "Total reward")),
                           table_reward=t_reward, fig_tasks=fig_tasks, table_detail=t_detail, fig_ts=fig_ts,
                           fig_curve=fig_curve,
                           table_runs=runs[["run_id", "scenario", "policy", "seed", "horizon"]].to_html(index=False))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(html, encoding="utf-8")
    return out
