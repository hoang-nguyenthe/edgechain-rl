"""Chuỗi thời gian S4, seed 1000: PPO-s1, PPO-s2, PPO-s3, FIXED (giao thức §4)."""
import sys
from pathlib import Path
EV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EV / "edgechain_rl_repo")); sys.path.insert(0, str(EV / "scripts"))
import pandas as pd
from edgechain_rl.config import load_config
from edgechain_rl.runner import run_episode
from run_eval import get_policy
fr = []
for p in ["PPO-s1", "PPO-s2", "PPO-s3", "FIXED"]:
    r = run_episode(load_config("S4"), get_policy(p), 1000, record=True, ledger=False, policy_name=p)
    ts = r.timeseries.copy(); ts["policy"] = p; fr.append(ts)
df = pd.concat(fr, ignore_index=True)
(EV / "results").mkdir(exist_ok=True)
df.to_csv(EV / "results" / "ts_S4_seed1000.csv", index=False)
print(df.shape); print(list(df.columns))
