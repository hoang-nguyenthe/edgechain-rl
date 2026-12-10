"""Bổ sung (ngoài điểm cuối chính): mô hình PPO vòng 4 gốc (seed huấn luyện 0, đã dùng trong phát triển) trên seed kiểm tra
1000–1019, S1–S5 — chỉ để định lượng mức lạc quan của kết quả sơ bộ; không dùng để chọn mô hình."""
import sys, multiprocessing as mp
from pathlib import Path
EV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EV / "edgechain_rl_repo")); sys.path.insert(0, str(EV / "scripts"))
import pandas as pd

def job(a):
    import torch; torch.set_num_threads(1)
    from edgechain_rl.config import load_config
    from edgechain_rl.runner import run_episode
    from edgechain_rl.rl.agents import RLPolicy
    sc, seed = a
    pol = RLPolicy(str(EV / "edgechain_rl_repo" / "models" / "ppo" / "ppo_final.zip"), name="PPO-orig")
    r = run_episode(load_config(sc), pol, seed, record=False, ledger=False, policy_name="PPO-orig")
    return {"group": "supp", "scenario": sc, "policy": "PPO-orig", "seed": seed, **r.summary}

if __name__ == "__main__":
    J = [(s, x) for s in ["S1", "S2", "S3", "S4", "S5"] for x in range(1000, 1020)]
    with mp.get_context("spawn").Pool(7) as p:
        rows = p.map(job, J)
    pd.DataFrame(rows).to_csv(EV / "results" / "supp_orig.csv", index=False); print(len(rows))
