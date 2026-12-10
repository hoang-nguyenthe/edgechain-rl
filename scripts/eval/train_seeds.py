"""Huấn luyện lại thiết kế PPO vòng 4 (đông cứng) với các seed huấn luyện cho trước."""
import sys, time, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[1] / "edgechain_rl_repo"
sys.path.insert(0, str(REPO))
from edgechain_rl.config import load_config, with_overrides
from edgechain_rl.rl.agents import train_ppo

def it4_cfg():
    base = load_config("train_random")
    return with_overrides(base, **{"rl.obs_trend": False, "rl.shaping": False, "rl.action_mode": "absolute",
                                   "rl.hold_action": True})

if __name__ == "__main__":
    out_root = Path(sys.argv[1])
    for s in [int(x) for x in sys.argv[2:]]:
        t0 = time.time()
        p = train_ppo(it4_cfg(), str(out_root / f"ppo_s{s}"), total_steps=400_000, n_envs=8, horizon=400, seed=s,
                      subproc=True, save_every=50_000, hyper={"gamma": 0.98}, normalize=True)
        print(f"seed {s} done {time.time()-t0:.0f}s -> {p}", flush=True)
