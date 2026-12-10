README.md contains no Vietnamese text — it's already entirely in English. Per my instructions, I only translate Vietnamese prose in comments, docstrings, and human-readable string literals, and otherwise must output the file unchanged. Here is the complete file, unmodified:

# EdgeChain-RL

**Reinforcement-learning-based resource allocation for blockchain-integrated edge AI systems**

Specialized project (HK261), Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (HCMUT).

A shared pool of 40 edge nodes and one edge-network bandwidth must serve four competing workloads every second:
verifying post-quantum-signed IoT transactions on a sharded sidechain, federated-learning training, model
aggregation, and two-priority inference. Training may only use data whose transaction has been verified and
finalized on the ledger (admission gate). A Maskable PPO agent chooses CPU shares, a shard-split mode and a
bandwidth split each slot; a deterministic dispatcher turns these into per-node roles that always satisfy the
hard constraints.

![System architecture](docs/figures/system_architecture.png)

## Problem

Maximize the long-run average operator utility

utility = finalized IoT data + trained samples + on-time inference + completed FL clients
        − expired data − missed deadlines − failed rounds − role switches

subject to 16 constraint groups (C1)–(C16): one role per node and slot, eligibility, role-switch lock,
verification and PBFT consensus capacity, queue balance, the admission gate, FL round deadlines, shared bandwidth,
inference capacity, expiry, PBFT committee safety and causality. Even the single-slot version is NP-hard
(reduction from Partition).

## Method

![RL control loop](docs/figures/rl_loop.png)

* **State:** 87 normalized features (queues, ages, client buffers, round phase, demand in node units).
* **Action:** six discrete components `[6, 6, 6, 3, 15, 2]` = 19 440 actions (direct per-node assignment would be about 3.3 × 10²³).
* **Action masking:** bandwidth options below the safety floor are masked.
* **Dispatcher Φ:** largest-remainder rounding, prefers previous roles, one-slot lock on role change.
* **Training:** Maskable PPO (sb3-contrib), MLP 2 × 128, 400 000 steps, 8 parallel environments, randomized scenarios; three agents with different seeds.
* **Baselines:** FIXED (static, computed from the exact cost model), GREEDY (backlog-greedy), RANDOM, LYAPUNOV (drift-plus-penalty), DQN (130 actions).

## Results

20 unseen test seeds per scenario, 600 slots per run; paired Wilcoxon tests with Holm correction.

| Policy | S1 stable | S2 TON_IoT bursts | S3 overload + hot shard | S4 priority bursts | S5 ECDSA |
|---|---:|---:|---:|---:|---:|
| PPO (mean of 3 agents) | 1317.2 | 1327.3 | 1136.5 | **1403.8** | 1190.1 |
| FIXED | **1369.1** | **1373.7** | 1124.0 | 1384.4 | **1225.5** |
| LYAPUNOV | 1326.0 | 1350.4 | **1186.5** | 1238.7 | 1185.7 |
| GREEDY | 1078.0 | 1072.5 | 867.5 | 1160.9 | 954.5 |
| DQN | 1054.4 | 1104.2 | 950.6 | 1279.0 | 981.0 |
| RANDOM | 682.8 | 638.3 | 433.8 | 503.0 | 611.5 |
| PPO vs FIXED | −3.8% (−) | −3.4% (−) | +1.1% (=) | +1.4% (=) | −2.9% (−) |
| PPO vs LYAPUNOV | −0.7% (=) | −1.7% (=) | −4.2% (−) | +13.3% (+) | +0.4% (=) |
| PPO vs GREEDY | +22.2% | +23.8% | +31.0% | +20.9% | +24.7% |
| PPO vs DQN | +24.9% | +20.2% | +19.6% | +9.8% | +21.3% |
| PPO vs RANDOM | +92.9% | +108.0% | +162.0% | +179.1% | +94.6% |

(+) PPO significantly better, (=) no significant difference, (−) PPO significantly worse.

**Key findings**

* PPO beats GREEDY, DQN and RANDOM in every scenario.
* PPO does not beat FIXED, which is computed from the exact cost model of the simulator; when FIXED uses misestimated costs it falls below PPO in 9 to 14 of 20 draws in S3 and S4.
* Under priority bursts (S4), PPO cuts high-priority deadline misses from 19.0% (FIXED) to 12.8%.
* Post-quantum ML-DSA-44 signatures need 56.5% of the bandwidth for consensus versus 7.5% for ECDSA-P256; the cost lies in signature size, not verification time.
* The best number of shards is 3–4; committees of 7 or more nodes reduce utility.

| | |
|---|---|
| ![Learning curve](docs/figures/fig1_learning_curve.png) | ![Total reward](docs/figures/fig2_reward_main.png) |
| ![Tasks S3 S4](docs/figures/fig3_tasks_S3_S4.png) | ![Deadline misses S4](docs/figures/fig4_deadline_S4.png) |
| ![Utilization S4](docs/figures/fig5_utilisation_S4.png) | ![Time series S4](docs/figures/fig6_timeseries_S4.png) |
| ![Number of shards](docs/figures/fig7_sweep_K.png) | ![Committee size](docs/figures/fig8_sweep_m_committee.png) |
| ![Signature schemes](docs/figures/fig9_pqc_schemes.png) | ![Load sweep](docs/figures/fig10_load_sweep.png) |
| ![Cost-model error](docs/figures/figE1_cost_model_error.png) | ![Non-stationary S6](docs/figures/figE2_S6_nonstationary.png) |

## Repository layout

```
edgechain_rl/     simulator, ledgers (hash-chained, tamper check), allocators, RL environment, CLI
configs/          scenarios S1–S5 and the randomized training scenario
data/             measured costs (liboqs signatures, hashing, training), TON_IoT-derived traffic trace
models/           three final PPO agents and the DQN agent
scripts/eval/     training, evaluation, statistics and figure scripts (see RUN.txt)
tests/            130 test cases
docs/figures/     result figures
```

## Quick start

```bash
conda create -n edgerl python=3.11 -y && conda activate edgerl
pip install -e ".[test]"
pytest                                                    # 130 tests, about 30 s
python -m edgechain_rl simulate -c S1 -p FIXED --seed 0
python -m edgechain_rl train --algo ppo --steps 400000 --out models/ppo
python -m edgechain_rl evaluate --scenarios S1 S2 S3 S4 S5 \
       --policies PPO FIXED GREEDY RANDOM --ppo-model models/ppo_agent1/ppo_final.zip --seeds 20
python -m edgechain_rl verify-ledger --tamper-demo
```

## Data

The traffic trace in `data/` is derived from the TON_IoT dataset (UNSW Canberra). Please cite the original
dataset when reusing it.

## License

Code is released under the MIT License (see `LICENSE`). The TON_IoT-derived data keeps the terms of the original dataset.
