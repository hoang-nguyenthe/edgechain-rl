# Final evaluation protocol — EdgeChain-RL (capstone project)

Write and save BEFORE any new training/evaluation run. After saving, do not change default values, scenarios,
baselines, or PPO configuration. Any deviations (if any) are recorded in eval_notes.md, under "Deviations from protocol".

## 0. Rationale
The development branch (System) disclosed two weaknesses: (i) evaluation seeds 0-4 had already been seen while designing the RL (rounds 1-4);
(ii) the final model is based on a single training seed only. This protocol addresses this by: freezing the PPO design, retraining
with 3 new seeds, evaluating on 20 test seeds never used before, and selecting nothing on the test data.

## 1. Software and configuration
* Repo `edgechain_rl` (artifact v2ecc08a8), do not modify the package source code. Scenarios S1-S5 = `configs/S*.yaml`
  with defaults in `config/schema.py` (N = 40, K = 4, m = 4, m_fl = 4, b = 200, W = 100 Mb/s, R_node = 20 Mb/s,
  T_R = 20, horizon 600 slots, fixed node pool topology_seed = 7).
* Run the test suite once before evaluation; record the results.

## 2. PPO — round 4 design, frozen
* MaskablePPO (sb3-contrib), MultiDiscrete [6,6,6,3,15,2] (rl.hold_action = true), demand features, VecNormalize
  (obs + reward), NO trend features (rl.obs_trend = false), NO shaping (rl.shaping = false),
  rl.action_mode = absolute. Hyperparameters: lr 3e-4, n_steps 400, batch 800, n_epochs 10, γ = 0.98, λ_GAE 0.95,
  ent_coef 0.01, clip 0.2, net [128,128]. 400,000 steps, 8 SubprocVecEnv, training horizon 400, base configuration
  `train_random` + scenario randomization (`rl/scenarios.py`).
  (Note: the repo's current defaults have obs_trend = shaping = true since round 6; here they are overridden back to the
  round 4 behavior. The round 4 model's train_meta.json does not record the three keys obs_trend, shaping, action_mode (most likely because
  these options did not yet exist when round 4 was trained); the values false, false, absolute are inferred from the code's behavior before these
  options existed, not values read directly from the file.)
* Training seeds: 1, 2, 3 (new; the original model used seed 0). Training episode seeds are generated in [10^6, 2·10^6) —
  separate from the test seeds.
* Use the final model (400k steps) of each seed. No checkpoint selection, no training seed selection. Checkpoints every
  50k steps are only for plotting/restoration.
* Report: PPO (average of the 3 agents per test seed — main endpoint) and each individual agent PPO-s1/s2/s3.

## 3. Comparison policies
PPO, DQN (pre-existing secondary model `models/dqn/dqn_final.zip`, 400k steps, training seed 0 — not retrained),
RANDOM, FIXED, GREEDY, LYAPUNOV (reference) — exactly as implemented in the repo, unmodified.

## 4. Main experiment
* Test seeds: 1000-1019 (20 seeds, never used before). Scenarios S1-S5 at default.
* Main endpoint: `total_reward` (total normalized reward of the 600-slot episode).
* Statistics: mean ± 95% CI (t-distribution, n = 20). Paired comparison PPO (average of 3 agents) - X per seed:
  mean difference, 95% CI, %, number of winning seeds; two-sided Wilcoxon signed-rank test; Holm correction across
  5 scenarios (one family per baseline). Additional (descriptive): the same test for each individual agent PPO-s1/s2/s3 vs FIXED.
* Secondary metrics (descriptive, mean ± CI): finalized tx, training samples, successful FL rounds, fraction of clients completing a round,
  number of aggregations, on-time inference by priority and deadline-miss rate, finalize / admission / inference latency by
  priority, CPU usage by role (V/L/I), bandwidth by purpose (consensus/upload/inference), expired tx and samples,
  number of role switches, estimated accuracy (evaluation only), total_utility.
* Time series: S4 seed 1000 for PPO-s1 and FIXED (inference burst figure).

## 5. Extended experiments (10 test seeds 1000-1009; PPO trained at K = 4, m = 4 -> labeled "generalization")
(a) Number of shards K in {1,2,3,4,6,8}, m = 4, fixed absolute arrival rate: 807.379 tx/s (= S1, ρ = 0.7 at default) and
    1153.398 tx/s (= θ_nom default, ρ = 1.0); FIXED and PPO-s1/s2/s3.
(b) Committee size m in {4,7,10} over the grid of K allowed by C15 (K·m + m_fl < N) (m = 7: K ≤ 4; m = 10: K ≤ 3);
    same rate 807.379 tx/s; main figure at K = 3 (largest K with all 3 m levels available). Committee selection policy VRF vs low_cpu
    at K = 4, m ∈ {4,7}. FIXED and PPO-s1/s2/s3.
(c) Signature schemes ECDSA-P256, Falcon-512, ML-DSA-44, SLH-DSA-SHA2-128f, SLH-DSA-SHA2-128s; S1 with the same
    absolute rate 807.379 tx/s; FIXED and PPO-s1/s2/s3. Metrics: consensus bandwidth share, finalized tx, total_utility
    (the normalized reward depends on the scheme, so cross-scheme comparisons use total_utility).
(d) Load ρ ∈ {0.5,0.7,0.9,1.1,1.3} (workload.load, Poisson as in S1): PPO-s1/s2/s3, FIXED, GREEDY, RANDOM, and reference
    FIXED-0.7 (FIXED's allocation computed at ρ = 0.7 and then kept fixed — a static deployment unaware of the actual load; defined
    before running, FIXED itself is not changed).

## 6. Ledger integrity
S1-S5 × {PPO-s1, FIXED} × seed {1000, 1001} run with ledger = true, stored in a SQLite store; each run is checked with the
CLI `verify-ledger --run-id … --tamper-demo`, plus programmatic tampering attempts (header modification, block body modification,
block reordering, FL chain record modification) — report number of blocks, number of chains checked, and number of detections.

## 7. Budget and reporting
~6 compute-hours on a local 8-core machine. If insufficient, reduce the extended-experiment seeds to 5, while keeping the 20 main seeds and 3 training seeds.
Report results exactly as measured, including cases where PPO ties/loses to FIXED.

---

## Appendix E (added after the main results — EXPLORATORY, post-hoc)

Write and save BEFORE running E1, E2. The main results (sections 1-7) remain the main results. Do not retrain or modify
PPO (use the 3 already-frozen agents PPO-s1/s2/s3), do not modify the FIXED algorithm (`nominal_split`). Every table/figure/note in
this appendix is labeled "exploratory".

### E1. Sensitivity of FIXED to a misestimated cost model
* FIXED-mis: the same `nominal_split` algorithm, but the nominal inputs are computed from misestimated costs; this static
  allocation is then applied in the REAL environment. Error multipliers on: c^V (verify) → F_V; c^L (train) → F_L;
  c^I (inference) → F_I; effective bandwidth W (and b^I) → ω^I = ρ_I·b^I/W; PQC tx size / consensus bytes → θ_cons.
  The tx arrival rate is assumed to be measured accurately (true λ is kept). Note: FIXED does not use θ_cons (consensus
  receives the remaining bandwidth), so structurally it does not depend on tx-size error; it is still run to confirm this.
* Grid: (i) one parameter at a time, multiplier ∈ {0.6, 0.8, 1.2, 1.4}; (ii) simultaneous error: for level e ∈ {0.2, 0.4}, 20
  draws, each parameter multiplied by a factor ~ U(1−e, 1+e) independently (rng seed 2027); (iii) multiplier 1.0 (FIXED exact) as the baseline.
* Default scenarios S1-S4, test seeds 1000-1009. PPO = average of 3 agents (from the main experiment, same seeds).
* Report: FIXED-mis reward relative to exact FIXED (%), relative to PPO; the error level at which FIXED-mis drops below PPO
  (averaged over 10 seeds); the fraction of simultaneous draws where FIXED-mis < PPO.

### E2. Scenario S6 — non-stationary capacity
* Load as in S1 (Poisson, ρ = 0.7, ML-DSA-44). Added:
  - Node failures: each working node (not on the committee) fails independently with probability 0.002 per slot; repaired after
    an integer time ~ U{40,…,60} slots (mean 50). A failed node is excluded from scheduling (the scheduler knows which nodes are alive/dead;
    implementation: marked as outside the working pool). A node currently on the committee cannot fail (assuming the committee has
    standby nodes); if a currently-failed node is rotated onto the committee, it is treated as having already been replaced.
  - Backhaul degradation: W drops to 60% for 100 consecutive slots, starting slot ~ U{100,…,400}.
  - The failure and degradation schedule is pre-generated from a seed (SeedSequence [seed, 606] and [seed, 707]) — identical for every
    policy (common random numbers). Node transitions into/out of the failed state are counted by the simulator as role changes for
    every policy equally; this count is reported separately.
* Policies: PPO-s1/s2/s3 (mean = PPO), FIXED, GREEDY, LYAPUNOV, RANDOM. Seeds 1000-1019.
* Metrics as in the main experiment; paired Wilcoxon PPO vs each baseline, Holm correction over 4 comparisons. Additional: paired
  degradation of S6 relative to S1 (same seed, same load) for each policy.
