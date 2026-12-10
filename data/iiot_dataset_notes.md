# Calibration-2 — IIoT dataset, FL under drift, arrival traces

All numbers come from runs in this session (conda env `edgerl`, torch 2.14.1, CPU only).
Machine: Apple M1 Pro, 8 cores, 16 GB. It was shared; the 1-min load average was ≈ 6.5 during the cost benchmark.

## 1. Dataset source and license
- **Used: TON_IoT** (Moustafa et al., UNSW Canberra; IEEE Access 2020, doi 10.1109/ACCESS.2020.3022862).
  - The files come from the **official UNSW share** linked from https://research.unsw.edu.au/projects/toniot-datasets ("The datasets can be downloaded from HERE").
  - The share is on UNSW SharePoint (`unsw-my.sharepoint.com/.../Documents/TON_IoT datasets`). It was read through the SharePoint REST and download endpoints.
- Files used:
  - `Processed_datasets/Processed_Network_dataset/Network_dataset_1..23.csv` — 22,339,021 Zeek flows with `ts`, `label` and `type`; 3.37 GB.
  - `Processed_datasets/Processed_IoT_dataset/IoT_*.csv` — 7 telemetry devices with `date` and `time` at 1 s resolution: Fridge, GPS_Tracker, Garage_Door, Modbus, Motion_Light, Thermostat, Weather.
  - `train_test_network.csv` was also downloaded. It was not used because it has no timestamps.
- **License (UNSW dataset page).** Free use for academic research is granted in perpetuity. Commercial use requires asking the author, Dr Nour Moustafa. Users must cite the eight TON_IoT papers listed on that page.
- **Not obtainable: Edge-IIoTset** (Ferrag et al., IEEE Access 2022).
  - Its official release is the authors' Kaggle dataset `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`. IEEE DataPort also hosts it, but needs a login.
  - The Kaggle file listing was reachable: 11.25 GB, including `DNN-EdgeIIoT-dataset.csv` (1.22 GB) and the per-sensor CSVs.
  - Every download redirects to a signed, path-style `storage.googleapis.com` URL. That host is on the sandbox's exfiltration denylist and cannot be granted.
  - A V4-signed URL cannot be moved to a bucket-qualified host, because the signature covers the host.
  - TON_IoT is the second dataset the task names, so no fallback dataset was needed.

## 2. Preprocessing (`prep_ton_network.py`, `build_stream.py`)
1. All 23 shards were converted to parquet. Free-text fields were dropped (DNS query, SSL subject/issuer, HTTP URI/user-agent/referrer, weird name/addl).
2. **Phases follow the dataset's own attack schedule.** TON_IoT attacks ran as sequential campaigns. Phase p covers [first ts of attack type p, first ts of type p+1):

| phase | attack | window start (epoch s) | duration h |
|---|---|---|---|
| 0 | scanning | 1556021410 | 30.1 |
| 1 | dos | 1556129622 | 11.6 |
| 2 | injection | 1556171360 | 9.0 |
| 3 | ddos | 1556203727 | 23.0 |
| 4 | password | 1556286348 | 15.1 |
| 5 | xss | 1556340862 | 26.6 |
| 6 | backdoor | 1556436599 | 31.3 |

   - Ransomware starts before backdoor, so its 831 sampled flows fall in the XSS window.
   - MITM has only 1,052 flows in the whole dataset and gets no phase of its own. Its 55 sampled flows lie in the backdoor window.
   - Normal flows before the first scanning flow (ts < 1556021410) are not used.
3. **Sampling.**
   - In each phase window, normal and attack flows were Bernoulli-sampled to 24k each (a 50/50 rebalance). The attack mix inside a window is kept as it occurs.
   - Result: **335,753 flows**, ≈1.5% of the 22.3M.
   - The flows are sorted by ts and cut into **K = 8 contiguous rounds per phase**, 56 rounds in total.
   - Drift is therefore abrupt and class-incremental every 8 rounds. There is milder within-phase drift between the ts-ordered rounds.
4. **Features (71).** None of them uses data-fitted scaling, so there is no look-ahead:
   - log1p(x)/10 of 15 numeric Zeek fields;
   - log-scaled src/dst port and a well-known-port flag;
   - one-hot of the top-8 values of 16 categorical fields.
   - IP addresses are excluded. Labels: 10-class `type` (normal plus 9 attacks).

## 3. FL under drift (`fl_drift.py` → `fl_drift_results.csv`; summary `fl_drift_summary.csv`)
**Setup.**
- FedAvg with 20 clients, non-IID by attack type: each class is split across clients with fixed Dirichlet(0.5) shares.
- Model: MLP 71-64-32-10 (7,018 parameters). Training: SGD, lr 0.2, batch 32, 1 local epoch, single thread.
- The learning rate was chosen in a 6-setting sweep on seed 0 at A=2000 (`opt_sweep.py`). Momentum 0.9 made training oscillate.
- Each round, A fresh arrivals are drawn from the round's window (default A=2000, about 100 per client). 1,000 held-out test flows come from the same window.

**Gate and training rule.**
- The verification gate admits a fraction α of arrivals. Admitted data become trainable d rounds later.
- **Fresh-only training:** with L_D = 1, each admitted sample is trained exactly once. L_D = 4 keeps a 4-round retention window.

**Metrics and seeds.**
- Accuracy and macro-F1 of the post-aggregation model on window-t traffic (`acc_cur`, `f1_cur`). The prequential versions on window t+1 are `acc_next`, `f1_next`.
- 3 seeds. The seed sets the client shares, the sampling and the initialisation.

**Main grid (A=2000): means over 56 rounds and 3 seeds**

| alpha | delay d | L_D | acc | acc sd | macro-F1 | F1 sd | acc (next window) | rounds to acc>=0.9 (9=never) |
|---|---|---|---|---|---|---|---|---|
| 0.100 | 0.000 | 1.000 | 0.625 | 0.019 | 0.413 | 0.018 | 0.504 | 7.381 |
| 0.100 | 0.000 | 4.000 | 0.666 | 0.046 | 0.524 | 0.055 | 0.546 | 5.810 |
| 0.250 | 0.000 | 1.000 | 0.726 | 0.017 | 0.511 | 0.024 | 0.596 | 5.143 |
| 0.250 | 0.000 | 4.000 | 0.754 | 0.026 | 0.637 | 0.029 | 0.638 | 4.381 |
| 0.250 | 2.000 | 1.000 | 0.488 | 0.023 | 0.359 | 0.028 | 0.415 | 7.762 |
| 0.500 | 0.000 | 1.000 | 0.812 | 0.018 | 0.627 | 0.025 | 0.689 | 4.095 |
| 0.500 | 0.000 | 4.000 | 0.815 | 0.008 | 0.705 | 0.014 | 0.701 | 3.476 |
| 1.000 | 0.000 | 1.000 | 0.866 | 0.020 | 0.717 | 0.022 | 0.747 | 3.286 |
| 1.000 | 0.000 | 4.000 | 0.869 | 0.024 | 0.765 | 0.023 | 0.756 | 2.667 |
| 1.000 | 1.000 | 1.000 | 0.736 | 0.025 | 0.614 | 0.029 | 0.621 | 4.286 |
| 1.000 | 2.000 | 1.000 | 0.601 | 0.030 | 0.491 | 0.032 | 0.491 | 6.333 |
| 1.000 | 4.000 | 1.000 | 0.401 | 0.019 | 0.317 | 0.014 | 0.337 | 7.952 |

**Paired differences vs full admission (A=2000, L_D=1)**
- α=0.5, d=0: Δacc = -5.4 pp (per seed -5.0, -5.3, -5.9), Δmacro-F1 = -9.1 pp
- α=0.25, d=0: Δacc = -14.0 pp (per seed -14.4, -13.5, -14.1), Δmacro-F1 = -20.6 pp
- α=0.1, d=0: Δacc = -24.1 pp (per seed -24.7, -23.7, -23.9), Δmacro-F1 = -30.5 pp
- α=1.0, d=1: Δacc = -13.0 pp (per seed -15.4, -11.5, -12.1), Δmacro-F1 = -10.3 pp
- α=1.0, d=2: Δacc = -26.5 pp (per seed -28.5, -26.2, -24.9), Δmacro-F1 = -22.7 pp
- α=1.0, d=4: Δacc = -46.6 pp (per seed -48.3, -45.2, -46.2), Δmacro-F1 = -40.0 pp
- α=0.25, d=2: Δacc = -37.8 pp (per seed -40.7, -34.1, -38.6), Δmacro-F1 = -35.8 pp

The gate now changes accuracy materially, with the same sign on every seed.

**Mechanism.**
- After 8 rounds without the new attack class, its logit is suppressed. Under fresh-only training, a certain volume of current-phase data is needed before the model learns the class.
- Delay is worse than a lower admission rate at the same throughput. During the first d rounds of each phase, the model trains on the previous campaign's data.

**Retention.** L_D = 4 partly compensates for low admission. At α = 0.25, accuracy is 0.754 with retention vs 0.726 without. It does not close the gap to full admission.

**Sensitivity to arrival volume (3 seeds each).** The effect persists at A = 1000 and A = 4000, and it shrinks as A grows. This confirms the data-limited regime.

| A | alpha | d | L_D | acc | macro-F1 |
|---|---|---|---|---|---|
| 1000.000 | 0.100 | 0.000 | 1.000 | 0.609 | 0.418 |
| 1000.000 | 0.100 | 0.000 | 4.000 | 0.618 | 0.457 |
| 1000.000 | 0.250 | 0.000 | 1.000 | 0.631 | 0.428 |
| 1000.000 | 0.250 | 0.000 | 4.000 | 0.721 | 0.593 |
| 1000.000 | 0.250 | 2.000 | 1.000 | 0.446 | 0.315 |
| 1000.000 | 0.500 | 0.000 | 1.000 | 0.730 | 0.522 |
| 1000.000 | 0.500 | 0.000 | 4.000 | 0.770 | 0.665 |
| 1000.000 | 1.000 | 0.000 | 1.000 | 0.822 | 0.647 |
| 1000.000 | 1.000 | 0.000 | 4.000 | 0.828 | 0.728 |
| 1000.000 | 1.000 | 1.000 | 1.000 | 0.684 | 0.533 |
| 1000.000 | 1.000 | 2.000 | 1.000 | 0.560 | 0.442 |
| 1000.000 | 1.000 | 4.000 | 1.000 | 0.379 | 0.291 |
| 4000.000 | 0.100 | 0.000 | 1.000 | 0.700 | 0.496 |
| 4000.000 | 0.100 | 0.000 | 4.000 | 0.751 | 0.634 |
| 4000.000 | 0.250 | 0.000 | 1.000 | 0.794 | 0.593 |
| 4000.000 | 0.250 | 0.000 | 4.000 | 0.823 | 0.712 |
| 4000.000 | 0.250 | 2.000 | 1.000 | 0.547 | 0.417 |
| 4000.000 | 0.500 | 0.000 | 1.000 | 0.861 | 0.709 |
| 4000.000 | 0.500 | 0.000 | 4.000 | 0.866 | 0.758 |
| 4000.000 | 1.000 | 0.000 | 1.000 | 0.906 | 0.793 |
| 4000.000 | 1.000 | 0.000 | 4.000 | 0.910 | 0.796 |
| 4000.000 | 1.000 | 1.000 | 1.000 | 0.784 | 0.676 |
| 4000.000 | 1.000 | 2.000 | 1.000 | 0.657 | 0.557 |
| 4000.000 | 1.000 | 4.000 | 1.000 | 0.443 | 0.357 |

**Training cost per sample on this CPU** (`bench_cost.py`, `train_cost.csv`). Each figure covers forward, backward and the SGD step, single thread, 5 reps × 20k samples.
- batch 16: 8.20 µs/sample (min 7.80, max 8.91); inference 0.235 µs/sample
- batch 32: 4.07 µs/sample (min 3.99, max 4.17); inference 0.261 µs/sample
- batch 128: 1.48 µs/sample (min 1.42, max 1.50); inference 0.224 µs/sample

The in-loop cost in `fl_*_cost.csv` (6–17 µs/sample) includes the Python overhead of small client batches.

## 4. Accuracy model for the simulator (`fit_acc.py` → `acc_drift_fit.csv`; `fit_acc_agg.py` → `acc_drift_fit_aggregate.csv`)
**State.** D_eff(t) = γ_D·(1 − ω·1[drift at t])·D_eff(t−1) + new(t).
- new(t) counts distinct samples admitted and trained for the first time in round t whose source window is in the current phase. Data delayed across a drift boundary count as 0.
- M1 is the literal D_eff(t) = γ_D·D_eff(t−1) + new(t), with all new samples and no reset.

**Links.**
- EXP: acc = a − (a − a0)·exp(−D/κ).
- HILL: acc = a0 + (a − a0)·D^h/(D^h + κ^h).

**Models.**
- M1: EXP, drift-agnostic.
- M2: EXP, matched and reset.
- M3: HILL, matched and reset.
- M4: M3 with a phase-specific κ_p.

**Fitting.**
- Fitted on A=2000, either on seeds 0 and 1 ('seed') or on seed-averaged curves ('mean').
- Out-of-sample tests: seed 2; A = 1000 and 4000; leave-one-gate-config-out (LOCO).

**Recommended: M3 (mean target).**
- Accuracy: a = 1.000, a0 = 0.092, γ_D = 1.0000, ω = 0.987, h = 0.594, κ = 585 samples (total over 20 clients).
- Macro-F1: a = 0.879, a0 = 0.194, γ_D = 1.0000, ω = 1.000, h = 0.983, κ = 1923.
- Phase-specific κ_p (M4, accuracy): scanning 417, dos 783, injection 525, ddos 677, password 370, xss 531, backdoor 159.

**Per-round fit**

| metric | model | n_params | R2_train | R2_oos_seed2_A2000 | RMSE_oos_seed2_A2000 | R2_oos_A1000 | R2_oos_A4000 |
|---|---|---|---|---|---|---|---|
| acc_cur | M1 | 4.000 | 0.088 | 0.083 | 0.275 | 0.039 | 0.063 |
| acc_cur | M2 | 5.000 | 0.329 | 0.375 | 0.227 | 0.264 | 0.384 |
| acc_cur | M3 | 6.000 | 0.349 | 0.392 | 0.224 | 0.284 | 0.414 |
| acc_cur | M4 | 12.000 | 0.382 | 0.412 | 0.220 | 0.303 | 0.450 |
| f1_cur | M1 | 4.000 | 0.079 | 0.060 | 0.298 | 0.031 | 0.038 |
| f1_cur | M2 | 5.000 | 0.351 | 0.380 | 0.242 | 0.279 | 0.364 |
| f1_cur | M3 | 6.000 | 0.353 | 0.379 | 0.242 | 0.286 | 0.378 |
| f1_cur | M4 | 12.000 | 0.396 | 0.424 | 0.233 | 0.323 | 0.440 |
| acc_cur | noise_ceiling(seed01mean->seed2) | – | – | 0.767 | – | – | – |
| f1_cur | noise_ceiling(seed01mean->seed2) | – | – | 0.695 | – | – | – |

**Seed-averaged fits**

| metric | model | a | a0 | gamma_D | omega | h | kappa | R2_train | R2_LOCO_A2000 | R2_oos_A1000 | R2_oos_A4000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acc_cur | M1 | 0.722 | 0.018 | 0.597 | – | – | 230.129 | 0.102 | 0.006 | 0.043 | 0.085 |
| acc_cur | M2 | 0.864 | 0.348 | 1.000 | 1.000 | – | 1701.425 | 0.390 | 0.352 | 0.309 | 0.426 |
| acc_cur | M3 | 1.000 | 0.092 | 1.000 | 0.987 | 0.594 | 584.946 | 0.411 | 0.381 | 0.330 | 0.456 |
| acc_cur | M4 | 1.000 | 0.028 | 1.000 | 0.985 | 0.569 | – | 0.443 | 0.404 | 0.353 | 0.497 |
| f1_cur | M1 | 0.606 | 0.129 | 0.702 | – | – | 666.277 | 0.090 | -0.015 | 0.040 | 0.053 |
| f1_cur | M2 | 0.768 | 0.216 | 1.000 | 1.000 | – | 2288.618 | 0.425 | 0.393 | 0.347 | 0.411 |
| f1_cur | M3 | 0.879 | 0.194 | 1.000 | 1.000 | 0.983 | 1923.499 | 0.426 | 0.385 | 0.354 | 0.424 |
| f1_cur | M4 | 1.000 | 0.205 | 1.000 | 0.998 | 0.832 | – | 0.478 | 0.439 | 0.401 | 0.491 |

**Aggregated levels** (what a time-averaged objective uses; parameters from A=2000; 'oos' = A=1000/4000)

| metric | model | R2_config_A2000 | R2_config_oosA1000_4000 | MAE_config_oosA1000_4000 | R2_config_k_oosA1000_4000 | R2_config_phase_oosA1000_4000 |
|---|---|---|---|---|---|---|
| acc_cur | M1 | 0.215 | 0.178 | 0.111 | 0.167 | 0.126 |
| acc_cur | M2 | 0.667 | 0.661 | 0.071 | 0.647 | 0.491 |
| acc_cur | M3 | 0.778 | 0.753 | 0.061 | 0.661 | 0.571 |
| acc_cur | M4 | 0.782 | 0.759 | 0.061 | 0.657 | 0.652 |
| f1_cur | M1 | 0.234 | 0.222 | 0.113 | 0.163 | 0.136 |
| f1_cur | M2 | 0.718 | 0.694 | 0.065 | 0.671 | 0.502 |
| f1_cur | M3 | 0.757 | 0.727 | 0.061 | 0.687 | 0.525 |
| f1_cur | M4 | 0.743 | 0.709 | 0.064 | 0.683 | 0.655 |

**Seed-noise ceiling.** Predicting seed 2 from the seed-0/1 mean curve of the same config gives R² = 0.767 for accuracy and 0.695 for macro-F1.

**Reading.**
- **The pure exponential-decay state (M1) is the wrong model under abrupt drift.** Its best γ_D is 0.60. Its R² is ≈ 0.1 per round and ≈ 0.2 per config.
- The matched-reset fits put γ_D ≈ 1 within a phase and ω ≈ 1 at drift. Useful volume does not decay inside a campaign and is almost fully lost when the campaign changes.
- Per-config time-mean accuracy is predicted with R² ≈ 0.75 and MAE ≈ 0.06 out of sample.
- Per-round R² stays at ≈ 0.4, against the ≈ 0.77 ceiling. The gap is round-specific difficulty that is shared across seeds, coming from sub-campaigns inside a phase.
- Recommendation: use the measured per-round curves for trace-driven runs, and M3 as the analytic surrogate.

## 5. Arrival traces (`build_traces.py` → `arrival_traces.parquet`, `arrival_trace_summary.csv`)
**Format.** Long format: `source, kind, session, t_epoch, count`, with 1 s bins.
- A source is split into sessions at idle gaps > 60 s. Zeros are kept inside sessions only. Total: 6,000,810 rows.

**Sources.**
- 7 telemetry devices. One record is one IoT report, which maps to one ledger transaction.
- Aggregate normal-traffic flows (`net_normal_all`).
- The top-8 normal-traffic `src_ip`s.
- Aggregate attack flows (`net_attack_all`).
- Telemetry rows with unparseable timestamps were dropped: Garage_Door 21,335 (3.6%) and Thermostat 4,621 (1.0%).

| source | events | sessions | in_session_s | mean_rate | peak_1s | peak_to_mean | p99_to_mean | frac_zero_bins | IDC_1s | IDC_10s | IDC_60s | CV2_1s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| telemetry:Fridge | 587076 | 52 | 513772 | 1.143 | 568 | 497.078 | 4.376 | 0.658 | 69.322 | 653.049 | 3739.426 | 60.666 |
| telemetry:GPS_Tracker | 595686 | 74 | 544885 | 1.093 | 546 | 499.436 | 4.574 | 0.638 | 68.081 | 643.491 | 3683.879 | 62.275 |
| telemetry:Garage_Door | 570111 | 78 | 511764 | 1.114 | 568 | 509.869 | 4.488 | 0.672 | 71.369 | 672.775 | 3854.022 | 64.065 |
| telemetry:Modbus | 287194 | 49 | 499795 | 0.575 | 11132 | 19372.682 | 3.481 | 0.579 | 865.043 | 878.012 | 1815.115 | 1505.408 |
| telemetry:Motion_Light | 452262 | 51 | 504818 | 0.896 | 582 | 649.632 | 4.465 | 0.605 | 54.699 | 521.997 | 2996.225 | 61.055 |
| telemetry:Thermostat | 437607 | 33 | 434379 | 1.007 | 582 | 577.707 | 3.970 | 0.545 | 56.347 | 538.662 | 3093.252 | 55.932 |
| telemetry:Weather | 650242 | 81 | 544031 | 1.195 | 566 | 473.549 | 5.020 | 0.654 | 62.746 | 590.221 | 3376.370 | 52.497 |
| net_normal_all | 796380 | 170 | 458839 | 1.736 | 3949 | 2275.239 | 10.371 | 0.568 | 152.492 | 1110.975 | 2288.808 | 87.859 |
| net_src:192.168.1.195 | 160347 | 808 | 262535 | 0.611 | 3947 | 6462.395 | 16.373 | 0.869 | 554.793 | 3896.238 | 6280.581 | 908.358 |
| net_src:192.168.1.190 | 157579 | 744 | 326231 | 0.483 | 275 | 569.324 | 16.562 | 0.838 | 25.378 | 145.909 | 660.889 | 52.540 |
| net_src:192.168.1.152 | 136892 | 158 | 203160 | 0.674 | 546 | 810.313 | 8.905 | 0.607 | 14.074 | 29.746 | 85.202 | 20.887 |
| net_src:192.168.1.79 | 85933 | 142 | 165092 | 0.521 | 241 | 463.002 | 7.685 | 0.707 | 33.620 | 60.543 | 67.865 | 64.590 |
| net_src:192.168.1.180 | 51406 | 760 | 166925 | 0.308 | 1168 | 3792.717 | 19.483 | 0.907 | 63.049 | 199.459 | 378.688 | 204.732 |
| net_src:192.168.1.193 | 41503 | 1603 | 179489 | 0.231 | 1404 | 6071.912 | 17.299 | 0.882 | 88.299 | 216.065 | 318.208 | 381.871 |
| net_src:127.0.0.1 | 28151 | 10 | 142666 | 0.197 | 7 | 35.475 | 5.068 | 0.807 | 0.860 | 0.346 | 0.392 | 4.357 |
| net_src:192.168.1.1 | 20464 | 588 | 244189 | 0.084 | 53 | 632.429 | 11.933 | 0.948 | 7.293 | 22.049 | 20.509 | 87.023 |
| net_attack_all | 21542641 | 72 | 298240 | 72.233 | 13861 | 191.894 | 13.457 | 0.061 | 680.013 | 5685.256 | 28652.688 | 9.414 |

**Burstiness.**
- In steady sessions, telemetry is fixed-rate polling: steps of 0.2 → 0.4 reports/s (`fig_arrival_traces.png`).
- The extreme peak/mean (≈ 500) and IDC come from on/off sessions and rare logger dump bursts. For Fridge, the 1,466 one-second bins with > 50 records hold 37.7% of all records. Without them, the 1 s IDC is 3.2.
- Treat these bursts as batch uploads (a gateway flushing its backlog). Use p99/mean (≈ 3.5–5) as the robust burst factor.
- Normal network traffic is bursty at all scales (IDC_1s 7–555 per source).

**Rescaling to load ρ**, for a pool with verification capacity μ (tx/s):
1. Aggregate counts to the slot length Δ, giving c_Δ(t).
2. Set λ(t) = ρ·μ·c_Δ(t)/mean(c_Δ).
   - This preserves peak/mean and CV².
   - IDC scales with the multiplier s = ρ·μ·Δ/mean(c_Δ). After rescaling, report CV² or peak/mean instead of IDC.
3. For N devices, superpose N traces drawn from the 7 telemetry devices (or the network sources), each with a uniformly random session and offset. Then apply step 2.
   - Superposition reduces CV² roughly as 1/N for independent sources.
   - The testbed's devices poll partly in sync (the Weather and Modbus steps coincide in the figure), so the random offsets are needed.
4. Optionally clip flush seconds at the per-source p99 to separate a "burst" scenario from a "smooth" one.

## 6. Deviations and caveats
- Edge-IIoTset could not be downloaded because the sandbox denylists path-style GCS. TON_IoT, the second dataset named in the task, was used instead.
- The 22.3M flows were subsampled to 335,753, with a 50/50 normal/attack rebalance per phase. MITM has no phase of its own, and ransomware falls in the XSS window.
- Non-IID is by attack type (Dirichlet label skew), not by physical device. IPs are excluded from the features.
- The learning rate was tuned on seed 0 (A=2000) and then fixed.
- Only 3 seeds were run, so the standard deviations are coarse.
- Absolute times were measured on a shared machine.
