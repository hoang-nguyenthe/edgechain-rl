"""System configuration (R15): dataclasses + default values per spec Section 2.

Unit conventions
--------------
* Time: slot length ``time.delta`` seconds (default 1 s).
* CPU: node capacity ``F_n`` measured in "core-seconds/second" of an edge core; an edge core has speed
  ``nodes.core_speed`` (sigma) relative to the Apple M1 Pro core used to measure cost (pqc_benchmark.csv,
  train_cost.csv, hash_cost.csv). Cost measured in microseconds on the M1 core is divided by sigma.
* Bandwidth: Mb/s.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TimeCfg:
    delta: float = 1.0          # Delta: slot length (s)
    T_R: int = 20               # number of slots per FL round
    n_up: int = 2               # number of upload window slots before deadline t_dl
    T_agg: int = 1              # number of aggregation slots (AGG)
    T_c: int = 1                # number of slots to write FL sidechain
    T_E: int = 200               # epoch length (slots) for slow decisions: consensus committee rotation
    horizon: int = 600          # simulation horizon (slots)


@dataclass
class NodesCfg:
    N: int = 40                                    # number of edge nodes (fixed)
    F_levels: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    F_probs: List[float] = field(default_factory=lambda: [0.4, 0.4, 0.2])
    core_speed: float = 0.125                      # sigma: edge core speed / M1 core speed (Cortex-A53/A72 ~ 1/8)
    R_node_mbps: float = 20.0                      # max uplink of a node (PBFT leader limit)
    verify_elig_prob: float = 0.85                 # probability a node is eligible to verify a shard (E^V)
    train_sites: int = 2                           # how many clients' data each node accesses (E^L)
    agg_min_F: float = 1.0                         # node needs F_n >= this value to be eligible for AGG (E^A)
    switch_lock: int = 1                           # h: number of lock slots when switching role (C3)
    topology_seed: int = 7                         # seed for generating node pool (fixed across runs)


@dataclass
class ChainCfg:
    K: int = 4                  # number of IoT sidechain shards
    m: int = 4                  # PBFT committee size per shard (C15: m >= 3f+1, f >= 1)
    m_fl: int = 4               # FL sidechain committee size
    block_size: int = 200       # b: max number of tx per block
    tau_lat: float = 0.01       # latency of one PBFT message phase (s)
    vote_header_bytes: int = 100
    record_bytes: int = 232     # size of an update record on the FL chain (excluding signature)
    scheme: str = "ML-DSA-44"   # signature: ML-DSA-44/65/87, Falcon-512/1024, SLH-DSA-*, ECDSA-P256, Ed25519
    sample_bytes: int = 1024    # size of an IoT sample used to check batch hash
    L_max: int = 10             # tx TTL (slots, from creation time) (C14)
    committee_policy: str = "vrf"   # "vrf" (verifiable random hash) | "low_cpu" (extension R21)
    merkle: bool = True         # compute real Merkle root per block (disable for faster training)


@dataclass
class BandwidthCfg:
    W_mbps: float = 100.0       # total shared uplink bandwidth W
    omega_U_ref: float = 0.05   # nominal ratio for FL upload (used to compute nominal load)


@dataclass
class HotShardCfg:
    enabled: bool = False
    mult: float = 3.0           # arrival rate multiplier of the hot shard
    period: int = 100           # change hot shard every `period` slots (random, seeded)


@dataclass
class WorkloadCfg:
    Z: int = 24                 # number of IoT sources
    I: int = 8                  # number of FL clients
    kappa: int = 32             # kappa: number of samples per tx
    process: str = "poisson"    # poisson | mmpp | trace
    load: float = 0.7           # rho: load relative to nominal capacity theta_nom
    rate_tx: Optional[float] = None   # if set: absolute rate (tx/s), ignores load
    mmpp_on: float = 2.5        # MMPP 2-state: ON/OFF factor (then normalized to mean = 1)
    mmpp_off: float = 0.4
    mmpp_p_on_off: float = 0.05
    mmpp_p_off_on: float = 0.05
    trace_path: str = "data/ton_iot_network_1s.parquet"
    trace_smooth: int = 5       # moving average window (s) when replaying trace
    trace_cap: float = 6.0      # upper bound on intensity factor
    hot: HotShardCfg = field(default_factory=HotShardCfg)


@dataclass
class InferenceCfg:
    rate: float = 60.0          # total inference request rate (req/s)
    high_frac: float = 0.3      # fraction of high-priority requests
    process: str = "poisson"    # poisson | burst (burst of high-priority class)
    burst_mult: float = 6.0     # high-class multiplier during burst
    burst_p_start: float = 0.02
    burst_p_end: float = 0.15
    c_I_ms: float = 12.0        # CPU per request (ms on M1 core) -- assumption
    b_I_mbit: float = 0.25      # data in/out per request (Mb) -- assumption
    deadline_high: int = 1      # d^high (slots)
    deadline_low: int = 3       # d^low (slots)


@dataclass
class FLCfg:
    local_epochs: int = 4       # E
    train_batch: int = 16       # train_cost.csv row used for c^L
    m_min: int = 16000          # minimum number of samples per client per round (C9)
    M_min: int = 4              # minimum number of clients for a valid round (C11)
    L_D: int = 20               # TTL of admitted samples (slots) (C14)
    model_params: int = 7018    # MLP 71-64-32-10 (TON_IoT)
    c_agg_ms: float = 20.0      # CPU to aggregate one update (ms on M1 core) -- assumption
    drift_every: int = 8        # number of rounds per drift phase (TON_IoT: 8 rounds/phase)
    acc_ref_samples: float = 3000.0  # number of "fit units" samples corresponding to full admission at nominal load


@dataclass
class RewardCfg:
    w_V: float = 1.0            # per sample finalized (kappa*G)
    w_L: float = 1.0            # per sample trained
    w_I_high: float = 1200.0    # per high-priority request served on time
    w_I_low: float = 200.0
    w_U: float = 16000.0        # per client that completes round and writes to FL chain
    lam_X: float = 0.5          # per expired sample (expired tx counts kappa samples)
    lam_I_high: float = 1200.0  # per high-priority request missing deadline
    lam_I_low: float = 100.0
    lam_R: float = 16000.0      # per client that joins but does not complete the round
    eta: float = 1000.0         # per node role switch
    u_scale: Optional[float] = None  # normalization factor r = u/u_scale (None: auto-computed)


@dataclass
class RLCfg:
    cpu_levels: int = 6                      # number of CPU weight levels per type (0..cpu_levels-1)
    bw_U_levels: List[float] = field(default_factory=lambda: [0.0, 0.05, 0.15])
    bw_I_levels: List[float] = field(default_factory=lambda: [0.05, 0.1, 0.2, 0.35, 0.5])
    obs_clip: float = 10.0
    K_max: int = 8                           # state vector padding by max number of shards
    hold_action: bool = True                 # add a "hold previous slot's CPU ratio" dimension (loop 4)
    obs_trend: bool = True                   # multi-timescale trend feature (loop 6)
    shaping: bool = True                     # potential-based shaping for round reward (training only)
    action_mode: str = "absolute"            # "absolute": weight levels; "residual": multiplier around nominal
                                             # allocation (same config info FIXED uses) -- loop 5


@dataclass
class Config:
    name: str = "default"
    seed: int = 0
    time: TimeCfg = field(default_factory=TimeCfg)
    nodes: NodesCfg = field(default_factory=NodesCfg)
    chain: ChainCfg = field(default_factory=ChainCfg)
    bandwidth: BandwidthCfg = field(default_factory=BandwidthCfg)
    workload: WorkloadCfg = field(default_factory=WorkloadCfg)
    inference: InferenceCfg = field(default_factory=InferenceCfg)
    fl: FLCfg = field(default_factory=FLCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    rl: RLCfg = field(default_factory=RLCfg)

    # ------------------------------------------------------------------ validation
    def validate(self) -> "Config":
        """Check configuration constraints; raise ValueError if invalid."""
        t, n, c, w, f = self.time, self.nodes, self.chain, self.workload, self.fl
        if t.delta <= 0 or t.horizon <= 0:
            raise ValueError("delta and horizon must be positive")
        if t.n_up < 1 or t.T_agg < 1 or t.T_c < 1:
            raise ValueError("n_up, T_agg, T_c must be >= 1")
        if t.T_R <= t.n_up + t.T_agg + t.T_c:
            raise ValueError("T_R must be greater than n_up + T_agg + T_c (need at least 1 training slot)")
        if len(n.F_levels) != len(n.F_probs) or abs(sum(n.F_probs) - 1) > 1e-9:
            raise ValueError("F_levels/F_probs invalid")
        for name, mm in (("m", c.m), ("m_fl", c.m_fl)):
            f_byz = (mm - 1) // 3
            if f_byz < 1 or mm < 3 * f_byz + 1:     # C15: m >= 3f + 1 with f >= 1
                raise ValueError(f"C15: committee {name}={mm} must be >= 4 (3f+1, f>=1)")
        if c.K < 1 or c.K > self.rl.K_max:
            raise ValueError(f"K must be within [1, {self.rl.K_max}]")
        if c.K * c.m + c.m_fl >= n.N:
            raise ValueError("C15: consensus committees occupy the entire node pool")
        if w.Z < w.I or w.Z < c.K:
            raise ValueError("need Z >= I and Z >= K")
        if w.process not in ("poisson", "mmpp", "trace"):
            raise ValueError(f"workload.process invalid: {w.process}")
        if self.inference.process not in ("poisson", "burst"):
            raise ValueError("inference.process invalid")
        if c.committee_policy not in ("vrf", "low_cpu"):
            raise ValueError("committee_policy invalid")
        if f.M_min < 1 or f.M_min > w.I:
            raise ValueError("M_min must be within [1, I]")
        if min(self.rl.bw_I_levels) <= 0 or max(self.rl.bw_U_levels) + max(self.rl.bw_I_levels) >= 1:
            raise ValueError("bandwidth levels must leave room for consensus")
        if self.rl.action_mode not in ("absolute", "residual"):
            raise ValueError("rl.action_mode must be absolute or residual")
        if n.switch_lock < 0:
            raise ValueError("switch_lock >= 0")
        return self
