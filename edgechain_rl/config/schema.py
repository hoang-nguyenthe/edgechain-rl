"""Cấu hình hệ thống (R15): dataclass + giá trị mặc định theo đặc tả §2.

Đơn vị quy ước
--------------
* Thời gian: slot dài ``time.delta`` giây (mặc định 1 s).
* CPU: năng lực node ``F_n`` tính bằng "lõi-giây/giây" của một lõi biên; một lõi biên có tốc độ
  ``nodes.core_speed`` (σ) so với lõi Apple M1 Pro dùng để đo chi phí (pqc_benchmark.csv,
  train_cost.csv, hash_cost.csv). Chi phí đo theo micro-giây trên lõi M1 được chia cho σ.
* Băng thông: Mb/s.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TimeCfg:
    delta: float = 1.0          # Δ: độ dài slot (s)
    T_R: int = 20               # số slot mỗi round FL
    n_up: int = 2               # số slot cửa sổ upload trước hạn t_dl
    T_agg: int = 1              # số slot tổng hợp (AGG)
    T_c: int = 1                # số slot ghi FL sidechain
    T_E: int = 200              # độ dài epoch (slot) cho quyết định chậm: xoay ủy ban consensus
    horizon: int = 600          # chân trời mô phỏng (slot)


@dataclass
class NodesCfg:
    N: int = 40                                    # số node biên (cố định)
    F_levels: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    F_probs: List[float] = field(default_factory=lambda: [0.4, 0.4, 0.2])
    core_speed: float = 0.125                      # σ: tốc độ lõi biên / lõi M1 (Cortex-A53/A72 ~ 1/8)
    R_node_mbps: float = 20.0                      # uplink tối đa của một node (giới hạn leader PBFT)
    verify_elig_prob: float = 0.85                 # xác suất node được phép verify một shard (E^V)
    train_sites: int = 2                           # mỗi node truy cập dữ liệu của bao nhiêu client (E^L)
    agg_min_F: float = 1.0                         # node có F_n >= giá trị này mới được AGG (E^A)
    switch_lock: int = 1                           # h: số slot khóa khi đổi vai trò (C3)
    topology_seed: int = 7                         # seed sinh pool node (cố định giữa các lần chạy)


@dataclass
class ChainCfg:
    K: int = 4                  # số shard IoT sidechain
    m: int = 4                  # kích thước ủy ban PBFT mỗi shard (C15: m >= 3f+1, f >= 1)
    m_fl: int = 4               # kích thước ủy ban FL sidechain
    block_size: int = 200       # b: số tx tối đa mỗi block
    tau_lat: float = 0.01       # độ trễ một pha thông điệp PBFT (s)
    vote_header_bytes: int = 100
    record_bytes: int = 232     # kích thước bản ghi update trên FL chain (không gồm chữ ký)
    scheme: str = "ML-DSA-44"   # chữ ký: ML-DSA-44/65/87, Falcon-512/1024, SLH-DSA-*, ECDSA-P256, Ed25519
    sample_bytes: int = 1024    # kích thước một mẫu IoT dùng để kiểm băm lô
    L_max: int = 10             # TTL của tx (slot, tính từ lúc sinh) (C14)
    committee_policy: str = "vrf"   # "vrf" (băm ngẫu nhiên kiểm chứng được) | "low_cpu" (mở rộng R21)
    merkle: bool = True         # tính Merkle root thật cho mỗi block (tắt để huấn luyện nhanh hơn)


@dataclass
class BandwidthCfg:
    W_mbps: float = 100.0       # tổng băng thông uplink dùng chung W
    omega_U_ref: float = 0.05   # tỉ lệ danh định cho upload FL (dùng tính tải danh định)


@dataclass
class HotShardCfg:
    enabled: bool = False
    mult: float = 3.0           # hệ số nhân tốc độ đến của shard nóng
    period: int = 100           # cứ period slot đổi shard nóng (ngẫu nhiên theo seed)


@dataclass
class WorkloadCfg:
    Z: int = 24                 # số nguồn IoT
    I: int = 8                  # số client FL
    kappa: int = 32             # κ: số mẫu mỗi tx
    process: str = "poisson"    # poisson | mmpp | trace
    load: float = 0.7           # ρ: tải so với năng lực danh định θ_nom
    rate_tx: Optional[float] = None   # nếu đặt: tốc độ tuyệt đối (tx/s), bỏ qua load
    mmpp_on: float = 2.5        # MMPP 2 trạng thái: hệ số ON/OFF (sau đó chuẩn hóa trung bình = 1)
    mmpp_off: float = 0.4
    mmpp_p_on_off: float = 0.05
    mmpp_p_off_on: float = 0.05
    trace_path: str = "data/ton_iot_network_1s.parquet"
    trace_smooth: int = 5       # cửa sổ trung bình trượt (s) khi phát lại trace
    trace_cap: float = 6.0      # chặn trên hệ số cường độ
    hot: HotShardCfg = field(default_factory=HotShardCfg)


@dataclass
class InferenceCfg:
    rate: float = 60.0          # tổng tốc độ yêu cầu suy luận (req/s)
    high_frac: float = 0.3      # tỉ lệ yêu cầu ưu tiên cao
    process: str = "poisson"    # poisson | burst (bùng nổ lớp ưu tiên cao)
    burst_mult: float = 6.0     # hệ số nhân lớp cao khi bùng nổ
    burst_p_start: float = 0.02
    burst_p_end: float = 0.15
    c_I_ms: float = 12.0        # CPU cho một yêu cầu (ms lõi M1) — giả định
    b_I_mbit: float = 0.25      # dữ liệu vào/ra một yêu cầu (Mb) — giả định
    deadline_high: int = 1      # d^cao (slot)
    deadline_low: int = 3       # d^thấp (slot)


@dataclass
class FLCfg:
    local_epochs: int = 4       # E
    train_batch: int = 16       # dòng train_cost.csv dùng cho c^L
    m_min: int = 16000          # số mẫu tối thiểu mỗi client mỗi round (C9)
    M_min: int = 4              # số client tối thiểu để round hợp lệ (C11)
    L_D: int = 20               # TTL mẫu đã admit (slot) (C14)
    model_params: int = 7018    # MLP 71-64-32-10 (TON_IoT)
    c_agg_ms: float = 20.0      # CPU tổng hợp một update (ms lõi M1) — giả định
    drift_every: int = 8        # số round mỗi pha drift (TON_IoT: 8 round/pha)
    acc_ref_samples: float = 3000.0  # số mẫu "đơn vị fit" tương ứng admission đầy đủ ở tải danh định


@dataclass
class RewardCfg:
    w_V: float = 1.0            # mỗi mẫu được finalize (κ·G)
    w_L: float = 1.0            # mỗi mẫu được train
    w_I_high: float = 1200.0    # mỗi yêu cầu cao phục vụ đúng hạn
    w_I_low: float = 200.0
    w_U: float = 16000.0        # mỗi client hoàn thành round và ghi FL chain
    lam_X: float = 0.5          # mỗi mẫu hết hạn (tx hết hạn tính κ mẫu)
    lam_I_high: float = 1200.0  # mỗi yêu cầu cao trễ hạn
    lam_I_low: float = 100.0
    lam_R: float = 16000.0      # mỗi client tham gia nhưng không hoàn thành round
    eta: float = 1000.0         # mỗi lần node đổi vai trò
    u_scale: Optional[float] = None  # hệ số chuẩn hóa r = u/u_scale (None: tự tính)


@dataclass
class RLCfg:
    cpu_levels: int = 6                      # số mức trọng số CPU mỗi loại (0..cpu_levels-1)
    bw_U_levels: List[float] = field(default_factory=lambda: [0.0, 0.05, 0.15])
    bw_I_levels: List[float] = field(default_factory=lambda: [0.05, 0.1, 0.2, 0.35, 0.5])
    obs_clip: float = 10.0
    K_max: int = 8                           # đệm vector trạng thái theo số shard tối đa
    hold_action: bool = True                 # thêm chiều "giữ tỉ lệ CPU của slot trước" (vòng lặp 4)
    obs_trend: bool = True                   # đặc trưng xu hướng đa thang thời gian (vòng lặp 6)
    shaping: bool = True                     # shaping dựa trên thế năng cho thưởng round (chỉ khi huấn luyện)
    action_mode: str = "absolute"            # "absolute": mức trọng số; "residual": hệ số nhân quanh phân bổ
                                             # danh định (cùng thông tin cấu hình mà FIXED dùng) — vòng lặp 5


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

    # ------------------------------------------------------------------ kiểm tra hợp lệ
    def validate(self) -> "Config":
        """Kiểm tra các ràng buộc cấu hình; ném ValueError nếu sai."""
        t, n, c, w, f = self.time, self.nodes, self.chain, self.workload, self.fl
        if t.delta <= 0 or t.horizon <= 0:
            raise ValueError("delta và horizon phải dương")
        if t.n_up < 1 or t.T_agg < 1 or t.T_c < 1:
            raise ValueError("n_up, T_agg, T_c phải >= 1")
        if t.T_R <= t.n_up + t.T_agg + t.T_c:
            raise ValueError("T_R phải lớn hơn n_up + T_agg + T_c (cần ít nhất 1 slot train)")
        if len(n.F_levels) != len(n.F_probs) or abs(sum(n.F_probs) - 1) > 1e-9:
            raise ValueError("F_levels/F_probs không hợp lệ")
        for name, mm in (("m", c.m), ("m_fl", c.m_fl)):
            f_byz = (mm - 1) // 3
            if f_byz < 1 or mm < 3 * f_byz + 1:     # C15: m >= 3f + 1 với f >= 1
                raise ValueError(f"C15: ủy ban {name}={mm} phải >= 4 (3f+1, f>=1)")
        if c.K < 1 or c.K > self.rl.K_max:
            raise ValueError(f"K phải trong [1, {self.rl.K_max}]")
        if c.K * c.m + c.m_fl >= n.N:
            raise ValueError("C15: ủy ban consensus chiếm hết pool node")
        if w.Z < w.I or w.Z < c.K:
            raise ValueError("cần Z >= I và Z >= K")
        if w.process not in ("poisson", "mmpp", "trace"):
            raise ValueError(f"workload.process không hợp lệ: {w.process}")
        if self.inference.process not in ("poisson", "burst"):
            raise ValueError("inference.process không hợp lệ")
        if c.committee_policy not in ("vrf", "low_cpu"):
            raise ValueError("committee_policy không hợp lệ")
        if f.M_min < 1 or f.M_min > w.I:
            raise ValueError("M_min phải trong [1, I]")
        if min(self.rl.bw_I_levels) <= 0 or max(self.rl.bw_U_levels) + max(self.rl.bw_I_levels) >= 1:
            raise ValueError("mức băng thông phải để lại phần cho consensus")
        if self.rl.action_mode not in ("absolute", "residual"):
            raise ValueError("rl.action_mode phải là absolute hoặc residual")
        if n.switch_lock < 0:
            raise ValueError("switch_lock >= 0")
        return self
