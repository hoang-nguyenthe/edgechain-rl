"""Pool node biên (R1, R6): năng lực dị thể, eligibility, ủy ban consensus theo epoch (C15, R21)."""
from __future__ import annotations

import hashlib

import numpy as np


def vrf_score(seed: int, epoch: int, node: int) -> int:
    """Điểm giả-VRF: băm SHA-256 công khai của (seed, epoch, node) — ai cũng kiểm chứng được thứ tự chọn."""
    return int.from_bytes(hashlib.sha256(f"vrf|{seed}|{epoch}|{node}".encode()).digest()[:8], "big")


class NodePool:
    """N node cố định. ``F[n]``: lõi-biên; ``elig_V[n,s]``, ``elig_L[n,i]``, ``elig_A[n]``: eligibility (C2).
    ``committee[n]``: −1 nếu là node làm việc, k ∈ [0,K) nếu thuộc ủy ban shard k, K nếu thuộc ủy ban FL."""

    def __init__(self, cfg):
        nc = cfg.nodes
        self.cfg = cfg
        self.N = nc.N
        self.K = cfg.chain.K
        self.I = cfg.workload.I
        rng = np.random.default_rng(nc.topology_seed)
        counts = np.floor(np.asarray(nc.F_probs) * self.N).astype(int)
        counts[0] += self.N - counts.sum()
        F = np.repeat(np.asarray(nc.F_levels, dtype=float), counts)
        self.F = F[rng.permutation(self.N)]
        self.elig_V = rng.random((self.N, self.K)) < nc.verify_elig_prob
        for n in range(self.N):                      # mỗi node verify được ít nhất 1 shard
            if not self.elig_V[n].any():
                self.elig_V[n, rng.integers(self.K)] = True
        self.elig_L = np.zeros((self.N, self.I), dtype=bool)
        for n in range(self.N):                      # node n truy cập dữ liệu của train_sites client liên tiếp
            for j in range(nc.train_sites):
                self.elig_L[n, (n + j) % self.I] = True
        self.elig_A = self.F >= nc.agg_min_F
        self.committee = np.full(self.N, -1, dtype=np.int64)
        self.epoch = -1

    # ------------------------------------------------------------------ ủy ban consensus
    def select_committees(self, epoch: int, seed: int) -> np.ndarray:
        """Chọn ủy ban rời nhau cho K shard + FL chain. Trả về mảng committee mới."""
        c = self.cfg.chain
        order = sorted(range(self.N), key=lambda n: vrf_score(seed, epoch, n))
        if c.committee_policy == "low_cpu":          # mở rộng: dùng node yếu cho consensus, giữ node mạnh làm việc
            order = sorted(order, key=lambda n: self.F[n])
        com = np.full(self.N, -1, dtype=np.int64)
        pos = 0
        for k in range(self.K):
            for n in order[pos:pos + c.m]:
                com[n] = k
            pos += c.m
        for n in order[pos:pos + c.m_fl]:
            com[n] = self.K
        self.committee = com
        self.epoch = epoch
        return com

    def workers(self) -> np.ndarray:
        return np.nonzero(self.committee < 0)[0]

    def committee_members(self, k: int) -> np.ndarray:
        return np.nonzero(self.committee == k)[0]

    def committee_Fc(self, k: int) -> float:
        """Năng lực node chậm nhất trong ủy ban (giới hạn thời gian kiểm chữ ký phiếu)."""
        mem = self.committee_members(k)
        return float(self.F[mem].min()) if len(mem) else 0.0
