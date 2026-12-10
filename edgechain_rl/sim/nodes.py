"""Edge node pool (R1, R6): heterogeneous capability, eligibility, consensus committee per epoch (C15, R21)."""
from __future__ import annotations

import hashlib

import numpy as np


def vrf_score(seed: int, epoch: int, node: int) -> int:
    """Pseudo-VRF score: public SHA-256 hash of (seed, epoch, node) -- anyone can verify the selection order."""
    return int.from_bytes(hashlib.sha256(f"vrf|{seed}|{epoch}|{node}".encode()).digest()[:8], "big")


class NodePool:
    """N fixed nodes. ``F[n]``: core-edge; ``elig_V[n,s]``, ``elig_L[n,i]``, ``elig_A[n]``: eligibility (C2).
    ``committee[n]``: -1 if the node is a worker node, k in [0,K) if it belongs to shard committee k, K if it belongs to the FL committee."""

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
        for n in range(self.N):                      # each node can verify at least 1 shard
            if not self.elig_V[n].any():
                self.elig_V[n, rng.integers(self.K)] = True
        self.elig_L = np.zeros((self.N, self.I), dtype=bool)
        for n in range(self.N):                      # node n accesses data of train_sites consecutive clients
            for j in range(nc.train_sites):
                self.elig_L[n, (n + j) % self.I] = True
        self.elig_A = self.F >= nc.agg_min_F
        self.committee = np.full(self.N, -1, dtype=np.int64)
        self.epoch = -1

    # ------------------------------------------------------------------ consensus committee
    def select_committees(self, epoch: int, seed: int) -> np.ndarray:
        """Select disjoint committees for K shards + FL chain. Return the new committee array."""
        c = self.cfg.chain
        order = sorted(range(self.N), key=lambda n: vrf_score(seed, epoch, n))
        if c.committee_policy == "low_cpu":          # extension: use weak nodes for consensus, keep strong nodes as workers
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
        """Capability of the slowest node in the committee (limits signature verification time)."""
        mem = self.committee_members(k)
        return float(self.F[mem].min()) if len(mem) else 0.0
