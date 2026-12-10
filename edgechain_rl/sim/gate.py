"""Admission gate (R5, C7, C14): only data from transactions that are both verified AND finalized may be used for training.

The only path for a sample to enter store D_i is ``admit`` (called when a tx is finalized on the shard). An admitted sample expires
after L_D slots. Invariant: for every client, total samples trained <= total samples admitted.
There is no admission threshold: every finalized tx is accepted (this avoids the "threshold < block size" bug).
"""
from __future__ import annotations

import numpy as np

from .queues import AgeQueue


class AdmissionGate:
    def __init__(self, I: int, L_D: int, client_of_source: np.ndarray, kappa: int):
        self.D = AgeQueue(I, L_D)
        self.client_of = np.asarray(client_of_source)
        self.kappa = kappa
        self.I = I
        self.admitted_cum = np.zeros(I, dtype=np.int64)
        self.trained_cum = np.zeros(I, dtype=np.int64)
        self.expired_cum = np.zeros(I, dtype=np.int64)

    def admit(self, finalized_per_source: np.ndarray) -> np.ndarray:
        """Admit kappa samples for each finalized tx of source z -> client i(z). Returns admitted samples per client."""
        per_client = np.bincount(self.client_of, weights=finalized_per_source, minlength=self.I).astype(np.int64)
        per_client *= self.kappa
        self.D.add(per_client)
        self.admitted_cum += per_client
        return per_client

    def train(self, caps: np.ndarray):
        """Train at most caps[i] oldest samples of client i. Returns (U per client, total age*sample count)."""
        taken = self.D.take_per_owner(np.floor(caps).astype(np.int64))
        U = taken.sum(axis=1)
        self.trained_cum += U
        age_sum = float((taken * (np.arange(self.D.L) + 1)).sum())
        assert np.all(self.trained_cum <= self.admitted_cum), "gate violation: trained > admitted"
        return U, age_sum

    def expire(self) -> np.ndarray:
        x = self.D.age_step()
        self.expired_cum += x
        return x

    def available(self) -> np.ndarray:
        return self.D.totals()
