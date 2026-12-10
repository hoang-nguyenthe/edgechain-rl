"""Cổng admission (R5, C7, C14): chỉ dữ liệu của tx đã verify VÀ finalize mới được train.

Đường duy nhất để mẫu vào kho D_i là ``admit`` (gọi khi tx được finalize trên shard). Mẫu đã admit hết hạn
sau L_D slot. Bất biến: với mọi client, tổng mẫu đã train ≤ tổng mẫu đã admit.
Không có ngưỡng admission nào: mọi tx đã finalize đều được nhận (tránh lỗi "ngưỡng < kích thước block").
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
        """Nhận κ mẫu cho mỗi tx đã finalize của nguồn z → client i(z). Trả về mẫu admit theo client."""
        per_client = np.bincount(self.client_of, weights=finalized_per_source, minlength=self.I).astype(np.int64)
        per_client *= self.kappa
        self.D.add(per_client)
        self.admitted_cum += per_client
        return per_client

    def train(self, caps: np.ndarray):
        """Train tối đa caps[i] mẫu cũ nhất của client i. Trả về (U theo client, tổng tuổi·số mẫu)."""
        taken = self.D.take_per_owner(np.floor(caps).astype(np.int64))
        U = taken.sum(axis=1)
        self.trained_cum += U
        age_sum = float((taken * (np.arange(self.D.L) + 1)).sum())
        assert np.all(self.trained_cum <= self.admitted_cum), "vi phạm cổng: trained > admitted"
        return U, age_sum

    def expire(self) -> np.ndarray:
        x = self.D.age_step()
        self.expired_cum += x
        return x

    def available(self) -> np.ndarray:
        return self.D.totals()
