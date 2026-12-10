"""Hàng đợi FIFO theo tuổi (C6, C14).

``AgeQueue`` lưu số phần tử theo (chủ sở hữu, tuổi) — chủ sở hữu là nguồn IoT, client hoặc lớp ưu tiên.
Tuổi a = số slot phần tử đã ở trong hệ thống. Mỗi slot: phục vụ (lấy phần tử cũ nhất trước) → ``age_step``
(phần tử tuổi L-1 hết hạn, còn lại tăng tuổi) → thêm phần tử mới tuổi 0. Phần tử vào ở slot t có đúng L slot
để được phục vụ (TTL = L).

Mỗi chủ sở hữu là FIFO nên các phần tử được lấy ra luôn có số thứ tự liên tiếp bắt đầu từ ``head`` —
dùng để ghi thân block dạng đoạn (z, seq_from, count).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def largest_remainder(weights: np.ndarray, total: int, cap: Optional[np.ndarray] = None) -> np.ndarray:
    """Chia số nguyên ``total`` theo tỉ lệ ``weights`` (phương pháp phần dư lớn nhất, hòa → chỉ số nhỏ).
    Nếu có ``cap`` thì mỗi phần không vượt cap (giả thiết sum(cap) >= total)."""
    w = np.asarray(weights, dtype=float)
    n = len(w)
    out = np.zeros(n, dtype=np.int64)
    if total <= 0 or n == 0:
        return out
    if w.sum() <= 0:
        w = np.ones(n) if cap is None else (np.asarray(cap) > 0).astype(float)
        if w.sum() <= 0:
            return out
    exact = w / w.sum() * total
    out = np.floor(exact).astype(np.int64)
    if cap is not None:
        out = np.minimum(out, cap)
    rem = int(total - out.sum())
    frac = exact - np.floor(exact)
    order = np.lexsort((np.arange(n), -frac))          # phần dư lớn trước, hòa → chỉ số nhỏ
    while rem > 0:
        progressed = False
        for i in order:
            if rem == 0:
                break
            if cap is not None and out[i] >= cap[i]:
                continue
            if w[i] <= 0 and cap is None:
                continue
            out[i] += 1
            rem -= 1
            progressed = True
        if not progressed:
            break
    return out


class AgeQueue:
    """Đếm phần tử theo (chủ sở hữu, tuổi), FIFO theo từng chủ sở hữu."""

    def __init__(self, n_owner: int, L: int):
        if L < 1:
            raise ValueError("L >= 1")
        self.L = L
        self.q = np.zeros((n_owner, L), dtype=np.int64)
        self.head = np.zeros(n_owner, dtype=np.int64)     # số thứ tự của phần tử cũ nhất còn trong hàng
        self.tail = np.zeros(n_owner, dtype=np.int64)     # số thứ tự sẽ cấp cho phần tử mới tiếp theo

    # ------------------------------------------------------------------ truy vấn
    def totals(self) -> np.ndarray:
        return self.q.sum(axis=1)

    def total(self) -> int:
        return int(self.q.sum())

    def oldest_age(self, owners: Optional[Sequence[int]] = None) -> int:
        """Tuổi phần tử cũ nhất (−1 nếu rỗng)."""
        sub = self.q if owners is None else self.q[list(owners)]
        nz = np.nonzero(sub.sum(axis=0))[0]
        return int(nz.max()) if len(nz) else -1

    # ------------------------------------------------------------------ cập nhật
    def add(self, counts: np.ndarray, ages: Optional[np.ndarray] = None) -> None:
        """Thêm phần tử mới (tuổi 0) — hoặc thêm cả ma trận theo tuổi ``ages`` (chuyển giai đoạn)."""
        if ages is not None:
            self.q += ages
            return
        c = np.asarray(counts, dtype=np.int64)
        self.q[:, 0] += c
        self.tail += c

    def take_oldest(self, owners: Sequence[int], n: int) -> np.ndarray:
        """Lấy tối đa n phần tử cũ nhất trong nhóm ``owners``; trong cùng tuổi chia theo tỉ lệ.
        Trả về ma trận (len(owners), L) số phần tử đã lấy theo tuổi; cập nhật head."""
        owners = list(owners)
        sub = self.q[owners]
        taken = np.zeros_like(sub)
        rem = int(n)
        for a in range(self.L - 1, -1, -1):
            if rem <= 0:
                break
            col = sub[:, a]
            tot = int(col.sum())
            if tot == 0:
                continue
            if tot <= rem:
                taken[:, a] = col
                rem -= tot
            else:
                taken[:, a] = largest_remainder(col, rem, cap=col)
                rem = 0
        self.q[owners] -= taken
        self.head[owners] += taken.sum(axis=1)
        return taken

    def take_per_owner(self, caps: np.ndarray) -> np.ndarray:
        """Mỗi chủ sở hữu i lấy tối đa caps[i] phần tử cũ nhất của chính nó. Trả về ma trận (n_owner, L)."""
        caps = np.asarray(caps, dtype=np.int64).copy()
        taken = np.zeros_like(self.q)
        for a in range(self.L - 1, -1, -1):
            t = np.minimum(self.q[:, a], caps)
            taken[:, a] = t
            caps -= t
            if not caps.any():
                break
        self.q -= taken
        self.head += taken.sum(axis=1)
        return taken

    def age_step(self) -> np.ndarray:
        """Hết hạn phần tử tuổi L-1, tăng tuổi phần còn lại. Trả về số hết hạn theo chủ sở hữu."""
        expired = self.q[:, -1].copy()
        self.q[:, 1:] = self.q[:, :-1].copy()
        self.q[:, 0] = 0
        self.head += expired
        return expired

    def ranges(self, owners: Sequence[int], taken_counts: np.ndarray, heads_before: np.ndarray) -> List[Tuple[int, int, int]]:
        """Đoạn số thứ tự (owner, seq_from, count) ứng với lượng đã lấy."""
        return [(int(o), int(h), int(c)) for o, h, c in zip(owners, heads_before, taken_counts) if c > 0]
