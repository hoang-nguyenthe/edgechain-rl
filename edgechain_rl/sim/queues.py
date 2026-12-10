"""FIFO queue by age (C6, C14).

``AgeQueue`` stores element counts by (owner, age) -- owner is an IoT source, client, or priority class.
Age a = number of slots an element has been in the system. Each slot: serve (take oldest element first) -> ``age_step``
(elements of age L-1 expire, the rest age up) -> add new elements of age 0. An element that enters at slot t has exactly L slots
to be served (TTL = L).

Each owner is a FIFO so the elements taken out always have consecutive sequence numbers starting at ``head`` --
used to write block bodies as segments (z, seq_from, count).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def largest_remainder(weights: np.ndarray, total: int, cap: Optional[np.ndarray] = None) -> np.ndarray:
    """Split integer ``total`` proportionally to ``weights`` (largest remainder method, ties -> smaller index).
    If ``cap`` is given, each share does not exceed cap (assumes sum(cap) >= total)."""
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
    order = np.lexsort((np.arange(n), -frac))          # larger remainder first, ties -> smaller index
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
    """Count elements by (owner, age), FIFO per owner."""

    def __init__(self, n_owner: int, L: int):
        if L < 1:
            raise ValueError("L >= 1")
        self.L = L
        self.q = np.zeros((n_owner, L), dtype=np.int64)
        self.head = np.zeros(n_owner, dtype=np.int64)     # sequence number of the oldest element still in the queue
        self.tail = np.zeros(n_owner, dtype=np.int64)     # sequence number to assign to the next new element

    # ------------------------------------------------------------------ queries
    def totals(self) -> np.ndarray:
        return self.q.sum(axis=1)

    def total(self) -> int:
        return int(self.q.sum())

    def oldest_age(self, owners: Optional[Sequence[int]] = None) -> int:
        """Age of the oldest element (-1 if empty)."""
        sub = self.q if owners is None else self.q[list(owners)]
        nz = np.nonzero(sub.sum(axis=0))[0]
        return int(nz.max()) if len(nz) else -1

    # ------------------------------------------------------------------ updates
    def add(self, counts: np.ndarray, ages: Optional[np.ndarray] = None) -> None:
        """Add new elements (age 0) -- or add a whole matrix by age ``ages`` (stage transition)."""
        if ages is not None:
            self.q += ages
            return
        c = np.asarray(counts, dtype=np.int64)
        self.q[:, 0] += c
        self.tail += c

    def take_oldest(self, owners: Sequence[int], n: int) -> np.ndarray:
        """Take at most n oldest elements within the ``owners`` group; within the same age, split proportionally.
        Returns a (len(owners), L) matrix of elements taken by age; updates head."""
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
        """Each owner i takes at most caps[i] of its own oldest elements. Returns a (n_owner, L) matrix."""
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
        """Expire elements of age L-1, age up the rest. Returns the number expired per owner."""
        expired = self.q[:, -1].copy()
        self.q[:, 1:] = self.q[:, :-1].copy()
        self.q[:, 0] = 0
        self.head += expired
        return expired

    def ranges(self, owners: Sequence[int], taken_counts: np.ndarray, heads_before: np.ndarray) -> List[Tuple[int, int, int]]:
        """Sequence-number segments (owner, seq_from, count) corresponding to the amount taken."""
        return [(int(o), int(h), int(c)) for o, h, c in zip(owners, heads_before, taken_counts) if c > 0]
