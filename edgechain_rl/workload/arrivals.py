"""Sinh tải (R9, R10): giao dịch IoT theo nguồn và yêu cầu suy luận theo lớp ưu tiên.

Toàn bộ chuỗi đến của một lần chạy được sinh trước từ seed (``np.random.Generator`` riêng), nên:
* không phụ thuộc chính sách → so sánh công bằng (cùng seed = cùng đường mẫu cho mọi chính sách);
* chính sách tại slot t chỉ thấy các tx đã đến trước t (C16: không biết trước tải).

Quá trình tx:
* ``poisson``: cường độ không đổi;
* ``mmpp``: chuỗi Markov 2 trạng thái ON/OFF chung (bùng nổ), chuẩn hóa để trung bình = tải danh định;
* ``trace``: phát lại trace 1 s TON_IoT (10 nguồn mạng, cùng cửa sổ thời gian), làm trơn và chuẩn hóa;
* tùy chọn ``hot``: một shard nóng (nhân ``mult``) đổi ngẫu nhiên mỗi ``period`` slot.
Yêu cầu suy luận: Poisson hai lớp; ``burst``: lớp cao bùng nổ (×burst_mult) theo chuỗi Markov.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import resolve_path


def client_of_source(Z: int, I: int) -> np.ndarray:
    """Nguồn z thuộc client i(z) = ⌊z·I/Z⌋ (mỗi client có Z/I nguồn liên tiếp)."""
    return (np.arange(Z) * I) // Z


def shard_of_source(Z: int, K: int) -> np.ndarray:
    """Nguồn z được định tuyến vào shard φ(z) = z mod K (nguồn của một client trải trên nhiều shard)."""
    return np.arange(Z) % K


@lru_cache(maxsize=4)
def _load_trace(path: str) -> np.ndarray:
    df = pd.read_parquet(resolve_path(path))
    arr = df.to_numpy(dtype=float)
    keep = arr.mean(axis=0) > 0.01                      # bỏ nguồn gần như không có lưu lượng
    return arr[:, keep]


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


@lru_cache(maxsize=16)
def _active_offsets(path: str, length: int, step: int = 30, min_active: float = 0.5) -> np.ndarray:
    """Các độ lệch (bước ``step`` s) mà cửa sổ dài ``length`` nằm trong đoạn trace có lưu lượng: ≥ min_active
    số giây có tx (trace TON_IoT có những khoảng trống dài giữa các phiên thu)."""
    tr = _load_trace(path)
    act = (tr.sum(axis=1) > 0).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(act)])
    offs = np.arange(0, len(act) - length, step)
    frac = (cs[offs + length] - cs[offs]) / length
    good = offs[frac >= min_active]
    return good if len(good) else offs


def trace_multipliers(path: str, T: int, Z: int, rng: np.random.Generator, smooth: int, cap: float,
                      floor: float = 0.25) -> np.ndarray:
    """Hệ số cường độ (T, Z) từ trace: cùng một độ lệch thời gian cho mọi nguồn (bùng nổ tương quan như
    trong dữ liệu thật), nguồn z dùng cột z mod số_cột. Mỗi cột: làm trơn, chuẩn hóa x = c/mean(c), trộn nền
    m = floor + (1−floor)·x (nguồn thưa vẫn có lưu lượng nền), rồi lặp "chặn trên cap → chuẩn hóa trung bình 1"
    để có mean = 1 và max ≤ cap."""
    tr = _load_trace(path)
    span = tr.shape[0]
    offs = _active_offsets(path, T + 2 * smooth)
    off = int(offs[rng.integers(len(offs))]) if len(offs) else int(rng.integers(0, max(span - T - 2 * smooth, 1)))
    out = np.ones((T, Z))
    for z in range(Z):
        col = tr[off: off + T + 2 * smooth, z % tr.shape[1]]
        col = _smooth(col, smooth)[smooth: smooth + T]
        if len(col) < T or col.mean() <= 0:
            continue
        m = floor + (1.0 - floor) * col / col.mean()
        for _ in range(50):
            m = np.minimum(m, cap)
            m = m / m.mean()
            if m.max() <= cap + 1e-9:
                break
        out[:, z] = np.minimum(m, cap)
    return out


def markov_onoff(T: int, p_on_off: float, p_off_on: float, rng: np.random.Generator, start_on: bool) -> np.ndarray:
    s = np.zeros(T, dtype=bool)
    cur = start_on
    u = rng.random(T)
    for t in range(T):
        s[t] = cur
        cur = (u[t] >= p_on_off) if cur else (u[t] < p_off_on)
    return s


class Workload:
    """Chuỗi đến sinh trước cho T slot: ``tx[t, z]`` và ``inf[t, p]`` (p=0 cao, p=1 thấp)."""

    def __init__(self, cfg, rate_tx: float, T: int, seed: int):
        w, inf, K = cfg.workload, cfg.inference, cfg.chain.K
        rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        rng_inf = np.random.default_rng(np.random.SeedSequence([seed, 202]))
        self.T, self.Z, self.K = T, w.Z, K
        self.rate_tx = float(rate_tx)
        base = np.full(w.Z, self.rate_tx * cfg.time.delta / w.Z)
        mult = np.ones((T, w.Z))
        if w.process == "mmpp":
            on = markov_onoff(T, w.mmpp_p_on_off, w.mmpp_p_off_on, rng, bool(rng.random() < 0.5))
            pi_on = w.mmpp_p_off_on / (w.mmpp_p_on_off + w.mmpp_p_off_on)
            scale = 1.0 / (pi_on * w.mmpp_on + (1 - pi_on) * w.mmpp_off)
            mult *= np.where(on, w.mmpp_on, w.mmpp_off)[:, None] * scale
        elif w.process == "trace":
            mult *= trace_multipliers(w.trace_path, T, w.Z, rng, w.trace_smooth, w.trace_cap)
        self.hot_shard = np.full(T, -1, dtype=np.int64)
        if w.hot.enabled:
            shard = shard_of_source(w.Z, K)
            for t0 in range(0, T, w.hot.period):
                hs = int(rng.integers(K))
                self.hot_shard[t0:t0 + w.hot.period] = hs
                mult[t0:t0 + w.hot.period, shard == hs] *= w.hot.mult
        self.intensity = base[None, :] * mult
        self.tx = rng.poisson(self.intensity).astype(np.int64)
        # suy luận
        lam_h = inf.rate * inf.high_frac * cfg.time.delta
        lam_l = inf.rate * (1 - inf.high_frac) * cfg.time.delta
        self.burst = np.zeros(T, dtype=bool)
        if inf.process == "burst":
            self.burst = markov_onoff(T, inf.burst_p_end, inf.burst_p_start, rng_inf, False)
        lam_high = np.where(self.burst, lam_h * inf.burst_mult, lam_h)
        self.inf = np.stack([rng_inf.poisson(lam_high), rng_inf.poisson(np.full(T, lam_l))], axis=1).astype(np.int64)
