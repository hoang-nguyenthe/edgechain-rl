"""Phân bổ (R6, R7, R8): hành động mức tỉ lệ → vai trò cụ thể của từng node.

Tác tử (hoặc baseline) chọn ``SlotAction``: tỉ lệ node cho {VERIFY, TRAIN, INFER}, chế độ chia verifier giữa
các shard và tỉ lệ băng thông (ω^U, ω^I, ω^C). Bộ điều phối xác định ``dispatch`` chuyển thành biến
x_{n,s}, y_{n,i}, v_n, g_n, tôn trọng:
* C1 — mỗi node đúng một vai trò; node consensus không nhận vai trò khác;
* C2 — eligibility (verify shard được phép, train client có quyền truy cập dữ liệu, AGG đủ mạnh);
* C3 — node đổi loại vai trò bị khóa h slot (không phục vụ); đổi shard/client trong cùng loại không khóa.
  Quy tắc đếm sw(t): từ slot 1 trở đi MỌI lần đổi loại vai trò (kể cả vào/ra ủy ban consensus khi xoay
  epoch) đều tính 1 lần chuyển; riêng node vào ủy ban không bị khóa (nó không phục vụ tác vụ). Slot 0 là
  gán vai trò ban đầu, không tính;
* ưu tiên giữ vai trò cũ (giảm số lần chuyển), AGG tự động ở cửa sổ cuối round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..tasks import Role
from .queues import largest_remainder

SHARD_MODES = ("backlog", "oldest", "arrival")
# hằng số nguyên (nhanh hơn truy cập Enum trong vòng lặp)
_IDLE, _V, _L, _I, _A, _C = (int(r) for r in (Role.IDLE, Role.VERIFY, Role.TRAIN, Role.INFER, Role.AGG, Role.CONSENSUS))
WORK_ROLES = (_V, _L, _I)


@dataclass
class SlotAction:
    """Hành động mỗi slot. ``cpu``: trọng số (V, L, I) ≥ 0 (được chuẩn hóa); ``bw``: (ω^U, ω^I, ω^C)."""
    cpu: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    shard_mode: int = 0
    bw: Tuple[float, float, float] = (0.05, 0.15, 0.80)

    def cpu_fractions(self) -> np.ndarray:
        w = np.clip(np.asarray(self.cpu, dtype=float), 0, None)
        return w / w.sum() if w.sum() > 0 else np.full(3, 1 / 3)

    def bw_shares(self) -> np.ndarray:
        b = np.clip(np.asarray(self.bw, dtype=float), 0, None)
        return b / b.sum() if b.sum() > 1 else b             # C12: ω^U + ω^I + ω^C ≤ 1


@dataclass
class DispatchContext:
    """Thông tin quan sát được tại slot t mà bộ điều phối dùng (không nhìn tương lai — C16)."""
    t: int
    Q_shard: np.ndarray          # tx chờ verify theo shard
    oldest_shard: np.ndarray     # tuổi tx cũ nhất theo shard (−1 nếu rỗng)
    arr_ema_shard: np.ndarray    # tốc độ đến trung bình trượt theo shard
    D_client: np.ndarray         # mẫu đã admit theo client
    deficit: np.ndarray          # thiếu hụt m_min theo client
    m_min: int
    train_cap_per_F: float       # mẫu/slot cho một đơn vị F khi TRAIN
    training_phase: bool
    agg_F_needed: float          # năng lực F cần cho AGG (0 nếu ngoài cửa sổ AGG)
    initial: bool = False        # slot đầu: gán vai trò không tính chuyển


@dataclass
class Assignment:
    role: np.ndarray
    target: np.ndarray
    lock_until: np.ndarray
    serving: np.ndarray
    switches: int = 0
    counts: dict = field(default_factory=dict)


def _shard_weights(mode: int, ctx: DispatchContext) -> np.ndarray:
    name = SHARD_MODES[int(mode) % len(SHARD_MODES)]
    if name == "backlog":
        w = ctx.Q_shard.astype(float)
    elif name == "oldest":
        w = np.where(ctx.Q_shard > 0, ctx.oldest_shard + 1.0, 0.0)
    else:
        w = ctx.arr_ema_shard.astype(float)
    return w if w.sum() > 0 else np.ones_like(w, dtype=float)


def dispatch(pool, role_prev: np.ndarray, target_prev: np.ndarray, lock_prev: np.ndarray,
             action: SlotAction, ctx: DispatchContext, h: int) -> Assignment:
    """Hàm thuần (không đổi trạng thái đầu vào): trả về phân công mới cho slot ctx.t."""
    t = ctx.t
    N = pool.N
    role = role_prev.copy()
    target = target_prev.copy()
    lock = lock_prev.copy()
    switches = 0

    def set_role(n: int, r: int, tgt: int = -1) -> None:
        nonlocal switches
        if role[n] != r:
            if not ctx.initial:                 # slot đầu tiên: gán vai trò ban đầu miễn phí
                switches += 1
                if r != _C:         # node vào ủy ban không phục vụ tác vụ nên không cần khóa
                    lock[n] = t + h
            role[n] = r
        target[n] = tgt

    # --- ủy ban consensus (C1, C15)
    com = pool.committee
    for n in np.nonzero(com >= 0)[0]:
        set_role(int(n), _C, int(com[n]))
    workers = np.nonzero(com < 0)[0]
    locked = {int(n) for n in workers if lock[n] > t}           # đang chuyển vai trò: giữ vai trò mới
    free = [int(n) for n in workers if int(n) not in locked]

    # --- AGG tự động (C11, C2: elig_A)
    agg_nodes = []
    if ctx.agg_F_needed > 0:
        have = sum(pool.F[n] for n in locked if role[n] == _A)
        cand = [n for n in free if pool.elig_A[n]]
        cand.sort(key=lambda n: (role_prev[n] != _A, -pool.F[n], n))
        for n in cand:
            if have >= ctx.agg_F_needed:
                break
            agg_nodes.append(n)
            have += pool.F[n]
        for n in agg_nodes:
            set_role(n, _A, -1)
    agg_set = set(agg_nodes)
    rest = [n for n in free if n not in agg_set]

    # --- số node mỗi loại theo tỉ lệ (largest remainder)
    frac = action.cpu_fractions()
    quota = dict(zip(WORK_ROLES, largest_remainder(frac, len(rest))))
    chosen = {}
    for n in rest:                                              # giữ vai trò cũ nếu còn chỉ tiêu
        r = int(role_prev[n]) if role_prev[n] in WORK_ROLES else None
        if r is not None and quota[r] > 0:
            chosen[n] = r
            quota[r] -= 1
    left = [n for n in rest if n not in chosen]
    left_v = sorted(left, key=lambda n: (pool.F[n], -pool.elig_V[n].sum(), n))   # verify rẻ → node yếu
    for n in left_v:
        if quota[_V] <= 0:
            break
        chosen[n] = _V
        quota[_V] -= 1
    for r in (_L, _I):
        for n in left:
            if n in chosen:
                continue
            if quota[r] <= 0:
                break
            chosen[n] = r
            quota[r] -= 1
    for n in rest:                                              # (phòng hờ) còn dư → INFER
        set_role(n, chosen.get(n, _I), -1)

    serving = np.zeros(N, dtype=bool)
    serving[workers] = lock[workers] <= t

    # --- chia verifier giữa các shard theo chế độ (C2: elig_V)
    for n in workers:                                           # node đang khóa: đích hợp lệ bất kỳ (C2)
        if not serving[n] and role[n] == _V:
            s0 = int(target_prev[n])
            target[n] = s0 if 0 <= s0 < pool.K and pool.elig_V[n, s0] else int(np.argmax(pool.elig_V[n]))
        elif not serving[n] and role[n] == _L:
            i0 = int(target_prev[n])
            target[n] = i0 if 0 <= i0 < pool.I and pool.elig_L[n, i0] else int(np.argmax(pool.elig_L[n]))
    rest_set = set(rest)
    v_nodes = [n for n in rest_set if role[n] == _V and serving[n]]
    v_nodes.sort()
    if v_nodes:
        w = _shard_weights(action.shard_mode, ctx)
        desired = largest_remainder(w, len(v_nodes))
        got = np.zeros(len(w), dtype=np.int64)
        pending = []
        for n in v_nodes:                                        # giữ shard cũ nếu còn cần & được phép
            s = int(target_prev[n]) if role_prev[n] == _V else -1
            if 0 <= s < len(w) and pool.elig_V[n, s] and got[s] < desired[s]:
                target[n] = s
                got[s] += 1
            else:
                pending.append(n)
        for n in pending:
            el = np.nonzero(pool.elig_V[n])[0]
            need = desired[el] - got[el]
            s = int(el[np.argmax(need)]) if need.max() > 0 else int(el[np.argmax(w[el])])
            target[n] = s
            got[s] += 1

    # --- chia trainer cho client theo (thiếu hụt m_min × dữ liệu sẵn có) (C2: elig_L)
    l_nodes = sorted([n for n in rest_set if role[n] == _L and serving[n]], key=lambda n: (-pool.F[n], n))
    if l_nodes:
        remaining = ctx.D_client.astype(float).copy()
        boost = 1.0 + ctx.deficit / max(ctx.m_min, 1)
        for n in l_nodes:
            el = np.nonzero(pool.elig_L[n])[0]
            score = np.maximum(remaining[el], 0) * boost[el]
            if score.max() > 0:
                i = int(el[np.argmax(score)])
            else:
                i = int(el[np.argmax(ctx.deficit[el] + ctx.D_client[el])])
            target[n] = i
            remaining[i] -= pool.F[n] * ctx.train_cap_per_F

    counts = {r.name: int(np.sum(role == int(r))) for r in Role}
    return Assignment(role=role, target=target, lock_until=lock, serving=serving, switches=switches, counts=counts)


def check_assignment(pool, a: Assignment, t: int, h: Optional[int] = None) -> None:
    """Kiểm tra C1–C2 (và C3 nếu biết h); ném AssertionError nếu vi phạm."""
    com = pool.committee
    # C1: node consensus chỉ làm consensus; mỗi node đúng một vai trò (mảng role có một giá trị/ node)
    assert np.all((com >= 0) == (a.role == Role.CONSENSUS)), "C1: vai trò consensus sai"
    # C2: eligibility
    for n in np.nonzero(a.role == Role.VERIFY)[0]:
        assert pool.elig_V[n, a.target[n]], f"C2: node {n} verify shard không được phép"
    for n in np.nonzero(a.role == Role.TRAIN)[0]:
        assert pool.elig_L[n, a.target[n]], f"C2: node {n} train client không được phép"
    for n in np.nonzero(a.role == Role.AGG)[0]:
        assert pool.elig_A[n], f"C2: node {n} không đủ điều kiện AGG"
    # C3: node đang khóa không phục vụ
    assert not np.any(a.serving & (a.lock_until > t)), "C3: node đang khóa vẫn phục vụ"
    assert not np.any(a.serving & (com >= 0)), "C1: node consensus phục vụ tác vụ khác"
