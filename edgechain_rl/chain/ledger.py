"""Sổ cái băm nối chuỗi: IoT sidechain chia shard và FL sidechain (R3), kiểm tra toàn vẹn/giả mạo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .block import GENESIS_PREV, Block, body_tx_count, compute_root


@dataclass
class IntegrityReport:
    ok: bool
    chain: str
    n_blocks: int
    bad_height: Optional[int] = None
    reason: str = ""


class Ledger:
    """Một chuỗi block. ``append`` chỉ nhận block nối đúng (prev_hash, height)."""

    def __init__(self, chain: str, kind: str, merkle: bool = True):
        self.chain = chain
        self.kind = kind
        self.merkle = merkle
        self.blocks: List[Block] = []

    @property
    def head_hash(self) -> str:
        return self.blocks[-1].hash if self.blocks else GENESIS_PREV

    @property
    def height(self) -> int:
        return len(self.blocks)

    def new_block(self, slot: int, body: List[Any], proposer: int) -> Block:
        blk = Block.create(self.chain, self.kind, self.height, slot, self.head_hash, body, proposer, self.merkle)
        self.append(blk)
        return blk

    def append(self, blk: Block) -> None:
        if blk.prev_hash != self.head_hash or blk.height != self.height or blk.chain != self.chain:
            raise ValueError("block không nối đúng chuỗi")
        if blk.hash != blk.compute_hash():
            raise ValueError("hash block sai")
        self.blocks.append(blk)

    def n_tx(self) -> int:
        return sum(b.n_tx for b in self.blocks)

    def verify(self) -> IntegrityReport:
        return verify_blocks(self.chain, self.blocks)


def verify_blocks(chain: str, blocks: Sequence[Block]) -> IntegrityReport:
    """Kiểm tra: (1) height liên tiếp, (2) prev_hash = hash block trước, (3) hash header đúng,
    (4) root tính lại từ thân block khớp header, (5) n_tx khớp thân block."""
    prev = GENESIS_PREV
    for i, b in enumerate(blocks):
        if b.height != i:
            return IntegrityReport(False, chain, len(blocks), i, "height không liên tiếp")
        if b.prev_hash != prev:
            return IntegrityReport(False, chain, len(blocks), i, "prev_hash không khớp")
        if b.hash != b.compute_hash():
            return IntegrityReport(False, chain, len(blocks), i, "hash header không khớp")
        if compute_root(b.chain, b.kind, b.body, b.root_kind) != b.root:
            return IntegrityReport(False, chain, len(blocks), i, "Merkle root không khớp thân block")
        if body_tx_count(b.kind, b.body) != b.n_tx:
            return IntegrityReport(False, chain, len(blocks), i, "số tx không khớp")
        prev = b.hash
    return IntegrityReport(True, chain, len(blocks))


class ChainSet:
    """Toàn bộ sổ cái của hệ thống: K shard IoT + 1 FL sidechain."""

    def __init__(self, K: int, merkle: bool = True):
        self.shards = [Ledger(f"shard-{k}", "iot", merkle) for k in range(K)]
        self.fl = Ledger("fl", "fl", merkle)

    def all(self) -> List[Ledger]:
        return self.shards + [self.fl]

    def verify_all(self) -> List[IntegrityReport]:
        return [lg.verify() for lg in self.all()]

    def blocks_as_rows(self) -> List[Dict[str, Any]]:
        return [b.to_dict() for lg in self.all() for b in lg.blocks]


def verify_rows(rows: Sequence[Dict[str, Any]]) -> List[IntegrityReport]:
    """Kiểm tra toàn vẹn từ các dòng block đã lưu (SQLite), nhóm theo chuỗi."""
    by_chain: Dict[str, List[Block]] = {}
    for r in rows:
        by_chain.setdefault(r["chain"], []).append(Block.from_dict(r))
    out = []
    for ch, bl in sorted(by_chain.items()):
        bl.sort(key=lambda b: b.height)
        out.append(verify_blocks(ch, bl))
    return out


def summarize(reports: Sequence[IntegrityReport]) -> Tuple[bool, str]:
    ok = all(r.ok for r in reports)
    lines = [f"{r.chain}: {'OK' if r.ok else 'LỖI'} ({r.n_blocks} block)" +
             ("" if r.ok else f" tại height {r.bad_height}: {r.reason}") for r in reports]
    return ok, "\n".join(lines)
