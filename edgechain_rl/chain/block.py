"""Block băm nối chuỗi (SHA-256) và cây Merkle (R3).

* Mã tx của IoT sidechain: ``tx_id = SHA256("tx|<chain>|<nguồn z>|<số thứ tự>")`` — nội dung tx (metadata
  đã ký PQC) được mô phỏng, nên mã tx là băm của định danh duy nhất (nguồn, số thứ tự) của nó.
* Thân block IoT lưu gọn dưới dạng các đoạn liên tiếp ``(z, seq_from, count)`` (mỗi nguồn là FIFO nên các
  tx được finalize cùng block của một nguồn có số thứ tự liên tiếp). Khi kiểm tra, mã tx được sinh lại từ
  thân block → Merkle root → so với header; sửa thân hoặc header đều bị phát hiện.
* Thân block FL sidechain là danh sách bản ghi (update của client, mô hình tổng hợp); mã bản ghi = băm JSON.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

GENESIS_PREV = "0" * 64


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tx_id(chain: str, z: int, seq: int) -> bytes:
    return hashlib.sha256(f"tx|{chain}|{z}|{seq}".encode()).digest()


def merkle_root(leaves: Sequence[bytes]) -> str:
    """Merkle root kiểu Bitcoin: băm cặp, nhân đôi phần tử cuối nếu lẻ; rỗng → SHA256(b'')."""
    if not leaves:
        return sha256_hex(b"")
    level = list(leaves)
    sha = hashlib.sha256
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def leaves_for_body(chain: str, kind: str, body: List[Any]) -> List[bytes]:
    """Sinh danh sách lá Merkle từ thân block."""
    if kind == "iot":
        return [tx_id(chain, int(z), s) for z, s0, c in body for s in range(int(s0), int(s0) + int(c))]
    return [hashlib.sha256(canonical(rec)).digest() for rec in body]


def compute_root(chain: str, kind: str, body: List[Any], root_kind: str) -> str:
    if root_kind == "merkle":
        return merkle_root(leaves_for_body(chain, kind, body))
    return sha256_hex(canonical(body))            # "digest": băm thân block (nhanh, vẫn chống giả mạo)


def body_tx_count(kind: str, body: List[Any]) -> int:
    return int(sum(int(c) for _, _, c in body)) if kind == "iot" else len(body)


@dataclass
class Block:
    chain: str                  # "shard-k" hoặc "fl"
    kind: str                   # "iot" | "fl"
    height: int
    slot: int
    prev_hash: str
    root: str                   # Merkle root (hoặc digest) của thân block
    root_kind: str              # "merkle" | "digest"
    n_tx: int
    proposer: int               # node leader của ủy ban
    body: List[Any] = field(default_factory=list)
    hash: str = ""

    def header(self) -> Dict[str, Any]:
        return {"chain": self.chain, "kind": self.kind, "height": self.height, "slot": self.slot,
                "prev_hash": self.prev_hash, "root": self.root, "root_kind": self.root_kind, "n_tx": self.n_tx,
                "proposer": self.proposer}

    def compute_hash(self) -> str:
        return sha256_hex(canonical(self.header()))

    @classmethod
    def create(cls, chain: str, kind: str, height: int, slot: int, prev_hash: str, body: List[Any],
               proposer: int, merkle: bool = True) -> "Block":
        rk = "merkle" if merkle else "digest"
        blk = cls(chain=chain, kind=kind, height=height, slot=slot, prev_hash=prev_hash,
                  root=compute_root(chain, kind, body, rk), root_kind=rk, n_tx=body_tx_count(kind, body),
                  proposer=proposer, body=body)
        blk.hash = blk.compute_hash()
        return blk

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Block":
        return cls(**d)
