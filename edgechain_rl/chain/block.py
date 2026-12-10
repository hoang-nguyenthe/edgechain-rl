"""Chained block hashing (SHA-256) and Merkle tree (R3).

* Tx id for the IoT sidechain: ``tx_id = SHA256("tx|<chain>|<source z>|<sequence number>")`` — the tx
  content (PQC-signed metadata) is simulated, so the tx id is the hash of its unique identifier
  (source, sequence number).
* IoT block body is stored compactly as consecutive segments ``(z, seq_from, count)`` (each source is a
  FIFO, so tx finalized in the same block from one source have consecutive sequence numbers). On
  verification, tx ids are regenerated from the block body -> Merkle root -> compared against the header;
  tampering with either the body or the header is detected.
* FL sidechain block body is a list of records (client updates, aggregated model); record id = JSON hash.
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
    """Bitcoin-style Merkle root: hash pairs, duplicate the last element if odd count; empty -> SHA256(b'')."""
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
    """Generate the list of Merkle leaves from the block body."""
    if kind == "iot":
        return [tx_id(chain, int(z), s) for z, s0, c in body for s in range(int(s0), int(s0) + int(c))]
    return [hashlib.sha256(canonical(rec)).digest() for rec in body]


def compute_root(chain: str, kind: str, body: List[Any], root_kind: str) -> str:
    if root_kind == "merkle":
        return merkle_root(leaves_for_body(chain, kind, body))
    return sha256_hex(canonical(body))            # "digest": hash of the block body (fast, still tamper resistant)


def body_tx_count(kind: str, body: List[Any]) -> int:
    return int(sum(int(c) for _, _, c in body)) if kind == "iot" else len(body)


@dataclass
class Block:
    chain: str                  # "shard-k" or "fl"
    kind: str                   # "iot" | "fl"
    height: int
    slot: int
    prev_hash: str
    root: str                   # Merkle root (or digest) of the block body
    root_kind: str              # "merkle" | "digest"
    n_tx: int
    proposer: int               # committee leader node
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
