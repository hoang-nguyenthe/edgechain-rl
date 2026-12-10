"""T-CHAIN-* (hash-linked ledger, Merkle, tamper detection) and T-PQC-* (measured PQC cost)."""
import copy
import hashlib
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgechain_rl.chain.block import GENESIS_PREV, Block, merkle_root, tx_id
from edgechain_rl.chain.consensus import block_time, bw_needed_for, shard_capacity, waterfill
from edgechain_rl.chain.crypto_cost import get_scheme, load_schemes, train_cost_s, verify_cost_s
from edgechain_rl.chain.ledger import ChainSet, Ledger, summarize, verify_blocks, verify_rows
from edgechain_rl.config import DATA_DIR


def _h(b):
    return hashlib.sha256(b).digest()


def test_T_CHAIN_01_merkle_root_known_values():
    a, b, c = _h(b"a"), _h(b"b"), _h(b"c")
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()
    assert merkle_root([a]) == a.hex()
    assert merkle_root([a, b]) == _h(a + b).hex()
    assert merkle_root([a, b, c]) == _h(_h(a + b) + _h(c + c)).hex()     # duplicate the last element when the count is odd


def _ledger(n=5, merkle=True):
    lg = Ledger("shard-0", "iot", merkle)
    seq = 0
    for t in range(n):
        lg.new_block(t, [[0, seq, 3], [4, 10 * t, 2]], proposer=t % 4)
        seq += 3
    return lg


def test_T_CHAIN_02_ledger_valid_and_linked():
    lg = _ledger()
    rep = lg.verify()
    assert rep.ok and rep.n_blocks == 5 and lg.n_tx() == 25
    assert lg.blocks[0].prev_hash == GENESIS_PREV
    assert all(lg.blocks[i].prev_hash == lg.blocks[i - 1].hash for i in range(1, 5))
    leaves = [tx_id("shard-0", 0, s) for s in range(0, 3)] + [tx_id("shard-0", 4, s) for s in range(0, 2)]
    assert lg.blocks[0].root == merkle_root(leaves)


@pytest.mark.parametrize("merkle", [True, False])
@pytest.mark.parametrize("attack", ["body", "header", "prev", "hash", "reorder", "drop", "count"])
def test_T_CHAIN_03_tamper_detected(merkle, attack):
    lg = _ledger(merkle=merkle)
    bl = copy.deepcopy(lg.blocks)
    if attack == "body":
        bl[2].body[0][2] += 1
    elif attack == "header":
        bl[2].slot += 1
    elif attack == "prev":
        bl[3].prev_hash = "f" * 64
    elif attack == "hash":
        bl[1].hash = "0" * 64
    elif attack == "reorder":
        bl[1], bl[2] = bl[2], bl[1]
    elif attack == "drop":
        del bl[2]
    elif attack == "count":
        bl[4].n_tx += 1
        bl[4].hash = bl[4].compute_hash()          # attacker recomputes the header hash but the body does not match
    rep = verify_blocks("shard-0", bl)
    assert not rep.ok and rep.bad_height is not None


def test_T_CHAIN_04_tamper_rehash_whole_suffix_still_detected_by_body():
    """Modifying the body and recomputing the hash of the whole suffix is still detected because the root does not match the body."""
    lg = _ledger()
    bl = copy.deepcopy(lg.blocks)
    bl[1].body[1][2] = 1
    for i in range(1, len(bl)):
        bl[i].prev_hash = bl[i - 1].hash
        bl[i].hash = bl[i].compute_hash()
    assert not verify_blocks("shard-0", bl).ok


def test_T_CHAIN_05_append_rejects_bad_link():
    lg = _ledger(2)
    b = Block.create("shard-0", "iot", 5, 9, lg.head_hash, [[0, 0, 1]], 0)
    with pytest.raises(ValueError):
        lg.append(b)
    b2 = Block.create("shard-0", "iot", 2, 9, lg.head_hash, [[0, 0, 1]], 0)
    b2.hash = "x"
    with pytest.raises(ValueError):
        lg.append(b2)


def test_T_CHAIN_06_fl_ledger_and_rows_roundtrip():
    cs = ChainSet(2)
    cs.shards[0].new_block(0, [[0, 0, 2]], 1)
    cs.fl.new_block(19, [{"type": "update", "round": 0, "client": 1, "n_samples": 5, "model_hash": "ab"},
                         {"type": "aggregate", "round": 0, "n_updates": 1, "model_hash": "cd"}], 3)
    assert all(r.ok for r in cs.verify_all())
    rows = cs.blocks_as_rows()
    ok, text = summarize(verify_rows(rows))
    assert ok and "fl: OK" in text
    rows[-1]["body"][0]["n_samples"] = 6
    ok, text = summarize(verify_rows(rows))
    assert not ok and "ERROR" in text


def test_T_PQC_01_benchmark_values_loaded():
    df = pd.read_csv(DATA_DIR / "pqc_benchmark.csv")
    s = load_schemes()
    for _, r in df.iterrows():
        assert s[r["scheme"]].verify_us == pytest.approx(r["verify_us_median"])
        assert s[r["scheme"]].tx_bytes == r["tx_bytes_on_wire"]
    assert s["ML-DSA-44"].pq_secure and not s["ECDSA-P256"].pq_secure
    with pytest.raises(KeyError):
        get_scheme("RSA")


def test_T_PQC_02_pqc_costs_more_resources():
    ml, ec, slh = get_scheme("ML-DSA-44"), get_scheme("ECDSA-P256"), get_scheme("SLH-DSA-SHA2-128f")
    assert ml.tx_bytes > 8 * ec.tx_bytes                      # PQC tx is much larger
    assert verify_cost_s("SLH-DSA-SHA2-128f", 32, 1024) > 10 * verify_cost_s("ML-DSA-44", 32, 1024)
    args = dict(m=4, b=200, bw_bps=20e6, Fc_eff=0.125, tau_lat=0.01, vote_header_bytes=100, delta=1.0)
    assert shard_capacity(ec, **args) > 5 * shard_capacity(ml, **args)
    assert train_cost_s(16) == pytest.approx(8.196054150175769e-6)
    with pytest.raises(KeyError):
        train_cost_s(7)


def test_T_PQC_03_block_time_monotone():
    ml = get_scheme("ML-DSA-44")
    base = dict(scheme=ml, m=4, n_tx=200, bw_bps=20e6, Fc_eff=0.125, tau_lat=0.01, vote_header_bytes=100)
    t0 = block_time(**base)
    assert block_time(**{**base, "m": 7}) > t0                # larger committee -> slower
    assert block_time(**{**base, "bw_bps": 40e6}) < t0        # more consensus bandwidth -> faster
    assert block_time(**{**base, "n_tx": 400}) > t0
    assert math.isinf(block_time(**{**base, "bw_bps": 0}))
    assert shard_capacity(ml, 4, 200, 0.0, 0.125, 0.01, 100, 1.0) == 0.0


def test_T_PQC_04_bw_needed_inverts_capacity():
    ml = get_scheme("ML-DSA-44")
    bw = bw_needed_for(ml, 4, 150, 200, 0.125, 0.01, 100, 1.0)
    cap = shard_capacity(ml, 4, 200, bw, 0.125, 0.01, 100, 1.0)
    assert cap == pytest.approx(150, rel=1e-6)
    assert bw_needed_for(ml, 4, 0, 200, 0.125, 0.01, 100, 1.0) == 0
    assert math.isinf(bw_needed_for(ml, 4, 1e9, 200, 0.125, 0.01, 100, 1.0))


@settings(max_examples=60, deadline=None)
@given(total=st.floats(0, 1e9), dem=st.lists(st.floats(0, 1e9), min_size=1, max_size=8), cap=st.floats(1, 1e9))
def test_T_CHAIN_07_waterfill_properties(total, dem, cap):
    out = waterfill(total, dem, cap)
    assert np.all(out >= -1e-6) and np.all(out <= cap + 1e-6)
    assert out.sum() <= total + 1e-3 * max(1, total)
    # work conservation: either the total is fully used, or every chain hits the cap
    assert out.sum() >= min(total, cap * len(dem)) * (1 - 1e-6) - 1e-6
