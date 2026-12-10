"""T-STORE-*: save SQLite + Parquet keyed by (config hash, policy, seed) (R17)."""
import pandas as pd

from edgechain_rl.baselines import make_policy
from edgechain_rl.chain.ledger import summarize, verify_rows
from edgechain_rl.config import config_hash
from edgechain_rl.runner import run_episode
from edgechain_rl.storage.store import ResultStore, make_run_id


def test_T_STORE_01_save_and_load_run(small_cfg, tmp_path):
    st = ResultStore(str(tmp_path / "res"))
    r = run_episode(small_cfg, make_policy("FIXED"), 3)
    rid = st.save_run(small_cfg, r)
    assert rid == make_run_id(small_cfg, "FIXED", 3) == f"{config_hash(small_cfg)}_FIXED_3"
    runs = st.runs()
    assert len(runs) == 1 and runs.iloc[0].scenario == "S1" and runs.iloc[0].seed == 3
    m = st.metrics()
    assert m.iloc[0]["tx_finalized"] == r.summary["tx_finalized"]
    ts = st.timeseries(rid)
    pd.testing.assert_frame_equal(ts.reset_index(drop=True), r.timeseries.reset_index(drop=True), check_dtype=False)
    assert st.config_json(rid)["chain"]["K"] == 4


def test_T_STORE_02_overwrite_same_key_and_ledger(small_cfg, tmp_path):
    st = ResultStore(str(tmp_path / "res"))
    r = run_episode(small_cfg, make_policy("FIXED"), 0)
    rid = st.save_run(small_cfg, r)
    st.save_run(small_cfg, r)
    assert len(st.runs()) == 1 and len(st.metrics(wide=False)) == len(r.summary)
    rows = st.blocks(rid)
    assert len(rows) == len(r.ledger_rows) and summarize(verify_rows(rows))[0]
    assert all(b["chain"] == "fl" for b in st.blocks(rid, chain="fl"))
    out = st.export_csv(str(tmp_path / "m.csv"))
    assert pd.read_csv(out).shape[0] == 1


def test_T_STORE_03_missing_timeseries(small_cfg, tmp_path):
    import pytest
    st = ResultStore(str(tmp_path / "res"))
    with pytest.raises(KeyError):
        st.timeseries("nope")
    assert st.metrics().empty and st.config_json("nope") == {}
