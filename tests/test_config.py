"""T-CFG-*: YAML configuration + dataclass (R15)."""
import pytest
import yaml

from edgechain_rl.config import (Config, config_from_dict, config_hash, config_to_dict, load_config, save_config,
                                 with_overrides)


@pytest.mark.parametrize("name", ["S1", "S2", "S3", "S4", "S5", "train_random"])
def test_T_CFG_01_all_scenarios_load_and_validate(name):
    cfg = load_config(name)
    assert cfg.name == name


def test_T_CFG_02_inheritance_from_base():
    s3 = load_config("S3")
    assert s3.workload.hot.enabled and s3.workload.process == "mmpp"
    assert s3.time.horizon == load_config("S1").time.horizon          # inherited from S1
    assert load_config("S5").chain.scheme == "ECDSA-P256"


def test_T_CFG_03_defaults_match_spec():
    c = Config()
    assert (c.nodes.N, c.chain.K, c.workload.Z, c.workload.I, c.workload.kappa) == (40, 4, 24, 8, 32)
    assert c.time.T_R == 20 and c.time.delta == 1.0 and c.chain.scheme == "ML-DSA-44"
    assert (c.inference.deadline_high, c.inference.deadline_low) == (1, 3)
    assert sorted(c.nodes.F_levels) == [0.5, 1.0, 2.0]


@pytest.mark.parametrize("bad", [{"chain": {"m": 3}}, {"chain": {"m_fl": 2}}, {"chain": {"K": 9}},
                                 {"workload": {"process": "x"}}, {"time": {"T_R": 4}}, {"time": {"n_up": 0}},
                                 {"fl": {"M_min": 0}}, {"chain": {"K": 9, "m": 4}}, {"nodes": {"F_probs": [1, 1, 1]}},
                                 {"inference": {"process": "x"}}, {"chain": {"committee_policy": "x"}},
                                 {"nodes": {"switch_lock": -1}}, {"rl": {"bw_I_levels": [0.9]}},
                                 {"workload": {"Z": 2}}, {"time": {"horizon": 0}}])
def test_T_CFG_04_invalid_configs_rejected(bad):
    with pytest.raises(ValueError):
        config_from_dict(bad)


def test_T_CFG_05_unknown_key_rejected():
    with pytest.raises(ValueError):
        config_from_dict({"workload": {"lod": 0.5}})


def test_T_CFG_06_committees_must_fit_pool():
    with pytest.raises(ValueError):
        config_from_dict({"chain": {"K": 8, "m": 5}})       # 8*5+4 >= 40


def test_T_CFG_07_hash_stable_and_sensitive(tmp_path):
    a = load_config("S1")
    b = load_config("S1")
    assert config_hash(a) == config_hash(b)
    assert config_hash(with_overrides(a, **{"seed": 5})) == config_hash(a)      # seed is not part of the config key
    assert config_hash(with_overrides(a, **{"chain.K": 2})) != config_hash(a)
    p = tmp_path / "c.yaml"
    save_config(a, p)
    assert config_hash(load_config(p)) == config_hash(a)
    assert yaml.safe_load(p.read_text())["chain"]["K"] == 4


def test_T_CFG_08_overrides():
    c = with_overrides(load_config("S1"), **{"chain.K": 2, "workload__load": 0.5})
    assert c.chain.K == 2 and c.workload.load == 0.5
    with pytest.raises(KeyError):
        with_overrides(c, **{"chain.nope": 1})
    assert config_to_dict(c)["chain"]["K"] == 2
