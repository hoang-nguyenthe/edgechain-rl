"""Load/save YAML config, merge with defaults, hash config (R15, R17)."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Union

import yaml

from .schema import (BandwidthCfg, ChainCfg, Config, FLCfg, HotShardCfg, InferenceCfg, NodesCfg, RewardCfg,
                     RLCfg, TimeCfg, WorkloadCfg)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "configs"

__all__ = ["Config", "TimeCfg", "NodesCfg", "ChainCfg", "BandwidthCfg", "WorkloadCfg", "HotShardCfg",
           "InferenceCfg", "FLCfg", "RewardCfg", "RLCfg", "load_config", "config_from_dict", "config_to_dict",
           "config_hash", "save_config", "resolve_path", "with_overrides", "REPO_ROOT", "DATA_DIR", "CONFIG_DIR"]


def _build(cls, data: Dict[str, Any]):
    """Build dataclass ``cls`` from dict, recursively for nested fields; raise an error if there are unknown keys."""
    if data is None:
        return cls()
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise ValueError(f"invalid config key(s) in {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    defaults = cls()
    for k, v in data.items():
        sub = getattr(defaults, k)
        if dataclasses.is_dataclass(sub):
            kwargs[k] = _build(type(sub), v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def config_from_dict(d: Dict[str, Any]) -> Config:
    """Dict (possibly missing keys) -> validated Config."""
    d = dict(d or {})
    d.pop("base", None)
    return _build(Config, d).validate()


def config_to_dict(cfg: Config) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)


def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(p: Union[str, Path]) -> Path:
    """Relative paths are resolved against the repo root (so it works when run from any directory)."""
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def _load_yaml_dict(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        d = yaml.safe_load(fh) or {}
    base = d.get("base")
    if base:                                   # inheritance: base: S1.yaml
        bpath = (path.parent / base) if not Path(base).is_absolute() else Path(base)
        d = _deep_merge(_load_yaml_dict(bpath), {k: v for k, v in d.items() if k != "base"})
    return d


def load_config(path_or_name: Union[str, Path]) -> Config:
    """Load config from a YAML file or a scenario name (``S1``...``S5``) in configs/."""
    p = Path(path_or_name)
    if not p.suffix and not p.exists():
        p = CONFIG_DIR / f"{path_or_name}.yaml"
    p = resolve_path(p)
    return config_from_dict(_load_yaml_dict(p))


def save_config(cfg: Config, path: Union[str, Path]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False, allow_unicode=True)


def config_hash(cfg: Config, n: int = 12) -> str:
    """SHA-256 hash of the config as canonical JSON (excluding seed) -- storage key (R17)."""
    d = config_to_dict(cfg)
    d.pop("seed", None)
    s = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def with_overrides(cfg: Config, **dotted: Any) -> Config:
    """Copy of the config with dotted keys like 'chain.K'=8 overridden."""
    d = config_to_dict(cfg)
    for key, val in dotted.items():
        parts = key.replace("__", ".").split(".")
        cur = d
        for p in parts[:-1]:
            cur = cur[p]
        if parts[-1] not in cur:
            raise KeyError(key)
        cur[parts[-1]] = val
    return config_from_dict(d)
