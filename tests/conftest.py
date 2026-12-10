"""Shared pytest configuration. Test codes (T-SIM-*, T-CHAIN-*, …) follow the traceability matrix of the spec."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edgechain_rl.config import load_config, with_overrides  # noqa: E402


@pytest.fixture
def small_cfg():
    """Reduced S1 scenario: 60 slots (3 rounds), real Merkle."""
    return with_overrides(load_config("S1"), **{"time.horizon": 60})


@pytest.fixture
def cfg_factory():
    def make(name="S1", **ov):
        ov.setdefault("time.horizon", 60)
        return with_overrides(load_config(name), **ov)
    return make
