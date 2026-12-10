"""Cấu hình pytest dùng chung. Mã kiểm thử (T-SIM-*, T-CHAIN-*, …) theo ma trận truy vết của đặc tả."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edgechain_rl.config import load_config, with_overrides  # noqa: E402


@pytest.fixture
def small_cfg():
    """Kịch bản S1 rút gọn: 60 slot (3 round), Merkle thật."""
    return with_overrides(load_config("S1"), **{"time.horizon": 60})


@pytest.fixture
def cfg_factory():
    def make(name="S1", **ov):
        ov.setdefault("time.horizon", 60)
        return with_overrides(load_config(name), **ov)
    return make
