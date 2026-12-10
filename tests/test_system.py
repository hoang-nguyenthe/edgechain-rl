"""T-SYS-*: system tests via CLI (R16) -- config, simulate, evaluate, sweep, report, verify-ledger,
Streamlit dashboard (AppTest)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from edgechain_rl.cli import main

ROOT = Path(__file__).resolve().parents[1]
H = ["time.horizon=40"]


def test_T_SYS_01_config_command(tmp_path, capsys):
    assert main(["config", "-c", "S3"]) == 0
    out = capsys.readouterr().out
    assert "config_hash=" in out and "hot:" in out
    p = tmp_path / "c.yaml"
    assert main(["config", "-c", "S1", "--set", "chain.K=2", "--out", str(p)]) == 0
    assert "K: 2" in p.read_text()
    with pytest.raises(SystemExit):
        main(["config", "--set", "badformat"])


def test_T_SYS_02_simulate_verify_report_pipeline(tmp_path, capsys):
    res = str(tmp_path / "results")
    assert main(["simulate", "-c", "S2", "-p", "greedy", "--set", *H, "--results", res]) == 0
    assert "run_id=" in capsys.readouterr().out
    assert main(["verify-ledger", "--results", res, "--tamper-demo"]) == 0
    out = capsys.readouterr().out
    assert "INTEGRITY OK" in out and "TAMPERING DETECTED" in out           # original is valid, tampered copy is detected
    assert main(["evaluate", "--scenarios", "S1", "S4", "--policies", "RANDOM", "FIXED", "--seeds", "2", "--set", *H,
                 "--results", res, "--out", str(tmp_path / "ev.csv")]) == 0
    df = pd.read_csv(tmp_path / "ev.csv")
    assert len(df) == 8 and set(df.policy) == {"RANDOM", "FIXED"}
    html = tmp_path / "r.html"
    assert main(["report", "--results", res, "--out", str(html)]) == 0
    text = html.read_text(encoding="utf-8")
    assert text.count("data:image/png;base64") >= 2 and "Total reward" in text


def test_T_SYS_03_sweep_command(tmp_path):
    out = tmp_path / "sw.csv"
    assert main(["sweep", "-c", "S1", "--set", *H, "--K", "1", "2", "--m", "4", "--policies", "FIXED", "--seeds", "1",
                 "--results", str(tmp_path / "r"), "--out", str(out)]) == 0
    df = pd.read_csv(out)
    assert sorted(df.K.unique()) == [1, 2]


def test_T_SYS_04_verify_ledger_empty_store(tmp_path):
    assert main(["verify-ledger", "--results", str(tmp_path / "empty")]) == 1


def test_T_SYS_05_module_entrypoint():
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "edgechain_rl", "--help"], cwd=ROOT, capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0 and "verify-ledger" in r.stdout


def test_T_SYS_06_train_command_and_rl_simulate(tmp_path):
    out = tmp_path / "m"
    assert main(["train", "-c", "S1", "--set", "time.horizon=40", "chain.merkle=False", "--steps", "800",
                 "--n-envs", "1", "--horizon", "40", "--out", str(out), "--no-subproc"]) == 0
    model = out / "ppo_final.zip"
    assert model.exists()
    assert main(["simulate", "-c", "S1", "--set", *H, "-p", "PPO", "--ppo-model", str(model),
                 "--results", str(tmp_path / "r")]) == 0


def test_T_SYS_07_dashboard_apptest(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    res = tmp_path / "results"
    main(["simulate", "-c", "S1", "-p", "FIXED", "--set", *H, "--results", str(res)])
    monkeypatch.setenv("EDGECHAIN_RESULTS", str(res))
    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("EdgeChain-RL")
    assert len(at.selectbox) == 2 and len(at.dataframe) >= 1
    monkeypatch.setenv("EDGECHAIN_RESULTS", str(tmp_path / "none"))
    at2 = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
    assert len(at2.warning) == 1
