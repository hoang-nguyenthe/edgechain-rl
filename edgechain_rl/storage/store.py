"""Lưu trữ kết quả (R17): chỉ mục SQLite + chuỗi thời gian Parquet, khóa (config hash, chính sách, seed).

Cấu trúc thư mục ``root``:
    results.db                  — bảng runs, metrics (dạng dài), blocks (sổ cái blockchain của từng lần chạy)
    timeseries/<run_id>.parquet — chuỗi thời gian theo slot (mức sử dụng CPU/băng thông, hàng đợi, tác vụ…)
run_id = "<config_hash>_<policy>_<seed>": chạy lại cùng khóa sẽ ghi đè.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..config import Config, config_hash, config_to_dict

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, config_hash TEXT, scenario TEXT, policy TEXT, seed INTEGER, horizon INTEGER,
    created_at REAL, wall_s REAL, config_json TEXT, ts_path TEXT);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT, name TEXT, value REAL, PRIMARY KEY (run_id, name));
CREATE TABLE IF NOT EXISTS blocks (
    run_id TEXT, chain TEXT, kind TEXT, height INTEGER, slot INTEGER, prev_hash TEXT, hash TEXT, root TEXT,
    root_kind TEXT, n_tx INTEGER, proposer INTEGER, body TEXT, PRIMARY KEY (run_id, chain, height));
CREATE INDEX IF NOT EXISTS idx_runs_key ON runs(config_hash, policy, seed);
"""


def make_run_id(cfg: Config, policy: str, seed: int) -> str:
    return f"{config_hash(cfg)}_{policy}_{seed}"


class ResultStore:
    def __init__(self, root: str = "results"):
        self.root = Path(root)
        (self.root / "timeseries").mkdir(parents=True, exist_ok=True)
        self.db = self.root / "results.db"
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db)

    # ------------------------------------------------------------------ ghi
    def save_run(self, cfg: Config, result, save_timeseries: bool = True, save_ledger: bool = True) -> str:
        """Lưu một ``RunResult``. Trả về run_id."""
        rid = make_run_id(cfg, result.policy, result.seed)
        ts_path = ""
        if save_timeseries and result.timeseries is not None and len(result.timeseries):
            ts_path = str(self.root / "timeseries" / f"{rid}.parquet")
            result.timeseries.to_parquet(ts_path, index=False)
        with self._conn() as c:
            c.execute("DELETE FROM metrics WHERE run_id=?", (rid,))
            c.execute("DELETE FROM blocks WHERE run_id=?", (rid,))
            c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (rid, config_hash(cfg), cfg.name, result.policy, int(result.seed),
                       int(result.summary.get("slots", 0)), time.time(), float(result.wall_s),
                       json.dumps(config_to_dict(cfg), default=str), ts_path))
            c.executemany("INSERT INTO metrics VALUES (?,?,?)",
                          [(rid, k, float(v)) for k, v in result.summary.items() if v is not None])
            if save_ledger and result.ledger_rows:
                c.executemany("INSERT INTO blocks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                              [(rid, b["chain"], b["kind"], b["height"], b["slot"], b["prev_hash"], b["hash"],
                                b["root"], b["root_kind"], b["n_tx"], b["proposer"], json.dumps(b["body"]))
                               for b in result.ledger_rows])
        return rid

    # ------------------------------------------------------------------ đọc
    def runs(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql("SELECT run_id, config_hash, scenario, policy, seed, horizon, created_at, wall_s, "
                               "ts_path FROM runs ORDER BY scenario, policy, seed", c)

    def metrics(self, wide: bool = True) -> pd.DataFrame:
        with self._conn() as c:
            m = pd.read_sql("SELECT m.run_id, r.scenario, r.policy, r.seed, r.config_hash, m.name, m.value "
                            "FROM metrics m JOIN runs r USING(run_id)", c)
        if not wide or m.empty:
            return m
        w = m.pivot_table(index=["run_id", "scenario", "policy", "seed", "config_hash"], columns="name",
                          values="value").reset_index()
        w.columns.name = None
        return w

    def timeseries(self, run_id: str) -> pd.DataFrame:
        with self._conn() as c:
            row = c.execute("SELECT ts_path FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row or not row[0]:
            raise KeyError(f"không có chuỗi thời gian cho {run_id}")
        return pd.read_parquet(row[0])

    def config_json(self, run_id: str) -> Dict:
        with self._conn() as c:
            row = c.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def blocks(self, run_id: str, chain: Optional[str] = None) -> List[Dict]:
        q = "SELECT chain, kind, height, slot, prev_hash, hash, root, root_kind, n_tx, proposer, body FROM blocks WHERE run_id=?"
        args = [run_id]
        if chain:
            q += " AND chain=?"
            args.append(chain)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY chain, height", args).fetchall()
        keys = ["chain", "kind", "height", "slot", "prev_hash", "hash", "root", "root_kind", "n_tx", "proposer", "body"]
        out = []
        for r in rows:
            d = dict(zip(keys, r))
            d["body"] = json.loads(d["body"])
            out.append(d)
        return out

    def export_csv(self, path: str) -> str:
        self.metrics(wide=True).to_csv(path, index=False)
        return path
