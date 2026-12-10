"""Ledger integrity (protocol §6): run with ledger, save to SQLite, verify via CLI + programmatic tamper tests."""
import copy, subprocess, sys, os
from pathlib import Path
EV = Path(__file__).resolve().parents[1]
REPO = EV / "edgechain_rl_repo"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(EV / "scripts"))
from edgechain_rl.config import load_config
from edgechain_rl.runner import run_episode
from edgechain_rl.storage.store import ResultStore
from edgechain_rl.chain.ledger import verify_rows
from run_eval import get_policy

store_dir = EV / "ledger_store"
store = ResultStore(str(store_dir))
lines, counts = [], dict(runs=0, chains=0, blocks=0, iot_blocks=0, fl_blocks=0, tx=0, cli_ok=0,
                         tamper_tests=0, tamper_detected=0)
env = dict(os.environ, PYTHONPATH=str(REPO))
for sc in ["S1", "S2", "S3", "S4", "S5"]:
    cfg = load_config(sc)
    for pname in ["PPO-s1", "FIXED"]:
        pol = get_policy(pname)
        for seed in [1000, 1001]:
            res = run_episode(cfg, pol, seed, record=False, ledger=True, policy_name=pname)
            rid = store.save_run(cfg, res, save_timeseries=False, save_ledger=True)
            rows = store.blocks(rid)
            reps = verify_rows(rows)
            counts["runs"] += 1; counts["chains"] += len(reps); counts["blocks"] += len(rows)
            counts["iot_blocks"] += sum(r["kind"] == "iot" for r in rows); counts["fl_blocks"] += sum(r["kind"] != "iot" for r in rows)
            counts["tx"] += sum(int(r["n_tx"]) for r in rows if r["kind"] == "iot")
            cp = subprocess.run([sys.executable, "-m", "edgechain_rl", "verify-ledger", "--results", str(store_dir),
                                 "--run-id", rid, "--tamper-demo"], capture_output=True, text=True, env=env, cwd=str(REPO))
            ok = cp.returncode == 0 and "TAMPERING DETECTED" in cp.stdout
            counts["cli_ok"] += int(cp.returncode == 0)
            # programmatic tamper tests
            tests = {}
            iot = [i for i, b in enumerate(rows) if b["kind"] == "iot" and b["n_tx"] > 0]
            fl = [i for i, b in enumerate(rows) if b["kind"] != "iot"]
            same = [k for k in iot if rows[k]["chain"] == rows[iot[0]]["chain"]]
            i = same[len(same) // 2 - 1]
            b1 = copy.deepcopy(rows); b1[i]["body"][0][2] = int(b1[i]["body"][0][2]) - 1; tests["iot_body_drop_tx"] = b1
            b2 = copy.deepcopy(rows); b2[i]["proposer"] = int(b2[i]["proposer"]) + 1; tests["iot_header_proposer"] = b2
            b3 = copy.deepcopy(rows); b3[i]["slot"] = int(b3[i]["slot"]) + 1; tests["iot_header_slot"] = b3
            j = next(k for k in iot if k > i and rows[k]["chain"] == rows[i]["chain"])
            # reorder two blocks in the chain: swap content between two heights (keep height field).
            # (Just reordering the stored ROWS is not tampering: the verifier sorts by height.)
            b4 = copy.deepcopy(rows)
            hi, hj = b4[i]["height"], b4[j]["height"]
            b4[i], b4[j] = b4[j], b4[i]
            b4[i]["height"], b4[j]["height"] = hi, hj
            tests["iot_reorder"] = b4
            if fl:
                f = fl[len(fl) // 2]
                b5 = copy.deepcopy(rows)
                body = b5[f]["body"]
                if body:
                    rec = body[0]
                    if isinstance(rec, list):
                        rec[-1] = (rec[-1] + 1) if isinstance(rec[-1], (int, float)) else str(rec[-1]) + "x"
                    elif isinstance(rec, dict):
                        rec["n_samples"] = int(rec.get("n_samples", 0)) + 1000   # inflate the sample count of the update
                    tests["fl_record_edit"] = b5
                b6 = copy.deepcopy(rows); del b6[f]; tests["fl_delete_block"] = b6
            det = {}
            for name, bad in tests.items():
                d = not all(r.ok for r in verify_rows(bad))
                det[name] = d
                counts["tamper_tests"] += 1; counts["tamper_detected"] += int(d)
            all_ok = all(r.ok for r in reps)
            lines.append(f"{rid} | {sc} {pname} seed {seed} | chains {len(reps)} ({'all OK' if all_ok else 'FAIL'}), "
                         f"blocks {len(rows)}, CLI rc={cp.returncode}, CLI tamper-demo detected={'TAMPERING DETECTED' in cp.stdout} | "
                         + ", ".join(f"{k}:{'detected' if v else 'MISSED'}" for k, v in det.items()))
            if sc == "S1" and pname == "FIXED" and seed == 1000:
                sample_cli = cp.stdout
hdr = ["Ledger integrity check — EdgeChain-RL (protocol §6)",
       f"Sample: S1-S5 x {{PPO-s1, FIXED}} x seed {{1000, 1001}} = {counts['runs']} runs, ledger=true, saved to SQLite ({store_dir.name}/results.db)",
       "Total: " + ", ".join(f"{k}={v}" for k, v in counts.items()), ""]
txt = "\n".join(hdr + lines + ["", "Example CLI output (S1, FIXED, seed 1000):", sample_cli])
(EV / "out").mkdir(exist_ok=True)
(EV / "out" / "ledger_check.txt").write_text(txt)
print("\n".join(hdr))
