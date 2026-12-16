#!/usr/bin/env python3
"""Self-test for the MTU policy gate (AGENTS.md section 1).

Two things are verified:

1. `run_core_matrix.py --contention --mtu 32768` must be rejected before any
   simulation starts.
2. `validate_core_matrix.py` must fail `contention_requires_real_mtu` for a
   contention-marked run recorded above MTU 4096, and pass it at 1024.

Run: python3 scripts/hbf/test_mtu_policy.py
"""

import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNNER = os.path.join(REPO, "scripts", "hbf", "run_core_matrix.py")
VALIDATOR = os.path.join(REPO, "scripts", "hbf", "validate_core_matrix.py")


def test_cli_rejects_big_mtu_for_contention():
    """The gate must fire before the run starts (fast, no simulation)."""
    proc = subprocess.run(
        [sys.executable, RUNNER, "--contention", "--mtu", "32768"],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=120,
    )
    blob = proc.stdout + proc.stderr
    ok = proc.returncode != 0 and "implies --mtu <= 4096" in blob
    print(
        "%-42s %s (rc=%d)"
        % ("cli rejects --contention + MTU 32768", "PASS" if ok else "FAIL", proc.returncode)
    )
    return ok


def _write_case(root, mtu, contention_marked, tags):
    """Minimal dataset that exercises only the MTU guard."""
    runs = os.path.join(root, "runs", "case")
    os.makedirs(os.path.join(runs, "prefill"), exist_ok=True)
    metrics = {
        "mtu": mtu,
        "contention_marked": contention_marked,
        "tags": tags,
        "metrics_schema": "2.1",
    }
    metrics_rel = os.path.join("runs", "case", "prefill", "metrics.json")
    with open(os.path.join(root, metrics_rel), "w") as stream:
        json.dump(metrics, stream)

    row = {
        "run_id": "mtu-policy-case",
        "status": "OK",
        "model_family": "dense",
        "hbf_model_version": "spec-v1.1-stack",
        "metrics_schema": "2.1",
        "topology": "A1_B1",
        "model": "mtu-policy-test",
        "batch": 1,
        "routing_type": "none",
        "memory_mode": "HBM_ONLY",
        "nodes": 1,
        "gpus_per_node": 8,
        "world_size": 8,
        "prompt_tokens": 2048,
        "decode_tokens": 512,
        "parallel": {"tp": 2, "pp": 1, "ep": 1, "world": 8},
        "prefill_metrics": metrics_rel,
        "prefill_ep_comm_us": 0.0,
    }
    os.makedirs(os.path.join(root, "runs/core_matrix/summary"), exist_ok=True)
    with open(os.path.join(root, "runs/core_matrix/summary", "core_matrix_metrics.jsonl"), "w") as stream:
        stream.write(json.dumps(row) + "\n")
    return row


def _run_validator(root):
    proc = subprocess.run(
        [sys.executable, VALIDATOR, "--repo-root", REPO, "--results-dir", root],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=300,
    )
    blob = proc.stdout + proc.stderr
    start = blob.find("{")
    if start < 0:
        return None, blob
    try:
        report = json.loads(blob[start:])
    except ValueError:
        return None, blob
    for check in report.get("checks", []):
        if check.get("check") == "contention_requires_real_mtu":
            return check, blob
    return None, blob


def test_validator_guard():
    ok = True
    for mtu, expect_pass, label in (
        (32768, False, "guard fails contention run at MTU 32768"),
        (1024, True, "guard passes contention run at MTU 1024"),
    ):
        with tempfile.TemporaryDirectory() as root:
            _write_case(root, mtu, True, ["contention"])
            check, blob = _run_validator(root)
            if check is None:
                print("%-42s FAIL (check missing)\n%s" % (label, blob[-600:]))
                ok = False
                continue
            good = bool(check.get("passed")) == expect_pass
            print("%-42s %s" % (label, "PASS" if good else "FAIL"))
            ok = ok and good

    # Also make sure an unmarked run at 32768 is not flagged: the historical
    # 162-run matrix is exactly that shape and must keep passing.
    with tempfile.TemporaryDirectory() as root:
        _write_case(root, 32768, False, [])
        check, blob = _run_validator(root)
        good = check is not None and bool(check.get("passed"))
        print("%-42s %s" % ("unmarked run at MTU 32768 stays green", "PASS" if good else "FAIL"))
        ok = ok and good
    return ok


def main():
    results = [test_cli_rejects_big_mtu_for_contention(), test_validator_guard()]
    print("\n%s" % ("ALL PASS" if all(results) else "FAILURES PRESENT"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())