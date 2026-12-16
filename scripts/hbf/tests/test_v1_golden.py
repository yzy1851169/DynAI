#!/usr/bin/env python3
"""Freeze and verify the legacy v1 MoE case."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from simai_runner import run_simai, v2_expected_flows  # noqa: E402

RESULTS = ROOT / "results" / "hbf"
GOLDEN = SCRIPT_DIR / "golden" / "moe_v1_a2_b1_prefill.json"
WORKLOAD = (
    RESULTS
    / "configs/workloads/core/A2/moe/qwen3-moe-235b-a22b/b1/uniform/prefill.txt"
)
EP_DIR = (
    RESULTS
    / "configs/ep_matrices/A2/moe/qwen3-moe-235b-a22b/b1/uniform/prefill"
)
TOPO = RESULTS / "configs/topologies/A2/network.txt"
CONF = ROOT / "astra-sim-alibabacloud/inputs/config/SimAI.conf"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree_sha(path):
    digest = hashlib.sha256()
    for file in sorted(Path(path).glob("*.csv")):
        digest.update(file.name.encode())
        digest.update(b"\0")
        digest.update(_sha(file).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _fct_semantic_sha(path):
    """Order-independent FCT fingerprint.

    Port allocation order is not part of the scientific result. Keep node
    endpoints, size, start/FCT/standalone timings and sort the rows.
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) != 8:
            continue
        sip, dip = int(fields[0], 16), int(fields[1], 16)
        size, start, fct, standalone = map(int, fields[4:8])
        rows.append((sip, dip, size, start, fct, standalone))
    rows.sort()
    digest = hashlib.sha256()
    for row in rows:
        digest.update(("%d,%d,%d,%d,%d,%d\n" % row).encode())
    return digest.hexdigest()


def _run(tag):
    workdir = RESULTS / "runs/validation" / tag
    metrics = run_simai(
        repo_root=ROOT,
        workdir=workdir,
        workload=WORKLOAD,
        topology=TOPO,
        ns3_conf_template=CONF,
        hbf_config=None,
        run_id=tag,
        phase="prefill",
        mtu=1024,
        contention=False,
        wormhole=False,
        timeout=1800,
        input_paths={"workload": WORKLOAD, "ep_matrix_dir": EP_DIR},
        capabilities={"moe_workload_version": 1, "legacy_golden": True},
        versions={"metrics_schema": "2.2"},
        expected_flows=7520,
        expected_passes=1,
    )
    fct = workdir / "ns3_fct_output_file.txt"
    expected = v2_expected_flows(workdir, [EP_DIR])
    record = {
        "status": metrics["status"],
        "workload_sha256": _sha(WORKLOAD),
        "ep_tree_sha256": _tree_sha(EP_DIR),
        "phase_ms": metrics.get("phase_ms"),
        "fct_rows": metrics.get("fct_rows"),
        "flows_created": metrics.get("flows_created"),
        "flows_completed": metrics.get("flows_completed"),
        "fct_sha256": _fct_semantic_sha(fct),
        "detailed_flow_plan": expected,
    }
    shutil.rmtree(workdir, ignore_errors=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-golden", action="store_true")
    args = parser.parse_args()
    if not WORKLOAD.is_file() or not EP_DIR.is_dir():
        raise SystemExit("legacy v1 workload/EP assets are missing")
    record = _run("moe_v1_golden_tmp")
    if record["status"] != "OK":
        raise SystemExit("v1 golden run failed: %r" % record)
    if args.write_golden:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print("wrote", GOLDEN)
        print(json.dumps(record, indent=1, sort_keys=True))
        return 0
    expected = json.loads(GOLDEN.read_text())
    mismatches = {
        key: (expected.get(key), record.get(key))
        for key in expected
        if expected.get(key) != record.get(key)
    }
    if mismatches:
        raise SystemExit("v1 golden mismatch: %r" % mismatches)
    print("PASS v1 golden phase=%s fct=%s" % (
        record["phase_ms"], record["fct_rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())