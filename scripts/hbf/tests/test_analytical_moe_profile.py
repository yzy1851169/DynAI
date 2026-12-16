#!/usr/bin/env python3
"""Integration test: Analytical consumes the validated MoE curve."""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HBF = ROOT / "scripts" / "hbf"
if str(HBF) not in sys.path:
    sys.path.insert(0, str(HBF))

import moe_comm_profile  # noqa: E402


PROFILE = """schema_version: 1
status: VALIDATED
source: TEST_FIXTURE
profile_id: analytical-fixture
metadata: {prepare_ns: 7, sync_ns: 29}
transport: {mode: legacy, per_flow_override: false, channel_mapping: UNKNOWN}
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 12000, p90: 12000}, effective_gbps: 0.68}
    - {per_peer_bytes: 8388608, collective_outgoing_bytes: 33554432, latency_ns: {p50: 120000, p90: 120000}, effective_gbps: 280.0}
"""


def _run(binary, workload, result_prefix):
    command = [
        str(binary),
        "-w", str(workload),
        "-g", "8",
        "-g_p_s", "8",
        "-nv", "360",
        "-nic", "48.5",
        "-n_p_s", "8",
        "-r", result_prefix,
    ]
    subprocess.run(
        command, cwd=ROOT, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    path = ROOT / "results" / (result_prefix + "EndToEnd.csv")
    with path.open() as stream:
        rows = list(csv.reader(stream))
    path.unlink()
    data = {}
    for row in rows:
        if row and row[0] in ("layer0", "layer1"):
            data[row[0]] = float(row[8])
    return data


def main():
    binary = ROOT / "bin/SimAI_analytical"
    if not binary.exists():
        raise SystemExit("SimAI_analytical is not built")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yaml_path = root / "profile.yaml"
        yaml_path.write_text(PROFILE)
        profile = moe_comm_profile.load_profile(
            yaml_path, required=True, ep=4
        )
        resolved = root / "profile.csv"
        moe_comm_profile.write_resolved_profile(resolved, profile, 4)
        workload = root / "workload.txt"
        workload.write_text(
            "HYBRID_TRANSFORMER_FWD_IN_BCKWD "
            "model_parallel_NPU_group: 2 ep: 4 pp: 1 vpp: 1 ga: 1 "
            "all_gpus: 8 checkpoints: 0 checkpoint_initiates: 0 pp_comm: 0 "
            f"moe_workload_version: 2 moe_comm_profile: {resolved}\n"
            "2\n"
            "layer0 0 100 ALLTOALL_EP 33554432 0 NONE 0 0 NONE 0 1\n"
            "layer1 0 100 ALLTOALL_EP 8192 0 NONE 0 0 NONE 0 1\n"
        )
        prefix = "test-analytical-moe-"
        values = _run(binary, workload, prefix)
        if values != {"layer0": 120.0, "layer1": 12.0}:
            raise SystemExit(
                "Analytical profile curve mismatch: %r (expected 120/12 us)"
                % values
            )
        # v2 AllToAllV needs a per-rank external plan. The Analytical backend
        # has no message-state machine, so it must refuse instead of silently
        # booking the zero comm size that the workload carries.
        ep_dir = root / "ep"
        ep_dir.mkdir()
        for rank in range(8):
            (ep_dir / ("rank_%d.csv" % rank)).write_text("0,0,0,0,0\n")
        v2 = root / "workload_v2.txt"
        v2.write_text(
            "HYBRID_TRANSFORMER_FWD_IN_BCKWD "
            "model_parallel_NPU_group: 2 ep: 4 pp: 1 vpp: 1 ga: 1 "
            "all_gpus: 8 checkpoints: 0 checkpoint_initiates: 0 pp_comm: 0 "
            f"moe_workload_version: 2 ep_matrix_dir: {ep_dir}\n"
            "1\n"
            "layer0 0 100 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
        )
        proc = subprocess.run(
            [str(binary), "-w", str(v2), "-g", "8", "-g_p_s", "8",
             "-nv", "360", "-nic", "48.5", "-n_p_s", "8",
             "-r", "test-analytical-v2-"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        text = proc.stdout.decode("utf-8", "replace")
        if proc.returncode == 0 or "ALLTOALLV_EP is not supported" not in text:
            raise SystemExit(
                "Analytical accepted v2 AllToAllV: rc=%d\n%s"
                % (proc.returncode, text[-800:])
            )
    print("PASS analytical MoE profile curve (120 us / 12 us) + v2 fail-closed")


if __name__ == "__main__":
    main()