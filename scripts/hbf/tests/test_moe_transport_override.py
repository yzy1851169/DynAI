#!/usr/bin/env python3
"""Integration test for validated per-flow transport overrides."""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
for path in (SCRIPT_DIR, ROOT / "aicb"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import generate_core_workloads as gen  # noqa: E402
import moe_comm_profile  # noqa: E402
import moe_plan  # noqa: E402
from simai_runner import run_simai  # noqa: E402

RESULTS = ROOT / "results" / "hbf"
TOPO = RESULTS / "configs/topologies/A2/network.txt"
CONF = ROOT / "astra-sim-alibabacloud/inputs/config/SimAI.conf"


def _profile(launch_ns, peers):
    return {
        "schema_version": 1,
        "status": "VALIDATED",
        "source": "TEST_FIXTURE",
        "profile_id": "transport-override",
        "metadata": {"prepare_ns": 0, "sync_ns": 0},
        "transport": {
            "mode": "measured",
            "algorithm": 1,
            "protocol": 0,
            "per_flow_override": True,
            "channel_mapping": "TRACE",
            "flows": [
                {
                    "peer": peer,
                    "min_bytes": 1,
                    "max_bytes": 10**12,
                    "algorithm": 1,
                    "protocol": 0,
                    "channel_id": 0,
                    "chunk_id": 0,
                    "launch_ns": launch_ns,
                }
                for peer in peers
            ],
        },
        "measurements": {
            "all_to_all_single": [{
                "per_peer_bytes": 2048,
                "collective_outgoing_bytes": 8192,
                "latency_ns": {"p50": 12000, "p90": 12000},
                "effective_gbps": 0.68,
            }]
        },
    }


def _assets(root, launch_ns, peers):
    root.mkdir(parents=True, exist_ok=True)
    plan = moe_plan.build_route_plan(
        np.random.default_rng(3).integers(0, 4, size=(1, 8, 2), dtype=np.int16),
        ep=4, tp=2, world=8, num_experts=4,
    )
    moe_plan.write_route_plan(root / "route", plan)
    raw = root / "profile.yaml"
    raw.write_text(yaml.safe_dump(_profile(launch_ns, peers), sort_keys=False))
    profile = moe_comm_profile.load_profile(raw, required=True, ep=4)
    resolved = root / "moe_comm_profile.csv"
    moe_comm_profile.write_resolved_profile(resolved, profile, 4)

    layer_profile = {
        "tokens": 8,
        "layers": {"0": {
            "attention_compute_ns": 1000,
            "attention_step_ns": 1000,
            "moe_route_compute_ns": 100,
            "moe_route_step_ns": 100,
            "moe_expert_compute_ns": 1000,
            "moe_expert_step_ns": 1000,
        }},
    }
    workload = root / "prefill.txt"
    result = gen.write_workload(
        workload, "moe", layer_profile, 2, 4, 1, 8, [4],
        root / "ep", 0, 16, moe_workload_version=2,
        metadata_bytes=8 * 4 * 4, comm_profile_path=resolved,
        rank_compute_dir=root / "compute",
    )
    layout = result[2]
    moe_plan.write_ep_matrices(
        root / "ep", plan,
        line_indices=[layout[0]["dispatch"]["row_index"]],
        op_indices=[0], activation_bytes=16, direction="C",
    )
    moe_plan.write_ep_matrices(
        root / "ep", plan,
        line_indices=[layout[0]["combine"]["row_index"]],
        op_indices=[1], activation_bytes=16, direction="CT", append=True,
    )
    gen.write_rank_compute_v2(
        root / "compute", plan, {"num_experts": 4, "hidden_size": 16,
                                "moe_intermediate_size": 32},
        2, 4, layout, gen.hardware_block("h20"), 1,
    )
    return workload


def _run(root, workload, tag):
    workdir = RESULTS / "runs/validation" / tag
    metrics = run_simai(
        repo_root=ROOT,
        workdir=workdir,
        workload=workload,
        topology=TOPO,
        ns3_conf_template=CONF,
        hbf_config=None,
        run_id=tag,
        phase="prefill",
        mtu=1024,
        contention=False,
        wormhole=False,
        timeout=300,
        input_paths={"workload": workload, "profile": root / "moe_comm_profile.csv"},
        capabilities={"transport_override": True},
        versions={"metrics_schema": "2.2"},
        expected_flows=None,
    )
    result = (metrics["status"], metrics.get("phase_ms"),
              metrics.get("fct_rows"))
    shutil.rmtree(workdir, ignore_errors=True)
    return result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        fast_root = base / "fast"
        fast = _assets(fast_root, 1000, range(8))
        status, fast_ms, fast_flows = _run(fast_root, fast, "transport_fast")
        assert status == "OK" and fast_flows > 0, (status, fast_flows)

        slow_root = base / "slow"
        slow = _assets(slow_root, 7200, range(8))
        status, slow_ms, slow_flows = _run(slow_root, slow, "transport_slow")
        assert status == "OK" and slow_flows == fast_flows
        assert fast_ms < slow_ms, (fast_ms, slow_ms)

        bad_root = base / "bad"
        bad = _assets(bad_root, 1000, [0])
        status, _, _ = _run(bad_root, bad, "transport_missing")
        assert status != "OK"
    print(
        "PASS per-flow transport override fast=%.3f ms slow=%.3f ms"
        % (fast_ms, slow_ms)
    )


if __name__ == "__main__":
    main()