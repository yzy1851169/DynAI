#!/usr/bin/env python3
"""Real ns-3 smoke test for a tiny DP-expanded training graph."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import generate_moe_training_graph
import moe_comm_spec
import moe_dispatcher
import moe_plan

REPO = Path(__file__).resolve().parents[3]
BINARY = REPO / "bin" / "SimAI_simulator"
TOPOLOGY = (
    REPO / "results/hbf/configs/topologies/A1_B1/network.txt"
)
BASE_CONFIG = REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"


def _inputs(root):
    selection = np.asarray(
        [[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=np.int16
    )
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2, world=2
    )
    plan_dir = root / "route"
    moe_plan.write_route_plan(plan_dir, plan)
    comm = moe_comm_spec.build_comm_spec(
        hidden=16,
        dispatch_dtype=moe_comm_spec.bf16_dtype(),
        combine_dtype=moe_comm_spec.bf16_dtype(),
    )
    comm_path = moe_comm_spec.write_comm_spec(root / "comm.json", comm)
    config = moe_dispatcher.default_config(
        "direct_ll", chunk_count=2, max_inflight_chunks=2
    )
    dispatcher = moe_dispatcher.write_dispatcher(
        root / "dispatcher.json", config
    )
    workload = root / "training.txt"
    workload.write_text(
        "HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 1 "
        "ep: 2 pp: 1 all_gpus: 4 mode: 1 vpp: 1 ga: 1 checkpoints: 0 "
        "checkpoint_initiates: 0 passes: 1 pp_comm: 0 stage_sizes: 4 "
        "moe_workload_version: 2\n"
        "4\n"
        "attention_0 0 10 ALLREDUCE 0 0 NONE 0 0 NONE 0 1\n"
        "moe_route_0 -2 2 ALLGATHER_EP 32 0 NONE 0 0 NONE 0 1\n"
        "moe_dispatch_0 -2 7 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
        "moe_expert_0 -2 100 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
    )
    timing = root / "timing.json"
    timing.write_text(json.dumps({
        "gpus_per_node": 2,
        "metadata": {"bytes": 32},
        "layers": {"0": {
            "attention_ns": 1000,
            "prepare_ns": 200,
            "permute_ns": 300,
            "expert_ns": 5000,
            "unpermute_ns": 400,
            "timing_scope": "pure_compute",
        }},
    }))
    profile = root / "profile.json"
    profile.write_text(json.dumps({
        "schema_version": 2,
        "status": "VALIDATED",
        "metadata": {"allgather_payload_bytes": 32},
        "host": {},
        "device": {"timing_scope": "STRUCTURAL"},
        "transport": {"mode": "legacy", "modes": {
            "direct_ll": {
                "timing_scope": "network_fct",
                "coverage": ["network_fct"],
            }
        }},
    }))
    return plan_dir, comm_path, dispatcher, workload, timing, profile


def main():
    if not BINARY.exists():
        raise SystemExit(f"missing ns-3 binary: {BINARY}")
    if not TOPOLOGY.exists():
        raise SystemExit(f"missing topology: {TOPOLOGY}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _inputs(root)
        output = root / "graph"
        graphs = generate_moe_training_graph.compile_training_assets(
            route_plan_dir=inputs[0],
            comm_spec_path=inputs[1],
            dispatcher_path=inputs[2],
            workload=inputs[3],
            output_dir=output,
            dp_world=2,
            dp_grad_bytes_per_layer=1024,
            timing_path=inputs[4],
            profile_path=inputs[5],
        )
        assert len(graphs) == 4
        config_text = BASE_CONFIG.read_text()
        config_text = config_text.replace(
            "PACKET_PAYLOAD_SIZE 9000", "PACKET_PAYLOAD_SIZE 1024"
        )
        config_text = config_text.replace(
            "/etc/astra-sim/simulation",
            str((root / "simulation").resolve()),
        )
        config = root / "SimAI.conf"
        config.parent.mkdir(parents=True, exist_ok=True)
        (root / "simulation").mkdir(exist_ok=True)
        config.write_text(config_text)
        stats = root / "moe_graph.csv"
        result = subprocess.run(
            [
                str(BINARY),
                "-w",
                str(output / "workload.txt"),
                "-n",
                str(TOPOLOGY),
                "-c",
                str(config),
            ],
            cwd=str(root),
            env={
                "SIMAI_MOE_GRAPH_STATS": str(stats),
                "PATH": "/usr/bin:/bin",
            },
            text=True,
            capture_output=True,
            timeout=600,
        )
        output_text = result.stdout + result.stderr
        assert result.returncode == 0, output_text
        assert "all passes finished" in output_text, output_text
        fct = root / "simulation" / "llama_hpn7_fct.txt"
        fct_lines = [
            line for line in fct.read_text().splitlines() if line.strip()
        ]
        expected_flows = sum(
            len(node.send_peers)
            for compiled in graphs
            for node in compiled.nodes
            if node.resource == "NETWORK"
        )
        assert expected_flows > 0
        assert len(fct_lines) == expected_flows, (
            len(fct_lines), expected_flows
        )
        assert stats.exists()
        kinds = stats.read_text()
        assert "COMM_ALLREDUCE" in kinds
        assert "COMM_DISPATCH" in kinds
        assert "COMM_COMBINE" in kinds
        assert ",DONE," in kinds


if __name__ == "__main__":
    main()
    print("PASS test_moe_graph_ns3_runtime")
