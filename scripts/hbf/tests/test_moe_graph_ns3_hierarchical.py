#!/usr/bin/env python3
"""Real ns-3 regression for the hierarchical (local/inter/scatter) path."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import generate_moe_graph
import moe_comm_spec
import moe_dispatcher
import moe_execution_graph as execution
import moe_plan

REPO = Path(__file__).resolve().parents[3]
BINARY = REPO / "bin" / "SimAI_simulator"
TOPOLOGY = (
    REPO / "results/hbf/configs/topologies/A1_B1/network.txt"
)
BASE_CONFIG = REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"


def _inputs(root):
    # Two experts per node: destinations (src + 2) % 4 are remote and
    # (src + 1) % 4 are local for tokens 4..7, so every hop carries traffic.
    experts = [[0], [1], [2], [3], [1], [2], [3], [0]]
    selection = np.asarray([experts], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=4, tp=1, num_experts=4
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
        "hierarchical_ht", chunk_count=2, max_inflight_chunks=1
    )
    dispatcher = moe_dispatcher.write_dispatcher(
        root / "dispatcher.json", config
    )
    workload = root / "inference.txt"
    workload.write_text(
        "DISTRIBUTED_INFERENCE model_parallel_NPU_group: 1 ep: 4 "
        "pp: 1 all_gpus: 4 mode: 1 vpp: 1 ga: 1 checkpoints: 0 "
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
            "device_control_ns": 50,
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
            "hierarchical_ht": {
                "timing_scope": "network_fct",
                "coverage": ["network_fct"],
            }
        }},
    }))
    return plan_dir, comm_path, dispatcher, workload, timing, profile, comm, plan


def main():
    if not BINARY.exists():
        raise SystemExit(f"missing ns-3 binary: {BINARY}")
    if not TOPOLOGY.exists():
        raise SystemExit(f"missing topology: {TOPOLOGY}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _inputs(root)
        plan_dir, comm_path, dispatcher_path = inputs[0:3]
        workload, timing, profile = inputs[3:6]
        comm, plan = inputs[6], inputs[7]
        dataflow = root / "dataflow"
        dataflow.mkdir()
        (dataflow / "memory_topology.txt").write_text(
            "schema_version 1\n"
            "tier hbm kind hbm scope per_gpu domain 0 "
            "capacity_bytes 1048576 bandwidth_Bps 1000000000 latency_ns 0 cache 1\n"
        )
        for rank in range(plan.world):
            rank_dir = dataflow / f"rank_{rank}"
            rank_dir.mkdir()
            (rank_dir / "tensor_table.txt").write_text(
                "schema_version 1\n"
                "tensor kv.0.read bytes 128 bytes_per_pass 32 "
                "home hbm cacheable 0 lifetime request producer -1\n"
                "tensor kv.0.write bytes 32 home hbm cacheable 0 lifetime request producer 0\n"
            )
            (rank_dir / "op_table.txt").write_text(
                "schema_version 1\n"
                "op attention_0 layer 0 compute_ns 1000 inputs kv.0.read outputs kv.0.write deps -\n"
                "op moe_route_0 layer 0 compute_ns 1 inputs - outputs - deps attention_0\n"
                "op moe_expert_0 layer 0 compute_ns 1 inputs - outputs - deps moe_route_0\n"
            )
        header, rows = workload.read_text().split("\n", 1)
        header = header.replace("passes: 1", "passes: 2")
        workload.write_text(f"{header} dataflow_dir: {dataflow}\n{rows}")
        output = root / "graph"
        graphs = generate_moe_graph.compile_assets(
            route_plan_dir=plan_dir,
            comm_spec_path=comm_path,
            dispatcher_path=dispatcher_path,
            workload=workload,
            output_dir=output,
            timing_path=timing,
            profile_path=profile,
        )
        assert len(graphs) == 4
        kinds = {
            node.kind for compiled in graphs for node in compiled.nodes
        }
        for required in (
            "COMM_LOCAL_GATHER",
            "COMM_INTER_NODE",
            "COMM_LOCAL_SCATTER",
            "COMM_LOCAL_GATHER_COMBINE",
            "COMM_INTER_NODE_COMBINE",
            "COMM_LOCAL_SCATTER_COMBINE",
        ):
            assert required in kinds, required
        assert "COMM_DISPATCH" not in kinds

        # Inter-node bytes equal the remote part of the assignment matrix,
        # so no end-to-end duplicate flow is injected by the three hops.
        slot = comm.phase("FORWARD").dispatch.bytes_per_slot()
        dispatch = plan.layer(0).dispatch
        remote = sum(
            int(dispatch[src, dst]) * slot
            for src in range(4)
            for dst in range(4)
            if src // 2 != dst // 2
        )
        inter = sum(
            execution.graph_bytes(compiled, "COMM_INTER_NODE")
            for compiled in graphs
        )
        assert remote > 0
        assert inter == remote, (inter, remote)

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
                "SIMAI_DATAFLOW_STATS": str(root / "dataflow.csv"),
                "SIMAI_ACTIVATION_BLOCKING": "1",
                "PATH": "/usr/bin:/bin",
            },
            text=True,
            capture_output=True,
            timeout=900,
        )
        output_text = result.stdout + result.stderr
        assert result.returncode == 0, output_text
        assert "all passes finished" in output_text, output_text
        fct = root / "simulation" / "llama_hpn7_fct.txt"
        fct_lines = [
            line for line in fct.read_text().splitlines() if line.strip()
        ]
        expected_flows = 2 * sum(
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
        with (root / "dataflow.csv").open() as stream:
            ranks = list(csv.DictReader(stream))
        assert len(ranks) == plan.world
        assert all(int(row["hbm_read_bytes"]) == 288 for row in ranks)
        assert all(int(row["hbm_write_bytes"]) == 64 for row in ranks)
        assert all(int(row["op_wait_ns"]) == 288 for row in ranks)
        text = stats.read_text()
        for required in (
            "COMM_LOCAL_GATHER",
            "COMM_INTER_NODE",
            "COMM_LOCAL_SCATTER",
            "COMM_INTER_NODE_COMBINE",
        ):
            assert required in text, required
        assert ",DONE," in text


if __name__ == "__main__":
    main()
    print("PASS test_moe_graph_ns3_hierarchical")
