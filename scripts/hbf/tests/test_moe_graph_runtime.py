#!/usr/bin/env python3
"""Smoke test for v3 graph execution with the analytical backend.

The graph uses EP=1 so no point-to-point flow is issued.  This isolates graph
parsing, resource timing, pass completion and metrics from network delivery.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import generate_moe_graph
import moe_comm_spec
import moe_dispatcher
import moe_plan

REPO = Path(__file__).resolve().parents[3]
BINARY = REPO / "bin" / "SimAI_analytical"


def _write_inputs(root):
    selection = np.asarray([[[0], [0], [0], [0]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=1, tp=1, num_experts=1, world=1
    )
    plan_dir = root / "route"
    moe_plan.write_route_plan(plan_dir, plan)
    comm = moe_comm_spec.build_comm_spec(
        hidden=16,
        dispatch_dtype=moe_comm_spec.bf16_dtype(),
        combine_dtype=moe_comm_spec.bf16_dtype(),
    )
    comm_path = moe_comm_spec.write_comm_spec(root / "comm.json", comm)
    dispatcher = moe_dispatcher.default_config("megatron_non_overlap")
    dispatcher_path = moe_dispatcher.write_dispatcher(
        root / "dispatcher.json", dispatcher
    )
    workload = root / "workload.txt"
    workload.write_text(
        "DISTRIBUTED_INFERENCE model_parallel_NPU_group: 1 ep: 1 "
        "pp: 1 all_gpus: 1 mode: 1 vpp: 1 ga: 1 checkpoints: 0 "
        "checkpoint_initiates: 0 passes: 1 pp_comm: 0 stage_sizes: 4 "
        "moe_workload_version: 2\n"
        "4\n"
        "attention_0 0 10 ALLREDUCE 0 0 NONE 0 0 NONE 0 1\n"
        "moe_route_0 -2 2 ALLGATHER_EP 0 0 NONE 0 0 NONE 0 1\n"
        "moe_dispatch_0 -2 7 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
        "moe_expert_0 -2 100 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
    )
    timing = {
        "gpus_per_node": 1,
        "metadata": {"bytes": 8},
        "layers": {
            "0": {
                "attention_ns": 10,
                "prepare_ns": 2,
                "permute_ns": 3,
                "expert_ns": 100,
                "unpermute_ns": 4,
                "copy_ns": 5,
                "host_sync_ns": 7,
                "launch_ns": 2,
                "device_control_ns": 0,
                "timing_scope": "STRUCTURAL",
            }
        },
    }
    timing_path = root / "timing.json"
    timing_path.write_text(json.dumps(timing))
    return plan_dir, comm_path, dispatcher_path, workload, timing_path


def test_graph_runs_to_completion():
    if not BINARY.exists():
        raise SystemExit(f"missing analytical binary: {BINARY}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan, comm, dispatcher, workload, timing = _write_inputs(root)
        output = root / "graph"
        generate_moe_graph.compile_assets(
            route_plan_dir=plan,
            comm_spec_path=comm,
            dispatcher_path=dispatcher,
            workload=workload,
            output_dir=output,
            timing_path=timing,
        )
        stats = root / "moe_execution_metrics.csv"
        env = {"SIMAI_MOE_GRAPH_STATS": str(stats),
               "PATH": "/usr/bin:/bin"}
        result = subprocess.run(
            [
                str(BINARY),
                "-w",
                str(output / "workload.txt"),
                "-g",
                "1",
                "-g_p_s",
                "1",
                "-g_type",
                "H20",
            ],
            cwd=str(REPO),
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        output_text = result.stdout + result.stderr
        assert result.returncode == 0, output_text
        assert stats.exists(), output_text
        rows = stats.read_text().splitlines()
        assert any(",DONE," in row for row in rows), rows
        assert "GPU_GROUPED_GEMM" in stats.read_text()


def test_two_chunks_start_before_first_unpermute():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan, comm, _, workload, timing = _write_inputs(root)
        config = moe_dispatcher.default_config(
            "direct_ll", chunk_count=2, max_inflight_chunks=2
        )
        dispatcher = moe_dispatcher.write_dispatcher(
            root / "direct.json", config
        )
        profile = root / "profile.json"
        profile.write_text(json.dumps({
            "schema_version": 2,
            "status": "VALIDATED",
            "metadata": {"allgather_payload_bytes": 8},
            "host": {},
            "device": {"timing_scope": "STRUCTURAL"},
            "transport": {
                "mode": "legacy",
                "modes": {
                    "direct_ll": {
                        "timing_scope": "network_fct",
                        "coverage": ["network_fct"],
                    }
                },
            },
        }))
        output = root / "graph"
        generate_moe_graph.compile_assets(
            route_plan_dir=plan,
            comm_spec_path=comm,
            dispatcher_path=dispatcher,
            workload=workload,
            output_dir=output,
            timing_path=timing,
            profile_path=profile,
        )
        stats = root / "overlap.csv"
        result = subprocess.run(
            [str(BINARY), "-w", str(output / "workload.txt"),
             "-g", "1", "-g_p_s", "1", "-g_type", "H20"],
            cwd=str(REPO),
            env={"SIMAI_MOE_GRAPH_STATS": str(stats),
                 "PATH": "/usr/bin:/bin"},
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        expert_starts = []
        unpermute_done = []
        for line in stats.read_text().splitlines()[1:]:
            cells = line.split(",")
            if cells[2] == "GPU_GROUPED_GEMM" and cells[7] == "START":
                expert_starts.append(int(cells[9]))
            if cells[2] == "GPU_UNPERMUTE" and cells[7] == "DONE":
                unpermute_done.append(int(cells[10]))
        assert len(expert_starts) == 2
        assert len(unpermute_done) == 2
        assert min(expert_starts) < max(unpermute_done)
        assert max(expert_starts) < min(unpermute_done)

        constrained = moe_dispatcher.DispatcherConfig(
            mode="direct_ll",
            chunk_count=2,
            max_inflight_chunks=2,
            metadata_allgather=False,
            host_metadata_sync=False,
            host_enqueue=False,
            device_control=True,
            issue_policy="alltoall_first",
            sm_demand=64,
        )
        constrained_path = moe_dispatcher.write_dispatcher(
            root / "direct_sm64.json", constrained
        )
        output2 = root / "graph_sm64"
        generate_moe_graph.compile_assets(
            route_plan_dir=plan,
            comm_spec_path=comm,
            dispatcher_path=constrained_path,
            workload=workload,
            output_dir=output2,
            timing_path=timing,
            profile_path=profile,
        )
        stats2 = root / "overlap_sm64.csv"
        result = subprocess.run(
            [str(BINARY), "-w", str(output2 / "workload.txt"),
             "-g", "1", "-g_p_s", "1", "-g_type", "H20"],
            cwd=str(REPO),
            env={
                "SIMAI_MOE_GRAPH_STATS": str(stats2),
                "SIMAI_GPU_SM_CAPACITY": "64",
                "PATH": "/usr/bin:/bin",
            },
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        intervals = {}
        for line in stats2.read_text().splitlines()[1:]:
            cells = line.split(",")
            if cells[2] != "GPU_GROUPED_GEMM":
                continue
            node_id = int(cells[1])
            intervals.setdefault(node_id, {})[cells[7]] = int(cells[10])
        ordered = sorted(
            ((item["START"], item["DONE"]) for item in intervals.values()),
            key=lambda item: item[0],
        )
        assert len(ordered) == 2
        assert ordered[0][1] <= ordered[1][0]


def main():
    test_graph_runs_to_completion()
    print("PASS test_graph_runs_to_completion")
    test_two_chunks_start_before_first_unpermute()
    print("PASS test_two_chunks_start_before_first_unpermute")
    print("all MoE graph runtime tests passed")


if __name__ == "__main__":
    main()
