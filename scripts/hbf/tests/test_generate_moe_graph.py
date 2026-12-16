#!/usr/bin/env python3
"""End-to-end tests for the v3 graph asset compiler."""

import json
import tempfile
from pathlib import Path

import numpy as np

import generate_moe_graph
import moe_comm_spec
import moe_dispatcher
import moe_execution_graph
import moe_plan


def _plan():
    selection = np.asarray(
        [[[0, 0], [0, 1], [2, 3], [1, 2]]], dtype=np.int16
    )
    return moe_plan.build_route_plan(
        selection, ep=4, tp=1, num_experts=4, world=4
    )


def _workload(path):
    path.write_text(
        "DISTRIBUTED_INFERENCE model_parallel_NPU_group: 1 ep: 4 "
        "pp: 1 all_gpus: 4 mode: 1 vpp: 1 ga: 1 checkpoints: 0 "
        "checkpoint_initiates: 0 passes: 1 pp_comm: 0 stage_sizes: 1 "
        "moe_workload_version: 2 ep_matrix_dir: /tmp/ignored\n"
        "4\n"
        "attention_0 0 10 ALLREDUCE 0 0 NONE 0 0 NONE 0 1\n"
        "moe_route_0 -2 2 ALLGATHER_EP 128 0 NONE 0 0 NONE 0 1\n"
        "moe_dispatch_0 -2 7 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
        "moe_expert_0 -2 100 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
    )


def _assets(root):
    plan = _plan()
    plan_dir = root / "route"
    moe_plan.write_route_plan(plan_dir, plan)
    comm = moe_comm_spec.build_comm_spec(
        hidden=16,
        dispatch_dtype=moe_comm_spec.fp8_scaled_dtype(),
        combine_dtype=moe_comm_spec.bf16_dtype(),
        alignment_bytes=8,
    )
    comm_path = moe_comm_spec.write_comm_spec(root / "comm.json", comm)
    dispatcher = moe_dispatcher.default_config("megatron_non_overlap")
    dispatcher_path = moe_dispatcher.write_dispatcher(
        root / "dispatcher.json", dispatcher
    )
    workload = root / "workload.txt"
    _workload(workload)
    timing = {
        "gpus_per_node": 4,
        "metadata": {"bytes": 8 * plan.num_experts * plan.ep},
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
                "device_control_ns": 6,
                "timing_scope": "pure_compute",
            }
        },
    }
    timing_path = root / "timing.json"
    timing_path.write_text(json.dumps(timing))
    return plan_dir, comm_path, dispatcher_path, workload, timing_path


def test_compile_assets_and_switch_header():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan_dir, comm, dispatcher, workload, timing = _assets(root)
        output = root / "graph"
        graphs = generate_moe_graph.compile_assets(
            route_plan_dir=plan_dir,
            comm_spec_path=comm,
            dispatcher_path=dispatcher,
            workload=workload,
            output_dir=output,
            timing_path=timing,
        )
        assert len(graphs) == 4
        header = (output / "workload.txt").read_text().splitlines()[0]
        assert "moe_workload_version: 3" in header
        assert "moe_graph_dir:" in header
        assert (output / "graph.json").exists()
        assert (output / "graph.sha256").exists()
        loaded = moe_execution_graph.load_graph_tsv(
            output / "rank_0.graph.tsv"
        )
        assert loaded.dispatcher == "megatron_non_overlap"
        assert loaded.nodes[1].kind == "GPU_PREPARE"
        assert loaded.nodes[1].duration_ns == 2


def test_per_rank_timing_override():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan_dir, comm, dispatcher, workload, timing = _assets(root)
        dataflow = root / "dataflow"
        header, rows = workload.read_text().split("\n", 1)
        workload.write_text(f"{header} dataflow_dir: {dataflow}\n{rows}")
        for rank in range(4):
            rank_dir = dataflow / f"rank_{rank}"
            rank_dir.mkdir(parents=True)
            (rank_dir / "op_table.txt").write_text(
                "schema_version 1\n"
                "op attention_0 layer 0\n"
                "op moe_route_0 layer 0\n"
                "op moe_dispatch_0 layer 0\n"
                "op moe_expert_0 layer 0\n"
            )
        payload = json.loads(timing.read_text())
        payload["ranks"] = {
            "2": {
                "layers": {
                    "0": dict(payload["layers"]["0"], expert_ns=999)
                }
            }
        }
        timing.write_text(json.dumps(payload))
        output = root / "graph_rank_timing"
        graphs = generate_moe_graph.compile_assets(
            route_plan_dir=plan_dir,
            comm_spec_path=comm,
            dispatcher_path=dispatcher,
            workload=workload,
            output_dir=output,
            timing_path=timing,
        )
        for graph in graphs:
            assert {
                node.kind: node.dataflow_op for node in graph.nodes
                if node.dataflow_op >= 0
            } == {"GPU_ATTENTION": 0, "GPU_PREPARE": 1, "GPU_GROUPED_GEMM": 3}
        rank0 = moe_execution_graph.load_graph_tsv(
            output / "rank_0.graph.tsv"
        )
        rank2 = moe_execution_graph.load_graph_tsv(
            output / "rank_2.graph.tsv"
        )
        expert0 = [
            node.duration_ns for node in rank0.nodes
            if node.kind == "GPU_GROUPED_GEMM"
        ][0]
        expert2 = [
            node.duration_ns for node in rank2.nodes
            if node.kind == "GPU_GROUPED_GEMM"
        ][0]
        assert expert0 < 100
        assert expert2 > expert0


def test_direct_mode_requires_validated_profile():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan_dir, comm, _, workload, timing = _assets(root)
        direct = moe_dispatcher.default_config(
            "direct_ll", chunk_count=2, max_inflight_chunks=2
        )
        dispatcher = moe_dispatcher.write_dispatcher(
            root / "direct.json", direct
        )
        profile = root / "profile.json"
        profile.write_text(json.dumps({
            "schema_version": 2,
            "status": "NOT_VALIDATED",
            "metadata": {},
            "host": {},
            "device": {},
            "transport": {},
        }))
        try:
            generate_moe_graph.compile_assets(
                route_plan_dir=plan_dir,
                comm_spec_path=comm,
                dispatcher_path=dispatcher,
                workload=workload,
                output_dir=root / "rejected",
                timing_path=timing,
                profile_path=profile,
            )
        except moe_dispatcher.DispatcherError as exc:
            assert "VALIDATED" in str(exc)
        else:
            raise AssertionError("unvalidated direct graph was accepted")


def test_header_rewrite_drops_stale_graph_dir():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "source.txt"
        source.write_text(
            "DISTRIBUTED_INFERENCE mode: 1 "
            "moe_workload_version: 2 moe_graph_dir: /stale "
            "stage_sizes: 1\n4\n"
        )
        target = root / "target.txt"
        generate_moe_graph.rewrite_workload(
            source, target, root / "new_graph"
        )
        header = target.read_text().splitlines()[0]
        assert "/stale" not in header
        assert "moe_workload_version: 3" in header
        assert str((root / "new_graph").resolve()) in header


def main():
    for test in (
        test_compile_assets_and_switch_header,
        test_per_rank_timing_override,
        test_direct_mode_requires_validated_profile,
        test_header_rewrite_drops_stale_graph_dir,
    ):
        test()
        print("PASS", test.__name__)
    print("all MoE graph compiler tests passed")


if __name__ == "__main__":
    main()
