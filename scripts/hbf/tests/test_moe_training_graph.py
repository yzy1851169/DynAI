#!/usr/bin/env python3
"""Contract tests for DP-expanded MoE training graphs."""

import json
import tempfile
from pathlib import Path

import numpy as np

import moe_comm_spec
import moe_dispatcher
import moe_execution_graph as execution
import moe_plan
import moe_training_graph
import generate_moe_training_graph


def _plan():
    selection = np.asarray(
        [[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=np.int16
    )
    return moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2, world=2
    )


def _timing():
    return [execution.LayerTiming(
        attention_ns=10,
        prepare_ns=2,
        permute_ns=3,
        expert_ns=100,
        unpermute_ns=4,
        copy_ns=5,
        host_sync_ns=7,
        launch_ns=2,
        timing_scope="pure_compute",
    )]


def _config():
    return moe_dispatcher.default_config(
        "direct_ll", chunk_count=2, max_inflight_chunks=2
    )


def test_dp_peers_are_offset_and_allreduce_is_async():
    graphs = moe_training_graph.build_training_graphs(
        _plan(),
        moe_comm_spec.build_comm_spec(
            hidden=16,
            dispatch_dtype=moe_comm_spec.bf16_dtype(),
            combine_dtype=moe_comm_spec.bf16_dtype(),
        ),
        _config(),
        rank_timing=_timing(),
        dp_world=2,
        dp_grad_bytes_per_layer=1024,
    )
    assert len(graphs) == 4
    for item in graphs:
        assert item.world == 4
        assert item.phase == "TRAINING"
        reduces = [
            node for node in item.nodes
            if node.kind == "COMM_ALLREDUCE"
        ]
        assert len(reduces) == 1
        reduce_node = reduces[0]
        assert reduce_node.priority == 1
        assert item.rank not in reduce_node.send_peers
        assert len(reduce_node.send_peers) == 1
        assert all(value == 1024 for value in reduce_node.send_peers.values())
        expert_ids = [
            node.node_id for node in item.nodes
            if node.kind == "GPU_GROUPED_GEMM"
            and node.phase == "INPUT_GRADIENT"
        ]
        assert set(relative for relative in expert_ids).issubset(
            set(reduce_node.deps)
        )
        dispatch = [
            node for node in item.nodes
            if node.kind == "COMM_DISPATCH"
            and node.phase == "INPUT_GRADIENT"
        ]
        assert dispatch and all(node.priority == 0 for node in dispatch)
    assert graphs[0].node(
        [node.node_id for node in graphs[0].nodes
         if node.kind == "COMM_ALLREDUCE"][0]
    ).send_peers == {2: 1024}
    assert graphs[2].node(
        [node.node_id for node in graphs[2].nodes
         if node.kind == "COMM_ALLREDUCE"][0]
    ).send_peers == {0: 1024}


def test_training_graph_tsv_roundtrip():
    graph = moe_training_graph.build_training_graph(
        _plan(),
        moe_comm_spec.build_comm_spec(
            hidden=16,
            dispatch_dtype=moe_comm_spec.bf16_dtype(),
            combine_dtype=moe_comm_spec.bf16_dtype(),
        ),
        _config(),
        rank=0,
        rank_timing=_timing(),
        dp_world=2,
        dp_grad_bytes_per_layer=1024,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        execution.write_graphs(root, [graph])
        loaded = execution.load_graph_tsv(root / "rank_0.graph.tsv")
        assert loaded.canonical_dict()["nodes"] == (
            graph.canonical_dict()["nodes"]
        )


def test_training_asset_compiler_switches_header():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan = _plan()
        plan_dir = root / "route"
        moe_plan.write_route_plan(plan_dir, plan)
        comm = moe_comm_spec.build_comm_spec(
            hidden=16,
            dispatch_dtype=moe_comm_spec.bf16_dtype(),
            combine_dtype=moe_comm_spec.bf16_dtype(),
        )
        comm_path = moe_comm_spec.write_comm_spec(root / "comm.json", comm)
        config = _config()
        config_path = moe_dispatcher.write_dispatcher(
            root / "dispatcher.json", config
        )
        workload = root / "training.txt"
        workload.write_text(
            "HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 1 "
            "ep: 2 pp: 1 all_gpus: 4 mode: 1 vpp: 1 ga: 1 "
            "checkpoints: 0 checkpoint_initiates: 0 passes: 1 "
            "pp_comm: 0 stage_sizes: 4 moe_workload_version: 2\n"
            "4\n"
            "attention_0 0 10 ALLREDUCE 0 0 NONE 0 0 NONE 0 1\n"
            "moe_route_0 -2 2 ALLGATHER_EP 64 0 NONE 0 0 NONE 0 1\n"
            "moe_dispatch_0 -2 7 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
            "moe_expert_0 -2 100 ALLTOALLV_EP 0 0 NONE 0 0 NONE 0 1\n"
        )
        timing_path = root / "timing.json"
        timing_path.write_text(json.dumps({
            "gpus_per_node": 2,
            "metadata": {"bytes": 32},
            "layers": {"0": {
                "attention_ns": 10,
                "prepare_ns": 2,
                "permute_ns": 3,
                "expert_ns": 100,
                "unpermute_ns": 4,
                "timing_scope": "pure_compute",
            }},
        }))
        profile_path = root / "profile.json"
        profile_path.write_text(json.dumps({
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
        output = root / "out"
        graphs = generate_moe_training_graph.compile_training_assets(
            route_plan_dir=plan_dir,
            comm_spec_path=comm_path,
            dispatcher_path=config_path,
            workload=workload,
            output_dir=output,
            dp_world=2,
            dp_grad_bytes_per_layer=1024,
            timing_path=timing_path,
            profile_path=profile_path,
        )
        assert len(graphs) == 4
        header = (output / "workload.txt").read_text().splitlines()[0]
        assert "moe_workload_version: 3" in header
        assert "moe_graph_dir:" in header
        assert (output / "training_graph.json").exists()


def test_training_graph_follows_noncontiguous_binding():
    selection = np.asarray([[[0], [0]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2
    )
    # DP replicas interleaved with EP so no DP-first rank arithmetic works:
    # rank0=(ep1,dp0) rank1=(ep0,dp1) rank2=(ep0,dp0) rank3=(ep1,dp1).
    binding = moe_plan.RankBinding(
        world=4, tp=1, ep=2, dp=2, pp=1, node_size=2,
        tp_rank=(0, 0, 0, 0),
        ep_rank=(1, 0, 0, 1),
        dp_rank=(0, 1, 0, 1),
        pp_stage=(0, 0, 0, 0),
        node_id=(0, 0, 1, 1),
        local_rank=(0, 1, 0, 1),
    )
    compiled = moe_training_graph.build_training_graph(
        plan,
        moe_comm_spec.build_comm_spec(
            hidden=16,
            dispatch_dtype=moe_comm_spec.bf16_dtype(),
            combine_dtype=moe_comm_spec.bf16_dtype(),
        ),
        _config(),
        rank=2,
        rank_timing=_timing(),
        dp_world=2,
        dp_grad_bytes_per_layer=1024,
        binding=binding,
    )
    assert compiled.world == 4
    assert compiled.source == "BINDING_REMAP"
    dispatch = [
        node for node in compiled.nodes
        if node.kind == "COMM_DISPATCH"
    ]
    # rank0 owns expert0 for (ep1,dp0) and must send to rank2.
    assert {
        peer for node in dispatch for peer in node.recv_peers
    } == {0}
    assert not any(
        peer for node in dispatch for peer in node.send_peers
    )
    reduces = [
        node for node in compiled.nodes
        if node.kind == "COMM_ALLREDUCE"
    ]
    # DP peer of rank2=(ep0,dp0) is rank1=(ep0,dp1).
    assert set(reduces[0].send_peers) == {1}
    assert set(reduces[0].recv_peers) == {1}


def main():
    for test in (
        test_dp_peers_are_offset_and_allreduce_is_async,
        test_training_graph_tsv_roundtrip,
        test_training_asset_compiler_switches_header,
        test_training_graph_follows_noncontiguous_binding,
    ):
        test()
        print("PASS", test.__name__)
    print("all MoE training graph tests passed")


if __name__ == "__main__":
    main()
