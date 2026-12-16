#!/usr/bin/env python3
"""Contract tests for MoE CommSpec, dispatcher and executable graph."""

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

import moe_comm_spec as spec
import moe_dispatcher as dispatcher
import moe_execution_graph as graph
import moe_plan


def _plan():
    selection = np.asarray(
        [
            [
                [0, 0],
                [0, 1],
                [2, 3],
                [1, 2],
            ]
        ],
        dtype=np.int16,
    )
    return moe_plan.build_route_plan(
        selection, ep=4, tp=1, num_experts=4, world=4
    )


def _layers(count=1):
    return [
        graph.LayerTiming(
            attention_ns=10,
            prepare_ns=2,
            permute_ns=3,
            expert_ns=100,
            unpermute_ns=4,
            copy_ns=5,
            host_sync_ns=7,
            launch_ns=2,
            device_control_ns=6,
            timing_scope="pure_compute",
        )
        for _ in range(count)
    ]


def _spec():
    return spec.build_comm_spec(
        hidden=16,
        dispatch_dtype=spec.fp8_scaled_dtype(),
        combine_dtype=spec.bf16_dtype(),
        alignment_bytes=8,
    )


def test_comm_spec_fp8_scale_and_independent_combine():
    comm = _spec()
    dispatch = comm.phase("FORWARD").dispatch
    combine = comm.phase("FORWARD").combine
    assert dispatch.bytes_per_slot() == 24
    assert combine.bytes_per_slot() == 32
    assert dispatch.bytes_for_slots(3) == 72
    assert combine.bytes_for_slots(3) == 96
    assert comm.payload("INPUT_GRADIENT", "dispatch", 1) == 24
    with tempfile.TemporaryDirectory() as tmp:
        path = spec.write_comm_spec(Path(tmp) / "comm.json", comm)
        loaded = spec.load_comm_spec(path)
        assert loaded.phase("FORWARD").combine.bytes_per_slot() == 32
        assert loaded.sha256


def test_comm_spec_rejects_scale_without_block():
    try:
        spec.DtypeSpec(element_bytes=1, scale_bytes=4)
    except spec.CommSpecError as exc:
        assert "scale_block" in str(exc)
    else:
        raise AssertionError("scale without block was accepted")


def test_dispatcher_defaults_and_profile_gate():
    baseline = dispatcher.default_config("megatron_non_overlap")
    assert baseline.metadata_allgather
    assert baseline.host_metadata_sync
    assert baseline.max_inflight_chunks == 1

    direct = dispatcher.default_config(
        "direct_ll", chunk_count=4, max_inflight_chunks=2
    )
    assert not direct.metadata_allgather
    assert not direct.host_enqueue
    assert direct.device_control
    try:
        dispatcher.validate_profile(
            direct, {"status": "NOT_VALIDATED"}
        )
    except dispatcher.DispatcherError as exc:
        assert "VALIDATED" in str(exc)
    else:
        raise AssertionError("unvalidated direct backend was accepted")
    dispatcher.validate_profile(
        direct,
        {
            "status": "VALIDATED",
            "transport": {"modes": {"direct_ll": {}}},
        },
    )


def _build(mode="megatron_non_overlap", chunks=1, inflight=1):
    plan = _plan()
    config = dispatcher.default_config(
        mode, chunk_count=chunks, max_inflight_chunks=inflight
    )
    return {
        rank: graph.build_inference_graph(
            plan,
            _spec(),
            config,
            rank=rank,
            rank_timing=_layers(),
            metadata_bytes=8 * plan.num_experts * plan.ep,
            gpus_per_node=4,
        )
        for rank in range(plan.world)
    }


def test_megatron_graph_has_metadata_sync_once_and_two_collectives():
    graphs = _build()
    for item in graphs.values():
        kinds = [node.kind for node in item.nodes]
        assert kinds.count("METADATA_ALLGATHER") == 1
        assert kinds.count("HOST_SYNC") == 1
        assert kinds.count("COMM_DISPATCH") == 1
        assert kinds.count("COMM_COMBINE") == 1
        metadata = [
            node for node in item.nodes
            if node.kind == "METADATA_ALLGATHER"
        ][0]
        assert len(metadata.send_peers) == 3
        assert all(value == 32 for value in metadata.send_peers.values())


def test_direct_graph_drops_host_path_and_supports_chunks():
    graphs = _build("direct_ll", chunks=2, inflight=2)
    for item in graphs.values():
        kinds = [node.kind for node in item.nodes]
        assert "METADATA_ALLGATHER" not in kinds
        assert "HOST_SYNC" not in kinds
        assert kinds.count("COMM_DISPATCH") == 2
        assert kinds.count("COMM_COMBINE") == 2


def test_dispatch_payload_is_conserved_across_ranks():
    graphs = _build()
    payload = _spec().phase("FORWARD").dispatch.bytes_per_slot()
    sent = sum(
        graph.graph_bytes(item, "COMM_DISPATCH")
        for item in graphs.values()
    )
    dispatch = _plan().layer(0).dispatch
    remote = int(dispatch.sum() - np.trace(dispatch))
    assert sent == remote * payload
    combine = sum(
        graph.graph_bytes(item, "COMM_COMBINE")
        for item in graphs.values()
    )
    combine_payload = _spec().phase("FORWARD").combine.bytes_per_slot()
    assert combine == remote * combine_payload


def test_hierarchical_hops_conserve_bytes_without_duplicates():
    direct = _build()
    hierarchical = _build("hierarchical_ht")
    direct_sent = sum(
        graph.graph_bytes(item, "COMM_DISPATCH")
        for item in direct.values()
    )
    hop_kinds = {
        "COMM_LOCAL_GATHER",
        "COMM_INTER_NODE",
        "COMM_LOCAL_SCATTER",
    }
    hop_sent = sum(
        sum(
            sum(node.send_peers.values())
            for node in item.nodes
            if node.kind in hop_kinds
        )
        for item in hierarchical.values()
    )
    # Two source ranks per node coalesce remote traffic; local direct traffic
    # remains unchanged.  Hop traffic must equal direct logical payload.
    assert hop_sent == direct_sent
    for item in hierarchical.values():
        ids = {node.node_id for node in item.nodes}
        for node in item.nodes:
            assert set(node.deps).issubset(ids)
            assert item.rank not in node.send_peers


def test_graph_tsv_roundtrip_and_hash():
    graphs = _build()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        graph.write_graphs(root, list(graphs.values()))
        assert (root / graph.GRAPH_JSON).exists()
        loaded = graph.load_graph_tsv(root / "rank_0.graph.tsv")
        assert loaded.canonical_dict()["nodes"] == (
            graphs[0].canonical_dict()["nodes"]
        )
        assert loaded.rank == graphs[0].rank
        assert loaded.dispatcher == graphs[0].dispatcher
        assert len((root / "graph.sha256").read_text().strip()) == 64


def test_epoch_boundary_drains_before_routing_switch():
    epoch0 = np.asarray([[[0], [1], [2], [3]]], dtype=np.int16)
    epoch1 = np.asarray([[[1], [0], [3], [2]]], dtype=np.int16)
    snapshots = [
        moe_plan.RoutingSnapshot(epoch=0, selection=epoch0),
        moe_plan.RoutingSnapshot(
            epoch=1, selection=epoch1, source="trace"
        ),
    ]
    plan = moe_plan.build_route_plan(
        epoch0, ep=4, tp=1, num_experts=4, routing_epochs=snapshots
    )
    config = dispatcher.default_config(
        "direct_ll", chunk_count=2, max_inflight_chunks=1
    )
    graphs = {
        rank: graph.build_inference_graph(
            plan,
            _spec(),
            config,
            rank=rank,
            rank_timing=_layers(),
            phase="FORWARD",
        )
        for rank in range(4)
    }
    compiled = graphs[0]
    boundaries = [
        node for node in compiled.nodes if node.kind == "EPOCH_BOUNDARY"
    ]
    assert len(boundaries) == 1
    assert boundaries[0].epoch == 1
    # The switch node drains every final unpermute of the old epoch.
    epoch0_finals = tuple(
        node.node_id for node in compiled.nodes
        if node.epoch == 0 and node.kind == "GPU_UNPERMUTE"
    )
    assert set(epoch0_finals) <= set(boundaries[0].deps)
    # The first node of the new epoch waits for the boundary.
    first_epoch1 = min(
        (node for node in compiled.nodes
         if node.epoch == 1 and node.layer == 0),
        key=lambda node: node.node_id,
    )
    assert first_epoch1.deps == (boundaries[0].node_id,)
    # Routing really changed: rank 0 talks to a different peer set.
    def dispatch_peers(epoch):
        return {
            peer
            for node in compiled.nodes
            if node.epoch == epoch and node.kind == "COMM_DISPATCH"
            for peer in node.send_peers
        }
    assert dispatch_peers(0) != dispatch_peers(1)
    # Chunk keys stay unique per epoch; an old in-flight chunk cannot alias
    # the same (layer, chunk) in a later epoch.
    chunk_keys = [
        (node.epoch, node.layer, node.chunk)
        for node in compiled.nodes if node.kind == "GPU_PERMUTE"
    ]
    assert len(chunk_keys) == len(set(chunk_keys))
    same_layout = [
        key for key in chunk_keys if key[1] == 0 and key[2] == 0
    ]
    assert len(same_layout) == 2 and same_layout[0] != same_layout[1]
    # Every rank sees the same switch so no rank runs ahead of the barrier.
    for rank_graph in graphs.values():
        assert any(
            node.kind == "EPOCH_BOUNDARY" for node in rank_graph.nodes
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rank_0.graph.tsv"
        path.write_text(graph.graph_tsv(compiled))
        loaded = graph.load_graph_tsv(path)
        assert [node.epoch for node in loaded.nodes] == [
            node.epoch for node in compiled.nodes
        ]


def test_wire_padding_bytes_and_expert_tokens_diverge():
    selection = np.zeros((1, 4, 1), dtype=np.int16)
    accepted_plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=2, compute_padding="capacity"
        ),
    )
    wired_plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=2, compute_padding="capacity",
            wire_padding=True,
        ),
    )
    config = dispatcher.default_config("direct_ll", chunk_count=1)

    def compile(plan):
        return graph.build_inference_graph(
            plan, _spec(), config, rank=1, rank_timing=_layers(),
            phase="FORWARD",
        )

    accepted = compile(accepted_plan)
    wired = compile(wired_plan)
    accepted_bytes = graph.graph_bytes(accepted, "COMM_DISPATCH")
    wired_bytes = graph.graph_bytes(wired, "COMM_DISPATCH")
    assert accepted_bytes > 0
    assert wired_bytes == 2 * accepted_bytes
    # The expert batch still sees only the accepted slot per source.
    def expert_duration(compiled):
        return [
            node.duration_ns for node in compiled.nodes
            if node.kind == "GPU_GROUPED_GEMM"
        ]
    assert expert_duration(accepted) == expert_duration(wired)


def test_bigmac_projection_nodes_and_comm_dimensions():
    # A one-token-per-rank ring: every rank both sends and receives, so the
    # wire bytes are non-zero and the dispatch/combine dimensions are visible.
    selection = np.asarray([[[1], [2], [3], [0]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=4, tp=1, num_experts=4
    )
    config = dataclasses.replace(
        dispatcher.default_config("direct_ll", chunk_count=1),
        projection="bigmac",
    )
    timing = [graph.LayerTiming(
        attention_ns=10, prepare_ns=2, permute_ns=3, expert_ns=100,
        unpermute_ns=4, copy_ns=5, host_sync_ns=7, launch_ns=2,
        device_control_ns=6, project_down_ns=11, project_up_ns=13,
        timing_scope="pure_compute",
    )]
    comm = spec.build_comm_spec(
        hidden=16,
        dispatch_dtype=spec.bf16_dtype(),
        combine_dtype=spec.bf16_dtype(),
        dispatch_dim=8,
        combine_dim=16,
    )
    compiled = graph.build_inference_graph(
        plan, comm, config, rank=0, rank_timing=timing, phase="FORWARD"
    )
    all_ranks = [
        graph.build_inference_graph(
            plan, comm, config, rank=rank, rank_timing=timing,
            phase="FORWARD",
        )
        for rank in range(4)
    ]
    downs = [
        node for node in compiled.nodes
        if node.kind == "GPU_PROJECT_DOWN"
    ]
    ups = [
        node for node in compiled.nodes if node.kind == "GPU_PROJECT_UP"
    ]
    assert len(downs) == 1 and len(ups) == 1
    assert downs[0].duration_ns == 11
    assert ups[0].duration_ns == 13
    for node in downs + ups:
        # Projections are device work, never an extra network flow.
        assert node.resource == "GPU"
        assert not node.send_peers and not node.recv_peers
    permute = next(
        node for node in compiled.nodes if node.kind == "GPU_PERMUTE"
    )
    unpermute = next(
        node for node in compiled.nodes if node.kind == "GPU_UNPERMUTE"
    )
    assert permute.deps == (downs[0].node_id,)
    assert unpermute.deps == (ups[0].node_id,)
    # Communication dimension comes from CommSpec, not from the projection
    # node: dispatch carries the reduced dim, combine the expanded one.
    dispatch_bytes = sum(
        graph.graph_bytes(item, "COMM_DISPATCH") for item in all_ranks
    )
    combine_bytes = sum(
        graph.graph_bytes(item, "COMM_COMBINE") for item in all_ranks
    )
    assert dispatch_bytes > 0 and combine_bytes > 0
    assert combine_bytes == 2 * dispatch_bytes


def test_shape_profile_wins_and_scales_exactly_once():
    import moe_gemm_profile

    # Two experts, two tokens each, so rank 0 owns 2 of 4 assignments.
    selection = np.asarray([[[0], [1], [0], [1]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2
    )
    assert plan.layer(0).incoming_tokens.tolist() == [2, 2]
    config = dispatcher.default_config("direct_ll", chunk_count=1)
    timing = _layers()
    timing[0] = dataclasses.replace(timing[0], expert_ns=1000000)

    def expert_node(profile_entries):
        compiled = graph.build_inference_graph(
            plan, _spec(), config, rank=0, rank_timing=timing,
            phase="FORWARD", gemm_profile=profile_entries,
        )
        return next(
            node for node in compiled.nodes
            if node.kind == "GPU_GROUPED_GEMM"
        )

    exact = expert_node([
        moe_gemm_profile.GemmProfileEntry(
            tokens=2, top_k=1, local_experts=1, hidden=0,
            intermediate=0, backend="X", duration_ns=1000,
        )
    ])
    # Profile beats the rank override and keeps its measured scope.
    assert exact.duration_ns == 1000
    assert exact.timing_scope == "kernel_e2e"

    scaled = expert_node([
        moe_gemm_profile.GemmProfileEntry(
            tokens=6, top_k=1, local_experts=1, hidden=0,
            intermediate=0, backend="X", duration_ns=3000,
        )
    ])
    # rank 0 owns 2 of 4 assignments; 3000 * 2/6 = 1000.  A second route
    # scale (2/4) would give 500 and is exactly the double-count bug.
    assert scaled.duration_ns == 1000
    assert scaled.timing_scope == "kernel_e2e"

    fallback = expert_node(())
    # No profile: the explicit override still uses the legacy route model.
    assert fallback.duration_ns == 500000
    assert fallback.timing_scope == "pure_compute"


def test_padding_enters_gemm_shape_exactly_once():
    import moe_gemm_profile

    # Three attempts on expert 0 and one on expert 1; capacity 2 keeps two
    # expert-0 tokens, drops one, and pads expert 1 back to two slots.
    selection = np.asarray([[[0], [1], [0], [0]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=2, compute_padding="capacity"
        ),
    )
    assert plan.layer(0).incoming_tokens.tolist() == [2, 1]
    assert plan.layer(0).padding_tokens_for_rank(1, 2) == 1
    config = dispatcher.default_config("direct_ll", chunk_count=1)
    timing = _layers()
    timing[0] = dataclasses.replace(timing[0], expert_ns=1000000)
    compiled = graph.build_inference_graph(
        plan, _spec(), config, rank=1, rank_timing=timing,
        phase="FORWARD",
        gemm_profile=[
            moe_gemm_profile.GemmProfileEntry(
                tokens=2, top_k=1, local_experts=1, hidden=0,
                intermediate=0, backend="X", duration_ns=1000,
            )
        ],
    )
    expert = next(
        node for node in compiled.nodes
        if node.kind == "GPU_GROUPED_GEMM"
    )
    # One accepted token + one padded slot = the measured 2-token shape.
    assert expert.duration_ns == 1000


def test_blocking_host_sync_holds_until_d2h_completes():
    plan = _plan()
    config = dispatcher.default_config("megatron_non_overlap")
    compiled = graph.build_inference_graph(
        plan, _spec(), config, rank=0, rank_timing=_layers(),
        phase="FORWARD",
    )
    sync = next(
        node for node in compiled.nodes if node.kind == "HOST_SYNC"
    )
    d2h = next(
        node for node in compiled.nodes if node.kind == "COPY_D2H"
    )
    prepare = next(
        node for node in compiled.nodes if node.kind == "GPU_PREPARE"
    )
    enqueue = next(
        node for node in compiled.nodes if node.kind == "HOST_ENQUEUE"
    )
    # The blocking sync is issued with the AllGather, not after it, and the
    # Host worker is released only when the awaited copy completes.
    assert sync.deps == (prepare.node_id,)
    assert sync.hold_deps == (d2h.node_id,)
    assert sync.duration_ns == 7
    assert enqueue.deps == (sync.node_id,)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rank_0.graph.tsv"
        path.write_text(graph.graph_tsv(compiled))
        loaded = graph.load_graph_tsv(path)
        loaded_sync = next(
            node for node in loaded.nodes if node.kind == "HOST_SYNC"
        )
        assert loaded_sync.hold_deps == sync.hold_deps


def test_startup_residual_follows_profile_coverage():
    config = dispatcher.default_config("direct_ll")
    uncovered = {
        "status": "VALIDATED",
        "transport": {
            "modes": {"direct_ll": {"coverage": ["network_fct"]}}
        },
    }
    covered = {
        "status": "VALIDATED",
        "transport": {
            "modes": {"direct_ll": {"coverage": [
                "network_fct", "network_injection"
            ]}}
        },
    }
    assert dispatcher.startup_residual_ns(config, uncovered) == -1
    assert dispatcher.startup_residual_ns(config, covered) == 0
    compiled = graph.build_inference_graph(
        _plan(), _spec(), config, rank=0, rank_timing=_layers(),
        phase="FORWARD", start_latency_ns=0,
    )
    assert compiled.start_latency_ns == 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rank_0.graph.tsv"
        path.write_text(graph.graph_tsv(compiled))
        loaded = graph.load_graph_tsv(path)
        assert loaded.start_latency_ns == 0


def test_graph_baseline_bytes_match_v2_matrix_sidecar():
    plan = _plan()
    comm = _spec()
    config = dispatcher.default_config("megatron_non_overlap")
    timing = [graph.LayerTiming(timing_scope="STRUCTURAL")]
    compiled = graph.build_inference_graph(
        plan, comm, config, rank=0, rank_timing=timing, phase="FORWARD"
    )
    slot = comm.phase("FORWARD").dispatch.bytes_per_slot()
    dispatch = plan.layer(0).dispatch
    ep_rank = 0
    # v2 writes exactly C[ep,dst] per peer; the graph must not change bytes.
    expected_send = {
        dst: int(dispatch[ep_rank, dst]) * slot
        for dst in range(plan.ep)
        if dst != ep_rank and dispatch[ep_rank, dst] > 0
    }
    expected_recv = {
        src: int(dispatch[src, ep_rank]) * slot
        for src in range(plan.ep)
        if src != ep_rank and dispatch[src, ep_rank] > 0
    }
    dispatch_nodes = [
        node for node in compiled.nodes
        if node.kind == "COMM_DISPATCH"
    ]
    assert len(dispatch_nodes) == 1
    assert dispatch_nodes[0].send_peers == expected_send
    assert dispatch_nodes[0].recv_peers == expected_recv
    combine = next(
        node for node in compiled.nodes if node.kind == "COMM_COMBINE"
    )
    combine_slot = comm.phase("FORWARD").combine.bytes_per_slot()
    expected_combine_send = {
        dst: int(dispatch[dst, ep_rank]) * combine_slot
        for dst in range(plan.ep)
        if dst != ep_rank and dispatch[dst, ep_rank] > 0
    }
    expected_combine_recv = {
        src: int(dispatch[ep_rank, src]) * combine_slot
        for src in range(plan.ep)
        if src != ep_rank and dispatch[ep_rank, src] > 0
    }
    assert combine.send_peers == expected_combine_send
    assert combine.recv_peers == expected_combine_recv


def test_gpu_rdma_issues_flows_only_after_device_control():
    plan = _plan()
    config = dispatcher.default_config("gpu_rdma", chunk_count=1)
    assert config.device_control
    compiled = graph.build_inference_graph(
        plan, _spec(), config, rank=0, rank_timing=_layers(),
        phase="FORWARD",
    )
    control = next(
        node for node in compiled.nodes
        if node.kind == "GPU_DEVICE_CONTROL"
    )
    permute = next(
        node for node in compiled.nodes if node.kind == "GPU_PERMUTE"
    )
    dispatch = next(
        node for node in compiled.nodes if node.kind == "COMM_DISPATCH"
    )
    assert permute.deps == (control.node_id,)
    assert dispatch.deps == (permute.node_id,)
    # GPU-RDMA keeps the SM resident through the network completion.
    assert dispatch.sm_demand == config.sm_demand
    assert not any(
        node.kind == "HOST_ENQUEUE" for node in compiled.nodes
    )


def main():
    for test in (
        test_comm_spec_fp8_scale_and_independent_combine,
        test_comm_spec_rejects_scale_without_block,
        test_dispatcher_defaults_and_profile_gate,
        test_megatron_graph_has_metadata_sync_once_and_two_collectives,
        test_direct_graph_drops_host_path_and_supports_chunks,
        test_dispatch_payload_is_conserved_across_ranks,
        test_hierarchical_hops_conserve_bytes_without_duplicates,
        test_graph_tsv_roundtrip_and_hash,
        test_epoch_boundary_drains_before_routing_switch,
        test_wire_padding_bytes_and_expert_tokens_diverge,
        test_bigmac_projection_nodes_and_comm_dimensions,
        test_shape_profile_wins_and_scales_exactly_once,
        test_padding_enters_gemm_shape_exactly_once,
        test_blocking_host_sync_holds_until_d2h_completes,
        test_startup_residual_follows_profile_coverage,
        test_graph_baseline_bytes_match_v2_matrix_sidecar,
        test_gpu_rdma_issues_flows_only_after_device_control,
    ):
        test()
        print("PASS", test.__name__)
    print("all MoE communication graph tests passed")


if __name__ == "__main__":
    main()
