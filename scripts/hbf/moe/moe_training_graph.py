#!/usr/bin/env python3
"""Compile one MoE training step with EP and DP gradient collectives."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import moe_comm_spec
import moe_dispatcher
import moe_execution_graph as execution
import moe_gemm_profile
import moe_plan


class TrainingGraphError(ValueError):
    pass


def _add_node(
    nodes: List[execution.Node],
    kind: str,
    *,
    layer: int,
    phase: str,
    chunk: int = -1,
    deps: Sequence[int] = (),
    resource: str = "GPU",
    duration_ns: int = 0,
    sm_demand: int = 0,
    priority: int = 1,
    send_peers: Optional[Mapping[int, int]] = None,
    recv_peers: Optional[Mapping[int, int]] = None,
    group: str = "NONE",
    direction: str = "NONE",
    timing_scope: str = "STRUCTURAL",
    epoch: int = 0,
) -> execution.Node:
    node = execution.Node(
        node_id=len(nodes),
        kind=kind,
        layer=layer,
        phase=phase,
        chunk=chunk,
        deps=tuple(int(value) for value in deps),
        resource=resource,
        duration_ns=int(duration_ns),
        sm_demand=int(sm_demand),
        priority=int(priority),
        send_peers=dict(send_peers or {}),
        recv_peers=dict(recv_peers or {}),
        group=group,
        direction=direction,
        timing_scope=timing_scope,
        epoch=int(epoch),
    )
    nodes.append(node)
    return node


def _append_nodes(
    target: List[execution.Node], source: Sequence[execution.Node]
) -> int:
    """Append a compiled node block, re-basing every node id."""

    offset = len(target)
    for node in source:
        target.append(execution.Node(
            node_id=offset + node.node_id,
            kind=node.kind,
            layer=node.layer,
            phase=node.phase,
            chunk=node.chunk,
            deps=tuple(offset + value for value in node.deps),
            resource=node.resource,
            units=node.units,
            duration_ns=node.duration_ns,
            sm_demand=node.sm_demand,
            priority=node.priority,
            send_peers=dict(node.send_peers),
            recv_peers=dict(node.recv_peers),
            group=node.group,
            direction=node.direction,
            timing_scope=node.timing_scope,
            dataflow_op=node.dataflow_op,
            epoch=node.epoch,
            hold_deps=tuple(offset + value for value in node.hold_deps),
        ))
    return offset


def build_training_graph(
    plan: moe_plan.RoutePlan,
    spec: moe_comm_spec.CommSpec,
    config: moe_dispatcher.DispatcherConfig,
    *,
    rank: int,
    rank_timing: Sequence[execution.LayerTiming],
    metadata_bytes: int = 0,
    dp_world: Optional[int] = None,
    dp_grad_bytes_per_layer: int = 0,
    gpus_per_node: int = 1,
    binding: Optional[moe_plan.RankBinding] = None,
    gemm_profile: Optional[Sequence[moe_gemm_profile.GemmProfileEntry]] = None,
    start_latency_ns: int = -1,
) -> execution.Graph:
    """Build forward, backward and asynchronous DP AllReduce work.

    Every routing epoch is compiled as one forward+backward block; the next
    epoch only starts after the previous block's final unpermute, so no
    in-flight chunk crosses a routing switch.  All rank arithmetic comes from
    an explicit ``RankBinding``; DP peers are the same (EP,TP,PP) coordinate
    in other DP replicas.
    """

    if config.hierarchical:
        raise TrainingGraphError(
            "training graph v1 supports direct EP transport only"
        )
    if binding is None:
        binding = moe_plan.default_rank_binding(
            tp=plan.tp, ep=plan.ep, dp=(dp_world or 1),
            node_size=gpus_per_node,
        )
    elif binding.dp == 1 and dp_world not in (None, 1):
        if not binding.is_contiguous():
            raise TrainingGraphError(
                "cannot expand a non-contiguous rank binding to DP"
            )
        binding = moe_plan.default_rank_binding(
            tp=plan.tp, ep=plan.ep, dp=dp_world,
            node_size=binding.node_size,
        )
    elif dp_world is not None and dp_world != binding.dp:
        raise TrainingGraphError(
            f"dp_world={dp_world} does not match rank binding dp={binding.dp}"
        )
    if binding.tp != plan.tp or binding.ep != plan.ep:
        raise TrainingGraphError("rank binding does not match plan TP/EP")
    if rank < 0 or rank >= binding.world:
        raise TrainingGraphError("rank outside rank binding world")
    dp_world = binding.dp
    tp_rank = binding.tp_rank[rank]
    dp_rank = binding.dp_rank[rank]
    pp_stage = binding.pp_stage[rank]
    local_ep = binding.ep_rank[rank]
    total_world = binding.world

    def global_peer(peer_ep: int) -> int:
        return binding.peer(peer_ep, tp_rank, dp_rank, pp_stage)

    input_payloads = spec.phase("INPUT_GRADIENT")
    nodes: List[execution.Node] = []
    previous_final: Tuple[int, ...] = ()
    allreduce_nodes: List[int] = []
    for entry_index, entry in enumerate(plan.epoch_entries()):
        epoch = entry.epoch
        forward = execution.build_inference_graph(
            plan,
            spec,
            config,
            rank=rank,
            rank_timing=rank_timing,
            metadata_bytes=metadata_bytes,
            phase="FORWARD",
            gpus_per_node=binding.node_size,
            binding=binding,
            epoch_indices=[entry_index],
            start_deps=previous_final,
            gemm_profile=gemm_profile,
            start_latency_ns=start_latency_ns,
        )
        _append_nodes(nodes, forward.nodes)
        forward_final = tuple(
            node.node_id for node in nodes
            if node.kind == "GPU_UNPERMUTE"
            and node.epoch == epoch
            and node.layer == len(plan.layers) - 1
        )
        if not forward_final:
            raise TrainingGraphError("forward graph has no final unpermute")
        previous_final = forward_final

        for layer in reversed(range(len(plan.layers))):
            timing = rank_timing[layer]
            layer_routing = entry.layers[layer]
            attention = _add_node(
                nodes, "GPU_ATTENTION",
                layer=layer,
                phase="INPUT_GRADIENT",
                deps=previous_final,
                duration_ns=timing.attention_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            prepare = _add_node(
                nodes, "GPU_PREPARE",
                layer=layer,
                phase="INPUT_GRADIENT",
                deps=(attention.node_id,),
                duration_ns=timing.prepare_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            ranges = execution._chunk_token_ranges(
                plan.tokens, config.chunk_count
            )
            layer_experts: List[int] = []
            finals: List[int] = []
            local_experts = len(layer_routing.touched_experts[local_ep])
            padding_tokens = (
                layer_routing.padding_tokens_for_rank(
                    local_ep, plan.semantics.capacity_per_expert
                )
                if plan.semantics.compute_padding == "capacity" else 0
            )
            for chunk, (begin, end) in enumerate(ranges):
                counts = execution.dispatch_counts_for_chunk(
                    plan, layer, begin, end, layer_routing=layer_routing
                )
                comm_counts = execution.comm_counts_for_chunk(
                    plan, layer, begin, end, layer_routing=layer_routing
                )
                permute_deps: Tuple[int, ...] = (prepare.node_id,)
                if config.projection == "bigmac":
                    project_down = _add_node(
                        nodes, "GPU_PROJECT_DOWN",
                        layer=layer,
                        phase="INPUT_GRADIENT",
                        chunk=chunk,
                        deps=(prepare.node_id,),
                        duration_ns=timing.project_down_ns,
                        sm_demand=config.sm_demand,
                        timing_scope=timing.timing_scope,
                        epoch=epoch,
                    )
                    permute_deps = (project_down.node_id,)
                permute = _add_node(
                    nodes, "GPU_PERMUTE",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    chunk=chunk,
                    deps=permute_deps,
                    duration_ns=timing.permute_ns,
                    timing_scope=timing.timing_scope,
                    epoch=epoch,
                )
                dispatch_bytes = execution._byte_matrix(
                    comm_counts, plan, input_payloads.dispatch, "CT"
                )
                dispatch = _add_node(
                    nodes, "COMM_DISPATCH",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    chunk=chunk,
                    deps=(permute.node_id,),
                    resource="NETWORK",
                    sm_demand=config.sm_demand,
                    priority=0,
                    send_peers={
                        global_peer(peer_ep):
                        int(dispatch_bytes[local_ep, peer_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and dispatch_bytes[local_ep, peer_ep] > 0
                    },
                    recv_peers={
                        global_peer(peer_ep):
                        int(dispatch_bytes[peer_ep, local_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and dispatch_bytes[peer_ep, local_ep] > 0
                    },
                    group="EP",
                    direction="CT",
                    epoch=epoch,
                )
                incoming = int(counts.sum(axis=0)[local_ep])
                total_incoming = max(
                    1, int(layer_routing.incoming_tokens.sum())
                )
                resolved_gemm = None
                if gemm_profile and incoming > 0 and local_experts > 0:
                    shape_tokens = incoming + (
                        padding_tokens if chunk == 0 else 0
                    )
                    resolved_gemm = moe_gemm_profile.resolve_grouped_gemm(
                        moe_gemm_profile.GemmShape(
                            tokens=max(1, shape_tokens),
                            top_k=plan.selection.shape[2],
                            local_experts=local_experts,
                            tp=plan.tp,
                            backend="",
                        ),
                        gemm_profile,
                    )
                if resolved_gemm is not None:
                    duration = resolved_gemm.duration_ns
                    expert_scope = resolved_gemm.timing_scope
                else:
                    duration = max(
                        1, int(round(
                            timing.expert_ns * incoming / total_incoming
                        ))
                    ) if timing.expert_ns else 0
                    expert_scope = timing.timing_scope
                expert = _add_node(
                    nodes, "GPU_GROUPED_GEMM",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    chunk=chunk,
                    deps=(dispatch.node_id,),
                    duration_ns=duration,
                    sm_demand=config.sm_demand,
                    timing_scope=expert_scope,
                    epoch=epoch,
                )
                layer_experts.append(expert.node_id)
                combine_bytes = execution._byte_matrix(
                    comm_counts, plan, input_payloads.combine, "C"
                )
                combine = _add_node(
                    nodes, "COMM_COMBINE",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    chunk=chunk,
                    deps=(expert.node_id,),
                    resource="NETWORK",
                    sm_demand=config.sm_demand,
                    priority=0,
                    send_peers={
                        global_peer(peer_ep):
                        int(combine_bytes[local_ep, peer_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and combine_bytes[local_ep, peer_ep] > 0
                    },
                    recv_peers={
                        global_peer(peer_ep):
                        int(combine_bytes[peer_ep, local_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and combine_bytes[peer_ep, local_ep] > 0
                    },
                    group="EP",
                    direction="C",
                    epoch=epoch,
                )
                combine_deps: Tuple[int, ...] = (combine.node_id,)
                if config.projection == "bigmac":
                    project_up = _add_node(
                        nodes, "GPU_PROJECT_UP",
                        layer=layer,
                        phase="INPUT_GRADIENT",
                        chunk=chunk,
                        deps=(combine.node_id,),
                        duration_ns=timing.project_up_ns,
                        sm_demand=config.sm_demand,
                        timing_scope=timing.timing_scope,
                        epoch=epoch,
                    )
                    combine_deps = (project_up.node_id,)
                unpermute = _add_node(
                    nodes, "GPU_UNPERMUTE",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    chunk=chunk,
                    deps=combine_deps,
                    duration_ns=timing.unpermute_ns,
                    timing_scope=timing.timing_scope,
                    epoch=epoch,
                )
                finals.append(unpermute.node_id)
            if dp_world > 1:
                if dp_grad_bytes_per_layer <= 0:
                    raise TrainingGraphError(
                        "dp_grad_bytes_per_layer is required when dp_world > 1"
                    )
                per_peer = max(
                    1,
                    int(round(
                        2.0 * dp_grad_bytes_per_layer / dp_world
                    )),
                )
                dp_peers = {
                    binding.peer(
                        local_ep, tp_rank, other_dp, pp_stage
                    ): per_peer
                    for other_dp in range(dp_world)
                    if other_dp != dp_rank
                }
                allreduce = _add_node(
                    nodes, "COMM_ALLREDUCE",
                    layer=layer,
                    phase="INPUT_GRADIENT",
                    deps=tuple(layer_experts),
                    resource="NETWORK",
                    sm_demand=0,
                    priority=1,
                    send_peers=dp_peers,
                    recv_peers=dp_peers,
                    group="DP",
                    direction="ALLREDUCE",
                    epoch=epoch,
                )
                allreduce_nodes.append(allreduce.node_id)
            previous_final = tuple(finals)

    graph = execution.Graph(
        rank=rank,
        world=total_world,
        ep=plan.ep,
        tp=plan.tp,
        phase="TRAINING",
        dispatcher=config.mode,
        chunk_count=config.chunk_count,
        max_inflight_chunks=config.max_inflight_chunks,
        issue_policy=config.issue_policy,
        nodes=tuple(nodes),
        source="BINDING_REMAP",
        start_latency_ns=int(start_latency_ns),
    )
    execution.validate_graph(graph)
    return graph


def build_training_graphs(
    plan: moe_plan.RoutePlan,
    spec: moe_comm_spec.CommSpec,
    config: moe_dispatcher.DispatcherConfig,
    *,
    rank_timing: Sequence[execution.LayerTiming],
    metadata_bytes: int = 0,
    dp_world: Optional[int] = None,
    dp_grad_bytes_per_layer: int = 0,
    gpus_per_node: int = 1,
    binding: Optional[moe_plan.RankBinding] = None,
    gemm_profile: Optional[Sequence[moe_gemm_profile.GemmProfileEntry]] = None,
    start_latency_ns: int = -1,
) -> List[execution.Graph]:
    if binding is None:
        binding = moe_plan.default_rank_binding(
            tp=plan.tp, ep=plan.ep, dp=(dp_world or 1),
            node_size=gpus_per_node,
        )
    return [
        build_training_graph(
            plan,
            spec,
            config,
            rank=rank,
            rank_timing=rank_timing,
            metadata_bytes=metadata_bytes,
            dp_world=dp_world,
            dp_grad_bytes_per_layer=dp_grad_bytes_per_layer,
            gpus_per_node=gpus_per_node,
            binding=binding,
            gemm_profile=gemm_profile,
            start_latency_ns=start_latency_ns,
        )
        for rank in range(binding.world)
    ]
