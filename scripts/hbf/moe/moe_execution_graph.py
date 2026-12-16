#!/usr/bin/env python3
"""Compile MoE routing and dispatcher semantics into an executable graph.

The JSON file is the canonical external schema.  A TSV rendering is emitted for
the C++ runtime so AstraSim does not need a third-party JSON dependency.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import moe_comm_spec
import moe_dispatcher
import moe_gemm_profile
import moe_plan

SCHEMA_VERSION = 1
GRAPH_JSON = "graph.json"
GRAPH_TSV = "graph.tsv"
RESOURCES = {"GPU", "HOST", "COPY", "NETWORK"}
NODE_KINDS = {
    "GPU_ATTENTION",
    "GPU_PREPARE",
    "GPU_DEVICE_CONTROL",
    "GPU_PERMUTE",
    "GPU_GROUPED_GEMM",
    "GPU_UNPERMUTE",
    "GPU_PROJECT_DOWN",
    "GPU_PROJECT_UP",
    "METADATA_ALLGATHER",
    "COPY_D2H",
    "HOST_SYNC",
    "HOST_ENQUEUE",
    "COMM_DISPATCH",
    "COMM_COMBINE",
    "COMM_LOCAL_GATHER",
    "COMM_INTER_NODE",
    "COMM_LOCAL_SCATTER",
    "COMM_LOCAL_GATHER_COMBINE",
    "COMM_INTER_NODE_COMBINE",
    "COMM_LOCAL_SCATTER_COMBINE",
    "COMM_ALLREDUCE",
    "EPOCH_BOUNDARY",
    "BARRIER",
}


class GraphError(ValueError):
    """Raised when a MoE execution graph is inconsistent."""


@dataclass(frozen=True)
class LayerTiming:
    attention_ns: int = 0
    prepare_ns: int = 0
    permute_ns: int = 0
    expert_ns: int = 0
    unpermute_ns: int = 0
    copy_ns: int = 0
    host_sync_ns: int = 0
    launch_ns: int = 0
    device_control_ns: int = 0
    project_down_ns: int = 0
    project_up_ns: int = 0
    timing_scope: str = "STRUCTURAL"

    def __post_init__(self):
        for name in (
            "attention_ns",
            "prepare_ns",
            "permute_ns",
            "expert_ns",
            "unpermute_ns",
            "copy_ns",
            "host_sync_ns",
            "launch_ns",
            "device_control_ns",
            "project_down_ns",
            "project_up_ns",
        ):
            if int(getattr(self, name)) < 0:
                raise GraphError(f"{name} must be non-negative")


@dataclass
class Node:
    node_id: int
    kind: str
    layer: int
    phase: str
    chunk: int
    deps: Tuple[int, ...] = ()
    resource: str = "GPU"
    units: int = 1
    duration_ns: int = 0
    sm_demand: int = 0
    priority: int = 1
    send_peers: Dict[int, int] = field(default_factory=dict)
    recv_peers: Dict[int, int] = field(default_factory=dict)
    group: str = "NONE"
    direction: str = "NONE"
    timing_scope: str = "STRUCTURAL"
    dataflow_op: int = -1
    epoch: int = 0
    hold_deps: Tuple[int, ...] = ()

    def __post_init__(self):
        if self.kind not in NODE_KINDS:
            raise GraphError(f"unknown node kind: {self.kind}")
        if self.resource not in RESOURCES:
            raise GraphError(f"unknown resource: {self.resource}")
        if self.epoch < 0:
            raise GraphError(f"node {self.node_id} epoch must be non-negative")
        for dep in self.hold_deps:
            if dep < 0:
                raise GraphError(
                    f"node {self.node_id} hold dep must be non-negative"
                )
        if self.hold_deps and self.kind != "HOST_SYNC":
            raise GraphError(
                "only HOST_SYNC nodes may hold resources until a dependency"
            )
        if self.units <= 0:
            raise GraphError(f"node {self.node_id} units must be positive")
        if self.duration_ns < 0:
            raise GraphError(
                f"node {self.node_id} duration_ns must be non-negative"
            )
        if self.sm_demand < 0:
            raise GraphError(
                f"node {self.node_id} sm_demand must be non-negative"
            )
        if self.priority < 0:
            raise GraphError(
                f"node {self.node_id} priority must be non-negative"
            )
        for peer, value in self.send_peers.items():
            if peer < 0 or int(value) <= 0:
                raise GraphError(
                    f"node {self.node_id} invalid send peer {peer}={value}"
                )
        for peer, value in self.recv_peers.items():
            if peer < 0 or int(value) <= 0:
                raise GraphError(
                    f"node {self.node_id} invalid recv peer {peer}={value}"
                )
        if self.resource == "NETWORK":
            if self.duration_ns:
                raise GraphError(
                    "network duration must come from ns-3, not graph"
                )

    @property
    def is_comm(self) -> bool:
        return self.resource == "NETWORK"


@dataclass(frozen=True)
class Graph:
    rank: int
    world: int
    ep: int
    tp: int
    phase: str
    dispatcher: str
    chunk_count: int
    max_inflight_chunks: int
    issue_policy: str
    nodes: Tuple[Node, ...]
    source: str = "GENERATED"
    sha256: str = ""
    start_latency_ns: int = -1

    def node(self, node_id: int) -> Node:
        for item in self.nodes:
            if item.node_id == node_id:
                return item
        raise GraphError(f"node {node_id} not found")

    def canonical_dict(self) -> Dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "rank": self.rank,
            "world": self.world,
            "ep": self.ep,
            "tp": self.tp,
            "phase": self.phase,
            "dispatcher": self.dispatcher,
            "chunk_count": self.chunk_count,
            "max_inflight_chunks": self.max_inflight_chunks,
            "issue_policy": self.issue_policy,
            "source": self.source,
            "start_latency_ns": self.start_latency_ns,
            "nodes": [
                {
                    "id": node.node_id,
                    "kind": node.kind,
                    "layer": node.layer,
                    "phase": node.phase,
                    "chunk": node.chunk,
                    "deps": list(node.deps),
                    "resource": node.resource,
                    "units": node.units,
                    "duration_ns": node.duration_ns,
                    "sm_demand": node.sm_demand,
                    "priority": node.priority,
                    "send_peers": {
                        str(peer): value
                        for peer, value in sorted(node.send_peers.items())
                    },
                    "recv_peers": {
                        str(peer): value
                        for peer, value in sorted(node.recv_peers.items())
                    },
                    "group": node.group,
                    "direction": node.direction,
                    "timing_scope": node.timing_scope,
                    "dataflow_op": node.dataflow_op,
                    "epoch": node.epoch,
                    "hold_deps": list(node.hold_deps),
                }
                for node in self.nodes
            ],
        }


def default_node_of_rank(rank: int, gpus_per_node: int) -> int:
    if gpus_per_node <= 0:
        raise GraphError("gpus_per_node must be positive")
    return rank // gpus_per_node


def _peer_rank(ep_rank: int, tp_rank: int, tp: int) -> int:
    return ep_rank * tp + tp_rank


def _chunk_token_ranges(tokens: int, chunks: int) -> List[Tuple[int, int]]:
    if chunks <= 0:
        raise GraphError("chunks must be positive")
    chunks = min(chunks, max(1, tokens))
    edges = np.linspace(0, tokens, chunks + 1, dtype=np.int64)
    return [
        (int(edges[index]), int(edges[index + 1]))
        for index in range(chunks)
    ]


def _owners_for_layer(
    num_experts: int,
    ep: int,
    owners_by_layer: Optional[np.ndarray],
    layer: int,
) -> np.ndarray:
    if owners_by_layer is None:
        return np.arange(num_experts, dtype=np.int64) % ep
    if owners_by_layer.shape != (num_experts,):
        raise GraphError(
            "owners_by_layer entries must have shape [num_experts]"
        )
    owners = owners_by_layer.astype(np.int64, copy=False)
    if owners.min() < 0 or owners.max() >= ep:
        raise GraphError(f"layer {layer} owner outside EP range")
    return owners


def dispatch_counts_for_chunk(
    plan: moe_plan.RoutePlan,
    layer: int,
    token_begin: int,
    token_end: int,
    *,
    owners: Optional[np.ndarray] = None,
    layer_routing: Optional[moe_plan.LayerRouting] = None,
    wire: bool = False,
) -> np.ndarray:
    """Return C[src_ep,dst_ep] for one contiguous token chunk."""

    if layer < 0 or layer >= len(plan.layers):
        raise GraphError(f"layer {layer} outside route plan")
    if token_begin < 0 or token_end > plan.tokens or token_begin >= token_end:
        raise GraphError(
            f"invalid token range [{token_begin},{token_end})"
        )
    source = (
        np.arange(token_begin, token_end, dtype=np.int64) % plan.ep
    )
    layer_routing = layer_routing or plan.layer(layer)
    top_k = plan.selection.shape[2]
    if wire and layer_routing.wire_owners.shape == (plan.tokens, top_k):
        destination = layer_routing.wire_owners[token_begin:token_end]
        valid = destination >= 0
        flat = np.repeat(source, top_k)[valid.ravel()] * plan.ep \
            + destination.ravel()[valid.ravel()]
        counts = np.bincount(
            flat, minlength=plan.ep * plan.ep
        ).reshape(plan.ep, plan.ep)
        expected = (token_end - token_begin) * top_k
        if int(counts.sum()) != expected:
            raise GraphError(
                f"layer {layer} chunk wire assignments {counts.sum()} != "
                f"{expected}"
            )
        return counts.astype(np.int64)
    if owners is None and layer_routing.assignment_owners.shape == (
        plan.tokens,
        plan.selection.shape[2],
    ):
        destination = layer_routing.assignment_owners[
            token_begin:token_end
        ]
        valid = destination >= 0
        flat = np.repeat(source, destination.shape[1])[valid.ravel()] * plan.ep \
            + destination.ravel()[valid.ravel()]
        counts = np.bincount(
            flat, minlength=plan.ep * plan.ep
        ).reshape(plan.ep, plan.ep)
        expected = int(valid.sum())
    else:
        experts = plan.selection[layer, token_begin:token_end].astype(
            np.int64, copy=False
        )
        owner_vector = _owners_for_layer(
            plan.num_experts, plan.ep, owners, layer
        )
        destination = owner_vector[experts]
        flat = source[:, None] * plan.ep + destination
        counts = np.bincount(
            flat.ravel(), minlength=plan.ep * plan.ep
        ).reshape(plan.ep, plan.ep)
        expected = (token_end - token_begin) * plan.selection.shape[2]
    if int(counts.sum()) != expected:
        raise GraphError(
            f"layer {layer} chunk assignments {counts.sum()} != {expected}"
        )
    return counts.astype(np.int64)


def _byte_matrix(
    counts: np.ndarray,
    plan: moe_plan.RoutePlan,
    payload: moe_comm_spec.PayloadSpec,
    direction: str,
) -> np.ndarray:
    matrix = counts if direction.upper() == "C" else counts.T
    return matrix * payload.bytes_per_slot()


def comm_counts_for_chunk(
    plan: moe_plan.RoutePlan,
    layer: int,
    token_begin: int,
    token_end: int,
    *,
    layer_routing: Optional[moe_plan.LayerRouting] = None,
) -> np.ndarray:
    """Chunk matrix used for wire bytes (padding included when enabled)."""

    return dispatch_counts_for_chunk(
        plan, layer, token_begin, token_end,
        layer_routing=layer_routing,
        wire=bool(plan.semantics.wire_padding),
    )


def _split_local_bytes(
    peer_bytes: Mapping[int, int],
    own_rank: int,
    tp: int,
    gpus_per_node: int,
    *,
    local: bool,
) -> Dict[int, int]:
    result = {}
    own_node = default_node_of_rank(own_rank, gpus_per_node)
    for peer, value in peer_bytes.items():
        if peer == own_rank:
            continue
        peer_node = default_node_of_rank(peer, gpus_per_node)
        if (peer_node == own_node) == local:
            result[int(peer)] = int(value)
    return result


def _hierarchical_dispatch_peers(
    matrix: np.ndarray,
    plan: moe_plan.RoutePlan,
    payload: moe_comm_spec.PayloadSpec,
    *,
    own_rank: int,
    tp_rank: int,
    node_of_rank,
    reverse: bool,
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]:
    """Build local gather, inter-node and local scatter byte maps.

    The compiler models remote traffic as non-leader -> local leader -> remote
    leader -> local member.  Local-to-local traffic stays direct on NVLink.
    ``node_of_rank`` resolves the node from the explicit rank binding so a
    non-contiguous layout never falls back to rank division.  The caller
    passes the wire matrix when padding must be transmitted.
    """

    bytes_matrix = _byte_matrix(
        matrix, plan, payload, "CT" if reverse else "C"
    )
    own_ep = own_rank // plan.tp
    own_node = node_of_rank(own_rank)
    ep_to_node = {
        ep_rank: node_of_rank(_peer_rank(ep_rank, tp_rank, plan.tp))
        for ep_rank in range(plan.ep)
    }
    node_members: Dict[int, List[int]] = {}
    for ep_rank, node in ep_to_node.items():
        node_members.setdefault(node, []).append(ep_rank)
    leaders = {
        node: min(members) for node, members in node_members.items()
    }
    own_leader_ep = leaders[own_node]
    own_leader_rank = _peer_rank(own_leader_ep, tp_rank, plan.tp)

    gather_send: Dict[int, int] = {}
    gather_recv: Dict[int, int] = {}
    inter_send: Dict[int, int] = {}
    inter_recv: Dict[int, int] = {}
    scatter_send: Dict[int, int] = {}
    scatter_recv: Dict[int, int] = {}

    outgoing = bytes_matrix[own_ep]
    incoming = bytes_matrix[:, own_ep]

    # Local gather: direct local traffic plus aggregation of remote traffic.
    for dst_ep, value in enumerate(outgoing):
        if value <= 0:
            continue
        peer = _peer_rank(dst_ep, tp_rank, plan.tp)
        if ep_to_node[dst_ep] == own_node and peer != own_rank:
            gather_send[peer] = gather_send.get(peer, 0) + int(value)
    if own_ep != own_leader_ep:
        remote_total = sum(
            int(value)
            for dst_ep, value in enumerate(outgoing)
            if ep_to_node[dst_ep] != own_node
        )
        if remote_total:
            gather_send[own_leader_rank] = remote_total
    else:
        for member_ep in node_members.get(own_node, []):
            if member_ep == own_ep:
                continue
            member_rank = _peer_rank(member_ep, tp_rank, plan.tp)
            member_remote = sum(
                int(value)
                for dst_ep, value in enumerate(
                    bytes_matrix[member_ep]
                )
                if ep_to_node[dst_ep] != own_node
            )
            if member_remote:
                gather_recv[member_rank] = member_remote

    # Inter-node: leaders exchange per-remote-node aggregates.
    if own_ep == own_leader_ep:
        for remote_node, members in node_members.items():
            if remote_node == own_node:
                continue
            sent = sum(
                int(bytes_matrix[src_ep, dst_ep])
                for src_ep in node_members[own_node]
                for dst_ep in members
            )
            if sent:
                peer = _peer_rank(leaders[remote_node], tp_rank, plan.tp)
                inter_send[peer] = sent
            received = sum(
                int(bytes_matrix[src_ep, dst_ep])
                for src_ep in members
                for dst_ep in node_members[own_node]
            )
            if received:
                peer = _peer_rank(leaders[remote_node], tp_rank, plan.tp)
                inter_recv[peer] = received

    # Local scatter distributes only remote results.  Local-to-local traffic
    # was already delivered directly by the local-gather stage.
    remote_incoming = sum(
        int(value)
        for src_ep, value in enumerate(incoming)
        if ep_to_node[src_ep] != own_node
    )
    if own_ep != own_leader_ep:
        if remote_incoming:
            scatter_recv[own_leader_rank] = remote_incoming
    else:
        for member_ep in node_members.get(own_node, []):
            if member_ep == own_ep:
                continue
            member_rank = _peer_rank(member_ep, tp_rank, plan.tp)
            member_remote = sum(
                int(bytes_matrix[src_ep, member_ep])
                for src_ep in range(plan.ep)
                if ep_to_node[src_ep] != own_node
            )
            if member_remote and member_rank != own_rank:
                scatter_send[member_rank] = member_remote

    # Local scatter sends were expressed in the reverse direction above.  A
    # send map must be from this rank to the peer, so transpose the pair.
    return (
        gather_send,
        gather_recv,
        inter_send,
        inter_recv,
        scatter_send,
        scatter_recv,
    )


class _Builder:
    def __init__(self, plan: moe_plan.RoutePlan, spec: moe_comm_spec.CommSpec,
                 config: moe_dispatcher.DispatcherConfig, timing: Mapping,
                 phase: str, metadata_bytes: int):
        self.plan = plan
        self.spec = spec
        self.config = config
        self.timing = timing
        self.phase = phase.upper()
        self.metadata_bytes = int(metadata_bytes)
        self.nodes: List[Node] = []

    def add(self, kind: str, *, layer: int, chunk: int = -1,
            deps: Iterable[int] = (), resource: str = "GPU",
            units: int = 1, duration_ns: int = 0, sm_demand: int = 0,
            priority: int = 1, send_peers: Optional[Mapping[int, int]] = None,
            recv_peers: Optional[Mapping[int, int]] = None,
            group: str = "NONE", direction: str = "NONE",
            timing_scope: Optional[str] = None,
            dataflow_op: int = -1, epoch: int = 0,
            hold_deps: Iterable[int] = ()) -> Node:
        node = Node(
            node_id=len(self.nodes),
            kind=kind,
            layer=layer,
            phase=self.phase,
            chunk=chunk,
            deps=tuple(int(value) for value in deps),
            resource=resource,
            units=int(units),
            duration_ns=int(duration_ns),
            sm_demand=int(sm_demand),
            priority=int(priority),
            send_peers=dict(send_peers or {}),
            recv_peers=dict(recv_peers or {}),
            group=group,
            direction=direction,
            timing_scope=timing_scope or self.timing.timing_scope,
            dataflow_op=int(dataflow_op),
            epoch=int(epoch),
            hold_deps=tuple(int(value) for value in hold_deps),
        )
        self.nodes.append(node)
        return node


def _metadata_peer_bytes(
    plan: moe_plan.RoutePlan, metadata_bytes: int, own_rank: int
) -> Dict[int, int]:
    if metadata_bytes <= 0 or plan.ep <= 1:
        return {}
    if metadata_bytes % plan.ep:
        raise GraphError(
            "metadata_bytes must divide evenly across EP ranks"
        )
    local = metadata_bytes // plan.ep
    tp_rank = own_rank % plan.tp
    return {
        _peer_rank(ep_rank, tp_rank, plan.tp): local
        for ep_rank in range(plan.ep)
        if _peer_rank(ep_rank, tp_rank, plan.tp) != own_rank
    }


def build_inference_graph(
    plan: moe_plan.RoutePlan,
    spec: moe_comm_spec.CommSpec,
    config: moe_dispatcher.DispatcherConfig,
    *,
    rank: int,
    rank_timing: Sequence[LayerTiming],
    metadata_bytes: int = 0,
    phase: str = "FORWARD",
    owners_by_layer: Optional[np.ndarray] = None,
    gpus_per_node: int = 1,
    dataflow_ops: Optional[Mapping[Tuple[int, str], int]] = None,
    rank_offset: int = 0,
    world_size: Optional[int] = None,
    binding: Optional[moe_plan.RankBinding] = None,
    node_of_rank=None,
    epoch_indices: Optional[Sequence[int]] = None,
    start_deps: Sequence[int] = (),
    gemm_profile: Optional[Sequence[moe_gemm_profile.GemmProfileEntry]] = None,
    start_latency_ns: int = -1,
) -> Graph:
    """Compile one rank's forward graph for all route-plan epochs."""

    phase = phase.upper()
    if phase not in moe_comm_spec.PHASES:
        raise GraphError(f"unsupported graph phase: {phase}")
    if binding is not None:
        if rank < 0 or rank >= binding.world:
            raise GraphError(f"rank {rank} outside binding world")
        if binding.tp != plan.tp or binding.ep != plan.ep:
            raise GraphError("rank binding does not match plan TP/EP")
        local_rank = binding.ep_rank[rank] * plan.tp + binding.tp_rank[rank]
        dp_rank = binding.dp_rank[rank]
        pp_stage = binding.pp_stage[rank]

        def binding_node_of_rank(local):
            global_peer = binding.peer(
                local // plan.tp, local % plan.tp, dp_rank, pp_stage
            )
            return binding.node_id[global_peer]

        local_graph = build_inference_graph(
            plan,
            spec,
            config,
            rank=local_rank,
            rank_timing=rank_timing,
            metadata_bytes=metadata_bytes,
            phase=phase,
            owners_by_layer=owners_by_layer,
            gpus_per_node=binding.node_size,
            dataflow_ops=dataflow_ops,
            rank_offset=0,
            world_size=plan.world,
            node_of_rank=binding_node_of_rank,
            epoch_indices=epoch_indices,
            start_deps=start_deps,
            gemm_profile=gemm_profile,
            start_latency_ns=start_latency_ns,
        )
        remapped = []
        for node in local_graph.nodes:
            def global_peer(peer_local):
                peer_ep = peer_local // plan.tp
                peer_tp = peer_local % plan.tp
                return binding.peer(
                    peer_ep, peer_tp,
                    dp_rank, pp_stage,
                )
            remapped.append(Node(
                node_id=node.node_id,
                kind=node.kind,
                layer=node.layer,
                phase=node.phase,
                chunk=node.chunk,
                deps=node.deps,
                resource=node.resource,
                units=node.units,
                duration_ns=node.duration_ns,
                sm_demand=node.sm_demand,
                priority=node.priority,
                send_peers={
                    global_peer(peer): value
                    for peer, value in node.send_peers.items()
                },
                recv_peers={
                    global_peer(peer): value
                    for peer, value in node.recv_peers.items()
                },
                group=node.group,
                direction=node.direction,
                timing_scope=node.timing_scope,
                dataflow_op=node.dataflow_op,
                epoch=node.epoch,
                hold_deps=node.hold_deps,
            ))
        graph = Graph(
            rank=rank,
            world=binding.world,
            ep=plan.ep,
            tp=plan.tp,
            phase=local_graph.phase,
            dispatcher=config.mode,
            chunk_count=config.chunk_count,
            max_inflight_chunks=config.max_inflight_chunks,
            issue_policy=config.issue_policy,
            nodes=tuple(remapped),
            source="BINDING_REMAP",
            start_latency_ns=start_latency_ns,
        )
        validate_graph(graph)
        return graph
    local_rank = rank - rank_offset
    total_world = plan.world if world_size is None else int(world_size)
    if local_rank < 0 or local_rank >= plan.world:
        raise GraphError(
            f"rank {rank} outside replica [{rank_offset},"
            f"{rank_offset + plan.world})"
        )
    if rank >= total_world:
        raise GraphError(f"rank {rank} outside world {total_world}")
    if node_of_rank is None:
        def node_of_rank(value):
            return default_node_of_rank(value, gpus_per_node)
    all_epochs = plan.epoch_entries()
    if epoch_indices is None:
        epochs = list(all_epochs)
    else:
        if not epoch_indices:
            raise GraphError("epoch_indices must not be empty")
        epochs = [all_epochs[index] for index in epoch_indices]
    # multi-epoch inference inserts one EPOCH_BOUNDARY per switch.
    if len(rank_timing) != len(plan.layers):
        raise GraphError(
            f"{len(rank_timing)} timing entries for {len(plan.layers)} layers"
        )
    if config.chunk_count > plan.tokens:
        raise GraphError("chunk_count cannot exceed token count")
    payloads = spec.phase(phase)
    builder = _Builder(plan, spec, config, rank_timing[0], phase,
                       metadata_bytes)
    tp_rank = local_rank % plan.tp
    dataflow_ops = dataflow_ops or {}

    metadata_peers = {
        peer + rank_offset: value
        for peer, value in _metadata_peer_bytes(
            plan, metadata_bytes, local_rank
        ).items()
    }

    schedule = [
        (entry, layer_index)
        for entry in epochs
        for layer_index in range(len(rank_timing))
    ]
    epoch_start: Tuple[int, ...] = tuple(int(value) for value in start_deps)
    previous_epoch = None
    previous_final: Tuple[int, ...] = tuple(
        int(value) for value in start_deps
    )
    for epoch_entry, layer in schedule:
        timing = rank_timing[layer]
        builder.timing = timing
        epoch = epoch_entry.epoch
        layer_routing = epoch_entry.layers[layer]
        if epoch != previous_epoch:
            if previous_epoch is not None:
                boundary = builder.add(
                    "EPOCH_BOUNDARY",
                    layer=-1,
                    deps=previous_final,
                    resource="HOST",
                    priority=2,
                    epoch=epoch,
                )
                epoch_start = (boundary.node_id,)
            else:
                epoch_start = tuple(int(value) for value in start_deps)
            previous_epoch = epoch
        layer_deps = epoch_start if layer == 0 else previous_final
        ops = dataflow_ops if epoch == epochs[0].epoch else {}
        attention = builder.add(
            "GPU_ATTENTION",
            layer=layer,
            deps=layer_deps,
            duration_ns=timing.attention_ns,
            timing_scope=timing.timing_scope,
            dataflow_op=ops.get((layer, "attention"), -1),
            epoch=epoch,
        )
        prepare = builder.add(
            "GPU_PREPARE",
            layer=layer,
            deps=(attention.node_id,),
            duration_ns=timing.prepare_ns,
            timing_scope=timing.timing_scope,
            dataflow_op=ops.get((layer, "route"), -1),
            epoch=epoch,
        )
        control_deps: Tuple[int, ...] = (prepare.node_id,)
        if config.metadata_allgather:
            metadata = builder.add(
                "METADATA_ALLGATHER",
                layer=layer,
                deps=control_deps,
                resource="NETWORK",
                sm_demand=config.sm_demand,
                priority=1,
                send_peers=metadata_peers,
                recv_peers=metadata_peers,
                group="EP",
                direction="ALLGATHER",
                epoch=epoch,
            )
            control_deps = (metadata.node_id,)
        if config.host_metadata_sync:
            d2h = builder.add(
                "COPY_D2H",
                layer=layer,
                deps=control_deps,
                resource="COPY",
                duration_ns=timing.copy_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            # A blocking sync occupies the Host worker from issue time until
            # the waited event completes.  It starts with the AllGather (not
            # after it) and is released only when D2H is done, so the graph
            # exposes the real wait instead of a fixed call duration.
            sync = builder.add(
                "HOST_SYNC",
                layer=layer,
                deps=(prepare.node_id,),
                hold_deps=(d2h.node_id,),
                resource="HOST",
                duration_ns=timing.host_sync_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            control_deps = (sync.node_id,)
        if config.host_enqueue:
            enqueue = builder.add(
                "HOST_ENQUEUE",
                layer=layer,
                deps=control_deps,
                resource="HOST",
                duration_ns=timing.launch_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            control_deps = (enqueue.node_id,)
        if config.device_control:
            device = builder.add(
                "GPU_DEVICE_CONTROL",
                layer=layer,
                deps=control_deps,
                duration_ns=timing.device_control_ns,
                sm_demand=config.sm_demand,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            control_deps = (device.node_id,)

        ranges = _chunk_token_ranges(plan.tokens, config.chunk_count)
        total_incoming = max(
            1, int(layer_routing.incoming_tokens.sum())
        )
        final_nodes: List[int] = []
        local_ep = local_rank // plan.tp
        local_experts = len(layer_routing.touched_experts[local_ep])
        padding_tokens = (
            layer_routing.padding_tokens_for_rank(
                local_ep, plan.semantics.capacity_per_expert
            )
            if plan.semantics.compute_padding == "capacity" else 0
        )
        for chunk, (begin, end) in enumerate(ranges):
            counts = dispatch_counts_for_chunk(
                plan, layer, begin, end, owners=owners_by_layer,
                layer_routing=layer_routing,
            )
            comm_counts = comm_counts_for_chunk(
                plan, layer, begin, end, layer_routing=layer_routing
            )
            incoming = int(counts.sum(axis=0)[local_ep])
            resolved_gemm = None
            if gemm_profile and incoming > 0 and local_experts > 0:
                shape_tokens = incoming + (padding_tokens if chunk == 0 else 0)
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
                # The measured shape already includes its tokens/padding;
                # re-applying the route scale here would double count.
                fraction = resolved_gemm.duration_ns
                expert_scope = resolved_gemm.timing_scope
            else:
                fraction = max(
                    1, int(round(
                        timing.expert_ns * incoming / total_incoming
                    ))
                ) if timing.expert_ns else 0
                expert_scope = timing.timing_scope
            permute_deps = control_deps
            if config.projection == "bigmac":
                project_down = builder.add(
                    "GPU_PROJECT_DOWN",
                    layer=layer,
                    chunk=chunk,
                    deps=control_deps,
                    duration_ns=timing.project_down_ns,
                    sm_demand=config.sm_demand,
                    timing_scope=timing.timing_scope,
                    dataflow_op=ops.get((layer, "project_down"), -1),
                    epoch=epoch,
                )
                permute_deps = (project_down.node_id,)
            permute = builder.add(
                "GPU_PERMUTE",
                layer=layer,
                chunk=chunk,
                deps=permute_deps,
                duration_ns=timing.permute_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            dispatch_bytes = _byte_matrix(
                comm_counts, plan, payloads.dispatch, "C"
            )
            dispatch_deps: Tuple[int, ...] = (permute.node_id,)
            if config.hierarchical:
                stages = _hierarchical_dispatch_peers(
                    comm_counts,
                    plan,
                    payloads.dispatch,
                    own_rank=local_rank,
                    tp_rank=tp_rank,
                    node_of_rank=node_of_rank,
                    reverse=False,
                )
                for kind, send_map, recv_map in zip(
                    (
                        "COMM_LOCAL_GATHER",
                        "COMM_INTER_NODE",
                        "COMM_LOCAL_SCATTER",
                    ),
                    (stages[0], stages[2], stages[4]),
                    (stages[1], stages[3], stages[5]),
                ):
                    send_map = {
                        peer + rank_offset: value
                        for peer, value in send_map.items()
                    }
                    recv_map = {
                        peer + rank_offset: value
                        for peer, value in recv_map.items()
                    }
                    comm = builder.add(
                        kind,
                        layer=layer,
                        chunk=chunk,
                        deps=dispatch_deps,
                        resource="NETWORK",
                        sm_demand=config.sm_demand,
                        priority=0,
                        send_peers=send_map,
                        recv_peers=recv_map,
                        group="EP",
                        direction="C",
                        epoch=epoch,
                    )
                    dispatch_deps = (comm.node_id,)
            else:
                comm = builder.add(
                    "COMM_DISPATCH",
                    layer=layer,
                    chunk=chunk,
                    deps=dispatch_deps,
                    resource="NETWORK",
                    sm_demand=config.sm_demand,
                    priority=0,
                    send_peers={
                        _peer_rank(peer_ep, tp_rank, plan.tp) + rank_offset:
                        int(dispatch_bytes[local_ep, peer_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and dispatch_bytes[local_ep, peer_ep] > 0
                    },
                    recv_peers={
                        _peer_rank(peer_ep, tp_rank, plan.tp) + rank_offset:
                        int(dispatch_bytes[peer_ep, local_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and dispatch_bytes[peer_ep, local_ep] > 0
                    },
                    group="EP",
                    direction="C",
                    epoch=epoch,
                )
                dispatch_deps = (comm.node_id,)
            expert = builder.add(
                "GPU_GROUPED_GEMM",
                layer=layer,
                chunk=chunk,
                deps=dispatch_deps,
                duration_ns=fraction,
                sm_demand=config.sm_demand,
                timing_scope=expert_scope,
                dataflow_op=ops.get((layer, "expert"), -1),
                epoch=epoch,
            )
            combine_bytes = _byte_matrix(
                comm_counts, plan, payloads.combine, "CT"
            )
            combine_deps: Tuple[int, ...] = (expert.node_id,)
            if config.hierarchical:
                stages = _hierarchical_dispatch_peers(
                    comm_counts,
                    plan,
                    payloads.combine,
                    own_rank=local_rank,
                    tp_rank=tp_rank,
                    node_of_rank=node_of_rank,
                    reverse=True,
                )
                for kind, send_map, recv_map in zip(
                    (
                        "COMM_LOCAL_GATHER_COMBINE",
                        "COMM_INTER_NODE_COMBINE",
                        "COMM_LOCAL_SCATTER_COMBINE",
                    ),
                    (stages[0], stages[2], stages[4]),
                    (stages[1], stages[3], stages[5]),
                ):
                    send_map = {
                        peer + rank_offset: value
                        for peer, value in send_map.items()
                    }
                    recv_map = {
                        peer + rank_offset: value
                        for peer, value in recv_map.items()
                    }
                    comm = builder.add(
                        kind,
                        layer=layer,
                        chunk=chunk,
                        deps=combine_deps,
                        resource="NETWORK",
                        sm_demand=config.sm_demand,
                        priority=0,
                        send_peers=send_map,
                        recv_peers=recv_map,
                        group="EP",
                        direction="CT",
                        epoch=epoch,
                    )
                    combine_deps = (comm.node_id,)
            else:
                comm = builder.add(
                    "COMM_COMBINE",
                    layer=layer,
                    chunk=chunk,
                    deps=combine_deps,
                    resource="NETWORK",
                    sm_demand=config.sm_demand,
                    priority=0,
                    send_peers={
                        _peer_rank(peer_ep, tp_rank, plan.tp) + rank_offset:
                        int(combine_bytes[local_ep, peer_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and combine_bytes[local_ep, peer_ep] > 0
                    },
                    recv_peers={
                        _peer_rank(peer_ep, tp_rank, plan.tp) + rank_offset:
                        int(combine_bytes[peer_ep, local_ep])
                        for peer_ep in range(plan.ep)
                        if peer_ep != local_ep
                        and combine_bytes[peer_ep, local_ep] > 0
                    },
                    group="EP",
                    direction="CT",
                    epoch=epoch,
                )
                combine_deps = (comm.node_id,)
            if config.projection == "bigmac":
                project_up = builder.add(
                    "GPU_PROJECT_UP",
                    layer=layer,
                    chunk=chunk,
                    deps=combine_deps,
                    duration_ns=timing.project_up_ns,
                    sm_demand=config.sm_demand,
                    timing_scope=timing.timing_scope,
                    dataflow_op=ops.get((layer, "project_up"), -1),
                    epoch=epoch,
                )
                combine_deps = (project_up.node_id,)
            unpermute = builder.add(
                "GPU_UNPERMUTE",
                layer=layer,
                chunk=chunk,
                deps=combine_deps,
                duration_ns=timing.unpermute_ns,
                timing_scope=timing.timing_scope,
                epoch=epoch,
            )
            final_nodes.append(unpermute.node_id)
        previous_final = tuple(final_nodes)

    graph = Graph(
        rank=rank,
        world=total_world,
        ep=plan.ep,
        tp=plan.tp,
        phase=phase,
        dispatcher=config.mode,
        chunk_count=config.chunk_count,
        max_inflight_chunks=config.max_inflight_chunks,
        issue_policy=config.issue_policy,
        nodes=tuple(builder.nodes),
        start_latency_ns=int(start_latency_ns),
    )
    validate_graph(graph)
    return graph


def validate_graph(graph: Graph) -> None:
    node_ids = {node.node_id for node in graph.nodes}
    if len(node_ids) != len(graph.nodes):
        raise GraphError("duplicate graph node ids")
    if [node.node_id for node in graph.nodes] != list(
        range(len(graph.nodes))
    ):
        raise GraphError("graph node ids must be contiguous from zero")
    incoming = {node_id: 0 for node_id in node_ids}
    outgoing: Dict[int, List[int]] = {node_id: [] for node_id in node_ids}
    for node in graph.nodes:
        for dep in node.deps:
            if dep not in node_ids:
                raise GraphError(
                    f"node {node.node_id} references missing dep {dep}"
                )
            if dep >= node.node_id:
                raise GraphError(
                    f"node {node.node_id} depends on non-prior node {dep}"
                )
            incoming[node.node_id] += 1
            outgoing[dep].append(node.node_id)
        for peer in set(node.send_peers) | set(node.recv_peers):
            if peer == graph.rank:
                raise GraphError(
                    f"node {node.node_id} has a self network flow"
                )
    ready = [node_id for node_id, degree in incoming.items() if degree == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for successor in outgoing[current]:
            incoming[successor] -= 1
            if incoming[successor] == 0:
                ready.append(successor)
    if visited != len(graph.nodes):
        raise GraphError("graph contains a dependency cycle")
    for node in graph.nodes:
        for dep in node.hold_deps:
            if dep not in node_ids:
                raise GraphError(
                    f"node {node.node_id} holds on missing dep {dep}"
                )
            # A hold dependency must not be reachable from the holder via
            # regular edges, otherwise the holder can never be released.
            stack = [node.node_id]
            reachable = set()
            while stack:
                current = stack.pop()
                for successor in outgoing[current]:
                    if successor not in reachable:
                        reachable.add(successor)
                        stack.append(successor)
            if dep in reachable:
                raise GraphError(
                    f"node {node.node_id} hold dep {dep} is reachable "
                    "from the holder"
                )


def _peer_map(value: Mapping[int, int]) -> str:
    if not value:
        return "-"
    return ";".join(
        f"{peer}={int(value[peer])}" for peer in sorted(value)
    )


def graph_tsv(graph: Graph) -> str:
    lines = [
        f"schema_version {SCHEMA_VERSION}",
        f"rank {graph.rank}",
        f"world {graph.world}",
        f"ep {graph.ep}",
        f"tp {graph.tp}",
        f"phase {graph.phase}",
        f"dispatcher {graph.dispatcher}",
        f"chunk_count {graph.chunk_count}",
        f"max_inflight_chunks {graph.max_inflight_chunks}",
        f"issue_policy {graph.issue_policy}",
        f"start_latency_ns {graph.start_latency_ns}",
        f"nodes {len(graph.nodes)}",
    ]
    for node in graph.nodes:
        deps = ",".join(str(value) for value in node.deps) or "-"
        lines.append(
            "\t".join(
                (
                    str(node.node_id),
                    node.kind,
                    str(node.layer),
                    node.phase,
                    str(node.chunk),
                    deps,
                    node.resource,
                    str(node.units),
                    str(node.duration_ns),
                    str(node.sm_demand),
                    str(node.priority),
                    _peer_map(node.send_peers),
                    _peer_map(node.recv_peers),
                    node.group,
                    node.direction,
                    node.timing_scope,
                    str(node.dataflow_op),
                    str(node.epoch),
                    ",".join(str(value) for value in node.hold_deps) or "-",
                )
            )
        )
    return "\n".join(lines) + "\n"


def write_graphs(directory: Path, graphs: Sequence[Graph]) -> Path:
    """Write canonical JSON plus one per-rank TSV file."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": "GENERATED",
        "graphs": [graph.canonical_dict() for graph in graphs],
    }
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    json_path = directory / GRAPH_JSON
    json_path.write_text(data)
    digest = hashlib.sha256(data.encode("utf-8")).hexdigest()
    for graph in graphs:
        path = directory / f"rank_{graph.rank}.graph.tsv"
        path.write_text(graph_tsv(graph))
    (directory / "graph.sha256").write_text(digest + "\n")
    return json_path


def load_graph_tsv(path: Path) -> Graph:
    """Load a TSV graph for tests and tooling."""

    path = Path(path)
    lines = path.read_text().splitlines()
    header: Dict[str, str] = {}
    node_lines: List[str] = []
    node_count = None
    for line in lines:
        if node_count is None:
            key, _, value = line.partition(" ")
            header[key] = value
            if key == "nodes":
                node_count = int(value)
            continue
        if line.strip():
            node_lines.append(line)
    if node_count is None or len(node_lines) != node_count:
        raise GraphError(
            f"{path}: expected {node_count} nodes, got {len(node_lines)}"
        )
    nodes = []
    for index, line in enumerate(node_lines):
        cells = line.split("\t")
        if len(cells) not in (17, 18, 19):
            raise GraphError(f"{path}: node line {index} has {len(cells)} fields")
        send_peers = {
            int(item.split("=")[0]): int(item.split("=")[1])
            for item in cells[11].split(";")
            if item != "-"
        }
        recv_peers = {
            int(item.split("=")[0]): int(item.split("=")[1])
            for item in cells[12].split(";")
            if item != "-"
        }
        nodes.append(Node(
            node_id=int(cells[0]),
            kind=cells[1],
            layer=int(cells[2]),
            phase=cells[3],
            chunk=int(cells[4]),
            deps=() if cells[5] == "-" else tuple(
                int(value) for value in cells[5].split(",")
            ),
            resource=cells[6],
            units=int(cells[7]),
            duration_ns=int(cells[8]),
            sm_demand=int(cells[9]),
            priority=int(cells[10]),
            send_peers=send_peers,
            recv_peers=recv_peers,
            group=cells[13],
            direction=cells[14],
            timing_scope=cells[15],
            dataflow_op=int(cells[16]),
            epoch=(int(cells[17]) if len(cells) > 17 else 0),
            hold_deps=(
                () if len(cells) < 19 or cells[18] == "-" else tuple(
                    int(value) for value in cells[18].split(",")
                )
            ),
        ))
    graph = Graph(
        rank=int(header["rank"]),
        world=int(header["world"]),
        ep=int(header["ep"]),
        tp=int(header["tp"]),
        phase=header["phase"],
        dispatcher=header["dispatcher"],
        chunk_count=int(header["chunk_count"]),
        max_inflight_chunks=int(header["max_inflight_chunks"]),
        issue_policy=header["issue_policy"],
        start_latency_ns=int(header.get("start_latency_ns", -1)),
        nodes=tuple(nodes),
        source=str(path),
    )
    validate_graph(graph)
    return graph


def graph_bytes(graph: Graph, kind: Optional[str] = None) -> int:
    total = 0
    for node in graph.nodes:
        if kind and node.kind != kind:
            continue
        total += sum(node.send_peers.values())
    return total
