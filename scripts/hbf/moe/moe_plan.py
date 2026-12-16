#!/usr/bin/env python3
"""Single source of truth for MoE routing-derived traffic and work.

The plan keeps the real expert id until all derived quantities have been
computed.  In particular, Dispatch uses ``C[src, dst]`` and Combine uses
``C.T``; collapsing the selection to ``expert_id % ep`` too early only gives
the forward byte matrix and silently loses the reverse direction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = 1
PLAN_NAME = "route_plan.json"
SELECTION_NAME = "route_selection.npz"


class PlanError(ValueError):
    """Raised when a routing plan is missing, stale or internally invalid."""


@dataclass(frozen=True)
class RankBinding:
    """Explicit global rank -> TP/EP/DP/PP/node mapping."""

    world: int
    tp: int
    ep: int
    dp: int
    pp: int
    node_size: int
    tp_rank: Tuple[int, ...]
    ep_rank: Tuple[int, ...]
    dp_rank: Tuple[int, ...]
    pp_stage: Tuple[int, ...]
    node_id: Tuple[int, ...]
    local_rank: Tuple[int, ...]

    def __post_init__(self):
        for name in ("world", "tp", "ep", "dp", "pp", "node_size"):
            if int(getattr(self, name)) <= 0:
                raise PlanError(f"rank binding {name} must be positive")
        if self.world != self.tp * self.ep * self.dp * self.pp:
            raise PlanError(
                "rank binding world must equal TP*EP*DP*PP"
            )
        for name in (
            "tp_rank", "ep_rank", "dp_rank", "pp_stage",
            "node_id", "local_rank",
        ):
            if len(getattr(self, name)) != self.world:
                raise PlanError(f"rank binding {name} length mismatch")
        if any(value < 0 or value >= self.tp for value in self.tp_rank):
            raise PlanError("TP rank outside range")
        if any(value < 0 or value >= self.ep for value in self.ep_rank):
            raise PlanError("EP rank outside range")
        if any(value < 0 or value >= self.dp for value in self.dp_rank):
            raise PlanError("DP rank outside range")
        if any(value < 0 or value >= self.pp for value in self.pp_stage):
            raise PlanError("PP stage outside range")
        if any(value < 0 for value in self.node_id):
            raise PlanError("node id must be non-negative")
        if any(value < 0 or value >= self.node_size for value in self.local_rank):
            raise PlanError("local rank outside node size")

    @property
    def ep_world(self) -> int:
        return self.tp * self.ep

    def is_contiguous(self) -> bool:
        """True when rank -> node is the plain rank // node_size layout."""

        return all(
            self.node_id[rank] == rank // self.node_size
            and self.local_rank[rank] == rank % self.node_size
            for rank in range(self.world)
        )

    def with_node_size(self, node_size: int) -> "RankBinding":
        """Return the same coordinates on a different contiguous node size."""

        if node_size <= 0:
            raise PlanError("node_size must be positive")
        if not self.is_contiguous():
            raise PlanError(
                "cannot resize a non-contiguous rank binding node layout"
            )
        return RankBinding(
            world=self.world,
            tp=self.tp,
            ep=self.ep,
            dp=self.dp,
            pp=self.pp,
            node_size=node_size,
            tp_rank=self.tp_rank,
            ep_rank=self.ep_rank,
            dp_rank=self.dp_rank,
            pp_stage=self.pp_stage,
            node_id=tuple(
                rank // node_size for rank in range(self.world)
            ),
            local_rank=tuple(
                rank % node_size for rank in range(self.world)
            ),
        )

    def peer(
        self, ep_rank: int, tp_rank: int,
        dp_rank: int = 0, pp_stage: int = 0,
    ) -> int:
        for rank in range(self.world):
            if (
                self.ep_rank[rank] == ep_rank
                and self.tp_rank[rank] == tp_rank
                and self.dp_rank[rank] == dp_rank
                and self.pp_stage[rank] == pp_stage
            ):
                return rank
        raise PlanError(
            "rank binding has no peer for "
            f"EP{ep_rank}/TP{tp_rank}/DP{dp_rank}/PP{pp_stage}"
        )

    def node_of_ep(self) -> Tuple[int, ...]:
        """Return the node holding each EP replica.

        Every TP shard of one EP replica must share a node: the hierarchical
        dispatcher gathers to a single local leader per node.
        """
        nodes = []
        for ep_rank in range(self.ep):
            shard_nodes = {
                self.node_id[self.peer(ep_rank, tp_rank)]
                for tp_rank in range(self.tp)
            }
            if len(shard_nodes) != 1:
                raise PlanError(
                    f"EP replica {ep_rank} spans nodes {sorted(shard_nodes)}; "
                    "TP shards of one EP replica must share a node"
                )
            nodes.append(shard_nodes.pop())
        return tuple(nodes)

    def to_dict(self) -> Dict:
        return {
            "world": self.world,
            "tp": self.tp,
            "ep": self.ep,
            "dp": self.dp,
            "pp": self.pp,
            "node_size": self.node_size,
            "tp_rank": list(self.tp_rank),
            "ep_rank": list(self.ep_rank),
            "dp_rank": list(self.dp_rank),
            "pp_stage": list(self.pp_stage),
            "node_id": list(self.node_id),
            "local_rank": list(self.local_rank),
        }

    @staticmethod
    def from_dict(payload: Dict) -> "RankBinding":
        return RankBinding(
            world=int(payload["world"]),
            tp=int(payload["tp"]),
            ep=int(payload["ep"]),
            dp=int(payload["dp"]),
            pp=int(payload["pp"]),
            node_size=int(payload["node_size"]),
            tp_rank=tuple(int(value) for value in payload["tp_rank"]),
            ep_rank=tuple(int(value) for value in payload["ep_rank"]),
            dp_rank=tuple(int(value) for value in payload["dp_rank"]),
            pp_stage=tuple(int(value) for value in payload["pp_stage"]),
            node_id=tuple(int(value) for value in payload["node_id"]),
            local_rank=tuple(
                int(value) for value in payload["local_rank"]
            ),
        )


def default_rank_binding(
    *, tp: int, ep: int, dp: int = 1, pp: int = 1,
    node_size: int = 8,
) -> RankBinding:
    if node_size <= 0:
        raise PlanError("node_size must be positive")
    ep_world = tp * ep
    world = ep_world * dp * pp
    tp_values = []
    ep_values = []
    dp_values = []
    pp_values = []
    for rank in range(world):
        local = rank % ep_world
        outer = rank // ep_world
        pp_stage = outer // dp
        dp_rank = outer % dp
        tp_values.append(local % tp)
        ep_values.append(local // tp)
        dp_values.append(dp_rank)
        pp_values.append(pp_stage)
    return RankBinding(
        world=world,
        tp=tp,
        ep=ep,
        dp=dp,
        pp=pp,
        node_size=node_size,
        tp_rank=tuple(tp_values),
        ep_rank=tuple(ep_values),
        dp_rank=tuple(dp_values),
        pp_stage=tuple(pp_values),
        node_id=tuple(rank // node_size for rank in range(world)),
        local_rank=tuple(rank % node_size for rank in range(world)),
    )


@dataclass(frozen=True)
class RouteSemantics:
    capacity_per_expert: int = 0
    overflow: str = "drop"
    compute_padding: str = "none"
    wire_padding: bool = False
    replica_policy: str = "least_loaded"

    def __post_init__(self):
        if self.capacity_per_expert < 0:
            raise PlanError("capacity_per_expert must be non-negative")
        if self.overflow not in {"drop", "error"}:
            raise PlanError("overflow must be drop or error")
        if self.compute_padding not in {"none", "capacity"}:
            raise PlanError("compute_padding must be none or capacity")
        if self.wire_padding and self.compute_padding != "capacity":
            raise PlanError("wire_padding requires compute_padding=capacity")
        if self.replica_policy not in {"least_loaded", "lowest_rank"}:
            raise PlanError(
                "replica_policy must be least_loaded or lowest_rank"
            )


def _validate_binding_layout(binding: RankBinding, tp: int, ep: int) -> None:
    """Require one rank per (EP,TP,DP,PP) coordinate."""

    seen = set()
    for rank in range(binding.world):
        key = (
            binding.ep_rank[rank],
            binding.tp_rank[rank],
            binding.dp_rank[rank],
            binding.pp_stage[rank],
        )
        if key in seen:
            raise PlanError(
                f"rank binding has duplicate coordinate {key} at rank {rank}"
            )
        seen.add(key)
    expected = {
        (ep_rank, tp_rank, dp_rank, pp_stage)
        for ep_rank in range(ep)
        for tp_rank in range(tp)
        for dp_rank in range(binding.dp)
        for pp_stage in range(binding.pp)
    }
    if seen != expected:
        missing = sorted(expected - seen)
        raise PlanError(
            "rank binding is missing coordinates: "
            + ", ".join(str(item) for item in missing[:8])
        )


@dataclass(frozen=True)
class RoutingSnapshot:
    """Observed routing state for one epoch of a single run.

    ``selection`` is the raw token -> expert trace observed for this epoch and
    ``replicas`` is the per-expert replica placement.  Only tokens in this
    snapshot may be used for placement decisions: the compiler never consults
    later epochs, which is what keeps online/offline replay free of future
    information.
    """

    epoch: int
    selection: np.ndarray
    owners: Optional[np.ndarray] = None
    replicas: Optional[np.ndarray] = None
    source: str = "modulo"

    def __post_init__(self):
        if self.epoch < 0:
            raise PlanError("routing snapshot epoch must be non-negative")
        if self.selection.ndim != 3:
            raise PlanError(
                "routing snapshot selection must be [layers, tokens, topk]"
            )
        if self.owners is not None and self.owners.ndim != 1:
            raise PlanError("routing snapshot owners must be [experts]")
        if self.replicas is not None and self.replicas.ndim not in (2, 3):
            raise PlanError(
                "routing snapshot replicas must be [experts, replicas] "
                "or [layers, experts, replicas]"
            )
        if self.source not in {"modulo", "trace", "observed_least_loaded"}:
            raise PlanError(
                "routing snapshot source must be modulo, trace or "
                "observed_least_loaded"
            )

    def to_dict(self) -> Dict:
        return {
            "epoch": int(self.epoch),
            "source": self.source,
            "tokens": int(self.selection.shape[1]),
            "top_k": int(self.selection.shape[2]),
            "selection_sha256": _selection_sha256(self.selection),
        }


@dataclass(frozen=True)
class EpochRouting:
    """Per-layer routing for one epoch plus its placement metadata."""

    epoch: int
    snapshot: RoutingSnapshot
    layers: Tuple["LayerRouting", ...]
    node_of_ep: Tuple[int, ...] = ()

    def popularity(self, num_experts: int) -> np.ndarray:
        return np.bincount(
            self.snapshot.selection.ravel(), minlength=num_experts
        ).astype(np.int64)


@dataclass(frozen=True)
class LayerRouting:
    """Routing-derived quantities for one MoE layer."""

    dispatch: np.ndarray          # C[src_ep, dst_ep], accepted assignments
    incoming_tokens: np.ndarray   # accepted assignments processed per EP rank
    touched_experts: Tuple[Tuple[int, ...], ...]
    expert_counts: np.ndarray     # N[src_ep, expert_id]
    attempted: int = 0
    accepted: int = 0
    dropped: int = 0
    padding_slots: int = 0
    destination_expert_counts: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    assignment_owners: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    wire_dispatch: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    wire_owners: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )

    def matrix(self, direction: str, wire: bool = False) -> np.ndarray:
        key = direction.upper()
        matrix = self.dispatch
        if wire and self.wire_dispatch.size:
            matrix = self.wire_dispatch
        if key == "C":
            return matrix
        if key in ("CT", "C_T", "TRANSPOSE"):
            return matrix.T
        raise PlanError(f"unknown route direction: {direction}")

    def padding_tokens_for_rank(self, ep_rank: int, capacity: int) -> int:
        """Local compute padding of the experts hosted by one EP rank."""

        if capacity <= 0:
            return 0
        total = 0
        for expert in self.touched_experts[ep_rank]:
            count = int(self.destination_expert_counts[ep_rank][expert])
            total += max(0, capacity - count)
        return total


@dataclass(frozen=True)
class RoutePlan:
    """In-memory routing plan."""

    ep: int
    tp: int
    world: int
    num_experts: int
    tokens: int
    selection: np.ndarray
    layers: Tuple[LayerRouting, ...]
    selection_sha256: str = ""
    semantics: RouteSemantics = field(default_factory=RouteSemantics)
    owners_by_layer: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    replicas_by_layer: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0, 0), dtype=np.int64)
    )
    binding: RankBinding = None
    epochs: Tuple[EpochRouting, ...] = ()

    def layer(self, index: int) -> LayerRouting:
        if index < 0 or index >= len(self.layers):
            raise PlanError(
                f"layer {index} outside plan range [0, {len(self.layers)})"
            )
        return self.layers[index]

    def epoch_count(self) -> int:
        return len(self.epochs) if self.epochs else 1

    def layers_for_epoch(self, epoch: int) -> Tuple[LayerRouting, ...]:
        if not self.epochs:
            if epoch != 0:
                raise PlanError(f"route plan has no epoch {epoch}")
            return self.layers
        if epoch < 0 or epoch >= len(self.epochs):
            raise PlanError(f"route plan has no epoch {epoch}")
        return self.epochs[epoch].layers

    def epoch_entries(self) -> Tuple[EpochRouting, ...]:
        """Return explicit epochs, synthesising one from the base plan."""

        if self.epochs:
            return self.epochs
        snapshot = RoutingSnapshot(
            epoch=0,
            selection=self.selection,
            source="modulo",
        )
        return (
            EpochRouting(
                epoch=0,
                snapshot=snapshot,
                layers=self.layers,
                node_of_ep=(
                    self.binding.node_of_ep()
                    if self.binding is not None else ()
                ),
            ),
        )


def _selection_sha256(selection: np.ndarray) -> str:
    array = np.ascontiguousarray(selection.astype(np.int16, copy=False))
    return hashlib.sha256(array.tobytes()).hexdigest()


def observed_least_loaded_replicas(
    selection: np.ndarray,
    *,
    ep: int,
    num_experts: int,
    replicas_per_expert: int = 1,
) -> np.ndarray:
    """Greedy least-loaded replica placement from one observed window.

    The caller passes only the tokens observed up to the epoch start, so the
    placement cannot use future popularity by construction.
    """

    if replicas_per_expert <= 0 or replicas_per_expert > ep:
        raise PlanError(
            f"replicas_per_expert={replicas_per_expert} outside [1, {ep}]"
        )
    array = np.asarray(selection, dtype=np.int64)
    if array.ndim != 3:
        raise PlanError("selection must be [layers, tokens, topk]")
    if array.size and (array.min() < 0 or array.max() >= num_experts):
        raise PlanError("selection expert id outside observed expert range")
    table = np.full(
        (array.shape[0], num_experts, replicas_per_expert), -1, dtype=np.int64
    )
    for layer in range(array.shape[0]):
        popularity = np.bincount(
            array[layer].ravel(), minlength=num_experts
        ).astype(np.int64)
        loads = np.zeros(ep, dtype=np.int64)
        for expert in np.argsort(-popularity, kind="stable"):
            chosen = np.argsort(loads, kind="stable")[:replicas_per_expert]
            table[layer, expert, :] = chosen
            loads[chosen] += popularity[expert]
    return np.ascontiguousarray(table)


def _validate_owners(owners, layers: int, experts: int, ep: int) -> np.ndarray:
    if owners is None:
        return np.tile(
            (np.arange(experts, dtype=np.int64) % ep), (layers, 1)
        )
    array = np.asarray(owners, dtype=np.int64)
    if array.shape != (layers, experts):
        raise PlanError(
            "owners_by_layer must have shape [layers, experts], got "
            f"{array.shape}"
        )
    if array.size and (array.min() < 0 or array.max() >= ep):
        raise PlanError("owner rank outside EP range")
    return np.ascontiguousarray(array)


def _validate_replicas(
    replica_table,
    owners: np.ndarray,
    layers: int,
    experts: int,
    ep: int,
) -> np.ndarray:
    if replica_table is None:
        return owners[:, :, None]
    array = np.asarray(replica_table, dtype=np.int64)
    if array.ndim != 3 or array.shape[:2] != (layers, experts):
        raise PlanError(
            "replica_table must have shape [layers, experts, replicas], "
            f"got {array.shape}"
        )
    valid = array >= 0
    if np.any((array < -1) | (array >= ep)):
        raise PlanError("replica rank outside EP range")
    for layer in range(layers):
        for expert in range(experts):
            present = array[layer, expert][valid[layer, expert]]
            if len(set(int(value) for value in present)) != len(present):
                raise PlanError(
                    f"duplicate replica for layer {layer} expert {expert}"
                )
            if not np.any(valid[layer, expert]):
                raise PlanError(
                    f"layer {layer} expert {expert} has no replica"
                )
    return np.ascontiguousarray(array)


def _validate_selection(
    selection: np.ndarray,
    ep: int,
    tp: int,
    num_experts: Optional[int],
    tokens: Optional[int],
) -> np.ndarray:
    if selection.ndim != 3:
        raise PlanError(
            "routing selection must have shape [layers, tokens, topk], "
            f"got {selection.shape}"
        )
    if ep <= 0 or tp <= 0:
        raise PlanError("ep and tp must be positive")
    if tokens is not None:
        if tokens <= 0:
            raise PlanError("tokens must be positive")
        if tokens > selection.shape[1]:
            raise PlanError(
                f"requested {tokens} tokens but trace only has "
                f"{selection.shape[1]}"
            )
        selection = selection[:, :tokens, :]
    if num_experts is None:
        num_experts = int(selection.max()) + 1
    if num_experts <= 0:
        raise PlanError("num_experts must be positive")
    if selection.size and (selection.min() < 0 or selection.max() >= num_experts):
        raise PlanError(
            f"selection expert id outside [0, {num_experts})"
        )
    return np.ascontiguousarray(selection, dtype=np.int16)


def _build_layers(
    selection: np.ndarray,
    ep: int,
    num_experts: int,
    semantics: RouteSemantics,
    replicas_all: np.ndarray,
) -> Tuple[LayerRouting, ...]:
    """Derive every layer quantity from one accepted assignment matrix."""

    token_count = selection.shape[1]
    source_ep = np.arange(token_count, dtype=np.int64) % ep
    layers: List[LayerRouting] = []
    for layer in range(selection.shape[0]):
        raw = selection[layer].astype(np.int64, copy=False)
        accepted_mask = np.ones(raw.shape, dtype=bool)
        assignment_owners = np.full(raw.shape, -1, dtype=np.int64)
        if semantics.capacity_per_expert:
            counts = np.zeros(num_experts, dtype=np.int64)
            for flat_index in range(raw.size):
                expert = int(raw.ravel()[flat_index])
                if counts[expert] >= semantics.capacity_per_expert:
                    if semantics.overflow == "error":
                        raise PlanError(
                            f"layer {layer}: expert {expert} exceeds capacity "
                            f"{semantics.capacity_per_expert}"
                        )
                    accepted_mask.ravel()[flat_index] = False
                else:
                    counts[expert] += 1
        experts = raw
        replicas = replicas_all[layer]
        valid = accepted_mask.ravel()
        expert_values = experts.ravel()[valid]
        source_values = np.repeat(source_ep, experts.shape[1])[valid]
        if replicas.shape[1] == 1:
            destination_values = replicas[:, 0][expert_values]
            assignment_owners.ravel()[valid] = destination_values
        else:
            loads = np.zeros(ep, dtype=np.int64)
            for flat_index in np.flatnonzero(valid):
                expert = int(experts.ravel()[flat_index])
                candidates = replicas[expert]
                candidates = candidates[candidates >= 0]
                if semantics.replica_policy == "lowest_rank":
                    owner = int(candidates.min())
                else:
                    owner = int(candidates[
                        np.argmin(loads[candidates])
                    ])
                assignment_owners.ravel()[flat_index] = owner
                loads[owner] += 1
            destination_values = assignment_owners.ravel()[valid]
        flat = source_values * num_experts + expert_values
        expert_counts = np.bincount(
            flat, minlength=ep * num_experts
        ).reshape(ep, num_experts).astype(np.int64)

        destination_flat = destination_values * num_experts + expert_values
        destination_counts = np.bincount(
            destination_flat, minlength=ep * num_experts
        ).reshape(ep, num_experts).astype(np.int64)
        dispatch = np.bincount(
            source_values * ep + destination_values,
            minlength=ep * ep,
        ).reshape(ep, ep).astype(np.int64)

        # Wire accounting: a dropped slot enters the expert batch as padding
        # only when the policy says it is still transmitted; otherwise the
        # wire matrix equals the accepted assignments exactly.
        wire_owners = np.full(raw.shape, -1, dtype=np.int64)
        wire_owners.ravel()[valid] = assignment_owners.ravel()[valid]
        for flat_index in np.flatnonzero(~valid):
            expert = int(experts.ravel()[flat_index])
            candidates = replicas[expert]
            candidates = candidates[candidates >= 0]
            wire_owners.ravel()[flat_index] = int(candidates[0])
        wire_source_values = np.repeat(source_ep, experts.shape[1])
        wire_dispatch = np.bincount(
            wire_source_values * ep + wire_owners.ravel(),
            minlength=ep * ep,
        ).reshape(ep, ep).astype(np.int64)
        if semantics.wire_padding:
            if int(wire_dispatch.sum()) != int(raw.size):
                raise PlanError(
                    f"layer {layer}: wire padding must carry every attempted "
                    "assignment"
                )
        else:
            wire_dispatch = dispatch.copy()
            wire_owners = assignment_owners.copy()

        incoming = destination_counts.sum(axis=0)
        incoming_tokens = np.zeros(ep, dtype=np.int64)
        touched: List[Tuple[int, ...]] = []
        for dst in range(ep):
            local = np.flatnonzero(
                (destination_counts[dst] > 0)
            )
            touched.append(tuple(int(value) for value in local))
            incoming_tokens[dst] = int(destination_counts[dst].sum())

        assignments = int(dispatch.sum())
        attempted = int(raw.size)
        accepted = int(valid.sum())
        dropped = attempted - accepted
        padding_slots = 0
        if semantics.compute_padding == "capacity":
            padding_slots = max(
                0,
                semantics.capacity_per_expert * num_experts - accepted,
            )
        if assignments != accepted:
            raise PlanError(
                f"layer {layer}: assignments {assignments} != accepted "
                f"{accepted}"
            )
        if attempted != accepted + dropped:
            raise PlanError(f"layer {layer}: assignment conservation failed")
        layers.append(
            LayerRouting(
                dispatch=dispatch,
                incoming_tokens=incoming_tokens,
                touched_experts=tuple(touched),
                expert_counts=expert_counts,
                attempted=attempted,
                accepted=accepted,
                dropped=dropped,
                padding_slots=padding_slots,
                destination_expert_counts=destination_counts,
                assignment_owners=assignment_owners,
                wire_dispatch=wire_dispatch,
                wire_owners=wire_owners,
            )
        )
    return tuple(layers)


def build_route_plan(
    selection: np.ndarray,
    *,
    ep: int,
    tp: int = 1,
    world: Optional[int] = None,
    num_experts: Optional[int] = None,
    tokens: Optional[int] = None,
    semantics: Optional[RouteSemantics] = None,
    owners_by_layer=None,
    replica_table=None,
    binding: Optional[RankBinding] = None,
    routing_epochs: Optional[Sequence[RoutingSnapshot]] = None,
) -> RoutePlan:
    """Derive all routing-dependent quantities from one trace slice.

    ``RoutePlan.world`` stays the EP dispatch world (TP*EP).  A supplied
    ``RankBinding`` may span EP*TP*DP*PP, which is how v3 training runs stop
    assuming that the global world equals EP*TP.
    """

    selection = _validate_selection(selection, ep, tp, num_experts, tokens)
    if num_experts is None:
        num_experts = int(selection.max()) + 1
    dispatch_world = ep * tp
    if binding is None:
        if world is not None and world != dispatch_world:
            raise PlanError(
                f"world={world} does not equal ep*tp={dispatch_world}"
            )
        binding = default_rank_binding(tp=tp, ep=ep)
    else:
        if world is not None and world != binding.world:
            raise PlanError(
                f"world={world} does not match rank binding "
                f"world={binding.world}"
            )
        if binding.tp != tp or binding.ep != ep:
            raise PlanError("rank binding does not match plan TP/EP shape")
        _validate_binding_layout(binding, tp, ep)
    node_of_ep = binding.node_of_ep()

    token_count = selection.shape[1]
    semantics = semantics or RouteSemantics()
    owners_all = _validate_owners(
        owners_by_layer, selection.shape[0], num_experts, ep
    )
    replicas_all = _validate_replicas(
        replica_table,
        owners_all,
        selection.shape[0],
        num_experts,
        ep,
    )
    layers = _build_layers(
        selection, ep, num_experts, semantics, replicas_all
    )

    epochs: Tuple[EpochRouting, ...] = ()
    if routing_epochs is not None:
        if not routing_epochs:
            raise PlanError("routing_epochs must not be empty")
        first = routing_epochs[0]
        first_selection = _validate_selection(
            first.selection, ep, tp, num_experts, token_count
        )
        if _selection_sha256(first_selection) != _selection_sha256(selection):
            raise PlanError(
                "base selection must equal the first routing epoch"
            )
        built: List[EpochRouting] = []
        previous = -1
        for snapshot in routing_epochs:
            if snapshot.epoch <= previous:
                raise PlanError("routing epochs must increase")
            previous = snapshot.epoch
            epoch_selection = _validate_selection(
                snapshot.selection, ep, tp, num_experts, token_count
            )
            epoch_owners = _validate_owners(
                snapshot.owners if snapshot.owners is not None
                else owners_by_layer,
                epoch_selection.shape[0],
                num_experts,
                ep,
            )
            epoch_replica_table = snapshot.replicas
            if (
                epoch_replica_table is not None
                and np.asarray(epoch_replica_table).ndim == 2
            ):
                epoch_replica_table = np.tile(
                    np.asarray(epoch_replica_table)[None, :, :],
                    (epoch_selection.shape[0], 1, 1),
                )
            epoch_replicas = _validate_replicas(
                epoch_replica_table,
                epoch_owners,
                epoch_selection.shape[0],
                num_experts,
                ep,
            )
            built.append(
                EpochRouting(
                    epoch=int(snapshot.epoch),
                    snapshot=snapshot,
                    layers=_build_layers(
                        epoch_selection,
                        ep,
                        num_experts,
                        semantics,
                        epoch_replicas,
                    ),
                    node_of_ep=node_of_ep,
                )
            )
        epochs = tuple(built)

    return RoutePlan(
        ep=ep,
        tp=tp,
        world=dispatch_world,
        num_experts=num_experts,
        tokens=token_count,
        selection=selection,
        layers=layers,
        selection_sha256=_selection_sha256(selection),
        semantics=semantics,
        owners_by_layer=owners_all,
        replicas_by_layer=replicas_all,
        binding=binding,
        epochs=epochs,
    )


def plan_to_dict(plan: RoutePlan) -> Dict:
    """Return the JSON-serialisable metadata portion of a plan."""

    return {
        "schema_version": SCHEMA_VERSION,
        "ep": plan.ep,
        "tp": plan.tp,
        "world": plan.world,
        "num_experts": plan.num_experts,
        "tokens": plan.tokens,
        "top_k": int(plan.selection.shape[2]),
        "selection_sha256": plan.selection_sha256,
        "rank_binding": (
            plan.binding.to_dict() if plan.binding is not None else None
        ),
        "routing_epochs": [entry.snapshot.to_dict() for entry in plan.epochs],
        "node_of_ep": (
            list(plan.binding.node_of_ep())
            if plan.binding is not None else []
        ),
        "semantics": {
            "capacity_per_expert": int(
                plan.semantics.capacity_per_expert
            ),
            "overflow": plan.semantics.overflow,
            "compute_padding": plan.semantics.compute_padding,
            "wire_padding": bool(plan.semantics.wire_padding),
            "replica_policy": plan.semantics.replica_policy,
        },
        "layers": [
            {
                "dispatch": layer.dispatch.astype(int).tolist(),
                "incoming_tokens": layer.incoming_tokens.astype(int).tolist(),
                "touched_experts": [list(ids) for ids in layer.touched_experts],
                "assignments": int(layer.dispatch.sum()),
                "attempted": int(layer.attempted),
                "accepted": int(layer.accepted),
                "dropped": int(layer.dropped),
                "padding_slots": int(layer.padding_slots),
                "wire_dispatch": (
                    layer.wire_dispatch.astype(int).tolist()
                    if layer.wire_dispatch.size else []
                ),
                "wire_assignments": (
                    int(layer.wire_dispatch.sum())
                    if layer.wire_dispatch.size else 0
                ),
            }
            for layer in plan.layers
        ],
    }


def write_route_plan(directory: Path, plan: RoutePlan) -> Path:
    """Persist selection and metadata, returning the JSON path."""

    directory.mkdir(parents=True, exist_ok=True)
    selection_path = directory / SELECTION_NAME
    arrays = {
        "selection": plan.selection,
        "owners_by_layer": plan.owners_by_layer,
        "replicas_by_layer": plan.replicas_by_layer,
    }
    for index, entry in enumerate(plan.epochs):
        arrays[f"epoch_{index}_selection"] = entry.snapshot.selection
        if entry.snapshot.owners is not None:
            arrays[f"epoch_{index}_owners"] = entry.snapshot.owners
        if entry.snapshot.replicas is not None:
            arrays[f"epoch_{index}_replicas"] = entry.snapshot.replicas
    np.savez_compressed(selection_path, **arrays)
    payload = plan_to_dict(plan)
    payload["selection_file"] = selection_path.name
    path = directory / PLAN_NAME
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_route_plan(directory: Path) -> RoutePlan:
    """Load and verify a persisted route plan."""

    directory = Path(directory)
    path = directory / PLAN_NAME
    if not path.exists():
        raise PlanError(f"route plan not found: {path}")
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise PlanError(
            f"unsupported route plan schema {payload.get('schema_version')}"
        )
    selection_path = directory / payload.get("selection_file", SELECTION_NAME)
    if not selection_path.exists():
        raise PlanError(f"route selection not found: {selection_path}")
    selection_data = np.load(selection_path)
    selection = selection_data["selection"]
    owners = (
        selection_data["owners_by_layer"]
        if "owners_by_layer" in selection_data
        else None
    )
    replicas = (
        selection_data["replicas_by_layer"]
        if "replicas_by_layer" in selection_data
        else None
    )
    semantics_payload = payload.get("semantics") or {}
    semantics = RouteSemantics(
        capacity_per_expert=int(
            semantics_payload.get("capacity_per_expert", 0)
        ),
        overflow=str(semantics_payload.get("overflow", "drop")),
        compute_padding=str(
            semantics_payload.get("compute_padding", "none")
        ),
        wire_padding=bool(semantics_payload.get("wire_padding", False)),
        replica_policy=str(
            semantics_payload.get("replica_policy", "least_loaded")
        ),
    )
    binding_payload = payload.get("rank_binding")
    binding = (
        RankBinding.from_dict(binding_payload)
        if binding_payload is not None else None
    )
    epoch_payloads = payload.get("routing_epochs") or []
    snapshots = []
    for index, epoch_payload in enumerate(epoch_payloads):
        key = f"epoch_{index}_selection"
        if key not in selection_data:
            raise PlanError(f"routing epoch {index} selection missing")
        snapshots.append(RoutingSnapshot(
            epoch=int(epoch_payload["epoch"]),
            selection=selection_data[key],
            owners=(
                selection_data[f"epoch_{index}_owners"]
                if f"epoch_{index}_owners" in selection_data else None
            ),
            replicas=(
                selection_data[f"epoch_{index}_replicas"]
                if f"epoch_{index}_replicas" in selection_data else None
            ),
            source=str(epoch_payload.get("source", "trace")),
        ))
    plan = build_route_plan(
        selection,
        ep=int(payload["ep"]),
        tp=int(payload["tp"]),
        world=(int(payload["world"]) if binding is None else None),
        num_experts=int(payload["num_experts"]),
        tokens=int(payload["tokens"]),
        semantics=semantics,
        owners_by_layer=owners,
        replica_table=replicas,
        binding=binding,
        routing_epochs=snapshots or None,
    )
    if plan.world != int(payload["world"]):
        raise PlanError("route plan dispatch world mismatch")
    if plan.selection_sha256 != payload.get("selection_sha256"):
        raise PlanError("route plan selection hash mismatch")
    for index, layer_payload in enumerate(payload.get("layers", [])):
        layer = plan.layer(index)
        if layer.dispatch.tolist() != layer_payload["dispatch"]:
            raise PlanError(f"route plan layer {index} dispatch mismatch")
        if layer.incoming_tokens.tolist() != layer_payload["incoming_tokens"]:
            raise PlanError(f"route plan layer {index} incoming mismatch")
        if "attempted" in layer_payload:
            if (
                layer.attempted != int(layer_payload["attempted"])
                or layer.accepted != int(layer_payload["accepted"])
                or layer.dropped != int(layer_payload["dropped"])
                or layer.padding_slots != int(layer_payload["padding_slots"])
            ):
                raise PlanError(
                    f"route plan layer {index} assignment counters mismatch"
                )
    for epoch_index, entry in enumerate(plan.epochs):
        epoch_payload = epoch_payloads[epoch_index]
        if entry.snapshot.to_dict()["selection_sha256"] != epoch_payload.get(
            "selection_sha256"
        ):
            raise PlanError(
                f"routing epoch {epoch_index} selection hash mismatch"
            )
        for index, layer in enumerate(entry.layers):
            if int(layer.dispatch.sum()) != int(layer.accepted):
                raise PlanError(
                    f"routing epoch {epoch_index} layer {index} not conserved"
                )
    return plan


def rank_ep(global_rank: int, tp: int) -> int:
    if tp <= 0 or global_rank < 0:
        raise PlanError("invalid rank/tp for EP mapping")
    return global_rank // tp


def rank_tp(global_rank: int, tp: int) -> int:
    if tp <= 0 or global_rank < 0:
        raise PlanError("invalid rank/tp for TP mapping")
    return global_rank % tp


def write_ep_matrices(
    directory: Path,
    plan: RoutePlan,
    *,
    line_indices: Sequence[int],
    op_indices: Sequence[int],
    activation_bytes: int,
    direction: str = "C",
    world: Optional[int] = None,
    append: bool = False,
) -> None:
    """Write the existing five-column EP sidecar for one route direction.

    ``line_indices[i]`` and ``op_indices[i]`` identify the workload row and
    operation slot for layer ``i``.  The matrix is expressed in EP-rank space
    and expanded to global ranks with the same TP leader convention used by
    the runtime.
    """

    if len(line_indices) != len(plan.layers):
        raise PlanError(
            f"{len(line_indices)} line indices for {len(plan.layers)} layers"
        )
    if len(op_indices) != len(plan.layers):
        raise PlanError(
            f"{len(op_indices)} op indices for {len(plan.layers)} layers"
        )
    if activation_bytes <= 0:
        raise PlanError("activation_bytes must be positive")
    world = plan.world if world is None else int(world)
    if world != plan.world:
        raise PlanError(f"world={world} does not match plan world={plan.world}")

    directory.mkdir(parents=True, exist_ok=True)
    matrix_key = direction.upper()
    for rank in range(world):
        ep_rank = rank_ep(rank, plan.tp)
        tp_rank = rank_tp(rank, plan.tp)
        rows = []
        for layer_index, layer in enumerate(plan.layers):
            counts = layer.matrix(matrix_key)
            line_index = int(line_indices[layer_index])
            op_index = int(op_indices[layer_index])
            for peer_ep in range(plan.ep):
                peer_rank = peer_ep * plan.tp + tp_rank
                send = int(counts[ep_rank, peer_ep]) * activation_bytes
                recv = int(counts[peer_ep, ep_rank]) * activation_bytes
                rows.append(
                    f"{line_index},{op_index},{peer_rank},{send},{recv}\n"
                )
        mode = "a" if append else "w"
        with (directory / f"rank_{rank}.csv").open(mode) as stream:
            stream.write("".join(rows))


def write_ep_matrix_rows(
    directory: Path,
    plan: RoutePlan,
    *,
    entries: Sequence[Tuple[int, int, int]],
    activation_bytes: int,
    direction: str = "C",
    append: bool = False,
) -> None:
    """Write arbitrary ``(layer, row, op)`` route entries.

    Training repeats the same layer across gradient-accumulation passes, so a
    single row per plan layer is insufficient.
    """

    if activation_bytes <= 0:
        raise PlanError("activation_bytes must be positive")
    parsed = []
    for layer_index, row_index, op_index in entries:
        if layer_index < 0 or layer_index >= len(plan.layers):
            raise PlanError(f"invalid layer index {layer_index} in EP rows")
        if row_index < 0 or op_index < 0:
            raise PlanError("row/op indices must be non-negative")
        parsed.append((layer_index, row_index, op_index))
    directory.mkdir(parents=True, exist_ok=True)
    matrix_key = direction.upper()
    for rank in range(plan.world):
        ep_rank = rank_ep(rank, plan.tp)
        tp_rank = rank_tp(rank, plan.tp)
        rows = []
        for layer_index, row_index, op_index in parsed:
            counts = plan.layer(layer_index).matrix(matrix_key)
            for peer_ep in range(plan.ep):
                peer_rank = peer_ep * plan.tp + tp_rank
                send = int(counts[ep_rank, peer_ep]) * activation_bytes
                recv = int(counts[peer_ep, ep_rank]) * activation_bytes
                rows.append(
                    f"{row_index},{op_index},{peer_rank},{send},{recv}\n"
                )
        mode = "a" if append else "w"
        with (directory / f"rank_{rank}.csv").open(mode) as stream:
            stream.write("".join(rows))


def write_rank_compute(
    directory: Path,
    plan: RoutePlan,
    *,
    row_indices: Sequence[int],
    base_compute_ns: Sequence[int],
    phase: str = "FORWARD",
    pass_index: int = 0,
    activation_flops_per_token: float = 0.0,
    source: str = "MODELLED_LINEAR",
) -> None:
    """Write per-rank compute overrides derived from incoming assignments.

    ``base_compute_ns[layer]`` must be the balanced profile value.  Scaling by
    actual incoming assignments makes balanced routing reproduce it exactly.
    """

    if len(row_indices) != len(plan.layers):
        raise PlanError("row_indices must match plan layers")
    if len(base_compute_ns) != len(plan.layers):
        raise PlanError("base_compute_ns must match plan layers")
    directory.mkdir(parents=True, exist_ok=True)
    balanced = plan.tokens * int(plan.selection.shape[2]) / float(plan.ep)
    if balanced <= 0:
        raise PlanError("balanced token count is zero")

    for rank in range(plan.world):
        ep_rank = rank_ep(rank, plan.tp)
        rows = [f"# schema_version {SCHEMA_VERSION}\n"]
        for layer_index, layer in enumerate(plan.layers):
            scale = float(layer.incoming_tokens[ep_rank]) / balanced
            compute = max(1, int(round(float(base_compute_ns[layer_index]) * scale)))
            rows.append(
                f"{pass_index},{int(row_indices[layer_index])},{phase},"
                f"{compute},{source},route_scale_{scale:.9f}\n"
            )
        (directory / f"rank_{rank}.compute.csv").write_text("".join(rows))


def load_rank_compute(path: Path) -> Dict[Tuple[int, int, str], int]:
    """Load ``pass,row,phase,compute_ns,source,profile_key`` overrides."""

    path = Path(path)
    if not path.exists():
        raise PlanError(f"rank compute override not found: {path}")
    result: Dict[Tuple[int, int, str], int] = {}
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) < 4:
            raise PlanError(f"{path}:{line_number}: expected at least 4 fields")
        key = (int(fields[0]), int(fields[1]), fields[2].upper())
        value = int(fields[3])
        if value <= 0:
            raise PlanError(f"{path}:{line_number}: compute_ns must be positive")
        if key in result:
            raise PlanError(f"{path}:{line_number}: duplicate key {key}")
        result[key] = value
    return result


def iter_expert_blocks(
    touched_experts: Iterable[int], blocks: Sequence[Dict]
) -> List[Dict]:
    """Select the actual touched expert blocks, never the first N blocks."""

    by_id = {}
    for block in blocks:
        expert_id = block.get("expert_id", block.get("expert"))
        if expert_id is None:
            raise PlanError("expert block is missing expert id")
        by_id[int(expert_id)] = block
    missing = [eid for eid in touched_experts if eid not in by_id]
    if missing:
        raise PlanError(f"touched experts missing from manifest: {missing[:8]}")
    return [by_id[int(eid)] for eid in touched_experts]