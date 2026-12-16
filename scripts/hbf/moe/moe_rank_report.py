#!/usr/bin/env python3
"""Per-rank routing and grouped-GEMM shape report.

One row per (epoch, layer, EP rank).  The report is derived only from the
accepted assignment matrix, so Dispatch/Combine conservation and the local
expert batch can be audited without re-running the compiler.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import moe_plan

REPORT_NAME = "rank_routing.csv"
HEADER = (
    "epoch,layer,ep_rank,tp_shards,attempted,accepted,dropped,padded,"
    "touched_experts,touched_replicas,gemm_tokens,gemm_groups,"
    "n_dim,k_dim,send_assignments,recv_assignments,dispatch_bytes,"
    "combine_bytes\n"
)


def rank_rows(plan: moe_plan.RoutePlan) -> List[dict]:
    capacity = plan.semantics.capacity_per_expert
    rows = []
    for entry in plan.epoch_entries():
        for layer, routing in enumerate(entry.layers):
            dispatch = routing.matrix("C")
            for ep_rank in range(plan.ep):
                accepted = int(routing.destination_expert_counts[ep_rank].sum())
                padded = (
                    routing.padding_tokens_for_rank(ep_rank, capacity)
                    if plan.semantics.compute_padding == "capacity" else 0
                )
                touched = routing.touched_experts[ep_rank]
                replicas = 0
                for expert in touched:
                    replicas += int(
                        (plan.replicas_by_layer[layer][expert] >= 0).sum()
                    ) if plan.replicas_by_layer.size else 1
                send = int(dispatch[ep_rank].sum()) - int(
                    dispatch[ep_rank, ep_rank]
                )
                recv = int(dispatch[:, ep_rank].sum()) - int(
                    dispatch[ep_rank, ep_rank]
                )
                rows.append({
                    "epoch": entry.epoch,
                    "layer": layer,
                    "ep_rank": ep_rank,
                    "tp_shards": plan.tp,
                    "attempted": routing.attempted,
                    "accepted": accepted,
                    "dropped": routing.dropped,
                    "padded": padded,
                    "touched_experts": len(touched),
                    "touched_replicas": replicas,
                    "gemm_tokens": accepted + padded,
                    "gemm_groups": len(touched),
                    "send_assignments": max(0, send),
                    "recv_assignments": max(0, recv),
                })
    return rows


def write_rank_report(
    directory: Path,
    plan: moe_plan.RoutePlan,
    *,
    hidden: int = 0,
    intermediate: int = 0,
    dispatch_bytes_per_slot: int = 0,
    combine_bytes_per_slot: int = 0,
) -> Path:
    """Write ``rank_routing.csv``; dimensions are filled when supplied."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for row in rank_rows(plan):
        n_dim = (
            int(intermediate * 2 // plan.tp) if intermediate else 0
        )
        k_dim = int(hidden // plan.tp) if hidden else 0
        lines.append(
            f"{row['epoch']},{row['layer']},{row['ep_rank']},"
            f"{row['tp_shards']},{row['attempted']},{row['accepted']},"
            f"{row['dropped']},{row['padded']},"
            f"{row['touched_experts']},{row['touched_replicas']},"
            f"{row['gemm_tokens']},{row['gemm_groups']},"
            f"{n_dim},{k_dim},{row['send_assignments']},"
            f"{row['recv_assignments']},"
            f"{row['send_assignments'] * dispatch_bytes_per_slot},"
            f"{row['recv_assignments'] * combine_bytes_per_slot}\n"
        )
    path = directory / REPORT_NAME
    path.write_text("".join(lines))
    return path
