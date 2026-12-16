#!/usr/bin/env python3
"""Compile an existing route plan into v3 MoE graph assets.

Inputs stay declarative: route_plan.json, CommSpec, dispatcher and optional
per-layer timing.  The output workload header switches to version 3 and points
at the generated per-rank graph directory.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

import moe_comm_profile
import moe_comm_spec
import moe_dispatcher
import moe_execution_graph
import moe_gemm_profile
import moe_plan
import moe_rank_report


class CompileError(ValueError):
    pass


def parse_workload_header(path: Path) -> Dict[str, str]:
    lines = path.read_text().splitlines()
    if not lines:
        raise CompileError(f"empty workload: {path}")
    tokens = lines[0].split()
    header: Dict[str, str] = {"run_type": tokens[0]}
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token.endswith(":"):
            if index + 1 >= len(tokens):
                raise CompileError(f"missing value for {token}")
            header[token[:-1]] = tokens[index + 1]
            index += 2
        else:
            index += 1
    return header


def timing_from_payload(payload: dict, layers: int) -> tuple:
    if not isinstance(payload, dict):
        raise CompileError("graph timing root must be a mapping")
    metadata = payload.get("metadata") or {}
    metadata_bytes = int(metadata.get("bytes", 0))
    gpus_per_node = int(payload.get("gpus_per_node", 8))
    if gpus_per_node <= 0:
        raise CompileError("gpus_per_node must be positive")
    layer_payload = payload.get("layers")
    if not isinstance(layer_payload, dict):
        raise CompileError("graph timing layers must be a mapping")
    result = []
    for layer in range(layers):
        item = layer_payload.get(str(layer))
        if not isinstance(item, dict):
            raise CompileError(f"graph timing missing layer {layer}")
        result.append(moe_execution_graph.LayerTiming(
            attention_ns=int(item.get("attention_ns", 0)),
            prepare_ns=int(item.get("prepare_ns", 0)),
            permute_ns=int(item.get("permute_ns", 0)),
            expert_ns=int(item.get("expert_ns", 0)),
            unpermute_ns=int(item.get("unpermute_ns", 0)),
            copy_ns=int(item.get("copy_ns", 0)),
            host_sync_ns=int(item.get("host_sync_ns", 0)),
            launch_ns=int(item.get("launch_ns", 0)),
            device_control_ns=int(item.get("device_control_ns", 0)),
            project_down_ns=int(item.get("project_down_ns", 0)),
            project_up_ns=int(item.get("project_up_ns", 0)),
            timing_scope=str(item.get("timing_scope", "STRUCTURAL")),
        ))
    return result, metadata_bytes, gpus_per_node


def load_timing(path: Path, layers: int) -> tuple:
    if path is None:
        return timing_from_payload({"layers": {}}, layers)
    return timing_from_payload(json.loads(path.read_text()), layers)


def load_rank_timings(
    path: Path, layers: int, world: int
) -> tuple:
    """Load per-layer timing with optional per-rank overrides."""

    if path is None:
        base, metadata, gpus = timing_from_payload({"layers": {}}, layers)
        return {rank: base for rank in range(world)}, metadata, gpus
    payload = json.loads(path.read_text())
    base, metadata, gpus = timing_from_payload(payload, layers)
    result = {rank: base for rank in range(world)}
    rank_payload = payload.get("ranks") or {}
    if not isinstance(rank_payload, dict):
        raise CompileError("timing.ranks must be a mapping")
    for key, override in rank_payload.items():
        rank = int(key)
        if rank < 0 or rank >= world:
            raise CompileError(f"timing rank {rank} outside world {world}")
        if not isinstance(override, dict):
            raise CompileError(f"timing.ranks.{rank} must be a mapping")
        merged = dict(payload)
        merged.update(override)
        timing, _, _ = timing_from_payload(merged, layers)
        result[rank] = timing
    return result, metadata, gpus


def rewrite_workload(
    source: Path, target: Path, graph_dir: Path
) -> None:
    lines = source.read_text().splitlines()
    if len(lines) < 2:
        raise CompileError(f"malformed workload: {source}")
    tokens = lines[0].split()
    cleaned = []
    index = 0
    while index < len(tokens):
        if tokens[index] == "moe_graph_dir:":
            index += 2
            continue
        cleaned.append(tokens[index])
        index += 1
    for index, token in enumerate(cleaned):
        if token == "moe_workload_version:":
            cleaned[index + 1] = "3"
            break
    else:
        cleaned.extend(("moe_workload_version:", "3"))
    cleaned.extend(("moe_graph_dir:", str(graph_dir.resolve())))
    lines[0] = " ".join(cleaned)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")


def load_dataflow_ops(directory: Path, rank: int, layers: int) -> dict:
    path = directory / f"rank_{rank}" / "op_table.txt"
    mapping = {}
    op_index = 0
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "op":
            continue
        name = fields[1]
        for prefix, role in (("attention_", "attention"), ("moe_route_", "route"),
                             ("moe_expert_", "expert"),
                             ("moe_project_down_", "project_down"),
                             ("moe_project_up_", "project_up")):
            if name.startswith(prefix):
                key = (int(name[len(prefix):]), role)
                if key in mapping:
                    raise CompileError(f"{path}: duplicate mapping for {key}")
                mapping[key] = op_index
                break
        op_index += 1
    for layer in range(layers):
        for role in ("attention", "route", "expert"):
            if (layer, role) not in mapping:
                raise CompileError(f"{path}: missing {role} for layer {layer}")
    return mapping


def compile_assets(
    *,
    route_plan_dir: Path,
    comm_spec_path: Path,
    dispatcher_path: Path,
    workload: Path,
    output_dir: Path,
    timing_path: Path = None,
    profile_path: Path = None,
    owners_path: Path = None,
    phase: str = "FORWARD",
) -> List[moe_execution_graph.Graph]:
    plan = moe_plan.load_route_plan(route_plan_dir)
    comm = moe_comm_spec.load_comm_spec(comm_spec_path)
    dispatcher_config = moe_dispatcher.load_dispatcher(dispatcher_path)
    profile = (
        moe_comm_profile.load_profile(profile_path, ep=plan.ep)
        if profile_path is not None
        else {
            "status": "NOT_VALIDATED",
            "metadata": {},
            "host": {},
            "device": {},
            "transport": {},
        }
    )
    header = parse_workload_header(workload)
    dataflow_dir = header.get("dataflow_dir")
    if int(header.get("pp", 1)) != 1:
        raise CompileError("MoE inference graph requires PP=1")
    total_world = plan.binding.world if plan.binding is not None else plan.world
    if int(header.get("all_gpus", total_world)) != total_world:
        raise CompileError("workload world does not match rank binding")
    if int(header.get("model_parallel_NPU_group", plan.tp)) != plan.tp:
        raise CompileError("workload TP does not match route plan")
    if int(header.get("ep", plan.ep)) != plan.ep:
        raise CompileError("workload EP does not match route plan")
    if timing_path is not None:
        rank_timings, metadata_bytes, gpus_per_node = load_rank_timings(
            timing_path, len(plan.layers), total_world
        )
    elif profile_path is not None:
        rank_timing, metadata_bytes, gpus_per_node = timing_from_payload(
            moe_comm_profile.graph_timing(profile, len(plan.layers)),
            len(plan.layers),
        )
        rank_timings = {
            rank: rank_timing for rank in range(total_world)
        }
    else:
        rank_timing, metadata_bytes, gpus_per_node = load_timing(
            None, len(plan.layers)
        )
        rank_timings = {
            rank: rank_timing for rank in range(total_world)
        }
    owners = None
    if owners_path is not None:
        owner_payload = json.loads(owners_path.read_text())
        if isinstance(owner_payload, dict):
            owner_payload = owner_payload.get("owners")
        owners = np.asarray(owner_payload, dtype=np.int64)
        if owners.shape != (len(plan.layers), plan.num_experts):
            raise CompileError(
                "owners shape must be [layers, num_experts]"
            )
    moe_dispatcher.validate_profile(dispatcher_config, profile)
    if dispatcher_config.metadata_allgather and metadata_bytes <= 0:
        raise CompileError(
            "metadata bytes are required for an AllGather dispatcher"
        )
    binding = plan.binding
    if binding is not None and binding.node_size != gpus_per_node:
        if not binding.is_contiguous():
            raise CompileError(
                f"timing gpus_per_node={gpus_per_node} != rank binding "
                f"node_size={binding.node_size}"
            )
        binding = binding.with_node_size(gpus_per_node)
    gemm_profile = moe_gemm_profile.load_grouped_gemm_profile(profile)
    start_latency_ns = moe_dispatcher.startup_residual_ns(
        dispatcher_config, profile
    )
    graphs = [
        moe_execution_graph.build_inference_graph(
            plan,
            comm,
            dispatcher_config,
            rank=rank,
            rank_timing=rank_timings[rank],
            metadata_bytes=metadata_bytes,
            phase=phase,
            owners_by_layer=owners,
            gpus_per_node=gpus_per_node,
            binding=binding,
            gemm_profile=gemm_profile,
            dataflow_ops=(
                load_dataflow_ops(Path(dataflow_dir), rank, len(plan.layers))
                if dataflow_dir else None
            ),
            start_latency_ns=start_latency_ns,
        )
        for rank in range(total_world)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    moe_execution_graph.write_graphs(output_dir, graphs)
    moe_rank_report.write_rank_report(
        output_dir,
        plan,
        dispatch_bytes_per_slot=comm.phase(phase).dispatch.bytes_per_slot(),
        combine_bytes_per_slot=comm.phase(phase).combine.bytes_per_slot(),
    )
    rewrite_workload(
        workload, output_dir / "workload.txt", output_dir
    )
    shutil.copy2(comm_spec_path, output_dir / "comm_spec.json")
    shutil.copy2(dispatcher_path, output_dir / "dispatcher.json")
    if timing_path is not None:
        shutil.copy2(timing_path, output_dir / "graph_timing.json")
    if profile_path is not None:
        shutil.copy2(profile_path, output_dir / "profile.json")
    if owners_path is not None:
        shutil.copy2(owners_path, output_dir / "owners.json")
    return graphs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-plan-dir", required=True)
    parser.add_argument("--comm-spec", required=True)
    parser.add_argument("--dispatcher", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--timing", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--owners", default=None)
    parser.add_argument("--phase", default="FORWARD",
                        choices=moe_comm_spec.PHASES)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    compile_assets(
        route_plan_dir=Path(args.route_plan_dir),
        comm_spec_path=Path(args.comm_spec),
        dispatcher_path=Path(args.dispatcher),
        workload=Path(args.workload),
        output_dir=Path(args.output_dir),
        timing_path=Path(args.timing) if args.timing else None,
        profile_path=Path(args.profile) if args.profile else None,
        owners_path=Path(args.owners) if args.owners else None,
        phase=args.phase,
    )
    print("wrote MoE graph assets to", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
