#!/usr/bin/env python3
"""Compile a MoE training workload into a DP-expanded v3 graph."""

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

import moe_comm_profile
import moe_comm_spec
import moe_dispatcher
import moe_execution_graph as execution
import moe_gemm_profile
import moe_plan
import moe_rank_report
import moe_training_graph
from generate_moe_graph import (
    CompileError,
    load_rank_timings,
    load_timing,
    parse_workload_header,
    rewrite_workload,
    timing_from_payload,
)


def compile_training_assets(
    *,
    route_plan_dir: Path,
    comm_spec_path: Path,
    dispatcher_path: Path,
    workload: Path,
    output_dir: Path,
    dp_world: int,
    dp_grad_bytes_per_layer: int,
    timing_path: Path = None,
    profile_path: Path = None,
) -> list:
    plan = moe_plan.load_route_plan(route_plan_dir)
    comm = moe_comm_spec.load_comm_spec(comm_spec_path)
    config = moe_dispatcher.load_dispatcher(dispatcher_path)
    header = parse_workload_header(workload)
    binding = plan.binding
    if binding is not None and binding.dp == 1 and dp_world not in (None, 1):
        if not binding.is_contiguous():
            raise CompileError(
                "cannot expand a non-contiguous rank binding to DP"
            )
        binding = moe_plan.default_rank_binding(
            tp=plan.tp, ep=plan.ep, dp=dp_world,
            node_size=binding.node_size,
        )
    if binding is not None:
        if dp_world not in (None, 1) and dp_world != binding.dp:
            raise CompileError(
                f"--dp-world {dp_world} does not match rank binding "
                f"dp={binding.dp}"
            )
        effective_dp = binding.dp
        expected_world = binding.world
    else:
        effective_dp = dp_world or 1
        expected_world = plan.world * effective_dp
    if int(header.get("all_gpus", expected_world)) != expected_world:
        raise CompileError(
            f"workload world {header.get('all_gpus')} != rank binding "
            f"world {expected_world}"
        )
    profile = (
        moe_comm_profile.load_profile(profile_path)
        if profile_path is not None
        else {
            "status": "NOT_VALIDATED",
            "metadata": {},
            "host": {},
            "device": {},
            "transport": {},
        }
    )
    moe_dispatcher.validate_profile(config, profile)
    if timing_path is not None:
        rank_timings, metadata_bytes, gpus_per_node = load_rank_timings(
            timing_path, len(plan.layers), expected_world
        )
    elif profile_path is not None:
        timing, metadata_bytes, gpus_per_node = timing_from_payload(
            moe_comm_profile.graph_timing(profile, len(plan.layers)),
            len(plan.layers),
        )
        rank_timings = {
            rank: timing for rank in range(expected_world)
        }
    else:
        timing, metadata_bytes, gpus_per_node = load_timing(
            None, len(plan.layers)
        )
        rank_timings = {
            rank: timing for rank in range(expected_world)
        }
    if binding is None:
        binding = moe_plan.default_rank_binding(
            tp=plan.tp, ep=plan.ep, dp=effective_dp,
            node_size=gpus_per_node,
        )
    elif gpus_per_node != binding.node_size:
        if not binding.is_contiguous():
            raise CompileError(
                f"timing gpus_per_node={gpus_per_node} != rank binding "
                f"node_size={binding.node_size}"
            )
        binding = binding.with_node_size(gpus_per_node)
    graphs = [
        moe_training_graph.build_training_graph(
            plan,
            comm,
            config,
            rank=rank,
            rank_timing=rank_timings[rank],
            metadata_bytes=metadata_bytes,
            dp_world=effective_dp,
            dp_grad_bytes_per_layer=dp_grad_bytes_per_layer,
            gpus_per_node=gpus_per_node,
            binding=binding,
            gemm_profile=moe_gemm_profile.load_grouped_gemm_profile(
                profile
            ),
            start_latency_ns=moe_dispatcher.startup_residual_ns(
                config, profile
            ),
        )
        for rank in range(expected_world)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    execution.write_graphs(output_dir, graphs)
    moe_rank_report.write_rank_report(
        output_dir,
        plan,
        dispatch_bytes_per_slot=comm.phase(
            "FORWARD"
        ).dispatch.bytes_per_slot(),
        combine_bytes_per_slot=comm.phase(
            "FORWARD"
        ).combine.bytes_per_slot(),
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
    (output_dir / "training_graph.json").write_text(json.dumps({
        "dp_world": effective_dp,
        "dp_grad_bytes_per_layer": dp_grad_bytes_per_layer,
        "ep_world": plan.world,
        "world": expected_world,
        "epochs": len(plan.epochs) if plan.epochs else 1,
        "rank_binding": (
            binding.to_dict() if binding is not None else None
        ),
    }, indent=2, sort_keys=True) + "\n")
    return graphs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-plan-dir", required=True)
    parser.add_argument("--comm-spec", required=True)
    parser.add_argument("--dispatcher", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--timing", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dp-world", type=int, default=None)
    parser.add_argument("--dp-grad-bytes-per-layer", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    compile_training_assets(
        route_plan_dir=Path(args.route_plan_dir),
        comm_spec_path=Path(args.comm_spec),
        dispatcher_path=Path(args.dispatcher),
        workload=Path(args.workload),
        output_dir=Path(args.output_dir),
        dp_world=args.dp_world,
        dp_grad_bytes_per_layer=args.dp_grad_bytes_per_layer,
        timing_path=Path(args.timing) if args.timing else None,
        profile_path=Path(args.profile) if args.profile else None,
    )
    print("wrote training MoE graph assets to", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
