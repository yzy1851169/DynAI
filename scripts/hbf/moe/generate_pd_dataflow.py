#!/usr/bin/env python3
"""Generate a one-request P/D Dataflow workload and HBM/HBF configurations."""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import capacity_ledger
from legacy import generate_core_workloads as core
from legacy import generate_dataflow as dataflow
import generate_experiment_assets as assets
import gpu_stack_model
from moe_execution_graph import load_graph_tsv, write_graphs

TIMING_KEYS = ("attention", "moe_route", "moe_expert")
# Assumptions for sensitivity analysis, expressed as (floor, ceiling, rows at
# saturation, launch ns, context block size). The last term optionally models
# extra attention parallelism over the KV sequence in decode.
MODELED_TIMING = {
    "prefill": {
        "attention": (0.45, 0.80, 256, 0, 0),
        "moe_route": (0.30, 0.75, 256, 0, 0),
        "moe_expert": (0.30, 0.75, 512, 0, 0),
    },
    "decode": {
        "attention": (0.30, 0.65, 32, 0, 128),
        "moe_route": (0.20, 0.65, 32, 0, 0),
        "moe_expert": (0.20, 0.65, 64, 0, 0),
    },
}


def load_timing(mode, path):
    if mode == "baseline":
        if path:
            raise ValueError("--timing-parameters requires modeled timing")
        fixed = (core.COMPUTE_EFFICIENCY, core.COMPUTE_EFFICIENCY, 1, 0, 0)
        return {phase: dict.fromkeys(TIMING_KEYS, fixed)
                for phase in MODELED_TIMING}, "fixed_0.65"
    if path is None:
        return MODELED_TIMING, "built-in sensitivity assumptions"
    payload = json.loads(path.read_text())
    if not isinstance(payload.get("source"), str) or not payload["source"].strip():
        raise ValueError("timing parameters need a source describing their provenance")
    params = {}
    for phase, defaults in MODELED_TIMING.items():
        params[phase] = {}
        for op in defaults:
            values = payload[phase][op]
            floor = float(values["efficiency_floor"])
            ceiling = float(values["efficiency_ceiling"])
            rows = float(values["saturation_tokens"])
            launch = float(values["launch_ns"])
            context_block = values.get("context_block_tokens", 0)
            if (not all(map(math.isfinite, (floor, ceiling, rows, launch))) or
                    not 0 < floor <= ceiling <= 1 or rows < 1 or launch < 0 or
                    type(context_block) is not int or context_block < 0 or
                    (context_block and (phase, op) != ("decode", "attention"))):
                raise ValueError(f"invalid timing parameters for {phase}/{op}")
            params[phase][op] = floor, ceiling, rows, launch, context_block
    return params, payload["source"]


def model_assets(config, tp):
    hidden = config["hidden_size"]
    q_heads = config["num_attention_heads"]
    model = {
        "family": "moe" if config.get("num_experts") else "dense",
        "num_layers": config["num_hidden_layers"],
        "hidden": hidden,
        "q_heads": q_heads,
        "kv_heads": config["num_key_value_heads"],
        "head_dim": config.get("head_dim", hidden // q_heads),
        "dtype_bytes": core.dtype_bytes(config),
        "tp": tp,
    }
    if model["family"] == "moe":
        model.update(
            moe_intermediate=config["moe_intermediate_size"],
            experts=config["num_experts"],
            top_k=config.get("num_experts_per_tok", core.TOP_K),
        )
    else:
        model["intermediate"] = config["intermediate_size"]
    if model["kv_heads"] % tp:
        raise ValueError("P/D currently requires KV heads divisible by TP")
    return model


def phase_profile(config, model, hardware, timing, phase, context):
    tp = model["tp"]
    requests = [core.RequestShape(prompt_tokens=context)]
    tokens, context, attention_flops = core._batch_work(
        requests, phase, model["hidden"], tp
    )
    if model["family"] == "moe":
        flops = {
            "attention": 2 * tokens * core.moe_attention_params(config) / tp
            + attention_flops,
            "moe_route": 2 * tokens * model["hidden"] * model["experts"] / tp,
            # EP=1. Each TP peer stores a shard of every expert.
            "moe_expert": 2 * tokens * model["top_k"] * core.moe_expert_params(config) / tp,
        }
    else:
        flops = {
            "attention": 2 * tokens * core.dense_layer_params(config) / tp
            + attention_flops,
        }
    op_timing = {}
    for op, work in flops.items():
        floor, ceiling, saturation, launch, context_block = timing[phase][op]
        rows = tokens * ((context + context_block - 1) // context_block) if context_block else tokens
        progress = min(1.0, (rows - 1) / max(1.0, saturation - 1))
        efficiency = ceiling if saturation == 1 else floor + (ceiling - floor) * progress
        ns = launch + 1e9 * work / (hardware["peak_bfloat16_flops"] * efficiency)
        op_timing[op] = {"flops": work, "efficiency": efficiency, "work_rows": rows,
                         "compute_ns": max(1, math.ceil(ns))}
    kv_per_token = 2 * core.kv_shape(config, tp) * model["dtype_bytes"]
    return {
        "phase": phase,
        "batch": 1,
        "effective_tokens": tokens,
        "context_tokens": context,
        "request_shapes": [{"prompt_tokens": context, "cached_tokens": 0}],
        "kv_bytes_per_layer": context * kv_per_token,
        "new_kv_bytes_per_layer": tokens * kv_per_token,
        "ops": op_timing,
        "layers": dict.fromkeys(
            map(str, range(model["num_layers"])),
            {f"{op}_compute_ns": values["compute_ns"]
             for op, values in op_timing.items()},
        ),
    }


def append_step(row, config, blocks, layers, profile, step, tensors, ops, replay=False):
    phase = profile["phase"]
    suffix = "prefill" if phase == "prefill" else f"decode_{step}"
    step_tensors, step_ops = dataflow.build_rank_plan(
        row, config, blocks, layers, phase, profile=profile
    )
    dataflow.attach_compute(step_ops, profile)
    tensor_ids = {}
    offset = len(ops)
    for tensor in step_tensors:
        name = tensor["id"]
        if tensor["lifetime"] == "persistent":
            tensor_ids[name] = name
            tensors.setdefault(name, tensor)
            continue
        if name.startswith("kv.") and phase == "prefill" and name.endswith(".read"):
            # Uncached prefill produces the prompt KV from this input batch.
            continue
        if name.startswith("kv.") and phase == "decode" and replay:
            new_name = name
            if name.endswith(".read"):
                tensor["bytes_per_pass"] = profile["new_kv_bytes_per_layer"]
        elif name.startswith("kv.") and phase == "decode":
            base, direction = name.rsplit(".", 1)
            # Match the router's write-to-read readiness record across steps.
            epoch = step + (direction == "write")
            new_name = f"{base}.decode_{epoch}.{direction}"
        elif name.startswith("kv."):
            new_name = name
        else:
            new_name = f"{name}.{suffix}"
        tensor_ids[name] = new_name
        tensor["id"] = new_name
        if tensor["producer"] >= 0:
            tensor["producer"] += offset
        tensors[new_name] = tensor

    previous = ops[-1]["id"] if ops else None
    for op in step_ops:
        op["id"] += f".{suffix}"
        op["inputs"] = [tensor_ids[name] for name in op["inputs"] if name in tensor_ids]
        op["outputs"] = [tensor_ids[name] for name in op["outputs"]]
        op["deps"] = [f"{name}.{suffix}" for name in op["deps"]]
        if not op["deps"] and previous is not None:
            op["deps"] = [previous]
        ops.append(op)


def workload_row(op, model, tokens):
    reduces_tp = op["id"].startswith(("layer_", "attention_", "moe_expert_"))
    collective = "ALLREDUCE" if model["tp"] > 1 and reduces_tp else "NONE"
    bytes_moved = tokens * model["hidden"] * model["dtype_bytes"] if collective != "NONE" else 0
    return (f"{op['id']} {op['layer']} {op['compute_ns']} {collective} "
            f"{bytes_moved} 0 NONE 0 0 NONE 0 1")


def build(args):
    network = args.network.resolve()
    with network.open() as stream:
        total, gpus_per_node, nodes, switches, _, sku = stream.readline().split()
    total, gpus_per_node, nodes, switches = map(int, (total, gpus_per_node, nodes, switches))
    world = total - nodes - switches
    if world < 2 or world % 2 or nodes < 1 or world != nodes * gpus_per_node:
        raise ValueError("network must have two equal TP groups and equal GPUs per server")
    if sku.lower() != args.gpu:
        raise ValueError(f"network GPU {sku} does not match --gpu {args.gpu}")
    if args.prompt_tokens < 1 or args.decode_steps < 1:
        raise ValueError("prompt tokens and decode steps must be positive")
    tp = world // 2
    config = json.loads(args.model_config.read_text())
    family_model = model_assets(config, tp)
    family = family_model["family"]
    graph_dirs = [getattr(args, f"{phase}_graph_dir", None)
                  for phase in ("prefill", "decode")]
    graph_mode = any(graph_dirs)
    if graph_mode and (not all(graph_dirs) or family != "moe" or tp != 1):
        raise ValueError("split MoE v3 needs both rank graph directories and TP=EP=1")
    layers = list(range(family_model["num_layers"]))
    topology = {"world_size": world, "gpus_per_node": gpus_per_node,
                "nodes": nodes, "dense_pp": 1, "moe_ep": 1}
    timing, source = load_timing(args.timing, args.timing_parameters)
    hardware = core.hardware_block(args.gpu)
    profiles = [phase_profile(config, family_model, hardware, timing, "prefill",
                              args.prompt_tokens)]
    profiles.extend(phase_profile(config, family_model, hardware, timing, "decode",
                                  args.prompt_tokens + step)
                    for step in range(args.decode_steps))
    shard_bytes = profiles[0]["new_kv_bytes_per_layer"] * len(layers)
    if shard_bytes != profiles[1]["kv_bytes_per_layer"] * len(layers):
        raise ValueError("source and destination KV sizes differ")

    root = args.out.resolve()
    if any(char.isspace() for char in str(root)):
        raise ValueError("the output path cannot contain whitespace in a workload header")
    weights = root / "weights"
    for rank in range(world):
        assets.write_weight_manifest(weights / f"rank_{rank}.txt", family, family_model,
                                     {"global_rank": rank, "layer_ids": layers}, topology)
    blocks = dataflow.parse_weight_manifest(weights / "rank_0.txt")
    row = {"model_family": family, "workload": {"batch": 1}, "parallel": {"tp": tp}}

    prefill_tensors, decode_tensors = {}, {}
    prefill_ops, decode_ops = [], []
    append_step(row, config, blocks, layers, profiles[0], None, prefill_tensors, prefill_ops)
    workload_rows = [workload_row(op, family_model, args.prompt_tokens)
                     for op in prefill_ops]
    for step, profile in enumerate(profiles[1:2] if graph_mode else profiles[1:]):
        begin = len(decode_ops)
        append_step(row, config, blocks, layers, profile, step, decode_tensors, decode_ops,
                    replay=graph_mode)
        workload_rows.extend(workload_row(op, family_model, 1)
                             for op in decode_ops[begin:])

    if graph_mode:
        copied_graphs = []
        for rank, (directory, ops) in enumerate(zip(graph_dirs, (prefill_ops, decode_ops))):
            graph = load_graph_tsv(directory / "rank_0.graph.tsv")
            if (graph.rank != 0 or graph.world != 1 or graph.tp != 1 or graph.ep != 1 or
                    any(node.dataflow_op >= len(ops) or node.send_peers or node.recv_peers
                        for node in graph.nodes)):
                raise ValueError(f"graph for rank {rank} does not match its Dataflow op table")
            copied = root / ("prefill_graph" if rank == 0 else "decode_graph")
            write_graphs(copied, [replace(graph, rank=rank, world=world)])
            copied_graphs.append(copied)
        graph_dirs = copied_graphs
    profile_file = root / "compute_profile.json"
    profile_file.write_text(json.dumps({
        "method": "moe_graph" if graph_mode else args.timing,
        "source": "supplied phase graphs" if graph_mode else source, "hardware": hardware,
        "model_config": str(args.model_config.resolve()),
        "model_config_sha256": assets.sha256_file(args.model_config),
        "tp": tp,
        "timing_parameters": {
            phase: {
                op: dict(zip(("efficiency_floor", "efficiency_ceiling", "saturation_tokens",
                              "launch_ns", "context_block_tokens"), values))
                for op, values in parameters.items()
            }
            for phase, parameters in timing.items()
        },
        "prefill": {key: value for key, value in profiles[0].items() if key != "layers"},
        "decode": [{key: value for key, value in profile.items() if key != "layers"}
                   for profile in profiles[1:]],
    }, indent=2) + "\n")
    manifest = {
        "network": str(network), "tp": tp, "ep": 1, "prefill_passes": 1,
        "decode_steps": args.decode_steps, "compute_profile": str(profile_file),
        "compute_profile_sha256": assets.sha256_file(profile_file),
        "handoffs": [{"src": rank, "dst": rank + tp, "bytes": shard_bytes}
                     for rank in range(tp)],
        "graphs": [str(directory.resolve()) for directory in graph_dirs] if graph_mode else [],
        "arms": {},
    }
    modes = args.memory_mode or ["HBM_ONLY", "HBF_ONLY"]
    for mode in modes:
        arm = root / mode
        df_dir = arm / "dataflow"
        split = gpu_stack_model.resolve_stack_split(
            core.GPU_PROFILES[args.gpu]["stack_sku"], mode,
            gpus_per_node=topology["gpus_per_node"],
            hbf_stack_capacity_gib=assets.DEFAULT_HBF_STACK_CAPACITY_GIB,
            hbf_speed_grade=assets.DEFAULT_HBF_SPEED_GRADE,
        )
        ledger = capacity_ledger.hbm_ledger(
            mode, split.hbm_capacity_bytes_per_gpu,
            profiles[-1]["kv_bytes_per_layer"] * len(layers)
            + profiles[-1]["new_kv_bytes_per_layer"] * len(layers),
            sum(block["bytes"] for block in blocks),
            capacity_ledger.activation_bytes_per_gpu(family_model, 1, 1, args.prompt_tokens),
        )
        if ledger["headroom_bytes_per_gpu"] < 0:
            raise ValueError(f"{mode} is over the HBM capacity budget")
        dataflow.write_topology(df_dir / "memory_topology.txt", {
            "hbf": assets.hbf_budget(split),
            "memory": {"graphics_memory_bytes": split.hbm_capacity_bytes_per_gpu,
                       "hbm_bandwidth_Bps": split.hbm_bandwidth_Bps,
                       "capacity_ledger": ledger},
        })
        for rank in range(world):
            tensors, ops = ((prefill_tensors, prefill_ops) if rank < tp else
                            (decode_tensors, decode_ops))
            rank_dir = df_dir / f"rank_{rank}"
            rank_dir.mkdir(exist_ok=True)
            for name, lines in (
                ("tensor_table.txt", map(dataflow.tensor_line, tensors.values())),
                ("op_table.txt", map(dataflow.op_line, ops)),
            ):
                (rank_dir / name).write_text("schema_version 1\n" + "\n".join(lines) + "\n")
        workload = arm / "workload.txt"
        header = (f"DISTRIBUTED_INFERENCE model_parallel_NPU_group: {tp} ep: 1 "
                  f"pp: 2 all_gpus: {world} mode: 1 vpp: 1 ga: 1 passes: 1 "
                  f"pp_comm: 0 stage_sizes: {len(prefill_ops)},{len(decode_ops)} "
                  f"dataflow_dir: {df_dir} pd_kv_bytes: {shard_bytes}")
        if graph_mode:
            header += (f" moe_workload_version: 3 moe_graph_dir: {graph_dirs[0].resolve()}"
                       f" pd_decode_graph_dir: {graph_dirs[1].resolve()}"
                       f" pd_split_graph_steps: {args.decode_steps}")
        else:
            header += f" pd_split_decode_steps: {args.decode_steps}"
        workload.write_text(f"{header}\n{len(workload_rows)}\n" +
                            "\n".join(workload_rows) + "\n")
        hbf_config = arm / "hbf.conf"
        hbf_config.write_text(assets.hbf_config_text(
            topology, split, mode, batch=1, cache_fraction=assets.HYBRID_CACHE_FRACTION,
            manifest_dir=weights, stats_csv=arm / "hbf_stats.csv",
            sequence=args.prompt_tokens + args.decode_steps, model=family_model,
            tp=tp, ep=1, prompt_tokens=args.prompt_tokens,
        ))
        manifest["arms"][mode] = {"workload": str(workload), "hbf_config": str(hbf_config)}

    result = root / "pd_manifest.json"
    result.write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=core.GPU_PROFILES, default="h20")
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--decode-steps", type=int, required=True)
    parser.add_argument("--timing", choices=("baseline", "modeled"), default="modeled")
    parser.add_argument("--timing-parameters", type=Path)
    parser.add_argument("--prefill-graph-dir", type=Path)
    parser.add_argument("--decode-graph-dir", type=Path)
    parser.add_argument("--memory-mode", choices=("HBM_ONLY", "HBF_ONLY"), action="append")
    args = parser.parse_args()
    try:
        print(build(args))
    except (ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
