#!/usr/bin/env python3
"""Unified DataFlow capture builder (ModelSpec configs + ns-3 MTU=1024 high fidelity)."""
import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import generate_experiment_assets as assets
import run_dataflow as df
import run_dse_matrix as dse
from four_d_input import ModelProfileRegistry
from generate_dataflow_4d import generate_snapshot_bundle
from model_spec import ModelSpec
from parallel_layout import ParallelLayout
from prefix_cache import apply_prefix_policy
from simai_runner import v2_expected_flows
from weight_tier_placement import PlacementCapacityError, prepare_cell


MODEL = "qwen3-moe-235b-a22b"
MODEL_PATHS = {
    "qwen3-moe-235b-a22b": df.HBF / "configs/model_configs/qwen3-moe-235b-a22b.json",
    "deepseek-v3-671b": df.REPO / "vidur-alibabacloud/data/hf_configs/deepseek_v3_config.json",
    "kimi-k3.1-pro": df.HBF / "configs/model_configs/kimi-k3.1-pro.json",
}
DTYPE_BYTES = {"BF16": 2, "FP8": 1, "FP4": 0.55}
KV_DTYPE_BYTES = {"BF16": 2, "FP8": 1, "FP4": 0.5}
MODEL_PATH = MODEL_PATHS[MODEL]
CONTEXT_LIMIT = json.loads(MODEL_PATH.read_text())["max_position_embeddings"]
DEPLOYMENTS = {
    "serial": dict(tp=1, pp=1, ep=1, dp=1, cp=1),
    "parallel": dict(tp=2, pp=2, ep=2, dp=1, cp=1),
}
DEPLOYMENTS_B2 = {
    "serial": dict(tp=1, pp=1, ep=1, dp=16, cp=1),
    "parallel": dict(tp=2, pp=2, ep=4, dp=1, cp=1),
}
DEPLOYMENTS_B2_SPECTRUM = {
    "dp16_tp1": dict(tp=1, pp=1, ep=1, dp=16, cp=1),
    "dp8_tp2": dict(tp=2, pp=1, ep=1, dp=8, cp=1),
    "dp4_tp4": dict(tp=4, pp=1, ep=1, dp=4, cp=1),
    "dp2_tp8": dict(tp=8, pp=1, ep=1, dp=2, cp=1),
    "dp1_16g": dict(tp=2, pp=2, ep=4, dp=1, cp=1),
}


def intra_node_nvlink_topology(cards: int) -> str:
    """Generate a single-node NVLink topology for 1, 2, 4, or 8 GPUs (H20)."""
    if cards == 1:
        return ("3 1 1 1 2 H20\n1 2\n0 1 2400Gbps 0.000025ms 0\n"
                "0 2 200Gbps 0.0005ms 0\n")
    nvsw = cards
    tor = cards + 1
    total_nodes = cards + 2
    links = cards * 2
    lines = [f"{total_nodes} {cards} 1 1 {links} H20", f"{nvsw} {tor}"]
    for gpu in range(cards):
        lines.append(f"{gpu} {nvsw} 2400Gbps 0.000025ms 0")
        lines.append(f"{gpu} {tor} 200Gbps 0.0005ms 0")
    return "\n".join(lines) + "\n"


def nvl64_multirack_topology(
    cards: int,
    rdma_gbps: int = 400,
    spine_oversub: str = "1:1",
    rack_size: int = 64,
) -> str:
    """Generate a B200 NVL64 supernode intra-rack or multi-rack Rail-Optimized Leaf-Spine topology.

    - Intra-rack (<= rack_size GPUs): NVLink 5 (7200Gbps uni = 900 GB/s uni, 0.25us) via NVSwitch 5.
    - Inter-rack (> rack_size GPUs): per-rack 8-rail Rack Leaf switches connected to 8 Inter-Rack Spine
      switches with explicit 1:1 (non-blocking) or 2:1 (oversubscribed) Spine uplink bandwidth.
    """
    nvlink_bw = "7200Gbps"
    nvlink_lat = "0.00025ms"
    nic_bw = f"{int(rdma_gbps)}Gbps"
    nic_lat = "0.0005ms"
    spine_lat = "0.0010ms"
    oversub_div = 2 if str(spine_oversub).strip() == "2:1" else 1

    if cards <= rack_size:
        nvsw = cards
        tor = cards + 1
        total_nodes = cards + 2
        links = cards * 2
        lines = [f"{total_nodes} {cards} 1 1 {links} B200", f"{nvsw} {tor}"]
        for gpu in range(cards):
            lines.append(f"{gpu} {nvsw} {nvlink_bw} {nvlink_lat} 0")
            lines.append(f"{gpu} {tor} {nic_bw} {nic_lat} 0")
        return "\n".join(lines) + "\n"

    if cards % rack_size != 0:
        raise ValueError(f"NVL64 multi-rack requires cards divisible by {rack_size}, got {cards}")
    racks = cards // rack_size
    rails_per_rack = 8
    n_nvsw = racks
    n_leaf = racks * rails_per_rack
    n_spine = rails_per_rack
    other_switches = n_leaf + n_spine
    total_nodes = cards + n_nvsw + other_switches
    nvsw_base = cards
    leaf_base = nvsw_base + n_nvsw
    spine_base = leaf_base + n_leaf

    switch_ids = " ".join(str(i) for i in range(cards, total_nodes))
    link_lines = []
    for gpu in range(cards):
        rack = gpu // rack_size
        local_id = gpu % rack_size
        rail = local_id % rails_per_rack
        nvsw = nvsw_base + rack
        leaf = leaf_base + rack * rails_per_rack + rail
        link_lines.append(f"{gpu} {nvsw} {nvlink_bw} {nvlink_lat} 0")
        link_lines.append(f"{gpu} {leaf} {nic_bw} {nic_lat} 0")

    # Each Rack Leaf has (rack_size // rails_per_rack) = 8 GPU downlinks of rdma_gbps.
    # Connecting each Leaf to all 8 Spines at rdma_gbps / oversub_div gives exact 1:1 or 2:1 bisection.
    uplink_gbps = max(100, int(rdma_gbps) // oversub_div)
    uplink_bw = f"{uplink_gbps}Gbps"
    for lf in range(n_leaf):
        leaf_id = leaf_base + lf
        for sp in range(n_spine):
            spine_id = spine_base + sp
            link_lines.append(f"{leaf_id} {spine_id} {uplink_bw} {spine_lat} 0")

    header = f"{total_nodes} {rack_size} {n_nvsw} {other_switches} {len(link_lines)} B200"
    return "\n".join([header, switch_ids, *link_lines]) + "\n"


RATIOS = {6: "0_6", 5: "1_5", 4: "2_4", 3: "3_3", 2: "4_2"}
RATIO_TO_HBM = {
    "0_6": 6, "1_5": 5, "2_4": 4, "3_3": 3, "4_2": 2,
    "0_8": 8, "1_7": 7, "2_6": 6, "3_5": 5, "4_4": 4, "5_3": 3, "6_2": 2,
}
# (channels per stack, pseudo channels per channel) for representative SKUs / B200;
# total pcs per stack = channels * pseudo_channels.
HBM_GEOMETRY = {
    "b200": (16, 2),
    "hbm3_12hi": (16, 2),
    "hbm3e_12hi": (16, 2),
    "hbm4_12hi": (32, 2),
    "hbm4e_12hi": (32, 2),
}


def simulator_library(binary):
    executable = binary.resolve()
    prefix, marker, profile = executable.name.partition("-AstraSimNetwork-")
    if marker:
        library = executable.parent.parent / "lib" / f"lib{prefix}-applications-{profile}.so"
        if library.is_file():
            return library
    return None


def length_anchors(limit: int = CONTEXT_LIMIT):
    if int(limit) > 65536:
        # Log-spaced long-context anchor ladder (64 -> 131072, 8 points)
        # Sufficient for piecewise-linear pass interpolation while avoiding
        # redundant multi-hour prefill captures at dense intermediate lengths.
        ladder = [64, 256, 1024, 4096, 16384, 32768, 65536, 131072]
        return [v for v in ladder if v <= int(limit)]
    values = [16]
    while values[-1] < int(limit):
        values.append(min(int(limit), (5 * values[-1] + 3) // 4))
    return values


def _resolve_deployments(args):
    if getattr(args, "tp", None) is not None:
        deploy_name = getattr(args, "deploy_name", None) or (
            "serial" if (args.tp * args.pp * args.ep) == 1 else "parallel"
        )
        return {
            deploy_name: dict(
                tp=int(args.tp),
                pp=int(args.pp),
                ep=int(args.ep),
                dp=int(args.dp),
                cp=1,
            )
        }
    if getattr(args, "spectrum", False):
        return DEPLOYMENTS_B2_SPECTRUM
    return DEPLOYMENTS_B2 if getattr(args, "b2", False) else DEPLOYMENTS


def _nodes_for_cards(cards: int, rack_size: int = 8) -> int:
    if cards <= rack_size:
        return 1
    if cards % rack_size == 0:
        return cards // rack_size
    raise ValueError(f"Unsupported multi-node card count: {cards} for rack_size={rack_size}")


def _patch_hbf_conf(config_path: Path, args) -> None:
    nand_us = getattr(args, "nand_us", None)
    page_bytes = getattr(args, "page_size_bytes", None)
    mocs = getattr(args, "mocs", None)
    if nand_us is None and page_bytes is None and mocs is None:
        return
    lines = config_path.read_text(encoding="utf-8").splitlines()
    out = []
    seen = set()
    for line in lines:
        stripped = line.strip()
        if nand_us is not None and stripped.startswith("nand_sense_service_time_us "):
            out.append(f"nand_sense_service_time_us {float(nand_us):.3f}")
            seen.add("nand_sense_service_time_us")
        elif nand_us is not None and stripped.startswith("same_bank_sense_interval_us "):
            out.append(f"same_bank_sense_interval_us {float(nand_us):.3f}")
            seen.add("same_bank_sense_interval_us")
        elif page_bytes is not None and stripped.startswith("page_size_bytes "):
            out.append(f"page_size_bytes {int(page_bytes)}")
            seen.add("page_size_bytes")
        elif page_bytes is not None and stripped.startswith("cache_buffer_size_bytes "):
            # C++ HBFParams requires cache_buffer_size_bytes == page_size_bytes
            # (HBFTypes.cc Validate); patching only page_size aborts the sim.
            out.append(f"cache_buffer_size_bytes {int(page_bytes)}")
            seen.add("cache_buffer_size_bytes")
        elif mocs is not None and stripped.startswith("max_outstanding_commands "):
            out.append(f"max_outstanding_commands {mocs}")
            seen.add("max_outstanding_commands")
        else:
            out.append(line)
    if nand_us is not None:
        if "nand_sense_service_time_us" not in seen:
            out.append(f"nand_sense_service_time_us {float(nand_us):.3f}")
        if "same_bank_sense_interval_us" not in seen:
            out.append(f"same_bank_sense_interval_us {float(nand_us):.3f}")
    if page_bytes is not None and "page_size_bytes" not in seen:
        out.append(f"page_size_bytes {int(page_bytes)}")
    if page_bytes is not None and "cache_buffer_size_bytes" not in seen:
        out.append(f"cache_buffer_size_bytes {int(page_bytes)}")
    if mocs is not None and "max_outstanding_commands" not in seen:
        out.append(f"max_outstanding_commands {mocs}")
    config_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def setup(args):
    """Prepare configs/topologies/weight manifests for 4-D capture.

    No static routing trace or workload profile is generated here; the active
    dataflow assets are emitted by the unified 4-D surrogate emitter in
    :func:`generate`.
    """
    root = args.assets.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sandbox = root / "generated"
    dse.RES = sandbox / "results/hbf"
    dse.DSE_CONFIG_DIR = root / "cells"
    dse.RUNS_DIR = args.output
    cfg = dse.RES / "configs"
    entries = []
    rack_size = int(getattr(args, "rack_size", None) or (64 if getattr(args, "gpu_stack_sku", "") == "b200" else 8))
    rdma_gbps = int(getattr(args, "rdma_gbps", None) or (400 if getattr(args, "gpu_stack_sku", "") == "b200" else 200))
    spine_oversub = str(getattr(args, "spine_oversub", None) or "1:1")
    total_stacks = int(dse.stack_model.stack_geometry(args.gpu_stack_sku).stacks_per_gpu)
    deployments = _resolve_deployments(args)
    for name, parallel in deployments.items():
        cards = parallel["tp"] * parallel["pp"] * parallel["ep"]
        nodes = _nodes_for_cards(cards, rack_size=rack_size)
        gpus_per_node = cards // nodes
        topo = dict(key=name, world_size=cards, nodes=nodes, gpus_per_node=gpus_per_node,
                    moe_pp=parallel["pp"], moe_ep=parallel["ep"])
        topology = cfg / "topologies" / name / "network.txt"
        topology.parent.mkdir(parents=True, exist_ok=True)
        if getattr(args, "gpu_stack_sku", "") == "b200" or rack_size == 64:
            topology.write_text(
                nvl64_multirack_topology(
                    cards, rdma_gbps=rdma_gbps, spine_oversub=spine_oversub, rack_size=rack_size
                )
            )
        elif cards in (1, 2, 4):
            topology.write_text(intra_node_nvlink_topology(cards))
        elif cards == 8:
            topology.write_bytes((df.HBF / "configs/topologies/A1_B1/network.txt").read_bytes())
        elif cards == 16:
            topology.write_bytes((df.HBF / "configs/topologies/B2/network.txt").read_bytes())
        elif cards == 32:
            topology.write_bytes((df.HBF / "configs/topologies/B4/network.txt").read_bytes())
        elif cards == 64:
            topology.write_bytes((df.HBF / "configs/topologies/B8/network.txt").read_bytes())
        else:
            raise ValueError(f"No topology template for cards={cards}")
        model_key = getattr(args, "model", MODEL)
        model_path = MODEL_PATHS[model_key]
        w_bytes = DTYPE_BYTES.get(str(getattr(args, "weight_dtype", "BF16")).upper(), 2)
        kv_bytes = KV_DTYPE_BYTES.get(str(getattr(args, "kv_dtype", None) or getattr(args, "weight_dtype", "BF16")).upper(), w_bytes)
        model = dict(assets.MODELS[model_key], tp=parallel["tp"], dtype_bytes=w_bytes, kv_dtype_bytes=kv_bytes)
        mapping = assets.rank_mapping(topo, "moe", model)
        mapping_path = topology.with_name("moe_rank_mapping.json")
        df.dump(mapping_path, mapping)
        weights = cfg / "weight_manifests" / name / f"moe_{model_key}"
        for rank in mapping:
            assets.write_weight_manifest(weights / f"rank_{rank['global_rank']}.txt",
                                         "moe", model, rank, topo)
        route = dse.FAMILY_ROUTING["moe"]
        mode_configs = {}
        for key, hbm in RATIO_TO_HBM.items():
            if hasattr(args, "variants") and args.variants and f"{name}-{key}" not in args.variants:
                continue
            mode = "HBM_ONLY" if hbm == total_stacks else "HBM_HBF_HYBRID"
            split = dse.stack_model.resolve_stack_split(
                args.gpu_stack_sku, mode, gpus_per_node=gpus_per_node)
            config = cfg / "resolved" / name / "moe" / mode / dse.split_key(split) / "b1" / f"{route}.conf"
            if mode not in mode_configs:
                config.parent.mkdir(parents=True, exist_ok=True)
                config_model = dict(model, num_layers=len(mapping[0]["layer_ids"]))
                config.write_text(assets.hbf_config_text(
                    topo, split, mode, 1, assets.HYBRID_CACHE_FRACTION, weights,
                    args.output / "unused.csv", model=config_model, tp=parallel["tp"], ep=parallel["ep"]))
                mode_configs[mode] = (config, split)
            config, _ = mode_configs[mode]
            row = {
                "run_id": f"{name}-{key}",
                "model": model_key,
                "model_family": "moe",
                "topology": name,
                "world_size": cards,
                "gpus_per_node": gpus_per_node,
                "nodes": nodes,
                "parallel": dict(parallel),
                "rank_mapping": str(mapping_path),
                "resolved_config": str(config),
                "model_config": str(model_path),
                "routing": {"type": route},
                "workload": {"batch": 1, "prompt_tokens": int(args.placement_length),
                             "decode_steps": int(args.decode_steps)},
                "hbf": {"stack_model": split.to_dict()},
                "memory": {
                    "mode": mode,
                    "weight_bytes_per_gpu": dse.weight_bytes_from_config(config),
                    "kv_bytes_per_gpu": int(dse.config_values(config)["kv_bytes_per_gpu"]),
                },
                "schema_version": 1,
                "dataflow_schema_version": 1,
            }
            entries.append(row)
    manifest = cfg / "manifests/core_162.jsonl"
    dse.write_jsonl(manifest, entries)
    return sandbox


def generate(sandbox, length, steps, b2=False, deployments=None, gpu_stack_sku=None,
             weight_dtype="BF16", rack_size=None, model_key=None, prefix_hit_rate=0.5):
    """Emit 4-D snapshot bundles and return executable capture rows."""
    deployments = deployments if deployments is not None else (DEPLOYMENTS_B2 if b2 else DEPLOYMENTS)
    rack_sz = int(rack_size or (64 if gpu_stack_sku == "b200" else 8))
    suffix = "_4d"
    if gpu_stack_sku and gpu_stack_sku != dse.DEFAULT_SKU:
        suffix += f"_{gpu_stack_sku}"
    suffix += "" if steps == dse.DEFAULT_DECODE else f"_d{steps}"
    suffix += "" if length == dse.DEFAULT_PROMPT else f"_p{length}"
    base_rows = dse.load_jsonl(dse.RES / "configs/manifests/core_162.jsonl")
    rows = []
    profile_registry = ModelProfileRegistry()
    for base in base_rows:
        mkey = model_key or base.get("model") or MODEL
        model_path = Path(base["model_config"])
        if not model_path.is_file():
            model_path = MODEL_PATHS[mkey]
        profile = profile_registry.load(mkey)
        model_spec = ModelSpec.from_hf_config(
            json.loads(model_path.read_text(encoding="utf-8")),
            name=profile.profile_id)
        parallel = base["parallel"]
        tp, pp, ep = int(parallel["tp"]), int(parallel["pp"]), int(parallel["ep"])
        layout = ParallelLayout(
            tp=tp, pp=pp, ep=ep, dcp=ep if ep > 1 else 1, dp=1,
            ep_overlaps_tp=False, gpu_hbm_bytes=180e9,
        )
        mode = base["memory"]["mode"]
        split = dse.stack_model.resolve_stack_split(
            gpu_stack_sku or dse.DEFAULT_SKU, mode, gpus_per_node=int(base["gpus_per_node"]))
        memory = {
            "hbm_bytes": int(split.hbm_capacity_bytes_per_gpu),
            "hbm_bw": int(split.hbm_bandwidth_Bps),
            "hbf_bytes": int(split.hbf_capacity_bytes_per_node),
            "hbf_bw": int(split.hbf_host_interface_read_bandwidth_Bps_per_node),
        }
        for phase in ("prefill", "decode"):
            raw_rows = [{
                "input_toks": int(length),
                "output_toks": 0 if phase == "prefill" else 1,
            }]
            trace_rows = apply_prefix_policy(
                raw_rows, float(prefix_hit_rate), seed=7,
                workload=f"capture-{mkey}-{phase}", block_size=int(profile.page_size))
            bundle_root = (
                dse.RES / "configs/dataflow4d" / suffix
                / f"p{int(length)}_d{int(steps)}" / base["run_id"] / phase
            )
            bundle = generate_snapshot_bundle(
                bundle_root,
                model=model_spec,
                layout=layout,
                rows=trace_rows,
                profile=profile,
                phase=phase,
                workload_id=f"capture-{mkey}",
                seed=7,
                context=int(length),
                decode_step_indices=[0],
                memory=memory,
                expert_home_tier="hbf" if mode == "HBM_HBF_HYBRID" else "hbm",
                kv_home_tier="hbm",
                page_tokens=int(profile.page_size),
            )
            step = bundle["steps"][0]
            asset_dir = Path(step["dataflow_dir"])
            workload = asset_dir / f"{phase}_workload.txt"
            row = dict(base)
            row.update({
                "run_id": base["run_id"],
                "topology": base["topology"],
                "phase": phase,
                "world_size": int(base["world_size"]),
                "gpus_per_node": int(base["gpus_per_node"]),
                "nodes": int(base["nodes"]),
                "pp": pp, "tp": tp, "ep": ep,
                "dataflow_dir": str(asset_dir),
                "workload": str(workload),
                "dataflow_asset_sha256": step["dataflow_asset_sha256"],
                "schema_version": 1,
                "dataflow_schema": 1,
                "branch": "dataflow",
                "high_fidelity": True,
                "mtu": 1024,
                "passes": 1,
                "prefetch_policy": "full",
                "four_d_schema": bundle["four_d_schema"],
                "four_d_source": bundle["four_d_source"],
                "four_d_profile_sha256": bundle["four_d_profile_sha256"],
                "four_d_input_sha256": bundle["four_d_input_sha256"],
                "four_d_components": dict(bundle["four_d_components"]),
                "four_d_snapshot_steps": list(bundle["four_d_snapshot_steps"]),
                "four_d_snapshot_sha256": step["four_d_input_sha256"],
                "four_d_model_id": bundle["model_id"],
                "four_d_profile_id": bundle["profile_id"],
                "four_d_step_index": int(step["step_index"]),
                "four_d_bundle_dir": str(bundle_root),
                "dynamic_steps": str(bundle_root / "dynamic_steps.json"),
                "prefix_hit_rate": float(prefix_hit_rate),
            })
            rows.append(row)
    manifest = dse.RES / "configs/manifests" / f"core_162.executable{suffix}_df_high_fidelity.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n")
    return rows


def prepare(args, entry, length, steps, placement=None):
    deployments = _resolve_deployments(args)
    name = entry["topology"]
    ratio = entry["run_id"].rsplit("-", 1)[-1]
    hbm = RATIO_TO_HBM[ratio]
    card_count = entry["world_size"]
    gpus_per_node = entry["gpus_per_node"]
    nodes = entry["nodes"]
    cell = dse.make_cell(stage="D", topology=name, model_family="moe",
                         batch=1, hbm_stacks=hbm, prompt_tokens=length,
                         decode_steps=steps, phase=entry["phase"],
                         gpu_sku=args.gpu_stack_sku)
    cell.update(nodes=nodes, gpus_per_node=gpus_per_node, ratio=ratio.replace("_", ":"),
                cell_id=f"{name}-{ratio}-{length}-{steps}-{entry['phase']}")
    capacity = getattr(args, "capacity_plan", {}).get(entry["run_id"], {})
    kda_state_bytes = assets.moe_linear_state_bytes_per_gpu(assets.MODELS[getattr(args, "model", MODEL)], batch=1)
    cell.update(additional_reserve_bytes=capacity.get("additional_reserve_bytes", 0) + kda_state_bytes,
                cpu_weights_only=capacity.get("cpu_weights_only", False))
    for wkey in ("hbm_weight_mode", "hbm_weight_gb", "hbm_weight_ratio", "hbm_weight_cap_bytes"):
        if wkey in capacity:
            cell[wkey] = capacity[wkey]
    if placement is None:
        cell["kv_reservation_by_rank"] = capacity.get("kv_reservation_by_rank", {})
    result = prepare_cell(dse, cell, entry, card_count, placement=placement)
    config = Path(result["config"])
    _patch_hbf_conf(config, args)
    values = dse.config_values(config)
    # The simulator's fallback only infers <=6 stacks of 16GB.  Representative
    # HBM generations (24/36/48GB per stack) need the explicit geometry.
    geometry = HBM_GEOMETRY.get(str(getattr(args, "gpu_stack_sku", "") or ""))
    if geometry is not None:
        channels, pseudo_channels = geometry
        hbm_config = config.parent / "hbm_config.txt"
        hbm_config.write_text(
            f"stacks {int(hbm)}\nchannels {int(channels)}\n"
            f"pseudo_channels {int(pseudo_channels)}\nburst_bytes 32\n",
            encoding="utf-8",
        )
        result["hbm_config"] = str(hbm_config)
    split = dse.stack_model.resolve_stack_split(
        args.gpu_stack_sku, result["mode"], hbm_stacks=hbm, gpus_per_node=gpus_per_node)
    work = config.parent / "run"
    work.mkdir(exist_ok=True)
    dataflow = dse.materialize_dataflow(work, Path(result["dataflow_source"]),
                                       split, int(values["reserve_bytes_per_gpu"]))
    with (dataflow / "memory_topology.txt").open("a") as stream:
        stream.write(f"tier cpu kind cpu scope shared domain 0 capacity_bytes {(1 << 64) - 1} "
                     f"bandwidth_Bps {values['cpu_tier_read_bandwidth_Bps']} latency_ns 0 cache 0\n")
    workload, _ = dse.write_workload(work, entry["workload"], dataflow)
    result.update(workload=str(workload), completion_ms=0, pp=deployments[name]["pp"],
                  hbm_resident_bytes=int(values["hbm_resident_weight_bytes_per_gpu"]))
    result["prefetch_policy"] = str(getattr(args, "prefetch_policy", "full"))
    # The 4-D schema-v1 emitter carries compute/storage ops without legacy
    # rank collectives, so the simulator flow ledger is expected to be empty.
    result["expected_flows"] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=df.REPO / "bin/SimAI_simulator")
    parser.add_argument("--runtime-library", type=Path)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--placement-length", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None,
                        help="Cap placement window and default anchors. Wide-DP archs that push "
                             "weights into HBF still run out of HBM once long-context activation "
                             "alone exceeds the per-GPU budget (DeepSeek DP16 at 33075 needs 71 GB).")
    parser.add_argument("--decode-steps", type=int, default=1)
    parser.add_argument("--prefix-hit-rate", type=float, default=0.5,
                        help="C2 prefix reuse shape used to synthesize 4-D snapshots (never a scalar prefill discount)")
    parser.add_argument("--b2", action="store_true", help="Use B2 2x8=16-GPU TP2/PP2/EP4 parallel deployment")
    parser.add_argument("--spectrum", action="store_true", help="Use DEPLOYMENTS_B2_SPECTRUM (1/2/4/8/16-GPU shapes)")
    parser.add_argument("--deploy-name", type=str, default=None, help="Deployment name when using --tp/--pp/--ep/--dp")
    parser.add_argument("--tp", type=int, default=None, help="Override tensor parallelism")
    parser.add_argument("--pp", type=int, default=1, help="Override pipeline parallelism")
    parser.add_argument("--ep", type=int, default=1, help="Override expert parallelism")
    parser.add_argument("--dp", type=int, default=1, help="Override data parallelism")
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), default=MODEL, help="Model preset to capture")
    parser.add_argument("--gpu-stack-sku", default=dse.DEFAULT_SKU,
                        help="HBM stack SKU from scripts/hbf/configs/gpu_stack_skus.json")
    parser.add_argument("--weight-dtype", choices=("BF16", "FP8", "FP4"), default="BF16", help="Weight precision")
    parser.add_argument("--kv-dtype", choices=("BF16", "FP8", "FP4"), default=None, help="KV cache precision (default: weight-dtype)")
    parser.add_argument("--rdma-gbps", type=int, default=None, help="Inter-rack NIC bandwidth in Gbps (e.g. 400 or 800)")
    parser.add_argument("--spine-oversub", choices=("1:1", "2:1"), default="1:1", help="Inter-rack Spine oversubscription ratio")
    parser.add_argument("--rack-size", type=int, default=None, help="GPUs per NVLink supernode rack (default: 64 for b200, 8 for h20)")
    parser.add_argument("--nand-us", type=float, default=None, help="Override NAND sense service time & interval (us)")
    parser.add_argument("--page-size-bytes", type=int, default=None, help="Override HBF page_size_bytes (e.g. 4096/65536)")
    parser.add_argument("--mocs", type=str, default=None, help="Override max_outstanding_commands (e.g. unbounded/256/4096)")
    parser.add_argument("--resume", action="store_true", help="Skip anchors with existing capture.json")
    parser.add_argument("--wormhole", action="store_true", help="Enable Wormhole steady-state fast-forward for large flows under MTU=1024")
    parser.add_argument("--wh-min-bytes", type=int, default=None, help="Override SIMAI_WH_MIN_BYTES threshold (default 16777216)")
    parser.add_argument("--wh-max-skip-ns", type=int, default=None, help="Override SIMAI_WH_MAX_SKIP_NS cap in ns (default 1000000)")
    parser.add_argument("--prefill-max-length", type=int, default=None, help="Skip prefill captures above this length while keeping decode up to full max length (extrapolated in _interp_prefill_pass)")
    parser.add_argument("--prefetch-policy", choices=("full", "none"), default="full",
                        help="Dataflow prefetch policy baked into the capture (full = multi-block + KV/HBM lookahead; historical legacy is removed from the DataFlow path)")
    parser.add_argument("--variants", nargs="+", default=list(
        f"{deployment}-{ratio}" for deployment in DEPLOYMENTS for ratio in RATIOS.values()))
    parser.add_argument("--capacity-plan", type=Path, help="Per-variant KV reservation and weight tier overrides")
    parser.add_argument("--fixed-placement", type=Path,
                        help="JSON mapping variants to their fixed per-rank weight placements")
    parser.add_argument("--phase", choices=("prefill", "decode"), action="append",
                        help="Capture only the selected phase")
    args = parser.parse_args()
    model_ctx_limit = int(json.loads(MODEL_PATHS[args.model].read_text())["max_position_embeddings"])
    default_cap = 131072 if model_ctx_limit > 131072 else model_ctx_limit
    if args.lengths is None:
        args.lengths = length_anchors(default_cap)
    if args.placement_length is None:
        args.placement_length = default_cap
    args.capacity_plan = json.loads(args.capacity_plan.read_text()) if args.capacity_plan else {}
    fixed = json.loads(args.fixed_placement.read_text()) if args.fixed_placement else {}
    if args.max_length:
        cap = int(args.max_length)
        args.lengths = [length for length in args.lengths if length <= cap]
        args.placement_length = min(int(args.placement_length), cap)
    args.output = args.output.resolve()
    args.runtime_library = args.runtime_library or simulator_library(args.simulator)
    args.output.mkdir(parents=True, exist_ok=True)
    df.publish_results(args.output)
    if (not 1 <= args.placement_length <= model_ctx_limit
            or any(not 1 <= length <= args.placement_length for length in args.lengths)
            or args.decode_steps < 1 or args.workers < 1 or args.timeout < 1):
        parser.error("require 1 <= length <= placement-length <= context and positive steps, workers and timeout")
    sandbox = setup(args)
    deployments = _resolve_deployments(args)
    placements = {}
    placement_rows = generate(
        sandbox, args.placement_length, args.decode_steps, b2=args.b2,
        deployments=deployments, gpu_stack_sku=args.gpu_stack_sku,
        weight_dtype=args.weight_dtype, rack_size=args.rack_size,
        model_key=args.model, prefix_hit_rate=args.prefix_hit_rate,
    )
    four_d_meta_by_variant = {
        entry["run_id"]: entry for entry in placement_rows
        if entry.get("four_d_schema") == 1
    }
    for entry in placement_rows:
        if entry["phase"] != "prefill" or entry["run_id"] not in args.variants:
            continue
        try:
            row = prepare(args, entry, args.placement_length, args.decode_steps,
                          fixed.get(entry["run_id"]))
        except PlacementCapacityError as error:
            df.dump(args.output / f"{entry['run_id']}-infeasible.json", {"error": str(error)})
        else:
            placements[entry["run_id"]] = json.loads(Path(row["placement"]).read_text())
            df.dump(args.output / f"{entry['run_id']}-placement.json", placements[entry["run_id"]])
    def capture_phase(task):
        length, entry = task
        key, phase = entry["run_id"], entry["phase"]
        topology = dse.RES / "configs/topologies" / entry["topology"] / "network.txt"
        capture_args = argparse.Namespace(**vars(args), topology=topology)
        destination = args.output / key / str(length) / phase
        marker = destination / "capture.json"
        if args.resume and marker.is_file():
            return None
        marker.unlink(missing_ok=True)
        try:
            # 4-D weight tensors are snapshot-specific (routed experts vary by
            # snapshot), so placement is always recomputed for this exact asset.
            row = prepare(args, entry, length, args.decode_steps, None)
            capture_placement = (json.loads(Path(row["placement"]).read_text())
                                 if row.get("placement") else placements[key])
            meta = df.capture(capture_args, row, destination, persist=False)
            if row["pp"] > 1 and entry.get("ep_matrix_dir"):
                stage_width = entry["world_size"] // row["pp"]
                expected = meta["passes"] * (
                    v2_expected_flows(destination, [entry["ep_matrix_dir"]])
                    + (row["pp"] - 1) * stage_width)
                if expected != meta["flows"]:
                    raise ValueError(f"{meta['flows']} FCT rows, expected {expected}")
                meta["expected_flows"] = expected
            meta.update(prompt_tokens=length, topology=str(topology),
                        placement_sha256=hashlib.sha256(json.dumps(
                            [rank["blocks"] for rank in capture_placement],
                            sort_keys=True).encode()).hexdigest())
            meta.update({
                "branch": "dataflow",
                "high_fidelity": True,
                "schema_version": 1,
                "dataflow_schema": 1,
                "mtu": 1024,
                "prefetch_policy": "full",
                "four_d_schema": 1,
                "four_d_source": entry.get("four_d_source", "surrogate_4d"),
                "four_d_profile_sha256": entry["four_d_profile_sha256"],
                "four_d_input_sha256": entry["four_d_input_sha256"],
                "four_d_components": dict(entry["four_d_components"]),
                "four_d_snapshot_steps": list(entry["four_d_snapshot_steps"]),
                "four_d_snapshot_sha256": entry["four_d_input_sha256"],
                "four_d_model_id": entry.get("four_d_model_id"),
                "four_d_profile_id": entry.get("four_d_profile_id"),
                "four_d_step_index": int(entry.get("four_d_step_index", 0)),
                "prefix_hit_rate": float(entry.get("prefix_hit_rate", args.prefix_hit_rate)),
            })
            temporary = marker.with_suffix(".tmp")
            df.dump(temporary, meta)
            temporary.replace(marker)
            print(key, length, phase, meta["completion_ns"], flush=True)
            return None
        except (ValueError, OSError, RuntimeError, PlacementCapacityError,
                subprocess.TimeoutExpired) as error:
            return {"deployment": key, "length": length, "phase": phase, "error": str(error)}

    failed = []
    resume_phases = sorted({entry["phase"] for entry in placement_rows
                            if entry["run_id"] in placements
                            and (not args.phase or entry["phase"] in args.phase)})
    # Flatten all (length, entry) tasks across the anchor ladder and schedule
    # longest prefills first (LPT) so heavy tails start immediately instead of
    # stalling behind a per-length barrier.
    prefill_cap = int(args.prefill_max_length) if getattr(args, "prefill_max_length", None) else None
    flat_tasks = []
    for length in sorted(set(args.lengths)):
        wanted_phases = [
            ph for ph in resume_phases
            if not (prefill_cap is not None and ph == "prefill" and int(length) > prefill_cap)
        ]
        if not wanted_phases:
            continue
        if args.resume and all(
            (args.output / key / str(length) / phase / "capture.json").is_file()
            for key in placements for phase in wanted_phases
        ):
            print(f"skip length={length}: {len(placements)}x{len(wanted_phases)} captures already present", flush=True)
            continue
        entries = (placement_rows if length == args.placement_length
                   else generate(sandbox, length, args.decode_steps, b2=args.b2,
                                 deployments=deployments, gpu_stack_sku=args.gpu_stack_sku,
                                 weight_dtype=args.weight_dtype, rack_size=args.rack_size,
                                 model_key=args.model, prefix_hit_rate=args.prefix_hit_rate))
        for entry in entries:
            if entry.get("four_d_schema") == 1:
                four_d_meta_by_variant[entry["run_id"]] = entry
            if entry["run_id"] in placements and entry["phase"] in wanted_phases:
                flat_tasks.append((length, entry))
    flat_tasks.sort(key=lambda item: (0 if item[1]["phase"] == "prefill" else 1, -int(item[0])))
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for error in workers.map(capture_phase, flat_tasks):
            if error is not None:
                failed.append(error)
                print(error, file=sys.stderr, flush=True)
    df.dump(args.output / "capture_failures.json", failed)
    if not failed and set(placements) == set(args.variants):
        for v in placements:
            dep_name = v.rsplit("-", 1)[0] if "-" in v else v
            dep = deployments.get(dep_name) or {}
            tp_v = int(dep.get("tp", getattr(args, "tp", None) or 1))
            pp_v = int(dep.get("pp", getattr(args, "pp", None) or 1))
            ep_v = int(dep.get("ep", getattr(args, "ep", None) or 1))
            dp_v = int(dep.get("dp", getattr(args, "dp", None) or 1))
            marker_path = args.output / v / ".capture_complete"
            prev_phases: set = set()
            if marker_path.is_file():
                try:
                    prev_meta = json.loads(marker_path.read_text(encoding="utf-8"))
                    prev_phases = set(prev_meta.get("phases") or ("prefill", "decode"))
                except Exception:
                    prev_phases = set()
            done_phases = sorted(prev_phases | set(resume_phases or ("prefill", "decode")))
            fd = four_d_meta_by_variant.get(v) or next(
                (m for m in four_d_meta_by_variant.values() if m.get("model") == args.model), {}
            )
            if not fd:
                raise ValueError(
                    f"variant {v}: missing 4-D capture metadata; refusing legacy capture marker"
                )
            marker_path.write_text(
                json.dumps({
                    "variant": v,
                    "model": args.model,
                    "world_size": tp_v * pp_v * ep_v,
                    "tp": tp_v,
                    "pp": pp_v,
                    "ep": ep_v,
                    "dp": dp_v,
                    "weight_dtype": args.weight_dtype,
                    "kv_dtype": args.kv_dtype or args.weight_dtype,
                    "nand_us": args.nand_us,
                    "page_size_bytes": args.page_size_bytes,
                    "mocs": args.mocs,
                    "phases": done_phases,
                    "anchors": sorted(set(args.lengths)),
                    "branch": "dataflow",
                    "high_fidelity": True,
                    "schema_version": 1,
                    "dataflow_schema": 1,
                    "four_d_schema": 1,
                    "four_d_source": fd.get("four_d_source", "surrogate_4d"),
                    "four_d_profile_sha256": fd["four_d_profile_sha256"],
                    "four_d_input_sha256": fd["four_d_input_sha256"],
                    "four_d_components": dict(fd["four_d_components"]),
                    "four_d_snapshot_steps": list(fd["four_d_snapshot_steps"]),
                    "four_d_snapshot_count": len(fd["four_d_snapshot_steps"]),
                    "four_d_model_id": fd.get("four_d_model_id"),
                    "four_d_profile_id": fd.get("four_d_profile_id"),
                    "mtu": 1024,
                    "prefetch_policy": "full",
                }, indent=2),
                encoding="utf-8",
            )
    return int(bool(failed) or set(placements) != set(args.variants))


if __name__ == "__main__":
    raise SystemExit(main())
