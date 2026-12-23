#!/usr/bin/env python3
"""Generate resolved HBF experiment configuration and the 162-row core manifest.

This script does not fabricate compute profiles or execute runs. It freezes the
experiment definition and marks every target combination with an explicit
lifecycle/support/feasibility state.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import capacity_ledger  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402

SEED = 42
SCHEMA_VERSION = "1.1"
# Capacity accounting lives in capacity_ledger so the precheck, the resolved
# config, the manifest and the C++ runtime cannot drift apart. Re-exported
# here because every existing caller imports them from this module.
RESERVE_BYTES_PER_GPU = capacity_ledger.RESERVE_BYTES_PER_GPU
HYBRID_CACHE_FRACTION = capacity_ledger.HYBRID_CACHE_FRACTION
STAGING_BYTES_PER_GPU = capacity_ledger.STAGING_BYTES_PER_GPU
ACTIVATION_BUFFERS_IN_FLIGHT = capacity_ledger.ACTIVATION_BUFFERS_IN_FLIGHT
CAPACITY_MODEL_VERSION = capacity_ledger.CAPACITY_MODEL_VERSION
WRITE_BANDWIDTH_CORE_GBPS = 8.0
WRITE_BANDWIDTH_MAX_GBPS = 41.0
# 4 µs. This is the only hardware-anchored low-latency NAND point we can cite:
# Kioxia XL-Flash delivers 262 GB/s with 16 dies, which is exactly
# 16 ch x 16 banks x 4 KiB / 4 µs. ETH/Mutlu (CAL'26) assume 3 µs -> 0.35 TB/s.
# The previous 2 µs default produced 524 GB/s and had no published source.
READ_LATENCY_NS = 4000
NAND_SENSE_SERVICE_US = READ_LATENCY_NS / 1000.0
SAME_BANK_SENSE_INTERVAL_US = NAND_SENSE_SERVICE_US
DEFAULT_GPU_STACK_SKU = "h20_96g"
DEFAULT_HBF_STACK_CAPACITY_GIB = 512.0
DEFAULT_HBF_SPEED_GRADE = 2
STACK_TABLE_PATH = "scripts/hbf/configs/gpu_stack_skus.json"
NAND_SENSE_PROVENANCE = "ASSUMPTION_OCP_HAS_NO_NUMERIC_SENSE_TIME"
WRITE_LATENCY_NS = 50000
PAGE_BYTES = 4096
PROMPT_TOKENS = 2048
DECODE_TOKENS = 512
BATCHES = [1, 16, 64]
ROUTING = ["uniform", "zipf"]

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_CONFIG_PATHS = {
    "llama3-70b": REPO_ROOT / "results/hbf/configs/model_configs/llama3-70b.json",
    "qwen3-moe-235b-a22b": REPO_ROOT / "results/hbf/configs/model_configs/qwen3-moe-235b-a22b.json",
    "deepseek-v3-671b": REPO_ROOT / "vidur-alibabacloud/data/hf_configs/deepseek_v3_config.json",
    "kimi-k3.1-pro": REPO_ROOT / "results/hbf/configs/model_configs/kimi-k3.1-pro.json",
}

def _load_model(name: str, *, family: str, dtype_bytes: float = 2.0,
                kv_dtype_bytes: float | None = None, tp: int = 2,
                pp: int | None = 1) -> dict:
    from model_spec import ModelSpec

    path = MODEL_CONFIG_PATHS[name]
    raw = json.loads(path.read_text(encoding="utf-8"))
    spec = ModelSpec.from_hf_config(raw, name=name)
    cfg = raw.get("text_config", raw)
    mla_layers = spec.num_layers - spec.kda_layers
    model = {
        "family": family,
        "config_path": str(path),
        "num_layers": spec.num_layers,
        "hidden": spec.hidden_size,
        "q_heads": spec.num_heads,
        "kv_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "intermediate": spec.intermediate_size,
        "dtype_bytes": dtype_bytes,
        "tp": tp,
        "pp": pp,
        "mla_layers": mla_layers if spec.kv_lora_rank else 0,
        "linear_layers": spec.kda_layers,
        "mla_latent_dim": (spec.kv_lora_rank + spec.qk_rope_head_dim) if spec.kv_lora_rank else 0,
        "moe_latent_dim": (spec.routed_expert_hidden_size
                            if spec.routed_expert_hidden_size != spec.hidden_size else 0),
        "moe_intermediate": spec.moe_intermediate_size,
        "experts": spec.num_experts,
        "top_k": spec.experts_per_token,
        "shared_experts": spec.shared_experts,
        "kda_state_elems_per_layer": (spec.hidden_size * spec.kda_head_dim) if spec.kda_layers else 0,
        "layer_attn_types": tuple(layer.attn_type for layer in spec.layers),
        "layer_ffn_types": tuple(layer.ffn_type for layer in spec.layers),
        "kda_projection_params": int(spec.kda_projection_params),
        "attn_projection_params": int(spec.attn_projection_params),
        "shared_expert_params": int(spec.shared_expert_params),
    }
    if kv_dtype_bytes is not None:
        model["kv_dtype_bytes"] = kv_dtype_bytes
    return model


MODELS = {
    "llama3-70b": _load_model("llama3-70b", family="dense", tp=2, pp=None),
    "qwen3-moe-235b-a22b": _load_model("qwen3-moe-235b-a22b", family="moe", tp=2, pp=1),
    "deepseek-v3-671b": _load_model("deepseek-v3-671b", family="moe", tp=2, pp=1),
    "kimi-k3.1-pro": _load_model(
        "kimi-k3.1-pro", family="moe", dtype_bytes=0.55, kv_dtype_bytes=1, tp=2, pp=1),
}

TOPOLOGIES = [
    {
        "key": "A1_B1",
        "nodes": 1,
        "gpus_per_node": 8,
        "world_size": 8,
        "membership": ["A", "B"],
        "dense_pp": 4,
        "moe_ep": 4,
    },
    {
        "key": "A2",
        "nodes": 2,
        "gpus_per_node": 4,
        "world_size": 8,
        "membership": ["A"],
        "dense_pp": 4,
        "moe_ep": 4,
    },
    {
        "key": "A3",
        "nodes": 4,
        "gpus_per_node": 2,
        "world_size": 8,
        "membership": ["A"],
        "dense_pp": 4,
        "moe_ep": 4,
    },
    {
        "key": "B2",
        "nodes": 2,
        "gpus_per_node": 8,
        "world_size": 16,
        "membership": ["B"],
        "dense_pp": 8,
        "moe_ep": 8,
    },
    {
        "key": "B4",
        "nodes": 4,
        "gpus_per_node": 8,
        "world_size": 32,
        "membership": ["B"],
        "dense_pp": 16,
        "moe_ep": 16,
    },
    {
        "key": "B8",
        "nodes": 8,
        "gpus_per_node": 8,
        "world_size": 64,
        "membership": ["B"],
        "dense_pp": 32,
        "moe_ep": 32,
    },
]


def format_bytes(value: int) -> str:
    return str(int(value))


def stage_layers(total_layers: int, pp: int) -> List[List[int]]:
    if total_layers % pp == 0:
        size = total_layers // pp
        return [list(range(i * size, (i + 1) * size)) for i in range(pp)]
    if total_layers == 80 and pp == 32:
        result = []
        layer = 0
        for stage in range(pp):
            count = 3 if stage % 2 == 0 else 2
            result.append(list(range(layer, layer + count)))
            layer += count
        if layer != total_layers:
            raise ValueError("non-uniform PP mapping does not cover all layers")
        return result
    base, rem = divmod(total_layers, pp)
    result = []
    layer = 0
    for stage in range(pp):
        count = base + (1 if stage < rem else 0)
        result.append(list(range(layer, layer + count)))
        layer += count
    return result


def dense_layer_bytes(model: Dict) -> int:
    hidden = model["hidden"]
    q_dim = model["q_heads"] * model["head_dim"]
    kv_dim = model["kv_heads"] * model["head_dim"]
    attention = 2 * hidden * q_dim + 2 * hidden * kv_dim
    mlp = 3 * hidden * model["intermediate"]
    norms = 2 * hidden
    return (attention + mlp + norms) * model["dtype_bytes"]


def dense_kv_bytes_per_gpu(model: Dict, local_layers: int, batch: int,
                           sequence: int = None) -> int:
    """KV footprint at the request's peak length.

    The cache grows by one token per decode step, so capacity has to be sized on
    prompt + decode steps, not on the prompt alone. `sequence` lets a caller
    price a different (prompt, decode) mix without editing module constants.
    """
    if sequence is None:
        sequence = PROMPT_TOKENS + DECODE_TOKENS
    kv_dtype_bytes = model.get("kv_dtype_bytes", model["dtype_bytes"])
    per_token_per_layer = (
        2 * model["kv_heads"] * model["head_dim"] * kv_dtype_bytes
    )
    return local_layers * per_token_per_layer * sequence * batch // model["tp"]


def dense_weight_bytes_per_gpu(model: Dict, local_layers: int) -> int:
    return local_layers * dense_layer_bytes(model) // model["tp"]


def moe_attention_bytes(model: Dict, layer_id: int | None = None) -> int:
    hidden = model["hidden"]
    types = model.get("layer_attn_types") or ()
    if layer_id is not None and types and int(layer_id) < len(types):
        attn_type = types[int(layer_id)]
        if attn_type == "kda" and model.get("kda_projection_params"):
            return max(1, int(round(int(model["kda_projection_params"]) * float(model["dtype_bytes"]))))
        if attn_type in ("gated_dsa", "mla") and model.get("attn_projection_params"):
            return max(1, int(round(int(model["attn_projection_params"]) * float(model["dtype_bytes"]))))
    q_dim = model["q_heads"] * model["head_dim"]
    kv_dim = model["kv_heads"] * model["head_dim"]
    params = 2 * hidden * q_dim + 2 * hidden * kv_dim + 2 * hidden
    if model.get("moe_latent_dim"):
        ldim = int(model["moe_latent_dim"])
        shared = int(model.get("shared_experts", 0))
        params += 2 * hidden * ldim + shared * 3 * ldim * int(model["moe_intermediate"])
    return max(1, int(round(params * float(model["dtype_bytes"]))))


def moe_expert_bytes(model: Dict) -> int:
    in_dim = int(model.get("moe_latent_dim") or model["hidden"])
    params = 3 * in_dim * model["moe_intermediate"]
    return max(1, int(round(params * float(model["dtype_bytes"]) / model["tp"])))


def moe_linear_state_bytes_per_gpu(model: Dict, batch: int) -> int:
    """Constant-size recurrent state for hybrid linear-attention layers (e.g. Kimi K3.1 69 KDA layers)."""
    linear_layers = int(model.get("linear_layers") or 0)
    state_elems = int(model.get("kda_state_elems_per_layer") or 0)
    return linear_layers * state_elems * 2 * int(batch)


def moe_kv_bytes_per_gpu(model: Dict, batch: int,
                         sequence: int = None) -> int:
    """Peak-length sequence-linear KV accounting supporting GQA, MLA, and Hybrid Linear+MLA.

    For hybrid models (e.g. Kimi K3.1: 69 KDA + 24 MLA), only the ``mla_layers`` contribute
    sequence-linear KV so ``kv_from_template`` rescales cleanly with sequence length; constant
    linear-layer state is accounted separately via ``moe_linear_state_bytes_per_gpu``.
    """
    if sequence is None:
        sequence = PROMPT_TOKENS + DECODE_TOKENS
    kv_dtype_bytes = float(model.get("kv_dtype_bytes", model["dtype_bytes"]))
    if model.get("mla_latent_dim"):
        per_token_per_layer = int(round(int(model["mla_latent_dim"]) * kv_dtype_bytes))
    else:
        local_kv_heads = max(1, model["kv_heads"] // model["tp"])
        per_token_per_layer = int(round(
            2 * local_kv_heads * model["head_dim"] * kv_dtype_bytes
        ))
    kv_layers = int(model.get("mla_layers") or model["num_layers"])
    return kv_layers * per_token_per_layer * int(sequence) * int(batch)


def moe_weight_bytes_per_gpu(model: Dict, ep: int) -> int:
    local_experts = model["experts"] // ep
    if model.get("layer_attn_types"):
        attention = sum(moe_attention_bytes(model, layer)
                        for layer in range(int(model["num_layers"]))) // model["tp"]
    else:
        attention = model["num_layers"] * moe_attention_bytes(model) // model["tp"]
    experts = model["num_layers"] * local_experts * moe_expert_bytes(model)
    return attention + experts


def node_weight_bytes(topology: Dict, family: str, model: Dict) -> int:
    """Sum of per-rank weight manifests on one node (same accounting as C++)."""
    per_node = min(topology["gpus_per_node"], topology["world_size"])
    if family == "dense":
        stages = stage_layers(model["num_layers"], topology["dense_pp"])
        total = 0
        for rank in range(per_node):
            total += dense_weight_bytes_per_gpu(model, len(stages[rank // model["tp"]]))
        return total
    return moe_weight_bytes_per_gpu(model, topology["moe_ep"]) * per_node


def hbf_budget(split) -> Dict:
    """Node-level HBF device budget derived from the stack split.

    HBM_ONLY keeps one inert HBF device block so the run still emits an
    (all-zero-traffic) hbf_stats.csv; it is not part of the stack budget.
    """
    inert = split.hbf_stacks_per_node == 0
    if inert:
        stacks_per_node = 1
        host_channels = split.hbf_channels_per_stack
        interface = split.hbf_host_interface_read_bandwidth_Bps_per_stack
    else:
        stacks_per_node = split.hbf_stacks_per_node
        host_channels = split.hbf_host_channels_per_node
        interface = split.hbf_host_interface_read_bandwidth_Bps_per_node
    per_channel = interface / host_channels if host_channels else 0.0
    return {
        "stacks_per_node": stacks_per_node,
        "capacity_per_stack_bytes": int(split.hbf_capacity_bytes_per_stack),
        "speed_grade": split.hbf_speed_grade,
        "channels_per_stack": split.hbf_channels_per_stack,
        "host_channels": host_channels,
        "host_channel_read_bandwidth_Bps": per_channel,
        "host_interface_read_bandwidth_Bps": interface,
        "write_bandwidth_Bps": WRITE_BANDWIDTH_CORE_GBPS * 1e9,
        "write_bandwidth_high_Bps": WRITE_BANDWIDTH_MAX_GBPS * 1e9,
        "bank_sense_service_us": NAND_SENSE_SERVICE_US,
        "same_bank_sense_interval_us": SAME_BANK_SENSE_INTERVAL_US,
        "page_size_bytes": PAGE_BYTES,
        "banks_per_channel": 16,
        "cache_buffers_per_bank": 2,
        "cache_hit_latency_ns": 0,
        "gpu_to_hbf_link_bandwidth_Bps": 0,
        "link_source": "NOT_MODELED_HOST_INTERFACE_COVERS_STACK",
        "hbf_stacks_per_gpu": split.hbf_stacks_per_gpu,
        "inert_hbm_only_block": inert,
        "stack_model": split.to_dict(),
    }


def rank_mapping(topology: Dict, family: str, model: Dict) -> List[Dict]:
    ranks = []
    tp = model["tp"]
    pp = (topology.get("moe_pp") if family == "moe" else topology.get("dense_pp"))
    if not pp:
        pp = int(model.get("pp") or 1)
    ep = topology["moe_ep"] if family == "moe" else 1
    stage_map = stage_layers(model["num_layers"], pp)
    for rank in range(topology["world_size"]):
        pp_stage = (rank // (tp * ep)) % pp
        tp_rank = rank % tp
        ep_rank = rank // tp % ep
        node_id = rank // topology["gpus_per_node"]
        local_gpu = rank % topology["gpus_per_node"]
        layers = stage_map[pp_stage]
        ranks.append(
            {
                "global_rank": rank,
                "node_id": node_id,
                "local_gpu_id": local_gpu,
                "tp_rank": tp_rank,
                "pp_stage": pp_stage,
                "ep_rank": ep_rank if family == "moe" else 0,
                "layer_ids": layers,
            }
        )
    return ranks


def write_weight_manifest(path: Path, family: str, model: Dict, mapping: Dict,
                          topology: Dict) -> Tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    block_id = 0
    page_begin = mapping["global_rank"] * (1 << 32)
    total_bytes = 0
    lines = []
    ep = topology["moe_ep"] if family == "moe" else 1
    if family == "dense":
        layer_bytes = dense_layer_bytes(model) // model["tp"]
        for layer_id in mapping["layer_ids"]:
            pages = max(1, math.ceil(layer_bytes / PAGE_BYTES))
            lines.append(
                f"layer {layer_id} block {block_id} bytes {layer_bytes} "
                f"page_begin {page_begin}"
            )
            block_id += 1
            page_begin += pages
            total_bytes += layer_bytes
    else:
        default_attention_bytes = moe_attention_bytes(model) // model["tp"]
        expert_bytes = moe_expert_bytes(model)
        # A single EP group owns every expert on every rank; the modulo filter
        # below would otherwise select no expert at all for ep_rank >= 1.
        local_experts = [
            e for e in range(model["experts"])
            if ep == 1 or e % ep == mapping["ep_rank"]
        ]
        for layer_id in mapping["layer_ids"]:
            attention_bytes = moe_attention_bytes(model, layer_id) // model["tp"]
            if attention_bytes <= 0:
                attention_bytes = default_attention_bytes
            pages = max(1, math.ceil(attention_bytes / PAGE_BYTES))
            lines.append(
                f"layer {layer_id} block {block_id} bytes {attention_bytes} "
                f"page_begin {page_begin}"
            )
            block_id += 1
            page_begin += pages
            total_bytes += attention_bytes
            for expert_id in local_experts:
                pages = max(1, math.ceil(expert_bytes / PAGE_BYTES))
                lines.append(
                    f"layer {layer_id} block {block_id} bytes {expert_bytes} "
                    f"expert {expert_id} page_begin {page_begin}"
                )
                block_id += 1
                page_begin += pages
                total_bytes += expert_bytes
    path.write_text(
        "# SimAI HBF weight manifest v1 (DERIVED from public model config)\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    return total_bytes, block_id


def trace_metadata(trace_path: Path) -> Tuple[str, str]:
    if not trace_path.exists():
        return "DECLARED", None
    metadata_path = trace_path.with_suffix(".json")
    if not metadata_path.exists():
        return "GENERATED_NO_METADATA", None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return "GENERATED", metadata.get("sha256")


def support_state(family: str, routing: str,
                  hbm_overflow: bool = False) -> Tuple[str, List[str]]:
    reasons = ["COMPUTE_PROFILE_MISSING"]
    if hbm_overflow:
        # The capacity ledger says this config does not fit in HBM at all, so
        # no amount of weight placement can make it runnable. The ledger's own
        # reason codes (HBM_WEIGHT/KV/STAGING/ACTIVATION_CAPACITY,
        # HBM_BUDGET_OVERFLOW) are appended by the caller.
        reasons.append("HBM_CAPACITY")
    if family == "dense":
        reasons.append("PP_NATIVE_MISSING")
        return "NOT_SUPPORTED", reasons
    if routing.startswith("zipf"):
        # v2 now models routed bytes, per-rank expert work and touched expert
        # blocks from the same trace.  Absolute timing remains unvalidated until
        # a measured communication/compute profile is supplied.
        reasons.append("EP_SKEW_MODELLED_NOT_VALIDATED")
        return "PARTIAL", reasons
    return "PARTIAL", reasons


def hbf_config_text(topology: Dict, split, mode: str, batch: int,
                    cache_fraction: float, manifest_dir: Path,
                    stats_csv: Path, sequence: int = None, model: Dict = None,
                    tp: int = None, ep: int = None,
                    sequence_note: str = None,
                    capacity_per_stack_bytes: int = None,
                    cpu_tier: Dict = None,
                    prompt_tokens: int = None,
                    activation_buffers: int = None) -> str:
    """Render one canonical HBF config.

    The last four keyword arguments are additive: callers that deploy a model
    outside the frozen core matrix (e.g. a single-card replica with TP=1/EP=1)
    can pass their own model dict, parallelism and KV length without touching
    the defaults the 162-row matrix depends on.

    Every resident byte is declared here as a real config key, not a comment:
    the runtime re-adds the same numbers (HBFTypes::ComputeHbmLedger) and warns
    when they do not fit.
    """
    budget = hbf_budget(split)
    if sequence is None:
        sequence = PROMPT_TOKENS + DECODE_TOKENS
    if model is None:
        model = MODELS["qwen3-moe-235b-a22b"] if "moe" in manifest_dir.name else MODELS["llama3-70b"]
    model = dict(model)
    if tp is not None:
        model["tp"] = int(tp)
    if ep is None:
        ep = topology["moe_ep"]
    ep = int(ep)
    if sequence_note is None:
        sequence_note = "prompt %d + decode %d" % (PROMPT_TOKENS, DECODE_TOKENS)
    if prompt_tokens is None:
        prompt_tokens = PROMPT_TOKENS
    if model["family"] == "dense":
        local_layers = len(stage_layers(model["num_layers"], topology["dense_pp"])[0])
        kv_bytes = dense_kv_bytes_per_gpu(model, local_layers, batch,
                                          sequence=sequence)
        weight_bytes = dense_weight_bytes_per_gpu(model, local_layers)
    else:
        kv_bytes = moe_kv_bytes_per_gpu(model, batch, sequence=sequence)
        weight_bytes = moe_weight_bytes_per_gpu(model, ep)
    ledger = capacity_ledger.hbm_ledger(
        mode,
        split.hbm_capacity_bytes_per_gpu,
        kv_bytes,
        weight_bytes,
        capacity_ledger.activation_bytes_per_gpu(
            model, batch, ep, prompt_tokens, buffers=activation_buffers),
        cache_fraction=cache_fraction,
        activation_buffers=(
            capacity_ledger.ACTIVATION_BUFFERS_IN_FLIGHT
            if activation_buffers is None else int(activation_buffers)),
    )
    cache_capacity = ledger["hbm_cache_capacity_bytes_per_gpu"]
    inert_note = (
        " (HBF block inert)" if budget["inert_hbm_only_block"] else ""
    )
    lines = [
        f"mode {mode}",
        "# Canonical keys only (HBF Modeling Spec v1.0 section 7 + stack dimension v1.1).",
        f"stacks_per_node {budget['stacks_per_node']}",
        f"channels_per_stack {budget['channels_per_stack']}",
        f"capacity_per_stack_bytes {format_bytes(int(capacity_per_stack_bytes if capacity_per_stack_bytes is not None else budget['capacity_per_stack_bytes']))}",
        f"speed_grade {budget['speed_grade']}",
        f"host_channels {budget['host_channels']}",
        f"host_channel_read_bandwidth_Bps {budget['host_channel_read_bandwidth_Bps']:.0f}",
        f"host_interface_read_bandwidth_Bps {budget['host_interface_read_bandwidth_Bps']:.0f}",
        f"page_size_bytes {budget['page_size_bytes']}",
        f"banks_per_channel {budget['banks_per_channel']}",
        f"nand_sense_service_time_us {budget['bank_sense_service_us']:.1f}",
        f"same_bank_sense_interval_us {budget['same_bank_sense_interval_us']:.1f}",
        f"cache_buffers_per_bank {budget['cache_buffers_per_bank']}",
        f"cache_buffer_size_bytes {budget['page_size_bytes']}",
        f"cache_hit_latency_ns {budget['cache_hit_latency_ns']}",
        "cache_replacement_policy lru",
        "max_outstanding_commands unbounded",
        f"internal_fill_bandwidth_Bps 0",
        f"gpu_to_hbf_link_bandwidth_Bps {budget['gpu_to_hbf_link_bandwidth_Bps']}",
        f"write_bandwidth_Bps {budget['write_bandwidth_Bps']:.0f}",
        f"write_latency_ns {WRITE_LATENCY_NS}",
        f"hbm_cache_capacity_bytes_per_gpu {cache_capacity}",
        f"staging_bytes_per_gpu {ledger['staging_bytes_per_gpu']}",
        f"hbm_capacity_bytes_per_gpu {ledger['hbm_capacity_bytes_per_gpu']}",
        f"reserve_bytes_per_gpu {ledger['reserve_bytes_per_gpu']}",
        f"hbm_resident_weight_bytes_per_gpu "
        f"{ledger['hbm_resident_weight_bytes_per_gpu']}",
        f"kv_bytes_per_gpu {ledger['kv_bytes_per_gpu']}",
        f"activation_bytes_per_gpu {ledger['activation_bytes_per_gpu']}",
        f"weight_manifest_dir {manifest_dir}",
        f"stats_csv {stats_csv}",
    ]
    if cpu_tier:
        # Project extension (outside spec v1.0): host DRAM overflow tier.
        # Two independent resources, two independent keys. A null capacity is
        # rendered as `unlimited`, mirroring `max_outstanding_commands
        # unbounded`.
        capacity_text = (
            "unlimited" if not cpu_tier.get("capacity_bytes_per_node")
            else format_bytes(int(cpu_tier["capacity_bytes_per_node"])))
        lines.extend([
            f"cpu_tier_capacity_bytes_per_node {capacity_text}",
            f"cpu_tier_read_bandwidth_Bps {cpu_tier['read_bandwidth_Bps']:.0f}",
            f"cpu_link_read_bandwidth_Bps {cpu_tier['link_read_bandwidth_Bps']:.0f}",
            f"cpu_link_latency_ns {int(cpu_tier['link_latency_ns'])}",
            f"cpu_overflow_policy {cpu_tier.get('policy', 'hbf_first')}",
            f"cpu_tier_stats_csv {cpu_tier['stats_csv']}",
        ])
    lines.extend([
        "# model_version spec-v1.1-stack",
        f"# stack_split hbm={split.hbm_stacks_per_gpu} hbf={split.hbf_stacks_per_gpu} of {split.stacks_per_gpu}",
        f"# gpu_stack_sku {split.gpu_stack_sku} ({split.memory_type})",
        f"# stack_table {split.provenance['stack_table']}",
        f"# stack_geometry_provenance {split.provenance['stack_geometry']}",
        f"# hbf_stacks_per_gpu {split.hbf_stacks_per_gpu}{inert_note}",
        "# capacity_provenance STACK_DERIVED:%s" % split.gpu_stack_sku,
        f"# hbm_physical_capacity_bytes_per_gpu {split.hbm_physical_capacity_bytes_per_gpu}",
        f"# nand_sense_timing {NAND_SENSE_PROVENANCE}",
        f"# link_source {budget['link_source']}",
        f"# write_path_project_scenario {WRITE_BANDWIDTH_CORE_GBPS}GBps/{WRITE_LATENCY_NS}ns",
        *["%s %s" % field
          for field in capacity_ledger.ledger_comment_fields(ledger)],
        f"# model_weight_bytes_per_gpu {weight_bytes}",
        f"# kv_seq_len {sequence} ({sequence_note})",
        "# kv_share_of_hbm %.1f%%"
        % (100.0 * kv_bytes / max(1, split.hbm_capacity_bytes_per_gpu)),
        "",
    ])
    return "\n".join(lines)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_model_configs(repo: Path, configs: Path) -> Dict[str, Path]:
    output = configs / "model_configs"
    output.mkdir(parents=True, exist_ok=True)
    qwen_source = repo / "aicb/scripts/inference_configs/qwen3_moe_default.json"
    qwen_target = output / "qwen3-moe-235b-a22b.json"
    shutil.copy2(qwen_source, qwen_target)
    llama_target = output / "llama3-70b.json"
    llama_target.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 80,
                "hidden_size": 8192,
                "intermediate_size": 28672,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 128256,
                "max_position_embeddings": 8192,
                "rope_theta": 500000.0,
                "torch_dtype": "bfloat16",
                "tie_word_embeddings": False,
                "source": "vidur Llama3_70BModelConfig and public Meta Llama 3 architecture",
                "compute_profile_status": "MISSING",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "llama3-70b": llama_target,
        "qwen3-moe-235b-a22b": qwen_target,
    }


def main() -> int:
    global PROMPT_TOKENS, DECODE_TOKENS
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--gpu-stack-sku",
        default=DEFAULT_GPU_STACK_SKU,
        help="GPU stack sku from %s" % STACK_TABLE_PATH,
    )
    parser.add_argument(
        "--hbm-stacks",
        type=int,
        default=None,
        help="HBM stacks per GPU; default depends on memory mode",
    )
    parser.add_argument(
        "--hbf-stack-capacity-gib",
        type=float,
        default=DEFAULT_HBF_STACK_CAPACITY_GIB,
        help="capacity of one HBF stack in GiB (OCP reference cube is 512)",
    )
    parser.add_argument(
        "--hbf-speed-grade", type=int, default=DEFAULT_HBF_SPEED_GRADE
    )
    parser.add_argument(
        "--hbf-channels-per-stack",
        type=int,
        default=None,
        help="host channels per HBF stack; default follows the speed grade",
    )
    parser.add_argument(
        "--hbm-usable-ratio",
        type=float,
        default=None,
        help="override the usable/physical HBM capacity ratio",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=PROMPT_TOKENS,
        help="prompt length the workload mix is generated for",
    )
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=DECODE_TOKENS,
        help="decode steps per request; capacity is sized on the peak KV "
             "length prompt + decode_steps",
    )
    parser.add_argument(
        "--activation-buffers",
        type=int,
        default=ACTIVATION_BUFFERS_IN_FLIGHT,
        help="activation tensors kept alive inside one layer; the only free "
             "knob in the capacity ledger (1 or 2 are the useful values)",
    )
    args = parser.parse_args()
    if args.activation_buffers < 0:
        raise SystemExit("--activation-buffers must be >= 0")
    PROMPT_TOKENS = int(args.prompt_tokens)
    DECODE_TOKENS = int(args.decode_steps)
    sku = stack_model.stack_geometry(args.gpu_stack_sku)
    repo = Path(args.repo_root).resolve()
    out = repo / "results" / "hbf"
    configs = out / "configs"
    manifests = out / "configs/manifests"
    configs.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    model_configs = prepare_model_configs(repo, configs)
    repository_commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    if args.clean:
        for path in [configs / "resolved", configs / "weight_manifests"]:
            if path.exists():
                import shutil
                shutil.rmtree(path)

    topo_summary = []
    for topo in TOPOLOGIES:
        topo_dir = configs / "topologies" / topo["key"]
        topo_dir.mkdir(parents=True, exist_ok=True)
        topo_summary.append(dict(topo))
        for family, model_name in [("dense", "llama3-70b"), ("moe", "qwen3-moe-235b-a22b")]:
            model = MODELS[model_name]
            mappings = rank_mapping(topo, family, model)
            (topo_dir / f"{family}_rank_mapping.json").write_text(
                json.dumps(mappings, indent=2) + "\n", encoding="utf-8"
            )
            for mapping in mappings:
                manifest_path = (
                    configs
                    / "weight_manifests"
                    / topo["key"]
                    / f"{family}_{model_name}"
                    / f"rank_{mapping['global_rank']}.txt"
                )
                write_weight_manifest(manifest_path, family, model, mapping, topo)
    (configs / "topologies" / "topologies.json").write_text(
        json.dumps(topo_summary, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    for topo in TOPOLOGIES:
        for family, model_name in [("dense", "llama3-70b"), ("moe", "qwen3-moe-235b-a22b")]:
            model = MODELS[model_name]
            routing_values = ROUTING if family == "moe" else ["none"]
            for mode in ["HBM_ONLY", "HBF_ONLY", "HBM_HBF_HYBRID"]:
                split = stack_model.resolve_stack_split(
                    args.gpu_stack_sku,
                    mode,
                    hbm_stacks=args.hbm_stacks,
                    gpus_per_node=topo["gpus_per_node"],
                    hbf_stack_capacity_gib=args.hbf_stack_capacity_gib,
                    hbf_speed_grade=args.hbf_speed_grade,
                    hbf_channels_per_stack=args.hbf_channels_per_stack,
                    hbm_usable_ratio=args.hbm_usable_ratio,
                )
                if RESERVE_BYTES_PER_GPU >= split.hbm_capacity_bytes_per_gpu:
                    raise stack_model.StackModelError(
                        "reserve_bytes_per_gpu (%d) must be smaller than the "
                        "HBM capacity (%d) for %s"
                        % (RESERVE_BYTES_PER_GPU,
                           split.hbm_capacity_bytes_per_gpu, mode)
                    )
                split_key = (
                    f"{split.gpu_stack_sku}_hbm{split.hbm_stacks_per_gpu}"
                    f"_hbf{split.hbf_stacks_per_gpu}"
                )
                node_weight = node_weight_bytes(topo, family, model)
                ep = topo["moe_ep"] if family == "moe" else 1
                # Peak KV length: the cache grows by one token per decode step.
                sequence = PROMPT_TOKENS + DECODE_TOKENS
                for batch in BATCHES:
                    for routing in routing_values:
                        if family == "dense":
                            local_layers = len(stage_layers(model["num_layers"], topo["dense_pp"])[0])
                            kv_bytes = dense_kv_bytes_per_gpu(
                                model, local_layers, batch, sequence=sequence)
                            weight_bytes = dense_weight_bytes_per_gpu(model, local_layers)
                        else:
                            kv_bytes = moe_kv_bytes_per_gpu(
                                model, batch, sequence=sequence)
                            weight_bytes = moe_weight_bytes_per_gpu(model, topo["moe_ep"])
                        # Same ledger the conf writer uses: precheck, resolved
                        # config and manifest cannot disagree by construction.
                        ledger = capacity_ledger.hbm_ledger(
                            mode,
                            split.hbm_capacity_bytes_per_gpu,
                            kv_bytes,
                            weight_bytes,
                            capacity_ledger.activation_bytes_per_gpu(
                                model, batch, ep, PROMPT_TOKENS,
                                buffers=args.activation_buffers),
                            activation_buffers=args.activation_buffers,
                        )
                        # KV alone cannot be evicted to HBF: if it does not fit next to
                        # the reserve the config is unrunnable regardless of
                        # where the weights live. Kept as its own term because
                        # the ledger verdict prices all four terms together and
                        # would otherwise blame the aggregate for a KV-only blow.
                        kv_overflow = (
                            kv_bytes + RESERVE_BYTES_PER_GPU
                            > split.hbm_capacity_bytes_per_gpu
                        )
                        hbf_ok = (
                            mode == "HBM_ONLY"
                            or node_weight <= split.hbf_capacity_bytes_per_node
                        )
                        hbm_over = (
                            ledger["verdict"]
                            == capacity_ledger.VERDICT_INFEASIBLE
                        )
                        support, reasons = support_state(
                            family, routing, hbm_overflow=hbm_over)
                        if kv_overflow and "HBM_KV_CAPACITY" not in reasons:
                            reasons = reasons + ["HBM_KV_CAPACITY"]
                        feasible = hbf_ok and not hbm_over
                        if not feasible:
                            feasibility = "CAPACITY_INFEASIBLE"
                        elif ledger["verdict"] == capacity_ledger.VERDICT_TIGHT:
                            feasibility = "FEASIBLE_TIGHT"
                        else:
                            feasibility = "FEASIBLE"
                        if hbm_over:
                            reasons = reasons + capacity_ledger.ledger_reason_codes(
                                ledger)
                        if not hbf_ok:
                            reasons = reasons + ["HBF_CAPACITY"]
                        run_id = (
                            f"{topo['key']}-{family}-{mode}-b{batch}-"
                            f"{routing.replace('.', '_')}"
                        )
                        trace_path = (
                            out / "configs/routing_traces"
                            / f"routing_trace_{routing.replace('.', '_')}"
                            f"_b{batch}_seed{SEED}.npz"
                        ) if family == "moe" else None
                        trace_status, trace_sha256 = (
                            trace_metadata(trace_path)
                            if trace_path is not None
                            else ("NOT_APPLICABLE", None)
                        )
                        manifest_dir = (
                            configs
                            / "weight_manifests"
                            / topo["key"]
                            / f"{family}_{model_name}"
                        )
                        stats_csv = out / "runs/core_matrix" / split_key / run_id / "hbf_stats.csv"
                        resolved = (
                            configs / "resolved" / topo["key"] / family / mode
                            / split_key / f"b{batch}"
                            / f"{routing.replace('.', '_')}.conf"
                        )
                        resolved.parent.mkdir(parents=True, exist_ok=True)
                        resolved.write_text(
                            hbf_config_text(
                                topo, split, mode, batch,
                                HYBRID_CACHE_FRACTION, manifest_dir, stats_csv,
                                sequence=sequence,
                                prompt_tokens=PROMPT_TOKENS,
                                activation_buffers=args.activation_buffers,
                            ),
                            encoding="utf-8",
                        )
                        row = {
                            "run_id": run_id,
                            "schema_version": SCHEMA_VERSION,
                            "dataflow_schema_version": 1,
                            "nominal_core": True,
                            "experiment_membership": topo["membership"],
                            "model": model_name,
                            "model_family": family,
                            "model_config": str(model_configs[model_name]),
                            "model_config_sha256": sha256_file(
                                model_configs[model_name]
                            ),
                            "compute_profile": None,
                            "compute_profile_sha256": None,
                            "repository_commit": repository_commit,
                            "topology": topo["key"],
                            "nodes": topo["nodes"],
                            "gpus_per_node": topo["gpus_per_node"],
                            "world_size": topo["world_size"],
                            "parallel": {
                                "tp": model["tp"],
                                "pp": topo["dense_pp"] if family == "dense" else 1,
                                "ep": topo["moe_ep"] if family == "moe" else 1,
                                "dp": 1,
                                "layer_partition": "explicit_nonuniform_[3,2]_x16"
                                if family == "dense" and topo["dense_pp"] == 32
                                else "explicit_stage_list",
                            },
                            "rank_mapping": str(
                                configs / "topologies" / topo["key"]
                                / f"{family}_rank_mapping.json"
                            ),
                            "memory": {
                                "mode": mode,
                                "controlled_kv": True,
                                "graphics_memory_bytes": split.hbm_capacity_bytes_per_gpu,
                                "hbm_physical_capacity_bytes_per_gpu": split.hbm_physical_capacity_bytes_per_gpu,
                                "hbm_bandwidth_Bps": split.hbm_bandwidth_Bps,
                                "kv_bytes_per_gpu": kv_bytes,
                                "kv_seq_len": sequence,
                                "kv_share_of_hbm": round(
                                    kv_bytes
                                    / max(1, split.hbm_capacity_bytes_per_gpu),
                                    4,
                                ),
                                "reserve_bytes_per_gpu": RESERVE_BYTES_PER_GPU,
                                "weight_bytes_per_gpu": weight_bytes,
                                "hbm_cache_fraction": HYBRID_CACHE_FRACTION
                                if mode == "HBM_HBF_HYBRID" else 0.0,
                                "hbm_cache_line_bytes": 4096,
                                "staging_bytes_per_gpu": ledger[
                                    "staging_bytes_per_gpu"],
                                # Every resident byte, in the same units the
                                # resolved config and the runtime use.
                                "capacity_ledger": {
                                    key: ledger[key]
                                    for key in (
                                        "capacity_model_version",
                                        "hbm_capacity_bytes_per_gpu",
                                        "reserve_bytes_per_gpu",
                                        "budget_bytes_per_gpu",
                                        "hbm_resident_weight_bytes_per_gpu",
                                        "hbm_cache_capacity_bytes_per_gpu",
                                        "kv_bytes_per_gpu",
                                        "staging_bytes_per_gpu",
                                        "activation_bytes_per_gpu",
                                        "activation_buffers_in_flight",
                                        "resident_bytes_per_gpu",
                                        "headroom_bytes_per_gpu",
                                        "utilization",
                                        "tight_fraction",
                                        "dominant_item",
                                        "verdict",
                                        "tight",
                                        "overflow_items",
                                    )
                                },
                            },
                            "stack_model": split.to_dict(),
                            "hbf": hbf_budget(split),
                            "workload": {
                                "prompt_tokens": PROMPT_TOKENS,
                                "decode_tokens": DECODE_TOKENS,
                                # Passes the generator bakes into the decode
                                # DAG; asserted against decode_tokens there.
                                "decode_steps": DECODE_TOKENS,
                                "batch": batch,
                                "phase_metrics": ["prefill", "decode"],
                            },
                            "routing": {
                                "type": routing,
                                "alpha": 1.2 if routing == "zipf" else None,
                                "seed": SEED if family == "moe" else None,
                                "generator": "numpy.random.Generator(PCG64(42))"
                                if family == "moe" else None,
                                "trace_status": trace_status,
                                "trace_sha256": trace_sha256,
                                "trace_path": str(trace_path)
                                if trace_path is not None else None,
                            },
                            "backend": "ns3",
                            "resolved_config": str(resolved),
                            "command": None,
                            "lifecycle": "NOT_RUN",
                            "feasibility": feasibility,
                            "support": support,
                            "reason_codes": reasons,
                        }
                        rows.append(row)

    manifest_file = manifests / "core_162.jsonl"
    with manifest_file.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True) + "\n")
    if len(rows) != 162:
        raise RuntimeError(f"expected 162 core rows, got {len(rows)}")
    dense_rows = [r for r in rows if r["model_family"] == "dense"]
    moe_rows = [r for r in rows if r["model_family"] == "moe"]
    if len(dense_rows) != 54 or len(moe_rows) != 108:
        raise RuntimeError("unexpected core matrix cardinality")

    common = {
        "schema_version": SCHEMA_VERSION,
        "dataflow_schema_version": 1,
        "seed": SEED,
        "prompt_tokens": PROMPT_TOKENS,
        "decode_tokens": DECODE_TOKENS,
        "batches": BATCHES,
        "models": MODELS,
        "topologies": topo_summary,
        "core_runs": len(rows),
        "dense_runs": len(dense_rows),
        "moe_runs": len(moe_rows),
        "hbf_parameter_source": "USER_INPUT_2026_11_25",
        "stack_model_schema_version": 1,
        "stack_sku_table": STACK_TABLE_PATH,
        "gpu_stack_sku": args.gpu_stack_sku,
        "stack_sku_geometry": sku.as_dict(),
        "hbm_stacks_override": args.hbm_stacks,
        "hbf_stack_capacity_gib": args.hbf_stack_capacity_gib,
        "hbf_speed_grade": args.hbf_speed_grade,
        "hbf_channels_per_stack": args.hbf_channels_per_stack,
        "hbm_usable_ratio": args.hbm_usable_ratio,
        "stack_mode_defaults": {
            "HBM_ONLY": stack_model.default_hbm_stacks(sku, "HBM_ONLY"),
            "HBF_ONLY": stack_model.default_hbm_stacks(sku, "HBF_ONLY"),
            "HBM_HBF_HYBRID": stack_model.default_hbm_stacks(sku, "HBM_HBF_HYBRID"),
        },
        "reserve_bytes_per_gpu_assumption": RESERVE_BYTES_PER_GPU,
        "hybrid_cache_fraction": HYBRID_CACHE_FRACTION,
        "capacity_model_version": CAPACITY_MODEL_VERSION,
        "activation_buffers_in_flight": args.activation_buffers,
        "staging_bytes_per_gpu_assumption": STAGING_BYTES_PER_GPU,
        "capacity_ledger_formula": (
            "resident = hbm_resident_weight + kv + staging + activation; "
            "budget = hbm_capacity - reserve; "
            "cache = max(0, budget - kv - staging - activation) * fraction"
        ),
    }
    (configs / "common_experiment.json").write_text(
        json.dumps(common, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {manifest_file} ({len(rows)} rows)")
    print(f"dense={len(dense_rows)} moe={len(moe_rows)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except stack_model.StackModelError as error:
        raise SystemExit("error: %s" % error)
