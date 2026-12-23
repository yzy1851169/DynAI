#!/usr/bin/env python3
"""Generate executable per-phase workloads and analytical compute profiles."""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gpu_stack_model as stack_model  # noqa: E402
import moe_comm_profile  # noqa: E402
import moe_plan  # noqa: E402
import moe_workload_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "hbf"
PROMPT_TOKENS = 2048
DECODE_TOKENS = 512
# Decode passes written into the workload. Each pass is one token step, so the
# workload DAG has to be replayed D times for the run to cover the request.
# None means "follow DECODE_TOKENS"; --decode-steps overrides it.
DECODE_STEPS = None
TOP_K = 8
COMPUTE_EFFICIENCY = 0.65
DEFAULT_GPU = "h20"
# Compute and memory are modelled separately: compute follows a named GPU SKU,
# while the memory side is derived from the GPU stack table. Non-stack runs can
# still override HBM bandwidth explicitly.
GPU_PROFILES = {
    "h20": {
        "stack_sku": "h20_96g",
        "peak_bfloat16_flops": 148.0e12,
        "hbm_bytes_per_second": 4.0e12,
        "provenance": "ASSUMED_RESEARCH_SCENARIO_H20_CLASS",
    },
    "b200": {
        # Modelled device is B200. Its compute model is built per die: one die
        # delivers 1125 TFLOPS BF16 dense and a package carries two dies, so
        # the package total is 2250 TFLOPS. compute_ns uses the package total,
        # which equals handing half of the FLOPs to each die in parallel; the
        # per-die unit stays explicit for die-level modelling. The B-series
        # difference is package count and memory, not per-die compute.
        "stack_sku": "b200",
        "die_count": 2,
        "peak_bfloat16_flops_per_die": 1125.0e12,
        "peak_bfloat16_flops": 2250.0e12,
        # Full-HBM stack profile: 8 x 24 GB HBM3e, 8 TB/s.
        "hbm_bytes_per_second": 8.0e12,
        "provenance": "B200_DIE_LEVEL_COMPUTE_MODEL",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dtype_bytes(config) -> float:
    if config.get("dtype_bytes") is not None:
        return float(config["dtype_bytes"])
    quant = config.get("quantization_config") or {}
    fmt = str(quant.get("format") or quant.get("quant_method") or "").lower()
    if "mxfp4" in fmt or "fp4" in fmt:
        return 0.55
    if fmt == "fp8" or "fp8" in fmt:
        return 1.0
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "").lower()
    if "fp8" in dtype:
        return 1.0
    if "fp4" in dtype:
        return 0.55
    return 2.0


def kv_dtype_bytes(config) -> float:
    if config.get("kv_dtype_bytes") is not None:
        return float(config["kv_dtype_bytes"])
    quant = config.get("quantization_config") or {}
    fmt = str(quant.get("format") or quant.get("quant_method") or "").lower()
    if "mxfp4" in fmt or "fp4" in fmt or fmt == "fp8" or "fp8" in fmt:
        return 1.0
    return dtype_bytes(config)


def dense_layer_params(config) -> int:
    hidden = config["hidden_size"]
    head_dim = config.get("head_dim", hidden // config["num_attention_heads"])
    q_dim = config["num_attention_heads"] * head_dim
    kv_dim = config["num_key_value_heads"] * head_dim
    attention = 2 * hidden * q_dim + 2 * hidden * kv_dim
    mlp = 3 * hidden * config["intermediate_size"]
    return attention + mlp + 2 * hidden


def moe_attention_params(config, layer_id=None) -> int:
    hidden = config["hidden_size"]
    head_dim = config.get("head_dim", hidden // config["num_attention_heads"])
    if layer_id is not None:
        try:
            from model_spec import ModelSpec
            spec = ModelSpec.from_hf_config(config)
            if spec.kda_layers:
                layer = spec.layers[int(layer_id)]
                if layer.attn_type == "kda":
                    return int(spec.kda_projection_params)
                if layer.attn_type == "gated_dsa":
                    return int(spec.attn_projection_params)
        except Exception:
            pass
    q_dim = config["num_attention_heads"] * head_dim
    kv_dim = config["num_key_value_heads"] * head_dim
    return 2 * hidden * q_dim + 2 * hidden * kv_dim + 2 * hidden


def moe_expert_params(config) -> int:
    in_dim = config.get("moe_latent_dim") or config.get("routed_expert_hidden_size") or config["hidden_size"]
    return 3 * int(in_dim) * int(config["moe_intermediate_size"])


def _heterogeneous_layers(config, tp, ep, tokens, query_tokens, context,
                          batch, phase, hardware):
    """Per-layer profile for heterogeneous models (KDA+DSA+MLA+LatentMoE).

    Returns the per-layer dict used by workload generation and dataflow KV
    lookup. Standard uniform models (Qwen/Llama) keep the legacy arithmetic
    path untouched for bit-identical regression hashes.
    """
    from model_spec import ModelSpec

    spec = ModelSpec.from_hf_config(config)
    if not (spec.kda_layers or spec.dsa_layers or spec.first_k_dense_replace):
        return None
    if spec.kda_layers == 0 and spec.dsa_layers == 0:
        return None
    hidden = spec.hidden_size
    experts = spec.num_experts or 0
    top_k = spec.experts_per_token or TOP_K
    expert_params = moe_expert_params(config)
    w_bytes = dtype_bytes(config)
    kv_bytes_per_elem = kv_dtype_bytes(config)
    route_flops = 2.0 * tokens * hidden * max(1, experts) / max(1, tp)
    route_bytes = hidden * max(1, experts) * w_bytes / max(1, tp)
    route_ns = compute_ns(route_flops, hardware)
    route_step = step_ns(route_flops, route_bytes, hardware)
    local_experts = max(1, experts // max(1, ep)) if experts else 0
    touched = activated_local_experts(tokens, experts, top_k, local_experts) if experts else 0.0
    expert_flops = 2.0 * tokens * top_k * expert_params / max(1, ep) if experts else 0.0
    expert_bytes = touched * expert_params * w_bytes / max(1, tp) if experts else 0.0
    expert_ns = compute_ns(expert_flops, hardware) if experts else 1
    expert_step = step_ns(expert_flops, expert_bytes, hardware) if experts else 1
    kv_len = (PROMPT_TOKENS if phase == "prefill" else decode_kv_len())
    if phase == "prefill":
        context_mean = max(1.0, float(context) / max(1, len(batch) if isinstance(batch, (list, tuple)) else batch))
    else:
        context_mean = max(1.0, float(kv_len))
    n_seq = max(1, len(batch) if isinstance(batch, (list, tuple)) else batch)
    layers = {}
    for index, layer in enumerate(spec.layers):
        lid = layer.layer_id
        if layer.attn_type == "kda":
            params = int(spec.kda_projection_params)
            state_elems = hidden * spec.kda_head_dim
            state_bytes = int(state_elems * 2 * n_seq / max(1, tp))
            attn_bytes = params * w_bytes / max(1, tp)
            flops = 2.0 * tokens * params / max(1, tp) + tokens * state_elems * 2 / max(1, tp)
            attn_ns = compute_ns(flops, hardware)
            attn_step = step_ns(flops, attn_bytes + state_bytes, hardware)
            kv_bytes = state_bytes
            new_kv = state_bytes
        else:
            params = int(spec.attn_projection_params)
            if spec.kv_lora_rank:
                row_bytes = spec.kv_width + (132 if layer.attn_type == "gated_dsa" else 0)
                per_token = row_bytes * kv_bytes_per_elem
            else:
                per_token = 2.0 * max(1, spec.num_kv_heads // max(1, tp)) * spec.head_dim * kv_bytes_per_elem
            kv_bytes = int(batch if isinstance(batch, int) else len(batch)) * int(kv_len) * per_token
            new_kv = int(tokens) * per_token
            sel = min(spec.index_topk or context_mean, context_mean)
            attn_flops = 2.0 * tokens * params / max(1, tp) + 4.0 * n_seq * query_tokens * sel * hidden / max(1, tp)
            attn_bytes = params * w_bytes / max(1, tp)
            attn_ns = compute_ns(attn_flops, hardware)
            attn_step = step_ns(attn_flops, attn_bytes + kv_bytes, hardware)
        dense_ffn = layer.ffn_type == "dense"
        layers[str(index)] = {
            "attention_compute_ns": attn_ns,
            "attention_step_ns": attn_step,
            "moe_route_compute_ns": 0 if dense_ffn else route_ns,
            "moe_route_step_ns": 0 if dense_ffn else route_step,
            "moe_expert_compute_ns": 1 if dense_ffn else expert_ns,
            "moe_expert_step_ns": 1 if dense_ffn else expert_step,
            "kv_bytes_per_layer": int(kv_bytes),
            "new_kv_bytes_per_layer": int(new_kv),
            "attention_weight_bytes": int(attn_bytes),
            "attn_type": layer.attn_type,
        }
    return layers


COMPUTE_DTYPE_MULT = {
    "h20": {"BF16": 1.0, "FP8": 2.0, "FP4": 2.0},
    "b200": {"BF16": 1.0, "FP8": 2.0, "FP4": 4.0},
}


def hardware_block(gpu: str, hbm_bytes_per_second=None,
                   provenance=None, compute_dtype: str = "BF16") -> dict:
    profile = GPU_PROFILES[gpu]
    cdtype = str(compute_dtype or "BF16").upper()
    mult = COMPUTE_DTYPE_MULT.get(gpu, {}).get(cdtype, 1.0)
    peak_flops = profile["peak_bfloat16_flops"] * mult
    block = {
        "gpu": gpu,
        "compute_dtype": cdtype,
        "peak_bfloat16_flops": peak_flops,
        "hbm_bytes_per_second": (
            hbm_bytes_per_second
            if hbm_bytes_per_second is not None
            else profile["hbm_bytes_per_second"]
        ),
        "efficiency": COMPUTE_EFFICIENCY,
        "provenance": provenance or profile["provenance"],
    }
    if "die_count" in profile:
        # B200 keeps the die-level compute model explicit in the profile.
        block["compute_unit"] = "die"
        block["die_count"] = profile["die_count"]
        block["peak_bfloat16_flops_per_die"] = (
            profile["peak_bfloat16_flops_per_die"] * mult
        )
    return block


def compute_ns(flops: float, hardware: dict) -> int:
    """Pure-compute roofline.

    Memory time is produced by the op-level dataflow model or by `step_ns` on
    the layer-granular path, so including it here as well would double-bill the
    same bytes.
    """
    compute_time = (
        flops / (hardware["peak_bfloat16_flops"] * hardware["efficiency"]) * 1e9
    )
    return max(1, int(math.ceil(compute_time)))


def step_ns(flops: float, bytes_moved: float, hardware: dict) -> int:
    """Per-op time as the layer-granular (non-dataflow) path books it.

    Folds the HBM read time of the op's inputs into the compute roofline; this
    is the only memory lower bound the legacy workload tree carries. With a
    dataflow manifest the same reads are billed by MemoryRouter, so
    `generate_dataflow.py` rewrites these rows back to the pure compute value.
    """
    pure = compute_ns(flops, hardware)
    bandwidth = hardware.get("hbm_bytes_per_second") or 0.0
    if bandwidth <= 0.0:
        return pure
    memory_ns = bytes_moved / bandwidth * 1e9
    return max(1, int(math.ceil(max(pure, memory_ns))))


def kv_shape(config, tp: int):
    """KV width per rank (elements per token per layer, one of K/V)."""
    if config.get("kv_lora_rank"):
        mla_dim = int(config["kv_lora_rank"]) + int(config.get("qk_rope_head_dim", 0))
        return max(1, mla_dim // 2)
    head_dim = config.get("head_dim",
                          config["hidden_size"] // config["num_attention_heads"])
    kv_dim = config["num_key_value_heads"] * head_dim
    return max(1, kv_dim // max(1, tp))


def decode_kv_len() -> int:
    """Mean KV length seen by a decode step.

    The KV cache grows by one token per step, so a step at index i attends to
    `prompt + i` keys. A single pass cannot express that ramp, so the roofline
    and the dataflow manifest both use the mid-request mean. The error is
    bounded by decode_steps/2 out of prompt + decode_steps keys.
    """
    return PROMPT_TOKENS + decode_steps() // 2


@dataclass(frozen=True)
class RequestShape:
    """One request's execution shape.

    For prefill, ``prompt_tokens`` is the logical P and ``cached_tokens`` is
    reused prefix C; only P-C tokens are computed. For decode, prompt_tokens is
    the KV context seen at this step and cached_tokens must stay zero.
    """

    prompt_tokens: int
    decode_tokens: int = 0
    cached_tokens: int = 0

    def __post_init__(self):
        if int(self.prompt_tokens) < 1:
            raise ValueError("prompt_tokens must be >= 1")
        if int(self.decode_tokens) < 0:
            raise ValueError("decode_tokens must be >= 0")
        if int(self.cached_tokens) < 0:
            raise ValueError("cached_tokens must be >= 0")
        if int(self.cached_tokens) >= int(self.prompt_tokens):
            raise ValueError(
                "cached_tokens must be < prompt_tokens; full-prefix hits need "
                "an explicit last-token/logits contract"
            )


def normalise_requests(requests, phase):
    """Validate and coerce request dictionaries into RequestShape objects."""
    normalised = []
    for index, request in enumerate(requests):
        if isinstance(request, RequestShape):
            shape = request
        elif isinstance(request, dict):
            shape = RequestShape(
                prompt_tokens=int(request["prompt_tokens"]),
                decode_tokens=int(request.get("decode_tokens") or 0),
                cached_tokens=int(request.get("cached_tokens") or 0),
            )
        else:
            raise TypeError("request %d is not a RequestShape/dict" % index)
        if phase == "decode" and shape.cached_tokens:
            raise ValueError("decode requests cannot carry cached_tokens")
        normalised.append(shape)
    if not normalised:
        raise ValueError("request batch must not be empty")
    return normalised


def homogeneous_requests(batch, prompt_tokens, phase, decode_tokens=0,
                         cached_tokens=0):
    """Legacy uniform-batch constructor for regression and D1 callers."""
    prompt = int(prompt_tokens)
    return [
        RequestShape(
            prompt_tokens=prompt,
            decode_tokens=int(decode_tokens) if phase == "prefill" else 1,
            cached_tokens=int(cached_tokens),
        )
        for _ in range(int(batch))
    ]


def decode_segments(requests):
    """Split ragged decode lengths into constant-active-set intervals.

    Each returned segment is a separate static SimAI phase. This is an offline
    serialized service-time model: it preserves token accounting and correct
    active batch/KV shape, but it does not claim cross-segment network-state
    continuity.
    """
    requests = normalise_requests(requests, "prefill")
    requests = [request for request in requests if request.decode_tokens > 0]
    if not requests:
        return []
    boundaries = sorted({0, *(request.decode_tokens for request in requests)})
    segments = []
    for start, end in zip(boundaries, boundaries[1:]):
        steps = end - start
        if steps <= 0:
            continue
        active = [
            request for request in requests if request.decode_tokens > start
        ]
        shapes = []
        for request in active:
            midpoint = request.prompt_tokens + start + (steps - 1) / 2.0
            shapes.append(
                RequestShape(
                    prompt_tokens=max(1, int(round(midpoint))),
                    decode_tokens=1,
                    cached_tokens=0,
                )
            )
        segments.append({
            "step_start": start,
            "steps": steps,
            "requests": active,
            "shapes": shapes,
            "active": len(active),
        })
    return segments


def _batch_work(requests, phase, hidden, tp):
    """Return processed tokens, context sum and attention FLOPs.

    With no prefix cache the legacy rectangular prefill approximation is kept
    byte-for-byte: ``4 * sum(P_i**2) * hidden / tp``. That compatibility is
    required for h=0 workload hashes. Cached prefill uses the causal positions
    of the uncached suffix, because replacing the whole context by Q would
    under-count attention by roughly P/Q.
    """
    if phase == "decode":
        processed = len(requests)
        context = sum(request.prompt_tokens for request in requests)
        attention = 4.0 * context * hidden / tp
        return processed, context, attention

    processed = sum(
        request.prompt_tokens - request.cached_tokens for request in requests
    )
    context = sum(request.prompt_tokens for request in requests)
    if any(request.cached_tokens for request in requests):
        attention = 0.0
        for request in requests:
            cached = request.cached_tokens
            query = request.prompt_tokens - cached
            attention += 4.0 * (
                query * cached + query * (query + 1) / 2.0
            ) * hidden / tp
    else:
        attention = 4.0 * sum(
            request.prompt_tokens ** 2 for request in requests
        ) * hidden / tp
    return processed, context, attention


def _profile_envelope(requests, phase, processed, context, family, tp, ep=None):
    """Common metadata attached to batch profiles."""
    envelope = {
        "method": "dataflow_op_cost_model",
        "phase": phase,
        "batch": len(requests),
        "tokens": int(processed),
        "tp": int(tp),
        "kv_seq_len": context / len(requests),
        "kv_seq_len_sum": int(context),
        "request_shapes": [
            {
                "prompt_tokens": request.prompt_tokens,
                "decode_tokens": request.decode_tokens,
                "cached_tokens": request.cached_tokens,
            }
            for request in requests
        ],
        "effective_tokens": int(processed),
        "context_tokens": int(context),
        "model_family": family,
    }
    if ep is not None:
        envelope["ep"] = int(ep)
    return envelope


def dense_batch_profile(config, tp, requests, phase, hardware):
    """Dense roofline for an explicit, possibly ragged request batch."""
    requests = normalise_requests(requests, phase)
    processed, context, attention_flops = _batch_work(
        requests, phase, config["hidden_size"], tp
    )
    params = dense_layer_params(config)
    flops_per_rank = 2.0 * processed * params / tp
    weight_bytes = params * dtype_bytes(config) / tp
    kv_bytes = 2.0 * context * kv_shape(config, tp) * dtype_bytes(config)
    layer_pure = compute_ns(flops_per_rank + attention_flops, hardware)
    layer_step = step_ns(
        flops_per_rank + attention_flops,
        weight_bytes + kv_bytes,
        hardware,
    )
    profile = _profile_envelope(
        requests, phase, processed, context, "dense", tp
    )
    profile.update({
        "hardware": dict(hardware),
        "attention_flops": float(attention_flops),
        "kv_bytes_per_layer": int(kv_bytes),
        "new_kv_bytes_per_layer": int(
            2.0 * processed * kv_shape(config, tp) * dtype_bytes(config)
        ),
        "weight_bytes_per_layer": int(weight_bytes),
        "memory_billing": "tensor_table_memory_router",
        "layers": {
            str(layer): {
                "attention_compute_ns": layer_pure,
                "attention_step_ns": layer_step,
                "moe_route_compute_ns": 0,
                "moe_route_step_ns": 0,
                "moe_expert_compute_ns": 0,
                "moe_expert_step_ns": 0,
            }
            for layer in range(config["num_hidden_layers"])
        },
    })
    return profile


def moe_batch_profile(config, tp, ep, requests, phase, hardware):
    """MoE roofline for an explicit, possibly ragged request batch."""
    requests = normalise_requests(requests, phase)
    processed, context, attention_flops = _batch_work(
        requests, phase, config["hidden_size"], tp
    )
    hidden = config["hidden_size"]
    attention_params = moe_attention_params(config)
    expert_params = moe_expert_params(config)
    experts = config.get("num_experts") or config.get("num_routed_experts") or config.get("n_routed_experts")
    if not experts:
        raise KeyError("num_experts / num_routed_experts missing in model config")
    top_k = config.get("num_experts_per_tok", TOP_K)
    attention_bytes = attention_params * dtype_bytes(config) / tp
    attention_terms = (
        2.0 * processed * attention_params / tp
        + attention_flops
    )
    kv_bytes = 2.0 * context * kv_shape(config, tp) * dtype_bytes(config)
    attention_ns = compute_ns(attention_terms, hardware)
    attention_step = step_ns(
        attention_terms,
        attention_bytes + kv_bytes,
        hardware,
    )
    route_flops = 2.0 * processed * hidden * experts / tp
    route_bytes = hidden * experts * dtype_bytes(config) / tp
    route_ns = compute_ns(route_flops, hardware)
    route_step = step_ns(route_flops, route_bytes, hardware)
    expert_flops = 2.0 * processed * top_k * expert_params / ep
    local_experts = max(1, experts // ep)
    touched = activated_local_experts(processed, experts, top_k, local_experts)
    expert_bytes = touched * expert_params * dtype_bytes(config) / tp
    expert_ns = compute_ns(expert_flops, hardware)
    expert_step = step_ns(expert_flops, expert_bytes, hardware)
    profile = _profile_envelope(
        requests, phase, processed, context, "moe", tp, ep=ep
    )
    hetero_layers = _heterogeneous_layers(
        config, tp, ep, processed, PROMPT_TOKENS if phase == "prefill" else 1,
        context, requests, phase, hardware,
    )
    profile.update({
        "hardware": dict(hardware),
        "attention_flops": float(attention_flops),
        "kv_bytes_per_layer": int(kv_bytes),
        "new_kv_bytes_per_layer": int(
            2.0 * processed * kv_shape(config, tp) * dtype_bytes(config)
        ),
        "weight_bytes_per_layer": int(
            attention_bytes + touched * expert_params * dtype_bytes(config) / tp
        ),
        # Additive per-op split of `weight_bytes_per_layer`. The request-DAG
        # engine books memory service time per op (attention/route/expert), so
        # it needs the three shares separately; consumers of the aggregate key
        # are unaffected.
        "attention_weight_bytes_per_layer": int(attention_bytes),
        "expert_weight_bytes_per_layer": int(
            touched * expert_params * dtype_bytes(config) / tp
        ),
        "route_bytes_per_layer": int(route_bytes),
        "memory_billing": "tensor_table_memory_router",
        # The expert term is a flops/bandwidth roofline, not a measured
        # grouped-GEMM kernel.  Recorded so no run can claim an overall
        # VALIDATED result on a linear compute model.
        "expert_compute_source": "ROOFLINE_LINEAR",
        "layers": hetero_layers if hetero_layers is not None else {
            str(layer): {
                "attention_compute_ns": attention_ns,
                "attention_step_ns": attention_step,
                "moe_route_compute_ns": route_ns,
                "moe_route_step_ns": route_step,
                "moe_expert_compute_ns": expert_ns,
                "moe_expert_step_ns": expert_step,
            }
            for layer in range(config["num_hidden_layers"])
        },
    })
    return profile


def activated_local_experts(tokens: int, experts: int, top_k: int,
                            local_experts: int) -> float:
    """Expected number of local experts a batch of tokens touches.

    Each token routes to `top_k` of `experts`; the chance a given expert is
    never picked is (1 - top_k/experts)^tokens, so the expected touched count
    is local * (1 - that). For one decode token this reduces to top_k * local /
    experts; for a full prefill batch it saturates at `local_experts`.
    """
    if experts <= 0 or local_experts <= 0:
        return 0.0
    miss = max(0.0, 1.0 - float(top_k) / float(experts))
    return local_experts * (1.0 - miss ** max(1, tokens))


def dense_profile(config, tp: int, batch: int, phase: str,
                  hardware: dict) -> dict:
    tokens = batch * (PROMPT_TOKENS if phase == "prefill" else 1)
    kv_len = PROMPT_TOKENS if phase == "prefill" else decode_kv_len()
    query_tokens = PROMPT_TOKENS if phase == "prefill" else 1
    params = dense_layer_params(config)
    flops_per_rank = 2.0 * tokens * params / tp
    attention_flops = (
        4.0 * batch * query_tokens * kv_len * config["hidden_size"] / tp
    )
    weight_bytes = params * dtype_bytes(config) / tp
    # K and V are read once per step: 2 tensors x kv_len x kv_width.
    kv_bytes = 2.0 * batch * kv_len * kv_shape(config, tp) * dtype_bytes(config)
    layer_pure = compute_ns(flops_per_rank + attention_flops, hardware)
    layer_step = step_ns(flops_per_rank + attention_flops,
                         weight_bytes + kv_bytes, hardware)
    return {
        "method": "dataflow_op_cost_model",
        "hardware": dict(hardware),
        "phase": phase,
        "batch": batch,
        "tokens": tokens,
        "tp": tp,
        "kv_seq_len": kv_len,
        "kv_bytes_per_layer": int(kv_bytes),
        "weight_bytes_per_layer": int(weight_bytes),
        "memory_billing": "tensor_table_memory_router",
        "layers": {
            str(layer): {
                "attention_compute_ns": layer_pure,
                "attention_step_ns": layer_step,
                "moe_route_compute_ns": 0,
                "moe_route_step_ns": 0,
                "moe_expert_compute_ns": 0,
                "moe_expert_step_ns": 0,
            }
            for layer in range(config["num_hidden_layers"])
        },
    }


def moe_profile(config, tp: int, ep: int, batch: int, phase: str,
                hardware: dict) -> dict:
    tokens = batch * (PROMPT_TOKENS if phase == "prefill" else 1)
    kv_len = PROMPT_TOKENS if phase == "prefill" else decode_kv_len()
    query_tokens = PROMPT_TOKENS if phase == "prefill" else 1
    hidden = config["hidden_size"]
    attention_params = moe_attention_params(config)
    expert_params = moe_expert_params(config)
    experts = config.get("num_experts") or config.get("num_routed_experts") or config.get("n_routed_experts")
    if not experts:
        raise KeyError("num_experts / num_routed_experts missing in model config")
    top_k = config.get("num_experts_per_tok", TOP_K)
    attention_bytes = attention_params * dtype_bytes(config) / tp
    attention_flops = (
        2.0 * tokens * attention_params / tp
        + 4.0 * batch * query_tokens * kv_len * hidden / tp
    )
    # K and V are read once per step: 2 tensors x kv_len x kv_width.
    kv_bytes = 2.0 * batch * kv_len * kv_shape(config, tp) * dtype_bytes(config)
    attention_ns = compute_ns(attention_flops, hardware)
    attention_step = step_ns(attention_flops, attention_bytes + kv_bytes,
                             hardware)
    route_flops = 2.0 * tokens * hidden * experts / tp
    route_bytes = hidden * experts * dtype_bytes(config) / tp
    route_ns = compute_ns(route_flops, hardware)
    route_step = step_ns(route_flops, route_bytes, hardware)
    expert_flops = 2.0 * tokens * top_k * expert_params / ep
    local_experts = max(1, experts // ep)
    # Only the experts the batch actually activates stream out of memory. The
    # old `local_experts` term charged every resident expert per op, which
    # over-counts a single-token decode step by experts/top_k (16x here).
    touched = activated_local_experts(tokens, experts, top_k, local_experts)
    expert_bytes = touched * expert_params * dtype_bytes(config) / tp
    expert_ns = compute_ns(expert_flops, hardware)
    expert_step = step_ns(expert_flops, expert_bytes, hardware)
    hetero_layers = _heterogeneous_layers(
        config, tp, ep, tokens, query_tokens, batch * kv_len,
        batch, phase, hardware,
    )
    return {
        "method": "dataflow_op_cost_model",
        "hardware": dict(hardware),
        "phase": phase,
        "batch": batch,
        "tokens": tokens,
        "tp": tp,
        "ep": ep,
        "kv_seq_len": kv_len,
        "kv_bytes_per_layer": int(kv_bytes),
        "weight_bytes_per_layer": int(
            attention_bytes + touched * expert_params * dtype_bytes(config) / tp
        ),
        "memory_billing": "tensor_table_memory_router",
        "expert_compute_source": "ROOFLINE_LINEAR",
        "layers": hetero_layers if hetero_layers is not None else {
            str(layer): {
                "attention_compute_ns": attention_ns,
                "attention_step_ns": attention_step,
                "moe_route_compute_ns": route_ns,
                "moe_route_step_ns": route_step,
                "moe_expert_compute_ns": expert_ns,
                "moe_expert_step_ns": expert_step,
            }
            for layer in range(config["num_hidden_layers"])
        },
    }


def moe_validation_summary(comm_profile, compute_profile, *, routing,
                          workload_version):
    """Honest per-row validation status for one MoE workload.

    A green network profile cannot make the whole model validated: the expert
    term is still a linear roofline until a grouped-GEMM kernel is measured.
    """

    reasons = []
    network = comm_profile.get("status", "NOT_VALIDATED")
    transport = comm_profile.get("transport") or {}
    if int(workload_version) < 2:
        reasons.append("LEGACY_WORKLOAD_V1")
    if network != "VALIDATED":
        reasons.append("COMM_PROFILE_NOT_VALIDATED")
    elif transport.get("per_flow_override") is not True:
        reasons.append("PER_FLOW_TRANSPORT_NOT_MEASURED")
    compute_source = compute_profile.get(
        "expert_compute_source", "UNKNOWN"
    )
    if compute_source != "MEASURED_GROUPED_GEMM":
        reasons.append("EXPERT_COMPUTE_LINEAR_ONLY")
    if str(routing).startswith("zipf"):
        reasons.append("ROUTING_SKEW_MODELLED_NOT_VALIDATED")
    return {
        "network_status": network,
        "transport_mode": transport.get("mode"),
        "channel_mapping": transport.get("channel_mapping"),
        "compute_source": compute_source,
        "overall": "VALIDATED" if not reasons else "NOT_VALIDATED",
        "reasons": reasons,
    }


def stage_sizes_from_mapping(mapping_path: Path, pp: int) -> list:
    mappings = json.loads(mapping_path.read_text())
    counts = [0] * pp
    for mapping in mappings:
        stage = mapping["pp_stage"]
        counts[stage] = len(mapping["layer_ids"])
    if sum(counts) == 0:
        raise RuntimeError(f"empty stage mapping: {mapping_path}")
    return counts


def decode_steps() -> int:
    """Number of decode steps (passes) for the decode phase.

    Must stay consistent with `DECODE_TOKENS`: replaying more steps than the
    request has would over-count its decode time, so a larger `--decode-steps`
    is rejected instead of silently producing an apples-to-oranges workload.
    """
    steps = DECODE_TOKENS if DECODE_STEPS is None else DECODE_STEPS
    steps = max(1, int(steps))
    if DECODE_STEPS is not None and steps > int(DECODE_TOKENS):
        raise SystemExit(
            "decode_steps (%d) exceeds decode_tokens (%d): the decode workload "
            "would replay more steps than the request has"
            % (steps, DECODE_TOKENS)
        )
    return steps


def layer_time(data: dict, key: str) -> int:
    """Layer-granular per-op time: the step value, which always exists and
    carries the folded weight/KV read."""
    step_key = key.replace("_compute_ns", "_step_ns")
    return int(data.get(step_key, data[key]))


def assert_profile_tokens(profile: dict) -> None:
    """Fail closed when a batch profile's token count drifts from its shapes.

    ``write_workload`` derives the TP message size from ``profile["tokens"]``,
    so a profile whose envelope disagrees with its own request list would emit
    flows that are silently too small (batch=1 sized) or too large. Decode
    counts every resident sequence, prefill counts only uncached tokens.
    Profiles built by hand (no ``request_shapes``) are left alone: they have no
    second source of truth to compare against.
    """
    phase = profile.get("phase")
    shapes = profile.get("request_shapes") or []
    if not shapes:
        return
    if phase == "decode":
        expected = len(shapes)
    elif phase == "prefill":
        expected = sum(
            int(shape["prompt_tokens"]) - int(shape.get("cached_tokens") or 0)
            for shape in shapes
        )
    else:
        return
    if expected < 1:
        raise ValueError("profile %s has no processed tokens" % phase)
    if int(profile["tokens"]) != expected:
        raise ValueError(
            "profile tokens %d != %d implied by %d %s shapes"
            % (profile["tokens"], expected, len(shapes), phase)
        )


def write_workload(path: Path, model_family: str, profile: dict,
                   tp: int, ep: int, pp: int, world: int,
                   stage_sizes: list, ep_matrix_dir: Path,
                   pp_comm_bytes: int, hidden: int, passes: int = 1,
                   moe_workload_version: int = 1,
                   metadata_bytes: int = 0,
                   metadata_prepare_ns: int = 0,
                   metadata_sync_ns: int = 0,
                   metadata_d2h_ns: int = 0,
                   rank_compute_dir: Path = None,
                   comm_profile_path: Path = None) -> list:
    assert_profile_tokens(profile)
    if moe_workload_version not in (1, 2):
        raise ValueError("moe_workload_version must be 1 or 2")
    lines = []
    layer_profiles = profile["layers"]
    ep_lines = {}
    layout = []
    # A one-member group has no collective to issue: SimCCL builds no comm for
    # it and dereferences a null comm if a ring/AllToAll is requested anyway.
    # Single-card replicas (tp=1 / ep=1) must therefore emit ComType::None.
    tp_comm = "ALLREDUCE" if tp > 1 else "NONE"
    ep_comm = "ALLTOALL_EP" if ep > 1 else "NONE"
    if model_family == "dense":
        for layer_id in range(len(layer_profiles)):
            data = layer_profiles[str(layer_id)]
            compute = layer_time(data, "attention_compute_ns")
            tp_bytes = 2 * profile["tokens"] * hidden if tp > 1 else 0
            lines.append(
                f"layer_{layer_id} {layer_id} {compute} {tp_comm} "
                f"{tp_bytes} 0 NONE 0 0 NONE 0 1"
            )
    else:
        for layer_id in range(len(layer_profiles)):
            data = layer_profiles[str(layer_id)]
            tp_bytes = 2 * profile["tokens"] * hidden if tp > 1 else 0
            attention_index = len(lines)
            attention_op = {
                "op_id": "attention",
                "layer_id": layer_id,
                "row_index": attention_index,
                "semantic_kind": "attention",
                "route_id": None,
            }
            lines.append(
                f"attention_{layer_id} {layer_id} "
                f"{layer_time(data, 'attention_compute_ns')} {tp_comm} {tp_bytes} "
                f"0 NONE 0 0 NONE 0 1"
            )
            if moe_workload_version == 1:
                route_index = len(lines)
                lines.append(
                    f"moe_route_{layer_id} -2 "
                    f"{layer_time(data, 'moe_route_compute_ns')} "
                    f"{ep_comm} 0 0 NONE 0 0 NONE 0 1"
                )
                expert_index = len(lines)
                lines.append(
                    f"moe_expert_{layer_id} -2 "
                    f"{layer_time(data, 'moe_expert_compute_ns')} "
                    f"{ep_comm} 0 0 NONE 0 0 NONE 0 1"
                )
                ep_lines[layer_id] = (route_index, expert_index, attention_index)
                layout.append({
                    "layer_id": layer_id,
                    "attention": attention_op,
                    "route": {
                        "op_id": "moe_route",
                        "layer_id": layer_id,
                        "row_index": route_index,
                        "semantic_kind": "route_and_dispatch",
                        "route_id": None,
                    },
                    "dispatch": {
                        "op_id": "moe_route",
                        "layer_id": layer_id,
                        "row_index": route_index,
                        "semantic_kind": "dispatch",
                        "route_id": layer_id,
                    },
                    "combine": {
                        "op_id": "moe_expert",
                        "layer_id": layer_id,
                        "row_index": expert_index,
                        "semantic_kind": "combine",
                        "route_id": layer_id,
                    },
                })
            else:
                metadata_line = "ALLGATHER_EP" if ep > 1 else "NONE"
                metadata_size = int(metadata_bytes) if ep > 1 else 0
                route_index = len(lines)
                route_compute = (
                    int(layer_time(data, "moe_route_compute_ns"))
                    + int(metadata_prepare_ns)
                )
                lines.append(
                    f"moe_route_{layer_id} -2 {route_compute} "
                    f"{metadata_line} {metadata_size} "
                    f"0 NONE 0 0 NONE 0 1"
                )
                dispatch_index = len(lines)
                dispatch_comm = "ALLTOALLV_EP" if ep > 1 else "NONE"
                lines.append(
                    f"moe_dispatch_{layer_id} -2 "
                    f"{int(metadata_sync_ns) + int(metadata_d2h_ns)} "
                    f"{dispatch_comm} 0 0 NONE 0 0 NONE 0 1"
                )
                expert_index = len(lines)
                lines.append(
                    f"moe_expert_{layer_id} -2 "
                    f"{layer_time(data, 'moe_expert_compute_ns')} "
                    f"{dispatch_comm} 0 0 NONE 0 0 NONE 0 1"
                )
                ep_lines[layer_id] = (
                    dispatch_index, expert_index, attention_index
                )
                layout.append({
                    "layer_id": layer_id,
                    "attention": attention_op,
                    "route": {
                        "op_id": "moe_route",
                        "layer_id": layer_id,
                        "row_index": route_index,
                        "semantic_kind": "metadata_allgather",
                        "route_id": layer_id,
                    },
                    "dispatch": {
                        "op_id": "moe_dispatch",
                        "layer_id": layer_id,
                        "row_index": dispatch_index,
                        "semantic_kind": "dispatch_sync_alltoallv",
                        "route_id": layer_id,
                    },
                    "combine": {
                        "op_id": "moe_expert",
                        "layer_id": layer_id,
                        "row_index": expert_index,
                        "semantic_kind": "expert_combine_alltoallv",
                        "route_id": layer_id,
                    },
                })
    header = (
        "DISTRIBUTED_INFERENCE "
        f"model_parallel_NPU_group: {tp} ep: {ep} pp: {pp} "
        f"all_gpus: {world} mode: 1 vpp: 1 ga: 1 "
        "checkpoints: 0 checkpoint_initiates: 0 passes: "
        f"{int(passes)} "
        f"pp_comm: {pp_comm_bytes} "
        f"stage_sizes: {','.join(str(value) for value in stage_sizes)} "
        f"moe_workload_version: {int(moe_workload_version)}"
    )
    if model_family == "moe":
        header += f" ep_matrix_dir: {ep_matrix_dir}"
        if moe_workload_version == 2 and rank_compute_dir is not None:
            header += f" rank_compute_dir: {rank_compute_dir}"
        if moe_workload_version == 2 and comm_profile_path is not None:
            header += f" moe_comm_profile: {comm_profile_path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + str(len(lines)) + "\n" + "\n".join(lines) + "\n")
    return [ep_lines, lines, layout]


def routing_selection(trace_path: Path, phase: str, batch: int,
                      tokens: int = None) -> np.ndarray:
    data = np.load(trace_path)
    selection = data["selection"]
    if tokens is None:
        tokens = batch * (PROMPT_TOKENS if phase == "prefill" else 1)
    if tokens < selection.shape[1]:
        return selection[:, :tokens, :]
    return selection


def write_ep_matrices(directory: Path, selection: np.ndarray, ep: int,
                      tp: int, world: int, ep_lines: dict,
                      activation_bytes: int, token_count: int = None,
                      combine_transpose: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tokens = int(token_count or selection.shape[1])
    idx = np.arange(tokens) % selection.shape[1]
    source_ep = np.arange(tokens, dtype=np.int64) % ep
    layer_counts = []
    for layer in range(selection.shape[0]):
        owners = selection[layer][idx].astype(np.int64) % ep
        flat = (
            np.repeat(source_ep[:, None], owners.shape[1], axis=1) * ep
            + owners
        )
        layer_counts.append(
            np.bincount(flat.ravel(), minlength=ep * ep).reshape(ep, ep)
        )
    for rank in range(world):
        ep_rank = rank // tp
        tp_rank = rank % tp
        rows = []
        for layer in range(selection.shape[0]):
            counts = layer_counts[layer]
            route_index, expert_index, _ = ep_lines[layer]
            for op, line_index in ((0, route_index), (1, expert_index)):
                matrix = counts.T if combine_transpose and op == 1 else counts
                for peer_ep in range(ep):
                    peer_rank = peer_ep * tp + tp_rank
                    send = int(matrix[ep_rank, peer_ep]) * activation_bytes
                    recv = int(matrix[peer_ep, ep_rank]) * activation_bytes
                    rows.append(
                        f"{line_index},{op},{peer_rank},{send},{recv}\n"
                    )
        (directory / f"rank_{rank}.csv").write_text("".join(rows))
    # The v1 sidecar is an EP x EP byte count without expert identities: it can
    # drive network bytes but cannot prove which experts ran or how skewed the
    # compute was. Label it so no consumer mistakes it for a route plan.
    (directory / "sidecar_status.json").write_text(
        json.dumps({
            "schema_version": 1,
            "status": "LEGACY_NETWORK_ONLY",
            "reason": "EP x EP counts without expert IDs; no route or rank "
                      "compute evidence",
        }, sort_keys=True) + "\n"
    )


def write_rank_compute_v2(directory: Path, plan, config, tp: int, ep: int,
                          layers: list, hardware: dict,
                          passes: int, mapping=None) -> None:
    """Write expert service time derived from this rank's routed tokens."""

    directory.mkdir(parents=True, exist_ok=True)
    expert_params = moe_expert_params(config)
    data_bytes = dtype_bytes(config)
    world = len(mapping) if mapping is not None else plan.world
    rows_by_rank = {rank: [] for rank in range(world)}
    # Decode steps currently reuse the same routing selection.  Emit one
    # override row that applies to every pass (the C++ loader rejects values
    # that would differ across passes).
    for layer, layout in enumerate(layers):
        routing = plan.layer(layer)
        expert_row = int(layout["combine"]["row_index"])
        for rank in range(world):
            if mapping is not None and layer not in mapping[rank]["layer_ids"]:
                continue
            ep_rank = rank // tp % ep
            incoming = int(routing.incoming_tokens[ep_rank])
            touched = len(routing.touched_experts[ep_rank])
            flops = 2.0 * incoming * expert_params
            expert_bytes = touched * expert_params * data_bytes / tp
            compute_ns = max(1, int(math.ceil(step_ns(
                flops, expert_bytes, hardware
            ))))
            rows_by_rank[rank].append(
                f"0,{expert_row},FORWARD,{compute_ns},"
                f"MODELLED_LINEAR,route_layer_{layer}\n"
            )
    for rank, rows in rows_by_rank.items():
        (directory / f"rank_{rank}.compute.csv").write_text(
            "# schema_version 1\n" + "".join(rows)
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--manifest", default="configs/manifests/core_162.jsonl",
        help="base manifest the workload grid is built from; a relative path "
             "resolves under results/hbf. Pass "
             "configs/manifests/core_162_local.jsonl when the recorded absolute paths "
             "belong to another checkout",
    )
    parser.add_argument("--gpu", default=DEFAULT_GPU, choices=sorted(GPU_PROFILES),
                        help="compute SKU used by the roofline model")
    parser.add_argument("--compute-dtype", default="BF16", choices=("BF16", "FP8", "FP4"),
                        help="Tensor Core compute precision (scales B200 peak FLOPS: FP8=2x, FP4=4x)")
    parser.add_argument("--hbm-bytes-per-second", type=float, default=None,
                        help="override the stack-derived HBM bandwidth")
    parser.add_argument("--gpu-stack-sku", default=None,
                        help="stack sku from scripts/hbf/configs/gpu_stack_skus.json")
    parser.add_argument("--hbm-stacks", type=int, default=None,
                        help="HBM stacks per GPU used for the memory term")
    parser.add_argument("--hbm-usable-ratio", type=float, default=None,
                        help="override the usable/physical HBM capacity ratio")
    parser.add_argument("--decode-steps", type=int, default=None,
                        help="decode passes written into the decode workload "
                             "(one pass = one token step); default follows "
                             "DECODE_TOKENS. Per-step time barely depends on D "
                             "at fixed S, so a small D plus linear extrapolation "
                             "is cheaper than replaying all 512 steps")
    parser.add_argument(
        "--prompt-tokens", type=int, default=None,
        help="prompt length (tokens) the workload is generated for; default "
             "follows PROMPT_TOKENS. A non-default value changes the prefill "
             "bytes and the KV length, so it writes its own tree/manifest "
             "instead of overwriting the 2048-token artifacts",
    )
    parser.add_argument(
        "--prefix-hit", type=float, default=None,
        help="controlled prefill prefix-cache sensitivity: cached/P ratio; "
             "0 <= h < 1. h=0 keeps the legacy path and workload bytes.",
    )
    parser.add_argument(
        "--moe-workload-version", type=int, choices=(1, 2), default=1,
        help="1 keeps the legacy three-op MoE layout; 2 emits explicit "
             "metadata AllGather, dispatch sync and AllToAllV matrices",
    )
    parser.add_argument(
        "--moe-timing-profile", default=None,
        help="validated moe_communication.yaml used by v2 workloads",
    )
    parser.add_argument(
        "--moe-profile-mode", choices=("off", "required"), default="off",
        help="required fails unless the timing profile is VALIDATED",
    )
    args = parser.parse_args()
    if args.prefix_hit is not None and not 0.0 <= args.prefix_hit < 1.0:
        parser.error("--prefix-hit must satisfy 0 <= h < 1")
    global DECODE_STEPS, PROMPT_TOKENS
    DECODE_STEPS = args.decode_steps
    # `PROMPT_TOKENS` starts at the module default; any other value moves the
    # prefill bytes and the KV length, so the artifacts need their own tree.
    default_prompt_tokens = PROMPT_TOKENS
    if args.prompt_tokens is not None:
        if args.prompt_tokens < 1:
            parser.error("--prompt-tokens must be >= 1")
        PROMPT_TOKENS = int(args.prompt_tokens)
    stack_sku = args.gpu_stack_sku or GPU_PROFILES[args.gpu].get("stack_sku")
    stack_profile = None
    if args.hbm_bytes_per_second is not None:
        hbm_bytes_per_second = args.hbm_bytes_per_second
        hbm_provenance = "EXPLICIT_OVERRIDE"
    elif stack_sku:
        stack_profile = stack_model.hbm_stack_profile(
            stack_sku, args.hbm_stacks, args.hbm_usable_ratio
        )
        hbm_bytes_per_second = stack_profile["hbm_bandwidth_Bps"]
        hbm_provenance = stack_profile["provenance"]
    else:
        hbm_bytes_per_second = None
        hbm_provenance = None
    hardware = hardware_block(
        args.gpu, hbm_bytes_per_second, hbm_provenance,
        compute_dtype=args.compute_dtype,
    )
    suffix = "" if args.gpu == DEFAULT_GPU else f"_{args.gpu}"
    if (
        args.hbm_bytes_per_second is not None
        and args.hbm_bytes_per_second
        != GPU_PROFILES[args.gpu]["hbm_bytes_per_second"]
    ):
        suffix += "_hbm%dGBps" % int(round(args.hbm_bytes_per_second / 1e9))
    if (
        stack_profile is not None
        and stack_profile["hbm_stacks_per_gpu"] != stack_profile["stacks_per_gpu"]
    ):
        suffix += "_hbm%dof%d" % (
            stack_profile["hbm_stacks_per_gpu"], stack_profile["stacks_per_gpu"]
        )
    if args.gpu_stack_sku and args.gpu_stack_sku != GPU_PROFILES[args.gpu].get(
        "stack_sku"
    ):
        suffix += "_" + args.gpu_stack_sku
    # A reduced pass count produces different workloads and a different KV
    # length, so it gets its own tree/manifest/profile instead of overwriting
    # the full 512-step artifacts (cheap regression runs use this).
    if DECODE_STEPS is not None and decode_steps() != int(DECODE_TOKENS):
        suffix += "_d%d" % decode_steps()
    # Same reason as the decode-step suffix: a different prompt length writes
    # different weight/KV bytes, so it must not land on the 2048 tree.
    if PROMPT_TOKENS != default_prompt_tokens:
        suffix += "_p%d" % PROMPT_TOKENS
    if args.prefix_hit:
        suffix += "_prefixh%d" % int(round(args.prefix_hit * 10000))
    if args.moe_workload_version == 2:
        suffix += "_moev2"
    if args.moe_timing_profile:
        suffix += "_commprofile"
    repo = Path(args.repo_root).resolve()
    out = repo / "results" / "hbf"
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = out / manifest_path
    manifest = [
        json.loads(line)
        for line in manifest_path.read_text().splitlines()
        if line.strip()
    ]
    profiles_dir = out / "configs" / "compute_profiles"
    # Workloads embed compute_ns, so a non-default GPU profile must not
    # overwrite the H20 workload tree that the default manifest points at.
    workloads_dir = out / "configs" / "workloads" / ("core" + suffix)
    ep_dir = out / "configs" / "ep_matrices"
    executable_rows = []
    dataflow_rows = []
    profile_cache = {}
    groups = defaultdict(list)
    for row in manifest:
        groups[
            (
                row["topology"],
                row["model_family"],
                row["model"],
                row["workload"]["batch"],
                row["routing"]["type"],
            )
        ].append(row)

    for group_key, rows in groups.items():
        topo, family, model, batch, routing = group_key
        sample = rows[0]
        config = json.loads(Path(sample["model_config"]).read_text())
        hidden = config["hidden_size"]
        tp = sample["parallel"]["tp"]
        pp = sample["parallel"]["pp"]
        ep = sample["parallel"]["ep"]
        world = sample["world_size"]
        mapping = json.loads(Path(sample["rank_mapping"]).read_text())
        stage_sizes = stage_sizes_from_mapping(Path(sample["rank_mapping"]), pp)
        if family == "moe":
            if pp > 1 and args.moe_workload_version != 2:
                raise ValueError("MoE pipeline stages require workload v2")
            stage_sizes = [size * (4 if args.moe_workload_version == 2 else 3)
                           for size in stage_sizes]
        for phase in ("prefill", "decode"):
            prefix_active = (
                phase == "prefill"
                and args.prefix_hit is not None
                and args.prefix_hit > 0.0
            )
            profile_key = (model, phase, batch, tp, ep, prefix_active)
            if profile_key not in profile_cache:
                if prefix_active:
                    requests = homogeneous_requests(
                        batch, PROMPT_TOKENS, "prefill",
                        decode_tokens=DECODE_TOKENS,
                        cached_tokens=int(round(PROMPT_TOKENS * args.prefix_hit)),
                    )
                    if family == "dense":
                        profile = dense_batch_profile(
                            config, tp, requests, phase, hardware,
                        )
                    else:
                        profile = moe_batch_profile(
                            config, tp, ep, requests, phase, hardware,
                        )
                    profile["prefix_cache_mode"] = "scalar_hit"
                    profile["prefix_hit"] = args.prefix_hit
                elif family == "dense":
                    profile = dense_profile(config, tp, batch, phase, hardware)
                else:
                    profile = moe_profile(config, tp, ep, batch, phase, hardware)
                profile_path = profiles_dir / (
                    f"{model}_{phase}_b{batch}_tp{tp}"
                    + (f"_ep{ep}" if family == "moe" else "")
                    + suffix
                    + ".json"
                )
                profile_path.parent.mkdir(parents=True, exist_ok=True)
                profile_path.write_text(json.dumps(profile, indent=2) + "\n")
                profile_cache[profile_key] = (profile, profile_path)
            profile, profile_path = profile_cache[profile_key]
            case = (
                f"{topo}/{family}/{model}/b{batch}/"
                f"{routing}/{phase}"
            )
            workload_path = workloads_dir / f"{case}.txt"
            matrices = ep_dir / (case + suffix)
            rank_compute_dir = matrices / "rank_compute"
            metadata_profile = moe_comm_profile.load_profile(
                Path(args.moe_timing_profile) if args.moe_timing_profile else None,
                required=args.moe_profile_mode == "required",
                ep=ep,
            )
            metadata_bytes = (
                moe_comm_profile.profile_metadata_bytes(
                    (config.get("num_experts") or config.get("num_routed_experts") or config.get("n_routed_experts")), ep
                )
                if family == "moe" else 0
            )
            resolved_profile = None
            if (
                family == "moe"
                and args.moe_workload_version == 2
                and metadata_profile["status"] == "VALIDATED"
            ):
                resolved_profile = matrices / "moe_comm_profile.csv"
                moe_comm_profile.write_resolved_profile(
                    resolved_profile, metadata_profile, ep
                )
            pp_comm = (
                2 * profile["tokens"] * hidden if pp > 1 else 0
            )
            # One pass per decode step: without it the DAG runs a single token
            # step and the request's decode time never grows with D.
            passes = decode_steps() if phase == "decode" else 1
            extra = write_workload(
                workload_path, family, profile, tp, ep, pp,
                world, stage_sizes, matrices, pp_comm, hidden, passes=passes,
                moe_workload_version=args.moe_workload_version,
                metadata_bytes=metadata_bytes,
                metadata_prepare_ns=metadata_profile["metadata"]["prepare_ns"],
                metadata_sync_ns=metadata_profile["metadata"]["sync_ns"],
                metadata_d2h_ns=metadata_profile["metadata"].get("d2h_ns", 0),
                rank_compute_dir=(
                    rank_compute_dir if args.moe_workload_version == 2 else None
                ),
                comm_profile_path=resolved_profile,
            )
            if family == "moe":
                trace = Path(sample["routing"]["trace_path"])
                selection = routing_selection(
                    trace, phase, batch, tokens=profile["tokens"]
                )
                activation_bytes = hidden * 2 // tp
                if args.moe_workload_version == 2:
                    plan = moe_plan.build_route_plan(
                        selection, ep=ep, tp=tp,
                        num_experts=(config.get("num_experts") or config.get("num_routed_experts") or config.get("n_routed_experts")),
                        tokens=profile["tokens"],
                    )
                    moe_plan.write_route_plan(matrices / "route_plan", plan)
                    matrix_target = matrices if pp == 1 else matrices / "stage_template"
                    moe_plan.write_ep_matrices(
                        matrix_target, plan,
                        line_indices=[
                            extra[2][layer]["dispatch"]["row_index"]
                            for layer in range(len(profile["layers"]))
                        ],
                        op_indices=[0] * len(profile["layers"]),
                        activation_bytes=activation_bytes,
                        direction="C",
                    )
                    moe_plan.write_ep_matrices(
                        matrix_target, plan,
                        line_indices=[
                            extra[2][layer]["combine"]["row_index"]
                            for layer in range(len(profile["layers"]))
                        ],
                        op_indices=[1] * len(profile["layers"]),
                        activation_bytes=activation_bytes,
                        direction="CT",
                        append=True,
                    )
                    if pp > 1:
                        rows_by_op = {
                            op["row_index"]: layer
                            for layer, layout in enumerate(extra[2])
                            for op in (layout["dispatch"], layout["combine"])
                        }
                        for rank, entry in enumerate(mapping):
                            stage_base = entry["pp_stage"] * tp * ep
                            local_rank = rank - stage_base
                            layers = set(entry["layer_ids"])
                            source = matrix_target / f"rank_{local_rank}.csv"
                            matrix_rows = []
                            for line in source.read_text().splitlines():
                                index, op, peer, send, recv = line.split(",")
                                if rows_by_op[int(index)] in layers:
                                    matrix_rows.append(f"{index},{op},{stage_base + int(peer)},{send},{recv}\n")
                            (matrices / f"rank_{rank}.csv").write_text("".join(matrix_rows))
                    write_rank_compute_v2(
                        rank_compute_dir, plan, config, tp, ep, extra[2],
                        hardware, passes, mapping=mapping if pp > 1 else None,
                    )
                    # One hash-bound record of workload + route + profile for
                    # this run. The runner verifies it before simulating, so a
                    # re-generated route plan cannot be paired silently with a
                    # workload built from the old one.
                    workload_manifest = moe_workload_manifest.build_manifest(
                        generator="generate_core_workloads.py",
                        model_family=family,
                        phase=phase,
                        passes=passes,
                        world=world,
                        tp=tp,
                        ep=ep,
                        pp=pp,
                        workload=workload_path,
                        route_plan=matrices / "route_plan",
                        ep_matrix_dir=matrices,
                        rank_compute_dir=rank_compute_dir,
                        profile=metadata_profile,
                        ops=extra[2],
                    )
                    moe_workload_manifest.write_manifest(
                        matrices / moe_workload_manifest.MANIFEST_NAME,
                        workload_manifest,
                    )
                    moe_workload_manifest.write_manifest(
                        out / "configs" / "workload_model"
                        / (case.replace("/", "_") + suffix + ".json"),
                        workload_manifest,
                    )
                else:
                    write_ep_matrices(
                        matrices, selection, ep, tp, world,
                        extra[0], activation_bytes,
                        token_count=profile["tokens"],
                    )
            for row in rows:
                executable_rows.append(
                    {
                        "run_id": row["run_id"],
                        "phase": phase,
                        "workload": str(workload_path),
                        "ep_matrix_dir": str(matrices)
                        if family == "moe" else None,
                        "rank_compute_dir": (
                            str(rank_compute_dir)
                            if family == "moe" and args.moe_workload_version == 2
                            else None
                        ),
                        "route_plan_dir": (
                            str(matrices / "route_plan")
                            if family == "moe" and args.moe_workload_version == 2
                            else None
                        ),
                        "moe_workload_version": int(args.moe_workload_version),
                        "moe_op_layout": extra[2],
                        "moe_comm_profile": moe_comm_profile.profile_summary(
                            metadata_profile
                        ),
                        "moe_comm_profile_csv": (
                            str(resolved_profile) if resolved_profile else None
                        ),
                        "moe_guard_bound_ns": moe_comm_profile.guard_bound_ns(
                            metadata_profile
                        ),
                        "moe_validation": (
                            moe_validation_summary(
                                moe_comm_profile.profile_summary(metadata_profile),
                                profile,
                                routing=routing,
                                workload_version=args.moe_workload_version,
                            )
                            if family == "moe" else None
                        ),
                        "moe_workload_manifest": (
                            str(matrices / moe_workload_manifest.MANIFEST_NAME)
                            if family == "moe"
                            and args.moe_workload_version == 2 else None
                        ),
                        "moe_workload_manifest_sha256": (
                            moe_workload_manifest.file_sha256(
                                matrices / moe_workload_manifest.MANIFEST_NAME
                            )
                            if family == "moe"
                            and args.moe_workload_version == 2 else None
                        ),
                        "compute_profile": str(profile_path),
                        "compute_profile_sha256": sha256(profile_path),
                        "stage_sizes": stage_sizes,
                        # Passes baked into the workload; the runner asserts the
                        # recorded pass count matches on decode.
                        "passes": passes,
                        "decode_steps": passes if phase == "decode" else 0,
                        "decode_tokens": int(DECODE_TOKENS),
                        "effective_tokens": int(profile["tokens"]),
                        "cached_tokens": (
                            int(round(PROMPT_TOKENS * args.prefix_hit))
                            if prefix_active else 0
                        ),
                        "prefix_cache_mode": (
                            "scalar_hit" if prefix_active else "off"
                        ),
                        "decode_execution": (
                            "full_steps" if phase == "decode" else "not_applicable"
                        ),
                        # 0 = legacy layer-granular behaviour; the dataflow
                        # generator clones this manifest and sets it to 1.
                        "dataflow_schema": 0,
                        "branch": "legacy",
                        "high_fidelity": False,
                    }
                )
                if args.moe_workload_version == 2 and family == "moe":
                    enriched = dict(row)
                    exec_row = executable_rows[-1]
                    for key in (
                        "phase", "stage_sizes", "passes", "decode_steps",
                        "decode_tokens", "effective_tokens", "cached_tokens",
                        "prefix_cache_mode", "decode_execution",
                        "dataflow_schema", "ep_matrix_dir", "rank_compute_dir",
                        "route_plan_dir", "moe_workload_version",
                        "moe_op_layout", "moe_comm_profile",
                        "moe_comm_profile_csv", "moe_guard_bound_ns",
                        "moe_validation", "moe_workload_manifest",
                        "moe_workload_manifest_sha256",
                    ):
                        enriched[key] = exec_row.get(key)
                    enriched["exec_workload"] = exec_row["workload"]
                    dataflow_rows.append(enriched)
    manifest_name = (
        "core_162.executable.jsonl" if not suffix
        else f"core_162.executable{suffix}.jsonl"
    )
    (out / "configs/manifests" / manifest_name).write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in executable_rows) + "\n"
    )
    if dataflow_rows:
        dataflow_name = manifest_name.replace(".executable", ".dataflow")
        (out / "configs/manifests" / dataflow_name).write_text(
            "\n".join(
                json.dumps(row, sort_keys=True) for row in dataflow_rows
            ) + "\n"
        )
        print("dataflow manifest", dataflow_name)
    print("gpu", args.gpu,
          "peak_bfloat16_flops", hardware["peak_bfloat16_flops"],
          "hbm_bytes_per_second", hardware["hbm_bytes_per_second"])
    print("workloads", len(executable_rows))
    print("groups", len(groups), "profiles", len(profile_cache))
    print("manifest", manifest_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
