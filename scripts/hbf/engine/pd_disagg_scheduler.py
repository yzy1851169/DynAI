#!/usr/bin/env python3
"""End-to-end heterogeneous Prefill/Decode disaggregated continuous-batching scheduler.

Models a multi-instance P-pool (Prefill-only) coupled via an explicit P->D KV
transfer fabric (NVLink / dedicated RDMA / shared RDMA, sync or layerwise
pipelined) to a multi-instance D-pool (Decode-only) with KV-block accounting
and D->P admission backpressure.
"""
from __future__ import annotations

import sys as _sys
import pathlib as _pathlib

_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from typing import Any, Dict, List, Optional, Tuple

from vllm_cb_scheduler import (
    _call_pass_duration,
    _interp_prefill_pass,
    _parse_prefix_fields,
    blocks_for_tokens,
)
try:
    from prefix_cache import PrefixKVCache, PrefixKeyChain
except ImportError:  # pragma: no cover - package-style import
    from .prefix_cache import PrefixKVCache, PrefixKeyChain


# Link constants matching scripts/hbf/dse/dataflow_capture.py
NVLINK5_UNI_GB_S = 900.0        # 7200 Gbps unidirectional
NVLINK5_E2E_LAT_NS = 500.0      # 0.25 us x 2 hops (GPU -> NVSwitch -> GPU)
RDMA_INTER_RACK_LAT_NS = 3000.0 # 0.5 + 1.0 + 1.0 + 0.5 us (4-hop Leaf-Spine)
RDMA_SHARED_CONTENTION_FACTOR = 0.65


def resolve_kv_fabric_params(kv_cfg: Dict[str, Any]) -> Tuple[float, float]:
    """Return (effective_bw_bytes_per_ns, base_latency_ns) for the P->D KV fabric."""
    if kv_cfg.get("infinite_bw"):
        return 1e18, 0.0

    fabric = str(kv_cfg.get("kv_fabric", "inter_rack_rdma_dedicated"))
    rdma_gbps = float(kv_cfg.get("rdma_gbps", 400.0))
    oversub = str(kv_cfg.get("spine_oversubscription", "1:1")).strip()
    oversub_div = 2.0 if oversub == "2:1" else 1.0

    if fabric == "same_rack_nvlink":
        bw_gb_s = NVLINK5_UNI_GB_S
        lat_ns = NVLINK5_E2E_LAT_NS
    elif fabric == "inter_rack_rdma_dedicated":
        bw_gb_s = (rdma_gbps / 8.0) / oversub_div
        lat_ns = RDMA_INTER_RACK_LAT_NS
    elif fabric == "inter_rack_rdma_shared":
        bw_gb_s = ((rdma_gbps / 8.0) / oversub_div) * RDMA_SHARED_CONTENTION_FACTOR
        lat_ns = RDMA_INTER_RACK_LAT_NS
    else:
        raise ValueError(f"Unsupported kv_fabric: {fabric}")

    # 1 GB/s == 1.0 byte/ns (decimal SI GB/s, consistent with HBM/NIC specs)
    return max(1e-6, bw_gb_s), lat_ns


def compute_kv_transfer_ns(
    kv_bytes: float,
    prefill_dur_ns: float,
    bw_bytes_per_ns: float,
    base_lat_ns: float,
    transfer_mode: str = "layerwise_pipeline",
    num_layers: int = 93,
) -> float:
    """Compute P->D KV transfer exposure duration (ns) beyond prefill completion."""
    if kv_bytes <= 0.0 or bw_bytes_per_ns >= 1e17:
        return base_lat_ns
    raw_xfer_ns = kv_bytes / bw_bytes_per_ns
    if transfer_mode == "sync_after_prefill":
        return base_lat_ns + raw_xfer_ns
    if transfer_mode == "layerwise_pipeline":
        layers = max(1, int(num_layers))
        tail_layer_ns = raw_xfer_ns / float(layers)
        # First (L-1) layers overlap with prefill compute; expose excess bandwidth time + last layer + RTT.
        excess_ns = max(0.0, raw_xfer_ns - float(prefill_dur_ns))
        return base_lat_ns + tail_layer_ns + excess_ns
    raise ValueError(f"Unsupported transfer_mode: {transfer_mode}")


@dataclass
class _PDReq:
    idx: int
    arrival_ns: float
    prompt_tokens: int
    effective_prompt_tokens: int
    prefix_hit_tokens: int
    target_output_tokens: int
    p_inst: int = -1
    d_inst: int = -1
    p_start_ns: float = 0.0
    p_done_ns: float = 0.0
    xfer_start_ns: float = 0.0
    xfer_done_ns: float = 0.0
    d_admit_ns: float = 0.0
    first_token_ns: Optional[float] = None
    finish_ns: Optional[float] = None
    decoded_tokens: int = 0
    allocated_blocks: int = 0
    tokens_ns: List[float] = field(default_factory=list)
    kv_transfer_bytes: int = 0
    aborted: bool = False
    # Prefix identity / residency (trace-level, bounded block cache)
    prefix_id: Optional[str] = None
    prefix_keys: Any = None
    prefix_source: str = "none"
    prefix_provenance: str = ""
    requested_cached_tokens: int = 0
    requested_cached_blocks: int = 0
    realized_prefix_tokens: int = 0
    pinned_prefix_blocks: int = 0
    prompt_blocks: int = 0


@dataclass
class _PInstance:
    inst_id: int
    clock_ns: float = 0.0
    busy_ns: float = 0.0
    queue: List[_PDReq] = field(default_factory=list)
    completed_reqs: int = 0
    prefix_cache: Any = None


@dataclass
class _DInstance:
    inst_id: int
    total_kv_blocks: int
    clock_ns: float = 0.0
    rx_free_ns: float = 0.0
    busy_ns: float = 0.0
    used_blocks: int = 0
    peak_blocks: int = 0
    inbound_waiting: List[_PDReq] = field(default_factory=list)
    inbound_unsorted: bool = False
    blocked_admissions: Optional[Tuple[Tuple[int, int, int], int, int]] = None
    running: List[_PDReq] = field(default_factory=list)
    completed_reqs: int = 0
    prefix_cache: Any = None


def _percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(pct / 100.0 * len(s))) - 1))
    return float(s[idx])


def _compute_instance_kv_blocks(lib: Any, block_size: int) -> int:
    """Total blocks for a pool from its per-rank KV capacities (min over ranks)."""
    kv_per_token = getattr(lib, "kv_per_token", {}) or {}
    kv_capacity = getattr(lib, "kv_capacity", {}) or {}
    blocks = []
    for r, unit in kv_per_token.items():
        per_block = block_size * int(unit)
        if per_block > 0:
            blocks.append(int(kv_capacity.get(r, 0)) // per_block)
    return max(0, min(blocks)) if blocks else 0


def _compute_d_kv_blocks(
    lib_d: Any,
    block_size: int,
    d_memory_config: Dict[str, Any],
) -> Tuple[int, Dict[Any, int], Dict[Any, int], int]:
    kv_per_token = lib_d.kv_per_token
    policy = str(d_memory_config.get("kv_tier_policy", "hbm_only"))
    spill_gb = float(d_memory_config.get("hbf_kv_spill_cap_gb", 0.0))
    spill_bytes = int(round(spill_gb * 1_000_000_000)) if policy == "hbm_plus_hbf_cap" else 0
    override_bytes = d_memory_config.get("kv_capacity_override_bytes")

    kv_hard_budget: Dict[Any, int] = {}
    bytes_per_block: Dict[Any, int] = {}
    blocks_by_rank: Dict[Any, int] = {}
    for r, unit in kv_per_token.items():
        base_cap = int(override_bytes) if override_bytes is not None else int(lib_d.kv_capacity[r])
        kv_hard_budget[r] = max(0, base_cap + spill_bytes)
        bytes_per_block[r] = block_size * unit
        blocks_by_rank[r] = kv_hard_budget[r] // bytes_per_block[r] if bytes_per_block[r] > 0 else 0

    total_blocks = min(blocks_by_rank.values()) if blocks_by_rank else 0
    return total_blocks, kv_hard_budget, bytes_per_block, spill_bytes


def run_pd_disagg_pool(
    lib_p: Any,
    pass_cache_p: Any,
    lib_d: Any,
    pass_cache_d: Any,
    n_p: int,
    n_d: int,
    trace: List[Dict[str, Any]],
    arrivals_ns: List[float],
    p_limits: Dict[str, Any],
    d_limits: Dict[str, Any],
    *,
    kv_transfer_config: Optional[Dict[str, Any]] = None,
    p_scheduler_config: Optional[Dict[str, Any]] = None,
    d_scheduler_config: Optional[Dict[str, Any]] = None,
    d_memory_config: Optional[Dict[str, Any]] = None,
    dispatch_policy: str = "least_loaded",
    client_concurrency: int | None = None,
    strict_prefix_identity: bool = True,
    allow_derived_prefix: bool = False,
) -> Dict[str, Any]:
    """Simulate a heterogeneous disaggregated P-pool + KV-transfer + D-pool cluster."""
    n_p = max(1, int(n_p))
    n_d = max(1, int(n_d))
    n = len(trace)
    if n == 0:
        return {
            "requests": [],
            "makespan_ns": 0.0,
            "drained_tick_ns": 0.0,
            "p_util_mean": 0.0,
            "d_util_mean": 0.0,
            "kv_transfer_p50_ms": 0.0,
            "kv_transfer_p99_ms": 0.0,
            "d_wait_p99_ms": 0.0,
            "backpressure_events": 0,
            "total_kv_transfer_gb": 0.0,
            "oom_aborted_requests": 0,
        }

    kv_cfg = dict(
        kv_fabric="inter_rack_rdma_dedicated",
        rdma_gbps=400,
        spine_oversubscription="1:1",
        transfer_mode="layerwise_pipeline",
        d_kv_recv_tier="hbm_direct",
        num_layers=93,
        linear_state_bytes_per_req=0,
        kv_bytes_per_token_total=None,
        infinite_bw=False,
        reuse_decode_prefix=False,
        handoff_on_prefill_completion=False,
    )
    if kv_transfer_config:
        kv_cfg.update(kv_transfer_config)
    reuse_decode_prefix = kv_cfg["reuse_decode_prefix"]
    if reuse_decode_prefix and not (hasattr(pass_cache_d, "resident_prefix_tokens")
                                    and hasattr(pass_cache_d, "remember_prefix")):
        raise ValueError("decode prefix reuse requires a decode residency ledger")

    d_scfg = dict(
        block_size=16,
        max_running_requests=int(d_limits.get("decode_max_requests", 256)),
        admission_watermark=0.88,
        slo_tpot_guard_ms=None,
        slo_guard_margin=0.95,
    )
    if d_scheduler_config:
        d_scfg.update(d_scheduler_config)

    d_mcfg = dict(
        kv_tier_policy="hbm_only",
        hbf_kv_spill_cap_gb=0.0,
        kv_capacity_override_bytes=None,
    )
    if d_memory_config:
        d_mcfg.update(d_memory_config)

    # If d_kv_recv_tier is explicitly hbm_direct, disallow HBF KV spill on D receive.
    if str(kv_cfg.get("d_kv_recv_tier", "hbm_direct")) == "hbm_direct":
        d_mcfg["kv_tier_policy"] = "hbm_only"
        d_mcfg["hbf_kv_spill_cap_gb"] = 0.0

    block_size = int(d_scfg["block_size"])
    d_max_running = max(1, int(d_scfg["max_running_requests"]))
    adm_wm = float(d_scfg["admission_watermark"])
    slo_guard_ms = d_scfg["slo_tpot_guard_ms"]
    slo_margin = float(d_scfg["slo_guard_margin"])

    p_max_reqs = max(1, int(p_limits.get("prefill_max_requests", 8)))
    p_max_toks = max(1, int(p_limits.get("prefill_max_tokens", 16384)))

    total_d_blocks, d_kv_hard_budget, d_bytes_per_block, d_spill_bytes = _compute_d_kv_blocks(
        lib_d, block_size, d_mcfg
    )
    if total_d_blocks <= 0:
        raise ValueError(f"D-pool {getattr(lib_d, 'variant', '')}: total_kv_blocks is 0")
    p_cache_blocks = _compute_instance_kv_blocks(lib_p, block_size)
    if p_cache_blocks <= 0:
        p_cache_blocks = total_d_blocks

    adm_block_limit = max(1, int(math.floor(adm_wm * total_d_blocks)))

    # Per-token KV size transferred from P to D (whole-model bytes per token)
    kv_per_tok_total = kv_cfg.get("kv_bytes_per_token_total")
    if kv_per_tok_total is None:
        # Approximate total model KV bytes/token from D-pool per-rank KV accounting
        kv_per_tok_total = sum(int(v) for v in lib_d.kv_per_token.values())
    kv_per_tok_total = max(0, int(kv_per_tok_total))
    linear_state_bytes = max(0, int(kv_cfg.get("linear_state_bytes_per_req") or 0))

    bw_b_per_ns, base_lat_ns = resolve_kv_fabric_params(kv_cfg)
    transfer_mode = str(kv_cfg.get("transfer_mode", "layerwise_pipeline"))
    num_layers = int(kv_cfg.get("num_layers", 93))

    p_phase_anchors = getattr(lib_p, "phase_anchors", None)
    prefill_anchors = sorted(p_phase_anchors["prefill"] if p_phase_anchors else lib_p.anchors)
    d_phase_anchors = getattr(lib_d, "phase_anchors", None)
    decode_anchors = sorted(d_phase_anchors["decode"] if d_phase_anchors else lib_d.anchors)

    def match_decode_anchor(tokens: int) -> int:
        for a in decode_anchors:
            if a >= tokens:
                return a
        return decode_anchors[-1]

    # Build request objects sorted by arrival time.  Prefix hits are always
    # realized against a bounded block cache; full prompt length is preserved.
    reqs: List[_PDReq] = []
    for i, item in enumerate(trace):
        orig_p = max(1, int(
            item.get("orig_prompt_toks", item.get("prompt_toks", item.get("input_toks", 1)))))
        out_toks = max(1, int(item.get("output_toks", 1)))
        pmeta = _parse_prefix_fields(
            i, item, orig_p, block_size,
            strict_prefix_identity=strict_prefix_identity,
            allow_derived_prefix=allow_derived_prefix,
        )
        reqs.append(
            _PDReq(
                idx=i,
                arrival_ns=float(arrivals_ns[i]),
                prompt_tokens=orig_p,
                effective_prompt_tokens=orig_p,
                prefix_hit_tokens=0,
                target_output_tokens=out_toks,
                prefix_id=pmeta["prefix_id"],
                prefix_keys=pmeta["prefix_keys"],
                prefix_source=pmeta["prefix_source"],
                prefix_provenance=pmeta["prefix_provenance"],
                requested_cached_tokens=pmeta["cached_tokens"],
                requested_cached_blocks=pmeta["requested_cached_blocks"],
                prompt_blocks=blocks_for_tokens(orig_p, block_size),
            )
        )

    p_instances = [
        _PInstance(inst_id=i, prefix_cache=PrefixKVCache(p_cache_blocks, "lru"))
        for i in range(n_p)
    ]
    d_instances = [
        _DInstance(
            inst_id=i,
            total_kv_blocks=total_d_blocks,
            prefix_cache=PrefixKVCache(total_d_blocks, "lru"),
        )
        for i in range(n_d)
    ]

    # Step 1: Dispatch arrivals to P instances (least_loaded / round_robin)
    # and run P-pool prefill passes to produce exact (p_done_ns, xfer_done_ns) per request.
    # For realistic P queueing, we process arrivals in chronological order.
    order = sorted(range(n), key=lambda k: (reqs[k].arrival_ns, k))
    if client_concurrency is not None and client_concurrency <= 0:
        raise ValueError("client_concurrency must be positive")
    admitted_requests = min(n, client_concurrency) if client_concurrency is not None else n
    next_arrival_ptr = 0
    rr_p = 0
    rr_d = 0

    def pick_p_instance(req: _PDReq) -> _PInstance:
        nonlocal rr_p
        if dispatch_policy == "round_robin":
            inst = p_instances[rr_p % n_p]
            rr_p += 1
            return inst
        # least_loaded: earliest projected completion + queued tokens
        return min(
            p_instances,
            key=lambda p: (
                max(p.clock_ns, req.arrival_ns),
                sum(r.effective_prompt_tokens for r in p.queue),
                p.inst_id,
            ),
        )

    def pick_d_instance(req: _PDReq, ready_ns: float) -> _DInstance:
        nonlocal rr_d
        if dispatch_policy == "round_robin":
            inst = d_instances[rr_d % n_d]
            rr_d += 1
            return inst
        # least_loaded: fewest active+inbound blocks, tie-break by rx_free_ns
        return min(
            d_instances,
            key=lambda d: (
                d.used_blocks + sum(blocks_for_tokens(r.prompt_tokens, block_size) for r in d.inbound_waiting),
                len(d.running) + len(d.inbound_waiting),
                max(d.rx_free_ns, ready_ns),
                d.inst_id,
            ),
        )

    def slo_allows_d_admission(d_inst: _DInstance) -> bool:
        if slo_guard_ms is None or not d_inst.running:
            return True
        proj_b = len(d_inst.running) + 1
        mean_ctx = int(round(
            sum(r.prompt_tokens + r.decoded_tokens for r in d_inst.running) / len(d_inst.running)
        ))
        anc = match_decode_anchor(mean_ctx)
        proj_ns, _, _ = _call_pass_duration(pass_cache_d, "decode", anc, proj_b)
        return (proj_ns / 1e6) <= float(slo_guard_ms) * slo_margin

    # Event-driven coupled loop over P instances, KV transfer, and D instances
    results: List[Optional[Dict[str, Any]]] = [None] * n
    completed_count = 0
    speculative_commit = getattr(pass_cache_d, "speculative_commit", None)
    oom_aborted = 0
    backpressure_events = 0
    kv_blocked_admissions = 0
    slo_blocked_admissions = 0
    total_kv_transfer_bytes = 0
    batch_sizes: Counter = Counter()
    max_prefill_batch = 0
    max_prefill_tokens = 0
    max_decode_batch = 0
    pending_transfers: list[tuple[float, int]] = []

    def enqueue_arrivals_up_to(t_ns: float) -> None:
        nonlocal next_arrival_ptr
        while next_arrival_ptr < admitted_requests and reqs[order[next_arrival_ptr]].arrival_ns <= t_ns:
            r = reqs[order[next_arrival_ptr]]
            next_arrival_ptr += 1
            p_inst = pick_p_instance(r)
            r.p_inst = p_inst.inst_id
            p_inst.queue.append(r)

    def release_client(now_ns: float) -> None:
        nonlocal admitted_requests
        if admitted_requests < n:
            req = reqs[order[admitted_requests]]
            req.arrival_ns = max(req.arrival_ns, now_ns)
            admitted_requests += 1

    def handoff_ready_prefill(r: _PDReq) -> None:
        nonlocal total_kv_transfer_bytes
        if hasattr(pass_cache_p, "remember_prefix"):
            pass_cache_p.remember_prefix(r.idx, r.p_inst)
        d_target = pick_d_instance(r, r.p_done_ns)
        r.d_inst = d_target.inst_id
        resident = (pass_cache_d.resident_prefix_tokens(r.idx, r.d_inst, r.p_done_ns)
                    if reuse_decode_prefix else 0)
        if d_target.prefix_cache is not None and r.prefix_keys is not None and r.requested_cached_blocks > 0:
            limit = min(r.requested_cached_blocks, len(r.prefix_keys))
            matched = d_target.prefix_cache.lookup(r.prefix_keys, limit=limit)
            resident = max(resident, matched * block_size)
        missing = r.prompt_tokens - min(r.prompt_tokens, max(0, resident))
        kv_bytes = missing * kv_per_tok_total + linear_state_bytes
        r.kv_transfer_bytes = kv_bytes
        total_kv_transfer_bytes += kv_bytes

        # Model transfer serialization on target D instance's inbound fabric
        xfer_exposure = compute_kv_transfer_ns(
            kv_bytes=float(kv_bytes),
            prefill_dur_ns=r.p_done_ns - r.p_start_ns,
            bw_bytes_per_ns=bw_b_per_ns,
            base_lat_ns=base_lat_ns,
            transfer_mode=transfer_mode,
            num_layers=num_layers,
        )
        # Raw wire occupancy for inbound link serialization
        raw_wire_ns = 0.0 if bw_b_per_ns >= 1e17 else (float(kv_bytes) / bw_b_per_ns)
        needs_transfer = not kv_cfg["infinite_bw"] and (kv_bytes or not reuse_decode_prefix)
        xfer_start = max(r.p_done_ns, d_target.rx_free_ns) if needs_transfer else r.p_done_ns
        r.xfer_start_ns = xfer_start
        r.xfer_done_ns = xfer_start + xfer_exposure if needs_transfer else r.p_done_ns
        if needs_transfer:
            d_target.rx_free_ns = xfer_start + (
                raw_wire_ns if transfer_mode == "sync_after_prefill" else min(raw_wire_ns, xfer_exposure)
            )
        d_target.inbound_waiting.append(r)
        d_target.inbound_unsorted = True
        d_target.blocked_admissions = None

    # Seed initial arrivals at t_0
    if order:
        enqueue_arrivals_up_to(reqs[order[0]].arrival_ns)

    while completed_count < n:
        # Identify next runnable P instance and next runnable D instance
        best_p: Optional[_PInstance] = None
        best_p_t = float("inf")
        for p in p_instances:
            if p.queue:
                t_ready = max(p.clock_ns, p.queue[0].arrival_ns)
                if t_ready < best_p_t:
                    best_p_t = t_ready
                    best_p = p

        best_d: Optional[_DInstance] = None
        best_d_t = float("inf")
        for d in d_instances:
            if d.running:
                t_ready = d.clock_ns
                if t_ready < best_d_t:
                    best_d_t = t_ready
                    best_d = d
            elif d.inbound_waiting:
                # Idle D instance waiting for earliest inbound transfer to finish
                earliest_xfer = min(r.xfer_done_ns for r in d.inbound_waiting)
                t_ready = max(d.clock_ns, earliest_xfer)
                if t_ready < best_d_t:
                    best_d_t = t_ready
                    best_d = d

        next_arr_t = (reqs[order[next_arrival_ptr]].arrival_ns
                      if next_arrival_ptr < admitted_requests else float("inf"))
        next_transfer_t = pending_transfers[0][0] if pending_transfers else float("inf")
        min_ev_t = min(best_p_t, best_d_t, next_transfer_t)

        # If next external arrival happens strictly before any P/D action, pull it in first
        if next_arr_t < min_ev_t:
            enqueue_arrivals_up_to(next_arr_t)
            continue

        if pending_transfers and next_transfer_t == min_ev_t:
            _, req_idx = heappop(pending_transfers)
            handoff_ready_prefill(reqs[req_idx])
            continue

        if best_p is None and best_d is None:
            if next_arrival_ptr < admitted_requests:
                enqueue_arrivals_up_to(next_arr_t)
                continue
            break

        # Advance whichever happens earlier: P prefill step or D decode step
        if best_p is not None and best_p_t <= best_d_t:
            p = best_p
            p.clock_ns = max(p.clock_ns, best_p_t)
            enqueue_arrivals_up_to(p.clock_ns)

            # Form a prefill batch up to p_max_reqs and p_max_toks.  Prefix
            # hits are realized against this P instance's bounded block cache.
            batch: List[_PDReq] = []
            toks = 0
            while p.queue and len(batch) < p_max_reqs:
                cand = p.queue[0]
                if cand.arrival_ns > p.clock_ns:
                    break
                matched = 0
                if (p.prefix_cache is not None and cand.prefix_keys is not None
                        and cand.requested_cached_blocks > 0):
                    limit = min(cand.requested_cached_blocks, len(cand.prefix_keys))
                    matched = p.prefix_cache.lookup(cand.prefix_keys, limit=limit)
                realized_tokens = matched * block_size
                effective_tokens = max(0, cand.prompt_tokens - realized_tokens)
                if batch and toks + effective_tokens > p_max_toks:
                    break
                p.queue.pop(0)
                if matched > 0:
                    p.prefix_cache.pin(cand.prefix_keys, matched, prefix_id=cand.prefix_id)
                cand.pinned_prefix_blocks = matched
                cand.realized_prefix_tokens = realized_tokens
                cand.prefix_hit_tokens = realized_tokens
                cand.effective_prompt_tokens = effective_tokens
                batch.append(cand)
                toks += effective_tokens

            if not batch:
                # Next queued request arrives in the future
                p.clock_ns = p.queue[0].arrival_ns
                continue

            dur_ns, _, _ = _interp_prefill_pass(pass_cache_p, prefill_anchors, max(1, toks))
            if hasattr(pass_cache_p, "prefix_duration"):
                dur_ns += sum(pass_cache_p.prefix_duration(r.effective_prompt_tokens, 0, r.prefix_hit_tokens, r.idx)
                              for r in batch)
            p_start = p.clock_ns
            p_end = p_start + dur_ns
            p.clock_ns = p_end
            p.busy_ns += dur_ns
            p.completed_reqs += len(batch)
            max_prefill_batch = max(max_prefill_batch, len(batch))
            max_prefill_tokens = max(max_prefill_tokens, toks)
            batch_sizes[f"prefill:{len(batch)}"] += 1

            # Completed prompt blocks become resident in the P prefix cache.
            if p.prefix_cache is not None:
                # Release this batch's pins first so LRU eviction can make room.
                for r in batch:
                    if r.pinned_prefix_blocks > 0:
                        p.prefix_cache.unpin(r.prefix_keys, r.pinned_prefix_blocks)
                        r.pinned_prefix_blocks = 0
                for r in batch:
                    if r.prefix_keys is not None and r.prompt_blocks > 0:
                        allowed_sources = {"session_chain", "block_hash"}
                        if allow_derived_prefix:
                            allowed_sources.add("derived")
                        if r.prefix_source in allowed_sources:
                            commit_blocks = min(r.prompt_blocks, len(r.prefix_keys))
                            p.prefix_cache.commit(
                                r.prefix_keys, commit_blocks, prefix_id=r.prefix_id)

            for r in batch:
                r.p_start_ns = p_start
                r.p_done_ns = p_end
                if kv_cfg["handoff_on_prefill_completion"]:
                    # Concurrent P workers can complete in a different order than
                    # their launches. Queue the handoffs by their completion times.
                    heappush(pending_transfers, (p_end, r.idx))
                else:
                    handoff_ready_prefill(r)

        else:
            assert best_d is not None
            d = best_d
            d.clock_ns = max(d.clock_ns, best_d_t)
            enqueue_arrivals_up_to(d.clock_ns)

            # 1) Admit ready inbound requests subject to KV block watermark & SLO guard
            if d.inbound_waiting:
                if d.inbound_unsorted:
                    d.inbound_waiting.sort(key=lambda r: (r.xfer_done_ns, r.idx))
                    d.inbound_unsorted = False
                ready_n = bisect_right(d.inbound_waiting, d.clock_ns, key=lambda r: r.xfer_done_ns)
                state = (ready_n, len(d.running),
                         d.used_blocks + d.prefix_cache.occupancy_blocks)
                cached = d.blocked_admissions
                # An unchanged ready prefix and resource state repeat the same failed
                # admissions. Recheck a dynamic SLO guard before reusing its blockers.
                if cached and cached[0] == state and (not cached[2] or not slo_allows_d_admission(d)):
                    kv_blocked_admissions += cached[1]
                    slo_blocked_admissions += cached[2]
                    backpressure_events += 1
                else:
                    previous_kv = kv_blocked_admissions
                    previous_slo = slo_blocked_admissions
                    guard_allows = None
                    still_waiting: List[_PDReq] = []
                    blocked_here = False
                    for r in d.inbound_waiting[:ready_n]:
                        matched_blocks = 0
                        if (d.prefix_cache is not None and r.prefix_keys is not None
                                and r.requested_cached_blocks > 0):
                            limit = min(r.requested_cached_blocks, len(r.prefix_keys))
                            matched_blocks = d.prefix_cache.lookup(r.prefix_keys, limit=limit)
                            if matched_blocks > 0:
                                d.prefix_cache.pin(
                                    r.prefix_keys, matched_blocks, prefix_id=r.prefix_id)
                        need_blocks = max(
                            0, blocks_for_tokens(r.prompt_tokens + 1, block_size) - matched_blocks)
                        if need_blocks > total_d_blocks:
                            if matched_blocks > 0:
                                d.prefix_cache.unpin(r.prefix_keys, matched_blocks)
                            # Single request exceeds entire D instance KV budget -> abort
                            r.aborted = True
                            r.finish_ns = d.clock_ns
                            results[r.idx] = {
                                "idx": r.idx,
                                "arrival_ns": r.arrival_ns,
                                "start_ns": r.p_start_ns,
                                "first_token_ns": d.clock_ns,
                                "finish_ns": d.clock_ns,
                                "ttft_ns": d.clock_ns - r.arrival_ns,
                                "tpot_ns": 0.0,
                                "prompt_tokens": r.prompt_tokens,
                                "output_tokens": 0,
                                "aborted": True,
                                "p_queue_ns": r.p_start_ns - r.arrival_ns,
                                "prefill_ns": r.p_done_ns - r.p_start_ns,
                                "kv_transfer_ns": r.xfer_done_ns - r.p_done_ns,
                                "d_wait_ns": max(0.0, d.clock_ns - r.xfer_done_ns),
                                "prefix_hit_tokens": r.realized_prefix_tokens,
                                "prefix_hit_tokens_requested": r.requested_cached_tokens,
                                "prefix_source": r.prefix_source,
                            }
                            oom_aborted += 1
                            completed_count += 1
                            release_client(d.clock_ns)
                            continue

                        total_now = d.used_blocks + d.prefix_cache.occupancy_blocks
                        allowed_blocks = adm_block_limit if d.running else total_d_blocks
                        required = total_now + need_blocks
                        evicted_for_admission = 0
                        if len(d.running) >= d_max_running:
                            if matched_blocks > 0:
                                d.prefix_cache.unpin(r.prefix_keys, matched_blocks)
                            kv_blocked_admissions += 1
                            blocked_here = True
                            still_waiting.append(r)
                            continue
                        if required > allowed_blocks:
                            excess = required - allowed_blocks
                            evictable = d.prefix_cache.evictable_blocks
                            if excess <= evictable:
                                evicted_for_admission = d.prefix_cache.evict_to(
                                    d.prefix_cache.occupancy_blocks - excess)
                                total_now -= evicted_for_admission
                                required -= evicted_for_admission
                        if required > allowed_blocks:
                            if matched_blocks > 0:
                                d.prefix_cache.unpin(r.prefix_keys, matched_blocks)
                            kv_blocked_admissions += 1
                            blocked_here = True
                            still_waiting.append(r)
                            continue
                        if guard_allows is None:
                            guard_allows = slo_allows_d_admission(d)
                        if not guard_allows:
                            if matched_blocks > 0:
                                d.prefix_cache.unpin(r.prefix_keys, matched_blocks)
                            slo_blocked_admissions += 1
                            blocked_here = True
                            still_waiting.append(r)
                            continue

                        r.pinned_prefix_blocks = matched_blocks
                        r.realized_prefix_tokens = matched_blocks * block_size
                        r.prefix_hit_tokens = r.realized_prefix_tokens
                        r.allocated_blocks = need_blocks
                        r.d_admit_ns = d.clock_ns
                        d.used_blocks += need_blocks
                        d.running.append(r)
                        guard_allows = None
                        occ = d.used_blocks + d.prefix_cache.occupancy_blocks
                        if occ > d.peak_blocks:
                            d.peak_blocks = occ
                    if blocked_here:
                        backpressure_events += 1
                    kv_blocked = kv_blocked_admissions - previous_kv
                    slo_blocked = slo_blocked_admissions - previous_slo
                    d.blocked_admissions = (
                        (state, kv_blocked, slo_blocked)
                        if blocked_here and len(still_waiting) == ready_n else None
                    )
                    d.inbound_waiting = still_waiting + d.inbound_waiting[ready_n:]

            if not d.running:
                continue

            # 2) Execute one pure-Decode step on D instance (zero prefill interference)
            b_dec = len(d.running)
            max_decode_batch = max(max_decode_batch, b_dec)
            mean_ctx = int(round(
                sum(r.prompt_tokens + r.decoded_tokens for r in d.running) / b_dec
            ))
            anc = match_decode_anchor(mean_ctx)
            dur_ns, _, _ = _call_pass_duration(pass_cache_d, "decode", anc, b_dec)
            d.clock_ns += dur_ns
            d.busy_ns += dur_ns
            batch_sizes[f"decode:{b_dec}"] += 1

            finished_ids = set()
            for r in d.running:
                if r.first_token_ns is None:
                    r.first_token_ns = d.clock_ns
                committed = (speculative_commit(r.idx, r.decoded_tokens, r.target_output_tokens)
                             if speculative_commit else 1)
                r.tokens_ns.extend([d.clock_ns] * committed)
                r.decoded_tokens += committed
                need_b = max(
                    0, blocks_for_tokens(r.prompt_tokens + r.decoded_tokens, block_size)
                    - r.pinned_prefix_blocks)
                if need_b > r.allocated_blocks:
                    d.used_blocks += (need_b - r.allocated_blocks)
                    r.allocated_blocks = need_b

                if r.decoded_tokens >= r.target_output_tokens:
                    r.finish_ns = d.clock_ns
                    if reuse_decode_prefix:
                        pass_cache_d.remember_prefix(r.idx, d.inst_id, ready_ns=d.clock_ns)
                    if d.prefix_cache is not None:
                        if r.pinned_prefix_blocks > 0:
                            d.prefix_cache.unpin(r.prefix_keys, r.pinned_prefix_blocks)
                            r.pinned_prefix_blocks = 0
                        d.used_blocks -= r.allocated_blocks
                        r.allocated_blocks = 0
                        if r.prefix_keys is not None and r.prompt_blocks > 0:
                            allowed_sources = {"session_chain", "block_hash"}
                            if allow_derived_prefix:
                                allowed_sources.add("derived")
                            if r.prefix_source in allowed_sources:
                                commit_blocks = min(r.prompt_blocks, len(r.prefix_keys))
                                d.prefix_cache.commit(
                                    r.prefix_keys, commit_blocks, prefix_id=r.prefix_id)
                    else:
                        d.used_blocks -= r.allocated_blocks
                        r.allocated_blocks = 0
                    d.completed_reqs += 1
                    finished_ids.add(r.idx)
                    completed_count += 1
                    release_client(d.clock_ns)
                    tpot = (
                        (r.finish_ns - r.first_token_ns) / float(max(1, r.decoded_tokens - 1))
                        if r.decoded_tokens > 1 and r.first_token_ns is not None
                        else dur_ns
                    )
                    results[r.idx] = {
                        "idx": r.idx,
                        "arrival_ns": r.arrival_ns,
                        "start_ns": r.p_start_ns,
                        "first_token_ns": r.first_token_ns,
                        "finish_ns": r.finish_ns,
                        "ttft_ns": (r.first_token_ns or r.finish_ns) - r.arrival_ns,
                        "tpot_ns": tpot,
                        "prompt_tokens": r.prompt_tokens,
                        "output_tokens": r.decoded_tokens,
                        "aborted": False,
                        "p_queue_ns": max(0.0, r.p_start_ns - r.arrival_ns),
                        "prefill_ns": max(0.0, r.p_done_ns - r.p_start_ns),
                        "kv_transfer_ns": max(0.0, r.xfer_done_ns - r.p_done_ns),
                        "d_wait_ns": max(0.0, r.d_admit_ns - r.xfer_done_ns),
                        "kv_transfer_bytes": r.kv_transfer_bytes,
                        "prefix_hit_tokens": r.realized_prefix_tokens,
                        "prefix_hit_tokens_requested": r.requested_cached_tokens,
                        "prefix_source": r.prefix_source,
                    }

            if finished_ids:
                d.running = [r for r in d.running if r.idx not in finished_ids]

            assert d.used_blocks == sum(r.allocated_blocks for r in d.running), (
                f"D-inst {d.inst_id} block conservation violated: used={d.used_blocks}"
            )
            occ = d.used_blocks + d.prefix_cache.occupancy_blocks
            assert occ <= total_d_blocks, (
                f"D-inst {d.inst_id} KV capacity violated: occ={occ} > {total_d_blocks}"
            )
            if occ > d.peak_blocks:
                d.peak_blocks = occ

    # End-of-simulation KV block conservation check (prefix cache blocks may persist)
    for d in d_instances:
        assert d.used_blocks == 0, f"D-inst {d.inst_id} KV block leak: used_blocks={d.used_blocks}"
        assert d.used_blocks + d.prefix_cache.occupancy_blocks <= total_d_blocks

    valid_results = [r for r in results if r is not None]
    min_arr = min(r["arrival_ns"] for r in valid_results) if valid_results else 0.0
    max_fin = max(r["finish_ns"] for r in valid_results) if valid_results else 0.0
    makespan_ns = max(0.0, max_fin - min_arr)

    p_util_mean = (
        sum(p.busy_ns for p in p_instances) / float(n_p * makespan_ns)
        if makespan_ns > 0.0 else 0.0
    )
    d_util_mean = (
        sum(d.busy_ns for d in d_instances) / float(n_d * makespan_ns)
        if makespan_ns > 0.0 else 0.0
    )
    xfer_ms = [r["kv_transfer_ns"] / 1e6 for r in valid_results]
    d_wait_ms = [r["d_wait_ns"] / 1e6 for r in valid_results]
    peak_d_blocks = max((d.peak_blocks for d in d_instances), default=0)
    requested_prefix_total = sum(int(r.get("prefix_hit_tokens_requested", 0)) for r in valid_results)
    realized_prefix_total = sum(int(r.get("prefix_hit_tokens", 0)) for r in valid_results)
    prefix_recompute_total = max(0, requested_prefix_total - realized_prefix_total)
    prefix_evictions = (
        sum((p.prefix_cache.eviction_count if p.prefix_cache is not None else 0) for p in p_instances)
        + sum((d.prefix_cache.eviction_count if d.prefix_cache is not None else 0) for d in d_instances)
    )
    prefix_resident_blocks = sum(
        (d.prefix_cache.occupancy_blocks if d.prefix_cache is not None else 0) for d in d_instances)

    four_d_d = (pass_cache_d.four_d_summary() if callable(getattr(pass_cache_d, "four_d_summary", None))
                else {})
    four_d_p = (pass_cache_p.four_d_summary() if callable(getattr(pass_cache_p, "four_d_summary", None))
                else {})
    four_d_row = next((row for row in trace if isinstance(row, dict)
                       and (row.get("four_d_profile_sha256") or row.get("four_d_input_sha256"))), {})
    four_d_profile = (four_d_d.get("four_d_profile_sha256")
                      or four_d_p.get("four_d_profile_sha256")
                      or four_d_row.get("four_d_profile_sha256"))
    four_d_snapshot = (four_d_d.get("four_d_snapshot_sha256")
                       or four_d_p.get("four_d_snapshot_sha256")
                       or four_d_row.get("four_d_input_sha256"))

    return {
        "requests": results,
        "makespan_ns": makespan_ns,
        "drained_tick_ns": max_fin,
        "max_prefill_batch": max_prefill_batch,
        "max_prefill_tokens": max_prefill_tokens,
        "max_decode_batch": max_decode_batch,
        "batch_sizes": dict(batch_sizes),
        "kv_budget_bytes": int(sum(d_kv_hard_budget.values())),
        "spill_bytes": int(d_spill_bytes),
        "kv_blocked_admissions": kv_blocked_admissions,
        "slo_blocked_admissions": slo_blocked_admissions,
        "kv_util_peak": round(peak_d_blocks / float(total_d_blocks), 4) if total_d_blocks > 0 else 0.0,
        "total_kv_blocks": total_d_blocks,
        "oom_aborted_requests": oom_aborted,
        "p_util_mean": round(p_util_mean, 4),
        "d_util_mean": round(d_util_mean, 4),
        "kv_transfer_p50_ms": round(_percentile(xfer_ms, 50.0), 4),
        "kv_transfer_p99_ms": round(_percentile(xfer_ms, 99.0), 4),
        "d_wait_p99_ms": round(_percentile(d_wait_ms, 99.0), 4),
        "backpressure_events": backpressure_events,
        "total_kv_transfer_gb": round(total_kv_transfer_bytes / 1e9, 4),
        "prefix_hit_tokens_requested": requested_prefix_total,
        "prefix_hit_tokens_realized": realized_prefix_total,
        "prefix_hit_rate_realized": (
            round(realized_prefix_total / float(requested_prefix_total), 4)
            if requested_prefix_total > 0 else 0.0
        ),
        "prefix_recompute_tokens": prefix_recompute_total,
        "prefix_cache_evictions": prefix_evictions,
        "prefix_resident_blocks": prefix_resident_blocks,
        "four_d_schema": 1,
        "four_d_profile_sha256": four_d_profile,
        "four_d_snapshot_sha256": four_d_snapshot,
        "four_d_snapshot_count": int(four_d_d.get("four_d_snapshot_count", 0) or 0),
        "four_d_missing_snapshots": int(four_d_d.get("four_d_missing_snapshots", 0) or 0),
        "four_d_pass_failures": int(four_d_d.get("four_d_pass_failures", 0) or 0),
        "four_d_c1_expert_layers": sum(int(row.get("four_d_c1_layers", 0) or 0)
                                       for row in trace if isinstance(row, dict)),
        "four_d_c2_prefix_pages": sum(int(row.get("four_d_c2_prefix_pages", row.get("lcp_hit_pages", 0)) or 0)
                                      for row in trace if isinstance(row, dict)),
        "four_d_c3_sparse_layers": sum(int(row.get("four_d_c3_sparse_layers", 0) or 0)
                                       for row in trace if isinstance(row, dict)),
        "four_d_c4_specdec_rounds": sum(int(row.get("four_d_c4_rounds", 0) or 0)
                                        for row in trace if isinstance(row, dict)),
    }
