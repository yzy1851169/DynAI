"""vLLM-style dynamic KV-block scheduler with LIFO preemption and Chunked Prefill.

Implements:
- Configurable HBM KV budget (hbm_only / hbm_plus_hbf_cap) with PagedAttention
  block accounting (block_size=16) and a bounded shared prefix KV block cache.
- Two kv_admission_mode options (legacy fixed_batch lives in scripts/hbf/legacy):
  * "conservative": full-lifecycle (input + output) block reservation, 0 preemption
  * "vllm_recompute": per-step block growth, dual-watermark hysteresis, LIFO
    preemption & recompute, plus optional SLO TPOT admission guard.
- Two prefill_mode options:
  * "monolithic": whole-prompt prefill
  * "interleaved_chunk": chunked prefill interleaved with decode (1:K)

Prefix cache contract (high fidelity):
- ``input_toks`` is always the full context length; prefix hits never shorten it.
- ``cached_toks`` is the *requested* block-aligned hit count.  A hit only reduces
  prefill compute when the corresponding ``prefix_keys`` blocks are actually
  resident in the bounded ``PrefixKVCache`` (``realized`` hit).  Missing or
  evicted prefix blocks are recomputed and their KV occupies capacity.
- Traces with ``cached_toks > 0`` but no prefix identity fail closed unless
  ``allow_derived_prefix=True`` is explicitly enabled for exploratory runs.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from typing import Any

try:
    from prefix_cache import PrefixKVCache, PrefixKeyChain
except ImportError:  # pragma: no cover - package-style import
    from .prefix_cache import PrefixKVCache, PrefixKeyChain


# Qwen3-235B-A22B defaults (overridden if caller passes model_params)
DEFAULT_MODEL_PARAMS = {
    "num_layers": 94,
    "q_heads": 64,
    "head_dim": 128,
    "flops_eff": 1.48e14,  # H20 BF16 effective TensorCore FLOPs/s
}


def blocks_for_tokens(tokens: int, block_size: int = 16) -> int:
    if tokens <= 0:
        return 0
    return (tokens + block_size - 1) // block_size


@dataclass
class RequestState:
    idx: int
    orig_prompt_tokens: int
    target_output_tokens: int
    arrival_ns: float

    effective_prompt_tokens: int = -1
    orig_effective_prompt_tokens: int = -1
    uncached_prompt_tokens: int = -1
    prefilled_tokens: int = 0
    decoded_tokens: int = 0
    allocated_blocks: int = 0  # private (non-shared) suffix KV blocks only
    swapped_blocks: int = 0  # Reserved for future vllm_swap

    start_ns: float | None = None
    prefill_before_first_token_ns: float = 0.0
    cached_prompt_tokens: int = 0
    tokens_ns: list[float] = field(default_factory=list)
    preempt_count: int = 0
    recomputed_tokens: int = 0
    oom_aborted: bool = False
    prefilled: bool = False

    # Prefix cache identity / residency
    prefix_id: str | None = None
    prefix_keys: Any = None
    prefix_source: str = "none"
    prefix_provenance: str = ""
    requested_cached_tokens: int = 0
    requested_cached_blocks: int = 0
    realized_cached_tokens: int = 0
    pinned_prefix_blocks: int = 0
    prompt_blocks: int = 0

    def __post_init__(self) -> None:
        if self.effective_prompt_tokens < 0:
            self.effective_prompt_tokens = self.orig_prompt_tokens
        if self.orig_effective_prompt_tokens < 0:
            self.orig_effective_prompt_tokens = self.effective_prompt_tokens
        if self.uncached_prompt_tokens < 0:
            self.uncached_prompt_tokens = self.orig_prompt_tokens
        if self.prompt_blocks <= 0:
            self.prompt_blocks = blocks_for_tokens(self.orig_prompt_tokens)


def _call_pass_duration(pass_cache: Any, phase: str, anchor: int, batch: int):
    """Call the pass cache with the concrete 4-D snapshot bound to this anchor."""
    getter = getattr(pass_cache, "snapshot_for", None)
    if callable(getter):
        return pass_cache.pass_duration(phase, anchor, batch, snapshot_sha=getter(phase, anchor))
    return pass_cache.pass_duration(phase, anchor, batch)


def _interp_prefill_pass(pass_cache: Any, anchors: list[int], tokens: int) -> tuple[float, dict, dict]:
    """Interpolate single-pass prefill duration and tier reads between adjacent anchors."""
    tokens = max(1, int(tokens))
    if tokens <= anchors[0]:
        return _call_pass_duration(pass_cache, "prefill", anchors[0], 1)
    if tokens >= anchors[-1]:
        return _call_pass_duration(pass_cache, "prefill", anchors[-1], 1)
    idx = bisect_left(anchors, tokens)
    if anchors[idx] == tokens:
        return _call_pass_duration(pass_cache, "prefill", anchors[idx], 1)
    a_lo = anchors[idx - 1]
    a_hi = anchors[idx]
    alpha = (tokens - a_lo) / float(a_hi - a_lo)
    d_lo, sp_lo, r_lo = _call_pass_duration(pass_cache, "prefill", a_lo, 1)
    d_hi, sp_hi, r_hi = _call_pass_duration(pass_cache, "prefill", a_hi, 1)
    dur = d_lo + alpha * (d_hi - d_lo)
    sp = {k: max(sp_lo.get(k, 0), sp_hi.get(k, 0)) for k in set(sp_lo) | set(sp_hi)}
    reads = {}
    for k in set(r_lo) | set(r_hi):
        reads[k] = int(round(r_lo.get(k, 0) + alpha * (r_hi.get(k, 0) - r_lo.get(k, 0))))
    return dur, sp, reads


def _parse_prefix_fields(
    idx: int,
    row: dict,
    orig_tokens: int,
    block_size: int,
    *,
    strict_prefix_identity: bool,
    allow_derived_prefix: bool,
) -> dict[str, Any]:
    """Validate/normalize prefix identity fields for one trace row."""
    cached_raw = row.get("cached_toks")
    if cached_raw is None:
        eff_raw = row.get("effective_prompt_toks")
        if eff_raw is not None:
            cached_raw = max(0, int(orig_tokens) - int(eff_raw))
        else:
            cached_raw = 0
    cached_i = max(0, min(int(orig_tokens), int(cached_raw)))
    cached_i = (cached_i // block_size) * block_size
    requested_blocks = cached_i // block_size

    prefix_id = row.get("prefix_id")
    if prefix_id is not None:
        prefix_id = str(prefix_id)
    keys = row.get("prefix_keys")
    if keys is not None:
        if isinstance(keys, (str, bytes)):
            keys = [keys]
        try:
            len(keys)
        except TypeError:
            keys = list(keys)
    source = row.get("prefix_source")
    provenance = str(row.get("prefix_provenance") or "")
    prompt_blocks = blocks_for_tokens(orig_tokens, block_size)

    if keys is None and prefix_id is not None:
        keys = PrefixKeyChain(prefix_id, prompt_blocks)
        if source is None:
            source = "session_chain"

    if requested_blocks > 0:
        missing_identity = keys is None or len(keys) < requested_blocks
        if missing_identity and prefix_id is not None and keys is None:
            keys = PrefixKeyChain(prefix_id, prompt_blocks)
            missing_identity = len(keys) < requested_blocks
        if missing_identity:
            if not allow_derived_prefix:
                raise ValueError(
                    f"trace[{idx}]: cached_toks={cached_i} requires block-aligned "
                    "prefix_keys (or prefix_id); prefix identity is missing "
                    f"(prefix_source={source!r})"
                )
            prefix_id = prefix_id or f"derived:req:{idx}"
            keys = PrefixKeyChain(prefix_id, prompt_blocks)
            source = source or "derived"
            provenance = provenance or "derived_missing_prefix_identity"
        if source is None:
            source = "session_chain" if prefix_id else "block_hash"
        source = str(source)
        if strict_prefix_identity:
            if source == "derived" and not allow_derived_prefix:
                raise ValueError(
                    f"trace[{idx}]: prefix_source='derived' is rejected on the "
                    "high-fidelity path (pass allow_derived_prefix=True only "
                    "for exploratory runs)"
                )
            if source not in ("session_chain", "block_hash", "derived"):
                raise ValueError(f"trace[{idx}]: invalid prefix_source {source!r}")
            if keys is None or len(keys) < requested_blocks:
                raise ValueError(
                    f"trace[{idx}]: prefix_keys length is too short for "
                    f"{requested_blocks} requested cached blocks"
                )
    else:
        if source is None:
            source = "session_chain" if (prefix_id is not None or keys is not None) else "none"
        source = str(source)
        if source == "derived" and strict_prefix_identity and not allow_derived_prefix:
            # No cached tokens requested: safe to ignore derived provenance.
            source = "none"

    uncached_i = max(0, int(orig_tokens) - cached_i)
    return {
        "cached_tokens": cached_i,
        "requested_cached_blocks": requested_blocks,
        "uncached_prompt_tokens": uncached_i,
        "prefix_id": prefix_id,
        "prefix_keys": keys,
        "prefix_source": str(source),
        "prefix_provenance": provenance,
    }


def run_vllm_cb_pool(
    lib: Any,
    trace: list[dict],
    arrivals_ns: list[float],
    limits: dict,
    pass_cache: Any,
    *,
    exact_tokens: bool = True,
    scheduler_config: dict | None = None,
    prefill_config: dict | None = None,
    memory_config: dict | None = None,
    tp: int = 1,
    pp: int = 1,
    model_params: dict | None = None,
    release_after: dict[int, tuple[int, float]] | None = None,
    stop_admission_ns: float | None = None,
) -> dict:
    """Run vLLM-style dynamic KV-block continuous batching with optional Chunked Prefill."""
    scfg = dict(
        kv_admission_mode="vllm_recompute",
        block_size=16,
        max_running_requests=256,
        admission_watermark=0.88,
        resume_watermark=0.85,
        lookahead_blocks_per_req=1,
        single_req_oom_policy="abort",
        slo_tpot_guard_ms=None,
        slo_guard_margin=0.95,
        kv_block_basis="orig_prompt",
        strict_prefix_identity=True,
        allow_derived_prefix=False,
    )
    if scheduler_config:
        scfg.update(scheduler_config)

    pcfg = dict(
        prefill_mode="monolithic",
        prefill_chunk_tokens=1024,
        interleave_decode_steps_per_chunk=1,
    )
    if prefill_config:
        pcfg.update(prefill_config)

    mcfg = dict(
        kv_tier_policy="hbm_only",
        hbf_kv_spill_cap_gb=0.0,
        kv_capacity_override_bytes=None,
    )
    if memory_config:
        mcfg.update(memory_config)

    mode = scfg["kv_admission_mode"]
    if mode not in ("conservative", "vllm_recompute"):
        raise ValueError(f"unsupported kv_admission_mode {mode!r}; legacy fixed_batch is not allowed on the DataFlow path")
    kv_block_basis = str(scfg.get("kv_block_basis", "orig_prompt")).lower()
    if kv_block_basis != "orig_prompt":
        raise ValueError(
            f"kv_block_basis={kv_block_basis!r} is not allowed on the high-fidelity path; "
            "prefix hits must be realized through the shared PrefixKVCache, not by shrinking input_toks"
        )
    strict_prefix_identity = bool(scfg.get("strict_prefix_identity", True))
    allow_derived_prefix = bool(scfg.get("allow_derived_prefix", False))
    block_size = int(scfg["block_size"])
    max_running = int(scfg["max_running_requests"])
    adm_wm = float(scfg["admission_watermark"])
    res_wm = float(scfg["resume_watermark"])
    lookahead = int(scfg["lookahead_blocks_per_req"])
    oom_policy = scfg["single_req_oom_policy"]
    slo_guard_ms = scfg["slo_tpot_guard_ms"]
    slo_margin = float(scfg["slo_guard_margin"])

    prefill_mode = pcfg["prefill_mode"]
    if prefill_mode not in ("monolithic", "interleaved_chunk"):
        raise ValueError(f"unsupported prefill_mode {prefill_mode!r}; hybrid_approx is not allowed on the DataFlow path")
    chunk_tokens = int(pcfg["prefill_chunk_tokens"])
    interleave_k = max(1, int(pcfg["interleave_decode_steps_per_chunk"]))

    prefill_max_reqs = int(limits.get("prefill_max_requests", 8))
    prefill_max_toks = int(limits.get("prefill_max_tokens", 8192))

    # Compute per-rank KV hard budget and total blocks
    kv_per_token = lib.kv_per_token
    spill_bytes = (
        int(round(float(mcfg["hbf_kv_spill_cap_gb"]) * 1_000_000_000))
        if mcfg["kv_tier_policy"] == "hbm_plus_hbf_cap"
        else 0
    )
    kv_hard_budget: dict[Any, int] = {}
    bytes_per_block: dict[Any, int] = {}
    blocks_by_rank: dict[Any, int] = {}
    for r, unit in kv_per_token.items():
        base_cap = (
            int(mcfg["kv_capacity_override_bytes"])
            if mcfg["kv_capacity_override_bytes"] is not None
            else int(lib.kv_capacity[r])
        )
        kv_hard_budget[r] = max(0, base_cap + spill_bytes)
        bytes_per_block[r] = block_size * unit
        blocks_by_rank[r] = kv_hard_budget[r] // bytes_per_block[r] if bytes_per_block[r] > 0 else 0

    total_kv_blocks = min(blocks_by_rank.values()) if blocks_by_rank else 0
    if total_kv_blocks <= 0:
        raise ValueError(f"{lib.variant}: total_kv_blocks is 0 (budget={kv_hard_budget})")

    prefix_cache = PrefixKVCache(total_kv_blocks, policy="lru")

    phase_anchors = getattr(lib, "phase_anchors", None)
    prefill_anchors = sorted(phase_anchors["prefill"] if phase_anchors else lib.anchors)
    decode_anchors = sorted(phase_anchors["decode"] if phase_anchors else lib.anchors)

    def match_decode_anchor(tokens: int) -> int:
        idx = bisect_left(decode_anchors, max(1, tokens))
        if idx >= len(decode_anchors):
            return decode_anchors[-1]
        return decode_anchors[idx]

    def lookup_decode_duration(batch_count: int, mean_ctx_tokens: int):
        """Prefer batch-indexed decode pass cache (interpolated); fallback to legacy ctx-anchor lookup."""
        fn = getattr(pass_cache, "decode_duration_ns", None)
        if fn is not None:
            return fn(batch_count)
        anc = match_decode_anchor(mean_ctx_tokens)
        return _call_pass_duration(pass_cache, "decode", anc, batch_count)

    n = len(trace)
    release_after = release_after or {}
    successors: dict[int, list[tuple[int, float]]] = {}
    for child, (parent, delay) in release_after.items():
        if not 0 <= parent < child < n or delay < 0:
            raise ValueError("invalid closed-loop request dependency")
        successors.setdefault(parent, []).append((child, delay))
    arrivals = [(arrivals_ns[i], i) for i in range(n) if i not in release_after
                and (stop_admission_ns is None or arrivals_ns[i] < stop_admission_ns)]
    heapify(arrivals)
    speculative_commit = getattr(pass_cache, "speculative_commit", None)
    if speculative_commit and mode != "conservative":
        raise ValueError("speculative replay requires conservative KV reservation and separated steps")
    waiting: deque[RequestState] = deque()
    preempted: deque[RequestState] = deque()
    running: list[RequestState] = []

    now = 0.0
    private_used_blocks = 0
    peak_blocks = 0
    staging_peak: dict[str, int] = {}
    max_prefill_batch = 0
    max_prefill_tokens = 0
    max_decode_batch = 0
    max_distinct_active_prefixes = 0
    batch_count = 0
    tier_reads: Counter = Counter()
    batch_sizes: Counter = Counter()

    kv_blocked_admissions = 0
    slo_blocked_admissions = 0
    preemption_count = 0
    recompute_prefill_steps = 0
    total_effective_prefill_tokens = 0
    total_recomputed_tokens = 0
    prefix_recompute_tokens = 0
    oom_aborted_requests = 0
    decode_steps_since_chunk = interleave_k  # allow first chunk immediately

    results: list[dict | None] = [None] * n

    def total_occupied_blocks() -> int:
        return private_used_blocks + prefix_cache.occupancy_blocks

    def observe_peak_and_prefixes() -> None:
        nonlocal peak_blocks, max_distinct_active_prefixes
        occ = total_occupied_blocks()
        if occ > peak_blocks:
            peak_blocks = occ
        active = {r.prefix_id for r in running if r.prefix_id is not None}
        if len(active) > max_distinct_active_prefixes:
            max_distinct_active_prefixes = len(active)

    def private_blocks_needed_for_step(req: RequestState) -> int:
        if mode == "conservative":
            return req.allocated_blocks
        if req.prefilled_tokens < req.effective_prompt_tokens:
            if prefill_mode == "monolithic":
                next_tok = req.effective_prompt_tokens
            else:
                next_tok = min(req.effective_prompt_tokens, req.prefilled_tokens + chunk_tokens)
            return blocks_for_tokens(next_tok, block_size)
        next_private_tokens = req.uncached_prompt_tokens + req.decoded_tokens + 1
        return blocks_for_tokens(next_private_tokens, block_size)

    def calc_running_step_delta() -> int:
        if mode == "conservative":
            return 0
        delta = 0
        for r in running:
            need = private_blocks_needed_for_step(r)
            if need > r.allocated_blocks:
                delta += (need - r.allocated_blocks)
        return delta

    def slo_allows_admission(running_cnt: int) -> bool:
        if slo_guard_ms is None or running_cnt <= 0:
            return True
        b_next = running_cnt + 1
        mean_ctx = int(round(
            sum(max(1, r.orig_prompt_tokens + r.decoded_tokens) for r in running) / running_cnt
        ))
        anc = match_decode_anchor(mean_ctx)
        pred_ns, _, _ = lookup_decode_duration(b_next, mean_ctx)
        return (pred_ns / 1e6) <= (float(slo_guard_ms) * slo_margin)

    def admission_init_blocks(
        req: RequestState,
        *,
        is_resume: bool,
        uncached: int,
        compute_target: int,
    ) -> int:
        if mode == "conservative":
            return blocks_for_tokens(uncached + req.target_output_tokens, block_size)
        if req.prefilled and not is_resume:
            return blocks_for_tokens(uncached, block_size)
        if prefill_mode == "monolithic" or is_resume:
            return blocks_for_tokens(compute_target, block_size)
        return blocks_for_tokens(min(chunk_tokens, compute_target), block_size) if compute_target > 0 else 0

    def try_admit(cand: RequestState, *, is_resume: bool) -> tuple[bool, str]:
        nonlocal private_used_blocks, prefix_recompute_tokens
        if len(running) >= max_running:
            return False, "max_running"
        if not slo_allows_admission(len(running)):
            return False, "slo"

        keys = cand.prefix_keys
        match_limit = 0
        if keys is not None:
            match_limit = min(cand.requested_cached_blocks, len(keys))
        matched_blocks = prefix_cache.lookup(keys, limit=match_limit) if match_limit > 0 else 0
        if matched_blocks > 0:
            prefix_cache.pin(keys, matched_blocks, prefix_id=cand.prefix_id)

        matched_tokens = matched_blocks * block_size
        uncached = max(0, cand.orig_prompt_tokens - matched_tokens)
        recompute_extra = cand.decoded_tokens if is_resume else 0
        compute_target = uncached + recompute_extra
        init_b = admission_init_blocks(
            cand, is_resume=is_resume, uncached=uncached, compute_target=compute_target)

        running_growth = calc_running_step_delta() if mode == "vllm_recompute" else 0
        total_now = total_occupied_blocks()
        if len(running) == 0:
            allowed_limit = total_kv_blocks
        else:
            wm = res_wm if is_resume else adm_wm
            headroom = (len(running) + 1) * lookahead
            allowed_limit = min(int(total_kv_blocks * wm), total_kv_blocks - headroom)
        required = total_now + running_growth + init_b
        needed_evict = max(0, required - allowed_limit)
        evictable = prefix_cache.evictable_blocks
        if needed_evict > evictable:
            if matched_blocks > 0:
                prefix_cache.unpin(keys, matched_blocks)
            return False, "kv"

        if needed_evict > 0:
            evicted = prefix_cache.evict_to(prefix_cache.occupancy_blocks - needed_evict)
            if evicted < needed_evict:
                if matched_blocks > 0:
                    prefix_cache.unpin(keys, matched_blocks)
                return False, "kv"

        # Commit candidate admission state.
        cand.uncached_prompt_tokens = uncached
        cand.effective_prompt_tokens = compute_target
        cand.orig_effective_prompt_tokens = compute_target
        cand.realized_cached_tokens = matched_tokens
        cand.cached_prompt_tokens = matched_tokens
        cand.pinned_prefix_blocks = matched_blocks
        cand.allocated_blocks = init_b
        cand.prefilled_tokens = compute_target if (cand.prefilled and not is_resume) else 0
        private_used_blocks += init_b
        prefix_recompute_tokens += max(0, cand.requested_cached_tokens - matched_tokens)
        observe_peak_and_prefixes()
        return True, "ok"

    def finish_request(req: RequestState, finish_ns: float) -> None:
        nonlocal private_used_blocks
        if req.pinned_prefix_blocks > 0:
            prefix_cache.unpin(req.prefix_keys, req.pinned_prefix_blocks)
            req.pinned_prefix_blocks = 0
        freed_private = req.allocated_blocks
        private_used_blocks -= freed_private
        req.allocated_blocks = 0

        # Completed prompt blocks remain in the bounded prefix cache (LRU).
        if (
            req.prefix_keys is not None
            and not req.oom_aborted
            and req.prefilled_tokens >= req.effective_prompt_tokens
        ):
            allowed_sources = {"session_chain", "block_hash"}
            if allow_derived_prefix:
                allowed_sources.add("derived")
            if req.prefix_source in allowed_sources:
                commit_blocks = min(req.prompt_blocks, len(req.prefix_keys))
                if commit_blocks > 0:
                    prefix_cache.commit(
                        req.prefix_keys, commit_blocks, prefix_id=req.prefix_id)

        results[req.idx] = {
            "id": req.idx,
            "arrival_ns": req.arrival_ns,
            "start_ns": req.start_ns if req.start_ns is not None else req.arrival_ns,
            "finish_ns": finish_ns,
            "token_ns": req.tokens_ns,
            "prefill_before_first_token_ns": req.prefill_before_first_token_ns,
            "prefix_hit_tokens": req.realized_cached_tokens,
            "prefix_hit_tokens_requested": req.requested_cached_tokens,
            "prefix_source": req.prefix_source,
            "prefix_provenance": req.prefix_provenance,
            "prefix_id": req.prefix_id,
            "prompt_tokens": req.orig_prompt_tokens,
            "uncached_prompt_tokens": req.uncached_prompt_tokens,
            "preempt_count": req.preempt_count,
            "recomputed_tokens": req.recomputed_tokens,
            "oom_aborted": req.oom_aborted,
        }
        if hasattr(pass_cache, "remember_prefix") and not req.oom_aborted:
            pass_cache.remember_prefix(req.idx, 0)
        for child, delay in successors.get(req.idx, ()):
            arrival = max(arrivals_ns[child], finish_ns + delay)
            if stop_admission_ns is None or arrival < stop_admission_ns:
                heappush(arrivals, (arrival, child))

    while arrivals or waiting or preempted or running:
        # Advance clock if completely idle
        if not waiting and not preempted and not running:
            now = max(now, arrivals[0][0])
        while arrivals and arrivals[0][0] <= now:
            arrival, idx = heappop(arrivals)
            row = trace[idx]
            orig_tokens = int(row.get("input_toks", row.get("prompt_toks", 0)))
            if orig_tokens <= 0:
                raise ValueError(f"trace[{idx}]: input_toks must be positive")
            pmeta = _parse_prefix_fields(
                idx, row, orig_tokens, block_size,
                strict_prefix_identity=strict_prefix_identity,
                allow_derived_prefix=allow_derived_prefix,
            )
            waiting.append(RequestState(
                idx=idx,
                orig_prompt_tokens=orig_tokens,
                effective_prompt_tokens=-1,
                orig_effective_prompt_tokens=-1,
                uncached_prompt_tokens=pmeta["uncached_prompt_tokens"],
                requested_cached_tokens=pmeta["cached_tokens"],
                requested_cached_blocks=pmeta["requested_cached_blocks"],
                prefix_id=pmeta["prefix_id"],
                prefix_keys=pmeta["prefix_keys"],
                prefix_source=pmeta["prefix_source"],
                prefix_provenance=pmeta["prefix_provenance"],
                prompt_blocks=blocks_for_tokens(orig_tokens, block_size),
                target_output_tokens=int(row.get("output_toks", 0)),
                arrival_ns=float(arrival),
                prefilled=bool(row.get("prefilled", False)),
            ))

        # ------------------------------------------------------------------
        # Step 1: Running-first KV check + LRU cache eviction + LIFO preemption
        # ------------------------------------------------------------------
        preempted_this_step = False
        if mode == "vllm_recompute" and running:
            while True:
                needed = calc_running_step_delta()
                occ = total_occupied_blocks()
                if occ + needed <= total_kv_blocks:
                    break
                excess = occ + needed - total_kv_blocks
                # Prefer evicting unreferenced prefix cache blocks before preemption.
                evictable = prefix_cache.evictable_blocks
                if evictable > 0:
                    to_evict = min(evictable, excess)
                    evicted = prefix_cache.evict_to(prefix_cache.occupancy_blocks - to_evict)
                    if evicted > 0:
                        continue
                if len(running) <= 1:
                    victim = running.pop()
                    if oom_policy == "abort":
                        victim.oom_aborted = True
                        oom_aborted_requests += 1
                        finish_request(victim, now)
                    else:
                        # force_hbf_spill: allow single request to proceed
                        running.append(victim)
                    break
                # Prefer preempting the newest request that actually holds KV blocks
                v_idx = None
                for k_i in range(len(running) - 1, -1, -1):
                    if running[k_i].allocated_blocks > 0:
                        v_idx = k_i
                        break
                if v_idx is None:
                    break
                victim = running.pop(v_idx)
                private_used_blocks -= victim.allocated_blocks
                victim.allocated_blocks = 0
                if victim.pinned_prefix_blocks > 0:
                    prefix_cache.unpin(victim.prefix_keys, victim.pinned_prefix_blocks)
                    victim.pinned_prefix_blocks = 0
                cached = victim.prefilled_tokens + victim.decoded_tokens
                victim.recomputed_tokens += cached
                total_recomputed_tokens += cached
                victim.prefilled_tokens = 0
                victim.preempt_count += 1
                preemption_count += 1
                preempted.appendleft(victim)
                preempted_this_step = True

        # ------------------------------------------------------------------
        # Step 2: Admission (cooldown if preempted this step)
        # ------------------------------------------------------------------
        if not preempted_this_step:
            # 2a. Resume preempted requests first
            while preempted:
                cand = preempted[0]
                ok, reason = try_admit(cand, is_resume=True)
                if ok:
                    preempted.popleft()
                    running.append(cand)
                    observe_peak_and_prefixes()
                else:
                    if reason == "kv":
                        kv_blocked_admissions += 1
                    elif reason == "slo":
                        slo_blocked_admissions += 1
                    break

            # 2b. Admit new waiting requests only when preempted queue is empty
            if not preempted:
                while waiting:
                    cand = waiting[0]
                    ok, reason = try_admit(cand, is_resume=False)
                    if ok:
                        waiting.popleft()
                        running.append(cand)
                        observe_peak_and_prefixes()
                    else:
                        if reason == "kv":
                            kv_blocked_admissions += 1
                        elif reason == "slo":
                            slo_blocked_admissions += 1
                        break

        if not running:
            # Handle single-request OOM if waiting/preempted cannot fit even an empty pool
            if preempted or waiting:
                q = preempted if preempted else waiting
                cand = q.popleft()
                cand.oom_aborted = True
                oom_aborted_requests += 1
                finish_request(cand, now)
                continue
            continue

        # ------------------------------------------------------------------
        # Step 3: Select execution batch & advance clock
        # ------------------------------------------------------------------
        prefilling = [r for r in running if r.prefilled_tokens < r.effective_prompt_tokens]
        decoding = [r for r in running if r.prefilled_tokens >= r.effective_prompt_tokens]

        # Decide whether to run Prefill or Decode this step
        do_prefill = False
        if prefilling and not decoding:
            do_prefill = True
        elif prefilling and decoding:
            if prefill_mode == "monolithic":
                do_prefill = True
            else:
                do_prefill = (decode_steps_since_chunk >= interleave_k)

        if do_prefill:
            p_batch = []
            tok_limit = prefill_max_toks if prefill_mode == "monolithic" else chunk_tokens
            c_used = 0
            for r in prefilling:
                if len(p_batch) >= prefill_max_reqs:
                    break
                rem = r.effective_prompt_tokens - r.prefilled_tokens
                if prefill_mode == "monolithic":
                    if p_batch and c_used + rem > tok_limit:
                        break
                    c = rem
                else:
                    if c_used >= tok_limit:
                        break
                    c = min(rem, tok_limit - c_used)
                p_batch.append((r, c, r.prefilled_tokens))
                c_used += c

            base_dur, sp, reads = _interp_prefill_pass(pass_cache, prefill_anchors, max(1, c_used))
            prefix_delta = 0.0
            for r, c, p in p_batch:
                hit = r.realized_cached_tokens
                if hit <= 0:
                    continue
                fn = getattr(pass_cache, "prefix_duration", None)
                if fn is not None:
                    prefix_delta += fn(c, p, hit, r.idx)
            dur_ns = base_dur + prefix_delta

            batch_count += 1
            max_prefill_batch = max(max_prefill_batch, len(p_batch))
            max_prefill_tokens = max(max_prefill_tokens,
                                     sum(c for _, c, _ in p_batch))
            tier_reads.update(reads)
            batch_sizes[f"prefill:{len(p_batch)}"] += 1
            for k, v in sp.items():
                staging_peak[k] = max(staging_peak.get(k, 0), v)
            decode_steps_since_chunk = 0

            start_t = now
            now += dur_ns
            finished_reqs = set()
            for r, c, _ in p_batch:
                if r.start_ns is None:
                    r.start_ns = start_t
                if not r.tokens_ns:
                    r.prefill_before_first_token_ns += dur_ns
                if r.decoded_tokens > 0:
                    recompute_prefill_steps += 1
                r.prefilled_tokens += c
                total_effective_prefill_tokens += c
                if mode == "vllm_recompute":
                    need_b = blocks_for_tokens(r.prefilled_tokens, block_size)
                    if need_b > r.allocated_blocks:
                        private_used_blocks += (need_b - r.allocated_blocks)
                        r.allocated_blocks = need_b
                if r.prefilled_tokens >= r.effective_prompt_tokens:
                    if r.decoded_tokens == 0:
                        r.tokens_ns.append(now)
                        r.decoded_tokens = 1 if exact_tokens else 0
                        if r.decoded_tokens >= r.target_output_tokens:
                            finish_request(r, now)
                            finished_reqs.add(r.idx)
            if finished_reqs:
                running = [r for r in running if r.idx not in finished_reqs]
        else:
            # Decode step
            b_dec = len(decoding)
            batch_count += 1
            max_decode_batch = max(max_decode_batch, b_dec)
            mean_ctx = int(round(
                sum(r.orig_prompt_tokens + r.decoded_tokens for r in decoding) / b_dec
            ))
            dur_ns, sp, reads = lookup_decode_duration(b_dec, mean_ctx)
            tier_reads.update(reads)
            batch_sizes[f"decode:{b_dec}"] += 1
            for k, v in sp.items():
                staging_peak[k] = max(staging_peak.get(k, 0), v)
            decode_steps_since_chunk += 1

            now += dur_ns
            finished_reqs = set()
            for r in decoding:
                if r.start_ns is None:
                    r.start_ns = now
                committed = (speculative_commit(r.idx, r.decoded_tokens, r.target_output_tokens)
                             if speculative_commit else 1)
                r.tokens_ns.extend([now] * committed)
                r.decoded_tokens += committed
                if mode == "vllm_recompute":
                    private_tokens = r.uncached_prompt_tokens + r.decoded_tokens
                    need_b = blocks_for_tokens(private_tokens, block_size)
                    if need_b > r.allocated_blocks:
                        private_used_blocks += (need_b - r.allocated_blocks)
                        r.allocated_blocks = need_b
                if r.decoded_tokens >= r.target_output_tokens:
                    finish_request(r, now)
                    finished_reqs.add(r.idx)
            if finished_reqs:
                running = [r for r in running if r.idx not in finished_reqs]

        # Invariant check after every step
        assert private_used_blocks == sum(r.allocated_blocks for r in running), (
            f"block conservation violated: private_used={private_used_blocks}, "
            f"sum={sum(r.allocated_blocks for r in running)}"
        )
        assert total_occupied_blocks() <= total_kv_blocks, (
            f"KV capacity violated: cache={prefix_cache.occupancy_blocks}, "
            f"private={private_used_blocks}, total={total_kv_blocks}"
        )
        observe_peak_and_prefixes()

    # End-of-simulation invariant check (persistent prefix cache blocks are allowed)
    assert private_used_blocks == 0, (
        f"KV block leak at end of simulation: private_used_blocks={private_used_blocks}"
    )
    assert total_occupied_blocks() <= total_kv_blocks

    valid_results = [r for r in results if r is not None]
    makespan_ns = (
        max(r["finish_ns"] for r in valid_results) - min(r["arrival_ns"] for r in valid_results)
        if valid_results
        else 0.0
    )
    kv_peak_bytes = {r: peak_blocks * bytes_per_block[r] for r in kv_per_token}
    preempted_reqs = sum(1 for r in valid_results if r.get("preempt_count", 0) > 0)
    kv_util_peak = round(peak_blocks / float(total_kv_blocks), 4) if total_kv_blocks > 0 else 0.0
    requested_prefix_total = sum(int(r.get("prefix_hit_tokens_requested", 0)) for r in valid_results)
    realized_prefix_total = sum(int(r.get("prefix_hit_tokens", 0)) for r in valid_results)
    four_d_summary = (pass_cache.four_d_summary() if callable(getattr(pass_cache, "four_d_summary", None))
                      else {})
    four_d_row = next((row for row in trace if isinstance(row, dict)
                       and (row.get("four_d_profile_sha256") or row.get("four_d_input_sha256"))), {})
    four_d_profile = (four_d_summary.get("four_d_profile_sha256")
                      or four_d_row.get("four_d_profile_sha256"))
    four_d_snapshot = (four_d_summary.get("four_d_snapshot_sha256")
                       or four_d_row.get("four_d_input_sha256"))

    return {
        "requests": results,
        "makespan_ns": makespan_ns,
        "drained_tick_ns": now,
        "kv_peak_bytes": kv_peak_bytes,
        "staging_peak_slots": staging_peak,
        "max_prefill_batch": max_prefill_batch,
        "max_prefill_tokens": max_prefill_tokens,
        "max_decode_batch": max_decode_batch,
        "batch_count": batch_count,
        "batch_sizes": dict(batch_sizes),
        "tier_read_bytes": dict(tier_reads),
        "kv_budget_bytes": int(sum(kv_hard_budget.values())),
        "spill_bytes": int(spill_bytes),
        "kv_blocked_admissions": kv_blocked_admissions,
        "slo_blocked_admissions": slo_blocked_admissions,
        "preemption_count": preemption_count,
        "preempted_req_ratio": round(preempted_reqs / float(n), 4) if n else 0.0,
        "recompute_tokens_ratio": (
            round(total_recomputed_tokens / float(total_effective_prefill_tokens), 4)
            if total_effective_prefill_tokens > 0
            else 0.0
        ),
        "recompute_prefill_steps": recompute_prefill_steps,
        "total_recomputed_tokens": total_recomputed_tokens,
        "total_effective_prefill_tokens": total_effective_prefill_tokens,
        "kv_util_peak": kv_util_peak,
        "total_kv_blocks": total_kv_blocks,
        "oom_aborted_requests": oom_aborted_requests,
        "prefix_hit_tokens_requested": requested_prefix_total,
        "prefix_hit_tokens_realized": realized_prefix_total,
        "prefix_hit_rate_realized": (
            round(realized_prefix_total / float(requested_prefix_total), 4)
            if requested_prefix_total > 0 else 0.0
        ),
        "prefix_recompute_tokens": prefix_recompute_tokens,
        "prefix_cache_evictions": prefix_cache.eviction_count,
        "prefix_resident_blocks": prefix_cache.occupancy_blocks,
        "max_distinct_active_prefixes": max_distinct_active_prefixes,
        "four_d_schema": 1,
        "four_d_profile_sha256": four_d_profile,
        "four_d_snapshot_sha256": four_d_snapshot,
        "four_d_snapshot_count": int(four_d_summary.get("four_d_snapshot_count", 0) or 0),
        "four_d_missing_snapshots": int(four_d_summary.get("four_d_missing_snapshots", 0) or 0),
        "four_d_pass_failures": int(four_d_summary.get("four_d_pass_failures", 0) or 0),
        "four_d_c1_expert_layers": sum(int(row.get("four_d_c1_layers", 0) or 0)
                                       for row in trace if isinstance(row, dict)),
        "four_d_c2_prefix_pages": sum(int(row.get("four_d_c2_prefix_pages", row.get("lcp_hit_pages", 0)) or 0)
                                      for row in trace if isinstance(row, dict)),
        "four_d_c3_sparse_layers": sum(int(row.get("four_d_c3_sparse_layers", 0) or 0)
                                       for row in trace if isinstance(row, dict)),
        "four_d_c4_specdec_rounds": sum(int(row.get("four_d_c4_rounds", 0) or 0)
                                        for row in trace if isinstance(row, dict)),
    }
