"""vLLM-style dynamic KV-block scheduler with LIFO preemption and Chunked Prefill.

Implements:
- Configurable HBM KV budget (hbm_only / hbm_plus_hbf_cap) with PagedAttention
  block accounting (block_size=16).
- Three kv_admission_mode options:
  * "fixed_batch": delegates to legacy appendix_e_runner.run_single_pool_cb
  * "conservative": full-lifecycle (input + output) block reservation, 0 preemption
  * "vllm_recompute": per-step block growth, dual-watermark hysteresis, LIFO
    preemption & recompute, plus optional SLO TPOT admission guard.
- Three prefill_mode options:
  * "monolithic": whole-prompt prefill
  * "interleaved_chunk": chunked prefill interleaved with decode (1:K) +
    per-rank prefix Attention delta
  * "hybrid_approx": approximate Sarathi-Serve piggyback step sharing 1x weight
    read between decode and prefill chunk.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass, field
import math
from typing import Any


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

    effective_prompt_tokens: int = 0
    prefilled_tokens: int = 0
    decoded_tokens: int = 0
    allocated_blocks: int = 0
    swapped_blocks: int = 0  # Reserved for future vllm_swap

    start_ns: float | None = None
    tokens_ns: list[float] = field(default_factory=list)
    preempt_count: int = 0
    recomputed_tokens: int = 0
    oom_aborted: bool = False
    prefilled: bool = False

    def __post_init__(self) -> None:
        if self.effective_prompt_tokens <= 0:
            self.effective_prompt_tokens = self.orig_prompt_tokens
        if self.prefilled:
            # Decode-only replay: the context KV is already resident, skip prefill.
            self.prefilled_tokens = self.orig_prompt_tokens


def _interp_prefill_pass(pass_cache: Any, anchors: list[int], tokens: int) -> tuple[float, dict, dict]:
    """Interpolate single-pass prefill duration and tier reads between adjacent anchors."""
    tokens = max(1, int(tokens))
    if tokens <= anchors[0]:
        return pass_cache.pass_duration("prefill", anchors[0], 1)
    if tokens >= anchors[-1]:
        return pass_cache.pass_duration("prefill", anchors[-1], 1)
    idx = bisect_left(anchors, tokens)
    if anchors[idx] == tokens:
        return pass_cache.pass_duration("prefill", anchors[idx], 1)
    a_lo = anchors[idx - 1]
    a_hi = anchors[idx]
    alpha = (tokens - a_lo) / float(a_hi - a_lo)
    d_lo, sp_lo, r_lo = pass_cache.pass_duration("prefill", a_lo, 1)
    d_hi, sp_hi, r_hi = pass_cache.pass_duration("prefill", a_hi, 1)
    dur = d_lo + alpha * (d_hi - d_lo)
    sp = {k: max(sp_lo.get(k, 0), sp_hi.get(k, 0)) for k in set(sp_lo) | set(sp_hi)}
    reads = {}
    for k in set(r_lo) | set(r_hi):
        reads[k] = int(round(r_lo.get(k, 0) + alpha * (r_hi.get(k, 0) - r_lo.get(k, 0))))
    return dur, sp, reads


def _rank_bw_eff(lib: Any, rank: Any) -> float:
    cfg = getattr(lib, "hbm_configs", {}).get(rank)
    if isinstance(cfg, dict):
        peak = float(cfg.get("peak_Bps", 2.666667e12))
        eff = float(cfg.get("eff_read", 0.88))
        return max(1e9, peak * eff)
    return 2.346e12


def _prefix_attn_delta_ns(
    lib: Any,
    chunk_tokens: int,
    prefix_tokens: int,
    tp: int = 1,
    pp: int = 1,
    model_params: dict | None = None,
) -> float:
    """Per-rank incremental time for chunk queries attending to cached prefix KV."""
    if chunk_tokens <= 0 or prefix_tokens <= 0:
        return 0.0
    mp = model_params or DEFAULT_MODEL_PARAMS
    l_local = mp["num_layers"] / max(1, pp)
    hq_local = mp["q_heads"] / max(1, tp)
    hd = mp["head_dim"]
    flops_eff = mp["flops_eff"]

    max_delta = 0.0
    for rank, kv_tok_bytes in lib.kv_per_token.items():
        bw = _rank_bw_eff(lib, rank)
        t_mem_ns = (prefix_tokens * kv_tok_bytes / bw) * 1e9
        t_comp_ns = (4.0 * l_local * chunk_tokens * prefix_tokens * hq_local * hd / flops_eff) * 1e9
        max_delta = max(max_delta, t_mem_ns, t_comp_ns)
    return max_delta


def _decode_kv_attn_delta_ns(
    lib: Any,
    decode_batch: int,
    sum_decode_ctx: int,
    tp: int = 1,
    pp: int = 1,
    model_params: dict | None = None,
) -> float:
    """Per-rank incremental time for B decode tokens reading KV & computing attention (no weight read)."""
    if decode_batch <= 0 or sum_decode_ctx <= 0:
        return 0.0
    mp = model_params or DEFAULT_MODEL_PARAMS
    l_local = mp["num_layers"] / max(1, pp)
    hq_local = mp["q_heads"] / max(1, tp)
    hd = mp["head_dim"]
    flops_eff = mp["flops_eff"]

    max_delta = 0.0
    for rank, kv_tok_bytes in lib.kv_per_token.items():
        bw = _rank_bw_eff(lib, rank)
        t_mem_ns = (sum_decode_ctx * kv_tok_bytes / bw) * 1e9
        t_comp_ns = (4.0 * l_local * sum_decode_ctx * hq_local * hd / flops_eff) * 1e9
        max_delta = max(max_delta, t_mem_ns, t_comp_ns)
    return max_delta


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
    block_size = int(scfg["block_size"])
    max_running = int(scfg["max_running_requests"])
    adm_wm = float(scfg["admission_watermark"])
    res_wm = float(scfg["resume_watermark"])
    lookahead = int(scfg["lookahead_blocks_per_req"])
    oom_policy = scfg["single_req_oom_policy"]
    slo_guard_ms = scfg["slo_tpot_guard_ms"]
    slo_margin = float(scfg["slo_guard_margin"])

    prefill_mode = pcfg["prefill_mode"]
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

    phase_anchors = getattr(lib, "phase_anchors", None)
    prefill_anchors = sorted(phase_anchors["prefill"] if phase_anchors else lib.anchors)
    decode_anchors = sorted(phase_anchors["decode"] if phase_anchors else lib.anchors)

    def match_decode_anchor(tokens: int) -> int:
        idx = bisect_left(decode_anchors, max(1, tokens))
        if idx >= len(decode_anchors):
            return decode_anchors[-1]
        return decode_anchors[idx]

    n = len(trace)
    order = sorted(range(n), key=lambda i: (arrivals_ns[i], i))
    waiting: deque[RequestState] = deque()
    preempted: deque[RequestState] = deque()
    running: list[RequestState] = []

    next_ptr = 0
    now = 0.0
    used_blocks = 0
    peak_blocks = 0
    staging_peak: dict[str, int] = {}
    max_prefill_batch = 0
    max_prefill_tokens = 0
    max_decode_batch = 0
    batch_count = 0
    tier_reads: Counter = Counter()
    batch_sizes: Counter = Counter()

    kv_blocked_admissions = 0
    slo_blocked_admissions = 0
    preemption_count = 0
    recompute_prefill_steps = 0
    total_effective_prefill_tokens = 0
    total_recomputed_tokens = 0
    oom_aborted_requests = 0
    decode_steps_since_chunk = interleave_k  # allow first chunk immediately

    results: list[dict | None] = [None] * n

    def calc_admission_blocks(req: RequestState, is_resume: bool) -> int:
        if mode == "conservative":
            return blocks_for_tokens(req.orig_prompt_tokens + req.target_output_tokens, block_size)
        if prefill_mode == "monolithic" or is_resume:
            return blocks_for_tokens(req.effective_prompt_tokens, block_size)
        return blocks_for_tokens(min(chunk_tokens, req.effective_prompt_tokens), block_size)

    def slo_allows_admission(running_cnt: int) -> bool:
        if slo_guard_ms is None or running_cnt <= 0:
            return True
        b_next = running_cnt + 1
        mean_ctx = int(round(
            sum(max(1, r.prefilled_tokens + r.decoded_tokens) for r in running) / running_cnt
        ))
        anc = match_decode_anchor(mean_ctx)
        pred_ns, _, _ = pass_cache.pass_duration("decode", anc, b_next)
        return (pred_ns / 1e6) <= (float(slo_guard_ms) * slo_margin)

    def can_admit(used_plus_pending: int, req_init_blocks: int, running_cnt: int, is_resume: bool) -> tuple[bool, str]:
        if running_cnt >= max_running:
            return False, "max_running"
        # Single-request deadlock guard when pool is completely empty
        if running_cnt == 0:
            if req_init_blocks <= total_kv_blocks:
                return True, "ok"
            return False, "kv"
        wm = res_wm if is_resume else adm_wm
        if (used_plus_pending + req_init_blocks) > int(total_kv_blocks * wm):
            return False, "kv"
        min_headroom = (running_cnt + 1) * lookahead
        if (total_kv_blocks - (used_plus_pending + req_init_blocks)) < min_headroom:
            return False, "kv"
        if not slo_allows_admission(running_cnt):
            return False, "slo"
        return True, "ok"

    def finish_request(req: RequestState, finish_ns: float) -> None:
        nonlocal used_blocks
        used_blocks -= req.allocated_blocks
        req.allocated_blocks = 0
        results[req.idx] = {
            "id": req.idx,
            "arrival_ns": req.arrival_ns,
            "start_ns": req.start_ns if req.start_ns is not None else req.arrival_ns,
            "finish_ns": finish_ns,
            "token_ns": req.tokens_ns,
            "preempt_count": req.preempt_count,
            "recomputed_tokens": req.recomputed_tokens,
            "oom_aborted": req.oom_aborted,
        }

    def calc_running_step_delta() -> int:
        if mode == "conservative":
            return 0
        delta = 0
        for r in running:
            if r.prefilled_tokens < r.effective_prompt_tokens:
                if prefill_mode == "monolithic":
                    next_cached = r.effective_prompt_tokens
                else:
                    next_cached = min(r.effective_prompt_tokens, r.prefilled_tokens + chunk_tokens)
            else:
                next_cached = r.effective_prompt_tokens + r.decoded_tokens + 1
            need = blocks_for_tokens(next_cached, block_size)
            if need > r.allocated_blocks:
                delta += (need - r.allocated_blocks)
        return delta

    while next_ptr < n or waiting or preempted or running:
        # Advance clock if completely idle
        if not waiting and not preempted and not running:
            now = max(now, float(arrivals_ns[order[next_ptr]]))
        while next_ptr < n and arrivals_ns[order[next_ptr]] <= now:
            idx = order[next_ptr]
            row = trace[idx]
            waiting.append(RequestState(
                idx=idx,
                orig_prompt_tokens=int(row["input_toks"]),
                target_output_tokens=int(row["output_toks"]),
                arrival_ns=float(arrivals_ns[idx]),
                prefilled=bool(row.get("prefilled", False)),
            ))
            next_ptr += 1

        # ------------------------------------------------------------------
        # Step 1: Running-first KV check + LIFO preemption (vllm_recompute)
        # ------------------------------------------------------------------
        preempted_this_step = False
        if mode == "vllm_recompute" and running:
            while True:
                needed = calc_running_step_delta()
                if used_blocks + needed <= total_kv_blocks:
                    break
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
                victim = running.pop()
                used_blocks -= victim.allocated_blocks
                victim.allocated_blocks = 0
                cached = victim.prefilled_tokens + victim.decoded_tokens
                victim.recomputed_tokens += cached
                total_recomputed_tokens += cached
                victim.effective_prompt_tokens = victim.orig_prompt_tokens + victim.decoded_tokens
                victim.prefilled_tokens = 0
                victim.preempt_count += 1
                preemption_count += 1
                preempted.appendleft(victim)
                preempted_this_step = True

        # ------------------------------------------------------------------
        # Step 2: Admission (cooldown if preempted this step; track pending!)
        # ------------------------------------------------------------------
        if not preempted_this_step:
            pending_blocks = 0
            # 2a. Resume preempted requests first
            while preempted:
                cand = preempted[0]
                init_b = calc_admission_blocks(cand, is_resume=True)
                ok, reason = can_admit(used_blocks + pending_blocks, init_b, len(running), is_resume=True)
                if ok:
                    preempted.popleft()
                    if mode == "conservative":
                        cand.allocated_blocks = init_b
                        used_blocks += init_b
                    else:
                        pending_blocks += init_b
                    running.append(cand)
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
                    init_b = calc_admission_blocks(cand, is_resume=False)
                    ok, reason = can_admit(used_blocks + pending_blocks, init_b, len(running), is_resume=False)
                    if ok:
                        waiting.popleft()
                        if mode == "conservative":
                            cand.allocated_blocks = init_b
                            used_blocks += init_b
                        else:
                            pending_blocks += init_b
                        running.append(cand)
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

        run_hybrid = (prefill_mode == "hybrid_approx" and prefilling and decoding)
        if run_hybrid:
            # Hybrid piggyback step: all decoding (B tokens) + up to (chunk_tokens - B) prefill tokens
            b_dec = len(decoding)
            c_budget = max(0, chunk_tokens - b_dec)
            p_batch: list[tuple[RequestState, int, int]] = []  # (req, chunk_c, prefix_p)
            c_used = 0
            for r in prefilling:
                if len(p_batch) >= prefill_max_reqs or c_used >= c_budget:
                    break
                rem = r.effective_prompt_tokens - r.prefilled_tokens
                c = min(rem, c_budget - c_used)
                if c <= 0:
                    break
                p_batch.append((r, c, r.prefilled_tokens))
                c_used += c

            tot_tokens = b_dec + c_used
            base_dur, sp, reads = _interp_prefill_pass(pass_cache, prefill_anchors, tot_tokens)
            # Prefix attention delta for prefill chunks
            prefix_delta = 0.0
            for _, c, p in p_batch:
                prefix_delta += _prefix_attn_delta_ns(lib, c, p, tp=tp, pp=pp, model_params=model_params)
            # Decode KV attention delta (no weight read!)
            sum_dec_ctx = sum(r.orig_prompt_tokens + r.decoded_tokens for r in decoding)
            dec_delta = _decode_kv_attn_delta_ns(lib, b_dec, sum_dec_ctx, tp=tp, pp=pp, model_params=model_params)
            dur_ns = base_dur + prefix_delta + dec_delta

            batch_count += 1
            max_decode_batch = max(max_decode_batch, b_dec)
            if p_batch:
                max_prefill_batch = max(max_prefill_batch, len(p_batch))
                max_prefill_tokens = max(max_prefill_tokens,
                                         sum(c for _, c, _ in p_batch))
            tier_reads.update(reads)
            batch_sizes[f"hybrid:{b_dec}+{len(p_batch)}"] += 1
            for k, v in sp.items():
                staging_peak[k] = max(staging_peak.get(k, 0), v)

            start_t = now
            now += dur_ns

            # Advance prefill chunks
            finished_reqs: set[int] = set()
            for r, c, _ in p_batch:
                if r.start_ns is None:
                    r.start_ns = start_t
                if r.decoded_tokens > 0:
                    recompute_prefill_steps += 1
                r.prefilled_tokens += c
                total_effective_prefill_tokens += c
                if mode == "vllm_recompute":
                    need_b = blocks_for_tokens(r.prefilled_tokens, block_size)
                    if need_b > r.allocated_blocks:
                        used_blocks += (need_b - r.allocated_blocks)
                        r.allocated_blocks = need_b
                if r.prefilled_tokens >= r.effective_prompt_tokens:
                    if r.decoded_tokens == 0:
                        r.tokens_ns.append(now)
                        r.decoded_tokens = 1 if exact_tokens else 0
                        if r.decoded_tokens >= r.target_output_tokens:
                            finish_request(r, now)
                            finished_reqs.add(r.idx)

            # Advance decode requests
            for r in decoding:
                r.tokens_ns.append(now)
                r.decoded_tokens += 1
                if mode == "vllm_recompute":
                    need_b = blocks_for_tokens(r.orig_prompt_tokens + r.decoded_tokens, block_size)
                    if need_b > r.allocated_blocks:
                        used_blocks += (need_b - r.allocated_blocks)
                        r.allocated_blocks = need_b
                if r.decoded_tokens >= r.target_output_tokens:
                    finish_request(r, now)
                    finished_reqs.add(r.idx)

            if finished_reqs:
                running = [r for r in running if r.idx not in finished_reqs]

        else:
            # Decide whether to run Prefill or Decode this step
            do_prefill = False
            if prefilling and not decoding:
                do_prefill = True
            elif prefilling and decoding:
                if prefill_mode == "monolithic":
                    do_prefill = True  # legacy prefill-first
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

                base_dur, sp, reads = _interp_prefill_pass(pass_cache, prefill_anchors, c_used)
                prefix_delta = 0.0
                for _, c, p in p_batch:
                    prefix_delta += _prefix_attn_delta_ns(lib, c, p, tp=tp, pp=pp, model_params=model_params)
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
                    if r.decoded_tokens > 0:
                        recompute_prefill_steps += 1
                    r.prefilled_tokens += c
                    total_effective_prefill_tokens += c
                    if mode == "vllm_recompute":
                        need_b = blocks_for_tokens(r.prefilled_tokens, block_size)
                        if need_b > r.allocated_blocks:
                            used_blocks += (need_b - r.allocated_blocks)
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
                anc = match_decode_anchor(mean_ctx)
                dur_ns, sp, reads = pass_cache.pass_duration("decode", anc, b_dec)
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
                    r.tokens_ns.append(now)
                    r.decoded_tokens += 1
                    if mode == "vllm_recompute":
                        need_b = blocks_for_tokens(r.orig_prompt_tokens + r.decoded_tokens, block_size)
                        if need_b > r.allocated_blocks:
                            used_blocks += (need_b - r.allocated_blocks)
                            r.allocated_blocks = need_b
                    if r.decoded_tokens >= r.target_output_tokens:
                        finish_request(r, now)
                        finished_reqs.add(r.idx)
                if finished_reqs:
                    running = [r for r in running if r.idx not in finished_reqs]

        # Invariant check after every step
        assert used_blocks == sum(r.allocated_blocks for r in running), (
            f"block conservation violated: used={used_blocks}, "
            f"sum={sum(r.allocated_blocks for r in running)}"
        )
        if used_blocks > peak_blocks:
            peak_blocks = used_blocks

    # End-of-simulation invariant check
    assert used_blocks == 0, f"KV block leak at end of simulation: used_blocks={used_blocks}"

    valid_results = [r for r in results if r is not None]
    makespan_ns = (
        max(r["finish_ns"] for r in valid_results) - min(r["arrival_ns"] for r in valid_results)
        if valid_results
        else 0.0
    )
    kv_peak_bytes = {r: peak_blocks * bytes_per_block[r] for r in kv_per_token}
    preempted_reqs = sum(1 for r in valid_results if r.get("preempt_count", 0) > 0)
    kv_util_peak = round(peak_blocks / float(total_kv_blocks), 4) if total_kv_blocks > 0 else 0.0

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
        "kv_util_peak": kv_util_peak,
        "total_kv_blocks": total_kv_blocks,
        "oom_aborted_requests": oom_aborted_requests,
    }
