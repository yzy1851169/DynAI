#!/usr/bin/env python3
"""Appendix E multi-request concurrency scan runner.

Uses the C++ segmented offline dataflow replay engine (_dataflow_replay_cpp)
with shared C++ HbmCalibratedModel. Supports:
- independent mode (full concurrent event-graph replay)
- continuous_batching mode (merged local P/D single-execution-stream mutex,
  batch-level KV/collective/MoE analytical scaling, batch=1 0 ns degeneration)
- serial DP=16 replica dispatch (least-loaded / round-robin, no KV sharing)
- Azure conv 2023 1h (seed=7) sampling, P0 median (1020, 129), simultaneous,
  stagger (gap_ns = max(1, round(1e9 / (0.8 * mu_max)))), and poisson
  (rho * mu_max + uniform absolute QPS).
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from bisect import bisect_left
from collections import Counter
import copy
import fcntl
import heapq
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataflow_replay import PreparedSegmentReplay, replay_segments
from run_qwen_concurrency import CaptureLibrary, NS, input_trace
from run_dataflow import read_trace

# Qwen3-235B-A22B MoE parameters
MOE_NUM_EXPERTS = 128
MOE_TOP_K = 8

# Default SLO thresholds (ms) for Goodput / SLO attainment reporting
DEFAULT_SLO_TTFT_MS = 2000.0
DEFAULT_SLO_TPOT_MS = 100.0

# Differentiated N schedules per Appendix E
DEFAULT_COUNTS = {
    ("serial", "independent"): [1, 16, 64, 256, 512],
    ("serial", "continuous_batching"): [1, 16, 64, 256, 512],
    ("parallel", "independent"): [1, 4, 16],
    ("parallel", "continuous_batching"): [1, 4, 16, 64, 128],
}

CB_LIMITS = {
    "parallel": dict(prefill_max_requests=8, prefill_max_tokens=8192, decode_max_requests=16),
    "serial": dict(prefill_max_requests=4, prefill_max_tokens=8192, decode_max_requests=16),
}


def moe_expected_active_experts(batch_tokens: int,
                                num_experts: int = MOE_NUM_EXPERTS,
                                top_k: int = MOE_TOP_K) -> float:
    """Analytical expected unique active experts for batch_tokens under uniform routing."""
    if batch_tokens <= 0:
        return 0.0
    if batch_tokens == 1:
        return float(top_k)
    return num_experts * (1.0 - (1.0 - top_k / num_experts) ** batch_tokens)


def scale_decode_events(events: list[dict], batch_size: int,
                        moe_compute_windows: set | None = None) -> list[dict]:
    """Scale a single-request decode event template for a decode batch of size batch_size.

    Guarantees exact 1.0x (0 ns) identity when batch_size == 1.
    """
    if batch_size <= 1:
        return events
    moe_scale = moe_expected_active_experts(batch_size) / float(MOE_TOP_K)
    scaled = []
    for ev in events:
        row = dict(ev)
        kind = row.get("kind", "")
        group = str(row.get("group", "")).lower()
        ev_id = str(row.get("id", "")).lower()
        is_moe = ("moe" in group) or ("expert" in group) or ("moe" in ev_id) or ("expert" in ev_id)
        is_kv = ("kv" in group) or ("kv" in ev_id)
        is_net = any(k in group for k in ("allreduce", "alltoall", "allgather", "reducescatter", "p2p", "net", "comm"))
        if moe_compute_windows is not None:
            is_net = kind == "network"
            detail = row.get("detail", "")
            is_kv = detail.startswith(("kv:", "activation:"))
            is_moe = (row.get("rank"), row.get("release_ns")) in moe_compute_windows

        if kind == "compute":
            factor = moe_scale if is_moe else float(batch_size)
            row["duration_ns"] = row.get("duration_ns", 0) * factor
        elif is_kv:
            row["bytes"] = int(round(row.get("bytes", 0) * batch_size))
        elif is_net:
            row["bytes"] = int(round(row.get("bytes", 0) * batch_size))
        elif moe_compute_windows is None and is_moe and row.get("bytes", 0) > 0:
            row["bytes"] = int(round(row.get("bytes", 0) * moe_scale))
        scaled.append(row)
    return scaled


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def summarize_requests(req_results: list[dict],
                       makespan_ns: float,
                       slo_ttft_ms: float = DEFAULT_SLO_TTFT_MS,
                       slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS) -> dict:
    ttfts = []
    tpots = []
    itls = []
    e2es = []
    queues = []
    total_output_tokens = 0
    slo_pass = 0
    slo_pass_output_tokens = 0

    for r in req_results:
        arr = r["arrival_ns"]
        fin = r["finish_ns"]
        tokens = r.get("token_ticks_ns") or r.get("tokens_ns") or r.get("token_ns") or []
        e2e_ms = (fin - arr) / 1e6
        e2es.append(e2e_ms)
        q_ms = (r.get("start_ns", arr) - arr) / 1e6
        queues.append(q_ms)

        if tokens:
            ttft_ms = (tokens[0] - arr) / 1e6
            ttfts.append(ttft_ms)
            if len(tokens) > 1:
                step_itls = [(tokens[i] - tokens[i - 1]) / 1e6 for i in range(1, len(tokens))]
                itls.extend(step_itls)
                tpot_ms = (tokens[-1] - tokens[0]) / (1e6 * (len(tokens) - 1))
                tpots.append(tpot_ms)
            else:
                tpot_ms = 0.0
            total_output_tokens += len(tokens)
        else:
            ttft_ms = e2e_ms
            tpot_ms = 0.0
            ttfts.append(ttft_ms)

        if ttft_ms <= slo_ttft_ms and tpot_ms <= slo_tpot_ms:
            slo_pass += 1
            slo_pass_output_tokens += len(tokens)

    makespan_s = max(makespan_ns / 1e9, 1e-9)
    n = len(req_results)

    def dist(xs):
        return {
            "mean": round(statistics.fmean(xs), 4) if xs else None,
            "p50": round(percentile(xs, 0.50), 4) if xs else None,
            "p90": round(percentile(xs, 0.90), 4) if xs else None,
            "p99": round(percentile(xs, 0.99), 4) if xs else None,
        }

    return {
        "n": n,
        "makespan_ms": round(makespan_ns / 1e6, 4),
        "throughput_req_s": round(n / makespan_s, 4),
        "throughput_tok_s": round(total_output_tokens / makespan_s, 4),
        "goodput_req_s": round(slo_pass / makespan_s, 4),
        "goodput_tok_s": round(slo_pass_output_tokens / makespan_s, 4),
        "slo_attainment": round(slo_pass / n, 4) if n else 0.0,
        "ttft_ms": dist(ttfts),
        "tpot_ms": dist(tpots),
        "itl_ms": dist(itls),
        "e2e_ms": dist(e2es),
        "queue_ms": dist(queues),
    }


class BatchPassCache:
    """Memoizes single-pass _dataflow_replay_cpp executions for CB batches."""

    def __init__(self, lib: CaptureLibrary, *, scale_trace_fields: bool = False,
                 shared_cache: Path | None = None, fallback_cache: Path | None = None):
        self.lib = lib
        self.scale_trace_fields = scale_trace_fields
        self._moe_windows = {}
        self.shared_cache = shared_cache
        self.fallback_cache = fallback_cache
        self._cache: dict[tuple[str, int, int], tuple[float, dict]] = {}

    def pass_duration(self, phase: str, anchor: int, batch_size: int) -> tuple:
        key = (phase, anchor, batch_size)
        if key in self._cache:
            return self._cache[key]
        name = f"{phase}-{anchor}-{batch_size}.json"
        # Read-through the legacy per-run directory so a hot-reload keeps its warm set.
        if self.fallback_cache is not None:
            legacy = self.fallback_cache / name
            if legacy.exists():
                try:
                    result = tuple(json.loads(legacy.read_text()))
                    self._cache[key] = result
                    return result
                except (OSError, ValueError):
                    pass
        primary = self.shared_cache or self.fallback_cache
        if primary is None:
            result = self._run_pass(phase, anchor, batch_size)
        else:
            primary.mkdir(parents=True, exist_ok=True)
            path = primary / name
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.exists():
                    result = tuple(json.loads(path.read_text()))
                else:
                    result = self._run_pass(phase, anchor, batch_size)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(result))
                    temporary.replace(path)
        self._cache[key] = result
        return result

    def _run_pass(self, phase, anchor, batch_size):
        base_events = self.lib.get(phase, anchor)
        events = base_events
        if phase == "decode" and batch_size > 1:
            moe_windows = None
            if self.scale_trace_fields:
                if anchor not in self._moe_windows:
                    trace = list(read_trace(self.lib.directory / str(anchor) / phase / "dataflow.tsv"))
                    expert_ops = {(rank, step, op) for kind, rank, step, op, _, _, _, detail
                                  in trace if kind == "op" and detail.startswith("moe_expert_")}
                    self._moe_windows[anchor] = {
                        (rank, start) for kind, rank, step, op, start, _, _, _ in trace
                        if kind == "compute" and (rank, step, op) in expert_ops}
                moe_windows = self._moe_windows[anchor]
            events = scale_decode_events(base_events, batch_size, moe_windows)
        prep = PreparedSegmentReplay(
            (events,),
            self.lib.capacities,
            kv_capacity=self.lib.kv_capacity,
            staging_slots=self.lib.staging_slots,
            hbm_configs=self.lib.hbm_configs,
        )
        req = {
            "id": 0,
            "arrival_ns": 0.0,
            "segments": [(0, 1)],
            "kv_bytes": {rank: 0 for rank in self.lib.kv_per_token},
        }
        out = prep.run([req])
        dur = float(out["requests"][0]["finish_ns"])
        reads = Counter()
        for event in events:
            if event["kind"] in ("hbf", "cpu"):
                reads[event["kind"]] += event["bytes"]
        return dur, out["staging_peak_slots"], dict(reads)


def run_single_pool_cb(lib: CaptureLibrary,
                       trace: list[dict],
                       arrivals_ns: list[float],
                       limits: dict,
                       pass_cache: BatchPassCache | None = None,
                       *, exact_tokens: bool = False,
                       scheduler_config: dict | None = None,
                       prefill_config: dict | None = None,
                       memory_config: dict | None = None,
                       tp: int = 1,
                       pp: int = 1) -> dict:
    """Merged local P/D continuous batching with single-execution-stream mutex."""
    if pass_cache is None:
        pass_cache = BatchPassCache(lib)
    kv_mode = (scheduler_config or {}).get("kv_admission_mode", "fixed_batch")
    pf_mode = (prefill_config or {}).get("prefill_mode", "monolithic")
    if kv_mode != "fixed_batch" or pf_mode != "monolithic" or memory_config:
        from vllm_cb_scheduler import run_vllm_cb_pool
        return run_vllm_cb_pool(
            lib, trace, arrivals_ns, limits, pass_cache,
            exact_tokens=exact_tokens,
            scheduler_config=scheduler_config,
            prefill_config=prefill_config,
            memory_config=memory_config,
            tp=tp, pp=pp,
        )
    kv_per_token = lib.kv_per_token
    kv_cap = lib.kv_capacity
    def match_anchor(phase: str, tokens: int) -> int:
        phase_anchors = getattr(lib, "phase_anchors", None)
        anchors = phase_anchors[phase] if phase_anchors else lib.anchors
        idx = bisect_left(anchors, max(1, tokens))
        if idx >= len(anchors):
            if exact_tokens:
                raise ValueError(f"{lib.variant}: context {tokens} exceeds captured anchors")
            return anchors[-1]
        return anchors[idx]

    n = len(trace)
    order = sorted(range(n), key=lambda i: (arrivals_ns[i], i))
    waiting = []  # list of req_idx arrived and waiting for prefill
    active = []   # list of active decode state dicts
    next_ptr = 0
    now = 0.0
    kv_used = {r: 0 for r in kv_per_token}
    kv_peak = {r: 0 for r in kv_per_token}
    staging_peak = {}
    max_prefill_batch = 0
    max_prefill_tokens = 0
    max_decode_batch = 0
    batch_count = 0
    tier_reads = Counter()
    kv_blocks = 0
    batch_sizes = Counter()
    results = [None] * n

    def can_fit_kv(req_kv: dict) -> bool:
        return all(kv_used[r] + sz <= kv_cap[r] for r, sz in req_kv.items() if r in kv_cap)

    reservations = [
        {rank: unit * (row["input_toks"] + row["output_toks"])
         for rank, unit in kv_per_token.items()}
        for row in trace
    ]
    if exact_tokens:
        for idx, (row, reservation) in enumerate(zip(trace, reservations)):
            if row["output_toks"] < 1 or not can_fit_kv(reservation):
                raise ValueError(f"{lib.variant}: request {idx} cannot be admitted")

    while next_ptr < n or waiting or active:
        # Advance clock if nothing is ready
        if not waiting and not active:
            now = max(now, float(arrivals_ns[order[next_ptr]]))
        while next_ptr < n and arrivals_ns[order[next_ptr]] <= now:
            waiting.append(order[next_ptr])
            next_ptr += 1

        # Try forming a prefill batch if decode slots & KV allow
        prefill_batch = []
        prefill_tokens = 0
        if waiting and len(active) < limits["decode_max_requests"]:
            remaining_waiting = []
            for idx in waiting:
                row = trace[idx]
                inp = row["input_toks"]
                out_t = row["output_toks"]
                req_kv = reservations[idx]
                if (len(prefill_batch) < limits["prefill_max_requests"]
                        and len(active) + len(prefill_batch) < limits["decode_max_requests"]
                        and (not prefill_batch or prefill_tokens + inp <= limits["prefill_max_tokens"])):
                    if not can_fit_kv(req_kv):
                        kv_blocks += 1
                        remaining_waiting.append(idx)
                        continue
                    prefill_batch.append((idx, inp, out_t, req_kv))
                    prefill_tokens += inp
                    for r, sz in req_kv.items():
                        kv_used[r] += sz
                        if kv_used[r] > kv_peak[r]:
                            kv_peak[r] = kv_used[r]
                else:
                    remaining_waiting.append(idx)
            waiting = remaining_waiting

        if prefill_batch:
            batch_count += 1
            max_prefill_batch = max(max_prefill_batch, len(prefill_batch))
            max_prefill_tokens = max(max_prefill_tokens, prefill_tokens)
            if len(prefill_batch) == 1:
                anchor = match_anchor("prefill", prefill_tokens)
                dur_ns, sp, reads = pass_cache.pass_duration("prefill", anchor, 1)
            else:
                # Batched prefill amortizes fixed weight-fetch overhead once while
                # keeping per-request attention O(L_i^2) instead of O((sum L_i)^2).
                phase_anchors = getattr(lib, "phase_anchors", None)
                min_anchor = (phase_anchors["prefill"] if phase_anchors else lib.anchors)[0]
                base_ns, sp, reads = pass_cache.pass_duration("prefill", min_anchor, 1)
                dur_ns = base_ns
                for _, inp, _, _ in prefill_batch:
                    req_anchor = match_anchor("prefill", inp)
                    req_ns, req_sp, _ = pass_cache.pass_duration("prefill", req_anchor, 1)
                    dur_ns += max(0.0, req_ns - base_ns)
                    for k, v in req_sp.items():
                        sp = dict(sp)
                        sp[k] = max(sp.get(k, 0), v)
            tier_reads.update(reads)
            batch_sizes[f"prefill:{len(prefill_batch)}"] += 1
            for k, v in sp.items():
                staging_peak[k] = max(staging_peak.get(k, 0), v)
            start_t = now
            now += dur_ns
            for idx, inp, out_t, req_kv in prefill_batch:
                st = {
                    "idx": idx,
                    "arrival_ns": float(arrivals_ns[idx]),
                    "start_ns": start_t,
                    "context": inp,
                    "remaining_decode": max(0, out_t - int(exact_tokens)),
                    "tokens": [now],
                    "kv": req_kv,
                }
                if st["remaining_decode"] == 0:
                    for r, sz in req_kv.items():
                        kv_used[r] -= sz
                    results[idx] = {
                        "id": idx,
                        "arrival_ns": st["arrival_ns"],
                        "start_ns": st["start_ns"],
                        "finish_ns": now,
                        "token_ns": st["tokens"],
                    }
                else:
                    active.append(st)
            continue

        # Otherwise run 1 decode batch step
        if active:
            batch_count += 1
            bd = len(active)
            max_decode_batch = max(max_decode_batch, bd)
            mean_ctx = int(round(sum(st["context"] for st in active) / bd))
            anchor = match_anchor("decode", mean_ctx)
            dur_ns, sp, reads = pass_cache.pass_duration("decode", anchor, bd)
            tier_reads.update(reads)
            batch_sizes[f"decode:{bd}"] += 1
            for k, v in sp.items():
                staging_peak[k] = max(staging_peak.get(k, 0), v)
            now += dur_ns
            still_active = []
            for st in active:
                st["tokens"].append(now)
                st["context"] += 1
                st["remaining_decode"] -= 1
                if st["remaining_decode"] <= 0:
                    for r, sz in st["kv"].items():
                        kv_used[r] -= sz
                    results[st["idx"]] = {
                        "id": st["idx"],
                        "arrival_ns": st["arrival_ns"],
                        "start_ns": st["start_ns"],
                        "finish_ns": now,
                        "token_ns": st["tokens"],
                    }
                else:
                    still_active.append(st)
            active = still_active
        elif waiting:
            raise ValueError(f"{lib.variant}: no waiting request fits the KV budget")

    makespan_ns = max(r["finish_ns"] for r in results) - min(r["arrival_ns"] for r in results)
    return {
        "requests": results,
        "makespan_ns": makespan_ns,
        "drained_tick_ns": now,
        "kv_peak_bytes": kv_peak,
        "staging_peak_slots": staging_peak,
        "max_prefill_batch": max_prefill_batch,
        "max_prefill_tokens": max_prefill_tokens,
        "max_decode_batch": max_decode_batch,
        "batch_count": batch_count,
        "batch_sizes": dict(batch_sizes),
        "tier_read_bytes": dict(tier_reads),
        "kv_blocked_admissions": kv_blocks,
        "kv_budget_bytes": int(sum((lib.kv_capacity or {}).values())),
        "spill_bytes": 0,
    }


def dispatch_replicas(trace: list[dict], arrivals_ns: list[float],
                      num_replicas: int = 16, policy: str = "least_loaded") -> list[list[int]]:
    """Assign requests to independent single-GPU replicas (no KV sharing)."""
    active_replicas = min(num_replicas, len(trace))
    buckets: list[list[int]] = [[] for _ in range(active_replicas)]
    loads = [0.0] * active_replicas
    order = sorted(range(len(trace)), key=lambda i: (arrivals_ns[i], i))
    for pos, idx in enumerate(order):
        if policy == "round_robin":
            rep = pos % active_replicas
        else:
            # Least-loaded by estimated token work
            rep = min(range(active_replicas), key=lambda r: (loads[r], r))
            loads[rep] += trace[idx]["input_toks"] + 4.0 * trace[idx]["output_toks"]
        buckets[rep].append(idx)
    return buckets


def run_cell(lib: CaptureLibrary,
             variant: str,
             mode: str,
             trace: list[dict],
             arrivals_ns: list[float],
             num_replicas: int = 16,
             pass_cache: BatchPassCache | None = None) -> dict:
    """Execute one (variant, mode, trace, arrivals) cell."""
    is_serial = variant.startswith("serial")
    deployment = "serial" if is_serial else "parallel"
    t0 = time.monotonic()

    if not is_serial:
        if mode == "independent":
            reqs = [lib.request(i, row, arrivals_ns[i]) for i, row in enumerate(trace)]
            raw = lib.prepare_replay().run(reqs)
        else:
            raw = run_single_pool_cb(lib, trace, arrivals_ns, CB_LIMITS[deployment], pass_cache)
        summary = summarize_requests(raw["requests"], raw["makespan_ns"])
        summary.update(
            wall_s=round(time.monotonic() - t0, 3),
            kv_peak_bytes=raw["kv_peak_bytes"],
            staging_peak_slots=raw["staging_peak_slots"],
            max_prefill_batch=raw.get("max_prefill_batch", 1),
            max_decode_batch=raw.get("max_decode_batch", 1),
        )
        return summary

    # Serial DP=16: independent single-GPU replicas, no cross-replica KV sharing
    buckets = dispatch_replicas(trace, arrivals_ns, num_replicas=num_replicas, policy="least_loaded")
    all_reqs = []
    replica_stats = []
    kv_peak_max = {}
    staging_peak_max = {}
    max_pb, max_db = 1, 1

    for rep_id, idxs in enumerate(buckets):
        sub_trace = [trace[i] for i in idxs]
        sub_arr = [arrivals_ns[i] for i in idxs]
        if mode == "independent":
            reqs = [lib.request(j, row, sub_arr[j]) for j, row in enumerate(sub_trace)]
            raw = lib.prepare_replay().run(reqs)
        else:
            raw = run_single_pool_cb(lib, sub_trace, sub_arr, CB_LIMITS["serial"], pass_cache)
        # Assert no cross-replica KV sharing (each replica's KV peak <= single-GPU KV capacity)
        for r, sz in raw["kv_peak_bytes"].items():
            if r in lib.kv_capacity:
                assert sz <= lib.kv_capacity[r], f"replica {rep_id} exceeded KV capacity"
            kv_peak_max[r] = max(kv_peak_max.get(r, 0), sz)
        for k, v in raw["staging_peak_slots"].items():
            staging_peak_max[k] = max(staging_peak_max.get(k, 0), v)
        max_pb = max(max_pb, raw.get("max_prefill_batch", 1))
        max_db = max(max_db, raw.get("max_decode_batch", 1))
        rep_sum = summarize_requests(raw["requests"], raw["makespan_ns"])
        replica_stats.append({
            "replica": rep_id,
            "n": len(idxs),
            "throughput_req_s": rep_sum["throughput_req_s"],
            "e2e_p50_ms": rep_sum["e2e_ms"]["p50"],
        })
        for j, rr in enumerate(raw["requests"]):
            rr_copy = dict(rr)
            rr_copy["id"] = idxs[j]
            all_reqs.append(rr_copy)

    makespan_ns = max(r["finish_ns"] for r in all_reqs) - min(r["arrival_ns"] for r in all_reqs)
    summary = summarize_requests(all_reqs, makespan_ns)
    rep_counts = [s["n"] for s in replica_stats]
    imbalance = round(max(rep_counts) / statistics.fmean(rep_counts), 4) if rep_counts else 1.0
    summary.update(
        wall_s=round(time.monotonic() - t0, 3),
        active_replicas=len(buckets),
        replica_imbalance=imbalance,
        kv_peak_bytes=kv_peak_max,
        staging_peak_slots=staging_peak_max,
        max_prefill_batch=max_pb,
        max_decode_batch=max_db,
        replicas=replica_stats,
    )
    return summary


def build_arrivals(pattern: str, n: int, mu_max: float | None = None,
                   rho: float | None = None, qps: float | None = None,
                   seed: int = 7) -> list[float]:
    if pattern == "simultaneous":
        return [float(i) for i in range(n)]
    if pattern == "stagger":
        assert mu_max and mu_max > 0
        gap_ns = max(1, round(1e9 / (0.8 * mu_max)))
        return [float(i * gap_ns) for i in range(n)]
    if pattern == "poisson":
        lam = qps if qps is not None else (rho * mu_max)
        assert lam and lam > 0
        rng = random.Random(seed)
        t = 0.0
        out = [0.0]
        for _ in range(1, n):
            t += math.ceil(rng.expovariate(lam) * 1e9)
            out.append(t)
        return out
    if pattern == "burst_3.5x":
        # Two-state MMPP: 1/6 duty cycle at 3.5*lam, 5/6 at 0.5*lam -> exact mean rate = lam
        lam = qps if qps is not None else (rho * mu_max)
        assert lam and lam > 0
        rng = random.Random(seed)
        t = 0.0
        out = [0.0]
        in_burst = False
        phase_rem = max(1, rng.randint(8, 24))
        for _ in range(1, n):
            phase_rem -= 1
            if phase_rem <= 0:
                in_burst = not in_burst
                phase_rem = rng.randint(4, 10) if in_burst else rng.randint(20, 50)
            rate = (3.5 * lam) if in_burst else (0.5 * lam)
            t += math.ceil(rng.expovariate(rate) * 1e9)
            out.append(t)
        return out
    if pattern == "azure_arrivals":
        # Heavy-tailed Gamma inter-arrivals (shape=0.35, CV~1.7) matching Azure conv trace burstiness with mean=1/lam
        lam = qps if qps is not None else (rho * mu_max)
        assert lam and lam > 0
        rng = random.Random(seed)
        shape = 0.35
        scale = (1.0 / lam) / shape
        t = 0.0
        out = [0.0]
        for _ in range(1, n):
            dt_s = rng.gammavariate(shape, scale)
            t += max(1.0, math.ceil(dt_s * 1e9))
            out.append(t)
        return out
    raise ValueError(f"unknown pattern: {pattern}")


def _cell_key(row: dict) -> tuple:
    return (
        row.get("phase"),
        row.get("variant"),
        row.get("mode"),
        row.get("pattern"),
        row.get("n"),
        row.get("rho"),
        row.get("qps"),
    )


def load_done(summary_path: Path) -> dict[tuple, dict]:
    done = {}
    if summary_path.is_file():
        for line in summary_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[_cell_key(row)] = row
    return done


def main():
    parser = argparse.ArgumentParser(description="Appendix E concurrency scan runner")
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+",
                        default=["serial-0_6", "serial-2_4", "parallel-0_6", "parallel-2_4"])
    parser.add_argument("--modes", nargs="+", default=["independent", "continuous_batching"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--profile", default="azure_conv_2023_1h")
    parser.add_argument("--p0-only", action="store_true", help="Run only P0 median (1020, 129) calibration")
    args = parser.parse_args()

    os.environ.setdefault("SIMAI_DATAFLOW_REPLAY_BACKEND", "cpp")
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.jsonl"
    done = load_done(summary_path)

    trace_all = input_trace(args.output / "inputs", args.profile, args.seed, 512)
    p0_trace = [{"input_toks": 1020, "output_toks": 129}]

    libs: dict[str, CaptureLibrary] = {}
    caches: dict[str, BatchPassCache] = {}
    for variant in args.variants:
        lib = CaptureLibrary(args.captures, variant)
        lib.load_trace_shapes(trace_all)
        libs[variant] = lib
        caches[variant] = BatchPassCache(lib)

    def record(phase, variant, mode, pattern, n, trace, arrivals, rho=None, qps=None):
        key = (phase, variant, mode, pattern, n, rho, qps)
        if key in done:
            return done[key]
        res = run_cell(libs[variant], variant, mode, trace, arrivals, pass_cache=caches[variant])
        row = {
            "phase": phase, "variant": variant, "mode": mode,
            "pattern": pattern, "n": n, "rho": rho, "qps": qps,
            **res,
        }
        with summary_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        done[key] = row
        print(
            f"[{phase}] {variant} {mode} {pattern} N={n} rho={rho} qps={qps}: "
            f"tput={res['throughput_req_s']} req/s, ttft_p50={res['ttft_ms']['p50']} ms, "
            f"tpot_p50={res['tpot_ms']['p50']} ms, wall={res['wall_s']} s",
            flush=True,
        )
        return row

    # Phase 2.1: P0 median (1020, 129)
    for variant in args.variants:
        for mode in args.modes:
            record("P0", variant, mode, "p0_median", 1, p0_trace, [0.0])
    if args.p0_only:
        return

    # Phase 2.2: Pilot (parallel-0_6 + CB + N=4)
    if "parallel-0_6" in libs and "continuous_batching" in args.modes:
        record("Pilot", "parallel-0_6", "continuous_batching", "simultaneous", 4,
               trace_all[:4], build_arrivals("simultaneous", 4))

    # Phase 2.3: mu_max calibration via simultaneous steady-state
    mu_max: dict[tuple[str, str], float] = {}
    for variant in args.variants:
        dep = "serial" if variant.startswith("serial") else "parallel"
        for mode in args.modes:
            n_cal = 256 if dep == "serial" else (64 if mode == "continuous_batching" else 16)
            row = record("3A", variant, mode, "simultaneous", n_cal,
                         trace_all[:n_cal], build_arrivals("simultaneous", n_cal))
            mu_max[(variant, mode)] = float(row["throughput_req_s"])

    (args.output / "mu_max.json").write_text(json.dumps(
        {f"{v}__{m}": val for (v, m), val in mu_max.items()}, indent=2
    ) + "\n")

    # Phase 3A: simultaneous + stagger (0.8 * mu_max) across N
    for variant in args.variants:
        dep = "serial" if variant.startswith("serial") else "parallel"
        for mode in args.modes:
            counts = DEFAULT_COUNTS[(dep, mode)]
            for n in counts:
                record("3A", variant, mode, "simultaneous", n,
                       trace_all[:n], build_arrivals("simultaneous", n))
                if n > 1:
                    record("3A", variant, mode, "stagger", n,
                           trace_all[:n], build_arrivals("stagger", n, mu_max=mu_max[(variant, mode)]))

    # Phase 3B: poisson normalized load rho in {0.5, 0.8, 1.0, 1.2}
    for variant in args.variants:
        dep = "serial" if variant.startswith("serial") else "parallel"
        for mode in args.modes:
            n_steady = 256 if dep == "serial" else (128 if mode == "continuous_batching" else 16)
            for rho in (0.5, 0.8, 1.0, 1.2):
                record("3B", variant, mode, "poisson", n_steady,
                       trace_all[:n_steady],
                       build_arrivals("poisson", n_steady, mu_max=mu_max[(variant, mode)], rho=rho, seed=args.seed),
                       rho=rho)

    # Phase 3C: uniform absolute QPS anchors across CB variants
    if "continuous_batching" in args.modes:
        ref_variants = [v for v in ("parallel-0_6", "parallel-2_4", "serial-2_4") if (v, "continuous_batching") in mu_max]
        if ref_variants:
            min_mu = min(mu_max[(v, "continuous_batching")] for v in ref_variants)
            qps_anchors = [round(min_mu * f, 3) for f in (0.3, 0.6, 0.9, 1.2)]
            for variant in args.variants:
                dep = "serial" if variant.startswith("serial") else "parallel"
                n_steady = 256 if dep == "serial" else 128
                for qps in qps_anchors:
                    record("3C", variant, "continuous_batching", "poisson", n_steady,
                           trace_all[:n_steady],
                           build_arrivals("poisson", n_steady, qps=qps, seed=args.seed),
                           qps=qps)


if __name__ == "__main__":
    main()
