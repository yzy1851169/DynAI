"""High-fidelity DataFlow serving helpers (single pool continuous batching).

The continuous-batching scheduler only consumes compiled DataFlow event-graph
pass caches.  All approximate scheduling modes (``fixed_batch`` delegation,
``hybrid_approx`` prefill, analytical attention deltas) are rejected here and
live only under ``scripts/hbf/legacy/``.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Optional

from vllm_cb_scheduler import run_vllm_cb_pool

DEFAULT_SLO_TTFT_MS = 2000.0
DEFAULT_SLO_TPOT_MS = 100.0

CB_LIMITS = {
    "parallel": dict(prefill_max_requests=8, prefill_max_tokens=8192, decode_max_requests=16),
    "serial": dict(prefill_max_requests=4, prefill_max_tokens=8192, decode_max_requests=16),
}

VALID_PREFILL_MODES = ("monolithic", "interleaved_chunk")
VALID_KV_ADMISSION_MODES = ("conservative", "vllm_recompute")


def percentile(values: list[float], q: float) -> Optional[float]:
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


def build_arrivals(pattern: str, n: int, mu_max: Optional[float] = None,
                   rho: Optional[float] = None, qps: Optional[float] = None,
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
            rep = min(range(active_replicas), key=lambda r: (loads[r], r))
            loads[rep] += trace[idx]["input_toks"] + 4.0 * trace[idx]["output_toks"]
        buckets[rep].append(idx)
    return buckets


def validate_scheduler_modes(scheduler_config: Optional[dict], prefill_config: Optional[dict]) -> tuple[str, str]:
    kv_mode = str((scheduler_config or {}).get("kv_admission_mode", "conservative"))
    pf_mode = str((prefill_config or {}).get("prefill_mode", "monolithic"))
    if kv_mode not in VALID_KV_ADMISSION_MODES:
        raise ValueError(
            f"kv_admission_mode {kv_mode!r} is not supported on the DataFlow path; "
            f"valid modes: {VALID_KV_ADMISSION_MODES}"
        )
    if pf_mode not in VALID_PREFILL_MODES:
        raise ValueError(
            f"prefill_mode {pf_mode!r} is not supported on the DataFlow path; "
            f"valid modes: {VALID_PREFILL_MODES}"
        )
    return kv_mode, pf_mode


def run_single_pool_cb(lib,
                       trace: list[dict],
                       arrivals_ns: list[float],
                       limits: dict,
                       pass_cache=None,
                       *,
                       exact_tokens: bool = False,
                       scheduler_config: dict | None = None,
                       prefill_config: dict | None = None,
                       memory_config: dict | None = None,
                       tp: int = 1,
                       pp: int = 1) -> dict:
    """Merged local P/D continuous batching over compiled DataFlow pass graphs."""
    if pass_cache is None:
        raise ValueError("DataFlow continuous batching requires a compiled pass cache")
    validate_scheduler_modes(scheduler_config, prefill_config)
    return run_vllm_cb_pool(
        lib, trace, arrivals_ns, limits, pass_cache,
        exact_tokens=exact_tokens,
        scheduler_config=scheduler_config,
        prefill_config=prefill_config,
        memory_config=memory_config,
        tp=tp, pp=pp,
    )
