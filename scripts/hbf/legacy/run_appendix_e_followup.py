#!/usr/bin/env python3
"""Paired Appendix E sweeps with independently resumable cells."""
import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import statistics
import time

from appendix_e_runner import (BatchPassCache, CB_LIMITS, dispatch_replicas,
                               run_single_pool_cb, summarize_requests)
from run_qwen_concurrency import CaptureLibrary, NS, input_trace, read_jsonl
import run_dataflow as df

ROOT = df.HBF / "data/sim_outputs/appendix_e_followup"
ORIGINAL = ROOT.parent / "appendix_e_scan"
VARIANTS = ("serial-2_4", "parallel-2_4", "parallel-0_6")
SEEDS = (7, 17, 27, 37, 47)
LIBRARIES = {}
CODE = ""


class MissingCaptures(ValueError):
    """The experiment is waiting for a requested capture."""


def atomic_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def available_memory():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, data = line.split(":", 1)
        values[key] = int(data.split()[0]) * 1024
    return values["MemAvailable"], values["MemTotal"]


def prepare_inputs():
    directory = ROOT / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        path = directory / f"azure_conv_2023_1h-seed{seed}-selected.jsonl"
        if not path.exists():
            input_trace(directory, "azure_conv_2023_1h", seed, 6500)


def connect_captures():
    for variant in VARIANTS:
        fixed = variant == "serial-2_4"
        root = ROOT / ("captures_fixed" if fixed else "captures")
        variant_root = root / variant
        variant_root.mkdir(parents=True, exist_ok=True)
        base = ROOT / "serial_fixed" if fixed else ORIGINAL / "captures"
        for source in (base, ROOT / "extended_captures", ROOT / "extra_captures_13547"):
            variant_source = source / variant
            if not variant_source.exists():
                continue
            for anchor in variant_source.iterdir():
                if source != base and anchor.name not in ("10837", "13547"):
                    continue
                if not all((anchor / phase / "capture.json").exists()
                           for phase in ("prefill", "decode")):
                    continue
                dest = variant_root / anchor.name
                if not dest.exists():
                    dest.symlink_to(os.path.relpath(anchor, dest.parent))


def deployment_capture_root(variant):
    return ROOT / ("captures_fixed" if variant == "serial-2_4" else "captures")


def trace_for(seed, warmup, measured, qps, pattern, shape=None):
    n_end = warmup + measured
    if shape:
        trace = [dict(input_toks=shape[0], output_toks=shape[1])] * (n_end * 2)
    else:
        trace = read_jsonl(ROOT / "inputs" / f"azure_conv_2023_1h-seed{seed}-selected.jsonl")
    if len(trace) <= n_end:
        raise ValueError("insufficient requests for the measurement window")
    if pattern == "saturated":
        times = list(range(n_end + 1))
        return trace[:n_end + 1], times, None, None
    if pattern == "azure":
        ref = trace[0]["arrival_time_ns"]
        scale = NS * measured / (qps * (trace[n_end]["arrival_time_ns"]
                                         - trace[warmup]["arrival_time_ns"]))
        times = [round((row["arrival_time_ns"] - ref) * scale) for row in trace]
    else:
        rng = random.Random(seed ^ 0xA235)
        times = [0]
        for _ in trace[1:]:
            times.append(times[-1] + max(1, math.ceil(rng.expovariate(qps) * NS)))
    start, stop = times[warmup], times[n_end]
    deadline = max(tick + round((2 + 0.1 * (row["output_toks"] - 1)) * NS)
                   for row, tick in zip(trace[warmup:n_end], times[warmup:n_end]))
    if times[-1] <= deadline:
        raise ValueError("insufficient guard arrivals after the measurement window")
    n = next(i for i in range(n_end + 1, len(times)) if times[i] > deadline)
    return trace[:n], times[:n], start, stop


def make_job(stage, variant, seed, qps, *, capture_root, warmup=256, measured=2048,
             pattern="poisson", shape=None, limits=None, point=None, phase_anchors=None):
    limits = limits or CB_LIMITS[variant.split("-")[0]]
    trace, times, start, stop = trace_for(seed, warmup, measured, qps, pattern, shape)
    input_data = dict(trace=trace, times=times, start=start, stop=stop)
    fingerprint = digest(input_data)
    path = ROOT / "inputs" / f"stream-{fingerprint}.json"
    if not path.exists():
        atomic_json(path, input_data)
    library = CaptureLibrary(capture_root, variant, phase_anchors=phase_anchors)
    max_context = max(r["input_toks"] + r["output_toks"] - 1 for r in trace)
    required = max(max_context, limits["prefill_max_tokens"])
    if phase_anchors:
        prefill_required = max(limits["prefill_max_tokens"], max(r["input_toks"] for r in trace))
        if prefill_required > phase_anchors["prefill"][-1] or max_context > phase_anchors["decode"][-1]:
            raise ValueError(f"{variant}: phase-specific anchor coverage is incomplete")
    target_anchors = (list(CaptureLibrary(ORIGINAL / "captures", variant).anchors) +
                      [10837, 13547] if point is None else library.anchors)
    index = bisect_left(target_anchors, required)
    if index >= len(target_anchors):
        raise ValueError(f"{variant}: target capture range does not cover {required}")
    anchors = target_anchors[:index + 1]
    missing = sorted(set(anchors) - set(library.anchors))
    if missing:
        raise MissingCaptures(f"{variant}: waiting for anchors {missing}")
    indices = [(anchor, phase, library.directory / str(anchor) / phase / "capture.json")
               for anchor in anchors for phase in ("prefill", "decode")
               if not phase_anchors or anchor in phase_anchors[phase]]
    capture_signature = digest([(anchor, phase, hashlib.sha256(path.read_bytes()).hexdigest()) for anchor, phase, path in indices])
    return dict(stage=stage, variant=variant, seed=seed, qps=qps, warmup=warmup,
                measured=measured, pattern=pattern, limits=limits, point=point,
                capture_root=str(capture_root), capture_sha256=capture_signature, anchors=anchors,
                phase_anchors=phase_anchors,
                input_sha256=fingerprint, input_path=str(path), code_sha256=CODE)


def simulate(job, trace, times):
    variant = job["variant"]
    key = (job["capture_root"], variant, job["capture_sha256"])
    if key not in LIBRARIES:
        LIBRARIES.clear()
        library = CaptureLibrary(Path(job["capture_root"]), variant,
                                 phase_anchors=job.get("phase_anchors"))
        library.anchors = job["anchors"]
        shared_cache = ROOT / "pass_cache" / job["code_sha256"][:16] / job["capture_sha256"][:20]
        shared_cache.mkdir(parents=True, exist_ok=True)
        LIBRARIES[key] = (library, BatchPassCache(library, scale_trace_fields=True,
                                                  shared_cache=shared_cache))
    library, cache = LIBRARIES[key]
    library.load_trace_shapes(trace)
    buckets = (dispatch_replicas(trace, times) if variant.startswith("serial")
               else [list(range(len(trace)))])
    requests = [None] * len(trace)
    peak = {}
    staging = {}
    counters = Counter()
    reads = Counter()
    kv_blocks = 0
    for bucket in buckets:
        result = run_single_pool_cb(library, [trace[i] for i in bucket],
                                    [times[i] for i in bucket], job["limits"], cache,
                                    exact_tokens=True)
        for index, request in zip(bucket, result["requests"]):
            requests[index] = request
        for rank, size in result["kv_peak_bytes"].items():
            peak[rank] = max(peak.get(rank, 0), size)
        for rank, size in result["staging_peak_slots"].items():
            staging[rank] = max(staging.get(rank, 0), size)
        counters.update(result["batch_sizes"])
        reads.update(result["tier_read_bytes"])
        kv_blocks += result["kv_blocked_admissions"]
    for request, row in zip(requests, trace):
        if len(request["token_ns"]) != row["output_toks"]:
            raise ValueError("output token ledger does not close")
    return requests, dict(kv_peak_bytes=peak, staging_peak_slots=staging,
                          batch_sizes=dict(counters), tier_read_bytes=dict(reads),
                          kv_blocked_admissions=kv_blocks)


def measure(requests, job, start, stop):
    warmup, n = job["warmup"], job["measured"]
    if job["pattern"] == "saturated":
        ordered = sorted(row["finish_ns"] for row in requests)
        start, stop = ordered[warmup], ordered[warmup + n - 1]
        return dict(throughput_req_s=(n - 1) * NS / (stop - start),
                    window_s=(stop - start) / NS)
    cohort = requests[warmup:warmup + n]
    duration = stop - start
    result = summarize_requests(cohort, duration)
    result.update(offered_req_s=n * NS / duration, window_s=duration / NS,
                  window_throughput_req_s=sum(start <= r["finish_ns"] < stop
                                              for r in requests) * NS / duration,
                  drain_s=(max(r["finish_ns"] for r in requests)
                           - requests[-1]["arrival_ns"]) / NS)
    del result["throughput_req_s"], result["throughput_tok_s"], result["makespan_ms"]
    bins = [start + duration * i / 8 for i in range(9)]
    backlog = [sum(r["arrival_ns"] < t <= r["finish_ns"] for r in requests) for t in bins]
    pending = [sum(r["arrival_ns"] < t <= r["start_ns"] for r in requests) for t in bins]
    result.update(backlog=backlog, waiting_queue=pending,
                  backlog_growth_req_s=(backlog[-1] - backlog[0]) * NS / duration)
    return result


def execute(job):
    target = ROOT / "cells" / digest(job)[:24]
    target.mkdir(parents=True, exist_ok=True)
    result_path = target / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["status"] == "ok":
            return previous
    started = time.monotonic()
    result = dict(job, status="ok", pid=os.getpid(), directory=str(target))
    try:
        data = json.loads(Path(job["input_path"]).read_text())
        if digest(data) != job["input_sha256"]:
            raise ValueError("input hash changed")
        rows, diagnostics = simulate(job, data["trace"], data["times"])
        result.update(measure(rows, job, data["start"], data["stop"]), **diagnostics)
        output = target / "requests.jsonl.gz"
        temporary = output.with_suffix(".tmp")
        with gzip.open(temporary, "wt", compresslevel=1) as stream:
            for index, request in enumerate(rows):
                tokens = request["token_ns"]
                stream.write(json.dumps(dict(id=index, arrival_ns=request["arrival_ns"],
                                             start_ns=request["start_ns"],
                                             first_ns=tokens[0], last_ns=tokens[-1],
                                             output_tokens=len(tokens),
                                             finish_ns=request["finish_ns"],
                                             status="complete")) + "\n")
        temporary.replace(output)
    except (ValueError, OSError, RuntimeError) as error:
        result.update(status="failed", error=str(error))
    result.update(wall_s=time.monotonic() - started,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    atomic_json(result_path, result)
    return result


def submit(pool, jobs):
    results = []
    jobs = sorted(jobs, key=lambda j: (j["measured"], j["variant"].startswith("parallel"),
                                       j["qps"] or 0), reverse=True)
    for future in as_completed([pool.submit(execute, job) for job in jobs]):
        results.append(collect(future))
    return results


def collect(future):
    row = future.result()
    print(row["stage"], row["variant"], row["qps"], row["seed"],
          row["status"], row.get("goodput_req_s", row.get("error", "")),
          f'{row["wall_s"]:.1f}s', flush=True)
    return row


def sensitivity_rates(results):
    pairs = {}
    for r in results:
        if r["variant"] in VARIANTS[:2] and r["status"] == "ok":
            pairs.setdefault(r["qps"], {}).setdefault(r["seed"], {})[r["variant"]] = r["goodput_req_s"]
    gaps = {}
    for qps, seeds in pairs.items():
        if len(seeds) == len(SEEDS) and all(len(pair) == 2 for pair in seeds.values()):
            gaps[qps] = statistics.mean(pair[VARIANTS[0]] - pair[VARIANTS[1]]
                                        for pair in seeds.values())
    rates = sorted(gaps)
    for left, right in zip(rates, rates[1:]):
        if gaps[left] <= 0 < gaps[right]:
            return [left, right]
    return sorted(rates, key=lambda rate: abs(gaps[rate]))[:2]


def scan(workers, stage, resume_manifest=False):
    connect_captures()
    first = []
    if resume_manifest:
        for path in (ROOT / "cells").glob("*/result.json"):
            measured = json.loads(path.read_text())
            if measured["stage"] == "pilot" and measured["status"] == "ok":
                first.append(measured)
    if not first:
        pilot_variants = VARIANTS if stage == "pilot" else VARIANTS[1:]
        pilot = [make_job("pilot", v, 7, 1.2, capture_root=deployment_capture_root(v),
                          warmup=32, measured=128) for v in pilot_variants]
        with ProcessPoolExecutor(max_workers=min(16, workers)) as pool:
            first = submit(pool, pilot)
    if any(r["status"] != "ok" for r in first):
        raise RuntimeError("pilot failed")
    if stage == "pilot":
        return
    available, total = available_memory()
    max_worker_bytes = 2 * max(r["peak_rss_mib"] for r in first) * 1024 ** 2
    workers = min(workers, max(1, int((available - 0.25 * total) / max_worker_bytes)))
    rates = [0.8] + [i / 100 for i in range(110, 161, 5)]
    manifest = ROOT / "deployment_manifest.json"
    prior = {}
    if resume_manifest:
        for path in (manifest, ROOT / "deployment_manifest_before_worker_limit.json"):
            if path.exists():
                for job in json.loads(path.read_text()):
                    if job["stage"] == "main":
                        prior.setdefault((job["variant"], job["seed"], job["qps"]), []).append(job)
    print(f"deployment workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [(variant, seed) for seed in SEEDS for variant in VARIANTS]
        futures = []
        jobs = []
        deadline = time.monotonic() + 7200
        while pending:
            connect_captures()
            for variant, seed in pending[:]:
                root = deployment_capture_root(variant)
                try:
                    group = [make_job("main", variant, seed, rate, capture_root=root)
                             for rate in reversed(rates)]
                except MissingCaptures as error:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(str(error)) from error
                    continue
                for job in group:
                    matches = prior.get((variant, seed, job["qps"]), ())
                    for earlier in matches:
                        if not all(earlier.get(key) == val for key, val in job.items()
                                   if key != "code_sha256"):
                            continue
                        path = ROOT / "cells" / digest(earlier)[:24] / "result.json"
                        if path.exists() and json.loads(path.read_text())["status"] == "ok":
                            job = earlier
                            break
                    jobs.append(job)
                    futures.append(pool.submit(execute, job))
                pending.remove((variant, seed))
                print(f"submitted {variant} seed {seed}", flush=True)
                atomic_json(manifest, jobs)
            if pending:
                time.sleep(10)
        main = [collect(future) for future in as_completed(futures)]
        if any(r["status"] != "ok" for r in main):
            raise RuntimeError("deployment scan failed")
        sensitivity = []
        for rate in sensitivity_rates(main):
            for seed in SEEDS:
                for variant in VARIANTS[:2]:
                    limits = dict(CB_LIMITS[variant.split("-")[0]], prefill_max_requests=4)
                    for tag, flags in (("double-window", dict(measured=4096)),
                                       ("cap-4", dict(limits=limits)),
                                       ("azure-arrivals", dict(pattern="azure"))):
                        while True:
                            connect_captures()
                            try:
                                case = make_job(tag, variant, seed, rate,
                                                capture_root=deployment_capture_root(variant), **flags)
                            except MissingCaptures as error:
                                if time.monotonic() >= deadline:
                                    raise RuntimeError(str(error)) from error
                                time.sleep(10)
                            else:
                                sensitivity.append(case)
                                break
        atomic_json(ROOT / "sensitivity_manifest.json", sensitivity)
        results = submit(pool, sensitivity)
        if any(r["status"] != "ok" for r in results):
            raise RuntimeError("deployment sensitivity scan failed")


def init():
    global CODE
    os.environ.setdefault("SIMAI_DATAFLOW_REPLAY_BACKEND", "cpp")
    paths = [Path(__file__), Path(__file__).with_name("appendix_e_runner.py"),
             Path(__file__).with_name("run_qwen_concurrency.py")]
    paths += list(Path(__file__).parent.glob("_dataflow_replay_cpp*.so"))
    CODE = digest([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths])
    ROOT.mkdir(parents=True, exist_ok=True)
    df.publish_results(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "pilot", "deployment"))
    parser.add_argument("--workers", type=int, default=min(48, len(os.sched_getaffinity(0))))
    parser.add_argument("--resume-equivalent-manifest", action="store_true",
                        help="Reuse exact successful cells after scheduling-only code changes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    init()
    prepare_inputs()
    if args.stage != "inputs":
        scan(args.workers, args.stage, args.resume_equivalent_manifest)


if __name__ == "__main__":
    main()
