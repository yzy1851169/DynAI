#!/usr/bin/env python3
"""Generate paired Qwen request streams and sweep offered load."""
import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from dataflow_capture import (CONTEXT_LIMIT, DEPLOYMENTS, DEPLOYMENTS_B2_SPECTRUM,
                                      MODEL_PATH, RATIOS)
import compile_cache
from dataflow_replay import PreparedSegmentReplay
from dataflow_serving_input import read_requests
from hbm_replay import MODEL_VERSION, config_values
import run_dataflow as df
from run_summary import elapsed, print_summary


PROFILES = {
    "azure_conv_2023_1h": "industry_profile_v1.yaml",
    "azure_code_2023_1h": "industry_profile_v1.yaml",
    "azure2023_conv": "industry_profile_v2.yaml",
    "azure2023_code": "industry_profile_v2.yaml",
    "azure2024_conv": "industry_profile_v2.yaml",
    "azure2024_code": "industry_profile_v2.yaml",
    "chutes2025": "industry_profile_v2.yaml",
    "burstgpt": "industry_profile_v2.yaml",
    "mooncake_conv": "industry_profile_v2.yaml",
    "mooncake_agent": "industry_profile_v2.yaml",
    "mooncake_synth": "industry_profile_v2.yaml",
    "ghcp2026": "industry_profile_v2.yaml",
    "blend_2026_chat_heavy": "industry_profile_v2_synth.yaml",
    "blend_2026_agent_heavy": "industry_profile_v2_synth.yaml",
    "blend_legacy_2024": "industry_profile_v2_synth.yaml",
    "reasoning_2026": "industry_profile_v2_synth.yaml",
    # Controlled-variable streams for the long-context (1K/4K/16K/32K) figure: a
    # single prompt length per profile, matched to one captured anchor bucket.
    "longctx_1k": "longctx_profiles.yaml",
    "longctx_4k": "longctx_profiles.yaml",
    "longctx_16k": "longctx_profiles.yaml",
    "longctx_32k": "longctx_profiles.yaml",
}
VARIANTS = tuple(f"{name}-{ratio}" for name in DEPLOYMENTS for ratio in RATIOS.values())
NS = 1_000_000_000

# Deployment shapes addressable by variant prefix. Legacy serial/parallel keep their historical
# meaning (1-rank / 8-card captures), while the DSE spectrum exports dp8_tp2 / dp4_tp4 / dp2_tp8
# (16-card, pp=1) whose names are not part of the legacy VARIANTS tuple above.
DEPLOYMENT_SPECS = dict(DEPLOYMENTS_B2_SPECTRUM)
DEPLOYMENT_SPECS.update(DEPLOYMENTS)
_GENERIC_DEPLOY_RE = re.compile(r"^dp(\d+)_tp(\d+)(?:_pp(\d+)_ep(\d+))?$")


def deployment_spec(variant: str) -> dict:
    """Resolve the (tp, pp, ep, dp, cp) shape encoded in a variant name."""
    prefix = variant.split("-")[0]
    if prefix in DEPLOYMENT_SPECS:
        return DEPLOYMENT_SPECS[prefix]
    # B4/B8 captures export generic dpX_tpY[_ppZ_epW] prefixes that are not part of
    # the B2-era spectrum table; parse them so multi-node replays do not KeyError.
    m = _GENERIC_DEPLOY_RE.match(prefix)
    if m:
        return dict(tp=int(m.group(2)), pp=int(m.group(3) or 1),
                    ep=int(m.group(4) or 1), dp=int(m.group(1)), cp=1)
    raise KeyError(
        f"unknown deployment prefix {prefix!r} in variant {variant!r}; "
        f"known prefixes: {sorted(DEPLOYMENT_SPECS)}"
    ) from None


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, records):
    with path.open("w") as output:
        for row in records:
            output.write(json.dumps(row) + "\n")


def input_trace(directory, profile, seed, count):
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / f"{profile}-seed{seed}.jsonl"
    yaml = df.HBF / "configs/workload_model" / PROFILES[profile]
    subprocess.run(
        [sys.executable, str(df.REPO / "scripts/hbf/synth_workload.py"),
         "--profile", str(yaml), "--profile-profile", profile,
         "--duration", "3600", "--seed", str(seed), "--format", "jsonl",
         "--out", str(raw)], cwd=df.REPO, check=True, stdout=subprocess.DEVNULL)
    valid, over_context = read_requests(raw, CONTEXT_LIMIT)
    if len(valid) < count:
        raise ValueError(f"{profile} seed {seed}: only {len(valid)} eligible requests, need {count}")
    kept = valid[:count]
    selected = raw.with_name(f"{raw.stem}-selected.jsonl")
    write_jsonl(selected, kept)
    df.dump(raw.with_suffix(".json"), {
        "profile": profile, "seed": seed, "generated": len(valid) + over_context,
        "over_context_limit": over_context, "selected": len(kept),
        "context_limit": CONTEXT_LIMIT,
        "sha256": df.provenance([raw, selected, yaml, MODEL_PATH,
                                 df.REPO / "scripts/hbf/synth_workload.py"]),
    })
    return kept


def discover_variants(directory):
    """List the variants that actually have captured anchor buckets.

    The legacy VARIANTS tuple only covers the 1-rank/8-card serial+parallel shapes.  The
    spectrum deployments (dp16_tp1 / dp8_tp2 / dp4_tp4 ...) export other prefixes, so a
    sweep over them has to read the capture directory instead of the hard-coded list.
    """
    directory = Path(directory)
    found = sorted(entry.name for entry in directory.iterdir()
                   if entry.is_dir() and any(child.is_dir() for child in entry.iterdir()))
    if not found:
        raise ValueError(f"no variant captures under {directory}")
    return tuple(found)


def dilate(trace, warmup, rate):
    first = trace[0]["arrival_time_ns"]
    start = trace[warmup]["arrival_time_ns"]
    stop = trace[-1]["arrival_time_ns"]
    measured = len(trace) - warmup
    mean_gap = (stop - start) / (measured - 1)
    if mean_gap <= 0:
        raise ValueError("need at least two distinct measurement arrivals")
    scale = NS / (rate * mean_gap)
    arrivals = [round((row["arrival_time_ns"] - first) * scale) for row in trace]
    window_end = arrivals[-1] + max(1, round(NS / rate))
    return arrivals, arrivals[warmup], window_end


class CaptureLibrary:
    def __init__(self, directory, variant, phase_anchors=None):
        self.directory = Path(directory) / variant
        self.variant = variant
        if phase_anchors is None:
            detected = {
                ph: sorted(int(path.name) for path in self.directory.iterdir()
                           if path.is_dir() and path.name.isdecimal()
                           and (path / ph / "capture.json").is_file())
                for ph in ("prefill", "decode")
            }
            if detected["prefill"] and detected["decode"]:
                phase_anchors = detected
        self.anchors = (sorted(set().union(*phase_anchors.values())) if phase_anchors else
                        sorted(int(path.name) for path in self.directory.iterdir()
                               if path.is_dir() and path.name.isdecimal()
                               and all((path / phase / "capture.json").is_file()
                                       for phase in ("prefill", "decode"))))
        self.phase_anchors = phase_anchors
        if not self.anchors:
            raise ValueError(f"no complete capture pairs in {self.directory}")
        self.cache = {}
        self.template_indexes = {}
        self.prepared = None
        self.hashes = {}
        self.placement = None
        self.capacities = {}
        self.hbm_configs = {}
        self.kv_capacity = {}
        self.staging_slots = None
        self.kv_per_token = None
        self.hbm_resident_bytes = 0
        self.hbf_read_latency_ns = 0.0

    def get(self, phase, length):
        anchors = self.phase_anchors[phase] if self.phase_anchors else self.anchors
        index = bisect_left(anchors, length)
        if index == len(anchors):
            raise ValueError(f"{self.variant}: context {length} exceeds captured anchors")
        anchor = anchors[index]
        key = phase, anchor
        if key in self.cache:
            return self.cache[key]
        capture = self.directory / str(anchor) / phase
        rss_before = compile_cache.rss_mib()
        graph, _, meta = df.compile_phase(capture)
        compile_cache.note_phase_rss(phase, rss_before, compile_cache.rss_mib())
        if (meta["passes"] != 1 or meta["phase"] != phase or meta["prompt_tokens"] != anchor
                or meta["pp"] != deployment_spec(self.variant)["pp"]):
            raise ValueError(f"invalid one-pass capture metadata in {capture}")
        placement = meta["placement_sha256"]
        self.hbm_resident_bytes = max(
            self.hbm_resident_bytes,
            sum(int(storage.get("weight_bytes", 0))
                for storage in (meta.get("storage") or {}).values()),
        )
        stats = capture / "hbf_stats.csv"
        if stats.is_file():
            try:
                with stats.open(newline="") as fh:
                    for row in csv.DictReader(fh):
                        if str(row.get("row_type") or "").strip() != "node":
                            continue
                        try:
                            latency = float(row.get("read_latency_p50_ns") or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if latency > self.hbf_read_latency_ns:
                            self.hbf_read_latency_ns = latency
            except OSError:
                pass
        if self.placement is not None and placement != self.placement:
            raise ValueError(f"mixed weight placement in {self.directory}")
        self.placement = placement
        for path in ("capture.json", "dataflow.tsv", "network.csv"):
            source = capture / path
            self.hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        for rank, config in meta["hbm_configs"].items():
            if rank in self.hbm_configs and config_values(self.hbm_configs[rank]) != config_values(config):
                raise ValueError(f"inconsistent calibrated HBM config for rank {rank} in {capture}")
            self.hbm_configs[rank] = config
        for resource, capacity in df.capacity_values(meta, Path(meta["topology"]), graph.events).items():
            if resource in self.capacities and self.capacities[resource] != capacity:
                raise ValueError(f"inconsistent capacity for {resource} in {capture}")
            self.capacities[resource] = capacity
        slots = {}
        for rank, storage in meta["storage"].items():
            free = meta["peak_bytes"] - sum(int(storage[f"{field}_bytes"])
                                            for field in ("weight", "activation", "cache", "staging"))
            self.kv_capacity[rank] = min(self.kv_capacity.get(rank, free), free)
            size = int(storage["staging_slot_bytes"])
            if size:
                slots[f"staging:{rank}"] = int(storage["staging_bytes"]) // size
        if self.staging_slots is not None and slots != self.staging_slots:
            raise ValueError(f"inconsistent staging capacity in {capture}")
        self.staging_slots = slots
        if phase == "prefill":
            writes = meta["kv_write_by_rank"]
            per_token = {rank: size // anchor for rank, size in writes.items()}
            if (set(per_token) != set(meta["storage"]) or
                    any(size % anchor or per_token[rank] <= 0 for rank, size in writes.items())):
                raise ValueError(f"unexpected prefill KV ledger in {capture}")
            if self.kv_per_token is not None and per_token != self.kv_per_token:
                raise ValueError(f"inconsistent per-token KV size in {capture}")
            self.kv_per_token = per_token
        else:
            reads = meta["kv_init_read_by_rank"]
            if self.kv_per_token is None:
                # pure-D never loads the prefill phase, so the per-token KV ledger has to
                # be derived from this decode capture's initial-read ledger instead of
                # being read off kv_write_by_rank.
                derived = {rank: size // anchor for rank, size in reads.items()}
                if (set(derived) != set(meta["storage"]) or anchor <= 0 or
                        any(size % anchor or derived[rank] <= 0 for rank, size in reads.items())):
                    raise ValueError(f"unexpected decode initial KV ledger in {capture}")
                self.kv_per_token = derived
            elif reads != {
                    rank: unit * anchor for rank, unit in self.kv_per_token.items()}:
                raise ValueError(f"unexpected decode initial KV ledger in {capture}")
        self.template_indexes[key] = len(self.cache)
        self.cache[key] = graph.events
        self.prepared = None
        return graph.events

    def load_trace_shapes(self, trace, phase="mixed"):
        wanted = ("prefill", "decode") if phase == "mixed" else (phase,)
        if self.phase_anchors:
            for name in wanted:
                lengths = {row["input_toks"] + (row["output_toks"] - 1 if name == "decode" else 0)
                           for row in trace}
                for length in sorted(lengths):
                    self.get(name, length)
            return
        phases = {name: set() for name in wanted}
        for row in trace:
            length = row["input_toks"]
            first = bisect_left(self.anchors, length)
            if "prefill" in phases:
                phases["prefill"].add(first)
            if "decode" in phases:
                last = bisect_left(self.anchors, length + row["output_toks"] - 1)
                phases["decode"].update(range(first, last + 1))
        for name, indexes in phases.items():
            if len(self.anchors) in indexes:
                raise ValueError(f"{self.variant}: trace exceeds captured context range")
            for index in sorted(indexes):
                self.get(name, self.anchors[index])

    def request(self, index, row, arrival, phase="mixed"):
        prompt, output = row["input_toks"], row["output_toks"]
        first = bisect_left(self.anchors, prompt)
        segments = []
        if phase != "decode":
            segments.append((self.template_indexes["prefill", self.anchors[first]], 1))
        # pure prefill: the request ends once its prompt is processed; pure decode:
        # the full-context KV is already resident, only decode steps remain.
        context = prompt
        stop = prompt if phase == "prefill" else prompt + output
        for anchor in self.anchors[first:]:
            if context >= stop:
                break
            end = min(stop, anchor + 1)
            segments.append((self.template_indexes["decode", anchor], end - context))
            context = end
        return dict(id=index, arrival_ns=arrival, segments=segments,
                    kv_bytes={rank: unit * (prompt if phase == "prefill" else prompt + output)
                              for rank, unit in self.kv_per_token.items()})

    def prepare_replay(self):
        if self.prepared is None:
            self.prepared = PreparedSegmentReplay(
                tuple(self.cache.values()), self.capacities, kv_capacity=self.kv_capacity,
                staging_slots=self.staging_slots, hbm_configs=self.hbm_configs)
        return self.prepared


def distribution(values):
    values = sorted(value for value in values if value is not None)
    report = {"n": len(values)}
    if values:
        report.update({f"p{percent}": values[math.ceil(percent / 100 * len(values)) - 1] / 1e6
                       for percent in (50, 95, 99)})
        report["max"] = values[-1] / 1e6
    return report


def replay_trace(library, trace, arrivals, *, diagnostics=None, phase="mixed"):
    library.load_trace_shapes(trace, phase=phase)
    if any(value <= 0 for value in library.kv_capacity.values()):
        raise ValueError(f"{library.variant}: no capacity for KV after weights and staging")
    prepared = library.prepare_replay()
    if diagnostics is not None:
        diagnostics["backend"] = "cpp" if prepared.native is not None else "python"
    started = time.perf_counter()
    try:
        report = prepared.run(
            library.request(index, row, arrival, phase=phase) for index, (row, arrival)
            in enumerate(zip(trace, arrivals)))
    finally:
        if diagnostics is not None:
            diagnostics["replay_wall_s"] = elapsed(started)
    if diagnostics is not None:
        diagnostics["completed_requests"] = len(report["requests"])
        diagnostics["sim_time_ns"] = report.get("makespan_ns")
    if len(report["requests"]) != len(trace):
        raise ValueError(f"{library.variant}: incomplete request ledger")
    for row, source in zip(report["requests"], trace):
        expected = 0 if phase == "prefill" else source["output_toks"]
        if len(row["token_ticks_ns"]) != expected:
            raise ValueError(f"{library.variant}: request {row['id']} lost tokens")
    return report


def backlog(rows, tick):
    return sum(row["arrival_ns"] <= tick < row["finish_ns"] for row in rows)


def measure(library, trace, warmup, rate, output, phase="mixed"):
    started = time.perf_counter()
    diagnostics = dict(status="ok", entrypoint="qwen_concurrency_replay", backend=None,
                       process_wall_s=None, replay_wall_s=None, sim_time_ns=None,
                       phase_mode=phase,
                       expected_requests=len(trace), completed_requests=None)
    try:
        result = _measure(library, trace, warmup, rate, output, diagnostics, phase=phase)
    except Exception as exc:
        diagnostics.update(status="failed", error=str(exc), end_to_end_wall_s=elapsed(started))
        output.mkdir(parents=True, exist_ok=True)
        df.dump(output / "metrics.json", diagnostics)
        print_summary(output, diagnostics)
        raise
    result.update(diagnostics, end_to_end_wall_s=elapsed(started))
    df.dump(output / "metrics.json", result)
    print_summary(output, result)
    return result


def _measure(library, trace, warmup, rate, output, diagnostics, phase="mixed"):
    arrivals, start, stop = dilate(trace, warmup, rate)
    result = replay_trace(library, trace, arrivals, diagnostics=diagnostics, phase=phase)
    rows = result.pop("requests")
    mid = (start + stop) // 2
    complete = sum(start <= row["finish_ns"] < stop for row in rows)
    output_tokens = sum(start <= tick < stop for row in rows for tick in row["token_ticks_ns"])
    input_tokens = sum(source["input_toks"] for source, row in zip(trace, rows)
                       if start <= row["finish_ns"] < stop)
    arriving_second = sum(mid <= row["arrival_ns"] < stop for row in rows)
    completed_second = sum(mid <= row["finish_ns"] < stop for row in rows)
    outstanding_mid, outstanding_end = backlog(rows, mid - 1), backlog(rows, stop - 1)
    durations = {metric[:-3]:
                 distribution(row[metric] for row in rows[warmup:])
                 for metric in ("ttft_ns", "tpot_ns", "latency_ns", "queue_ns")}
    traffic = Counter()
    for row in rows[warmup:]:
        traffic.update(row["transfer_bytes"])
    cards = math.prod(deployment_spec(library.variant).values())
    duration_s = (stop - start) / NS
    phase_tokens = input_tokens if phase == "prefill" else output_tokens
    result.update(target_rps=rate, offered_rps=(len(rows) - warmup) / duration_s,
                  request_throughput=complete / duration_s,
                  phase_mode=phase,
                  phase_tokens_per_s=phase_tokens / duration_s,
                  phase_tokens_per_s_per_gpu=phase_tokens / duration_s / cards,
                  # pure-D skips the prefill phase entirely; report 0 instead of the
                  # elapsed-wall ratio so the summary cannot read a fake P throughput.
                  prefill_tokens_per_s=(input_tokens / duration_s) if phase != "decode" else 0.0,
                  output_tokens_per_s=output_tokens / duration_s,
                  request_throughput_per_gpu=complete / duration_s / cards,
                  output_tokens_per_s_per_gpu=output_tokens / duration_s / cards,
                  gpu_count=cards, request_rows=len(rows) - warmup, latency_ms=durations,
                  measurement_window_ns=[start, stop], backlog_mid=outstanding_mid,
                  backlog_stop=outstanding_end, achieved_to_arrived_second_half=(
                      completed_second / arriving_second if arriving_second else None),
                  overloaded=(arriving_second > 0 and
                              completed_second < 0.95 * arriving_second and
                              outstanding_end > outstanding_mid),
                  bytes_by_resource=dict(sorted(traffic.items())),
                  kv_capacity_bytes=library.kv_capacity,
                  model="solo_ns3_anchors_upper_bucket_offline_replay",
                  validation="offline_estimate", hbm_model=MODEL_VERSION,
                  anchor_hashes=library.hashes)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "requests.jsonl", rows)
    return result


def rate_grid(capacities):
    lower = min(capacities) / 2
    upper = max(capacities) * 2
    count = math.ceil(math.log(upper / lower, math.sqrt(2)))
    return [lower * math.sqrt(2) ** step for step in range(count + 1)]


def pilot_rate(library, trace, phase="mixed"):
    result = replay_trace(library, trace, [0] * len(trace), phase=phase)
    makespan = result["makespan_ns"]
    if makespan <= 0:
        raise ValueError("invalid saturation pilot duration")
    return len(trace) * NS / makespan


def sweep(args, traces, variants, *, batch_started=None):
    batch_started = time.perf_counter() if batch_started is None else batch_started
    fixed_total = (len(set(args.rates)) * len(variants) * sum(map(len, traces.values()))
                   if args.rates else None)

    def write_progress(completed, failed):
        df.dump(args.output / "batch_progress.json", dict(
            batch_wall_s=elapsed(batch_started), completed=completed, failed=failed, reused=0,
            pending=(fixed_total - completed - failed if fixed_total is not None else None)))

    summary = []
    brackets = {}
    libraries = {variant: CaptureLibrary(args.captures, variant) for variant in variants}
    for library in libraries.values():
        for by_seed in traces.values():
            for trace in by_seed.values():
                library.load_trace_shapes(trace)
    for profile, by_seed in traces.items():
        rates = sorted(set(args.rates or []))
        if not rates:
            estimates = {variant: pilot_rate(library, by_seed[7][:args.warmup], phase=args.phase)
                         for variant, library in libraries.items()}
            df.dump(args.output / f"{profile}-pilot.json", estimates)
            rates = rate_grid(estimates.values())
        seen = {}

        def run(rate):
            if rate in seen:
                return seen[rate]
            results = {variant: [] for variant in variants}
            for variant, library in libraries.items():
                for seed, trace in by_seed.items():
                    directory = args.output / profile / variant / f"seed{seed}" / format(rate, ".12g")
                    try:
                        result = measure(library, trace, args.warmup, rate, directory,
                                         phase=args.phase)
                    except Exception:
                        write_progress(len(summary), 1)
                        raise
                    results[variant].append(result["overloaded"])
                    summary.append(dict(profile=profile, variant=variant, seed=seed,
                                        target_rps=rate, offered_rps=result["offered_rps"],
                                        request_throughput=result["request_throughput"],
                                        request_throughput_per_gpu=result["request_throughput_per_gpu"],
                                        output_tokens_per_s=result["output_tokens_per_s"],
                                        output_tokens_per_s_per_gpu=result["output_tokens_per_s_per_gpu"],
                                        ttft_p99_ms=result["latency_ms"]["ttft"].get("p99"),
                                        tpot_p99_ms=result["latency_ms"]["tpot"].get("p99"),
                                        e2e_p99_ms=result["latency_ms"]["latency"].get("p99"),
                                        overloaded=result["overloaded"],
                                        replay_wall_s=result["replay_wall_s"],
                                        end_to_end_wall_s=result["end_to_end_wall_s"],
                                        metrics=str(directory / "metrics.json")))
            seen[rate] = {variant: sum(values) > len(values) / 2
                          for variant, values in results.items()}
            with (args.output / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
            write_progress(len(summary), 0)
            return seen[rate]

        for rate in rates:
            run(rate)
        if args.rates:
            continue
        while any(seen[rates[0]].values()):
            if len(rates) >= 64:
                raise RuntimeError(f"{profile}: no lower stable rate found in 64 rates")
            rates.insert(0, rates[0] / math.sqrt(2))
            run(rates[0])
        while not all(seen[rates[-1]].values()):
            if len(rates) >= 64:
                raise RuntimeError(f"{profile}: overload was not bracketed in 64 rates")
            rates.append(rates[-1] * math.sqrt(2))
            run(rates[-1])
        brackets[profile] = {}
        for variant in variants:
            upper = next(index for index, rate in enumerate(rates) if seen[rate][variant])
            low_rate, high_rate = rates[upper - 1], rates[upper]
            midpoint = math.sqrt(low_rate * high_rate)
            if run(midpoint)[variant]:
                high_rate = midpoint
            else:
                low_rate = midpoint
            brackets[profile][variant] = dict(stable_rps=low_rate, overloaded_rps=high_rate)
        df.dump(args.output / "saturation_brackets.json", brackets)
    paired = []
    by_key = {(row["profile"], row["variant"], row["seed"], row["target_rps"]): row
              for row in summary}
    for row in summary:
        if not row["variant"].endswith("2_4"):
            continue
        seriality = row["variant"].rsplit("-", 1)[0]
        baseline = by_key.get((row["profile"], f"{seriality}-0_6", row["seed"], row["target_rps"]))
        if baseline is None:
            # Spectrum deployments (dp8_tp2 / dp4_tp4 ...) have no same-deployment 0_6
            # partner, so the paired 2:4/0:6 ratio is only defined for legacy shapes.
            continue
        paired.append({
            "profile": row["profile"], "deployment": seriality,
            "seed": row["seed"], "target_rps": row["target_rps"],
            "output_throughput_2_4_over_0_6": (
                row["output_tokens_per_s"] / baseline["output_tokens_per_s"]
                if baseline["output_tokens_per_s"] else None),
            "ttft_p99_2_4_over_0_6": row["ttft_p99_ms"] / baseline["ttft_p99_ms"]
            if baseline["ttft_p99_ms"] else None,
        })
    df.dump(args.output / "paired_comparisons.json", paired)
    write_progress(len(summary), 0)


def main():
    batch_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--validation", type=Path, help="representative validation summary.json")
    parser.add_argument("--allow-unvalidated", action="store_true",
                        help="run an exploratory adaptive sweep after packet tolerance failures")
    parser.add_argument("--inputs", type=Path, default=df.HBF / "configs/qwen_concurrency_inputs")
    parser.add_argument("--output", type=Path, default=df.HBF / "data/sim_outputs/qwen_concurrency")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--rates", type=float, nargs="+")
    parser.add_argument("--phase", choices=("mixed", "prefill", "decode"), default="mixed",
                        help="trace trajectory: mixed = prefill+decode per request; "
                             "prefill = prompt only (output_toks=0); "
                             "decode = decode steps only (context KV already resident)")
    args = parser.parse_args()
    if args.warmup < 1 or args.requests < 2:
        parser.error("need positive warmup and at least two measured requests")
    if not args.prepare_only and args.captures is None:
        parser.error("--captures is required for the sweep")
    if args.rates and any(not math.isfinite(rate) or rate <= 0 for rate in args.rates):
        parser.error("rates must be positive and finite")
    if not args.prepare_only and not args.rates and 7 not in args.seeds:
        parser.error("the adaptive sweep requires pilot seed 7")
    if not args.prepare_only and not args.rates and args.validation is None:
        if not args.allow_unvalidated:
            parser.error("the adaptive sweep requires a representative --validation summary")
    if args.validation:
        validation = json.loads(args.validation.read_text())
        for variant in (discover_variants(args.captures) if args.captures else VARIANTS):
            row = validation.get(variant, {})
            if not row or row.get("validation") == "failed":
                parser.error(f"{variant} needs a successful solo ledger before the sweep")
            if not args.allow_unvalidated and row.get("hbm_model") != MODEL_VERSION:
                parser.error(f"{variant} needs a {MODEL_VERSION} validation summary")
            if (not args.allow_unvalidated and variant.startswith("parallel-")
                    and set(row.get("scenarios", ())) != {
                        "two_simultaneous", "eight_staggered", "twelve_staggered"}):
                parser.error(f"{variant} needs the 2, 8 and 12 request scenarios")
            if (not args.rates and not args.allow_unvalidated
                    and any(scenario["status"] != "passed" or scenario.get("frozen", {}).get("status") != "passed"
                            for scenario in row.get("scenarios", {}).values())):
                parser.error(f"{variant} failed packet tolerances; use --allow-unvalidated "
                             "for exploratory offline estimates")
    traces = {profile: {seed: input_trace(args.inputs.resolve(), profile, seed,
                                          args.warmup + args.requests)
                        for seed in args.seeds} for profile in args.profiles}
    if args.prepare_only:
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.validation:
        df.dump(args.output / "representative_validation.json", validation)
    df.publish_results(args.output)
    variant_names = discover_variants(args.captures) if args.captures else VARIANTS
    sweep(args, traces, variant_names, batch_started=batch_started)


if __name__ == "__main__":
    main()
