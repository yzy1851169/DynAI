"""Shared capture library and workload helpers for the DataFlow replay path.

``CaptureLibrary`` loads verified ns-3 (MTU=1024) DataFlow captures and compiles
each anchor phase through ``run_dataflow.compile_phase``.  It is shared by the
DataFlow serving adapter, probes and replay tooling; the legacy sweep CLI lives
under ``scripts/hbf/legacy/run_qwen_concurrency.py``.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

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

from dataflow_capture import (
    CONTEXT_LIMIT,
    DEPLOYMENTS,
    DEPLOYMENTS_B2_SPECTRUM,
    MODEL_PATH,
    RATIOS,
)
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
    "longctx_1k": "longctx_profiles.yaml",
    "longctx_4k": "longctx_profiles.yaml",
    "longctx_16k": "longctx_profiles.yaml",
    "longctx_32k": "longctx_profiles.yaml",
}
VARIANTS = tuple(f"{name}-{ratio}" for name in DEPLOYMENTS for ratio in RATIOS.values())
NS = 1_000_000_000

DEPLOYMENT_SPECS = dict(DEPLOYMENTS_B2_SPECTRUM)
DEPLOYMENT_SPECS.update(DEPLOYMENTS)
_GENERIC_DEPLOY_RE = re.compile(r"^dp(\d+)_tp(\d+)(?:_pp(\d+)_ep(\d+))?$")


def deployment_spec(variant: str) -> dict:
    """Resolve the (tp, pp, ep, dp, cp) shape encoded in a variant name."""
    prefix = variant.split("-")[0]
    if prefix in DEPLOYMENT_SPECS:
        return DEPLOYMENT_SPECS[prefix]
    m = _GENERIC_DEPLOY_RE.match(prefix)
    if m:
        return dict(tp=int(m.group(2)), pp=int(m.group(3) or 1),
                    ep=int(m.group(4) or 1), dp=int(m.group(1)), cp=1)
    raise KeyError(
        f"unknown deployment prefix {prefix!r} in variant {variant!r}; "
        f"known prefixes: {sorted(DEPLOYMENT_SPECS)}"
    ) from None


def read_jsonl(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, records):
    with Path(path).open("w") as output:
        for row in records:
            output.write(json.dumps(row) + "\n")


def input_trace(directory, profile, seed, count):
    """Generate/cache one workload-V4-compatible request stream via synth_workload."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / f"{profile}-seed{seed}.jsonl"
    yaml = df.HBF / "configs/workload_model" / PROFILES[profile]
    synth = df.REPO / "scripts/hbf/dse/synth_workload.py"
    subprocess.run(
        [sys.executable, str(synth),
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
        "sha256": df.provenance([raw, selected, yaml, MODEL_PATH, synth]),
    })
    return kept


def discover_variants(directory):
    directory = Path(directory)
    found = sorted(entry.name for entry in directory.iterdir()
                   if entry.is_dir() and any(child.is_dir() for child in entry.iterdir()))
    if not found:
        raise ValueError(f"no variant captures under {directory}")
    return tuple(found)


class CaptureLibrary:
    """Compiled DataFlow anchor library for a single captured variant."""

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
        self.placements = {}
        self.capacities = {}
        self.hbm_configs = {}
        self.kv_capacity = {}
        self.staging_slots = None
        self.kv_per_token = None
        self.hbm_resident_bytes = 0
        self.hbf_read_latency_ns = 0.0
        self.four_d_meta = {}

    def capture_meta(self, phase, anchor):
        """Return the compiled capture metadata (incl. 4-D snapshot hashes)."""
        key = (phase, int(anchor))
        if key in self.four_d_meta:
            return self.four_d_meta[key]
        path = self.directory / str(int(anchor)) / phase / "capture.json"
        if path.is_file():
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            if isinstance(meta, dict):
                self.four_d_meta[key] = dict(meta)
                return self.four_d_meta[key]
        return {}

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
        from branch_gate import validate_dataflow_metadata
        validate_dataflow_metadata(
            meta, require_assets=False, require_mtu=True, require_four_d=True,
            context=str(capture / "capture.json"),
        )
        self.four_d_meta[(phase, int(anchor))] = dict(meta)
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
            if int(meta.get("four_d_schema") or 0) != 1:
                raise ValueError(f"mixed weight placement in {self.directory}")
            # 4-D snapshots carry snapshot-specific expert working sets, so
            # each captured snapshot has its own valid weight placement.
        if self.placement is None:
            self.placement = placement
        self.placements[key] = placement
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
        is_four_d = int(meta.get("four_d_schema") or 0) == 1
        if phase == "prefill":
            writes = meta["kv_write_by_rank"]
            if is_four_d:
                per_token = {rank: max(1, (int(size) + anchor - 1) // anchor)
                             for rank, size in writes.items()}
                for rank in meta["storage"]:
                    per_token.setdefault(rank, 1)
            else:
                per_token = {rank: size // anchor for rank, size in writes.items()}
                if (set(per_token) != set(meta["storage"]) or
                        any(size % anchor or per_token[rank] <= 0 for rank, size in writes.items())):
                    raise ValueError(f"unexpected prefill KV ledger in {capture}")
            if self.kv_per_token is not None and per_token != self.kv_per_token:
                if not is_four_d:
                    raise ValueError(f"inconsistent per-token KV size in {capture}")
            elif self.kv_per_token is None:
                self.kv_per_token = per_token
        else:
            reads = meta["kv_init_read_by_rank"]
            if self.kv_per_token is None:
                if is_four_d and anchor > 0:
                    derived = {rank: max(1, (int(size) + anchor - 1) // anchor)
                               for rank, size in reads.items()}
                    for rank in meta["storage"]:
                        derived.setdefault(rank, 1)
                    self.kv_per_token = derived
                else:
                    derived = {rank: size // anchor for rank, size in reads.items()}
                    if (set(derived) != set(meta["storage"]) or anchor <= 0 or
                            any(size % anchor or derived[rank] <= 0 for rank, size in reads.items())):
                        raise ValueError(f"unexpected decode initial KV ledger in {capture}")
                    self.kv_per_token = derived
            elif not is_four_d and reads != {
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
