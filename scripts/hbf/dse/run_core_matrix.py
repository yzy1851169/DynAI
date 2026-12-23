#!/usr/bin/env python3
"""Execute the frozen 162-row SimAI HBF core matrix (324 phase runs).

Each row runs in an isolated working directory so that concurrent NS-3 runs do
not share trace/CSV outputs. Results are written as one metrics.json per phase
plus an append-only summary JSONL used by the aggregation/report steps.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Same-directory import: every runner and analysis must share one validity gate.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_validity import (  # noqa: E402
    GLOBAL_FINISH_SOURCES,
    RunValidationError,
    collect_provenance,
    count_fct_rows,
    validate_simai_inputs,
    write_provenance as write_provenance_sidecar,
)
from write_provenance import hbf_model_version, stack_model_info  # noqa: E402
from simai_runner import v2_expected_flows  # noqa: E402
from generate_dataflow import HIGH_FIDELITY_MANIFEST, PD_MANIFEST  # noqa: E402
from moe_execution_graph import load_graph_tsv  # noqa: E402
import capacity_ledger  # noqa: E402
import moe_workload_manifest  # noqa: E402

import run_artifacts
from run_summary import elapsed, print_summary

CLOCK_GHZ = 1.0  # SimAI FREQ: 1 cycle == 1 ns
RSS_PER_JOB_GB = 4.0  # observed 2.4-3.0 GB per NS-3 run, plus headroom
CPU_RESERVE = 4  # leave room for the orchestrator / interactive work
NS3_TOPOLOGY = {
    "A1_B1": "Rail_Opti_SingleToR_8g_8gps_200Gbps_H20",
    "A2": "Rail_Opti_SingleToR_8g_4gps_200Gbps_H20",
    "A3": "Rail_Opti_SingleToR_8g_2gps_200Gbps_H20",
    "B2": "Rail_Opti_SingleToR_16g_8gps_200Gbps_H20",
    "B4": "Rail_Opti_SingleToR_32g_8gps_200Gbps_H20",
    "B8": "Rail_Opti_SingleToR_64g_8gps_200Gbps_H20",
}


def resolve_topology_path(repo_root, results_dir, topology_key):
    """Return the NS-3 topology file for a topology key.

    Generated topology files live in the repository root and are gitignored
    upstream (`/Rail_Opti_SingleToR_*`). A copy is staged under
    `results/.../configs/topologies/<key>/network.txt` so that a copied results
    tree is self-contained; that copy wins when present, otherwise we fall back
    to the repository root.
    """
    local = os.path.join(
        results_dir, "configs", "topologies", topology_key, "network.txt"
    )
    if os.path.isfile(local):
        return local
    return os.path.join(repo_root, NS3_TOPOLOGY[topology_key])
CONF_PATH_KEYS = (
    "FLOW_FILE",
    "TRACE_FILE",
    "TRACE_OUTPUT_FILE",
    "FCT_OUTPUT_FILE",
    "PFC_OUTPUT_FILE",
    "QLEN_MON_FILE",
    "BW_MON_FILE",
    "RATE_MON_FILE",
    "CNP_MON_FILE",
)

SUMMARY_LOCK = threading.Lock()
CPUSET_LOCK = threading.Lock()
CPUSET_SLOT = [0]


def detect_numa_cpus():
    """Return one CPU list per NUMA node (empty list when unavailable)."""
    nodes = []
    for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
        try:
            with open(path) as stream:
                spec = stream.read().strip()
        except OSError:
            return []
        cpus = []
        for part in spec.split(","):
            if "-" in part:
                start, end = part.split("-", 2)
                cpus.extend(range(int(start), int(end) + 1))
            elif part:
                cpus.append(int(part))
        if cpus:
            nodes.append(cpus)
    return nodes


def mem_available_gb():
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0 / 1024.0
    except OSError:
        pass
    return None


def next_cpuset():
    """Round-robin the NUMA nodes so concurrent runs spread across sockets."""
    nodes = detect_numa_cpus()
    if not nodes:
        return None
    with CPUSET_LOCK:
        cpus = nodes[CPUSET_SLOT[0] % len(nodes)]
        CPUSET_SLOT[0] += 1
    return cpus


def cpuset_string(cpus):
    ranges = []
    start = prev = None
    for cpu in cpus:
        if start is None:
            start = prev = cpu
            continue
        if cpu == prev + 1:
            prev = cpu
            continue
        ranges.append(str(start) if start == prev else "%d-%d" % (start, prev))
        start = prev = cpu
    if start is not None:
        ranges.append(str(start) if start == prev else "%d-%d" % (start, prev))
    return ",".join(ranges)


def default_jobs():
    """Physical cores (HT siblings excluded) minus a small reserve."""
    logical = os.cpu_count() or 8
    physical = max(1, logical // 2)
    return max(1, min(24, physical - CPU_RESERVE))


def load_jsonl(path):
    rows = []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stack_split_key(core_row):
    """Directory tag for the HBM/HBF stack split of a core row."""
    stack = core_row.get("stack_model") or {}
    if not stack:
        return None
    return "%s_hbm%d_hbf%d" % (
        stack["gpu_stack_sku"],
        stack["hbm_stacks_per_gpu"],
        stack["hbf_stacks_per_gpu"],
    )


def build_conf(template_path, workdir, mtu=0):
    lines = []
    with open(template_path) as stream:
        for raw in stream:
            parts = raw.split(None, 1)
            key = parts[0] if parts else ""
            if key in CONF_PATH_KEYS:
                target = os.path.join(workdir, "ns3_" + key.lower() + ".txt")
                lines.append("%s %s\n" % (key, target))
            elif key == "ENABLE_TRACE":
                lines.append("ENABLE_TRACE 0\n")
            elif key == "PACKET_PAYLOAD_SIZE" and mtu:
                lines.append("PACKET_PAYLOAD_SIZE %d\n" % mtu)
            else:
                lines.append(raw)
    if mtu and not any(line.startswith("PACKET_PAYLOAD_SIZE ") for line in lines):
        lines.append("PACKET_PAYLOAD_SIZE %d\n" % mtu)
    conf_path = os.path.join(workdir, "SimAI.conf")
    with open(conf_path, "w") as stream:
        stream.writelines(lines)
    return conf_path


def parse_end_to_end(path):
    with open(path) as stream:
        rows = list(csv.reader(stream))
    if len(rows) < 2:
        return {}
    header = [cell.strip() for cell in rows[0]]
    values = [cell.strip() for cell in rows[1]]
    parsed = {}
    for name, value in zip(header, values):
        parsed[name] = value
    return parsed


# Physical envelope for a single layer's exposed collective time. Large
# AllReduce messages are legitimately bandwidth-bound (dense b64 moves ~2 GB per
# layer, several ms at the modelled 300 GB/s), so a flat "must be < 1 ms" test
# false-positives there. The guard therefore pins latency-dominated collectives
# (<= 64 MB, where a 1000x fixed-latency error cannot hide) and otherwise only
# demands an implied bandwidth above 20 GB/s (the slowest link in these
# topologies is 200 Gbps).
LAYER_COMM_LATENCY_CEIL_US = 1000.0
LAYER_COMM_FLOOR_BW_GBPS = 20.0
LAYER_COMM_SMALL_MESSAGE_BYTES = 64e6
# The bound is a heuristic (a flat ceiling for sub-64MB messages), so a run that
# lands a few percent above it is not the millisecond-class bug this guard is
# for. 1.25x keeps an order-of-magnitude regression red while ignoring the
# heuristic's edge.
LAYER_COMM_GUARD_TOLERANCE = 1.25


def layer_comm_bound_us(hidden, batch, tokens):
    """Upper bound (us) for one layer's exposed collective time."""
    if not hidden:
        return None
    est_bytes = 2.0 * int(batch) * max(int(tokens), 1) * float(hidden) * 2.0
    if est_bytes <= LAYER_COMM_SMALL_MESSAGE_BYTES:
        return LAYER_COMM_LATENCY_CEIL_US
    bw_us = est_bytes / (LAYER_COMM_FLOOR_BW_GBPS * 1e9) * 1e6
    return max(LAYER_COMM_LATENCY_CEIL_US, bw_us)


def model_hidden_size(results_dir, model):
    """hidden_size from configs/model_configs/<model>.json, or None."""
    if not model:
        return None
    path = os.path.join(results_dir, "configs", "model_configs", model + ".json")
    try:
        with open(path) as stream:
            return json.load(stream).get("hidden_size")
    except (OSError, ValueError):
        return None


def parse_layer_comm_max(path, prefixes=("attention_", "layer_", "moe_"),
                         passes=1):
    """Largest per-layer "fwd exposed comm" (us), normalised per pass.

    This is the guard that catches the ns/ps send_lat class of bug: a single
    collective that costs milliseconds means the per-flow fixed latency is off
    by orders of magnitude, not that the fabric is slow (the ns-3 flow records
    would show microseconds for the very same message). Prefixes cover MoE
    (attention_/moe_route_/moe_expert_) and dense (layer_N) workloads.

    The per-layer table accumulates over the whole run, so a multi-pass decode
    workload reports D steps' worth of comm in one row; dividing by `passes`
    keeps the guard on the single-collective scale.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path) as stream:
            rows = list(csv.reader(stream))
    except OSError:
        return None
    if len(rows) < 3:
        return None
    idx_name = None
    idx_comm = None
    best = None
    for row in rows:
        cells = [cell.strip() for cell in row]
        if idx_name is None:
            # The summary block is written before the per-layer table, so the
            # layer header is not necessarily the first row.
            if "layer_name" in cells and "fwd exposed comm" in cells:
                idx_name = cells.index("layer_name")
                idx_comm = cells.index("fwd exposed comm")
            continue
        if len(row) <= max(idx_name, idx_comm):
            continue
        if not cells[idx_name].startswith(prefixes):
            continue
        value = metric_number(row[idx_comm])
        if value is None:
            continue
        value = value / max(1, int(passes))
        best = value if best is None else max(best, value)
    return best


def metric_number(cell):
    match = re.match(r"\s*(-?[0-9.]+)", cell or "")
    return float(match.group(1)) if match else None


def parse_hbf_stats(path):
    if not os.path.exists(path):
        return {}
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    totals = {
        "host_read_bytes": 0,
        "nand_sensed_bytes": 0,
        "host_interface_utilization": 0.0,
        "nand_sense_utilization": 0.0,
        "cache_hit_commands": 0,
        "cache_miss_commands": 0,
        "cache_hit_bytes": 0,
        "cache_miss_requested_bytes": 0,
        "page_buffer_evictions": 0,
        "pending_fill_waits": 0,
        "read_latency_p50_ns": 0,
        "read_latency_p99_ns": 0,
        "bank_queue_wait_mean_ns": 0,
        "weight_wait_ns": 0,
        "max_weight_wait_ns": 0,
        "prefetch_bytes": 0,
        "useful_prefetch_bytes": 0,
        "late_prefetch_bytes": 0,
        "wasted_prefetch_bytes": 0,
        "write_bytes": 0,
    }
    rank_keys = {
        "host_read_bytes",
        "nand_sensed_bytes",
        "cache_hit_commands",
        "cache_miss_commands",
        "cache_hit_bytes",
        "cache_miss_requested_bytes",
        "weight_wait_ns",
        "max_weight_wait_ns",
        "prefetch_bytes",
        "useful_prefetch_bytes",
        "late_prefetch_bytes",
        "wasted_prefetch_bytes",
        "write_bytes",
    }
    rank_rows = 0
    for row in rows:
        if row.get("row_type") == "node":
            for key in (
                "host_interface_utilization",
                "nand_sense_utilization",
                "read_latency_p50_ns",
                "read_latency_p99_ns",
                "bank_queue_wait_mean_ns",
                "page_buffer_evictions",
                "pending_fill_waits",
            ):
                totals[key] = float(row.get(key) or 0.0)
            continue
        if row.get("row_type") != "rank":
            continue
        rank_rows += 1
        for key in rank_keys:
            totals[key] += int(float(row.get(key) or 0))
        totals["max_weight_wait_ns"] = max(
            totals["max_weight_wait_ns"], int(float(row.get("max_weight_wait_ns") or 0))
        )
    totals["page_buffer_evictions"] = int(totals["page_buffer_evictions"])
    totals["pending_fill_waits"] = int(totals["pending_fill_waits"])
    totals["read_latency_p50_ns"] = int(totals["read_latency_p50_ns"])
    totals["read_latency_p99_ns"] = int(totals["read_latency_p99_ns"])
    totals["bank_queue_wait_mean_ns"] = int(totals["bank_queue_wait_mean_ns"])
    totals["ranks"] = rank_rows
    return totals


FINISH_PATTERNS = (
    # Cross-rank aggregate printed by InferenceMetrics' atexit hook. Works on
    # every backend (analytical included).
    (
        "inference_metrics",
        r"\[SIMAI_FINISH\]\s+max_finish_tick_ns=(\d+)"
        r"\s+rank0_finish_tick_ns=(\d+)",
    ),
    # ns-3 global end of simulation, printed by the atexit stats hook.
    ("sim_finish", r"\[NS3_STATS\]\s+events=\d+\s+sim_time_ns=(\d+)"),
    # Legacy stage-0 finish. Under-estimates PP runs by ~PP.
    ("rank0_legacy", r"all passes finished at time:\s*(\d+)"),
)


def parse_finish(stdout):
    """Pick the most authoritative end-of-run tick from the simulator log."""
    for source, pattern in FINISH_PATTERNS:
        match = re.search(pattern, stdout)
        if not match:
            continue
        rank0 = None
        if source == "inference_metrics":
            rank0 = int(match.group(2))
        if rank0 is None:
            legacy = re.search(FINISH_PATTERNS[2][1], stdout)
            if legacy:
                rank0 = int(legacy.group(1))
        return {"tick": int(match.group(1)), "rank0": rank0, "source": source}
    return None


def parse_inference_events(path):
    if not os.path.exists(path):
        return {}
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    arrival = None
    pass_ticks = {}
    complete = None
    for row in rows:
        tick = int(row["tick_ns"])
        if row["kind"] == "arrival" and arrival is None:
            arrival = tick
        elif row["kind"] == "pass_complete":
            # One row per PP stage: a pass only ends when the last stage does.
            pass_id = int(row.get("pass") or 0)
            pass_ticks[pass_id] = max(pass_ticks.get(pass_id, 0), tick)
        elif row["kind"] == "complete":
            complete = tick
    pass_ticks = [pass_ticks[pass_id] for pass_id in sorted(pass_ticks)]
    summary = {}
    if arrival is not None:
        summary["arrival_tick_ns"] = arrival
    if complete is not None:
        summary["complete_tick_ns"] = complete
    if pass_ticks and arrival is not None:
        pass_ms = []
        previous = arrival
        for tick in pass_ticks:
            pass_ms.append(round((tick - previous) / 1e6, 6))
            previous = tick
        summary["pass_ms"] = pass_ms
        summary["passes"] = len(pass_ms)
        summary["ttft_ms"] = pass_ms[0]
        if len(pass_ms) > 1:
            summary["tpot_ms"] = round(
                sum(pass_ms[1:]) / (len(pass_ms) - 1), 6
            )
        else:
            summary["tpot_ms"] = pass_ms[0]
    return summary


def derive_metrics(core, phase, finish, e2e, hbf, inference, decode_steps=None):
    ns_per_cycle = 1.0 / CLOCK_GHZ
    total_cycles = finish["tick"] if finish else None
    phase_ms = total_cycles * ns_per_cycle / 1e6 if total_cycles else None
    rank0_phase_ms = None
    if finish and finish.get("rank0"):
        rank0_phase_ms = finish["rank0"] * ns_per_cycle / 1e6
    batch = int(core["workload"]["batch"])
    decode_tokens = int(core["workload"]["decode_tokens"])
    prompt_tokens = int(core["workload"]["prompt_tokens"])
    pp = int((core.get("parallel") or {}).get("pp") or 1)
    passes = inference.get("passes")
    # Decode passes baked into the workload. Falls back to the manifest's
    # decode_tokens for pre-model runs that only carried one pass.
    decode_steps = int(decode_steps or 0) or (
        decode_tokens if phase == "decode" else 0
    )
    bubble_us = metric_number(e2e.get("bubble time"))
    metrics = {
        "metrics_schema": "2.1",
        # Per-flow collective latency is injected in nanoseconds (see
        # AstraSimNetwork SendFlow). Recorded here so a pre-fix run cannot be
        # mistaken for a post-fix one.
        "send_lat_unit": "ns",
        "phase_ms": phase_ms,
        "total_cycles": total_cycles,
        "rank0_phase_ms": rank0_phase_ms,
        "finish_source": finish["source"] if finish else None,
        "pp_serial_ratio": (
            phase_ms / rank0_phase_ms if phase_ms and rank0_phase_ms else None
        ),
        # The end-to-end CSV reports microseconds; expose milliseconds here so
        # it lines up with phase_ms / rank0_phase_ms.
        "bubble_ms": bubble_us / 1e3 if bubble_us is not None else None,
        "batch": batch,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "e2e_csv": e2e,
        "hbf": hbf,
        "inference": inference,
    }
    warnings = []
    if finish and finish["source"] == "rank0_legacy":
        warnings.append("rank0_legacy_finish")
    if pp > 1 and passes in (None, 1):
        warnings.append("single_microbatch_pp")
    metrics["warnings"] = warnings
    metrics["compute_ms"] = metric_number(e2e.get("total comp"))
    # NOTE: the *_ms columns below came from the end-to-end CSV, whose time
    # column is microseconds; the historical names are kept for comparability
    # with pre-2.1 rows. New code should read the explicit *_us fields.
    metrics["exposed_comm_ms"] = metric_number(e2e.get("total exposed comm"))
    metrics["comm_units"] = "us"
    metrics["ep_comm_us"] = metric_number(e2e.get("Expose_EP_comm"))
    metrics["unattributed_us"] = metric_number(e2e.get("unattributed comm"))
    metrics["comm_breakdown_us"] = {
        "dp": metric_number(e2e.get("Expose DP comm")),
        "dp_ep": metric_number(e2e.get("Expose DP_EP comm")),
        "tp": metric_number(e2e.get("Expose TP comm")),
        "ep": metric_number(e2e.get("Expose_EP_comm")),
        "pp": metric_number(e2e.get("Expose_PP_comm")),
        "bubble": bubble_us,
        "unattributed": metric_number(e2e.get("unattributed comm")),
        "total": metric_number(e2e.get("Total time")),
        "compute": metric_number(e2e.get("total comp")),
    }
    # Path time of the rank-0 stage only; kept for backward comparison with
    # pre-schema-2.0 runs. Do not use it as the request latency.
    metrics["end_to_end_csv_ms"] = metric_number(e2e.get("Total time"))
    metrics["weight_wait_ms"] = (
        hbf.get("weight_wait_ns", 0) / 1e6 / max(1, hbf.get("ranks", 1))
    )
    if phase == "prefill" and phase_ms:
        metrics["ttft_ms"] = phase_ms
        metrics["prefill_tokens_per_s"] = batch * prompt_tokens / (phase_ms / 1e3)
    if phase == "decode" and phase_ms:
        metrics["decode_ms"] = phase_ms
        step_ms = inference.get("tpot_ms") or phase_ms
        metrics["decode_step_ms"] = step_ms
        metrics["tpot_ms"] = step_ms
        metrics["decode_tokens_per_s"] = batch / (step_ms / 1e3)
        # Per-step distribution: with D passes the run records one pass_complete
        # per step, so the spread is observable instead of a single number.
        pass_ms = list(inference.get("pass_ms") or [])
        step_samples = pass_ms[1:] if len(pass_ms) > 1 else pass_ms
        metrics["passes"] = passes
        metrics["decode_steps"] = decode_steps
        if step_samples:
            ordered = sorted(step_samples)
            metrics["tpot_p50_ms"] = ordered[len(ordered) // 2]
            mean = sum(step_samples) / len(step_samples)
            if len(step_samples) > 1 and mean > 0:
                variance = sum((s - mean) ** 2 for s in step_samples)
                metrics["tpot_cv"] = (variance / len(step_samples)) ** 0.5 / mean
        # Legacy extrapolation priced all 512 decode tokens as one step. With
        # real passes the phase already covers them, so only keep it for
        # single-pass runs.
        if not passes or passes <= 1:
            metrics["decode_tokens_per_s_extrapolated"] = (
                batch * decode_tokens / (phase_ms / 1e3)
            )
        metrics["decode_step_tokens_per_s"] = batch / (step_ms / 1e3)
        # A reduced pass count measures fewer steps than the request has. The
        # per-step time is flat in D (verified to 0.2%), so the request-level
        # numbers come from scaling the measured step, and the measured total
        # stays available as decode_ms.
        measured_passes = int(passes or 0) or 1
        if decode_steps and decode_steps > measured_passes:
            metrics["decode_full_ms"] = step_ms * decode_steps
            metrics["decode_extrapolated_from"] = measured_passes
            metrics["request_throughput_per_s"] = 1.0 / (
                metrics["decode_full_ms"] / 1e3)
        else:
            metrics["decode_full_ms"] = phase_ms
            metrics["request_throughput_per_s"] = 1.0 / (phase_ms / 1e3)
    elif phase == "decode":
        metrics["decode_steps"] = decode_steps
        metrics["passes"] = passes
    return metrics


def workload_lines(path):
    try:
        with open(path) as stream:
            stream.readline()
            return int(stream.readline().strip())
    except (OSError, ValueError):
        return 1


def order_rows(exec_rows, core_by_id, order):
    """Order phase runs so cheap rows land first when wall clock is tight."""
    if order != "cost":
        return exec_rows
    grouped = {}
    for row in exec_rows:
        grouped.setdefault(row["run_id"], []).append(row)

    def row_cost(run_id):
        rows = grouped[run_id]
        batch = int(core_by_id[run_id]["workload"]["batch"])
        cost = 0.0
        for row in rows:
            factor = 1.0 if row["phase"] == "prefill" else 0.02
            cost = max(
                cost, float(workload_lines(row["workload"])) * (batch + 1) * factor
            )
        return cost

    ordered = []
    for run_id in sorted(grouped, key=lambda item: (row_cost(item), item)):
        ordered.extend(
            sorted(grouped[run_id], key=lambda row: 0 if row["phase"] == "prefill" else 1)
        )
    return ordered


_BINARY_DIGEST = {}


def file_sha256(path):
    try:
        with open(path, "rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
            return digest.hexdigest()
    except OSError:
        return "missing"


def binary_sha256(path):
    """sha256 of the resolved executable, memoized per (path, mtime)."""
    real = os.path.realpath(path)
    try:
        stamp = os.path.getmtime(real)
    except OSError:
        return "missing"
    key = (real, stamp)
    if key not in _BINARY_DIGEST:
        _BINARY_DIGEST[key] = file_sha256(real)
    return _BINARY_DIGEST[key]


def tree_sha256(path):
    """Deterministic hash of every regular file below a directory."""
    if not path or not os.path.isdir(path):
        return None
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, path)
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update((file_sha256(full) or "").encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


def run_fingerprint(args, core, exec_row, topology_path):
    """Every input that can change a run's numbers, hashed into one key."""
    simulator = Path(args.repo_root) / "bin" / "SimAI_simulator"
    ns3_libraries = simulator.resolve().parent.parent / "lib"
    payload = {
        "conf_template": file_sha256(args.conf_template),
        "mtu": args.mtu,
        "workload": file_sha256(exec_row["workload"]),
        "dataflow": tree_sha256(exec_row.get("dataflow_dir")),
        "moe_graph": tree_sha256(exec_row.get("moe_graph_dir")),
        "pd_decode_graph": tree_sha256(exec_row.get("pd_decode_graph_dir")),
        "graph_profile": (
            file_sha256(exec_row["graph_profile"]) if exec_row.get("graph_profile") else None
        ),
        "op_overlap_alpha": getattr(args, "op_overlap_alpha", 0.0),
        "high_fidelity": bool(getattr(args, "high_fidelity", False)),
        "hbf_weight_placement": tree_sha256(next(
            (line.split(maxsplit=1)[1] for line in
             Path(core["resolved_config"]).read_text().splitlines()
             if line.startswith("weight_manifest_dir ")), None
        )),
        "topology": file_sha256(topology_path),
        "hbf_config": file_sha256(core["resolved_config"]),
        "hbm_config": file_sha256(os.environ["SIMAI_HBM_CONFIG"])
        if os.environ.get("SIMAI_HBM_CONFIG") else None,
        "ep_matrix_dir": tree_sha256(exec_row.get("ep_matrix_dir")),
        "rank_compute_dir": tree_sha256(exec_row.get("rank_compute_dir")),
        "route_plan_dir": tree_sha256(exec_row.get("route_plan_dir")),
        "timing_profile": file_sha256(
            (exec_row.get("moe_comm_profile") or {}).get("path")
        ) if (exec_row.get("moe_comm_profile") or {}).get("path") else None,
        "binary": binary_sha256(simulator),
        "ns3_libraries": {
            lib.name: binary_sha256(lib)
            for lib in sorted(ns3_libraries.glob("libns3*.so"))
        },
        "runtime_overrides": {
            key: value for key, value in os.environ.items()
            if key.startswith(("SIMAI_WH_", "SIMAI_MOE_")) or key in {
                "SIMAI_ACTIVATION_BLOCKING", "SIMAI_DATAFLOW_PREFETCH",
                "SIMAI_HBM_FILL_BILLING", "SIMAI_HBM_WEIGHT_BILLING",
                "SIMAI_HBM_CONFIG", "SIMAI_HBM_MODEL",
                "SIMAI_PREFETCH_LEAD_RATIO",
            }
        },
        "threads": args.threads,
        "scheduler": args.scheduler,
        "dimension_util": bool(args.dimension_util),
        "tcmalloc": bool(getattr(args, "tcmalloc", False)),
        "wormhole": exec_row["phase"] != "pd" and not getattr(args, "no_wormhole", False),
        "phase": exec_row["phase"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


def find_tcmalloc():
    """First available libtcmalloc / libjemalloc, or None."""
    patterns = [
        "/lib/x86_64-linux-gnu/libtcmalloc_minimal.so*",
        "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so*",
        "/lib/x86_64-linux-gnu/libtcmalloc.so*",
        "/usr/lib/x86_64-linux-gnu/libtcmalloc.so*",
        "/lib/x86_64-linux-gnu/libjemalloc.so*",
        "/usr/lib/x86_64-linux-gnu/libjemalloc.so*",
    ]
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def run_phase(args, core, exec_row):
    case_started = time.perf_counter()
    run_id = exec_row["run_id"]
    phase = exec_row["phase"]
    split_tag = "" if args.flat_runs else (stack_split_key(core) or "")
    phase_dir = "pd_baseline" if exec_row.get("pd_timing") == "baseline" else phase
    workdir = os.path.join(args.runs_dir, split_tag, run_id, phase_dir)
    metrics_path = os.path.join(workdir, "metrics.json")
    run_artifacts.register(workdir)
    topology_path = resolve_topology_path(
        args.repo_root,
        os.path.join(args.repo_root, args.results_dir),
        core["topology"],
    )
    # Both -w and -n are plain text; a swap otherwise fails only deep in the
    # event loop (or silently reads a nonsense topology). Fail before spawn.
    try:
        validate_simai_inputs(exec_row["workload"], topology_path)
    except RunValidationError as exc:
        raise RunValidationError(
            "%s/%s: %s" % (run_id, phase, exc)
        ) from exc
    # Memoization key for --resume. Skipping on "metrics.json exists" alone
    # silently reuses a result computed from different inputs (a changed conf,
    # workload, topology or binary). The fingerprint makes the reuse exact:
    # every input that can change the result is hashed, and a mismatch re-runs.
    fingerprint = run_fingerprint(args, core, exec_row, topology_path)
    # A v2 row carries a hash-bound manifest of its workload, route plan,
    # per-rank compute and timing profile. Verify it before spawning anything:
    # simulating a stale pairing would produce a valid-looking wrong number.
    manifest_path = exec_row.get("moe_workload_manifest")
    manifest_record = None
    manifest_error = None
    if manifest_path and not exec_row.get("moe_graph_dir"):
        try:
            manifest_record = moe_workload_manifest.load_manifest(manifest_path)
            moe_workload_manifest.verify_manifest(
                manifest_record,
                workload=exec_row["workload"],
                route_plan=exec_row.get("route_plan_dir"),
                ep_matrix_dir=exec_row.get("ep_matrix_dir"),
                ep_matrix_bwd_dir=exec_row.get("ep_matrix_bwd_dir"),
                profile_path=exec_row.get("moe_comm_profile_csv"),
            )
        except moe_workload_manifest.ManifestError as exc:
            manifest_error = str(exc)
    if args.resume and os.path.exists(metrics_path):
        with open(metrics_path) as stream:
            previous = json.load(stream)
        if previous.get("status") == "OK":
            if previous.get("fingerprint") == fingerprint:
                return "skipped", run_id, phase
            print(
                "[resume] %s/%s inputs changed (or no fingerprint recorded), "
                "re-running" % (run_id, phase),
                flush=True,
            )

    run_artifacts.register(workdir, reset=True)
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    if args.mtu > 4096:
        with open(os.path.join(workdir, "MTU_DEVIATION.md"), "w") as stream:
            stream.write(
                f"# Packet payload deviation\n\n"
                f"Payload is {args.mtu} bytes. The caller declared no tail "
                "analysis, no mixed-rate overlap and network occupancy "
                "at most 10%.\n"
            )
    conf_path = build_conf(args.conf_template, workdir, args.mtu)
    stats_path = os.path.join(workdir, "hbf_stats.csv")
    command = []
    numa_cpus = None if args.cpu_pin == "none" else next_cpuset()
    if numa_cpus:
        command += ["taskset", "-c", cpuset_string(numa_cpus)]
    command.append(os.path.join(args.repo_root, "bin", "SimAI_simulator"))
    # `-t N` switches ns-3 to its multithreaded (conservative PDES) simulator.
    # Measured on this workload it gave <=7% at 2 threads and 0% at 4 threads
    # while burning 2-3x the CPU (barrier-bound ACK traffic), so only pass it
    # when explicitly asked for more than one thread.
    if args.threads > 1:
        print(
            "[warn] --threads %d enables ns-3 PDES and burns 2-3x CPU for <=7%% "
            "gain; results are not comparable with -t 1 runs" % args.threads,
            flush=True,
        )
        command += ["-t", str(args.threads)]
    command += [
        "-w",
        exec_row["workload"],
        "-n",
        topology_path,
        "-c",
        conf_path,
    ]
    env = dict(os.environ)
    env["SIMAI_HBF_CONFIG"] = core["resolved_config"]
    env["SIMAI_HBF_STATS"] = stats_path
    inference_path = os.path.join(workdir, "inference_metrics.csv")
    env["SIMAI_INFERENCE_METRICS"] = inference_path
    # Op-level dataflow accounting (written only when the workload carries a
    # dataflow_dir header; harmless otherwise).
    env["SIMAI_DATAFLOW_STATS"] = os.path.join(workdir, "dataflow_stats.csv")
    # Set explicitly so a caller's shell cannot silently change the cost model.
    # Symbolic levels are now parsed correctly (atoi("ERROR") used to yield DEBUG).
    env["AS_LOG_LEVEL"] = "ERROR"
    env["AS_LOG_NAME"] = os.path.join(workdir, "simai.log")
    env["SIMAI_NS3_SCHEDULER"] = args.scheduler
    env["SIMAI_FLOW_DRAIN"] = "1"
    env["SIMAI_DIMENSION_UTIL"] = "1" if args.dimension_util else "0"
    # Steady-state fast-forward is ON by default in the simulator. Both states
    # are written explicitly so a caller's shell cannot silently flip the mode,
    # and the effective value is part of the resume fingerprint.
    wormhole_on = phase != "pd" and not getattr(args, "no_wormhole", False)
    env["SIMAI_WORMHOLE"] = "1" if wormhole_on else "0"
    env["SIMAI_WH_SKIP"] = "1" if wormhole_on else "0"
    # Op-internal compute/memory overlap. Absent means 0 (serial gate), and the
    # value is pinned here so a caller's shell cannot move the cost model.
    overlap_alpha = float(getattr(args, "op_overlap_alpha", 0.0) or 0.0)
    env["SIMAI_OP_OVERLAP_ALPHA"] = repr(overlap_alpha)
    if getattr(args, "high_fidelity", False):
        env["SIMAI_DATAFLOW_HIGH_FIDELITY"] = "1"
        env["SIMAI_HBM_FILL_BILLING"] = "1"
        env["SIMAI_HBM_WEIGHT_BILLING"] = "1"
        env["SIMAI_ACTIVATION_BLOCKING"] = "1"
    if wormhole_on:
        env.setdefault("SIMAI_WH_MIN_BYTES", "16777216")
    else:
        env.pop("SIMAI_WH_MIN_BYTES", None)
    # Optional allocator swap. The simulator allocates per packet/event; glibc
    # malloc+munmap was ~7.5% of CPU on the MoE probe and tcmalloc removed about
    # 7% of wall clock with byte-identical outputs (same FCT/HBF/inference
    # artifacts), so it is off by default and opt-in for production sweeps.
    if getattr(args, "tcmalloc", False):
        allocator = find_tcmalloc()
        if allocator:
            preload = env.get("LD_PRELOAD", "").strip()
            env["LD_PRELOAD"] = (
                allocator if not preload else allocator + " " + preload
            )
            print("[alloc] %s" % allocator, flush=True)
        else:
            print(
                "[warn] --tcmalloc requested but no libtcmalloc/libjemalloc "
                "was found; falling back to the default allocator",
                flush=True,
            )

    started = time.time()
    status = "OK"
    error = None
    stdout = ""
    process_wall_s = returncode = None
    if manifest_error:
        status = "MANIFEST_MISMATCH"
        error = manifest_error
    else:
        process_started = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            process_wall_s = elapsed(process_started)
            returncode = proc.returncode
            stdout = proc.stdout.decode("utf-8", "replace")
            if proc.returncode != 0:
                status = "FAILED"
                error = "exit code %d" % proc.returncode
        except subprocess.TimeoutExpired as exc:
            process_wall_s = elapsed(process_started)
            status = "TIMEOUT"
            error = "timeout after %ss" % args.timeout
            if exc.stdout:
                stdout = exc.stdout.decode("utf-8", "replace")
        except OSError as exc:
            status = "FAILED"
            error = f"spawn failed: {exc}"

    with open(os.path.join(workdir, "simulator.log"), "w") as stream:
        stream.write(stdout)

    finish = parse_finish(stdout)
    wormhole_stats = re.search(r"^\[WH_STATS\] (.+)$", stdout, re.MULTILINE)
    with Path(exec_row["workload"]).open() as stream:
        pass_field = re.search(r"\bpasses:\s*(\d+)", stream.readline())
    planned_passes = int(pass_field.group(1)) if pass_field else 1
    pass_marker = re.search(r"\[SIMAI_FINISH\].*?\bpasses=(\d+)", stdout)
    ledger_match = re.search(
        r"\[SIMAI_FLOW_LEDGER\]\s+created=(\d+)\s+completed=(\d+)"
        r"\s+incomplete=(\d+)",
        stdout,
    )
    flows_created = flows_completed = flows_incomplete = None
    if ledger_match:
        flows_created = int(ledger_match.group(1))
        flows_completed = int(ledger_match.group(2))
        flows_incomplete = int(ledger_match.group(3))
    if flows_incomplete and status == "OK":
        status = "INCOMPLETE_FLOWS"
        error = "%d RDMA QPs created but not completed" % flows_incomplete
    if finish is None:
        if status == "OK":
            status = "NO_FINISH"
            error = error or "missing completion line"
    elif status == "OK":
        pp = int((core.get("parallel") or {}).get("pp") or 1)
        if pp > 1 and finish["source"] == "rank0_legacy":
            # Never publish a stage-0 tick as the request latency: it is short
            # by roughly PP for dense runs.
            status = "BAD_FINISH_SOURCE"
            error = error or (
                "PP>1 without a global finish tick "
                "([SIMAI_FINISH] or [NS3_STATS] missing)"
            )
    # A run that never printed the workload's own completion line has not
    # executed the planned pass sequence, whatever tick it reports.
    if status == "OK" and "all passes finished" not in stdout:
        status = "NO_PASS_MARKER"
        error = error or "stdout has no 'all passes finished' line"
    if getattr(args, "high_fidelity", False) and status == "OK":
        if finish["source"] == "rank0_legacy":
            status = "BAD_FINISH_SOURCE"
            error = "missing global finish"
        elif not pass_marker or int(pass_marker.group(1)) != planned_passes:
            status = "PASS_COUNT_MISMATCH"
            error = f"missing or incorrect pass count (expected {planned_passes})"

    events = None
    sim_time_ns = None
    match = re.search(r"\[NS3_STATS\] events=(\d+)\s+sim_time_ns=(\d+)", stdout)
    if match:
        events = int(match.group(1))
        sim_time_ns = int(match.group(2))
    scheduler = None
    match = re.search(r"\[NS3_STATS\] scheduler=(\w+)", stdout)
    if match:
        scheduler = match.group(1)

    e2e = {}
    e2e_path = os.path.join(workdir, "ncclFlowModel_EndToEnd.csv")
    if os.path.exists(e2e_path) and os.path.getsize(e2e_path) > 0:
        e2e = parse_end_to_end(e2e_path)
    hbf = parse_hbf_stats(stats_path)
    inference = parse_inference_events(inference_path)
    metrics = derive_metrics(
        core, phase, finish, e2e, hbf, inference,
        decode_steps=exec_row.get("decode_steps"))
    if phase == "pd" and inference.get("pass_ms"):
        prefill_ms, *steps_ms = inference["pass_ms"]
        metrics.update(prefill_ms=prefill_ms, decode_ms=sum(steps_ms),
                       decode_step_samples_ms=steps_ms, decode_steps=len(steps_ms),
                       tpot_ms=sum(steps_ms) / len(steps_ms) if steps_ms else None,
                       passes=len(steps_ms) + 1)
    # Guard against the "one collective costs milliseconds" class of bug: if a
    # single attention layer books more than 1 ms of exposed comm while the ns-3
    # flow records show microseconds for the same message, the per-flow latency
    # is wrong by orders of magnitude. Flagged at production time so a bad number
    # never reaches a report.
    metrics["layer_comm_max_us"] = parse_layer_comm_max(
        e2e_path, passes=(metrics.get("passes") or 1))
    hidden = model_hidden_size(
        os.path.join(args.repo_root, args.results_dir), core.get("model")
    )
    tokens = (
        (core.get("workload") or {}).get("prompt_tokens") or 0
        if phase in ("prefill", "pd")
        else 1
    )
    bound = layer_comm_bound_us(
        hidden, (core.get("workload") or {}).get("batch") or 1, tokens
    )
    comm_profile = (
        exec_row.get("moe_comm_profile")
        or core.get("moe_comm_profile")
        or {}
    )
    if (
        comm_profile.get("status") == "VALIDATED"
        and int(exec_row.get("moe_workload_version",
                            core.get("moe_workload_version", 1))) >= 2
    ):
        # A validated metadata profile can legitimately expose a host sync that
        # is larger than the generic attention-message envelope. This exception
        # is keyed to the recorded profile status, never a global disable.
        sync_us = float(
            (comm_profile.get("metadata") or {}).get("sync_ns", 0)
        ) / 1000.0
        profile_bound_us = float(
            exec_row.get("moe_guard_bound_ns") or 0
        ) / 1000.0
        if sync_us > 0 or profile_bound_us > 0:
            bound = max(bound or 0.0, sync_us, profile_bound_us)
    if (
        metrics["layer_comm_max_us"] is not None
        and bound is not None
        and metrics["layer_comm_max_us"] > bound * LAYER_COMM_GUARD_TOLERANCE
    ):
        metrics.setdefault("warnings", []).append("implausible_layer_comm")
    if status == "BAD_FINISH_SOURCE":
        # Do not leave a stage-0 tick behind under a request-level name.
        for key in (
            "phase_ms",
            "ttft_ms",
            "decode_ms",
            "decode_step_ms",
            "tpot_ms",
            "prefill_tokens_per_s",
            "decode_tokens_per_s",
            "decode_tokens_per_s_extrapolated",
            "decode_step_tokens_per_s",
            "request_throughput_per_s",
        ):
            metrics.pop(key, None)
    fct_path = os.path.join(workdir, "ns3_fct_output_file.txt")
    fct_rows = count_fct_rows(fct_path) if os.path.exists(fct_path) else 0
    planned_flows = None
    if exec_row.get("pd_decode_graph_dir"):
        planned_flows = sum(
            repetitions * sum(
                peer != graph.rank and size > 0
                for path in Path(directory).glob("rank_*.graph.tsv")
                for graph in (load_graph_tsv(path),)
                for node in graph.nodes for peer, size in node.send_peers.items()
            )
            for directory, repetitions in (
                (exec_row["moe_graph_dir"], 1),
                (exec_row["pd_decode_graph_dir"], planned_passes - 1),
            )
        )
    elif exec_row.get("moe_graph_dir"):
        planned_flows = sum(
            sum(peer != graph.rank and size > 0
                for node in graph.nodes for peer, size in node.send_peers.items())
            for graph in (
                load_graph_tsv(path)
                for path in Path(exec_row["moe_graph_dir"]).glob("rank_*.graph.tsv")
            )
        ) * planned_passes
    elif phase == "pd":
        detailed = v2_expected_flows(workdir, [])
        flow_path = Path(workdir) / "ncclFlowModel_detailed_flows.csv"
        decode_collective_flows = 0
        if flow_path.is_file():
            with flow_path.open() as stream:
                decode_collective_flows = sum(
                    int(row["collective"].split("_")[2]) >= exec_row["pd_decode_row_offset"]
                    for row in csv.DictReader(stream)
                )
        parallel = core["parallel"]
        planned_flows = detailed + max(0, planned_passes - 2) * decode_collective_flows + (
            (int(parallel["pp"]) - 1) * int(parallel["tp"]) * planned_passes
        )
        ep_dirs = exec_row.get("pd_phase_ep_dirs") or (None, None)
        planned_flows += sum(
            repetitions * (v2_expected_flows(workdir, [directory]) - detailed)
            for repetitions, directory in zip((1, planned_passes - 1), ep_dirs)
        )
    elif core.get("model_family") == "moe" and exec_row.get("ep_matrix_dir"):
        planned_flows = v2_expected_flows(
            workdir,
            [
                exec_row.get("ep_matrix_dir"),
                exec_row.get("ep_matrix_bwd_dir"),
            ],
        )
    elif getattr(args, "high_fidelity", False):
        planned_flows = v2_expected_flows(workdir, [])
        parallel = core["parallel"]
        planned_flows += (
            (int(parallel["pp"]) - 1) * int(parallel["tp"]) * planned_passes
        )
    if planned_flows is not None and status == "OK":
        if planned_flows != fct_rows:
            status = "INCOMPLETE_FLOWS"
            error = (
                "planned %d FCT flows, "
                "found %d" % (planned_flows, fct_rows)
            )
    if getattr(args, "high_fidelity", False) and status == "OK":
        if (flows_created is None or flows_created != flows_completed or
                flows_completed != fct_rows or (
                    phase == "pd" and fct_rows == 0 and not exec_row.get("expected_zero_flows"))):
            status = "INCOMPLETE_FLOWS"
            error = "flow ledger and FCT count are missing or inconsistent"
    metrics.update(
        {
            "run_id": run_id,
            "phase": phase,
            "status": status,
            "error": error,
            "topology": core["topology"],
            "model": core["model"],
            "model_family": core["model_family"],
            "memory_mode": core["memory"]["mode"],
            "parallel": core["parallel"],
            "world_size": core["world_size"],
            "routing_type": core["routing"]["type"],
            "resolved_config": core["resolved_config"],
            "workload": exec_row["workload"],
            "moe_workload_version": int(
                exec_row.get("moe_workload_version", 1)
            ),
            "moe_comm_profile": comm_profile,
            "moe_comm_profile_csv": exec_row.get("moe_comm_profile_csv"),
            "moe_guard_bound_ns": exec_row.get("moe_guard_bound_ns"),
            "moe_validation": exec_row.get("moe_validation"),
            "dataflow_schema": int(exec_row.get("dataflow_schema") or 0),
            "rank_compute_dir": exec_row.get("rank_compute_dir"),
            "route_plan_dir": exec_row.get("route_plan_dir"),
            "compute_profile": exec_row.get("compute_profile"),
            "wall_seconds": round(time.time() - started, 2),
            "process_wall_s": process_wall_s,
            "returncode": returncode,
            "timeout_s": args.timeout,
            "finish_marker": "all passes finished" in stdout,
            "entrypoint": "core_matrix",
            "backend": "ns3",
            "trace": any(env.get(key) for key in (
                "SIMAI_DATAFLOW_TRACE", "SIMAI_DATAFLOW_NETWORK_TRACE")),
            "events": events,
            "sim_time_ns": sim_time_ns,
            "rank0_finish_tick_ns": finish["rank0"] if finish else None,
            "scheduler": scheduler,
            "mtu": args.mtu,
            "wormhole": wormhole_on,
            "steady_state_skip": wormhole_on,
            "wormhole_stats": (
                dict(field.split("=", 1) for field in wormhole_stats.group(1).split()
                     if "=" in field) if wormhole_stats else {}
            ),
            "hbm_fill_billing": env.get("SIMAI_HBM_FILL_BILLING") == "1",
            "graph_profile": exec_row.get("graph_profile"),
            "fct_rows": fct_rows,
            "expected_flows": (
                planned_flows if planned_flows is not None else flows_created
            ),
            "planned_flows": planned_flows,
            "flows_created": flows_created,
            "flows_completed": flows_completed,
            "flows_incomplete": flows_incomplete,
            # Recorded so validate_core_matrix.py can enforce the MTU policy
            # after the fact (AGENTS.md §1): a contention-marked run above 4096
            # has no usable queueing/ECN behaviour.
            "tags": [
                t.strip().lower()
                for t in (getattr(args, "tags", "") or "").split(",")
                if t.strip()
            ],
            "contention_marked": bool(getattr(args, "contention", False)),
            "tcmalloc": bool(getattr(args, "tcmalloc", False)),
            "fingerprint": fingerprint,
            "cpuset": cpuset_string(numa_cpus) if numa_cpus else None,
            "wall_per_event_us": (
                round((time.time() - started) / events * 1e6, 3) if events else None
            ),
            "command": " ".join(command),
        }
    )
    expected_decode = int(exec_row.get("decode_steps") or 0)
    actual_passes = int(metrics.get("passes") or 0)
    planned_passes = int(exec_row.get("passes") or 0)
    if (
        status == "OK"
        and planned_passes > 0
        and actual_passes
        and actual_passes != planned_passes
    ):
        # The workload text bakes the pass count; a different number means the
        # DAG did not replay the planned sequence and the tick is not the one
        # the manifest describes.
        status = "PASS_COUNT_MISMATCH"
        error = "planned %d passes, executed %d" % (
            planned_passes, actual_passes
        )
    if phase == "pd":
        decode_execution = "full_steps" if actual_passes == planned_passes else "unknown"
    elif phase != "decode":
        decode_execution = "not_applicable"
    elif expected_decode > 0 and actual_passes == expected_decode:
        decode_execution = "full_steps"
    elif actual_passes == 1 and expected_decode > 1:
        decode_execution = "mean_step_extrapolated"
    else:
        decode_execution = "unknown"
    capabilities = {
        "send_lat_unit": metrics.get("send_lat_unit"),
        "global_finish": metrics.get("finish_source") in GLOBAL_FINISH_SOURCES,
        "ep_attributed": metrics.get("metrics_schema") == "2.1",
        "decode_execution": decode_execution,
        "ragged_prefill": False,
        "prefix_cache_mode": "off",
        "fct_rows": fct_rows,
        "flow_ledger": flows_created is not None,
        "flows_created": flows_created,
        "flows_completed": flows_completed,
        "flows_incomplete": flows_incomplete,
        "op_overlap": (
            "alpha" if float(getattr(args, "op_overlap_alpha", 0.0) or 0.0) > 0.0
            else "serial"
        ),
        "weight_chunks": int(getattr(args, "weight_chunk_count", 1) or 1),
    }
    versions = {
        "metrics_schema": metrics.get("metrics_schema"),
        "hbf_model_version": hbf_model_version(Path(stats_path), Path(core["resolved_config"])),
        "dataflow_schema": int(exec_row.get("dataflow_schema") or 0),
        # Cross-arm comparability: the overlap assumptions are part of the cost
        # model, so a result must say which one produced it.
        "op_overlap_alpha": float(getattr(args, "op_overlap_alpha", 0.0) or 0.0),
        "weight_chunk_count": int(getattr(args, "weight_chunk_count", 1) or 1),
    }
    versions.update(stack_model_info(Path(core["resolved_config"])))
    input_paths = {
        "conf_template": args.conf_template,
        "simai_conf": conf_path,
        "workload": exec_row["workload"],
        "topology": topology_path,
        "hbf_config": core["resolved_config"],
        "compute_profile": exec_row.get("compute_profile"),
        # The v2 manifest transitively covers workload, route plan, rank
        # compute and profile; hashing it makes one digest cover all four.
        "moe_workload_manifest": exec_row.get("moe_workload_manifest"),
    }
    provenance = collect_provenance(
        args.repo_root,
        os.path.join(args.repo_root, "bin", "SimAI_simulator"),
        input_paths,
        capabilities=capabilities,
        versions=versions,
        environ=env,
        extra={
            "run_id": run_id,
            "phase": phase,
            "command": " ".join(command),
            "fingerprint": fingerprint,
            "expected_flows": flows_created,
            "flows_created": flows_created,
            "flows_completed": flows_completed,
            "flows_incomplete": flows_incomplete,
            # Route/compute/profile provenance lives in the fingerprint; the
            # declared schema and honest validation status are recorded here so
            # a metrics row can never be read as more validated than it is.
            "moe_workload_version": int(
                exec_row.get("moe_workload_version", 1)
            ),
            "moe_comm_profile": exec_row.get("moe_comm_profile"),
            "moe_validation": exec_row.get("moe_validation"),
        },
    )
    metrics.update({
        "git_sha": provenance.get("git_sha"),
        "git_dirty": provenance.get("git_dirty"),
        "binary_sha256": provenance.get("binary_sha256"),
        "input_sha256": provenance.get("input_sha256"),
        "capabilities": capabilities,
        "versions": versions,
        "provenance": provenance,
        "fct_rows": fct_rows,
    })
    if manifest_record is not None:
        resolved_path = os.path.join(workdir, "moe_workload_resolved.json")
        with open(resolved_path, "w") as stream:
            json.dump(
                moe_workload_manifest.resolved_manifest(
                    manifest_record,
                    backend="ns3",
                    mtu=args.mtu,
                    binary_sha256=provenance.get("binary_sha256"),
                ),
                stream,
                indent=1,
                sort_keys=True,
            )
            stream.write("\n")
        metrics["moe_workload_manifest"] = manifest_path
        metrics["moe_workload_manifest_sha256"] = (
            moe_workload_manifest.file_sha256(manifest_path)
        )
        metrics["moe_workload_resolved"] = resolved_path
    write_provenance_sidecar(workdir, provenance)
    metrics["end_to_end_wall_s"] = elapsed(case_started)
    with open(metrics_path, "w") as stream:
        json.dump(metrics, stream, indent=1, sort_keys=True)
    print_summary(f"{run_id}/{phase}", metrics)
    return status, run_id, phase


def main():
    batch_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.getcwd())
    parser.add_argument(
        "--results-dir",
        default="results/hbf",
    )
    parser.add_argument(
        "--executable-manifest",
        default=None,
        help="executable manifest under results-dir/manifest; use "
        "core_162.executable_b200.jsonl for the B200 compute profile",
    )
    parser.add_argument(
        "--summary",
        default="core_matrix_summary.jsonl",
        help="append-only summary under results-dir/runs/core_matrix/summary",
    )
    parser.add_argument(
        "--runs-subdir",
        default="runs/core_matrix",
        help="per-phase output directory under results-dir; use runs/core_matrix/b200 to "
        "keep a B200 sweep from overwriting the H20 runs",
    )
    parser.add_argument(
        "--flat-runs",
        action="store_true",
        help="do not append the stack split tag under --runs-subdir",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="concurrent simulations (each one is single-threaded by default)",
    )
    parser.add_argument(
        "--cpu-pin",
        default="auto",
        choices=("auto", "none"),
        help="pin each run to one NUMA node's CPU list (auto) or leave it free",
    )
    parser.add_argument(
        "--scheduler",
        default="heap",
        choices=("heap", "calendar", "map", "list", "priority_queue"),
        help="ns-3 event scheduler; heap is ~1.5-4x faster on large queues",
    )
    parser.add_argument(
        "--dimension-util",
        action="store_true",
        help="also emit the per-dimension utilisation timeline (~60MB per run)",
    )
    parser.add_argument(
        "--mtu",
        type=int,
        default=1024,
        help="PACKET_PAYLOAD_SIZE override. For contention/congestion/tail studies use "
        "--contention, which forces <=4096: at 32 KB a 1 MB flow is only 32 "
        "packets, the queue is quantised and ECN stops firing. Max safe value "
        "is 32768 (Ipv4Header payload length is uint16). See AGENTS.md.",
    )
    parser.add_argument(
        "--contention",
        action="store_true",
        help="mark the batch as contention/congestion/tail study; enforces "
        "--mtu <= 4096 (measured: p99/p50 4.28 at 1024 vs 1.09 at 32768, and "
        "the analytic-model error grows from +0.4%% to +91.7%%). See AGENTS.md.",
    )
    parser.add_argument(
        "--contention-free", action="store_true",
        help="declare no tail analysis, no mixed-rate overlap and network "
             "occupancy at most 10%; required for --mtu above 4096",
    )
    parser.add_argument(
        "--tags",
        default="",
        help="comma-separated experiment tags recorded in metrics; any of "
        "contention/congestion/incast/oversub/tail also enforces --mtu <= 4096",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="ns-3 threads per run; >1 enables mtp PDES and is rarely a win",
    )
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument(
        "--op-overlap-alpha",
        type=float,
        default=0.0,
        help="fraction of an op's compute that may start before its last "
        "input lands (SIMAI_OP_OVERLAP_ALPHA); 0 keeps the serial gate",
    )
    parser.add_argument(
        "--weight-chunk-count",
        type=int,
        default=1,
        help="chunk count the dataflow manifest was generated with "
        "(--weight-chunk-count of generate_dataflow.py); recorded only, the "
        "workload carries the actual tensors",
    )
    parser.add_argument("--order", default="cost", choices=("cost", "manifest"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--filter", default="")
    parser.add_argument(
        "--exclude",
        default="",
        help="comma separated run_id substrings to skip (resource budget)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-infeasible",
        action="store_true",
        help="run rows the capacity ledger marked CAPACITY_INFEASIBLE; the "
        "default is to drop them so an impossible config cannot produce a "
        "number that looks like a result",
    )
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="restrict the queue to phases whose metrics.json is missing or "
        "not OK; use after a rebuild invalidated the run fingerprints",
    )
    parser.add_argument(
        "--tcmalloc",
        action="store_true",
        help="LD_PRELOAD tcmalloc/jemalloc for the simulator; ~7%% faster with "
        "byte-identical FCT/HBF/inference artifacts",
    )
    parser.add_argument(
        "--no-wormhole",
        action="store_true",
        help="Disable the steady-state fast-forward kernel; it is ON by "
        "default and measured 1.4-2.3x faster on b1/b16/b64. Use this flag to "
        "reproduce packet-level-only results bit for bit",
    )
    parser.add_argument(
        "--branch",
        choices=("dataflow", "legacy"),
        default="dataflow",
        help="Explicit execution branch. dataflow requires schema-v1 DataFlow assets; "
        "legacy is the frozen non-DataFlow path and must be requested explicitly.",
    )
    args = parser.parse_args()
    if args.executable_manifest is None:
        args.executable_manifest = PD_MANIFEST
    args.high_fidelity = args.branch == "dataflow"

    # MTU policy gate (AGENTS.md §1). Measured on an identical 16-GPU AllToAll
    # with 10x cross-node oversubscription: at MTU 32768 a 1 MB flow is only 32
    # packets, the queue is quantised at 32 KB and RED/ECN almost never fires,
    # so the run reports "perfect fair sharing" (analytic-model error +0.4%,
    # p99/p50 1.09). At MTU 1024 the same run is +91.7% off the analytic model
    # with p99/p50 4.28. Network contention simply is not measurable above 4096.
    CONTENTION_TAGS = {"contention", "congestion", "incast", "oversub", "tail"}
    tag_set = {t.strip().lower() for t in args.tags.split(",") if t.strip()}
    wants_contention = args.contention or bool(tag_set & CONTENTION_TAGS)
    if "tail" in tag_set and args.mtu != 1024:
        parser.error("tail studies require --mtu 1024")
    if wants_contention and args.mtu > 4096:
        parser.error(
            "--contention/--tags implies --mtu <= 4096 but got %d.\n"
            "  At MTU > 4096 the packet count is too low for queueing and ECN "
            "to behave: measured p99/p50 collapses from 4.28 to 1.09 and the "
            "error against the fair-share analytic model collapses from "
            "+91.7%% to +0.4%%, i.e. the contention you want to measure "
            "disappears.\n"
            "  Use --mtu 1024 (preferred) or 4096. See AGENTS.md section 1 and "
            "results/hbf/report/simulation_config_policy.md."
            % args.mtu
        )
    if args.mtu > 4096:
        if not args.contention_free:
            parser.error("--mtu above 4096 requires --contention-free")
        print(
            "[policy] MTU=%d: valid only for contention-free runs; results must "
            "not be used for congestion/tail conclusions (AGENTS.md §1)"
            % args.mtu,
            flush=True,
        )

    # Never let concurrent NS-3 runs push the box into swap: each run holds
    # ~2.4-3.0 GB resident and swapping turned 20-minute rows into 3-hour ones.
    available_gb = mem_available_gb()
    if available_gb is not None and args.cpu_pin != "none":
        budget_jobs = int(max(1, (available_gb - 8.0) // RSS_PER_JOB_GB))
        if budget_jobs < args.jobs:
            print(
                "[plan] MemAvailable %.0fGB supports %d jobs, requested %d; "
                "capping to %d" % (available_gb, budget_jobs, args.jobs, budget_jobs),
                flush=True,
            )
            args.jobs = budget_jobs
    print(
        "[plan] jobs=%d scheduler=%s mtu=%d cpu_pin=%s threads=%d dimension_util=%s "
        "wormhole=%s"
        % (args.jobs, args.scheduler, args.mtu, args.cpu_pin, args.threads,
           "on" if args.dimension_util else "off",
           "off" if getattr(args, "no_wormhole", False) else "on"),
        flush=True,
    )

    args.repo_root = os.path.abspath(args.repo_root)
    results_dir = os.path.join(args.repo_root, args.results_dir)
    args.conf_template = os.path.join(results_dir, "configs", "SimAI_micro.conf")

    # A chunked manifest addresses different tensors than the unchunked one, so
    # a run that claims N chunks must read the matching executable manifest
    # (generate_dataflow.py names it ..._cN). Comparing the two silently would
    # produce a number that belongs to neither arm.
    if int(args.weight_chunk_count) > 1 and (
        "_c%d" % int(args.weight_chunk_count) not in args.executable_manifest
    ):
        raise SystemExit(
            "--weight-chunk-count %d needs an executable manifest generated "
            "with the same chunk count (e.g. core_162.executable_df_c%d.jsonl), "
            "got %s"
            % (int(args.weight_chunk_count), int(args.weight_chunk_count),
               args.executable_manifest)
        )
    core_rows = load_jsonl(os.path.join(results_dir, "configs/manifests", "core_162.jsonl"))
    args.runs_dir = os.path.join(results_dir, args.runs_subdir)
    os.makedirs(args.runs_dir, exist_ok=True)
    core_by_id = {row["run_id"]: row for row in core_rows}
    executable_path = os.path.join(results_dir, "configs/manifests", args.executable_manifest)
    if args.high_fidelity and not os.path.isfile(executable_path):
        parser.error("high-fidelity assets missing; run scripts/hbf/generate_dataflow.py")
    exec_rows = load_jsonl(executable_path)
    if args.branch == "dataflow":
        from branch_gate import BranchGateError, validate_dataflow_manifest_row
        invalid = []
        for row in exec_rows:
            try:
                validate_dataflow_manifest_row(
                    row, context=f"{row.get('run_id')}/{row.get('phase')}"
                )
            except (BranchGateError, KeyError, ValueError) as exc:
                invalid.append(f"{row.get('run_id')}: {exc}")
        if invalid:
            parser.error(
                "DataFlow branch gate rejected manifest rows; refusing legacy "
                "or incomplete schema-v1 assets: " + "; ".join(invalid[:5]) +
                ". Use --branch legacy explicitly for the frozen legacy path.")
    if args.filter:
        exec_rows = [row for row in exec_rows if args.filter in row["run_id"]]
    excludes = [item.strip() for item in args.exclude.split(",") if item.strip()]
    if excludes:
        exec_rows = [
            row
            for row in exec_rows
            if not any(token in row["run_id"] for token in excludes)
        ]
    if args.high_fidelity:
        supported = []
        for row in exec_rows:
            reason = row.get("high_fidelity_error")
            core = core_by_id[row["run_id"]]
            if not reason:
                dataflow_dir = row.get("dataflow_dir")
                if not dataflow_dir or not (Path(dataflow_dir) / "memory_topology.txt").is_file():
                    reason = "missing DataFlow memory topology"
                elif not Path(row["workload"]).is_file():
                    reason = "missing workload"
                else:
                    missing = next((
                        f"rank_{rank}/{name}"
                        for rank in range(int(core["world_size"]))
                        for name in ("tensor_table.txt", "op_table.txt")
                        if not (Path(dataflow_dir) / f"rank_{rank}" / name).is_file()
                    ), None)
                    if missing:
                        reason = f"missing DataFlow asset {missing}"
            if not reason and core["model_family"] == "moe" and row["phase"] != "pd":
                graph_dir = row.get("moe_graph_dir")
                if not graph_dir or int(core["parallel"]["pp"]) != 1:
                    reason = "missing or unsupported MoE v3 execution graph"
                elif any(
                    not (Path(graph_dir) / f"rank_{rank}.graph.tsv").is_file()
                    for rank in range(int(core["world_size"]))
                ):
                    reason = "missing per-rank MoE v3 graph"
            if reason:
                print(f"[unsupported] {row['run_id']}/{row['phase']}: {reason}", flush=True)
            else:
                supported.append(row)
        if not supported:
            parser.error("no supported high-fidelity cases matched")
        exec_rows = supported
    exec_rows = order_rows(exec_rows, core_by_id, args.order)
    # The capacity ledger decides whether a config can physically run. Dropping
    # the impossible rows here keeps a matrix sweep from reporting timings for
    # a budget that does not close; --allow-infeasible is the explicit escape.
    exec_rows, infeasible, tight = capacity_ledger.select_runnable_rows(
        exec_rows, core_by_id, allow_infeasible=args.allow_infeasible)
    if infeasible:
        print("skipping %d CAPACITY_INFEASIBLE row(s): %s"
              % (len(infeasible), ", ".join(sorted(set(infeasible))[:8])),
              flush=True)
    if args.allow_infeasible and any(
            core_by_id.get(row["run_id"], {}).get("feasibility")
            == capacity_ledger.VERDICT_INFEASIBLE for row in exec_rows):
        print("running CAPACITY_INFEASIBLE rows under --allow-infeasible",
              flush=True)
    if tight:
        print("%d row(s) are FEASIBLE_TIGHT (headroom < 10%%): %s"
              % (len(tight), ", ".join(sorted(set(tight))[:8])), flush=True)
    if args.limit:
        exec_rows = exec_rows[: args.limit]

    if args.only_failed:
        # Re-run just the phases that are not OK. --resume keys on a fingerprint
        # that includes the binary hash, so a rebuild in another shell
        # invalidates every row; this keeps the retry proportional to the
        # actual damage instead of replaying the whole matrix.
        pending = []
        for row in exec_rows:
            tag = "" if args.flat_runs else (stack_split_key(
                core_by_id[row["run_id"]]) or "")
            phase_dir = "pd_baseline" if row.get("pd_timing") == "baseline" else row["phase"]
            metrics_path = os.path.join(
                args.runs_dir, tag, row["run_id"], phase_dir, "metrics.json")
            status = None
            if os.path.exists(metrics_path):
                try:
                    with open(metrics_path) as stream:
                        status = json.load(stream).get("status")
                except (OSError, ValueError):
                    status = None
            if status != "OK":
                pending.append(row)
        print("[plan] only-failed: %d of %d phases need a re-run"
              % (len(pending), len(exec_rows)), flush=True)
        exec_rows = pending

    summary_path = os.path.join(results_dir, "runs/core_matrix/summary", args.summary)
    run_artifacts.register(summary_path, writable=True)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    counts = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = []
        for row in exec_rows:
            core = core_by_id[row["run_id"]]
            futures.append(pool.submit(run_phase, args, core, row))
        for completed, future in enumerate(as_completed(futures), 1):
            status, run_id, phase = future.result()
            counts[status] = counts.get(status, 0) + 1
            with SUMMARY_LOCK:
                with open(summary_path, "a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "phase": phase,
                                "status": status,
                                "wall_seconds": round(time.time() - started, 1),
                                "batch_wall_s": elapsed(batch_started),
                                "completed": counts.get("OK", 0),
                                "failed": completed - counts.get("OK", 0) - counts.get("skipped", 0),
                                "reused": counts.get("skipped", 0),
                                "pending": len(futures) - completed,
                            }
                        )
                        + "\n"
                    )
            if status == "skipped":
                print_summary(f"{run_id}/{phase}", {"status": "reused"})

    print(json.dumps(counts, indent=1))
    if args.high_fidelity:
        return int(any(status not in ("OK", "skipped") for status in counts))
    return 0 if counts.get("FAILED", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(run_artifacts.run_entry(main))
