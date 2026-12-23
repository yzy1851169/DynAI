#!/usr/bin/env python3
"""Capture high-fidelity DataFlow phases and compose requests offline."""
import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import bisect
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import compile_cache
from hbm_replay import MODEL_VERSION, config_values
from run_core_matrix import build_conf
from run_summary import elapsed, print_summary

REPO = Path(__file__).resolve().parents[3]
HBF = REPO / "results/hbf"
DEFAULT_SUMMARY = HBF / "runs/dse/dse_appendix_d_layered_full_cross/summary/summary.csv"
DEFAULT_TOPOLOGY = HBF / "configs/topologies/B2/network.txt"
CONF = REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"
FINISH = re.compile(r"\[SIMAI_FINISH\] max_finish_tick_ns=(\d+).*? ranks=(\d+) passes=(\d+)")
LEDGER = re.compile(r"\[SIMAI_FLOW_LEDGER\]\s+created=(\d+)\s+completed=(\d+)\s+incomplete=(\d+)")
HBM = re.compile(r"\[hbm\] calibrated_bw preset=(\S+) peak_Bps=(\S+) pcs=(\d+)")
KEY_PATH = re.compile(r"\bdataflow_dir:\s+(\S+)")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def publish_results(output):
    data = HBF / "data/sim_outputs"
    if data not in output.parents:
        return
    name = output.relative_to(data).parts[0]
    public = HBF / "runs" / name
    if not public.exists() and not public.is_symlink():
        public.symlink_to(os.path.relpath(data / name, public.parent), target_is_directory=True)


def provenance(paths):
    digests = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        digests[str(path)] = digest.hexdigest()
    return digests


def run_simulator(args, output, workload, topology, config, extra, expected_flows=None,
                  *, diagnostics=None):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    record = diagnostics if diagnostics is not None else {}
    record.update(
        branch="dataflow", status="ok", error=None, entrypoint="dataflow", backend="ns3",
        binary=str(args.simulator.resolve()), mtu=1024, timeout_s=args.timeout,
        trace=any(extra.get(key) for key in (
            "SIMAI_DATAFLOW_TRACE", "SIMAI_DATAFLOW_NETWORK_TRACE")),
        process_wall_s=None, returncode=None, finish_marker=None, sim_time_ns=None,
        expected_flows=expected_flows, flows_created=None, flows_completed=None,
        flows_incomplete=None, fct_rows=None, passes=None,
    )
    try:
        outcome = _run_simulator(args, output, workload, topology, config, extra, record)
    except Exception as exc:
        record.update(status="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
                      error=str(exc))
        raise
    finally:
        record["end_to_end_wall_s"] = elapsed(started)
        if diagnostics is None:
            dump(output / "run_summary.json", record)
            print_summary(output, record)
    return {**outcome, **record}


def _run_simulator(args, output, workload, topology, config, extra, record):
    expected_flows = record["expected_flows"]
    with workload.open() as stream:
        first = stream.readline()
    if not first.startswith("DISTRIBUTED_INFERENCE"):
        raise ValueError(f"expected distributed inference workload: {workload}")
    with topology.open() as stream:
        dimensions = stream.readline().split()
    if len(dimensions) != 6 or not all(value.isdecimal() for value in dimensions[:5]):
        raise ValueError(f"invalid topology header: {topology}")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SIMAI_", "AS_LOG_"))}
    if args.runtime_library:
        runtime_dir = str(args.runtime_library.resolve().parent)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            value for value in (runtime_dir, env.get("LD_LIBRARY_PATH")) if value)
    wormhole_on = bool(getattr(args, "wormhole", False))
    env.update(SIMAI_HBF_CONFIG=str(config), SIMAI_HBF_STATS=str(output / "hbf_stats.csv"),
               SIMAI_CPU_TIER_STATS=str(output / "cpu_tier_stats.csv"),
               SIMAI_INFERENCE_METRICS=str(output / "inference_metrics.csv"),
               SIMAI_DATAFLOW_STATS=str(output / "dataflow_stats.csv"),
               SIMAI_HBM_MODEL="calibrated_bw", SIMAI_NS3_SCHEDULER="heap",
               SIMAI_FLOW_DRAIN="1", SIMAI_DIMENSION_UTIL="0",
               SIMAI_WORMHOLE="1" if wormhole_on else "0",
               SIMAI_WH_SKIP="1" if wormhole_on else "0",
               SIMAI_OP_OVERLAP_ALPHA="0.0",
               SIMAI_DATAFLOW_HIGH_FIDELITY="1", SIMAI_HBM_FILL_BILLING="1",
               SIMAI_HBM_WEIGHT_BILLING="1", SIMAI_ACTIVATION_BLOCKING="1",
               AS_LOG_LEVEL="ERROR", AS_LOG_NAME=str(output / "simai.log"))
    if wormhole_on:
        wh_min_bytes = getattr(args, "wh_min_bytes", None)
        if wh_min_bytes is not None:
            env["SIMAI_WH_MIN_BYTES"] = str(int(wh_min_bytes))
        else:
            env.setdefault("SIMAI_WH_MIN_BYTES", "16777216")
        wh_max_skip_ns = getattr(args, "wh_max_skip_ns", None)
        if wh_max_skip_ns is not None:
            env["SIMAI_WH_MAX_SKIP_NS"] = str(int(wh_max_skip_ns))
    env.update(extra)
    ns3_config = build_conf(str(CONF), str(output), 1024)
    with (output / "simulator.log").open("w") as stream:
        process_started = time.perf_counter()
        try:
            result = subprocess.run(
                [str(args.simulator.resolve()), "-w", str(workload), "-n", str(topology),
                 "-c", ns3_config], cwd=output, env=env, stdout=stream,
                stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
        except subprocess.TimeoutExpired:
            record["process_wall_s"] = elapsed(process_started)
            raise
        record["process_wall_s"] = elapsed(process_started)
    record["returncode"] = result.returncode
    log = (output / "simulator.log").read_text()
    finish, ledger = FINISH.search(log), LEDGER.search(log)
    record["finish_marker"] = "all passes finished" in log
    if finish:
        record["sim_time_ns"], ranks, record["passes"] = map(int, finish.groups())
    if ledger:
        (record["flows_created"], record["flows_completed"],
         record["flows_incomplete"]) = map(int, ledger.groups())
    if result.returncode or not record["finish_marker"] or not finish or not ledger:
        raise RuntimeError(f"invalid completion (rc={result.returncode}): {output}/simulator.log")
    fct = output / "ns3_fct_output_file.txt"
    if fct.is_file():
        with fct.open() as stream:
            record["fct_rows"] = sum(bool(line.strip()) for line in stream)
    complete_tick, passes = record["sim_time_ns"], record["passes"]
    created, completed, incomplete = (record["flows_created"], record["flows_completed"],
                                      record["flows_incomplete"])
    rows = record["fct_rows"]
    if (rows is None or incomplete or created != completed or completed != rows
            or (expected_flows is None and rows <= 0)
            or (expected_flows is not None and rows != expected_flows)):
        raise RuntimeError(f"invalid flow ledger: {output}/simulator.log")
    match = HBM.search(log)
    return dict(completion_ns=complete_tick, ranks=ranks, passes=passes, flows=rows,
                hbm=match.groups() if match else None)


def capture(args, row, output, *, persist=True):
    workload, config = (Path(row[name]).absolute() for name in ("workload", "config"))
    with workload.open() as stream:
        asset = KEY_PATH.search(stream.readline())
    if not asset:
        raise ValueError(f"workload has no DataFlow manifest: {workload}")
    directory = Path(asset[1])
    manifest_files = sorted(directory.glob("rank_*/*.txt"))
    topology = args.topology.resolve()
    trace, network = output / "dataflow.tsv", output / "network.csv"
    extra = {"SIMAI_DATAFLOW_TRACE": str(trace),
             "SIMAI_DATAFLOW_NETWORK_TRACE": str(network)}
    # Prefetch policy travels with the capture: legacy reproduces the old
    # single-block path, none disables prefetch entirely (A/B baseline), and
    # full is the multi-block + KV/HBM-lookahead policy.
    policy = str(row.get("prefetch_policy") or "").strip()
    if policy == "legacy":
        raise ValueError("prefetch_policy='legacy' is not allowed on the DataFlow branch")
    if policy:
        if policy == "none":
            extra["SIMAI_DATAFLOW_PREFETCH"] = "0"
        else:
            extra["SIMAI_DATAFLOW_PREFETCH_POLICY"] = policy
    for key in ("SIMAI_STAGING_DEPTH", "SIMAI_LOOKAHEAD_KV_LAYERS",
                "SIMAI_LOOKAHEAD_WEIGHT_MB", "SIMAI_PREFETCH_LEAD_RATIO"):
        if os.environ.get(key):
            extra[key] = os.environ[key]
    if row.get("hbm_config"):
        # Non-default HBM generations exceed the simulator's 6x16GB fallback
        # inference, so pass the explicit geometry config (stacks/channels/pcs).
        extra["SIMAI_HBM_CONFIG"] = str(row["hbm_config"])
    result = run_simulator(args, output, workload, topology, config, extra,
                           expected_flows=row.get("expected_flows"))
    if result["flows"] == 0 and not network.exists():
        network.write_text("event,tick_ns,src,dst,port\n")
    if not trace.is_file() or not trace.stat().st_size:
        raise RuntimeError(f"simulator did not produce DataFlow events: {trace}")
    if not network.is_file() or not network.stat().st_size:
        raise RuntimeError(f"simulator did not produce network events: {network}")
    finished = {(rank, step) for kind, rank, step, *_ in read_trace(trace)
                if kind == "rank_finish"}
    expected = {(rank, result["passes"]) for rank in range(result["ranks"])}
    if finished != expected:
        raise RuntimeError(f"incomplete DataFlow ranks {sorted(expected - finished)}: {trace}")
    result.update(
        phase=row["phase"], ratio=row["ratio"], workload=str(workload), config=str(config),
        pp=int(row.get("pp", 1)),
        kv_bytes_per_gpu=int(row["kv_bytes_per_gpu"]), gpus_per_node=int(row["gpus_per_node"]),
        staging_bytes_per_gpu=int(row["staging_bytes_per_gpu"]),
        peak_bytes=int(row["budget_bytes_per_gpu"]),
        hbm_resident_bytes=int(row["hbm_resident_bytes"]),
        source_completion_ns=round(float(row["completion_ms"]) * 1e6),
        inputs=provenance([workload, config, topology, args.simulator.resolve(),
                           directory / "memory_topology.txt", *manifest_files]
                          + ([args.runtime_library.resolve()] if args.runtime_library else [])))
    if persist:
        dump(output / "capture.json", result)
    return result


class PhaseGraph:
    def __init__(self, phase, origin=0):
        self.phase = phase
        self.origin = origin
        self.events = []
        self.bounds = {}
        self.prefix = phase + ":"

    def add(self, kind, rank, step, start, end, **extra):
        if not 0 <= start <= end:
            raise ValueError(f"invalid {kind} window {start}..{end}")
        name = self.prefix + str(len(self.events))
        row = dict(id=name, kind=kind, rank=rank, phase=self.phase,
                   release_ns=self.origin + start,
                   duration_ns=end - start, deps={}, **extra)
        row["pass"] = step
        self.events.append(row)
        self.bounds[name] = start, end
        return row

    def link(self, parent, child):
        if parent is None:
            return
        _, ready = self.bounds[parent["id"]]
        start, _ = self.bounds[child["id"]]
        if ready <= start:
            child["deps"][parent["id"]] = start - ready


def read_trace(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            yield (row["kind"], *(int(row[key]) for key in
                                  ("rank", "pass", "op", "tick_ns", "end_ns", "bytes")),
                   row["detail"])


def read_network(path):
    issue = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[field]) for field in ("src", "dst", "port"))
            if row["event"] == "issue":
                issue[key] = row
            elif row["event"] == "rx_complete":
                first = issue.pop(key)
                start, end = int(row["launch_ns"]), int(row["tick_ns"])
                yield (*key[:2], start, end, int(first["bytes"]), int(first["algorithm"]),
                       int(first["protocol"]), first["kind"], int(first["op"]),
                       int(first["tick_ns"]), int(row["rtt_ns"]), int(row["wire_bytes"]),
                       int(first["flow_id"]), first["child_flow_ids"])
    if issue:
        raise ValueError(f"{len(issue)} unclosed network events: {path}")


def _event_index(events, wanted):
    target = wanted.get("id")
    for index, event in enumerate(events):
        if event is wanted or event.get("id") == target:
            return index
    return len(events) - 1


def _restore_compiled(payload):
    """Rebuild a PhaseGraph from a compile_cache payload (origin == 0 only)."""
    phase = str(payload["phase"])
    events = payload["events"]
    graph = PhaseGraph(phase, 0)
    graph.events = events
    # PhaseGraph.add stores (start, end) with release_ns = origin + start and
    # duration_ns = end - start; origin is always 0 on the cached path.
    graph.bounds = {
        event["id"]: (event["release_ns"], event["release_ns"] + event["duration_ns"])
        for event in events
    }
    return graph, events[int(payload["term_idx"])], payload["meta"]


def _load_cached(directory, phase, anchor):
    started = time.perf_counter()
    payload = compile_cache.load(directory, phase, anchor)
    if payload is None:
        return None
    compile_cache.STATS["disk_hits"] += 1
    compile_cache.STATS["load_s"] += time.perf_counter() - started
    return _restore_compiled(payload)


def compile_phase(directory, origin=0):
    directory = Path(directory)
    meta = json.loads((directory / "capture.json").read_text())
    phase = meta["phase"]
    anchor = meta.get("prompt_tokens")
    cacheable = (
        int(origin) == 0
        and phase in ("prefill", "decode")
        and isinstance(anchor, int)
        and directory.parent.name.isdigit()
        and int(directory.parent.name) == int(anchor)
    )
    if not cacheable or compile_cache.cache_root() is None:
        return _compile_phase_uncached(directory, meta, origin)

    restored = _load_cached(directory, phase, anchor)
    if restored is not None:
        return restored

    with compile_cache.entry_lock(directory, phase, anchor) as locked:
        if locked:
            restored = _load_cached(directory, phase, anchor)
            if restored is not None:
                return restored
        compile_cache.STATS["disk_misses"] += 1
        graph, terminal, meta = _compile_phase_uncached(directory, meta, origin)
        compile_cache.store(directory, phase, anchor, {
            "version": compile_cache.CACHE_VERSION,
            "phase": phase,
            "anchor": int(anchor),
            "term_idx": int(_event_index(graph.events, terminal)),
            "events": graph.events,
            "meta": meta,
        })
        return graph, terminal, meta


def _compile_phase_uncached(directory, meta, origin):
    phase = meta["phase"]
    selected = os.environ.get("SIMAI_DATAFLOW_REPLAY_BACKEND", "auto").lower()
    if selected in ("auto", "cpp") and meta.get("pp", 1) == 1:
        try:
            import _dataflow_replay_cpp as _cpp_backend
        except ImportError:
            _cpp_backend = None
        if _cpp_backend is not None:
            events, bounds, term_idx, storage, hbm_configs, kv_w, kv_r = (
                _cpp_backend.compile_phase(str(directory), meta, int(origin))
            )
            graph = PhaseGraph(phase, origin)
            graph.events = events
            graph.bounds = bounds
            meta.update(storage=storage, hbm_configs=hbm_configs,
                        kv_write_by_rank=kv_w, kv_init_read_by_rank=kv_r)
            return graph, events[term_idx], meta
    graph = PhaseGraph(phase, origin)
    op_rows, compute_rows, comm_rows, transfers = {}, {}, {}, []
    storage, hbm_configs = {}, {}
    staging, pass_ticks, weight_uses = [], {}, defaultdict(list)
    for kind, rank, step, op, start, end, bytes_, detail in read_trace(directory / "dataflow.tsv"):
        key = rank, step, op
        if kind == "op":
            op_rows[key] = (start, end)
        elif kind == "compute":
            compute_rows[key] = (start, end)
        elif kind == "comm":
            comm_rows[key] = (start, end, detail)
        elif kind in ("hbm", "weight_fetch"):
            transfers.append((key, kind, start, end, bytes_, detail))
        elif kind in ("storage_config", "hbm_config"):
            config = dict(item.split("=", 1) for item in detail.split(","))
            (storage if kind == "storage_config" else hbm_configs)[rank] = config
        elif kind == "staging":
            staging.append((key, start, end, detail))
        elif kind == "weight_use":
            weight_uses[rank, detail].append((end, key))
        elif kind == "pass":
            pass_ticks[rank, step] = end
    if not op_rows or not compute_rows:
        raise ValueError(f"no compute timeline in {directory}")
    if not hbm_configs or not any(label == "hbm" for _, label, *_ in transfers):
        raise ValueError(f"high-fidelity HBM events are required for DataFlow input: {directory}")
    kv_write_by_rank = defaultdict(int)
    kv_init_read_by_rank = defaultdict(int)
    for (rank, step, _), label, _, _, bytes_, detail in transfers:
        if label != "hbm":
            continue
        if detail == "kv:write":
            kv_write_by_rank[rank] += bytes_
        elif detail in ("kv:read", "kv:prefetch") and step == 0:
            # A lookahead KV read is the same bytes as the demand read it replaces,
            # so the initial-KV ledger must count both (matching dataflow_compile.cc).
            kv_init_read_by_rank[rank] += bytes_
    per_op = defaultdict(list)
    op_events = {}
    last = {}
    pass_ends = defaultdict(dict)
    pass_starts = defaultdict(dict)
    compute_starts = defaultdict(list)
    for key, (start, end) in sorted(op_rows.items()):
        rank, step, op = key
        if key not in compute_rows:
            raise ValueError(f"op {key} has no compute record: {directory}")
        comp_start, comp_end = compute_rows[key]
        begin = graph.add("wait", rank, step, start, start)
        compute = graph.add("compute", rank, step, comp_start, comp_end)
        post = graph.add("wait", rank, step, end, end)
        graph.link(last.get(rank), begin)
        graph.link(begin, compute)
        graph.link(compute, post)
        last[rank] = post
        pass_starts[step].setdefault(rank, begin)
        pass_ends[step][rank] = post
        op_events[key] = begin, compute, post
        compute_starts[rank, comp_start].append(compute)
        comm_start, comm_end, group = comm_rows.get(key, (comp_end, end, "none"))
        per_op[rank, op].append((comm_start, comm_end, compute, post, group))

    transfer_events = defaultdict(list)
    for key, label, start, end, bytes_, detail in sorted(transfers, key=lambda row: row[2]):
        rank, step, _ = key
        if label == "hbm":
            direction = "write" if "write" in detail else "read"
            resource = f"hbm:{rank}"
            kind = "hbm_" + direction
        else:
            tier = detail.lower().split(":", 1)[0]
            if tier not in ("hbf", "cpu"):
                raise ValueError(f"unknown weight tier {tier}")
            resource = f"{tier}:{rank // meta['gpus_per_node']}"
            kind = tier
        if key not in op_events:
            if label == "weight_fetch" or "staging" in detail.lower():
                raise ValueError(f"offload event lacks operator attribution in {directory}: {key}")
            continue
        begin, compute, post = op_events[key]
        latency = 0
        if kind.startswith("hbm_"):
            latency = float(hbm_configs[rank]["base_lat_" + direction + "_ns"])
        extra = {}
        if label == "hbm":
            extra["direction"] = direction
        if label == "weight_fetch":
            extra["merge_key"] = f"{rank}:{detail.rsplit(':', 1)[0]}"
            if kind == "cpu":
                latency = float(storage[rank]["cpu_link_latency_ns"])
        node = graph.add(kind, rank, step, start, end, bytes=bytes_,
                         fixed_latency_ns=min(latency, end - start),
                         resources=[resource], detail=detail, **extra)
        graph.link(begin, node)
        if kind == "hbm_write" and "staging" not in detail.lower():
            graph.link(compute, node)
        graph.link(node, compute)
        graph.link(node, post)
        transfer_events[key].append(node)
    for rows in transfer_events.values():
        loads = [row for row in rows if row["kind"] in ("hbf", "cpu")]
        fills = [row for row in rows if row["kind"] == "hbm_write" and "staging" in row["detail"]]
        for fill in fills:
            for load in loads:
                if graph.bounds[load["id"]][1] == graph.bounds[fill["id"]][0]:
                    graph.link(load, fill)

    for key, start, end, block in staging:
        rank, step, _ = key
        candidates = [node for node in transfer_events[key] if node.get("merge_key") == f"{rank}:{block}"
                      and graph.bounds[node["id"]][0] == start]
        if len(candidates) != 1:
            raise ValueError(f"staging lifecycle is missing its transfer in {directory}: {key}")
        load, = candidates
        slot_id = load["id"]
        resource = f"staging:{rank}"
        acquire = graph.add("stage_acquire", rank, step, start, start,
                            resources=[resource], slot_key=slot_id, share_key=block)
        release = graph.add("stage_release", rank, step, end, end,
                            resources=[resource], slot_key=slot_id)
        graph.link(op_events[key][0], acquire)
        graph.link(acquire, load)
        load.update(stage_resource=resource, slot_key=slot_id)
        fills = [node for node in transfer_events[key] if node["kind"] == "hbm_write"
                 and "staging" in node["detail"] and load["id"] in node["deps"]]
        if fills:
            for fill in fills:
                fill["merge_key"] = load["merge_key"]
                fill.update(stage_resource=resource, slot_key=slot_id)
                graph.link(fill, release)
        else:
            graph.link(load, release)
        for when, consumer_key in weight_uses[rank, block]:
            if not start <= when <= end:
                continue
            for event in transfer_events[consumer_key]:
                if event["kind"] == "hbm_read" and graph.bounds[event["id"]][1] == when:
                    for fill in fills:
                        graph.link(fill, event)
                    graph.link(event, release)
        for compute in compute_starts[rank, end]:
            graph.link(release, compute)

    deadlines = {key: [row[0] for row in rows] for key, rows in per_op.items()}
    flow_nodes, child_edges = defaultdict(list), []
    flow_count = 0
    pipeline_flows = defaultdict(set)
    for (src, dst, start, end, bytes_, algo, proto, group, op, issue, rtt, wire_bytes,
         flow_id, child_ids) in read_network(directory / "network.csv"):
        flow_count += 1
        local = src // meta["gpus_per_node"] == dst // meta["gpus_per_node"]
        domain = "local" if local else "fabric"
        group = "tp" if group == "collective" else group
        if group not in ("tp", "ep", "pp"):
            raise ValueError(f"unsupported network traffic type {group}")
        node = graph.add("network", src, -1, start, end, bytes=wire_bytes or bytes_,
                         payload_bytes=bytes_, fixed_latency_ns=min(rtt, end - start),
                         resources=[f"{domain}:out:{src}", f"{domain}:in:{dst}"],
                         peer=dst, algorithm=algo, protocol=proto, group=group)
        node["launch_gap_ns"] = max(0, start - issue)
        if group == "pp":
            candidates = [step for step, starts in pass_starts.items()
                          if graph.bounds[pass_ends[step][src]["id"]][1] <= issue
                          and end <= graph.bounds[starts[dst]["id"]][0]]
            if not candidates:
                raise ValueError(f"pipeline flow {src}->{dst} has no pass in {directory}")
            step = max(candidates)
            tail, head = pass_ends[step][src], pass_starts[step][dst]
            graph.link(tail, node)
            graph.link(node, head)
            node["pass"] = step
            if (src, dst) in pipeline_flows[step]:
                raise ValueError(f"duplicate pipeline flow {src}->{dst} in pass {step}")
            pipeline_flows[step].add((src, dst))
            continue
        for rank in (src, dst):
            key = rank, op
            position = bisect.bisect_right(deadlines.get(key, ()), start) - 1
            if position >= 0:
                _, comm_end, compute, post, expected_group = per_op[key][position]
                if issue <= comm_end and expected_group == group:
                    graph.link(compute, node)
                    graph.link(node, post)
                    node["pass"] = compute["pass"]
        if group == "tp" and flow_id >= 0 and node["pass"] >= 0:
            flow_nodes[node["pass"], op, flow_id].append(node)
            for child in child_ids.split(";"):
                if child:
                    child_edges.append((node, (node["pass"], op, int(child))))
    for parent, key in child_edges:
        for child in flow_nodes[key]:
            graph.link(parent, child)
    if flow_count != meta["flows"]:
        raise ValueError(f"network trace/FCT mismatch in {directory}: {flow_count} vs {meta['flows']}")

    pp = meta.get("pp", 1)
    width = meta["ranks"] // pp
    expected_pp = {(rank, rank + width) for rank in range(meta["ranks"] - width)}
    if any(pipeline_flows[step] != expected_pp for step in pass_ends):
        raise ValueError(f"pipeline flow ledger mismatch in {directory}")

    for step, rank_ends in sorted(pass_ends.items()):
        if len(rank_ends) != meta["ranks"]:
            raise ValueError(f"missing rank in pass {step} in {directory}")
        ends = rank_ends.values()
        tick = max(max(graph.bounds[row["id"]][1], pass_ticks.get((rank, step), 0))
                   for rank, row in rank_ends.items())
        if phase == "decode":
            token = graph.add("token", -1, step, tick, tick)
            for post in ends:
                graph.link(post, token)
            if pp > 1:
                for begin in pass_starts.get(step + 1, {}).values():
                    graph.link(token, begin)
    finish = meta["completion_ns"]
    if any(graph.bounds[row["id"]][1] > finish for row in last.values()):
        raise ValueError(f"op ends after workload finish in {directory}")
    terminal = graph.add("finish" if phase == "decode" else "wait", -1, -1, finish, finish)
    for post in last.values():
        graph.link(post, terminal)
    if len(pass_ends) != meta["passes"] or len(last) != meta["ranks"]:
        raise ValueError(f"missing pass or rank in {directory}")
    meta.update(storage=storage, hbm_configs=hbm_configs,
                kv_write_by_rank=dict(sorted(kv_write_by_rank.items())),
                kv_init_read_by_rank=dict(sorted(kv_init_read_by_rank.items())))
    return graph, terminal, meta


def build_request(prefill, decode, request_id, arrival_ns):
    prefill_graph, handoff, pre = compile_phase(prefill)
    decode_graph, _, dec = compile_phase(decode, pre["completion_ns"])
    if pre["ratio"] != dec["ratio"] or pre["ranks"] != dec["ranks"] or pre["hbm"] != dec["hbm"]:
        raise ValueError("prefill and decode resource configurations differ")
    if pre["kv_bytes_per_gpu"] != dec["kv_bytes_per_gpu"]:
        raise ValueError(
            f"prefill/decode KV budget mismatch: {pre['kv_bytes_per_gpu']} vs {dec['kv_bytes_per_gpu']}")
    if (pre["kv_write_by_rank"] and dec["kv_init_read_by_rank"]
            and pre["kv_write_by_rank"] != dec["kv_init_read_by_rank"]):
        raise ValueError(
            f"prefill output KV shape does not match decode initial KV shape: "
            f"{pre['kv_write_by_rank']} vs {dec['kv_init_read_by_rank']}")
    for event in decode_graph.events:
        if not event["deps"]:
            event["deps"][handoff["id"]] = event["release_ns"] - pre["completion_ns"]
    events = prefill_graph.events + decode_graph.events
    return dict(id=request_id, arrival_ns=arrival_ns, events=events,
                kv_bytes={rank: max(pre["kv_bytes_per_gpu"], dec["kv_bytes_per_gpu"])
                          for rank in range(pre["ranks"])}), pre, dec


def link_capacities(topology, ranks, gpus_per_node):
    with topology.open() as stream:
        header = next(stream).split()
        nvswitch_num = int(header[2]) if len(header) >= 3 and header[2].isdecimal() else math.ceil(ranks / gpus_per_node)
        next(stream)
        capacities = defaultdict(float)
        local_switches = defaultdict(list)
        for line in stream:
            tokens = line.split()
            if len(tokens) < 3:
                continue
            src, dst = map(int, tokens[:2])
            if src >= ranks and dst >= ranks:
                continue
            rate = re.fullmatch(r"(\d+(?:\.\d+)?)Gbps", tokens[2])
            if not rate:
                raise ValueError(f"expected Gbps topology link: {line}")
            rank, switch = (src, dst) if src < ranks else (dst, src)
            bw_B_per_ns = float(rate[1]) / 8.0
            is_local = ranks <= switch < ranks + nvswitch_num
            domain = "local" if is_local else "fabric"
            for direction in ("in", "out"):
                capacities[f"{domain}:{direction}:{rank}"] += bw_B_per_ns
            if is_local:
                local_switches[rank].append((switch, bw_B_per_ns))
                for direction in ("in", "out"):
                    capacities[f"local:{direction}:{rank}:sw{switch}"] += bw_B_per_ns
        for rank, sws in local_switches.items():
            if len(sws) > 1 and capacities[f"local:out:{rank}"] > 500.0:
                raise ValueError(
                    f"rank {rank} multi-NVSwitch unidirectional bandwidth "
                    f"{capacities[f'local:out:{rank}'] * 8:.0f}Gbps exceeds physical limit; "
                    f"do not combine -nsps>1 with per-edge 2880Gbps"
                )
        return dict(capacities)


def capacity_values(meta, topology, events):
    preset, _, _ = meta["hbm"]
    if preset != "default":
        raise ValueError(f"unsupported calibrated HBM preset: {preset}")
    capacities = link_capacities(topology, meta["ranks"], meta["gpus_per_node"])
    for rank, profile in meta["hbm_configs"].items():
        capacities[f"hbm:{rank}"] = {
            workload: float(profile["peak_Bps"]) * float(profile[f"eff_{eff}"]) / 1e9
            for workload, eff in (("read", "read"), ("write", "write"), ("mixed", "rw"))
        }
    for event in events:
        if event["kind"] in ("hbf", "cpu"):
            key = event["resources"][0]
            storage = meta["storage"][event["rank"]]
            if event["kind"] == "cpu":
                capacities[key] = float(storage["cpu_dram_Bps"]) / 1e9
                link_bps = float(storage["cpu_link_Bps"])
                if link_bps > 0:
                    link = f"cpu-link:{event['rank']}"
                    capacities[link] = link_bps / 1e9
                    if link not in event["resources"]:
                        event["resources"].append(link)
            else:
                capacities[key] = min(float(storage["hbf_host_Bps"]),
                                      float(storage["hbf_nand_Bps"])) / 1e9
                link_bps = float(storage["hbf_gpu_link_Bps"])
                if link_bps > 0:
                    link = f"hbf-link:{event['rank']}"
                    capacities[link] = link_bps / 1e9
                    if link not in event["resources"]:
                        event["resources"].append(link)
    return capacities


def write_reference(path, requests, meta, max_inflight, *, calibrated=False, sentinel=False):
    kinds = {"compute": "C", "hbm_read": "R", "hbm_write": "W", "network": "F"}
    finishes = []
    preset, _, _ = meta["hbm"]
    with path.open("w") as stream:
        stream.write("DFREF 1\n")
        for rank, hbm in sorted(meta["hbm_configs"].items()):
            fields = f"H {rank} {hbm['peak_Bps']} {hbm['total_pcs']} {hbm['burst_bytes']} {preset}"
            if calibrated:
                fields += " " + " ".join(map(str, config_values(hbm)[3:]))
            stream.write(fields + "\n")
        base = 0
        for index, request in enumerate(requests):
            admission = base
            arrival = request["arrival_ns"]
            slot = finishes[index - max_inflight] if max_inflight and index >= max_inflight else None
            stream.write(f"E {admission} {index} M -1 -1 0 {arrival} 0 0 -2"
                         + (f" 1 {slot} 0\n" if slot is not None else " 0\n"))
            ids = {row["id"]: base + offset for offset, row in enumerate(request["events"], 1)}
            for row in request["events"]:
                event = row["kind"]
                kind = kinds.get(event, "M" if event in ("token", "finish") else "T")
                step = row["pass"] if event == "token" else (-1 if event == "finish" else -3)
                amount = (row["payload_bytes"] if kind == "F" else row["bytes"]
                          if kind in ("R", "W") else row["duration_ns"])
                deps = {ids[key]: lag for key, lag in row["deps"].items()}
                if not deps:
                    deps[admission] = row["release_ns"]
                encoded = "".join(f" {dep} {lag}" for dep, lag in deps.items())
                node = ids[row["id"]]
                stream.write(f"E {node} {index} {kind} {row['rank']} {row.get('peer', -1)} "
                             f"{amount} {arrival + row['release_ns']} "
                             f"{row.get('algorithm', 0)} {row.get('protocol', 0)} "
                             f"{step} {len(deps)}{encoded}\n")
                if event == "finish":
                    finishes.append(node)
            base += len(ids) + 1
        if sentinel:
            deps = "".join(f" {event} 0" for event in finishes)
            stream.write(f"E {base} {len(requests)} F 0 1 1024 0 1 0 -3 {len(finishes)}{deps}\n")


def qwen_rows(summary):
    with summary.open(newline="") as stream:
        rows = {(row["ratio"], row["phase"]): row for row in csv.DictReader(stream)
                if row["model"] == "qwen3-moe-235b-a22b" and row["nodes"] == "2"
                and row["gpus_per_node"] == "8" and row["status"] == "OK"
                and row["prompt_tokens"] == "2048"}
    if len(rows) != 4:
        raise ValueError(f"expected both Qwen phases in 0:6 and 2:4: {summary}")
    return rows


def qwen_dir(base, ratio, phase):
    return base / ratio.replace(":", "_") / phase


def run_reference(args, output, requests, meta, max_inflight, *, calibrated=False, sentinel=False):
    plan = output / "reference.plan"
    if any(event["kind"] in ("cpu", "hbf") for request in requests
           for event in request["events"]):
        raise ValueError("the in-loop reference supports HBM-resident weights")
    write_reference(plan, requests, meta, max_inflight, calibrated=calibrated, sentinel=sentinel)
    flow_count = int(sentinel) + sum(event["kind"] == "network" for request in requests
                     for event in request["events"])
    result = run_simulator(
        args, output / "reference", Path(meta["workload"]), args.topology.resolve(),
        Path(meta["config"]), {"SIMAI_DATAFLOW_REFERENCE": str(plan)}, expected_flows=flow_count)
    markers = defaultdict(dict)
    with (output / "reference/simulator.log").open() as stream:
        for line in stream:
            if line.startswith("DFREF_MARKER "):
                _, request, step, tick = map(int, line.split()[1].split(","))
                if step in markers[request]:
                    raise ValueError(f"duplicate reference marker for request {request}, step {step}")
                markers[request][step] = tick
    result["requests"] = []
    for index, request in enumerate(requests):
        ticks = markers[index]
        arrival = request["arrival_ns"]
        tokens = [ticks[step] for step in sorted(ticks) if step >= 0]
        result["requests"].append(dict(
            id=request["id"], start_ns=ticks[-2], finish_ns=ticks[-1],
            latency_ns=ticks[-1] - arrival, ttft_ns=tokens[0] - arrival if tokens else None,
            tpot_ns=(tokens[-1] - tokens[0]) / (len(tokens) - 1) if len(tokens) > 1 else None,
            token_ticks_ns=tokens))
    dump(output / "reference.json", result)
    return result


def compare_reference(offline, reference):
    if len(offline["requests"]) != len(reference["requests"]):
        raise ValueError("offline and reference request counts disagree")
    thresholds = {"latency_ns": 0.05, "ttft_ns": 0.05, "tpot_ns": 0.10}
    rows = []
    for left, right in zip(offline["requests"], reference["requests"]):
        if left["id"] != right["id"] or len(left["token_ticks_ns"]) != len(right["token_ticks_ns"]):
            raise ValueError("offline and reference request markers disagree")
        comparisons = {}
        for key, limit in thresholds.items():
            a, b = left[key], right[key]
            if a is None and b is None:
                continue
            error = abs(a - b) / max(1, b)
            comparisons[key] = dict(offline=a, reference=b, relative_error=error,
                                    relative_limit=limit, passed=error <= limit)
        rows.append(dict(id=left["id"], metrics=comparisons))
    passed = all(metric["passed"] for row in rows for metric in row["metrics"].values())
    return dict(status="passed" if passed else "outside_tolerance", requests=rows)


def replay_case(args, output, primary, pre, dec, arrivals, reference=False, *, calibrated=False):
    case_started = time.perf_counter()
    from dataflow_replay import replay as replay_dataflow

    output.mkdir(parents=True, exist_ok=True)
    requests = [dict(primary, id=index, arrival_ns=arrival)
                for index, arrival in enumerate(sorted(arrivals))]
    capacities = capacity_values(pre, args.topology, primary["events"])
    kv_capacity = {
        rank: pre["peak_bytes"] - max(int(pre["storage"][rank]["weight_bytes"]),
                                      int(dec["storage"][rank]["weight_bytes"]))
        - max(int(pre["storage"][rank]["activation_bytes"]),
              int(dec["storage"][rank]["activation_bytes"]))
        - max(int(pre["storage"][rank]["cache_bytes"]), int(dec["storage"][rank]["cache_bytes"]))
        - max(int(pre["storage"][rank]["staging_bytes"]), int(dec["storage"][rank]["staging_bytes"]))
        for rank in range(pre["ranks"])
    }
    staging_slots = {f"staging:{rank}": int(config["staging_bytes"])
                     // int(config["staging_slot_bytes"])
                     for rank, config in pre["storage"].items() if int(config["staging_slot_bytes"])}
    replay_started = time.perf_counter()
    result = replay_dataflow(requests, capacities, max_inflight=args.max_inflight,
                             kv_capacity=kv_capacity, staging_slots=staging_slots,
                             include_events=args.events,
                             hbm_configs=pre["hbm_configs"] if calibrated else None)
    replay_wall_s = elapsed(replay_started)

    def _digest_inputs(meta):
        payload = json.dumps(meta.get("inputs", {}), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    result.update(
        model="dataflow",
        execution="offline_composed" if len(requests) > 1 else "offline_solo",
        validation="unverified",
        workload_inputs=[pre["workload"], dec["workload"]],
        asset_hashes={
            "prefill_sha256": _digest_inputs(pre),
            "decode_sha256": _digest_inputs(dec),
            "prefill_inputs": pre.get("inputs", {}),
            "decode_inputs": dec.get("inputs", {}),
        },
        composition_params={
            "arrivals_ns": [req["arrival_ns"] for req in requests],
            "max_inflight": args.max_inflight,
            "calibration_version": MODEL_VERSION if calibrated else "v1_frozen",
            "kv_capacity_bytes": kv_capacity,
            "staging_slots": staging_slots,
        },
        source_completion_ns=pre["completion_ns"] + dec["completion_ns"],
    )
    result.update(status="ok", entrypoint="dataflow_replay", backend="offline",
                  process_wall_s=None, replay_wall_s=replay_wall_s,
                  end_to_end_wall_s=elapsed(case_started), sim_time_ns=result.get("makespan_ns"),
                  expected_requests=len(requests), completed_requests=len(result["requests"]))
    dump(output / "result.json", result)
    print_summary(output, result)
    if reference:
        ref = run_reference(args, output, requests, pre, args.max_inflight, calibrated=calibrated)
        comparison = compare_reference(result, ref)
        result["validation"] = comparison["status"]
        result["reference_comparison"] = comparison
        dump(output / "comparison.json", comparison)
        dump(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, default=REPO / "bin/SimAI_simulator")
    parser.add_argument("--runtime-library", type=Path)
    parser.add_argument("--topology", type=Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capture-qwen")
    replay = sub.add_parser("replay")
    replay.add_argument("--prefill", type=Path, required=True)
    replay.add_argument("--decode", type=Path, required=True)
    replay.add_argument("--arrival-us", type=float, nargs="+", required=True)
    replay.add_argument("--max-inflight", type=int, default=2)
    replay.add_argument("--reference", action="store_true")
    replay.add_argument("--events", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "capture-qwen":
        rows = qwen_rows(args.summary)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            futures = [workers.submit(capture, args, row, qwen_dir(args.output, *key))
                       for key, row in sorted(rows.items())]
            for future in futures:
                result = future.result()
                print(result["ratio"], result["phase"], result["completion_ns"], flush=True)
        return

    primary, pre, dec = build_request(args.prefill, args.decode, 0, 0)
    result = replay_case(args, args.output, primary, pre, dec,
                         [round(arrival * 1000) for arrival in args.arrival_us],
                         reference=args.reference)
    print(f"{result['validation']} {result['makespan_ns'] / 1e6:.6f} ms")


if __name__ == "__main__":
    main()
