#!/usr/bin/env python3
"""P4b0 network-only persistent prototype.

This prototype deliberately stops at the network layer: it takes the detailed
flow schedules of two already-compiled requests and injects them into ONE
persistent ns-3 process with a relative offset. It proves that queue/CC state
is not reset between request windows, while the full request-DAG scheduler is
still a separate P4b implementation task.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_core_workloads as gen  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402
import moe_plan  # noqa: E402
from run_validity import assert_data_fresh, assert_run_valid  # noqa: E402
from simai_runner import run_simai  # noqa: E402

import run_artifacts

REPO = HERE.parents[1]
RES = REPO / "results" / "hbf"


def workload_path(run_dir):
    workload = Path(run_dir).parent / "workloads" / "prefill.txt"
    if not workload.is_file():
        workload = Path(run_dir) / "prefill.txt"
    return workload if workload.is_file() else None


def read_op_starts(workload):
    """Cumulative compute start for each workload op line."""
    starts = {}
    cursor = 0
    for index, line in enumerate(workload.read_text(errors="replace").splitlines()[2:]):
        cells = line.split()
        if len(cells) < 3:
            continue
        try:
            compute_ns = int(cells[2])
        except ValueError:
            continue
        starts[index] = cursor
        cursor += compute_ns
    return starts


def read_ep_flows(run_dir, op_starts=None):
    workload = workload_path(run_dir)
    if workload is None:
        return []
    header = workload.read_text(errors="replace").splitlines()[0]
    marker = "ep_matrix_dir:"
    if marker not in header:
        return []
    ep_dir = Path(header.split(marker, 1)[1].split()[0])
    if not ep_dir.is_dir():
        return []
    flows = []
    for rank_file in sorted(ep_dir.glob("rank_*.csv")):
        rank = int(rank_file.stem.split("_")[-1])
        for line in rank_file.read_text().splitlines():
            fields = line.split(",")
            if len(fields) != 5:
                continue
            try:
                line_index, op, peer, send, _recv = map(int, fields)
            except ValueError:
                continue
            if send <= 0 or peer == rank:
                continue
            flows.append({
                "src": rank,
                "dst": peer,
                "bytes": send,
                "collective": "EP_%d_%d" % (line_index, op),
                "start_ns": (op_starts or {}).get(line_index, 0),
            })
    return flows


def read_flows(run_dir):
    path = Path(run_dir) / "ncclFlowModel_detailed_flows.csv"
    if not path.is_file():
        raise SystemExit("missing detailed flow file: %s" % path)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    workload = workload_path(run_dir)
    op_starts = read_op_starts(workload) if workload else {}
    flows = []
    group_starts = {}
    for row in rows:
        try:
            collective = row.get("collective") or str(len(flows))
            flow = {
                "src": int(row["src"]),
                "dst": int(row["dest"]),
                "bytes": int(row["flow_size"]),
                "collective": collective,
            }
            if collective.startswith("TP_"):
                parts = collective.split("_")
                if len(parts) > 2:
                    flow["start_ns"] = op_starts.get(int(parts[2]), 0)
                    group_starts[collective] = flow["start_ns"]
            flows.append(flow)
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit("bad flow row in %s: %s" % (path, exc))
    tp_count = len(flows)
    ep_flows = read_ep_flows(run_dir, op_starts)
    for flow in ep_flows:
        group_starts.setdefault(flow["collective"], flow.get("start_ns", 0))
    flows.extend(ep_flows)
    return flows, path, tp_count, group_starts


# ---------------------------------------------------------------------------
# Request-level plan (P4b0 request DAG engine).
#
# Each request is compiled into an ordered list of ops. An op carries the
# compute time of one workload line and the flows that the line releases. The
# C++ `SIMAI_P4B0_REQUESTS` engine runs those ops as a per-request state
# machine: compute -> comm barrier -> next op, with FIFO admission bounded by
# `SIMAI_P4B0_C` and the KV residency budget `SIMAI_P4B0_KV_CAP_BYTES`.
# ---------------------------------------------------------------------------
def _workload_ops(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    if len(lines) < 2:
        raise SystemExit("workload has no header: %s" % path)
    header = lines[0]
    try:
        count = int(lines[1])
    except ValueError:
        raise SystemExit("bad workload op count in %s" % path)
    computes = []
    for line in lines[2:2 + count]:
        cells = line.split()
        if len(cells) < 3:
            continue
        computes.append(int(cells[2]))
    return header, computes


def _ep_dir(header):
    marker = "ep_matrix_dir:"
    if marker not in header:
        return None
    path = Path(header.split(marker, 1)[1].split()[0])
    return path if path.is_dir() else None


def _rank_compute_dir(header):
    marker = "rank_compute_dir:"
    if marker not in header:
        return None
    path = Path(header.split(marker, 1)[1].split()[0])
    return path if path.is_dir() else None


def stage_rank_compute(ops, directory, pass_index=0, phase="FORWARD"):
    """Set each expert op to the slowest participating rank's service time.

    The request DAG is compiled once and replayed on every rank, so a blocking
    stage costs the maximum expert service time: never the sum across ranks and
    never the balanced average. Ops without an override keep the workload value
    so v1 and unmodelled runs are unchanged; generation-time strictness is what
    forbids a skewed run from silently falling back.
    """

    if directory is None:
        return 0
    per_row = {}
    for path in sorted(Path(directory).glob("rank_*.compute.csv")):
        values = moe_plan.load_rank_compute(path)
        for (item_pass, row, item_phase), value in values.items():
            if item_pass != int(pass_index) or item_phase != phase.upper():
                continue
            per_row[row] = max(per_row.get(row, 0), int(value))
    applied = 0
    for index, op in enumerate(ops):
        # kind 2 == moe_expert; attention/route/dispatch have no expert plan.
        if op.get("kind") == 2 and index in per_row:
            op["compute_ns"] = per_row[index]
            applied += 1
    return applied


def _ep_flow_map(ep_dir):
    mapping = {}
    if ep_dir is None:
        return mapping
    for rank_file in sorted(ep_dir.glob("rank_*.csv")):
        rank = int(rank_file.stem.split("_")[-1])
        for line in rank_file.read_text().splitlines():
            fields = line.split(",")
            if len(fields) != 5:
                continue
            try:
                line_index, _op, peer, send, _recv = map(int, fields)
            except ValueError:
                continue
            if send <= 0 or peer == rank:
                continue
            mapping.setdefault(line_index, []).append((rank, peer, send))
    return mapping


def _tp_flow_map(path):
    """TP flows grouped by workload line index (collective field 2)."""
    mapping = {}
    if not Path(path).is_file():
        return mapping
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            parts = (row.get("collective") or "").split("_")
            if len(parts) < 3 or parts[0] != "TP":
                continue
            try:
                line_index = int(parts[2])
                flow = (int(row["src"]), int(row["dest"]),
                        int(row["flow_size"]))
            except (KeyError, TypeError, ValueError):
                continue
            mapping.setdefault(line_index, []).append(flow)
    return mapping


def _assign_stages(ops, pp, tokens, hidden, ops_per_layer=3):
    """Split one pass into PP stages and append the activation transfers.

    Legacy workloads emit three ops per layer; v2 emits attention/route/
    dispatch/expert. The activation send is attached to the last op of the
    stage, which makes "stage done" and "activation delivered" the same
    callback in the engine.
    """
    if pp <= 1 or not ops:
        return
    stride = max(1, int(ops_per_layer))
    layers = max(1, len(ops) // stride)
    per_stage = max(1, -(-layers // pp))
    for index, op in enumerate(ops):
        op["stage"] = min(pp - 1, (index // stride) // per_stage)
    bytes_activation = max(1, int(tokens) * int(hidden) * 2)
    for stage in range(pp - 1):
        last = None
        for index, op in enumerate(ops):
            if op["stage"] == stage:
                last = index
        if last is None:
            continue
        for offset in range(2):
            src = stage * 2 + offset
            dst = (stage + 1) * 2 + offset
            ops[last]["flows"].append((src, dst, bytes_activation))


def _filter_window(flows, window):
    if window is None:
        return flows
    low, high = window
    return [f for f in flows if low <= f[0] <= high and low <= f[1] <= high]


def _moe_op_kind(name):
    if name.startswith("attention"):
        return 0
    if name.startswith("moe_route"):
        return 1
    if name.startswith("moe_dispatch"):
        # The dispatch row carries post-AllGather host sync, not route memory.
        return 1
    if name.startswith("moe_expert"):
        return 2
    raise SystemExit("unknown MoE op name: %s" % name)


def _workload_names(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    count = int(lines[1])
    return [line.split()[0] for line in lines[2:2 + count] if line.split()]


def request_ops(run_dir, max_decode_steps=0, max_prefill_ops=0, meta=None,
                pp=1, prompt=0, hidden=4096, rank_window=None,
                compute_scale=1.0, compute_scale_map=None,
                prefill_only=False, rank_offset=0, batch=1):
    """Compile one request (prefill + decode steps) into ops.

    ``max_decode_steps`` truncates the decode window; it is only for phase
    scans where a full D=512 decode would dominate the runtime. ``batch`` is
    the number of sequences the compiled workload already serves in one
    forward; it only affects the PP activation size, because the per-op
    compute and flow bytes come from the workload itself.
    """
    root = Path(run_dir).resolve().parent
    prefill_dir = Path(run_dir).resolve()
    workload = root / "workloads" / "prefill.txt"
    if not workload.is_file():
        workload = prefill_dir / "prefill.txt"
    header, computes = _workload_ops(workload)
    prefill_names = _workload_names(workload)
    tp = _tp_flow_map(prefill_dir / "ncclFlowModel_detailed_flows.csv")
    ep = _ep_flow_map(_ep_dir(header))
    if max_prefill_ops:
        # Layer-window mode: keep the real per-op message sizes but only the
        # first N ops of the prefill, so a prefill-heavy phase scan does not
        # need the full 282-op workload.
        computes = computes[:int(max_prefill_ops)]
        prefill_names = prefill_names[:int(max_prefill_ops)]
    ops = []
    emitted_decode = 0
    for index, compute in enumerate(computes):
        kind = _moe_op_kind(prefill_names[index])
        ops.append({
            "compute_ns": compute,
            "phase": 0,
            "stage": 0,
            "kind": kind,
            "dispatch": prefill_names[index].startswith("moe_dispatch_"),
            "flows": _filter_window(
                tp.get(index, []) + ep.get(index, []), rank_window
            ),
        })
    if "moe_workload_version: 2" in header:
        # Prefill is pass 0 of the routed layer sequence. Apply before stage
        # assignment, which appends activation ops and would shift row indices.
        stage_rank_compute(ops, _rank_compute_dir(header), 0, "FORWARD")
    _assign_stages(
        ops, pp, int(prompt) * max(1, int(batch)), hidden,
        ops_per_layer=4 if "moe_workload_version: 2" in header else 3,
    )
    if prefill_only:
        segment_dirs = []
    else:
        segment_dirs = sorted(root.glob("decode_s*_output"))
    for segment in segment_dirs:
        name = segment.name[:-len("_output")]
        segment_workload = root / "workloads" / (name + ".txt")
        if not segment_workload.is_file():
            raise SystemExit("missing decode workload: %s" % segment_workload)
        seg_header, seg_computes = _workload_ops(segment_workload)
        seg_names = _workload_names(segment_workload)
        passes = int(seg_header.split("passes:")[1].split()[0])
        seg_tp = _tp_flow_map(segment / "ncclFlowModel_detailed_flows.csv")
        seg_ep = _ep_flow_map(_ep_dir(seg_header))
        if max_decode_steps:
            passes = min(passes, int(max_decode_steps) - emitted_decode)
            if passes <= 0:
                break
        emitted_decode += passes
        if meta is not None and "decode_ops_per_pass" not in meta:
            meta["decode_ops_per_pass"] = len(seg_computes)
        for _ in range(passes):
            step_ops = []
            for index, compute in enumerate(seg_computes):
                kind = _moe_op_kind(seg_names[index])
                step_ops.append({
                    "compute_ns": compute,
                    "phase": 1,
                    "stage": 0,
                    "kind": kind,
                    "dispatch": seg_names[index].startswith("moe_dispatch_"),
                    "flows": _filter_window(
                        seg_tp.get(index, []) + seg_ep.get(index, []),
                        rank_window,
                    ),
                })
            if "moe_workload_version: 2" in seg_header:
                stage_rank_compute(
                    step_ops, _rank_compute_dir(seg_header),
                    emitted_decode - passes, "FORWARD",
                )
            _assign_stages(
                step_ops, pp, max(1, int(batch)), hidden,
                ops_per_layer=4 if "moe_workload_version: 2" in seg_header else 3,
            )
            ops.extend(step_ops)
    if not ops:
        raise SystemExit("no ops compiled for %s" % run_dir)
    if compute_scale and abs(float(compute_scale) - 1.0) > 1e-9:
        for op in ops:
            op["compute_ns"] = max(
                1, int(round(op["compute_ns"] * float(compute_scale)))
            )
    if rank_offset:
        # Replica r shifts a real per-replica flow set onto its own rank block.
        for op in ops:
            op["flows"] = [
                (src + rank_offset, dst + rank_offset, size)
                for src, dst, size in op["flows"]
            ]
    if compute_scale_map:
        # Ops are emitted three per layer: attention, moe_route, moe_expert.
        # Replicas change only the expert term (EP=2 doubles per-GPU expert
        # weights), so a single uniform factor is the wrong shape.
        factors = [float(value) for value in compute_scale_map]
        if len(factors) != 3:
            raise SystemExit("compute_scale_map needs 3 values")
        for index, op in enumerate(ops):
            if op.get("dispatch"):
                continue
            factor = factors[op["kind"]]
            if abs(factor - 1.0) > 1e-9:
                op["compute_ns"] = max(
                    1, int(round(op["compute_ns"] * factor))
                )
    return ops


def kv_residency_bytes(config, tokens):
    """KV bytes per rank for `tokens` resident tokens (K and V, all layers)."""
    return int(
        2
        * int(tokens)
        * gen.kv_shape(config, 2)
        * gen.dtype_bytes(config)
        * int(config["num_hidden_layers"])
    )


def write_request_block(stream, request_id, arrival_ns, kv_bytes, ops, tag):
    stream.write(
        "REQ %d %d %d %d\n" % (request_id, arrival_ns, kv_bytes, len(ops))
    )
    for op in ops:
        flows = op["flows"]
        stream.write("OP %d %d %d %d\n" % (
            op["compute_ns"], op["phase"], op.get("stage", 0), len(flows)))
        for src, dst, size in flows:
            stream.write("F %d %d %d %d\n" % (src, dst, size, tag))
            tag += 1
    stream.flush()
    return tag


def schedule_lines(batch, delay_ns, tag_start, collective_spacing_ns=0,
                   group_starts=None):
    lines = []
    order = {}
    group_starts = group_starts or {}
    tag = tag_start
    for flow in batch:
        key = flow["collective"]
        if key not in order:
            order[key] = len(order)
        local_ns = group_starts.get(key)
        if local_ns is None:
            local_ns = order[key] * int(collective_spacing_ns)
        at = delay_ns + local_ns
        lines.append(
            "%d %d %d %d %d\n"
            % (at, flow["src"], flow["dst"], flow["bytes"], tag)
        )
        tag += 1
    return lines


def write_schedule(path, first, second, offset_ns, collective_spacing_ns=0,
                   dynamic=False, first_starts=None, second_starts=None):
    lines = schedule_lines(
        first, 0, 1, collective_spacing_ns, first_starts
    )
    second_lines = schedule_lines(
        second, offset_ns, len(first) + 1, collective_spacing_ns,
        second_starts,
    )
    if not dynamic:
        lines.extend(second_lines)
        lines.append("END\n")
    Path(path).write_text("".join(lines))
    return len(first) + len(second), second_lines


REQUEST_LINE = re.compile(
    r"\[P4B0_REQ\] id=(\d+) arrival_ns=(\d+) start_ns=(\d+) "
    r"ttft_ns=(\d+) finish_ns=(\d+) kv_bytes=(\d+) ops=(\d+) flows=(\d+)"
)
STEP_LINE = re.compile(r"\[P4B0_STEP\] id=(\d+) step=(\d+) t=(\d+)")


def parse_step_rows(log_text):
    steps = {}
    for line in log_text.splitlines():
        match = STEP_LINE.search(line)
        if match:
            steps.setdefault(int(match.group(1)), []).append(int(match.group(3)))
    for value in steps.values():
        value.sort()
    return steps


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = int(round(fraction * (len(ordered) - 1)))
    return ordered[index]


def token_stats(rows, steps, ops_per_pass=None):
    """TTFT / TPOT / decode-op percentiles with explicit sample units.

    `[P4B0_STEP]` marks the completion of one decode *op* (one layer), not one
    token. A token boundary is every `ops_per_pass`-th decode op, so TPOT must
    be computed on those boundaries; op-level gaps are reported separately.
    """
    ops_per_pass = max(1, int(ops_per_pass or 1))
    ttft = [row["ttft_ns"] - row["arrival_ns"] for row in rows]
    tpot = []
    token_gaps = []
    for row in rows:
        samples = steps.get(row["id"], [])
        tokens = samples[ops_per_pass - 1::ops_per_pass]
        if len(tokens) >= 2:
            tpot.append((tokens[-1] - tokens[0]) / float(len(tokens) - 1))
            token_gaps.extend(b - a for a, b in zip(tokens, tokens[1:]))
        elif row["finish_ns"] > row["ttft_ns"]:
            tpot.append(row["finish_ns"] - row["ttft_ns"])
    intervals = []
    for samples in steps.values():
        intervals.extend(b - a for a, b in zip(samples, samples[1:]))
    return {
        "sample_unit_ttft": "request",
        "sample_unit_tpot": "request(mean_token_gap)",
        "sample_unit_token_interval": "decode_token",
        "sample_unit_step_interval": "decode_op",
        "decode_ops_per_pass": ops_per_pass,
        "requests": len(rows),
        "ttft_p50_ns": percentile(ttft, 0.5),
        "ttft_p99_ns": percentile(ttft, 0.99),
        "tpot_p50_ns": percentile(tpot, 0.5),
        "tpot_p99_ns": percentile(tpot, 0.99),
        "token_interval_samples": len(token_gaps),
        "token_interval_p50_ns": percentile(token_gaps, 0.5),
        "step_interval_samples": len(intervals),
        "step_interval_p50_ns": percentile(intervals, 0.5),
        "step_interval_p99_ns": percentile(intervals, 0.99),
    }


REQUEST_FIELDS = (
    "id", "arrival_ns", "start_ns", "ttft_ns", "finish_ns",
    "kv_bytes", "ops", "flows",
)


def parse_request_rows(log_text):
    rows = []
    for line in log_text.splitlines():
        match = REQUEST_LINE.search(line)
        if match:
            rows.append({
                key: int(value)
                for key, value in zip(REQUEST_FIELDS, match.groups())
            })
    return rows


def run_requests(args):
    """Run the persistent request-DAG engine over one or two requests."""
    config = json.loads(Path(args.model_config).read_text())
    ops_a = request_ops(args.request_a)
    kv_a = kv_residency_bytes(config, args.prompt_a + args.decode_a)
    flows_a = sum(len(op["flows"]) for op in ops_a)
    kv_b = kv_residency_bytes(config, args.prompt_b + args.decode_b)
    ops_b = []
    flows_b = 0
    if not args.dynamic_append:
        ops_b = request_ops(args.request_b)
        flows_b = sum(len(op["flows"]) for op in ops_b)

    out_root = RES / "runs/request_scheduling/p4b0" / args.tag
    run_artifacts.register(out_root, writable=True)
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / "requests.plan"
    arrival_a = int(args.arrival_a_us * 1e3)
    arrival_b = int(args.arrival_b_us * 1e3)
    tag = 1
    with plan_path.open("w") as stream:
        stream.write("# p4b0 request plan v1\n")
        tag = write_request_block(stream, 1, arrival_a, kv_a, ops_a, tag)
        if not args.dynamic_append:
            tag = write_request_block(stream, 2, arrival_b, kv_b, ops_b, tag)
            stream.write("END\n")
        stream.flush()
    tags_used = tag - 1
    state = {"appended": False, "append_wall": None}

    def append_request_b(_process):
        if not args.dynamic_append:
            return
        time.sleep(max(0.0, args.append_after_ms / 1e3))
        # Compile request B here, not before the run: the engine sees its DAG
        # only through the plan file appended after the process is live.
        ops = request_ops(args.request_b)
        state["flows"] = sum(len(op["flows"]) for op in ops)
        state["ops"] = len(ops)
        with plan_path.open("a") as stream:
            write_request_block(stream, 2, arrival_b, kv_b, ops, tags_used + 1)
            stream.write("END\n")
            stream.flush()
        state["appended"] = True
        state["append_wall"] = time.time()

    extra_env = {
        "SIMAI_P4B0_REQUESTS": str(plan_path.resolve()),
        "SIMAI_P4B0_C": str(args.max_inflight),
        "SIMAI_P4B0_KV_CAP_BYTES": str(args.kv_cap_bytes),
    }
    if args.dynamic_append:
        extra_env["SIMAI_P4B0_FOLLOW"] = "1"

    dummy_workload = Path(args.request_a).parent / "workloads" / "prefill.txt"
    if not dummy_workload.is_file():
        raise SystemExit("cannot find prefill workload near %s" % args.request_a)

    input_paths = {
        "request_a_prefill": dummy_workload,
        "request_a_flows": Path(args.request_a) / "ncclFlowModel_detailed_flows.csv",
        "request_b_prefill": Path(args.request_b).parent / "workloads" / "prefill.txt",
        "request_b_flows": Path(args.request_b) / "ncclFlowModel_detailed_flows.csv",
    }
    if not args.dynamic_append:
        # The plan is only immutable in static mode; runtime append rewrites it.
        input_paths["request_plan"] = plan_path

    metrics = run_simai(
        repo_root=REPO,
        workdir=out_root / "run",
        workload=dummy_workload,
        topology=args.topology,
        ns3_conf_template=args.conf_template,
        hbf_config=args.hbf_config,
        run_id=args.tag,
        phase="p4b0",
        mtu=args.mtu,
        contention=True,
        wormhole=False,
        timeout=args.timeout,
        extra_env=extra_env,
        on_started=append_request_b,
        input_paths=input_paths,
        capabilities={
            "send_lat_unit": "ns",
            "global_finish": True,
            "p4b0_mode": "request_dag",
            "request_api": "request_plan_v1",
            "request_state_machine": True,
            "kv_admission": bool(args.kv_cap_bytes),
        },
        versions={
            "metrics_schema": "p4b0-v2",
            "request_plan": "v1",
        },
        expected_flows=None,
    )
    metrics_path = metrics["_metrics_path"]
    assert_run_valid(
        metrics_path,
        require={"p4b0_mode": "request_dag"},
    )
    assert_data_fresh(
        metrics_path,
        require={"global_finish": True},
        require_hashes=tuple(input_paths),
    )
    log_text = (out_root / "run" / "simulator.log").read_text(
        errors="replace"
    )
    rows = parse_request_rows(log_text)
    if len(rows) != 2:
        raise SystemExit(
            "expected 2 completed requests in the log, found %d" % len(rows)
        )
    summary = {
        "status": metrics["status"],
        "engine": "request_dag",
        "max_inflight": args.max_inflight,
        "kv_cap_bytes": args.kv_cap_bytes,
        "requests": rows,
        "request_a": str(Path(args.request_a).resolve()),
        "request_b": str(Path(args.request_b).resolve()),
        "prompt_a": args.prompt_a,
        "decode_a": args.decode_a,
        "prompt_b": args.prompt_b,
        "decode_b": args.decode_b,
        "arrival_a_ns": arrival_a,
        "arrival_b_ns": arrival_b,
        "kv_bytes_a": kv_a,
        "kv_bytes_b": kv_b,
        "ops_a": len(ops_a),
        "ops_b": len(ops_b),
        "flows_a": flows_a,
        "flows_b": flows_b,
        "flows_expected": flows_a + state.get("flows", flows_b),
        "dynamic_append": bool(args.dynamic_append),
        "append_after_ms": args.append_after_ms if args.dynamic_append else None,
        "request_plan": str(plan_path.resolve()),
        "mtu": args.mtu,
        "wormhole": False,
        "metrics": metrics["_metrics_path"],
        "fct_rows": metrics["fct_rows"],
        "flows_created": metrics["flows_created"],
        "flows_completed": metrics["flows_completed"],
        "flows_incomplete": metrics["flows_incomplete"],
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    return 0 if metrics["status"] == "OK" else 1


def run_request_list(args):
    """Run an N-request phase scan from a JSON request list.

    Each entry is {run_dir, arrival_us, prompt, decode}. Used by the P4g
    matrix where the contention level is set by the number of concurrent
    requests rather than by a background-flow generator.
    """
    config = json.loads(Path(args.model_config).read_text())
    specs = json.loads(Path(args.request_list).read_text())
    if not specs:
        raise SystemExit("empty request list: %s" % args.request_list)

    out_root = RES / "runs/request_scheduling/p4b0" / args.tag
    run_artifacts.register(out_root, writable=True)
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / "requests.plan"
    tag = 1
    compiled = []
    with plan_path.open("w") as stream:
        stream.write("# p4b0 request plan v1\n")
        for request_id, spec in enumerate(specs, start=1):
            meta = {}
            window = spec.get("rank_window")
            batch = max(1, int(spec.get("batch", 1)))
            ops = request_ops(
                spec["run_dir"], args.max_decode_steps, args.max_prefill_ops,
                meta, pp=args.pp, prompt=int(spec["prompt"]),
                rank_window=window,
                compute_scale=float(spec.get("compute_scale", 1.0)),
                compute_scale_map=spec.get("compute_scale_map"),
                prefill_only=bool(spec.get("prefill_only", False)),
                rank_offset=int(spec.get("rank_offset", 0)),
                batch=batch,
            )
            if spec.get("stage_index") is not None:
                # Pin the whole request to one stage: used to model R replicas
                # as R independent compute calendars over disjoint rank sets.
                pinned = int(spec["stage_index"])
                for op in ops:
                    op["stage"] = pinned
            # One batch holds `batch` resident sequences, so its residency
            # budget is batch times the per-sequence KV.
            kv = kv_residency_bytes(
                config,
                batch * (int(spec["prompt"]) + int(spec["decode"])),
            )
            tag = write_request_block(
                stream, request_id,
                int(float(spec["arrival_us"]) * 1e3), kv, ops, tag,
            )
            compiled.append({
                "id": request_id,
                "run_dir": str(Path(spec["run_dir"]).resolve()),
                "arrival_ns": int(float(spec["arrival_us"]) * 1e3),
                "kv_bytes": kv,
                "ops": len(ops),
                "flows": sum(len(op["flows"]) for op in ops),
                "prompt": int(spec["prompt"]),
                "decode": int(spec["decode"]),
                "batch": batch,
                "role": spec.get("role", ""),
                "decode_ops_per_pass": int(meta.get("decode_ops_per_pass", 0)),
                "rank_window": spec.get("rank_window"),
                "compute_scale": float(spec.get("compute_scale", 1.0)),
                "compute_scale_map": spec.get("compute_scale_map"),
                "prefill_only": bool(spec.get("prefill_only", False)),
                "rank_offset": int(spec.get("rank_offset", 0)),
            })
        stream.write("END\n")
        stream.flush()

    dummy_workload = Path(specs[0]["run_dir"]).parent / "workloads" / "prefill.txt"
    if not dummy_workload.is_file():
        raise SystemExit("cannot find prefill workload near %s" % specs[0]["run_dir"])

    metrics = run_simai(
        repo_root=REPO,
        workdir=out_root / "run",
        workload=dummy_workload,
        topology=args.topology,
        ns3_conf_template=args.conf_template,
        hbf_config=args.hbf_config,
        run_id=args.tag,
        phase="p4b0",
        mtu=args.mtu,
        contention=True,
        wormhole=False,
        timeout=args.timeout,
        extra_env={
            "SIMAI_P4B0_REQUESTS": str(plan_path.resolve()),
            "SIMAI_P4B0_C": str(args.max_inflight),
            "SIMAI_P4B0_KV_CAP_BYTES": str(args.kv_cap_bytes),
        },
        input_paths={
            "request_plan": plan_path,
            "request_prefill": dummy_workload,
            "model_config": Path(args.model_config),
        },
        capabilities={
            "send_lat_unit": "ns",
            "global_finish": True,
            "p4b0_mode": "request_dag",
            "request_api": "request_plan_v1",
            "request_state_machine": True,
            "kv_admission": bool(args.kv_cap_bytes),
            "request_count": len(specs),
            "decode_capped_steps": int(args.max_decode_steps),
            "prefill_capped_ops": int(args.max_prefill_ops),
        },
        versions={
            "metrics_schema": "p4b0-v2",
            "request_plan": "v1",
            "model_config": Path(args.model_config).stem,
        },
        expected_flows=None,
    )
    metrics_path = metrics["_metrics_path"]
    assert_run_valid(
        metrics_path,
        require={"p4b0_mode": "request_dag"},
    )
    assert_data_fresh(
        metrics_path,
        require={"global_finish": True},
        require_hashes=("request_plan", "request_prefill", "model_config"),
    )
    log_text = (out_root / "run" / "simulator.log").read_text(errors="replace")
    rows = parse_request_rows(log_text)
    if len(rows) != len(specs):
        raise SystemExit(
            "expected %d completed requests, found %d"
            % (len(specs), len(rows))
        )
    # `[P4B0_REQ]` lines appear in completion order, not plan order.
    by_id = {row["id"]: row for row in rows}
    if sorted(by_id) != sorted(spec["id"] for spec in compiled):
        raise SystemExit("request ids in log do not match the plan")
    for row, spec in zip([by_id[spec["id"]] for spec in compiled], compiled):
        row.update({
            "role": spec["role"],
            "prompt": spec["prompt"],
            "decode": spec["decode"],
            "batch": spec.get("batch", 1),
            "service_ns": row["finish_ns"] - row["start_ns"],
            "queue_ns": row["start_ns"] - row["arrival_ns"],
        })
    steps = parse_step_rows(log_text)
    ops_per_pass = max(
        (item["decode_ops_per_pass"] for item in compiled), default=1
    )
    summary = {
        "status": metrics["status"],
        "engine": "request_dag",
        "token_stats": token_stats(rows, steps, ops_per_pass),
        "requests_requested": len(specs),
        "max_inflight": args.max_inflight,
        "kv_cap_bytes": args.kv_cap_bytes,
        "max_decode_steps": args.max_decode_steps,
        "requests": rows,
        "request_plan": str(plan_path.resolve()),
        "mtu": args.mtu,
        "wormhole": False,
        "metrics": metrics["_metrics_path"],
        "fct_rows": metrics["fct_rows"],
        "flows_created": metrics["flows_created"],
        "flows_completed": metrics["flows_completed"],
        "flows_incomplete": metrics["flows_incomplete"],
        "flows_expected": sum(item["flows"] for item in compiled),
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    return 0 if metrics["status"] == "OK" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-a", default=None,
                        help="completed prefill run directory for request A")
    parser.add_argument("--request-b", default=None,
                        help="completed prefill run directory for request B")
    parser.add_argument("--offset-us", type=float, default=5000.0)
    parser.add_argument(
        "--collective-spacing-us", type=float, default=1.0,
        help="spacing between collective groups inside each request DAG",
    )
    parser.add_argument(
        "--dynamic-append", action="store_true",
        help="start with request A only and append request B at runtime",
    )
    parser.add_argument(
        "--append-after-ms", type=float, default=20.0,
        help="wall-clock delay before appending request B",
    )
    parser.add_argument(
        "--request-list", default=None,
        help="JSON list of {run_dir, arrival_us, prompt, decode} for N>2 scans",
    )
    parser.add_argument(
        "--pp", type=int, default=1,
        help="pipeline stages; ops are split by layer and joined by activation flows",
    )
    parser.add_argument(
        "--max-prefill-ops", type=int, default=0,
        help="cap prefill ops per request (layer window; 0 = all ops)",
    )
    parser.add_argument(
        "--max-decode-steps", type=int, default=0,
        help="cap decode passes per request (0 = use every pass)",
    )
    parser.add_argument(
        "--engine", choices=("schedule", "requests"), default="schedule",
        help="schedule: pre-compiled flow timeline; requests: request DAG engine",
    )
    parser.add_argument("--arrival-a-us", type=float, default=0.0)
    parser.add_argument("--arrival-b-us", type=float, default=200.0)
    parser.add_argument("--prompt-a", type=int, default=64)
    parser.add_argument("--decode-a", type=int, default=3)
    parser.add_argument("--prompt-b", type=int, default=96)
    parser.add_argument("--decode-b", type=int, default=3)
    parser.add_argument(
        "--max-inflight", type=int, default=2,
        help="request-level concurrency C (SIMAI_P4B0_C)",
    )
    parser.add_argument(
        "--kv-cap-bytes", type=int, default=0,
        help="KV residency budget; 0 disables admission gating",
    )
    parser.add_argument(
        "--model-config",
        default=str(RES / "configs/model_configs/qwen3-moe-235b-a22b.json"),
    )
    parser.add_argument("--tag", default="p4b0_two_request")
    parser.add_argument("--mtu", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=86400)
    parser.add_argument(
        "--topology",
        default=str(RES / "configs/topologies/A1_B1/network.txt"),
    )
    parser.add_argument(
        "--conf-template",
        default=str(REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"),
    )
    parser.add_argument(
        "--hbf-config",
        default=str(stack_model.resolved_config_path(
            RES, "A1_B1", "moe", "HBM_ONLY", batch=1, routing="uniform"
        )),
    )
    args = parser.parse_args()
    if args.engine == "requests":
        if args.request_list:
            return run_request_list(args)
        if not args.request_a or not args.request_b:
            parser.error("--request-a and --request-b are required without "
                         "--request-list")
        return run_requests(args)
    if not args.request_a or not args.request_b:
        parser.error("--request-a and --request-b are required")

    first, first_path, first_tp, first_starts = read_flows(args.request_a)
    second = []
    second_path = Path(args.request_b) / "ncclFlowModel_detailed_flows.csv"
    second_tp = 0
    second_starts = {}
    if not args.dynamic_append:
        second, second_path, second_tp, second_starts = read_flows(args.request_b)
    state = {
        "second": second,
        "second_path": second_path,
        "second_tp": second_tp,
        "total": len(first) + len(second),
    }
    out_root = RES / "runs/request_scheduling/p4b0" / args.tag
    run_artifacts.register(out_root, writable=True)
    out_root.mkdir(parents=True, exist_ok=True)
    schedule = out_root / "schedule.txt"
    total, second_lines = write_schedule(
        schedule, first, second, int(args.offset_us * 1e3),
        int(args.collective_spacing_us * 1e3),
        dynamic=args.dynamic_append,
        first_starts=first_starts,
        second_starts=second_starts,
    )

    # A valid workload is only used to construct the inert Sys/network objects;
    # it is never fired. The actual traffic comes exclusively from the schedule.
    dummy_workload = Path(args.request_a).parent / "workloads" / "prefill.txt"
    if not dummy_workload.is_file():
        candidates = [
            Path(args.request_a) / "workloads" / "prefill.txt",
            Path(args.request_a) / "prefill.txt",
        ]
        dummy_workload = next(
            (candidate for candidate in candidates if candidate.is_file()), None
        )
    if dummy_workload is None:
        raise SystemExit("cannot find dummy prefill workload near %s"
                         % args.request_a)

    schedule_abs = schedule.resolve()
    extra_env = {"SIMAI_P4B0_SCHEDULE": str(schedule_abs)}

    def append_second(_process):
        if not args.dynamic_append:
            return
        time.sleep(max(0.0, args.append_after_ms / 1e3))
        flows, flow_path, tp_count, starts = read_flows(args.request_b)
        lines = schedule_lines(
            flows, int(args.offset_us * 1e3), len(first) + 1,
            int(args.collective_spacing_us * 1e3), starts,
        )
        with schedule_abs.open("a") as stream:
            stream.write("".join(lines))
            stream.write("END\n")
            stream.flush()
        state.update({
            "second": flows,
            "second_path": flow_path,
            "second_tp": tp_count,
            "total": len(first) + len(flows),
        })

    if args.dynamic_append:
        extra_env["SIMAI_P4B0_FOLLOW"] = "1"

    metrics = run_simai(
        repo_root=REPO,
        workdir=out_root / "run",
        workload=dummy_workload,
        topology=args.topology,
        ns3_conf_template=args.conf_template,
        hbf_config=args.hbf_config,
        run_id=args.tag,
        phase="p4b0",
        mtu=args.mtu,
        contention=True,
        wormhole=False,
        timeout=args.timeout,
        extra_env=extra_env,
        on_started=append_second,
        input_paths={
            "schedule": schedule_abs,
            "request_a_flows": first_path,
            "request_b_flows": state["second_path"],
        },
        capabilities={
            "send_lat_unit": "ns",
            "global_finish": True,
            "p4b0_mode": "network_only_two_request_schedule",
            "request_api": "flow_schedule",
        },
        versions={
            "metrics_schema": "p4b0-v1",
        },
        expected_flows=None,
    )
    metrics_path = metrics["_metrics_path"]
    assert_run_valid(
        metrics_path,
        require={"p4b0_mode": "network_only_two_request_schedule"},
    )
    assert_data_fresh(
        metrics_path,
        require={"global_finish": True},
        require_hashes=(
            "workload", "topology", "hbf_config", "schedule"
        ),
    )
    summary = {
        "status": metrics["status"],
        "flows": state["total"],
        "request_a_tp_flows": first_tp,
        "request_a_ep_flows": len(first) - first_tp,
        "request_b_tp_flows": state["second_tp"],
        "request_b_ep_flows": len(state["second"]) - state["second_tp"],
        "request_a": str(Path(args.request_a).resolve()),
        "request_b": str(Path(args.request_b).resolve()),
        "offset_us": args.offset_us,
        "collective_spacing_us": args.collective_spacing_us,
        "dynamic_append": bool(args.dynamic_append),
        "append_after_ms": args.append_after_ms if args.dynamic_append else None,
        "mtu": args.mtu,
        "wormhole": False,
        "network_only": True,
        "metrics": metrics["_metrics_path"],
        "fct_rows": metrics["fct_rows"],
        "flows_created": metrics["flows_created"],
        "flows_completed": metrics["flows_completed"],
        "flows_incomplete": metrics["flows_incomplete"],
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    return 0 if metrics["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))