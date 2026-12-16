#!/usr/bin/env python3
"""Calibrate metadata and equal-split EP AllToAll latency.

Run under torchrun on the target GPU/NIC/NCCL stack:

  torchrun --nproc_per_node=8 scripts/hbf/calibrate_moe_comm.py \
      --output results/hbf/configs/workload_model/moe_communication.yaml

Without a real run, ``--template`` only writes an explicitly NOT_VALIDATED
profile.  The script never guesses channel counts or a Fig.11 multiplier.

Collect the full matrix by launching this script once per placement: EP={2,4,8}
intra-node and cross-node (world size is the EP group), with ``--flow-trace``
for a real NCCL channel/chunk mapping.  ``--skew-modes`` measures hot-expert
shapes, including peers that receive zero bytes; those shapes are reported and
gated but never enter the curve fit, and the last 20% of the size sweep is held
out the same way.  ``--route-hidden`` adds the router gating GEMM term.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import csv
import os
import platform
import socket
import statistics
import time
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def _template(args) -> dict:
    return {
        "schema_version": 2,
        "status": "NOT_VALIDATED",
        "source": "ASSUMED_ZERO",
        "profile_id": args.profile_id,
        "host": {
            "workers": int(args.host_workers),
            "enqueue_ns": 0,
            "launch_ns": 0,
            "blocking_sync_ns": 0,
            "d2h_ns": 0,
            "coverage": [],
        },
        "device": {
            "timing_scope": "STRUCTURAL",
            "layers": {},
        },
        "metadata": {
            "prepare_ns": 0,
            "publish_prepare_ns": 0,
            "sync_ns": 0,
            "sync_ns_by_ep": {},
        },
        "transport": {
            "mode": "legacy",
            "per_flow_override": False,
            "channel_mapping": "UNKNOWN",
            "modes": {},
        },
        "measurements": {},
    }


def _percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return float(ordered[index])


def _time_cuda(fn, warmup=5, repeat=20):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    for index in range(repeat):
        starts[index].record()
        fn()
        ends[index].record()
    torch.cuda.synchronize()
    return [starts[index].elapsed_time(ends[index]) * 1e6 for index in range(repeat)]


def _load_flow_trace(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit("flow trace not found: %s" % path)
    required = {
        "peer", "min_bytes", "max_bytes", "algorithm", "protocol",
        "channel_id", "chunk_id", "launch_ns",
    }
    flows = []
    algorithms = set()
    protocols = set()
    with path.open() as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(
                "flow trace missing columns: %s" % ",".join(sorted(missing))
            )
        for row in reader:
            flow = {
                "peer": int(row["peer"]),
                "min_bytes": int(row["min_bytes"]),
                "max_bytes": int(row["max_bytes"]),
                "algorithm": int(row["algorithm"]),
                "protocol": int(row["protocol"]),
                "channel_id": int(row["channel_id"]),
                "chunk_id": int(row["chunk_id"]),
                "launch_ns": float(row["launch_ns"]),
            }
            flows.append(flow)
            algorithms.add(flow["algorithm"])
            protocols.add(flow["protocol"])
    if not flows:
        raise SystemExit("flow trace is empty")
    if len(algorithms) != 1 or len(protocols) != 1:
        raise SystemExit("flow trace mixes algorithm/protocol values")
    return flows, algorithms.pop(), protocols.pop()


def _fit_model(points):
    xs = [float(item["collective_outgoing_bytes"]) for item in points]
    ys = [float(item["latency_ns"]["p50"]) for item in points]
    if len(xs) < 2:
        raise ValueError("need at least two fit points")
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    if variance <= 0:
        raise ValueError("fit points have no byte-size spread")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance
    if slope <= 0:
        raise ValueError("fit slope must be positive")
    launch = max(0.0, mean_y - slope * mean_x)
    return launch, 1.0 / slope


def _split_points(measurements, fraction):
    ordered = sorted(measurements, key=lambda item: item["per_peer_bytes"])
    holdout_count = max(1, int(round(len(ordered) * fraction)))
    if len(ordered) - holdout_count < 2:
        return ordered, [], []
    fit = ordered[:-holdout_count]
    holdout = ordered[-holdout_count:]
    return fit, holdout, [item["per_peer_bytes"] for item in holdout]


def evaluate_model(measurements, fraction=0.2, median_limit=10.0,
                   p90_limit=20.0):
    """Fit on the training split and gate on held-out sizes.

    Returns ``(model, validation)`` where ``model`` is
    ``(launch_ns, effective_gbps)`` or None.  The gate uses absolute errors and
    also reports the signed error so positive and negative misses cannot cancel.
    """

    fit_points, holdout_points, holdout_sizes = _split_points(
        measurements, fraction
    )
    if not holdout_points:
        return None, {
            "passed": False,
            "reason": "fewer than three transport points for a holdout split",
            "median_limit_pct": median_limit,
            "p90_limit_pct": p90_limit,
        }
    launch_ns, gbps = _fit_model(fit_points)
    errors = []
    signed = []
    for item in holdout_points:
        predicted = launch_ns + item["collective_outgoing_bytes"] / gbps
        measured = float(item["latency_ns"]["p50"])
        relative = (predicted - measured) / measured
        signed.append(relative * 100.0)
        errors.append(abs(relative) * 100.0)
    median_error = statistics.median(errors)
    p90_error = _percentile(errors, 0.9)
    validation = {
        "fit_per_peer_bytes": [item["per_peer_bytes"] for item in fit_points],
        "holdout_per_peer_bytes": holdout_sizes,
        "launch_ns": launch_ns,
        "effective_gbps": gbps,
        "median_abs_pct_error": median_error,
        "p90_abs_pct_error": p90_error,
        "signed_error_pct": signed,
        "median_limit_pct": median_limit,
        "p90_limit_pct": p90_limit,
        "passed": median_error <= median_limit and p90_error <= p90_limit,
    }
    return (launch_ns, gbps), validation


def evaluate_shapes(model, shapes, median_limit=10.0, p90_limit=20.0):
    """Score uneven routing shapes against the equal-split curve.

    A shape is never part of the curve fit.  Its error is reported so a skewed
    dispatch cannot masquerade as a validated equal-split prediction.
    """

    if not shapes or model is None:
        return None
    launch_ns, gbps = model
    errors = []
    rows = []
    for item in shapes:
        predicted = launch_ns + item["collective_outgoing_bytes"] / gbps
        measured = float(item["latency_ns"]["p50"])
        relative = (predicted - measured) / measured
        errors.append(abs(relative) * 100.0)
        rows.append({
            "shape": item["shape"],
            "max_per_peer_bytes": item["max_per_peer_bytes"],
            "collective_outgoing_bytes": item["collective_outgoing_bytes"],
            "predicted_ns": predicted,
            "measured_ns": measured,
            "signed_error_pct": relative * 100.0,
        })
    median_error = statistics.median(errors)
    p90_error = _percentile(errors, 0.9)
    return {
        "rows": rows,
        "median_abs_pct_error": median_error,
        "p90_abs_pct_error": p90_error,
        "median_limit_pct": median_limit,
        "p90_limit_pct": p90_limit,
        "passed": median_error <= median_limit and p90_error <= p90_limit,
    }


def exposed_sync_ns(wall_ns, covered_ns):
    """Host wait left after subtracting the work the wall time already covers.

    A full ``cudaStreamSynchronize`` wall clock contains the AllGather and the
    D2H copy; charging it again would double count both.  The exposed part is
    the clamp at zero, and every covered component is passed in explicitly.
    """

    return max(0.0, float(wall_ns) - sum(float(value) for value in covered_ns))


def _skew_counts(world, mode, tokens):
    """Deterministic send matrix, identical on every rank.

    ``single_peer`` sends every token to rank 0, so the remaining ranks receive
    zero bytes and rank 0 receives the whole collective: the hot-expert shape.
    """

    matrix = [[0] * world for _ in range(world)]
    for src in range(world):
        if mode == "single_peer":
            matrix[src][0] = tokens
        elif mode == "zipf":
            for dst in range(world):
                matrix[src][dst] = max(1, tokens // (abs(dst - src) + 1))
        else:
            raise ValueError("unknown skew mode: %s" % mode)
    return matrix


def _measure_shapes(args, world):
    """Measure uneven routing shapes that never enter the curve fit."""

    modes = [mode for mode in (args.skew_modes or []) if mode != "none"]
    if not modes:
        return []
    import torch
    import torch.distributed as dist

    rank = dist.get_rank()
    tokens = max(1, int(args.skew_tokens))
    shapes = []
    for mode in modes:
        matrix = _skew_counts(world, mode, tokens)
        row = matrix[rank]
        column = [matrix[src][rank] for src in range(world)]
        send = torch.randn(sum(row), dtype=torch.float64, device="cuda")
        recv = torch.empty(sum(column), dtype=torch.float64, device="cuda")

        def all_to_all_shaped():
            dist.all_to_all_single(
                recv, send, output_split_sizes=column, input_split_sizes=row
            )

        values = _time_cuda(all_to_all_shaped, repeat=args.repeat)
        outgoing = 8 * sum(row)
        shapes.append({
            "shape": "%s_tokens%d" % (mode, tokens),
            "per_destination_bytes": [8 * value for value in row],
            "max_per_peer_bytes": 8 * max(row) if row else 0,
            "collective_outgoing_bytes": outgoing,
            "latency_ns": {
                "p50": int(round(statistics.median(values))),
                "p90": int(round(_percentile(values, 0.9))),
            },
            "effective_gbps": (
                round(outgoing / statistics.median(values), 6)
                if outgoing else 0.0
            ),
            "in_curve_fit": False,
        })
    return shapes


def _time_host(fn, warmup=5, repeat=20):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        fn()
        values.append(float(time.perf_counter_ns() - start))
    return values


def _measure(args) -> dict:
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(
        args.local_rank
        if getattr(args, "local_rank", None) is not None
        else os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count())
    )
    torch.cuda.set_device(local_rank)
    group = dist.group.WORLD

    profile = _template(args)
    profile["status"] = "CALIBRATED"
    profile["source"] = "MEASURED"
    profile["transport"]["mode"] = "measured"
    profile["transport"]["algorithm"] = 1
    profile["transport"]["protocol"] = 0
    profile["transport"]["modes"] = {
        "host_nccl": {
            "timing_scope": "kernel_e2e",
            "coverage": ["network_fct"],
            "source": "torch_all_to_all_single",
        }
    }
    nccl_version = torch.cuda.nccl.version()
    if isinstance(nccl_version, int):
        nccl_version = str(nccl_version)
    else:
        nccl_version = ".".join(str(part) for part in nccl_version)
    profile["environment"] = {
        "host": socket.gethostname(),
        "world_size": world,
        "local_rank": local_rank,
        "gpu": torch.cuda.get_device_name(local_rank),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": nccl_version,
        "python": platform.python_version(),
    }

    # torch.bincount is int64.  Data size is the gathered output, so the
    # AllGather payload is 8 * num_experts * EP bytes.
    num_experts = int(args.num_experts)
    if args.num_experts <= 0:
        raise SystemExit("--num-experts must be positive")
    tokens = int(args.tokens)
    indices = torch.randint(
        0, num_experts, (tokens,), dtype=torch.int64, device="cuda"
    )
    prepare = _time_cuda(lambda: torch.bincount(indices, minlength=num_experts))
    local_counts = torch.bincount(indices, minlength=num_experts)
    gathered = torch.empty(
        num_experts * world, dtype=torch.int64, device="cuda"
    )
    gathered_parts = [
        torch.empty(num_experts, dtype=torch.int64, device="cuda")
        for _ in range(world)
    ]

    def all_gather():
        if hasattr(dist, "all_gather_into_tensor"):
            dist.all_gather_into_tensor(gathered, local_counts, group=group)
        else:
            # torch < 1.8 compatibility for local calibration smoke tests.
            dist.all_gather(gathered_parts, local_counts, group=group)

    gather_ns = _time_cuda(all_gather)
    gather_host_ns = _time_host(all_gather, repeat=args.repeat)

    # D2H of the split counts is a separate exposed component: Megatron copies
    # the gathered counts to the host before host-side dispatch preparation.
    d2h_target = gathered if hasattr(dist, "all_gather_into_tensor") else \
        gathered_parts[0]
    d2h_ns = _time_cuda(lambda: d2h_target.cpu())
    d2h_host_ns = _time_host(lambda: d2h_target.cpu(), repeat=args.repeat)

    residual = []
    wall_sync = []
    for _ in range(max(5, int(args.repeat))):
        d2h_target.cpu()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        all_gather()
        _ = d2h_target.cpu()
        end = time.perf_counter_ns()
        wall_sync.append(end - start)
        residual.append(exposed_sync_ns(
            end - start,
            [statistics.median(gather_ns), statistics.median(d2h_ns)],
        ))
    route_ns = None
    route_hidden = int(getattr(args, "route_hidden", 0) or 0)
    if route_hidden > 0:
        # Router gating GEMM: tokens x hidden times hidden x experts.
        gate_in = torch.randn(tokens, route_hidden, dtype=torch.bfloat16,
                              device="cuda")
        gate_w = torch.randn(route_hidden, num_experts, dtype=torch.bfloat16,
                             device="cuda")
        route_ns = int(round(statistics.median(
            _time_cuda(lambda: torch.matmul(gate_in, gate_w), repeat=args.repeat)
        )))
    profile["metadata"] = {
        "prepare_ns": int(round(statistics.median(prepare))),
        "publish_prepare_ns": int(round(statistics.median(prepare))),
        "sync_ns": int(round(statistics.median(residual))),
        "sync_ns_by_ep": {str(world): int(round(statistics.median(residual)))},
        "allgather_payload_bytes": 8 * num_experts * world,
        "allgather_ns": {
            "p50": int(round(statistics.median(gather_ns))),
            "p90": int(round(_percentile(gather_ns, 0.9))),
        },
        "d2h_ns": {
            "p50": int(round(statistics.median(d2h_ns))),
            "p90": int(round(_percentile(d2h_ns, 0.9))),
        },
        "route_ns": route_ns,
        "exposed_wait_rule": "wall - allgather_p50 - d2h_p50, clamped at 0",
    }
    profile["host"] = {
        "workers": int(args.host_workers),
        "enqueue_ns": int(round(statistics.median(gather_host_ns))),
        "launch_ns": int(round(statistics.median(gather_host_ns))),
        "blocking_sync_ns": int(round(statistics.median(wall_sync))),
        "sync_residual_ns": int(round(statistics.median(residual))),
        "d2h_ns": int(round(statistics.median(d2h_host_ns))),
        "coverage": [
            "host_enqueue", "device_kernel", "d2h", "network_fct"
        ],
    }

    measurements = []
    for per_peer_bytes in args.per_peer_bytes:
        if per_peer_bytes % 8:
            raise SystemExit("per-peer bytes must be divisible by 8")
        elements = per_peer_bytes // 8
        send = torch.randn(elements * world, dtype=torch.float64, device="cuda")
        recv = torch.empty_like(send)

        def all_to_all():
            dist.all_to_all_single(recv, send, group=group)

        values = _time_cuda(all_to_all, repeat=args.repeat)
        p50 = statistics.median(values)
        total_bytes = per_peer_bytes * world
        measurements.append({
            "per_peer_bytes": per_peer_bytes,
            "collective_outgoing_bytes": total_bytes,
            "latency_ns": {
                "p50": int(round(p50)),
                "p90": int(round(_percentile(values, 0.9))),
            },
            "effective_gbps": round(total_bytes / p50, 6),
        })
    profile["measurements"] = {
        "all_to_all_single": measurements,
        "note": (
            "Equal-split only; channel/chunk mapping remains UNKNOWN unless a "
            "NCCL trace is attached.  No Fig.11 multiplier is encoded."
        ),
    }
    model, validation = evaluate_model(
        measurements,
        args.holdout_fraction,
        args.median_error_limit,
        args.p90_error_limit,
    )
    shapes = _measure_shapes(args, world)
    if shapes:
        profile["measurements"]["all_to_all_skewed"] = shapes
        shape_validation = evaluate_shapes(
            model, shapes, args.median_error_limit, args.p90_error_limit
        )
        if shape_validation is not None:
            validation["shapes"] = shape_validation
    profile["validation"] = validation
    if not validation.get("passed"):
        profile["status"] = "NOT_VALIDATED"
        profile["source"] = "MEASURED_GATE_FAILED"
    elif (
        not getattr(args, "flow_trace", None)
        and (validation.get("shapes") or {}).get("passed") is False
    ):
        # Without a per-flow mapping the curve cannot represent a hot peer, so
        # an unmodelled shape is a failed profile rather than a footnote.
        profile["status"] = "NOT_VALIDATED"
        profile["source"] = "MEASURED_SHAPE_GATE_FAILED"
    modes = {
        "host_nccl": {
            "timing_scope": "kernel_e2e",
            "coverage": ["network_fct"],
            "source": "torch_all_to_all_single",
        }
    }
    if args.flow_trace:
        flows, algorithm, protocol = _load_flow_trace(args.flow_trace)
        profile["transport"] = {
            "mode": "measured",
            "per_flow_override": True,
            "channel_mapping": "TRACE",
            "algorithm": algorithm,
            "protocol": protocol,
            "flows": flows,
            "modes": modes,
            "trace_path": str(Path(args.flow_trace).resolve()),
        }
    elif args.algorithm is not None and args.protocol is not None:
        profile["transport"] = {
            "mode": "measured",
            "per_flow_override": False,
            "channel_mapping": "UNKNOWN",
            "algorithm": int(args.algorithm),
            "protocol": int(args.protocol),
            "modes": modes,
        }
    else:
        profile["transport"] = {
            "mode": "legacy",
            "per_flow_override": False,
            "channel_mapping": "UNKNOWN",
            "modes": modes,
        }
    if profile["status"] != "NOT_VALIDATED":
        profile["status"] = "VALIDATED"
    dist.barrier()
    dist.destroy_process_group()
    return profile if rank == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile-id", default="moe-comm-calibration")
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank",
                        type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument(
        "--route-hidden", type=int, default=0,
        help="hidden size of the gating GEMM to time; 0 skips the router term",
    )
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--host-workers", type=int, default=1)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--median-error-limit", type=float, default=10.0)
    parser.add_argument("--p90-error-limit", type=float, default=20.0)
    parser.add_argument(
        "--per-peer-bytes", type=int, nargs="+",
        default=[2048, 8192, 131072, 1048576, 4194304],
    )
    parser.add_argument("--template", action="store_true",
                        help="write an explicit NOT_VALIDATED profile only")
    parser.add_argument(
        "--flow-trace", default=None,
        help="NCCL per-flow trace CSV with peer/min_bytes/max_bytes/"
             "algorithm/protocol/channel_id/chunk_id/launch_ns",
    )
    parser.add_argument("--algorithm", type=int, default=None)
    parser.add_argument("--protocol", type=int, default=None)
    parser.add_argument(
        "--skew-modes", nargs="*", default=["single_peer", "zipf"],
        choices=["none", "single_peer", "zipf"],
        help="uneven routing shapes measured as reported-only holdout",
    )
    parser.add_argument("--skew-tokens", type=int, default=256)
    args = parser.parse_args()
    if yaml is None:
        raise SystemExit("PyYAML is required")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.template:
        profile = _template(args)
    else:
        profile = _measure(args)
        if profile is None:
            return 0
    output.write_text(yaml.safe_dump(profile, sort_keys=False))
    print("wrote", output, "status", profile["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())