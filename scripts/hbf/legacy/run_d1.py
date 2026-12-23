#!/usr/bin/env python3
"""D1 v2: weighted isolated-request service model with full decode passes.

This replaces the historical results/.../d1/run_d1.py, which kept one decode
pass and multiplied by D outside the simulator. Each request here is generated
through the request-aware batch profile and executed with passes=D.

The result is still an isolated-request weighted service model, not a serving
throughput or arrival-latency simulation.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_core_workloads as gen  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402
from run_validity import collect_provenance, sha256_file, write_provenance  # noqa: E402
from simai_runner import run_simai  # noqa: E402

import run_artifacts

REPO = HERE.parents[1]
RES = REPO / "results" / "hbf"
HIDDEN = 4096
# Defaults of the core matrix; the NVLink regime scan overrides them from the
# command line so one driver covers tp2/ep4 .. tp8/ep1.
TP, EP, PP, WORLD = 2, 4, 1, 8
# Resolved HBF configs and routing traces exist for these batch sizes only.
BATCH_LEVELS = (1, 16, 64)


def ep_matrices(directory, selection, tokens, activation_bytes,
                tp=TP, ep=EP, world=WORLD):
    """Per-rank EP peer bytes for an arbitrary processed-token count."""
    directory.mkdir(parents=True, exist_ok=True)
    n_layers = selection.shape[0]
    idx = np.arange(tokens) % selection.shape[1]
    src = np.arange(tokens) % ep
    for rank in range(world):
        ep_rank, tp_rank = rank // tp, rank % tp
        rows = []
        for layer in range(n_layers):
            owners = selection[layer][idx].astype(np.int64) % ep
            flat = np.repeat(src[:, None], owners.shape[1], axis=1) * ep + owners
            counts = np.bincount(flat.ravel(), minlength=ep * ep).reshape(ep, ep)
            for op, line_index in ((0, layer * 3 + 1), (1, layer * 3 + 2)):
                for peer_ep in range(ep):
                    peer_rank = peer_ep * tp + tp_rank
                    send = int(counts[ep_rank, peer_ep]) * activation_bytes
                    recv = int(counts[peer_ep, ep_rank]) * activation_bytes
                    rows.append(
                        "%d,%d,%d,%d,%d\n"
                        % (line_index, op, peer_rank, send, recv)
                    )
        (directory / ("rank_%d.csv" % rank)).write_text("".join(rows))


def _requests(prompt, decode, cached=0, batch=1):
    """`batch` identical request shapes served by one forward.

    The batch multiplies the roofline token count and the TP/EP message bytes,
    which is what moves decode flows out of the 2 KB regime; without it every
    decode AllReduce stays below the latency-equivalent size.
    """
    return [
        gen.RequestShape(
            prompt_tokens=int(prompt),
            decode_tokens=int(decode),
            cached_tokens=int(cached),
        )
        for _ in range(max(1, int(batch)))
    ]


def run_point(config, hardware, trace, args, blend, index, point):
    prompt = int(point["prompt"])
    decode = int(point["decode"])
    cached = int(point.get("cached_toks") or 0)
    cache_mode = "trace" if cached else "off"
    tag = "%s_p%02d" % (blend, index)
    root = args.out_dir / tag
    requests = _requests(prompt, decode, cached, args.prefill_batch)
    decode_requests = _requests(prompt, decode, cached, args.decode_batch)
    tp, ep, pp, world = args.tp, args.ep, args.pp, args.world
    if tp * ep * pp != world:
        raise SystemExit(
            "--world %d != tp %d * ep %d * pp %d" % (world, tp, ep, pp)
        )

    prefill_profile = gen.moe_batch_profile(
        config, tp, ep, requests, "prefill", hardware, fold_memory=False
    )
    if prefill_profile["tokens"] != args.prefill_batch * (prompt - cached):
        raise SystemExit(
            "prefill tokens %d != batch %d * (prompt %d - cached %d)"
            % (prefill_profile["tokens"], args.prefill_batch, prompt, cached)
        )
    prefill_dir = root / "prefill_output"
    prefill_dir.parent.mkdir(parents=True, exist_ok=True)
    prefill_wl = root / "workloads" / "prefill.txt"
    prefill_ep = root / "ep" / "prefill"
    prefill_wl.parent.mkdir(parents=True, exist_ok=True)
    gen.write_workload(
        prefill_wl, "moe", prefill_profile, tp, ep, pp, world,
        [trace.shape[0] * 3], prefill_ep, 0, HIDDEN, passes=1,
    )
    ep_matrices(
        prefill_ep, trace, prefill_profile["tokens"], HIDDEN * 2 // tp,
        tp, ep, world,
    )
    prefill = run_simai(
        repo_root=REPO,
        workdir=prefill_dir,
        workload=prefill_wl,
        topology=args.topology,
        ns3_conf_template=args.conf_template,
        hbf_config=args.hbf_config,
        run_id=tag + "_prefill",
        phase="prefill",
        mtu=args.mtu,
        contention=True,
        wormhole=False,
        timeout=args.timeout,
        input_paths={
            "ep_matrix_dir": prefill_ep,
            "compute_profile_request": prefill_wl,
        },
        capabilities={
            "send_lat_unit": "ns",
            "decode_execution": "not_applicable",
            "ragged_prefill": True,
            "prefix_cache_mode": cache_mode,
            "request_api": "batch-v1",
            "prefill_batch": args.prefill_batch,
            "decode_batch": args.decode_batch,
            "batch_level": args.batch_level,
            "parallel": "tp%d_ep%d_pp%d" % (tp, ep, pp),
        },
        versions={
            "metrics_schema": "2.1",
            "load_model_version": "request-batch-v1",
            "decode_mode": "full_steps",
        },
        expected_flows=None,
    )
    if prefill["status"] != "OK":
        return {
            "tag": tag,
            "blend": blend,
            "point": index,
            "prompt": prompt,
            "decode": decode,
            "cached_toks": cached,
            "status": prefill["status"],
            "error": prefill["error"],
        }

    decode_ns = 0
    decode_metrics = []
    for segment in gen.decode_segments(decode_requests):
        shape = segment["shapes"]
        profile = gen.moe_batch_profile(
            config, tp, ep, shape, "decode", hardware, fold_memory=True
        )
        if profile["tokens"] != args.decode_batch:
            raise SystemExit(
                "decode tokens %d != batch %d"
                % (profile["tokens"], args.decode_batch)
            )
        name = "decode_s%05d" % segment["step_start"]
        segment_dir = root / (name + "_output")
        segment_dir.parent.mkdir(parents=True, exist_ok=True)
        workload = root / "workloads" / (name + ".txt")
        workload.parent.mkdir(parents=True, exist_ok=True)
        ep_dir = root / "ep" / name
        gen.write_workload(
            workload, "moe", profile, tp, ep, pp, world,
            [trace.shape[0] * 3], ep_dir, 0, HIDDEN,
            passes=segment["steps"],
        )
        ep_matrices(
            ep_dir, trace, profile["tokens"], HIDDEN * 2 // tp, tp, ep, world
        )
        metrics = run_simai(
            repo_root=REPO,
            workdir=segment_dir,
            workload=workload,
            topology=args.topology,
            ns3_conf_template=args.conf_template,
            hbf_config=args.hbf_config,
            run_id=tag + "_" + name,
            phase="decode",
            mtu=args.mtu,
            contention=True,
            wormhole=False,
            timeout=args.timeout,
            input_paths={
                "ep_matrix_dir": ep_dir,
                "compute_profile_request": workload,
            },
            capabilities={
                "send_lat_unit": "ns",
                "decode_execution": "full_steps",
                "ragged_prefill": False,
                "prefix_cache_mode": cache_mode,
                "request_api": "batch-v1",
                "prefill_batch": args.prefill_batch,
                "decode_batch": args.decode_batch,
                "batch_level": args.batch_level,
                "parallel": "tp%d_ep%d_pp%d" % (tp, ep, pp),
            },
            versions={
                "metrics_schema": "2.1",
                "load_model_version": "request-batch-v1",
                "decode_mode": "full_steps",
            },
            expected_flows=None,
        )
        if metrics["status"] != "OK":
            return {
                "tag": tag,
                "blend": blend,
                "point": index,
                "prompt": prompt,
                "decode": decode,
                "cached_toks": cached,
                "status": metrics["status"],
                "error": metrics["error"],
            }
        decode_ns += int(metrics["total_cycles"] or 0)
        decode_metrics.append({
            "metrics": metrics["_metrics_path"],
            "steps": segment["steps"],
            "active": segment["active"],
            "total_cycles": metrics["total_cycles"],
        })

    expected_decode_tokens = decode
    executed_decode_tokens = sum(
        segment["steps"] * segment["active"]
        for segment in gen.decode_segments(requests)
    )
    if executed_decode_tokens != expected_decode_tokens:
        raise RuntimeError(
            "decode token accounting mismatch: executed=%d expected=%d"
            % (executed_decode_tokens, expected_decode_tokens)
        )
    return {
        "tag": tag,
        "blend": blend,
        "point": index,
        "prompt": prompt,
        "decode": decode,
        "cached_toks": cached,
        "weight": float(point.get("weight_request", 1.0)),
        "prefill_work_tokens": int(prefill_profile["tokens"]),
        "prefill_logical_tokens": prompt,
        "decode_tokens_executed": executed_decode_tokens,
        "prefill_ns": prefill["total_cycles"],
        "decode_ns": decode_ns,
        "service_ns": int(prefill["total_cycles"] or 0) + decode_ns,
        "status": "OK",
        "decode_execution": "full_steps",
        "ragged_prefill": True,
        "prefix_cache_mode": cache_mode,
        "prefill_metrics": prefill["_metrics_path"],
        "decode_metrics": decode_metrics,
        "wall_seconds": prefill["wall_seconds"] + sum(
            json.loads(Path(item["metrics"]).read_text())["wall_seconds"]
            for item in decode_metrics
        ),
    }


def load_manifests(args):
    manifests = {}
    for name in args.blend:
        if name == "fixed_2048_512":
            manifests[name] = [{
                "prompt": 2048,
                "decode": 512,
                "cached_toks": 0,
                "weight_request": 1.0,
            }]
            continue
        path = RES / "configs" / "workload_model" / (name + ".manifest.json")
        if not path.exists():
            raise SystemExit("missing manifest: %s" % path)
        payload = json.loads(path.read_text())
        manifests[name] = payload["points"]
    return manifests


def aggregate(rows):
    summary = {}
    for blend in sorted({row["blend"] for row in rows if row["status"] == "OK"}):
        selected = [
            row for row in rows
            if row["blend"] == blend and row["status"] == "OK"
        ]
        weights = sum(row["weight"] for row in selected) or 1.0
        service = sum(row["weight"] * row["service_ns"] for row in selected)
        output = sum(
            row["weight"] * row["decode_tokens_executed"] for row in selected
        )
        prefill_work = sum(
            row["weight"] * row["prefill_work_tokens"] for row in selected
        )
        summary[blend] = {
            "points": len(selected),
            "weight_sum": round(weights, 6),
            "total_service_ns": int(service),
            "output_tokens_per_s": output / (service / 1e9) if service else None,
            "prefill_work_tokens_per_s": (
                prefill_work / (service / 1e9) if service else None
            ),
            "decode_execution": "full_steps",
            "interpretation": "isolated_request_weighted_service",
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(REPO))
    parser.add_argument("--topology", default=str(
        RES / "configs" / "topologies" / "A1_B1" / "network.txt"
    ))
    parser.add_argument(
        "--conf-template",
        default=str(REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"),
    )
    parser.add_argument(
        "--hbf-config",
        default=None,
        help="resolved HBF config; default tracks --batch (b1/b16/b64)",
    )
    parser.add_argument(
        "--model-config",
        default=str(RES / "configs/model_configs/qwen3-moe-235b-a22b.json"),
    )
    parser.add_argument(
        "--trace",
        default=None,
        help="routing trace; default tracks --batch (b1/b16/b64)",
    )
    parser.add_argument(
        "--batch", type=int, default=1,
        help="sequences served by one forward (moves decode flow size)",
    )
    parser.add_argument(
        "--prefill-batch", type=int, default=None,
        help="override the prefill batch (default: --batch). Regime scans set "
             "this to 1 so a large decode batch stays affordable",
    )
    parser.add_argument(
        "--decode-batch", type=int, default=None,
        help="override the decode batch (default: --batch)",
    )
    parser.add_argument("--tp", type=int, default=TP)
    parser.add_argument("--ep", type=int, default=EP)
    parser.add_argument("--pp", type=int, default=PP)
    parser.add_argument("--world", type=int, default=WORLD)
    parser.add_argument("--blend",
        action="append",
        default=None,
        help="fixed_2048_512 and/or blend names; default: all three",
    )
    parser.add_argument(
        "--limit-points", type=int, default=0,
        help="keep the first N points of each blend (0 = all)",
    )
    parser.add_argument("--mtu", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=86400)
    parser.add_argument("--out-tag", default="d1_v2")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--point", default=None,
        help="single point P[:D[:cached]] for regime scans; bypasses --blend",
    )
    args = parser.parse_args()

    if args.smoke:
        if args.point:
            raise SystemExit("--point and --smoke are exclusive")
        args.blend = ["fixed_2048_512"]
        args.limit_points = 1
        args.out_tag = "d1_v2_smoke"

    args.blend = args.blend or [
        "fixed_2048_512", "blend_legacy_2024", "blend_2026_chat_heavy"
    ]
    # Resolved HBF configs and routing traces only exist for BATCH_LEVELS; a
    # larger batch reuses the closest level and records both numbers so the
    # provenance shows exactly which calibration backed the run.
    level = max([value for value in BATCH_LEVELS if value <= args.batch]
                or [BATCH_LEVELS[0]])
    args.batch_level = level
    args.prefill_batch = int(args.prefill_batch or args.batch)
    args.decode_batch = int(args.decode_batch or args.batch)
    # The trace and the HBF config must cover the larger of the two phases.
    level = max([value for value in BATCH_LEVELS
                 if value <= max(args.prefill_batch, args.decode_batch)]
                or [BATCH_LEVELS[0]])
    args.batch_level = level
    if args.trace is None:
        args.trace = str(
            RES / "configs/routing_traces" / ("routing_trace_uniform_b%d_seed42.npz" % level)
        )
    if args.hbf_config is None:
        args.hbf_config = str(stack_model.resolved_config_path(
            RES, "A1_B1", "moe", os.environ.get("D1_HBF_MODE", "HBM_ONLY"),
            batch=level, routing="uniform",
        ))
    args.out_dir = RES / "runs/decode_model/d1" / args.out_tag
    run_artifacts.register(args.out_dir, writable=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.model_config).read_text())
    hardware = gen.hardware_block("h20")
    trace = np.load(args.trace)["selection"]
    manifests = load_manifests(args)
    if args.point:
        parts = [int(value) for value in args.point.split(":")]
        if not 1 <= len(parts) <= 3:
            raise SystemExit("--point expects P[:D[:cached]], got %r"
                             % args.point)
        prompt = parts[0]
        decode = parts[1] if len(parts) > 1 else 0
        cached = parts[2] if len(parts) > 2 else 0
        manifests = {"point_%d_%d_c%d" % (prompt, decode, cached): [{
            "prompt": prompt,
            "decode": decode,
            "cached_toks": cached,
            "weight_request": 1.0,
        }]}
    if args.smoke:
        # P1 acceptance shape: two unequal prompts and a three-token decode.
        manifests = {
            "smoke_unequal_64_96_d3": [
                {"prompt": 64, "decode": 3, "cached_toks": 0, "weight_request": 0.5},
                {"prompt": 96, "decode": 3, "cached_toks": 16, "weight_request": 0.5},
            ]
        }
        args.limit_points = 0
        args.out_tag = "d1_v2_smoke"

    rows = []
    for blend, points in manifests.items():
        if args.limit_points:
            points = points[:args.limit_points]
        for index, point in enumerate(points):
            print("[D1v2] %s p%02d P=%s D=%s cached=%s" % (
                blend, index, point.get("prompt"), point.get("decode"),
                point.get("cached_toks", 0),
            ), flush=True)
            row = run_point(config, hardware, trace, args, blend, index, point)
            rows.append(row)
            print("[D1v2]   status=%s service=%sms" % (
                row["status"],
                None if row.get("service_ns") is None
                else round(row["service_ns"] / 1e6, 3),
            ), flush=True)
            (args.out_dir / "points.json").write_text(
                json.dumps(rows, indent=1, sort_keys=True) + "\n"
            )

    summary = aggregate(rows)
    payload = {
        "summary": summary,
        "rows": rows,
        "decode_execution": "full_steps",
        "interpretation": "isolated_request_weighted_service",
        "mtu": args.mtu,
        "wormhole": False,
        "model_config_sha256": sha256_file(Path(args.model_config)),
        "input_files": {
            "model_config": str(args.model_config),
            "topology": str(args.topology),
            "hbf_config": str(args.hbf_config),
        },
    }
    (args.out_dir / "d1_summary_v2.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n"
    )
    provenance = collect_provenance(
        REPO,
        REPO / "bin" / "SimAI_simulator",
        {
            "model_config": args.model_config,
            "topology": args.topology,
            "hbf_config": args.hbf_config,
            "points": args.out_dir / "points.json",
        },
        capabilities={
            "decode_execution": "full_steps",
            "ragged_prefill": True,
            "prefix_cache_mode": "off_or_trace",
            "request_api": "batch-v1",
        },
        versions={
            "metrics_schema": "2.1",
            "load_model_version": "request-batch-v1",
        },
        extra={
            "out_tag": args.out_tag,
            "children": [
                item for row in rows for item in (
                    [row.get("prefill_metrics")]
                    + [entry["metrics"] for entry in row.get("decode_metrics", [])]
                ) if item
            ],
        },
    )
    write_provenance(args.out_dir, provenance)
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    return 0 if all(row["status"] == "OK" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))