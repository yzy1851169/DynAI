#!/usr/bin/env python3
"""Injection v2: strategy comparison with request-correct workload shapes.

Differences from the historical injector:

* a batch is no longer collapsed into one sequence of length sum(P);
* decode runs every output token in constant-active-set segments;
* decode includes the weight/KV memory term for the non-dataflow path;
* MTU, wormhole, input hashes and provenance come from the shared runner.

This remains an offline serialized batch-service model. It does not inherit
network state between subprocesses and cannot answer arrival-latency questions.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_core_workloads as gen  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402
from run_validity import collect_provenance, write_provenance  # noqa: E402
from simai_runner import run_simai  # noqa: E402

import run_artifacts

REPO = HERE.parents[1]
RES = REPO / "results" / "hbf"
TP, EP, PP, WORLD = 2, 4, 1, 8
HIDDEN = 4096


def ep_matrices(directory, selection, tokens, activation_bytes):
    directory.mkdir(parents=True, exist_ok=True)
    idx = np.arange(tokens) % selection.shape[1]
    src = np.arange(tokens) % EP
    for rank in range(WORLD):
        ep_rank, tp_rank = rank // TP, rank % TP
        rows = []
        for layer in range(selection.shape[0]):
            owners = selection[layer][idx].astype(np.int64) % EP
            flat = np.repeat(src[:, None], owners.shape[1], axis=1) * EP + owners
            counts = np.bincount(flat.ravel(), minlength=EP * EP).reshape(EP, EP)
            for op, line_index in ((0, layer * 3 + 1), (1, layer * 3 + 2)):
                for peer_ep in range(EP):
                    peer_rank = peer_ep * TP + tp_rank
                    send = int(counts[ep_rank, peer_ep]) * activation_bytes
                    recv = int(counts[peer_ep, ep_rank]) * activation_bytes
                    rows.append(
                        "%d,%d,%d,%d,%d\n"
                        % (line_index, op, peer_rank, send, recv)
                    )
        (directory / ("rank_%d.csv" % rank)).write_text("".join(rows))


def batches_for_slot(requests, strategy, bmax, p_buckets=4):
    """Return groups of request dictionaries with padding metadata."""
    if strategy == "s1":
        return [list(requests)] if requests else []
    if strategy == "s2":
        return [
            requests[index:index + bmax]
            for index in range(0, len(requests), bmax)
        ]

    if not requests:
        return []
    prompts = sorted(request["input_toks"] for request in requests)
    edges = [
        prompts[
            max(
                0,
                min(
                    len(prompts) - 1,
                    ((index + 1) * len(prompts) + p_buckets - 1) // p_buckets - 1,
                ),
            )
        ]
        for index in range(p_buckets)
    ]
    groups = []
    for index, edge in enumerate(edges):
        low = 0 if index == 0 else edges[index - 1]
        members = []
        for request in requests:
            prompt = request["input_toks"]
            in_bucket = (
                prompt <= edge and (index == 0 or prompt > low)
            )
            if not in_bucket:
                continue
            padded = dict(request)
            padded["padding_tokens"] = edge - prompt
            padded["execution_prompt_toks"] = edge
            members.append(padded)
        for start in range(0, len(members), bmax):
            groups.append(members[start:start + bmax])
    return groups


def _shapes(group):
    shapes = []
    for request in group:
        prompt = int(
            request.get("execution_prompt_toks", request["input_toks"])
        )
        cached = int(request.get("cached_toks") or 0)
        cached = max(0, min(cached, prompt - 1))
        shapes.append(gen.RequestShape(
            prompt_tokens=prompt,
            decode_tokens=int(request["output_toks"]),
            cached_tokens=cached,
        ))
    return shapes


def run_group(config, hardware, trace, args, group, tag):
    root = args.out_dir / tag
    shapes = _shapes(group)
    cache_mode = "trace" if any(item.cached_tokens for item in shapes) else "off"
    common_versions = {
        "metrics_schema": "2.1",
        "load_model_version": "request-batch-v1",
        "decode_mode": "full_steps",
    }

    prefill_profile = gen.moe_batch_profile(
        config, TP, EP, shapes, "prefill", hardware, fold_memory=False
    )
    prefill_wl = root / "workloads" / "prefill.txt"
    prefill_wl.parent.mkdir(parents=True, exist_ok=True)
    prefill_ep = root / "ep" / "prefill"
    gen.write_workload(
        prefill_wl, "moe", prefill_profile, TP, EP, PP, WORLD,
        [trace.shape[0] * 3], prefill_ep, 0, HIDDEN, passes=1,
    )
    ep_matrices(prefill_ep, trace, prefill_profile["tokens"], HIDDEN * 2 // TP)
    prefill = run_simai(
        repo_root=REPO,
        workdir=root / "runs" / "prefill",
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
        input_paths={"ep_matrix_dir": prefill_ep},
        capabilities={
            "send_lat_unit": "ns",
            "decode_execution": "not_applicable",
            "ragged_prefill": True,
            "prefix_cache_mode": cache_mode,
            "request_api": "batch-v1",
        },
        versions=common_versions,
        expected_flows=None,
    )
    if prefill["status"] != "OK":
        return {"status": prefill["status"], "error": prefill["error"]}

    decode_ns = 0
    decode_children = []
    for segment in gen.decode_segments(shapes):
        profile = gen.moe_batch_profile(
            config, TP, EP, segment["shapes"], "decode", hardware,
            fold_memory=True,
        )
        name = "decode_s%05d" % segment["step_start"]
        workload = root / "workloads" / (name + ".txt")
        workload.parent.mkdir(parents=True, exist_ok=True)
        ep_dir = root / "ep" / name
        gen.write_workload(
            workload, "moe", profile, TP, EP, PP, WORLD,
            [trace.shape[0] * 3], ep_dir, 0, HIDDEN,
            passes=segment["steps"],
        )
        ep_matrices(ep_dir, trace, profile["tokens"], HIDDEN * 2 // TP)
        metrics = run_simai(
            repo_root=REPO,
            workdir=root / "runs" / name,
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
            input_paths={"ep_matrix_dir": ep_dir},
            capabilities={
                "send_lat_unit": "ns",
                "decode_execution": "full_steps",
                "ragged_prefill": False,
                "prefix_cache_mode": cache_mode,
                "request_api": "batch-v1",
            },
            versions=common_versions,
            expected_flows=None,
        )
        if metrics["status"] != "OK":
            return {
                "status": metrics["status"],
                "error": metrics["error"],
                "prefill_metrics": prefill["_metrics_path"],
            }
        decode_ns += int(metrics["total_cycles"] or 0)
        decode_children.append({
            "metrics": metrics["_metrics_path"],
            "steps": segment["steps"],
            "active": segment["active"],
            "total_cycles": metrics["total_cycles"],
        })

    expected_decode = sum(item.decode_tokens for item in shapes)
    executed_decode = sum(
        segment["steps"] * segment["active"]
        for segment in gen.decode_segments(shapes)
    )
    if executed_decode != expected_decode:
        return {
            "status": "TOKEN_MISMATCH",
            "error": "executed=%d expected=%d"
            % (executed_decode, expected_decode),
        }

    padding = sum(int(item.get("padding_tokens") or 0) for item in group)
    return {
        "status": "OK",
        "n": len(group),
        "sum_prompt": sum(int(item["input_toks"]) for item in group),
        "sum_execution_prompt": sum(item.prompt_tokens for item in shapes),
        "sum_decode": expected_decode,
        "sum_cached": sum(item.cached_tokens for item in shapes),
        "padding_tokens": padding,
        "prefill_work_tokens": int(prefill_profile["tokens"]),
        "executed_decode_tokens": executed_decode,
        "prefill_ns": prefill["total_cycles"],
        "decode_ns": decode_ns,
        "service_ns": int(prefill["total_cycles"] or 0) + decode_ns,
        "decode_execution": "full_steps",
        "ragged_prefill": True,
        "prefix_cache_mode": cache_mode,
        "prefill_metrics": prefill["_metrics_path"],
        "decode_metrics": decode_children,
        "wall_seconds": prefill["wall_seconds"] + sum(
            json.loads(Path(item["metrics"]).read_text())["wall_seconds"]
            for item in decode_children
        ),
    }


def load_requests(path):
    requests = []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if line:
                requests.append(json.loads(line))
    return requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True)
    parser.add_argument("--strategy", default="s1", choices=("s1", "s2", "s3"))
    parser.add_argument("--bmax", type=int, default=32)
    parser.add_argument("--rate-scale", type=float, default=0.002)
    parser.add_argument("--limit-slots", type=int, default=3)
    parser.add_argument("--limit-groups", type=int, default=0)
    parser.add_argument("--slot-width", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default=None)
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
    parser.add_argument(
        "--model-config",
        default=str(RES / "configs/model_configs/qwen3-moe-235b-a22b.json"),
    )
    parser.add_argument(
        "--trace",
        default=str(RES / "configs/routing_traces/routing_trace_uniform_b1_seed42.npz"),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    tag = args.tag or (
        "%s_sc%.4f_b%d" % (args.strategy, args.rate_scale, args.bmax)
    )
    if args.smoke:
        tag = (args.tag or "smoke") + "_v2"
    args.out_dir = RES / "runs/request_scheduling/inject_v2" / tag
    run_artifacts.register(args.out_dir, writable=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    by_slot = {}
    for request in load_requests(args.requests):
        by_slot.setdefault(request["slot"], []).append(request)
    slots = sorted(by_slot)[:args.limit_slots]

    config = json.loads(Path(args.model_config).read_text())
    hardware = gen.hardware_block("h20")
    trace = np.load(args.trace)["selection"]

    rows = []
    backlog = 0.0
    group_count = 0
    for slot in slots:
        requests = by_slot[slot]
        keep = max(1, int(round(len(requests) * args.rate_scale)))
        sample = rng.sample(requests, min(keep, len(requests)))
        groups = batches_for_slot(sample, args.strategy, args.bmax)
        slot_ns = 0
        slot_output = 0
        slot_prefill = 0
        for index, group in enumerate(groups):
            if args.limit_groups and group_count >= args.limit_groups:
                break
            group_count += 1
            group_tag = "s%03d_b%03d" % (slot, index)
            result = run_group(
                config, hardware, trace, args, group, group_tag
            )
            result.update({
                "slot": slot,
                "group": index,
                "strategy": args.strategy,
                "tag": group_tag,
            })
            rows.append(result)
            if result["status"] != "OK":
                print("[inject-v2] FAILED %s: %s" % (
                    group_tag, result.get("error"),
                ), flush=True)
                continue
            slot_ns += result["service_ns"]
            slot_output += result["executed_decode_tokens"]
            slot_prefill += result["prefill_work_tokens"]
            print(
                "[inject-v2] %s reqs=%d Pwork=%d D=%d service=%.3fs"
                % (
                    group_tag,
                    result["n"],
                    result["prefill_work_tokens"],
                    result["executed_decode_tokens"],
                    result["service_ns"] / 1e9,
                ),
                flush=True,
            )
            (args.out_dir / "rows.json").write_text(
                json.dumps(rows, indent=1, sort_keys=True) + "\n"
            )
        workload_s = backlog + slot_ns / 1e9
        util = workload_s / args.slot_width if args.slot_width else 0.0
        backlog = max(0.0, workload_s - args.slot_width)
        print("[inject-v2] slot %d util=%.3f backlog=%.3fs" % (
            slot, util, backlog,
        ), flush=True)

    valid = [row for row in rows if row["status"] == "OK"]
    service_ns = sum(row["service_ns"] for row in valid)
    summary = {
        "strategy": args.strategy,
        "bmax": args.bmax,
        "rate_scale": args.rate_scale,
        "slots": len(slots),
        "groups": len(rows),
        "valid_groups": len(valid),
        "mtu": args.mtu,
        "wormhole": False,
        "decode_execution": "full_steps",
        "interpretation": "offline_serialized_batch_service",
        "prefill_work_tokens": sum(
            row["prefill_work_tokens"] for row in valid
        ),
        "logical_input_tokens": sum(row["sum_prompt"] for row in valid),
        "output_tokens_executed": sum(
            row["executed_decode_tokens"] for row in valid
        ),
        "padding_tokens": sum(row["padding_tokens"] for row in valid),
        "service_ns": service_ns,
        "prefill_work_tokens_per_s": (
            sum(row["prefill_work_tokens"] for row in valid)
            / (service_ns / 1e9) if service_ns else None
        ),
        "output_tokens_per_s": (
            sum(row["executed_decode_tokens"] for row in valid)
            / (service_ns / 1e9) if service_ns else None
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    provenance = collect_provenance(
        REPO,
        REPO / "bin" / "SimAI_simulator",
        {
            "requests": args.requests,
            "topology": args.topology,
            "hbf_config": args.hbf_config,
            "model_config": args.model_config,
            "rows": args.out_dir / "rows.json",
            "summary": args.out_dir / "summary.json",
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
            "strategy": args.strategy,
            "children": [
                item
                for row in valid
                for item in (
                    [row.get("prefill_metrics")]
                    + [entry["metrics"] for entry in row.get("decode_metrics", [])]
                )
                if item
            ],
        },
    )
    write_provenance(args.out_dir, provenance)
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    return 0 if len(valid) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))