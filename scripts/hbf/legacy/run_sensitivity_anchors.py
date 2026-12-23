#!/usr/bin/env python3
"""Run the P6 sensitivity anchors for the SimAI HBF core matrix.

Each anchor reuses a core matrix workload/config and rewrites only the varied
HBF parameter, so paired comparisons differ in exactly one dimension.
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
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_core_matrix import (  # noqa: E402
    NS3_TOPOLOGY,
    resolve_topology_path,
    load_jsonl,
    parse_end_to_end,
    parse_hbf_stats,
    parse_inference_events,
)
from simai_runner import run_simai  # noqa: E402

import run_artifacts

CONF_KEYS = (
    "capacity_per_stack_bytes",
    "nand_sense_service_time_us",
    "same_bank_sense_interval_us",
    "host_interface_read_bandwidth_Bps",
    "host_channel_read_bandwidth_Bps",
    "gpu_to_hbf_link_bandwidth_Bps",
    "hbm_cache_capacity_bytes_per_gpu",
)


def load_conf(path):
    values = {}
    order = []
    with open(path) as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                order.append((None, line))
                continue
            parts = stripped.split(None, 1)
            key = parts[0]
            values[key] = parts[1] if len(parts) > 1 else ""
            order.append((key, line))
    return values, order


def write_conf(source, target, overrides):
    values, order = load_conf(source)
    with open(target, "w") as stream:
        for key, line in order:
            if key is None:
                stream.write(line)
                continue
            if key in overrides:
                stream.write("%s %s\n" % (key, overrides[key]))
            else:
                stream.write(line)


def conf_mtu(path):
    for line in open(path):
        fields = line.split()
        if len(fields) == 2 and fields[0] == "PACKET_PAYLOAD_SIZE":
            return int(fields[1])
    return 1024


def variants_for(mode, resolved_config):
    base_values, _ = load_conf(resolved_config)
    interface = float(base_values["host_interface_read_bandwidth_Bps"])
    channels = int(base_values["host_channels"])
    host_1_5tb = 1500000000000.0
    host_half = interface * 0.5
    base = [
        ("core", {}),
        ("cap16tib", {"capacity_per_stack_bytes": str(16 * 1024**4)}),
        ("sense-3us", {
            "nand_sense_service_time_us": "3.0",
            "same_bank_sense_interval_us": "3.0",
        }),
        ("sense-2us", {
            "nand_sense_service_time_us": "2.0",
            "same_bank_sense_interval_us": "2.0",
        }),
        ("host-bw-1.5tb", {
            "host_interface_read_bandwidth_Bps": str(int(host_1_5tb)),
            "host_channel_read_bandwidth_Bps": str(int(host_1_5tb // channels)),
        }),
        ("host-bw-0.5x", {
            "host_interface_read_bandwidth_Bps": str(int(host_half)),
            "host_channel_read_bandwidth_Bps": str(int(host_half // channels)),
        }),
        ("link-partition", {"gpu_to_hbf_link_bandwidth_Bps": "187500000000"}),
    ]
    if mode == "HBM_HBF_HYBRID":
        cache = int(103079215104 * 0.75)
        base += [
            ("cache10", {"hbm_cache_capacity_bytes_per_gpu": "%.0f" % (cache * 0.10)}),
            ("cache50", {"hbm_cache_capacity_bytes_per_gpu": "%.0f" % (cache * 0.50)}),
        ]
    return base


def run_one(args, anchor, phase, variant, overrides, workdir):
    metrics_path = os.path.join(workdir, "metrics.json")
    if args.resume and os.path.exists(metrics_path):
        with open(metrics_path) as stream:
            if json.load(stream).get("status") == "OK":
                return "skipped", anchor["run_id"], variant
    config_dir = os.path.join(
        args.repo_root, args.results_dir, "configs", "sensitivity_anchors",
        anchor["run_id"], phase,
    )
    os.makedirs(config_dir, exist_ok=True)
    conf_path = os.path.join(config_dir, variant + ".conf")
    write_conf(anchor["resolved_config"], conf_path, overrides)
    workload = anchor["workload_templates"][phase]
    results_dir = os.path.join(args.repo_root, args.results_dir)
    topology_path = resolve_topology_path(
        args.repo_root, results_dir, anchor["topology"]
    )
    run_id = "%s_%s_%s" % (anchor["run_id"], phase, variant)
    result = run_simai(
        repo_root=args.repo_root,
        workdir=workdir,
        workload=workload,
        topology=topology_path,
        ns3_conf_template=args.conf_template,
        hbf_config=conf_path,
        run_id=run_id,
        phase=phase,
        mtu=conf_mtu(args.conf_template),
        contention=False,
        wormhole=True,
        timeout=args.timeout,
        simulator=args.simulator,
        threads=args.threads,
        capabilities={
            "send_lat_unit": "ns",
            "global_finish": True,
            "experiment": "hbf_sensitivity_anchor",
        },
        versions={
            "metrics_schema": "surrogate-v1",
            "variant": variant,
        },
        expected_flows=None,
    )
    with open(metrics_path) as stream:
        metrics = json.load(stream)
    metrics.update({
        "anchor": anchor["run_id"],
        "variant": variant,
        "phase": phase,
        "overrides": overrides,
        "topology": anchor["topology"],
        "memory_mode": anchor["memory_mode"],
        "model_family": anchor["model_family"],
        "batch": anchor["batch"],
        "phase_ms": (
            metrics["total_cycles"] / 1e6
            if metrics.get("total_cycles") else None
        ),
        "e2e_csv": parse_end_to_end(
            os.path.join(workdir, "ncclFlowModel_EndToEnd.csv")
        ),
        "hbf": parse_hbf_stats(os.path.join(workdir, "hbf_stats.csv")),
        "inference": parse_inference_events(
            os.path.join(workdir, "inference_metrics.csv")
        ),
    })
    with open(metrics_path, "w") as stream:
        json.dump(metrics, stream, indent=1, sort_keys=True)
    return result["status"], anchor["run_id"], variant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.getcwd())
    parser.add_argument("--results-dir", default="results/hbf")
    parser.add_argument("--topologies", default="A1_B1")
    parser.add_argument("--modes", default="HBF_ONLY,HBM_HBF_HYBRID")
    parser.add_argument("--variants", default="")
    parser.add_argument("--phases", default="prefill,decode")
    parser.add_argument("--families", default="dense,moe")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.repo_root = os.path.abspath(args.repo_root)
    results_dir = os.path.join(args.repo_root, args.results_dir)
    args.conf_template = os.path.join(results_dir, "configs", "SimAI_micro.conf")
    args.simulator = os.path.join(args.repo_root, "bin", "SimAI_simulator")
    args.work_root = os.path.join(results_dir, "runs/sensitivity/anchors")

    topologies = set(item.strip() for item in args.topologies.split(",") if item)
    modes = set(item.strip() for item in args.modes.split(",") if item)
    families = set(item.strip() for item in args.families.split(",") if item)
    wanted = set(item.strip() for item in args.variants.split(",") if item)
    phases = tuple(item.strip() for item in args.phases.split(",") if item)

    core_rows = load_jsonl(os.path.join(results_dir, "configs/manifests", "core_162.jsonl"))
    anchors = []
    for row in core_rows:
        if row["workload"]["batch"] != 16:
            continue
        if row["topology"] not in topologies:
            continue
        if row["memory"]["mode"] not in modes:
            continue
        if row["model_family"] not in families:
            continue
        if row["routing"]["type"] == "zipf" and row["model_family"] != "moe":
            continue
        workload_root = os.path.join(
            results_dir,
            "configs",
            "workloads",
            "core",
            row["topology"],
            row["model_family"],
            row["model"],
            "b16",
            row["routing"]["type"] if row["model_family"] == "moe" else "none",
        )
        anchors.append(
            {
                "run_id": row["run_id"],
                "topology": row["topology"],
                "memory_mode": row["memory"]["mode"],
                "model_family": row["model_family"],
                "batch": 16,
                "resolved_config": row["resolved_config"],
                "workload_templates": {
                    "prefill": os.path.join(workload_root, "prefill.txt"),
                    "decode": os.path.join(workload_root, "decode.txt"),
                },
            }
        )
    if not anchors:
        print("no anchors matched the requested filters")
        return 1

    tasks = []
    for anchor in anchors:
        for variant, overrides in variants_for(
            anchor["memory_mode"], anchor["resolved_config"]
        ):
            if wanted and variant not in wanted:
                continue
            for phase in phases:
                workdir = os.path.join(
                    args.work_root, anchor["run_id"], variant, phase
                )
                tasks.append((anchor, phase, variant, overrides, workdir))

    print("anchors: %d, phase runs: %d" % (len(anchors), len(tasks)), flush=True)
    counts = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_one, args, anchor, phase, variant, overrides, workdir)
            for anchor, phase, variant, overrides, workdir in tasks
        ]
        for future in futures:
            status, anchor_id, variant = future.result()
            counts[status] = counts.get(status, 0) + 1
            print("%-8s %s %s" % (status, anchor_id, variant), flush=True)

    summary = os.path.join(results_dir, "runs/sensitivity/summary", "sensitivity_anchors.jsonl")
    run_artifacts.register(summary, writable=True)
    os.makedirs(os.path.dirname(summary), exist_ok=True)
    merged = {}
    if os.path.exists(summary):
        with open(summary) as stream:
            for line in stream:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    merged[(entry["anchor"], entry["variant"])] = entry
    with open(summary, "w") as stream:
        for anchor in anchors:
            for variant, overrides in variants_for(
                anchor["memory_mode"], anchor["resolved_config"]
            ):
                if wanted and variant not in wanted:
                    continue
                key = (anchor["run_id"], variant)
                entry = merged.get(
                    key,
                    {
                        "anchor": anchor["run_id"],
                        "variant": variant,
                        "overrides": overrides,
                        "phases": {},
                    },
                )
                entry["overrides"] = overrides
                for phase in phases:
                    path = os.path.join(
                        args.work_root, anchor["run_id"], variant, phase, "metrics.json"
                    )
                    if os.path.exists(path):
                        with open(path) as metrics_stream:
                            metrics = json.load(metrics_stream)
                        entry["phases"][phase] = {
                            "status": metrics["status"],
                            "phase_ms": metrics["phase_ms"],
                            "inference": metrics.get("inference"),
                            "hbf_host_read_bytes": metrics.get("hbf", {}).get(
                                "host_read_bytes"
                            ),
                            "hbf_nand_sensed_bytes": metrics.get("hbf", {}).get(
                                "nand_sensed_bytes"
                            ),
                            "weight_wait_ns": metrics.get("hbf", {}).get(
                                "weight_wait_ns"
                            ),
                            "cache_hit_commands": metrics.get("hbf", {}).get(
                                "cache_hit_commands"
                            ),
                            "cache_miss_commands": metrics.get("hbf", {}).get(
                                "cache_miss_commands"
                            ),
                            "host_interface_utilization": metrics.get("hbf", {}).get(
                                "host_interface_utilization"
                            ),
                            "nand_sense_utilization": metrics.get("hbf", {}).get(
                                "nand_sense_utilization"
                            ),
                            "read_latency_p50_ns": metrics.get("hbf", {}).get(
                                "read_latency_p50_ns"
                            ),
                        }
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
    # Keep entries for anchors that were not part of this filtered invocation.
    written = set()
    with open(summary) as stream:
        for line in stream:
            if line.strip():
                entry = json.loads(line)
                written.add((entry["anchor"], entry["variant"]))
    with open(summary, "a") as stream:
        for key, entry in sorted(merged.items()):
            if key in written:
                continue
            if wanted and entry["variant"] not in wanted:
                continue
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))
