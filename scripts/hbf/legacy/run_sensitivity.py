#!/usr/bin/env python3
"""Run the single-node A1 MoE hybrid HBF sensitivity canaries."""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import csv
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gpu_stack_model as stack_model  # noqa: E402
from simai_runner import run_simai  # noqa: E402

import run_artifacts

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "hbf"
BASE_CONFIG = stack_model.resolved_config_path(
    OUT, "A1_B1", "moe", "HBM_HBF_HYBRID", batch=1, routing="uniform"
)
WORKLOAD = OUT / "configs/workloads/qwen3_moe_native_demo.txt"
NS3_CONF = OUT / "configs/SimAI_micro.conf"
TOPOLOGY = OUT / "configs/topologies/A1_B1/network.txt"


def config_values(path: Path) -> dict:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, _, value = line.partition(" ")
        values[key] = value.strip()
    return values


def variant_config(name: str, overrides: dict) -> Path:
    text = BASE_CONFIG.read_text(encoding="utf-8")
    for key, value in overrides.items():
        pattern = re.compile(r"^%s\s+.*$" % re.escape(key), re.MULTILINE)
        if not pattern.search(text):
            raise RuntimeError(f"missing config key {key!r} for {name}")
        text = pattern.sub("%s %s" % (key, value), text, count=1)
    path = OUT / "configs/sensitivity" / f"{name}.conf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def resolved_model_version(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# model_version "):
            return line.split()[-1].strip()
    return None


def ns3_mtu(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == "PACKET_PAYLOAD_SIZE":
            return int(fields[1])
    raise RuntimeError("missing PACKET_PAYLOAD_SIZE in %s" % path)


def run_case(case: str, config: Path) -> dict:
    run_dir = OUT / "runs/sensitivity/sensitivity" / case
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = run_dir / "hbf_stats.csv"
    log = run_dir / "simulator.log"
    if stats.exists():
        stats.unlink()
    metrics = run_simai(
        repo_root=ROOT,
        workdir=run_dir,
        workload=WORKLOAD,
        topology=TOPOLOGY,
        ns3_conf_template=NS3_CONF,
        hbf_config=config,
        run_id=f"sensitivity-{case}",
        phase="sensitivity",
        mtu=ns3_mtu(NS3_CONF),
        contention=False,
        wormhole=True,
        timeout=86400,
        extra_env={"AS_SEND_LAT": 6, "AS_NVLS_ENABLE": 1},
        capabilities={
            "send_lat_unit": "ns",
            "global_finish": True,
            "experiment": "hbf_sensitivity_canary",
        },
        versions={
            "metrics_schema": "surrogate-v1",
            "hbf_model_version": resolved_model_version(config),
        },
        expected_flows=None,
    )
    if metrics["status"] != "OK":
        raise RuntimeError(
            "sensitivity case %s failed: %s (%s)"
            % (case, metrics["status"], metrics.get("error"))
        )
    end_to_end = run_dir / "ncclFlowModel_EndToEnd.csv"
    lines = [line for line in end_to_end.read_text().splitlines() if line.strip()]
    total_time_us = float(lines[-1].split(",")[-1])
    row = {
        "case": case,
        "total_time_us": total_time_us,
        "config": str(config),
        "log": str(log),
        "metrics": metrics["_metrics_path"],
        "fct_rows": metrics["fct_rows"],
        "flows_created": metrics["flows_created"],
        "flows_completed": metrics["flows_completed"],
    }
    if stats.exists():
        with stats.open() as stream:
            rows = list(csv.DictReader(stream))
        rank0 = next(
            (item for item in rows if item["row_type"] == "rank" and item["rank"] == "0"),
            {},
        )
        row.update(
            {
                "hbf_host_read_bytes": rank0.get("host_read_bytes", ""),
                "hbf_nand_sensed_bytes": rank0.get("nand_sensed_bytes", ""),
                "weight_wait_ns": rank0.get("weight_wait_ns", ""),
                "late_prefetch_bytes": rank0.get("late_prefetch_bytes", ""),
                "cache_hit_bytes": rank0.get("cache_hit_bytes", ""),
            }
        )
    else:
        row.update(
            {
                "hbf_host_read_bytes": 0,
                "hbf_nand_sensed_bytes": 0,
                "weight_wait_ns": 0,
                "late_prefetch_bytes": 0,
                "cache_hit_bytes": 0,
            }
        )
    return row


def main() -> int:
    base = config_values(BASE_CONFIG)
    cache_bytes = int(base["hbm_cache_capacity_bytes_per_gpu"])
    capacity_bytes = int(base["capacity_per_stack_bytes"])
    channels = int(base["host_channels"])
    cases = [
        ("core_2us_cache25_host1x", BASE_CONFIG),
        (
            "sense_1us",
            variant_config(
                "sense_1us",
                {
                    "nand_sense_service_time_us": "1.0",
                    "same_bank_sense_interval_us": "1.0",
                },
            ),
        ),
        (
            "sense_2us",
            variant_config(
                "sense_2us",
                {
                    "nand_sense_service_time_us": "2.0",
                    "same_bank_sense_interval_us": "2.0",
                },
            ),
        ),
        (
            "cache_10pct",
            variant_config(
                "cache_10pct",
                {"hbm_cache_capacity_bytes_per_gpu": str(int(cache_bytes * 0.4))},
            ),
        ),
        (
            "cache_50pct",
            variant_config(
                "cache_50pct",
                {"hbm_cache_capacity_bytes_per_gpu": str(int(cache_bytes * 2.0))},
            ),
        ),
        (
            "capacity_16tib",
            variant_config(
                "capacity_16tib",
                {"capacity_per_stack_bytes": str(16 * 1024**4)},
            ),
        ),
        (
            "capacity_2x",
            variant_config(
                "capacity_2x",
                {"capacity_per_stack_bytes": str(capacity_bytes * 2)},
            ),
        ),
        (
            "hostbw_1.5tb",
            variant_config(
                "hostbw_1.5tb",
                {
                    "host_interface_read_bandwidth_Bps": "1500000000000",
                    "host_channel_read_bandwidth_Bps": str(
                        int(1500000000000 // channels)
                    ),
                },
            ),
        ),
        (
            "linkpart_187.5GBps",
            variant_config(
                "linkpart_187.5GBps",
                {"gpu_to_hbf_link_bandwidth_Bps": "187500000000"},
            ),
        ),
    ]
    rows = []
    for case, config in cases:
        print("running", case)
        rows.append(run_case(case, config))
    summary = OUT / "runs/sensitivity/summary/sensitivity_summary.csv"
    run_artifacts.register(summary, writable=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    manifest = OUT / "configs/manifests" / "sensitivity.jsonl"
    model_version = resolved_model_version(BASE_CONFIG)
    with manifest.open("w", encoding="utf-8") as stream:
        for row in rows:
            record = {
                "run_id": f"sensitivity-{row['case']}",
                "schema_version": "1.1"
                if model_version == "spec-v1.1-stack" else "1.0",
                "stack_model_version": 1
                if model_version == "spec-v1.1-stack" else None,
                "hbf_model_version": model_version,
                "nominal_core": False,
                "lifecycle": "SUCCEEDED",
                "feasibility": "FEASIBLE",
                "support": "SUPPORTED_FOR_SYNTHETIC_INTEGRATION_ONLY",
                "reason_codes": ["COMPUTE_PROFILE_MISSING"],
                "resolved_config": row["config"],
                "raw_end_to_end": str(
                    OUT / "runs/sensitivity/sensitivity" / row["case"]
                    / "ncclFlowModel_EndToEnd.csv"
                ),
                "log": row["log"],
                "total_time_us": row["total_time_us"],
                "hbf_host_read_bytes": row["hbf_host_read_bytes"],
                "hbf_nand_sensed_bytes": row["hbf_nand_sensed_bytes"],
                "weight_wait_ns": row["weight_wait_ns"],
                "late_prefetch_bytes": row["late_prefetch_bytes"],
                "cache_hit_bytes": row["cache_hit_bytes"],
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print("wrote", summary)
    print("wrote", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))
