#!/usr/bin/env python3
"""Summarise ``moe_execution_metrics.csv`` into per-rank and per-kind stats.

The scheduler emits one START and one DONE row per node.  DONE rows carry the
authoritative duration, ready/start ticks and the hold wait, so latency
percentiles are computed from them only.  ``wait_ns`` is resource admission
delay (host/copy/SM/chunk window); ``hold_wait_ns`` is the extra time a
blocking Host sync spent beyond its minimum residency.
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
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

PERCENTILES = (50, 95, 99)


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(
        (len(ordered) - 1) * fraction
    ))))
    return int(ordered[index])


def _read_done_rows(path: Path) -> List[Dict[str, int]]:
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("status") != "DONE":
                continue
            rows.append({
                "rank": int(row["rank"]),
                "kind": row["kind"],
                "layer": int(row["layer"]),
                "chunk": int(row["chunk"]),
                "epoch": int(row.get("epoch", 0) or 0),
                "duration_ns": int(row.get("duration_ns", 0) or 0),
                "wait_ns": int(row.get("wait_ns", 0) or 0),
                "hold_wait_ns": int(row.get("hold_wait_ns", 0) or 0),
                "send_bytes": int(row.get("send_bytes", 0) or 0),
                "recv_bytes": int(row.get("recv_bytes", 0) or 0),
                "tick_ns": int(row.get("tick_ns", 0) or 0),
                "start_tick": int(row.get("start_tick", 0) or 0),
                "priority_waits": int(row.get("priority_waits", 0) or 0),
                "memory_wait_ns": int(row.get("memory_wait_ns", 0) or 0),
            })
    return rows


def _summary(rows: Sequence[Dict[str, int]]) -> Dict[str, int]:
    durations = [row["duration_ns"] for row in rows]
    waits = [row["wait_ns"] for row in rows]
    result = {
        "nodes": len(rows),
        "busy_ns": sum(durations),
        "hold_wait_ns": sum(row["hold_wait_ns"] for row in rows),
        "priority_waits": sum(row["priority_waits"] for row in rows),
        "memory_wait_ns": sum(row["memory_wait_ns"] for row in rows),
        "send_bytes": sum(row["send_bytes"] for row in rows),
        "recv_bytes": sum(row["recv_bytes"] for row in rows),
        "finish_tick": max((row["tick_ns"] for row in rows), default=0),
    }
    for percentile in PERCENTILES:
        result[f"p{percentile}_duration_ns"] = _percentile(
            durations, percentile / 100.0
        )
        result[f"p{percentile}_wait_ns"] = _percentile(
            waits, percentile / 100.0
        )
    return result


def summarise(path: Path) -> tuple:
    rows = _read_done_rows(path)
    by_rank: Dict[int, List[Dict[str, int]]] = defaultdict(list)
    by_rank_kind: Dict[tuple, List[Dict[str, int]]] = defaultdict(list)
    for row in rows:
        by_rank[row["rank"]].append(row)
        by_rank_kind[(row["rank"], row["kind"])].append(row)
    return rows, by_rank, by_rank_kind


def write_reports(metrics: Path, output_dir: Path) -> tuple:
    rows, by_rank, by_rank_kind = summarise(metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = (
        "nodes", "busy_ns", "hold_wait_ns", "priority_waits",
        "memory_wait_ns", "send_bytes", "recv_bytes", "finish_tick",
        "p50_duration_ns", "p95_duration_ns", "p99_duration_ns",
        "p50_wait_ns", "p95_wait_ns", "p99_wait_ns",
    )
    rank_path = output_dir / "moe_rank_load.csv"
    with rank_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank",) + columns)
        for rank in sorted(by_rank):
            summary = _summary(by_rank[rank])
            writer.writerow((rank,) + tuple(summary[key] for key in columns))
    kind_path = output_dir / "moe_kind_summary.csv"
    with kind_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "kind") + columns)
        for key in sorted(by_rank_kind):
            summary = _summary(by_rank_kind[key])
            writer.writerow(
                (key[0], key[1]) + tuple(summary[item] for item in columns)
            )
    return rank_path, kind_path, len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        default=os.environ.get(
            "SIMAI_MOE_GRAPH_STATS", "moe_execution_metrics.csv"
        ),
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    metrics = Path(args.metrics)
    if not metrics.exists():
        raise SystemExit(f"metrics file not found: {metrics}")
    output_dir = Path(args.output_dir) if args.output_dir else metrics.parent
    rank_path, kind_path, count = write_reports(metrics, output_dir)
    print(
        f"summarised {count} nodes -> {rank_path} {kind_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
