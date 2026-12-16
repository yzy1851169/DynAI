#!/usr/bin/env python3
"""Tests for the per-rank routing report and the metrics aggregator."""

import csv
import tempfile
from pathlib import Path

import numpy as np

import moe_execution_report
import moe_plan
import moe_rank_report


def _plan():
    selection = np.asarray([[[0], [1], [0], [1]]], dtype=np.int16)
    return moe_plan.build_route_plan(
        selection, ep=2, tp=2, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=1, compute_padding="capacity"
        ),
    )


def test_rank_routing_report_conserves_and_reports_shapes():
    plan = _plan()
    rows = moe_rank_report.rank_rows(plan)
    assert len(rows) == plan.ep
    layer = plan.layer(0)
    assert sum(row["accepted"] for row in rows) == layer.accepted
    assert sum(row["padded"] for row in rows) == sum(
        layer.padding_tokens_for_rank(ep, 1) for ep in range(plan.ep)
    )
    assert all(row["gemm_tokens"] == row["accepted"] + row["padded"]
               for row in rows)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = moe_rank_report.write_rank_report(
            root, plan, hidden=16, intermediate=8,
            dispatch_bytes_per_slot=4, combine_bytes_per_slot=4,
        )
        assert path.exists()
        lines = path.read_text().splitlines()
        assert len(lines) == 1 + len(rows)
        header = lines[0].split(",")
        assert header[12] == "n_dim" and header[13] == "k_dim"
        first = dict(zip(header, lines[1].split(",")))
        # N = 2*intermediate/TP, K = hidden/TP
        assert int(first["n_dim"]) == 8
        assert int(first["k_dim"]) == 8


def test_execution_report_percentiles_and_rank_load():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        metrics = root / "moe_execution_metrics.csv"
        header = (
            "rank,node,kind,layer,phase,chunk,epoch,status,ready_tick,"
            "start_tick,tick_ns,duration_ns,wait_ns,hold_wait_ns,"
            "sm_demand,priority,send_bytes,recv_bytes,hold_deps,"
            "priority_waits,memory_wait_ns\n"
        )
        rows = []
        for node, duration, wait in ((0, 10, 0), (1, 20, 5), (2, 30, 1)):
            rows.append(
                f"0,{node},GPU_PERMUTE,0,FORWARD,0,0,DONE,0,0,"
                f"{duration},{duration},{wait},0,0,1,0,0,-\n"
            )
        # START rows must be ignored by the aggregator.
        rows.append(
            "0,3,GPU_PERMUTE,0,FORWARD,0,0,START,0,0,0,0,0,0,0,1,0,0,-\n"
        )
        rows.append(
            "1,0,COMM_DISPATCH,0,FORWARD,0,0,DONE,0,0,40,0,2,0,0,0,"
            "64,0,-\n"
        )
        metrics.write_text(header + "".join(rows))
        rank_path, kind_path, count = moe_execution_report.write_reports(
            metrics, root
        )
        assert count == 4
        with rank_path.open() as stream:
            summary = {
                row["rank"]: row for row in csv.DictReader(stream)
            }
        assert int(summary["0"]["nodes"]) == 3
        assert int(summary["0"]["busy_ns"]) == 60
        assert int(summary["0"]["p50_duration_ns"]) == 20
        assert int(summary["0"]["p99_duration_ns"]) == 30
        assert int(summary["0"]["p95_wait_ns"]) == 5
        assert int(summary["0"]["finish_tick"]) == 30
        with kind_path.open() as stream:
            kinds = list(csv.DictReader(stream))
        dispatch = [
            row for row in kinds if row["kind"] == "COMM_DISPATCH"
        ]
        assert len(dispatch) == 1
        assert int(dispatch[0]["send_bytes"]) == 64
        assert int(dispatch[0]["priority_waits"]) == 0
        assert int(dispatch[0]["memory_wait_ns"]) == 0


def main():
    tests = (
        test_rank_routing_report_conserves_and_reports_shapes,
        test_execution_report_percentiles_and_rank_load,
    )
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("all MoE reporting tests passed")


if __name__ == "__main__":
    main()
