#!/usr/bin/env python3
"""Tests for the Layer0 vs Layer1 communication report (Fig.11)."""

import tempfile
from pathlib import Path

import layer_comm_report


def _csv(root, rows):
    path = Path(root) / "ncclFlowModel_EndToEnd.csv"
    lines = ["summary block", "", "layer_name,layer_id,total time,fwd exposed comm"]
    lines += rows
    path.write_text("\n".join(lines) + "\n")
    return path


def test_layer_totals_sum_every_op_of_the_layer():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv(tmp, [
            "attention_0,0,1,100",
            "moe_route_0,0,1,40",
            "moe_dispatch_0,0,1,20",
            "moe_expert_0,0,1,20",
            "attention_1,0,1,30",
            "moe_route_1,0,1,10",
            "moe_dispatch_1,0,1,10",
            "moe_expert_1,0,1,10",
            "attention_10,0,1,7",
        ])
        totals = layer_comm_report.read_layer_comm(path)
        assert totals["attention_0"] == 100.0
        report = layer_comm_report.compare_layer0_layer1(totals)
        # 180 us on layer 0 vs 60 us on layer 1: the measured ratio is 3.0, but
        # the report only records it — nothing asserts 3x.
        assert report["layer0"]["comm_us"] == 180.0
        assert report["layer1"]["comm_us"] == 60.0
        assert abs(report["ratio_layer0_over_layer1"] - 3.0) < 1e-9
        assert "no 3x target" in report["note"]
        assert report["layer0"]["ops"]["moe_dispatch_0"] == 20.0
        # Layer 10 must not be folded into layer 1.
        assert "attention_10" not in report["layer1"]["ops"]


def test_missing_layer1_reports_none_instead_of_inventing_a_ratio():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv(tmp, ["attention_0,0,1,100"])
        report = layer_comm_report.compare_layer0_layer1(
            layer_comm_report.read_layer_comm(path)
        )
        assert report["layer0"]["comm_us"] == 100.0
        assert report["layer1"]["comm_us"] is None
        assert report["ratio_layer0_over_layer1"] is None


def test_passes_normalise_per_step_cost():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv(tmp, ["attention_0,0,1,400,", "attention_1,0,1,400"])
        totals = layer_comm_report.read_layer_comm(path, passes=4)
        assert totals["attention_0"] == 100.0
        assert totals["attention_1"] == 100.0


def test_csv_without_layer_table_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "empty.csv"
        path.write_text("a,b\n1,2\n")
        try:
            layer_comm_report.read_layer_comm(path)
        except SystemExit as exc:
            assert "no layer table" in str(exc)
        else:
            raise AssertionError("a CSV without a layer table was accepted")


def main():
    for test in (
        test_layer_totals_sum_every_op_of_the_layer,
        test_missing_layer1_reports_none_instead_of_inventing_a_ratio,
        test_passes_normalise_per_step_cost,
        test_csv_without_layer_table_is_rejected,
    ):
        test()
        print("PASS", test.__name__)
    print("all layer comm report tests passed")


if __name__ == "__main__":
    main()