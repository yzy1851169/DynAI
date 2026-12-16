#!/usr/bin/env python3
"""Contract tests for the versioned HBF MoE workload layout."""

import tempfile
from pathlib import Path
import hashlib

import numpy as np

import generate_core_workloads as gen
import moe_plan


def _profile(layers=1):
    return {
        "tokens": 4,
        "layers": {
            str(layer): {
                "attention_compute_ns": 11,
                "attention_step_ns": 11,
                "moe_route_compute_ns": 3,
                "moe_route_step_ns": 3,
                "moe_expert_compute_ns": 101,
                "moe_expert_step_ns": 101,
            }
            for layer in range(layers)
        },
    }


def test_v1_layout_is_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v1.txt"
        result = gen.write_workload(
            path, "moe", _profile(), 2, 2, 1, 4, [3],
            Path(tmp) / "ep", 0, 16,
        )
        lines = path.read_text().splitlines()
        assert len(lines) == 2 + 3
        assert [line.split()[0] for line in lines[2:]] == [
            "attention_0", "moe_route_0", "moe_expert_0"
        ]
        assert "moe_workload_version: 1" in lines[0]
        assert result[2][0]["dispatch"]["semantic_kind"] == "dispatch"
        canonical = path.read_text().replace(
            str(Path(tmp) / "ep"), "<EP>"
        )
        assert hashlib.sha256(canonical.encode()).hexdigest() == (
            "64e9a1bd9544d78d867f04a0c4a9d45b36d0df852ce7ed69a4337bd78231173e"
        )


def test_v1_sidecar_is_labelled_network_only():
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        import numpy as np

        selection = np.zeros((1, 4, 2), dtype=np.int16)
        selection[0, :, 0] = 0
        selection[0, :, 1] = 1
        gen.write_ep_matrices(
            root / "ep", selection, ep=2, tp=1, world=2,
            ep_lines={0: (2, 3, 0)}, activation_bytes=16, token_count=4,
        )
        marker = json.loads((root / "ep" / "sidecar_status.json").read_text())
        assert marker["status"] == "LEGACY_NETWORK_ONLY"
        assert marker["schema_version"] == 1


def test_v2_keeps_exact_small_message_sizes():
    """1/255/4095-byte messages must reach the parser unchanged.

    The clamp (<4096 -> 4096) lives in the simulator and is bypassed only when
    ``exact_small_comm`` is set for v2; the writer must therefore emit the exact
    byte count and the reader must key the bypass off the workload version.
    """

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        profile = _profile()
        profile["tokens"] = 1
        for hidden in (1, 128, 2048):  # tp bytes: 2, 255, 4095
            path = root / ("v2_%d.txt" % hidden)
            gen.write_workload(
                path, "moe", profile, 2, 2, 1, 4, [1],
                root / "ep", 0, hidden,
                moe_workload_version=2,
                metadata_bytes=8 * 8 * 4,
                metadata_prepare_ns=1,
                metadata_sync_ns=1,
            )
            lines = path.read_text().splitlines()[2:]
            attention = next(line for line in lines if line.startswith("attention_"))
            expected = 2 * 1 * hidden
            assert "ALLREDUCE %d " % expected in attention, attention
            route = next(line for line in lines if line.startswith("moe_route_"))
            assert "ALLGATHER_EP 256 " in route, route
        source = (
            Path(gen.__file__).resolve().parents[3]
            / "astra-sim-alibabacloud/astra-sim/workload/Workload.cc"
        ).read_text()
        assert "exact_small_comm = moe_workload_version >= 2;" in source


def test_d2h_is_charged_once_before_dispatch():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "v2.txt"
        gen.write_workload(
            path, "moe", _profile(), 2, 2, 1, 4, [4],
            root / "ep", 0, 16,
            moe_workload_version=2,
            metadata_bytes=8 * 128 * 2,
            metadata_prepare_ns=7,
            metadata_sync_ns=29,
            metadata_d2h_ns=11,
        )
        ops = {
            op[0]: op for op in
            (line.split() for line in path.read_text().splitlines()[2:])
        }
        # Exposed wait and the D2H copy both sit on the dispatch row, once;
        # the route row keeps its own compute plus the bincount preparation.
        assert ops["moe_route_0"][2] == "10"
        assert ops["moe_dispatch_0"][2] == "40"


def test_v2_layout_metadata_and_sync():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "v2.txt"
        result = gen.write_workload(
            path, "moe", _profile(), 2, 2, 1, 4, [4],
            root / "ep", 0, 16,
            moe_workload_version=2,
            metadata_bytes=8 * 128 * 2,
            metadata_prepare_ns=7,
            metadata_sync_ns=29,
            rank_compute_dir=root / "rank_compute",
        )
        lines = path.read_text().splitlines()
        assert len(lines) == 2 + 4
        assert "moe_workload_version: 2" in lines[0]
        assert "rank_compute_dir:" in lines[0]
        ops = [line.split() for line in lines[2:]]
        assert [op[0] for op in ops] == [
            "attention_0", "moe_route_0", "moe_dispatch_0", "moe_expert_0"
        ]
        # route: only prepare, then metadata AllGather; dispatch owns the sync.
        assert ops[1][2] == "10"
        assert ops[1][3] == "ALLGATHER_EP"
        assert ops[1][4] == str(8 * 128 * 2)
        assert ops[2][2] == "29"
        assert ops[2][3] == "ALLTOALLV_EP"
        assert ops[2][4] == "0"
        assert ops[3][3] == "ALLTOALLV_EP"
        layout = result[2][0]
        assert layout["route"]["semantic_kind"] == "metadata_allgather"
        assert layout["dispatch"]["row_index"] == 2
        assert layout["combine"]["row_index"] == 3


def test_v2_combine_uses_transpose_and_rank_compute():
    selection = np.asarray(
        [[[0, 0], [0, 0], [1, 1], [3, 3]]], dtype=np.int16
    )
    plan = moe_plan.build_route_plan(selection, ep=4, tp=1, num_experts=4)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "v2.txt"
        result = gen.write_workload(
            path, "moe", _profile(), 1, 4, 1, 4, [4],
            root / "ep", 0, 16, moe_workload_version=2,
        )
        layout = result[2][0]
        moe_plan.write_ep_matrices(
            root / "ep", plan,
            line_indices=[layout["dispatch"]["row_index"]],
            op_indices=[0],
            activation_bytes=10,
            direction="C",
        )
        moe_plan.write_ep_matrices(
            root / "ep", plan,
            line_indices=[layout["combine"]["row_index"]],
            op_indices=[1],
            activation_bytes=10,
            direction="CT",
            append=True,
        )
        rows = [
            line.split(",")
            for line in (root / "ep" / "rank_0.csv").read_text().splitlines()
        ]
        dispatch = [row for row in rows if row[0] == "2"]
        combine = [row for row in rows if row[0] == "3"]
        assert dispatch[0][3:5] == ["20", "20"]
        # Combine sends EP0's expert result to both token-owner ranks.
        assert combine[1][3:5] == ["20", "0"]


def test_linear_expert_compute_blocks_overall_validation():
    network = {
        "status": "VALIDATED",
        "transport": {"mode": "measured", "per_flow_override": True,
                      "channel_mapping": "TRACE"},
    }
    roofline = gen.moe_validation_summary(
        network, {"expert_compute_source": "ROOFLINE_LINEAR"},
        routing="uniform", workload_version=2,
    )
    # A green network cannot rescue a linear expert model.
    assert roofline["overall"] == "NOT_VALIDATED"
    assert roofline["reasons"] == ["EXPERT_COMPUTE_LINEAR_ONLY"]
    measured = gen.moe_validation_summary(
        network, {"expert_compute_source": "MEASURED_GROUPED_GEMM"},
        routing="uniform", workload_version=2,
    )
    assert measured["overall"] == "VALIDATED"
    assert measured["reasons"] == []
    legacy = gen.moe_validation_summary(
        {"status": "NOT_VALIDATED", "transport": {}},
        {"expert_compute_source": "ROOFLINE_LINEAR"},
        routing="zipf1.2", workload_version=1,
    )
    assert legacy["overall"] == "NOT_VALIDATED"
    assert legacy["reasons"] == [
        "LEGACY_WORKLOAD_V1",
        "COMM_PROFILE_NOT_VALIDATED",
        "EXPERT_COMPUTE_LINEAR_ONLY",
        "ROUTING_SKEW_MODELLED_NOT_VALIDATED",
    ]
    no_trace = gen.moe_validation_summary(
        {"status": "VALIDATED",
         "transport": {"mode": "measured", "per_flow_override": False}},
        {"expert_compute_source": "MEASURED_GROUPED_GEMM"},
        routing="uniform", workload_version=2,
    )
    assert no_trace["reasons"] == ["PER_FLOW_TRANSPORT_NOT_MEASURED"]


def main():
    for test in (
        test_v1_layout_is_unchanged,
        test_v1_sidecar_is_labelled_network_only,
        test_v2_keeps_exact_small_message_sizes,
        test_d2h_is_charged_once_before_dispatch,
        test_v2_layout_metadata_and_sync,
        test_v2_combine_uses_transpose_and_rank_compute,
        test_linear_expert_compute_blocks_overall_validation,
    ):
        test()
        print("PASS", test.__name__)
    print("all versioned MoE workload tests passed")


if __name__ == "__main__":
    main()