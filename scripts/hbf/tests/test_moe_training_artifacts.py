#!/usr/bin/env python3
"""Tests for training-side MoE route artifacts."""

import sys
import tempfile
from pathlib import Path

import numpy as np

AICB = Path(__file__).resolve().parents[3] / "aicb"
if str(AICB) not in sys.path:
    sys.path.insert(0, str(AICB))

import moe_plan
from workload_generator import moe_training_artifacts as artifacts


def _plan():
    selection = np.asarray(
        [[[0, 0], [0, 0], [1, 1], [3, 3]]], dtype=np.int16
    )
    return moe_plan.build_route_plan(selection, ep=4, tp=1, num_experts=4)


def test_training_directions_and_compute():
    plan = _plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        writer = artifacts.MoeTrainingArtifacts(
            plan,
            ep_matrix_dir=root / "fwd",
            ep_matrix_bwd_dir=root / "bwd",
            rank_compute_dir=root / "compute",
            forward_dispatch_bytes=10,
            backward_dispatch_bytes=5,
        )
        writer.add_layer(
            layer_index=0,
            dispatch_row=4,
            expert_row=8,
            combine_row=9,
            forward_expert_ns=100,
            backward_expert_ns=50,
        )
        writer.finalize()

        fwd = (root / "fwd" / "rank_0.csv").read_text().splitlines()
        bwd = (root / "bwd" / "rank_0.csv").read_text().splitlines()
        assert [row.split(",")[0] for row in fwd] == ["4"] * 4 + ["9"] * 4
        assert [row.split(",")[0] for row in bwd] == ["4"] * 4 + ["9"] * 4
        # Forward Dispatch: EP0 sends 20 to itself. Combine transposes that
        # into 20 towards the second token-owner rank.
        assert fwd[0].split(",")[3:5] == ["20", "20"]
        assert fwd[5].split(",")[3:5] == ["20", "0"]
        # Backward swaps the roles: Dispatch is C^T, Combine is C.
        assert bwd[0].split(",")[3:5] == ["10", "10"]
        assert bwd[5].split(",")[3:5] == ["0", "10"]

        compute = moe_plan.load_rank_compute(
            root / "compute" / "rank_0.compute.csv"
        )
        # EP0 receives 4 of the balanced 2 assignments -> 2x service time.
        assert compute[(0, 8, "FORWARD")] == 200
        assert compute[(0, 8, "INPUT_GRADIENT")] == 100
        compute = moe_plan.load_rank_compute(
            root / "compute" / "rank_2.compute.csv"
        )
        assert compute[(0, 8, "FORWARD")] == 1


def test_plan_shape_validation():
    plan = _plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root, plan)
        loaded = artifacts.load_training_plan(
            root, tokens=4, ep=4, tp=1, world=4, num_experts=4
        )
        assert loaded.tokens == 4
        try:
            artifacts.load_training_plan(
                root, tokens=8, ep=4, tp=1, world=4, num_experts=4
            )
        except artifacts.TrainingPlanError as exc:
            assert "tokens" in str(exc)
        else:
            raise AssertionError("token mismatch was accepted")


def main():
    for test in (
        test_training_directions_and_compute,
        test_plan_shape_validation,
    ):
        test()
        print("PASS", test.__name__)
    print("all training MoE artifact tests passed")


if __name__ == "__main__":
    main()