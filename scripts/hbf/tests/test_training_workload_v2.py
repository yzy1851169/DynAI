#!/usr/bin/env python3
"""End-to-end contract test for a generated v2 training workload."""

import sys
import json
import hashlib
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AICB = ROOT / "aicb"
HBF = ROOT / "scripts" / "hbf"
for path in (AICB, HBF):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import moe_plan
from workload_generator import SimAI_training_workload_generator as training


def _plan(tokens=8, layers=2):
    rng = np.random.default_rng(7)
    selection = rng.integers(0, 4, size=(layers, tokens, 2), dtype=np.int16)
    return moe_plan.build_route_plan(
        selection, ep=4, tp=1, world=4, num_experts=4
    )


def test_generated_training_workload():
    plan = _plan()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root / "route", plan)
        args = Namespace(
            moe_enable=True,
            expert_model_parallel_size=4,
            num_experts=4,
            moe_router_topk=2,
            moe_workload_version=2,
            moe_route_plan=str(root / "route"),
            moe_ep_dir=str(root / "fwd"),
            moe_ep_bwd_dir=str(root / "bwd"),
            moe_rank_compute_dir=str(root / "compute"),
            moe_timing_profile=None,
            moe_profile_mode="off",
            moe_forward_dispatch_scale=1.0,
            moe_backward_dispatch_scale=1.0,
            frame="Megatron",
            tensor_model_parallel_size=1,
            world_size=4,
            micro_batch=2,
            seq_length=4,
            hidden_size=8,
            num_layers=2,
            pipeline_model_parallel=1,
            enable_sequence_parallel=False,
        )
        work = training.SIMAI_workload.__new__(training.SIMAI_workload)
        work.args = args
        work.model = None
        work.compute_cache = None
        work.workload = []
        work.seq_len = 4
        work.tp = 1
        work.mbs = 2
        work.expert_model_parallel_size = 4
        work.num_experts = 4
        work.topk = 2
        work.ga_num = 1
        work.moe_artifacts = (
            training.moe_training_artifacts.MoeTrainingArtifacts(
                plan,
                ep_matrix_dir=root / "fwd",
                ep_matrix_bwd_dir=root / "bwd",
                rank_compute_dir=root / "compute",
                forward_dispatch_bytes=16,
                backward_dispatch_bytes=16,
            )
        )
        work.moe_metadata_bytes = 8 * 4 * 4
        work.moe_metadata_prepare_ns = 7
        work.moe_metadata_sync_ns = 29
        work.moe_metadata_d2h_ns = 0
        work.moe_comm_profile_path = None
        work.moe_layer_cursor = 0
        work._append_v2_moe_layer("moe_a", 100, 50, 16, "NONE", 0)
        work._append_v2_moe_layer("moe_b", 120, 60, 16, "NONE", 0)

        path = root / "training"
        work.dump_file(str(path))
        text = path.with_suffix(".txt").read_text().splitlines()
        header = text[0]
        assert "moe_workload_version: 2" in header
        assert "ep_matrix_bwd_dir:" in header
        assert "rank_compute_dir:" in header
        assert "moe_comm_profile:" not in header
        assert int(text[1]) == 12
        names = [line.split()[0] for line in text[2:]]
        assert names[:6] == [
            "moe_a", "moe_a", "moe_a", "moe_a", "moe_a", "moe_a"
        ]
        dispatch = text[3].split()
        assert dispatch[2] == "29"
        assert dispatch[3] == "ALLTOALLV_EP"
        metadata = text[2].split()
        assert metadata[2] == "7"
        assert metadata[3] == "ALLGATHER_EP"
        assert metadata[4] == str(8 * 4 * 4)

        assert (root / "fwd" / "rank_0.csv").is_file()
        assert (root / "bwd" / "rank_0.csv").is_file()
        manifest_path = path.with_suffix(".moe_workload_v2.json")
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["schema"] == "moe-workload/v2"
        assert manifest["phase"] == "TRAIN"
        assert manifest["ep_within_dp"] is True
        assert manifest["parallel"] == {
            "world": 4, "tp": 1, "ep": 4, "pp": 1, "dp": 4,
        }
        assert len(manifest["rank_binding"]) == 4
        assert [item["ep_rank"] for item in manifest["rank_binding"]] == [
            0, 1, 2, 3
        ]
        assert len(manifest["ops"]) == 2
        assert manifest["ops"][0]["dispatch"]["row_index"] == 1
        assert manifest["workload"]["sha256"] == hashlib.sha256(
            path.with_suffix(".txt").read_bytes()
        ).hexdigest()
        assert manifest["route_plan"]["sha256"] is not None
        assert manifest["rank_compute"]["sha256"] is not None
        compute = moe_plan.load_rank_compute(
            root / "compute" / "rank_0.compute.csv"
        )
        assert any(key[2] == "INPUT_GRADIENT" for key in compute)
        assert any(key[2] == "FORWARD" for key in compute)


def main():
    test_generated_training_workload()
    print("PASS test_generated_training_workload")
    print("all training workload v2 tests passed")


if __name__ == "__main__":
    main()