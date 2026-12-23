#!/usr/bin/env python3
"""Verify v2 dataflow uses real touched experts and a dispatch node."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
HBF = ROOT / "scripts" / "hbf"
if str(HBF) not in sys.path:
    sys.path.insert(0, str(HBF))

from legacy import generate_dataflow as df


def test_v2_route_inputs():
    blocks = [
        {"layer": 0, "expert": None, "block_id": 0, "bytes": 100},
    ]
    for expert in range(4):
        blocks.append({
            "layer": 0, "expert": expert,
            "block_id": expert + 10, "bytes": 50,
        })
    row = {
        "model_family": "moe",
        "workload": {"batch": 1},
        "parallel": {"tp": 1},
    }
    config = {
        "hidden_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 1,
    }
    profile = {
        "request_shapes": [{"prompt_tokens": 4}],
        "effective_tokens": 4,
        "kv_bytes_per_layer": 128,
        "new_kv_bytes_per_layer": 128,
        "layers": {
            "0": {
                "attention_compute_ns": 11,
                "moe_route_compute_ns": 3,
                "moe_expert_compute_ns": 100,
            }
        },
    }
    tensors, ops = df.build_rank_plan(
        row, config, blocks, [0], "prefill", profile=profile,
        touched_by_layer={0: (3,)}, metadata_sync_ns=29,
        include_dispatch=True,
    )
    ids = [op["id"] for op in ops]
    assert ids == [
        "attention_0", "moe_route_0", "moe_dispatch_0", "moe_expert_0"
    ]
    expert = ops[-1]
    expert_inputs = [tensor for tensor in expert["inputs"] if ".b" in tensor]
    assert expert_inputs == ["w.l0.b13"]
    assert expert["deps"] == ["moe_dispatch_0"]
    assert ops[2]["compute_ns"] == 29

    by_id = {tensor["id"]: tensor for tensor in tensors}
    assert by_id["w.l0.b13"]["bytes"] == 50
    assert "w.l0.b10" not in by_id


def test_v1_keeps_three_ops():
    blocks = [
        {"layer": 0, "expert": None, "block_id": 0, "bytes": 100},
        {"layer": 0, "expert": 0, "block_id": 10, "bytes": 50},
    ]
    row = {
        "model_family": "moe",
        "workload": {"batch": 1},
        "parallel": {"tp": 1},
    }
    config = {
        "hidden_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 1,
    }
    profile = {
        "request_shapes": [{"prompt_tokens": 4}],
        "effective_tokens": 4,
        "kv_bytes_per_layer": 128,
        "new_kv_bytes_per_layer": 128,
        "layers": {
            "0": {
                "attention_compute_ns": 11,
                "moe_route_compute_ns": 3,
                "moe_expert_compute_ns": 100,
            }
        },
    }
    _, ops = df.build_rank_plan(
        row, config, blocks, [0], "prefill", profile=profile,
        include_dispatch=False,
    )
    assert [op["id"] for op in ops] == [
        "attention_0", "moe_route_0", "moe_expert_0"
    ]
    assert ops[-1]["deps"] == ["moe_route_0"]


def main():
    test_v2_route_inputs()
    print("PASS test_v2_route_inputs")
    test_v1_keeps_three_ops()
    print("PASS test_v1_keeps_three_ops")
    print("all dataflow route tests passed")


if __name__ == "__main__":
    main()