#!/usr/bin/env python3
"""Calibrate local MoE device kernels and grouped-GEMM shapes.

This is a fit-data generator, not a holdout gate.  The emitted profile is
CALIBRATED; only a separate held-out validation can promote it to VALIDATED.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import statistics
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def _percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return float(ordered[index])


def _time_cuda(fn, warmup=5, repeat=20):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    for index in range(repeat):
        starts[index].record()
        fn()
        ends[index].record()
    torch.cuda.synchronize()
    return [
        starts[index].elapsed_time(ends[index]) * 1e6
        for index in range(repeat)
    ]


def _summary(values):
    return {
        "p50": int(round(statistics.median(values))),
        "p90": int(round(_percentile(values, 0.9))),
    }


def measure(args):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for device calibration")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16
    hidden = args.hidden
    intermediate = args.moe_intermediate_size
    local_experts = max(1, args.num_experts // args.ep)
    tokens = args.tokens
    assignments = tokens * args.topk
    expert_ids = torch.arange(
        assignments, device="cuda", dtype=torch.int64
    ) % local_experts
    token_ids = torch.randperm(
        assignments, device="cuda", dtype=torch.int64
    )
    hidden_states = torch.randn(
        tokens, hidden, device="cuda", dtype=dtype
    )
    w1 = torch.randn(
        local_experts, hidden, 2 * intermediate, device="cuda", dtype=dtype
    )
    w2 = torch.randn(
        local_experts, intermediate, hidden, device="cuda", dtype=dtype
    )

    prepare_ns = _time_cuda(
        lambda: torch.bincount(expert_ids, minlength=local_experts),
        repeat=args.repeat,
    )
    permuted = torch.empty(
        assignments, hidden, device="cuda", dtype=dtype
    )

    def permute():
        torch.index_select(
            hidden_states, 0, token_ids % tokens, out=permuted
        )

    permute_ns = _time_cuda(permute, repeat=args.repeat)
    counts = torch.bincount(expert_ids, minlength=local_experts)
    offsets = torch.cumsum(counts, dim=0) - counts
    intermediate_out = torch.empty(
        assignments, 2 * intermediate, device="cuda", dtype=dtype
    )
    activated = torch.empty(
        assignments, intermediate, device="cuda", dtype=dtype
    )
    expert_out = torch.empty(
        assignments, hidden, device="cuda", dtype=dtype
    )

    def grouped_gemm():
        for expert in range(local_experts):
            start = int(offsets[expert].item())
            end = start + int(counts[expert].item())
            if end <= start:
                continue
            part = permuted[start:end] @ w1[expert]
            fused = torch.nn.functional.silu(part[:, :intermediate])
            part2 = fused * part[:, intermediate:]
            intermediate_out[start:end].copy_(part)
            activated[start:end].copy_(part2)
            expert_out[start:end].copy_(part2 @ w2[expert])

    expert_ns = _time_cuda(grouped_gemm, repeat=args.repeat)
    unpermuted = torch.empty_like(hidden_states)

    def unpermute():
        torch.index_add(
            unpermuted,
            0,
            token_ids % tokens,
            expert_out[:tokens],
        )

    unpermute_ns = _time_cuda(unpermute, repeat=args.repeat)

    # BigMac-style dimension projections: the down projection runs before
    # dispatch and the up projection after combine.  They are local device
    # kernels and never generate network flows.
    projection_dim = max(1, hidden // args.projection_ratio)
    w_down = torch.randn(
        hidden, projection_dim, device="cuda", dtype=dtype
    )
    w_up = torch.randn(
        projection_dim, hidden, device="cuda", dtype=dtype
    )
    reduced = torch.empty(
        tokens, projection_dim, device="cuda", dtype=dtype
    )
    restored = torch.empty(
        tokens, hidden, device="cuda", dtype=dtype
    )

    def project_down():
        torch.mm(hidden_states, w_down, out=reduced)

    def project_up():
        torch.mm(reduced, w_up, out=restored)

    project_down_ns = _time_cuda(project_down, repeat=args.repeat)
    project_up_ns = _time_cuda(project_up, repeat=args.repeat)
    return {
        "schema_version": 2,
        "status": "CALIBRATED",
        "source": "MEASURED_DEVICE_KERNELS",
        "profile_id": args.profile_id,
        "host": {},
        "device": {
            "attention_ns": 0,
            "prepare_ns": _summary(prepare_ns)["p50"],
            "permute_ns": _summary(permute_ns)["p50"],
            "expert_ns": _summary(expert_ns)["p50"],
            "unpermute_ns": _summary(unpermute_ns)["p50"],
            "device_control_ns": 0,
            "project_down_ns": _summary(project_down_ns)["p50"],
            "project_up_ns": _summary(project_up_ns)["p50"],
            "projection_dim": projection_dim,
            "hidden": hidden,
            "moe_intermediate_size": intermediate,
            "timing_scope": "kernel_e2e",
            "coverage": ["device_kernel", "device_memory"],
            "grouped_gemm": [{
                "tokens": tokens,
                "top_k": args.topk,
                "assignments": assignments,
                "local_experts": local_experts,
                "hidden": hidden,
                "moe_intermediate_size": intermediate,
                "backend": args.backend,
                "duration_ns": _summary(expert_ns),
            }],
            "layers": {},
        },
        "metadata": {},
        "transport": {
            "mode": "legacy",
            "per_flow_override": False,
            "channel_mapping": "UNKNOWN",
            "modes": {},
        },
        "measurements": {
            "prepare_ns": _summary(prepare_ns),
            "permute_ns": _summary(permute_ns),
            "expert_ns": _summary(expert_ns),
            "unpermute_ns": _summary(unpermute_ns),
            "project_down_ns": _summary(project_down_ns),
            "project_up_ns": _summary(project_up_ns),
            "note": (
                "Fit data only. Grouped GEMM is measured as per-expert GEMMs; "
                "replace with the target backend before claiming VALIDATED."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile-id", default="moe-device-calibration")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--moe-intermediate-size", type=int, default=1536)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", default="torch_per_expert_gemm")
    parser.add_argument("--projection-ratio", type=int, default=2)
    args = parser.parse_args()
    if yaml is None:
        raise SystemExit("PyYAML is required")
    payload = measure(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(payload, sort_keys=False))
    print("wrote", output, "status", payload["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
