"""Calibrated hardware operator/HBM cost model and ns-3 DataFlow anchor step provider."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DENSE_TENSOR_FLOPS_PER_NS = {"bf16": 2.25e6, "fp8": 4.50e6, "fp4": 9.00e6}
HBM_BYTES_PER_NS = 8000.0
LINK_BYTES_PER_NS = 900.0
KERNEL_LAUNCH_NS = 1500.0
COLLECTIVE_LATENCY_NS = 750.0
LAYER_KERNEL_OVERHEAD_NS = 25_000.0
STEP_RUNTIME_OVERHEAD_NS = 1_500_000.0


@dataclass(frozen=True)
class HardwareOpModel:
    compute_efficiency: float = 0.65
    memory_efficiency: float = 0.88
    link_efficiency: float = 0.80
    hbm_bytes_per_ns: float = HBM_BYTES_PER_NS
    link_bytes_per_ns: float = LINK_BYTES_PER_NS
    layer_kernel_overhead_ns: float = LAYER_KERNEL_OVERHEAD_NS
    step_runtime_overhead_ns: float = STEP_RUNTIME_OVERHEAD_NS
    tiny_m_moe_floor: float = 0.50
    tiny_m_moe_knee: float = 32.0

    def kernel_ns(self, flops: float, hbm_bytes: float, precision: str = "bf16") -> float:
        flop_rate = DENSE_TENSOR_FLOPS_PER_NS[precision] * self.compute_efficiency
        bw = self.hbm_bytes_per_ns * self.memory_efficiency
        return KERNEL_LAUNCH_NS + max(flops / flop_rate, hbm_bytes / bw)

    def collective_ns(self, payload_bytes: float) -> float:
        if not payload_bytes:
            return 0.0
        return COLLECTIVE_LATENCY_NS + payload_bytes / (self.link_bytes_per_ns * self.link_efficiency)

    def moe_hbm_scale(self, rank_assignments: int, active_experts: int) -> float:
        """Effective HBM bandwidth ratio for grouped MXFP4 MoE as a function of tokens/active-expert."""
        m_per_expert = rank_assignments / max(1, active_experts)
        span = 1.0 - self.tiny_m_moe_floor
        return self.tiny_m_moe_floor + span * min(1.0, m_per_expert / self.tiny_m_moe_knee)

    def moe_expert_ns(
        self,
        expert_params: int,
        rank_assignments: int,
        active_experts: int,
        routed_hidden: int,
        moe_intermediate: int,
        expert_tp_divisor: int = 1,
        weight_bytes_per_param: float = 0.5 + 1.0 / 32.0,
        precision: str = "fp4",
    ) -> float:
        scale = self.moe_hbm_scale(rank_assignments, active_experts)
        act_bytes = rank_assignments * (routed_hidden + moe_intermediate) * 4
        hbm = (active_experts * expert_params * weight_bytes_per_param / expert_tp_divisor + act_bytes) / scale
        flops = 2 * expert_params * rank_assignments / expert_tp_divisor
        return self.kernel_ns(flops, hbm, precision=precision)


class DataFlowStepProvider:
    """Loads verified ns-3 (MTU=1024) capture anchors and interpolates network contention deltas."""

    def __init__(self, capture_dir: Optional[Path] = None):
        self.capture_dir = capture_dir
        self.prefill_anchors: List[dict] = []
        self.decode_anchors: List[dict] = []
        if capture_dir is not None and capture_dir.is_dir():
            for path in sorted(capture_dir.glob("*/capture_summary.json")):
                row = json.loads(path.read_text())
                if row.get("status") != "ok" or row.get("flows_incomplete") != 0:
                    continue
                if row.get("point_id", "").startswith("parity_"):
                    continue
                if row.get("phase") == "prefill":
                    self.prefill_anchors.append(row)
                elif row.get("phase") == "decode":
                    self.decode_anchors.append(row)

    @staticmethod
    def _interp_delta_ns(anchors: List[dict], x_val: float, ctx_val: float) -> float:
        if not anchors:
            return 0.0
        xs = sorted({a["batch_or_chunk"] for a in anchors})
        ctxs = sorted({a["context"] for a in anchors})
        by_key = {(a["batch_or_chunk"], a["context"]): a["sim_time_ns"] - a["analytical_total_ns"] for a in anchors}

        def bracket(grid, val):
            if val <= grid[0]:
                return grid[0], grid[0], 0.0
            if val >= grid[-1]:
                return grid[-1], grid[-1], 0.0
            for lo, hi in zip(grid, grid[1:]):
                if lo <= val <= hi:
                    return lo, hi, (val - lo) / (hi - lo)
            return grid[-1], grid[-1], 0.0

        x0, x1, tx = bracket(xs, x_val)
        c0, c1, tc = bracket(ctxs, ctx_val)

        def get(x, c):
            if (x, c) in by_key:
                return by_key[(x, c)]
            cands = [k for k in by_key if k[0] == x]
            if cands:
                best = min(cands, key=lambda k: abs(k[1] - c))
                return by_key[best]
            return 0.0

        v00, v01 = get(x0, c0), get(x0, c1)
        v10, v11 = get(x1, c0), get(x1, c1)
        v0 = v00 + tc * (v01 - v00)
        v1 = v10 + tc * (v11 - v10)
        return max(0.0, v0 + tx * (v1 - v0))

    def network_delta_ns(self, phase: str, batch_or_chunk: float, context: float) -> float:
        anchors = self.prefill_anchors if phase == "prefill" else self.decode_anchors
        return self._interp_delta_ns(anchors, batch_or_chunk, context)
