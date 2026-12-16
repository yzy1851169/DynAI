"""Artifact writer for versioned training MoE workloads."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

AICB_ROOT = Path(__file__).resolve().parents[2]
HBF_SCRIPTS = AICB_ROOT / "scripts" / "hbf"
if str(HBF_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HBF_SCRIPTS))

import moe_comm_profile  # noqa: E402
import moe_plan  # noqa: E402
import moe_workload_manifest  # noqa: E402


class TrainingPlanError(ValueError):
    """Raised when a training route plan cannot drive the workload."""


class MoeTrainingArtifacts:
    """Collect row bindings while the generator builds WorkItems."""

    def __init__(
        self,
        plan: moe_plan.RoutePlan,
        *,
        ep_matrix_dir: Path,
        ep_matrix_bwd_dir: Path,
        rank_compute_dir: Path,
        forward_dispatch_bytes: int,
        backward_dispatch_bytes: int,
    ) -> None:
        if plan.ep <= 1:
            raise TrainingPlanError("v2 training route plan needs EP > 1")
        self.plan = plan
        self.ep_matrix_dir = Path(ep_matrix_dir)
        self.ep_matrix_bwd_dir = Path(ep_matrix_bwd_dir)
        self.rank_compute_dir = Path(rank_compute_dir)
        self.forward_dispatch_bytes = int(forward_dispatch_bytes)
        self.backward_dispatch_bytes = int(backward_dispatch_bytes)
        self._fwd_dispatch: List[Tuple[int, int, int]] = []
        self._fwd_combine: List[Tuple[int, int, int]] = []
        self._bwd_dispatch: List[Tuple[int, int, int]] = []
        self._bwd_combine: List[Tuple[int, int, int]] = []
        self._compute: List[Tuple[int, int, int, int]] = []

    def add_layer(
        self,
        layer_index: int,
        dispatch_row: int,
        expert_row: int,
        combine_row: int,
        forward_expert_ns: int,
        backward_expert_ns: int,
    ) -> None:
        if layer_index < 0 or layer_index >= len(self.plan.layers):
            raise TrainingPlanError(f"layer {layer_index} outside route plan")
        self._fwd_dispatch.append((layer_index, dispatch_row, 0))
        self._fwd_combine.append((layer_index, combine_row, 0))
        self._bwd_dispatch.append((layer_index, dispatch_row, 0))
        self._bwd_combine.append((layer_index, combine_row, 0))
        self._compute.append((
            layer_index, expert_row,
            max(1, int(forward_expert_ns)),
            max(1, int(backward_expert_ns)),
        ))

    def finalize(self) -> None:
        if not self._fwd_dispatch:
            raise TrainingPlanError("no MoE rows were registered")
        moe_plan.write_ep_matrix_rows(
            self.ep_matrix_dir,
            self.plan,
            entries=self._fwd_dispatch,
            activation_bytes=self.forward_dispatch_bytes,
            direction="C",
        )
        moe_plan.write_ep_matrix_rows(
            self.ep_matrix_dir,
            self.plan,
            entries=self._fwd_combine,
            activation_bytes=self.forward_dispatch_bytes,
            direction="CT",
            append=True,
        )
        moe_plan.write_ep_matrix_rows(
            self.ep_matrix_bwd_dir,
            self.plan,
            entries=self._bwd_dispatch,
            activation_bytes=self.backward_dispatch_bytes,
            direction="CT",
        )
        moe_plan.write_ep_matrix_rows(
            self.ep_matrix_bwd_dir,
            self.plan,
            entries=self._bwd_combine,
            activation_bytes=self.backward_dispatch_bytes,
            direction="C",
            append=True,
        )
        self._write_rank_compute()

    def _write_rank_compute(self) -> None:
        self.rank_compute_dir.mkdir(parents=True, exist_ok=True)
        balanced = (
            self.plan.tokens * int(self.plan.selection.shape[2])
            / float(self.plan.ep)
        )
        if balanced <= 0:
            raise TrainingPlanError("route plan has zero balanced assignments")
        rows: Dict[int, List[str]] = {
            rank: ["# schema_version 1\n"]
            for rank in range(self.plan.world)
        }
        for layer_index, row, forward_ns, backward_ns in self._compute:
            incoming = self.plan.layer(layer_index).incoming_tokens
            for rank in range(self.plan.world):
                ep_rank = moe_plan.rank_ep(rank, self.plan.tp)
                scale = float(incoming[ep_rank]) / balanced
                fwd = max(1, int(round(forward_ns * scale)))
                bwd = max(1, int(round(backward_ns * scale)))
                rows[rank].append(
                    f"0,{row},FORWARD,{fwd},MODELLED_LINEAR,"
                    f"route_scale_{scale:.9f}\n"
                )
                rows[rank].append(
                    f"0,{row},INPUT_GRADIENT,{bwd},MODELLED_LINEAR,"
                    f"route_scale_{scale:.9f}\n"
                )
        for rank, values in rows.items():
            (self.rank_compute_dir / f"rank_{rank}.compute.csv").write_text(
                "".join(values)
            )


def load_training_plan(path: Path, *, tokens: int, ep: int, tp: int,
                       world: int, num_experts: int) -> moe_plan.RoutePlan:
    plan = moe_plan.load_route_plan(Path(path))
    if plan.tokens != tokens:
        raise TrainingPlanError(
            f"route plan has {plan.tokens} tokens, training needs {tokens}"
        )
    if (plan.ep, plan.tp, plan.world, plan.num_experts) != (
        ep, tp, world, num_experts
    ):
        raise TrainingPlanError(
            "route plan parallel shape does not match training: "
            f"plan=({plan.ep},{plan.tp},{plan.world},{plan.num_experts}) "
            f"training=({ep},{tp},{world},{num_experts})"
        )
    return plan