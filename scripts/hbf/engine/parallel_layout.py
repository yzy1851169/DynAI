"""4D parallelism layout (TP/PP/EP/DCP with overlapping or Cartesian domains) and rank memory ledger."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Tuple

from model_spec import LayerSpec, ModelSpec

MLA_ROW_BYTES = 656
INDEX_ROW_BYTES = 132


@dataclass(frozen=True)
class StageSpec:
    stage_id: int
    layers: Tuple[LayerSpec, ...]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def dsa(self) -> int:
        return sum(1 for layer in self.layers if layer.attn_type == "gated_dsa")

    @property
    def kda(self) -> int:
        return sum(1 for layer in self.layers if layer.attn_type == "kda")

    @property
    def dense_ffn(self) -> int:
        return sum(1 for layer in self.layers if layer.ffn_type == "dense")

    @property
    def moe_ffn(self) -> int:
        return sum(1 for layer in self.layers if layer.ffn_type in ("moe", "latent_moe"))


@dataclass(frozen=True)
class ParallelLayout:
    tp: int = 1
    pp: int = 1
    ep: int = 1
    dcp: int = 1
    dp: int = 1
    ep_overlaps_tp: bool = True
    dcp_overlaps_tp: bool = True
    block_tokens: int = 1024
    gpu_hbm_bytes: float = 180e9
    memory_utilization: float = 0.85

    @property
    def stage_gpus(self) -> int:
        if self.ep_overlaps_tp:
            return max(self.tp, self.ep)
        return self.tp * self.ep

    @property
    def world_size(self) -> int:
        return self.stage_gpus * self.pp * self.dp

    @property
    def expert_shard_divisor(self) -> int:
        return max(self.ep, self.tp) if self.ep_overlaps_tp else (self.tp * self.ep)

    @property
    def expert_tp_divisor(self) -> int:
        return self.tp if self.ep == 1 else 1

    @property
    def logical_block_tokens(self) -> int:
        return self.block_tokens * self.dcp

    def split_stages(self, model: ModelSpec) -> Tuple[StageSpec, ...]:
        """Split model layers across PP stages (vLLM convention: remainder goes to earlier stages)."""
        base, rem = divmod(model.num_layers, self.pp)
        stages = []
        cursor = 0
        for sid in range(self.pp):
            count = base + (1 if sid < rem else 0)
            stages.append(StageSpec(sid, model.layers[cursor:cursor + count]))
            cursor += count
        return tuple(stages)

    def rank_weight_bytes(self, model: ModelSpec) -> Tuple[float, ...]:
        stages = self.split_stages(model)
        packed = model.expert_params * model.num_experts * model.expert_weight_bytes_per_param / self.expert_shard_divisor
        shared = model.shared_expert_params * model.shared_experts * 2 / self.tp
        latent_proj = model.latent_moe_proj_params * 2 / self.tp
        dense_mlp = model.dense_mlp_params * 2 / self.tp
        attn_bf16 = 2 * model.attn_projection_params / self.tp
        kda_bf16 = 2 * model.kda_projection_params / self.tp
        lm_head = 2 * model.lm_head_params / self.tp
        weights = []
        for stage in stages:
            w = (
                stage.moe_ffn * (packed + shared + latent_proj)
                + stage.dense_ffn * dense_mlp
                + (stage.num_layers - stage.kda) * attn_bf16
                + stage.kda * kda_bf16
                + (lm_head if stage.stage_id == self.pp - 1 else 0.0)
            )
            weights.append(w)
        return tuple(weights)

    def rank_kv_budget_bytes(self, model: ModelSpec) -> Tuple[int, ...]:
        workspace = 12e9 + (2e9 if self.dcp > 1 else 0.0)
        return tuple(
            int(self.gpu_hbm_bytes * self.memory_utilization - w - workspace)
            for w in self.rank_weight_bytes(model)
        )
