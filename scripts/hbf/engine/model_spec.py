"""Model-agnostic heterogeneous layer & speculative-decoding specification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class LayerSpec:
    layer_id: int
    attn_type: str  # "gqa" | "mla" | "gated_dsa" | "kda"
    ffn_type: str   # "dense" | "moe" | "latent_moe"


@dataclass(frozen=True)
class SpecDecSpec:
    method: str = "none"         # "none" | "dspark" | "mtp" | "eagle"
    draft_tokens: int = 0
    # Expected accepted draft tokens per verify round (NOT total committed tokens).
    # Callers convert round -> per-token throughput via (1 + accepted_mean); engines that do
    # not model acceptance must still pass a calibrated value rather than leaving 1.0.
    accepted_mean: float = 1.0
    draft_layers: int = 1
    has_moe: bool = True
    include_lm_head: bool = True


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    layers: Tuple[LayerSpec, ...]
    # Attention / DSA / KDA fields
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    index_heads: int = 0
    index_dim: int = 0
    index_topk: int = 0
    kda_heads: int = 0
    kda_head_dim: int = 128
    kda_short_conv_kernel: int = 4
    kda_full_rank_gate: bool = False
    # MoE fields
    num_experts: int = 0
    experts_per_token: int = 0
    shared_experts: int = 0
    moe_intermediate_size: int = 0
    routed_expert_hidden_size: int = 0
    first_k_dense_replace: int = 0
    expert_weight_bytes_per_param: float = 0.5 + 1.0 / 32.0  # MXFP4 + scale

    @property
    def kv_width(self) -> int:
        return (self.kv_lora_rank + self.qk_rope_head_dim) if self.kv_lora_rank else (self.num_kv_heads * self.head_dim)

    @property
    def dsa_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.attn_type == "gated_dsa")

    @property
    def kda_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.attn_type == "kda")

    @property
    def expert_params(self) -> int:
        if not self.num_experts:
            return 0
        h = self.routed_expert_hidden_size or self.hidden_size
        return 3 * h * self.moe_intermediate_size

    @property
    def shared_expert_params(self) -> int:
        if not self.shared_experts:
            return 0
        return 3 * self.hidden_size * self.moe_intermediate_size

    @property
    def dense_mlp_params(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def latent_moe_proj_params(self) -> int:
        if self.routed_expert_hidden_size and self.routed_expert_hidden_size != self.hidden_size:
            return 2 * self.hidden_size * self.routed_expert_hidden_size
        return 0

    @property
    def lm_head_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @property
    def attn_projection_params(self) -> int:
        if self.q_lora_rank and self.kv_lora_rank:
            base = self.hidden_size * (self.q_lora_rank + self.kv_width)
            base += self.num_heads * self.head_dim * (self.q_lora_rank + 2 * self.hidden_size)
            if self.dsa_layers > 0:
                base += self.hidden_size * self.num_heads
            return base
        return self.hidden_size * (2 * self.num_heads + 2 * self.num_kv_heads) * self.head_dim

    @property
    def kda_projection_params(self) -> int:
        if not self.kda_layers:
            return self.attn_projection_params
        width = (self.kda_heads or self.num_heads) * self.kda_head_dim
        proj_count = 5 if self.kda_full_rank_gate else 4
        return proj_count * self.hidden_size * width

    @classmethod
    def from_hf_config(cls, raw: dict, name: str = "model") -> "ModelSpec":
        cfg = raw.get("text_config", raw)
        num_layers = int(cfg["num_hidden_layers"])
        hidden = int(cfg["hidden_size"])
        heads = int(cfg["num_attention_heads"])
        kv_heads = int(cfg.get("num_key_value_heads", heads))
        head_dim = int(cfg.get("head_dim", cfg.get("v_head_dim", 128)))
        intermediate = int(cfg.get("intermediate_size", cfg.get("moe_intermediate_size", hidden * 4)))
        vocab = int(cfg.get("vocab_size", 0))

        dsa_cfg = cfg.get("dsa_config") or {}
        lin_cfg = cfg.get("linear_attn_config") or {}
        dsa_set = set(dsa_cfg.get("dsa_layers", ()))
        kda_set = set(lin_cfg.get("kda_layers", ()))
        has_mla = bool(cfg.get("kv_lora_rank"))
        experts = int(cfg.get("num_experts", cfg.get("n_routed_experts", cfg.get("num_routed_experts", 0))) or 0)
        routed_h = int(cfg.get("routed_expert_hidden_size", hidden) or hidden)
        first_dense = int(cfg.get("first_k_dense_replace", 0) or 0)

        layer_specs = []
        for idx in range(1, num_layers + 1):
            if idx in kda_set:
                attn_type = "kda"
            elif idx in dsa_set:
                attn_type = "gated_dsa"
            elif has_mla:
                attn_type = "mla"
            else:
                attn_type = "gqa"

            if not experts or idx <= first_dense:
                ffn_type = "dense"
            elif routed_h != hidden:
                ffn_type = "latent_moe"
            else:
                ffn_type = "moe"
            layer_specs.append(LayerSpec(idx, attn_type, ffn_type))

        return cls(
            name=name,
            num_layers=num_layers,
            hidden_size=hidden,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate,
            vocab_size=vocab,
            layers=tuple(layer_specs),
            q_lora_rank=int(cfg.get("q_lora_rank", 0) or 0),
            kv_lora_rank=int(cfg.get("kv_lora_rank", 0) or 0),
            qk_rope_head_dim=int(cfg.get("qk_rope_head_dim", 0) or 0),
            index_heads=int(dsa_cfg.get("index_num_heads", cfg.get("index_n_heads", 0)) or 0),
            index_dim=int(dsa_cfg.get("index_head_dim", cfg.get("index_head_dim", 0)) or 0),
            index_topk=int(dsa_cfg.get("index_topk", cfg.get("index_topk", 0)) or 0),
            kda_heads=int(lin_cfg.get("num_heads", heads) or heads),
            kda_head_dim=int(lin_cfg.get("head_dim", 128) or 128),
            kda_short_conv_kernel=int(lin_cfg.get("short_conv_kernel_size", 4) or 4),
            kda_full_rank_gate=bool(lin_cfg.get("use_full_rank_gate", False)),
            num_experts=experts,
            experts_per_token=int(cfg.get("num_experts_per_token", cfg.get("num_experts_per_tok", 0)) or 0),
            shared_experts=int(cfg.get("num_shared_experts", cfg.get("n_shared_experts", 0)) or 0),
            moe_intermediate_size=int(cfg.get("moe_intermediate_size", 0) or 0),
            routed_expert_hidden_size=routed_h,
            first_k_dense_replace=first_dense,
        )
