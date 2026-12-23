"""Generic 4-D dynamicity (MoE, Prefix, Sparse Attention, SpecDec) provider for DataFlow."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from model_spec import ModelSpec
from parallel_layout import ParallelLayout


@dataclass(frozen=True)
class StepDynamicSnapshot:
    """Per-step 4-D coupled working sets for one microbatch."""
    phase: str  # "prefill" | "decode"
    page_tokens: int = 64
    lcp_hit_pages: int = 0
    uncached_prefill_tokens: int = 0
    draft_k: int = 0
    accepted_tokens: int = 1
    # layer_id -> sorted unique expert IDs touched in this step (incl. SpecDec verify union)
    layer_expert_ids: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    # layer_id -> per-EP-rank token assignment counts (captures real straggler skew)
    layer_rank_assignments: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    # layer_id -> (shared_prefix_page_ids, private_and_verify_page_ids)
    layer_sparse_pages: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = field(default_factory=dict)
    # SpecDec accepted-only / rejected-only working sets within this verify step
    layer_accepted_expert_ids: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    layer_rejected_expert_ids: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    layer_accepted_sparse_pages: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    layer_rejected_sparse_pages: Dict[int, Tuple[int, ...]] = field(default_factory=dict)

    def local_experts_for_rank(self, layer_id: int, ep_rank: int, ep_size: int, num_experts: int) -> Tuple[int, ...]:
        eids = self.layer_expert_ids.get(layer_id, ())
        if not eids or ep_size <= 1:
            return eids
        per_rank = max(1, num_experts // ep_size)
        lo = ep_rank * per_rank
        hi = num_experts if ep_rank == ep_size - 1 else lo + per_rank
        return tuple(e for e in eids if lo <= e < hi)

    def max_rank_assignments(self, layer_id: int) -> int:
        counts = self.layer_rank_assignments.get(layer_id, ())
        return max(counts) if counts else 0


class DynamicTraceProvider:
    """Bridges DynTrace CoupledRequestTrace objects into model-agnostic StepDynamicSnapshots."""

    def __init__(self, traces: Sequence[object], model: ModelSpec, layout: ParallelLayout):
        self.traces = list(traces)
        self.model = model
        self.layout = layout

    @staticmethod
    def _map_layer(target_lid: int, target_total: int, available_lids: List[int]) -> Optional[int]:
        if not available_lids:
            return None
        if target_lid in available_lids:
            return target_lid
        # Proportional cross-model layer mapping when source trace has different layer count
        idx = min(len(available_lids) - 1, int((target_lid - 1) * len(available_lids) / max(1, target_total)))
        return available_lids[idx]

    @staticmethod
    def _scale_expert_ids(raw_ids: np.ndarray, src_experts: int, dst_experts: int, layer_id: int) -> np.ndarray:
        if src_experts == dst_experts or src_experts <= 0:
            return raw_ids.astype(np.int64) % max(1, dst_experts)
        # Preserve concentration & stickiness when mapping e.g. 128E/256E -> 896E
        stride = max(1, dst_experts // src_experts)
        offset = (layer_id * 7) % stride
        return (raw_ids.astype(np.int64) * stride + offset) % dst_experts

    @staticmethod
    def _private_page_key(req_id: int, pid: int) -> int:
        """Request-scoped integer page key (odd namespace, disjoint from shared keys)."""
        page_i = int(pid)
        req_i = int(req_id)
        if page_i < 0 or page_i >= (1 << 20):
            raise ValueError(f"sparse page id out of range: {page_i}")
        if req_i < 0 or req_i >= (1 << 41):
            raise ValueError(f"request id out of range for page key: {req_i}")
        return (((req_i << 20) | page_i) << 1) | 1

    @staticmethod
    def _shared_page_key(trace: object, pid: int) -> int:
        """Prefix/session-scoped integer page key (even namespace).

        Shared sparse pages are identified by their block-aligned prefix key
        (``prefix_keys[pid]`` / ``prefix_id#b<pid>``) instead of the bare page
        number, so different sessions never merge KV blocks.  Traces without
        prefix identity fall back to a legacy shared namespace (synthetic/mock
        callers only; the active 4-D input builder rejects missing identity).
        """
        page_i = int(pid)
        if page_i < 0 or page_i >= (1 << 20):
            raise ValueError(f"sparse page id out of range: {page_i}")
        keys = getattr(trace, "prefix_keys", None)
        prefix_id = getattr(trace, "prefix_id", None)
        if keys is not None:
            try:
                key_count = len(keys)
            except TypeError as exc:
                raise ValueError(f"invalid prefix_keys for req {getattr(trace, 'req_id', '?')}: {exc}") from exc
            if page_i >= key_count:
                raise ValueError(
                    f"prefix_keys has {key_count} blocks, cannot resolve shared page {page_i} "
                    f"for req {getattr(trace, 'req_id', '?')}"
                )
            block_key = str(keys[page_i])
        elif prefix_id is not None:
            block_key = f"{prefix_id}#b{page_i}"
        else:
            block_key = f"__unidentified_prefix__#b{page_i}"
        digest = hashlib.sha256(block_key.encode("utf-8")).digest()
        hashed = int.from_bytes(digest[:8], "big") & ((1 << 62) - 1)
        return hashed << 1

    def build_step_snapshot(
        self,
        phase: str,
        step_idx: int = 0,
        *,
        src_num_experts: Optional[int] = None,
        use_specdec_verify_sets: bool = True,
    ) -> StepDynamicSnapshot:
        """Aggregate a batch of CoupledRequestTrace objects at `step_idx` into one StepDynamicSnapshot."""
        ep = max(1, self.layout.ep)
        dst_experts = self.model.num_experts
        per_rank = max(1, dst_experts // ep) if dst_experts else 1

        page_sizes = {
            int(getattr(t, "page_size", 0) or 0)
            for t in self.traces
            if int(getattr(t, "page_size", 0) or 0) > 0
        }
        if len(page_sizes) > 1:
            raise ValueError(
                f"mixed sparse page granularity across batch traces: {sorted(page_sizes)}"
            )
        page_tokens = next(iter(page_sizes), 64)

        lcp_pages = sum(int(getattr(t, "lcp_hit_pages", 0)) for t in self.traces)
        uncached_pf = sum(int(getattr(t, "uncached_prefill_tokens", 0)) for t in self.traces)

        draft_k = 0
        accepted_sum = 0
        for t in self.traces:
            rounds = getattr(t, "specdec_rounds", None) or []
            if rounds:
                ev = rounds[min(step_idx, len(rounds) - 1)]
                draft_k = max(draft_k, int(getattr(ev, "draft_k", getattr(ev, "k", 0))))
                acc_val = getattr(ev, "n_accepted", None)
                if acc_val is None:
                    acc_val = getattr(ev, "accepted", getattr(ev, "num_accepted", 1))
                accepted_sum += int(acc_val)
        accepted_mean = max(1, round(accepted_sum / max(1, len(self.traces)))) if accepted_sum else 1

        # Discover available layer IDs in the source traces
        sample = self.traces[0] if self.traces else None
        moe_lids = sorted(
            (getattr(sample, "specdec_moe_verify_sets", {})
             or getattr(sample, "decode_moe_routes", {})
             or getattr(sample, "prefill_moe_routes", {})).keys()
        ) if sample else []
        sparse_lids = sorted(
            (getattr(sample, "specdec_sparse_verify_sets", {}) or getattr(sample, "decode_sparse_pages", {})).keys()
        ) if sample else []

        inferred_src_exp = src_num_experts or dst_experts
        layer_expert_ids: Dict[int, Tuple[int, ...]] = {}
        layer_rank_assignments: Dict[int, Tuple[int, ...]] = {}
        layer_sparse_pages: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
        layer_accepted_expert_ids: Dict[int, Tuple[int, ...]] = {}
        layer_rejected_expert_ids: Dict[int, Tuple[int, ...]] = {}
        layer_accepted_sparse_pages: Dict[int, Tuple[int, ...]] = {}
        layer_rejected_sparse_pages: Dict[int, Tuple[int, ...]] = {}

        for layer in self.model.layers:
            lid = layer.layer_id
            # 1. MoE routes + SpecDec x MoE verify union (C1) + Prefix x MoE uncached suffix (C2)
            if layer.ffn_type in ("moe", "latent_moe") and moe_lids:
                src_lid = self._map_layer(lid, self.model.num_layers, moe_lids)
                all_eids = []
                for t in self.traces:
                    if phase == "prefill":
                        pm = getattr(t, "prefill_moe_routes", {})
                        if src_lid in pm and len(pm[src_lid]) > 0:
                            all_eids.append(np.asarray(pm[src_lid]).ravel())
                    else:
                        vsets = getattr(t, "specdec_moe_verify_sets", {}) if use_specdec_verify_sets else {}
                        if src_lid in vsets and vsets[src_lid]:
                            arr = vsets[src_lid][min(step_idx, len(vsets[src_lid]) - 1)]
                            all_eids.append(np.asarray(arr).ravel())
                        else:
                            dm = getattr(t, "decode_moe_routes", {})
                            if src_lid in dm and len(dm[src_lid]) > 0:
                                arr = dm[src_lid][min(step_idx, len(dm[src_lid]) - 1)]
                                all_eids.append(np.asarray(arr).ravel())
                if all_eids:
                    cat = np.concatenate(all_eids)
                    scaled = self._scale_expert_ids(cat, inferred_src_exp, dst_experts, lid)
                    full_ids = tuple(int(x) for x in np.unique(scaled))
                    layer_expert_ids[lid] = full_ids
                    rank_bins = np.bincount(np.minimum(ep - 1, scaled // per_rank), minlength=ep)
                    layer_rank_assignments[lid] = tuple(int(c) for c in rank_bins)
                    # Accepted-only subset for SpecDec acceptance/rejection split (no hardcoded ratios).
                    if phase == "decode" and use_specdec_verify_sets:
                        acc_parts = []
                        for t in self.traces:
                            rounds_t = getattr(t, "specdec_rounds", None) or []
                            if not rounds_t:
                                continue
                            ev_t = rounds_t[min(step_idx, len(rounds_t) - 1)]
                            s0 = int(getattr(ev_t, "start_decode_step", 0))
                            n_acc_t = getattr(ev_t, "n_accepted", None)
                            if n_acc_t is None:
                                n_acc_t = getattr(ev_t, "accepted", getattr(ev_t, "num_accepted", 0))
                            s1 = s0 + int(n_acc_t) + 1
                            dm = getattr(t, "decode_moe_routes", {})
                            arr = dm.get(src_lid)
                            if arr is not None and len(arr) > 0:
                                acc_parts.append(np.asarray(arr[s0:min(len(arr), s1)]).ravel())
                        if acc_parts:
                            acc_cat = np.concatenate(acc_parts)
                            acc_scaled = np.unique(self._scale_expert_ids(acc_cat, inferred_src_exp, dst_experts, lid))
                            acc_ids = tuple(int(x) for x in acc_scaled)
                        else:
                            acc_ids = full_ids
                        layer_accepted_expert_ids[lid] = acc_ids
                        layer_rejected_expert_ids[lid] = tuple(sorted(set(full_ids) - set(acc_ids)))

            # 2. Sparse Attention pages + Prefix x Sparse (C3) + SpecDec x Sparse (C4)
            if layer.attn_type in ("gated_dsa", "mla", "gqa") and sparse_lids:
                src_lid = self._map_layer(lid, self.model.num_layers, sparse_lids)
                shared_set = set()
                priv_set = set()
                for t in self.traces:
                    hit_p = int(getattr(t, "lcp_hit_pages", 0))
                    vsets = getattr(t, "specdec_sparse_verify_sets", {}) if (phase == "decode" and use_specdec_verify_sets) else {}
                    pages = None
                    if src_lid in vsets and vsets[src_lid]:
                        pages = np.asarray(vsets[src_lid][min(step_idx, len(vsets[src_lid]) - 1)]).ravel()
                    else:
                        sp = getattr(t, "decode_sparse_pages", {})
                        if src_lid in sp and len(sp[src_lid]) > 0:
                            pages = np.asarray(sp[src_lid][min(step_idx, len(sp[src_lid]) - 1)]).ravel()
                    if pages is not None:
                        for p in pages:
                            pid = int(p)
                            if pid < hit_p:
                                shared_set.add(self._shared_page_key(t, pid))
                            else:
                                # Private suffix / rejected-draft pages are request-scoped
                                priv_set.add(self._private_page_key(
                                    int(getattr(t, "req_id", 0)), pid))
                if shared_set or priv_set:
                    layer_sparse_pages[lid] = (tuple(sorted(shared_set)), tuple(sorted(priv_set)))
                    if phase == "decode" and use_specdec_verify_sets:
                        acc_shared: set = set()
                        acc_priv: set = set()
                        has_rounds = False
                        for t in self.traces:
                            rounds_t = getattr(t, "specdec_rounds", None) or []
                            if not rounds_t:
                                continue
                            has_rounds = True
                            ev_t = rounds_t[min(step_idx, len(rounds_t) - 1)]
                            s0 = int(getattr(ev_t, "start_decode_step", 0))
                            n_acc_t = getattr(ev_t, "n_accepted", None)
                            if n_acc_t is None:
                                n_acc_t = getattr(ev_t, "accepted", getattr(ev_t, "num_accepted", 0))
                            s1 = s0 + int(n_acc_t) + 1
                            hit_p = int(getattr(t, "lcp_hit_pages", 0))
                            req_id_t = int(getattr(t, "req_id", 0))
                            sp = getattr(t, "decode_sparse_pages", {})
                            arr = sp.get(src_lid)
                            if arr is None or len(arr) == 0:
                                continue
                            for p in np.asarray(arr[s0:min(len(arr), s1)]).ravel():
                                pid = int(p)
                                if pid < hit_p:
                                    acc_shared.add(self._shared_page_key(t, pid))
                                else:
                                    acc_priv.add(self._private_page_key(req_id_t, pid))
                        if has_rounds:
                            all_ids = shared_set | priv_set
                            acc_ids = acc_shared | acc_priv
                            layer_accepted_sparse_pages[lid] = tuple(sorted(acc_ids))
                            layer_rejected_sparse_pages[lid] = tuple(sorted(all_ids - acc_ids))
                        else:
                            layer_accepted_sparse_pages[lid] = tuple(sorted(shared_set | priv_set))
                            layer_rejected_sparse_pages[lid] = ()

        return StepDynamicSnapshot(
            phase=phase,
            page_tokens=int(page_tokens),
            lcp_hit_pages=lcp_pages,
            uncached_prefill_tokens=uncached_pf,
            draft_k=draft_k,
            accepted_tokens=accepted_mean,
            layer_expert_ids=layer_expert_ids,
            layer_rank_assignments=layer_rank_assignments,
            layer_sparse_pages=layer_sparse_pages,
            layer_accepted_expert_ids=layer_accepted_expert_ids,
            layer_rejected_expert_ids=layer_rejected_expert_ids,
            layer_accepted_sparse_pages=layer_accepted_sparse_pages,
            layer_rejected_sparse_pages=layer_rejected_sparse_pages,
        )
