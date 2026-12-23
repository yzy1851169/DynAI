"""Unified 4-D dynamicity input contract for active DataFlow DSE.

This module is the only active input layer for C1-C4 coupled traces:

* C1 MoE dynamic routing
* C2 Prefix sharing (LCP pages + block-aligned ``PrefixKVCache`` keys)
* C3 Sparse attention page selection
* C4 SpecDec verify accepted/rejected working sets

It loads calibrated ``SurrogateProfile`` artifacts, builds per-request
``CoupledRequestTrace`` objects, constructs per-step ``StepDynamicSnapshot``
objects through :class:`DynamicTraceProvider`, and computes deterministic
profile/snapshot fingerprints used by the branch gate and DSE cache keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HBF_ROOT = _REPO_ROOT / "scripts" / "hbf"
if str(_HBF_ROOT) not in sys.path:
    sys.path.insert(0, str(_HBF_ROOT))

from dyntrace.surrogate import (  # noqa: E402
    CoupledRequestTrace,
    CoupledSurrogateGenerator,
    SurrogateProfile,
)
from dyntrace.surrogate.coupled_generator import RequestSpec  # noqa: E402
from dynamic_trace_provider import DynamicTraceProvider, StepDynamicSnapshot  # noqa: E402
from model_spec import ModelSpec  # noqa: E402
from parallel_layout import ParallelLayout  # noqa: E402
from prefix_cache import PrefixKeyChain, apply_prefix_policy  # noqa: E402


PROFILE_ROOT = _REPO_ROOT / "results/hbf/data/dyntrace/surrogate_profiles"
FOUR_D_SCHEMA_VERSION = 1

_PROFILE_ALIASES = {
    "kimi_k31": "kimi_k31",
    "kimi-k3.1-pro": "kimi_k31",
    "kimi-k31": "kimi_k31",
    "kimi_k3": "kimi_k31",
    "Kimi-K3.1-2.8T-A104B": "kimi_k31",
    "moonshotai/Kimi-K3.1-Pro": "kimi_k31",
    "qwen3_235b": "qwen3_235b",
    "qwen3-moe-235b-a22b": "qwen3_235b",
    "qwen3-235b-a22b": "qwen3_235b",
    "Qwen3-235B-A22B": "qwen3_235b",
    "Qwen/Qwen3-235B-A22B-FP8": "qwen3_235b",
    "deepseek_v3": "deepseek_v3",
    "deepseek-v3": "deepseek_v3",
    "deepseek-v3-671b": "deepseek_v3",
    "DeepSeek-V3-671B": "deepseek_v3",
    "deepseek-ai/DeepSeek-V3": "deepseek_v3",
    "qwen3_30b": "qwen3",
    "Qwen/Qwen3-30B-A3B": "qwen3",
    "deepseek_v2_lite": "deepseek",
    "deepseek-ai/DeepSeek-V2-Lite-Chat": "deepseek",
}


class FourDProfileError(ValueError):
    """Raised when a model has no valid calibrated 4-D profile."""


class FourDInputError(ValueError):
    """Raised when a 4-D input trace/snapshot violates the C1-C4 contract."""


@dataclass(frozen=True)
class ModelProfile:
    profile_id: str
    model_id: str
    profile_dir: Path
    profile: SurrogateProfile
    meta: Dict[str, Any]
    profile_sha256: str

    @property
    def page_size(self) -> int:
        return int(self.profile.page_size)

    @property
    def domains(self) -> Tuple[str, ...]:
        return tuple(sorted(self.profile.decode_domain_marginal.keys()))

    def summary(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "model_id": self.model_id,
            "profile_sha256": self.profile_sha256,
            "profile_dir": str(self.profile_dir),
            "num_layers": int(self.profile.num_layers),
            "num_experts": int(self.profile.num_experts),
            "top_k": int(self.profile.top_k),
            "page_size": int(self.profile.page_size),
            "domains": list(self.domains),
            "specdec_draft_k": int(self.profile.specdec_draft_k),
            "specdec_mean_alpha": float(self.profile.specdec_mean_alpha),
        }


def _profile_digest(profile_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("profile_meta.json", "profile_arrays.npz"):
        path = profile_dir / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class ModelProfileRegistry:
    """Resolve and validate calibrated SurrogateProfile artifacts."""

    def __init__(self, profile_root: Optional[Path] = None):
        self.root = Path(profile_root) if profile_root is not None else PROFILE_ROOT
        self._cache: Dict[str, ModelProfile] = {}

    def resolve_profile_id(self, model_id: str) -> str:
        raw = str(model_id)
        candidates = [raw, raw.lower(), _PROFILE_ALIASES.get(raw, ""), _PROFILE_ALIASES.get(raw.lower(), "")]
        for cand in candidates:
            if cand and (self.root / cand).is_dir():
                return cand
        mapped = _PROFILE_ALIASES.get(raw) or _PROFILE_ALIASES.get(raw.lower())
        if mapped:
            return mapped
        # Exact directory fallback.
        if raw and (self.root / raw).is_dir():
            return raw
        raise FourDProfileError(
            f"no calibrated 4-D surrogate profile for model {model_id!r} under {self.root}; "
            "active 4-D DSE refuses static/uniform fallback"
        )

    def load(self, model_id: str) -> ModelProfile:
        if model_id in self._cache:
            return self._cache[model_id]
        profile_id = self.resolve_profile_id(model_id)
        profile_dir = self.root / profile_id
        meta_path = profile_dir / "profile_meta.json"
        arrays_path = profile_dir / "profile_arrays.npz"
        if not meta_path.is_file() or not arrays_path.is_file():
            raise FourDProfileError(
                f"incomplete 4-D surrogate profile {profile_dir}: "
                "profile_meta.json and profile_arrays.npz are both required"
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            profile = SurrogateProfile.load(profile_dir)
        except Exception as exc:
            raise FourDProfileError(
                f"invalid calibrated 4-D surrogate profile {profile_dir}: {exc}"
            ) from exc
        required = ("model_id", "num_layers", "num_experts", "top_k", "page_size",
                    "moe_layers", "sparse_layers", "domains")
        missing = [key for key in required if key not in meta]
        if missing:
            raise FourDProfileError(
                f"4-D surrogate profile {profile_dir} missing metadata fields: {missing}"
            )
        if not profile.moe_layers or not profile.sparse_layers:
            raise FourDProfileError(
                f"4-D surrogate profile {profile_dir} must cover MoE and sparse layers"
            )
        if not profile.decode_domain_marginal:
            raise FourDProfileError(
                f"4-D surrogate profile {profile_dir} has no calibrated domains"
            )
        mp = ModelProfile(
            profile_id=profile_id,
            model_id=str(meta.get("model_id") or model_id),
            profile_dir=profile_dir,
            profile=profile,
            meta=meta,
            profile_sha256=_profile_digest(profile_dir),
        )
        self._cache[model_id] = mp
        self._cache[profile_id] = mp
        return mp

    def available(self) -> List[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir()
            if p.is_dir() and (p / "profile_meta.json").is_file()
        )


def load_model_profile(model_id: str, *, profile_root: Optional[Path] = None) -> ModelProfile:
    return ModelProfileRegistry(profile_root).load(model_id)


def _snapshot_payload(snapshot: StepDynamicSnapshot) -> Dict[str, Any]:
    def tup_map(value):
        return {str(int(k)): [int(x) for x in v] for k, v in sorted(value.items(), key=lambda kv: int(kv[0]))}

    def pair_map(value):
        return {
            str(int(k)): [[int(x) for x in v[0]], [int(x) for x in v[1]]]
            for k, v in sorted(value.items(), key=lambda kv: int(kv[0]))
        }

    return {
        "phase": snapshot.phase,
        "page_tokens": int(getattr(snapshot, "page_tokens", 0) or 0),
        "lcp_hit_pages": int(snapshot.lcp_hit_pages),
        "uncached_prefill_tokens": int(snapshot.uncached_prefill_tokens),
        "draft_k": int(snapshot.draft_k),
        "accepted_tokens": int(snapshot.accepted_tokens),
        "layer_expert_ids": tup_map(snapshot.layer_expert_ids),
        "layer_rank_assignments": tup_map(snapshot.layer_rank_assignments),
        "layer_sparse_pages": pair_map(snapshot.layer_sparse_pages),
        "layer_accepted_expert_ids": tup_map(snapshot.layer_accepted_expert_ids),
        "layer_rejected_expert_ids": tup_map(snapshot.layer_rejected_expert_ids),
        "layer_accepted_sparse_pages": tup_map(snapshot.layer_accepted_sparse_pages),
        "layer_rejected_sparse_pages": tup_map(snapshot.layer_rejected_sparse_pages),
    }


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def snapshot_sha256(
    snapshot: StepDynamicSnapshot,
    *,
    model: ModelSpec,
    layout: ParallelLayout,
    profile_sha256: str,
    batch_or_chunk: int,
    context: int,
    prefix_keys_digest: str = "",
) -> str:
    """Canonical 4-D snapshot fingerprint.

    Covers model/layout/phase/batch/context, C1-C4 working sets and the
    block-aligned C2 prefix-key identity (as a canonical digest so large
    prefix chains do not need to be serialized verbatim).
    """
    payload = {
        "four_d_schema": FOUR_D_SCHEMA_VERSION,
        "model": model.name,
        "num_layers": int(model.num_layers),
        "layout": {
            "tp": int(layout.tp), "pp": int(layout.pp), "ep": int(layout.ep),
            "dcp": int(layout.dcp), "dp": int(layout.dp),
            "ep_overlaps_tp": bool(layout.ep_overlaps_tp),
            "dcp_overlaps_tp": bool(layout.dcp_overlaps_tp),
        },
        "profile_sha256": profile_sha256,
        "batch_or_chunk": int(batch_or_chunk),
        "context": int(context),
        "prefix_keys_digest": str(prefix_keys_digest),
        "snapshot": _snapshot_payload(snapshot),
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def snapshot_components(snapshot: StepDynamicSnapshot, model: ModelSpec) -> Dict[str, bool]:
    has_moe = any(layer.ffn_type in ("moe", "latent_moe") for layer in model.layers)
    has_sparse = any(layer.attn_type in ("gated_dsa", "mla", "gqa") for layer in model.layers)
    return {
        "moe": bool(snapshot.layer_expert_ids) if has_moe else True,
        "prefix": True,  # C2 is represented by block-aligned prefix_keys + LCP pages
        "sparse": bool(snapshot.layer_sparse_pages) if has_sparse else True,
        "specdec": bool(snapshot.draft_k > 0 or snapshot.accepted_tokens >= 1),
    }


def validate_step_snapshot(
    snapshot: StepDynamicSnapshot,
    model: ModelSpec,
    *,
    phase: str,
    require_all_components: bool = True,
) -> Dict[str, bool]:
    if snapshot.phase != phase:
        raise FourDInputError(f"snapshot phase {snapshot.phase!r} != requested {phase!r}")
    components = snapshot_components(snapshot, model)
    if require_all_components:
        missing = [name for name, ok in components.items() if not ok]
        if missing:
            raise FourDInputError(
                f"incomplete 4-D snapshot for {model.name}/{phase}: missing components {missing}"
            )
    if any(layer.ffn_type in ("moe", "latent_moe") for layer in model.layers):
        if not snapshot.layer_expert_ids:
            raise FourDInputError("4-D snapshot has no per-layer MoE expert sets (C1)")
    if any(layer.attn_type == "gated_dsa" for layer in model.layers):
        if not snapshot.layer_sparse_pages:
            raise FourDInputError("4-D snapshot has no per-layer sparse pages (C3)")
        if phase == "decode" and snapshot.draft_k > 0:
            if not snapshot.layer_accepted_expert_ids or not snapshot.layer_rejected_expert_ids:
                raise FourDInputError("SpecDec decode snapshot missing accepted/rejected sets (C4)")
    return components


@dataclass
class FourDSnapshotRecord:
    phase: str
    step_index: int
    snapshot: StepDynamicSnapshot
    snapshot_sha256: str
    batch_or_chunk: int
    context: int
    components: Dict[str, bool]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "step_index": int(self.step_index),
            "four_d_input_sha256": self.snapshot_sha256,
            "batch_or_chunk": int(self.batch_or_chunk),
            "context": int(self.context),
            "four_d_components": dict(self.components),
        }


@dataclass
class FourDBatchTrace:
    model_id: str
    profile_id: str
    profile_sha256: str
    workload_id: str
    phase: str
    seed: int
    batch_or_chunk: int
    context: int
    rows: List[Dict[str, Any]]
    requests: List[CoupledRequestTrace]
    snapshots: List[FourDSnapshotRecord]
    four_d_input_sha256: str
    components: Dict[str, bool] = field(default_factory=dict)

    def snapshot_for_step(self, step_index: int) -> FourDSnapshotRecord:
        for rec in self.snapshots:
            if rec.step_index == int(step_index):
                return rec
        raise FourDInputError(
            f"no 4-D snapshot for step {step_index}; available steps="
            f"{[rec.step_index for rec in self.snapshots]}"
        )

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "four_d_schema": FOUR_D_SCHEMA_VERSION,
            "four_d_source": "surrogate_4d",
            "four_d_profile_sha256": self.profile_sha256,
            "four_d_input_sha256": self.four_d_input_sha256,
            "four_d_components": dict(self.components),
            "four_d_snapshot_steps": [
                {
                    "step_index": rec.step_index,
                    "four_d_input_sha256": rec.snapshot_sha256,
                    "four_d_components": dict(rec.components),
                }
                for rec in self.snapshots
            ],
        }


class FourDRequestStreamBuilder:
    """Build 4-D coupled request traces and per-step snapshots from workload rows."""

    def __init__(
        self,
        model: ModelSpec,
        layout: ParallelLayout,
        profile: Optional[ModelProfile] = None,
        *,
        model_id: Optional[str] = None,
        profile_root: Optional[Path] = None,
    ):
        self.model = model
        self.layout = layout
        if profile is None:
            profile = ModelProfileRegistry(profile_root).load(model_id or model.name)
        self.profile = profile
        self.generator = CoupledSurrogateGenerator(profile.profile)

    @staticmethod
    def _row_prompt_len(row: Dict[str, Any]) -> int:
        for key in ("input_toks", "prompt_toks", "orig_prompt_toks"):
            if row.get(key) is not None:
                return max(1, int(row[key]))
        raise FourDInputError("4-D input row missing prompt token length")

    @staticmethod
    def _row_decode_len(row: Dict[str, Any], phase: str) -> int:
        for key in ("output_toks", "target_output_tokens", "decode_len"):
            if row.get(key) is not None:
                val = int(row[key])
                if val > 0:
                    return val
        return 1 if phase == "prefill" else 1

    @staticmethod
    def _row_domain(row: Dict[str, Any], domains: Sequence[str], idx: int) -> str:
        dom = row.get("domain")
        if dom in domains:
            return str(dom)
        if domains:
            return domains[idx % len(domains)]
        return "mixed"

    def _prefix_keys_for_row(
        self, row: Dict[str, Any], prompt_len: int, cached_tokens: int, idx: int
    ) -> Tuple[Optional[str], Optional[PrefixKeyChain], str, str]:
        page = int(self.profile.page_size)
        prefix_id = row.get("prefix_id")
        prefix_id = str(prefix_id) if prefix_id is not None else None
        keys = row.get("prefix_keys")
        source = str(row.get("prefix_source") or "none")
        provenance = str(row.get("prefix_provenance") or "")
        if cached_tokens > 0:
            if keys is None and prefix_id is None:
                raise FourDInputError(
                    f"4-D input row {idx}: cached_toks={cached_tokens} lacks prefix identity; "
                    "active 4-D DSE requires prefix_keys/prefix_id"
                )
            if keys is None:
                keys = PrefixKeyChain(prefix_id, (prompt_len + page - 1) // page)
            try:
                n_keys = len(keys)
            except TypeError as exc:
                raise FourDInputError(f"4-D input row {idx}: invalid prefix_keys: {exc}") from exc
            if n_keys < cached_tokens // page:
                raise FourDInputError(
                    f"4-D input row {idx}: prefix_keys has {n_keys} blocks, "
                    f"need >= {cached_tokens // page}"
                )
            if source in ("none", ""):
                source = "session_chain" if prefix_id else "block_hash"
        elif keys is not None:
            try:
                len(keys)
            except TypeError as exc:
                raise FourDInputError(f"4-D input row {idx}: invalid prefix_keys: {exc}") from exc
            if source in ("none", ""):
                source = "session_chain" if prefix_id else "block_hash"
        return prefix_id, keys, source, provenance

    def build_from_rows(
        self,
        rows: Sequence[Dict[str, Any]],
        *,
        phase: str,
        workload_id: str = "default",
        seed: int = 42,
        batch_or_chunk: Optional[int] = None,
        context: Optional[int] = None,
        decode_step_indices: Optional[Sequence[int]] = None,
        include_prefill_moe: bool = True,
        include_specdec_coupling: bool = True,
    ) -> FourDBatchTrace:
        if phase not in ("prefill", "decode"):
            raise FourDInputError(f"unsupported 4-D phase {phase!r}")
        if not rows:
            raise FourDInputError("4-D request stream cannot be empty")
        page = int(self.profile.page_size)
        domains = self.profile.domains
        trace_requests: List[CoupledRequestTrace] = []
        normalized_rows: List[Dict[str, Any]] = []
        max_prompt = 0
        max_decode = 0

        for idx, original in enumerate(rows):
            row = dict(original)
            prompt_len = self._row_prompt_len(row)
            decode_len = self._row_decode_len(row, phase)
            cached_raw = int(row.get("cached_toks") or 0)
            cached_tokens = (max(0, min(prompt_len, cached_raw)) // page) * page
            prefix_id, prefix_keys, prefix_source, prefix_provenance = (
                self._prefix_keys_for_row(row, prompt_len, cached_tokens, idx)
            )
            domain = self._row_domain(row, domains, idx)
            spec = RequestSpec(
                req_id=idx,
                domain=domain,
                prompt_len=prompt_len,
                decode_len=decode_len,
                lcp_hit_tokens=cached_tokens,
            )
            trace = self.generator.synthesize_request(
                spec,
                seed=int(seed) + idx * 1009,
                include_prefill_moe=bool(include_prefill_moe),
                include_specdec_coupling=bool(include_specdec_coupling),
            )
            # Carry explicit block-aligned prefix identity alongside C2 LCP pages.
            if int(getattr(trace, "page_size", 0) or 0) <= 0:
                trace.page_size = int(page)
            trace.prefix_id = prefix_id
            trace.prefix_keys = prefix_keys
            trace.prefix_source = prefix_source
            trace.prefix_provenance = prefix_provenance
            trace_requests.append(trace)
            max_prompt = max(max_prompt, prompt_len)
            max_decode = max(max_decode, decode_len)
            normalized_rows.append({
                **row,
                "req_id": idx,
                "domain": domain,
                "prompt_len": prompt_len,
                "decode_len": decode_len,
                "input_toks": prompt_len,
                "prompt_toks": prompt_len,
                "orig_prompt_toks": prompt_len,
                "output_toks": decode_len,
                "cached_toks": cached_tokens,
                "prefix_id": prefix_id,
                "prefix_keys": prefix_keys,
                "prefix_source": prefix_source,
                "prefix_provenance": prefix_provenance,
                "lcp_hit_pages": int(trace.lcp_hit_pages),
                "uncached_prefill_tokens": int(trace.uncached_prefill_tokens),
                "four_d_c1_layers": len(getattr(trace, "decode_moe_routes", {}) or
                                       getattr(trace, "prefill_moe_routes", {})),
                "four_d_c2_prefix_pages": int(trace.lcp_hit_pages),
                "four_d_c3_sparse_layers": len(getattr(trace, "decode_sparse_pages", {})),
                "four_d_c4_rounds": len(getattr(trace, "specdec_rounds", []) or []),
                "four_d_profile_sha256": self.profile.profile_sha256,
            })

        # Canonical C2 prefix-key digest: block-aligned PrefixKeyChain keys are
        # the same identity PrefixKVCache uses at runtime.
        prefix_payload = []
        for idx, r in enumerate(normalized_rows):
            chain = r.get("prefix_keys")
            if chain is None:
                prefix_payload.append({"req_id": idx, "prefix_id": r.get("prefix_id"),
                                       "n_blocks": 0, "keys_sha256": ""})
                continue
            try:
                keys = list(chain)
            except TypeError as exc:
                raise FourDInputError(f"4-D input row {idx}: invalid prefix_keys: {exc}") from exc
            digest = hashlib.sha256(_canonical_json(keys)).hexdigest()
            prefix_payload.append({
                "req_id": idx,
                "prefix_id": r.get("prefix_id"),
                "n_blocks": len(keys),
                "keys_sha256": digest,
            })
        prefix_keys_digest = hashlib.sha256(_canonical_json(prefix_payload)).hexdigest()

        context_val = int(context) if context is not None else int(max_prompt)
        batch_val = int(batch_or_chunk) if batch_or_chunk is not None else len(trace_requests)
        if batch_val <= 0:
            raise FourDInputError("batch_or_chunk must be positive")

        provider = DynamicTraceProvider(trace_requests, self.model, self.layout)
        if phase == "prefill":
            step_indices = [0]
        else:
            if decode_step_indices is None:
                last = max(0, min(max_decode, 8) - 1)
                step_indices = sorted({0, max(0, last // 2), last})
            else:
                step_indices = sorted({int(i) for i in decode_step_indices})
            if any(i < 0 for i in step_indices):
                raise FourDInputError("decode_step_indices must be non-negative")

        records: List[FourDSnapshotRecord] = []
        for step_idx in step_indices:
            snap = provider.build_step_snapshot(
                phase,
                step_idx=step_idx,
                src_num_experts=int(self.profile.profile.num_experts),
                use_specdec_verify_sets=bool(include_specdec_coupling),
            )
            comps = validate_step_snapshot(snap, self.model, phase=phase)
            digest = snapshot_sha256(
                snap,
                model=self.model,
                layout=self.layout,
                profile_sha256=self.profile.profile_sha256,
                batch_or_chunk=batch_val,
                context=context_val,
                prefix_keys_digest=prefix_keys_digest,
            )
            records.append(FourDSnapshotRecord(
                phase=phase,
                step_index=step_idx,
                snapshot=snap,
                snapshot_sha256=digest,
                batch_or_chunk=batch_val,
                context=context_val,
                components=comps,
            ))

        components = {
            key: all(bool(rec.components.get(key)) for rec in records)
            for key in ("moe", "prefix", "sparse", "specdec")
        }
        input_payload = {
            "four_d_schema": FOUR_D_SCHEMA_VERSION,
            "profile_sha256": self.profile.profile_sha256,
            "model_id": self.model.name,
            "phase": phase,
            "workload_id": workload_id,
            "seed": int(seed),
            "batch_or_chunk": batch_val,
            "context": context_val,
            "rows": [
                {
                    "input_toks": r["input_toks"],
                    "output_toks": r["output_toks"],
                    "cached_toks": r["cached_toks"],
                    "prefix_id": r.get("prefix_id"),
                    "prefix_source": r.get("prefix_source"),
                    "domain": r.get("domain"),
                    "lcp_hit_pages": r["lcp_hit_pages"],
                }
                for r in normalized_rows
            ],
            "prefix_keys_digest": prefix_keys_digest,
            "snapshots": [rec.snapshot_sha256 for rec in records],
        }
        input_sha = hashlib.sha256(_canonical_json(input_payload)).hexdigest()
        return FourDBatchTrace(
            model_id=self.model.name,
            profile_id=self.profile.profile_id,
            profile_sha256=self.profile.profile_sha256,
            workload_id=workload_id,
            phase=phase,
            seed=int(seed),
            batch_or_chunk=batch_val,
            context=context_val,
            rows=normalized_rows,
            requests=trace_requests,
            snapshots=records,
            four_d_input_sha256=input_sha,
            components=components,
        )

    def build_synthetic(
        self,
        *,
        phase: str,
        n_requests: int = 2,
        prompt_tokens: int = 512,
        decode_tokens: int = 8,
        prefix_hit_rate: float = 0.5,
        workload_id: str = "synthetic_4d",
        seed: int = 42,
        decode_step_indices: Optional[Sequence[int]] = None,
    ) -> FourDBatchTrace:
        raw = [
            {"input_toks": int(prompt_tokens), "output_toks": int(decode_tokens)}
            for _ in range(max(1, int(n_requests)))
        ]
        rows = apply_prefix_policy(
            raw, prefix_hit_rate, seed=seed, workload=workload_id,
            block_size=int(self.profile.page_size),
        )
        return self.build_from_rows(
            rows,
            phase=phase,
            workload_id=workload_id,
            seed=seed,
            batch_or_chunk=len(rows),
            context=int(prompt_tokens),
            decode_step_indices=decode_step_indices,
        )


def profile_metadata_for_model(
    model_id: str, *, profile_root: Optional[Path] = None
) -> Dict[str, Any]:
    return ModelProfileRegistry(profile_root).load(model_id).summary()
