#!/usr/bin/env python3
"""Generate 4-D (C1-C4) schema-v1 DataFlow asset bundles.

This is the single active DataFlow emitter entrypoint for the 4-D DSE.  It
requires a calibrated SurrogateProfile and a concrete StepDynamicSnapshot for
every asset; static/uniform routing or scalar prefix shortcuts are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_HBF_ROOT = Path(__file__).resolve().parents[1]
if str(_HBF_ROOT) not in sys.path:
    sys.path.insert(0, str(_HBF_ROOT))
import _paths as _hbf_paths  # noqa: E402,F401

from branch_gate import validate_four_d_metadata  # noqa: E402
from four_d_input import (  # noqa: E402
    FourDBatchTrace,
    FourDRequestStreamBuilder,
    FourDSnapshotRecord,
    ModelProfile,
    ModelProfileRegistry,
)
from heterogeneous_dataflow import build_heterogeneous_rank_plan, write_dataflow_assets  # noqa: E402
from model_spec import ModelSpec, SpecDecSpec  # noqa: E402
from op_cost_model import HardwareOpModel  # noqa: E402
from parallel_layout import ParallelLayout  # noqa: E402


def _resolve_page_tokens(profile: ModelProfile, page_tokens: Optional[int]) -> int:
    profile_page = int(profile.page_size)
    if profile_page <= 0:
        raise ValueError(f"profile {profile.profile_id} has invalid page_size={profile_page}")
    if page_tokens is None:
        return profile_page
    value = int(page_tokens)
    if value != profile_page:
        raise ValueError(
            f"page_tokens={value} must match calibrated profile.page_size={profile_page} "
            f"({profile.profile_id}); sparse page ids are generated at profile.page_size"
        )
    return value


def _write_generated_workload(
    path: Path,
    dataflow_dir: Path,
    ops_by_rank: Dict[int, List[dict]],
    *,
    model: ModelSpec,
    layout: ParallelLayout,
    passes: int = 1,
) -> Path:
    """Write a workload bound to a 4-D schema-v1 asset tree.

    The workload lists one row per emitted op (all PP stages in stage order)
    and carries the exact parallelism header so the simulator can map rows to
    ranks without falling back to any static profile workload.
    """
    stage_ops: List[dict] = []
    seen: set[str] = set()
    stage_gpus = max(1, int(layout.stage_gpus))
    for stage_id in range(max(1, int(layout.pp))):
        rank = stage_id * stage_gpus
        for op in ops_by_rank.get(rank, []):
            op_id = str(op["id"])
            if op_id in seen:
                continue
            seen.add(op_id)
            stage_ops.append(op)
    # stage_sizes counts workload op rows per PP stage (the simulator walks
    # workload rows, not model layers, when validating stage coverage).
    stage_sizes: List[int] = []
    seen_stage: set[str] = set()
    for stage_id in range(max(1, int(layout.pp))):
        rank = stage_id * stage_gpus
        count = 0
        for op in ops_by_rank.get(rank, []):
            op_id = str(op["id"])
            if op_id in seen_stage:
                continue
            seen_stage.add(op_id)
            count += 1
        stage_sizes.append(count)
    pp_comm = int(2 * model.hidden_size * 2) if int(layout.pp) > 1 else 0
    header = (
        f"DISTRIBUTED_INFERENCE model_parallel_NPU_group: {int(layout.tp)} "
        f"ep: {int(layout.ep)} pp: {int(layout.pp)} all_gpus: {int(layout.world_size)} "
        f"mode: 1 vpp: 1 ga: 1 checkpoints: 0 checkpoint_initiates: 0 "
        f"passes: {int(passes)} pp_comm: {pp_comm} "
        f"stage_sizes: {','.join(str(v) for v in stage_sizes)} "
        f"dataflow_dir: {Path(dataflow_dir).resolve()}"
    )
    lines = [header, str(len(stage_ops))]
    for op in stage_ops:
        layer = int(op.get("layer", 0) or 0)
        if layer < 0:
            layer = 0
        lines.append(
            f"{op['id']} {layer} {int(op.get('compute_ns', 0))} NONE 0 0 NONE 0 0 NONE 0 1"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _rank_mapping(layout: ParallelLayout) -> List[tuple[int, int]]:
    """Return (stage_id, ep_rank) for each global rank under this layout."""
    out: List[tuple[int, int]] = []
    ep = max(1, int(layout.ep))
    stage_gpus = max(1, layout.stage_gpus)
    for rank in range(int(layout.world_size)):
        stage = rank // stage_gpus
        local = rank % stage_gpus
        ep_rank = local % ep if ep > 1 else 0
        out.append((stage, ep_rank))
    return out


def build_4d_asset_for_snapshot(
    run_dir: Path,
    *,
    model: ModelSpec,
    layout: ParallelLayout,
    profile: ModelProfile,
    record: FourDSnapshotRecord,
    batch_trace: FourDBatchTrace,
    memory: Dict[str, Any],
    specdec: Optional[SpecDecSpec] = None,
    workload_source: Optional[Path] = None,
    expert_home_tier: str = "hbf",
    kv_home_tier: str = "hbm",
    shared_kv_home_tier: Optional[str] = None,
    weight_home_tier: str = "hbm",
    page_tokens: Optional[int] = None,
    tier_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    page_tokens = _resolve_page_tokens(profile, page_tokens)
    if specdec is None:
        specdec = SpecDecSpec(
            method="dspark" if profile.profile.specdec_draft_k > 0 else "none",
            draft_tokens=int(profile.profile.specdec_draft_k),
            accepted_mean=float(profile.profile.specdec_mean_alpha),
        )
    op_model = HardwareOpModel()
    tensors_by_rank: Dict[int, List[dict]] = {}
    ops_by_rank: Dict[int, List[dict]] = {}
    for rank, (stage_id, ep_rank) in enumerate(_rank_mapping(layout)):
        tensors, ops = build_heterogeneous_rank_plan(
            model,
            layout,
            stage_id,
            record.phase,
            batch_or_chunk=record.batch_or_chunk,
            context=record.context,
            specdec=specdec,
            op_model=op_model,
            expert_home_tier=expert_home_tier,
            dynamic_snapshot=record.snapshot,
            ep_rank=ep_rank,
            page_tokens=page_tokens,
            kv_home_tier=kv_home_tier,
            shared_kv_home_tier=shared_kv_home_tier,
            weight_home_tier=weight_home_tier,
            tier_overrides=tier_overrides,
        )
        tensors_by_rank[rank] = tensors
        ops_by_rank[rank] = ops

    run_dir = Path(run_dir)
    workload_target = run_dir / f"{record.phase}_workload.txt"
    if workload_source is not None:
        workload_target.parent.mkdir(parents=True, exist_ok=True)
    else:
        _write_generated_workload(
            workload_target,
            run_dir,
            ops_by_rank,
            model=model,
            layout=layout,
            passes=1,
        )
    snapshot_steps = [{
        "step_index": record.step_index,
        "four_d_input_sha256": record.snapshot_sha256,
        "four_d_components": dict(record.components),
    }]
    result = write_dataflow_assets(
        run_dir,
        tensors_by_rank,
        ops_by_rank,
        memory=memory,
        phase=record.phase,
        four_d_source="surrogate_4d",
        four_d_input_sha256=record.snapshot_sha256,
        four_d_profile_sha256=profile.profile_sha256,
        four_d_components=record.components,
        four_d_snapshot_steps=snapshot_steps,
        workload_source=workload_source,
        workload_target=workload_target,
        meta_extra={
            "four_d_model_id": model.name,
            "four_d_profile_id": profile.profile_id,
            "four_d_step_index": int(record.step_index),
            "four_d_batch_input_sha256": batch_trace.four_d_input_sha256,
        },
    )
    validate_four_d_metadata(result, phase=record.phase, context=f"asset/{run_dir.name}")
    return result


def generate_snapshot_bundle(
    output_dir: Path,
    *,
    model: ModelSpec,
    layout: ParallelLayout,
    rows: List[Dict[str, Any]],
    profile: Optional[ModelProfile] = None,
    model_id: Optional[str] = None,
    phase: str = "decode",
    workload_id: str = "default",
    seed: int = 42,
    context: Optional[int] = None,
    decode_step_indices: Optional[List[int]] = None,
    memory: Optional[Dict[str, Any]] = None,
    prefix_hit_rate: float = 0.0,
    expert_home_tier: str = "hbf",
    kv_home_tier: str = "hbm",
    shared_kv_home_tier: Optional[str] = None,
    weight_home_tier: str = "hbm",
    page_tokens: Optional[int] = None,
    tier_overrides: Optional[Dict[str, str]] = None,
    workload_source: Optional[Path] = None,
) -> Dict[str, Any]:
    if profile is None:
        profile = ModelProfileRegistry().load(model_id or model.name)
    page_tokens = _resolve_page_tokens(profile, page_tokens)
    builder = FourDRequestStreamBuilder(model, layout, profile)
    if rows and prefix_hit_rate and all("prefix_keys" not in r for r in rows):
        from prefix_cache import apply_prefix_policy
        rows = apply_prefix_policy(
            rows, prefix_hit_rate, seed=seed, workload=workload_id,
            block_size=int(profile.page_size),
        )
    batch_trace = builder.build_from_rows(
        rows,
        phase=phase,
        workload_id=workload_id,
        seed=seed,
        batch_or_chunk=len(rows),
        context=context,
        decode_step_indices=decode_step_indices,
    )
    if memory is None:
        memory = {
            "hbm_bytes": int(layout.gpu_hbm_bytes),
            "hbm_bw": 4_000_000_000_000,
            "hbf_bytes": 0,
            "hbf_bw": 0,
        }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arch_label = f"tp{int(layout.tp)}_pp{int(layout.pp)}_ep{int(layout.ep)}_dcp{int(layout.dcp)}"
    step_map: List[Dict[str, Any]] = []
    for rec in batch_trace.snapshots:
        run_dir = (
            output_dir / "snapshots"
            / f"prof-{profile.profile_sha256[:12]}"
            / f"snap-{rec.snapshot_sha256[:16]}"
            / f"{arch_label}_{rec.phase}_b{int(rec.batch_or_chunk)}"
        )
        asset = build_4d_asset_for_snapshot(
            run_dir,
            model=model,
            layout=layout,
            profile=profile,
            record=rec,
            batch_trace=batch_trace,
            memory=memory,
            workload_source=workload_source,
            expert_home_tier=expert_home_tier,
            kv_home_tier=kv_home_tier,
            shared_kv_home_tier=shared_kv_home_tier,
            weight_home_tier=weight_home_tier,
            page_tokens=page_tokens,
            tier_overrides=tier_overrides,
        )
        step_map.append({
            "step_index": int(rec.step_index),
            "four_d_input_sha256": rec.snapshot_sha256,
            "phase": rec.phase,
            "dataflow_dir": asset["dataflow_dir"],
            "dataflow_asset_sha256": asset["dataflow_asset_sha256"],
            "four_d_components": dict(rec.components),
        })
    bundle_meta = {
        **batch_trace.to_metadata(),
        "model_id": model.name,
        "profile_id": profile.profile_id,
        "workload_id": workload_id,
        "phase": phase,
        "seed": int(seed),
        "arch": arch_label,
        "batch_or_chunk": int(batch_trace.batch_or_chunk),
        "context": int(batch_trace.context),
        "steps": step_map,
    }
    (output_dir / "dynamic_steps.json").write_text(
        json.dumps(bundle_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_meta


def _load_model_spec(path: Path, name: str) -> ModelSpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelSpec.from_hf_config(raw, name=name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-config", type=Path, required=True)
    ap.add_argument("--model-id", default="kimi_k31")
    ap.add_argument("--profile-id", default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--dcp", type=int, default=1)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--decode-tokens", type=int, default=8)
    ap.add_argument("--n-requests", type=int, default=1)
    ap.add_argument("--prefix-hit-rate", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workload-id", default="synthetic_4d")
    ap.add_argument("--hbm-bytes", type=int, default=int(180e9))
    ap.add_argument("--hbm-bw", type=int, default=4_000_000_000_000)
    ap.add_argument("--hbf-bytes", type=int, default=0)
    ap.add_argument("--hbf-bw", type=int, default=0)
    ap.add_argument("--expert-home-tier", default="hbf")
    ap.add_argument("--kv-home-tier", default="hbm")
    ap.add_argument("--shared-kv-home-tier", default=None)
    ap.add_argument("--weight-home-tier", default="hbm")
    args = ap.parse_args()
    model = _load_model_spec(args.model_config, args.model_id)
    layout = ParallelLayout(
        tp=args.tp, pp=args.pp, ep=args.ep, dcp=args.dcp, dp=args.dp,
        gpu_hbm_bytes=float(args.hbm_bytes),
    )
    profile = ModelProfileRegistry().load(args.profile_id or args.model_id)
    from prefix_cache import apply_prefix_policy
    raw = [
        {"input_toks": int(args.prompt_tokens), "output_toks": int(args.decode_tokens)}
        for _ in range(max(1, int(args.n_requests)))
    ]
    rows = apply_prefix_policy(
        raw, args.prefix_hit_rate, seed=args.seed, workload=args.workload_id,
        block_size=int(profile.page_size),
    )
    bundle = generate_snapshot_bundle(
        args.output,
        model=model,
        layout=layout,
        rows=rows,
        profile=profile,
        phase=args.phase,
        workload_id=args.workload_id,
        seed=args.seed,
        context=args.prompt_tokens,
        memory={
            "hbm_bytes": args.hbm_bytes,
            "hbm_bw": args.hbm_bw,
            "hbf_bytes": args.hbf_bytes,
            "hbf_bw": args.hbf_bw,
        },
        expert_home_tier=args.expert_home_tier,
        kv_home_tier=args.kv_home_tier,
        shared_kv_home_tier=args.shared_kv_home_tier,
        weight_home_tier=args.weight_home_tier,
    )
    print(json.dumps({
        "output": str(args.output),
        "four_d_profile_sha256": bundle["four_d_profile_sha256"],
        "four_d_input_sha256": bundle["four_d_input_sha256"],
        "snapshots": len(bundle["steps"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
