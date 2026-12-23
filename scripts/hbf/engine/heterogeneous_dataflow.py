"""Heterogeneous DataFlow emitters: both HBM+HBF (tensor_table/op_table) and multi-node ns-3 workloads."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from dynamic_trace_provider import StepDynamicSnapshot
from model_spec import ModelSpec, SpecDecSpec
from op_cost_model import HardwareOpModel
from parallel_layout import INDEX_ROW_BYTES, MLA_ROW_BYTES, ParallelLayout


def build_heterogeneous_rank_plan(
    model: ModelSpec,
    layout: ParallelLayout,
    stage_id: int,
    phase: str,
    batch_or_chunk: int,
    context: int,
    *,
    specdec: Optional[SpecDecSpec] = None,
    op_model: Optional[HardwareOpModel] = None,
    expert_home_tier: str = "hbf",
    active_experts_per_rank: Optional[int] = None,
    dynamic_snapshot: Optional[StepDynamicSnapshot] = None,
    ep_rank: int = 0,
    page_tokens: Optional[int] = None,
    kv_home_tier: str = "hbm",
    shared_kv_home_tier: Optional[str] = None,
    weight_home_tier: str = "hbm",
    hot_expert_home_tier: Optional[str] = None,
    hot_expert_ids: Optional[Iterable[int]] = None,
    tier_overrides: Optional[Dict[str, str]] = None,
) -> Tuple[List[dict], List[dict]]:
    """Build AstraSim 4-D DataFlow (tensors, ops) for one rank on `stage_id`.

    Active DataFlow assets require a concrete :class:`StepDynamicSnapshot`; the
    call fails closed when ``dynamic_snapshot`` is ``None`` (static/uniform
    routing is no longer a valid active 4-D asset input).
    """
    if dynamic_snapshot is None:
        raise ValueError(
            "4-D DataFlow emitter requires a StepDynamicSnapshot; "
            "static/uniform routing is rejected on the active DataFlow branch"
        )
    snapshot_page_tokens = int(getattr(dynamic_snapshot, "page_tokens", 0) or 0)
    if page_tokens is None:
        page_tokens = snapshot_page_tokens if snapshot_page_tokens > 0 else 64
    else:
        page_tokens = int(page_tokens)
        if snapshot_page_tokens > 0 and page_tokens != snapshot_page_tokens:
            raise ValueError(
                f"page_tokens={page_tokens} conflicts with snapshot page_tokens={snapshot_page_tokens}"
            )
    if page_tokens <= 0:
        raise ValueError(f"page_tokens must be positive, got {page_tokens}")
    specdec = specdec or SpecDecSpec()
    op_model = op_model or HardwareOpModel()
    shared_kv_home_tier = shared_kv_home_tier or kv_home_tier
    hot_expert_home_tier = hot_expert_home_tier or expert_home_tier
    hot_ids = set(int(e) for e in (hot_expert_ids or ()))
    overrides = dict(tier_overrides or {})
    stage = layout.split_stages(model)[stage_id]
    tp, ep, dcp = layout.tp, layout.ep, layout.dcp
    is_decode = phase == "decode"
    if not is_decode and dynamic_snapshot is not None and dynamic_snapshot.uncached_prefill_tokens > 0:
        q = min(batch_or_chunk, dynamic_snapshot.uncached_prefill_tokens)
    else:
        q = batch_or_chunk * (specdec.draft_tokens + 1) if is_decode else batch_or_chunk
    act_bytes = max(64, int(q * model.hidden_size * 2 / tp))

    local_experts = max(1, model.num_experts // layout.expert_shard_divisor) if model.num_experts else 0
    if active_experts_per_rank is None:
        active_experts_per_rank = min(local_experts, max(1, int(round(q * model.experts_per_token / max(1, ep))))) if local_experts else 0
    rank_assignments = max(1, int(round(q * model.experts_per_token / max(1, ep)))) if model.num_experts else 0

    tensors: Dict[str, dict] = {}
    ops: List[dict] = []

    def add_tensor(tid: str, nbytes: int, home: str = "hbm", cacheable: int = 0,
                   lifetime: str = "op", producer: int = -1) -> str:
        if lifetime == "step":
            lifetime = "op"
        chosen = overrides.get(tid)
        if chosen is None:
            for key, value in overrides.items():
                if key.endswith("*") and tid.startswith(key[:-1]):
                    chosen = value
                    break
        resolved_home = chosen or home
        # Schema-v1: HBM is both a cache tier and the authoritative home for
        # activations/KV, so only tensors whose home is a non-cache tier
        # (hbf/cpu) may advertise cacheable=1.
        if resolved_home == "hbm":
            cacheable = 0
        tensors[tid] = {
            "id": tid, "bytes": max(1, int(nbytes)), "home": resolved_home,
            "cacheable": cacheable, "lifetime": lifetime, "producer": producer,
        }
        return tid

    prev_op_id = -1
    prev_act = add_tensor("act.in", act_bytes, home="hbm", lifetime="op", producer=-1)

    for layer in stage.layers:
        lid = layer.layer_id
        # 1. Attention / KDA block
        if layer.attn_type == "kda":
            w_proj_bytes = int(2 * model.kda_projection_params / tp)
            w_proj = add_tensor(f"w.l{lid}.kda_proj", w_proj_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent")
            state_bytes = int((model.kda_heads // tp) * (model.kda_head_dim ** 2) * 2 * max(1, batch_or_chunk if is_decode else 1))
            s_read = add_tensor(f"state.l{lid}.read", state_bytes, home=kv_home_tier, lifetime="request")
            op_id = len(ops)
            s_write = add_tensor(f"state.l{lid}.write", state_bytes, home=kv_home_tier, lifetime="request", producer=op_id)
            out_act = add_tensor(f"act.l{lid}.attn", act_bytes, home="hbm", lifetime="op", producer=op_id)
            comp_ns = int(round(
                op_model.kernel_ns(2 * q * model.kda_projection_params / tp, w_proj_bytes)
                + op_model.kernel_ns(q * state_bytes * 2, state_bytes * 2)
                + op_model.layer_kernel_overhead_ns
            ))
            ops.append({
                "id": op_id, "name": f"kda_{lid}", "layer": lid,
                "inputs": [prev_act, w_proj, s_read],
                "outputs": [out_act, s_write], "deps": [prev_op_id] if prev_op_id >= 0 else [],
                "compute_ns": comp_ns,
            })
            prev_op_id, prev_act = op_id, out_act
        else:
            w_proj_bytes = int(2 * model.attn_projection_params / tp)
            w_proj = add_tensor(f"w.l{lid}.attn_proj", w_proj_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent")
            kv_row_bytes = (MLA_ROW_BYTES + INDEX_ROW_BYTES) if layer.attn_type == "gated_dsa" else (2 * model.kv_width)
            kv_write_bytes = int(q * kv_row_bytes / dcp)
            kv_inputs = []
            if lid in dynamic_snapshot.layer_sparse_pages:
                shared_pgs, priv_pgs = dynamic_snapshot.layer_sparse_pages[lid]
                per_page_bytes = max(64, int(math.ceil(page_tokens / dcp) * kv_row_bytes))
                for pid in shared_pgs:
                    kv_inputs.append(add_tensor(f"kv.l{lid}.shared_pg_{pid}", per_page_bytes,
                                                home=shared_kv_home_tier, cacheable=1, lifetime="request"))
                for pid in priv_pgs:
                    kv_inputs.append(add_tensor(f"kv.l{lid}.priv_pg_{pid}", per_page_bytes,
                                                home=kv_home_tier, cacheable=0, lifetime="request"))
                acc_pages = dynamic_snapshot.layer_accepted_sparse_pages.get(lid) or ()
                rej_pages = dynamic_snapshot.layer_rejected_sparse_pages.get(lid) or ()
                if acc_pages or rej_pages:
                    kv_inputs.append(add_tensor(
                        f"specdec.l{lid}.accepted_pages",
                        max(64, len(acc_pages) * 8), home="hbm", lifetime="op"))
                    kv_inputs.append(add_tensor(
                        f"specdec.l{lid}.rejected_pages",
                        max(64, len(rej_pages) * 8), home="hbm", lifetime="op"))
                kv_read_bytes = (len(shared_pgs) + len(priv_pgs)) * per_page_bytes
                sel = max(1, (len(shared_pgs) + len(priv_pgs)) * page_tokens)
            else:
                kv_read_bytes = int(max(1, batch_or_chunk if is_decode else 1) * math.ceil(context / dcp) * kv_row_bytes)
                kv_inputs.append(add_tensor(f"kv.l{lid}.read", kv_read_bytes, home=kv_home_tier, lifetime="request"))
                sel = min(model.index_topk or context, context)
            op_id = len(ops)
            kv_w = add_tensor(f"kv.l{lid}.write", kv_write_bytes, home=kv_home_tier, lifetime="request", producer=op_id)
            out_act = add_tensor(f"act.l{lid}.attn", act_bytes, home="hbm", lifetime="op", producer=op_id)
            comp_ns = int(round(
                op_model.kernel_ns(2 * q * model.attn_projection_params / tp, w_proj_bytes)
                + op_model.kernel_ns(4 * q * sel * model.num_heads * model.head_dim / tp, kv_read_bytes)
                + op_model.layer_kernel_overhead_ns
            ))
            ops.append({
                "id": op_id, "name": f"{layer.attn_type}_{lid}", "layer": lid,
                "inputs": [prev_act, w_proj, *kv_inputs],
                "outputs": [out_act, kv_w], "deps": [prev_op_id] if prev_op_id >= 0 else [],
                "compute_ns": comp_ns,
            })
            prev_op_id, prev_act = op_id, out_act

        # 2. FFN / MoE block
        if layer.ffn_type == "dense":
            w_mlp_bytes = int(2 * model.dense_mlp_params / tp)
            w_mlp = add_tensor(f"w.l{lid}.dense_mlp", w_mlp_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent")
            op_id = len(ops)
            out_act = add_tensor(f"act.l{lid}.ffn", act_bytes, home="hbm", lifetime="op", producer=op_id)
            comp_ns = int(round(op_model.kernel_ns(2 * q * model.dense_mlp_params / tp, w_mlp_bytes)))
            ops.append({
                "id": op_id, "name": f"dense_mlp_{lid}", "layer": lid,
                "inputs": [prev_act, w_mlp],
                "outputs": [out_act], "deps": [prev_op_id], "compute_ns": comp_ns,
            })
            prev_op_id, prev_act = op_id, out_act
        else:
            inputs = [prev_act]
            single_exp_bytes = int(model.expert_params * model.expert_weight_bytes_per_param / layout.expert_tp_divisor)
            if lid in dynamic_snapshot.layer_expert_ids:
                local_eids = dynamic_snapshot.local_experts_for_rank(lid, ep_rank, ep, model.num_experts)
                layer_active = max(1, len(local_eids))
                layer_assign = max(layer_active, dynamic_snapshot.max_rank_assignments(lid))
                for eid in local_eids:
                    tier = hot_expert_home_tier if eid in hot_ids else expert_home_tier
                    inputs.append(add_tensor(f"w.l{lid}.exp_{eid}", single_exp_bytes,
                                             home=tier, cacheable=1, lifetime="persistent"))
            else:
                raise ValueError(
                    f"4-D snapshot missing expert sets for MoE layer {lid} "
                    f"(phase={phase})"
                )
            acc_eids = dynamic_snapshot.layer_accepted_expert_ids.get(lid) or ()
            rej_eids = dynamic_snapshot.layer_rejected_expert_ids.get(lid) or ()
            if acc_eids or rej_eids:
                inputs.append(add_tensor(
                    f"specdec.l{lid}.accepted_experts",
                    max(64, len(acc_eids) * 8), home="hbm", lifetime="op"))
                inputs.append(add_tensor(
                    f"specdec.l{lid}.rejected_experts",
                    max(64, len(rej_eids) * 8), home="hbm", lifetime="op"))
            if model.shared_experts:
                sh_bytes = int(2 * model.shared_experts * model.shared_expert_params / tp)
                inputs.append(add_tensor(f"w.l{lid}.shared", sh_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent"))
            if model.latent_moe_proj_params:
                lat_bytes = int(2 * model.latent_moe_proj_params / tp)
                inputs.append(add_tensor(f"w.l{lid}.latent_proj", lat_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent"))
            op_id = len(ops)
            out_act = add_tensor(f"act.l{lid}.ffn", act_bytes, home="hbm", lifetime="op", producer=op_id)
            comp_ns = int(round(
                op_model.moe_expert_ns(
                    model.expert_params, layer_assign, layer_active,
                    model.routed_expert_hidden_size or model.hidden_size, model.moe_intermediate_size,
                    expert_tp_divisor=layout.expert_tp_divisor,
                    weight_bytes_per_param=model.expert_weight_bytes_per_param,
                )
            ))
            ops.append({
                "id": op_id, "name": f"{layer.ffn_type}_{lid}", "layer": lid,
                "inputs": inputs,
                "outputs": [out_act], "deps": [prev_op_id], "compute_ns": comp_ns,
            })
            prev_op_id, prev_act = op_id, out_act

    # 3. Last-stage tail: lm_head + speculative draft steps
    if stage_id == layout.pp - 1:
        if model.lm_head_params:
            w_lm_bytes = int(2 * model.lm_head_params / tp)
            w_lm = add_tensor("w.lm_head", w_lm_bytes, home=weight_home_tier, cacheable=1, lifetime="persistent")
            op_id = len(ops)
            out_act = add_tensor("act.logits", act_bytes, home="hbm", lifetime="op", producer=op_id)
            comp_ns = int(round(
                op_model.kernel_ns(2 * q * model.lm_head_params / tp, w_lm_bytes)
                + op_model.step_runtime_overhead_ns
            ))
            ops.append({
                "id": op_id, "name": "lm_head", "layer": -1,
                "inputs": [prev_act, w_lm],
                "outputs": [out_act], "deps": [prev_op_id] if prev_op_id >= 0 else [],
                "compute_ns": comp_ns,
            })
            prev_op_id, prev_act = op_id, out_act

        if is_decode and specdec.draft_tokens > 0:
            d_act_bytes = max(64, int(batch_or_chunk * model.hidden_size * 2 / tp))
            for step in range(specdec.draft_tokens):
                op_id = len(ops)
                out_act = add_tensor(f"act.draft_{step}", d_act_bytes, home="hbm", lifetime="op", producer=op_id)
                d_comp = int(round(op_model.kernel_ns(2 * batch_or_chunk * model.attn_projection_params / tp,
                                                      2 * model.attn_projection_params / tp)))
                if specdec.include_lm_head and model.lm_head_params:
                    d_comp += int(round(op_model.kernel_ns(2 * batch_or_chunk * model.lm_head_params / tp,
                                                           2 * model.lm_head_params / tp)))
                ops.append({
                    "id": op_id, "name": f"{specdec.method}_draft_{step}", "layer": -1,
                    "inputs": [prev_act], "outputs": [out_act], "deps": [prev_op_id],
                    "compute_ns": d_comp,
                })
                prev_op_id, prev_act = op_id, out_act

    # Give every op a stable string ID (the C++ DataflowManifest matches op IDs
    # against workload layer IDs; duplicate names get a numeric suffix).
    used_ids: set[str] = set()
    id_map: Dict[int, str] = {}
    for op in ops:
        base = str(op.get("name") or op["id"])
        candidate = base
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(candidate)
        id_map[op["id"]] = candidate
    for op in ops:
        op["deps"] = [id_map.get(dep, dep) for dep in op.get("deps", [])]
        op["id"] = id_map[op["id"]]
        op.setdefault("layer", -1)
    return list(tensors.values()), ops


def write_rank_tables(rank_dir: Path, tensors: List[dict], ops: List[dict]) -> Tuple[Path, Path]:
    """Write AstraSim C++ DataflowManifest schema-v1 tensor/op tables."""
    rank_dir.mkdir(parents=True, exist_ok=True)
    t_lines = ["schema_version 1"]
    for t in tensors:
        line = (
            f"tensor {t['id']} bytes {t['bytes']} home {t['home']} "
            f"cacheable {int(t['cacheable'])} lifetime {t['lifetime']} producer {t['producer']}"
        )
        if int(t.get("chunk_count", 1)) > 1:
            line += f" chunk {int(t.get('chunk_index', 0))} {int(t['chunk_count'])}"
        if t.get("bytes_per_pass"):
            line += f" bytes_per_pass {int(t['bytes_per_pass'])}"
        t_lines.append(line)
    o_lines = ["schema_version 1"]
    for o in ops:
        lid = int(o.get("layer", -1))
        ins = ",".join(o["inputs"]) if o["inputs"] else "-"
        outs = ",".join(o["outputs"]) if o["outputs"] else "-"
        deps = ",".join(str(d) for d in o["deps"]) if o["deps"] else "-"
        o_lines.append(
            f"op {o['id']} layer {lid} compute_ns {int(o['compute_ns'])} "
            f"inputs {ins} outputs {outs} deps {deps}"
        )
    t_path = rank_dir / "tensor_table.txt"
    o_path = rank_dir / "op_table.txt"
    t_path.write_text("\n".join(t_lines) + "\n")
    o_path.write_text("\n".join(o_lines) + "\n")
    return t_path, o_path


def write_memory_topology(
    path: Path,
    *,
    hbm_bytes: int,
    hbm_bw: int,
    hbf_bytes: int = 0,
    hbf_bw: int = 0,
    cpu_bytes: Optional[int] = None,
    cpu_bw: int = 0,
    latency_ns: int = 0,
) -> Path:
    """Write a schema-v1 memory topology covering HBM/HBF/CPU tiers."""
    lines = [
        "schema_version 1",
        f"tier hbm kind hbm scope per_gpu domain 0 capacity_bytes {int(hbm_bytes)} "
        f"bandwidth_Bps {int(hbm_bw)} latency_ns {int(latency_ns)} cache 1",
    ]
    if int(hbf_bytes) > 0:
        lines.append(
            f"tier hbf kind hbf scope shared domain 0 capacity_bytes {int(hbf_bytes)} "
            f"bandwidth_Bps {int(hbf_bw)} latency_ns {int(latency_ns)} cache 0"
        )
        lines.append(
            f"link hbf_to_hbm src hbf dst hbm bandwidth_Bps {int(hbf_bw)} latency_ns {int(latency_ns)}"
        )
    if cpu_bytes is not None:
        lines.append(
            f"tier cpu kind cpu scope shared domain 0 capacity_bytes {int(cpu_bytes)} "
            f"bandwidth_Bps {int(cpu_bw)} latency_ns {int(latency_ns)} cache 0"
        )
        lines.append(
            f"link cpu_to_hbm src cpu dst hbm bandwidth_Bps {int(cpu_bw)} latency_ns {int(latency_ns)}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_diverged_workload(
    source: Path,
    target: Path,
    dataflow_dir: Path,
) -> Path:
    """Copy a workload and point its header at ``dataflow_dir`` (schema v1)."""
    lines = Path(source).read_text().splitlines()
    if not lines:
        raise ValueError(f"empty workload: {source}")
    tokens = lines[0].split()
    cleaned: List[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        if token == "dataflow_dir:":
            skip = True
            continue
        cleaned.append(token)
    cleaned.append(f"dataflow_dir: {Path(dataflow_dir).resolve()}")
    lines[0] = " ".join(cleaned)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    return target


def write_dataflow_assets(
    run_dir: Path,
    tensors_by_rank: Dict[int, List[dict]],
    ops_by_rank: Dict[int, List[dict]],
    *,
    memory: dict,
    phase: str,
    four_d_source: str = "surrogate_4d",
    four_d_input_sha256: str = "",
    four_d_profile_sha256: str = "",
    four_d_components: Optional[Dict[str, bool]] = None,
    four_d_snapshot_steps: Optional[List[dict]] = None,
    workload_source: Optional[Path] = None,
    workload_target: Optional[Path] = None,
    meta_extra: Optional[dict] = None,
) -> dict:
    """Emit a complete schema-v1 DataFlow asset directory and validate it."""
    from branch_gate import validate_dataflow_metadata

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_memory_topology(
        run_dir / "memory_topology.txt",
        hbm_bytes=int(memory["hbm_bytes"]),
        hbm_bw=int(memory.get("hbm_bw", 0)),
        hbf_bytes=int(memory.get("hbf_bytes", 0)),
        hbf_bw=int(memory.get("hbf_bw", 0)),
        cpu_bytes=memory.get("cpu_bytes"),
        cpu_bw=int(memory.get("cpu_bw", 0)),
    )
    for rank in sorted(tensors_by_rank):
        write_rank_tables(run_dir / f"rank_{rank}", tensors_by_rank[rank], ops_by_rank[rank])
    meta = {
        "branch": "dataflow",
        "high_fidelity": True,
        "schema_version": 1,
        "dataflow_schema": 1,
        "mtu": 1024,
        "phase": phase,
        "world_size": len(tensors_by_rank),
        "four_d_schema": 1,
        "four_d_source": four_d_source,
        "four_d_profile_sha256": four_d_profile_sha256,
        "four_d_input_sha256": four_d_input_sha256,
        "four_d_components": dict(four_d_components or {}),
        "four_d_snapshot_steps": list(four_d_snapshot_steps or []),
    }
    if meta_extra:
        meta.update(meta_extra)
    (run_dir / "branch.json").write_text(json.dumps(meta, sort_keys=True) + "\n")
    if workload_source is not None and workload_target is not None:
        write_diverged_workload(workload_source, workload_target, run_dir)
    stats = validate_dataflow_metadata(
        meta,
        dataflow_dir=run_dir,
        world_size=len(tensors_by_rank),
        require_assets=True,
        require_mtu=True,
        require_four_d=True,
        context=f"emitter/{phase}",
    )
    return {
        **meta,
        "dataflow_dir": str(run_dir),
        "dataflow_asset_sha256": stats["sha256"],
        "tensors": stats["tensors"],
        "ops": stats["ops"],
    }
