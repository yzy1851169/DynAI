#!/usr/bin/env python3
"""Generate operator-level dataflow manifests (schema v1).

The generator turns the existing per-rank weight manifests and a generated
workload into three side-car files per run/phase:

  memory_topology.txt          tier/link description (single domain in v1)
  rank_<r>/tensor_table.txt    tensor bytes, home tier, cacheability, lifetime
  rank_<r>/op_table.txt        op inputs/outputs/deps and pure compute_ns

A copy of the workload is written with a `dataflow_dir:` header field so that
AstraSim can switch to op-level readiness gating. The original workload tree is
never modified.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import hashlib
import json
import math
from pathlib import Path

from branch_gate import (
    DATAFLLOW_MTU,
    validate_dataflow_dir,
    validate_dataflow_metadata,
)
import moe_plan
import generate_moe_graph
import moe_comm_profile
import moe_dispatcher
import moe_workload_manifest

PROMPT_TOKENS = 2048
DECODE_TOKENS = 512
HIGH_FIDELITY_SUFFIX = "_df_high_fidelity"
HIGH_FIDELITY_MANIFEST = f"core_162.executable{HIGH_FIDELITY_SUFFIX}.jsonl"
PD_MANIFEST = "core_162.executable_df_pd.jsonl"
KV_DTYPE_BYTES = 2
ACT_DTYPE_BYTES = 2
# Rows whose workload time is not the profile's pure compute. `moe_dispatch_`
# carries the measured Host sync installed by `build_rank_plan`
# (metadata_sync_ns + metadata_d2h_ns), so rewriting it to a compute value
# would erase that term. Enumerated from the v2 op order as emitted into
# results/hbf/configs/workloads/core_d1_moev2/A1_B1/moe/
# qwen3-moe-235b-a22b/b1/uniform/decode.txt (rows: attention_0, moe_route_0,
# moe_dispatch_0, moe_expert_0); every other op name must resolve or the
# rewrite fails closed.
REWRITE_ALLOWLIST = ("moe_dispatch_",)
# Weight blocks are page-addressed. Chunk boundaries snap to whole pages so two
# chunks of one block never share a page and the chunk bytes sum to the parent
# block's bytes exactly.
CHUNK_PAGE_BYTES = 4096


def load_jsonl(path: Path) -> list:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def parse_weight_manifest(path: Path) -> list:
    """Parse `layer <l> block <id> bytes <n> [expert <e>] page_begin <p>`."""
    blocks = []
    if not path.is_file():
        raise SystemExit(f"missing weight manifest: {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        item = {"expert": None}
        for index in range(0, len(tokens) - 1, 2):
            key = tokens[index]
            value = tokens[index + 1]
            if key == "layer":
                item["layer"] = int(value)
            elif key == "block":
                item["block_id"] = int(value)
            elif key == "bytes":
                item["bytes"] = int(value)
            elif key == "expert":
                item["expert"] = int(value)
            elif key == "page_begin":
                item["page_begin"] = int(value)
            elif key == "tier":
                item["tier"] = value
        if "layer" not in item or "bytes" not in item:
            raise SystemExit(f"malformed weight manifest line: {line}")
        blocks.append(item)
    return blocks


def load_rank_layers(mapping_path: Path) -> dict:
    mapping = json.loads(mapping_path.read_text())
    return {
        int(entry["global_rank"]): [int(layer) for layer in entry["layer_ids"]]
        for entry in mapping
    }


def activation_bytes(tokens: int, hidden: int, tp: int) -> int:
    return max(1, tokens * hidden * ACT_DTYPE_BYTES // max(1, tp))


def kv_bytes(batch: int, config: dict, seq_len: int, tp: int = 1) -> int:
    """KV bytes a decode step has to read, K and V both.

    The cache grows by one token per decode step, so `seq_len` is the mean
    length over the request (`prompt + decode_steps/2`) rather than the prompt
    alone: the old constant kept the footprint at the prefill length and made
    the KV term blind to D. KV heads are sharded with TP, so the per-rank
    tensor is `kv_dim / tp` wide.

    MLA models (``kv_lora_rank``) keep a single latent cache per token with K and V
    folded into it, so the per-token footprint is ``kv_lora_rank + qk_rope_head_dim``
    bytes and must NOT be doubled. Charging them as GQA inflates DeepSeek-V3 KV by
    ~50x (1.75 MB vs 34.3 KiB per token), which silently caps max_decode_batch near
    70 and hides the throughput the wide-parallel cells exist to measure.
    """
    mla_dim = 0
    if config.get("kv_lora_rank"):
        mla_dim = int(config["kv_lora_rank"]) + int(config.get("qk_rope_head_dim", 0))
    if mla_dim > 0:
        return max(1, batch * int(seq_len) * mla_dim * KV_DTYPE_BYTES)
    head_dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    kv_dim = config["num_key_value_heads"] * head_dim
    per_rank = max(1, kv_dim // max(1, tp))
    return max(1, batch * int(seq_len) * per_rank * KV_DTYPE_BYTES * 2)


def tensor_line(tensor: dict) -> str:
    line = (
        f"tensor {tensor['id']} bytes {tensor['bytes']} "
        f"home {tensor['home']} cacheable {tensor['cacheable']} "
        f"lifetime {tensor['lifetime']} producer {tensor['producer']}"
    )
    # Only chunked tensors carry the field, so a chunk_count=1 manifest stays
    # byte-identical to the pre-chunk layout.
    if int(tensor.get("chunk_count", 1)) > 1:
        line += f" chunk {tensor.get('chunk_index', 0)} {tensor['chunk_count']}"
    if tensor.get("bytes_per_pass"):
        line += f" bytes_per_pass {tensor['bytes_per_pass']}"
    return line


def chunk_spans(bytes_total: int, chunk_count: int) -> list:
    """Page-aligned split of one weight block into `chunk_count` spans.

    The block's pages are shared out as evenly as possible (the first
    `pages % N` spans carry one extra page) and the final span absorbs the
    trailing partial page, so spans never share a page, their page ranges are
    contiguous, and their sizes sum to `bytes_total`. A block with fewer pages
    than requested chunks keeps one chunk per page (`count` is clamped and
    reported back to the caller).

    `MemoryRouter` re-derives page offsets from this same arithmetic, so the
    two sides must stay in sync.
    """
    count = max(1, int(chunk_count))
    pages = max(1, (int(bytes_total) + CHUNK_PAGE_BYTES - 1) // CHUNK_PAGE_BYTES)
    count = min(count, pages)
    per_chunk_pages = pages // count
    remainder = pages % count
    spans = []
    offset = 0
    page_offset = 0
    for index in range(count):
        chunk_pages = per_chunk_pages + (1 if index < remainder else 0)
        if index == count - 1:
            size = int(bytes_total) - offset
        else:
            size = chunk_pages * CHUNK_PAGE_BYTES
        spans.append({
            "index": index,
            "count": count,
            "bytes": size,
            "byte_offset": offset,
            "page_offset": page_offset,
            "pages": chunk_pages,
        })
        offset += size
        page_offset += chunk_pages
    return spans


def op_line(op: dict) -> str:
    inputs = ",".join(op["inputs"]) if op["inputs"] else "-"
    outputs = ",".join(op["outputs"]) if op["outputs"] else "-"
    deps = ",".join(op["deps"]) if op["deps"] else "-"
    return (
        f"op {op['id']} layer {op['layer']} compute_ns {op['compute_ns']} "
        f"inputs {inputs} outputs {outputs} deps {deps}"
    )


def write_topology(path: Path, row: dict) -> None:
    hbf = row["hbf"]
    memory = row["memory"]
    if "graphics_memory_bytes" not in memory or "hbm_bandwidth_Bps" not in memory:
        raise SystemExit(
            "resolved row is missing stack-derived memory fields; regenerate "
            "the core manifest with resolved schema 1.1"
        )
    hbm_bytes = int(memory["graphics_memory_bytes"])
    # Capacity model v2: the HBM tier is what is left after the reserve, which
    # is the same number the precheck and the runtime ledger measure against.
    # Rows generated before the ledger keep the raw capacity.
    ledger = memory.get("capacity_ledger") or {}
    if ledger.get("budget_bytes_per_gpu"):
        hbm_bytes = int(ledger["budget_bytes_per_gpu"])
    hbm_bw = int(memory["hbm_bandwidth_Bps"])
    hbf_bytes = int(hbf["capacity_per_stack_bytes"]) * int(hbf["stacks_per_node"])
    if hbf_bytes <= 0:
        raise SystemExit("resolved row has non-positive HBF capacity")
    hbf_bw = int(hbf["host_interface_read_bandwidth_Bps"])
    lines = [
        "schema_version 1",
        f"tier hbm kind hbm scope per_gpu domain 0 capacity_bytes {hbm_bytes} "
        f"bandwidth_Bps {hbm_bw} latency_ns 0 cache 1",
        f"tier hbf kind hbf scope shared domain 0 capacity_bytes {hbf_bytes} "
        f"bandwidth_Bps {hbf_bw} latency_ns 0 cache 0",
        f"link hbf_to_hbm src hbf dst hbm bandwidth_Bps {hbf_bw} latency_ns 0",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def active_expert_blocks(config: dict, tokens: int, local_blocks: int) -> int:
    """How many of this rank's expert blocks one op actually streams.

    A token routes to `top_k` of `experts`, so a b=1 step touches
    `top_k * local / experts` local experts while a full prefill batch touches
    all of them. Declaring every local block as an input charged the read of all
    16x-extra experts to every step; the count is an expectation, and the pick
    is the first N blocks by id, so HBF cache hit rates stay optimistic for
    skewed routing (documented in the gap report rather than modelled here).
    """
    experts = int(config.get("num_experts") or 0)
    top_k = int(config.get("num_experts_per_tok") or 8)
    if local_blocks <= 0 or experts <= 0:
        return local_blocks
    miss = max(0.0, 1.0 - float(top_k) / float(experts))
    touched = local_blocks * (1.0 - miss ** max(1, tokens))
    return max(1, min(local_blocks, int(math.ceil(touched))))


def build_rank_plan(row: dict, config: dict, blocks: list, layers: list,
                    phase: str, seq_len: int = PROMPT_TOKENS,
                    profile: dict = None, touched_by_layer: dict = None,
                    metadata_sync_ns: int = 0,
                    include_dispatch: bool = False,
                    weight_chunks: int = 1,
                    exact_kv: bool = False) -> tuple:
    """Return (tensors, ops) for one rank/phase.

    Request-aware profiles carry the effective token count, full KV read bytes
    and new KV write bytes. The legacy path keeps the old homogeneous shape so
    existing manifests stay bit-identical.

    `weight_chunks` splits each weight block into that many page-aligned
    tensors of the same op. The op still gates on all of them, but the per-chunk
    readiness spread is what lets MemoryRouter start compute before the last
    chunk lands. One chunk keeps every tensor line unchanged.
    """
    family = row["model_family"]
    batch = int(row["workload"]["batch"])
    tp = int(row["parallel"]["tp"])
    hidden = int(config["hidden_size"])
    request_aware = bool(profile and profile.get("request_shapes"))
    if request_aware:
        tokens = int(profile["effective_tokens"])
        kv = int(profile["kv_bytes_per_layer"])
        new_kv = int(profile.get("new_kv_bytes_per_layer") or kv)
    else:
        tokens = batch * (PROMPT_TOKENS if phase == "prefill" else 1)
        kv = kv_bytes(batch, config, seq_len, tp)
        new_kv = kv
    if exact_kv and not request_aware:
        kv = kv_bytes(batch, config, seq_len, tp)
        new_kv = kv_bytes(batch, config, 1, tp) if phase == "decode" else kv
    act_bytes = activation_bytes(tokens, hidden, tp)

    tensors = {}
    ops = []
    weight_by_layer = {}
    for block in blocks:
        weight_by_layer.setdefault(block["layer"], []).append(block)

    def add_tensor(tensor):
        tensors[tensor["id"]] = tensor
        return tensor["id"]

    def add_weight_tensors(layer, block, bucket):
        """One tensor per chunk. Chunk 0 of a 1-chunk block keeps the plain
        `w.l<layer>.b<block_id>` id so the unchunked manifest is unchanged."""
        for span in chunk_spans(block["bytes"], weight_chunks):
            tensor_id = f"w.l{layer}.b{block['block_id']}"
            if span["count"] > 1:
                tensor_id += ".c%d" % span["index"]
            bucket.append(add_tensor({
                "id": tensor_id,
                "bytes": span["bytes"],
                "home": "hbf",
                "cacheable": 1,
                "lifetime": "persistent",
                "producer": -1,
                "chunk_index": span["index"],
                "chunk_count": span["count"],
            }))

    def add_kv_tensors(layer, producer):
        layer_info = ((profile or {}).get("layers") or {}).get(str(layer), {})
        if request_aware or exact_kv:
            layer_kv = int(layer_info.get("kv_bytes_per_layer", kv))
            layer_new = int(layer_info.get("new_kv_bytes_per_layer", new_kv))
            read_id = add_tensor({
                "id": f"kv.{layer}.read",
                "bytes": layer_kv,
                "home": "hbm",
                "cacheable": 0,
                "lifetime": "request",
                "producer": -1,
                "bytes_per_pass": layer_new if exact_kv and phase == "decode" else 0,
            })
            write_id = add_tensor({
                "id": f"kv.{layer}.write",
                "bytes": layer_new,
                "home": "hbm",
                "cacheable": 0,
                "lifetime": "request",
                "producer": producer,
            })
            return read_id, write_id
        kv_id = add_tensor({
            "id": f"kv.{layer}",
            "bytes": kv,
            "home": "hbm",
            "cacheable": 0,
            "lifetime": "request",
            "producer": producer,
        })
        return kv_id, kv_id

    previous_output = None
    for layer in layers:
        layer_blocks = weight_by_layer.get(layer, [])
        attn_blocks = [b for b in layer_blocks if b["expert"] is None]
        expert_blocks = [b for b in layer_blocks if b["expert"] is not None]
        if not attn_blocks and not expert_blocks:
            continue

        attn_ids = []
        for block in attn_blocks:
            add_weight_tensors(layer, block, attn_ids)
        expert_ids = []
        if touched_by_layer is None:
            selected_experts = expert_blocks[:active_expert_blocks(
                config, tokens, len(expert_blocks))]
        else:
            selected_experts = moe_plan.iter_expert_blocks(
                touched_by_layer.get(layer, ()), expert_blocks
            )
        for block in selected_experts:
            add_weight_tensors(layer, block, expert_ids)

        if family == "dense":
            inputs = list(attn_ids)
            if previous_output is not None:
                inputs.append(previous_output)
            kv_read_id, kv_write_id = add_kv_tensors(layer, len(ops))
            inputs.append(kv_read_id)
            output = add_tensor({
                "id": f"act.layer_{layer}",
                "bytes": act_bytes,
                "home": "hbm",
                "cacheable": 0,
                "lifetime": "op",
                "producer": len(ops),
            })
            ops.append({
                "id": f"layer_{layer}",
                "layer": layer,
                "compute_ns": 0,
                "inputs": inputs,
                "outputs": [output, kv_write_id],
                "deps": [ops[-1]["id"]] if ops else [],
            })
            previous_output = output
            continue

        # MoE layer: attention -> route -> expert
        attn_inputs = list(attn_ids)
        if previous_output is not None:
            attn_inputs.append(previous_output)
        attn_out = add_tensor({
            "id": f"act.attention_{layer}",
            "bytes": act_bytes,
            "home": "hbm",
            "cacheable": 0,
            "lifetime": "op",
            "producer": len(ops),
        })
        kv_read_id, kv_write_id = add_kv_tensors(layer, len(ops))
        attn_op = {
            "id": f"attention_{layer}",
            "layer": layer,
            "compute_ns": 0,
            "inputs": attn_inputs + [kv_read_id],
            "outputs": [attn_out, kv_write_id],
            "deps": [ops[-1]["id"]] if ops else [],
        }
        ops.append(attn_op)

        route_out = add_tensor({
            "id": f"act.moe_route_{layer}",
            "bytes": act_bytes,
            "home": "hbm",
            "cacheable": 0,
            "lifetime": "op",
            "producer": len(ops),
        })
        ops.append({
            "id": f"moe_route_{layer}",
            "layer": layer,
            "compute_ns": 0,
            "inputs": [attn_out],
            "outputs": [route_out],
            "deps": [attn_op["id"]],
        })

        dispatch_out = route_out
        if include_dispatch:
            dispatch_out = add_tensor({
                "id": f"act.moe_dispatch_{layer}",
                "bytes": act_bytes,
                "home": "hbm",
                "cacheable": 0,
                "lifetime": "op",
                "producer": len(ops),
            })
            ops.append({
                "id": f"moe_dispatch_{layer}",
                "layer": layer,
                "compute_ns": int(metadata_sync_ns),
                "inputs": [route_out],
                "outputs": [dispatch_out],
                "deps": [f"moe_route_{layer}"],
            })

        expert_out = add_tensor({
            "id": f"act.moe_expert_{layer}",
            "bytes": act_bytes,
            "home": "hbm",
            "cacheable": 0,
            "lifetime": "op",
            "producer": len(ops),
        })
        ops.append({
            "id": f"moe_expert_{layer}",
            "layer": layer,
            "compute_ns": 0,
            "inputs": list(expert_ids) + [dispatch_out],
            "outputs": [expert_out],
            "deps": [f"moe_dispatch_{layer}" if include_dispatch else
                     f"moe_route_{layer}"],
        })
        previous_output = expert_out

    return list(tensors.values()), ops


def attach_compute(ops: list, profile: dict) -> None:
    layers = profile.get("layers", {})
    for op in ops:
        data = layers.get(str(op["layer"]), {})
        if op["id"].startswith("attention_"):
            op["compute_ns"] = int(data.get("attention_compute_ns", 0))
        elif op["id"].startswith("moe_route_"):
            op["compute_ns"] = int(data.get("moe_route_compute_ns", 0))
        elif op["id"].startswith("moe_dispatch_"):
            # The dispatch row owns the measured Host sync, already installed by
            # build_rank_plan; it is not another route GEMM.
            pass
        elif op["id"].startswith("moe_expert_"):
            op["compute_ns"] = int(data.get("moe_expert_compute_ns", 0))
        else:
            op["compute_ns"] = int(data.get("attention_compute_ns", 0))
        if op["compute_ns"] <= 0:
            op["compute_ns"] = 1


def apply_rank_compute(ops: list, overrides: dict, layout: list,
                       phase: str = "FORWARD") -> None:
    """Replace expert service time from the per-rank routed workload."""

    if not overrides:
        return
    for op in ops:
        if not op["id"].startswith("moe_expert_"):
            continue
        layer = int(op["layer"])
        row = int(layout[layer]["combine"]["row_index"])
        value = overrides.get((0, row, phase))
        if value is None:
            raise SystemExit(
                "missing rank-compute override for expert row %d" % row
            )
        op["compute_ns"] = int(value)


def pure_compute_ns(op_name: str, profile: dict) -> int:
    """Pure-compute time for one workload op, ignoring the generator's memory
    fold.

    The legacy workload tree folds the decode weight/KV read into the layer
    line. With a dataflow manifest the reads are billed by MemoryRouter, so the
    layer line has to go back to pure compute or the same bytes are charged
    twice. `None` means "this row must not be rewritten" and is only legal for
    the ops named in REWRITE_ALLOWLIST.
    """
    layer_id = op_name.rsplit("_", 1)[-1]
    data = (profile.get("layers") or {}).get(layer_id)
    if not data:
        return None
    if op_name.startswith("moe_route_"):
        key = "moe_route_compute_ns"
    elif op_name.startswith("moe_dispatch_"):
        return None
    elif op_name.startswith("moe_expert_"):
        key = "moe_expert_compute_ns"
    else:
        key = "attention_compute_ns"
    value = data.get(key)
    return int(value) if value else None


def rewrite_workload(source: Path, target: Path, dataflow_dir: Path,
                     profile: dict = None,
                     chunk_count: int = 1,
                     chunk_scope: str = "decode") -> dict:
    """Copy `source` with a `dataflow_dir` header and pure-compute op times.

    The fold is unconditional in the generator, so a row whose pure-compute
    value cannot be resolved would silently keep a folded time and double-bill
    its bytes. Coverage is therefore fail-closed: every row either resolves or
    matches REWRITE_ALLOWLIST, and the written file is re-read to prove column 3
    holds the pure value.
    """
    lines = source.read_text().splitlines()
    if not lines:
        raise SystemExit(f"empty workload: {source}")
    header = lines[0]
    tokens = header.split()
    cleaned = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        if token == "dataflow_dir:":
            skip = True
            continue
        cleaned.append(token)
    cleaned.append(f"dataflow_dir: {dataflow_dir}")
    lines[0] = " ".join(cleaned)
    stats = {"rows": 0, "rewritten": 0, "allowlisted": 0}
    expected = {}
    if profile:
        # lines[1] is the op count; ops start at line 2 and keep column 2 (the
        # per-op time) at index 2.
        for index in range(2, len(lines)):
            cells = lines[index].split()
            if len(cells) < 3:
                continue
            stats["rows"] += 1
            name = cells[0]
            value = pure_compute_ns(name, profile)
            if value is None:
                if not name.startswith(REWRITE_ALLOWLIST):
                    raise SystemExit(
                        "no pure-compute value for workload row %d of %s: "
                        "op '%s' is not in the rewrite allowlist %s\n  %s"
                        % (index + 1, source, name,
                           list(REWRITE_ALLOWLIST), lines[index])
                    )
                stats["allowlisted"] += 1
                continue
            cells[2] = str(value)
            expected[index] = str(value)
            stats["rewritten"] += 1
            lines[index] = " ".join(cells)
        # A folded row can only survive the rewrite if it was allowlisted;
        # anything else means the coverage rule above has a hole.
        if stats["rewritten"] + stats["allowlisted"] != stats["rows"]:
            raise SystemExit(
                "rewrite coverage mismatch in %s: %d rows, %d rewritten, "
                "%d allowlisted"
                % (source, stats["rows"], stats["rewritten"],
                   stats["allowlisted"])
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    if expected:
        written = target.read_text().splitlines()
        for index, value in expected.items():
            cells = written[index].split()
            if len(cells) < 3 or cells[2] != value:
                raise SystemExit(
                    "rewritten workload %s row %d does not hold the pure "
                    "compute value %s: %s"
                    % (target, index + 1, value, written[index])
                )
    stats["chunk_count"] = int(chunk_count)
    stats["chunk_scope"] = chunk_scope
    return stats


def find_profile(profiles_dir: Path, model: str, phase: str, batch: int,
                 tp: int, ep: int, family: str, sku_suffix: str) -> Path:
    name = f"{model}_{phase}_b{batch}_tp{tp}"
    if family == "moe":
        name += f"_ep{ep}"
    path = profiles_dir / f"{name}{sku_suffix}.json"
    if not path.is_file():
        raise SystemExit(f"missing compute profile: {path}")
    return path


def find_weight_manifest(root: Path, row: dict) -> Path:
    return (
        root
        / "configs"
        / "weight_manifests"
        / row["topology"]
        / f"{row['model_family']}_{row['model']}"
        / f"rank_0.txt"
    )


def write_executable_index(root: Path, sku_suffix: str, out_suffix: str,
                           entries: list) -> Path:
    """Clone the executable manifest and point it at the dataflow workloads."""
    source = root / "configs/manifests" / f"core_162.executable{sku_suffix}.jsonl"
    target = root / "configs/manifests" / (
        f"core_162.executable{sku_suffix}{out_suffix}.jsonl"
    )
    if not source.is_file():
        return target
    by_key = {(row["run_id"], row["phase"]): row for row in entries}
    rows = []
    for row in load_jsonl(source):
        key = (row.get("run_id"), row.get("phase"))
        entry = by_key.get(key)
        if entry is None:
            rows.append(row)
            continue
        updated = dict(row)
        updated["workload"] = entry["workload"]
        updated["dataflow_dir"] = entry["dataflow_dir"]
        updated["dataflow_schema"] = 1
        updated["branch"] = entry.get("branch", "dataflow")
        updated["high_fidelity"] = bool(entry.get("high_fidelity", updated["branch"] == "dataflow"))
        updated["mtu"] = int(entry.get("mtu") or DATAFLLOW_MTU)
        for extra in ("dataflow_asset_sha256", "four_d_source", "four_d_input_sha256"):
            if entry.get(extra) is not None:
                updated[extra] = entry[extra]
        for key in (
            "high_fidelity_error", "moe_graph_dir", "graph_profile",
            "moe_workload_version", "ep_matrix_dir", "rank_compute_dir",
            "route_plan_dir", "moe_op_layout", "moe_comm_profile",
            "moe_comm_profile_csv", "moe_guard_bound_ns", "moe_validation",
            "moe_workload_manifest", "moe_workload_manifest_sha256",
        ):
            if entry.get(key) is not None:
                updated[key] = entry[key]
        rows.append(updated)
    target.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    )
    return target


def _chunk_block_summary(rank_blocks: dict, rank_layers: dict,
                         chunk_count: int) -> dict:
    """Per-rank count and byte totals of the chunked weight stream.

    Rank 0 is summarised in full; the other ranks only carry totals, because
    every rank of a replication group holds the same block shapes.
    """
    summary = {}
    for rank, blocks in rank_blocks.items():
        spans = []
        total = 0
        for block in blocks:
            total += int(block["bytes"])
            spans.extend(chunk_spans(block["bytes"], chunk_count))
        entry = {
            "blocks": len(blocks),
            "weight_bytes": total,
            "chunk_tensors": len(spans),
            "chunk_bytes": sum(span["bytes"] for span in spans),
            "chunk_byte_mismatch": sum(
                span["bytes"] for span in spans) - total,
        }
        if rank == 0:
            entry["layers"] = len(rank_layers.get(0) or [])
            sizes = sorted({span["bytes"] for span in spans})
            entry["chunk_bytes_span"] = [sizes[0], sizes[-1]] if sizes else []
            entry["page_span"] = [
                min((span["pages"] for span in spans), default=0),
                max((span["pages"] for span in spans), default=0),
            ]
        summary[str(rank)] = entry
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default="configs/manifests/core_162.jsonl")
    parser.add_argument("--branch", choices=("dataflow", "legacy"), default="dataflow",
                        help="Explicit branch; dataflow emits the high-fidelity schema-v1 assets")
    parser.add_argument("--sku-suffix", default="",
                        help="suffix of the compute profile / workload tree, e.g. _b200")
    parser.add_argument("--out-suffix", default=HIGH_FIDELITY_SUFFIX,
                        help="suffix appended to the workload tree name")
    parser.add_argument("--separate-phases", action="store_true")
    parser.add_argument("--pd-timing", choices=("modeled", "baseline"), default="modeled")
    parser.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS,
                        help="prompt length the workload was generated for")
    parser.add_argument("--decode-steps", type=int, default=DECODE_TOKENS,
                        help="decode steps the workload replays; KV uses the "
                             "mid-request mean length prompt + D/2")
    parser.add_argument("--weight-chunk-count", type=int, default=1,
                        help="split each weight block into N page-aligned "
                             "chunk tensors so compute can start before the "
                             "last chunk lands; 1 keeps the manifest unchanged")
    parser.add_argument("--chunk-phase", choices=("decode", "all"),
                        default="decode",
                        help="phase(s) whose weight tensors are chunked; "
                             "decode-only is the memory-bound case the model "
                             "exists for")
    args = parser.parse_args()
    if args.weight_chunk_count < 1:
        parser.error("--weight-chunk-count must be >= 1")
    if args.prompt_tokens < 1 or args.decode_steps < 1:
        parser.error("--prompt-tokens and --decode-steps must be positive")
    out_suffix = args.out_suffix
    timing_suffix = "_baseline" if args.pd_timing == "baseline" else ""
    if out_suffix == HIGH_FIDELITY_SUFFIX and not args.separate_phases:
        out_suffix += "_pd_inputs" + timing_suffix
    if args.weight_chunk_count > 1:
        # Chunked manifests address different tensors than the unchunked ones,
        # so they must never share a workload tree or dataflow directory.
        if not out_suffix.endswith("_c%d" % args.weight_chunk_count):
            out_suffix += "_c%d" % args.weight_chunk_count

    repo = Path(args.repo_root).resolve()
    root = repo / "results" / "hbf"
    rows = load_jsonl(root / args.manifest)
    profiles_dir = root / "configs" / "compute_profiles"
    source_workloads = root / "configs" / "workloads" / ("core" + args.sku_suffix)
    target_workloads = root / "configs" / "workloads" / (
        "core" + args.sku_suffix + out_suffix
    )
    dataflow_root = root / "configs" / "dataflow"
    high_fidelity = args.branch == "dataflow"
    if high_fidelity:
        # The run_id carries topology/family/mode/batch/routing but not the
        # prompt or decode shape, so a `_d16` / `_p8192` generation would
        # overwrite the baseline dataflow assets in place. Carrying the shape
        # suffix into the directory keeps both trees alive; an empty suffix
        # keeps the historical `df_high_fidelity` name.
        dataflow_root /= (args.sku_suffix.lstrip("_") + out_suffix).lstrip("_")
    index_rows = []

    prepared = {}
    generated = set()
    summaries = {}
    for row in rows:
        family = row["model_family"]
        model = row["model"]
        batch = int(row["workload"]["batch"])
        tp = int(row["parallel"]["tp"])
        pp = int(row["parallel"]["pp"])
        ep = int(row["parallel"]["ep"])
        routing = row["routing"]["type"]
        key = (row["topology"], family, model, batch, routing)
        if key not in prepared:
            config = json.loads(Path(row["model_config"]).read_text())
            manifest_path = find_weight_manifest(root, row)
            rank_blocks = {}
            for rank in range(int(row["world_size"])):
                path = manifest_path.parent / f"rank_{rank}.txt"
                rank_blocks[rank] = parse_weight_manifest(path)
            rank_layers = load_rank_layers(Path(row["rank_mapping"]))
            prepared[key] = (config, rank_blocks, rank_layers)
        config, rank_blocks, rank_layers = prepared[key]
        # Memory topology is mode-dependent (HBM capacity/bandwidth and HBF
        # stack budget change with the stack split), so every mode gets its own
        # dataflow directory and workload copy.
        mode = row["memory"]["mode"]
        case_key = (
            f"{row['topology']}-{family}-{model}-b{batch}-{routing}-{mode}"
        )
        phases = (
            (row["phase"],) if row.get("phase") else ("prefill", "decode")
        )
        for phase in phases:
            graph_options = row.get("moe_graph_inputs") or {}
            graph_error = None
            if high_fidelity and int(row.get("moe_workload_version", 1)) < 2:
                graph_error = "DataFlow requires workload layout version >= 2"
            elif high_fidelity and family == "moe":
                if pp != 1:
                    graph_error = "MoE v3 requires PP=1"
                elif not row.get("route_plan_dir") or not all(
                    graph_options.get(key) for key in
                    ("comm_spec", "dispatcher", "profile")
                ):
                    graph_error = (
                        "MoE v3 needs route_plan_dir and moe_graph_inputs "
                        "with comm_spec, dispatcher and a validated profile"
                    )
                else:
                    try:
                        moe_comm_profile.load_profile(
                            Path(graph_options["profile"]), required=True, ep=ep,
                            require_measured=high_fidelity,
                        )
                        dispatcher = moe_dispatcher.load_dispatcher(
                            Path(graph_options["dispatcher"])
                        )
                        if dispatcher.chunk_count != 1:
                            graph_error = (
                                "MoE graph with multiple chunks needs "
                                "chunk-specific weight mappings"
                            )
                        elif moe_plan.load_route_plan(
                            Path(row["route_plan_dir"])
                        ).epoch_count() != 1:
                            graph_error = "MoE DataFlow mapping covers one routing epoch"
                        elif tp > 1:
                            graph_error = (
                                "MoE v3 inference graph does not yet emit "
                                "attention TP collectives"
                            )
                    except (OSError, ValueError) as exc:
                        graph_error = str(exc)
            if high_fidelity and any(
                block.get("tier", "hbf") != "hbf"
                for blocks in rank_blocks.values() for block in blocks
            ):
                graph_error = "CPU/remote weights lack a DataFlow service path"
            case = f"{row['topology']}/{family}/{model}/b{batch}/{routing}/{phase}"
            source_workload = source_workloads / f"{case}.txt"
            if row.get("exec_workload") and row.get("phase") == phase:
                source_workload = Path(row["exec_workload"])
            if not source_workload.is_file():
                raise SystemExit(f"missing workload: {source_workload}")
            # The high-fidelity path starts at the prompt size and grows KV
            # each pass. The legacy workload prices the mean context.
            seq_len = (
                args.prompt_tokens
                if phase == "prefill" or high_fidelity
                else args.prompt_tokens + int(args.decode_steps) // 2
            )
            # Chunking the prefill would add a spread where the workload is
            # compute-bound anyway; the model exists for the memory-bound
            # decode step.
            weight_chunks = (
                int(args.weight_chunk_count)
                if (args.chunk_phase == "all" or phase == "decode")
                else 1
            )
            # A chunked manifest addresses different tensors, so it must never
            # land in the unchunked directory.
            run_key = case_key + (
                "_c%d" % weight_chunks if weight_chunks > 1 else ""
            )
            run_dir = dataflow_root / run_key / phase
            target_workload = target_workloads / case_key / f"{phase}.txt"
            if high_fidelity:
                run_dir = dataflow_root / row["run_id"] / phase
                target_workload = target_workloads / row["run_id"] / f"{phase}.txt"
            version = int(row.get("moe_workload_version", 1))
            route_plan = None
            metadata_sync_ns = 0
            if version >= 2:
                route_dir = row.get("route_plan_dir")
                if not route_dir:
                    raise SystemExit(
                        f"v2 MoE row {row['run_id']} has no route_plan_dir"
                    )
                route_plan = moe_plan.load_route_plan(Path(route_dir))
                metadata_sync_ns = int(
                    (row.get("moe_comm_profile") or {})
                    .get("metadata", {}).get("sync_ns", 0)
                )
            profile_path = find_profile(
                profiles_dir, model, phase, batch, tp, ep, family,
                args.sku_suffix,
            )
            marker = (run_dir, phase)
            four_d_source = "static_profile"
            four_d_sha = ""
            if marker not in generated:
                generated.add(marker)
                profile = json.loads(profile_path.read_text())
                if high_fidelity:
                    from branch_gate import assert_no_legacy_markers
                    assert_no_legacy_markers(profile, context=f"compute profile {profile_path}")
                fp = hashlib.sha256()
                fp.update(str(row.get("routing") or {}).encode("utf-8"))
                fp.update(phase.encode("utf-8"))
                fp.update(profile_path.read_bytes())
                trace_path = (row.get("routing") or {}).get("trace_path")
                route_dir = row.get("route_plan_dir")
                for extra_path in (trace_path, route_dir):
                    if extra_path and Path(extra_path).is_file():
                        fp.update(Path(extra_path).read_bytes())
                        four_d_source = "workload_trace"
                    elif extra_path and Path(extra_path).is_dir():
                        for p in sorted(Path(extra_path).rglob("*")):
                            if p.is_file():
                                fp.update(p.read_bytes())
                        four_d_source = "workload_trace"
                four_d_sha = fp.hexdigest()
                if high_fidelity:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "branch.json").write_text(json.dumps({
                        "branch": "dataflow",
                        "high_fidelity": True,
                        "schema_version": 1,
                        "dataflow_schema": 1,
                        "mtu": DATAFLLOW_MTU,
                        "run_id": row["run_id"],
                        "phase": phase,
                        "world_size": int(row["world_size"]),
                        "four_d_source": four_d_source,
                        "four_d_input_sha256": four_d_sha,
                    }, sort_keys=True) + "\n")
                write_topology(run_dir / "memory_topology.txt", row)
                tensor_count = 0
                op_count = 0
                for rank in range(int(row["world_size"])):
                    rank_dir = run_dir / f"rank_{rank}"
                    rank_dir.mkdir(parents=True, exist_ok=True)
                    layers = rank_layers.get(rank) or sorted(
                        {b["layer"] for b in rank_blocks[rank]}
                    )
                    touched = None
                    rank_overrides = {}
                    if route_plan is not None:
                        ep_rank = rank // tp % ep
                        touched = {
                            layer: route_plan.layer(layer).touched_experts[ep_rank]
                            for layer in range(len(route_plan.layers))
                        }
                        compute_dir = row.get("rank_compute_dir")
                        if compute_dir:
                            rank_overrides = moe_plan.load_rank_compute(
                                Path(compute_dir) / f"rank_{rank}.compute.csv"
                            )
                    tensors, ops = build_rank_plan(
                        row, config, rank_blocks[rank], layers, phase,
                        seq_len=seq_len, profile=profile,
                        touched_by_layer=touched,
                        metadata_sync_ns=metadata_sync_ns,
                        include_dispatch=version >= 2,
                        weight_chunks=weight_chunks,
                        exact_kv=high_fidelity,
                    )
                    attach_compute(ops, profile)
                    if version >= 2:
                        apply_rank_compute(
                            ops, rank_overrides,
                            row.get("moe_op_layout") or [],
                        )
                    (rank_dir / "tensor_table.txt").write_text(
                        "schema_version 1\n"
                        + "\n".join(tensor_line(t) for t in tensors)
                        + "\n"
                    )
                    (rank_dir / "op_table.txt").write_text(
                        "schema_version 1\n"
                        + "\n".join(op_line(o) for o in ops)
                        + "\n"
                    )
                    if rank == 0:
                        tensor_count = len(tensors)
                        op_count = len(ops)
                asset_sha = ""
                if high_fidelity:
                    asset_sha = validate_dataflow_dir(
                        run_dir, world_size=int(row["world_size"])
                    )["sha256"]
                summaries[marker] = (tensor_count, op_count, asset_sha)
                rewrite_stats = rewrite_workload(
                    source_workload, target_workload, run_dir.resolve(),
                    profile=profile,
                    chunk_count=weight_chunks,
                    chunk_scope=args.chunk_phase,
                )
                if weight_chunks > 1:
                    # One record of how the weight stream was cut, so a report
                    # can state N and the page rule instead of guessing.
                    (run_dir / "chunk_manifest.json").write_text(
                        json.dumps({
                            "schema_version": 1,
                            "chunk_count": weight_chunks,
                            "chunk_phase": args.chunk_phase,
                            "page_bytes": CHUNK_PAGE_BYTES,
                            "rule": "pages shared evenly (first pages % N "
                                    "chunks get one extra page); last chunk "
                                    "absorbs the trailing partial page",
                            "blocks": _chunk_block_summary(
                                rank_blocks, rank_layers, weight_chunks
                            ),
                            "rewrite": rewrite_stats,
                        }, indent=2, sort_keys=True) + "\n"
                    )
                if version >= 2:
                    # The dataflow pass rewrites the workload header, so its
                    # manifest is a new record: same route/compute inputs, but
                    # bound to the workload the simulator will actually read.
                    df_manifest = moe_workload_manifest.build_manifest(
                        generator="generate_dataflow.py",
                        model_family="moe",
                        phase=phase,
                        passes=int(row.get("passes") or 1),
                        world=int(row["world_size"]),
                        tp=tp,
                        ep=ep,
                        pp=pp,
                        workload=target_workload.resolve(),
                        route_plan=row.get("route_plan_dir"),
                        ep_matrix_dir=row.get("ep_matrix_dir"),
                        rank_compute_dir=row.get("rank_compute_dir"),
                        profile=row.get("moe_comm_profile") or None,
                        ops=row.get("moe_op_layout") or [],
                    )
                    moe_workload_manifest.write_manifest(
                        run_dir / moe_workload_manifest.MANIFEST_NAME,
                        df_manifest,
                    )
            tensor_count, op_count, asset_sha = summaries[marker]
            graph_dir = None
            if high_fidelity and family == "moe" and graph_error is None:
                graph_dir = target_workload.parent / f"{phase}_graph"
                try:
                    graphs = generate_moe_graph.compile_assets(
                        route_plan_dir=Path(row["route_plan_dir"]),
                        comm_spec_path=Path(graph_options["comm_spec"]),
                        dispatcher_path=Path(graph_options["dispatcher"]),
                        profile_path=Path(graph_options["profile"]),
                        timing_path=(
                            Path(graph_options["timing"])
                            if graph_options.get("timing") else None
                        ),
                        workload=target_workload,
                        output_dir=graph_dir,
                    )
                    if any(node.kind == "GPU_ATTENTION" and node.duration_ns <= 0
                           for graph in graphs for node in graph.nodes):
                        raise ValueError("graph timing is missing a positive attention duration")
                except (OSError, ValueError) as exc:
                    graph_error = str(exc)
                    graph_dir = None
                else:
                    target_workload = graph_dir / "workload.txt"
            entry = {
                "run_id": row["run_id"],
                "phase": phase,
                "compute_profile": str(profile_path),
                "dataflow_dir": str(run_dir.resolve()),
                "workload": str(target_workload.resolve()),
                "schema_version": 1,
                "dataflow_schema": 1 if high_fidelity else None,
                "branch": "dataflow" if high_fidelity else "legacy",
                "high_fidelity": bool(high_fidelity),
                "mtu": DATAFLLOW_MTU if high_fidelity else None,
                "dataflow_asset_sha256": asset_sha or None,
                "four_d_source": four_d_source if high_fidelity else None,
                "four_d_input_sha256": four_d_sha or None,
                "rank0_tensors": tensor_count,
                "rank0_ops": op_count,
                "pp": pp,
                "tp": tp,
                "ep": ep,
                "moe_workload_version": 3 if graph_dir else row.get("moe_workload_version", 1),
                "high_fidelity_error": graph_error,
                "moe_graph_dir": str(graph_dir.resolve()) if graph_dir else None,
                "graph_profile": graph_options.get("profile") if graph_dir else None,
                "ep_matrix_dir": row.get("ep_matrix_dir"),
                "rank_compute_dir": row.get("rank_compute_dir"),
                "route_plan_dir": row.get("route_plan_dir"),
                "moe_op_layout": row.get("moe_op_layout"),
                "moe_comm_profile": row.get("moe_comm_profile"),
                "moe_comm_profile_csv": row.get("moe_comm_profile_csv"),
                "moe_guard_bound_ns": row.get("moe_guard_bound_ns"),
                "moe_validation": row.get("moe_validation"),
                "moe_workload_manifest": (
                    str((run_dir / moe_workload_manifest.MANIFEST_NAME).resolve())
                    if version >= 2 and not graph_dir else
                    (None if graph_dir else row.get("moe_workload_manifest"))
                ),
                "moe_workload_manifest_sha256": (
                    moe_workload_manifest.file_sha256(
                        run_dir / moe_workload_manifest.MANIFEST_NAME)
                    if version >= 2 and not graph_dir else
                    (None if graph_dir else row.get("moe_workload_manifest_sha256"))
                ),
            }
            if high_fidelity:
                validate_dataflow_metadata(
                    entry,
                    dataflow_dir=run_dir,
                    world_size=int(row["world_size"]),
                    require_assets=True,
                    require_mtu=True,
                    require_four_d=True,
                    context=f"{row['run_id']}/{phase}",
                )
            index_rows.append(entry)

    index_path = root / "configs/manifests" / f"dataflow{args.sku_suffix}{out_suffix}.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in index_rows) + "\n"
    )
    executable_path = write_executable_index(
        root, args.sku_suffix, out_suffix, index_rows
    )
    if not args.separate_phases and high_fidelity:
        from merge_pd_dataflow import merge

        phases = {(entry["run_id"], entry["phase"]): entry for entry in index_rows}
        pd_entries = []
        cases = {row["run_id"]: row for row in reversed(rows)}
        for run_id, row in cases.items():
            if (run_id, "prefill") not in phases or (run_id, "decode") not in phases:
                raise SystemExit(f"{run_id} needs both phases or --separate-phases")
            pair = [phases[run_id, phase] for phase in ("prefill", "decode")]
            if any(entry.get("high_fidelity_error") ==
                   "CPU/remote weights lack a DataFlow service path" for entry in pair):
                pd_entries.append(dict(pair[0], phase="pd", high_fidelity_error=
                                       "CPU/remote weights lack a DataFlow service path"))
                continue
            have_graphs = all(entry.get("moe_graph_dir") for entry in pair)
            if not have_graphs and (row.get("moe_graph_inputs") or any(
                    entry.get("moe_workload_version", 1) > 1 for entry in pair)):
                pd_entries.append(dict(pair[0], phase="pd", high_fidelity_error=(
                    "combined execution requires corresponding phase graph assets")))
                continue
            pd_entries.append(merge(
                *pair, row, target_workloads / run_id / "pd",
                args.decode_steps, args.prompt_tokens, args.pd_timing,
            ))
        executable_path = root / "configs/manifests" / PD_MANIFEST.replace(
            "_df_pd", f"{args.sku_suffix}_df_pd{timing_suffix}" +
            (f"_c{args.weight_chunk_count}" if args.weight_chunk_count > 1 else ""))
        executable_path.write_text("".join(json.dumps(row) + "\n" for row in pd_entries))
    print("dataflow entries", len(index_rows))
    print("index", index_path)
    print("executable", executable_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
