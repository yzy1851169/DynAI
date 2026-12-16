"""Capacity allocation for dataflow's HBM, HBF and CPU weight tiers."""
from __future__ import annotations

from dataclasses import dataclass
import os


def staging_depth() -> int:
    """Number of staging slots reserved per rank.

    Two slots is the historical ledger and the shipped default; it caps HBF
    block lookahead coverage at 33% (2 of ~8.8 blocks per layer).
    SIMAI_STAGING_DEPTH=9 reserves a whole layer of block buffers and reaches
    100% coverage for a 0.26 GB HBM weight-capacity trade, but measured step
    time is unchanged (110.7 vs 110.8 ms at b=494), so it stays an OFAT arm.
    The simulator divides the same env value out of staging_bytes_per_gpu, so
    both sides must see the same setting.
    """
    try:
        depth = int(os.environ.get("SIMAI_STAGING_DEPTH", "2"))
    except ValueError:
        return 2
    return depth if depth >= 2 else 2


class PlacementCapacityError(ValueError):
    """The declared memory budgets cannot hold the requested placement."""


@dataclass(frozen=True)
class WeightBlock:
    block_id: int
    bytes: int
    first_use: int


@dataclass(frozen=True)
class RankBudget:
    rank: int
    node: int
    hbm_bytes: int
    non_weight_bytes: int
    weights: tuple
    weight_cap_bytes: int | None = None


def place_weights(ranks, hbf_bytes_by_node, cpu_bytes_by_node, alignment=32, shared_staging=False):
    """Return block homes and staging budgets for a complete rank set.

    CPU capacity None represents the unlimited host-memory configuration.
    Rank and block IDs provide a stable order when first-use indices tie.
    """
    if alignment <= 0:
        raise ValueError("weight alignment must be positive")

    def aligned(value):
        return ((value + alignment - 1) // alignment) * alignment

    ranks = sorted(ranks, key=lambda rank: rank.rank)
    if len({rank.rank for rank in ranks}) != len(ranks):
        raise ValueError("duplicate rank in weight placement")

    homes = {}
    staging = {}
    overflow = []
    hbf_remaining = dict(hbf_bytes_by_node)
    cpu_remaining = dict(cpu_bytes_by_node)
    def _rank_needs_spill(rank):
        cap = rank.hbm_bytes - rank.non_weight_bytes
        if rank.weight_cap_bytes is not None:
            cap = min(cap, rank.weight_cap_bytes)
        return sum(aligned(block.bytes) for block in rank.weights) > cap

    shared_bytes = 0
    if shared_staging and any(_rank_needs_spill(rank) for rank in ranks):
        # Shared staging holds SIMAI_STAGING_DEPTH block buffers for the whole
        # node pool; two is the historical ledger, more is the prefetch-depth
        # OFAT (a deeper buffer trades HBM weight capacity for HBF coverage).
        shared_bytes = staging_depth() * max((aligned(block.bytes) for rank in ranks
                                              for block in rank.weights), default=0)
    for rank in ranks:
        capacity = rank.hbm_bytes - rank.non_weight_bytes
        if rank.weight_cap_bytes is not None:
            if rank.weight_cap_bytes < 0:
                raise PlacementCapacityError(f"rank {rank.rank}: negative weight_cap_bytes")
            if rank.weight_cap_bytes > capacity:
                raise PlacementCapacityError(
                    f"rank {rank.rank}: requested hbm weight cap ({rank.weight_cap_bytes}) "
                    f"exceeds usable HBM ({capacity})"
                )
        blocks = sorted(rank.weights, key=lambda block: (block.first_use, block.block_id))
        if len({block.block_id for block in blocks}) != len(blocks):
            raise ValueError(f"duplicate weight block on rank {rank.rank}")
        if any(block.bytes <= 0 for block in blocks):
            raise ValueError(f"nonpositive weight block size on rank {rank.rank}")
        sizes = [aligned(block.bytes) for block in blocks]
        effective_cap = capacity if rank.weight_cap_bytes is None else min(capacity, rank.weight_cap_bytes)
        depth = staging_depth()
        staging[rank.rank] = shared_bytes or (depth * max(sizes) if sum(sizes) > effective_cap and sizes else 0)
        remaining = capacity - staging[rank.rank]
        if remaining < 0:
            raise PlacementCapacityError(f"rank {rank.rank}: HBM cannot hold non-weight tensors and staging")
        if rank.weight_cap_bytes is not None:
            remaining = min(remaining, rank.weight_cap_bytes)
        for block, size in zip(blocks, sizes):
            key = rank.rank, block.block_id
            if size <= remaining:
                homes[key] = "hbm"
                remaining -= size
            else:
                overflow.append((block.first_use, rank.rank, block.block_id, rank.node, block.bytes))

    for _, rank, block, node, size in sorted(overflow):
        if size <= hbf_remaining[node]:
            homes[rank, block] = "hbf"
            hbf_remaining[node] -= size
        else:
            cpu = cpu_remaining[node]
            if cpu is not None:
                if size > cpu:
                    raise PlacementCapacityError(f"node {node}: CPU weight capacity exceeded")
                cpu_remaining[node] -= size
            homes[rank, block] = "cpu"
    return homes, staging


def prepare_cell(dse, cell, entry, world, *, placement=None):
    """Materialize the default detailed-dataflow placement for one DSE cell."""
    import json
    from pathlib import Path
    import re
    import shutil
    from generate_single_card import CPU_LINK_LATENCY_NS, load_host_platform

    cards = cell["gpus_per_node"]
    hbm = cell["hbm_stacks"]
    sku = str(cell.get("gpu_sku") or dse.DEFAULT_SKU)
    total_stacks = int(dse.stack_model.stack_geometry(sku).stacks_per_gpu)
    mode = "HBM_ONLY" if (hbm == total_stacks and not cell.get("cpu_weights_only")) else "HBM_HBF_HYBRID"
    split = dse.stack_model.resolve_stack_split(
        sku, mode, hbm_stacks=hbm, gpus_per_node=cards,
        hbf_stack_capacity_gib=cell["stack_capacity_gib"],
        hbf_speed_grade=cell["speed_grade"])
    template = dse.template_config(cell["topology"], cell["model_family"],
                                   cell["batch"], cell["routing"], hbm, sku=sku)
    config = dse.read_ledger_inputs(template, cell["batch"])
    reserve = int(config["reserve_bytes_per_gpu"]) + cell.get("additional_reserve_bytes", 0)
    budget = int(split.hbm_capacity_bytes_per_gpu) - reserve
    kv = dse.kv_from_template(config, cell["batch"], cell["prompt_tokens"],
                             cell["decode_steps"])
    weight_source, _ = dse.reroot(config["weight_manifest_dir"])
    source = Path(entry["dataflow_dir"])
    path = dse.DSE_CONFIG_DIR / cell["cell_id"]
    dataflow = path / "dataflow"
    manifest = path / "weights"
    manifest.mkdir(parents=True, exist_ok=True)
    host = load_host_platform()
    dram = host["cpu_tier_read_bandwidth_Bps"]
    link = host["cpu_link_read_bandwidth_Bps"]
    host_capacity = host["host_dram_capacity_bytes_per_node"]
    rank_tables, rank_manifests, ranks = [], [], []
    passes = 1 if cell["phase"] == "prefill" else cell["decode_steps"]
    for rank in range(world):
        home = source / f"rank_{rank}"
        tensors = (home / "tensor_table.txt").read_text().splitlines()
        ops = (home / "op_table.txt").read_text()
        order = {}
        for inputs in re.findall(r"^op .*? inputs (\S+)", ops, re.M):
            for tensor in inputs.split(","):
                order.setdefault(tensor, len(order))

        layout = {}
        first = {}
        for line in tensors:
            if not line.startswith("tensor "):
                continue
            _, name, *fields = line.split()
            fields = dict(zip(fields[::2], fields[1::2]))
            match = re.fullmatch(r"w\.l\d+\.b(\d+)(?:\..*)?", name)
            if match:
                block = int(match[1])
                first[block] = min(first.get(block, len(order)), order.get(name, len(order)))
                continue
            key = name
            step = int(fields.get("bytes_per_pass", 0))
            size = int(fields["bytes"]) + step * passes
            if name.startswith("kv."):
                key = re.sub(r"\.prefill$", "", re.sub(r"\.(read|write)$", "", name))
                if key != name and ".read" in name:
                    size += step
            layout[key] = max(layout.get(key, 0), size)

        weights, lines = [], {}
        for line in (weight_source / f"rank_{rank}.txt").read_text().splitlines():
            if not line.startswith("layer "):
                continue
            fields = dict(zip(line.split()[::2], line.split()[1::2]))
            block = int(fields["block"])
            weights.append(WeightBlock(block, int(fields["bytes"]), first.get(block, len(order))))
            lines[block] = re.sub(r"\s+tier\s+\w+", "", line)
        if not set(first) <= lines.keys():
            raise ValueError(f"rank {rank}: tensor IDs do not match the weight manifest")
        actual_non_weight = sum(dse.align(x) for x in layout.values())
        reserved_kv = int(cell.get("kv_reservation_by_rank", {}).get(str(rank), 0))
        actual_kv = sum(dse.align(size) for name, size in layout.items()
                        if name.startswith("kv."))
        planned_non_weight = actual_non_weight + max(0, reserved_kv - actual_kv)
        weight_cap = cell.get("hbm_weight_cap_bytes")
        if weight_cap is None:
            wmode = cell.get("hbm_weight_mode", "max_fit")
            if wmode == "fixed_gb" and cell.get("hbm_weight_gb") is not None:
                weight_cap = int(round(float(cell["hbm_weight_gb"]) * 1_000_000_000))
            elif wmode == "ratio" and cell.get("hbm_weight_ratio") is not None:
                weight_cap = int(round(max(0, budget - planned_non_weight) * float(cell["hbm_weight_ratio"])))
        ranks.append(RankBudget(rank, rank // cards, budget, planned_non_weight, tuple(weights),
                                weight_cap_bytes=weight_cap))
        rank_tables.append(tensors)
        rank_manifests.append(lines)

    nodes = range((world + cards - 1) // cards)
    if placement is None:
        homes, staging = place_weights(
            ranks, dict.fromkeys(nodes, 0 if cell.get("cpu_weights_only") else
                                 int(split.hbf_capacity_bytes_per_node)),
            dict.fromkeys(nodes, host_capacity), shared_staging=True)
    else:
        homes = {(row["rank"], int(block)): tier for row in placement
                 for block, tier in row["blocks"].items()}
        staging = {row["rank"]: row["staging_bytes"] for row in placement}
        for rank in ranks:
            resident = sum(block.bytes for block in rank.weights
                           if homes[rank.rank, block.block_id] == "hbm")
            if resident + rank.non_weight_bytes + staging[rank.rank] > budget:
                raise PlacementCapacityError(f"rank {rank.rank}: fixed placement over HBM budget")

    allocations = []
    for rank in ranks:
        rid = rank.rank
        destination = dataflow / f"rank_{rid}"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / f"rank_{rid}/op_table.txt", destination / "op_table.txt")
        tensor_lines = []
        for line in rank_tables[rid]:
            match = re.match(r"tensor w\.l\d+\.b(\d+)(?:\.|\s)", line)
            if match:
                tier = homes[rid, int(match[1])]
                line = re.sub(r"\bhome \w+ cacheable [01]", f"home {tier} cacheable {int(tier != 'hbm')}", line)
            tensor_lines.append(line)
        (destination / "tensor_table.txt").write_text("\n".join(tensor_lines) + "\n")
        (manifest / f"rank_{rid}.txt").write_text("".join(
            f"{line} tier {homes[rid, block]}\n"
            for block, line in rank_manifests[rid].items() if homes[rid, block] != "hbm"))
        totals = dict.fromkeys(("hbm", "hbf", "cpu"), 0)
        for block in rank.weights:
            totals[homes[rid, block.block_id]] += block.bytes
        allocations.append(dict(rank=rid, node=rank.node, non_weight_bytes=rank.non_weight_bytes,
                                staging_bytes=staging[rid], resident_bytes=totals,
                                blocks={b.block_id: homes[rid, b.block_id] for b in rank.weights}))
    (path / "placement.json").write_text(json.dumps(allocations, indent=2) + "\n")
    (dataflow / "memory_topology.txt").write_text(
        f"schema_version 1\ntier hbm kind hbm scope per_gpu domain 0 capacity_bytes {budget} "
        f"bandwidth_Bps {int(split.hbm_bandwidth_Bps)} latency_ns 0 cache 1\n")
    out = path / "resolved.conf"
    stats = dse.RUNS_DIR / dse.split_key(split) / cell["cell_id"]
    worst = max(allocations, key=lambda r: r["non_weight_bytes"] + r["resident_bytes"]["hbm"])
    updates = dict(
        reserve_bytes_per_gpu=reserve,
        hbm_capacity_bytes_per_gpu=split.hbm_capacity_bytes_per_gpu,
        hbm_cache_capacity_bytes_per_gpu=0,
        hbm_resident_weight_bytes_per_gpu=worst["resident_bytes"]["hbm"],
        staging_bytes_per_gpu=max(staging.values()), kv_bytes_per_gpu=kv,
        activation_bytes_per_gpu=max(0, worst["non_weight_bytes"] - kv),
        weight_manifest_dir=manifest, stats_csv=stats / "hbf_stats.csv",
        capacity_per_stack_bytes=int(split.hbf_capacity_bytes_per_stack),
        stacks_per_node=int(split.hbf_stacks_per_node),
        page_size_bytes=cell["page_size_bytes"], cache_buffer_size_bytes=cell["page_size_bytes"],
        same_bank_sense_interval_us=cell["nand_sense_us"],
        nand_sense_service_time_us=cell["nand_sense_us"],
        max_outstanding_commands=cell["max_outstanding"])
    if split.hbf_stacks_per_node:
        updates.update(host_channels=split.hbf_host_channels_per_node,
                       channels_per_stack=split.hbf_channels_per_stack,
                       host_channel_read_bandwidth_Bps=int(split.hbf_host_channel_read_bandwidth_Bps),
                       host_interface_read_bandwidth_Bps=int(split.hbf_host_interface_read_bandwidth_Bps_per_node),
                       speed_grade=split.hbf_speed_grade)
    text = dse.override(template.read_text(), updates, cell["cell_id"])
    text += (f"\ncpu_tier_capacity_bytes_per_node {host_capacity or 'unlimited'}\n"
             f"cpu_tier_read_bandwidth_Bps {dram}\ncpu_link_read_bandwidth_Bps {link}\n"
             f"cpu_link_latency_ns {CPU_LINK_LATENCY_NS}\ncpu_tier_stats_csv {stats / 'cpu_tier_stats.csv'}\n")
    out.write_text(text)
    total = {tier: sum(r["resident_bytes"][tier] for r in allocations)
             for tier in ("hbm", "hbf", "cpu")}
    return dict(cell, mode=mode, config=str(out), dataflow_source=str(dataflow),
                placement=str(path / "placement.json"), split_key=dse.split_key(split),
                hbf_stacks=int(split.hbf_stacks_per_gpu), world_size=world,
                kv_bytes_per_gpu=kv, manifest=dse.executable_manifest_name(cell["prompt_tokens"], cell["decode_steps"]),
                hbm_cache_capacity_bytes_per_gpu=0, staging_bytes_per_gpu=max(staging.values()),
                budget_bytes_per_gpu=budget, capacity_verdict="FEASIBLE",
                weight_bytes_per_gpu=max(sum(b.bytes for b in r.weights) for r in ranks),
                **{f"{tier}_resident_bytes": count for tier, count in total.items()})
