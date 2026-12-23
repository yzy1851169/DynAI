#!/usr/bin/env python3
"""Generate the single-card single-model deployment on the 2x8 topology.

Every GPU owns one whole qwen3-moe-235b-a22b (TP=1/EP=1/PP=1), so one native
16-rank run executes 16 independent replicas on two 8-GPU nodes: the layer
sequence is identical on all ranks and no collective has more than one member,
which is what "single-card PP" means here (layers serialize on one card).

Memory arms
  hbm_stream  weights are *not* resident: every op is billed at HBM read
              bandwidth for the full local weight set (attention + all 128
              experts). That is the same byte set the HBF manifest read
              touches, so the two arms differ only in service rate. It is an
              idealised streaming lower bound, not a feasible 96 GB residency.
  hbf_only    weights resident in HBF (hbm=2 / hbf=4 stacks per GPU).
  hybrid      HBF backing with a 25% HBM weight cache (hbm=5 / hbf=1).

The input grid is explicit: each (ISL, OSL) shape gets one prefill workload
(passes=1) and one decode workload (passes=OSL, mean KV context ISL+OSL/2).
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_core_workloads as gen  # noqa: E402
import generate_experiment_assets as assets  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402

import run_artifacts

REPO = HERE.parents[1]
RES = REPO / "results" / "hbf"
OUT = RES / "runs/single_card"

MODEL_NAME = "qwen3-moe-235b-a22b"
WORLD = 16
GPUS_PER_NODE = 8
TP = 1
EP = 1
PP = 1
SKU = "h20_96g"
HBF_STACK_CAPACITY_GIB = 512.0
HBF_SPEED_GRADE = 2
DEFAULT_ISL = "128,512,1024,2048,4096,8192"
DEFAULT_OSL = "1,64,256"
# Host (CPU DRAM) to device link, per GPU. PCIe Gen5 x16 is ~64 GB/s; pass
# --host-link-gbps 900 for a C2C-class link, 32 for PCIe Gen4.
DEFAULT_HOST_LINK_GBPS = 64.0
# Per-GPU HBF capacity, in GiB of stack capacity. 512 is the current stack; the
# smaller values model the "HBF first, CPU overflow" placement of a future stack
# plan where one card's flash cannot hold the whole model.
DEFAULT_TIER_CAPACITIES = "512,384,256,128,64"

# Arm name -> memory mode. hbm_stream keeps HBM_ONLY (no HBF device traffic).
ARMS = {
    # Weights re-read from HBM at the HBM bandwidth: only meaningful as a lower
    # bound, because 467.6 GB cannot be resident in a 96 GB HBM.
    "hbm_stream": None,
    # Weights arrive from host memory over the CPU-GPU link every pass. This is
    # the actual "single-card weight streaming" configuration and the link, not
    # HBM, sets the service time.
    "hbm_stream_host": None,
    "hbf_only": "HBF_ONLY",
    "hybrid": "HBM_HBF_HYBRID",
}

TOPO_BY_SHAPE = {
    # (world_size, gpus_per_node) -> topology key under configs/topologies
    (8, 8): "A1_B1",
    (16, 8): "B2",
}


def topo_for(world, gpus_per_node):
    """Synthetic topology dict for one single-card deployment."""
    key = TOPO_BY_SHAPE.get((int(world), int(gpus_per_node)))
    if key is None:
        raise SystemExit(
            "no topology for world=%s gpus_per_node=%s (known: %s)"
            % (world, gpus_per_node,
               ", ".join("%dx%d" % shape for shape in TOPO_BY_SHAPE))
        )
    return {
        "key": key,
        "nodes": int(world) // int(gpus_per_node),
        "gpus_per_node": int(gpus_per_node),
        "world_size": int(world),
        "membership": ["B"],
        "dense_pp": 1,
        "moe_ep": EP,
    }


TOPO = topo_for(WORLD, GPUS_PER_NODE)

HOST_PLATFORM_TABLE = (
    HERE / "configs" / "host_platforms.json"
    if (HERE / "configs" / "host_platforms.json").is_file()
    else HERE.parent / "configs" / "host_platforms.json"
)
# Rounded single-direction line rate per PCIe lane, GB/s. Gen5 x16 lands on the
# 64 GB/s vendor figure; the raw 32 GT/s encoding implies ~63 GB/s.
PCIE_LANE_GBPS = {3: 0.985, 4: 1.969, 5: 4.0, 6: 7.877}
CPU_LINK_LATENCY_NS = 1000


def load_host_platform(name=None):
    """Resolve one host platform and re-derive its rates.

    The table stores both the primitives and the derived numbers so a reader
    can see the arithmetic; this function recomputes them and refuses to run
    when the two disagree, which keeps a hand-edited number from silently
    diverging from its provenance.
    """
    table = json.loads(HOST_PLATFORM_TABLE.read_text())
    name = name or table["default_platform"]
    if name not in table["platforms"]:
        raise SystemExit(
            "unknown host platform %s (choose from %s)"
            % (name, ", ".join(sorted(table["platforms"])))
        )
    platform = dict(table["platforms"][name])
    # MT/s x 8 B per transfer is MB/s per channel; scale to bytes/s.
    dram = (int(platform["sockets"]) * int(platform["dram_channels_per_socket"])
            * int(platform["dram_mt_s"]) * 8 * 1000000)
    generation = int(platform["pcie_generation"])
    if generation not in PCIE_LANE_GBPS:
        raise SystemExit("unsupported pcie_generation %s" % generation)
    link = int(round(PCIE_LANE_GBPS[generation] * int(platform["pcie_lanes"]) * 1e9))
    declared = platform.get("derived", {})
    if declared.get("cpu_tier_read_bandwidth_Bps") not in (None, dram):
        raise SystemExit(
            "host platform %s declares DRAM %s but the primitives give %d"
            % (name, declared["cpu_tier_read_bandwidth_Bps"], dram)
        )
    if declared.get("cpu_link_read_bandwidth_Bps") not in (None, link):
        raise SystemExit(
            "host platform %s declares link %s but the primitives give %d"
            % (name, declared["cpu_link_read_bandwidth_Bps"], link)
        )
    platform.update({
        "name": name,
        "cpu_tier_read_bandwidth_Bps": dram,
        "cpu_link_read_bandwidth_Bps": link,
    })
    return platform


def asset_model(config, tp=TP):
    """Model dict in the shape generate_experiment_assets already consumes."""
    return {
        "family": "moe",
        "num_layers": config["num_hidden_layers"],
        "hidden": config["hidden_size"],
        "q_heads": config["num_attention_heads"],
        "kv_heads": config["num_key_value_heads"],
        "head_dim": config["head_dim"],
        "moe_intermediate": config["moe_intermediate_size"],
        "experts": config["num_experts"],
        "top_k": config["num_experts_per_tok"],
        "dtype_bytes": gen.dtype_bytes(config),
        "tp": int(tp),
        "pp": 1,
    }


def load_model_config(repo, configs, model_name=None):
    """Reuse the frozen model config the core matrix already ships."""
    assets.prepare_model_configs(repo, configs)
    model_name = model_name or MODEL_NAME
    path = configs / "model_configs" / (model_name + ".json")
    if not path.exists():
        raise SystemExit(
            "no prepared model config for %s; prepare_model_configs only "
            "ships %s" % (model_name, ", ".join(sorted(p.stem for p in
                        (configs / "model_configs").glob("*.json"))))
        )
    return json.loads(path.read_text()), path


def full_weight_bytes_per_layer(config, tp=TP, ep=EP):
    """Attention plus *every* local expert: the bytes the HBF manifest reads.

    `moe_batch_profile` sizes the expert term with the expected number of
    touched experts, which collapses to top_k for a one-token decode step. The
    manifest-driven HBF path reads all local expert blocks, so billing the
    streaming arm with the touched count would compare two different byte sets.
    """
    dtype = gen.dtype_bytes(config)
    attention = gen.moe_attention_params(config) * dtype / tp
    experts = (config["num_experts"] // ep) * gen.moe_expert_params(config) * dtype / tp
    return int(attention), int(experts)


def stream_full_weights(profile, config, hardware, tp=TP, ep=EP,
                        bandwidth_bps=None, source="hbm"):
    """Bill each op at the bandwidth of the medium that supplies the weights.

    `source="hbm"`  the weights are re-read from HBM itself (4 TB/s). That is
                   only a lower bound for the memory side: 467.6 GB does not
                   fit in a 96 GB HBM, so this arm cannot be deployed.
    `source="host"` the weights arrive from host memory over the CPU-GPU link
                   every pass, which is what "weight streaming" physically
                   means when the model is larger than HBM. The link, not the
                   memory, sets the service time.

    Op time is `max(compute, bytes / bandwidth)`, i.e. layer-level
    double-buffering is assumed: the next layer streams while the current one
    computes. Without that overlap it would be the sum; the difference is
    bounded by the compute share and is reported in the notes.
    """
    bandwidth = bandwidth_bps if bandwidth_bps is not None \
        else hardware.get("hbm_bytes_per_second")
    if not bandwidth or bandwidth <= 0.0:
        raise SystemExit("weight streaming needs a positive bandwidth")
    attention_bytes, expert_bytes = full_weight_bytes_per_layer(config, tp, ep)
    route_bytes = int(profile["route_bytes_per_layer"])

    def step(compute_ns, nbytes):
        memory_ns = nbytes / bandwidth * 1e9
        return max(1, int(math.ceil(max(float(compute_ns), memory_ns))))

    for layer in profile["layers"].values():
        layer["attention_step_ns"] = step(layer["attention_compute_ns"], attention_bytes)
        layer["moe_route_step_ns"] = step(layer["moe_route_compute_ns"], route_bytes)
        layer["moe_expert_step_ns"] = step(layer["moe_expert_compute_ns"], expert_bytes)
    profile["weight_bytes_per_layer"] = attention_bytes + expert_bytes
    profile["attention_weight_bytes_per_layer"] = attention_bytes
    profile["expert_weight_bytes_per_layer"] = expert_bytes
    profile["weight_stream_source"] = source
    profile["weight_stream_bandwidth_Bps"] = float(bandwidth)
    profile["memory_billing"] = "generator_full_weight_%s_stream" % source
    return profile


def build_profile(config, hardware, isl, osl, phase):
    """Prefill or decode roofline for one shape; memory stays unfolded."""
    if phase == "prefill":
        requests = [gen.RequestShape(prompt_tokens=int(isl))]
        passes = 1
    else:
        context = max(1, int(isl) + int(osl) // 2)
        requests = [gen.RequestShape(prompt_tokens=context)]
        passes = max(1, int(osl))
    profile = gen.moe_batch_profile(
        config, TP, EP, requests, phase, hardware, fold_memory=False
    )
    return profile, passes


def write_phase(workload, config, profile, passes, unused_ep_dir):
    stage_sizes = [len(profile["layers"]) * 3]
    lines = gen.write_workload(
        workload,
        "moe",
        profile,
        TP,
        EP,
        PP,
        WORLD,
        stage_sizes,
        unused_ep_dir,
        0,
        config["hidden_size"],
        passes=passes,
    )[1]
    if len(lines) != stage_sizes[0]:
        raise SystemExit(
            "workload %s wrote %d ops, expected %d"
            % (workload, len(lines), stage_sizes[0])
        )
    return stage_sizes[0]


def annotate_manifest(path, resident_layers):
    """Mark every block of layer >= resident_layers as `tier cpu`.

    Placement is decided here, not in C++: the simulator only reads the tier,
    so a run is reproducible from its manifest alone.
    """
    lines = path.read_text().splitlines()
    out = []
    moved = 0
    for line in lines:
        if not line or line.startswith("#"):
            out.append(line)
            continue
        fields = line.split()
        layer = int(fields[1])
        if layer >= resident_layers:
            line = line + " tier cpu"
            moved += 1
        out.append(line)
    path.write_text("\n".join(out) + "\n")
    return moved


def write_weight_manifests(config, model, directory, topo=None,
                           resident_layers=None):
    """One manifest per global rank with all 128 experts (EP=1).

    `resident_layers` switches the manifest from "everything on HBF" to the
    HBF-first placement used by the CPU overflow tier.
    """
    topo = topo or TOPO
    mappings = assets.rank_mapping(topo, "moe", model)
    if len(mappings) != topo["world_size"]:
        raise SystemExit("rank mapping produced %d ranks, expected %d"
                         % (len(mappings), topo["world_size"]))
    total_bytes = 0
    blocks = 0
    moved = 0
    for mapping in mappings:
        path = directory / ("rank_%d.txt" % mapping["global_rank"])
        total_bytes, blocks = assets.write_weight_manifest(
            path, "moe", model, mapping, topo
        )
        if resident_layers is not None:
            moved = annotate_manifest(path, resident_layers)
    return total_bytes, blocks, moved


def split_for(mode, gpus_per_node=None, stack_capacity_gib=None):
    return stack_model.resolve_stack_split(
        SKU,
        mode,
        gpus_per_node=int(gpus_per_node or GPUS_PER_NODE),
        hbf_stack_capacity_gib=float(stack_capacity_gib or HBF_STACK_CAPACITY_GIB),
        hbf_speed_grade=HBF_SPEED_GRADE,
    )


def hbf_wire_rate_bps(split):
    """Per-GPU HBF service rate actually modelled by the C++ read path.

    The node pool is NAND-bound (measured: nand_sense_utilization 1.000 while
    the host interface sits at 0.341), so the per-GPU share is
    `stacks_per_gpu x per-stack NAND peak`, capped by the host interface when
    that is smaller. Getting this from the same budget the resolved config uses
    keeps the analytical tier arm consistent with the simulated HBF arm.
    """
    budget = assets.hbf_budget(split)
    per_stack = (
        split.hbf_channels_per_stack
        * budget["banks_per_channel"]
        * budget["page_size_bytes"]
        / (budget["bank_sense_service_us"] * 1e-6)
    )
    nand = per_stack * split.hbf_stacks_per_gpu
    iface = (split.hbf_host_interface_read_bandwidth_Bps_per_stack
             * split.hbf_stacks_per_gpu)
    return min(nand, iface), nand, iface


def tiered_hbf_cpu_profile(profile, config, capacity_bytes, hbf_bps, host_bps,
                           tp=TP, ep=EP):
    """HBF-first placement, CPU DRAM overflow, per-layer service time.

    Weights are placed layer by layer until the per-GPU HBF capacity is full;
    every remaining layer is served from host memory over the CPU-GPU link.
    Each op is billed at `max(compute, its tier's bytes / that tier's rate)`,
    i.e. the two tiers are independent media and overlap with compute.
    """
    attention_bytes, expert_bytes = full_weight_bytes_per_layer(config, tp, ep)
    layer_bytes = attention_bytes + expert_bytes
    route_bytes = int(profile["route_bytes_per_layer"])
    capacity = int(capacity_bytes)
    used = 0
    resident_layers = 0
    overflow_layers = 0
    resident_bytes = 0
    overflow_bytes = 0
    for layer in profile["layers"].values():
        if used + layer_bytes <= capacity:
            rate = hbf_bps
            used += layer_bytes
            resident_layers += 1
            resident_bytes += layer_bytes
            layer["weight_tier"] = "hbf"
        else:
            rate = host_bps
            overflow_layers += 1
            overflow_bytes += layer_bytes
            layer["weight_tier"] = "cpu"

        def step(compute_ns, nbytes, rate=rate):
            return max(1, int(math.ceil(max(float(compute_ns), nbytes / rate * 1e9))))

        layer["attention_step_ns"] = step(layer["attention_compute_ns"], attention_bytes)
        layer["moe_route_step_ns"] = step(layer["moe_route_compute_ns"], route_bytes)
        layer["moe_expert_step_ns"] = step(layer["moe_expert_compute_ns"], expert_bytes)

    profile["weight_bytes_per_layer"] = layer_bytes
    profile["attention_weight_bytes_per_layer"] = attention_bytes
    profile["expert_weight_bytes_per_layer"] = expert_bytes
    profile["memory_billing"] = "generator_tiered_hbf_cpu"
    profile["tier_placement"] = {
        "capacity_bytes": capacity,
        "hbf_rate_Bps": float(hbf_bps),
        "host_rate_Bps": float(host_bps),
        "layer_bytes": layer_bytes,
        "resident_layers": resident_layers,
        "overflow_layers": overflow_layers,
        "resident_bytes": resident_bytes,
        "overflow_bytes": overflow_bytes,
        "overflow_fraction": (overflow_bytes / (resident_bytes + overflow_bytes))
        if (resident_bytes + overflow_bytes) else 0.0,
    }
    return profile


def build_grid(args, config, hardware, model, topo=None, model_name=None):
    topo = topo or TOPO
    model_name = model_name or MODEL_NAME
    # Resolve once: the simulator runs with cwd=<workdir>, so any relative
    # manifest/config path written into the conf would not resolve.
    root = Path(args.out).resolve()
    run_artifacts.register(root, writable=True)
    weights_dir = root / "weights"
    manifest_bytes, manifest_blocks, _ = write_weight_manifests(
        config, model, weights_dir, topo
    )
    host = load_host_platform(args.host_platform)
    host_link_bps = (
        float(args.host_link_gbps) * 1e9
        if args.host_link_gbps
        else float(host["cpu_link_read_bandwidth_Bps"])
    )
    layer_bytes = sum(full_weight_bytes_per_layer(config))
    n_layers = int(config["num_hidden_layers"])

    isl_list = [int(value) for value in args.isl.split(",") if value.strip()]
    osl_list = [int(value) for value in args.osl.split(",") if value.strip()]
    arms = [value.strip() for value in args.mode.split(",") if value.strip()]
    tier_capacities = [
        int(value) for value in str(args.tier_capacities).split(",") if value.strip()
    ]
    unknown = [arm for arm in arms if arm not in ARMS and arm != "hbf_cpu_tier"]
    if unknown:
        raise SystemExit("unknown arm(s): %s (choose from %s plus hbf_cpu_tier)"
                         % (", ".join(unknown), ", ".join(ARMS)))

    # Expand the tiered placeholder into one arm per per-GPU HBF capacity.
    expanded = []
    for arm in arms:
        if arm == "hbf_cpu_tier":
            expanded.extend(("%s%dg" % (args.tier_arm_prefix, cap), cap)
                            for cap in tier_capacities)
        else:
            expanded.append((arm, None))

    grid = []
    for arm, tier_cap_gib in expanded:
        # Tier arms run the C++ CPU tier by default; `--tier-analytic-only`
        # keeps the old closed-form rewrite for comparison.
        tier_cpp = tier_cap_gib is not None and not args.tier_analytic_only
        tier_cap_bytes = int(tier_cap_gib) * (1 << 30) if tier_cpp else None
        resident_layers = None
        overflow_fraction = None
        overflow_threshold = None
        arm_weights = weights_dir
        cap_per_stack = None
        if tier_cpp:
            mode = "HBF_ONLY"
            split = split_for(mode, topo["gpus_per_node"],
                              args.hbf_stack_capacity_gib)
            hbf_bps, _, _ = hbf_wire_rate_bps(split)
            resident_layers = min(n_layers, tier_cap_bytes // layer_bytes)
            arm_weights = root / "weights" / arm
            write_weight_manifests(config, model, arm_weights, topo,
                                   resident_layers)
            cap_per_stack = tier_cap_bytes // split.hbf_stacks_per_gpu
            overflow_fraction = ((n_layers - resident_layers) * layer_bytes
                                 / float(layer_bytes * n_layers))
            overflow_threshold = host_link_bps / hbf_bps
        else:
            mode = ARMS.get(arm)
            split = split_for(mode, topo["gpus_per_node"],
                              args.hbf_stack_capacity_gib) if mode else None
            if tier_cap_gib is not None:
                # HBF-first placement: capacity and rate come from the
                # HBF_ONLY split, the overflow is served from host memory.
                tier_split = split_for("HBF_ONLY", topo["gpus_per_node"],
                                       args.hbf_stack_capacity_gib)
                hbf_bps, _, _ = hbf_wire_rate_bps(tier_split)
        for isl in isl_list:
            for osl in osl_list:
                shape = "isl%d_osl%d" % (isl, osl)
                shape_dir = root / "workloads" / arm / shape
                shape_dir.mkdir(parents=True, exist_ok=True)
                prefill_profile, prefill_passes = build_profile(
                    config, hardware, isl, osl, "prefill"
                )
                decode_profile, decode_passes = build_profile(
                    config, hardware, isl, osl, "decode"
                )
                if arm == "hbm_stream":
                    stream_full_weights(prefill_profile, config, hardware)
                    stream_full_weights(decode_profile, config, hardware)
                elif arm == "hbm_stream_host":
                    stream_full_weights(
                        prefill_profile, config, hardware,
                        bandwidth_bps=host_link_bps, source="host",
                    )
                    stream_full_weights(
                        decode_profile, config, hardware,
                        bandwidth_bps=host_link_bps, source="host",
                    )
                elif tier_cap_gib is not None and not tier_cpp:
                    capacity = tier_cap_gib * (1 << 30)
                    tiered_hbf_cpu_profile(
                        prefill_profile, config, capacity, hbf_bps, host_link_bps
                    )
                    tiered_hbf_cpu_profile(
                        decode_profile, config, capacity, hbf_bps, host_link_bps
                    )
                unused_ep = shape_dir / "ep_unused"
                prefill_ops = write_phase(
                    shape_dir / "prefill.txt", config, prefill_profile,
                    prefill_passes, unused_ep
                )
                write_phase(
                    shape_dir / "decode.txt", config, decode_profile,
                    decode_passes, unused_ep
                )

                hbf_config = None
                cpu_tier = None
                if mode:
                    config_dir = root / "resolved" / arm / shape
                    config_dir.mkdir(parents=True, exist_ok=True)
                    hbf_config = config_dir / "single_card.conf"
                    stats_csv = root / "runs" / arm / shape / "hbf_stats.csv"
                    if tier_cpp:
                        cpu_tier = {
                            # None means "unlimited": the overflow study varies
                            # the link and DRAM bandwidth, not host capacity.
                            "capacity_bytes_per_node": (
                                int(host["host_dram_capacity_bytes_per_node"])
                                if host.get("host_dram_capacity_bytes_per_node")
                                else None),
                            "read_bandwidth_Bps": float(
                                host["cpu_tier_read_bandwidth_Bps"]),
                            "link_read_bandwidth_Bps": host_link_bps,
                            "link_latency_ns": CPU_LINK_LATENCY_NS,
                            "policy": "hbf_first",
                            "stats_csv": str(root / "runs" / arm / shape
                                             / "cpu_tier_stats.csv"),
                        }
                    text = assets.hbf_config_text(
                        topo,
                        split,
                        mode,
                        batch=1,
                        cache_fraction=assets.HYBRID_CACHE_FRACTION,
                        manifest_dir=arm_weights if tier_cpp else weights_dir,
                        stats_csv=stats_csv,
                        sequence=isl + osl,
                        model=model,
                        tp=TP,
                        ep=EP,
                        sequence_note="single card isl %d + osl %d" % (isl, osl),
                        capacity_per_stack_bytes=cap_per_stack,
                        cpu_tier=cpu_tier,
                        prompt_tokens=isl,
                    )
                    hbf_config.write_text(text)

                # Label the placement, not just the memory mode: hbm_stream and
                # hbm_stream_host both run without an HBF device, and each tier
                # capacity is a separate configuration, so a bare "HBM_ONLY"
                # would collapse them in the per-shape table.
                if tier_cap_gib is not None:
                    memory_mode = "HBF_CPU_TIER@%dG" % tier_cap_gib
                elif mode:
                    memory_mode = mode
                elif arm == "hbm_stream_host":
                    memory_mode = "HBM_STREAM_HOST"
                else:
                    memory_mode = "HBM_ONLY"
                grid.append({
                    "arm": arm,
                    "memory_mode": memory_mode,
                    "tier_backend": (
                        "cpp" if tier_cpp
                        else ("analytic" if tier_cap_gib is not None else None)
                    ),
                    "resident_layers": resident_layers,
                    "cpu_overflow_fraction": overflow_fraction,
                    "cpu_overflow_threshold": overflow_threshold,
                    "cpu_overflow_dominated": (
                        None if overflow_fraction is None
                        else bool(overflow_fraction > overflow_threshold)
                    ),
                    "cpu_tier": cpu_tier,
                    "host_platform": host["name"],
                    "isl": isl,
                    "osl": osl,
                    "shape": shape,
                    "prefill_workload": str(shape_dir / "prefill.txt"),
                    "decode_workload": str(shape_dir / "decode.txt"),
                    "hbf_config": str(hbf_config) if hbf_config else None,
                    "prefill_ops": prefill_ops,
                    "prefill_passes": prefill_passes,
                    "decode_passes": decode_passes,
                    "expected_flows": 0,
                    "topology": str(RES / "configs" / "topologies"
                                     / topo["key"] / "network.txt"),
                    "world": topo["world_size"],
                    "tp": TP,
                    "ep": EP,
                    "pp": PP,
                    "prefill_weight_bytes_per_layer": prefill_profile[
                        "weight_bytes_per_layer"],
                    "decode_weight_bytes_per_layer": decode_profile[
                        "weight_bytes_per_layer"],
                    "weight_stream_source": prefill_profile.get(
                        "weight_stream_source"),
                    "weight_stream_bandwidth_Bps": prefill_profile.get(
                        "weight_stream_bandwidth_Bps"),
                    "tier_capacity_gib": tier_cap_gib,
                    "tier_placement": prefill_profile.get("tier_placement"),
                    "host_link_gbps": host_link_bps / 1e9,
                    "host_link_gbps_overridden": bool(args.host_link_gbps),
                })

    payload = {
        "model": model_name,
        "world": topo["world_size"],
        "gpus_per_node": topo["gpus_per_node"],
        "topology": topo["key"],
        "tp": TP,
        "ep": EP,
        "pp": PP,
        "arms": arms,
        "isl": isl_list,
        "osl": osl_list,
        "weight_manifest_bytes_per_rank": manifest_bytes,
        "weight_manifest_blocks_per_rank": manifest_blocks,
        "hbm_bytes_per_second": hardware["hbm_bytes_per_second"],
        "runs": grid,
    }
    manifest = root / "grid.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "grid": str(manifest),
        "runs": len(grid),
        "topology": topo["key"],
        "weight_manifest_bytes_per_rank": manifest_bytes,
        "weight_manifest_blocks_per_rank": manifest_blocks,
    }, indent=1))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(REPO))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--model", default=MODEL_NAME,
                        help="model config name under <out>/configs/model_configs")
    parser.add_argument("--world", type=int, default=WORLD,
                        help="number of replicas = GPUs used")
    parser.add_argument("--gpus-per-node", type=int, default=GPUS_PER_NODE)
    parser.add_argument("--mode", default="hbm_stream,hbf_only",
                        help="comma list of hbm_stream,hbf_only,hybrid")
    parser.add_argument("--isl", default=DEFAULT_ISL)
    parser.add_argument("--osl", default=DEFAULT_OSL)
    parser.add_argument("--gpu", default="h20")
    parser.add_argument("--hbm-bytes-per-second", type=float, default=None)
    parser.add_argument(
        "--host-platform", default=None,
        help="host platform name from configs/host_platforms.json; defaults to "
             "the table's default_platform",
    )
    parser.add_argument(
        "--host-link-gbps", type=float, default=None,
        help="per-GPU CPU<->device link override; default comes from the host "
             "platform table (Gen5 x16 -> 64 GB/s)",
    )
    parser.add_argument(
        "--tier-capacities", default=DEFAULT_TIER_CAPACITIES,
        help="per-GPU HBF capacities in GiB for the hbf_cpu_tier arm",
    )
    parser.add_argument(
        "--tier-arm-prefix", default="tier",
        help="arm name prefix for the tier arms; use a distinct prefix when "
             "the C++ tier and the analytic comparison share one results tree",
    )
    parser.add_argument(
        "--tier-analytic-only", action="store_true",
        help="keep the closed-form tier rewrite instead of the C++ CPU tier; "
             "use only as a comparison arm",
    )
    parser.add_argument(
        "--hbf-stack-capacity-gib", type=float, default=HBF_STACK_CAPACITY_GIB,
        help="capacity of one HBF stack; the split and tier arms derive from it",
    )
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    config, config_path = load_model_config(
        repo, Path(args.out) / "configs", args.model
    )
    hardware = gen.hardware_block(
        args.gpu, hbm_bytes_per_second=args.hbm_bytes_per_second
    )
    model = asset_model(config)
    topo = topo_for(args.world, args.gpus_per_node)
    manifest = build_grid(args, config, hardware, model, topo, args.model)
    print("model_config %s" % config_path)
    return 0 if manifest.exists() else 1


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))