#!/usr/bin/env python3
"""Exercise P/D Dataflow generation and optionally run the ns-3 smoke case."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import generate_pd_dataflow as pd
import generate_core_workloads as core
from merge_pd_dataflow import merge
from moe_execution_graph import Graph, Node, write_graphs
from simai_runner import run_simai

REPO = Path(__file__).resolve().parents[3]
NETWORK = REPO / "results/hbf/configs/topologies/A1_B1/network.txt"


def check_generation(root):
    model = root / "model.json"
    model.write_text(json.dumps({
        "num_hidden_layers": 2, "hidden_size": 256, "num_attention_heads": 8,
        "num_key_value_heads": 4, "intermediate_size": 512, "torch_dtype": "bfloat16",
    }))
    args = SimpleNamespace(
        model_config=model, network=NETWORK, out=root / "modeled", gpu="h20",
        prompt_tokens=128, decode_steps=3, timing="modeled",
        timing_parameters=None, memory_mode=None,
    )
    manifest = json.loads(pd.build(args).read_text())
    args.out, args.timing = root / "baseline", "baseline"
    baseline = json.loads(pd.build(args).read_text())
    profile = json.loads(Path(manifest["compute_profile"]).read_text())
    fixed = json.loads(Path(baseline["compute_profile"]).read_text())
    assert profile["prefill"]["ops"]["attention"]["compute_ns"] != (
        fixed["prefill"]["ops"]["attention"]["compute_ns"]
    )
    assert profile["decode"][0]["ops"]["attention"]["efficiency"] < (
        profile["decode"][1]["ops"]["attention"]["efficiency"]
    )
    shard_bytes = 2 * profile["prefill"]["new_kv_bytes_per_layer"]
    assert manifest["handoffs"] == [
        {"src": rank, "dst": rank + 4, "bytes": shard_bytes} for rank in range(4)
    ]
    hbm, hbf = (Path(manifest["arms"][mode]["workload"]) for mode in ("HBM_ONLY", "HBF_ONLY"))
    workload = hbm.read_text().splitlines()[2:]
    assert workload == hbf.read_text().splitlines()[2:]
    times = {line.split()[0]: int(line.split()[2]) for line in workload}
    for rank in range(8):
        directory = Path("dataflow") / f"rank_{rank}"
        table = hbm.parent / directory / "tensor_table.txt"
        assert table.read_bytes() == (hbf.parent / directory / table.name).read_bytes()
        assert table.read_bytes() == (args.out / "HBM_ONLY" / directory / table.name).read_bytes()
        for line in table.with_name("op_table.txt").read_text().splitlines()[1:]:
            _, op_id, _, _, _, ns, *_ = line.split()
            assert int(ns) == times[op_id]
        if rank >= 4:
            sizes = [int(match) for match in re.findall(
                r"^tensor kv\.0\.decode_\d+\.read bytes (\d+)", table.read_text(), re.M
            )]
            assert sizes == [step["kv_bytes_per_layer"] for step in profile["decode"]]
            assert sizes == [16384, 16512, 16640]

    # Exercise the EP=1 MoE generator and assert TP-reduced expert rows.
    config = json.loads(model.read_text())
    config.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)
    args.model_config = root / "moe_model.json"
    args.model_config.write_text(json.dumps(config))
    args.out, args.timing = root / "moe", "modeled"
    moe = json.loads(pd.build(args).read_text())
    workload = Path(moe["arms"]["HBM_ONLY"]["workload"]).read_text()
    assert re.search(r"^moe_expert_0\.decode_0 0 \d+ ALLREDUCE ", workload, re.M)
    config.pop("num_experts")
    config["num_key_value_heads"] = 8
    args.model_config = root / "cross_node_model.json"
    args.model_config.write_text(json.dumps(config))
    args.network = NETWORK.parent.parent / "B2/network.txt"
    args.out, args.memory_mode = root / "cross_node", ["HBM_ONLY"]
    cross_node = json.loads(pd.build(args).read_text())
    assert cross_node["tp"] == 8
    assert [(pair["src"], pair["dst"]) for pair in cross_node["handoffs"]] == [
        (rank, rank + 8) for rank in range(8)
    ]
    return manifest, moe, cross_node


def check_ns3(root, manifest, simulator):
    for arm, settings in manifest["arms"].items():
        workdir = root / arm
        metrics = run_simai(
            repo_root=REPO, workdir=workdir, workload=settings["workload"],
            hbf_config=settings["hbf_config"], topology=manifest["network"],
            ns3_conf_template=REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf",
            run_id=arm, phase="pd", expected_passes=1, mtu=1024, simulator=simulator,
            extra_env={"SIMAI_OP_OVERLAP_ALPHA": "0"}, timeout=90,
        )
        assert metrics["status"] == "OK", metrics
        assert metrics["returncode"] == 0
        assert metrics["fct_rows"] == metrics["expected_flows"] > 0
        log = (workdir / "simulator.log").read_text()
        sent = sorted(tuple(map(int, match)) for match in re.findall(
            r"\[PD_KV_SEND\] rank=(\d+) dst=(\d+) bytes=(\d+)", log
        ))
        assert sent == [(pair["src"], pair["dst"], pair["bytes"])
                        for pair in manifest["handoffs"]]
        received = sorted(tuple(map(int, match)) for match in re.findall(
            r"\[PD_KV_RECV\] rank=(\d+) bytes=(\d+) tick=\d+ hbm_ready=(\d+)", log
        ))
        assert [(rank, size) for rank, size, _ in received] == [
            (pair["dst"], pair["bytes"]) for pair in manifest["handoffs"]
        ]
        starts = sorted(tuple(map(int, match)) for match in re.findall(
            r"\[PD_DECODE_START\] rank=(\d+) tick=(\d+)", log
        ))
        assert [rank for rank, _ in starts] == [rank for rank, _, _ in received]
        assert min(tick for _, tick in starts) >= max(tick for _, _, tick in received)
        print(f"{arm}: {len(sent)} KV transfers, {metrics['fct_rows']} total FCT rows")


def check_phase_graphs(root, simulator):
    root.mkdir()
    model = root / "model.json"
    config = dict(num_hidden_layers=2, hidden_size=256, num_attention_heads=8,
                  num_key_value_heads=8, intermediate_size=512, num_experts=4,
                  num_experts_per_tok=2, moe_intermediate_size=128)
    model.write_text(json.dumps(config))
    network = root / "split_network.txt"
    network.write_text("4 2 1 1 3 H20\n2 3\n0 2 2400Gbps 0.000025ms 0\n"
                       "1 2 2400Gbps 0.000025ms 0\n2 3 200Gbps 0.0005ms 0\n")
    graphs = [root / phase for phase in ("prefill", "decode")]
    nodes = tuple(Node(i, "GPU_ATTENTION", i, "FORWARD", -1,
                       deps=(i - 1,) if i else (), duration_ns=100, sm_demand=1,
                       timing_scope="kernel_e2e", dataflow_op=i * 3) for i in range(2))
    for directory in graphs:
        write_graphs(directory, [Graph(0, 1, 1, 1, "FORWARD", "alltoallv", 1, 1, "fifo", nodes)])
    args = SimpleNamespace(
        model_config=model, network=network, out=root / "split", gpu="h20",
        prompt_tokens=4, decode_steps=3, timing="modeled", timing_parameters=None,
        memory_mode=["HBM_ONLY"], prefill_graph_dir=graphs[0], decode_graph_dir=graphs[1],
    )
    split = json.loads(pd.build(args).read_text())
    check_ns3(root / "split-runs", split, simulator)

    arm = split["arms"]["HBM_ONLY"]
    workload = Path(arm["workload"])
    df_dir = workload.parent / "dataflow"
    workload_rows = workload.read_text().splitlines()[2:]
    phases = []
    for rank, phase in enumerate(("prefill", "decode")):
        directory = root / f"local_{phase}"
        directory.mkdir()
        shutil.copytree(df_dir / f"rank_{rank}", directory / "rank_0")
        shutil.copyfile(df_dir / "memory_topology.txt", directory / "memory_topology.txt")
        header = ("DISTRIBUTED_INFERENCE model_parallel_NPU_group: 1 ep: 1 pp: 1 "
                  "all_gpus: 1 mode: 1 vpp: 1 ga: 1 passes: 1 pp_comm: 0 stage_sizes: 6 "
                  f"moe_workload_version: 3 moe_graph_dir: {graphs[rank]}")
        phase_workload = directory / "workload.txt"
        phase_workload.write_text(f"{header}\n6\n" +
                                  "\n".join(workload_rows[rank * 6:(rank + 1) * 6]) + "\n")
        profile = directory / "profile.json"
        profile.write_text(json.dumps(core.moe_batch_profile(
            config, 1, 1, [core.RequestShape(prompt_tokens=4)], phase, core.hardware_block("h20")
        )))
        phases.append(dict(workload=str(phase_workload), dataflow_dir=str(directory),
                           compute_profile=str(profile), moe_graph_dir=str(graphs[rank])))
    local = merge(*phases, dict(model_config=str(model), workload={"batch": 1}, world_size=1),
                  root / "local", 3, 4)
    assert local["expected_zero_flows"]
    network = root / "local_network.txt"
    network.write_text("3 1 1 1 2 H20\n1 2\n0 1 2400Gbps 0.000025ms 0\n"
                       "1 2 200Gbps 0.0005ms 0\n")
    metrics = run_simai(
        repo_root=REPO, workdir=root / "local-run", workload=local["workload"],
        hbf_config=arm["hbf_config"], topology=network,
        ns3_conf_template=REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf",
        run_id="local-graph", phase="pd", expected_passes=4, mtu=1024,
        simulator=simulator, expected_flows=0, timeout=30,
    )
    assert metrics["status"] == "OK", metrics
    assert metrics["flows_created"] == metrics["flows_completed"] == metrics["fct_rows"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="simai-pd-") as temp:
        root = Path(temp)
        dense, moe, cross_node = check_generation(root)
        if args.simulator:
            check_ns3(root / "dense-runs", dense, args.simulator)
            check_ns3(root / "moe-runs", moe, args.simulator)
            check_ns3(root / "cross-node-runs", cross_node, args.simulator)
            check_phase_graphs(root / "graphs", args.simulator)
    print("P/D Dataflow checks passed")


if __name__ == "__main__":
    main()
