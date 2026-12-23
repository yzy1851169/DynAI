"""Join a pair of generated Dataflow workloads on their existing GPU ranks."""

import json
import math
import shutil
from pathlib import Path

from legacy import generate_core_workloads as core
from generate_pd_dataflow import MODELED_TIMING


def header_fields(header):
    words = header.split()
    return dict(zip(words[1::2], words[2::2]))


def parse_table(path):
    return [dict(zip(line.split()[2::2], line.split()[3::2]), id=line.split()[1])
            for line in path.read_text().splitlines()[1:]]


def table_line(kind, row):
    return " ".join([kind, row["id"]] + [
        str(part) for key, value in row.items() if key != "id" for part in (key, value)
    ])


def timing_rows(rows, profile, model, phase, batch, context, timing):
    peak = profile["hardware"]["peak_bfloat16_flops"]
    tokens = batch * context if phase == "prefill" else batch
    tp = profile["tp"]
    hidden = model["hidden_size"]
    queries = context if phase == "prefill" else 1
    attention = 4.0 * batch * queries * context * hidden / tp
    if model.get("num_experts"):
        flops_by_op = {
            "attention": attention + 2.0 * tokens * core.moe_attention_params(model) / tp,
            "moe_route": 2.0 * tokens * hidden * model["num_experts"] / tp,
            "moe_expert": 2.0 * tokens * model.get("num_experts_per_tok", core.TOP_K)
            * core.moe_expert_params(model) / profile["ep"],
        }
    else:
        flops_by_op = {"attention": attention + 2.0 * tokens * core.dense_layer_params(model) / tp}
    for line in rows:
        cells = line.split()
        name = cells[0]
        op = next((key for key in ("moe_route", "moe_expert") if name.startswith(key)),
                  "attention")
        if timing == "moe_graph" or name.startswith("moe_dispatch"):
            yield cells
            continue
        flops = flops_by_op[op]
        if timing == "baseline":
            cells[2] = str(max(1, math.ceil(1e9 * flops / (peak * 0.65))))
            yield cells
            continue
        floor, ceiling, saturation, launch, context_block = MODELED_TIMING[phase][op]
        parallel_rows = tokens * math.ceil(context / context_block) if context_block else tokens
        eta = floor + (ceiling - floor) * min(1.0, (parallel_rows - 1) / (saturation - 1))
        cells[2] = str(max(1, math.ceil(launch + 1e9 * max(0, flops) / (peak * eta))))
        yield cells


def merge(prefill, decode, core_row, target, steps, prompt, timing="modeled"):
    p_work = Path(prefill["workload"]).read_text().splitlines()
    d_work = Path(decode["workload"]).read_text().splitlines()
    p_header, d_header = (header_fields(lines[0]) for lines in (p_work, d_work))
    if p_header["stage_sizes:"] != d_header["stage_sizes:"] or len(p_work) != len(d_work):
        raise ValueError("P/D phase layouts differ")
    p_root, d_root = (Path(entry["dataflow_dir"]) for entry in (prefill, decode))
    model = json.loads(Path(core_row["model_config"]).read_text())
    batch = int(core_row["workload"]["batch"])
    p_profile, d_profile = (json.loads(Path(entry["compute_profile"]).read_text())
                            for entry in (prefill, decode))
    if p_profile["kv_seq_len"] != prompt or p_profile["batch"] != batch:
        raise ValueError("prefill profile shape disagrees with the requested prompt and batch")
    timing = "moe_graph" if prefill.get("moe_graph_dir") else timing
    p_rows = list(timing_rows(p_work[2:], p_profile, model, "prefill", batch, prompt, timing))
    d_rows = [list(timing_rows(d_work[2:], d_profile, model, "decode", batch,
                               prompt + step, timing)) for step in range(steps)]
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p_root / "memory_topology.txt", target / "memory_topology.txt")
    (target / "decode_compute.txt").write_text("".join(
        " ".join(cells[2] for cells in step) + "\n" for step in d_rows))
    (target / "compute_profile.json").write_text(json.dumps({
        "method": timing,
        "source": "separate phase graphs" if prefill.get("moe_graph_dir")
        else "built-in sensitivity assumptions",
        "parameters": MODELED_TIMING, "prefill": prefill["compute_profile"],
        "decode": decode["compute_profile"], "decode_steps": steps,
    }, indent=2) + "\n")
    pp_bytes = d_header["pp_comm:"]
    p_header.update({"dataflow_dir:": str(target), "passes:": str(steps + 1),
                     "pd_local_steps:": str(steps), "pd_decode_pp_bytes:": pp_bytes})
    if decode.get("moe_graph_dir"):
        p_header["pd_decode_graph_dir:"] = decode["moe_graph_dir"]
    ep_sources = [h.get("ep_matrix_dir:") for h in (p_header, d_header)]
    if p_header["ep:"] != "1" and all(ep_sources):
        ep_target = target / "ep"
        ep_target.mkdir(exist_ok=True)
        p_header["ep_matrix_dir:"] = str(ep_target)
        for rank in range(core_row["world_size"]):
            output = []
            for offset, source in zip((0, len(p_rows)), ep_sources):
                for line in (Path(source) / f"rank_{rank}.csv").read_text().splitlines():
                    if line and not line.startswith("#"):
                        layer, rest = line.split(",", 1)
                        output.append(f"{int(layer) + offset},{rest}")
            (ep_target / f"rank_{rank}.csv").write_text("\n".join(output) + "\n")
    for cells in d_rows[0]:
        cells[0] += ".decode"
    for rank in range(core_row["world_size"]):
        name = f"rank_{rank}"
        dest = target / name
        dest.mkdir(exist_ok=True)
        tensors, ops = {}, []
        prompt_kv = {}
        for phase, source, durations in (("prefill", p_root, p_rows), ("decode", d_root, d_rows[0])):
            duration = {cells[0]: cells[2] for cells in durations}
            offset = len(ops)
            ids = {}
            phase_tensors = parse_table(source / name / "tensor_table.txt")
            kv_writes = {tensor["id"]: tensor["bytes"] for tensor in phase_tensors
                         if tensor["id"].startswith("kv.") and tensor["id"].endswith(".write")}
            for tensor in phase_tensors:
                key = tensor["id"]
                if phase == "prefill" and key.startswith("kv.") and key.endswith(".read"):
                    continue
                if tensor["lifetime"] == "persistent":
                    # Chunked weights have distinct IDs. An unchunked weight
                    # may coincide with chunk zero only in historical assets.
                    ids[key] = key
                elif key.startswith("kv."):
                    stem, direction = key.rsplit(".", 1)
                    ids[key] = key
                    if phase == "prefill":
                        prompt_kv[stem] = tensor["bytes"]
                        ids[key] = stem + ".prefill.write"
                    elif direction == "read":
                        tensor["bytes"] = prompt_kv[stem]
                        tensor["bytes_per_pass"] = kv_writes[stem + ".write"]
                else:
                    ids[key] = f"{key}.{phase}"
                tensor["id"] = ids[key]
                if int(tensor["producer"]) >= 0:
                    tensor["producer"] = int(tensor["producer"]) + offset
                tensors[tensor["id"]] = tensor
            for op in parse_table(source / name / "op_table.txt"):
                if phase == "decode":
                    op["id"] += ".decode"
                op["compute_ns"] = duration[op["id"]]
                for field in ("inputs", "outputs"):
                    op[field] = ",".join(ids[key] for key in op[field].split(",") if key in ids) or "-"
                if phase == "decode" and op["deps"] != "-":
                    op["deps"] = ",".join(key + ".decode" for key in op["deps"].split(","))
                ops.append(op)
        (dest / "tensor_table.txt").write_text("schema_version 1\n" + "\n".join(
            table_line("tensor", tensor) for tensor in tensors.values()) + "\n")
        (dest / "op_table.txt").write_text("schema_version 1\n" + "\n".join(
            table_line("op", op) for op in ops) + "\n")
    workload = target / "workload.txt"
    columns = " ".join(f"{key} {value}" for key, value in p_header.items())
    rows = p_rows + d_rows[0]
    workload.write_text(f"DISTRIBUTED_INFERENCE {columns}\n{len(rows)}\n" +
                        "\n".join(" ".join(cells) for cells in rows) + "\n")
    result = dict(prefill, phase="pd", workload=str(workload), dataflow_dir=str(target),
                  decode_steps=steps, passes=steps + 1, pd_placement="local",
                  pd_timing=timing, compute_profile=str(target / "compute_profile.json"))
    result["ep_matrix_dir"] = p_header.get("ep_matrix_dir:")
    result["pd_phase_ep_dirs"] = ep_sources
    result["pd_decode_row_offset"] = len(p_rows)
    result["pd_decode_graph_dir"] = decode.get("moe_graph_dir")
    result["high_fidelity_error"] = None
    result["expected_zero_flows"] = all(p_header[key] == "1" for key in (
        "model_parallel_NPU_group:", "pp:", "ep:"))
    return result
