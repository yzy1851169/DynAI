"""Run the supported Appendix D grid using the high-fidelity DSE runner."""
import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from itertools import product
import json
import os
import re
from pathlib import Path
import subprocess
from threading import Event, Thread

import run_dse_matrix as dse
from weight_tier_placement import PlacementCapacityError, prepare_cell

import run_artifacts


TOPOLOGIES = {
    (1, 1): None,
    (4, 1): None,
    (8, 1): "A1_B1",
    (1, 2): None,
    (4, 2): "A2",
    (8, 2): "B2",
}


def candidates(full_cross=False):
    shapes = [(8, 1, prompt, phase) for prompt, phase in
              product((2048, 8192, 32768), ("prefill", "decode"))]
    shapes += [(cards, nodes, 2048, "prefill") for cards, nodes in TOPOLOGIES
               if (cards, nodes) != (8, 1)]
    if full_cross:
        shapes = [(cards, nodes, prompt, phase)
                  for (cards, nodes), prompt, phase in
                  product(TOPOLOGIES, (2048, 8192, 32768), ("prefill", "decode"))]
    for family, hbm, (cards, nodes, prompt, phase) in product(
            dse.FAMILIES, (6, 4), shapes):
        topology = TOPOLOGIES[cards, nodes]
        row = dse.make_cell(stage="D", batch=1, model_family=family,
                            hbm_stacks=hbm, prompt_tokens=prompt, phase=phase,
                            topology=topology or f"{nodes}n{cards}g")
        yield dict(row, nodes=nodes, gpus_per_node=cards,
                   ratio=f"{6-hbm}:{hbm}", status="READY")


def preflight(cell, core_rows, manifests, runtime_library):
    if TOPOLOGIES[cell["gpus_per_node"], cell["nodes"]] is None:
        return dict(cell, status="UNSUPPORTED",
                    error="No compatible high-fidelity topology/workload in this DSE")
    shape = (cell["topology"], cell["model_family"], cell["batch"], cell["routing"])
    manifest = dse.executable_manifest_name(cell["prompt_tokens"], cell["decode_steps"])
    mode = "HBM_ONLY" if cell["hbm_stacks"] == 6 else "HBM_HBF_HYBRID"
    try:
        core = dse.core_row(core_rows, *shape)
        if manifest not in manifests:
            manifests[manifest], _ = dse.load_executable_rows(manifest)
        entry = dse.find_row(manifests[manifest], *shape, cell["phase"], mode=mode)
        world = cell["nodes"] * cell["gpus_per_node"]
        if int(core["world_size"]) != world or int(core["gpus_per_node"]) != cell["gpus_per_node"]:
            raise ValueError("Topology and manifest rank count disagree")
        cell.update({key: core["parallel"].get(key, 1) for key in ("tp", "pp", "ep", "dp", "cp")})
        if cell["tp"] * cell["pp"] * cell["ep"] * cell["dp"] * cell["cp"] != world:
            raise ValueError("Parallel mapping does not cover the topology")
        topology = Path(dse.resolve_topology_path(str(dse.REPO), str(dse.RES), cell["topology"]))
        workload = Path(entry["workload"])
        header = topology.read_text().splitlines()[0].split()
        if len(header) < 6 or not all(item.isdigit() for item in header[:5]):
            raise ValueError("Invalid network header")
        kind = workload.read_text().split()[0]
        if kind not in ("DISTRIBUTED_INFERENCE", "MICRO") and not kind.startswith("HYBRID_TRANSFORMER"):
            raise ValueError(f"Invalid workload header: {kind}")
        root = Path(entry["dataflow_dir"])
        assets = [root / "memory_topology.txt", topology, workload, dse.NS3_CONF_TEMPLATE]
        for rank in range(world):
            assets.extend(root / f"rank_{rank}" / name
                          for name in ("tensor_table.txt", "op_table.txt"))
        for path in assets:
            if not path.is_file():
                raise FileNotFoundError(path)
        try:
            plan = prepare_cell(dse, cell, entry, world)
        except PlacementCapacityError as error:
            return dict(cell, status="INFEASIBLE", error=str(error))
        assets.append(Path(plan["placement"]))
        if runtime_library:
            assets.append(runtime_library)
        digest = hashlib.sha256()
        for path in assets + [Path(plan["config"]), dse.RES / "configs/manifests" / manifest,
                              dse.REPO / "bin" / "SimAI_simulator", Path(dse.__file__), Path(__file__)]:
            stat = path.stat()
            if path in (Path(plan["config"]), Path(plan["placement"])):
                digest.update(path.read_bytes())
            else:
                digest.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}\n".encode())
        plan["fingerprint"] = digest.hexdigest()
        return plan
    except (SystemExit, OSError, ValueError, KeyError, IndexError) as error:
        return dict(cell, status="UNSUPPORTED", error=str(error))


def execute(cell, core_rows, args):
    path = dse.RUNS_DIR / cell["split_key"] / cell["cell_id"] / "metrics.json"
    if args.resume and path.is_file():
        previous = json.loads(path.read_text())
        if previous.get("status") == "OK" and previous.get("fingerprint") == cell["fingerprint"]:
            return dict(cell, **{k: v for k, v in previous.items() if k != "ratio"})
    try:
        metrics = dse.run_cell(cell, argparse.Namespace(
            resume=False, strict_paths=False, timeout=args.timeout), core_rows)
    except subprocess.TimeoutExpired:
        metrics = {"status": "TIMEOUT", "error": f"Exceeded {args.timeout} seconds"}
    except (Exception, SystemExit) as error:
        metrics = {"status": "FAILED", "error": str(error)}
    metrics["simulator_phase_ms"] = metrics.get("phase_ms")
    single = cell["nodes"] == cell["gpus_per_node"] == 1
    if metrics["status"] == "OK" and (
            not metrics.get("phase_ms") or (metrics["flows_completed"] == 0) != single):
        metrics.update(status="INCOMPLETE", error="Missing positive flow count or timing")
    if metrics["status"] != "OK":
        metrics["phase_ms"] = None
    result = {**cell, **metrics, "ratio": cell["ratio"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def monitor_rss(stop, peak):
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    # The subprocesses are launched by the executor's worker threads.
    while not stop.is_set():
        for thread in children.parent.parent.glob("*/children"):
            try:
                for pid in thread.read_text().split():
                    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            peak[0] = max(peak[0], int(line.split()[1]) * 1024)
            except (FileNotFoundError, ProcessLookupError):
                continue
        stop.wait(0.5)


def save_results(rows):
    def pair_key(row):
        return row["model"], row["topology"], row["prompt_tokens"], row["phase"]

    for row in rows:
        if row["status"] != "OK":
            continue
        log = (Path(row["source_log"]) if row.get("source_log") else
               dse.RUNS_DIR / row["split_key"] / row["cell_id"] / "simulator.log")
        match = re.search(r"\[SIMAI_FINISH\]\s+max_finish_tick_ns=(\d+)", log.read_text())
        row["completion_ms"] = int(match.group(1)) / 1e6 if match else None

    baselines = {pair_key(row): row for row in rows
                 if row["status"] == "OK" and row["hbm_stacks"] == 6}
    for row in rows:
        baseline = baselines.get(pair_key(row), {})
        for metric, speedup in (("phase_ms", "speedup"),
                                ("completion_ms", "completion_speedup")):
            base = baseline.get(metric)
            row[speedup] = round(base / row[metric], 4) if (
                row["status"] == "OK" and base and row.get(metric)) else None
        row["speedup_reason"] = ("" if row["speedup"] else
                                 "Result not accepted" if row["status"] != "OK" else
                                 "No accepted 0:6 baseline")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (dse.DATA_DIR / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--runtime-library", type=Path,
                        help="Isolated replacement for the simulator applications library")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan-only", action="store_true")
    action.add_argument("--summary-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full-cross", action="store_true")
    parser.add_argument("--supplement", action="store_true",
                        help="Reuse eight layered results and add the two missing topologies")
    parser.add_argument("--timeout", type=int, default=14400)
    args = parser.parse_args()
    batch = args.batch
    if Path(batch).name != batch or batch in ("", ".", ".."):
        parser.error("--batch must be a directory name")
    runtime_library = args.runtime_library
    if runtime_library:
        runtime_library = runtime_library.resolve(strict=True)
        if runtime_library.name != "libns3.36.1-applications-optimized.so":
            parser.error("--runtime-library must be a libns3 applications library")
        existing = os.environ.get("LD_LIBRARY_PATH")
        os.environ["LD_LIBRARY_PATH"] = str(runtime_library.parent) + (
            f":{existing}" if existing else "")
    dse.DATA_DIR = dse.RES / "runs/dse" / batch / "summary"
    dse.RUNS_DIR = dse.RES / "runs/dse" / batch
    dse.DSE_CONFIG_DIR = dse.DATA_DIR / "configs"
    run_artifacts.register(dse.DATA_DIR, writable=True)
    if (args.supplement or args.full_cross) and not args.summary_only:
        run_artifacts.register(dse.RUNS_DIR / "assets", writable=True)
    dse.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        rows = dse.load_jsonl(dse.DATA_DIR / "grid.jsonl")
        for row in rows:
            if row["status"] != "READY":
                continue
            metrics = dse.RUNS_DIR / row["split_key"] / row["cell_id"] / "metrics.json"
            if metrics.is_file():
                row.update(json.loads(metrics.read_text()))
        save_results(rows)
        return
    core_rows = dse.load_jsonl(dse.BASE_MANIFEST)
    manifests = {}
    reuse = {}
    if args.supplement or args.full_cross:
        from dse_regression_assets import EXTRA, key, prepare, read_reuse
        reuse = read_reuse(dse, args.full_cross)
        core_rows = prepare(dse, core_rows, args.full_cross)
        TOPOLOGIES.update(EXTRA)
        if args.full_cross:
            TOPOLOGIES[1, 1] = "SingleRank"
    rows = []
    for cell in candidates(args.full_cross):
        previous = reuse.get(key(cell)) if reuse else None
        if previous:
            rows.append({**cell, **previous, "cell_id": cell["cell_id"],
                         "topology": cell["topology"]})
        else:
            rows.append(dict(preflight(cell, core_rows, manifests, runtime_library),
                             disposition="NEW"))
    if reuse:
        assert sum(row["disposition"] == "REUSED" for row in rows) == (44 if args.full_cross else 8)
    assert len(rows) == len({r["cell_id"] for r in rows}) == (144 if args.full_cross else 44)
    dse.write_jsonl(dse.DATA_DIR / "grid.jsonl", rows)
    save_results(rows)
    print("Preflight:", dict(Counter(row["status"] for row in rows)), flush=True)
    if args.plan_only:
        return
    ready = [i for i, row in enumerate(rows) if row["status"] == "READY"]
    anchors = [i for i in ready if rows[i]["model_family"] == "moe"
               and rows[i]["topology"] == "A1_B1" and rows[i]["prompt_tokens"] == 2048
               and rows[i]["phase"] == "prefill"]

    if args.full_cross:
        anchors = [i for i in ready if rows[i]["topology"] in ("SingleRank", "R1_4", "R2_1")
                   and rows[i]["model_family"] == "moe" and rows[i]["phase"] == "decode"
                   and rows[i]["prompt_tokens"] == 2048 and rows[i]["hbm_stacks"] == 4]

    def run(indices, jobs):
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(execute, rows[i], core_rows, args): i for i in indices}
            for future in as_completed(futures):
                row = future.result()
                rows[futures[future]] = row
                print(row["cell_id"], row["status"], row.get("phase_ms"),
                      row.get("error") or "", flush=True)
                save_results(rows)

    peak, stop = [0], Event()
    monitor = Thread(target=monitor_rss, args=(stop, peak))
    monitor.start()
    try:
        run(anchors, max(1, len(anchors)))
    finally:
        stop.set()
        monitor.join()
    if not args.full_cross and (len(anchors) != 2 or any(rows[i]["status"] != "OK" for i in anchors)):
        raise SystemExit("Both 235B high-fidelity anchors must pass before launching the grid")
    rss_path = dse.DATA_DIR / "anchor_rss.json"
    anchor_fingerprints = [rows[i]["fingerprint"] for i in anchors]
    if peak[0]:
        rss_path.write_text(json.dumps({"fingerprints": anchor_fingerprints,
                                        "peak_rss_bytes": peak[0]}) + "\n")
    elif rss_path.is_file():
        sample = json.loads(rss_path.read_text())
        if sample["fingerprints"] == anchor_fingerprints:
            peak[0] = sample["peak_rss_bytes"]
    available = next(int(line.split()[1]) * 1024 for line in
                     Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    pending = sorted(set(ready) - set(anchors), key=lambda i: (
        rows[i]["prompt_tokens"], rows[i]["phase"] == "decode", rows[i]["nodes"]))
    jobs = min(len(os.sched_getaffinity(0)), max(1, len(pending)),
               max(1, int(0.8 * available / (1.5 * peak[0])))) if peak[0] else 1
    print(f"Launching {len(pending)} remaining cells with {jobs} workers; anchor peak RSS {peak[0]} bytes",
          flush=True)
    run(pending, jobs)


if __name__ == "__main__":
    run_artifacts.run_entry(main)
