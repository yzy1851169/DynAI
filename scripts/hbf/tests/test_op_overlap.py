#!/usr/bin/env python3
"""Self-test for the op-level compute/memory overlap gate.

Builds a synthetic single-op dataflow case (no HBF, no collectives) so the
finish tick is exactly the op's own service time:

  serial      finish == mem + compute
  alpha=1     finish == max(mem, compute)      <- the legacy folded row

and proves that chunking the weight tensor into N slices changes neither the
serial finish nor the bytes billed, while alpha=1 still reaches max(). The
chunked manifest is produced by rewriting the tensor table with
`generate_dataflow.chunk_spans`, i.e. the same page arithmetic the generator
uses.

Run: python3 scripts/hbf/test_op_overlap.py
"""

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = REPO / "results" / "hbf"
sys.path.insert(0, str(HERE))

import generate_dataflow as gen_df  # noqa: E402
from simai_runner import build_ns3_conf  # noqa: E402

SIM = REPO / "bin" / "SimAI_simulator"
TOPOLOGY = RES / "configs/topologies/A1_B1/network.txt"
CONF_TEMPLATE = REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"

WEIGHT_BYTES = 40000000        # 40 MB at 4 TB/s = 10,000 ns of read time
HBM_BPS = 4.0e12
MEMORY_NS = int(WEIGHT_BYTES / HBM_BPS * 1e9)
# compute-bound point (mem < compute) and memory-bound point (compute < mem)
COMPUTE_BOUND_NS = 20000
MEMORY_BOUND_NS = 2000

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print("  PASS  %s" % name)
    else:
        FAIL += 1
        print("  FAIL  %s %s" % (name, detail))


def write_case(root: Path, chunk_count: int, compute_ns: int) -> Path:
    dataflow = root / "dataflow" / ("c%d" % chunk_count)
    dataflow.mkdir(parents=True, exist_ok=True)
    (dataflow / "memory_topology.txt").write_text(
        "schema_version 1\n"
        "tier hbm kind hbm scope per_gpu domain 0 capacity_bytes 96000000000 "
        "bandwidth_Bps %d latency_ns 0 cache 1\n"
        "tier hbf kind hbf scope shared domain 0 capacity_bytes 1000000000000 "
        "bandwidth_Bps %d latency_ns 0 cache 0\n"
        "link hbf_to_hbm src hbf dst hbm bandwidth_Bps %d latency_ns 0\n"
        % (HBM_BPS, HBM_BPS, HBM_BPS)
    )
    rank = dataflow / "rank_0"
    rank.mkdir(parents=True, exist_ok=True)
    lines = ["schema_version 1"]
    for span in gen_df.chunk_spans(WEIGHT_BYTES, chunk_count):
        tensor_id = "w.l0.b0"
        if span["count"] > 1:
            tensor_id += ".c%d" % span["index"]
        line = ("tensor %s bytes %d home hbf cacheable 1 lifetime persistent "
                "producer -1" % (tensor_id, span["bytes"]))
        if span["count"] > 1:
            line += " chunk %d %d" % (span["index"], span["count"])
        lines.append(line)
    (rank / "tensor_table.txt").write_text("\n".join(lines) + "\n")
    inputs = ",".join(
        ("w.l0.b0.c%d" % span["index"])
        if span["count"] > 1 else "w.l0.b0"
        for span in gen_df.chunk_spans(WEIGHT_BYTES, chunk_count)
    )
    (rank / "op_table.txt").write_text(
        "schema_version 1\n"
        "op layer_0 layer 0 compute_ns %d inputs %s outputs - deps -\n"
        % (compute_ns, inputs)
    )
    workload = root / ("workload_c%d_%d.txt" % (chunk_count, compute_ns))
    workload.write_text(
        "DISTRIBUTED_INFERENCE model_parallel_NPU_group: 1 ep: 1 pp: 1 "
        "all_gpus: 1 mode: 1 vpp: 1 ga: 1 checkpoints: 0 "
        "checkpoint_initiates: 0 passes: 1 pp_comm: 0 stage_sizes: 1 "
        "dataflow_dir: %s\n"
        "1\n"
        "layer_0 0 %d NONE 0 0 NONE 0 0 NONE 0 1\n"
        % (dataflow.resolve(), compute_ns)
    )
    return workload


def run_case(root: Path, workload: Path, tag: str, alpha):
    workdir = root / "run" / tag
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    conf = build_ns3_conf(CONF_TEMPLATE, workdir, 1024)
    env = {
        "PATH": "/usr/bin:/bin",
        "SIMAI_DATAFLOW_STATS": str(workdir / "dataflow_stats.csv"),
        "SIMAI_INFERENCE_METRICS": str(workdir / "inference_metrics.csv"),
        "SIMAI_NS3_SCHEDULER": "heap",
        "AS_LOG_LEVEL": "ERROR",
        "SIMAI_FLOW_DRAIN": "1",
    }
    if alpha is not None:
        env["SIMAI_OP_OVERLAP_ALPHA"] = str(alpha)
    proc = subprocess.run(
        [str(SIM), "-w", str(workload), "-n", str(TOPOLOGY), "-c", str(conf)],
        cwd=str(workdir), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=600,
    )
    log = proc.stdout.decode("utf-8", "replace")
    (workdir / "sim.log").write_text(log)
    finish = None
    for line in log.splitlines():
        if "[SIMAI_FINISH]" in line:
            for token in line.split():
                if token.startswith("max_finish_tick_ns="):
                    finish = int(token.split("=")[1])
    stats = workdir / "dataflow_stats.csv"
    read_bytes = None
    if stats.is_file():
        rows = stats.read_text().splitlines()
        if len(rows) > 1:
            read_bytes = int(rows[1].split(",")[3])
    return proc.returncode, finish, read_bytes, log


def first_chunk_ns(chunk_count: int) -> int:
    """Ready tick of the first slice: the floor on when compute may start."""
    span = gen_df.chunk_spans(WEIGHT_BYTES, chunk_count)[0]
    return int(math.ceil(span["bytes"] / HBM_BPS * 1e9))


def main():
    print("op-overlap gate self-test (mem=%d ns, weights=%d B)"
          % (MEMORY_NS, WEIGHT_BYTES))
    work_root = RES / ".tmp"
    work_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(
        prefix="op_overlap_", dir=str(work_root)))
    try:
        # ---- compute-bound point: mem < compute -------------------------
        wl1 = write_case(root, 1, COMPUTE_BOUND_NS)
        rc, serial, bytes1, log = run_case(root, wl1, "c1_serial", None)
        check("chunk=1 serial run completes", rc == 0 and serial is not None,
              log[-800:])
        rc_a, alpha1, _, log_a = run_case(root, wl1, "c1_alpha1", 1.0)
        check("chunk=1 alpha=1 run completes", rc_a == 0 and alpha1 is not None,
              log_a[-800:])
        if serial is not None and alpha1 is not None:
            check("serial finish == mem + compute",
                  abs(serial - (MEMORY_NS + COMPUTE_BOUND_NS)) <= 2,
                  "%d vs %d" % (serial, MEMORY_NS + COMPUTE_BOUND_NS))
            check("alpha=1 == legacy max(mem, compute)  [B2, chunk=1]",
                  abs(alpha1 - max(MEMORY_NS, COMPUTE_BOUND_NS)) <= 2,
                  "%d vs %d" % (alpha1, max(MEMORY_NS, COMPUTE_BOUND_NS)))
        check("chunk=1 bills the whole block",
              bytes1 == WEIGHT_BYTES, bytes1)

        # ---- same point, chunked ---------------------------------------
        wl8 = write_case(root, 8, COMPUTE_BOUND_NS)
        rc8, serial8, bytes8, log8 = run_case(root, wl8, "c8_serial", None)
        rc8a, alpha8, bytes8a, log8a = run_case(root, wl8, "c8_alpha1", 1.0)
        check("chunk=8 runs complete",
              rc8 == 0 and rc8a == 0 and serial8 is not None
              and alpha8 is not None, (log8 + log8a)[-800:])
        if serial8 is not None and serial is not None:
            # Each slice rounds its own service time up to a whole ns.
            check("chunking alone does not move the serial finish",
                  abs(serial8 - serial) <= 8,
                  "%d vs %d" % (serial8, serial))
        if alpha8 is not None:
            # mem < compute: memory hides completely, but compute cannot start
            # before the first slice lands -> first chunk + compute.
            expected = first_chunk_ns(8) + COMPUTE_BOUND_NS
            check("chunk=8 alpha=1 == first chunk + compute",
                  abs(alpha8 - expected) <= 2,
                  "%d vs %d" % (alpha8, expected))
        check("chunking keeps the billed bytes",
              bytes8 == WEIGHT_BYTES and bytes8a == WEIGHT_BYTES,
              "%s %s" % (bytes8, bytes8a))

        # ---- memory-bound point: compute < mem -------------------------
        wl_m1 = write_case(root, 1, MEMORY_BOUND_NS)
        _, serial_m, _, _ = run_case(root, wl_m1, "m1_serial", None)
        _, alpha_m, _, _ = run_case(root, wl_m1, "m1_alpha1", 1.0)
        wl_m8 = write_case(root, 8, MEMORY_BOUND_NS)
        _, serial_m8, _, _ = run_case(root, wl_m8, "m8_serial", None)
        _, alpha_m8, _, _ = run_case(root, wl_m8, "m8_alpha1", 1.0)
        if None not in (serial_m, alpha_m, serial_m8, alpha_m8):
            check("memory-bound serial == mem + compute",
                  abs(serial_m - (MEMORY_NS + MEMORY_BOUND_NS)) <= 2,
                  "%d vs %d" % (serial_m, MEMORY_NS + MEMORY_BOUND_NS))
            check("memory-bound alpha=1 == max(mem, compute)",
                  abs(alpha_m - MEMORY_NS) <= 2, "%d vs %d"
                  % (alpha_m, MEMORY_NS))
            check("memory-bound chunk=8 alpha=1 == max(mem, compute)  [B3 proxy]",
                  abs(alpha_m8 - MEMORY_NS) <= 8, "%d vs %d"
                  % (alpha_m8, MEMORY_NS))
            check("memory-bound chunking keeps the serial finish",
                  abs(serial_m8 - serial_m) <= 8,
                  "%d vs %d" % (serial_m8, serial_m))

        # Negative: an out-of-range chunk index must fail closed instead of
        # silently reading the parent block.
        bad = root / "dataflow" / "bad"
        shutil.copytree(root / "dataflow" / "c1", bad)
        table = bad / "rank_0" / "tensor_table.txt"
        text = table.read_text().replace("producer -1",
                                         "producer -1 chunk 3 2")
        table.write_text(text)
        wl_bad = root / "workload_bad.txt"
        wl_bad.write_text(
            (root / ("workload_c1_%d.txt" % COMPUTE_BOUND_NS)).read_text()
            .replace(str((root / "dataflow" / "c1").resolve()),
                     str(bad.resolve()))
        )
        rc_bad, _, _, log_bad = run_case(root, wl_bad, "bad_chunk", 1.0)
        check("invalid chunk index fails closed",
              rc_bad != 0 and "chunk" in log_bad.lower(), log_bad[-400:])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("%d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
