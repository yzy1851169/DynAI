#!/usr/bin/env python3
"""Negative tests for dataflow schema v1.

Each case corrupts one field of a valid manifest and expects the simulator to
exit non-zero with a readable message. Run from the repository root:

    python3 scripts/hbf/test_dataflow_schema.py
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

CASES = [
    {
        "name": "unknown_tier",
        "file": "rank_0/tensor_table.txt",
        "mutate": lambda text: text.replace("home hbf", "home bogus", 1),
        "expect": "unknown tier",
    },
    {
        "name": "cacheable_home_is_cache",
        "file": "rank_0/tensor_table.txt",
        "mutate": lambda text: text.replace(
            "home hbf cacheable 1", "home hbm cacheable 1", 1
        ),
        "expect": "cacheable but home",
    },
    {
        "name": "dependency_cycle",
        "file": "rank_0/op_table.txt",
        "mutate": lambda text: _make_cycle(text),
        "expect": "cycle",
    },
    {
        "name": "zero_bytes",
        "file": "rank_0/tensor_table.txt",
        "mutate": lambda text: _zero_bytes(text),
        "expect": "positive bytes",
    },
    {
        "name": "chunk_index_out_of_range",
        "file": "rank_0/tensor_table.txt",
        "mutate": lambda text: text.replace(
            "producer -1", "producer -1 chunk 3 2", 1
        ),
        "expect": "chunk index/count out of range",
    },
]


def _make_cycle(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("op layer_0 "):
            # Point the first op at its successor while the successor still
            # depends on it, creating a two-node cycle.
            lines[index] = line.replace("deps -", "deps layer_1")
            break
    return "\n".join(lines) + "\n"


def _zero_bytes(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("tensor "):
            tokens = line.split()
            for token_index, token in enumerate(tokens):
                if token == "bytes" and token_index + 1 < len(tokens):
                    tokens[token_index + 1] = "0"
                    break
            lines[index] = " ".join(tokens)
            break
    return "\n".join(lines) + "\n"


def run_case(repo: Path, binary: Path, baseline: Path, workload: Path,
             workdir: Path, case: dict) -> tuple:
    case_dir = workdir / case["name"]
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(baseline, case_dir)
    target = case_dir / case["file"]
    target.write_text(case["mutate"](target.read_text()))

    header = workload.read_text().splitlines()
    tokens = []
    skip = False
    for token in header[0].split():
        if skip:
            skip = False
            continue
        if token == "dataflow_dir:":
            skip = True
            continue
        tokens.append(token)
    tokens.append(f"dataflow_dir: {case_dir.resolve()}")
    case_workload = case_dir / "workload.txt"
    lines = [" ".join(tokens)] + header[1:]
    case_workload.write_text("\n".join(lines) + "\n")

    command = [
        str(binary),
        "-w", str(case_workload),
        "-g", "8", "-g_p_s", "8", "-n_p_s", "8",
        "-g_type", "H20", "-nic", "48.5", "-nic_t", "cx7",
        "-r", f"df_neg_{case['name']}",
    ]
    proc = subprocess.run(
        command, cwd=str(repo), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    output = proc.stdout or ""
    ok = proc.returncode != 0 and case["expect"] in output
    return ok, proc.returncode, output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--baseline",
        default="results/hbf/configs/dataflow/"
                "A1_B1-dense-llama3-70b-b1-none-HBM_ONLY/prefill",
    )
    parser.add_argument(
        "--workload",
        default="results/hbf/configs/workloads/core_df/"
                "A1_B1-dense-llama3-70b-b1-none-HBM_ONLY/prefill.txt",
    )
    parser.add_argument("--binary", default="bin/SimAI_analytical")
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    baseline = (repo / args.baseline).resolve()
    workload = (repo / args.workload).resolve()
    binary = (repo / args.binary).resolve()
    workdir = repo / "results" / "hbf" / ".tmp/schema_neg"
    if workload.is_file() is False:
        raise SystemExit(f"missing workload: {workload}")
    if baseline.is_dir() is False:
        raise SystemExit(f"missing baseline dataflow dir: {baseline}")
    workdir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for case in CASES:
        ok, code, output = run_case(
            repo, binary, baseline, workload, workdir, case
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['name']} exit={code} expect='{case['expect']}'")
        if not ok:
            failures += 1
            for line in output.splitlines():
                if "dataflow" in line or "Error" in line or "error" in line:
                    print("   ", line)
    shutil.rmtree(workdir, ignore_errors=True)
    print(f"cases={len(CASES)} failures={failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())