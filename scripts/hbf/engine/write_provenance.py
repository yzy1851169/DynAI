#!/usr/bin/env python3
"""Write a per-phase provenance sidecar for every executed core-matrix phase.

The plan requires each run to keep its resolved config, full command, code and
binary version, raw CSV/JSON, logs, metrics, checksums and attempts. The runner
already stores the command, metrics, CSVs and logs; this script adds the
checksums, binary identity and attempt count so each directory is self-describing.
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import collections
import csv
import hashlib
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_validity import git_state, resolve_hbf_config_path  # noqa: E402

import run_artifacts


def sha256(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hbf_model_version(stats_path, resolved_path):
    """Return the HBF model version recorded by the run itself.

    The statistics CSV is authoritative: it carries a `model_version` column
    from spec v1.0 on. A stats file without that column was produced by the
    pre-spec model, even if the resolved configuration on disk has since been
    regenerated in canonical form.
    """
    if stats_path.is_file():
        with stats_path.open() as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames and "model_version" in reader.fieldnames:
                for row in reader:
                    if row.get("model_version"):
                        return row["model_version"]
                return None
            if reader.fieldnames:
                return "pre-spec-v1.0"
    if resolved_path and resolved_path.is_file():
        for line in resolved_path.read_text().splitlines():
            if line.startswith("# model_version"):
                return line.split(None, 2)[-1].strip()
    return None


def stack_model_info(resolved_path):
    """Stack split recorded in the resolved HBF config comments."""
    info = {
        "stack_model_version": None,
        "gpu_stack_sku": None,
        "hbm_stacks_per_gpu": None,
        "hbf_stacks_per_gpu": None,
        "hbf_capacity_bytes_per_node": None,
    }
    if resolved_path is None or not resolved_path.is_file():
        return info
    stacks = None
    capacity = None
    for line in resolved_path.read_text().splitlines():
        if line.startswith("# stack_split "):
            parts = dict(
                token.split("=", 1)
                for token in line[len("# stack_split "):].split()
                if "=" in token
            )
            info["hbm_stacks_per_gpu"] = int(parts["hbm"])
            info["hbf_stacks_per_gpu"] = int(parts["hbf"])
        elif line.startswith("# gpu_stack_sku "):
            info["gpu_stack_sku"] = line.split()[2]
        elif line.startswith("# model_version "):
            info["stack_model_version"] = line.split()[-1]
        elif line.startswith("stacks_per_node "):
            stacks = int(line.split()[1])
        elif line.startswith("capacity_per_stack_bytes "):
            capacity = int(line.split()[1])
    if stacks is not None and capacity is not None:
        if info["hbf_stacks_per_gpu"] == 0:
            info["hbf_capacity_bytes_per_node"] = 0
        else:
            info["hbf_capacity_bytes_per_node"] = stacks * capacity
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.getcwd())
    parser.add_argument("--results-dir", default="results/hbf")
    args = parser.parse_args()
    repo = pathlib.Path(os.path.abspath(args.repo_root))
    res = repo / args.results_dir

    attempts = collections.Counter()
    summary = res / "runs/core_matrix/summary/core_matrix_summary.jsonl"
    if summary.exists():
        for line in summary.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            attempts[(entry.get("run_id"), entry.get("phase"))] += 1

    sim_sha = sha256(repo / "bin" / "SimAI_simulator")
    ana_sha = sha256(repo / "bin" / "SimAI_analytical")
    head = None
    git_head = repo / ".git" / "HEAD"
    if git_head.exists():
        head = git_head.read_text().strip()

    written = 0
    source_state = git_state(repo)
    for metrics_path in sorted((res / "runs/core_matrix").rglob("metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        workdir = metrics_path.parent
        run_id = metrics.get("run_id")
        phase = metrics.get("phase")
        conf = workdir / "SimAI.conf"
        stats = workdir / "hbf_stats.csv"
        end_to_end = workdir / "ncclFlowModel_EndToEnd.csv"
        inference = workdir / "inference_metrics.csv"
        resolved = metrics.get("resolved_config")
        resolved_path = resolve_hbf_config_path(resolved, res)
        provenance_path = workdir / "provenance.json"
        existing = {}
        if provenance_path.is_file():
            try:
                existing = json.loads(provenance_path.read_text())
            except ValueError:
                existing = {}
        provenance = dict(existing)
        provenance.update({
            "run_id": run_id,
            "phase": phase,
            "status": metrics.get("status"),
            "command": metrics.get("command"),
            "workload": metrics.get("workload"),
            "resolved_hbf_config": resolved,
            "resolved_hbf_config_sha256": sha256(resolved_path) if resolved_path else None,
            "hbf_model_version": hbf_model_version(stats, resolved_path),
            "hbf_mode": (resolved_path.read_text().splitlines()[0]
                         if resolved_path and resolved_path.is_file() else None),
            "simai_conf_sha256": sha256(conf),
            "ns3_stats_csv_sha256": sha256(stats),
            "end_to_end_csv_sha256": sha256(end_to_end),
            "end_to_end_csv_bytes": end_to_end.stat().st_size if end_to_end.exists() else 0,
            "inference_metrics_sha256": sha256(inference),
            "metrics_sha256": sha256(metrics_path),
            "binary_sha256": {"SimAI_simulator": sim_sha, "SimAI_analytical": ana_sha},
            "repository_head": head,
            "attempts": attempts.get((run_id, phase), 0),
            "retried": attempts.get((run_id, phase), 0) > 1,
        })
        provenance.update(source_state)
        provenance.update(stack_model_info(resolved_path))
        run_artifacts.register(provenance_path, writable=True)
        provenance_path.write_text(
            json.dumps(provenance, indent=1, sort_keys=True) + "\n"
        )
        written += 1
    print("provenance written for", written, "phase directories")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_artifacts.run_entry(main))
