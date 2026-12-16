#!/usr/bin/env python3
"""Shared SimAI subprocess runner for D1, injection and future experiments.

This module deliberately owns the mechanics that used to be copied into every
driver: NS-3 config derivation, MTU/wormhole environment, input-shape checks,
global-finish parsing, FCT accounting and provenance. It does not know what a
core-matrix row is.
"""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_validity import (  # noqa: E402
    GLOBAL_FINISH_SOURCES,
    RunValidationError,
    collect_provenance,
    count_fct_rows,
    sha256_file,
    validate_simai_inputs,
    write_provenance,
)
import moe_workload_manifest  # noqa: E402

import run_artifacts
from run_summary import elapsed, print_summary

CONF_PATH_KEYS = (
    "FLOW_FILE",
    "TRACE_FILE",
    "TRACE_OUTPUT_FILE",
    "FCT_OUTPUT_FILE",
    "PFC_OUTPUT_FILE",
    "QLEN_MON_FILE",
    "BW_MON_FILE",
    "RATE_MON_FILE",
    "CNP_MON_FILE",
)

FINISH_PATTERNS = (
    (
        "inference_metrics",
        r"\[SIMAI_FINISH\]\s+max_finish_tick_ns=(\d+)"
        r"\s+rank0_finish_tick_ns=(\d+)",
    ),
    ("sim_finish", r"\[NS3_STATS\]\s+events=\d+\s+sim_time_ns=(\d+)"),
    ("rank0_legacy", r"all passes finished at time:\s*(\d+)"),
)


def build_ns3_conf(template_path, workdir, mtu):
    """Copy the shipped ns-3 config, redirect outputs and pin the MTU."""
    template_path = Path(template_path)
    workdir = Path(workdir)
    lines = []
    for raw in template_path.read_text().splitlines(True):
        parts = raw.split(None, 1)
        key = parts[0] if parts else ""
        if key in CONF_PATH_KEYS:
            target = workdir / ("ns3_%s.txt" % key.lower())
            lines.append("%s %s\n" % (key, target))
        elif key == "ENABLE_TRACE":
            lines.append("ENABLE_TRACE 0\n")
        elif key == "PACKET_PAYLOAD_SIZE":
            lines.append("PACKET_PAYLOAD_SIZE %d\n" % int(mtu))
        else:
            lines.append(raw)
    if not any(line.startswith("PACKET_PAYLOAD_SIZE ") for line in lines):
        lines.append("PACKET_PAYLOAD_SIZE %d\n" % int(mtu))
    conf = workdir / "SimAI.conf"
    conf.write_text("".join(lines))
    return conf


def enforce_mtu_policy(mtu, contention):
    """Fail before a simulator starts when a contention run uses a toy MTU."""
    if contention and int(mtu) > 4096:
        raise RunValidationError(
            "contention run requires PACKET_PAYLOAD_SIZE <= 4096, got %s" % mtu
        )


def parse_finish(stdout):
    """Pick the most authoritative finish tick from simulator stdout."""
    for source, pattern in FINISH_PATTERNS:
        match = re.search(pattern, stdout)
        if not match:
            continue
        rank0 = int(match.group(2)) if source == "inference_metrics" else None
        if rank0 is None:
            legacy = re.search(FINISH_PATTERNS[2][1], stdout)
            if legacy:
                rank0 = int(legacy.group(1))
        return {"tick": int(match.group(1)), "rank0": rank0, "source": source}
    return None


def parse_flow_ledger(stdout):
    """Return the simulator's created/completed/incomplete QP ledger."""
    match = re.search(
        r"\[SIMAI_FLOW_LEDGER\]\s+created=(\d+)\s+completed=(\d+)"
        r"\s+incomplete=(\d+)",
        stdout,
    )
    if not match:
        return None
    return {
        "created": int(match.group(1)),
        "completed": int(match.group(2)),
        "incomplete": int(match.group(3)),
    }


def parse_end_to_end(path):
    try:
        with Path(path).open() as stream:
            rows = list(csv.reader(stream))
    except OSError:
        return {}
    if len(rows) < 2:
        return {}
    return {
        name.strip(): value.strip()
        for name, value in zip(rows[0], rows[1])
    }


def _prepare_workdir(workdir, reuse):
    workdir = Path(workdir)
    if workdir.exists():
        if reuse:
            raise RunValidationError("workdir already exists with reuse=True: %s" % workdir)
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    return workdir


def v2_expected_flows(workdir, ep_dirs):
    """Expected QPs = SimCCL detailed rows + explicit EP sends."""
    workdir = Path(workdir)
    detailed = workdir / "ncclFlowModel_detailed_flows.csv"
    expected = 0
    if detailed.is_file():
        with detailed.open(errors="replace") as stream:
            next(stream, None)
            expected += sum(1 for line in stream if line.strip())
    for directory in ep_dirs:
        if not directory:
            continue
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for rank_file in sorted(directory.glob("rank_*.csv")):
            rank = int(rank_file.stem.split("_")[-1])
            for line in rank_file.read_text().splitlines():
                fields = line.split(",")
                if len(fields) != 5:
                    continue
                try:
                    peer, send = int(fields[2]), int(fields[3])
                except ValueError:
                    continue
                if send > 0 and peer != rank:
                    expected += 1
    return expected


def run_simai(
    *,
    repo_root,
    workdir,
    workload,
    topology,
    ns3_conf_template,
    hbf_config,
    run_id,
    phase,
    mtu=1024,
    contention=False,
    wormhole=False,
    timeout=3600,
    simulator=None,
    threads=1,
    environ=None,
    extra_env=None,
    input_paths=None,
    capabilities=None,
    versions=None,
    expected_flows=None,
    expected_passes=None,
    moe_manifest=None,
    reuse=False,
    dimension_util=False,
    on_started=None,
):
    """Execute one isolated simulator phase and persist audit-ready metrics."""
    case_started = time.perf_counter()
    repo_root = Path(repo_root).resolve()
    run_artifacts.register(workdir, reset=not reuse)
    workload = run_artifacts.public_path(workload)
    topology = run_artifacts.public_path(topology)
    ns3_conf_template = run_artifacts.public_path(ns3_conf_template)
    hbf_config = run_artifacts.public_path(hbf_config) if hbf_config else None
    # A relative workdir produced relative conf paths; the simulator runs with
    # cwd=workdir, so its own outputs resolved to a nested, non-existent tree
    # and the run never produced an FCT file.
    workdir = _prepare_workdir(Path(workdir).resolve(), reuse)
    enforce_mtu_policy(mtu, contention)
    validate_simai_inputs(workload, topology)
    # A v2 workload names its route plan and timing profile only by path. The
    # manifest is the hash-bound proof that they are the ones it was built
    # from, so it is checked here as well as in the matrix driver.
    manifest_error = None
    manifest_record = None
    if moe_manifest:
        try:
            manifest_record = moe_workload_manifest.load_manifest(moe_manifest)
            moe_workload_manifest.verify_manifest(
                manifest_record, workload=workload
            )
        except moe_workload_manifest.ManifestError as exc:
            manifest_error = str(exc)

    conf = build_ns3_conf(ns3_conf_template, workdir, mtu)
    stats_path = workdir / "hbf_stats.csv"
    inference_path = workdir / "inference_metrics.csv"
    dataflow_stats = workdir / "dataflow_stats.csv"
    simulator = Path(
        simulator or (repo_root / "bin" / "SimAI_simulator")
    ).resolve()
    command = [
        str(simulator),
    ]
    if int(threads) > 1:
        command += ["-t", str(int(threads))]
    command += [
        "-w",
        str(workload),
        "-n",
        str(topology),
        "-c",
        str(conf),
    ]

    env = dict(os.environ if environ is None else environ)
    if hbf_config:
        env["SIMAI_HBF_CONFIG"] = str(hbf_config)
    env["SIMAI_HBF_STATS"] = str(stats_path)
    # The CPU overflow tier writes its own CSV; redirect it per phase so the
    # prefill and decode files never mix.
    env["SIMAI_CPU_TIER_STATS"] = str(workdir / "cpu_tier_stats.csv")
    env["SIMAI_INFERENCE_METRICS"] = str(inference_path)
    env["SIMAI_DATAFLOW_STATS"] = str(dataflow_stats)
    env["SIMAI_WORMHOLE"] = "1" if wormhole else "0"
    env["SIMAI_WH_SKIP"] = "1" if wormhole else "0"
    if wormhole:
        env.setdefault("SIMAI_WH_MIN_BYTES", "16777216")
    else:
        env.pop("SIMAI_WH_MIN_BYTES", None)
    env["SIMAI_NS3_SCHEDULER"] = "heap"
    env["SIMAI_DIMENSION_UTIL"] = "1" if dimension_util else "0"
    env["AS_LOG_LEVEL"] = "ERROR"
    env["AS_LOG_NAME"] = str(workdir / "simai.log")
    # Closing the QP ledger is part of result validity. The simulator defaults
    # to drain, and the runner pins it so a caller cannot truncate FCT files.
    env["SIMAI_FLOW_DRAIN"] = "1"
    if extra_env:
        env.update({key: str(value) for key, value in extra_env.items()})

    started = time.time()
    status = "OK"
    error = None
    stdout = ""
    process_wall_s = None
    if manifest_error:
        status = "MANIFEST_MISMATCH"
        error = manifest_error
        returncode = None
    else:
        process_started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(workdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if on_started is not None:
                on_started(proc)
            try:
                raw_stdout, _ = proc.communicate(timeout=timeout)
                process_wall_s = elapsed(process_started)
                stdout = (raw_stdout or b"").decode("utf-8", "replace")
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                proc.kill()
                raw_stdout, _ = proc.communicate()
                process_wall_s = elapsed(process_started)
                stdout = (raw_stdout or b"").decode("utf-8", "replace")
                returncode = None
                status = "TIMEOUT"
                error = "timeout after %ss" % timeout
            if returncode not in (None, 0):
                status = "FAILED"
                error = "exit code %d" % returncode
        except OSError as exc:
            returncode = None
            status = "FAILED"
            error = "spawn failed: %s" % exc

    log_path = workdir / "simulator.log"
    log_path.write_text(stdout)
    finish = parse_finish(stdout)
    passes_match = re.search(r"\[SIMAI_FINISH\].*?\bpasses=(\d+)", stdout)
    executed_passes = int(passes_match.group(1)) if passes_match else None
    ledger = parse_flow_ledger(stdout)
    flows_created = flows_completed = flows_incomplete = None
    if ledger:
        flows_created = ledger["created"]
        flows_completed = ledger["completed"]
        flows_incomplete = ledger["incomplete"]
    if flows_incomplete and status == "OK":
        status = "INCOMPLETE_FLOWS"
        error = "%d RDMA QPs created but not completed" % flows_incomplete
    if finish is None and status == "OK":
        status = "NO_FINISH"
        error = "missing [SIMAI_FINISH]/[NS3_STATS] completion marker"
    elif finish and finish["source"] == "rank0_legacy" and status == "OK":
        status = "BAD_FINISH_SOURCE"
        error = "rank0_legacy is not a global finish"
    if expected_passes is not None and status == "OK":
        # The workload is the plan; a run without its own completion line, or
        # with a different pass count, did not execute what the caller asked
        # for and its tick cannot be compared to anything.
        if "all passes finished" not in stdout:
            status = "NO_PASS_MARKER"
            error = "stdout has no 'all passes finished' line"
        elif executed_passes is not None and executed_passes != int(expected_passes):
            status = "PASS_COUNT_MISMATCH"
            error = "planned %d passes, executed %d" % (
                int(expected_passes), executed_passes
            )

    fct_path = workdir / "ns3_fct_output_file.txt"
    fct_rows = count_fct_rows(fct_path) if fct_path.exists() else 0
    e2e_path = workdir / "ncclFlowModel_EndToEnd.csv"
    e2e = parse_end_to_end(e2e_path)
    resolved_expected = expected_flows
    if resolved_expected is None and flows_created is not None:
        resolved_expected = flows_created
    total_cycles = finish["tick"] if finish else None
    metrics = {
        "run_id": run_id,
        "phase": phase,
        "status": status,
        "error": error,
        "returncode": returncode,
        "process_wall_s": process_wall_s,
        "timeout_s": timeout,
        "finish_marker": "all passes finished" in stdout,
        "entrypoint": "simai_runner",
        "backend": "analytical" if "analytical" in Path(simulator).name.lower() else "ns3",
        "trace": any(env.get(key) for key in (
            "SIMAI_DATAFLOW_TRACE", "SIMAI_DATAFLOW_NETWORK_TRACE")),
        "planned_flows": expected_flows,
        "finish_source": finish["source"] if finish else None,
        "total_cycles": total_cycles,
        "sim_time_ns": total_cycles,
        "phase_ms": total_cycles / 1e6 if total_cycles else None,
        "rank0_finish_tick_ns": finish["rank0"] if finish else None,
        "passes": executed_passes,
        "expected_passes": (
            int(expected_passes) if expected_passes is not None else None
        ),
        "fct_rows": fct_rows,
        "expected_flows": resolved_expected,
        "flows_created": flows_created,
        "flows_completed": flows_completed,
        "flows_incomplete": flows_incomplete,
        "wall_seconds": round(time.time() - started, 3),
        "command": " ".join(command),
        "workdir": str(workdir),
        "mtu": int(mtu),
        "contention_marked": bool(contention),
        "wormhole": bool(wormhole),
        "e2e_csv": e2e,
    }

    supplied_capabilities = dict(capabilities or {})
    supplied_capabilities.setdefault(
        "global_finish", metrics["finish_source"] in GLOBAL_FINISH_SOURCES
    )
    supplied_capabilities.setdefault("fct_rows", fct_rows)
    metrics["capabilities"] = supplied_capabilities
    metrics["versions"] = dict(versions or {})
    if manifest_record is not None:
        resolved_path = workdir / "moe_workload_resolved.json"
        resolved_path.write_text(json.dumps(
            moe_workload_manifest.resolved_manifest(
                manifest_record,
                backend=(
                    "analytical"
                    if "analytical" in Path(simulator).name.lower() else "ns3"
                ),
                mtu=mtu,
                binary_sha256=sha256_file(simulator),
            ),
            indent=1,
            sort_keys=True,
        ) + "\n")
        metrics["moe_workload_manifest"] = str(run_artifacts.public_path(moe_manifest))
        metrics["moe_workload_manifest_sha256"] = (
            moe_workload_manifest.file_sha256(moe_manifest)
        )
        metrics["moe_workload_resolved"] = str(resolved_path)

    inputs = {
        "workload": workload,
        "topology": topology,
        "ns3_conf_template": ns3_conf_template,
        "simai_conf": conf,
        "hbf_config": hbf_config,
    }
    inputs.update(input_paths or {})
    provenance = collect_provenance(
        repo_root,
        simulator,
        inputs,
        capabilities=supplied_capabilities,
        versions=metrics["versions"],
        environ=env,
        extra={
            "run_id": run_id,
            "phase": phase,
            "expected_flows": resolved_expected,
            "flows_created": flows_created,
            "flows_completed": flows_completed,
            "flows_incomplete": flows_incomplete,
            "command": metrics["command"],
        },
    )
    metrics.update({
        "git_sha": provenance["git_sha"],
        "git_dirty": provenance["git_dirty"],
        "binary_sha256": provenance["binary_sha256"],
        "input_sha256": provenance["input_sha256"],
        "provenance": provenance,
    })
    write_provenance(workdir, provenance)
    metrics["end_to_end_wall_s"] = elapsed(case_started)
    metrics_path = workdir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    print_summary(f"{run_id}/{phase}", metrics)
    metrics["_metrics_path"] = str(metrics_path)
    return metrics