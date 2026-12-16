#!/usr/bin/env python3
"""Self-test for the P0 run validity and freshness gates."""

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_validity import (  # noqa: E402
    RunValidationError,
    assert_data_fresh,
    assert_run_valid,
    collect_provenance,
    validate_simai_inputs,
    validate_topology_file,
    validate_workload_file,
)

PASSED = []


def check(name, condition, detail=""):
    PASSED.append(bool(condition))
    print("%-58s %s%s" % (
        name,
        "PASS" if condition else "FAIL",
        (" (%s)" % detail) if detail and not condition else "",
    ))


def expect_error(name, function, needle):
    try:
        function()
    except RunValidationError as exc:
        text = str(exc)
        check(name, needle in text, text[-300:])
        return
    check(name, False, "no RunValidationError")


def write_case(root, *, metrics=None, provenance=None, fct_rows=None):
    run_dir = Path(root) / "run" / "prefill"
    run_dir.mkdir(parents=True)
    base_metrics = {
        "status": "OK",
        "finish_source": "inference_metrics",
        "total_cycles": 100,
        "sim_time_ns": 100,
        "parallel": {"pp": 1},
        "expected_flows": 2,
        "metrics_schema": "2.1",
        "send_lat_unit": "ns",
    }
    base_metrics.update(metrics or {})
    (run_dir / "metrics.json").write_text(json.dumps(base_metrics))

    base_provenance = {
        "git_sha": "a" * 40,
        "git_dirty": False,
        "binary_sha256": "b" * 64,
        "input_sha256": {
            "workload": {"path": "workload.txt", "sha256": "c" * 64},
            "topology": {"path": "network.txt", "sha256": "d" * 64},
        },
        "capabilities": {
            "send_lat_unit": "ns",
            "global_finish": True,
            "prefix_cache_mode": "off",
        },
        "versions": {"hbf_model_version": "spec-v1.1-stack"},
    }
    if provenance is not False:
        base_provenance.update(provenance or {})
        (run_dir / "provenance.json").write_text(json.dumps(base_provenance))

    if fct_rows is not None:
        (run_dir / "ns3_fct_output_file.txt").write_text(
            "".join("%d 1 2 3 4 5 6 7\n" % index for index in range(fct_rows))
        )
    return run_dir


def test_valid_and_fresh():
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, fct_rows=2)
        record = assert_run_valid(path)
        check("completed run with two FCT rows passes", record["status"] == "OK")
        fresh = assert_data_fresh(
            path,
            require={"send_lat_unit": "ns", "prefix_cache_mode": "off"},
            require_hashes=("workload", "topology"),
        )
        check("fresh run with required hashes passes", fresh["git_sha"] == "a" * 40)


def test_stale_and_capability():
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, provenance=False, fct_rows=2)
        expect_error(
            "missing provenance fails freshness",
            lambda: assert_data_fresh(path),
            "git_sha is missing",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, fct_rows=2)
        expect_error(
            "missing prefix capability fails freshness",
            lambda: assert_data_fresh(path, require={"prefix_cache_mode": "trace"}),
            "prefix_cache_mode",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, provenance={"git_dirty": True}, fct_rows=2)
        expect_error(
            "dirty tree can be rejected",
            lambda: assert_data_fresh(path, forbid_git_dirty=True),
            "not fresh enough",
        )


def test_completion_and_fct():
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, metrics={"finish_source": None, "total_cycles": None, "sim_time_ns": None}, fct_rows=2)
        expect_error(
            "missing global finish is rejected",
            lambda: assert_run_valid(path),
            "no global finish marker",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(
            root,
            metrics={"finish_source": "rank0_legacy", "parallel": {"pp": 4}},
            fct_rows=2,
        )
        expect_error(
            "PP rank0 legacy finish is rejected",
            lambda: assert_run_valid(path),
            "rank0_legacy",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, fct_rows=1)
        expect_error(
            "truncated FCT fails expected flow count",
            lambda: assert_run_valid(path, expected_flows=2),
            "expected 2 FCT flows, found 1",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(root, metrics={"expected_flows": 0})
        check(
            "explicit zero-flow run passes without FCT file",
            assert_run_valid(path)["expected_flows"] == 0,
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(
            root,
            metrics={
                "flows_created": 3,
                "flows_completed": 2,
                "flows_incomplete": 1,
            },
            fct_rows=2,
        )
        expect_error(
            "incomplete RDMA flow ledger is rejected",
            lambda: assert_run_valid(path),
            "flows_incomplete=1",
        )
    with tempfile.TemporaryDirectory() as root:
        path = write_case(
            root,
            metrics={
                "flows_created": 2,
                "flows_completed": 2,
                "flows_incomplete": 0,
            },
            fct_rows=2,
        )
        record = assert_run_valid(path)
        check(
            "closed flow ledger supplies expected flow count",
            record["flows_created"] == record["flows_completed"] == 2,
        )


def test_dirty_and_hash_requirement():
    with tempfile.TemporaryDirectory() as root:
        path = write_case(
            root,
            fct_rows=2,
            provenance={
                "git_dirty": True,
                "input_sha256": {"workload": {"path": "w", "sha256": None}},
            },
        )
        expect_error(
            "dirty tree fails when clean tree is required",
            lambda: assert_data_fresh(path, forbid_git_dirty=True),
            "git_dirty=true",
        )
        expect_error(
            "unhashed required input fails freshness",
            lambda: assert_data_fresh(path, require_hashes=("workload",)),
            "unhashed",
        )


def test_input_shape_checks():
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        workload = root / "workload.txt"
        topology = root / "network.txt"
        workload.write_text(
            "DISTRIBUTED_INFERENCE model_parallel_NPU_group: 2\n1\n"
        )
        topology.write_text("81 8 1 72 528 H20\n")
        validate_simai_inputs(workload, topology)
        check("correct workload/topology shapes pass", True)

        swapped_workload = topology
        swapped_topology = workload
        expect_error(
            "swapped -w/-n is rejected at workload gate",
            lambda: validate_workload_file(swapped_workload),
            "looks like a topology",
        )
        expect_error(
            "swapped -w/-n is rejected at topology gate",
            lambda: validate_topology_file(swapped_topology),
            "looks like a workload",
        )
        topology.write_text("81 8 1 72\n")
        expect_error(
            "short topology header is rejected",
            lambda: validate_topology_file(topology),
            "looks like a workload",
        )


def test_provenance_collector():
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        binary = root / "SimAI_simulator"
        workload = root / "workload.txt"
        binary.write_bytes(b"binary")
        workload.write_text("MICRO\n")
        payload = collect_provenance(
            Path(__file__).resolve().parents[3],
            binary,
            {"workload": workload},
            capabilities={"prefix_cache_mode": "off"},
            versions={"metrics_schema": "test"},
            environ={"SIMAI_WORMHOLE": "1", "UNRELATED": "x"},
        )
        check(
            "collector hashes binary and input",
            payload["binary_sha256"]
            and payload["input_sha256"]["workload"]["sha256"],
        )
        check(
            "collector keeps only result-changing env",
            payload["runtime_env"] == {"SIMAI_WORMHOLE": "1"},
        )


def main():
    test_valid_and_fresh()
    test_stale_and_capability()
    test_completion_and_fct()
    test_dirty_and_hash_requirement()
    test_input_shape_checks()
    test_provenance_collector()
    print("\n%s" % ("ALL PASS" if all(PASSED) else "FAILURES PRESENT"))
    return 0 if all(PASSED) else 1


if __name__ == "__main__":
    raise SystemExit(main())