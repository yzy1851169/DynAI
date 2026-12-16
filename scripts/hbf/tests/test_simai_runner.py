#!/usr/bin/env python3
"""Unit tests for the shared SimAI runner (no simulator is launched)."""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_validity import RunValidationError  # noqa: E402
from simai_runner import (  # noqa: E402
    build_ns3_conf,
    enforce_mtu_policy,
    parse_finish,
    parse_flow_ledger,
    run_simai,
)

REPO = HERE.parents[2]
PASSED = []


def check(name, condition, detail=""):
    PASSED.append(bool(condition))
    print("%-58s %s%s" % (
        name,
        "PASS" if condition else "FAIL",
        (" (%s)" % detail) if detail and not condition else "",
    ))


def test_conf_builder():
    template = REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf"
    with tempfile.TemporaryDirectory() as root:
        conf = build_ns3_conf(template, Path(root), 1024)
        text = conf.read_text()
        check("conf pins requested packet payload", "PACKET_PAYLOAD_SIZE 1024" in text)
        check(
            "conf redirects FCT output into run dir",
            "FCT_OUTPUT_FILE %s/ns3_fct_output_file.txt" % root in text,
        )
        check(
            "conf disables ns-3 trace",
            "ENABLE_TRACE 0" in text,
        )


def test_finish_parser():
    stdout = (
        "[NS3_STATS] events=10 sim_time_ns=123\n"
        "[SIMAI_FINISH] max_finish_tick_ns=456 rank0_finish_tick_ns=123 ranks=8 passes=3\n"
    )
    finish = parse_finish(stdout)
    check(
        "finish prefers SIMAI_FINISH",
        finish == {"tick": 456, "rank0": 123, "source": "inference_metrics"},
    )
    check(
        "legacy finish is parsed but labelled",
        parse_finish("all passes finished at time: 99")["source"] == "rank0_legacy",
    )
    ledger = parse_flow_ledger(
        "[SIMAI_FLOW_LEDGER] created=7520 completed=7520 incomplete=0\n"
    )
    check(
        "flow ledger is parsed",
        ledger == {"created": 7520, "completed": 7520, "incomplete": 0},
    )
    check(
        "missing flow ledger is explicit",
        parse_flow_ledger("no ledger") is None,
    )


def test_policy_and_shape_gates():
    try:
        enforce_mtu_policy(32768, True)
    except RunValidationError:
        check("contention rejects MTU above 4096", True)
    else:
        check("contention rejects MTU above 4096", False)
    enforce_mtu_policy(4096, True)
    check("contention allows MTU 4096", True)

    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        workload = root / "workload.txt"
        topology = root / "network.txt"
        workload.write_text("MICRO\n")
        topology.write_text("2 1 1 0 1 H20\n")
        try:
            run_simai(
                repo_root=REPO,
                workdir=root / "out",
                workload=topology,
                topology=workload,
                ns3_conf_template=REPO / "astra-sim-alibabacloud/inputs/config/SimAI.conf",
                hbf_config=root / "unused.conf",
                run_id="shape",
                phase="prefill",
                timeout=1,
            )
        except RunValidationError as exc:
            check("runner rejects swapped -w/-n before spawn", "workload" in str(exc))
        else:
            check("runner rejects swapped -w/-n before spawn", False)


def main():
    test_conf_builder()
    test_finish_parser()
    test_policy_and_shape_gates()
    print("\n%s" % ("ALL PASS" if all(PASSED) else "FAILURES PRESENT"))
    return 0 if all(PASSED) else 1


if __name__ == "__main__":
    raise SystemExit(main())