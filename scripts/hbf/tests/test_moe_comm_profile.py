#!/usr/bin/env python3
"""Tests for MoE communication-profile validation."""

import tempfile
from pathlib import Path

import moe_comm_profile


def _write(root, text):
    path = Path(root) / "moe_communication.yaml"
    path.write_text(text)
    return path


def test_unvalidated_default():
    profile = moe_comm_profile.load_profile(None, ep=8)
    assert profile["status"] == "NOT_VALIDATED"
    assert profile["source"] == "ASSUMED_ZERO"
    assert profile["metadata"]["sync_ns"] == 0
    assert moe_comm_profile.profile_metadata_bytes(128, 8) == 8192
    assert moe_comm_profile.profile_metadata_bytes(128, 1) == 0
    # E=8, EP=4: int64 counts, total output, no TP factor -> 256 bytes.
    assert moe_comm_profile.profile_metadata_bytes(8, 4) == 256


def test_ep_table_and_required_mode():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: MEASURED
profile_id: unit-test
metadata:
  prepare_ns: 11
  publish_prepare_ns: 13
  sync_ns: 17
  sync_ns_by_ep:
    8: 29
transport:
  mode: measured
  algorithm: 1
  protocol: 0
  per_flow_override: true
  channel_mapping: TRACE
  flows:
    - {peer: 0, min_bytes: 1, max_bytes: 100000000, launch_ns: 10}
""",
        )
        profile = moe_comm_profile.load_profile(path, required=True, ep=8)
        assert profile["metadata"]["sync_ns"] == 29
        assert profile["metadata"]["prepare_ns"] == 11
        assert profile["metadata"]["publish_prepare_ns"] == 13
        assert profile["transport"]["per_flow_override"] is True


def test_required_rejects_unvalidated():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: NOT_VALIDATED
metadata: {}
transport:
  mode: legacy
""",
        )
        try:
            moe_comm_profile.load_profile(path, required=True, ep=8)
        except moe_comm_profile.ProfileError as exc:
            assert "required" in str(exc)
        else:
            raise AssertionError("required mode accepted unvalidated profile")


def test_measured_requires_validated_and_provenance():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: NOT_VALIDATED
transport:
  mode: measured
  channel_mapping: GUESS
""",
        )
        try:
            moe_comm_profile.load_profile(path, ep=8)
        except moe_comm_profile.ProfileError as exc:
            assert "VALIDATED" in str(exc)
        else:
            raise AssertionError("measured mode accepted invalid provenance")


def test_resolved_curve_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: MEASURED
profile_id: curve-test
metadata: {}
transport:
  mode: legacy
  per_flow_override: false
  channel_mapping: UNKNOWN
measurements:
  all_to_all_single:
    - per_peer_bytes: 2048
      collective_outgoing_bytes: 8192
      latency_ns: {p50: 12000, p90: 14000}
      effective_gbps: 0.68
    - per_peer_bytes: 8388608
      collective_outgoing_bytes: 33554432
      latency_ns: {p50: 120000, p90: 140000}
      effective_gbps: 280.0
""",
        )
        profile = moe_comm_profile.load_profile(path, required=True, ep=4)
        resolved = Path(tmp) / "resolved.csv"
        moe_comm_profile.write_resolved_profile(resolved, profile, 4)
        exact = moe_comm_profile.lookup_curve_ns(resolved, 8192, 4)
        assert exact == 12000.0
        outside = moe_comm_profile.lookup_curve_ns(resolved, 1, 4)
        assert outside is not None and outside > 0
        assert moe_comm_profile.lookup_curve_ns(resolved, 8192, 8) is None


def test_metadata_d2h_and_route_are_read():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: MEASURED
metadata:
  prepare_ns: 11
  sync_ns: 17
  d2h_ns: {p50: 23, p90: 31}
  route_ns: 5
transport:
  mode: legacy
""",
        )
        profile = moe_comm_profile.load_profile(path, required=True, ep=4)
        assert profile["metadata"]["d2h_ns"] == 23
        assert profile["metadata"]["route_ns"] == 5
        # The exposed wait itself is already net of AllGather and D2H.
        assert profile["metadata"]["sync_ns"] == 17


def test_zero_channels_cannot_claim_a_mapping():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: TEST_FIXTURE
metadata: {}
transport:
  mode: measured
  algorithm: 1
  protocol: 0
  per_flow_override: false
  channel_mapping: TRACE
  n_channels: 0
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 12000}, effective_gbps: 0.68}
""",
        )
        try:
            moe_comm_profile.load_profile(path, required=True, ep=4)
        except moe_comm_profile.ProfileError as exc:
            assert "nChannels" in str(exc)
        else:
            raise AssertionError("nChannels=0 was accepted as a TRACE mapping")


def test_unvalidated_cannot_resolve():
    profile = moe_comm_profile.load_profile(None, ep=4)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            moe_comm_profile.write_resolved_profile(
                Path(tmp) / "resolved.csv", profile, 4
            )
        except moe_comm_profile.ProfileError as exc:
            assert "unvalidated" in str(exc)
        else:
            raise AssertionError("unvalidated profile was resolved")


def test_per_flow_requires_trace():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: TEST_FIXTURE
profile_id: flow-test
metadata: {}
transport:
  mode: measured
  algorithm: 1
  protocol: 0
  per_flow_override: true
  channel_mapping: UNKNOWN
  flows:
    - {peer: 1, min_bytes: 1024, max_bytes: 2048, launch_ns: 50}
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 12000}, effective_gbps: 0.68}
""",
        )
        try:
            moe_comm_profile.load_profile(path, required=True, ep=4)
        except moe_comm_profile.ProfileError as exc:
            assert "TRACE" in str(exc)
        else:
            raise AssertionError("per-flow override accepted unknown channels")


def test_per_flow_resolves():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: TEST_FIXTURE
profile_id: flow-test
metadata: {}
transport:
  mode: measured
  algorithm: 1
  protocol: 0
  per_flow_override: true
  channel_mapping: TRACE
  flows:
    - {peer: 1, min_bytes: 1024, max_bytes: 2048, algorithm: 1, protocol: 0, channel_id: 3, chunk_id: 2, launch_ns: 50}
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 12000}, effective_gbps: 0.68}
""",
        )
        profile = moe_comm_profile.load_profile(path, required=True, ep=4)
        resolved = Path(tmp) / "resolved.csv"
        moe_comm_profile.write_resolved_profile(resolved, profile, 4)
        text = resolved.read_text()
        assert "# transport_mode measured" in text
        assert "# per_flow_override 1" in text
        assert "flow,1,1024,2048,1,0,3,2,50.0" in text


def test_holdout_points_stay_out_of_curve():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: MEASURED
profile_id: holdout-test
metadata: {}
transport:
  mode: legacy
  per_flow_override: false
  channel_mapping: UNKNOWN
validation:
  fit_per_peer_bytes: [2048, 8192]
  holdout_per_peer_bytes: [1048576]
  launch_ns: 6666.7
  effective_gbps: 2.457
  median_abs_pct_error: 3.0
  p90_abs_pct_error: 4.0
  passed: true
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 10000}, effective_gbps: 0.8192}
    - {per_peer_bytes: 8192, collective_outgoing_bytes: 32768, latency_ns: {p50: 20000}, effective_gbps: 1.6}
    - {per_peer_bytes: 1048576, collective_outgoing_bytes: 4194304, latency_ns: {p50: 999999}, effective_gbps: 4.2}
""",
        )
        profile = moe_comm_profile.load_profile(path, required=True, ep=4)
        resolved = Path(tmp) / "resolved.csv"
        moe_comm_profile.write_resolved_profile(resolved, profile, 4)
        text = resolved.read_text()
        assert "# fit_per_peer_bytes 2048,8192" in text
        assert "# holdout_per_peer_bytes 1048576" in text
        assert "999999" not in text
        predicted = moe_comm_profile.lookup_curve_ns(resolved, 4194304, 4)
        assert predicted is not None and predicted != 999999.0
        # Held-out size must be predicted by the fit, not copied from data.
        slope = (20000.0 - 10000.0) / (32768.0 - 8192.0)
        launch = 15000.0 - slope * 20480.0
        assert abs(predicted - (launch + 4194304 * slope)) < 1.0


def test_failed_gate_cannot_be_resolved():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 1
status: VALIDATED
source: MEASURED
metadata: {}
transport:
  mode: legacy
validation:
  passed: false
  fit_per_peer_bytes: [2048]
  median_abs_pct_error: 55.0
  p90_abs_pct_error: 90.0
measurements:
  all_to_all_single:
    - {per_peer_bytes: 2048, collective_outgoing_bytes: 8192, latency_ns: {p50: 10000}, effective_gbps: 0.8}
""",
        )
        try:
            moe_comm_profile.load_profile(path, required=True, ep=4)
        except moe_comm_profile.ProfileError as exc:
            assert "holdout gate failed" in str(exc)
        else:
            raise AssertionError("failed gate accepted as VALIDATED")
        profile = {
            "status": "VALIDATED",
            "raw": {
                "validation": {"passed": False},
                "measurements": {
                    "all_to_all_single": [
                        {
                            "per_peer_bytes": 2048,
                            "collective_outgoing_bytes": 8192,
                            "latency_ns": {"p50": 10000},
                        }
                    ]
                },
            },
            "transport": {},
        }
        try:
            moe_comm_profile.write_resolved_profile(
                Path(tmp) / "resolved.csv", profile, 4
            )
        except moe_comm_profile.ProfileError as exc:
            assert "calibration gate failed" in str(exc)
        else:
            raise AssertionError("failed gate was resolved into a curve")


def test_schema2_host_device_and_graph_timing():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(
            tmp,
            """
schema_version: 2
status: CALIBRATED
source: MEASURED
metadata:
  allgather_payload_bytes: 64
host:
  workers: 2
  enqueue_ns: 10
  launch_ns: 12
  blocking_sync_ns: 20
  d2h_ns: 30
  coverage: [host_enqueue, d2h]
device:
  attention_ns: 40
  prepare_ns: 5
  permute_ns: 6
  expert_ns: 70
  unpermute_ns: 8
  timing_scope: kernel_e2e
  coverage: [device_kernel]
  layers:
    "1":
      attention_ns: 50
      expert_ns: 90
transport:
  mode: measured
  algorithm: 1
  protocol: 0
  modes:
    direct_ll:
      timing_scope: network_fct
      coverage: [network_fct]
""",
        )
        profile = moe_comm_profile.load_profile(path, ep=4)
        timing = moe_comm_profile.graph_timing(profile, 2, 4)
        assert timing["gpus_per_node"] == 4
        assert timing["metadata"]["bytes"] == 64
        assert timing["layers"]["0"]["attention_ns"] == 40
        assert timing["layers"]["0"]["copy_ns"] == 30
        assert timing["layers"]["0"]["launch_ns"] == 12
        assert timing["layers"]["1"]["attention_ns"] == 50
        assert timing["layers"]["1"]["expert_ns"] == 90
        try:
            moe_comm_profile.load_profile(path, required=True, ep=4)
        except moe_comm_profile.ProfileError as exc:
            assert "VALIDATED" in str(exc)
        else:
            raise AssertionError("CALIBRATED profile passed required mode")


def main():
    for test in (
        test_unvalidated_default,
        test_ep_table_and_required_mode,
        test_required_rejects_unvalidated,
        test_measured_requires_validated_and_provenance,
        test_resolved_curve_lookup,
        test_metadata_d2h_and_route_are_read,
        test_unvalidated_cannot_resolve,
        test_per_flow_requires_trace,
        test_zero_channels_cannot_claim_a_mapping,
        test_per_flow_resolves,
        test_holdout_points_stay_out_of_curve,
        test_failed_gate_cannot_be_resolved,
        test_schema2_host_device_and_graph_timing,
    ):
        test()
        print("PASS", test.__name__)
    print("all moe communication profile tests passed")


if __name__ == "__main__":
    main()