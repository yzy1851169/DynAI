#!/usr/bin/env python3
"""Offline tests for the calibration holdout split and shape probe.

No GPU or torchrun is required: the split/gate logic is pure Python, and the
shape matrix is a deterministic function of (world, mode, tokens).
"""

import tempfile
from pathlib import Path

import calibrate_moe_comm
import moe_comm_profile


def _point(per_peer_bytes, world, latency_ns):
    return {
        "per_peer_bytes": per_peer_bytes,
        "collective_outgoing_bytes": per_peer_bytes * world,
        "latency_ns": {"p50": latency_ns, "p90": int(latency_ns * 1.1)},
        "effective_gbps": per_peer_bytes * world / float(latency_ns),
    }


def test_linear_points_pass_gate():
    world = 4
    launch = 5000.0
    slope = 2.0e-3  # ns per byte
    measurements = [
        _point(size, world, launch + size * world * slope)
        for size in (2048, 8192, 131072, 1048576, 4194304)
    ]
    model, validation = calibrate_moe_comm.evaluate_model(measurements, 0.2, 10.0, 20.0)
    assert model is not None
    assert validation["passed"] is True
    assert validation["fit_per_peer_bytes"] == [2048, 8192, 131072, 1048576]
    assert validation["holdout_per_peer_bytes"] == [4194304]
    assert validation["median_abs_pct_error"] < 1e-6
    assert len(validation["signed_error_pct"]) == 1


def test_holdout_size_is_predicted_not_copied():
    world = 4
    measurements = [_point(size, world, 5000 + size * world * 2.0e-3)
                    for size in (2048, 8192, 131072, 1048576)]
    # The largest point breaks the line by 3x: the fit must not absorb it.
    measurements.append(_point(4194304, world, 3 * (5000 + 4194304 * world * 2.0e-3)))
    model, validation = calibrate_moe_comm.evaluate_model(measurements, 0.2, 10.0, 20.0)
    assert model is not None
    assert validation["passed"] is False
    assert validation["holdout_per_peer_bytes"] == [4194304]
    assert validation["median_abs_pct_error"] > 20.0
    assert validation["signed_error_pct"][0] < 0


def test_split_keeps_two_fit_points():
    measurements = [_point(size, 2, 1000 + size * 2)
                    for size in (2048, 8192)]
    fit, holdout, sizes = calibrate_moe_comm._split_points(measurements, 0.2)
    assert [item["per_peer_bytes"] for item in fit] == [2048, 8192]
    assert holdout == [] and sizes == []
    model, validation = calibrate_moe_comm.evaluate_model(measurements)
    assert model is None
    assert validation["passed"] is False
    assert "holdout split" in validation["reason"]


def test_skew_matrix_shapes():
    single = calibrate_moe_comm._skew_counts(4, "single_peer", 64)
    assert single[0] == [64, 0, 0, 0]
    assert single[3] == [64, 0, 0, 0]
    # rank 0 receives everything, every other rank receives nothing at all.
    assert [single[src][0] for src in range(4)] == [64, 64, 64, 64]
    assert [single[src][2] for src in range(4)] == [0, 0, 0, 0]
    zipf = calibrate_moe_comm._skew_counts(4, "zipf", 64)
    assert zipf[0] == [64, 32, 21, 16]
    assert all(zipf[src][src] == 64 for src in range(4))


def test_shapes_are_reported_and_gated():
    model = (5000.0, 500.0)
    shapes = [
        {
            "shape": "single_peer_tokens64",
            "max_per_peer_bytes": 512,
            "collective_outgoing_bytes": 512,
            "latency_ns": {"p50": 9000, "p90": 10000},
            "in_curve_fit": False,
        }
    ]
    report = calibrate_moe_comm.evaluate_shapes(model, shapes, 10.0, 20.0)
    assert report is not None
    assert report["passed"] is False
    assert abs(report["rows"][0]["signed_error_pct"]) > 20.0
    assert report["rows"][0]["shape"] == "single_peer_tokens64"
    assert calibrate_moe_comm.evaluate_shapes(None, shapes) is None


def test_measured_profile_resolves_fit_split_only():
    """A calibrated YAML must resolve a curve that excludes the holdout."""
    world = 4
    launch = 5000.0
    slope = 2.0e-3
    measurements = [
        _point(size, world, launch + size * world * slope)
        for size in (2048, 8192, 131072, 1048576, 4194304)
    ]
    model, validation = calibrate_moe_comm.evaluate_model(measurements, 0.2, 10.0, 20.0)
    assert validation["passed"] is True
    payload = {
        "schema_version": 1,
        "status": "VALIDATED",
        "source": "MEASURED",
        "profile_id": "offline-fixture",
        "metadata": {"prepare_ns": 0, "publish_prepare_ns": 0, "sync_ns": 0},
        "transport": {
            "mode": "legacy",
            "per_flow_override": False,
            "channel_mapping": "UNKNOWN",
        },
        "validation": validation,
        "measurements": {"all_to_all_single": measurements},
    }
    import yaml

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "moe_communication.yaml"
        source.write_text(yaml.safe_dump(payload, sort_keys=False))
        profile = moe_comm_profile.load_profile(source, required=True, ep=world)
        resolved = Path(tmp) / "resolved.csv"
        moe_comm_profile.write_resolved_profile(resolved, profile, world)
        text = resolved.read_text()
        assert (
            "# fit_per_peer_bytes 2048,8192,131072,1048576" in text
        ), text
        assert "# holdout_per_peer_bytes 4194304" in text
        # The resolved curve only carries fit collectives; the 4 MiB point is
        # absent from the table and therefore predicted by the linear fit.
        curve_rows = [line for line in text.splitlines() if line.startswith("curve,")]
        assert len(curve_rows) == 4, curve_rows
        predicted = moe_comm_profile.lookup_curve_ns(resolved, 4194304 * world, world)
        expected = launch + 4194304 * world * slope
        assert abs(predicted - expected) / expected < 1e-6


def test_exposed_sync_subtracts_covered_work():
    # A full host wait of 30 us that already contains a 20 us AllGather and a
    # 4 us D2H copy must book only the remaining 6 us, and never go negative.
    assert calibrate_moe_comm.exposed_sync_ns(30000, [20000, 4000]) == 6000
    assert calibrate_moe_comm.exposed_sync_ns(1000, [20000, 4000]) == 0
    assert calibrate_moe_comm.exposed_sync_ns(10, []) == 10


def main():
    for test in (
        test_linear_points_pass_gate,
        test_holdout_size_is_predicted_not_copied,
        test_split_keeps_two_fit_points,
        test_skew_matrix_shapes,
        test_shapes_are_reported_and_gated,
        test_measured_profile_resolves_fit_split_only,
        test_exposed_sync_subtracts_covered_work,
    ):
        test()
        print("PASS", test.__name__)
    print("all calibration holdout tests passed")


if __name__ == "__main__":
    main()