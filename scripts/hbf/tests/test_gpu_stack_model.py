#!/usr/bin/env python3
"""Self-checks for the canonical GPU stack table and stack split model.

Run from the repository root:

    python3 scripts/hbf/test_gpu_stack_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_stack_model as model  # noqa: E402

CHECKS = []


def check(name, fn):
    try:
        fn()
    except AssertionError as error:
        raise SystemExit("[FAIL] %s: %s" % (name, error))
    except Exception as error:  # noqa: BLE001 - surface the original message
        raise SystemExit("[FAIL] %s: %s: %s" % (name, type(error).__name__, error))
    CHECKS.append(name)


def approx(left, right, rel=1e-6):
    assert abs(left - right) <= max(1e-6, abs(right) * rel), (left, right)


def expect_error(kind, fn):
    try:
        fn()
    except kind:
        return
    except Exception as error:  # noqa: BLE001
        raise AssertionError("expected %s, got %s" % (kind.__name__, type(error).__name__))
    raise AssertionError("expected %s, call returned normally" % kind.__name__)


def test_table_arithmetic():
    table = model.load_table()
    valid = set(table["provenance_values"])
    for name in model.sku_names():
        sku = model.load_sku(name)
        for field, value in sku.provenance.items():
            assert value in valid, "%s.%s has invalid provenance %r" % (name, field, value)
        if not sku.stack_modelable:
            assert sku.stacks_per_gpu == 0, "%s is not modelable but has stacks" % name
            assert sku.unavailable_reason, "%s must carry unavailable_reason" % name
            continue
        assert sku.stacks_per_gpu > 0, name
        approx(sku.stack_capacity_gb * sku.stacks_per_gpu, sku.physical_capacity_gb, 1e-9)
        approx(sku.stack_bandwidth_gbps * sku.stacks_per_gpu, sku.gpu_bandwidth_gbps, 1e-3)
        assert sku.usable_capacity_gb <= sku.physical_capacity_gb, name
        assert 0.0 < sku.usable_ratio <= 1.0, name


def test_a40_rejected():
    expect_error(model.StackGeometryUnavailable, lambda: model.stack_geometry("a40"))
    try:
        model.stack_geometry("a40")
    except model.StackGeometryUnavailable as error:
        assert error.reason == "NO_HBM_STACKS_GDDR6", error.reason
        assert "not applicable" in str(error)


def test_unknown_sku():
    expect_error(model.UnknownStackSKU, lambda: model.stack_geometry("v100"))


def test_h20_variants():
    h20 = model.stack_geometry("h20_96g")
    assert h20.stacks_per_gpu == 6
    assert h20.stack_capacity_gb == 16
    h20_big = model.stack_geometry("h20_141g")
    assert h20_big.stacks_per_gpu == 6
    assert h20_big.stack_capacity_gb == 24
    assert h20_big.physical_capacity_gb == 144
    assert h20_big.usable_capacity_gb == 141
    assert h20_big.provenance["stacks"] == "ESTIMATED"
    approx(h20_big.stack_bandwidth_gbps, 4000.0 / 6.0, 1e-3)


def test_hbm_only_split():
    split = model.resolve_stack_split("h20_96g", "HBM_ONLY", gpus_per_node=8)
    assert split.hbm_stacks_per_gpu == 6
    assert split.hbf_stacks_per_gpu == 0
    assert split.hbf_capacity_bytes_per_node == 0
    approx(split.hbm_bandwidth_Bps, 4.0e12, 1e-6)
    assert split.hbm_capacity_bytes_per_gpu == 96_000_000_000


def test_hybrid_split():
    split = model.resolve_stack_split(
        "h20_96g", "HBM_HBF_HYBRID", gpus_per_node=8,
        hbf_stack_capacity_gib=512, hbf_speed_grade=2,
    )
    assert split.hbm_stacks_per_gpu == 5
    assert split.hbf_stacks_per_gpu == 1
    assert split.hbf_stacks_per_node == 8
    assert split.hbf_host_channels_per_node == 128
    approx(split.hbf_host_interface_read_bandwidth_Bps_per_node, 8 * 1536e9, 1e-9)
    approx(split.hbf_host_channel_read_bandwidth_Bps, 96e9, 1e-9)
    assert split.hbf_capacity_bytes_per_stack == 512 * 1024 ** 3
    assert split.hbf_capacity_bytes_per_node == 8 * 512 * 1024 ** 3
    approx(split.hbm_bandwidth_Bps, 5 * (4000.0 / 6.0) * 1e9, 1e-6)


def test_hbf_only_split():
    split = model.resolve_stack_split("h20_96g", "HBF_ONLY", gpus_per_node=8)
    assert split.hbm_stacks_per_gpu == 2
    assert split.hbf_stacks_per_gpu == 4
    assert split.hbf_stacks_per_node == 32
    assert split.hbf_host_channels_per_node == 512


def test_explicit_override():
    split = model.resolve_stack_split(
        "b200", "HBM_HBF_HYBRID", hbm_stacks=6, gpus_per_node=8
    )
    assert split.hbm_stacks_per_gpu == 6
    assert split.hbf_stacks_per_gpu == 2
    assert split.hbm_capacity_bytes_per_gpu == int(round(6 * 24e9 * 180.0 / 192.0))
    approx(split.hbm_bandwidth_Bps, 6 * 1000e9, 1e-9)


def test_split_errors():
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBM_HBF_HYBRID", hbm_stacks=0),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBM_ONLY", hbm_stacks=5),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBF_ONLY", hbm_stacks=6),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBM_HBF_HYBRID", hbm_stacks=7),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split(
            "h20_96g", "HBM_HBF_HYBRID", hbf_speed_grade=1,
            hbf_channels_per_stack=16,
        ),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBM_HBF_HYBRID", hbf_speed_grade=4),
    )
    expect_error(
        model.StackModelError,
        lambda: model.resolve_stack_split("h20_96g", "HBM_HBF_HYBRID", gpus_per_node=0),
    )
    expect_error(
        model.StackGeometryUnavailable,
        lambda: model.resolve_stack_split("a40", "HBM_ONLY"),
    )


def test_grade_scaling():
    grade1 = model.resolve_stack_split(
        "a100_sxm", "HBM_HBF_HYBRID", gpus_per_node=8, hbf_speed_grade=1
    )
    assert grade1.hbf_channels_per_stack == 8
    assert grade1.hbf_host_channels_per_node == 64
    approx(grade1.hbf_host_interface_read_bandwidth_Bps_per_node, 8 * 384e9, 1e-9)
    grade3 = model.resolve_stack_split(
        "a100_sxm", "HBM_HBF_HYBRID", gpus_per_node=8, hbf_speed_grade=3
    )
    approx(grade3.hbf_host_interface_read_bandwidth_Bps_per_node, 8 * 3072e9, 1e-9)


def test_capacity_feasible():
    split = model.resolve_stack_split("h20_96g", "HBM_HBF_HYBRID")
    assert model.hbm_capacity_feasible(split, 10e9, 8 * 1024 ** 3)
    assert not model.hbm_capacity_feasible(split, 80e9, 8 * 1024 ** 3)


def test_to_dict_roundtrip():
    split = model.resolve_stack_split("h20_141g", "HBM_HBF_HYBRID", gpus_per_node=8)
    payload = split.to_dict()
    required = [
        "stack_model_version",
        "gpu_stack_sku",
        "hbm_stacks_per_gpu",
        "hbf_stacks_per_gpu",
        "hbm_capacity_bytes_per_gpu",
        "hbf_capacity_bytes_per_node",
        "hbf_host_channels_per_node",
        "provenance",
    ]
    for key in required:
        assert key in payload, key
    assert payload["provenance"]["stack_geometry"] == "ESTIMATED"


def main():
    check("table_arithmetic", test_table_arithmetic)
    check("a40_rejected", test_a40_rejected)
    check("unknown_sku", test_unknown_sku)
    check("h20_variants", test_h20_variants)
    check("hbm_only_split", test_hbm_only_split)
    check("hybrid_split", test_hybrid_split)
    check("hbf_only_split", test_hbf_only_split)
    check("explicit_override", test_explicit_override)
    check("split_errors", test_split_errors)
    check("grade_scaling", test_grade_scaling)
    check("capacity_feasible", test_capacity_feasible)
    check("to_dict_roundtrip", test_to_dict_roundtrip)
    print("ALL PASS (%d checks)" % len(CHECKS))
    for name in CHECKS:
        print("  - %s" % name)


if __name__ == "__main__":
    main()