#!/usr/bin/env python3
"""Validate vidur device SKU stack geometry against the canonical SimAI table.

Run from the repository root:

    PYTHONPATH=vidur-alibabacloud python3 vidur-alibabacloud/tests/test_device_sku_stacks.py
"""

import argparse
import json
import sys
from pathlib import Path

# vidur targets Python 3.9+ (argparse.BooleanOptionalAction). The shared
# accelsim environment is 3.8, so provide the symbol before importing vidur.
if not hasattr(argparse, "BooleanOptionalAction"):

    class _BooleanOptionalAction(argparse.Action):
        def __init__(self, option_strings, dest, **kwargs):
            super().__init__(option_strings, dest, nargs=0, **kwargs)

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(
                namespace,
                self.dest,
                not str(option_string).startswith("--no-"),
            )

    argparse.BooleanOptionalAction = _BooleanOptionalAction

VIDUR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = VIDUR_ROOT.parent
if str(VIDUR_ROOT) not in sys.path:
    sys.path.insert(0, str(VIDUR_ROOT))

from vidur.config.device_sku_config import BaseDeviceSKUConfig  # noqa: E402
from vidur.config.utils import get_all_subclasses  # noqa: E402

TABLE_PATH = REPO_ROOT / "scripts" / "hbf" / "configs" / "gpu_stack_skus.json"

# vidur device SKU -> canonical stack table entry
SKU_MAP = {
    "A40": "a40",
    "A100": "a100_sxm",
    "A100_PCIE": "a100_pcie",
    "H100": "h100_sxm",
    "H100_PCIE": "h100_pcie",
    "H800": "h800_sxm",
    "H20": "h20_141g",
    "H20_96G": "h20_96g",
    "B200": "b200",
}


def approx(left, right, rel=1e-3):
    assert abs(left - right) <= max(1e-6, abs(right) * rel), (left, right)


def main():
    table = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    subclasses = get_all_subclasses(BaseDeviceSKUConfig)
    assert len(subclasses) == len(SKU_MAP), (
        "expected %d device SKUs, found %d" % (len(SKU_MAP), len(subclasses))
    )

    seen = set()
    for cls in subclasses:
        config = cls()
        sku = str(config.get_type()).upper()
        assert sku in SKU_MAP, "unmapped device sku %s" % sku
        assert sku not in seen, "duplicate device sku %s" % sku
        seen.add(sku)
        entry = table["skus"][SKU_MAP[sku]]

        assert config.stacks_per_gpu == entry["stacks_per_gpu"], sku
        approx(config.gpu_bandwidth_gbps, entry["gpu_bandwidth_gbps"], 1e-6)
        approx(config.physical_memory_gb, entry["physical_capacity_gb"], 1e-6)
        approx(config.usable_memory_gb, entry["usable_capacity_gb"], 1e-6)

        if not entry["stack_modelable"]:
            assert config.stacks_per_gpu == 0, sku
            assert config.memory_type == entry["memory_type"], sku
            try:
                config.stack_geometry()
            except ValueError as error:
                assert "0 HBM stacks" in str(error), str(error)
                assert "not applicable" in str(error), str(error)
            else:
                raise AssertionError("%s must reject stack geometry" % sku)
            continue

        approx(config.stack_capacity_gb, entry["stack_capacity_gb"], 1e-6)
        approx(
            config.stack_capacity_gb * config.stacks_per_gpu,
            config.physical_memory_gb,
            1e-6,
        )
        approx(
            config.stack_bandwidth_gbps * config.stacks_per_gpu,
            config.gpu_bandwidth_gbps,
            1e-3,
        )
        assert config.total_memory_gb == config.usable_memory_gb, sku
        geometry = config.stack_geometry()
        assert geometry["stacks_per_gpu"] == config.stacks_per_gpu, sku
        assert geometry["provenance"] == config.stack_provenance, sku

    a40 = next(cls() for cls in subclasses if str(cls().get_type()).upper() == "A40")
    assert a40.memory_type == "GDDR6"
    h20 = next(cls() for cls in subclasses if str(cls().get_type()).upper() == "H20")
    assert h20.stack_provenance == "ESTIMATED"
    assert h20.stacks_per_gpu == 6 and h20.stack_capacity_gb == 24
    b200 = next(cls() for cls in subclasses if str(cls().get_type()).upper() == "B200")
    assert b200.total_memory_gb == 180 and b200.physical_memory_gb == 192

    print("ALL PASS (%d device skus)" % len(seen))
    for sku in sorted(seen):
        print("  - %s" % sku)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())