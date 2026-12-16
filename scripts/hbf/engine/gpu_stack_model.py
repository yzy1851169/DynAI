#!/usr/bin/env python3
"""Canonical GPU HBM stack geometry and stack-level HBM/HBF split model.

The single source of truth is ``scripts/hbf/configs/gpu_stack_skus.json``,
derived from ``nvidia_gpu_hbm_stack_specs.md``.  A GPU has ``N`` stack slots;
``h`` of them stay HBM and ``b = N - h`` become HBF stacks.  Capacity and
bandwidth scale with the number of stacks of each kind.

Units: SKU capacities and bandwidths are decimal GB / GBps (vendor
convention).  HBF stack capacity is decimal GiB (OCP reference cube).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

GB = 1e9
GIB = 1024.0 ** 3
DEFAULT_TABLE = Path(__file__).resolve().parents[1] / "configs" / "gpu_stack_skus.json"
DEFAULT_HBF_STACK_CAPACITY_GIB = 512.0
DEFAULT_HBF_SPEED_GRADE = 2

# OCP HBF v0.7.0 host interface grades (per stack).
GRADE_CHANNELS_PER_STACK = {1: 8, 2: 16, 3: 16}
GRADE_INTERFACE_BPS_PER_STACK = {
    1: 384.0 * GB,
    2: 1536.0 * GB,
    3: 3072.0 * GB,
}

MODE_HBM_ONLY = "HBM_ONLY"
MODE_HBF_ONLY = "HBF_ONLY"
MODE_HYBRID = "HBM_HBF_HYBRID"
MODE_DISABLED = "DISABLED"

_CAPACITY_TOLERANCE = 1e-6
_BANDWIDTH_TOLERANCE = 1e-3

_TABLE_CACHE = {}


class StackModelError(ValueError):
    """Base error for stack geometry and split problems."""


class UnknownStackSKU(StackModelError):
    def __init__(self, sku, available):
        self.sku = sku
        self.available = list(available)
        super().__init__(
            "unknown GPU stack sku '%s'; available: %s"
            % (sku, ", ".join(sorted(self.available)))
        )


class StackGeometryUnavailable(StackModelError):
    def __init__(self, sku, reason):
        self.sku = sku
        self.reason = reason
        super().__init__(
            "stack geometry unavailable for sku=%s: %s; stack-level HBM/HBF "
            "split is not applicable" % (sku, reason)
        )


@dataclass(frozen=True)
class StackSKU:
    key: str
    display_name: str
    memory_type: str
    stacks_per_gpu: int
    stack_capacity_gb: Optional[float]
    physical_capacity_gb: float
    usable_capacity_gb: float
    gpu_bandwidth_gbps: float
    stack_bandwidth_gbps: Optional[float]
    stack_modelable: bool
    unavailable_reason: Optional[str]
    source: str
    provenance: Dict[str, str] = field(default_factory=dict)

    @property
    def usable_ratio(self):
        if self.physical_capacity_gb <= 0:
            return 1.0
        return self.usable_capacity_gb / self.physical_capacity_gb

    def as_dict(self):
        return {
            "sku": self.key,
            "display_name": self.display_name,
            "memory_type": self.memory_type,
            "stacks_per_gpu": self.stacks_per_gpu,
            "stack_capacity_gb": self.stack_capacity_gb,
            "physical_capacity_gb": self.physical_capacity_gb,
            "usable_capacity_gb": self.usable_capacity_gb,
            "gpu_bandwidth_gbps": self.gpu_bandwidth_gbps,
            "stack_bandwidth_gbps": self.stack_bandwidth_gbps,
            "stack_modelable": self.stack_modelable,
            "source": self.source,
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class StackSplit:
    gpu_stack_sku: str
    display_name: str
    memory_type: str
    mode: str
    stacks_per_gpu: int
    hbm_stacks_per_gpu: int
    hbf_stacks_per_gpu: int
    gpus_per_node: int
    hbm_physical_capacity_bytes_per_gpu: int
    hbm_capacity_bytes_per_gpu: int
    hbm_bandwidth_Bps: float
    hbf_stack_capacity_gib: float
    hbf_capacity_bytes_per_stack: int
    hbf_capacity_bytes_per_gpu: int
    hbf_capacity_bytes_per_node: int
    hbf_stacks_per_node: int
    hbf_speed_grade: int
    hbf_channels_per_stack: int
    hbf_host_channels_per_node: int
    hbf_host_channel_read_bandwidth_Bps: float
    hbf_host_interface_read_bandwidth_Bps_per_stack: float
    hbf_host_interface_read_bandwidth_Bps_per_node: float
    provenance: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        return {
            "stack_model_version": 1,
            "gpu_stack_sku": self.gpu_stack_sku,
            "display_name": self.display_name,
            "memory_type": self.memory_type,
            "mode": self.mode,
            "stacks_per_gpu": self.stacks_per_gpu,
            "hbm_stacks_per_gpu": self.hbm_stacks_per_gpu,
            "hbf_stacks_per_gpu": self.hbf_stacks_per_gpu,
            "gpus_per_node": self.gpus_per_node,
            "hbm_physical_capacity_bytes_per_gpu": self.hbm_physical_capacity_bytes_per_gpu,
            "hbm_capacity_bytes_per_gpu": self.hbm_capacity_bytes_per_gpu,
            "hbm_bandwidth_Bps": self.hbm_bandwidth_Bps,
            "hbf_stack_capacity_gib": self.hbf_stack_capacity_gib,
            "hbf_capacity_bytes_per_stack": self.hbf_capacity_bytes_per_stack,
            "hbf_capacity_bytes_per_gpu": self.hbf_capacity_bytes_per_gpu,
            "hbf_capacity_bytes_per_node": self.hbf_capacity_bytes_per_node,
            "hbf_stacks_per_node": self.hbf_stacks_per_node,
            "hbf_speed_grade": self.hbf_speed_grade,
            "hbf_channels_per_stack": self.hbf_channels_per_stack,
            "hbf_host_channels_per_node": self.hbf_host_channels_per_node,
            "hbf_host_channel_read_bandwidth_Bps": self.hbf_host_channel_read_bandwidth_Bps,
            "hbf_host_interface_read_bandwidth_Bps_per_stack": self.hbf_host_interface_read_bandwidth_Bps_per_stack,
            "hbf_host_interface_read_bandwidth_Bps_per_node": self.hbf_host_interface_read_bandwidth_Bps_per_node,
            "provenance": dict(self.provenance),
        }


def load_table(path=None):
    table_path = Path(path) if path is not None else DEFAULT_TABLE
    key = str(table_path.resolve())
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    if not table_path.is_file():
        raise StackModelError("stack sku table not found: %s" % table_path)
    table = json.loads(table_path.read_text(encoding="utf-8"))
    if table.get("schema_version") != 1:
        raise StackModelError(
            "unsupported stack sku table schema_version: %r"
            % table.get("schema_version")
        )
    _TABLE_CACHE[key] = table
    return table


def sku_names(path=None):
    return sorted(load_table(path)["skus"].keys())


def load_sku(name, path=None):
    table = load_table(path)
    entry = table["skus"].get(name)
    if entry is None:
        raise UnknownStackSKU(name, table["skus"].keys())
    return _build_sku(name, entry)


def stack_geometry(name, path=None):
    sku = load_sku(name, path)
    if not sku.stack_modelable or sku.stacks_per_gpu <= 0:
        raise StackGeometryUnavailable(
            name, sku.unavailable_reason or "STACK_LAYOUT_NOT_DEFINED"
        )
    return sku


def _build_sku(name, entry):
    stacks = int(entry.get("stacks_per_gpu") or 0)
    stack_capacity = entry.get("stack_capacity_gb")
    physical = float(entry.get("physical_capacity_gb") or 0.0)
    usable = float(entry.get("usable_capacity_gb") or 0.0)
    gpu_bandwidth = float(entry.get("gpu_bandwidth_gbps") or 0.0)
    stack_bandwidth = entry.get("stack_bandwidth_gbps")
    provenance = dict(entry.get("provenance") or {})

    if entry.get("stack_modelable") and stacks > 0:
        if stack_capacity is None or float(stack_capacity) <= 0.0:
            raise StackModelError("%s: stack_capacity_gb must be positive" % name)
        stack_capacity = float(stack_capacity)
        if abs(stack_capacity * stacks - physical) > max(
            _CAPACITY_TOLERANCE, physical * _CAPACITY_TOLERANCE
        ):
            raise StackModelError(
                "%s: stack_capacity_gb x stacks (%f) disagrees with "
                "physical_capacity_gb (%f)"
                % (name, stack_capacity * stacks, physical)
            )
        if stack_bandwidth is None:
            stack_bandwidth = gpu_bandwidth / float(stacks)
        else:
            stack_bandwidth = float(stack_bandwidth)
            if abs(stack_bandwidth * stacks - gpu_bandwidth) > max(
                1e-6, gpu_bandwidth * _BANDWIDTH_TOLERANCE
            ):
                raise StackModelError(
                    "%s: stack_bandwidth_gbps x stacks (%f) disagrees with "
                    "gpu_bandwidth_gbps (%f)"
                    % (name, stack_bandwidth * stacks, gpu_bandwidth)
                )
    else:
        stack_capacity = None
        stack_bandwidth = None

    return StackSKU(
        key=name,
        display_name=entry.get("display_name", name),
        memory_type=entry.get("memory_type", "UNKNOWN"),
        stacks_per_gpu=stacks,
        stack_capacity_gb=stack_capacity,
        physical_capacity_gb=physical,
        usable_capacity_gb=usable,
        gpu_bandwidth_gbps=gpu_bandwidth,
        stack_bandwidth_gbps=stack_bandwidth,
        stack_modelable=bool(entry.get("stack_modelable")),
        unavailable_reason=entry.get("unavailable_reason"),
        source=entry.get("source", ""),
        provenance=provenance,
    )


def normalize_mode(mode):
    text = str(mode or "").strip().upper().replace("-", "_")
    if text in (MODE_HBM_ONLY, "HBMONLY"):
        return MODE_HBM_ONLY
    if text in (MODE_HBF_ONLY, "HBFONLY"):
        return MODE_HBF_ONLY
    if text in (MODE_HYBRID, "HYBRID"):
        return MODE_HYBRID
    if text in (MODE_DISABLED, "OFF", "NONE"):
        return MODE_DISABLED
    raise StackModelError("unknown memory mode for stack split: %r" % mode)


def default_hbm_stacks(sku, mode):
    total = sku.stacks_per_gpu
    mode = normalize_mode(mode)
    if mode in (MODE_HBM_ONLY, MODE_DISABLED):
        return total
    if mode == MODE_HBF_ONLY:
        return min(2, max(1, total - 1))
    return max(1, total - 1)


def resolve_stack_split(
    sku_name,
    mode,
    hbm_stacks=None,
    gpus_per_node=1,
    hbf_stack_capacity_gib=DEFAULT_HBF_STACK_CAPACITY_GIB,
    hbf_speed_grade=DEFAULT_HBF_SPEED_GRADE,
    hbf_channels_per_stack=None,
    hbm_usable_ratio=None,
):
    sku = stack_geometry(sku_name)
    mode = normalize_mode(mode)
    total = sku.stacks_per_gpu
    if gpus_per_node <= 0:
        raise StackModelError("gpus_per_node must be positive")
    if hbf_stack_capacity_gib <= 0:
        raise StackModelError("hbf_stack_capacity_gib must be positive")
    if hbf_speed_grade not in GRADE_CHANNELS_PER_STACK:
        raise StackModelError("hbf_speed_grade must be 1, 2 or 3")

    if hbm_stacks is None:
        hbm_stacks = default_hbm_stacks(sku, mode)
    hbm_stacks = int(hbm_stacks)
    hbf_stacks = total - hbm_stacks

    if hbm_stacks < 0 or hbf_stacks < 0:
        raise StackModelError(
            "hbm_stacks=%d is out of range for %s with %d stacks"
            % (hbm_stacks, sku_name, total)
        )
    if hbm_stacks < 1:
        raise StackModelError(
            "hbm_stacks must be >= 1: KV cache and staging live in HBM"
        )
    if mode in (MODE_HBF_ONLY, MODE_HYBRID) and hbf_stacks < 1:
        raise StackModelError(
            "mode %s requires at least one HBF stack (hbm_stacks=%d of %d)"
            % (mode, hbm_stacks, total)
        )
    if mode in (MODE_HBM_ONLY, MODE_DISABLED) and hbf_stacks != 0:
        raise StackModelError(
            "mode %s requires hbm_stacks=%d (all stacks HBM), got %d"
            % (mode, total, hbm_stacks)
        )

    grade_channels = GRADE_CHANNELS_PER_STACK[hbf_speed_grade]
    if hbf_channels_per_stack is None:
        channels_per_stack = grade_channels
    else:
        channels_per_stack = int(hbf_channels_per_stack)
        if channels_per_stack != grade_channels:
            raise StackModelError(
                "speed grade %d requires %d channels per stack, got %d"
                % (hbf_speed_grade, grade_channels, channels_per_stack)
            )

    usable_ratio = sku.usable_ratio
    if hbm_usable_ratio is not None:
        usable_ratio = float(hbm_usable_ratio)
        if not 0.0 < usable_ratio <= 1.0:
            raise StackModelError("hbm_usable_ratio must be in (0, 1]")
    hbm_physical_bytes = int(round(hbm_stacks * sku.stack_capacity_gb * GB))
    hbm_capacity_bytes = int(
        round(hbm_stacks * sku.stack_capacity_gb * GB * usable_ratio)
    )
    hbm_bandwidth_Bps = hbm_stacks * sku.stack_bandwidth_gbps * GB

    hbf_capacity_per_stack = int(round(hbf_stack_capacity_gib * GIB))
    hbf_capacity_per_gpu = hbf_stacks * hbf_capacity_per_stack
    hbf_capacity_per_node = gpus_per_node * hbf_capacity_per_gpu
    hbf_stacks_per_node = gpus_per_node * hbf_stacks
    hbf_channels_per_node = hbf_stacks_per_node * channels_per_stack
    hbf_stack_interface = GRADE_INTERFACE_BPS_PER_STACK[hbf_speed_grade]
    hbf_interface_per_node = hbf_stacks_per_node * hbf_stack_interface
    hbf_channel_bandwidth = (
        hbf_stack_interface / channels_per_stack if channels_per_stack else 0.0
    )

    provenance = {
        "stack_table": "scripts/hbf/configs/gpu_stack_skus.json",
        "stack_table_source": sku.source,
        "stack_geometry": _worst_provenance(sku.provenance),
        "stack_geometry_fields": dict(sku.provenance),
        "hbm_capacity": "STACK_DERIVED_USABLE_RATIO_%.6f" % usable_ratio,
        "hbm_bandwidth": "STACK_DERIVED",
        "hbf_capacity": "SCENARIO_OCP_CUBE_SCALED"
        if hbf_stack_capacity_gib > 512.0
        else "SCENARIO_OCP_CUBE",
        "hbf_interface": "OCP_GRADE_%d_PER_STACK" % hbf_speed_grade,
    }

    return StackSplit(
        gpu_stack_sku=sku_name,
        display_name=sku.display_name,
        memory_type=sku.memory_type,
        mode=mode,
        stacks_per_gpu=total,
        hbm_stacks_per_gpu=hbm_stacks,
        hbf_stacks_per_gpu=hbf_stacks,
        gpus_per_node=gpus_per_node,
        hbm_physical_capacity_bytes_per_gpu=hbm_physical_bytes,
        hbm_capacity_bytes_per_gpu=hbm_capacity_bytes,
        hbm_bandwidth_Bps=hbm_bandwidth_Bps,
        hbf_stack_capacity_gib=float(hbf_stack_capacity_gib),
        hbf_capacity_bytes_per_stack=hbf_capacity_per_stack,
        hbf_capacity_bytes_per_gpu=hbf_capacity_per_gpu,
        hbf_capacity_bytes_per_node=hbf_capacity_per_node,
        hbf_stacks_per_node=hbf_stacks_per_node,
        hbf_speed_grade=hbf_speed_grade,
        hbf_channels_per_stack=channels_per_stack,
        hbf_host_channels_per_node=hbf_channels_per_node,
        hbf_host_channel_read_bandwidth_Bps=hbf_channel_bandwidth,
        hbf_host_interface_read_bandwidth_Bps_per_stack=hbf_stack_interface,
        hbf_host_interface_read_bandwidth_Bps_per_node=hbf_interface_per_node,
        provenance=provenance,
    )


def hbm_stack_profile(sku_name, hbm_stacks=None, hbm_usable_ratio=None):
    """HBM-only slice of a GPU, independent of the HBF memory mode.

    Used by the workload generator to set the roofline memory term without
    forcing a particular memory mode.
    """
    sku = stack_geometry(sku_name)
    total = sku.stacks_per_gpu
    hbm = total if hbm_stacks is None else int(hbm_stacks)
    if hbm < 1 or hbm > total:
        raise StackModelError(
            "hbm_stacks=%d is out of range for %s with %d stacks"
            % (hbm, sku_name, total)
        )
    usable_ratio = sku.usable_ratio
    if hbm_usable_ratio is not None:
        usable_ratio = float(hbm_usable_ratio)
        if not 0.0 < usable_ratio <= 1.0:
            raise StackModelError("hbm_usable_ratio must be in (0, 1]")
    return {
        "gpu_stack_sku": sku_name,
        "stacks_per_gpu": total,
        "hbm_stacks_per_gpu": hbm,
        "hbm_capacity_bytes_per_gpu": int(
            round(hbm * sku.stack_capacity_gb * GB * usable_ratio)
        ),
        "hbm_bandwidth_Bps": hbm * sku.stack_bandwidth_gbps * GB,
        "provenance": "STACK_DERIVED:%s:hbm%d" % (sku_name, hbm),
    }


def hbm_capacity_feasible(split, kv_bytes, reserve_bytes):
    return kv_bytes + reserve_bytes <= split.hbm_capacity_bytes_per_gpu


def resolved_config_path(root, topology, family, mode, batch, routing):
    """Locate one resolved HBF config under a stack-suffixed layout.

    The resolved tree gained a stack-dimension level in schema 1.1
    (`<MODE>/<sku>_hbm<N>_hbf<M>/<batch>/<routing>.conf`), so callers must not
    pin the path by hand. Globbing and asserting a single hit keeps the drivers
    working when the split key changes.
    """
    base = Path(root) / "configs" / "resolved" / topology / family / mode
    pattern = "*/b%s/%s.conf" % (batch, routing)
    matches = sorted(base.glob(pattern))
    if len(matches) != 1:
        raise StackModelError(
            "expected exactly one resolved config for %s/%s/%s b%s/%s, found %d"
            % (topology, family, mode, batch, routing, len(matches))
        )
    return matches[0]


def _worst_provenance(provenance):
    order = [
        "OFFICIAL",
        "SECONDARY_SOURCE",
        "DERIVED",
        "ESTIMATED",
        "UNVERIFIED",
        "NOT_APPLICABLE",
        "ASSUMED_SIMULATOR_VALUE",
    ]
    worst = "OFFICIAL"
    for value in provenance.values():
        if value in order and order.index(value) > order.index(worst):
            worst = value
    return worst