"""Fail-closed branch gate for the two supported SimAI HBF branches.

Only two branch identifiers are valid: ``legacy`` (frozen, non-DataFlow
compatibility paths under ``scripts/hbf/legacy``) and ``dataflow`` (the single
active high-fidelity path).  Any artifact that crosses into the DataFlow/DSE
pipeline must declare ``branch=dataflow`` and carry schema-v1 DataFlow assets;
anything else raises :class:`BranchGateError` instead of silently falling back.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DATAFLLOW = "dataflow"
LEGACY = "legacy"
VALID_BRANCHES = (DATAFLLOW, LEGACY)
DATAFLLOW_MTU = 1024

# Markers that belong exclusively to the removed/approximate legacy branches.
FORBIDDEN_LEGACY_MARKERS = (
    "analytical_roofline",
    "legacy_fold",
    "hybrid_approx",
    "fixed_batch",
    "scale_decode_events",
    "legacy_pass_cache",
    "kimi_supernode",
    "hbf_dynamic_bridge",
    "sim_bridge",
    "kimi_memory_model",
    "published_serving",
    "true_dataflow_engine",
    "high_fidelity_dataflow_engine",
)
FORBIDDEN_LEGACY_KEYS = {
    "legacy_pass_cache_dir",
    "legacy_pass_cache",
    "scale_trace_fields",
}
FORBIDDEN_LEGACY_VALUES = {
    "prefill_mode": {"hybrid_approx"},
    "kv_admission_mode": {"fixed_batch"},
    "transport_mode": {"legacy"},
    "method": {"analytical_roofline"},
    "memory_billing": {"legacy_fold"},
    "prefix_cache_mode": {"scalar_hit"},
}
FOUR_D_COMPONENTS = ("moe", "prefix", "sparse", "specdec")
FOUR_D_SCHEMA_VERSION = 1


class BranchGateError(ValueError):
    """Raised when an artifact violates the legacy/dataflow branch contract."""


def find_legacy_markers(value: Any, path: str = "$") -> List[str]:
    """Return dotted paths of forbidden legacy/approximate markers in *value*."""
    hits: List[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_s = str(key)
            child = f"{path}.{key_s}"
            if key_s in FORBIDDEN_LEGACY_KEYS:
                hits.append(child)
            if key_s in FORBIDDEN_LEGACY_VALUES and str(item) in FORBIDDEN_LEGACY_VALUES[key_s]:
                hits.append(f"{child}={item}")
            if isinstance(item, str):
                lowered = item.lower()
                for marker in FORBIDDEN_LEGACY_MARKERS:
                    if marker in lowered:
                        hits.append(f"{child}~{marker}")
                        break
            hits.extend(find_legacy_markers(item, child))
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            hits.extend(find_legacy_markers(item, f"{path}[{idx}]"))
    return hits


def assert_no_legacy_markers(value: Any, *, context: str = "metadata") -> None:
    hits = find_legacy_markers(value)
    if hits:
        raise BranchGateError(
            f"{context}: legacy/approximate markers are forbidden on the DataFlow path: "
            + ", ".join(hits[:12])
        )


def validate_schema_v1_tables(tensor_text: str, op_text: str) -> Dict[str, int]:
    """Validate C++ DataflowManifest schema-v1 tensor/op tables."""
    t_lines = [line for line in tensor_text.splitlines() if line.strip()]
    o_lines = [line for line in op_text.splitlines() if line.strip()]
    if not t_lines or t_lines[0].strip() != "schema_version 1":
        raise BranchGateError("tensor_table.txt is missing 'schema_version 1'")
    if not o_lines or o_lines[0].strip() != "schema_version 1":
        raise BranchGateError("op_table.txt is missing 'schema_version 1'")
    tensors = 0
    for line in t_lines[1:]:
        parts = line.split()
        if len(parts) < 4 or parts[0] != "tensor" or parts[2] != "bytes":
            raise BranchGateError(f"invalid schema-v1 tensor line: {line!r}")
        int(parts[3])
        tensors += 1
    ops = 0
    for line in o_lines[1:]:
        parts = line.split()
        if len(parts) < 6 or parts[0] != "op" or parts[2] != "layer" or parts[4] != "compute_ns":
            raise BranchGateError(f"invalid schema-v1 op line: {line!r}")
        int(parts[3])
        int(parts[5])
        ops += 1
    if tensors <= 0:
        raise BranchGateError("tensor_table.txt has no tensors")
    if ops <= 0:
        raise BranchGateError("op_table.txt has no ops")
    return {"tensors": tensors, "ops": ops}


def validate_dataflow_dir(
    dataflow_dir: Path,
    *,
    world_size: Optional[int] = None,
    require_four_d_tensors: bool = False,
) -> Dict[str, Any]:
    """Validate the complete schema-v1 DataFlow asset tree and return its summary."""
    root = Path(dataflow_dir)
    if not root.is_dir():
        raise BranchGateError(f"missing DataFlow asset directory: {root}")
    topology = root / "memory_topology.txt"
    if not topology.is_file():
        raise BranchGateError(f"missing memory_topology.txt in {root}")
    topo_text = topology.read_text()
    if not topo_text.lstrip().startswith("schema_version 1"):
        raise BranchGateError(f"memory_topology.txt is missing schema_version 1: {root}")
    rank_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("rank_")),
        key=lambda p: int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else p.name,
    )
    if not rank_dirs:
        raise BranchGateError(f"no rank_* tables under {root}")
    if world_size is not None and len(rank_dirs) != int(world_size):
        raise BranchGateError(
            f"DataFlow asset rank count mismatch: found {len(rank_dirs)}, expected {world_size}"
        )
    stats: Dict[str, Any] = {"ranks": len(rank_dirs), "tensors": 0, "ops": 0}
    dynamic_re = re.compile(r"(?:^|\s)(?:tensor\s+)?(?:w\.l\d+\.(?:b\d+\.)?exp_|kv\.l\d+\.(?:shared_pg_|priv_pg_)|specdec\.l\d+\.)")
    for rank_dir in rank_dirs:
        t_path = rank_dir / "tensor_table.txt"
        o_path = rank_dir / "op_table.txt"
        if not t_path.is_file() or not o_path.is_file():
            raise BranchGateError(
                f"rank {rank_dir.name}: missing tensor_table.txt or op_table.txt"
            )
        t_text = t_path.read_text()
        o_text = o_path.read_text()
        counts = validate_schema_v1_tables(t_text, o_text)
        if require_four_d_tensors and not dynamic_re.search(t_text):
            raise BranchGateError(
                f"rank {rank_dir.name}: missing 4-D dynamic tensors (C1-C4) in tensor_table.txt"
            )
        stats["tensors"] += counts["tensors"]
        stats["ops"] += counts["ops"]
    stats["sha256"] = dataflow_dir_sha256(root)
    return stats


def dataflow_dir_sha256(dataflow_dir: Path) -> str:
    root = Path(dataflow_dir)
    digest = hashlib.sha256()
    for path in sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: str(p.relative_to(root)),
    ):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def validate_four_d_metadata(
    meta: Dict[str, Any],
    *,
    phase: Optional[str] = None,
    context: str = "4D metadata",
) -> Dict[str, Any]:
    """Fail-closed validation of the mandatory C1-C4 dynamicity contract."""
    if not isinstance(meta, dict):
        raise BranchGateError(f"{context}: expected a mapping")
    assert_no_legacy_markers(meta, context=context)
    if int(meta.get("four_d_schema") or 0) != FOUR_D_SCHEMA_VERSION:
        raise BranchGateError(
            f"{context}: four_d_schema must be {FOUR_D_SCHEMA_VERSION}"
        )
    source = str(meta.get("four_d_source") or "").strip()
    if not source or source == "static_profile" or source == "legacy":
        raise BranchGateError(
            f"{context}: four_d_source must identify a calibrated 4-D input source, got {source!r}"
        )
    components = meta.get("four_d_components")
    if not isinstance(components, dict):
        raise BranchGateError(f"{context}: missing four_d_components mapping")
    missing = [name for name in FOUR_D_COMPONENTS if components.get(name) is not True]
    if missing:
        raise BranchGateError(
            f"{context}: four_d_components must enable C1-C4, missing/disabled: {missing}"
        )
    for key in ("four_d_profile_sha256", "four_d_input_sha256"):
        value = str(meta.get(key) or "").strip()
        if len(value) < 16:
            raise BranchGateError(f"{context}: invalid or missing {key}")
    steps = meta.get("four_d_snapshot_steps")
    if not isinstance(steps, list) or not steps:
        raise BranchGateError(f"{context}: four_d_snapshot_steps must be a non-empty list")
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise BranchGateError(
                f"{context}: four_d_snapshot_steps[{idx}] must be a step mapping"
            )
        sha = str(step.get("four_d_input_sha256") or "").strip()
        if len(sha) < 16:
            raise BranchGateError(
                f"{context}: four_d_snapshot_steps[{idx}] missing four_d_input_sha256"
            )
    if phase is not None and str(meta.get("phase") or phase) != str(phase):
        raise BranchGateError(
            f"{context}: phase mismatch: metadata={meta.get('phase')!r}, expected={phase!r}"
        )
    if "moe_workload_version" in meta:
        try:
            ver = int(meta.get("moe_workload_version"))
        except (TypeError, ValueError):
            ver = 0
        if ver < 3:
            raise BranchGateError(
                f"{context}: legacy static moe_workload_version={ver} is rejected on 4-D DSE"
            )
    return {
        "four_d_schema": FOUR_D_SCHEMA_VERSION,
        "four_d_source": source,
        "four_d_profile_sha256": str(meta["four_d_profile_sha256"]),
        "four_d_input_sha256": str(meta["four_d_input_sha256"]),
        "four_d_components": {name: True for name in FOUR_D_COMPONENTS},
        "four_d_snapshot_steps": list(steps),
    }


def validate_dataflow_metadata(
    meta: Dict[str, Any],
    *,
    dataflow_dir: Optional[Path] = None,
    world_size: Optional[int] = None,
    require_assets: bool = True,
    require_mtu: bool = False,
    require_four_d: bool = False,
    context: str = "DataFlow metadata",
) -> Dict[str, Any]:
    """Fail-closed validation of branch/schema/hash metadata and optional assets."""
    if not isinstance(meta, dict):
        raise BranchGateError(f"{context}: expected a mapping")
    branch = str(meta.get("branch") or "")
    if branch != DATAFLLOW:
        raise BranchGateError(
            f"{context}: branch must be {DATAFLLOW!r}, got {branch!r}"
        )
    if meta.get("high_fidelity") is not True:
        raise BranchGateError(f"{context}: high_fidelity must be true on branch=dataflow")
    if int(meta.get("dataflow_schema") or 0) != 1:
        raise BranchGateError(f"{context}: dataflow_schema must be 1")
    assert_no_legacy_markers(meta, context=context)
    if require_mtu:
        mtu = int(meta.get("mtu") or 0)
        if mtu != DATAFLLOW_MTU:
            raise BranchGateError(
                f"{context}: dataflow branch requires MTU={DATAFLLOW_MTU}, got {mtu}"
            )
    if require_four_d:
        if not str(meta.get("four_d_source") or "").strip():
            raise BranchGateError(f"{context}: missing 4D input source fingerprint")
        if not str(meta.get("four_d_input_sha256") or "").strip():
            raise BranchGateError(f"{context}: missing 4D input SHA256")
        if len(str(meta.get("four_d_input_sha256"))) < 16:
            raise BranchGateError(f"{context}: invalid 4D input SHA256")
        validate_four_d_metadata(meta, phase=meta.get("phase"), context=context)
    result: Dict[str, Any] = {"branch": DATAFLLOW, "schema_version": 1}
    asset_dir = Path(dataflow_dir) if dataflow_dir is not None else meta.get("dataflow_dir")
    if require_assets:
        if not asset_dir:
            raise BranchGateError(f"{context}: missing dataflow_dir")
        stats = validate_dataflow_dir(
            Path(asset_dir),
            world_size=world_size,
            require_four_d_tensors=bool(require_four_d),
        )
        expected_sha = meta.get("dataflow_asset_sha256") or meta.get("dataflow_sha256")
        if expected_sha and str(expected_sha) != stats["sha256"]:
            raise BranchGateError(
                f"{context}: DataFlow asset hash mismatch: metadata={expected_sha} actual={stats['sha256']}"
            )
        result.update(stats)
        result["dataflow_dir"] = str(asset_dir)
    return result


def validate_dataflow_manifest_row(row: Dict[str, Any], *, context: str = "manifest row") -> Dict[str, Any]:
    """Validate one executable manifest row entering the DataFlow matrix/DSE."""
    if not isinstance(row, dict):
        raise BranchGateError(f"{context}: expected a mapping")
    if str(row.get("branch") or "") != DATAFLLOW:
        raise BranchGateError(
            f"{context}: branch must be {DATAFLLOW!r}, got {row.get('branch')!r}"
        )
    if row.get("high_fidelity") is not True:
        raise BranchGateError(f"{context}: high_fidelity must be true")
    if int(row.get("dataflow_schema") or row.get("schema_version") or 0) != 1:
        raise BranchGateError(f"{context}: dataflow_schema/schema_version must be 1")
    assert_no_legacy_markers(row, context=context)
    world = row.get("world_size")
    if world is None and isinstance(row.get("parallel"), dict):
        p = row["parallel"]
        world = int(p.get("tp", 1)) * int(p.get("pp", 1)) * int(p.get("ep", 1))
    df_dir = row.get("dataflow_dir")
    if not df_dir:
        raise BranchGateError(f"{context}: missing dataflow_dir")
    return validate_dataflow_metadata(
        row,
        dataflow_dir=Path(df_dir),
        world_size=int(world) if world is not None else None,
        require_assets=True,
        require_four_d=True,
        context=context,
    )


def validate_capture_marker(
    marker_path: Path,
    expected_arch: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate a capture completion marker on the DataFlow branch."""
    path = Path(marker_path)
    if not path.is_file():
        raise BranchGateError(f"missing capture marker: {path}")
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BranchGateError(f"unreadable capture marker {path}: {exc}") from exc
    validate_dataflow_metadata(
        meta, require_assets=False, require_mtu=True, require_four_d=True, context=str(path)
    )
    if expected_arch is not None:
        for key in ("tp", "pp", "ep"):
            if key in meta and int(meta[key]) != int(expected_arch.get(key, 1)):
                raise BranchGateError(
                    f"{path}: capture {key}={meta[key]} does not match expected {expected_arch.get(key, 1)}"
                )
    return meta


def assert_branch_name(branch: str, *, allow: Iterable[str] = VALID_BRANCHES) -> str:
    value = str(branch or "")
    if value not in tuple(allow):
        raise BranchGateError(f"unsupported branch {value!r}; valid branches are {tuple(allow)}")
    return value
