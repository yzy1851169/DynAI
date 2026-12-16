#!/usr/bin/env python3
"""Shared run validity and provenance gates for SimAI experiments.

The plan requires every analysis to fail closed unless it can prove:

* the run completed globally (not merely rc=0 or a rank-0 finish);
* the declared network flow output is present and has the expected size;
* all capabilities required by the analysis were produced by this run;
* the binary, inputs, versions and environment are recorded by content hash.

Old runs without these fields are still useful as historical data, but they
must not pass a gate that asks for the missing capability.
"""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


WORKLOAD_PREFIXES = (
    "DISTRIBUTED_INFERENCE",
    "MICRO",
    "HYBRID_TRANSFORMER",
)
GLOBAL_FINISH_SOURCES = {"inference_metrics", "sim_finish"}
DEFAULT_FRESHNESS_FIELDS = (
    "git_sha",
    "binary_sha256",
    "input_sha256",
)
ENV_KEYS = (
    "SIMAI_HBF_CONFIG",
    "SIMAI_HBF_STATS",
    "SIMAI_INFERENCE_METRICS",
    "SIMAI_DATAFLOW_STATS",
    "SIMAI_WORMHOLE",
    "SIMAI_WH_SKIP",
    "SIMAI_WH_MIN_BYTES",
    "SIMAI_NS3_SCHEDULER",
    "SIMAI_DIMENSION_UTIL",
    "SIMAI_FLOW_DRAIN",
    "AS_LOG_LEVEL",
    "AS_LOG_NAME",
    "AS_SEND_LAT",
)
_PRESENT = object()


class RunValidationError(RuntimeError):
    """Raised when a run cannot support the analysis that requested it."""


def resolve_hbf_config_path(path, results_root):
    """Find a recorded config after moving the HBF results tree."""
    if not path:
        return None
    original = Path(path)
    if original.is_file():
        return original
    for marker in ("results/hbf/configs/", "results/hbf_multinode/simai/configs/"):
        _, found, relative = str(path).partition(marker)
        if found:
            return Path(results_root) / "configs" / relative
    return original


def sha256_file(path):
    """sha256 for a regular file, or None when the path is missing."""
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo_root, *args):
    try:
        proc = subprocess.run(
            ["git"] + list(args),
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip()


def git_state(repo_root):
    """Identity of the source tree, including dirty state and submodules."""
    repo_root = Path(repo_root)
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=normal")
    submodule_blob = _git(repo_root, "submodule", "status", "--recursive")
    submodules = {}
    if submodule_blob:
        for line in submodule_blob.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                submodules[parts[1]] = parts[0].lstrip("+-")
    return {
        "git_sha": _git(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "git_status_sha256": (
            hashlib.sha256(status.encode()).hexdigest() if status is not None else None
        ),
        "submodules": submodules,
    }


def runtime_environment(environ=None):
    """Only the environment switches that can change a SimAI result."""
    environ = os.environ if environ is None else environ
    return {key: environ.get(key) for key in ENV_KEYS if key in environ}


def artifact_hashes(paths):
    """Hash files or complete directories; missing paths stay explicit."""
    hashes = {}
    for name, path in sorted(paths.items()):
        if path is None:
            hashes[name] = {"path": None, "sha256": None}
            continue
        path = Path(path)
        if path.is_dir():
            digest = hashlib.sha256()
            files = sorted(item for item in path.rglob("*") if item.is_file())
            for item in files:
                relative = item.relative_to(path).as_posix()
                digest.update(relative.encode())
                digest.update(b"\0")
                digest.update((sha256_file(item) or "").encode())
                digest.update(b"\n")
            hashes[name] = {
                "path": str(path),
                "sha256": digest.hexdigest(),
                "files": len(files),
            }
        else:
            hashes[name] = {"path": str(path), "sha256": sha256_file(path)}
    return hashes


def collect_provenance(
    repo_root,
    binary,
    input_paths,
    capabilities=None,
    versions=None,
    environ=None,
    extra=None,
):
    """Build the sidecar payload required by plan section P0."""
    binary = Path(binary) if binary else None
    payload = {
        **git_state(repo_root),
        "binary": str(binary) if binary else None,
        "binary_sha256": sha256_file(binary),
        "input_sha256": artifact_hashes(input_paths),
        "runtime_env": runtime_environment(environ),
        "capabilities": dict(capabilities or {}),
        "versions": dict(versions or {}),
    }
    if extra:
        payload.update(extra)
    return payload


def write_provenance(run_dir, payload):
    """Atomically write provenance next to metrics.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "provenance.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, target)
    return target


def load_run_record(path):
    """Load metrics plus provenance, with explicit top-level metrics winning."""
    path = Path(path)
    if path.is_dir():
        metrics_path = path / "metrics.json"
        provenance_path = path / "provenance.json"
        if not metrics_path.is_file() and provenance_path.is_file():
            metrics_path = None
        if metrics_path is None and not provenance_path.is_file():
            raise RunValidationError("no metrics.json/provenance.json under %s" % path)
    else:
        if path.name == "metrics.json":
            metrics_path = path
            provenance_path = path.with_name("provenance.json")
        elif path.name == "provenance.json":
            metrics_path = None
            provenance_path = path
        else:
            raise RunValidationError("expected metrics.json/provenance.json, got %s" % path)

    metrics = {}
    provenance = {}
    if metrics_path is not None and metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text())

    nested = metrics.pop("provenance", None)
    record = dict(provenance)
    record.update(nested or {})
    record.update(metrics)
    # Capability/version maps are allowed to be nested in provenance.json while
    # analyses ask for the flattened names directly.
    for block in ("capabilities", "versions"):
        values = record.get(block)
        if isinstance(values, dict):
            for key, value in values.items():
                record.setdefault(key, value)
    record["_metrics_path"] = str(metrics_path) if metrics_path else None
    record["_provenance_path"] = (
        str(provenance_path) if provenance_path.is_file() else None
    )
    record["_run_dir"] = str((metrics_path or provenance_path).parent)
    return record


def _normalise_requirements(require):
    if not require:
        return {}
    if isinstance(require, dict):
        return dict(require)
    return {key: _PRESENT for key in require}


def _missing_fields(record, fields, prefix, errors):
    for field in fields:
        if field not in record or record.get(field) in (None, "", {}):
            errors.append("%s%s is missing" % (prefix, field))


def _check_requirements(record, require, errors, prefix="capability "):
    for key, expected in _normalise_requirements(require).items():
        if key not in record or record.get(key) in (None, ""):
            errors.append("%s%s is missing" % (prefix, key))
            continue
        if expected is not _PRESENT and record.get(key) != expected:
            errors.append(
                "%s%s=%r, required %r"
                % (prefix, key, record.get(key), expected)
            )


def count_fct_rows(path):
    rows = 0
    with Path(path).open(errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if line and not line.startswith("#"):
                rows += 1
    return rows


def _discover_fct_path(run_dir, explicit):
    if explicit:
        return Path(explicit)
    run_dir = Path(run_dir)
    candidates = (
        run_dir / "ns3_fct_output_file.txt",
        run_dir / "fct.txt",
        run_dir / "fct_output.txt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _global_finish(record):
    source = record.get("finish_source")
    pp = int((record.get("parallel") or {}).get("pp") or 1)
    if source == "rank0_legacy" and pp > 1:
        return False, "PP>1 uses rank0_legacy instead of a global finish"
    if source == "rank0_legacy":
        return False, "rank0_legacy is not accepted as a global finish"
    if source in GLOBAL_FINISH_SOURCES:
        return True, None
    for field in ("max_finish_tick_ns", "global_finish_tick_ns", "sim_time_ns"):
        try:
            if int(record.get(field) or 0) > 0:
                return True, None
        except (TypeError, ValueError):
            pass
    return False, "no global finish marker (SIMAI_FINISH or NS3_STATS)"


def assert_run_valid(
    path,
    require=None,
    expected_flows=None,
    fct_path=None,
    allow_rank0_legacy=False,
):
    """Fail unless a run is complete and has the requested capabilities.

    ``expected_flows=0`` explicitly records a run with no network flows. For a
    network run, provide the expected count or persist it as ``expected_flows``
    in metrics/provenance.
    """
    record = load_run_record(path)
    errors = []
    _check_requirements(record, require, errors)
    if record.get("status") != "OK":
        errors.append("status=%r, expected 'OK'" % record.get("status"))
    for key in ("returncode", "rc"):
        if key in record and record.get(key) not in (None, 0):
            errors.append("%s=%r, expected 0" % (key, record.get(key)))

    finish_ok, finish_error = _global_finish(record)
    if allow_rank0_legacy and record.get("finish_source") == "rank0_legacy":
        finish_ok, finish_error = True, None
    if not finish_ok:
        errors.append(finish_error)

    created = record.get("flows_created")
    completed = record.get("flows_completed")
    incomplete = record.get("flows_incomplete")
    if incomplete not in (None, 0):
        errors.append("flows_incomplete=%r, expected 0" % incomplete)
    if created is not None and completed is not None and created != completed:
        errors.append(
            "flow ledger does not close: created=%r completed=%r"
            % (created, completed)
        )

    expected = record.get("expected_flows") if expected_flows is None else expected_flows
    if expected is None and created is not None:
        expected = created
    if expected is None:
        errors.append(
            "expected_flows is not recorded; pass it explicitly or persist it"
        )
    else:
        expected = int(expected)
        resolved_fct = _discover_fct_path(record["_run_dir"], fct_path)
        actual = count_fct_rows(resolved_fct) if resolved_fct else 0
        if expected == 0:
            if actual:
                errors.append(
                    "expected_flows=0 but %s has %d rows" % (resolved_fct, actual)
                )
        elif actual != expected:
            errors.append(
                "expected %d FCT flows, found %d%s"
                % (
                    expected,
                    actual,
                    "" if resolved_fct else " (no FCT file)",
                )
            )

    if errors:
        raise RunValidationError(
            "%s failed validation:\n- %s" % (path, "\n- ".join(errors))
        )
    return record


def assert_data_fresh(
    path,
    require=None,
    required_fields=DEFAULT_FRESHNESS_FIELDS,
    require_hashes=(),
    forbid_git_dirty=False,
):
    """Fail unless the run carries the provenance required for a new analysis."""
    record = load_run_record(path)
    errors = []
    _missing_fields(record, required_fields, "", errors)
    if forbid_git_dirty and record.get("git_dirty"):
        errors.append("git_dirty=true (clean tree required)")
    _check_requirements(record, require, errors)

    hashes = record.get("input_sha256") or {}
    for name in require_hashes:
        entry = hashes.get(name)
        if not isinstance(entry, dict) or not entry.get("sha256"):
            errors.append("input_sha256.%s is missing or unhashed" % name)

    binary = record.get("binary_sha256")
    if isinstance(binary, dict):
        binary = next((value for value in binary.values() if value), None)
    if "binary_sha256" in required_fields and not binary:
        errors.append("binary_sha256 is empty")

    if errors:
        raise RunValidationError(
            "%s is not fresh enough for this analysis:\n- %s"
            % (path, "\n- ".join(errors))
        )
    return record


def validate_workload_file(path):
    """Reject the common -w/-n swap before starting a simulator."""
    path = Path(path)
    if not path.is_file():
        raise RunValidationError("workload not found: %s" % path)
    with path.open(errors="replace") as stream:
        first = ""
        for line in stream:
            if line.strip():
                first = line.strip()
                break
    if not first.startswith(WORKLOAD_PREFIXES):
        raise RunValidationError(
            "[FATAL] -w looks like a topology, not a workload: %s" % path
        )
    return first


def validate_topology_file(path):
    """Check the six-field topology header documented in AGENTS.md."""
    path = Path(path)
    if not path.is_file():
        raise RunValidationError("topology not found: %s" % path)
    with path.open(errors="replace") as stream:
        first = ""
        for line in stream:
            if line.strip():
                first = line.strip()
                break
    fields = first.split()
    if len(fields) != 6:
        raise RunValidationError(
            "[FATAL] -n looks like a workload, not a topology: %s" % path
        )
    try:
        [int(value) for value in fields[:5]]
    except ValueError:
        raise RunValidationError(
            "[FATAL] topology header must be "
            "'<nodes> <gpus> <servers> <switches> <links> <sku>': %s" % path
        )
    if not re.match(r"^[A-Za-z0-9_.+-]+$", fields[5]):
        raise RunValidationError("invalid topology sku %r in %s" % (fields[5], path))
    return first


def validate_simai_inputs(workload, topology):
    validate_workload_file(workload)
    validate_topology_file(topology)
