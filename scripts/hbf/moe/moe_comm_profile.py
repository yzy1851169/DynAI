#!/usr/bin/env python3
"""Load and validate MoE communication timing profiles.

A profile is evidence, not a tuning knob.  Structural v2 workloads may run
without one, but they are then explicitly ``NOT_VALIDATED``.  Required mode
fails closed instead of silently substituting zero or a guessed 3x factor.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is present in the project env
    yaml = None

PROFILE_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = {1, 2}
VALID_STATUS = {"NOT_VALIDATED", "CALIBRATED", "VALIDATED"}


class ProfileError(ValueError):
    """Raised for missing or malformed communication profiles."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_profile(path: Optional[Path], *, required: bool = False,
                 ep: int = 1, require_measured: bool = False) -> Dict:
    """Return metadata timings plus provenance and validation status."""

    if path is None:
        if required:
            raise ProfileError("MOE_PROFILE_REQUIRED: no timing profile supplied")
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "path": None,
            "sha256": None,
            "status": "NOT_VALIDATED",
            "source": "ASSUMED_ZERO",
            "host": {},
            "device": {},
            "metadata": {
                "prepare_ns": 0,
                "sync_ns": 0,
                "publish_prepare_ns": 0,
                "d2h_ns": 0,
                "route_ns": 0,
            },
            "transport": {
                "mode": "unmeasured",
                "per_flow_override": False,
                "channel_mapping": "UNKNOWN",
            },
        }

    path = Path(path)
    if not path.exists():
        raise ProfileError(f"timing profile not found: {path}")
    if yaml is None:
        raise ProfileError("PyYAML is required to read moe_communication.yaml")
    payload = yaml.safe_load(path.read_text()) or {}
    if not isinstance(payload, dict):
        raise ProfileError("timing profile root must be a mapping")
    schema_version = int(payload.get("schema_version", 0))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ProfileError(
            "unsupported timing profile schema "
            f"{payload.get('schema_version')}"
        )
    status = str(payload.get("status", "NOT_VALIDATED")).upper()
    if status not in VALID_STATUS:
        raise ProfileError(f"invalid profile status: {status}")
    if required and status != "VALIDATED":
        raise ProfileError(
            f"profile {path} has status {status}; required mode needs VALIDATED"
        )
    validation = payload.get("validation")
    if (
        status == "VALIDATED"
        and isinstance(validation, dict)
        and validation.get("passed") is False
    ):
        raise ProfileError(
            f"profile {path} claims VALIDATED but its holdout gate failed"
        )

    metadata = payload.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ProfileError("profile.metadata must be a mapping")
    sync_table = metadata.get("sync_ns_by_ep") or {}
    table_value = sync_table.get(str(ep), sync_table.get(ep))
    if table_value is not None:
        sync_ns = int(table_value)
    else:
        sync_ns = int(metadata.get("sync_ns", 0))
    prepare_ns = int(metadata.get("prepare_ns", 0))
    publish_prepare_ns = int(metadata.get("publish_prepare_ns", prepare_ns))
    d2h = metadata.get("d2h_ns", 0)
    if isinstance(d2h, dict):
        d2h = d2h.get("p50", 0)
    d2h_ns = int(d2h or 0)
    route = metadata.get("route_ns", 0)
    if isinstance(route, dict):
        route = route.get("p50", 0)
    route_ns = int(route or 0)
    for key, value in (
        ("prepare_ns", prepare_ns),
        ("publish_prepare_ns", publish_prepare_ns),
        ("sync_ns", sync_ns),
        ("d2h_ns", d2h_ns),
        ("route_ns", route_ns),
    ):
        if value < 0:
            raise ProfileError(f"metadata.{key} must be non-negative")

    transport = payload.get("transport") or {}
    if not isinstance(transport, dict):
        raise ProfileError("profile.transport must be a mapping")
    mode = str(transport.get("mode", "legacy"))
    if mode not in {"legacy", "measured", "unmeasured"}:
        raise ProfileError(f"unsupported transport mode: {mode}")
    if require_measured and mode != "measured":
        raise ProfileError(
            f"profile {path} uses transport.mode={mode}; the DataFlow path requires "
            "a measured (CALIBRATED/VALIDATED) communication profile"
        )
    if mode == "measured" and status not in {"CALIBRATED", "VALIDATED"}:
        raise ProfileError(
            "measured transport requires CALIBRATED or VALIDATED status"
        )
    modes = transport.get("modes") or {}
    if not isinstance(modes, dict):
        raise ProfileError("transport.modes must be a mapping")
    for name, capability in modes.items():
        if not isinstance(capability, dict):
            raise ProfileError(f"transport.modes.{name} must be a mapping")
        scope = capability.get("timing_scope")
        if scope not in {None, "kernel_e2e", "pure_compute", "network_fct"}:
            raise ProfileError(
                f"transport.modes.{name} has invalid timing_scope"
            )
    if mode == "measured" and (
        transport.get("algorithm") is None or transport.get("protocol") is None
    ):
        raise ProfileError("measured transport needs algorithm and protocol")
    channel_mapping = str(transport.get("channel_mapping", "UNKNOWN")).upper()
    if mode == "measured" and channel_mapping not in {
        "UNKNOWN", "MEASURED", "TRACE"
    }:
        raise ProfileError(f"invalid channel mapping provenance: {channel_mapping}")
    # NCCL reports nChannels=0 when it cannot expose the mapping. That is
    # UNKNOWN, never a reason to guess a channel with `peer % nChannels`.
    if (
        "n_channels" in transport
        and int(transport.get("n_channels") or 0) <= 0
        and channel_mapping != "UNKNOWN"
    ):
        raise ProfileError(
            "channel mapping must be UNKNOWN when nChannels is 0 or absent"
        )
    per_flow_override = bool(transport.get("per_flow_override", False))
    flows = transport.get("flows") or []
    if per_flow_override:
        if mode != "measured" or status != "VALIDATED":
            raise ProfileError(
                "per-flow transport override requires measured+VALIDATED profile"
            )
        if channel_mapping != "TRACE" or not flows:
            raise ProfileError(
                "per-flow transport override requires a TRACE flow mapping"
            )
        for index, flow in enumerate(flows):
            if not isinstance(flow, dict):
                raise ProfileError(f"transport.flows[{index}] must be a mapping")
            for key in ("peer", "min_bytes", "max_bytes", "launch_ns"):
                if key not in flow:
                    raise ProfileError(
                        f"transport.flows[{index}] missing {key}"
                    )
            if int(flow["min_bytes"]) <= 0 or int(flow["max_bytes"]) < int(flow["min_bytes"]):
                raise ProfileError(f"transport.flows[{index}] has invalid byte range")

    host = payload.get("host") or {}
    if not isinstance(host, dict):
        raise ProfileError("profile.host must be a mapping")
    for key, value in host.items():
        if key in {"workers", "copy_channels"}:
            if int(value) <= 0:
                raise ProfileError(f"host.{key} must be positive")
        elif isinstance(value, (int, float)) and value < 0:
            raise ProfileError(f"host.{key} must be non-negative")
    device = payload.get("device") or {}
    if not isinstance(device, dict):
        raise ProfileError("profile.device must be a mapping")
    layers = device.get("layers") or {}
    if not isinstance(layers, dict):
        raise ProfileError("device.layers must be a mapping")

    return {
        "schema_version": schema_version,
        "path": str(path),
        "sha256": _sha256(path),
        "status": status,
        "source": str(payload.get("source", "UNSPECIFIED")),
        "profile_id": payload.get("profile_id"),
        "host": dict(host),
        "device": dict(device),
        "metadata": {
            "prepare_ns": prepare_ns,
            "sync_ns": sync_ns,
            "publish_prepare_ns": publish_prepare_ns,
            "d2h_ns": d2h_ns,
            "route_ns": route_ns,
            "allgather_payload_bytes": int(
                metadata.get("allgather_payload_bytes", 0)
            ),
        },
        "transport": {
            "mode": mode,
            "per_flow_override": per_flow_override,
            "channel_mapping": channel_mapping,
            "algorithm": transport.get("algorithm"),
            "protocol": transport.get("protocol"),
            "flows": flows,
            "modes": modes,
        },
        "raw": payload,
    }


def profile_metadata_bytes(num_experts: int, ep: int) -> int:
    """Megatron split-count AllGather payload for one EP group."""

    if num_experts <= 0 or ep <= 0:
        raise ProfileError("num_experts and ep must be positive")
    if ep == 1:
        return 0
    # torch.bincount returns int64; AllGather data_size is the total output.
    return 8 * int(num_experts) * int(ep)


def profile_summary(profile: Dict) -> Dict:
    """Return the JSON-safe subset embedded in a run manifest."""

    return {
        "path": profile.get("path"),
        "sha256": profile.get("sha256"),
        "status": profile.get("status"),
        "source": profile.get("source"),
        "profile_id": profile.get("profile_id"),
        "host": dict(profile.get("host") or {}),
        "device": dict(profile.get("device") or {}),
        "metadata": dict(profile.get("metadata") or {}),
        "transport": dict(profile.get("transport") or {}),
    }


def graph_timing(profile: Dict, layers: int, gpus_per_node: int = 8) -> Dict:
    """Build the graph compiler's explicit per-layer timing block.

    Only profile fields with a declared coverage are consumed.  Missing fields
    remain zero and the graph keeps its structural/NOT_VALIDATED status.
    """

    if layers <= 0:
        raise ProfileError("layer count must be positive")
    if gpus_per_node <= 0:
        raise ProfileError("gpus_per_node must be positive")
    host = profile.get("host") or {}
    device = profile.get("device") or {}
    common = {
        "attention_ns": int(device.get("attention_ns", 0)),
        "prepare_ns": int(
            device.get("prepare_ns", (profile.get("metadata") or {}).get(
                "route_ns", 0))
        ),
        "permute_ns": int(device.get("permute_ns", 0)),
        "expert_ns": int(device.get("expert_ns", 0)),
        "unpermute_ns": int(device.get("unpermute_ns", 0)),
        "copy_ns": int(
            host.get("d2h_ns", (profile.get("metadata") or {}).get("d2h_ns", 0))
        ),
        "host_sync_ns": int(
            host.get(
                "sync_residual_ns",
                0,
            )
        ),
        "launch_ns": int(host.get("launch_ns", host.get("enqueue_ns", 0))),
        "device_control_ns": int(device.get("device_control_ns", 0)),
        "project_down_ns": int(device.get("project_down_ns", 0)),
        "project_up_ns": int(device.get("project_up_ns", 0)),
        "timing_scope": str(device.get("timing_scope", "STRUCTURAL")),
    }
    layer_payload = device.get("layers") or {}
    result = {}
    for layer in range(layers):
        item = dict(common)
        override = layer_payload.get(str(layer)) or {}
        if not isinstance(override, dict):
            raise ProfileError(f"device.layers.{layer} must be a mapping")
        item.update({
            key: int(value) if key != "timing_scope" else str(value)
            for key, value in override.items()
            if key in common
        })
        result[str(layer)] = item
    return {
        "gpus_per_node": int(gpus_per_node),
        "metadata": {
            "bytes": int((profile.get("metadata") or {}).get(
                "allgather_payload_bytes", 0))
        },
        "host": {
            "blocking_sync_ns": int(host.get("blocking_sync_ns", 0)),
            "sync_residual_ns": int(host.get("sync_residual_ns", 0)),
        },
        "layers": result,
    }


def _all_to_all_measurements(profile: Dict):
    raw = profile.get("raw") or {}
    return list(((raw.get("measurements") or {}).get("all_to_all_single") or []))


def fit_measurements(profile: Dict):
    """Return only the points that are allowed to fit the transport model.

    A calibrated profile reserves part of its size sweep as held-out data, so a
    resolved curve that consumed every point would hide exactly the error the
    gate is supposed to expose.  Hand-written fixtures without a ``validation``
    block keep the legacy behaviour, but a recorded failing gate is rejected.
    """

    measurements = _all_to_all_measurements(profile)
    if not measurements:
        raise ProfileError("validated profile has no AllToAll measurements")
    validation = (profile.get("raw") or {}).get("validation")
    if not isinstance(validation, dict):
        return measurements
    if validation.get("passed") is False:
        raise ProfileError(
            "calibration gate failed (median %.3f%%, p90 %.3f%%); "
            "profile cannot be resolved"
            % (
                float(validation.get("median_abs_pct_error") or 0.0),
                float(validation.get("p90_abs_pct_error") or 0.0),
            )
        )
    sizes = validation.get("fit_per_peer_bytes")
    if not sizes:
        raise ProfileError("profile validation has no fit_per_peer_bytes")
    wanted = {int(value) for value in sizes}
    selected = [
        item for item in measurements if int(item["per_peer_bytes"]) in wanted
    ]
    found = {int(item["per_peer_bytes"]) for item in selected}
    if found != wanted:
        missing = ",".join(str(value) for value in sorted(wanted - found))
        raise ProfileError(f"fit points missing from measurements: {missing}")
    return selected


def _fit_curve(measurements):
    """Fit latency_ns = launch_ns + bytes / effective_gbps."""
    xs = [float(item["collective_outgoing_bytes"]) for item in measurements]
    ys = [float((item.get("latency_ns") or {}).get("p50", 0)) for item in measurements]
    if not xs or any(value <= 0 for value in ys):
        raise ProfileError("transport curve needs positive measured latencies")
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    variance = sum((x - mean_x) ** 2 for x in xs)
    if count >= 2 and variance > 0:
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance
    else:
        gbps = float(measurements[0].get("effective_gbps") or 0.0)
        if gbps <= 0:
            raise ProfileError("single transport point has no effective bandwidth")
        slope = 1.0 / gbps
    if slope <= 0:
        raise ProfileError("transport fit produced non-positive slope")
    launch = max(0.0, mean_y - slope * mean_x)
    return launch, 1.0 / slope


def guard_bound_ns(profile: Dict) -> Optional[int]:
    """Upper envelope for a profiled MoE dispatch row."""
    if profile.get("status") != "VALIDATED":
        return None
    measurements = (
        ((profile.get("raw") or {}).get("measurements") or {})
        .get("all_to_all_single") or []
    )
    values = [
        float((item.get("latency_ns") or {}).get("p90", 0))
        for item in measurements
    ]
    values = [value for value in values if value > 0]
    if not values:
        return None
    sync_ns = int((profile.get("metadata") or {}).get("sync_ns", 0))
    return int(round(max(values))) + sync_ns


def write_resolved_profile(path: Path, profile: Dict, ep: int) -> Path:
    """Write the compact CSV consumed by C++.

    Only a VALIDATED profile is resolved; callers must keep the legacy path
    when the status is not validated.  Both the piecewise curve and the linear
    fit are built from the calibration fit split only: held-out sizes must be
    predicted by the resolved model, not copied into it.
    """

    if profile.get("status") != "VALIDATED":
        raise ProfileError("cannot resolve an unvalidated communication profile")
    measurements = sorted(
        fit_measurements(profile), key=lambda item: int(item["per_peer_bytes"])
    )
    total_points = []
    for item in measurements:
        value = int(item["collective_outgoing_bytes"])
        latency = float((item.get("latency_ns") or {}).get("p50", 0))
        if value <= 0 or latency <= 0:
            raise ProfileError("invalid AllToAll transport measurement")
        total_points.append((value, latency))
    launch_ns, gbps = _fit_curve(measurements)
    validation = (profile.get("raw") or {}).get("validation") or {}
    holdout = validation.get("holdout_per_peer_bytes") or []

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# schema_version 1\n",
        "# status VALIDATED\n",
        f"# profile_id {profile.get('profile_id') or '-'}\n",
        f"# profile_sha256 {profile.get('sha256') or '-'}\n",
        f"# ep {int(ep)}\n",
        "# fit_per_peer_bytes "
        f"{','.join(str(int(item['per_peer_bytes'])) for item in measurements)}\n",
        "# holdout_per_peer_bytes "
        f"{','.join(str(int(value)) for value in holdout) or '-'}\n",
    ]
    if validation:
        lines.append(
            "# holdout_abs_pct_error median %.6f p90 %.6f\n"
            % (
                float(validation.get("median_abs_pct_error") or 0.0),
                float(validation.get("p90_abs_pct_error") or 0.0),
            )
        )
    lines += [
        "# curve,min_collective_bytes,max_collective_bytes,latency_ns\n",
        f"fit,{launch_ns:.9f},{gbps:.9f}\n",
    ]
    transport = profile.get("transport") or {}
    lines.append(f"# transport_mode {transport.get('mode', 'legacy')}\n")
    lines.append(
        f"# per_flow_override {1 if transport.get('per_flow_override') else 0}\n"
    )
    lines.append(
        f"# channel_mapping {transport.get('channel_mapping', 'UNKNOWN')}\n"
    )
    if transport.get("algorithm") is not None:
        lines.append(f"# algorithm {int(transport['algorithm'])}\n")
    if transport.get("protocol") is not None:
        lines.append(f"# protocol {int(transport['protocol'])}\n")
    for index, (value, latency) in enumerate(total_points):
        if index == 0:
            low = 1
        else:
            low = (total_points[index - 1][0] + value) // 2 + 1
        if index == len(total_points) - 1:
            # No open-ended top bucket: a larger collective must be predicted by
            # the linear fit, otherwise a held-out size would silently reuse the
            # largest measured latency and hide its own error.
            high = value
        else:
            high = (value + total_points[index + 1][0]) // 2
        lines.append(f"curve,{low},{high},{latency:.9f}\n")
    for flow in transport.get("flows") or []:
        lines.append(
            "flow,{peer},{low},{high},{algorithm},{protocol},"
            "{channel},{chunk},{launch:.9f}\n".format(
                peer=int(flow["peer"]),
                low=int(flow["min_bytes"]),
                high=int(flow["max_bytes"]),
                algorithm=int(flow.get("algorithm", -1)),
                protocol=int(flow.get("protocol", -1)),
                channel=int(flow.get("channel_id", -1)),
                chunk=int(flow.get("chunk_id", -1)),
                launch=float(flow["launch_ns"]),
            )
        )
    path.write_text("".join(lines))
    return path


def lookup_curve_ns(path: Path, collective_bytes: int,
                    ep: int) -> Optional[float]:
    """Python mirror of the C++ lookup, used by tests and generators."""

    path = Path(path)
    if not path.is_file():
        return None
    fit = None
    points = []
    expected_ep = None
    status = None
    for line in path.read_text().splitlines():
        if line.startswith("# status "):
            status = line.split(None, 2)[2].strip()
        elif line.startswith("# ep "):
            expected_ep = int(line.split()[2])
        elif line.startswith("fit,"):
            _, launch, gbps = line.split(",")
            fit = (float(launch), float(gbps))
        elif line.startswith("curve,"):
            _, low, high, latency = line.split(",")
            points.append((int(low), int(high), float(latency)))
    if status != "VALIDATED" or expected_ep != ep:
        return None
    for low, high, latency in points:
        if low <= collective_bytes <= high:
            return latency
    if fit is None:
        return None
    launch, gbps = fit
    return launch + collective_bytes / gbps