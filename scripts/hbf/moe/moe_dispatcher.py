#!/usr/bin/env python3
"""Dispatcher plugins that translate MoE semantics into execution stages."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Tuple

SCHEMA_VERSION = 1
MODES = (
    "megatron_non_overlap",
    "direct_ll",
    "hierarchical_ht",
    "gpu_rdma",
)
ISSUE_POLICIES = ("fifo", "alltoall_first")
PROJECTIONS = ("none", "bigmac")


class DispatcherError(ValueError):
    """Raised for an unknown or internally inconsistent dispatcher plan."""


@dataclass(frozen=True)
class DispatcherConfig:
    mode: str = "megatron_non_overlap"
    chunk_count: int = 1
    max_inflight_chunks: int = 1
    metadata_allgather: bool = True
    host_metadata_sync: bool = True
    host_enqueue: bool = True
    device_control: bool = False
    hierarchical: bool = False
    issue_policy: str = "fifo"
    sm_demand: int = 0
    projection: str = "none"
    source: str = "GENERATED"
    sha256: str = ""

    def __post_init__(self):
        if self.mode not in MODES:
            raise DispatcherError(f"unsupported dispatcher mode: {self.mode}")
        if self.chunk_count <= 0:
            raise DispatcherError("chunk_count must be positive")
        if self.max_inflight_chunks <= 0:
            raise DispatcherError("max_inflight_chunks must be positive")
        if self.issue_policy not in ISSUE_POLICIES:
            raise DispatcherError(
                f"unsupported issue policy: {self.issue_policy}"
            )
        if self.sm_demand < 0:
            raise DispatcherError("sm_demand must be non-negative")
        if self.projection not in PROJECTIONS:
            raise DispatcherError(
                f"unsupported projection: {self.projection}"
            )
        if self.mode == "megatron_non_overlap":
            if self.max_inflight_chunks != 1 or self.issue_policy != "fifo":
                raise DispatcherError(
                    "Megatron non-overlap requires one in-flight chunk and fifo"
                )
            if not self.metadata_allgather or not self.host_metadata_sync:
                raise DispatcherError(
                    "Megatron non-overlap requires metadata AllGather and sync"
                )
        if self.mode == "hierarchical_ht" and not self.hierarchical:
            raise DispatcherError(
                "hierarchical_ht must enable hierarchical transport"
            )
        if self.mode == "gpu_rdma" and not self.device_control:
            raise DispatcherError("gpu_rdma must enable device_control")

    @property
    def requires_validated_profile(self) -> bool:
        return self.mode != "megatron_non_overlap"

    @property
    def dispatch_stages(self) -> Tuple[str, ...]:
        if self.hierarchical:
            return (
                "COMM_LOCAL_GATHER",
                "COMM_INTER_NODE",
                "COMM_LOCAL_SCATTER",
            )
        return ("COMM_DISPATCH",)

    def canonical_dict(self) -> Dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": self.mode,
            "chunk_count": self.chunk_count,
            "max_inflight_chunks": self.max_inflight_chunks,
            "metadata_allgather": self.metadata_allgather,
            "host_metadata_sync": self.host_metadata_sync,
            "host_enqueue": self.host_enqueue,
            "device_control": self.device_control,
            "hierarchical": self.hierarchical,
            "issue_policy": self.issue_policy,
            "sm_demand": self.sm_demand,
            "projection": self.projection,
            "source": self.source,
        }


def default_config(mode: str, *, chunk_count: int = 1,
                   max_inflight_chunks: int = 1) -> DispatcherConfig:
    """Return a mode-specific default without guessing hardware timing."""

    if mode == "megatron_non_overlap":
        return DispatcherConfig(mode=mode)
    if mode == "direct_ll":
        return DispatcherConfig(
            mode=mode,
            chunk_count=chunk_count,
            max_inflight_chunks=max_inflight_chunks,
            metadata_allgather=False,
            host_metadata_sync=False,
            host_enqueue=False,
            device_control=True,
            issue_policy="alltoall_first",
        )
    if mode == "hierarchical_ht":
        return DispatcherConfig(
            mode=mode,
            chunk_count=chunk_count,
            max_inflight_chunks=max_inflight_chunks,
            metadata_allgather=True,
            host_metadata_sync=False,
            host_enqueue=False,
            device_control=True,
            hierarchical=True,
            issue_policy="alltoall_first",
        )
    if mode == "gpu_rdma":
        return DispatcherConfig(
            mode=mode,
            chunk_count=chunk_count,
            max_inflight_chunks=max_inflight_chunks,
            metadata_allgather=False,
            host_metadata_sync=False,
            host_enqueue=False,
            device_control=True,
            issue_policy="alltoall_first",
        )
    raise DispatcherError(f"unsupported dispatcher mode: {mode}")


def load_dispatcher(path: Path) -> DispatcherConfig:
    path = Path(path)
    if not path.exists():
        raise DispatcherError(f"dispatcher spec not found: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise DispatcherError("dispatcher spec root must be a mapping")
    if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
        raise DispatcherError(
            "unsupported dispatcher schema "
            f"{payload.get('schema_version')}"
        )
    return DispatcherConfig(
        mode=str(payload.get("mode", "megatron_non_overlap")),
        chunk_count=int(payload.get("chunk_count", 1)),
        max_inflight_chunks=int(payload.get("max_inflight_chunks", 1)),
        metadata_allgather=bool(payload.get("metadata_allgather", True)),
        host_metadata_sync=bool(payload.get("host_metadata_sync", True)),
        host_enqueue=bool(payload.get("host_enqueue", True)),
        device_control=bool(payload.get("device_control", False)),
        hierarchical=bool(payload.get("hierarchical", False)),
        issue_policy=str(payload.get("issue_policy", "fifo")),
        sm_demand=int(payload.get("sm_demand", 0)),
        projection=str(payload.get("projection", "none")),
        source=str(payload.get("source", str(path))),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def write_dispatcher(path: Path, config: DispatcherConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config.canonical_dict(), indent=2, sort_keys=True) + "\n"
    )
    return path


def startup_residual_ns(config: DispatcherConfig, profile: Mapping) -> int:
    """QP startup residual left after Host/GPU profile coverage.

    ``0`` means the profile already carries the injection/launch path, so the
    graph must zero the generic ns-3 ``send_lat`` and avoid adding it twice.
    ``-1`` keeps the entry.h default for uncovered flows.
    """

    transport = (profile or {}).get("transport") or {}
    capability = (transport.get("modes") or {}).get(config.mode) or {}
    coverage = capability.get("coverage") or []
    return 0 if "network_injection" in coverage else -1


def validate_profile(config: DispatcherConfig, profile: Mapping) -> None:
    """Fail closed when a non-legacy mode lacks a validated profile."""

    if not config.requires_validated_profile:
        return
    status = str(profile.get("status", "NOT_VALIDATED")).upper()
    if status != "VALIDATED":
        raise DispatcherError(
            f"{config.mode} requires a VALIDATED profile, got {status}"
        )
    transport = profile.get("transport") or {}
    capability = transport.get("modes") or transport.get("capabilities") or {}
    if capability and config.mode not in capability:
        raise DispatcherError(
            f"profile does not cover dispatcher mode {config.mode}"
        )
