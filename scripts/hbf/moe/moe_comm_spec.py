#!/usr/bin/env python3
"""Single source of truth for MoE logical communication payload sizes.

The compiler computes logical payload only. MTU fragmentation, transport
headers and packet scheduling remain the responsibility of ns-3.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

SCHEMA_VERSION = 1
PHASES = ("FORWARD", "INPUT_GRADIENT")
OPS = ("dispatch", "combine")


class CommSpecError(ValueError):
    """Raised for malformed or incomplete communication semantics."""


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise CommSpecError(f"{name} must be an integer")
    value = int(value)
    if value <= 0:
        raise CommSpecError(f"{name} must be positive")
    return value


def _non_negative_int(value, name: str) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise CommSpecError(f"{name} must be an integer")
    value = int(value)
    if value < 0:
        raise CommSpecError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class DtypeSpec:
    """Element and scale format used by one communication operation."""

    element_bytes: int
    scale_bytes: int = 0
    scale_block_elements: int = 0

    def __post_init__(self):
        _positive_int(self.element_bytes, "element_bytes")
        _non_negative_int(self.scale_bytes, "scale_bytes")
        _non_negative_int(
            self.scale_block_elements, "scale_block_elements"
        )
        if self.scale_bytes and self.scale_block_elements <= 0:
            raise CommSpecError(
                "scale_block_elements is required when scale_bytes > 0"
            )
        if not self.scale_bytes and self.scale_block_elements:
            raise CommSpecError(
                "scale_block_elements requires a positive scale_bytes"
            )

    def payload_bytes(self, elements: int) -> int:
        elements = _non_negative_int(elements, "elements")
        payload = elements * self.element_bytes
        if self.scale_bytes:
            blocks = (elements + self.scale_block_elements - 1) // (
                self.scale_block_elements
            )
            payload += blocks * self.scale_bytes
        return payload


@dataclass(frozen=True)
class PayloadSpec:
    """One dispatch or combine payload in one execution phase."""

    comm_dim: int
    dtype: DtypeSpec
    alignment_bytes: int = 1
    message_bytes: int = 0

    def __post_init__(self):
        _positive_int(self.comm_dim, "comm_dim")
        _positive_int(self.alignment_bytes, "alignment_bytes")
        _non_negative_int(self.message_bytes, "message_bytes")

    def align(self, value: int) -> int:
        alignment = self.alignment_bytes
        return ((int(value) + alignment - 1) // alignment) * alignment

    def bytes_per_slot(self) -> int:
        return self.align(
            self.dtype.payload_bytes(self.comm_dim) + self.message_bytes
        )

    def bytes_for_slots(self, slots: int) -> int:
        slots = _non_negative_int(slots, "slots")
        return slots * self.bytes_per_slot()


@dataclass(frozen=True)
class PhasePayloads:
    dispatch: PayloadSpec
    combine: PayloadSpec


@dataclass(frozen=True)
class CommSpec:
    phases: Mapping[str, PhasePayloads]
    source: str = "UNSPECIFIED"
    sha256: str = ""

    def phase(self, phase: str) -> PhasePayloads:
        key = phase.upper()
        if key not in self.phases:
            raise CommSpecError(f"phase {phase} is not configured")
        return self.phases[key]

    def payload(
        self, phase: str, operation: str, slots: int = 1
    ) -> int:
        op = operation.lower()
        if op not in OPS:
            raise CommSpecError(f"unknown payload operation: {operation}")
        return getattr(self.phase(phase), op).bytes_for_slots(slots)

    def canonical_dict(self) -> Dict:
        phases = {}
        for phase in PHASES:
            payloads = self.phase(phase)
            phases[phase] = {
                name: {
                    "comm_dim": getattr(payloads, name).comm_dim,
                    "alignment_bytes": getattr(
                        payloads, name
                    ).alignment_bytes,
                    "message_bytes": getattr(payloads, name).message_bytes,
                    "dtype": {
                        "element_bytes": getattr(
                            payloads, name
                        ).dtype.element_bytes,
                        "scale_bytes": getattr(
                            payloads, name
                        ).dtype.scale_bytes,
                        "scale_block_elements": getattr(
                            payloads, name
                        ).dtype.scale_block_elements,
                    },
                }
                for name in OPS
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "phases": phases,
        }


def _dtype_from_payload(payload: Mapping, where: str) -> DtypeSpec:
    if not isinstance(payload, Mapping):
        raise CommSpecError(f"{where}.dtype must be a mapping")
    return DtypeSpec(
        element_bytes=payload.get("element_bytes"),
        scale_bytes=payload.get("scale_bytes", 0),
        scale_block_elements=payload.get("scale_block_elements", 0),
    )


def _payload_from_dict(payload: Mapping, where: str) -> PayloadSpec:
    if not isinstance(payload, Mapping):
        raise CommSpecError(f"{where} must be a mapping")
    dtype = payload.get("dtype")
    if not isinstance(dtype, Mapping):
        raise CommSpecError(f"{where}.dtype must be a mapping")
    return PayloadSpec(
        comm_dim=payload.get("comm_dim"),
        dtype=_dtype_from_payload(dtype, where),
        alignment_bytes=payload.get("alignment_bytes", 1),
        message_bytes=payload.get("message_bytes", 0),
    )


def load_comm_spec(path: Path) -> CommSpec:
    """Load and validate one CommSpec JSON file."""

    path = Path(path)
    if not path.exists():
        raise CommSpecError(f"comm spec not found: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
        raise CommSpecError("comm spec root must be a mapping")
    if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
        raise CommSpecError(
            "unsupported comm spec schema "
            f"{payload.get('schema_version')}"
        )
    phase_payload = payload.get("phases")
    if not isinstance(phase_payload, Mapping):
        raise CommSpecError("comm spec phases must be a mapping")
    phases = {}
    for phase in PHASES:
        spec = phase_payload.get(phase)
        if not isinstance(spec, Mapping):
            raise CommSpecError(f"missing phase {phase}")
        phases[phase] = PhasePayloads(
            dispatch=_payload_from_dict(
                spec.get("dispatch"), f"{phase}.dispatch"
            ),
            combine=_payload_from_dict(
                spec.get("combine"), f"{phase}.combine"
            ),
        )
    return CommSpec(
        phases=phases,
        source=str(payload.get("source", str(path))),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def write_comm_spec(path: Path, spec: CommSpec) -> Path:
    """Write a canonical CommSpec and return its path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(spec.canonical_dict(), indent=2, sort_keys=True) + "\n"
    )
    return path


def bf16_dtype() -> DtypeSpec:
    return DtypeSpec(element_bytes=2)


def fp8_scaled_dtype(scale_bytes: int = 4, block: int = 128) -> DtypeSpec:
    return DtypeSpec(
        element_bytes=1,
        scale_bytes=scale_bytes,
        scale_block_elements=block,
    )


def build_comm_spec(
    *,
    hidden: int,
    dispatch_dtype: DtypeSpec,
    combine_dtype: DtypeSpec,
    input_grad_dtype: Optional[DtypeSpec] = None,
    input_grad_combine_dtype: Optional[DtypeSpec] = None,
    dispatch_dim: Optional[int] = None,
    combine_dim: Optional[int] = None,
    input_grad_dispatch_dim: Optional[int] = None,
    input_grad_combine_dim: Optional[int] = None,
    alignment_bytes: int = 1,
    message_bytes: int = 0,
    source: str = "GENERATED",
) -> CommSpec:
    """Build forward and input-gradient payloads with independent formats."""

    dispatch_dim = int(dispatch_dim or hidden)
    combine_dim = int(combine_dim or hidden)
    input_grad_dtype = input_grad_dtype or dispatch_dtype
    input_grad_combine_dtype = input_grad_combine_dtype or combine_dtype
    input_grad_dispatch_dim = int(input_grad_dispatch_dim or dispatch_dim)
    input_grad_combine_dim = int(input_grad_combine_dim or combine_dim)
    return CommSpec(
        phases={
            "FORWARD": PhasePayloads(
                dispatch=PayloadSpec(
                    comm_dim=dispatch_dim,
                    dtype=dispatch_dtype,
                    alignment_bytes=alignment_bytes,
                    message_bytes=message_bytes,
                ),
                combine=PayloadSpec(
                    comm_dim=combine_dim,
                    dtype=combine_dtype,
                    alignment_bytes=alignment_bytes,
                    message_bytes=message_bytes,
                ),
            ),
            "INPUT_GRADIENT": PhasePayloads(
                dispatch=PayloadSpec(
                    comm_dim=input_grad_dispatch_dim,
                    dtype=input_grad_dtype,
                    alignment_bytes=alignment_bytes,
                    message_bytes=message_bytes,
                ),
                combine=PayloadSpec(
                    comm_dim=input_grad_combine_dim,
                    dtype=input_grad_combine_dtype,
                    alignment_bytes=alignment_bytes,
                    message_bytes=message_bytes,
                ),
            ),
        },
        source=source,
    )


def matrix_payload(
    matrix, spec: PayloadSpec
) -> list:
    """Convert an integer assignment/count matrix to bytes."""

    per_slot = spec.bytes_per_slot()
    return [
        [int(value) * per_slot for value in row]
        for row in matrix
    ]


def validate_comm_spec(spec: CommSpec) -> None:
    for phase in PHASES:
        payloads = spec.phase(phase)
        for operation in OPS:
            getattr(payloads, operation).bytes_per_slot()
