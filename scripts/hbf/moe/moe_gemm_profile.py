#!/usr/bin/env python3
"""Resolve grouped-GEMM time from measured shape profiles.

The compiler has three timing sources with a fixed priority:

1. a measured ``device.grouped_gemm`` shape profile (this module);
2. an explicit per-rank/layer compute override;
3. the legacy roofline / linear token model.

A node is attributed to exactly one source.  When a profile entry is used the
returned duration is final: the graph must never multiply it by the route
token scale again, which is the double-counting bug this module prevents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple


class GemmProfileError(ValueError):
    """Raised when a grouped-GEMM profile entry is malformed."""


@dataclass(frozen=True)
class GemmShape:
    """Real local shape of one rank's grouped GEMM."""

    tokens: int
    top_k: int
    local_experts: int
    hidden: int = 0
    intermediate: int = 0
    tp: int = 1
    backend: str = ""

    def __post_init__(self):
        for name in ("tokens", "top_k", "local_experts", "tp"):
            if int(getattr(self, name)) <= 0:
                raise GemmProfileError(f"gemm shape {name} must be positive")

    @property
    def assignments(self) -> int:
        return self.tokens * self.top_k


@dataclass(frozen=True)
class GemmProfileEntry:
    tokens: int
    top_k: int
    local_experts: int
    hidden: int
    intermediate: int
    backend: str
    duration_ns: int
    timing_scope: str = "kernel_e2e"

    def to_shape(self, tp: int = 1) -> GemmShape:
        return GemmShape(
            tokens=self.tokens,
            top_k=self.top_k,
            local_experts=self.local_experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            tp=tp,
            backend=self.backend,
        )


@dataclass(frozen=True)
class ResolvedGemm:
    duration_ns: int
    source: str
    timing_scope: str
    profile_key: str


def _duration(value, where: str) -> int:
    if isinstance(value, Mapping):
        if "p50" not in value:
            raise GemmProfileError(f"{where} summary missing p50")
        value = value["p50"]
    duration = int(value)
    if duration < 0:
        raise GemmProfileError(f"{where} duration must be non-negative")
    return duration


def load_grouped_gemm_profile(
    profile: Mapping,
) -> Tuple[GemmProfileEntry, ...]:
    """Normalise ``device.grouped_gemm`` entries from a schema2 profile."""

    device = (profile or {}).get("device") or {}
    entries = device.get("grouped_gemm") or []
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise GemmProfileError("device.grouped_gemm must be a list")
    result = []
    for index, item in enumerate(entries):
        if not isinstance(item, Mapping):
            raise GemmProfileError(
                f"grouped_gemm[{index}] must be a mapping"
            )
        tokens = int(item.get("tokens", 0))
        top_k = int(item.get("top_k", 1))
        local_experts = int(item.get("local_experts", 0))
        if tokens <= 0 or top_k <= 0 or local_experts <= 0:
            raise GemmProfileError(
                f"grouped_gemm[{index}] needs positive tokens/top_k/"
                "local_experts"
            )
        duration = _duration(
            item.get("duration_ns", 0), f"grouped_gemm[{index}]"
        )
        result.append(GemmProfileEntry(
            tokens=tokens,
            top_k=top_k,
            local_experts=local_experts,
            hidden=int(item.get("hidden", 0)),
            intermediate=int(item.get("moe_intermediate_size", 0)),
            backend=str(item.get("backend", "UNKNOWN")),
            duration_ns=duration,
            timing_scope=str(item.get("timing_scope", "kernel_e2e")),
        ))
    return tuple(result)


def resolve_grouped_gemm(
    shape: GemmShape,
    entries: Sequence[GemmProfileEntry],
) -> Optional[ResolvedGemm]:
    """Pick the measured duration for ``shape`` or return ``None``.

    An exact shape match is used verbatim.  When only the token count differs
    but the group count, top-k and weight shape agree, the entry is scaled
    exactly once by tokens.  Anything else is left to the next timing source:
    launch and wave-quantization effects are not linear in groups.
    """

    if not entries:
        return None
    candidates = [
        entry for entry in entries
        if entry.top_k == shape.top_k
        and entry.local_experts == shape.local_experts
        and (not shape.hidden or not entry.hidden
             or entry.hidden == shape.hidden)
        and (not shape.intermediate or not entry.intermediate
             or entry.intermediate == shape.intermediate)
        and (not shape.backend or entry.backend == shape.backend)
    ]
    for entry in candidates:
        if entry.tokens == shape.tokens:
            return ResolvedGemm(
                duration_ns=entry.duration_ns,
                source="PROFILE_EXACT",
                timing_scope=entry.timing_scope,
                profile_key=(
                    f"{entry.backend}:{entry.tokens}x{entry.top_k}"
                    f"x{entry.local_experts}"
                ),
            )
    if not candidates:
        return None
    nearest = min(candidates, key=lambda entry: abs(entry.tokens - shape.tokens))
    duration = max(
        1, int(round(nearest.duration_ns * shape.tokens / nearest.tokens))
    )
    return ResolvedGemm(
        duration_ns=duration,
        source="PROFILE_SCALED",
        timing_scope=nearest.timing_scope,
        profile_key=(
            f"{nearest.backend}:{nearest.tokens}x{nearest.top_k}"
            f"x{nearest.local_experts}"
        ),
    )


def shape_from_profile_keys(profile: Mapping) -> Dict[str, int]:
    """Return weight-shape hints stored next to a calibration profile."""

    device = (profile or {}).get("device") or {}
    result = {}
    if "hidden" in device:
        result["hidden"] = int(device["hidden"])
    if "moe_intermediate_size" in device:
        result["intermediate"] = int(device["moe_intermediate_size"])
    if "projection_dim" in device:
        result["projection_dim"] = int(device["projection_dim"])
    return result
