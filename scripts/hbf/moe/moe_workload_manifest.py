#!/usr/bin/env python3
"""The ``moe-workload/v2`` manifest: one signed description of a v2 run.

A v2 workload is only meaningful together with the routing plan it consumes and
the timing profile it may consult.  Plain file paths in the workload header are
not evidence that those files are the ones this workload was generated from, so
every v2 generation writes this manifest next to the artifacts, and every run
verifies it before the simulator starts.  A hash mismatch is a hard error, not a
warning: silently simulating a different route plan is exactly the failure class
this manifest exists to prevent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

SCHEMA = "moe-workload/v2"
RESOLVED_SCHEMA = "moe-workload/v2-resolved"
MANIFEST_NAME = "moe_workload_v2.json"
# The manifest lives inside the run directory, so any directory digest must
# ignore it to stay stable between the write and the later verification.
_SELF = MANIFEST_NAME


class ManifestError(ValueError):
    """Raised when a v2 manifest is missing, malformed or stale."""


def file_sha256(path) -> Optional[str]:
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


def tree_sha256(path, patterns: Sequence[str] = ("*",)) -> Optional[str]:
    """Hash a directory by relative name and content, ignoring the manifest."""

    if not path:
        return None
    path = Path(path)
    if not path.is_dir():
        return None
    files = set()
    for pattern in patterns:
        files.update(item for item in path.glob(pattern) if item.is_file())
    files.discard(path / _SELF)
    if not files:
        return None
    digest = hashlib.sha256()
    for item in sorted(files, key=lambda entry: entry.name):
        digest.update(item.name.encode())
        digest.update(b"\0")
        digest.update((file_sha256(item) or "").encode())
        digest.update(b"\n")
    return digest.hexdigest()


def rank_files_sha256(directory) -> Optional[str]:
    """Digest the EP sidecar rank files only (the run dir holds more)."""

    return tree_sha256(directory, patterns=("rank_*.csv",))


def rank_binding(world: int, tp: int, ep: int, pp: int = 1,
                 dp: int = 1, ep_within_dp: bool = False) -> List[Dict]:
    """Explicit global rank -> (ep, tp, dp, pp) mapping.

    Two layouts exist and both are recorded rather than assumed:

    * standalone EP (HBF/v2 inference): ``world = tp * ep * pp`` and the EP
      peer is ``ep_rank * tp + tp_rank``, which is what the workload emits.
    * Megatron training: EP is a partition *of* DP, so ``world = tp * dp * pp``
      with ``dp = ep * dp_shard`` and ``ep_rank = dp_rank % ep``.

    Recording the chosen layout means a future change cannot pass unnoticed as
    "it still runs".
    """

    if min(int(world), int(tp), int(ep), int(pp), int(dp)) <= 0:
        raise ManifestError("world/tp/ep/pp/dp must be positive")
    binding = []
    if ep_within_dp:
        if int(tp) * int(dp) * int(pp) != int(world):
            raise ManifestError(
                "tp*dp*pp (%d) != world (%d) with EP inside DP"
                % (int(tp) * int(dp) * int(pp), int(world))
            )
        if int(dp) % int(ep):
            raise ManifestError("EP=%d does not divide DP=%d" % (int(ep), int(dp)))
        for rank in range(int(world)):
            dp_rank = rank // int(tp) % int(dp)
            binding.append({
                "global_rank": rank,
                "tp_rank": rank % int(tp),
                "dp_rank": dp_rank,
                "ep_rank": dp_rank % int(ep),
                "ep_group": dp_rank // int(ep),
                "pp_stage": rank // (int(tp) * int(dp)),
            })
        return binding
    if int(tp) * int(ep) * int(pp) * int(dp) != int(world):
        raise ManifestError(
            "tp*ep*pp*dp (%d) != world (%d)"
            % (int(tp) * int(ep) * int(pp) * int(dp), int(world))
        )
    for rank in range(int(world)):
        binding.append({
            "global_rank": rank,
            "ep_rank": rank // int(tp) % int(ep),
            "tp_rank": rank % int(tp),
            "dp_rank": rank // (int(tp) * int(ep)) % int(dp),
            "pp_stage": rank // (int(tp) * int(ep) * int(dp)),
        })
    return binding


def build_manifest(
    *,
    generator: str,
    model_family: str,
    phase: str,
    passes: int,
    world: int,
    tp: int,
    ep: int,
    pp: int,
    dp: int = 1,
    ep_within_dp: bool = False,
    workload,
    route_plan=None,
    ep_matrix_dir=None,
    ep_matrix_bwd_dir=None,
    rank_compute_dir=None,
    profile: Optional[Dict] = None,
    ops: Optional[Iterable] = None,
    backend: Optional[str] = None,
    mtu: Optional[int] = None,
    nccl_mock_version: str = "2.30",
) -> Dict:
    """Collect every input of one v2 workload into a hash-bound record."""

    profile = profile or {}
    measured_nccl = None
    if profile.get("raw"):
        measured_nccl = (profile["raw"].get("environment") or {}).get("nccl")
    return {
        "schema": SCHEMA,
        "generator": generator,
        "model_family": model_family,
        "phase": phase,
        "passes": int(passes),
        "parallel": {
            "world": int(world), "tp": int(tp), "ep": int(ep),
            "pp": int(pp), "dp": int(dp),
        },
        "rank_binding_order": (
            "tp-fastest, then dp (EP is dp % ep), then pp" if ep_within_dp
            else "tp-fastest, then ep, then dp, then pp"
        ),
        "ep_within_dp": bool(ep_within_dp),
        "rank_binding": rank_binding(world, tp, ep, pp, dp, ep_within_dp),
        "workload": {
            "path": str(workload),
            "sha256": file_sha256(workload),
        },
        "route_plan": {
            "path": str(route_plan) if route_plan else None,
            "sha256": tree_sha256(route_plan) if route_plan else None,
        },
        "ep_matrices": {
            "forward": {
                "path": str(ep_matrix_dir) if ep_matrix_dir else None,
                "rank_files_sha256": rank_files_sha256(ep_matrix_dir),
            },
            "backward": {
                "path": str(ep_matrix_bwd_dir) if ep_matrix_bwd_dir else None,
                "rank_files_sha256": rank_files_sha256(ep_matrix_bwd_dir),
            },
        },
        "rank_compute": {
            "path": str(rank_compute_dir) if rank_compute_dir else None,
            "sha256": tree_sha256(
                rank_compute_dir, patterns=("rank_*.compute.csv",)
            ) if rank_compute_dir else None,
        },
        "profile": {
            "path": profile.get("path"),
            "sha256": profile.get("sha256"),
            "status": profile.get("status", "NOT_VALIDATED"),
            "source": profile.get("source"),
            "schema_version": (profile.get("raw") or {}).get("schema_version"),
        } if profile else None,
        "ops": list(ops or []),
        "backend": backend,
        "mtu": int(mtu) if mtu is not None else None,
        "nccl": {
            "mock_version": nccl_mock_version,
            "measured_version": measured_nccl,
        },
    }


def write_manifest(path, manifest: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return path


def load_manifest(path) -> Dict:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"v2 manifest not found: {path}")
    try:
        payload = json.loads(path.read_text())
    except ValueError as exc:
        raise ManifestError(f"v2 manifest is not JSON: {path}: {exc}")
    if payload.get("schema") != SCHEMA:
        raise ManifestError(
            f"v2 manifest schema is {payload.get('schema')!r}, expected {SCHEMA}"
        )
    return payload


def verify_manifest(
    manifest: Dict,
    *,
    workload=None,
    route_plan=None,
    ep_matrix_dir=None,
    ep_matrix_bwd_dir=None,
    profile_path=None,
) -> None:
    """Fail closed when the artifacts on disk are not the recorded ones."""

    if manifest.get("schema") != SCHEMA:
        raise ManifestError("not a moe-workload/v2 manifest")
    checks = (
        ("workload", workload, manifest["workload"]["sha256"], file_sha256),
        ("route_plan", route_plan, manifest["route_plan"]["sha256"], tree_sha256),
        (
            "ep_matrices.forward", ep_matrix_dir,
            manifest["ep_matrices"]["forward"]["rank_files_sha256"],
            rank_files_sha256,
        ),
        (
            "ep_matrices.backward", ep_matrix_bwd_dir,
            manifest["ep_matrices"]["backward"]["rank_files_sha256"],
            rank_files_sha256,
        ),
    )
    for name, path, recorded, digest in checks:
        if path is None or recorded is None:
            continue
        actual = digest(path)
        if actual != recorded:
            raise ManifestError(
                "%s hash mismatch: manifest %s, on disk %s (%s)"
                % (name, recorded, actual, path)
            )
    if profile_path is not None and (manifest.get("profile") or {}).get("sha256"):
        actual = file_sha256(profile_path)
        if actual != manifest["profile"]["sha256"]:
            raise ManifestError(
                "profile hash mismatch: manifest %s, on disk %s (%s)"
                % (manifest["profile"]["sha256"], actual, profile_path)
            )


def resolved_manifest(
    manifest: Dict,
    *,
    backend: str,
    mtu: int,
    binary_sha256: Optional[str],
    nccl_version: Optional[str] = None,
) -> Dict:
    """Per-run resolved view: static manifest plus the runtime choices."""

    return {
        "schema": RESOLVED_SCHEMA,
        "manifest_schema": manifest.get("schema"),
        "backend": backend,
        "mtu": int(mtu),
        "binary_sha256": binary_sha256,
        "workload_sha256": (manifest.get("workload") or {}).get("sha256"),
        "route_plan_sha256": (manifest.get("route_plan") or {}).get("sha256"),
        "ep_matrices": manifest.get("ep_matrices"),
        "rank_compute_sha256": (manifest.get("rank_compute") or {}).get("sha256"),
        "profile": manifest.get("profile"),
        "nccl": dict(manifest.get("nccl") or {},
                     **({"runtime_version": nccl_version}
                        if nccl_version else {})),
        "passes": manifest.get("passes"),
        "phase": manifest.get("phase"),
        "parallel": manifest.get("parallel"),
    }
