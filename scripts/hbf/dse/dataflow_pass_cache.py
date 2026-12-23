"""High-fidelity DataFlow pass-duration cache keyed by 4-D snapshot identity.

Only compiled DataFlow event graphs carrying the mandatory C1-C4 contract
(``four_d_schema=1``, profile SHA, input/snapshot SHA and all four dynamic
components) may be replayed.  The cache key is
``(phase, anchor, batch_size, four_d_input_sha256)`` so two different 4-D
snapshots can never share a cached pass duration.  Missing snapshot metadata
or a missing compiled batch graph fails closed (no analytical scaling and no
fallback to a static pass template).
"""

from __future__ import annotations

from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from branch_gate import BranchGateError, validate_four_d_metadata
from dataflow_replay import PreparedSegmentReplay


class DataflowPassCache:
    """Memoizes real compiled 4-D DataFlow pass executions (no analytical scaling)."""

    CACHE_VERSION = 3

    def __init__(self, lib, *, shared_cache: Path | None = None):
        self.lib = lib
        self.shared_cache = shared_cache
        self._cache: dict[tuple[str, int, int, str], tuple[float, dict, dict]] = {}
        self._snapshot_cache: dict[tuple[str, int], str] = {}
        self._profile_sha: Optional[str] = None
        self._snapshot_count = 0
        self._missing_snapshots = 0
        self._pass_failures = 0

    def _events_sha(self, events) -> str:
        payload = json.dumps(events, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    # ------------------------------------------------------------------
    # 4-D snapshot / metadata resolution (fail-closed)
    # ------------------------------------------------------------------
    def _dynamic_steps(self) -> Dict[str, Any]:
        directory = getattr(self.lib, "directory", None)
        if directory is None:
            return {}
        candidates = [
            Path(directory) / "dynamic_steps.json",
            Path(directory).parent / "dynamic_steps.json",
        ]
        for path in candidates:
            if path.is_file():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return {}
        return {}

    def _capture_meta(self, phase: str, anchor: int) -> Dict[str, Any]:
        # Prefer explicit metadata exposed by CaptureLibrary / test doubles.
        getter = getattr(self.lib, "capture_meta", None)
        if callable(getter):
            try:
                meta = getter(phase, anchor)
                if isinstance(meta, dict):
                    return meta
            except Exception:
                pass
        cache = getattr(self.lib, "four_d_meta", None)
        if isinstance(cache, dict):
            meta = cache.get((phase, anchor)) or cache.get(f"{phase}:{anchor}")
            if isinstance(meta, dict):
                return meta
        directory = getattr(self.lib, "directory", None)
        if directory is not None:
            for path in (
                Path(directory) / str(anchor) / phase / "capture.json",
                Path(directory) / ".capture_complete",
                Path(directory).parent / ".capture_complete",
            ):
                if path.is_file():
                    try:
                        meta = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if isinstance(meta, dict) and meta.get("four_d_schema") == 1:
                        return meta
        synthetic = getattr(self.lib, "four_d_metadata", None)
        if isinstance(synthetic, dict):
            return synthetic
        return {}

    def snapshot_for(self, phase: str, anchor: int) -> Optional[str]:
        """Return the concrete 4-D snapshot SHA bound to this capture anchor/phase."""
        key = (str(phase), int(anchor))
        if key in self._snapshot_cache:
            return self._snapshot_cache[key]
        meta = self._capture_meta(phase, anchor)
        sha = str(meta.get("four_d_input_sha256") or meta.get("four_d_snapshot_sha256") or "").strip()
        if not sha:
            steps = self._dynamic_steps()
            matching = [
                str(s.get("four_d_input_sha256") or "")
                for s in (steps.get("steps") or [])
                if str(s.get("phase") or steps.get("phase") or phase) == str(phase)
                and len(str(s.get("four_d_input_sha256") or "")) >= 16
            ]
            if len(matching) == 1:
                sha = matching[0]
        if len(sha) < 16:
            self._missing_snapshots += 1
            return None
        validate_four_d_metadata(meta, phase=phase, context=f"pass-cache/{self._variant()}/{phase}/{anchor}")
        profile_sha = str(meta.get("four_d_profile_sha256") or "").strip()
        if self._profile_sha is None:
            self._profile_sha = profile_sha
        self._snapshot_cache[key] = sha
        self._snapshot_count = max(self._snapshot_count, len(self._snapshot_cache))
        return sha

    def _variant(self) -> str:
        return str(getattr(self.lib, "variant", "unknown"))

    def four_d_summary(self) -> Dict[str, Any]:
        return {
            "four_d_profile_sha256": self._profile_sha,
            "four_d_snapshot_sha256": next(iter(self._snapshot_cache.values()), None),
            "four_d_snapshot_count": int(max(self._snapshot_count, len(self._snapshot_cache))),
            "four_d_missing_snapshots": int(self._missing_snapshots),
            "four_d_pass_failures": int(self._pass_failures),
        }

    # ------------------------------------------------------------------
    # Graph loading
    # ------------------------------------------------------------------
    def _batch_graph_path(self, phase: str, anchor: int, batch_size: int,
                          snapshot_sha: str = "") -> Path:
        root = Path(self.lib.directory) / "batch_graphs"
        if snapshot_sha:
            scoped = root / f"{phase}-{anchor}-b{batch_size}-{snapshot_sha[:16]}.json"
            if scoped.is_file():
                return scoped
        return root / f"{phase}-{anchor}-b{batch_size}.json"

    def _load_real_batch_events(self, phase: str, anchor: int, batch_size: int,
                                snapshot_sha: str):
        path = self._batch_graph_path(phase, anchor, batch_size, snapshot_sha)
        if not path.is_file():
            self._pass_failures += 1
            raise BranchGateError(
                f"{self._variant}: missing compiled 4-D DataFlow batch event graph {path}; "
                f"batch_size={batch_size} snapshot={snapshot_sha[:16]} cannot be produced by analytical scaling"
            )
        payload = json.loads(path.read_text())
        if payload.get("branch") != "dataflow":
            raise BranchGateError(f"{path}: batch graph branch must be 'dataflow'")
        if int(payload.get("schema_version") or 0) != 1:
            raise BranchGateError(f"{path}: batch graph schema_version must be 1")
        validate_four_d_metadata(payload, phase=phase, context=str(path))
        graph_snapshot = str(payload.get("four_d_input_sha256") or payload.get("four_d_snapshot_sha256") or "")
        if graph_snapshot != snapshot_sha:
            raise BranchGateError(
                f"{path}: batch graph snapshot mismatch: graph={graph_snapshot} expected={snapshot_sha}"
            )
        if (int(payload.get("batch_size") or 0) != int(batch_size)
                or int(payload.get("anchor") or 0) != int(anchor)
                or str(payload.get("phase") or "") != phase):
            raise BranchGateError(f"{path}: batch graph metadata does not match requested pass")
        events = payload.get("events")
        if not isinstance(events, list) or not events:
            raise BranchGateError(f"{path}: batch graph has no events")
        return events, str(payload.get("asset_sha256") or ""), payload

    def pass_duration(
        self,
        phase: str,
        anchor: int,
        batch_size: int,
        snapshot_sha: Optional[str] = None,
    ) -> Tuple[float, dict, dict]:
        if batch_size <= 0:
            raise ValueError(f"invalid batch_size {batch_size}")
        if not snapshot_sha:
            snapshot_sha = self.snapshot_for(phase, anchor)
        if not snapshot_sha or len(str(snapshot_sha)) < 16:
            self._pass_failures += 1
            raise BranchGateError(
                f"{self._variant}: missing 4-D snapshot SHA for pass ({phase}, anchor={anchor}, "
                f"batch={batch_size}); static pass fallback is forbidden"
            )
        snapshot_sha = str(snapshot_sha)
        key = (phase, int(anchor), int(batch_size), snapshot_sha)
        if key in self._cache:
            return self._cache[key]
        if batch_size > 1:
            events, asset_sha, payload = self._load_real_batch_events(
                phase, anchor, batch_size, snapshot_sha)
            graph_profile = str(payload.get("four_d_profile_sha256") or "")
        else:
            meta = self._capture_meta(phase, anchor)
            validate_four_d_metadata(meta, phase=phase, context=f"pass-cache/{self._variant()}/{phase}/{anchor}")
            meta_snapshot = str(meta.get("four_d_input_sha256") or meta.get("four_d_snapshot_sha256") or "")
            if meta_snapshot != snapshot_sha:
                raise BranchGateError(
                    f"{self._variant}: capture snapshot mismatch for ({phase}, {anchor}): "
                    f"capture={meta_snapshot} expected={snapshot_sha}"
                )
            events = self.lib.get(phase, anchor)
            asset_sha = self._events_sha(events)
            graph_profile = str(meta.get("four_d_profile_sha256") or "")
        if self._profile_sha is None and graph_profile:
            self._profile_sha = graph_profile
        events_sha = self._events_sha(events)
        name = (
            f"{phase}-{anchor}-{batch_size}-{snapshot_sha[:16]}"
            f".v{self.CACHE_VERSION}.dataflow.json"
        )

        def run() -> Tuple[float, dict, dict, dict]:
            prep = PreparedSegmentReplay(
                (events,),
                self.lib.capacities,
                kv_capacity=self.lib.kv_capacity,
                staging_slots=self.lib.staging_slots,
                hbm_configs=self.lib.hbm_configs,
            )
            req = {
                "id": 0,
                "arrival_ns": 0.0,
                "segments": [(0, 1)],
                "kv_bytes": {rank: 0 for rank in self.lib.kv_per_token},
            }
            out = prep.run([req])
            dur = float(out["requests"][0]["finish_ns"])
            reads = Counter()
            for event in events:
                if event["kind"] in ("hbf", "cpu"):
                    reads[event["kind"]] += event["bytes"]
            payload = {
                "cache_version": self.CACHE_VERSION,
                "branch": "dataflow",
                "schema_version": 1,
                "four_d_schema": 1,
                "four_d_source": "surrogate_4d",
                "four_d_profile_sha256": graph_profile,
                "four_d_input_sha256": snapshot_sha,
                "four_d_components": {"moe": True, "prefix": True, "sparse": True, "specdec": True},
                "four_d_snapshot_steps": [{
                    "step_index": 0,
                    "four_d_input_sha256": snapshot_sha,
                    "four_d_components": {"moe": True, "prefix": True, "sparse": True, "specdec": True},
                }],
                "phase": phase,
                "anchor": int(anchor),
                "batch_size": int(batch_size),
                "events_sha256": events_sha,
                "asset_sha256": asset_sha,
                "duration_ns": dur,
                "staging_peak_slots": out["staging_peak_slots"],
                "reads": dict(reads),
            }
            return dur, out["staging_peak_slots"], dict(reads), payload

        if self.shared_cache is None:
            dur, sp, reads, _ = run()
        else:
            self.shared_cache.mkdir(parents=True, exist_ok=True)
            path = self.shared_cache / name
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                cached = None
                if path.exists():
                    try:
                        payload = json.loads(path.read_text())
                        if (payload.get("cache_version") == self.CACHE_VERSION
                                and payload.get("branch") == "dataflow"
                                and int(payload.get("schema_version") or 0) == 1
                                and int(payload.get("four_d_schema") or 0) == 1
                                and payload.get("events_sha256") == events_sha
                                and str(payload.get("four_d_input_sha256") or "") == snapshot_sha
                                and int(payload.get("batch_size") or 0) == int(batch_size)):
                            cached = (
                                float(payload["duration_ns"]),
                                dict(payload.get("staging_peak_slots") or {}),
                                dict(payload.get("reads") or {}),
                            )
                    except (OSError, ValueError, KeyError):
                        cached = None
                if cached is not None:
                    dur, sp, reads = cached
                else:
                    dur, sp, reads, payload = run()
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(payload))
                    temporary.replace(path)
        result = (dur, sp, reads)
        self._cache[key] = result
        return result
