#!/usr/bin/env python3
"""Content-addressed on-disk cache for :func:`run_dataflow.compile_phase` output.

The replay harness recompiles the same ``(capture, anchor, phase)`` graph in every
worker process that happens to lose it from its in-memory LRU.  A full group of
anchors costs tens of seconds, so the compiled event list is written once to the
data volume and reloaded later (pickle round-trip is roughly 3x faster than the
CSV compile).

Invalidation key
----------------
``compile_sha``   hashes every source file that can change the compiled graph
                  (Python compile path + C++ backend + the loaded ``.so``) plus
                  the effective backend selector.  Bumping any of them changes
                  the namespace, so a stale graph can never be served.
``capture_fp``    sha256(capture.json) + size/mtime_ns of dataflow.tsv and
                  network.csv.  ``csha`` only encodes the architecture, and the
                  historical appendix_e captures are not content addressed at
                  all, so the capture content itself must be part of the key.

Nothing here imports ``run_dataflow``: the cache only stores and returns plain
dict payloads, the caller rebuilds ``PhaseGraph``.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

CACHE_ENV = "SIMAI_DATAFLOW_COMPILE_CACHE"
BUDGET_ENV = "SIMAI_DATAFLOW_COMPILE_CACHE_GIB"
VERIFY_ENV = "SIMAI_DATAFLOW_COMPILE_CACHE_VERIFY_SHA"
CACHE_VERSION = 1
MAGIC = "simai-dataflow-compile-cache"
DEFAULT_BUDGET_GIB = 500.0
MIN_FILE_AGE_S = 3600.0

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_ROOT = REPO_ROOT / "results" / "hbf" / ".tmp" / "dataflow_compile_cache" / f"v{CACHE_VERSION}"

_SOURCE_FILES = (
    "run_dataflow.py",
    "dataflow_capture_library.py",
    "dataflow_pass_cache.py",
    "dataflow_replay.py",
    "hbm_replay.py",
)
_CPP_FILES = (
    "dataflow_compile.cc",
    "dataflow_compile.hpp",
    "dataflow_replay_core.cc",
    "dataflow_replay_core.hpp",
    "dataflow_replay_py.cc",
)

_COMPILE_SHA: Optional[str] = None

# Per-phase retained-memory estimate (GiB) of one compiled (anchor, phase) entry.
# Seeded from the dp8_tp2 measurement and refined at runtime by note_phase_rss().
_PHASE_GIB: Dict[str, float] = {"prefill": 0.45, "decode": 0.05}

# Counters are per worker process and reset by the goal_dse adapter per task.
STATS: Dict[str, float] = {
    "disk_hits": 0,
    "disk_misses": 0,
    "load_s": 0.0,
    "store_s": 0.0,
}


def cache_root() -> Optional[Path]:
    """Return the configured cache root, or ``None`` when the cache is disabled."""
    raw = os.environ.get(CACHE_ENV)
    if raw is None:
        return DEFAULT_ROOT
    raw = raw.strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        return None
    return Path(raw)


def _verify_enabled() -> bool:
    return os.environ.get(VERIFY_ENV, "1").strip().lower() not in ("0", "off", "false")


def compile_sha() -> str:
    """Hash of everything that can change ``compile_phase`` output."""
    global _COMPILE_SHA
    if _COMPILE_SHA is not None:
        return _COMPILE_SHA
    digest = hashlib.sha256()
    digest.update(f"cache_version={CACHE_VERSION}|".encode())
    digest.update(
        f"backend={os.environ.get('SIMAI_DATAFLOW_REPLAY_BACKEND', 'auto').strip().lower()}|".encode()
    )
    for name in _SOURCE_FILES:
        path = SCRIPT_DIR / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    for name in _CPP_FILES:
        path = SCRIPT_DIR / "cpp" / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    for so in sorted(SCRIPT_DIR.glob("_dataflow_replay_cpp*.so")):
        digest.update(so.name.encode())
        digest.update(so.read_bytes())
    _COMPILE_SHA = digest.hexdigest()[:12]
    return _COMPILE_SHA


def capture_fingerprint(directory: Path) -> Optional[str]:
    """Cheap content identity of one ``<anchor>/<phase>`` capture directory."""
    directory = Path(directory)
    digest = hashlib.sha256()
    try:
        for name in ("dataflow.tsv", "network.csv"):
            stat = (directory / name).stat()
            digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}|".encode())
        digest.update((directory / "capture.json").read_bytes())
    except OSError:
        return None
    return digest.hexdigest()[:16]


def variant_fingerprint(directory: Path) -> Optional[str]:
    """Content identity of a whole variant (all ``<anchor>/<phase>`` dirs).

    Used to namespace the cross-run pass cache.  ``capture.json`` is rewritten on
    every capture run, and the two bulk files are stat-ed, so a re-capture or a
    resumed anchor cannot silently inherit pass durations from an older graph.
    """
    directory = Path(directory)
    digest = hashlib.sha256()
    seen = 0
    try:
        for phase_dir in sorted(p for p in directory.glob("*/*") if p.is_dir()):
            for name in ("capture.json", "dataflow.tsv", "network.csv"):
                path = phase_dir / name
                if not path.is_file():
                    continue
                stat = path.stat()
                digest.update(
                    f"{phase_dir.parent.name}/{phase_dir.name}/{name}:"
                    f"{stat.st_size}:{stat.st_mtime_ns}|".encode()
                )
                seen += 1
    except OSError:
        return None
    if not seen:
        return None
    return digest.hexdigest()[:16]


def _paths(root: Path, sha: str, fingerprint: str, anchor: int, phase: str):
    entry = root / sha / fingerprint / str(int(anchor))
    pkl = entry / f"{phase}.pkl"
    header = entry / f"{phase}.meta.json"
    lock = entry / f".{phase}.lock"
    return pkl, header, lock


def _file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class _HashingWriter:
    """Write-through wrapper so pickle can stream while we hash/count the bytes."""

    def __init__(self, stream):
        self._stream = stream
        self.digest = hashlib.sha256()
        self.nbytes = 0

    def write(self, block) -> int:
        self.digest.update(block)
        self.nbytes += len(block)
        return self._stream.write(block)


def load(directory: Path, phase: str, anchor: int) -> Optional[Dict[str, Any]]:
    """Return the cached payload or ``None``.  Never raises on a broken entry."""
    root = cache_root()
    if root is None:
        return None
    fingerprint = capture_fingerprint(directory)
    if fingerprint is None:
        return None
    pkl, header_path, _ = _paths(root, compile_sha(), fingerprint, anchor, phase)
    if not pkl.is_file() or not header_path.is_file():
        return None
    try:
        header = json.loads(header_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        header.get("magic") != MAGIC
        or int(header.get("version", 0)) != CACHE_VERSION
        or header.get("compile_sha") != compile_sha()
        or header.get("capture_fp") != fingerprint
        or header.get("phase") != phase
        or int(header.get("anchor", -1)) != int(anchor)
    ):
        return None
    if _verify_enabled():
        want = header.get("payload_sha256")
        if not want:
            return None
        try:
            if _file_sha256(pkl) != want:
                return None
        except OSError:
            return None
    try:
        with pkl.open("rb") as stream:
            payload = pickle.load(stream)
    except Exception:
        return None
    if not isinstance(payload, dict) or int(payload.get("version", 0)) != CACHE_VERSION:
        return None
    return payload


def store(directory: Path, phase: str, anchor: int, payload: Dict[str, Any]) -> bool:
    """Atomically publish a payload.  Returns ``False`` when caching is unavailable."""
    root = cache_root()
    if root is None:
        return False
    fingerprint = capture_fingerprint(directory)
    if fingerprint is None:
        return False
    pkl, header_path, _ = _paths(root, compile_sha(), fingerprint, anchor, phase)
    tmp_pkl = pkl.with_name(f"{pkl.name}.{os.getpid()}.tmp")
    tmp_header = header_path.with_name(f"{header_path.name}.{os.getpid()}.tmp")
    started = time.perf_counter()
    try:
        pkl.parent.mkdir(parents=True, exist_ok=True)
        with tmp_pkl.open("wb") as stream:
            writer = _HashingWriter(stream)
            pickle.dump(payload, writer, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        header = {
            "magic": MAGIC,
            "version": CACHE_VERSION,
            "compile_sha": compile_sha(),
            "capture_fp": fingerprint,
            "phase": phase,
            "anchor": int(anchor),
            "n_events": len(payload.get("events") or ()),
            "payload_bytes": writer.nbytes,
            "payload_sha256": writer.digest.hexdigest(),
            "created_at": time.time(),
        }
        tmp_header.write_text(json.dumps(header), encoding="utf-8")
        os.replace(tmp_pkl, pkl)
        os.replace(tmp_header, header_path)
        STATS["store_s"] += time.perf_counter() - started
        return True
    except OSError:
        for leftover in (tmp_pkl, tmp_header):
            try:
                leftover.unlink()
            except OSError:
                pass
        return False


@contextmanager
def entry_lock(directory: Path, phase: str, anchor: int) -> Iterator[bool]:
    """Per ``(capture, anchor, phase)`` exclusive lock.

    Yields ``False`` when the cache is disabled or the lock cannot be created; the
    caller then simply compiles without coordination.
    """
    root = cache_root()
    if root is None:
        yield False
        return
    fingerprint = capture_fingerprint(directory)
    if fingerprint is None:
        yield False
        return
    _, _, lock_path = _paths(root, compile_sha(), fingerprint, anchor, phase)
    handle = None
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a")
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield True
    except OSError:
        yield False
    finally:
        if handle is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()


def prune(max_gib: Optional[float] = None) -> int:
    """Delete oldest cache files until the budget is met.  Workers never call this."""
    root = cache_root()
    if root is None or not root.is_dir():
        return 0
    if max_gib is None:
        try:
            max_gib = float(os.environ.get(BUDGET_ENV) or DEFAULT_BUDGET_GIB)
        except ValueError:
            max_gib = DEFAULT_BUDGET_GIB
    budget = max(0.0, max_gib) * (1024 ** 3)
    now = time.time()
    files = []
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            try:
                stat = path.stat()
            except OSError:
                continue
            if name.endswith(".tmp"):
                if now - stat.st_mtime > MIN_FILE_AGE_S:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                continue
            if not (name.endswith(".pkl") or name.endswith(".meta.json")):
                continue
            total += stat.st_size
            files.append((stat.st_mtime, stat.st_size, path))
    if total <= budget:
        return 0
    files.sort()
    removed = 0
    for mtime, size, path in files:
        if total <= budget:
            break
        if now - mtime < MIN_FILE_AGE_S:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        removed += 1
    return removed


def rss_mib() -> float:
    """Resident set size of this process in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return 0.0


def note_phase_rss(phase: str, before_mib: float, after_mib: float) -> float:
    """Refine the retained-memory estimate for one compiled phase."""
    delta_gib = max(0.0, (after_mib - before_mib) / 1024.0)
    if delta_gib <= 0.0:
        return _PHASE_GIB.get(phase, 0.05)
    previous = _PHASE_GIB.get(phase, 0.05)
    updated = max(0.001, 0.7 * previous + 0.3 * delta_gib)
    _PHASE_GIB[phase] = updated
    return updated


def phase_gib(phase: str) -> float:
    return _PHASE_GIB.get(phase, 0.05)


def reset_stats() -> None:
    for key in STATS:
        STATS[key] = 0


def snapshot_stats() -> Dict[str, float]:
    return {key: round(float(value), 4) for key, value in STATS.items()}