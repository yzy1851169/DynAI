"""Store HBF run files by role and keep their original paths as relative links."""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import atexit
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import RLock

INPUT_DIRS = {
    "assets", "configs", "dataflow", "ep_matrix", "ep_matrices", "resolved",
    "rank_compute", "route_plan", "routing_traces", "scaled_dataflow",
    "topologies", "weight_manifest", "weight_manifests", "weights", "workloads",
}
IGNORED_DIRS = {"__pycache__", "build", "bin"}
INPUT_NAMES = {
    "memory_topology.txt", "network.txt", "op_table.txt", "tensor_table.txt",
    "workload.txt", "schedule.txt", "points.json", "placement.json",
    "config.json", "grid.json", "grid_all.json", "grid.jsonl",
}
OUTPUT_NAMES = {"send.txt", "usage.txt", "MTU_DEVIATION.md", "commit.txt",
                "fct.txt", "pfc.txt", "traces.txt", "pprof_raw.txt"}
RANK_INPUT = re.compile(r"rank_\d+(?:\.compute)?\.(?:csv|txt)$")
WORKLOAD_INPUT = re.compile(r"(?:prefill|decode)[-_\w]*\.txt$")
OUTPUT_PREFIXES = (
    "ns3_", "fct_", "ncclFlowModel_", "capacity_ledger", "hbf_stats", "inference_metrics",
    "dataflow_stats", "cpu_tier_stats",
)
_sessions = {}
_guard = RLock()


def public_path(path):
    """Make a path absolute while preserving the location of an input symlink."""
    return Path(os.path.abspath(path))


def run_root(path):
    for parent in path.parents:
        if (parent.name == "hbf" and parent.parent.name == "results"
                and path.relative_to(parent).parts[0] in {"runs", "contention"}):
            return parent
    return None


def destination(root, path):
    relative = path.relative_to(root)
    name = path.name
    parents = set(relative.parts[1:-1])
    if parents & IGNORED_DIRS:
        return None
    if path.suffix in {".conf", ".yaml", ".yml", ".plan", ".npz"} or name.startswith("conf_"):
        is_input = True
    elif (name in OUTPUT_NAMES or name.startswith(OUTPUT_PREFIXES)
          or name.endswith(("_fct.txt", "_pfc.txt")) or path.suffix == ".log"):
        is_input = False
    elif (parents & INPUT_DIRS
          or name in INPUT_NAMES
          or RANK_INPUT.fullmatch(name) or WORKLOAD_INPUT.fullmatch(name)
          or name.startswith(("route_plan", "moe_workload_v2", "chunk_manifest"))
          or name.endswith("_rank_mapping.json")):
        is_input = True
    elif path.suffix in {".csv", ".json", ".jsonl", ".prof", ".tr", ".sha256"}:
        is_input = False
    elif path.suffix == ".txt":
        with path.open("rb") as stream:
            first = stream.read(256).splitlines()
        if not first or not first[0].startswith((b"DISTRIBUTED_INFERENCE", b"MICRO",
                                                 b"HYBRID_TRANSFORMER")):
            return None
        is_input = True
    else:
        return None
    if is_input:
        digest = hashlib.sha256(os.fsencode(str(relative))).hexdigest()
        # The digest identifies the full basename even when its display part is long.
        basename = os.fsdecode(os.fsencode(name)[:160])
        return root / "configs" / ("run-" + digest + "__" + basename)
    output = relative.relative_to("runs") if relative.parts[0] == "runs" else relative
    return root / "data/sim_outputs" / output


def regular_files(scope):
    if scope.is_symlink():
        return
    if scope.is_dir():
        for directory, dirs, names in os.walk(scope):
            dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRS)
            for name in sorted(names):
                path = Path(directory) / name
                if not path.is_symlink() and path.is_file():
                    yield path
    elif scope.is_file():
        yield scope


def _stage_link(root, source, target):
    """Publish the entity first, then atomically replace the original by its link.

    Until that final replace, the original remains readable. If interrupted between
    replaces, the next run sees the same inode at both paths and finishes the link.
    """
    stage_root = root / ".tmp/artifact-staging"
    stage_root.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage_root) as temp:
        staged = Path(temp)
        alias = staged / "alias"
        alias.symlink_to(os.path.relpath(target, source.parent))
        if not target.exists() or not source.samefile(target):
            entity = staged / "entity"
            os.link(source, entity)
            entity.replace(target)
        alias.replace(source)


def publish(scope, *, replace=False, dry_run=False, manifest=None):
    """Move recognized files and return their count and the unclassified paths."""
    scope = public_path(scope)
    root = run_root(scope)
    if root is None:
        return 0, []
    moves = []
    unknown = []
    for source in regular_files(scope):
        target = destination(root, source)
        if target is None:
            unknown.append(source)
            continue
        if target.is_symlink() or (target.exists() and (
                not target.is_file() or (not replace and not source.samefile(target)))):
            raise FileExistsError("artifact destination already exists: %s" % target)
        moves.append((source, target))
    if manifest is not None:
        for source, target in moves:
            manifest.write("%s\t%s\n" % (source.relative_to(root), target.relative_to(root)))
    if not dry_run:
        for source, target in moves:
            _stage_link(root, source, target)
    return len(moves), unknown


def _lock(root, scope):
    parent = root / ".tmp/artifact-locks"
    parent.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for path in (*reversed(scope.parents), scope):
            if path == root or root not in path.parents:
                continue
            key = hashlib.sha256(os.fsencode(str(path.relative_to(root)))).hexdigest()
            lock = (parent / key).open("a")
            locks.append(lock)
            mode = fcntl.LOCK_EX if path == scope else fcntl.LOCK_SH
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
    except BaseException:
        for lock in locks:
            lock.close()
        raise
    return locks


def _linked_artifacts(root, scope):
    if scope.is_dir() and not scope.is_symlink():
        paths = (Path(directory) / name for directory, _, names in os.walk(scope)
                 for name in names)
    else:
        paths = (scope,)
    for source in paths:
        if not source.is_symlink() or not source.is_file():
            continue
        target = destination(root, source)
        if target is not None and public_path(source.parent / os.readlink(source)) == target:
            yield source, target


def _make_writable(root, scope):
    for source, target in _linked_artifacts(root, scope):
        with tempfile.TemporaryDirectory(dir=root / ".tmp") as temp:
            local = Path(temp) / "file"
            shutil.copy2(target, local)
            local.replace(source)


def register(scope, *, writable=False, reset=False):
    """Hold the scope until the entry point's final writer exits."""
    scope = public_path(scope)
    root = run_root(scope)
    if root is None:
        return
    with _guard:
        owner = next((path for path in _sessions
                      if scope == path or path in scope.parents), None)
        if owner is None:
            owner = scope
            _sessions[owner] = (_lock(root, scope), {})
        if writable:
            _make_writable(root, scope)
        if reset:
            _sessions[owner][1].update(_linked_artifacts(root, scope))


def finish():
    """Publish tracked case and batch files after their callers finish writing."""
    with _guard:
        sessions = list(_sessions.items())
        _sessions.clear()
    failures = []
    for scope, (locks, previous) in sessions:
        try:
            publish(scope, replace=True)
            for source, target in previous.items():
                if not source.exists() and not source.is_symlink():
                    target.unlink(missing_ok=True)
        except (OSError, ValueError) as error:
            failures.append((scope, error))
        finally:
            for lock in locks:
                lock.close()
    if failures:
        raise RuntimeError("failed to publish run artifacts: %s" % failures)


def run_entry(main):
    """Finalize after later writers such as Appendix D's metrics update."""
    try:
        return main()
    finally:
        finish()


atexit.register(finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replace", action="store_true",
                        help="replace artifacts when publishing a freshly written run")
    parser.add_argument("--unclassified", type=Path)
    parser.add_argument("--manifest", type=Path, help="append the planned source and target paths")
    args = parser.parse_args()
    unknown = []
    for scope in args.paths:
        scope = public_path(scope)
        root = run_root(scope)
        if root is None:
            parser.error("not a managed HBF run path: %s" % scope)
        locks = [] if args.dry_run else _lock(root, scope)
        manifest = args.manifest.open("a") if args.manifest else None
        try:
            count, leftover = publish(scope, dry_run=args.dry_run, replace=args.replace,
                                      manifest=manifest)
        finally:
            if manifest:
                manifest.close()
            for lock in locks:
                lock.close()
        print("%s: %d recognized files, %d unclassified" % (scope, count, len(leftover)))
        unknown.extend(leftover)
    if args.unclassified:
        args.unclassified.write_text("".join("%s\n" % path for path in unknown))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--run":
        # Shell entry points use the same lock and completion behavior as Python.
        register(sys.argv[2], writable=True)
        raise SystemExit(run_entry(lambda: subprocess.call(sys.argv[3:])))
    main()
