"""Shared path bootstrap for modularized scripts/hbf."""

from __future__ import annotations

import pathlib
import sys

HBF_ROOT = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HBF_ROOT.parents[1]

ACTIVE_SUBDIRS = (
    "engine",
    "moe",
    "dse",
    "probes",
    "reporting",
    "legacy",
)


def ensure_hbf_paths() -> None:
    """Ensure scripts/hbf and its active subpackages are on sys.path.

    HBF_ROOT is placed first so top-level packages (e.g. goal_dse/,
    report_builders/) always take precedence over identically named CLI
    scripts inside subdirectories.
    """
    candidates = [str(HBF_ROOT)] + [str(HBF_ROOT / d) for d in ACTIVE_SUBDIRS]
    for path in reversed(candidates):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


ensure_hbf_paths()
