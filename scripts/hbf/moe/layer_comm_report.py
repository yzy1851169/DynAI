#!/usr/bin/env python3
"""Per-layer communication report, Layer0 vs Layer1 (Fig.11 comparison).

The paper's Fig.11 compares the first two MoE layers.  A measured ratio is a
*result*, never an input: this tool reports both layers and their ratio as an
observation and refuses to invent a ratio when a layer row is missing.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import csv
import json
import re
from pathlib import Path


def _number(cell):
    match = re.match(r"\s*(-?[0-9.]+)", cell or "")
    return float(match.group(1)) if match else None


def read_layer_comm(path, passes: int = 1) -> dict:
    """Return ``{layer_name: exposed comm us}`` from an EndToEnd CSV."""

    path = Path(path)
    if not path.is_file():
        raise SystemExit("end-to-end csv not found: %s" % path)
    rows = list(csv.reader(path.open()))
    idx_name = idx_comm = None
    totals = {}
    for row in rows:
        cells = [cell.strip() for cell in row]
        if idx_name is None:
            if "layer_name" in cells and "fwd exposed comm" in cells:
                idx_name = cells.index("layer_name")
                idx_comm = cells.index("fwd exposed comm")
            continue
        if len(row) <= max(idx_name, idx_comm):
            continue
        name = cells[idx_name]
        if not name:
            continue
        value = _number(row[idx_comm])
        if value is None:
            continue
        totals[name] = totals.get(name, 0.0) + value / max(1, int(passes))
    if not totals:
        raise SystemExit(
            "%s has no layer table ('layer_name' / 'fwd exposed comm')" % path
        )
    return totals


def layer_totals_by_index(totals: dict) -> dict:
    """Sum every op row of one layer: attention + route + dispatch + expert."""

    by_index = {}
    for name, value in totals.items():
        match = re.search(r"_(\d+)$", name)
        if not match:
            continue
        index = int(match.group(1))
        by_index[index] = by_index.get(index, 0.0) + value
    return by_index


def compare_layer0_layer1(totals: dict) -> dict:
    """Report Layer0 and Layer1 comm without asserting the paper's 3x."""

    by_index = layer_totals_by_index(totals)
    layer0 = by_index.get(0)
    layer1 = by_index.get(1)
    ratio = None
    if layer0 is not None and layer1:
        ratio = layer0 / layer1
    return {
        "layer0": {
            "comm_us": layer0,
            "ops": {name: totals[name] for name in sorted(totals)
                    if re.search(r"_0$", name)},
        },
        "layer1": {
            "comm_us": layer1,
            "ops": {name: totals[name] for name in sorted(totals)
                    if re.search(r"_1$", name)},
        },
        "ratio_layer0_over_layer1": ratio,
        # Deliberately no target: the paper's factor is data, not a gate.
        "note": "measured ratio only; no 3x target is applied",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2e", required=True,
                        help="ncclFlowModel_EndToEnd.csv of one run")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--out", default=None,
                        help="optional JSON path; stdout when omitted")
    args = parser.parse_args()
    report = compare_layer0_layer1(read_layer_comm(args.e2e, args.passes))
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print("wrote", args.out)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())