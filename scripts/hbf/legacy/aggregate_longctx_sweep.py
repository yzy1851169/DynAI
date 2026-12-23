#!/usr/bin/env python3
"""Aggregate a long-context concurrency sweep into per-anchor T/G operating points.

The long-context figure needs two numbers per (context anchor, stack ratio):

* ``T`` -- peak output throughput per GPU, no SLO filter.  This is the
  ``output_tokens_per_s_per_gpu`` maximum over the swept offered rates.
* ``G`` -- SLO-filtered goodput per GPU.  A request counts only when both
  ``ttft_ns <= slo_ttft`` and ``tpot_ns <= slo_tpot``; the surviving output
  tokens are divided by the measurement window and the GPU count.

Both are read from the ``requests.jsonl`` written by ``dataflow_replay`` so the
window arithmetic matches the sweep's own ``_measure`` (token ticks must land
inside ``[start, stop)``).
"""

import sys as _sys, pathlib as _pathlib
_hbf_root = str(_pathlib.Path(__file__).resolve().parents[1])
if _hbf_root not in _sys.path:
    _sys.path.insert(0, _hbf_root)
import _paths as _hbf_paths  # noqa: E402,F401

import argparse
import json
from pathlib import Path

NS = 1_000_000_000


def _load_rows(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def measure_cell(directory, slo_ttft_ns, slo_tpot_ns):
    """Return throughput/goodput for one (profile, variant, seed, rate) cell."""
    metrics = json.loads((directory / "metrics.json").read_text())
    window = metrics.get("measurement_window_ns") or [0, 0]
    start, stop = int(window[0]), int(window[1])
    gpus = int(metrics.get("gpu_count") or 0)
    if stop <= start or gpus <= 0:
        return None
    rows = _load_rows(directory / "requests.jsonl")
    total_tokens = 0
    good_tokens = 0
    good_requests = 0
    for row in rows:
        ticks = row.get("token_ticks_ns") or []
        inside = sum(1 for tick in ticks if start <= tick < stop)
        total_tokens += inside
        ok = ((row.get("ttft_ns") or 0) <= slo_ttft_ns
              and (row.get("tpot_ns") or 0) <= slo_tpot_ns)
        if ok:
            good_tokens += inside
            if inside:
                good_requests += 1
    window_s = (stop - start) / NS
    return {
        "target_rps": metrics.get("target_rps"),
        "offered_rps": metrics.get("offered_rps"),
        "overloaded": bool(metrics.get("overloaded")),
        "window_s": round(window_s, 3),
        "gpu_count": gpus,
        "total_out_tokens": total_tokens,
        "good_out_tokens": good_tokens,
        "good_requests": good_requests,
        "throughput_tok_per_gpu": round(total_tokens / window_s / gpus, 2) if window_s else 0.0,
        "goodput_tok_per_gpu": round(good_tokens / window_s / gpus, 2) if window_s else 0.0,
        "attainment": round(good_tokens / total_tokens, 4) if total_tokens else 0.0,
        "ttft_p50_ms": (metrics.get("latency_ms") or {}).get("ttft", {}).get("p50"),
        "ttft_p99_ms": (metrics.get("latency_ms") or {}).get("ttft", {}).get("p99"),
        "tpot_p50_ms": (metrics.get("latency_ms") or {}).get("tpot", {}).get("p50"),
        "tpot_p99_ms": (metrics.get("latency_ms") or {}).get("tpot", {}).get("p99"),
        "replay_wall_s": metrics.get("replay_wall_s"),
    }


def split_variant(name):
    """'dp8_tp2-2_4' -> ('dp8_tp2', '2:4')."""
    deployment, _, ratio = name.rpartition("-")
    return deployment, ratio.replace("_", ":")


def aggregate(roots, slo_ttft_ns, slo_tpot_ns, min_attainment):
    by_profile = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for profile_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for variant_dir in sorted(p for p in profile_dir.iterdir() if p.is_dir()):
                deployment, ratio = split_variant(variant_dir.name)
                for seed_dir in sorted(p for p in variant_dir.iterdir() if p.is_dir()):
                    for rate_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                        metrics_path = rate_dir / "metrics.json"
                        if not metrics_path.is_file():
                            continue
                        cell = measure_cell(rate_dir, slo_ttft_ns, slo_tpot_ns)
                        if cell is None:
                            continue
                        entry = by_profile.setdefault(profile_dir.name, {"variants": {}})
                        slot = entry["variants"].setdefault(variant_dir.name, {
                            "deployment": deployment, "ratio": ratio, "sweep": []})
                        cell["seed"] = seed_dir.name
                        slot["sweep"].append(cell)
    out = {"by_profile": by_profile}
    for profile, entry in by_profile.items():
        for variant, slot in entry["variants"].items():
            sweep = slot["sweep"]
            if not sweep:
                continue
            # T mirrors chapter 06's find_max_throughput_qps: peak token throughput with no
            # SLO filter, so an overloaded cell can legitimately be the peak. The tooltip
            # shows that cell's own TTFT/TPOT so the reader can see it is past the budget.
            usable = [c for c in sweep if (c.get("target_rps") or 0) > 0]
            best_t = max(usable, key=lambda c: c["throughput_tok_per_gpu"]) if usable else None
            # Goodput already counts surviving tokens only, so no extra attainment gate:
            # a ratio sitting at 89% attainment still has a real (lower) goodput.
            best_g = max(sweep, key=lambda c: c["goodput_tok_per_gpu"])
            if best_g is not None and not (best_g.get("goodput_tok_per_gpu") or 0) > 0:
                best_g = None
            slot["best_T"] = best_t
            slot["best_G"] = best_g
            slot["sweep"].sort(key=lambda c: (c["target_rps"] or 0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True,
                        help="one or more replay output roots written by run_qwen_concurrency.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=100.0)
    parser.add_argument("--min-attainment", type=float, default=0.90,
                        help="kept for reporting only; goodput is not gated by it")
    args = parser.parse_args()
    result = aggregate(args.roots, int(args.slo_ttft_ms * 1e6), int(args.slo_tpot_ms * 1e6),
                       args.min_attainment)
    result["meta"] = {
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "min_attainment": args.min_attainment,
        "roots": [str(root) for root in args.roots],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"wrote {args.out}")
    for profile, entry in sorted(result["by_profile"].items()):
        for variant, slot in sorted(entry["variants"].items()):
            best_t = slot.get("best_T") or {}
            best_g = slot.get("best_G") or {}
            print(f"{profile:14s} {variant:14s} "
                  f"T={best_t.get('throughput_tok_per_gpu')} @ {best_t.get('target_rps')} rps | "
                  f"G={best_g.get('goodput_tok_per_gpu')} @ {best_g.get('target_rps')} rps")


if __name__ == "__main__":
    main()