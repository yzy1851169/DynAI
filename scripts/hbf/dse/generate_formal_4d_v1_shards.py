#!/usr/bin/env python3
"""Generate per-model run specs from the formal_hbf_4d_v1 goal spec.

The archived ``formal_hbf_dse_v3`` shard generator lives under
``scripts/hbf/legacy/archived_dse/`` and is not part of the active path.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[3] / "results/hbf/configs/goal_specs"


def generate_shards(base: dict) -> dict[str, dict]:
    goal = base["goals"][0]
    models = list(goal.get("models") or [])
    if not models:
        raise ValueError("base 4-D goal spec declares no models")
    specs: dict[str, dict] = {}
    for index, model in enumerate(models, start=1):
        node = f"s{index:03d}"
        spec = deepcopy(base)
        spec["goal_run_id"] = f"{base['goal_run_id']}_{node}"
        goal_copy = spec["goals"][0]
        goal_copy["name"] = f"{goal['name']}_{node}"
        goal_copy["models"] = [model]
        specs[node] = spec
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=CONFIG_DIR / "formal_hbf_4d_v1.yaml")
    parser.add_argument("--out-dir", type=Path, default=CONFIG_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    for node, spec in generate_shards(base).items():
        path = args.out_dir / f"formal_hbf_4d_v1_{node}.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
