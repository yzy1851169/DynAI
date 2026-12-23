#!/usr/bin/env python3
"""Active DataFlow emitter entrypoint (4-D schema-v1 only).

The historical static workload/route-plan generator (``build_rank_plan``,
uniform layer plans, ``route_plan_dir``/``moe_workload_version``) lives under
``scripts/hbf/legacy/generate_dataflow.py`` and is archived.  On the active
branch, generation requires a calibrated SurrogateProfile and a concrete 4-D
snapshot; the CLI delegates to :mod:`generate_dataflow_4d`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_ENGINE_DIR = Path(__file__).resolve().parent
_HBF_ROOT = _ENGINE_DIR.parent
_LEGACY_PATH = _HBF_ROOT / "legacy" / "generate_dataflow.py"
_legacy_module = None


def _legacy():
    global _legacy_module
    if _legacy_module is None:
        spec = importlib.util.spec_from_file_location(
            "_legacy_generate_dataflow", _LEGACY_PATH
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _legacy_module = module
    return _legacy_module


def __getattr__(name: str):
    # Keep pure schema/page helpers (chunk_spans, tensor_line, op_line, ...)
    # importable for unit tests and tooling; static rank-plan builders stay
    # archived in legacy.
    if name in {"build_rank_plan", "write_topology", "write_executable_index",
                "rewrite_workload", "main"}:
        raise AttributeError(
            f"{name!r} is archived on the active DataFlow branch; "
            "use scripts/hbf/engine/generate_dataflow_4d.py (4-D surrogate emitter)"
        )
    return getattr(_legacy(), name)


def main() -> int:
    argv = list(sys.argv[1:])
    if "--model-config" in argv or "--output" in argv:
        if str(_HBF_ROOT / "dse") not in sys.path:
            sys.path.insert(0, str(_HBF_ROOT / "dse"))
        import generate_dataflow_4d
        return int(generate_dataflow_4d.main())
    raise SystemExit(
        "legacy static generate_dataflow.py CLI is archived; use "
        "scripts/hbf/dse/generate_dataflow_4d.py with a calibrated SurrogateProfile"
    )


if __name__ == "__main__":
    raise SystemExit(main())
