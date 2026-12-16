# HBF, Dataflow & MoE Simulation Tooling (`scripts/hbf`)

Modular Python and C++ tooling for HBF/HBM tiered memory modeling, Dataflow replay, MoE execution graph construction, and simulation validation. All CLI scripts automatically bootstrap their import paths via `_paths.py` and `conftest.py` when run from the repository root.

---

## Directory Layout

| Directory / File | Responsibility | Key Files |
|---|---|---|
| `engine/` | Core Dataflow replay, serving scheduling, capacity ledger, weight tier placement, and SimAI runner | `dataflow_replay.py`, `run_dataflow.py`, `generate_dataflow.py`, `vllm_cb_scheduler.py`, `pd_disagg_scheduler.py`, `weight_tier_placement.py`, `capacity_ledger.py`, `compile_cache.py`, `simai_runner.py` |
| `moe/` | MoE execution graph construction, communication/GEMM profiling, and PD dataflow composition | `moe_plan.py`, `moe_execution_graph.py`, `moe_comm_profile.py`, `generate_moe_graph.py`, `generate_pd_dataflow.py`, `merge_pd_dataflow.py` |
| `dse/` | Shared workload and configuration asset generators used by `engine/` and `moe/` | `generate_core_workloads.py`, `generate_experiment_assets.py`, `generate_single_card.py`, `run_core_matrix.py` |
| `cpp/` | C++ replay core, Python extension build script, and HBF/HBM microbenchmarks | `dataflow_replay_core.cc`, `dataflow_compile.cc`, `hbf_microbench.cc`, `hbm_calibrate.cc`, `test_hbm_calibrated.cc` |
| `configs/`, `golden/` | Reference GPU stack SKUs, host platform tables, HBM3 reference config, and golden regression fixtures | `gpu_stack_skus.json`, `host_platforms.json`, `hbm3_reference.conf`, `moe_v1_a2_b1_prefill.json` |
| `tests/` | Core unit test suite | `test_dataflow_replay.py`, `test_moe_comm_graph.py`, `test_capacity_ledger.py`, `test_weight_tier_placement.py`, ... |

---

## Common Commands

```bash
# Run core Python unit tests (from repository root)
pytest scripts/hbf/tests/ -q

# Inspect Dataflow runner CLI
python3 scripts/hbf/engine/run_dataflow.py --help

# Inspect MoE graph generator CLI
python3 scripts/hbf/moe/generate_moe_graph.py --help
```
