# HBF, Dataflow & MoE Simulation Tooling (`scripts/hbf`)

Modular Python and C++ tooling for HBF/HBM tiered memory modeling, Dataflow replay, MoE execution graph construction, and simulation validation. All CLI scripts automatically bootstrap their import paths via `_paths.py` and `conftest.py` when run from the repository root.

## Branch Contract

- `legacy`: frozen non-DataFlow compatibility entrypoints under `legacy/`; never silently selected by the DataFlow path.
- `dataflow`: the only active high-fidelity path, using schema-v1 `dataflow_dir` assets, SimAI/ns-3 `MTU=1024` capture, or offline `dataflow_replay`; results/manifests carry `branch=dataflow`.
- Removed model-specific/analytical branches are archived under `archive/removed_branches/` and are not exported.

## Prefix Cache KV Accounting

- Traces always keep the full context in `input_toks`; prefix hits never shrink the prompt or use a single global `shared_tok` pool.
- Requests with `cached_toks > 0` carry block-aligned `prefix_id` / `prefix_keys` and `prefix_source` (`session_chain`, `block_hash`, or explicit exploratory `derived`); missing identity fails closed on the high-fidelity path.
- `engine/prefix_cache.py::PrefixKVCache` is a bounded LRU shared prefix block cache; matched blocks are pinned while active, same-prefix blocks are counted once, and unreferenced blocks can be evicted.
- `vllm_cb_scheduler.py` and `pd_disagg_scheduler.py` reduce prefill only for realized hits; missing/evicted prefixes are recomputed and occupy KV capacity. Metrics report requested vs realized hits, recompute tokens, evictions and resident blocks.

---

## Directory Layout

| Directory / File | Responsibility | Key Files |
|---|---|---|
| `engine/` | Core Dataflow replay, serving scheduling, capacity ledger, weight tier placement, and SimAI runner | `dataflow_replay.py`, `run_dataflow.py`, `generate_dataflow.py`, `vllm_cb_scheduler.py`, `pd_disagg_scheduler.py`, `weight_tier_placement.py`, `capacity_ledger.py`, `compile_cache.py`, `simai_runner.py` |
| `moe/` | MoE execution graph construction, communication/GEMM profiling, and PD dataflow composition | `moe_plan.py`, `moe_execution_graph.py`, `moe_comm_profile.py`, `generate_moe_graph.py`, `generate_pd_dataflow.py`, `merge_pd_dataflow.py` |
| `dse/` | 4-D DataFlow asset generators and DataFlow DSE | `generate_dataflow_4d.py`, `generate_formal_4d_v1_shards.py`, `generate_experiment_assets.py`, `dataflow_capture.py`, `run_goal_dse.py` |
| `legacy/` | Frozen non-DataFlow compatibility entrypoints | `run_d1.py`, `run_sensitivity.py`, `run_dse_appendix_d.py` |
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
