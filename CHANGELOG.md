# Changelog

All notable changes to **DynAI** are documented in this file.

## [v0.2.0] - 2026-12-23

Rebranded as **DynAI** with standalone bilingual documentation, `.gitattributes`, `CITATION.cff`, and the latest 4-D DataFlow, prefix KV cache, and branch-gating updates.

### Added
- **Two-Branch Contract & Fail-Closed Branch Gate (`scripts/hbf/engine/branch_gate.py`)**:
  - Strictly separates the active high-fidelity `dataflow` branch from frozen `legacy` entrypoints (`scripts/hbf/legacy/`).
  - Unified schema-v1 DataFlow emitter and fail-closed validation on missing `dataflow_dir` or approximate scheduler fallbacks.
- **4-D DataFlow Pipeline & Heterogeneous Execution (`scripts/hbf/engine/{four_d_input,heterogeneous_dataflow,dynamic_trace_provider,workload_registry}.py`, `scripts/hbf/dse/generate_dataflow_4d.py`)**:
  - Activated 4-D DataFlow asset generation (`generate_dataflow_4d.py`, `generate_formal_4d_v1_shards.py`) and unified `WorkloadRegistry`.
  - Unified sparse-attention `page_tokens` granularity contract with disjoint shared-prefix vs. private-suffix page namespaces.
- **Bounded Session Prefix KV Cache (`scripts/hbf/engine/prefix_cache.py`)**:
  - Added bounded LRU `PrefixKVCache` with active-request pinning, eviction, and block-aligned `prefix_id` / `prefix_keys` identity.
  - Integrated prefix-aware KV accounting into `vllm_cb_scheduler.py` and `pd_disagg_scheduler.py` (requested vs. realized hits, recompute tokens, evictions, and resident blocks).
- **Standalone Open-Source Project Packaging**:
  - Rewrote root `README.md` and `README_CN.md` for DynAI; removed unmaintained `README.ja.md` and upstream community QR assets.
  - Added `.gitattributes` (`linguist-vendored` for vendored upstream trees) and `CITATION.cff`.

### Changed
- Updated `docs/configuration/dataflow-schema.md`, `docs/CN/configuration/dataflow-schema.md`, `docs/configuration/hbf-model.md`, and `scripts/hbf/README.md` to document the two-branch contract, 4-D DataFlow path, prefix cache accounting, and sparse page contracts.
- Updated `docs/getting_started/installation.md` and `docs/CN/getting_started/installation.md` for DynAI.

---

## [v0.1.0] - Initial Public Release

Built on top of upstream **Alibaba Cloud SimAI** (baseline `a57d765`), packaged as a self-contained monorepo with vendored `ns-3-alibabacloud`, `SimCCL`, and `aicb`.

### Added
- **HBF & Tiered Memory Modeling (`astra-sim-alibabacloud/astra-sim/system/{hbf,memory}`)**:
  - Full HBF subsystem: `HBFNandArray`, `HBFController`, `HBFHostInterface`, `HBFMocsQueue`, `NodeHBFPool`, `GPUWeightCache`, `WeightPlacement`, and `HBFStats`.
  - Host CPU DRAM overflow tier (`CpuDramTier`) with per-rank PCIe link and per-node DRAM calendars.
  - Calibrated HBM timing model (`HbmCalibratedModel`, `HbmController`), unified `MemoryRouter`, `PrefetchScheduler`, and op-internal compute/memory overlap (`SIMAI_OP_OVERLAP_ALPHA`).
- **Dataflow & Native Multi-Request Serving**:
  - Dataflow manifest and trace schema (`DataflowManifest`, `DataflowTrace`, `docs/configuration/dataflow-schema.md`).
  - Native multi-request serving runtime (`NativeDataflowServing`, `DataflowServingScheduler`) and Python replay/scheduler engines (`scripts/hbf/engine/`).
  - Continuous batching KV-block scheduler (`vllm_cb_scheduler.py`), Prefill-Decode disaggregated scheduler (`pd_disagg_scheduler.py`), capacity ledger (`capacity_ledger.py`), and compile cache (`compile_cache.py`).
- **MoE Compute & Communication Graph Modeling**:
  - Explicit `MoeExecutionGraph` and `MoeScheduler` in C++ and companion Python graph/profile builders under `scripts/hbf/moe/`.
  - Explicit EP collective training artifact generation in `aicb/`.
- **ns-3 & SimCCL Enhancements**:
  - `ns-3-alibabacloud`: Wormhole steady-state fast-forward kernel, on-demand switch PFC table allocation, TypeId memoization, sub-ns `txTime`/QP pacing remainder accumulator, lossless NVSwitch headroom provisioning for B200 NVLink, and queue-bytes-left completion fix.
  - `SimCCL`: B200 NVLS collective support, EP-group parser validation, symbolic `AS_LOG_LEVEL` handling, and `TP=1` 1-rank group synthesis.
- **Core Python Tooling, C++ Microbenchmarks & Unit Tests (`scripts/hbf/`)**:
  - C++ replay acceleration and HBF/HBM microbenchmarks (`scripts/hbf/cpp/`).
  - Self-contained unit test suite under `scripts/hbf/tests/` and `vidur-alibabacloud/tests/`.
- **Documentation**:
  - English and Chinese configuration guides for HBF modeling, Dataflow schema, MoE communication, and environment variables under `docs/`.
