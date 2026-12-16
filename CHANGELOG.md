# Changelog

All notable changes in this open-source SimAI distribution are documented in this file.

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
