<p align="left">
  English &nbsp;|&nbsp; <a href="README_CN.md">中文</a>
</p>

# DynAI

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.2.0-blue.svg)](CHANGELOG.md)
[![Upstream](https://img.shields.io/badge/built%20on-aliyun%2FSimAI-orange.svg)](https://github.com/aliyun/SimAI)

**DynAI** is an open-source, high-fidelity full-stack simulator for **dynamic LLM training and serving** across **heterogeneous multi-tier memory hierarchies (HBM + HBF + Host DRAM)**, **operator-level 4-D DataFlow execution**, **Mixture-of-Experts (MoE) communication graphs**, and **packet-level cluster fabrics (ns-3 / NVLink / RDMA)**.

> **Upstream Lineage & Self-Contained Layout**: DynAI is an independent open-source research project built on top of [Alibaba Cloud SimAI](https://github.com/aliyun/SimAI) (baseline `a57d765`). All required upstream components (`ns-3-alibabacloud`, `SimCCL`, `aicb`, `astra-sim-alibabacloud`, `vidur-alibabacloud`) are vendored directly into this monorepo—**no `git submodule update` is required**. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) and [CHANGELOG.md](./CHANGELOG.md) for full attribution and release history.

---

## Core Capabilities

### 1. HBF & Multi-Tier Memory Hierarchy
- **High Bandwidth Flash (HBF) Subsystem** (`astra-sim-alibabacloud/astra-sim/system/hbf/`): Cycle-accurate modeling of `HBFNandArray` (per-bank Sense engine & LRU page cache), `HBFHostInterface` (per-channel bandwidth calendars), `HBFController`, `HBFMocsQueue`, and `NodeHBFPool`.
- **Stack-Split & Capacity Ledger v2** (`scripts/hbf/engine/capacity_ledger.py`, `scripts/hbf/configs/gpu_stack_skus.json`): Single-source-of-truth per-GPU HBM budget accounting across resident weights, KV cache, staging, and activations under `HBM_ONLY`, `HBM_HBF_HYBRID`, and `HBF_ONLY` stack splits.
- **Calibrated HBM & Host DRAM Tiers** (`astra-sim-alibabacloud/astra-sim/system/memory/`): `HbmCalibratedModel`, `HbmController`, `CpuDramTier`, `GPUWeightCache`, `MemoryRouter`, and dependency-driven `PrefetchScheduler`.

### 2. 4-D DataFlow & Operator-Level Execution
- **Schema-v1 DataFlow Manifest** ([`docs/configuration/dataflow-schema.md`](./docs/configuration/dataflow-schema.md)): Decouples compute from per-operator tensor inputs, authoritative home tiers, cacheability, chunked weight streaming, and op-internal compute/memory overlap (`SIMAI_OP_OVERLAP_ALPHA`).
- **Two-Branch Contract & Fail-Closed Gating** (`scripts/hbf/engine/branch_gate.py`): Strictly separates the active high-fidelity `dataflow` branch (schema-v1 `dataflow_dir` + ns-3 `MTU=1024` capture / offline `dataflow_replay`) from frozen `legacy` compatibility entrypoints—never silently falling back.
- **4-D Dynamicity & Heterogeneous Plans** (`scripts/hbf/engine/four_d_input.py`, `heterogeneous_dataflow.py`, `dynamic_trace_provider.py`, `workload_registry.py`): Supports multi-dimensional workload dynamicity, heterogeneous rank plans, and unified trace ingestion.

### 3. Native Multi-Request Serving & Bounded Prefix KV Cache
- **Continuous Batching & PD Disaggregation** (`scripts/hbf/engine/vllm_cb_scheduler.py`, `pd_disagg_scheduler.py`, `NativeDataflowServing`): Models multi-request serving with KV block admission, preemption, decode-anchor interpolation, and Prefill-Decode (PD) disaggregated pools.
- **Prefix-Aware KV Accounting** (`scripts/hbf/engine/prefix_cache.py::PrefixKVCache`): Bounded LRU shared prefix block cache with block-aligned `prefix_id` / `prefix_keys`, active-request pinning, eviction, and separate reporting of requested vs. realized hits and recompute tokens.
- **Unified Sparse-Attention Page Contract**: Single-sourced `page_tokens` granularity with disjoint shared-prefix and private-suffix page namespaces.

### 4. MoE Execution Graph & Network Backend Enhancements
- **Explicit MoE Graphs** (`astra-sim-alibabacloud/astra-sim/workload/Moe*`, `scripts/hbf/moe/`, `aicb/`): Models hierarchical EP/TP collective graphs, GEMM/comm profiling, PD disaggregated MoE composition, and explicit EP training workload generation.
- **ns-3 & SimCCL Optimizations** (`ns-3-alibabacloud/`, `SimCCL/`): Wormhole steady-state fast-forward kernel, on-demand switch PFC table allocation, memoized `TypeId` lookup, sub-nanosecond `txTime` / QP pacing remainder accumulator, lossless B200 NVLink headroom provisioning, B200 NVLS collective support, and `TP=1` 1-rank group synthesis.

---

## Repository Layout

| Path | Description |
|---|---|
| `astra-sim-alibabacloud/` | Core C++ simulation engine with DynAI HBF/HBM memory, DataFlow runtime, MoE scheduler, and native serving extensions |
| `scripts/hbf/` | Modular Python/C++ tooling for 4-D DataFlow, prefix cache, serving schedulers, MoE graphs, microbenchmarks, and unit tests ([`scripts/hbf/README.md`](./scripts/hbf/README.md)) |
| `ns-3-alibabacloud/` | Vendored ns-3 RDMA/NVLink packet-level backend with Wormhole, PFC, and B200 enhancements |
| `SimCCL/` | Vendored collective communication library (NCCL v2.30-based) with B200 NVLS and standalone analyzer |
| `aicb/` | Vendored AI Communication Benchmark workload generator with explicit EP collective support |
| `vidur-alibabacloud/` | Vendored inference request scheduling component and tests |
| `docs/` | Configuration guides (HBF, DataFlow schema, MoE, env vars) and upstream SimAI baseline tutorials |
| `scripts/build.sh` | Unified build script for `ns3`, `analytical`, and `phy` targets |

---

## Quickstart

### 1. Clone

```bash
git clone https://github.com/yzy1851169/DynAI.git
cd DynAI
```

*(All components are vendored directly—no `git submodule update` is needed.)*

### 2. Build

See the full [Installation Guide](./docs/getting_started/installation.md) for prerequisites (Linux, GCC 9.4+, CMake 3.14+, Python 3.10+, no `ninja`).

```bash
# Build full-stack ns-3 simulator -> bin/SimAI_simulator
./scripts/build.sh -c ns3

# Build fast analytical simulator -> bin/SimAI_analytical
./scripts/build.sh -c analytical

# (Optional) Build C++ DataFlow replay Python extension
bash scripts/hbf/cpp/build_dataflow_replay_cpp.sh

# (Optional) Build standalone SimCCL analyzer
cd SimCCL/standalone && bash build.sh v2.30 && cd ../..
```

### 3. Verify

```bash
# Run core Python unit tests
pytest scripts/hbf/tests/ -q

# Run an 8-GPU single-node ns-3 smoke test
python3 ./astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py \
  --ro -g 8 -gt H20 -bw 200Gbps -nvbw 2400Gbps

./bin/SimAI_simulator -t 8 \
  -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf
```

---

## Documentation

### DynAI Guides
- [Installation Guide](./docs/getting_started/installation.md) ([中文](./docs/CN/getting_started/installation.md))
- [HBF Read-Path & Capacity Ledger Model](./docs/configuration/hbf-model.md)
- [Operator-Level DataFlow Schema (v1), Prefix Cache & Sparse Pages](./docs/configuration/dataflow-schema.md) ([中文](./docs/CN/configuration/dataflow-schema.md))
- [MoE Execution Graph & Communication Modeling](./docs/configuration/moe-communication.md)
- [Environment Variables Reference](./docs/configuration/env-variables.md)
- [Build Options](./docs/configuration/build-options.md)
- [Python/C++ Tooling (`scripts/hbf`)](./scripts/hbf/README.md)

### Upstream SimAI Baseline References
- [Quickstart (Upstream SimAI)](./docs/getting_started/quickstart.md)
- [SimAI End-to-End Tutorial](./docs/Tutorial.md) ([中文](./docs/CN/Tutorial.md))
- Component READMEs: [`aicb/README.md`](./aicb/README.md), [`SimCCL/README.md`](./SimCCL/README.md), [`vidur-alibabacloud/README.md`](./vidur-alibabacloud/README.md)

---

## Reproducing Paper Results

Reproducible artifact scripts, benchmark configurations, and tagged release checkpoints for accompanying DynAI publications will be indexed here upon paper release.

---

## Issues & Support

Please report bugs, feature requests, and questions regarding **DynAI** directly on **this repository's Issue Tracker**. Do not open DynAI-specific issues on the upstream `aliyun/SimAI` repository.

---

## Citation

If you use **DynAI** in your research, please cite this repository (see [`CITATION.cff`](./CITATION.cff); paper BibTeX will be added upon publication):

```bibtex
@software{dynai2026,
  title   = {DynAI: Full-Stack Simulation for Dynamic LLM Training and Serving on Multi-Tier Memory Clusters},
  author  = {{DynAI Maintainers}},
  year    = {2026},
  version = {v0.2.0},
  url     = {https://github.com/yzy1851169/DynAI}
}
```

DynAI builds upon **SimAI**, **ASTRA-sim**, **ns-3**, **NCCL/SimCCL**, and **Vidur**. If your work uses the underlying upstream simulation stack, please also consider citing the foundational SimAI paper:

```bibtex
@inproceedings{wang2025simai,
  title     = {SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision},
  author    = {Wang, Xizheng and Li, Qingxu and Xu, Yichi and Lu, Gang and Li, Dan and Chen, Li and Zhou, Heyang and Link, Link and Zhai, Ennan and others},
  booktitle = {22nd USENIX Symposium on Networked Systems Design and Implementation (NSDI '25)},
  year      = {2025}
}
```

---

## Acknowledgments & License

We gratefully acknowledge the authors and contributors of [Alibaba Cloud SimAI](https://github.com/aliyun/SimAI), [ASTRA-sim](https://github.com/astra-sim/astra-sim), [ns-3](https://www.nsnam.org/), [NVIDIA NCCL](https://github.com/NVIDIA/nccl), and [Microsoft Vidur](https://github.com/microsoft/vidur).

DynAI is released under the [MIT License](./LICENSE). All upstream licenses, copyright headers, and notices are preserved in their respective directories and summarized in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
