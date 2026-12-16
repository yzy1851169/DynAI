# Third-Party Notices & Upstream Attribution

This repository is an open-source research distribution built on top of
**Alibaba Cloud SimAI** and integrates several upstream open-source components
directly into a single self-contained tree (vendored monorepo layout) so that
users can clone and build without configuring separate submodule forks.

All original licenses, copyright notices, and attribution headers are preserved
in their respective directories.

---

## Upstream Baseline

- **SimAI**
  - Upstream repository: https://github.com/aliyun/SimAI
  - Upstream baseline reference: `a57d765`
  - Root license: [LICENSE](./LICENSE)
  - Paper: *SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision* (NSDI '25)

---

## Vendored Components

| Directory | Upstream Project | License File |
|---|---|---|
| `ns-3-alibabacloud/` | https://github.com/aliyun/ns-3-alibabacloud (based on ns-3) | [ns-3-alibabacloud/LICENSE](./ns-3-alibabacloud/LICENSE) |
| `SimCCL/` | https://github.com/aliyun/SimCCL (adapted from NVIDIA NCCL) | [SimCCL/LICENSE](./SimCCL/LICENSE) |
| `aicb/` | https://github.com/aliyun/aicb | [aicb/License](./aicb/License) |
| `vidur-alibabacloud/` | Adapted from Microsoft Vidur (https://github.com/microsoft/vidur) via SimAI | See [vidur-alibabacloud/README.md](./vidur-alibabacloud/README.md) |
| `astra-sim-alibabacloud/` | Adapted from ASTRA-sim via SimAI | See [LICENSE](./LICENSE) |

---

## Major Extensions in This Distribution

- **HBF & Multi-Tier Memory Hierarchy (`astra-sim-alibabacloud/astra-sim/system/{hbf,memory}`)**:
  - High Bandwidth Flash (HBF) NAND array, controller, host interface, MOCS queue, and node-level HBF pool modeling.
  - CPU DRAM spill tier (`CpuDramTier`), GPU weight cache, tiered weight placement, and calibrated HBM controller (`HbmCalibratedModel` / `MemoryRouter`).
- **Dataflow Execution & Multi-Request Serving (`astra-sim-alibabacloud/astra-sim/{workload,network_frontend/ns3}`)**:
  - Versioned Dataflow manifest, trace export, op-internal compute/memory overlap, and native multi-request serving scheduler (`NativeDataflowServing`, `DataflowServingScheduler`).
- **MoE Execution Graph & Communication Modeling (`astra-sim-alibabacloud/astra-sim/workload/Moe*`, `scripts/hbf/moe/`, `aicb/`)**:
  - Explicit MoE execution graph scheduling, communication profiling, hierarchical EP/TP collective modeling, and Prefill-Decode (PD) disaggregated dataflow composition.
- **Network Backend & Collective Extensions (`ns-3-alibabacloud/`, `SimCCL/`)**:
  - Wormhole steady-state fast-forward kernel, on-demand switch PFC table allocation, memoized TypeId lookup, sub-nanosecond `txTime` / QP pacing remainder accumulator, and `GetBytesLeft() == 0` completion fix.
  - B200 NVLS collective support, standalone EP-group parser hardening, and `TP=1` mock group synthesis in SimCCL.
