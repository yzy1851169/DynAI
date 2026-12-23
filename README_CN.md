<p align="left">
  <a href="README.md">English</a> &nbsp;|&nbsp; 中文
</p>

# DynAI

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.2.0-blue.svg)](CHANGELOG.md)
[![Upstream](https://img.shields.io/badge/built%20on-aliyun%2FSimAI-orange.svg)](https://github.com/aliyun/SimAI)

**DynAI** 是一个面向**动态大模型训练与推理服务**的开源高保真全栈仿真平台，统一建模**异构多级存储层次（HBM + HBF + 主机 DRAM）**、**算子级 4-D DataFlow 执行**、**MoE 通信执行图**以及**分组级集群网络（ns-3 / NVLink / RDMA）**。

> **上游来源与单仓形态说明**：DynAI 是基于 [阿里云 SimAI](https://github.com/aliyun/SimAI)（基线 `a57d765`）独立演进的开源研究项目。所有必需的上游组件（`ns-3-alibabacloud`、`SimCCL`、`aicb`、`astra-sim-alibabacloud`、`vidur-alibabacloud`）均已直接内联至本单仓——**克隆后无需执行 `git submodule update`**。完整版权归属与版本记录见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) 与 [CHANGELOG.md](./CHANGELOG.md)。

---

## 核心能力

### 1. HBF 与多级存储层次建模
- **高带宽闪存（HBF）子系统**（`astra-sim-alibabacloud/astra-sim/system/hbf/`）：精细建模 `HBFNandArray`（每 bank Sense 引擎与 LRU 页缓存）、`HBFHostInterface`（按通道带宽日历）、`HBFController`、`HBFMocsQueue` 及节点级 `NodeHBFPool`。
- **Stack 切分与 HBM 容量账本 v2**（`scripts/hbf/engine/capacity_ledger.py`、`scripts/hbf/configs/gpu_stack_skus.json`）：统一核算 `HBM_ONLY`、`HBM_HBF_HYBRID`、`HBF_ONLY` 模式下常驻权重、KV Cache、staging 与激活值的单卡 HBM 预算。
- **校准 HBM 与主机 DRAM 层**（`astra-sim-alibabacloud/astra-sim/system/memory/`）：提供 `HbmCalibratedModel`、`HbmController`、`CpuDramTier`、`GPUWeightCache`、`MemoryRouter` 及依赖驱动的 `PrefetchScheduler`。

### 2. 4-D DataFlow 与算子级执行
- **Schema-v1 DataFlow 清单**（[`docs/CN/configuration/dataflow-schema.md`](./docs/CN/configuration/dataflow-schema.md)）：显式描述算子级张量输入、权威驻留层、可缓存性、分块权重流式加载以及算子内计算/访存重叠（`SIMAI_OP_OVERLAP_ALPHA`）。
- **双分支契约与 Fail-Closed 门禁**（`scripts/hbf/engine/branch_gate.py`）：严格隔离高保真主路径 `dataflow`（schema-v1 `dataflow_dir` + ns-3 `MTU=1024` 捕获或离线 `dataflow_replay`）与冻结兼容入口 `legacy`，杜绝静默回退。
- **4-D 动态性与异构规划**（`scripts/hbf/engine/four_d_input.py`、`heterogeneous_dataflow.py`、`dynamic_trace_provider.py`、`workload_registry.py`）：支持多维动态负载输入、异构 rank 计划与统一 trace 摄入管线。

### 3. 原生多请求推理服务与有界前缀 KV 缓存
- **连续批处理与 PD 分离调度**（`scripts/hbf/engine/vllm_cb_scheduler.py`、`pd_disagg_scheduler.py`、`NativeDataflowServing`）：支持 KV 块准入控制、抢占、decode 锚点插值以及 Prefill-Decode（PD）分离资源池调度。
- **前缀感知 KV 账本**（`scripts/hbf/engine/prefix_cache.py::PrefixKVCache`）：实现有界 LRU 共享前缀块缓存，支持块对齐 `prefix_id` / `prefix_keys`、活跃请求固定（pinning）、淘汰驱逐，并分别统计请求命中、实际命中与重算 token。
- **统一稀疏注意力页契约**：`page_tokens` 粒度单一来源约束，并强制隔离共享前缀页与私有后缀页命名空间。

### 4. MoE 执行图与网络后端增强
- **显式 MoE 执行图**（`astra-sim-alibabacloud/astra-sim/workload/Moe*`、`scripts/hbf/moe/`、`aicb/`）：支持层级 EP/TP 集合通信图调度、GEMM/通信画像、PD 分离 MoE 组合以及 `aicb` 显式 EP 训练负载生成。
- **ns-3 与 SimCCL 增强**（`ns-3-alibabacloud/`、`SimCCL/`）：Wormhole 稳态快进内核、交换机 PFC 表按需分配、`TypeId` 查找缓存、亚纳秒 `txTime` / QP pacing 余数累加器、B200 NVLink 无损 headroom 配置、B200 NVLS 集合通信支持及 `TP=1` 单卡组合成。

---

## 目录结构

| 路径 | 说明 |
|---|---|
| `astra-sim-alibabacloud/` | C++ 仿真核心引擎，包含 DynAI HBF/HBM 存储、DataFlow 运行时、MoE 调度器与原生 Serving 扩展 |
| `scripts/hbf/` | 模块化 Python/C++ 工具链：4-D DataFlow、前缀缓存、推理调度器、MoE 图构建、微基准与单元测试（[`scripts/hbf/README.md`](./scripts/hbf/README.md)） |
| `ns-3-alibabacloud/` | 内联 ns-3 RDMA/NVLink 分组级网络后端（含 Wormhole、PFC 与 B200 增强） |
| `SimCCL/` | 内联集合通信库（基于 NCCL v2.30，含 B200 NVLS 与独立分析工具） |
| `aicb/` | 内联 AI 通信基准负载生成器（含显式 EP 集合通信支持） |
| `vidur-alibabacloud/` | 内联推理请求调度组件与测试 |
| `docs/` | DynAI 配置指南（HBF、DataFlow schema、MoE、环境变量）与上游 SimAI 基础教程 |
| `scripts/build.sh` | 统一构建脚本，支持 `ns3`、`analytical`、`phy` 目标 |

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/yzy1851169/DynAI.git
cd DynAI
```

*（所有组件已直接内联，无需运行 `git submodule update`。）*

### 2. 编译构建

完整环境依赖（Linux、GCC 9.4+、CMake 3.14+、Python 3.10+、不可安装 `ninja`）见 [安装指南](./docs/CN/getting_started/installation.md)。

```bash
# 编译全栈 ns-3 仿真器 -> bin/SimAI_simulator
./scripts/build.sh -c ns3

# 编译快速解析仿真器 -> bin/SimAI_analytical
./scripts/build.sh -c analytical

# （可选）编译 C++ DataFlow 回放 Python 扩展
bash scripts/hbf/cpp/build_dataflow_replay_cpp.sh

# （可选）编译独立 SimCCL 分析工具
cd SimCCL/standalone && bash build.sh v2.30 && cd ../..
```

### 3. 运行验证

```bash
# 运行核心 Python 单元测试
pytest scripts/hbf/tests/ -q

# 运行单节点 8 GPU ns-3 冒烟测试
python3 ./astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py \
  --ro -g 8 -gt H20 -bw 200Gbps -nvbw 2400Gbps

./bin/SimAI_simulator -t 8 \
  -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf
```

---

## 文档索引

### DynAI 核心文档
- [安装指南](./docs/CN/getting_started/installation.md)（[English](./docs/getting_started/installation.md)）
- [HBF 读路径与容量账本模型](./docs/configuration/hbf-model.md)
- [算子级 DataFlow Schema（v1）、前缀缓存与稀疏页契约](./docs/CN/configuration/dataflow-schema.md)（[English](./docs/configuration/dataflow-schema.md)）
- [MoE 执行图与通信建模](./docs/configuration/moe-communication.md)
- [环境变量参考](./docs/configuration/env-variables.md)
- [编译选项说明](./docs/configuration/build-options.md)
- [Python/C++ 工具链说明（`scripts/hbf`）](./scripts/hbf/README.md)

### 上游 SimAI 基础参考文档
- [快速入门（上游 SimAI 基线）](./docs/getting_started/quickstart.md)
- [SimAI 端到端教程](./docs/CN/Tutorial.md)（[English](./docs/Tutorial.md)）
- 组件说明：[`aicb/README.md`](./aicb/README.md)、[`SimCCL/README.md`](./SimCCL/README.md)、[`vidur-alibabacloud/README.md`](./vidur-alibabacloud/README.md)

---

## 论文实验复现

与 DynAI 相关论文配套的可复现实验脚本、基准配置及版本快照索引将在论文公开发布后统一在此提供。

---

## 问题反馈与支持

与 **DynAI** 相关的缺陷报告、功能建议与使用问题，请直接提交至**本仓库的 Issue Tracker**，请勿提交至上游 `aliyun/SimAI` 仓库。

---

## 引用方式

如果在您的研究中使用了 **DynAI**，请引用本仓库（详见 [`CITATION.cff`](./CITATION.cff)，论文 BibTeX 将在发表后补充）：

```bibtex
@software{dynai2026,
  title   = {DynAI: Full-Stack Simulation for Dynamic LLM Training and Serving on Multi-Tier Memory Clusters},
  author  = {{DynAI Maintainers}},
  year    = {2026},
  version = {v0.2.0},
  url     = {https://github.com/yzy1851169/DynAI}
}
```

DynAI 基于 **SimAI**、**ASTRA-sim**、**ns-3**、**NCCL/SimCCL** 与 **Vidur** 构建。如果您的工作使用了底层上游仿真栈，也请考虑一并引用 SimAI 原始论文：

```bibtex
@inproceedings{wang2025simai,
  title     = {SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision},
  author    = {Wang, Xizheng and Li, Qingxu and Xu, Yichi and Lu, Gang and Li, Dan and Chen, Li and Zhou, Heyang and Link, Link and Zhai, Ennan and others},
  booktitle = {22nd USENIX Symposium on Networked Systems Design and Implementation (NSDI '25)},
  year      = {2025}
}
```

---

## 致谢与开源协议

衷心感谢 [Alibaba Cloud SimAI](https://github.com/aliyun/SimAI)、[ASTRA-sim](https://github.com/astra-sim/astra-sim)、[ns-3](https://www.nsnam.org/)、[NVIDIA NCCL](https://github.com/NVIDIA/nccl) 与 [Microsoft Vidur](https://github.com/microsoft/vidur) 的作者及社区贡献者。

DynAI 基于 [MIT License](./LICENSE) 开源。所有上游许可证、版权声明与归属信息均保留在各自目录中，并汇总于 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
