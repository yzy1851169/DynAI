# SimAI 环境变量参考

> [English Version](../../configuration/env-variables.md)

## 仿真环境变量

以下变量控制 `SimAI_simulator`（ns3 模式）的行为。

| 变量 | 默认值 | 单位 | 作用域 | 说明 |
|---|---|---|---|---|
| `AS_SEND_LAT` | 未设置（使用表查询） | **纳秒 (ns)** | entry.h（ns3 前端） | 覆盖每个 flow 的发送延迟。最高优先级——覆盖所有 send_lat_table 查询。 |
| `AS_NVLS_ENABLE` | `0` | - | MockNcclGroup.cc | 启用 NVLS 算法用于 AllReduce（H20/H100/H800/B200） |
| `AS_NVLSTREE_ENABLE` | `0` | - | MockNcclGroup.cc | 启用 NVLS Tree 算法 |
| `AS_PXN_ENABLE` | `0` | - | MockNcclGroup.cc | 启用 PXN 跨节点代理 |
| `AS_LOG_LEVEL` | `INFO` | - | 系统全局 | 日志级别：`DEBUG`、`INFO`、`WARNING`、`ERROR` |
| `SIMAI_ACTIVATION_BLOCKING` | `0` | - | MemoryRouter.cc | 让 activation 读取阻塞算子而非与计算并行（保守上界） |
| `SIMAI_OP_OVERLAP_ALPHA` | `0` | - | MemoryRouter.cc | 算子 `compute_ns` 中允许在最后一个输入就绪前开始的比例：`0` 为串行门控，`1` 表示按输入节奏把等待藏进 compute。资源日历、字节与计数器不变，只移动 compute 的开始时刻 |
| `SIMAI_HBM_FILL_BILLING` | `0` | - | MemoryRouter.cc | 把 HBF→HBM 的 fill 字节计入 HBM 写日历 |
| `SIMAI_HBM_WEIGHT_BILLING` | `1` | - | MemoryRouter.cc | `HBM_ONLY` 下把常驻权重的读取计入 HBM 读日历并以此门控算子。设 `0` 可复现"常驻权重零成本"的旧行为 |
| `SIMAI_DATAFLOW_PREFETCH` | `1` | - | MemoryRouter.cc | 按依赖预取下一个算子的 HBF 权重 |
| `SIMAI_PREFETCH_LEAD_RATIO` | `0.5` | - | PrefetchScheduler.cc | 预取可领先消费者窗口的比例 |
| `SIMAI_DATAFLOW_STATS` | 未设置 | 路径 | MemoryRouter.cc | 每 rank 的 dataflow 记账 CSV |

### HBM 权重读计费说明

`HBM_ONLY` 下权重全部常驻，此前这让算子读取权重变成零成本：路由器记一次
hit 就跳过。而 b=1 的 decode step 恰恰受限于把激活的专家权重从 HBM 流出，
因此该开关把 `tensor.bytes` 记到每 rank 的 HBM 读日历，并据此门控算子。
在 `A1_B1/moe/HBM_ONLY/b1/uniform decode`（TP2/EP4；per-step 与 pass 数无关，
A/B 用的是 512 步 workload 的 8 步副本）实测：
**1.54 ms/step → 4.10 ms/step**，与生成器侧独立的 roofline 估算
（4.01 ms/step）在 2.5% 内一致。

### AS_SEND_LAT 详细说明

**单位：纳秒 (ns)**。send_lat_table 默认值范围为 6000 到 22000 ns，取决于算法、协议和链路类型。

| 示例值 | 含义 |
|---|---|
| 未设置 | 使用 send_lat_table[algo][proto]（Ring+LL+NVLINK=7200ns，PAT+Simple+NET=22000ns 等） |
| `AS_SEND_LAT=6` | 6 ns — 实际上等于禁用发送延迟（用于快速测试） |
| `AS_SEND_LAT=7200` | 7200 ns = 7.2 μs — 匹配 Ring+LL+NVLINK 表值 |
| `AS_SEND_LAT=22000` | 22000 ns = 22 μs — 匹配 PAT+Simple+NET 表值 |

> **警告**：部分旧文档（Tutorial.md）将 AS_SEND_LAT 描述为“单位 μs，默认 6”。这是不准确的。实际单位为**纳秒**，已通过代码分析和实验验证确认。

#### 快速命令

```bash
# 前置
cd SimAI/ && ./scripts/build.sh -c ns3
python3 ./astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py --ro -g 8 -gt H20 -bw 200Gbps -nvbw 2400Gbps

# 基线（使用 send_lat_table）
./bin/SimAI_simulator -t 8 -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf

# 覆盖发送延迟（7200ns = Ring+LL+NVLINK 表值）
AS_SEND_LAT=7200 ./bin/SimAI_simulator -t 8 \
  -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf
```

完整 A/B 实验指南请见 [快速入门](../getting_started/quickstart.md#5-验证-as_send_lat-效果ab-实验)。

## SimCCL 集成变量

SimCCL（集合通信建模层）有其自身的环境变量。详见：
- [SimCCL 环境变量](../../../SimCCL/docs/CN/configuration/env-variables.md) — Standalone 变量
- [SimCCL 集成指南](../../../SimCCL/docs/CN/integration/integration-with-simai.md) — 跨模块变量

## 与 send_lat_table 的关系

`entry.h` 中的 `send_lat_table` 为每个（算法、协议、链路类型）组合提供发送延迟值。当未设置 `AS_SEND_LAT` 时，每个 flow 使用与其算法和协议匹配的表值。设置后，所有 flow 统一使用覆盖值。

表机制的详细分析请参见 [send-lat-analysis.md](send-lat-analysis.md)。

---

> 最后编辑：2026-06-25
