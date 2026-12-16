# HBF 读路径模型（HBF Modeling Spec v1.0）

本文描述 SimAI 的 HBF（High Bandwidth Flash）读路径建模口径。模型实现位于
`astra-sim-alibabacloud/astra-sim/system/hbf/`，契约来源为本地保留的
`docs/CN/HBF_Modeling_Spec_v1.0.md`（不入库）。**v1.0 起不再兼容旧配置键与旧统计列**。

## 1. 资源边界

读路径被拆成彼此独立的资源，任何一条都不能被另一条的余量“借走”：

| 资源 | 实现 | 约束 |
|---|---|---|
| NAND Sense | `HBFNandArray` | 每 bank 一个 Sense 引擎，同 bank 严格串行 |
| Host Interface | `HBFHostInterface` | 每个 Host Channel 独立带宽日历，互不借带宽 |
| 内部填充（可选） | `HBFController::internal_fill_` | 仅当配置 `internal_fill_bandwidth_Bps` 时建模 |
| GPU 侧链路（可选） | `HBFController::link_calendars_` | 仅当配置 `gpu_to_hbf_link_bandwidth_Bps` 时建模，不做任何自动推导 |
| MOCS 准入 | `HBFMocsQueue` | 未完成命令数上限，不是带宽 |

Sense 时间线：

```text
sense_start          = max(request_ready, bank_sense_available)
fill_done            = sense_start + nand_sense_service_time
bank_sense_available = sense_start + same_bank_sense_interval
```

16 通道 × 16 bank、4 KiB 页、4 µs Sense 时，NAND 峰值 =
`256 × 4096 B / 4 µs = 262.1 GB/s`。这是**推导值**，不是 OCP 常数；它与 Kioxia XL-Flash 在 16 dies 下公布的 262 GB/s 逐位吻合，因此作为仓库默认。Host Interface 的 1.536 TB/s 也不再被当作介质带宽使用。

## 2. 请求归一化与页缓存

- 一条 host command = 权重清单中的一个 block（burst 计 1 条命令）。
- `host_read_bytes` 按 64 B 传输单元向上取整；`nand_sensed_bytes` 只统计真正发起
  Sense 的整页（4 KiB）。
- 页 → 通道/银行使用 spec 的公共映射：`channel = page % host_channels`，
  `bank = (page / host_channels) % banks_per_channel`。
- 每个 bank 维护 `cache_buffers_per_bank`（默认 2）个页条目，替换策略固定 LRU。
- 命中：不发起 Sense、不推进 bank 日历，但仍占用 Host Interface 带宽。
- 命中但 fill 未完成：等待该 fill（同一页合并），计 `pending_fill_waits`，不视为命中。
- 一条命令内对同一 bank 的多页访问按页号升序调度，命令结束时一次性提交缓存状态；
  大请求使用周期分解做 O(ranges + banks) 的精确区间记账，结果与逐页实现逐字段一致
  （由 `scripts/hbf/hbf_microbench.cc` 的 200 组随机等价性用例保证）。

## 2.5 Stack 维度与 HBM/HBF 配比

自 `spec-v1.1-stack` 起，HBF 设备数不再折叠为 1：

- 一张 GPU 有 `N` 个 HBM stack 位，其中 `h` 个保持 HBM、`b = N - h` 个换成 HBF stack。
  权威表为 `scripts/hbf/configs/gpu_stack_skus.json`（来源 `nvidia_gpu_hbm_stack_specs.md`），
  单栈容量/带宽为派生值，逐字段标注 `OFFICIAL` / `SECONDARY_SOURCE` / `DERIVED` / `ESTIMATED`。
- 节点级派生：`stacks_per_node = gpus_per_node × b`，
  容量 = `stacks_per_node × capacity_per_stack_bytes`，
  `host_channels = stacks_per_node × channels_per_stack`，
  `host_interface_read_bandwidth_Bps = stacks_per_node × 单栈接口带宽`
  （Grade 2 为 1.536 TB/s/stack）。NAND 峰值随 node 通道数线性放大。
  显式写 `stacks_per_node 0` 只在 `HBM_ONLY` 下允许，并归一化为 1 个惰性 device；
  其它模式写 0 直接报错。
- HBM 侧由同一张表派生：容量 = `h × 单栈容量 × 可用比例`，带宽 = `h × 单栈带宽`。
  `HBM_ONLY` 用 `h=N`；`HYBRID` 默认 `h=N-1, b=1`；`HBF_ONLY` 默认 `h=2`
  （KV/staging 必须落在 HBM，`h=0` 直接拒绝）。
- 禁用规则：`stacks_per_gpu == 0` 的 SKU（如 A40，GDDR6）不具备栈位，任何 stack 配置
  在 Python 生成器与 vidur 侧都直接报错。H20 141GB 的 6 × 24 GB HBM3e / 4.0 TB/s 为
  `ESTIMATED` 估算布局；H20 96GB 为 `SECONDARY_SOURCE`。
- 建模边界：stack 数通过容量、通道数与带宽进入模型；页到 stack 的地址隔离与
  GPU↔stack 亲和性本期不强制（对称交错下与逐栈映射聚合等价），node 内多 GPU 仍共享
  一个 HBF 池。
- 版本隔离：只在同一模型版本内比较结果。旧 `spec-v1.0` 的 resolved 配置已停用。
  核心矩阵默认输出到 `results/hbf/runs/core_matrix/<sku>_hbm<h>_hbf<b>/<run_id>/<phase>`。
  `--flat-runs` 省略 stack 配比分组。
- 决定某个配比"能不能跑"的每卡 HBM 预算是一份独立账本（权重 / KV / staging /
  activation），见 2.6。

## 2.6 HBM 容量账本（capacity model v2）

`scripts/hbf/capacity_ledger.py` 是每卡 HBM 预算的唯一权威。预检、resolved 配置、
核心矩阵清单与 C++ 运行期读的是同一组五个声明量，因此一行清单不可能与它自己的配置
不一致：

```
budget   = hbm_capacity_bytes_per_gpu - reserve_bytes_per_gpu
resident = hbm_resident_weight_bytes + kv_bytes + staging_bytes + activation_bytes
verdict  = resident <= budget        （余量 < 预算的 10% 时记为 FEASIBLE_TIGHT）
```

- `hbm_resident_weight_bytes` 是唯一随模式变化的项：`HBM_ONLY` 计该 rank 全量权重，
  `HBM_HBF_HYBRID` 计权重缓存，`HBF_ONLY` 计 0。该判定只在 Python 侧做一次，
  运行期不再重新推导，也就不会重复计费。其余三项默认 0，这是合法声明
  （`HBF_ONLY` 确实不在 HBM 里留权重）；生成器始终写全五项。
- `staging_bytes_per_gpu`（非 `HBM_ONLY` 为 4 GiB）与 `activation_bytes_per_gpu`
  过去藏在 reserve 里，现在单独计价，因此
  `hbm_cache_capacity_bytes_per_gpu` 从 `(capacity - kv - reserve) × 0.25` 变为
  `max(0, budget - kv - staging - activation) × 0.25`。在 `h20_96g` 上混合缓存因此
  收缩 6%（b1）到 15%（b64），**HYBRID 的时间结果随之改变，v1 与 v2 口径不可混算**。
- `activation_bytes_per_gpu = batch × prompt_tokens × peak_tensor_elems × dtype_bytes
  × ACTIVATION_BUFFERS_IN_FLIGHT`。`peak_tensor_elems` 对 dense 取
  `max(intermediate, hidden)`，对 MoE 取 `max(hidden × top_k / ep, moe_intermediate)`；
  在飞缓冲数默认 2，是唯一的可调开关（`--activation-buffers`）。
- 不做分块 prefill 假设，即按整个 batch 物化，因此 `HBF_ONLY`（h=2，32 GB）的 b64
  组合不再成立：`A1_B1`/`A2`/`A3` × {dense, moe} 记为 `CAPACITY_INFEASIBLE`。
  余量不足 10% 的行记为 `FEASIBLE_TIGHT`，仍然会跑。
- 运行期：`HBFTypes::ComputeHbmLedger` 在加载期重算同一份账本。超预算或余量 < 10%
  时在 stderr 打印一行 `[HBM] WARNING`，并向 `hbf_stats.csv` 同目录的
  `capacity_ledger.csv` 写入每 rank 一行（`SIMAI_CAPACITY_STATS` 可覆盖路径）。
  账本**从不**让运行失败：KV 与 activation 是估计量，且 `hbf_stats.csv` 保持 52 列契约。
- `run_core_matrix.py` 默认跳过 `CAPACITY_INFEASIBLE` 行，`--allow-infeasible`
  可恢复旧行为。

## 3. 配置键（canonical）

配置文件为 `key value` 逗号/等号亦可分隔的纯文本；未知键（含任何旧键）直接报错并提示替代键。
带宽单位为 **bytes/second**（可写 `96GB/s`），时间后缀 `_us` 会换算成 ns。

| 键 | 默认 | 说明 |
|---|---|---|
| `mode` | DISABLED | `HBM_ONLY` / `HBF_ONLY` / `HBM_HBF_HYBRID` |
| `stacks_per_node` | 1 | 节点级 HBF 设备（stack）数，必须 ≥ 1；`HBM_ONLY` 写 1 个惰性块 |
| `channels_per_stack` | host_channels / stacks | 每 stack 的 Host Channel 数（Grade 1=8，Grade 2/3=16）；× stacks 必须等于 `host_channels` |
| `capacity_per_stack_bytes` | 必填 | 超过 512 GiB 时按多设备等效容量标注 |
| `speed_grade` | 2 | OCP 档位，仅校验/记录 |
| `host_channels` | 16 | Grade 2 参考 |
| `host_channel_read_bandwidth_Bps` | interface/channels | 与总带宽必须自洽，否则报错 |
| `host_interface_read_bandwidth_Bps` | 1.536e12 | OCP Grade 2 峰值 |
| `page_size_bytes` | 4096 | 必须是 64 的倍数 |
| `banks_per_channel` | 16 | |
| `nand_sense_service_time_us` | 4.0 | 页读时间；锚定 Kioxia XL-Flash 实测（16 dies → 262 GB/s，恰为 `16 ch × 16 banks × 4 KiB ÷ 4 µs`）。OCP 不公布数值；旧的 2.0 默认值无出处 |
| `same_bank_sense_interval_us` | = service | 假设值 |
| `cache_buffers_per_bank` | 2 | 缓存容量，不提供并发 |
| `cache_buffer_size_bytes` | = page size | 不等则报错 |
| `cache_hit_latency_ns` | 0 | |
| `cache_replacement_policy` | `lru` | 仅 lru |
| `mocs_supported_encoding` / `mocs_selected_encoding` | null | `0x0,0x7..0xD`，selected ≤ supported |
| `max_outstanding_commands` | `unbounded` | 整数或 unbounded；不能与 encoding 同时给 |
| `internal_fill_bandwidth_Bps` | 0 | 0 = 不建模 |
| `gpu_to_hbf_link_bandwidth_Bps` | 0 | 0 = 不建模（默认，Host Interface 已覆盖该链路） |
| `write_bandwidth_Bps` / `write_latency_ns` | 8e9 / 50000 | 写路径为项目场景，不在 spec 范围 |
| `hbm_cache_capacity_bytes_per_gpu` / `staging_bytes_per_gpu` | 0 | 项目自有 HBM 账本 |
| `hbm_capacity_bytes_per_gpu` / `reserve_bytes_per_gpu` / `hbm_resident_weight_bytes_per_gpu` / `kv_bytes_per_gpu` / `activation_bytes_per_gpu` | 0 | HBM 容量账本 v2（见 2.6）；capacity 与 reserve 同时存在时启用 |
| `weight_manifest_dir` / `stats_csv` | — | 权重清单与统计输出路径 |

**已被删除的旧键**（出现即报错）：`read_bandwidth_bytes_per_ns`、`read_latency_ns`、
`read_latency_us`、`channels_per_node`、`page_bytes`、`capacity_per_node`、
`capacity_per_node_bytes`、`page_buffers_per_bank`、`mocs_credits`、
`link_bandwidth_bytes_per_ns_per_gpu`、`write_bandwidth_bytes_per_ns`、
`hbm_cache_capacity_per_gpu`。

迁移示例：

```text
read_bandwidth_bytes_per_ns 1500      -> host_interface_read_bandwidth_Bps 1536000000000
read_latency_ns 2000                  -> nand_sense_service_time_us 2.0
channels_per_node 16                  -> host_channels 16
page_bytes 4096                       -> page_size_bytes 4096
capacity_per_node 8TB                 -> capacity_per_stack_bytes 8TB
page_buffers_per_bank 2               -> cache_buffers_per_bank 2
mocs_credits 0                        -> max_outstanding_commands unbounded
link_bandwidth_bytes_per_ns_per_gpu X -> gpu_to_hbf_link_bandwidth_Bps X*1e9（或省略）
```

## 3.5 CPU 溢出层（项目扩展，不属于 spec v1.0）

装不进单卡 HBF 的权重可以落到 host DRAM。该层与 HBF 共享同一条 Sys 事件时间线，
是仿真里的一等资源，而不是生成器对 op 时长的闭式改写。

**两条独立资源，绝不合并成一条聚合带宽：**

- per-rank CPU↔GPU 链路日历（`cpu_link_read_bandwidth_Bps`），每张卡各自一份；
- per-node DRAM 日历（`cpu_tier_read_bandwidth_Bps`），节点内所有卡共享。

单块完成时刻 = `max(链路完成, DRAM 完成) + cpu_link_latency_ns`；compute 被 gate 到该时刻，
与 HBF miss 的语义一致——两条路径都是"等权重到位再算"。

| 配置键 | 语义 | scope | 默认 |
|---|---|---|---|
| `cpu_tier_capacity_bytes_per_node` | host DRAM 可容纳的溢出权重上限；`unlimited` 关闭该检查 | node | `unlimited` |
| `cpu_tier_read_bandwidth_Bps` | 节点聚合 DRAM 读带宽 | node | 不设置 |
| `cpu_link_read_bandwidth_Bps` | 每卡 CPU↔GPU 链路读带宽 | rank | 不设置 |
| `cpu_link_latency_ns` | 链路固定延迟 | rank | 0 |
| `cpu_overflow_policy` | 放置策略，仅接受 `hbf_first` | global | `hbf_first` |
| `cpu_tier_stats_csv` | CPU 层统计输出（`SIMAI_CPU_TIER_STATS` 可覆盖） | global | 空 |

容量、DRAM 带宽、链路带宽三者必须同时配置；只写其中一部分会在加载期被拒。容量本身可以写
`unlimited`（溢出研究的默认，因为这里变的是带宽而不是"host 到底有多少内存"），也可以写
明确字节数——当问题正是"装不装得下"时用后者。若 manifest 把某个块标成 `tier cpu` 而该层
未配置，运行直接中止，绝不"免费"服务该块。

**放置**：manifest 每行可选 `tier cpu`（缺省 `hbf`）。切分由生成器按每卡容量算好并写进
manifest，仿真器只读不算，因此一次运行可仅凭 manifest 复现。未知 tier 取值报错。

**门禁**：`f = cpu_bytes / total_weight_bytes`，`f* = cpu_link_read_bandwidth_Bps /
每卡 HBF 带宽`。超过 `f*` 后整卡时延由 host 链路决定而非 HBF（PCIe Gen5 x16 + 4 个 HBF
栈位时 `f* ≈ 3.05%`）。`run_single_card.py` 为每个 run 记录这两个值，并提供
`--fail-on-cpu-overflow` 以便强制留在 HBF 主导区间。

**统计**：独立 `cpu_tier_stats.csv`，从而保持 `hbf_stats.csv` 的 52 列契约不变。该文件有
node 行与 rank 行两类：

- node 行：`cpu_read_bytes`、`link_busy_ns`、`dram_busy_ns`、`link_utilization`、
  `dram_utilization`、`link_wait_ns`、`dram_wait_ns`、`capacity_bytes`、`resident_bytes`、
  `elapsed_ns`、`read_latency_p50_ns`、`read_latency_p99_ns`（延迟与 HBF 列同用确定性采样器）；
- rank 行：每卡 `cpu_read_bytes`、`link_busy_ns`、`link_wait_ns` 与本卡 `resident_bytes`
  （该卡真正溢出到 host 的字节），节点级介质列留 0，与 `hbf_stats.csv` 的 node/rank 分工一致。每节点 8 卡时链路先饱和（8 × 64 GB/s < 约 717 GB/s DRAM），因此
`link_utilization > dram_utilization` 是预期结果；反过来通常说明配置或日历接错了。

没有 eviction 列：该层直接读 DRAM、不做缓存，唯一与驻留相关的量是 `resident_bytes`（溢出字节）。

**不建模**：NUMA 域、DDR5 读写不对称、CPU 末级缓存、PCIe 协议细节（TLP/credit/retry）、
写路径，以及 dataflow 路径的 `home cpu`（仍以 `CpuDramTier/RemoteTier unsupported`
fail-closed）。

## 4. 统计输出

`stats_csv` 为 v2 schema，`model_version` 固定写 `spec-v1.1-stack`，`row_type` 取
`node` / `channel` / `rank`。节点行每行 52 列，关键口径：

- 两路利用率**分开报告**：`host_interface_utilization`（Σ通道 busy / (通道数 × 窗口)）
  与 `nand_sense_utilization`（Σbank Sense busy / (bank 数 × 窗口)），窗口即 `elapsed_ns`。
- 字节守恒：`host_read_bytes`（返回给 host 的载荷）与 `nand_sensed_bytes`（整页 Sense）
  分别累计，`media_amplification = nand_sensed_bytes / host_read_bytes`。
- 命中率：`cache_hit_commands` / `cache_miss_commands` / `cache_hit_rate_commands`
  以及 `cache_hit_bytes` / `cache_miss_requested_bytes` / `cache_hit_rate_bytes`。
  fill 未完成（pending）的命令计入 miss 侧。
- 延迟：`bank_queue_wait_*` 与 `read_latency_*` 给出 mean/p50/p99；采样上限 256k，
  超出后使用固定种子的蓄水池采样，保证同配置多次运行逐字节一致。
- MOCS：`mocs_mode`、`mocs_peak_outstanding`、`mocs_mean_outstanding`、`mocs_stall_ns`。
- `channel` 行给出 `channel_read_bytes` / `channel_busy_ns` / `channel_utilization`。
- `rank` 行保留项目侧计数：`weight_wait_ns`、prefetch 命中情况、HBM 缓存填充/驱逐字节。

`aggregate_read_utilization` 列已删除，脚本若仍按旧列名读取会立刻 KeyError，这是刻意行为。

## 5. 一致性测试

`scripts/hbf/run_microbenchmarks.sh` 会编译并运行 `hbf_microbench`，覆盖 spec §9 的
10 项逻辑测试（重复页命中、双页驻留、第三页驱逐、同 bank 串行、跨 bank 并行、
通道独立、命中不推进 calendar、pending fill、MOCS 上限、字节守恒），并额外包含：

- 区间记账与逐页参考实现在 200 组随机输入上的逐字段等价性（含 `PageReady`）；
- 旧键拒绝、MOCS 编码越界、`0x0 = 1` 等配置负例；
- 统计 CSV 的列名、行类型与“每通道字节之和 = host_read_bytes”自检。

## 6. 与算子级数据流的关系

HBF 在 dataflow schema v1 中只是 `kind=hbf` 的一个 tier：权重 tensor 声明
`home hbf, cacheable 1`，HBM 通过 `GPUWeightCache` 充当其 cache。算子级清单把
“何时读、读多少、能否预取”从层粒度细化到算子，但不改变本文件的四类资源模型：

- 单块完成时刻仍是 `max(准入, NAND, Host Interface, 可选链路/填充)`；
- dataflow 不引入新的聚合带宽；
- HBF 配置（`SIMAI_HBF_CONFIG`）与 `hbf_stats.csv` 口径不变。

两个与 HBM 相关的开关在 dataflow 文档中定义：`SIMAI_ACTIVATION_BLOCKING` 与
`SIMAI_HBM_FILL_BILLING`。格式与运行时语义见
[dataflow-schema.md](dataflow-schema.md)。
