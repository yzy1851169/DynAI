# 算子级数据流 schema（dataflow schema v1）

> [English version](../../configuration/dataflow-schema.md)

本文件描述 `dataflow_dir` 旁路清单的格式与语义。它与 workload 主格式解耦：workload 仍只描述算子时长、通信类型与字节，dataflow 清单额外描述“算子需要哪些数据、数据的权威副本在哪、能不能缓存”。

## 1. 目的与边界

解决的问题：

- HBF 权重加载从“每层一次”细化到“每个算子自己的输入”。
- HBM 不再只是容量账本：activation/KV 读取计入 HBM 带宽日历；HBF→HBM fill 的写带宽可开关。
- 为依赖驱动预取提供 DAG 与数据对象，而不是依赖层号。
- 保留未来 NUMA 扩展位（`domain` / `link`），但 v1 只支持单 domain。

v1 不包含：CPU DRAM / 远端 tier 的实际日历、dirty 写回、算子内部张量切分、跨 domain 路由。

## 2. 文件布局

workload header 增加可选字段：

```text
dataflow_dir: /abs/path/to/dataflow/<run_id>/<phase>
```

目录结构：

```text
<dataflow_dir>/
  memory_topology.txt
  rank_0/tensor_table.txt
  rank_0/op_table.txt
  rank_1/...
```

`memory_topology.txt` 由同一 run 的所有 rank 共享；`rank_<r>` 由该 rank 的 C++ 进程按 `generator->id` 读取。自 `spec-v1.1-stack` 起，HBM/HBF 容量与带宽随 stack split 变化，因此每个 memory mode 使用独立的 dataflow 目录与 workload 副本。没有 `dataflow_dir` 字段时，运行期只能显式走冻结的 `legacy` 分支；`dataflow` 分支缺少 schema v1 资产会直接 fail-closed，不静默回落。

## 3. tensor_table.txt

```text
schema_version 1
tensor <id> bytes <n> home <tier_id> cacheable <0|1> lifetime <persistent|request|op> producer <op_index|-1> [chunk <i> <n>]
```

| 字段 | 语义 |
|---|---|
| `bytes` | 生成期展开的整数，运行期不解析表达式 |
| `home` | 权威副本所在 tier；可以是 cache tier（activation/KV 的 home 就是 hbm） |
| `cacheable` | 1 表示允许上层 cache 持有副本；此时 `home` 必须是非 cache tier |
| `lifetime` | `persistent`（权重）、`request`（KV）、`op`（activation） |
| `producer` | 产生该 tensor 的 op 在 op_table 中的下标，`-1` 表示外部输入 |
| `chunk` | 可选。该 tensor 是 `id` 所指权重块的第 `i` 片（共 `n` 片）；缺省表示整块。各片按页对齐，字节数之和等于块字节 |

约定：

- 权重：`home hbf, cacheable 1, lifetime persistent`。
- KV：`home hbm, cacheable 0, lifetime request`。
- activation：`home hbm, cacheable 0, lifetime op`。

## 4. op_table.txt

```text
schema_version 1
op <op_id> layer <l> compute_ns <n> inputs <t1,t2> outputs <t3> deps <op_a,op_b>
```

- `op_id` 必须与 workload 第一列一致。
- `compute_ns` 记录纯 compute roofline 的结果，用于审计；运行期以 workload 行为准。
  行内的值取决于 workload 树而不是运行期开关：`workloads/core*/` 的行已折入权重/KV
  读取（compute profile 的 `step`），`workloads/core_df*/` 的行是纯计算，字节由
  dataflow 清单计费。
- `inputs` / `outputs` 用逗号分隔；空集合写 `-`。
- `deps` 是直接前驱 op；入口 op 写 `-`。解析器会拒绝环。

## 5. memory_topology.txt

```text
schema_version 1
tier hbm kind hbm scope per_gpu domain 0 capacity_bytes <n> bandwidth_Bps <n> latency_ns 0 cache 1
tier hbf kind hbf scope shared  domain 0 capacity_bytes <n> bandwidth_Bps <n> latency_ns 0 cache 0
link hbf_to_hbm src hbf dst hbm bandwidth_Bps <n> latency_ns 0
```

- `kind` 允许 `hbm|hbf|cpu|remote`；v1 只实现 `hbm` 与 `hbf`。
- `hbm` tier 的 `capacity_bytes` 与 `bandwidth_Bps` 来自 resolved run 的 `stack_model`
  （`h × 单栈容量 × 可用比例` 与 `h × 单栈带宽`），不再使用固定的 96 GiB / 4 TB/s 假设；
  `hbf` tier 的容量与带宽来自同一 run 的 HBF 配置（`stacks_per_node × capacity_per_stack_bytes`
  与 node 级 Host Interface 总带宽）。
- `kind=cpu|remote` 的 tier 会被解析，但任何 tensor 以它作为 `home` 都会报错退出。
- `kind=hbf` 的 tier 只提供元数据；NAND / Host Interface / MOCS 参数仍来自 `SIMAI_HBF_CONFIG` 指向的 HBF 配置。
- `cache 1` 的 tier 可作为其它 tensor 的 cache；当前只有 HBM 是 cache。

## 6. 运行时解析

每个 op 就绪前，`MemoryRouter` 做一次：

1. 遍历 `op.inputs`。
2. `home hbm`：按 HBM 带宽日历推进读时间（见开关）。
3. `home hbf`：把 tensor 映射到 `WeightBlock`，查询 HBM cache；miss 的块合并为一次 HBF 请求。
   带 `chunk` 字段的 tensor 逐片取数，因此每片各自报告就绪时刻。
4. 单个就绪时刻 = `max(所有输入就绪, HBF 介质就绪, 可选 fill 写就绪)`。
5. 未就绪则挂到 `Sys` 事件队列，就绪后唤醒 workload 状态机。
6. 就绪后进入该算子的 compute 倒计时，通信由原有路径发起。

当 `SIMAI_OP_OVERLAP_ALPHA > 0` 时，门控不再等最后一个输入，而是提前：

```text
overlap = alpha * compute_ns                     # compute_ns 取 op_table 行内值
若该 op 公布了 spread（权重已分片）：overlap = min(overlap, last - first)
ready  = max(now, last_ready - overlap)
```

因此当访存时间可被完全覆盖时 `alpha=1` 复现 `max(compute, memory)`；compute 占优时
得到 `first + compute`。资源日历、字节计数与计数器一律不动，只移动 compute 可以开始的
时刻。`alpha=0`（默认）即严格串行门控。

`home` 与 cache 的关系：权重 `home=hbf` 且 `cacheable=1`，HBM 通过现有 `GPUWeightCache` 充当其 cache；activation/KV 直接 `home=hbm`，命中即零跨层传输。

## 7. 开关与统计

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `SIMAI_ACTIVATION_BLOCKING` | 0 | 1 时 activation/KV 读完成才允许 compute 开始；0 时只占带宽不阻塞 |
| `SIMAI_HBM_FILL_BILLING` | 0 | 1 时 HBF→HBM fill 计入 HBM 写带宽，并可能推迟就绪 |
| `SIMAI_DATAFLOW_PREFETCH` | 1 | 0 时关闭算子级预取；仅在 HBM cache 容量 > 0 时生效 |
| `SIMAI_PREFETCH_LEAD_RATIO` | 0.5 | 预取窗口至少为预估传输时间的该倍数，否则跳过 |
| `SIMAI_OP_OVERLAP_ALPHA` | 0 | 算子 `compute_ns` 中可在最后一个输入就绪前开始的比例；0 为串行门控，1 表示按输入节奏把等待藏到 compute 里 |
| `SIMAI_DATAFLOW_STATS` | 未设置 | `dataflow_stats.csv` 输出路径 |

统计列（`dataflow_stats.csv`）：

```text
model_version,row_type,rank,hbm_read_bytes,hbm_write_bytes,hbm_read_busy_ns,
hbm_write_busy_ns,activation_reads,weight_hits,weight_fetches,op_waits,op_wait_ns,
prefetch_issued,prefetch_useful,prefetch_late,prefetch_wasted,
prefetch_issued_bytes,prefetch_useful_bytes,prefetch_late_bytes,
prefetch_wasted_bytes,prefetch_evicted_bytes,prefetch_balance_bytes
```

- `weight_hits`：该 op 的 HBF 输入全部命中 HBM cache。
- `weight_fetches`：至少一个输入需要从 HBF 读取。
- `op_waits` / `op_wait_ns`：本 rank 因输入未就绪而进入等待的次数与总时长；按重叠后的
  就绪时刻记账，故 `SIMAI_OP_OVERLAP_ALPHA > 0` 时会变小，但没有任何字节离开日历。
- `weight_hits` / `weight_fetches` 统计的是算子次数而非分片数：分片跑与整块跑数值相同；
  分片粒度直接看 `hbf_stats.csv`（`cache_miss_commands` 按 N 放大，`host_read_bytes`
  与 `nand_sensed_bytes` 保持不变）。
- `prefetch_useful`：consumer 到来时预取已完成；`prefetch_late`：预取尚未完成。
- `prefetch_wasted` / `prefetch_wasted_bytes`：仿真结束时仍未被消费的预取。
- `prefetch_evicted_bytes`：预取块在消费前被 LRU 驱逐的字节数。
- `prefetch_balance_bytes`：`issued - (useful + late + wasted)`，正常应为 0；
  非 0 时运行期会向 stderr 打印守恒失败信息。

## 8. 不变量

1. 每个 tensor 有且仅有一个 `home`；`cacheable=1` 的 tensor 不能以 cache tier 为 home。
2. `bytes` 必须为正；生成期展开，运行期只读整数。
3. `op_id` 与 workload 行一一对应；dataflow 中缺失的 op 视为无输入门控。
4. `deps` 无环；引用不存在的 op 直接报错。
5. HBF 的完成时刻仍由 `max(准入, NAND, Host Interface, 可选链路/填充)` 决定；dataflow 不引入新的聚合带宽。
6. HBM 带宽只影响资源日历与统计，不重复叠加到 `compute_ns`。
7. 同一块的各 `chunk` 片不共享页，字节之和等于块字节；运行期按 tensor 自身推导页区间，
   不再从父块反推。

## 9. 生成与演练

```bash
# 1) 纯 compute roofline + workload
python3 scripts/hbf/dse/generate_dataflow_4d.py --model-config results/hbf/configs/model_configs/kimi-k3.1-pro.json --model-id kimi_k31 --phase decode --output results/hbf/.tmp/4d_assets

# 2) dataflow 清单 + 带 dataflow_dir 的 workload 副本
python3 scripts/hbf/engine/generate_dataflow.py --sku-suffix _b200

# 2b) 可选：把每个权重块按页对齐切成 N 片（默认只切 decode），使算子可在最后一片到达前
#     启动。N=1 时清单逐字节不变；N>1 会在树名后加 _cN 并在表旁写 chunk_manifest.json
python3 scripts/hbf/engine/generate_dataflow.py --sku-suffix _b200 --weight-chunk-count 8

# 3) 运行（示例：HBF_ONLY，开启统计）
SIMAI_HBF_CONFIG=.../resolved/A1_B1/dense/HBF_ONLY/b1/none.conf \
SIMAI_DATAFLOW_STATS=.../dataflow_stats.csv \
bin/SimAI_simulator -w .../workloads/core_b200_df/.../prefill.txt \
  -n .../topologies/A1_B1/network.txt -c .../SimAI.conf
```

产物隔离：

- workload：`configs/workloads/core_<sku>_df/`
- dataflow：`configs/dataflow/<run_id>/<phase>/`
- 索引：`manifest/dataflow_<sku>_df.jsonl`
- executable：`manifest/core_162.executable_<sku>_df.jsonl`（`dataflow_schema=1`）

负例回归：

```bash
python3 scripts/hbf/tests/test_dataflow_schema.py
python3 scripts/hbf/tests/test_op_overlap.py
```

`test_op_overlap.py` 用合成单 op 校验重叠门控：串行 = `mem + compute`、`alpha=1` 等于 `max(mem, compute)`、分片流落在 `首片 + compute`、计费字节不变，以及越界 `chunk` 索引 fail-closed。

覆盖未知 tier、`cacheable=1` 却以 cache 为 home、deps 成环、`bytes=0`，均要求非零退出并给出可读错误。

## 10. v1 限制

- 仅单 domain；跨 NUMA 的 `link` 只解析不建模。
- CPU/远端 tier 只保留 `CpuDramTier` / `RemoteTier` 占位接口（不可构造、`Supported()=false`），没有日历。
- 不做 dirty 写回。
- 预取只覆盖 HBF 权重，不预取 activation；权重 `producer=-1`，DAG 依赖天然满足。
- 预取依赖 `GPUWeightCache` 容量；判定使用“空闲 + 可驱逐字节”，因此 cache 小于权重总量时仍会驱逐已完成的旧块继续预取；HBF_ONLY（容量 0）下自动关闭。
- residency 缓存复用 `GPUWeightCache`：dataflow tensor 与 HBF block 一一对应，由 `MemoryRouter` 完成 id 转换，未单独实现多 tier key。

## 11. 与 MoE graph v3 的关系

`moe_workload_version: 3` 使用独立的 `moe_graph_dir`，不会把 v1 的 `deps`
自动升级为运行期调度。图节点可通过 `dataflow_op` 引用 op index，此时
`MoeScheduler` 在启动节点前调用
`MemoryRouter::EnsureOpInputsReady`。内存服务时间仍由现有 dataflow/HBF
模型产生，图执行器不会重复计费。`timing_scope=kernel_e2e` 的节点已在测量
时长中包含设备内存时间，因此 Scheduler 只调用
`MemoryRouter::AuditOpInputs` 做字节审计，不再阻塞或推进内存日历。参见
[moe-communication.md](moe-communication.md)。

## 12. Prefix 缓存 KV 账本

连续批处理 trace 必须保留完整上下文长度 `input_toks`；prefix hit 不得通过缩短
prompt 或单一全局 `shared_tok` 池来近似。只要 `cached_toks > 0`，请求必须携带按
block 对齐的前缀身份（`prefix_id` / `prefix_keys`，`prefix_source` 为
`session_chain|block_hash|derived`）。

- `prefix_keys` 是该请求共享前缀块的 key 链；`cached_toks` 是请求的 block 对齐命中量（requested），不是免费 KV。
- `scripts/hbf/engine/prefix_cache.py::PrefixKVCache` 是有容量上限的共享前缀块 LRU 缓存：活跃请求 pin 已命中的块，未引用块可被准入/decode 增长驱逐，同前缀共享块只计一份容量。
- `vllm_cb_scheduler.py` 与 P/D 调度器根据当前驻留块计算 realized hit；未驻留或被驱逐的前缀需要重算 prefill 并占用 KV 容量；完整上下文长度不变。
- 高精度路径对 `cached_toks > 0` 却缺少前缀身份、或 `prefix_source=derived` 的 trace fail-closed；探索性运行必须显式传 `allow_derived_prefix=True`。
- 指标区分 `prefix_hit_tokens_requested` / `prefix_hit_tokens_realized` / `prefix_hit_rate_realized`，并记录 `prefix_recompute_tokens`、`prefix_cache_evictions`、`prefix_resident_blocks` 与 `max_distinct_active_prefixes`；DSE 的 `prefix_cache_hit_rate` 只定义确定性 prefix group 形态，不是 KV 免费折扣。
