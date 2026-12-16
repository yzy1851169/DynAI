# MoE 通信模型 v3

本文定义 opt-in 的 MoE 图执行模型。默认
`moe_workload_version: 1` 与现有 v2 串行 metadata/AllToAllV 路径保持不变。

## 1. 版本兼容

| 版本 | 运行时 | 用途 |
|---|---|---|
| `1` | 原 `Workload` 状态机 | legacy 兼容与历史复现 |
| `2` | 原 `Workload` 状态机 | metadata AllGather、sync、D2H、串行 AllToAllV |
| `3` | `MoeScheduler` + `MoeExecutionGraph` | chunk overlap、Host/SM/Copy 日历、DP AllReduce、传输插件 |

v3 必须同时声明：

```text
moe_workload_version: 3
moe_graph_dir: /abs/path/to/graph
```

目录内包含 `graph.json`、`graph.sha256`、每 rank 的 `rank_<r>.graph.tsv`，
以及逐 rank 的 `rank_routing.csv`（accepted/dropped/padded 与 grouped-GEMM
shape）。C++ 读取 TSV，避免引入 JSON 依赖；JSON 是对外规范。
TSV 头部 `start_latency_ns`：`-1` 保留 ns-3 通用 `send_lat`，`0` 表示
profile 的 `network_injection` 覆盖已包含 QP 启动路径，必须置零避免叠加；
`AS_SEND_LAT` 仍是最高的 A/B 实验优先级。

## 2. 唯一事实源

| 文件 | 生成者 | 内容 |
|---|---|---|
| `route_plan.json` / `route_selection.npz` | `moe_plan.py` | token 路由、accepted/dropped、owner、touched experts |
| `comm_spec.json` | `moe_comm_spec.py` | Dispatch/Combine 的维度、dtype、scale、对齐 |
| `dispatcher.json` | `moe_dispatcher.py` | 非重叠、Direct LL、Hierarchical HT、GPU-RDMA |
| `graph_timing.json` | 生成器或标定 | Host/device 节点时长，可含 `ranks.<r>.layers` 逐 rank 覆盖 |
| `profile.yaml` | 标定 | provenance、validation 状态与测量覆盖 |

CommSpec 中 Dispatch 与 Combine 完全独立；`INPUT_GRADIENT` 也有自己的
dtype 与维度。CommSpec 只计算逻辑 payload，不允许预先添加 IP/RDMA 头。

`projection: bigmac` 在集合通信前后各插入一个设备节点：permute/dispatch 前的
`GPU_PROJECT_DOWN`，combine 后、unpermute 前的 `GPU_PROJECT_UP`。二者都是
本地 GPU 工作，可选 `project_down_ns / project_up_ns` 计时；通信维度仍来自
CommSpec，降维后的 Dispatch 与升维后的 Combine 不会被改成额外网络流。

RoutePlan 中：

```text
attempted = accepted + dropped
```

dropped assignment 不进入专家计算。compute padding 只有在 `wire_padding=True`
时才计 wire bytes；此时 Dispatch/Combine 字节矩阵包含全部 attempted
assignment，而 grouped GEMM 仍然只使用 accepted + compute padding。

`RankBinding` 显式给出 rank 布局：

- `world = TP * EP * DP * PP`；`RoutePlan.world` 仍表示 EP dispatch world
  （`TP * EP`），v1/v2 继续要求 `world == EP * TP`；
- 每个 global rank 携带 `tp_rank / ep_rank / dp_rank / pp_stage /
  node_id / local_rank`；
- 同一 EP replica 的所有 TP shard 必须在同一节点，否则 Hierarchical 本地
  gather 模型直接拒绝；
- 训练与推理编译器都通过 binding 解析 peer，不再使用 `rank % world` 算术。

`RoutingSnapshot` 支持单次 run 内的 routing epoch replay：

- 记录 `epoch`、原始 token→expert、`expert→replicas`、popularity 和来源；
- epoch 必须递增，首个 snapshot 必须等于基础 selection；
- `observed_least_loaded_replicas` 只用已观察窗口做放置，后续 token 不能
  影响更早 epoch；
- 每次切换插入一个 `EPOCH_BOUNDARY` 节点，依赖上一 epoch 的全部最终
  unpermute，保证在飞 chunk 已 drain；chunk key 含 epoch，避免 tag 串扰。

可选 `[layers, experts, replicas]` 副本表支持确定性的
`least_loaded` / `lowest_rank` assignment。副本放置在一次 epoch 内固定；
v3 不支持在飞 chunk 中迁移 replica。

## 3. Dispatcher

| 模式 | metadata/sync | 传输 |
|---|---|---|
| `megatron_non_overlap` | 有 | 保持现有 SimCCL/P2P 语义 |
| `direct_ll` | 无 Host sync | ragged 逐 peer 直连流 |
| `hierarchical_ht` | 设备 metadata | 本地 gather、机间 RDMA、本地 scatter |
| `gpu_rdma` | 设备控制 | GPU 控制后直接注入 ns-3 |

非 baseline 模式必须使用 `VALIDATED` profile，否则失败关闭。
`alltoall_first` 只控制应用层签发：EP collective ready/running 时暂缓 DP
AllReduce；不改变 ns-3 QP RR、PFC 或 ACK 优先级。

## 4. 运行时

`MoeScheduler` 持有单 rank 的 ready/running/done 状态、资源准入和完成路由；
所有计时器仍进入 `Sys` 原生事件队列，不存在第二套时钟。

资源：

- `HOST`：async enqueue 与 blocking sync 的 worker 占用；
- `GPU`：kernel 边界的固定 SM demand；
- `COPY`：D2H/本地 copy 通道；
- `NETWORK`：ns-3 流完成。

blocking `HOST_SYNC` 在 metadata AllGather 签发时启动，并通过 `hold_deps`
等待 D2H；只有最小时长与全部 hold 依赖都完成才释放 Host worker，从而表达
真实阻塞而不是固定调用区间。`graph_timing` 只把 `host.sync_residual_ns`
映射为该最小时长（绝不使用总 `blocking_sync_ns`），残差是唯一允许叠加在
网络时间之上的部分。

带 `dataflow_op >= 0` 的节点通过
`MemoryRouter::EnsureOpInputsReady` 等待 HBM/HBF 输入。
`timing_scope=kernel_e2e` 是例外：测量 kernel 已包含设备内存时间，因此
`MemoryRouter::AuditOpInputs` 只保留字节计数，不再阻塞或推进日历；
Scheduler 不会叠加第二份内存时间。

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `SIMAI_MOE_GRAPH_STATS` | `moe_execution_metrics.csv` | 节点级事件 CSV |
| `SIMAI_MOE_HOST_WORKERS` | `1` | Host worker 容量 |
| `SIMAI_MOE_COPY_CHANNELS` | `1` | Copy engine 容量 |
| `SIMAI_GPU_SM_CAPACITY` | `132` | 显式 SM demand 的容量 |

节点事件 CSV 记录 rank、node、kind、layer、phase、chunk、epoch、status、
ready/start/end tick、duration、wait、hold wait、SM demand、priority、
send/recv bytes、hold 依赖、低优先级等待计数（`alltoall_first` 下的
starvation）以及 memory wait（input/weight 就绪等待）。
`moe_execution_report.py` 汇总为
`moe_rank_load.csv` 与 `moe_kind_summary.csv`，包含每 rank busy 时间、网络
字节与 p50/p95/p99 duration/wait。`rank_routing.csv` 逐 rank、逐层记录
attempted/accepted/dropped/padded、touched experts/replicas、GEMM token 数
与组数、TP 切分后的 N/K 提示以及 send/recv assignment。

## 5. Profile 与可信度

Profile schema 2 增加：

- `host`：enqueue、launch、blocking sync（`blocking_sync_ns`）与允许叠加到
  图的残差（`sync_residual_ns`）、D2H、worker 数；
- `device`：prepare、permute、grouped GEMM、unpermute、projection、控制
  kernel、`grouped_gemm` shape 条目和逐层覆盖；
- `transport.modes`：支持的 dispatcher 能力；
- `coverage`：host enqueue、device kernel、device memory、D2H、injection、FCT。

grouped-GEMM 计时优先级固定且互斥：命中的 `device.grouped_gemm` shape 优先，
其次逐 rank/逐层 compute override，最后才是 legacy 线性 token 模型。
shape 完全相同则直接使用；只有 token 数不同时按 token 缩放一次；命中值
不得再乘一次 route token scale。

状态：

- `NOT_VALIDATED`：不得声明物理精度；
- `CALIBRATED`：只有拟合数据，不能用于 required 高级模式；
- `VALIDATED`：通过独立 held-out 门禁。

不同 GPU/NIC/拓扑、dtype、chunk 或 transport 的 profile 不得静默复用。

## 6. 生成命令

推理图：

```bash
python3 scripts/hbf/generate_moe_graph.py \
  --route-plan-dir results/.../route \
  --comm-spec results/.../comm_spec.json \
  --dispatcher results/.../dispatcher.json \
  --profile results/.../profile.yaml \
  --workload results/.../prefill.txt \
  --output-dir results/.../graph_prefill
```

训练图：

```bash
python3 scripts/hbf/generate_moe_training_graph.py \
  --route-plan-dir results/.../route \
  --comm-spec results/.../comm_spec.json \
  --dispatcher results/.../dispatcher.json \
  --profile results/.../profile.yaml \
  --workload results/.../training.txt \
  --dp-world 2 \
  --dp-grad-bytes-per-layer 1073741824 \
  --output-dir results/.../graph_training
```

标定：

```bash
python3 scripts/hbf/calibrate_moe_comm.py --output .../moe_communication.yaml
python3 scripts/hbf/calibrate_moe_device.py --output .../moe_device.yaml
```

## 7. 验收

1. v1/v2 历史和事件时序逐位不变；
2. metadata AllGather 只出现在 Dispatch 前；
3. 每个 send/recv 恰好完成一次；
4. Hierarchical 三跳不重复注入端到端流；
5. self assignment 不生成 QP；
6. Host/SM/Copy 日历不超容量；
7. `attempted = accepted + dropped`；
8. grouped-GEMM 不重复乘 token scale；
9. required 模式拒绝未验证或越域 profile；
10. wire padding 只改变字节，不改变专家 batch；
11. projection 节点是设备工作，不生成网络流；
12. epoch boundary 必须 drain 上一 epoch 所有 chunk，且 chunk key 含 epoch；
13. blocking Host sync 只由 hold 依赖释放。

争用、尾部和分位数实验固定 `PACKET_PAYLOAD_SIZE=1024`；其他争用实验不得
超过 4096。不能用大 MTU 结果证明尾部或拥塞保真度。

## 8. 当前明确不支持

- kernel 内动态 warp/SM 重分配；
- cycle-accurate IBGDA/NVSHMEM、真实 LL/LL128 数据面、NVSwitch 微架构；
- 跨独立 prefill/decode 进程的在线专家迁移；单 run 可 replay routing
  epoch，但进程间没有共享时钟；
- 在飞 chunk 中迁移 replica；
- 从任意训练程序自动恢复 CUDA Stream 图；
- ns-3 QP strict/WRR 优先级；
- 没有 held-out 验证时的物理精度结论。
