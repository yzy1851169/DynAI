# MoE Communication Model v3

This document defines the opt-in graph execution model for MoE communication.
It does not change the default `moe_workload_version: 1` behavior or the
existing v2 serial metadata/AllToAllV path.

## 1. Compatibility

| Version | Runtime | Use |
|---|---|---|
| `1` | Existing `Workload` state machine | Legacy compatibility and historical replay |
| `2` | Existing `Workload` state machine | Serial metadata AllGather, sync, D2H and AllToAllV |
| `3` | `MoeScheduler` + `MoeExecutionGraph` | Chunk overlap, Host/SM/Copy calendars, DP AllReduce, transport plugins |

Version 3 requires both header fields:

```text
moe_workload_version: 3
moe_graph_dir: /abs/path/to/graph
```

The graph directory contains `graph.json`, `graph.sha256`, one
`rank_<r>.graph.tsv` per rank and `rank_routing.csv` with the per-rank
accepted/dropped/padded and grouped-GEMM shape report. C++ reads the TSV to
avoid a JSON dependency; `graph.json` is the canonical external schema. The TSV
header carries `start_latency_ns`: `-1` keeps the generic ns-3 `send_lat` and
`0` zeroes it because the profile's `network_injection` coverage already
contains the QP startup path. `AS_SEND_LAT` remains the highest-priority A/B
override.

## 2. Artifacts

| File | Owner | Purpose |
|---|---|---|
| `route_plan.json` + `route_selection.npz` | `scripts/hbf/moe_plan.py` | Token routing, accepted/dropped assignments, owners, experts |
| `comm_spec.json` | `scripts/hbf/moe_comm_spec.py` | Dispatch/combine dimensions, dtype, scale, alignment |
| `dispatcher.json` | `scripts/hbf/moe_dispatcher.py` | Non-overlap, Direct LL, Hierarchical HT, GPU-RDMA |
| `graph_timing.json` | generator or calibration | Host/device durations, with optional per-rank `ranks.<r>.layers` overrides |
| `profile.yaml` | calibration | Provenance, validation status and measured components |

### CommSpec

Dispatch and combine are independent:

```json
{
  "schema_version": 1,
  "phases": {
    "FORWARD": {
      "dispatch": {
        "comm_dim": 4096,
        "alignment_bytes": 1,
        "message_bytes": 0,
        "dtype": {
          "element_bytes": 1,
          "scale_bytes": 4,
          "scale_block_elements": 128
        }
      },
      "combine": {
        "comm_dim": 4096,
        "alignment_bytes": 1,
        "message_bytes": 0,
        "dtype": {
          "element_bytes": 2,
          "scale_bytes": 0,
          "scale_block_elements": 0
        }
      }
    }
  }
}
```

`INPUT_GRADIENT` has its own pair of payloads. Protocol headers and MTU
fragmentation are never included here; ns-3 adds them.

`projection: bigmac` adds two device nodes around the collectives:
`GPU_PROJECT_DOWN` before permute/dispatch and `GPU_PROJECT_UP` after combine,
both before unpermute. They are local GPU work with optional
`project_down_ns / project_up_ns` timing; the communication dimension still
comes from CommSpec, so a reduced dispatch dim and an expanded combine dim are
preserved without inventing extra flows.

### Route semantics

`RoutePlan` records:

- `attempted = accepted + dropped`;
- every accepted assignment and its destination EP rank;
- `padding_slots` for capacity-based compute;
- per-expert ownership, optionally overridden per layer;
- an optional `[layers, experts, replicas]` table with deterministic
  `least_loaded` or `lowest_rank` assignment;
- C for Dispatch and C-transpose for Combine.

`RankBinding` makes the global rank layout explicit:

- `world = TP * EP * DP * PP`; `RoutePlan.world` stays the EP dispatch world
  (`TP * EP`) and v1/v2 still require `world == EP * TP`;
- every global rank carries `tp_rank / ep_rank / dp_rank / pp_stage /
  node_id / local_rank`;
- all TP shards of one EP replica must share a node, otherwise the
  hierarchical local-gather model is rejected;
- training and inference compilers resolve every peer through the binding,
  never through `rank % world` arithmetic.

`wire_padding=True` keeps dropped assignments on the wire while they stay out
of the expert batch: the dispatch/combine byte matrix uses every attempted
assignment, the grouped GEMM uses only accepted plus compute padding.

`RoutingSnapshot` replays one routing epoch inside a single run:

- `epoch`, raw token -> expert, `expert -> replicas`, popularity and source;
- epochs must increase and the first snapshot must equal the base selection;
- `observed_least_loaded_replicas` places replicas from the observed window
  only, so later tokens cannot influence an earlier epoch;
- the compiler inserts one `EPOCH_BOUNDARY` node per switch. It depends on
  every final unpermute of the previous epoch, so no in-flight chunk crosses
  a routing change; chunk keys include the epoch to prevent tag aliasing.

A capacity-limited plan must declare its overflow policy. Dropped assignments
do not enter expert compute. Compute padding is charged as wire bytes only
when `wire_padding` is enabled.

## 3. Dispatcher modes

| Mode | Metadata/sync | Transport | Status |
|---|---|---|---|
| `megatron_non_overlap` | Yes | Existing SimCCL/P2P behavior | Structural baseline |
| `direct_ll` | No host sync | Ragged direct EP flow | Requires `VALIDATED` profile |
| `hierarchical_ht` | Device metadata | Local gather, inter-node, local scatter | Requires `VALIDATED` profile |
| `gpu_rdma` | Device control | Direct graph flow after GPU control | Requires `VALIDATED` profile |

`alltoall_first` implements application-level issue priority: a DP AllReduce
node waits while a priority-0 EP collective is ready or running. It does not
change ns-3 QP round-robin, PFC or ACK priority.

## 4. Runtime

`MoeScheduler` owns one rank's ready/running/done state and resource
admission. It does not maintain a second clock; all timers and network callbacks
use the existing `Sys` event queue.

Resources:

- `HOST`: async enqueue time and blocking-sync worker occupancy;
- `GPU`: integer SM demand at kernel boundaries;
- `COPY`: D2H/local copy channels;
- `NETWORK`: ns-3 flow delivery.

A blocking `HOST_SYNC` starts when the metadata AllGather is issued and carries
`hold_deps` on the awaited D2H. The Host worker is released only when both the
minimum duration and every hold dependency complete, so the graph exposes the
real wait instead of a fixed call interval. `graph_timing` maps
`host.sync_residual_ns` (never the total `blocking_sync_ns`) to that minimum;
the residual is the only part that may be added on top of network time.

HBM/HBF readiness is delegated to `MemoryRouter::EnsureOpInputsReady`. A graph
node with `dataflow_op >= 0` cannot start before its memory inputs are ready.
`timing_scope=kernel_e2e` nodes are the exception: the measured kernel already
contains device memory time, so `MemoryRouter::AuditOpInputs` keeps the byte
counters without gating or advancing a calendar. The scheduler never adds a
second memory service time.

### Environment

| Variable | Default | Meaning |
|---|---|---|
| `SIMAI_MOE_GRAPH_STATS` | `moe_execution_metrics.csv` | Node-level event CSV |
| `SIMAI_MOE_HOST_WORKERS` | `1` | Host worker capacity |
| `SIMAI_MOE_COPY_CHANNELS` | `1` | Copy-engine capacity |
| `SIMAI_GPU_SM_CAPACITY` | `132` | SM capacity for explicit `sm_demand` |

The stats CSV records rank, node, kind, layer, phase, chunk, epoch, status,
ready/start/end ticks, duration, wait, hold wait, SM demand, priority,
send/receive bytes, hold dependencies, priority-wait counts (low-priority
starvation under `alltoall_first`) and memory wait (input/weight readiness).
`moe_execution_report.py` reduces it
to `moe_rank_load.csv` and `moe_kind_summary.csv` with per-rank busy time,
network bytes and p50/p95/p99 duration/wait. `rank_routing.csv` records
attempted/accepted/dropped/padded, touched experts/replicas, GEMM tokens and
groups, TP-split N/K hints and send/receive assignments per rank and layer.

## 5. Profiles and validation

Profile schema 2 adds:

- `host`: enqueue, launch, blocking sync (`blocking_sync_ns`) and the residual
  (`sync_residual_ns`) that may be added to the graph, D2H and worker count;
- `device`: prepare, permute, grouped GEMM, unpermute, projection, control,
  `grouped_gemm` shape entries and layer overrides;
- `transport.modes`: supported dispatcher capabilities;
- `coverage`: host enqueue, device kernel, device memory, D2H, injection, FCT.

Grouped-GEMM timing priority is fixed and exclusive: a matching
`device.grouped_gemm` shape wins, then an explicit per-rank/layer compute
override, then the legacy linear token model. An exact shape match is used
verbatim; a token-only difference is scaled once. The matched duration is
never multiplied by the route token scale again.

Statuses:

- `NOT_VALIDATED`: no precision claim;
- `CALIBRATED`: fit data only; unavailable to required advanced modes;
- `VALIDATED`: passed an independent held-out gate.

Required mode fails closed. A profile from a different GPU/NIC/topology,
dtype, chunking or transport mode is not silently reused.

## 6. Compile commands

Inference:

```bash
python3 scripts/hbf/generate_moe_graph.py \
  --route-plan-dir results/.../route \
  --comm-spec results/.../comm_spec.json \
  --dispatcher results/.../dispatcher.json \
  --profile results/.../profile.yaml \
  --workload results/.../prefill.txt \
  --output-dir results/.../graph_prefill
```

Training with DP-expanded graph:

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

Calibration:

```bash
python3 scripts/hbf/calibrate_moe_comm.py \
  --output results/.../moe_communication.yaml

python3 scripts/hbf/calibrate_moe_device.py \
  --output results/.../moe_device.yaml
```

## 7. Validation gates

Structural tests must verify:

1. legacy v1/v2 workloads and event timing are unchanged;
2. metadata AllGather occurs once per Dispatch and never for Combine;
3. every send and receive completes exactly once;
4. hierarchical stages do not inject a duplicate end-to-end flow;
5. self traffic creates no QP;
6. SM/Host/Copy calendars never exceed capacity;
7. capacity assignments satisfy `attempted = accepted + dropped`;
8. grouped-GEMM profile is not multiplied by token scale a second time;
9. required modes reject unvalidated or out-of-domain profiles;
10. wire padding changes bytes but not the expert batch;
11. projection nodes are device work and never network flows;
12. epoch boundaries drain every previous-epoch chunk and epoch-aware chunk
    keys stay unique;
13. a blocking Host sync is released only by its hold dependency.

Contention, tail and percentile experiments use
`PACKET_PAYLOAD_SIZE=1024`; other contention runs must stay at or below 4096.
Larger MTU values are not evidence for tail or congestion fidelity.

## 8. Current exclusions

- Dynamic warp/SM repartition inside a running kernel.
- Cycle-accurate IBGDA, NVSHMEM, LL/LL128 datapath or NVSwitch microarchitecture.
- Online expert migration across independent prefill/decode processes; a single
  run can replay routing epochs, but there is no shared clock across processes.
- Replica movement during an in-flight chunk.
- Automatic CUDA-stream graph recovery from arbitrary training programs.
- ns-3 QP strict/WRR priority.
- Physical precision claims without a held-out validated profile.
