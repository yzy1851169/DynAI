# Operator-level dataflow schema (dataflow schema v1)

> [中文版](../CN/configuration/dataflow-schema.md)

This document describes the `dataflow_dir` side-car manifests. The workload
format is unchanged: it still carries only per-op duration, collective type and
byte count. The dataflow manifests add "which tensors an op consumes, where the
authoritative copy lives, and whether it may be cached".

## 1. Scope

What it enables:

- HBF weight loading moves from "once per layer" to "per operator input".
- HBM is no longer a capacity-only ledger: activation/KV reads consume an HBM
  bandwidth calendar, and the HBF-to-HBM fill write can be billed behind a flag.
- A real op DAG and data objects for dependency-driven prefetch.
- A reserved extension point for NUMA (`domain` / `link`), single-domain in v1.

Not in v1: CPU DRAM / remote tier calendars, dirty write-back, intra-op tensor
splitting, cross-domain routing.

## 2. Layout

Optional workload header field:

```text
dataflow_dir: /abs/path/to/dataflow/<run_id>/<phase>
```

```text
<dataflow_dir>/
  memory_topology.txt
  rank_0/tensor_table.txt
  rank_0/op_table.txt
  rank_1/...
```

`memory_topology.txt` is shared by all ranks of one run; each rank reads `rank_<r>` using
`generator->id`. Since `spec-v1.1-stack`, HBM/HBF capacity and bandwidth follow the stack
split, so every memory mode gets its own dataflow directory and workload copy. Without
the header field the run is explicitly on the frozen `legacy` branch; the `dataflow` branch fails closed instead of silently falling back.

## 3. tensor_table.txt

```text
schema_version 1
tensor <id> bytes <n> home <tier_id> cacheable <0|1> lifetime <persistent|request|op> producer <op_index|-1> [chunk <i> <n>]
```

| Field | Meaning |
|---|---|
| `bytes` | Expanded to an integer at generation time; never an expression at runtime |
| `home` | Tier holding the authoritative copy; may be a cache tier (activation/KV use HBM) |
| `cacheable` | 1 means upper tiers may cache it; `home` must then be a non-cache tier |
| `lifetime` | `persistent` (weights), `request` (KV), `op` (activation) |
| `producer` | Index of the producing op in op_table, `-1` for external inputs |
| `chunk` | Optional. This tensor is slice `i` of `n` of the weight block named by `id`; absent means the whole block. Slices are page-aligned and their sizes sum to the block's bytes |

Conventions:

- Weights: `home hbf, cacheable 1, lifetime persistent`.
- KV: `home hbm, cacheable 0, lifetime request`.
- Activation: `home hbm, cacheable 0, lifetime op`.

## 4. op_table.txt

```text
schema_version 1
op <op_id> layer <l> compute_ns <n> inputs <t1,t2> outputs <t3> deps <op_a,op_b>
```

- `op_id` must match the first workload column.
- `compute_ns` records the pure-compute roofline result for audit; the workload
  row remains authoritative at runtime. Which value a row carries depends on the
  workload tree, not on a runtime switch: `workloads/core*/` rows already fold
  the weight/KV read (`step` in the compute profile), `workloads/core_df*/` rows
  carry pure compute because the dataflow manifest bills the bytes instead.
- `inputs` / `outputs` are comma separated; an empty set is `-`.
- `deps` are direct predecessors; entry ops use `-`. Cycles are rejected.

## 5. memory_topology.txt

```text
schema_version 1
tier hbm kind hbm scope per_gpu domain 0 capacity_bytes <n> bandwidth_Bps <n> latency_ns 0 cache 1
tier hbf kind hbf scope shared  domain 0 capacity_bytes <n> bandwidth_Bps <n> latency_ns 0 cache 0
link hbf_to_hbm src hbf dst hbm bandwidth_Bps <n> latency_ns 0
```

- `kind` accepts `hbm|hbf|cpu|remote`; v1 implements `hbm` and `hbf`.
- The `hbm` tier's `capacity_bytes` and `bandwidth_Bps` come from the resolved run's
  `stack_model` (`h x stack capacity x usable ratio` and `h x stack bandwidth`), not the
  old fixed 96 GiB / 4 TB/s assumption. The `hbf` tier's capacity and bandwidth come from
  the same run's HBF config (`stacks_per_node x capacity_per_stack_bytes` and the
  node-level Host Interface total).
- A `cpu|remote` tier parses, but any tensor using it as `home` is rejected.
- `kind=hbf` carries metadata only; NAND / Host Interface / MOCS parameters keep
  coming from the HBF config pointed to by `SIMAI_HBF_CONFIG`.
- `cache 1` tiers may back other tensors; currently only HBM is a cache.

## 6. Runtime resolution

Before an op is issued, `MemoryRouter` performs:

1. Walk `op.inputs`.
2. `home hbm`: advance the HBM read calendar (see flags).
3. `home hbf`: map the tensor to a `WeightBlock`, query the HBM cache, and merge
   misses into one HBF request. A tensor carrying `chunk` is fetched slice by
   slice, so each slice reports its own ready tick.
4. Ready tick = `max(all input ticks, HBF media tick, optional fill write tick)`.
5. If not ready, register on the `Sys` event queue and wake the workload state
   machine on completion.
6. Compute then runs as a countdown; communication stays on the existing path.

With `SIMAI_OP_OVERLAP_ALPHA > 0` the gate is pulled earlier instead of waiting
for the last input:

```text
overlap = alpha * compute_ns                     # compute_ns is the op_table value
if the op publishes a spread (chunked weights):  overlap = min(overlap, last - first)
ready  = max(now, last_ready - overlap)
```

`alpha=1` therefore reproduces `max(compute, memory)` for an op whose memory
time is fully covered, and `first + compute` when compute dominates. Calendars,
byte counts and counters are unchanged: only the tick at which compute may start
moves. `alpha=0` (the default) is the strictly serial gate.

`home` versus cache: weights use `home hbf, cacheable 1` and HBM acts as their
cache through the existing `GPUWeightCache`; activation/KV use `home hbm` and hit
without any cross-tier transfer.

## 7. Flags and statistics

| Variable | Default | Effect |
|---|---|---|
| `SIMAI_ACTIVATION_BLOCKING` | 0 | 1 makes compute wait for the activation/KV read; 0 only charges bandwidth |
| `SIMAI_HBM_FILL_BILLING` | 0 | 1 charges the HBF-to-HBM fill against HBM write bandwidth and may delay readiness |
| `SIMAI_DATAFLOW_PREFETCH` | 1 | 0 disables op-level prefetch; prefetch requires a positive HBM cache capacity |
| `SIMAI_PREFETCH_LEAD_RATIO` | 0.5 | Prefetch is skipped unless the remaining window is at least this multiple of the estimated transfer time |
| `SIMAI_OP_OVERLAP_ALPHA` | 0 | Fraction of an op's `compute_ns` that may start before its last input lands; 0 is the serial gate, 1 hides as much of the wait as the input cadence allows |
| `SIMAI_DATAFLOW_STATS` | unset | Output path for `dataflow_stats.csv` |

Columns:

```text
model_version,row_type,rank,hbm_read_bytes,hbm_write_bytes,hbm_read_busy_ns,
hbm_write_busy_ns,activation_reads,weight_hits,weight_fetches,op_waits,op_wait_ns,
prefetch_issued,prefetch_useful,prefetch_late,prefetch_wasted,
prefetch_issued_bytes,prefetch_useful_bytes,prefetch_late_bytes,
prefetch_wasted_bytes,prefetch_evicted_bytes,prefetch_balance_bytes
```

- `weight_hits`: all HBF inputs of the op hit the HBM cache.
- `weight_fetches`: at least one input had to be read from HBF.
- `op_waits` / `op_wait_ns`: readiness stalls and total stall time for the rank,
  measured against the post-overlap ready tick; they shrink when
  `SIMAI_OP_OVERLAP_ALPHA > 0` without any byte being moved off the calendar.
- `weight_hits` / `weight_fetches` count ops, not slices: a chunked run reports
  the same numbers as the unchunked one, while `hbf_stats.csv` shows the slice
  count directly (`cache_miss_commands` scales by N, `host_read_bytes` and
  `nand_sensed_bytes` stay identical).
- `prefetch_useful` / `prefetch_late`: whether the prefetch had completed when
  the consumer arrived.
- `prefetch_wasted` / `prefetch_wasted_bytes`: prefetched data never consumed
  before the simulation ended.
- `prefetch_evicted_bytes`: prefetched bytes evicted by LRU before consumption.
- `prefetch_balance_bytes`: `issued - (useful + late + wasted)`; it must be 0,
  otherwise the runtime prints a conservation failure to stderr.

### 7.1. Prefill/decode execution

The default output of `generate_dataflow.py` is the combined P/D executable
manifest used by `run_core_matrix.py`. Existing GPU ranks run their prefill
and decode work in order, with local KV reuse. Existing model collectives
remain active. A decode step reads the prior KV and appends the new token.
Use `--pd-timing baseline` to retain 0.65 compute efficiency within the
combined run. That option emits a separate `core_162.executable_df_pd_baseline.jsonl`
for `run_core_matrix.py --executable-manifest`. For independent phase runs, use
`--separate-phases` and the standalone executable manifest.

`scripts/hbf/moe/generate_pd_dataflow.py` produces one workload for two equal TP
groups with EP=1. The first half of the GPU ranks run prefill. The second half
runs the decode steps in order. The model must have a whole number of KV heads
per TP rank. This mode uses one uncached request and one ns-3 thread.

```bash
python3 scripts/hbf/moe/generate_pd_dataflow.py \
  --model-config results/hbf/configs/model_configs/llama3-70b.json \
  --network results/hbf/configs/topologies/A1_B1/network.txt \
  --prompt-tokens 2048 --decode-steps 2 \
  --out results/hbf/runs/validation/pd_llama_modeled
```

`pd_manifest.json` records the network, the compute-profile hash, the KV
transfers, and each memory arm's workload and HBF config. Pass those inputs to
`simai_runner.run_simai` with `expected_passes=1`, `threads=1`, and `mtu=1024`.
The workload uses a single simulator pass containing all decode steps.
To use MoE v3 on two GPUs, pass `--prefill-graph-dir` and `--decode-graph-dir`
containing the corresponding single-rank TP=EP=1 graphs. The decode graph
uses the same measured timing for successive steps, while KV bytes advance
each step. Use graph timings only within the input shapes they represent.

The workload header's `pd_kv_bytes:` field gives the prompt KV bytes per TP
rank. The prefill group writes those bytes locally, reads them for one P2P send
per rank, and uses the existing ns-3 transport. The decode group starts after
all receives and destination HBM writes complete. The runtime enables HBM
activation blocking for this workload and requires `SIMAI_OP_OVERLAP_ALPHA=0`
to preserve KV readiness across steps.

The default timing model uses configurable efficiency curves for prefill and
decode. Decode attention can use KV context blocks as an additional source of
parallelism. Built-in parameters are sensitivity assumptions. Use
`--timing baseline` for the fixed 0.65 calculation, or supply
`--timing-parameters FILE` with a JSON object that has a `source` string and
`prefill` and `decode` maps in the shape of `compute_profile.json`'s
`timing_parameters` field. The workload and op tables both carry the resulting
pure-compute nanoseconds.

## 8. Invariants

1. Exactly one `home` per tensor; a `cacheable=1` tensor cannot use a cache tier
   as its home.
2. `bytes` must be positive and is expanded at generation time.
3. `op_id` matches a workload row; an op absent from dataflow is ungated.
4. `deps` is acyclic and must reference existing ops.
5. HBF completion stays `max(admission, NAND, Host Interface, optional link/fill)`;
   dataflow introduces no aggregate bandwidth knob.
6. HBM bandwidth only affects calendars and statistics, never `compute_ns`.
7. `chunk` slices of one block never share a page and their sizes sum to the
   block's bytes; the runner re-derives the page range from the tensor, not from
   the parent block.

## 9. Generate and run

```bash
# 1) pure-compute roofline + workloads
python3 scripts/hbf/dse/generate_dataflow_4d.py --model-config results/hbf/configs/model_configs/kimi-k3.1-pro.json --model-id kimi_k31 --phase decode --output results/hbf/.tmp/4d_assets

# 2) dataflow manifests + workload copies carrying dataflow_dir
python3 scripts/hbf/engine/generate_dataflow.py --sku-suffix _b200

# 2b) optional: cut each weight block into N page-aligned slices (decode only by
#     default) so an op can start before its last slice lands. N=1 keeps the
#     manifest byte-identical; N>1 appends _cN to the tree and writes
#     chunk_manifest.json next to the tables
python3 scripts/hbf/engine/generate_dataflow.py --sku-suffix _b200 --weight-chunk-count 8

# 3) run (HBF_ONLY with statistics)
SIMAI_HBF_CONFIG=.../resolved/A1_B1/dense/HBF_ONLY/b1/none.conf \
SIMAI_DATAFLOW_STATS=.../dataflow_stats.csv \
bin/SimAI_simulator -w .../workloads/core_b200_df/.../prefill.txt \
  -n .../topologies/A1_B1/network.txt -c .../SimAI.conf
```

Artifacts:

- workloads: `configs/workloads/core_<sku>_df/`
- dataflow: `configs/dataflow/<run_id>/<phase>/`
- index: `manifest/dataflow_<sku>_df.jsonl`
- executable: `manifest/core_162.executable_<sku>_df.jsonl` (`dataflow_schema=1`)

Negative regression:

```bash
python3 scripts/hbf/tests/test_dataflow_schema.py
python3 scripts/hbf/tests/test_op_overlap.py
```

`test_op_overlap.py` builds a synthetic single-op case and checks the overlap
gate: serial `mem + compute`, `alpha=1` equal to `max(mem, compute)`, a chunked
stream landing on `first chunk + compute`, unchanged billed bytes, and a
fail-closed rejection of an out-of-range `chunk` index.

It covers an unknown tier, `cacheable=1` with a cache home, a dependency cycle
and `bytes=0`; each case must exit non-zero with a readable error.

## 10. v1 limitations

- Single domain only; cross-NUMA `link` records parse but are not modeled.
- CPU/remote tiers only exist as `CpuDramTier` / `RemoteTier` placeholders
  (non-constructible, `Supported()=false`) without calendars.
- No dirty write-back.
- Prefetch covers HBF weights only, not activations; weights have
  `producer=-1`, so the DAG dependency is satisfied by construction.
- Prefetch requires a positive `GPUWeightCache` capacity; admission counts
  free plus reclaimable (unpinned, fill-done) bytes, so a cache smaller than the
  model still prefetches by evicting finished entries. Under HBF_ONLY
  (capacity 0) it is skipped.
- Residency reuses `GPUWeightCache`: dataflow tensors map 1:1 to HBF blocks and
  `MemoryRouter` performs the id translation; no separate multi-tier key is
  implemented.

## 11. Relationship to MoE graph v3

`moe_workload_version: 3` uses a separate `moe_graph_dir` sidecar; it does not
enable runtime scheduling of the v1 `deps` field. A graph node may reference an
op index through `dataflow_op`, in which case `MoeScheduler` calls
`MemoryRouter::EnsureOpInputsReady` before starting the node. Memory service
time is therefore produced by the existing dataflow/HBF model and is not
charged a second time by the graph. A node whose `timing_scope` is
`kernel_e2e` already includes device memory in its measured duration, so the
scheduler calls `MemoryRouter::AuditOpInputs` for byte accounting only and
does not gate or advance the memory calendar. See
[moe-communication.md](moe-communication.md).

## 12. Prefix cache KV accounting

Continuous-batching traces keep the full context length in `input_toks`; prefix
hits are no longer modeled by shrinking the prompt or by a single global
`shared_tok` pool. Each request must carry block-aligned prefix identity
(`prefix_id` / `prefix_keys`, `prefix_source` in `session_chain|block_hash|derived`)
whenever `cached_toks > 0`.

- `prefix_keys` indexes the shared prefix blocks of the request; `cached_toks`
  is the requested, block-aligned hit count.
- `scripts/hbf/engine/prefix_cache.py::PrefixKVCache` is a bounded LRU cache of
  shared prefix blocks. Active requests pin matched blocks; unpinned blocks may
  be evicted for admission/decode growth; shared blocks are counted once.
- The scheduler (`vllm_cb_scheduler.py` and the P/D pool scheduler) computes the
  realized hit from resident blocks. Requested-but-missing or evicted blocks are
  recomputed and their KV consumes capacity; `input_toks` is never shortened.
- High-fidelity runs fail closed when `cached_toks > 0` lacks prefix identity or
  uses `prefix_source=derived`; exploratory runs must pass
  `allow_derived_prefix=True` explicitly.
- Metrics record `prefix_hit_tokens_requested`, `prefix_hit_tokens_realized`,
  `prefix_hit_rate_realized`, `prefix_recompute_tokens`,
  `prefix_cache_evictions`, `prefix_resident_blocks` and
  `max_distinct_active_prefixes`. DSE policies' `prefix_cache_hit_rate` is a
  deterministic prefix-group shape knob, not a free KV discount.
- Sparse-attention page granularity is single-sourced from the calibrated
  `SurrogateProfile.page_size` (Kimi K3.1: 16 tokens): `StepDynamicSnapshot.page_tokens`
  carries it, `heterogeneous_dataflow.build_heterogeneous_rank_plan` fails closed on
  a conflicting `page_tokens` argument, and `generate_dataflow_4d` rejects any
  override that differs from `profile.page_size`.
- Shared sparse page keys must encode the block-aligned prefix/session identity
  (`prefix_keys[pid]` / `prefix_id#b<pid>`); bare numeric page ids may not be
  merged across sessions. Private suffix pages stay request-scoped, and shared vs
  private key namespaces are disjoint.
