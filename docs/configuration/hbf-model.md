# HBF read-path model (HBF Modeling Spec v1.0)

This page documents how SimAI models the HBF read path. The implementation lives in
`astra-sim-alibabacloud/astra-sim/system/hbf/`; the contract is the HBF modeling
specification v1.0, kept locally at `docs/CN/HBF_Modeling_Spec_v1.0.md` (not tracked).
**Starting with v1.0 the model no longer accepts legacy configuration keys or emits
legacy statistics columns.**

## 1. Resource boundaries

The read path is split into resources that cannot borrow capacity from each other:

| Resource | Implementation | Constraint |
|---|---|---|
| NAND Sense | `HBFNandArray` | one Sense engine per bank, strictly ordered within a bank |
| Host Interface | `HBFHostInterface` | one bandwidth calendar per Host Channel, no cross-channel borrowing |
| Internal fill (optional) | `HBFController::internal_fill_` | modeled only when `internal_fill_bandwidth_Bps` is set |
| GPU-side link (optional) | `HBFController::link_calendars_` | modeled only when `gpu_to_hbf_link_bandwidth_Bps` is set; never derived automatically |
| MOCS admission | `HBFMocsQueue` | outstanding-command limit, not a bandwidth |

````text
sense_start          = max(request_ready, bank_sense_available)
fill_done            = sense_start + nand_sense_service_time
bank_sense_available = sense_start + same_bank_sense_interval
````

With 16 channels × 16 banks, 4 KiB pages and a 4 µs Sense time, the derived NAND peak is
`256 × 4096 B / 4 µs = 262.1 GB/s`. That figure is derived, not an OCP constant; it closes
exactly against Kioxia's published 262 GB/s for XL-Flash with 16 dies, which is why it is the
repository default. The 1.536 TB/s Host Interface is no longer reported as media bandwidth.

## 2. Request normalization and page cache

- One host command is one block in the weight manifest; a burst counts as one command.
- `host_read_bytes` is rounded up to 64 B transfer units; `nand_sensed_bytes` counts only
  pages that actually triggered a Sense (4 KiB each).
- Page → channel/bank uses the spec mapping: `channel = page % host_channels`,
  `bank = (page / host_channels) % banks_per_channel`.
- Every bank keeps `cache_buffers_per_bank` (default 2) page entries with LRU replacement.
- A hit issues no Sense and does not advance the bank calendar, but still consumes Host
  Interface bandwidth.
- A resident page whose fill is still pending waits for that fill (coalesced), is counted
  in `pending_fill_waits`, and is not reported as a hit.
- Pages of one command are scheduled per bank in ascending page order and the cache state
  is committed once at the end. Large requests use exact cycle-decomposition accounting
  (O(ranges + banks)) that is verified field-by-field against the per-page reference in
  `scripts/hbf/hbf_microbench.cc`.

## 2.5 Stack dimension and HBM/HBF split

Since `spec-v1.1-stack` the HBF device count is no longer collapsed to one:

- A GPU has `N` HBM stack slots; `h` stay HBM and `b = N - h` become HBF stacks. The
  authoritative table is `scripts/hbf/configs/gpu_stack_skus.json` (from
  `nvidia_gpu_hbm_stack_specs.md`); per-stack values are marked `OFFICIAL`,
  `SECONDARY_SOURCE`, `DERIVED` or `ESTIMATED`.
- Node derivation: `stacks_per_node = gpus_per_node x b`, capacity =
  `stacks_per_node x capacity_per_stack_bytes`, `host_channels = stacks_per_node x
  channels_per_stack`, and `host_interface_read_bandwidth_Bps = stacks_per_node x
  per-stack interface` (Grade 2 is 1.536 TB/s per stack). The NAND peak scales with the
  node channel count. An explicit `stacks_per_node 0` is accepted only for `HBM_ONLY`
  and normalized to one inert device; other modes reject it.
- HBM derives from the same table: capacity = `h x stack capacity x usable ratio`,
  bandwidth = `h x stack bandwidth`. `HBM_ONLY` uses `h=N`; `HYBRID` defaults to
  `h=N-1, b=1`; `HBF_ONLY` defaults to `h=2` (KV and staging must fit in HBM, so `h=0`
  is rejected).
- Disabled SKUs: `stacks_per_gpu == 0` (for example A40, GDDR6) has no stack slots and
  any stack configuration fails in the Python generator and in vidur. H20 141GB uses an
  `ESTIMATED` 6 x 24 GB HBM3e / 4.0 TB/s layout; H20 96GB is `SECONDARY_SOURCE`.
- Modeling boundary: the stack count enters through capacity, channel count and bandwidth.
  Per-stack address isolation and GPU-to-stack affinity are not enforced in this version
  (a symmetric interleave is aggregate-equivalent), and GPUs on a node still share one
  HBF pool.
- Version isolation: compare results within the same model version. The old
  `spec-v1.0` resolved configs have been retired. Core-matrix phase outputs
  use `results/hbf/runs/core_matrix/<sku>_hbm<h>_hbf<b>/<run_id>/<phase>`
  by default. `--flat-runs` omits the stack-split directory.
- The per-GPU HBM budget that decides whether a split is runnable is a separate
  ledger (weights, KV, staging, activation); see section 2.6.

## 2.6 HBM capacity ledger (capacity model v2)

`scripts/hbf/capacity_ledger.py` is the single source of truth for the per-GPU
HBM budget. The precheck, the resolved config, the core manifest and the C++
runtime all read the same five declared terms, so a row cannot disagree with
its own config:

```
budget   = hbm_capacity_bytes_per_gpu - reserve_bytes_per_gpu
resident = hbm_resident_weight_bytes + kv_bytes + staging_bytes + activation_bytes
verdict  = resident <= budget        (FEASIBLE_TIGHT when headroom < 10% of budget)
```

- `hbm_resident_weight_bytes` is the only mode-dependent term: `HBM_ONLY`
  charges the whole rank-local weight set, `HBM_HBF_HYBRID` charges the weight
  cache, `HBF_ONLY` charges nothing. The choice is made in Python only, so the
  runtime never re-derives (and never double counts) it. The other three terms
  default to 0, which is a legal declaration (`HBF_ONLY` really keeps no weights
  in HBM); the generator always writes all five.
- `staging_bytes_per_gpu` (4 GiB outside `HBM_ONLY`) and
  `activation_bytes_per_gpu` used to hide inside the reserve. They are now
  priced, so in `HBM_HBF_HYBRID` `hbm_cache_capacity_bytes_per_gpu` is
  `max(0, budget - kv - staging - activation) x 0.25` instead of
  `(capacity - kv - reserve) x 0.25` (the other modes keep the cache at 0).
  On `h20_96g` that shrinks the hybrid cache
  by 6% (b1) to 15% (b64), which changes hybrid timings: v1 and v2 cache
  numbers are not comparable.
- `activation_bytes_per_gpu = batch x prompt_tokens x peak_tensor_elems x
  dtype_bytes x ACTIVATION_BUFFERS_IN_FLIGHT`. `peak_tensor_elems` is
  `max(intermediate, hidden)` for dense and `max(hidden x top_k / ep,
  moe_intermediate)` for MoE; the buffer count defaults to 2 and is the only
  free knob (`--activation-buffers`).
- The full batch is materialised (no chunked-prefill assumption), so the
  `HBF_ONLY` (h=2, 32 GB) b64 rows no longer fit: `A1_B1`/`A2`/`A3` x
  {dense, moe} are `CAPACITY_INFEASIBLE`. Rows within 10% of the budget are
  `FEASIBLE_TIGHT` and still run.
- Runtime: `HBFTypes::ComputeHbmLedger` re-adds the same numbers at load time.
  Over budget, or under 10% headroom, prints one `[HBM] WARNING` line on stderr
  and writes one row per rank to `capacity_ledger.csv` beside `hbf_stats.csv`
  (`SIMAI_CAPACITY_STATS` overrides the path). The ledger never fails a run:
  KV and activation are estimates, and `hbf_stats.csv` keeps its 52-column
  contract.
- `run_core_matrix.py` skips `CAPACITY_INFEASIBLE` rows by default;
  `--allow-infeasible` restores the old behaviour.

## 3. Canonical configuration keys

The file is a flat `key value` text file. Unknown keys (including every legacy key) fail
the load and the error names the replacement. Bandwidths are **bytes per second**
(`96GB/s` is accepted); `_us` suffixes are converted to nanoseconds.

| Key | Default | Notes |
|---|---|---|
| `mode` | DISABLED | `HBM_ONLY` / `HBF_ONLY` / `HBM_HBF_HYBRID` |
| `stacks_per_node` | 1 | node-level HBF device (stack) count, must be >= 1; `HBM_ONLY` writes one inert block |
| `channels_per_stack` | host_channels / stacks | host channels per stack (Grade 1=8, Grade 2/3=16); x stacks must equal `host_channels` |
| `capacity_per_stack_bytes` | required | >512 GiB is labeled as multi-device equivalent capacity |
| `speed_grade` | 2 | OCP grade, validated and recorded |
| `host_channels` | 16 | Grade 2 reference |
| `host_channel_read_bandwidth_Bps` | interface/channels | must agree with the interface total |
| `host_interface_read_bandwidth_Bps` | 1.536e12 | OCP Grade 2 peak |
| `page_size_bytes` | 4096 | must be a multiple of 64 |
| `banks_per_channel` | 16 | |
| `nand_sense_service_time_us` | 4.0 | page-read time; anchored on Kioxia XL-Flash (16 dies -> 262 GB/s, exactly `16 ch x 16 banks x 4 KiB / 4 µs`). OCP publishes no numeric value; the retired 2.0 default had no source |
| `same_bank_sense_interval_us` | = service | assumption |
| `cache_buffers_per_bank` | 2 | capacity only, never extra concurrency |
| `cache_buffer_size_bytes` | = page size | rejected when it differs |
| `cache_hit_latency_ns` | 0 | |
| `cache_replacement_policy` | `lru` | only `lru` |
| `mocs_supported_encoding` / `mocs_selected_encoding` | null | `0x0,0x7..0xD`, selected ≤ supported |
| `max_outstanding_commands` | `unbounded` | integer or `unbounded`; cannot be combined with encodings |
| `internal_fill_bandwidth_Bps` | 0 | 0 means not modeled |
| `gpu_to_hbf_link_bandwidth_Bps` | 0 | 0 means not modeled (default: the Host Interface already covers the stack) |
| `write_bandwidth_Bps` / `write_latency_ns` | 8e9 / 50000 | write path is a project scenario, outside the spec |
| `hbm_cache_capacity_bytes_per_gpu` / `staging_bytes_per_gpu` | 0 | project HBM bookkeeping |
| `hbm_capacity_bytes_per_gpu` / `reserve_bytes_per_gpu` / `hbm_resident_weight_bytes_per_gpu` / `kv_bytes_per_gpu` / `activation_bytes_per_gpu` | 0 | HBM capacity ledger v2 (section 2.6); active when capacity and reserve are both present |
| `weight_manifest_dir` / `stats_csv` | — | manifest directory and statistics output |

Removed keys (loading them is an error): `read_bandwidth_bytes_per_ns`, `read_latency_ns`,
`read_latency_us`, `channels_per_node`, `page_bytes`, `capacity_per_node`,
`capacity_per_node_bytes`, `page_buffers_per_bank`, `mocs_credits`,
`link_bandwidth_bytes_per_ns_per_gpu`, `write_bandwidth_bytes_per_ns`,
`hbm_cache_capacity_per_gpu`.

## 3.5 CPU overflow tier (project extension, outside spec v1.0)

Weights that do not fit in the card's HBF can be placed in host DRAM. The tier is a
first-class resource in the same event timeline as HBF, not a generator-side rewrite.

**Two independent resources, never one aggregate:**

- per-rank CPU-GPU link calendar (`cpu_link_read_bandwidth_Bps`), owned by each GPU;
- per-node DRAM calendar (`cpu_tier_read_bandwidth_Bps`), shared by every GPU on the node.

A block is ready at `max(link_ready, dram_ready) + cpu_link_latency_ns`. Compute is
gated on that tick exactly like an HBF miss, so the arm is gate-then-compute in both
cases.

| Key | Meaning | Scope | Default |
|---|---|---|---|
| `cpu_tier_capacity_bytes_per_node` | host DRAM budget for spilled weights; `unlimited` disables the check | node | `unlimited` |
| `cpu_tier_read_bandwidth_Bps` | node-aggregate DRAM read bandwidth | node | unset |
| `cpu_link_read_bandwidth_Bps` | per-GPU link read bandwidth | rank | unset |
| `cpu_link_latency_ns` | fixed link latency | rank | 0 |
| `cpu_overflow_policy` | placement policy; only `hbf_first` is accepted | global | `hbf_first` |
| `cpu_tier_stats_csv` | CPU tier statistics output (`SIMAI_CPU_TIER_STATS` overrides) | global | empty |

Capacity, DRAM bandwidth and link bandwidth must be configured together; a partial block is
rejected at load time. Capacity itself may be `unlimited` (the default for the overflow
study, which varies bandwidth rather than how much host memory exists) or an explicit byte
value when the capacity check is the question. A weight manifest that marks a block
`tier cpu` while the tier is unconfigured aborts the run instead of serving that block for
free.

**Placement.** Each manifest line may carry `tier cpu` (default `hbf`). The generator
decides the split from the per-GPU capacity and writes it into the manifest; the simulator
only reads it, so a run is reproducible from its manifest alone. An unknown tier value is
an error.

**Gates.** `f = cpu_bytes / total_weight_bytes` and `f* = cpu_link_read_bandwidth_Bps /
hbf_per_gpu_bandwidth`. Above `f*` the host link, not HBF, sets the service time
(`f* ≈ 3.05%` at PCIe Gen5 x16 with four HBF stacks). `run_single_card.py` records both
values per run and offers `--fail-on-cpu-overflow` for configurations that must stay
inside the HBF-dominated region.

**Statistics.** A separate `cpu_tier_stats.csv` keeps `hbf_stats.csv` at its
52-column contract. It has node rows and rank rows:

- node rows: `cpu_read_bytes`, `link_busy_ns`, `dram_busy_ns`, `link_utilization`,
  `dram_utilization`, `link_wait_ns`, `dram_wait_ns`, `capacity_bytes`,
  `resident_bytes`, `elapsed_ns`, `read_latency_p50_ns`, `read_latency_p99_ns`
  (latencies come from the same deterministic sampler the HBF columns use);
- rank rows: per-GPU `cpu_read_bytes`, `link_busy_ns`, `link_wait_ns` and
  `resident_bytes` (the bytes that rank spilled), with node-level media columns
  left at zero, mirroring how `hbf_stats.csv` splits node and rank rows. With eight
GPUs per node the link binds first (8 × 64 GB/s < ~717 GB/s DRAM), so
`link_utilization > dram_utilization` is expected.

There is no eviction column: the tier reads DRAM directly and keeps no cache, so
`resident_bytes` (the spilled bytes) is the only residency number.

**Not modeled:** NUMA domains, DDR5 read/write asymmetry, CPU last-level cache, PCIe
protocol details (TLP/credit/retry), the write path, and the dataflow path's `home cpu`
(still fails closed with `CpuDramTier/RemoteTier unsupported`).

## 4. Statistics

The statistics CSV is schema v2: `model_version` is `spec-v1.1-stack` and `row_type` is
`node`, `channel` or `rank`.

- Utilizations are reported separately: `host_interface_utilization` (Σ channel busy /
  (channels × window)) and `nand_sense_utilization` (Σ bank Sense busy / (banks × window)),
  with `elapsed_ns` as the window.
- Byte conservation: `host_read_bytes` and `nand_sensed_bytes` are accumulated
  independently, and `media_amplification = nand_sensed_bytes / host_read_bytes`.
- Hit accounting: `cache_hit_commands`, `cache_miss_commands`, `cache_hit_rate_commands`,
  `cache_hit_bytes`, `cache_miss_requested_bytes`, `cache_hit_rate_bytes`. Commands whose
  fill is still pending count on the miss side.
- Latencies: `bank_queue_wait_*` and `read_latency_*` provide mean/p50/p99 from a
  deterministic sampler capped at 256k samples.
- MOCS: `mocs_mode`, `mocs_peak_outstanding`, `mocs_mean_outstanding`, `mocs_stall_ns`.
- `channel` rows carry `channel_read_bytes`, `channel_busy_ns`, `channel_utilization`.
- `rank` rows keep project counters such as `weight_wait_ns`, prefetch accounting and HBM
  cache fill/eviction bytes.

`aggregate_read_utilization` has been removed; scripts that still read it fail loudly with
a KeyError by design.

## 5. Conformance tests

`scripts/hbf/run_microbenchmarks.sh` builds and runs `hbf_microbench`, covering the ten
logical tests of spec §9 plus randomized range/per-page equivalence, legacy-key rejection,
MOCS encoding limits (`0x0` means one outstanding command) and byte-conservation checks on
the emitted CSV.

## 6. Relationship to operator-level dataflow

The repository exposes exactly two branches: frozen `legacy` and active high-fidelity
`dataflow`.  `dataflow` always requires schema-v1 `dataflow_dir` assets, SimAI/ns-3
capture at `MTU=1024` (`SIMAI_DATAFLOW_HIGH_FIDELITY=1`) or offline `dataflow_replay`,
and records `branch=dataflow` on manifests/trials.  Missing assets or legacy markers
fail closed; there is no silent fallback.  Model-specific private HBF engines and
published-alignment branches have been removed and archived under
`scripts/hbf/archive/removed_branches/`.

Under dataflow schema v1 HBF is just one tier with `kind=hbf`: weight tensors
declare `home hbf, cacheable 1` and HBM acts as their cache through
`GPUWeightCache`. The op-level manifests refine "when to read, how much, and
whether to prefetch" from layer granularity to operator granularity, without
changing the four-resource model in this document:

- per-block completion stays `max(admission, NAND, Host Interface, optional link/fill)`;
- dataflow introduces no aggregate bandwidth knob;
- `SIMAI_HBF_CONFIG` and the `hbf_stats.csv` contract are unchanged.

The two HBM-related flags are defined in the dataflow document:
`SIMAI_ACTIVATION_BLOCKING` and `SIMAI_HBM_FILL_BILLING`. See
[dataflow-schema.md](dataflow-schema.md).
