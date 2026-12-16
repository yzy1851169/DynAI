# SimAI Environment Variables Reference

> [中文版](../CN/configuration/env-variables.md)

## Simulation Environment Variables

These variables control the behavior of `SimAI_simulator` (ns3 mode).

| Variable | Default | Unit | Scope | Description |
|---|---|---|---|---|
| `AS_SEND_LAT` | Not set (use table) | **nanoseconds (ns)** | entry.h (ns3 frontend) | Override per-flow send latency. Highest priority — overrides all send_lat_table lookups. |
| `AS_NVLS_ENABLE` | `0` | - | MockNcclGroup.cc | Enable NVLS algorithm for AllReduce (H20/H100/H800/B200) |
| `AS_NVLSTREE_ENABLE` | `0` | - | MockNcclGroup.cc | Enable NVLS Tree algorithm |
| `AS_PXN_ENABLE` | `0` | - | MockNcclGroup.cc | Enable PXN cross-node proxy |
| `AS_LOG_LEVEL` | `INFO` | - | System-wide | Log verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `SIMAI_ACTIVATION_BLOCKING` | `0` | - | MemoryRouter.cc | Make activation reads block the op instead of streaming alongside it (upper bound) |
| `SIMAI_OP_OVERLAP_ALPHA` | `0` | - | MemoryRouter.cc | Fraction of an op's `compute_ns` allowed to start before its last input lands: `0` is the serial gate, `1` hides as much of the wait as the input cadence allows. Calendars, bytes and counters are unchanged; only the compute start tick moves |
| `SIMAI_HBM_FILL_BILLING` | `0` | - | MemoryRouter.cc | Charge the HBF->HBM fill bytes to the HBM write calendar |
| `SIMAI_HBM_WEIGHT_BILLING` | `1` | - | MemoryRouter.cc | In `HBM_ONLY`, charge resident weight reads to the HBM read calendar and gate the op on them. Set `0` to reproduce the pre-model behaviour where a resident weight costs nothing |
| `SIMAI_DATAFLOW_PREFETCH` | `1` | - | MemoryRouter.cc | Dependency-driven prefetch of the next op's HBF weights |
| `SIMAI_PREFETCH_LEAD_RATIO` | `0.5` | - | PrefetchScheduler.cc | Fraction of the consumer window a prefetch may lead |
| `SIMAI_DATAFLOW_STATS` | Not set | path | MemoryRouter.cc | Per-rank dataflow accounting CSV |

### HBM Weight Billing Details

`HBM_ONLY` keeps every weight resident, and before this switch that made an
op's weights free: the dataflow router counted a hit and moved on. A `b=1`
decode step is bound by streaming the activated experts out of HBM, so the
switch bills `tensor.bytes` on the per-rank HBM read calendar and gates the op
on the result. Measured on `A1_B1/moe/HBM_ONLY/b1/uniform decode` (TP2/EP4;
per-step time does not depend on the pass count, the A/B used an 8-pass copy of
the 512-step workload): **1.54 ms/step -> 4.10 ms/step**, which matches the
independent generator roofline (4.01 ms/step) within 2.5%.

### AS_SEND_LAT Details

**Unit: nanoseconds (ns)**. The send_lat_table default values range from 6000 to 22000 ns depending on algorithm, protocol, and link type.

| Example Value | Meaning |
|---|---|
| Not set | Use send_lat_table[algo][proto] (7200ns for Ring+LL+NVLINK, 22000ns for PAT+Simple+NET, etc.) |
| `AS_SEND_LAT=6` | 6 ns — effectively disables send latency (for fast testing) |
| `AS_SEND_LAT=7200` | 7200 ns = 7.2 us — matches Ring+LL+NVLINK table value |
| `AS_SEND_LAT=22000` | 22000 ns = 22 us — matches PAT+Simple+NET table value |

> **Warning**: Some older documentation (Tutorial.md) describes AS_SEND_LAT as "unit is us, default 6". This is inaccurate. The actual unit is **nanoseconds** as confirmed by code analysis and experiment.

#### Quick Commands

```bash
# Prerequisites
cd SimAI/ && ./scripts/build.sh -c ns3
python3 ./astra-sim-alibabacloud/inputs/topo/gen_Topo_Template.py --ro -g 8 -gt H20 -bw 200Gbps -nvbw 2400Gbps

# Baseline (use send_lat_table)
./bin/SimAI_simulator -t 8 -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf

# Override send latency (7200ns = Ring+LL+NVLINK table value)
AS_SEND_LAT=7200 ./bin/SimAI_simulator -t 8 \
  -w ./example/microAllReduce.txt \
  -n ./Rail_Opti_SingleToR_8g_8gps_200Gbps_H20 \
  -c ./astra-sim-alibabacloud/inputs/config/SimAI.conf
```

For full A/B experiment guide, see [Quick Start](../getting_started/quickstart.md#5-verify-as_send_lat-effect-ab-experiment).

## Steady-state Fast-Forward (Wormhole)

An optional packet-level fast-forward kernel implemented in
`ns-3-alibabacloud/simulation/src/point-to-point/model/wormhole.{h,cc}`.
It observes each flow's achieved sending rate, decides when the flow is in a
traffic steady-state, and skips that steady period instead of simulating every
packet. Skipping is only allowed when *every* flow of a link-disjoint partition
is steady, so no non-skipped flow can be starved.

**On by default.** The kernel only ever fast-forwards flows of at least
`SIMAI_WH_MIN_BYTES` (16 MiB), so workloads built from small messages — decode
steps, the 4 MiB TP/MoE flows of `A1_B1 b1` — are untouched: with the defaults
the produced artifacts are byte-for-byte identical to the packet-level-only
build. Disable it with `SIMAI_WORMHOLE=0` (or keep the counters but stop the
skipping with `SIMAI_WH_SKIP=0`).

| Variable | Default | Unit | Description |
|---|---|---|---|
| `SIMAI_WORMHOLE` | `1` | - | Observation layer (`[WH_STATS]` / `[WH_BARRIER]` / `[WH_RX]` / `[WH_PATH]` counters at exit). Set `0` for the pure packet-level build |
| `SIMAI_WH_SKIP` | `1` | - | Fast-forwarding on top of the observation layer; set `0` to observe without skipping |
| `SIMAI_WH_THETA` | `0.02` | - | Relative rate fluctuation accepted as steady, between two adjacent windows |
| `SIMAI_WH_SAMPLE_BYTES` | `4194304` | bytes | Minimum bytes one measurement window must carry (suppresses packet-granularity quantisation) |
| `SIMAI_WH_SAMPLE_NS` | `5000` | ns | Minimum duration of one measurement window |
| `SIMAI_WH_MIN_WINDOW_NS` | `20000` | ns | Lower bound on the window; also the detection lag floor |
| `SIMAI_WH_WINDOW` | `1` | - | Consecutive passing windows required to declare steady |
| `SIMAI_WH_MIN_BYTES` | `16777216` | bytes | Flows smaller than this never take part in a jump |
| `SIMAI_WH_MIN_SKIP_NS` | `20000` | ns | Jumps shorter than this are rejected |
| `SIMAI_WH_MAX_SKIP_NS` | `1000000` | ns | Jumps longer than this are rejected (`0` = no cap) |
| `SIMAI_WH_HORIZON` | `1` | - | Bound every jump by the earliest pending ASTRA-sim timer (see below) |
| `SIMAI_WH_VERIFY_STRICT` | `0` | - | Abort the run (`exit 2`, `[WH_VIOLATION]`) if a jump breaks byte conservation or the sender/receiver sequence invariant |
| `SIMAI_WH_LOG_QPS` | `0` | - | One `[WH]` line per completed flow |
| `SIMAI_WH_DEBUG` | `0` | - | Per-jump `[WH_DBG]` trace |

No environment variable is needed for a normal run. To reproduce results from
before this kernel existed, or to study packet-level tails, disable it:

```bash
SIMAI_WORMHOLE=0 ./bin/SimAI_simulator -w <workload> -n <topology> -c <SimAI.conf>
# batch runner: --no-wormhole (the flag is part of the resume fingerprint)
```

Measured with same-binary, back-to-back A/B (see
`results/hbf/report/wormhole_p0_gate.md`):

| Workload | Wall clock | ns-3 events | Simulated time | Per-flow FCT |
|---|---|---|---|---|
| A1_B1 b1 prefill | 7.4 s → **3.5 s** (2.1×) | −59.9% | +0.015% | — |
| B8 b16 prefill (64 GPUs) | 20.1 / 18.4 min → **9.7 / 13.2 min** (2.07× / 1.40×) | −62% / −21% | −0.22% / −0.21% | sum −0.22% / −0.09% |
| B2 b64 prefill (256 MB flows) | 21.5 min → **9.3 min** (2.31×) | −47.5% | +0.059% | sum +0.22% |

`SIMAI_WH_HORIZON=1` (default) refuses a jump that would extend past the next
pending ASTRA-sim timer, i.e. past the instant a new collective can start. That
is the conservative setting. Turning it off recovers the faster mode but lets a
new collective begin inside a skipped window:

On B8 b16 the flag blocks about 4% of the jump evaluations
(`skip_aborted` 1,070-1,125 of ~26k), but that workload has a large run-to-run
variance (four runs of the same config produced 0.95-2.36 G events), so its wall
clock cannot be used to price the flag. On A1_B1 b1 and B2 b64 the horizon never
binds: no timer is pending while a collective is in flight.

Aggregate timing stays within 0.15% and the per-flow FCT sum within 0.22%.
Individual flow completions do move slightly (the skipped bytes are
extrapolated at the measured steady-state rate); the fct file has no unique
flow id, so a cross-run per-flow tail cannot be isolated reliably. Use the
aggregate metrics, and do not use this mode for per-flow tail studies.

Determinism and invariants: two identical runs with the kernel enabled produce
byte-identical `ns3_fct_output_file.txt` / `ns3_pfc_output_file.txt` /
`ns3_trace_output_file.txt`, and `SIMAI_WH_VERIFY_STRICT=1` finishes with zero
`[WH_VIOLATION]` on both a single-node and a 64-GPU workload.

Do not mix runs made with and without `SIMAI_WH_SKIP` in the same comparison:
70% of the bytes are fast-forwarded, so the two modes are not
result-compatible at the flow level.

## SimCCL Integration Variables

SimCCL (the collective communication modeling layer) has its own environment variables. See:
- [SimCCL Environment Variables](../../SimCCL/docs/configuration/env-variables.md) — Standalone variables
- [SimCCL Integration Guide](../../SimCCL/docs/integration/integration-with-simai.md) — Cross-module variables

## Relationship with send_lat_table

The `send_lat_table` in `entry.h` provides per-(algorithm, protocol, link_type) send latency values. When `AS_SEND_LAT` is not set, each flow uses the table value matching its algorithm and protocol. When set, ALL flows use the override value.

For detailed analysis of the table mechanism, see [send-lat-analysis.md](send-lat-analysis.md).

---

> Last edited: 2026-06-25
