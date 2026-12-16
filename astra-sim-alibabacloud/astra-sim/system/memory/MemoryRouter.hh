/******************************************************************************
Operator-level memory router (dataflow schema v1).

Responsibilities:
  - resolve tensor reads against the tier table (HBM today, HBF for weights)
  - keep a per-rank HBM read/write calendar so activation/KV bandwidth is
    accounted without double-billing the compute roofline
  - translate op inputs into HBF weight blocks and expose one readiness tick
  - emit dataflow_stats.csv

The home -> cache hierarchy is expressed by the schema: weights have
`home hbf, cacheable 1` and the existing GPUWeightCache acts as the HBM cache.
*******************************************************************************/

#ifndef __ASTRA_SIM_SYSTEM_MEMORY_ROUTER_HH__
#define __ASTRA_SIM_SYSTEM_MEMORY_ROUTER_HH__

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "astra-sim/system/Common.hh"

namespace AstraSim {
class Sys;
namespace Dataflow {
class Manifest;
struct OpSpec;
struct TensorSpec;
}  // namespace Dataflow

namespace HBF { struct WeightBlock; }

namespace Memory {

struct DetailedHbmRank;
enum class HbmTraffic { Weight, Kv, Activation, Workspace, Staging, Count };

// v1 placeholders for tiers that parse in memory_topology.txt but have no
// calendar on this path. The CPU overflow tier is implemented for the
// layer-granular HBF path (system/hbf/CpuDramTier.{hh,cc}, driven by
// NodeHBFPool); the dataflow path keeps failing closed on `home cpu` so there
// is exactly one placement authority. RemoteTier remains a schema-only name.
class CpuDramTier {
 public:
  CpuDramTier() = delete;
  // Implemented in system/hbf/CpuDramTier.hh; reachable through NodeHBFManager.
  static bool Supported() { return false; }
};

class RemoteTier {
 public:
  RemoteTier() = delete;
  static bool Supported() { return false; }
};

// v1 residency cache: a dataflow tensor id maps 1:1 to an HBF weight block, so
// the existing GPUWeightCache (keyed by block_id) already provides the
// tensor-level HBM cache. MemoryRouter performs the id translation and keeps
// the generic ResidencyCache interface for future multi-tier keys.

struct BatchScaling {
  enum class Mode { Legacy, Analytical, Trace };
  struct TokenSpan {
    uint64_t req_id = 0;
    uint32_t token_pos_start = 0;
    uint32_t token_count = 0;
  };
  Mode mode = Mode::Legacy;
  double token_scale = 1.0;
  double kv_read_scale = 1.0;
  double kv_write_scale = 1.0;
  double moe_weight_scale = 1.0;
  std::vector<TokenSpan> token_spans;
  uint32_t num_experts = 128;
  uint32_t top_k = 8;
  uint32_t ep_size = 1;
  uint32_t ep_rank = 0;
  uint64_t routing_seed = 42;
};

struct RouterCounters {
  uint64_t hbm_read_bytes = 0;
  uint64_t hbm_write_bytes = 0;
  uint64_t hbm_read_busy_ns = 0;
  uint64_t hbm_write_busy_ns = 0;
  uint64_t activation_reads = 0;
  uint64_t weight_hits = 0;
  uint64_t weight_fetches = 0;
  uint64_t op_waits = 0;
  uint64_t op_wait_ns = 0;
  uint64_t prefetch_issued = 0;
  uint64_t prefetch_useful = 0;
  uint64_t prefetch_late = 0;
  uint64_t prefetch_wasted = 0;
  uint64_t prefetch_issued_bytes = 0;
  uint64_t prefetch_useful_bytes = 0;
  uint64_t prefetch_late_bytes = 0;
  uint64_t prefetch_wasted_bytes = 0;
  uint64_t prefetch_evicted_bytes = 0;
  uint64_t prefetch_balance_bytes = 0;
  // HBM-side lookahead channel: KV slices and HBM-resident weight reads are
  // issued while the previous op computes, so the consumer finds the bytes
  // already in the L2-side buffer instead of paying a serialized HBM read at
  // the layer head. useful = consumed from a completed lookahead, late = the
  // consumer had to wait for an in-flight lookahead.
  uint64_t kv_prefetch_issued = 0;
  uint64_t kv_prefetch_useful = 0;
  uint64_t kv_prefetch_late = 0;
  uint64_t kv_prefetch_wasted = 0;
  uint64_t kv_prefetch_issued_bytes = 0;
  uint64_t kv_prefetch_useful_bytes = 0;
  uint64_t kv_prefetch_late_bytes = 0;
  uint64_t kv_prefetch_wasted_bytes = 0;
  uint64_t weight_prefetch_issued = 0;
  uint64_t weight_prefetch_useful = 0;
  uint64_t weight_prefetch_late = 0;
  uint64_t weight_prefetch_wasted = 0;
  uint64_t weight_prefetch_issued_bytes = 0;
  uint64_t weight_prefetch_useful_bytes = 0;
  uint64_t weight_prefetch_late_bytes = 0;
  uint64_t weight_prefetch_wasted_bytes = 0;
  uint64_t lookahead_peak_bytes = 0;
};

class MemoryRouter {
 public:
  static MemoryRouter& Instance();

  void Configure(uint32_t total_ranks, bool ns3);
  // Each Sys owns its own Workload/Manifest instance, so manifests are
  // registered per rank instead of sharing a single pointer.
  void RegisterManifest(uint32_t rank, const Dataflow::Manifest* manifest,
                        uint32_t passes, Sys* sys, bool request_scoped = false);
  bool HbmDrained(uint32_t rank, const std::function<void()>& callback);
  bool detailed() const { return model_ != "bandwidth"; }
  bool enabled() const { return enabled_; }
  void SetActivationBlocking(bool on) { activation_blocking_ = on; }
  void SetFillWriteBilling(bool on) { fill_write_billing_ = on; }
  bool activation_blocking() const { return activation_blocking_; }
  bool fill_write_billing() const { return fill_write_billing_; }
  bool hbm_weight_billing() const { return hbm_weight_billing_; }
  // Fraction of an op's compute that may start before its last input lands.
  // 0 keeps the strictly serial gate; SIMAI_OP_OVERLAP_ALPHA sets it.
  double op_overlap_alpha() const { return op_overlap_alpha_; }

  // Returns true when every input of `op` is ready at `now`. Otherwise the
  // callback is registered on the Sys event queue and invoked when the last
  // input becomes ready. `ready_tick` is an estimate only in bandwidth mode.
  bool EnsureOpInputsReady(const Dataflow::OpSpec& op, uint32_t rank, Tick now,
                           Sys* sys, const std::function<void()>& callback,
                           Tick* ready_tick,
                           std::optional<uint32_t> pass = std::nullopt,
                           std::optional<uint64_t> request = std::nullopt,
                           const BatchScaling* scaling = nullptr);

  // Byte-only accounting for kernels whose measured duration already includes
  // device memory time (timing_scope=kernel_e2e).  Counters move, calendars
  // do not: the op must not be gated or delayed twice.
  void AuditOpInputs(const Dataflow::OpSpec& op, uint32_t rank);
  void SetPass(uint32_t rank, uint32_t pass);
  void RecordKvWrites(const Dataflow::OpSpec& op, uint32_t rank, Tick now,
                      bool audit_only = false,
                      std::optional<uint32_t> pass = std::nullopt,
                      std::optional<uint64_t> request = std::nullopt,
                      const BatchScaling* scaling = nullptr);
  uint64_t PeakHbmActive(uint32_t rank) const;
  // Tensor sizes use logical keys (without the KV read/write suffix).
  // Allocation is atomic on one rank. Callers coordinating multiple ranks
  // must roll back earlier reservations if any rank cannot fit.
  uint64_t RequestTensorCapacity(uint32_t rank) const;
  bool ReserveRequestTensors(uint32_t rank, uint64_t request,
                             const std::map<std::string, uint64_t>& sizes);
  void ReleaseRequestTensors(uint32_t rank, uint64_t request);
  bool RequestTensorsDrained(uint32_t rank, uint64_t request,
                             const std::function<void()>& callback);
  void TransferRequestKv(uint32_t rank, uint64_t request,
                         const std::map<std::string, uint64_t>& spans, bool write,
                         std::function<void()> completion);
  Tick ReadKvForHandoff(uint32_t rank, uint64_t bytes, Tick now);
  Tick WriteReceivedKv(uint32_t rank, uint64_t bytes, Tick now);
  void DetailedKvHandoff(uint32_t rank, uint64_t bytes, bool write,
                         std::function<void()> completion);

  // Dependency-driven prefetch of the HBF-backed inputs of `op`. Weight
  // tensors are persistent, so no producer dependency is required; the cache
  // capacity and LRU still bound how far ahead the prefetch can run.
  void PrefetchOp(const Dataflow::OpSpec& op, uint32_t rank, Tick now,
                  Tick consumer_est);

  // Full prefetch driver used by Workload at the previous op's compute start:
  // prefetches every HBF/CPU weight of `op` that staging admits plus the KV
  // slices and HBM-resident weights of the same op through the lookahead
  // channel. `consumer_pass` is the pass index the consumer will use for its
  // bytes formula, so prefetch and demand reads agree byte-for-byte.
  // SIMAI_DATAFLOW_PREFETCH_POLICY=legacy restores the old single-block path.
  void PrefetchNextOp(const Dataflow::OpSpec& op, uint32_t rank, Tick now,
                      Tick consumer_est, uint32_t consumer_pass = 0,
                      std::optional<uint64_t> request = std::nullopt);

  void WriteStats();
  const RouterCounters& counters(uint32_t rank) const;

 private:
  MemoryRouter();
  MemoryRouter(const MemoryRouter&);
  MemoryRouter& operator=(const MemoryRouter&);

  struct Calendar {
    Tick available = 0;
    uint64_t busy_ns = 0;
  };

  Tick AdvanceRead(uint32_t rank, uint64_t bytes, Tick now);
  Tick AdvanceWrite(uint32_t rank, uint64_t bytes, Tick now);
  std::function<Tick(uint64_t, Tick)> FillWriter(uint32_t rank);
  Tick ConsumeTensorRead(const Dataflow::TensorSpec& tensor, uint32_t rank,
                         Tick now, uint32_t pass);
  void WriteStatsLocked(const std::string& path);
  void ConfigureDetailedRank(uint32_t rank, uint32_t passes, Sys* sys, bool request_scoped);
  bool EnsureDetailedInputs(const Dataflow::OpSpec& op, uint32_t rank, Tick now,
                            uint32_t pass, const std::function<void()>& callback,
                            std::optional<uint64_t> request,
                            const BatchScaling* scaling = nullptr);
  void NotifyRequestDrained(uint32_t rank, uint64_t request);
  void CompleteRequestKvWrite(uint32_t rank, std::optional<uint64_t> request,
                              const std::string& key);
  void DetailedWeight(uint32_t rank, const HBF::WeightBlock& block, bool prefetch,
                      std::function<void()> completion);
  void SubmitDetailed(uint32_t rank, uint64_t address, uint64_t bytes, bool write,
                      Tick arrival, HbmTraffic traffic, std::function<void()> completion,
                      const char* detail_tag = nullptr);
  bool PrefetchLookahead(uint32_t rank, const std::string& key, uint64_t address,
                         uint64_t bytes, bool kv, Tick now, Tick consumer_est);
  void WakeDetailed(uint32_t rank, Tick when);
  void WriteDetailedStats(const std::string& path);
  std::string model_ = "bandwidth";
  std::vector<std::shared_ptr<DetailedHbmRank>> detailed_ranks_;

  bool enabled_ = false;
  bool activation_blocking_ = false;
  bool fill_write_billing_ = false;
  // Charge resident weight reads to the HBM calendar in HBM_ONLY. Without it a
  // decode step has no weight-read term at all, so a b=1 step looks as cheap as
  // its FLOPs instead of being bound by streaming the activated experts out of
  // HBM. Default on; SIMAI_HBM_WEIGHT_BILLING=0 restores the old behaviour.
  bool hbm_weight_billing_ = true;
  // 0 = serial gate (pre-overlap behaviour); 1 = leverage the whole
  // first-input-to-last-input spread. Chunked manifests cap the spread at the
  // real per-chunk cadence, unchunked ones leave alpha as a pure bound.
  double op_overlap_alpha_ = 0.0;
  // SIMAI_DATAFLOW_PREFETCH_POLICY=legacy keeps the historical "one block per
  // op, one in flight" behaviour for A/B; anything else is the full policy.
  bool prefetch_full_ = true;
  // A lookahead is only admitted when the previous op leaves at least this
  // fraction of the read time as window; otherwise it would always be late.
  double prefetch_lead_ratio_ = 0.5;
  bool stats_written_ = false;
  uint32_t total_ranks_ = 0;
  std::vector<const Dataflow::Manifest*> manifests_;
  std::vector<Calendar> hbm_read_;
  std::vector<Calendar> hbm_write_;
  std::vector<RouterCounters> counters_;
  std::vector<uint32_t> passes_;
  std::vector<std::map<std::string, Tick> > kv_writes_;
  // tensor_id -> prefetch completion tick, per rank.
  std::vector<std::map<std::string, Tick> > prefetched_;
};

}  // namespace Memory
}  // namespace AstraSim

#endif  // __ASTRA_SIM_SYSTEM_MEMORY_ROUTER_HH__
