/******************************************************************************
Node-local HBF resource manager shared by all GPU ranks on a node.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_NODE_HBF_POOL_HH__
#define __ASTRA_SIM_HBF_NODE_HBF_POOL_HH__

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/CpuDramTier.hh"
#include "astra-sim/system/hbf/GPUWeightCache.hh"
#include "astra-sim/system/hbf/HBFController.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"
#include "astra-sim/system/hbf/WeightPlacement.hh"

namespace AstraSim {
class Sys;
namespace HBF {

class NodeHBFPool {
 public:
  NodeHBFPool(const HBFParams& params, Tick now);
  HBFServiceResult ScheduleRead(uint32_t local_rank,
                                const std::vector<WeightBlock>& blocks,
                                Tick now);
  HBFServiceResult ScheduleWrite(uint32_t local_rank, uint64_t bytes, Tick now);
  // Host DRAM overflow tier. Throws when the tier is not configured, so a
  // manifest that references `tier cpu` cannot be served for free.
  CpuReadResult ScheduleCpuRead(uint32_t local_rank, uint64_t bytes, Tick now);
  HBFController* controller() { return &controller_; }
  const HBFController* controller() const { return &controller_; }
  CpuDramTier* cpu_tier() { return cpu_.get(); }
  const CpuDramTier* cpu_tier() const { return cpu_.get(); }

 private:
  HBFParams params_;
  HBFController controller_;
  std::unique_ptr<CpuDramTier> cpu_;
};

class NodeHBFManager {
 public:
  static NodeHBFManager& Instance();

  void Initialize(uint32_t total_ranks, uint32_t gpus_per_node);
  bool enabled() const { return enabled_; }
  MemoryMode mode() const { return params_.mode; }
  bool is_hbm_only() const { return params_.mode == MemoryMode::HBM_ONLY; }
  bool is_hybrid() const {
    return params_.mode == MemoryMode::HBM_HBF_HYBRID;
  }
  bool cpu_tier_enabled() const { return params_.CpuTierConfigured(); }
  const HBFParams& params() const { return params_; }

  bool EnsureLayerReady(uint64_t layer_id, uint32_t rank, Tick now, Sys* sys,
                        const std::function<void()>& callback);
  // Tensor-level entry point used by the dataflow router. Computes the ready
  // tick and pins the fetched blocks; the caller owns the completion event.
  bool EnsureBlocksReady(const std::vector<WeightBlock>& blocks, uint32_t rank,
                         Tick now, Tick* ready_tick, uint64_t* fetched_bytes,
                         bool prefetch = false,
                         const std::function<Tick(uint64_t, Tick)>& fill = {});
  Tick FetchDataflowBlock(const WeightBlock& block, uint32_t rank, Tick now,
                          bool prefetch);
  bool FindBlock(uint64_t layer_id, uint64_t block_id, uint32_t rank,
                 WeightBlock* out) const;
  uint64_t cache_free_bytes(uint32_t rank) const;
  uint64_t cache_evictable_bytes(uint32_t rank, Tick now) const;
  uint64_t wasted_prefetch_bytes(uint32_t rank) const;
  void PrefetchLayer(uint64_t layer_id, uint32_t rank, Tick now, Sys* sys);
  void ReleaseLayer(uint64_t layer_id, uint32_t rank);
  // Drops the consumer pin of one cache key. The dataflow path has no
  // post-compute release hook, and a chunked weight stream takes one pin per
  // chunk, so the router must release its own keys once the bytes are in.
  void UnpinBlock(uint64_t block_id, uint32_t rank);
  uint64_t LayerWeightBytes(uint64_t layer_id, uint32_t rank) const;

  void WriteStats();
  bool capacity_feasible() const { return capacity_feasible_; }
  // HBM occupancy ledger priced from the resolved config. `configured()` is
  // false for hand-written configs that carry no capacity keys.
  const HbmLedger& hbm_ledger() const { return hbm_ledger_; }

 private:
  NodeHBFManager();
  NodeHBFManager(const NodeHBFManager&);
  NodeHBFManager& operator=(const NodeHBFManager&);

  bool ResolveFromEnvironment(uint32_t total_ranks, uint32_t gpus_per_node);
  uint32_t NodeOf(uint32_t rank) const { return rank / params_.gpus_per_node; }
  uint32_t LocalRankOf(uint32_t rank) const {
    return rank % params_.gpus_per_node;
  }
  HBFServiceResult SubmitBlocks(uint32_t rank,
                                const std::vector<WeightBlock>& blocks,
                                Tick now, bool prefetch,
                                const std::function<Tick(uint64_t, Tick)>& fill = {},
                                bool reserve_cache = true);
  void WriteStatsLocked(const std::string& path);
  void WriteCpuTierStatsLocked(const std::string& path);
  void WriteCapacityStatsLocked(const std::string& path);
  // The ledger never fails a run: KV and activation are estimates, so the run
  // is allowed to produce numbers while stderr says the budget does not close.
  void WarnHbmLedger() const;
  std::string CapacityStatsPath() const;

  bool initialized_;
  bool enabled_;
  bool capacity_feasible_;
  bool stats_written_;
  HBFParams params_;
  HbmLedger hbm_ledger_;
  std::vector<NodeHBFPool*> pools_;
  std::vector<GPUWeightCache*> caches_;
  std::vector<WeightPlacement*> placements_;
  std::vector<uint64_t> layer_wait_start_;
  std::mutex mutex_;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_NODE_HBF_POOL_HH__
