/******************************************************************************
GPU-local HBM weight cache for HBM_HBF_HYBRID experiments.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_GPU_WEIGHT_CACHE_HH__
#define __ASTRA_SIM_HBF_GPU_WEIGHT_CACHE_HH__

#include <cstdint>
#include <map>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

enum class CacheLookupStatus {
  MISS = 0,
  HIT = 1,
  INFLIGHT = 2,
};

struct CacheLookupResult {
  CacheLookupStatus status = CacheLookupStatus::MISS;
  Tick ready_tick = 0;
  bool prefetched = false;
};

class GPUWeightCache {
 public:
  GPUWeightCache(uint64_t capacity_bytes, Tick now);

  CacheLookupResult Lookup(uint64_t block_id, uint64_t bytes, Tick now,
                           bool consumer);
  bool Reserve(uint64_t block_id, uint64_t bytes, Tick ready_tick, Tick now,
               bool prefetch);
  void Pin(uint64_t block_id);
  void Unpin(uint64_t block_id);
  bool Contains(uint64_t block_id, Tick now) const;
  // Bytes that can be reclaimed by LRU right now (not pinned, fill done).
  uint64_t EvictableBytes(Tick now) const;

  uint64_t capacity_bytes() const { return capacity_bytes_; }
  uint64_t used_bytes() const { return used_bytes_; }
  const HBFCounters& counters() const { return counters_; }
  HBFCounters* mutable_counters() { return &counters_; }

 private:
  struct Entry {
    uint64_t bytes = 0;
    Tick ready_tick = 0;
    Tick last_use = 0;
    bool prefetched = false;
    bool used = false;
    bool pinned = false;
  };

  bool EvictFor(uint64_t required_bytes, Tick now, bool prefetch_only);
  void EvictEntry(std::map<uint64_t, Entry>::iterator it);

  uint64_t capacity_bytes_;
  uint64_t used_bytes_;
  std::map<uint64_t, Entry> entries_;
  HBFCounters counters_;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_GPU_WEIGHT_CACHE_HH__
