/******************************************************************************
Dependency-driven prefetch decision helper (dataflow schema v1).

The scheduler is deliberately pure: it decides whether a weight prefetch is
worth issuing given the remaining window, the free HBM cache space and the HBF
host-interface bandwidth. Execution and accounting stay in MemoryRouter.

Weight tensors are persistent (`producer = -1`), so the DAG dependency check is
satisfied by construction; activation prefetch is out of scope in v1.
*******************************************************************************/

#ifndef __ASTRA_SIM_SYSTEM_MEMORY_PREFETCH_SCHEDULER_HH__
#define __ASTRA_SIM_SYSTEM_MEMORY_PREFETCH_SCHEDULER_HH__

#include <cstdint>
#include <string>

namespace AstraSim {
namespace Memory {

struct PrefetchDecision {
  bool issue = false;
  uint64_t bytes = 0;
  uint64_t estimated_ns = 0;
  const char* reason = "ok";
};

class PrefetchScheduler {
 public:
  // `window_ns` is the time until the consumer is expected to need the data
  // (for weight prefetch this is the current op's compute duration).
  // `host_bytes_per_ns` is the HBF host-interface transfer rate.
  // `evictable_bytes` counts cache bytes the LRU may reclaim right now; a
  // prefetch may evict finished, unpinned entries instead of requiring free
  // space, otherwise a small cache would disable prefetch entirely.
  static PrefetchDecision Evaluate(uint64_t bytes, uint64_t free_bytes,
                                   uint64_t evictable_bytes,
                                   uint64_t window_ns,
                                   double host_bytes_per_ns,
                                   double lead_ratio);

  // Byte-level conservation: issued == useful + late + wasted + inflight.
  static bool CheckConservation(uint64_t issued, uint64_t useful, uint64_t late,
                                uint64_t wasted, uint64_t inflight,
                                std::string* error);
};

}  // namespace Memory
}  // namespace AstraSim

#endif  // __ASTRA_SIM_SYSTEM_MEMORY_PREFETCH_SCHEDULER_HH__