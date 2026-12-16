#include "astra-sim/system/memory/PrefetchScheduler.hh"

#include <cmath>
#include <sstream>

namespace AstraSim {
namespace Memory {

PrefetchDecision PrefetchScheduler::Evaluate(uint64_t bytes,
                                             uint64_t free_bytes,
                                             uint64_t evictable_bytes,
                                             uint64_t window_ns,
                                             double host_bytes_per_ns,
                                             double lead_ratio) {
  PrefetchDecision decision;
  decision.bytes = bytes;
  if (bytes == 0) {
    decision.reason = "empty";
    return decision;
  }
  if (free_bytes + evictable_bytes < bytes) {
    decision.reason = "no_cache_space";
    return decision;
  }
  if (host_bytes_per_ns <= 0.0) {
    decision.reason = "no_bandwidth";
    return decision;
  }
  decision.estimated_ns =
      static_cast<uint64_t>(std::ceil(static_cast<double>(bytes) /
                                      host_bytes_per_ns));
  if (lead_ratio < 0.0) {
    lead_ratio = 0.0;
  }
  const double required =
      static_cast<double>(decision.estimated_ns) * lead_ratio;
  if (static_cast<double>(window_ns) < required) {
    decision.reason = "window_too_short";
    return decision;
  }
  decision.issue = true;
  decision.reason = "ok";
  return decision;
}

bool PrefetchScheduler::CheckConservation(uint64_t issued, uint64_t useful,
                                          uint64_t late, uint64_t wasted,
                                          uint64_t inflight,
                                          std::string* error) {
  const uint64_t accounted = useful + late + wasted + inflight;
  if (issued != accounted) {
    if (error != nullptr) {
      std::ostringstream stream;
      stream << "prefetch bytes not conserved: issued=" << issued
             << " useful=" << useful << " late=" << late
             << " wasted=" << wasted << " inflight=" << inflight
             << " accounted=" << accounted;
      *error = stream.str();
    }
    return false;
  }
  return true;
}

}  // namespace Memory
}  // namespace AstraSim