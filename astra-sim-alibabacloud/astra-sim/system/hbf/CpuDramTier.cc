#include "astra-sim/system/hbf/CpuDramTier.hh"

#include <algorithm>
#include <stdexcept>

namespace AstraSim {
namespace HBF {

CpuDramTier::CpuDramTier(const HBFParams& params, uint32_t gpus_per_node)
    : params_(params), gpus_per_node_(std::max<uint32_t>(1, gpus_per_node)) {
  if (!params_.CpuTierConfigured()) {
    throw std::runtime_error(
        "CpuDramTier requires capacity, DRAM bandwidth and link bandwidth");
  }
  link_.assign(gpus_per_node_, Calendar());
  rank_counters_.assign(gpus_per_node_, CpuRankCounters());
}

Tick CpuDramTier::Advance(Calendar* calendar, uint64_t bytes,
                          double bytes_per_ns, Tick now, uint64_t* wait_ns,
                          uint64_t* transfer_ns) {
  if (bytes == 0 || bytes_per_ns <= 0.0) {
    if (wait_ns != nullptr) {
      *wait_ns = 0;
    }
    if (transfer_ns != nullptr) {
      *transfer_ns = 0;
    }
    return now;
  }
  const Tick start = std::max(now, calendar->available);
  const Tick transfer =
      static_cast<Tick>(static_cast<double>(bytes) / bytes_per_ns);
  // At least one tick so a tiny read cannot complete instantaneously.
  const Tick effective = std::max<Tick>(1, transfer);
  if (wait_ns != nullptr) {
    *wait_ns = start - now;
  }
  if (transfer_ns != nullptr) {
    *transfer_ns = effective;
  }
  calendar->available = start + effective;
  calendar->busy_ns += effective;
  return calendar->available;
}

CpuReadResult CpuDramTier::ScheduleRead(uint32_t local_rank, uint64_t bytes,
                                        Tick now) {
  if (local_rank >= link_.size()) {
    throw std::runtime_error("CPU tier request rank exceeds gpus_per_node");
  }
  CpuReadResult result;
  result.bytes = bytes;
  result.link_latency_ns = params_.cpu_link_latency_ns;

  const Tick link_ready = Advance(&link_[local_rank], bytes,
                                  params_.CpuLinkBytesPerNs(), now,
                                  &result.link_wait_ns,
                                  &result.link_transfer_ns);
  // Every GPU on the node shares this one media calendar.
  const Tick dram_ready = Advance(&dram_, bytes, params_.CpuDramBytesPerNs(),
                                  now, &result.dram_wait_ns,
                                  &result.dram_transfer_ns);

  result.ready_tick =
      std::max(link_ready, dram_ready) + params_.cpu_link_latency_ns;

  ++counters_.reads;
  counters_.read_bytes += bytes;
  counters_.link_busy_ns += result.link_transfer_ns;
  counters_.dram_busy_ns += result.dram_transfer_ns;
  counters_.link_wait_ns += result.link_wait_ns;
  counters_.dram_wait_ns += result.dram_wait_ns;
  if (counters_.first_request == kUnknown) {
    counters_.first_request = now;
  }
  counters_.last_completion = std::max(counters_.last_completion,
                                       result.ready_tick);
  read_latency_.Add(result.ready_tick - now);
  CpuRankCounters& rank_counters = rank_counters_[local_rank];
  rank_counters.read_bytes += bytes;
  rank_counters.link_busy_ns += result.link_transfer_ns;
  rank_counters.link_wait_ns += result.link_wait_ns;
  return result;
}

double CpuDramTier::LinkUtilization(Tick start, Tick end) const {
  if (end <= start || link_.empty()) {
    return 0.0;
  }
  const double capacity =
      static_cast<double>(end - start) * static_cast<double>(link_.size());
  return std::min(1.0, static_cast<double>(counters_.link_busy_ns) / capacity);
}

double CpuDramTier::DramUtilization(Tick start, Tick end) const {
  if (end <= start) {
    return 0.0;
  }
  const double capacity = static_cast<double>(end - start);
  return std::min(1.0, static_cast<double>(counters_.dram_busy_ns) / capacity);
}

}  // namespace HBF
}  // namespace AstraSim