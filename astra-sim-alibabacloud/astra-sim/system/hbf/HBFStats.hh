/******************************************************************************
Spec-mandated HBF statistics (HBF_Modeling_Spec_v1.0 section 8).

Each resource reports its own utilization: the Host Interface calendars and the
NAND Sense calendars are never folded into a single "HBF utilization" number.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_STATS_HH__
#define __ASTRA_SIM_HBF_STATS_HH__

#include <cstdint>
#include <string>
#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFHostInterface.hh"
#include "astra-sim/system/hbf/HBFMocsQueue.hh"
#include "astra-sim/system/hbf/HBFNandArray.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

// Deterministic reservoir sampler: keeps exact values up to kCapacity and then
// reservoir-samples with a fixed seed so repeated runs stay byte-identical.
class LatencySampler {
 public:
  static const size_t kCapacity = 262144;

  void Add(uint64_t value);
  uint64_t count() const { return count_; }
  uint64_t sum() const { return sum_; }
  uint64_t Mean() const;
  uint64_t Percentile(double percent) const;

 private:
  uint64_t NextRandom();

  std::vector<uint64_t> samples_;
  uint64_t count_ = 0;
  uint64_t sum_ = 0;
  uint64_t rng_state_ = 0x9e3779b97f4a7c15ULL;
};

class HBFStats {
 public:
  void ObserveRead(const HBFServiceResult& result, Tick issued_at);
  void ObserveWrite(uint64_t bytes, Tick ready_tick);

  uint64_t reads() const { return reads_; }
  uint64_t host_read_bytes() const { return host_read_bytes_; }
  uint64_t nand_sensed_bytes() const { return nand_sensed_bytes_; }
  uint64_t write_bytes() const { return write_bytes_; }
  uint64_t cache_hit_commands() const { return cache_hit_commands_; }
  uint64_t cache_miss_commands() const { return cache_miss_commands_; }
  uint64_t cache_hit_bytes() const { return cache_hit_bytes_; }
  uint64_t cache_miss_requested_bytes() const {
    return cache_miss_requested_bytes_;
  }
  uint64_t page_buffer_hits() const { return page_buffer_hits_; }
  uint64_t pending_fill_waits() const { return pending_fill_waits_; }
  uint64_t page_buffer_evictions() const { return page_buffer_evictions_; }
  uint64_t admission_stall_ns() const { return admission_stall_ns_; }
  uint64_t host_iface_wait_ns() const { return host_iface_wait_ns_; }
  uint64_t host_iface_transfer_ns() const { return host_iface_transfer_ns_; }
  uint64_t link_wait_ns() const { return link_wait_ns_; }
  uint64_t link_transfer_ns() const { return link_transfer_ns_; }
  Tick first_request() const { return first_request_; }
  Tick last_completion() const { return last_completion_; }
  uint64_t elapsed_ns() const;
  const LatencySampler& bank_wait() const { return bank_wait_; }
  const LatencySampler& read_latency() const { return read_latency_; }

  std::vector<std::string> NodeRowFields(const HBFParams& params,
                                         uint32_t node,
                                         const HBFNandArray& nand,
                                         const HBFHostInterface& host,
                                         const HBFMocsQueue& mocs) const;
  std::vector<std::string> ChannelRowFields(uint32_t node, uint32_t channel,
                                            const HBFHostInterface& host) const;

  static std::vector<std::string> HeaderFields();

 private:
  void Touch(Tick issued_at, Tick ready_tick);

  uint64_t reads_ = 0;
  uint64_t writes_ = 0;
  uint64_t host_read_bytes_ = 0;
  uint64_t nand_sensed_bytes_ = 0;
  uint64_t write_bytes_ = 0;
  uint64_t cache_hit_commands_ = 0;
  uint64_t cache_miss_commands_ = 0;
  uint64_t cache_hit_bytes_ = 0;
  uint64_t cache_miss_requested_bytes_ = 0;
  uint64_t page_buffer_hits_ = 0;
  uint64_t pending_fill_waits_ = 0;
  uint64_t page_buffer_evictions_ = 0;
  uint64_t admission_stall_ns_ = 0;
  uint64_t host_iface_wait_ns_ = 0;
  uint64_t host_iface_transfer_ns_ = 0;
  uint64_t link_wait_ns_ = 0;
  uint64_t link_transfer_ns_ = 0;
  Tick first_request_ = kUnknown;
  Tick last_completion_ = 0;
  LatencySampler bank_wait_;
  LatencySampler read_latency_;
};

std::vector<std::string> RankRowFields(const HBFParams& params, uint32_t node,
                                       uint32_t rank,
                                       const HBFCounters& counters);

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_STATS_HH__