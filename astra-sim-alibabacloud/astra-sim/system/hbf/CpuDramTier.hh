/******************************************************************************
CPU DRAM tier for weights that do not fit in HBF.

Project extension, outside HBF_Modeling_Spec_v1.0: the tier is not a single
bandwidth number. Two independent resources are modeled, following the same
separation rule the HBF read path uses for NAND vs Host Interface:

  * per-rank PCIe link calendar  - each GPU owns its own CPU-GPU link
  * per-node DRAM calendar       - every GPU on the node shares host memory

A block is ready at `max(link_ready, dram_ready) + cpu_link_latency_ns`; the two
calendars are never folded into one aggregate. That keeps "8 GPUs hammering one
node" expressible: the link calendars stay independent while the DRAM calendar
serializes behind them.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_CPU_DRAM_TIER_HH__
#define __ASTRA_SIM_HBF_CPU_DRAM_TIER_HH__

#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFStats.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

struct CpuReadResult {
  Tick ready_tick = 0;
  uint64_t bytes = 0;
  uint64_t link_wait_ns = 0;
  uint64_t link_transfer_ns = 0;
  uint64_t dram_wait_ns = 0;
  uint64_t dram_transfer_ns = 0;
  uint64_t link_latency_ns = 0;
};

struct CpuTierCounters {
  uint64_t reads = 0;
  uint64_t read_bytes = 0;
  uint64_t link_busy_ns = 0;
  uint64_t dram_busy_ns = 0;
  uint64_t link_wait_ns = 0;
  uint64_t dram_wait_ns = 0;
  Tick first_request = kUnknown;
  Tick last_completion = 0;
  uint64_t elapsed_ns() const {
    if (first_request == kUnknown || last_completion <= first_request) {
      return 0;
    }
    return last_completion - first_request;
  }
};

struct CpuRankCounters {
  uint64_t read_bytes = 0;
  uint64_t link_busy_ns = 0;
  uint64_t link_wait_ns = 0;
  // Host-resident (spilled) bytes attributed to this rank.
  uint64_t resident_bytes = 0;
};

class CpuDramTier {
 public:
  CpuDramTier(const HBFParams& params, uint32_t gpus_per_node);

  // One consumer read of `bytes` from host memory on behalf of `local_rank`.
  CpuReadResult ScheduleRead(uint32_t local_rank, uint64_t bytes, Tick now);

  uint64_t capacity_bytes() const { return params_.cpu_tier_capacity_bytes_per_node; }
  uint64_t dram_resident_bytes() const { return dram_resident_bytes_; }
  void SetDramResidentBytes(uint64_t bytes) { dram_resident_bytes_ = bytes; }
  void SetRankResidentBytes(uint32_t rank, uint64_t bytes) {
    rank_counters_.at(rank).resident_bytes = bytes;
  }

  double LinkUtilization(Tick start, Tick end) const;
  double DramUtilization(Tick start, Tick end) const;
  const CpuTierCounters& counters() const { return counters_; }
  const CpuRankCounters& rank_counters(uint32_t rank) const {
    return rank_counters_[rank];
  }
  // Deterministic sampler, same policy as the HBF read-latency columns.
  uint64_t ReadLatencyP50() const { return read_latency_.Percentile(50.0); }
  uint64_t ReadLatencyP99() const { return read_latency_.Percentile(99.0); }
  uint32_t gpus_per_node() const { return gpus_per_node_; }

 private:
  struct Calendar {
    Tick available = 0;
    uint64_t busy_ns = 0;
  };

  Tick Advance(Calendar* calendar, uint64_t bytes, double bytes_per_ns,
               Tick now, uint64_t* wait_ns, uint64_t* transfer_ns);

  HBFParams params_;
  uint32_t gpus_per_node_ = 1;
  Calendar dram_;
  std::vector<Calendar> link_;
  CpuTierCounters counters_;
  std::vector<CpuRankCounters> rank_counters_;
  LatencySampler read_latency_;
  uint64_t dram_resident_bytes_ = 0;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_CPU_DRAM_TIER_HH__