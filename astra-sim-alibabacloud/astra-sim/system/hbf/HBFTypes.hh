/******************************************************************************
HBF resource types for SimAI inference experiments.

Canonical field names follow HBF_Modeling_Spec_v1.0 section 7. Values are
stored in bytes/second for bandwidths and nanoseconds for times; the helpers
below convert to the bytes/nanosecond units used by the scheduler.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_TYPES_HH__
#define __ASTRA_SIM_HBF_TYPES_HH__

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "astra-sim/system/Common.hh"

namespace AstraSim {
namespace HBF {

constexpr uint64_t kDefaultPageBytes = 4096;
constexpr uint64_t kUnknown = std::numeric_limits<uint64_t>::max();
extern const char* const kModelVersion;

enum class MemoryMode {
  DISABLED = 0,
  HBM_ONLY = 1,
  // Renamed from HBF_BACKED: every weight is read from HBF on each use.
  HBF_ONLY = 2,
  HBM_HBF_HYBRID = 3,
};

enum class MocsMode {
  UNBOUNDED = 0,
  LIMITED = 1,
};

// Where a weight block lives. `HBF` is the spec path; `CPU` is the project
// overflow tier (host DRAM behind the CPU-GPU link).
enum class WeightTier {
  HBF = 0,
  CPU = 1,
};

struct HBFParams {
  // Topology and capacity.
  MemoryMode mode = MemoryMode::DISABLED;
  uint32_t stacks_per_node = 1;
  // Host channels per HBF stack; 0 derives it from host_channels / stacks.
  uint32_t channels_per_stack = 0;
  uint64_t capacity_per_stack_bytes = 0;
  uint32_t speed_grade = 2;

  // OCP host interface.
  uint32_t host_channels = 16;
  double host_channel_read_bandwidth_Bps = 0.0;
  double host_interface_read_bandwidth_Bps = 0.0;

  // NAND geometry and timing.
  uint64_t page_size_bytes = kDefaultPageBytes;
  uint32_t banks_per_channel = 16;
  double nand_sense_service_time_us = 0.0;
  double same_bank_sense_interval_us = 0.0;

  // Base Die page cache.
  uint32_t cache_buffers_per_bank = 2;
  uint64_t cache_buffer_size_bytes = kDefaultPageBytes;
  uint64_t cache_hit_latency_ns = 0;
  std::string cache_replacement_policy = "lru";

  // Command queue.
  MocsMode mocs_mode = MocsMode::UNBOUNDED;
  uint32_t mocs_supported_commands = 0;
  uint32_t mocs_selected_commands = 0;
  uint32_t max_outstanding_commands = 0;

  // Optional resources; zero means "not modeled".
  double internal_fill_bandwidth_Bps = 0.0;
  double gpu_to_hbf_link_bandwidth_Bps = 0.0;

  // Write path, kept as a project scenario and explicitly outside the spec.
  double write_bandwidth_Bps = 8.0e9;
  uint64_t write_latency_ns = 50000;

  // Project-only integration knobs.
  uint64_t hbm_cache_capacity_bytes_per_gpu = 0;
  uint64_t staging_bytes_per_gpu = 0;
  std::string weight_manifest_dir;
  std::string stats_csv;
  uint32_t gpus_per_node = 0;
  uint32_t total_ranks = 0;

  // HBM capacity ledger, model v2 (project extension, outside spec v1.0).
  // The Python generator decides where the weights live per mode and writes
  // every resident term; the runtime only re-adds the same numbers so a run
  // cannot silently disagree with the precheck. Zero means "not configured":
  // the ledger is then skipped instead of warning about a budget it cannot
  // know (hand-written configs, microbenchmarks, legacy snapshots).
  uint64_t hbm_capacity_bytes_per_gpu = 0;
  uint64_t reserve_bytes_per_gpu = 0;
  uint64_t hbm_resident_weight_bytes_per_gpu = 0;
  uint64_t kv_bytes_per_gpu = 0;
  uint64_t activation_bytes_per_gpu = 0;

  // CPU (host DRAM) overflow tier. Project extension, outside spec v1.0.
  // Two independent resources: the per-node DRAM media and the per-rank
  // CPU-GPU link. Zero means "not modeled"; a manifest that references
  // `tier cpu` then fails closed instead of silently charging nothing.
  uint64_t cpu_tier_capacity_bytes_per_node = 0;
  double cpu_tier_read_bandwidth_Bps = 0.0;
  double cpu_link_read_bandwidth_Bps = 0.0;
  uint64_t cpu_link_latency_ns = 0;
  std::string cpu_overflow_policy = "hbf_first";
  std::string cpu_tier_stats_csv;

  uint64_t NandSenseServiceNs() const;
  uint64_t SameBankSenseIntervalNs() const;
  double HostInterfaceBytesPerNs() const;
  double HostChannelBytesPerNs() const;
  double InternalFillBytesPerNs() const;
  double GpuLinkBytesPerNs() const;
  double WriteBytesPerNs() const;
  double CpuDramBytesPerNs() const { return cpu_tier_read_bandwidth_Bps / 1e9; }
  double CpuLinkBytesPerNs() const { return cpu_link_read_bandwidth_Bps / 1e9; }
  uint64_t CapacityPerNodeBytes() const;
  uint32_t ChannelsPerStack() const;
  bool LinkModeled() const { return gpu_to_hbf_link_bandwidth_Bps > 0.0; }
  bool InternalFillModeled() const {
    return internal_fill_bandwidth_Bps > 0.0;
  }
  bool MocsEnabled() const { return mocs_mode == MocsMode::LIMITED; }
  // The tier is usable only when both media and link are priced.
  bool CpuTierConfigured() const {
    return cpu_tier_capacity_bytes_per_node > 0 &&
           cpu_tier_read_bandwidth_Bps > 0.0 &&
           cpu_link_read_bandwidth_Bps > 0.0;
  }
  uint32_t OutstandingLimit() const;
  uint64_t NandPeakBandwidthBps() const;
  // The ledger is only meaningful when the generator priced the budget AND
  // the resident weight footprint; a bare capacity says nothing about fit.
  bool LedgerConfigured() const {
    return hbm_capacity_bytes_per_gpu > 0 && reserve_bytes_per_gpu > 0 &&
           hbm_capacity_bytes_per_gpu > reserve_bytes_per_gpu;
  }
};

// Per-rank HBM occupancy ledger. Signed headroom on purpose: over budget is a
// first-class answer, not a clamped zero.
struct HbmLedger {
  bool configured = false;
  uint64_t capacity_bytes = 0;
  uint64_t reserve_bytes = 0;
  uint64_t budget_bytes = 0;
  uint64_t weight_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t staging_bytes = 0;
  uint64_t activation_bytes = 0;
  uint64_t resident_bytes = 0;
  int64_t headroom_bytes = 0;
  double utilization = 0.0;
  bool tight = false;
  bool over_budget = false;
};

// Same arithmetic as scripts/hbf/capacity_ledger.py::hbm_ledger. Staging is
// charged from `params.staging_bytes_per_gpu`; reserve is never part of the
// resident sum because it is the slack the budget already removed.
HbmLedger ComputeHbmLedger(const HBFParams& params);

struct WeightBlock {
  uint64_t block_id = 0;
  uint64_t layer_id = 0;
  int64_t expert_id = -1;
  uint64_t bytes = 0;
  uint64_t page_begin = 0;
  uint64_t num_pages = 0;
  uint64_t byte_offset = 0;
  WeightTier tier = WeightTier::HBF;

  uint64_t PageCount(uint64_t page_bytes) const {
    if (bytes == 0) {
      return 0;
    }
    return (byte_offset + bytes + page_bytes - 1) / page_bytes;
  }
};

// Per-command (one manifest weight block) service outcome.
struct HBFBlockResult {
  Tick ready_tick = 0;
  uint64_t host_bytes = 0;
  uint64_t pages = 0;
  uint64_t sensed_pages = 0;
  uint64_t hit_pages = 0;
  uint64_t pending_pages = 0;
  bool command_hit = false;
};

struct HBFServiceResult {
  Tick ready_tick = 0;
  uint64_t requested_bytes = 0;
  uint64_t host_read_bytes = 0;
  uint64_t nand_sensed_bytes = 0;
  uint64_t unique_pages = 0;
  uint64_t page_buffer_hits = 0;
  uint64_t pending_fill_waits = 0;
  uint64_t page_buffer_evictions = 0;
  uint64_t cache_hit_commands = 0;
  uint64_t cache_miss_commands = 0;
  uint64_t cache_hit_bytes = 0;
  uint64_t cache_miss_requested_bytes = 0;
  uint64_t admission_stall_ns = 0;
  uint64_t bank_wait_ns_max = 0;
  uint64_t bank_wait_ns_sum = 0;
  uint64_t sense_service_ns_max = 0;
  uint64_t sense_busy_ns = 0;
  uint64_t internal_fill_ns = 0;
  uint64_t host_iface_wait_ns = 0;
  uint64_t host_iface_transfer_ns = 0;
  uint64_t link_wait_ns = 0;
  uint64_t link_transfer_ns = 0;
  uint64_t e2e_ns = 0;
  std::vector<HBFBlockResult> blocks;
  // Legacy aliases kept for the NodeHBFPool counters.
  uint64_t requested_media_bytes() const { return nand_sensed_bytes; }
};

struct HBFCounters {
  uint64_t requests = 0;
  uint64_t consumer_requests = 0;
  uint64_t prefetch_requests = 0;
  uint64_t read_bytes = 0;
  uint64_t write_bytes = 0;
  uint64_t prefetch_bytes = 0;
  uint64_t unique_pages = 0;
  uint64_t page_buffer_hits = 0;
  uint64_t inflight_page_hits = 0;
  uint64_t cache_request_hits = 0;
  uint64_t cache_request_misses = 0;
  uint64_t layer_cache_requests = 0;
  uint64_t layer_cache_hits = 0;
  uint64_t cache_hit_bytes = 0;
  uint64_t cache_miss_bytes = 0;
  uint64_t cache_fill_bytes = 0;
  uint64_t cache_evicted_bytes = 0;
  uint64_t wasted_prefetch_bytes = 0;
  uint64_t late_prefetch_bytes = 0;
  uint64_t useful_prefetch_bytes = 0;
  uint64_t weight_wait_ns = 0;
  uint64_t max_weight_wait_ns = 0;
};

std::string MemoryModeName(MemoryMode mode);
bool ParseMemoryMode(const std::string& value, MemoryMode* mode);
bool ParseByteSize(const std::string& value, uint64_t* bytes);
bool ParseBandwidth(const std::string& value, double* bytes_per_second);
bool LoadHBFParams(const std::string& path, HBFParams* params,
                   std::vector<std::string>* warnings, std::string* error);

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_TYPES_HH__