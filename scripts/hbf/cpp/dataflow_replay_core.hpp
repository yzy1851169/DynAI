#ifndef SIMAI_HBF_DATAFLOW_REPLAY_CORE_HPP
#define SIMAI_HBF_DATAFLOW_REPLAY_CORE_HPP

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "astra-sim/system/memory/HbmCalibratedModel.hh"

namespace simai_hbf {

class ReplayValueError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class ReplayRuntimeError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class EventKind : uint8_t {
  OTHER = 0,
  COMPUTE = 1,
  STAGE_ACQUIRE = 2,
  STAGE_RELEASE = 3,
  TOKEN = 4,
  FINISH = 5,
  HBM_READ,
  HBM_WRITE,
};

enum class Direction : uint8_t {
  READ = 0,
  WRITE = 1,
  MIXED = 2,
};

struct ResourceCapacity {
  bool configured = false;
  bool directional = false;
  double scalar = 0.0;
  double dir[3] = {0.0, 0.0, 0.0};  // READ, WRITE, MIXED
};

struct EventSpec {
  EventKind kind = EventKind::OTHER;
  Direction direction = Direction::MIXED;
  int32_t compute_rank = -1;       // interned compute rank id, or -1
  uint32_t hbm_rank = UINT32_MAX;
  uint32_t group_id = 0;           // interned group/kind string id
  uint32_t res_set_id = UINT32_MAX;  // interned resource set string id, or UINT32_MAX
  int64_t pass = 0;
  double duration_ns = 0.0;
  double release_ns = 0.0;
  double fixed_latency_ns = 0.0;
  int64_t bytes = 0;

  uint32_t res_offset = 0;
  uint32_t res_count = 0;
  uint32_t dep_offset = 0;  // outgoing dependents in CSR
  uint32_t dep_count = 0;
  uint32_t initial_remaining_deps = 0;

  bool has_merge_key = false;
  uint32_t base_merge_key = 0;
  bool has_stage_resource = false;
  uint32_t stage_resource = 0;
  uint32_t slot_key = 0;
  bool has_share_key = false;
  uint32_t share_key = 0;
};

struct RequestTemplate {
  std::vector<EventSpec> events;
  std::vector<uint32_t> event_resources;
  std::vector<uint32_t> dep_targets;  // local event index within template
  std::vector<double> dep_lags;
  int32_t finish_event_local = -1;
};

struct SegmentSpan {
  uint32_t template_idx;
  uint32_t count;
};

struct RequestInput {
  uint32_t template_idx = 0;
  double arrival_ns = 0.0;
  // (kv_rank_id, kv_bytes)
  std::vector<std::pair<uint32_t, int64_t>> kv_bytes;
  std::vector<SegmentSpan> segments{};
};

struct ReplayInput {
  std::vector<RequestTemplate> templates;
  std::vector<RequestInput> requests;
  std::vector<ResourceCapacity> capacities;   // indexed by resource_id
  bool has_any_capacity = false;
  std::vector<int64_t> staging_slots;         // indexed by resource_id (0 = not configured)
  std::vector<int64_t> kv_capacity;           // indexed by kv_rank_id (-1 = unlimited)
  uint32_t num_compute_ranks = 0;
  uint32_t max_inflight = 0;                  // 0 means len(requests)
  bool include_events = false;
  bool streaming = false;
  std::vector<std::pair<uint32_t, AstraSim::Memory::HbmCalibratedModel::Config>>
      hbm_configs;
};

struct EventResult {
  double ready_ns = 0.0;
  double start_ns = 0.0;
  double finish_ns = 0.0;
  bool merged = false;
};

struct RequestResult {
  double arrival_ns = 0.0;
  double start_ns = 0.0;
  double finish_ns = 0.0;
  std::vector<std::pair<int64_t, double>> tokens;  // (pass, tick_ns)
  // (group_id, exposed_ns), plus dependency_gap_ns
  std::vector<std::pair<uint32_t, double>> critical_path;
  double dependency_gap_ns = 0.0;
  // (res_set_id, exposed_ns)
  std::vector<std::pair<uint32_t, double>> critical_path_by_resource_set;
  // (group_id, bytes)
  std::vector<std::pair<uint32_t, int64_t>> transfer_bytes;
  int64_t merged_transfers = 0;
};

struct ReplayOutput {
  std::vector<RequestResult> requests;
  double makespan_ns = 0.0;
  double drained_tick_ns = 0.0;
  std::vector<int64_t> kv_peak;       // indexed by kv_rank_id
  std::vector<int64_t> staging_peak;  // indexed by resource_id
  std::vector<EventResult> events;    // populated iff include_events == true
  uint32_t inflight_peak = 0;
  uint32_t admission_queue_peak = 0;
};

ReplayOutput run_replay(const ReplayInput& input);
ReplayOutput run_replay(const ReplayInput& input,
                        const std::vector<RequestInput>& requests);

}  // namespace simai_hbf

#endif  // SIMAI_HBF_DATAFLOW_REPLAY_CORE_HPP
