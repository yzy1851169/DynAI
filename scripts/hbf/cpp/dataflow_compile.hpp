#ifndef SIMAI_HBF_DATAFLOW_COMPILE_HPP
#define SIMAI_HBF_DATAFLOW_COMPILE_HPP

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace simai_hbf {

struct CompiledEvent {
  std::string id;
  std::string kind;
  int32_t rank = -1;
  int64_t pass = -1;
  std::string phase;
  int64_t release_ns = 0;
  int64_t duration_ns = 0;
  int64_t start_bound = 0;
  int64_t end_bound = 0;

  bool has_bytes = false;
  int64_t bytes = 0;
  bool has_payload_bytes = false;
  int64_t payload_bytes = 0;
  bool has_fixed_latency = false;
  double fixed_latency_ns = 0.0;
  std::vector<std::string> resources;
  bool has_detail = false;
  std::string detail;
  bool has_direction = false;
  std::string direction;
  bool has_merge_key = false;
  std::string merge_key;
  bool has_slot_key = false;
  std::string slot_key;
  bool has_share_key = false;
  std::string share_key;
  bool has_stage_resource = false;
  std::string stage_resource;
  bool has_peer = false;
  int32_t peer = -1;
  bool has_algorithm = false;
  int32_t algorithm = 0;
  bool has_protocol = false;
  int32_t protocol = 0;
  bool has_group = false;
  std::string group;
  bool has_launch_gap = false;
  int64_t launch_gap_ns = 0;

  // deps: parent_event_idx -> lag_ns (ordered by insertion/parent_idx)
  std::vector<std::pair<uint32_t, int64_t>> deps;
};

struct CompileMetaInput {
  std::string phase;
  int32_t ranks = 0;
  int32_t passes = 0;
  int64_t flows = 0;
  int64_t completion_ns = 0;
  int32_t gpus_per_node = 1;
};

struct CompiledPhase {
  std::vector<CompiledEvent> events;
  uint32_t terminal_idx = 0;
  std::map<int32_t, std::map<std::string, std::string>> storage;
  std::map<int32_t, std::map<std::string, std::string>> hbm_configs;
  std::map<int32_t, int64_t> kv_write_by_rank;
  std::map<int32_t, int64_t> kv_init_read_by_rank;
};

CompiledPhase compile_phase_cpp(const std::string& directory,
                                const CompileMetaInput& meta,
                                int64_t origin = 0);

}  // namespace simai_hbf

#endif  // SIMAI_HBF_DATAFLOW_COMPILE_HPP
