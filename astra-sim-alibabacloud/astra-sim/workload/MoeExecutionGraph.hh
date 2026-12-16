/******************************************************************************
Immutable MoE execution graph consumed by MoeScheduler.

The canonical external schema is graph.json.  This loader consumes the
dependency-free graph.tsv rendering emitted from the same compiler output.
*******************************************************************************/

#ifndef __ASTRA_SIM_WORKLOAD_MOE_EXECUTION_GRAPH_HH__
#define __ASTRA_SIM_WORKLOAD_MOE_EXECUTION_GRAPH_HH__

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace AstraSim {
namespace Moe {

struct ExecutionNode {
  int id;
  std::string kind;
  int layer;
  std::string phase;
  int chunk;
  std::vector<int> deps;
  std::string resource;
  int units;
  uint64_t duration_ns;
  int sm_demand;
  int priority;
  std::map<int, uint64_t> send_peers;
  std::map<int, uint64_t> recv_peers;
  std::string group;
  std::string direction;
  std::string timing_scope;
  int dataflow_op;
  int epoch;
  std::vector<int> hold_deps;
  std::vector<int> successors;
  std::vector<int> hold_successors;
};

struct ExecutionGraph {
  int rank;
  int world;
  int ep;
  int tp;
  std::string phase;
  std::string dispatcher;
  int chunk_count;
  int max_inflight_chunks;
  std::string issue_policy;
  int64_t start_latency_ns;
  std::vector<ExecutionNode> nodes;

  bool Load(const std::string& path, int expected_rank, std::string* error);
  bool Validate(std::string* error) const;

 private:
  bool ParseHeader(
      const std::string& line, std::map<std::string, std::string>* header,
      int* expected_nodes, std::string* error);
  bool ParseNode(const std::string& line, ExecutionNode* node,
                 std::string* error);
};

bool IsGraphTag(int tag);
int GraphTagNodeId(int tag);
int GraphTagForNode(int node_id, int source_rank);
uint32_t GraphTagBase();

} // namespace Moe
} // namespace AstraSim

#endif
