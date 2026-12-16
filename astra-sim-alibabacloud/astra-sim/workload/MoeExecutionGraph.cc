#include "astra-sim/workload/MoeExecutionGraph.hh"

#include <algorithm>
#include <fstream>
#include <queue>
#include <set>
#include <sstream>

namespace AstraSim {
namespace Moe {
namespace {

const uint32_t kTagBase = 0x20000000u;
const uint32_t kTagLimit = 0x70000000u;
const uint32_t kTagStride = 256u;

std::vector<std::string> split(const std::string& value, char delimiter) {
  std::vector<std::string> result;
  std::string item;
  std::stringstream stream(value);
  while (std::getline(stream, item, delimiter)) {
    result.push_back(item);
  }
  return result;
}

int parse_int(const std::string& value, const std::string& field,
              std::string* error) {
  try {
    return std::stoi(value);
  } catch (const std::exception&) {
    *error = "invalid integer for " + field + ": " + value;
    return 0;
  }
}

uint64_t parse_u64(const std::string& value, const std::string& field,
                   std::string* error) {
  try {
    return static_cast<uint64_t>(std::stoull(value));
  } catch (const std::exception&) {
    *error = "invalid integer for " + field + ": " + value;
    return 0;
  }
}

bool parse_peers(const std::string& value, std::map<int, uint64_t>* peers,
                 std::string* error) {
  peers->clear();
  if (value == "-" || value.empty()) {
    return true;
  }
  const std::vector<std::string> entries = split(value, ';');
  for (size_t index = 0; index < entries.size(); ++index) {
    const std::string& entry = entries[index];
    const size_t equal = entry.find('=');
    if (equal == std::string::npos) {
      *error = "invalid peer map entry: " + entry;
      return false;
    }
    const int peer = parse_int(entry.substr(0, equal), "peer", error);
    const uint64_t bytes = parse_u64(
        entry.substr(equal + 1), "peer bytes", error);
    if (error != nullptr && !error->empty()) {
      return false;
    }
    if (peer < 0 || bytes == 0) {
      *error = "peer and bytes must be positive: " + entry;
      return false;
    }
    (*peers)[peer] = bytes;
  }
  return true;
}

bool known_kind(const std::string& kind) {
  static const std::set<std::string> kinds = {
      "GPU_ATTENTION",
      "GPU_PREPARE",
      "GPU_DEVICE_CONTROL",
      "GPU_PERMUTE",
      "GPU_GROUPED_GEMM",
      "GPU_UNPERMUTE",
      "GPU_PROJECT_DOWN",
      "GPU_PROJECT_UP",
      "METADATA_ALLGATHER",
      "COPY_D2H",
      "HOST_SYNC",
      "HOST_ENQUEUE",
      "COMM_DISPATCH",
      "COMM_COMBINE",
      "COMM_LOCAL_GATHER",
      "COMM_INTER_NODE",
      "COMM_LOCAL_SCATTER",
      "COMM_LOCAL_GATHER_COMBINE",
      "COMM_INTER_NODE_COMBINE",
      "COMM_LOCAL_SCATTER_COMBINE",
      "COMM_ALLREDUCE",
      "EPOCH_BOUNDARY",
      "BARRIER"};
  return kinds.count(kind) != 0;
}

} // namespace

uint32_t GraphTagBase() {
  return kTagBase;
}

bool IsGraphTag(int tag) {
  return tag >= static_cast<int>(kTagBase) &&
      tag < static_cast<int>(kTagLimit);
}

int GraphTagNodeId(int tag) {
  if (!IsGraphTag(tag)) {
    return -1;
  }
  return (static_cast<uint32_t>(tag) - kTagBase) / kTagStride;
}

int GraphTagForNode(int node_id, int source_rank) {
  if (node_id < 0 || source_rank < 0 ||
      source_rank >= static_cast<int>(kTagStride)) {
    return -1;
  }
  const uint64_t tag = kTagBase +
      static_cast<uint64_t>(node_id) * kTagStride +
      static_cast<uint64_t>(source_rank);
  if (tag >= kTagLimit) {
    return -1;
  }
  return static_cast<int>(tag);
}

bool ExecutionGraph::ParseHeader(
    const std::string& line, std::map<std::string, std::string>* header,
    int* expected_nodes, std::string* error) {
  const size_t separator = line.find(' ');
  if (separator == std::string::npos) {
    *error = "malformed graph header: " + line;
    return false;
  }
  const std::string key = line.substr(0, separator);
  const std::string value = line.substr(separator + 1);
  (*header)[key] = value;
  if (key == "nodes") {
    *expected_nodes = parse_int(value, "nodes", error);
    return error->empty();
  }
  return true;
}

bool ExecutionGraph::ParseNode(
    const std::string& line, ExecutionNode* node, std::string* error) {
  const std::vector<std::string> cells = split(line, '\t');
  if (cells.size() != 17 && cells.size() != 18 && cells.size() != 19) {
    *error = "graph node line must have 17, 18 or 19 fields, got " +
        std::to_string(cells.size());
    return false;
  }
  node->id = parse_int(cells[0], "node id", error);
  node->kind = cells[1];
  node->layer = parse_int(cells[2], "layer", error);
  node->phase = cells[3];
  node->chunk = parse_int(cells[4], "chunk", error);
  node->deps.clear();
  if (cells[5] != "-") {
    const std::vector<std::string> deps = split(cells[5], ',');
    for (size_t index = 0; index < deps.size(); ++index) {
      node->deps.push_back(parse_int(deps[index], "dependency", error));
    }
  }
  node->resource = cells[6];
  node->units = parse_int(cells[7], "units", error);
  node->duration_ns = parse_u64(cells[8], "duration_ns", error);
  node->sm_demand = parse_int(cells[9], "sm_demand", error);
  node->priority = parse_int(cells[10], "priority", error);
  if (!error->empty() ||
      !parse_peers(cells[11], &node->send_peers, error) ||
      !parse_peers(cells[12], &node->recv_peers, error)) {
    return false;
  }
  node->group = cells[13];
  node->direction = cells[14];
  node->timing_scope = cells[15];
  node->dataflow_op = parse_int(cells[16], "dataflow_op", error);
  node->epoch = cells.size() > 17
      ? parse_int(cells[17], "epoch", error) : 0;
  node->hold_deps.clear();
  if (cells.size() > 18 && cells[18] != "-") {
    const std::vector<std::string> holds = split(cells[18], ',');
    for (size_t index = 0; index < holds.size(); ++index) {
      node->hold_deps.push_back(
          parse_int(holds[index], "hold dependency", error));
    }
  }
  if (!error->empty()) {
    return false;
  }
  if (!known_kind(node->kind)) {
    *error = "unknown node kind: " + node->kind;
    return false;
  }
  if (node->resource != "GPU" && node->resource != "HOST" &&
      node->resource != "COPY" && node->resource != "NETWORK") {
    *error = "unknown resource: " + node->resource;
    return false;
  }
  if (node->units <= 0 || node->sm_demand < 0 || node->priority < 0 ||
      node->epoch < 0) {
    *error = "node limits must be non-negative and units positive";
    return false;
  }
  if (node->resource == "NETWORK" && node->duration_ns != 0) {
    *error = "network nodes cannot carry a local duration";
    return false;
  }
  if (!node->hold_deps.empty() && node->kind != "HOST_SYNC") {
    *error = "only HOST_SYNC nodes may hold until a dependency";
    return false;
  }
  return true;
}

bool ExecutionGraph::Load(
    const std::string& path, int expected_rank, std::string* error) {
  error->clear();
  std::ifstream input(path.c_str());
  if (!input.good()) {
    *error = "unable to open MoE graph: " + path;
    return false;
  }
  std::map<std::string, std::string> header;
  int expected_nodes = -1;
  bool reading_nodes = false;
  nodes.clear();
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    if (!reading_nodes) {
      if (!ParseHeader(line, &header, &expected_nodes, error)) {
        return false;
      }
      if (header.count("nodes")) {
        reading_nodes = true;
      }
      continue;
    }
    ExecutionNode node;
    if (!ParseNode(line, &node, error)) {
      return false;
    }
    nodes.push_back(node);
  }
  if (expected_nodes < 0 || static_cast<int>(nodes.size()) != expected_nodes) {
    *error = "graph node count mismatch";
    return false;
  }
  try {
    rank = std::stoi(header.at("rank"));
    world = std::stoi(header.at("world"));
    ep = std::stoi(header.at("ep"));
    tp = std::stoi(header.at("tp"));
    chunk_count = std::stoi(header.at("chunk_count"));
    max_inflight_chunks = std::stoi(header.at("max_inflight_chunks"));
    phase = header.at("phase");
    dispatcher = header.at("dispatcher");
    issue_policy = header.at("issue_policy");
    if (header.count("start_latency_ns")) {
      start_latency_ns = std::stoll(header.at("start_latency_ns"));
    } else {
      start_latency_ns = -1;
    }
  } catch (const std::exception&) {
    *error = "missing or malformed graph header field";
    return false;
  }
  if (rank != expected_rank) {
    *error = "graph rank mismatch";
    return false;
  }
  return Validate(error);
}

bool ExecutionGraph::Validate(std::string* error) const {
  error->clear();
  if (rank < 0 || rank >= world || ep <= 0 || tp <= 0 ||
      chunk_count <= 0 || max_inflight_chunks <= 0 ||
      start_latency_ns < -1) {
    *error = "invalid graph shape";
    return false;
  }
  if (issue_policy != "fifo" && issue_policy != "alltoall_first") {
    *error = "unsupported issue policy: " + issue_policy;
    return false;
  }
  std::vector<std::vector<int> > outgoing(nodes.size());
  std::vector<int> indegree(nodes.size(), 0);
  for (size_t index = 0; index < nodes.size(); ++index) {
    const ExecutionNode& node = nodes[index];
    if (node.id != static_cast<int>(index)) {
      *error = "graph node ids must be contiguous";
      return false;
    }
    std::set<int> peers;
    for (std::map<int, uint64_t>::const_iterator it =
             node.send_peers.begin(); it != node.send_peers.end(); ++it) {
      peers.insert(it->first);
    }
    for (std::map<int, uint64_t>::const_iterator it =
             node.recv_peers.begin(); it != node.recv_peers.end(); ++it) {
      peers.insert(it->first);
    }
    for (std::set<int>::const_iterator it = peers.begin();
         it != peers.end(); ++it) {
      if (*it == rank || *it < 0 || *it >= world) {
        *error = "graph has self or out-of-range network peer";
        return false;
      }
    }
    for (size_t dep_index = 0; dep_index < node.deps.size(); ++dep_index) {
      const int dep = node.deps[dep_index];
      if (dep < 0 || dep >= node.id) {
        *error = "graph dependency must reference an earlier node";
        return false;
      }
      outgoing[dep].push_back(node.id);
      indegree[node.id]++;
    }
    for (size_t hold_index = 0; hold_index < node.hold_deps.size();
         ++hold_index) {
      const int dep = node.hold_deps[hold_index];
      if (dep < 0 || dep >= node.id) {
        *error = "graph hold dependency must reference an earlier node";
        return false;
      }
    }
  }
  std::queue<int> ready;
  for (size_t index = 0; index < indegree.size(); ++index) {
    if (indegree[index] == 0) {
      ready.push(static_cast<int>(index));
    }
  }
  int visited = 0;
  while (!ready.empty()) {
    const int current = ready.front();
    ready.pop();
    visited++;
    for (size_t index = 0; index < outgoing[current].size(); ++index) {
      const int successor = outgoing[current][index];
      indegree[successor]--;
      if (indegree[successor] == 0) {
        ready.push(successor);
      }
    }
  }
  if (visited != static_cast<int>(nodes.size())) {
    *error = "graph contains a dependency cycle";
    return false;
  }
  return true;
}

} // namespace Moe
} // namespace AstraSim
