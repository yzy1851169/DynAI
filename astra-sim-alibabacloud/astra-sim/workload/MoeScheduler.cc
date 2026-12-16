#include "astra-sim/workload/MoeScheduler.hh"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#include "astra-sim/system/Sys.hh"
#include "astra-sim/system/memory/MemoryRouter.hh"

namespace AstraSim {
namespace Moe {
namespace {

int env_positive(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return fallback;
  }
  try {
    const int parsed = std::stoi(value);
    return parsed > 0 ? parsed : fallback;
  } catch (const std::exception&) {
    return fallback;
  }
}

const char* status_name(bool done, bool running) {
  if (done) {
    return "DONE";
  }
  return running ? "RUNNING" : "READY";
}

} // namespace

Scheduler::Scheduler(
    Sys* sys, const ExecutionGraph& graph, FlowIssuer flow_issuer,
    CompletionCallback completion,
    const Dataflow::Manifest* dataflow,
    uint32_t dataflow_rank)
    : sys_(sys),
      graph_(graph),
      flow_issuer_(flow_issuer),
      completion_(completion),
      dataflow_(dataflow),
      dataflow_rank_(dataflow_rank),
      ready_count_(0),
      running_count_(0),
      done_count_(0),
      active_chunks_(0),
      started_(false),
      finished_(false),
      host_(env_positive("SIMAI_MOE_HOST_WORKERS", 1)),
      copy_(env_positive("SIMAI_MOE_COPY_CHANNELS", 1)),
      gpu_(env_positive("SIMAI_GPU_SM_CAPACITY", 132)) {
  reset();
}

Scheduler::~Scheduler() {}

int Scheduler::host_workers() const {
  return host_.capacity();
}

int Scheduler::copy_channels() const {
  return copy_.capacity();
}

int Scheduler::gpu_sm_capacity() const {
  return gpu_.capacity();
}

void Scheduler::reset() {
  runtime_.assign(graph_.nodes.size(), NodeRuntime());
  for (size_t index = 0; index < graph_.nodes.size(); ++index) {
    runtime_[index].status = NodeStatus::Pending;
    runtime_[index].deps_remaining =
        static_cast<int>(graph_.nodes[index].deps.size());
    runtime_[index].hold_remaining =
        static_cast<int>(graph_.nodes[index].hold_deps.size());
    runtime_[index].send_outstanding = 0;
    runtime_[index].recv_outstanding = 0;
    runtime_[index].gpu_acquired = false;
    runtime_[index].host_acquired = false;
    runtime_[index].copy_acquired = false;
    runtime_[index].chunk_registered = false;
    runtime_[index].memory_checked = false;
    runtime_[index].memory_ready =
        dataflow_ == nullptr || graph_.nodes[index].dataflow_op < 0;
    runtime_[index].timer_done = false;
    runtime_[index].ready_tick = 0;
    runtime_[index].start_tick = 0;
    runtime_[index].priority_waits = 0;
    runtime_[index].memory_check_tick = 0;
    runtime_[index].memory_wait_ns = 0;
  }
  for (size_t index = 0; index < graph_.nodes.size(); ++index) {
    graph_.nodes[index].successors.clear();
    graph_.nodes[index].hold_successors.clear();
  }
  for (size_t index = 0; index < graph_.nodes.size(); ++index) {
    const ExecutionNode& node = graph_.nodes[index];
    for (size_t dep_index = 0; dep_index < node.deps.size(); ++dep_index) {
      const int dep = node.deps[dep_index];
      graph_.nodes[dep].successors.push_back(node.id);
    }
    for (size_t hold_index = 0; hold_index < node.hold_deps.size();
         ++hold_index) {
      const int dep = node.hold_deps[hold_index];
      graph_.nodes[dep].hold_successors.push_back(node.id);
    }
  }
  ready_count_ = 0;
  running_count_ = 0;
  done_count_ = 0;
  active_chunks_ = 0;
  active_chunk_keys_.clear();
  started_ = false;
  finished_ = false;
  host_.reset(host_.capacity());
  copy_.reset(copy_.capacity());
  gpu_.reset(gpu_.capacity());
}

void Scheduler::start() {
  if (started_ || finished_) {
    return;
  }
  started_ = true;
  advance();
}

std::string Scheduler::chunkKey(const ExecutionNode& node) const {
  std::ostringstream out;
  // Epoch is part of the key: the same (layer, chunk) repeats per epoch and
  // must not share an in-flight slot with an earlier routing window.
  out << node.epoch << ":" << node.layer << ":" << node.chunk;
  return out.str();
}

void Scheduler::refreshReady() {
  for (size_t index = 0; index < graph_.nodes.size(); ++index) {
    NodeRuntime& state = runtime_[index];
    if (state.status != NodeStatus::Pending || state.deps_remaining != 0) {
      continue;
    }
    const ExecutionNode& node = graph_.nodes[index];
    if (!state.memory_checked && dataflow_ != nullptr &&
        node.dataflow_op >= 0 &&
        node.dataflow_op < static_cast<int>(dataflow_->ops().size())) {
      state.memory_checked = true;
      state.memory_check_tick = Sys::boostedTick();
      if (node.timing_scope == "kernel_e2e") {
        // The measured kernel duration already contains device memory time:
        // keep the byte audit but never gate or delay the kernel twice.
        Memory::MemoryRouter::Instance().AuditOpInputs(
            dataflow_->ops()[node.dataflow_op], dataflow_rank_);
        state.memory_ready = true;
      } else {
        Tick ready_tick = 0;
        const bool ready = Memory::MemoryRouter::Instance().EnsureOpInputsReady(
            dataflow_->ops()[node.dataflow_op],
            dataflow_rank_, Sys::boostedTick(), sys_,
            [this, index]() {
              runtime_[index].memory_ready = true;
              runtime_[index].memory_wait_ns =
                  Sys::boostedTick() - runtime_[index].memory_check_tick;
              advance();
            },
            &ready_tick);
        state.memory_ready = ready;
        if (ready) {
          state.memory_wait_ns =
              Sys::boostedTick() - state.memory_check_tick;
        }
      }
    }
    if (state.memory_ready) {
      state.status = NodeStatus::Ready;
      state.ready_tick = Sys::boostedTick();
      ready_count_++;
    }
  }
}

bool Scheduler::canStart(int node_id) const {
  const ExecutionNode& node = graph_.nodes[node_id];
  const NodeRuntime& state = runtime_[node_id];
  if (state.status != NodeStatus::Ready || !state.memory_ready) {
    return false;
  }
  if (node.chunk >= 0) {
    const std::string key = chunkKey(node);
    if (active_chunk_keys_.find(key) == active_chunk_keys_.end() &&
        active_chunks_ >= graph_.max_inflight_chunks) {
      return false;
    }
  }
  if (node.resource == "HOST" && !host_.available(node.units)) {
    return false;
  }
  if (node.resource == "COPY" && !copy_.available(node.units)) {
    return false;
  }
  if (node.sm_demand > 0 && !gpu_.available(node.sm_demand)) {
    return false;
  }
  return true;
}

void Scheduler::scheduleTimer(int node_id, uint64_t duration_ns) {
  Tick cycles = static_cast<Tick>(duration_ns);
  sys_->try_register_event(
      this, EventType::General, new TimerData(node_id), cycles);
}

bool Scheduler::startNode(int node_id) {
  ExecutionNode& node = graph_.nodes[node_id];
  NodeRuntime& state = runtime_[node_id];
  if (!canStart(node_id)) {
    return false;
  }
  if (node.resource == "HOST") {
    state.host_acquired = host_.acquire(node.units);
  } else if (node.resource == "COPY") {
    state.copy_acquired = copy_.acquire(node.units);
  }
  if (node.sm_demand > 0) {
    state.gpu_acquired = gpu_.acquire(node.sm_demand);
  }
  if (node.chunk >= 0 && !state.chunk_registered) {
    state.chunk_registered = true;
    const std::string key = chunkKey(node);
    if (active_chunk_keys_.insert(key).second) {
      active_chunks_++;
    }
  }
  state.status = NodeStatus::Running;
  state.start_tick = Sys::boostedTick();
  ready_count_--;
  running_count_++;
  writeNodeMetrics(node_id, "START");

  if (node.resource == "NETWORK") {
    state.send_outstanding = static_cast<int>(node.send_peers.size());
    state.recv_outstanding = static_cast<int>(node.recv_peers.size());
    uint64_t collective_bytes = 0;
    for (std::map<int, uint64_t>::const_iterator it =
             node.send_peers.begin(); it != node.send_peers.end(); ++it) {
      collective_bytes += it->second;
    }
    for (std::map<int, uint64_t>::const_iterator it =
             node.recv_peers.begin(); it != node.recv_peers.end(); ++it) {
      collective_bytes += it->second;
    }
    const int protocol = collective_bytes <= 4194304ULL ? 0
        : (collective_bytes <= 16777216ULL ? 1 : 2);
    for (std::map<int, uint64_t>::const_iterator it =
             node.recv_peers.begin(); it != node.recv_peers.end(); ++it) {
      const int tag = GraphTagForNode(node_id, it->first);
      if (tag < 0) {
        Sys::sys_panic("MoE graph tag space exhausted");
      }
      flow_issuer_(false, it->first, tag, it->second, 1, protocol);
    }
    for (std::map<int, uint64_t>::const_iterator it =
             node.send_peers.begin(); it != node.send_peers.end(); ++it) {
      const int tag = GraphTagForNode(node_id, graph_.rank);
      if (tag < 0) {
        Sys::sys_panic("MoE graph tag space exhausted");
      }
      flow_issuer_(true, it->first, tag, it->second, 1, protocol);
    }
    if (state.send_outstanding == 0 && state.recv_outstanding == 0) {
      completeNode(node_id);
    }
    return true;
  }

  if (node.duration_ns == 0) {
    state.timer_done = true;
  } else {
    scheduleTimer(node_id, node.duration_ns);
  }
  maybeFinish(node_id);
  return true;
}

void Scheduler::advance() {
  if (!started_ || finished_) {
    return;
  }
  refreshReady();
  while (true) {
    bool alltoall_priority_active = false;
    if (graph_.issue_policy == "alltoall_first") {
      for (size_t index = 0; index < graph_.nodes.size(); ++index) {
        const ExecutionNode& node = graph_.nodes[index];
        const NodeStatus status = runtime_[index].status;
        if (node.priority == 0 && node.resource == "NETWORK" &&
            (status == NodeStatus::Ready || status == NodeStatus::Running)) {
          alltoall_priority_active = true;
          break;
        }
      }
    }
    std::vector<int> candidates;
    for (size_t index = 0; index < graph_.nodes.size(); ++index) {
      if (runtime_[index].status != NodeStatus::Ready) {
        continue;
      }
      if (alltoall_priority_active && graph_.nodes[index].priority > 0) {
        runtime_[index].priority_waits++;
        continue;
      }
      candidates.push_back(static_cast<int>(index));
    }
    std::sort(candidates.begin(), candidates.end(), [this](int lhs, int rhs) {
      if (graph_.nodes[lhs].priority != graph_.nodes[rhs].priority) {
        return graph_.nodes[lhs].priority < graph_.nodes[rhs].priority;
      }
      return lhs < rhs;
    });
    bool started_any = false;
    for (size_t index = 0; index < candidates.size(); ++index) {
      if (canStart(candidates[index])) {
        started_any = true;
        startNode(candidates[index]);
      }
    }
    refreshReady();
    if (!started_any) {
      break;
    }
  }
  maybeComplete();
}

void Scheduler::releaseNodeResources(int node_id) {
  ExecutionNode& node = graph_.nodes[node_id];
  NodeRuntime& state = runtime_[node_id];
  if (state.host_acquired) {
    host_.release(node.units);
    state.host_acquired = false;
  }
  if (state.copy_acquired) {
    copy_.release(node.units);
    state.copy_acquired = false;
  }
  if (state.gpu_acquired) {
    gpu_.release(node.sm_demand);
    state.gpu_acquired = false;
  }
}

void Scheduler::completeNode(int node_id) {
  NodeRuntime& state = runtime_[node_id];
  if (state.status != NodeStatus::Running) {
    return;
  }
  const ExecutionNode& node = graph_.nodes[node_id];
  if (dataflow_ != nullptr && node.dataflow_op >= 0 &&
      node.dataflow_op < static_cast<int>(dataflow_->ops().size())) {
    Memory::MemoryRouter::Instance().RecordKvWrites(
        dataflow_->ops()[node.dataflow_op], dataflow_rank_, Sys::boostedTick(),
        node.timing_scope == "kernel_e2e");
  }
  state.status = NodeStatus::Done;
  running_count_--;
  done_count_++;
  releaseNodeResources(node_id);
  if (node.kind == "GPU_UNPERMUTE" && state.chunk_registered) {
    state.chunk_registered = false;
    const std::string key = chunkKey(node);
    if (active_chunk_keys_.erase(key) != 0) {
      active_chunks_--;
    }
    if (active_chunks_ < 0) {
      active_chunks_ = 0;
    }
  }
  for (size_t index = 0; index < node.successors.size(); ++index) {
    NodeRuntime& successor = runtime_[node.successors[index]];
    if (successor.deps_remaining > 0) {
      successor.deps_remaining--;
    }
  }
  for (size_t index = 0; index < node.hold_successors.size(); ++index) {
    NodeRuntime& successor = runtime_[node.hold_successors[index]];
    if (successor.hold_remaining > 0) {
      successor.hold_remaining--;
    }
    if (successor.status == NodeStatus::Running) {
      maybeFinish(node.hold_successors[index]);
    }
  }
  writeNodeMetrics(node_id, "DONE");
}

void Scheduler::maybeFinish(int node_id) {
  NodeRuntime& state = runtime_[node_id];
  if (state.status != NodeStatus::Running || !state.timer_done ||
      state.hold_remaining > 0) {
    return;
  }
  completeNode(node_id);
}

void Scheduler::maybeComplete() {
  if (finished_ || done_count_ != static_cast<int>(graph_.nodes.size())) {
    return;
  }
  finished_ = true;
  if (completion_) {
    completion_();
  }
}

void Scheduler::onFlowComplete(int tag, bool is_send) {
  const int node_id = GraphTagNodeId(tag);
  if (node_id < 0 || node_id >= static_cast<int>(graph_.nodes.size())) {
    return;
  }
  NodeRuntime& state = runtime_[node_id];
  if (state.status != NodeStatus::Running) {
    return;
  }
  if (is_send) {
    if (state.send_outstanding > 0) {
      state.send_outstanding--;
    }
  } else if (state.recv_outstanding > 0) {
    state.recv_outstanding--;
  }
  if (state.send_outstanding == 0 && state.recv_outstanding == 0) {
    completeNode(node_id);
    advance();
  }
}

void Scheduler::call(EventType type, CallData* data) {
  TimerData* timer = data == nullptr ? nullptr : static_cast<TimerData*>(data);
  if (timer != nullptr) {
    const int node_id = timer->node_id;
    delete timer;
    runtime_[node_id].timer_done = true;
    maybeFinish(node_id);
  }
  advance();
}

void Scheduler::ensureMetricsFile() {
  const char* path = std::getenv("SIMAI_MOE_GRAPH_STATS");
  if (path == nullptr) {
    path = "moe_execution_metrics.csv";
  }
  std::ifstream check(path);
  if (check.good()) {
    return;
  }
  std::ofstream output(path);
  output << "rank,node,kind,layer,phase,chunk,epoch,status,"
            "ready_tick,start_tick,tick_ns,duration_ns,wait_ns,"
            "hold_wait_ns,sm_demand,priority,send_bytes,recv_bytes,"
            "hold_deps,priority_waits,memory_wait_ns\n";
}

void Scheduler::writeNodeMetrics(int node_id, const char* status) {
  ensureMetricsFile();
  const char* path = std::getenv("SIMAI_MOE_GRAPH_STATS");
  if (path == nullptr) {
    path = "moe_execution_metrics.csv";
  }
  const ExecutionNode& node = graph_.nodes[node_id];
  uint64_t send_bytes = 0;
  uint64_t recv_bytes = 0;
  for (std::map<int, uint64_t>::const_iterator it =
           node.send_peers.begin(); it != node.send_peers.end(); ++it) {
    send_bytes += it->second;
  }
  for (std::map<int, uint64_t>::const_iterator it =
           node.recv_peers.begin(); it != node.recv_peers.end(); ++it) {
    recv_bytes += it->second;
  }
  std::ofstream output(path, std::ios::app);
  const NodeRuntime& state = runtime_[node_id];
  const uint64_t now = Sys::boostedTick();
  const uint64_t wait_ns = state.start_tick > state.ready_tick
      ? state.start_tick - state.ready_tick : 0;
  const uint64_t elapsed = now > state.start_tick
      ? now - state.start_tick : 0;
  const uint64_t hold_wait_ns = elapsed > node.duration_ns
      ? elapsed - node.duration_ns : 0;
  std::ostringstream holds;
  for (size_t index = 0; index < node.hold_deps.size(); ++index) {
    if (index) {
      holds << ",";
    }
    holds << node.hold_deps[index];
  }
  output << graph_.rank << "," << node.id << "," << node.kind << ","
         << node.layer << "," << node.phase << "," << node.chunk << ","
         << node.epoch << "," << status << "," << state.ready_tick << ","
         << state.start_tick << "," << now << "," << node.duration_ns
         << "," << wait_ns << "," << hold_wait_ns << ","
         << node.sm_demand << "," << node.priority << ","
         << send_bytes << "," << recv_bytes << ","
         << (holds.str().empty() ? "-" : holds.str()) << ","
         << state.priority_waits << "," << state.memory_wait_ns << "\n";
}

} // namespace Moe
} // namespace AstraSim
