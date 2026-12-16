/******************************************************************************
Per-rank scheduler for an immutable MoE execution graph.
*******************************************************************************/

#ifndef __ASTRA_SIM_WORKLOAD_MOE_SCHEDULER_HH__
#define __ASTRA_SIM_WORKLOAD_MOE_SCHEDULER_HH__

#include <functional>
#include <set>
#include <string>
#include <vector>

#include "astra-sim/system/Callable.hh"
#include "astra-sim/system/execution/ResourceCalendar.hh"
#include "astra-sim/workload/DataflowManifest.hh"
#include "astra-sim/workload/MoeExecutionGraph.hh"

namespace AstraSim {
class Sys;

namespace Moe {

class Scheduler : public Callable {
 public:
  typedef std::function<void(bool, int, int, uint64_t, int, int)>
      FlowIssuer;
  typedef std::function<void()> CompletionCallback;

  Scheduler(Sys* sys, const ExecutionGraph& graph, FlowIssuer flow_issuer,
            CompletionCallback completion,
            const Dataflow::Manifest* dataflow = nullptr,
            uint32_t dataflow_rank = 0);
  ~Scheduler();

  void start();
  void reset();
  void call(EventType type, CallData* data) override;
  void onFlowComplete(int tag, bool is_send);
  bool finished() const { return finished_; }

  int host_workers() const;
  int copy_channels() const;
  int gpu_sm_capacity() const;

 private:
  enum class NodeStatus { Pending, Ready, Running, Done };

  struct NodeRuntime {
    NodeStatus status;
    int deps_remaining;
    int hold_remaining;
    int send_outstanding;
    int recv_outstanding;
    bool gpu_acquired;
    bool host_acquired;
    bool copy_acquired;
    bool chunk_registered;
    bool memory_checked;
    bool memory_ready;
    bool timer_done;
    uint64_t ready_tick;
    uint64_t start_tick;
    uint64_t priority_waits;
    uint64_t memory_check_tick;
    uint64_t memory_wait_ns;
  };

  struct TimerData : public CallData {
    explicit TimerData(int node_id_value) : node_id(node_id_value) {}
    int node_id;
  };

  Sys* sys_;
  ExecutionGraph graph_;
  FlowIssuer flow_issuer_;
  CompletionCallback completion_;
  const Dataflow::Manifest* dataflow_;
  uint32_t dataflow_rank_;
  std::vector<NodeRuntime> runtime_;
  int ready_count_;
  int running_count_;
  int done_count_;
  int active_chunks_;
  std::set<std::string> active_chunk_keys_;
  bool started_;
  bool finished_;
  Execution::CapacityCalendar host_;
  Execution::CapacityCalendar copy_;
  Execution::CapacityCalendar gpu_;

  void advance();
  void refreshReady();
  bool canStart(int node_id) const;
  bool startNode(int node_id);
  void completeNode(int node_id);
  void maybeFinish(int node_id);
  void releaseNodeResources(int node_id);
  void scheduleTimer(int node_id, uint64_t duration_ns);
  void maybeComplete();
  std::string chunkKey(const ExecutionNode& node) const;
  void ensureMetricsFile();
  void writeNodeMetrics(int node_id, const char* status);
};

} // namespace Moe
} // namespace AstraSim

#endif
