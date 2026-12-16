#include <getopt.h>
/* 
*Copyright (c) 2024, Alibaba Group;
*Licensed under the Apache License, Version 2.0 (the "License");
*you may not use this file except in compliance with the License.
*You may obtain a copy of the License at

*   http://www.apache.org/licenses/LICENSE-2.0

*Unless required by applicable law or agreed to in writing, software
*distributed under the License is distributed on an "AS IS" BASIS,
*WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*See the License for the specific language governing permissions and
*limitations under the License.
*/

#include "astra-sim/system/AstraNetworkAPI.hh"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/system/RecvPacketEventHadndlerData.hh"
#include "astra-sim/system/SendPacketEventHandlerData.hh"
#include "astra-sim/system/Common.hh"
#include "SimCCL/mock/MockNcclLog.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/csma-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "entry.h"
#include "ns3/wormhole.h"
#include <execinfo.h>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <stdio.h>
#include <string>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>
#ifdef NS3_MTP
#include "ns3/mtp-interface.h"
#endif
#ifdef NS3_MPI
#include "ns3/mpi-interface.h"
#include <mpi.h>
#endif

#define RESULT_PATH "./ncclFlowModel_"

using namespace std;
using namespace ns3;

extern std::unordered_map<uint64_t, AstraSim::ncclFlowTag> receiver_pending_queue;
extern std::atomic<uint64_t> g_simai_flows_created;
extern std::atomic<uint64_t> g_simai_flows_completed;
extern uint32_t node_num, switch_num, link_num, trace_num, nvswitch_num, gpus_per_server;
extern GPUType gpu_type;
extern std::vector<int>NVswitchs;

struct sim_event {
  void *buffer;
  uint64_t count;
  int type;
  int dst;
  int tag;
  string fnType;
};

class ASTRASimNetwork : public AstraSim::AstraNetworkAPI {
private:
  int npu_offset;

public:
  queue<sim_event> sim_event_queue;
  ASTRASimNetwork(int rank, int npu_offset) : AstraNetworkAPI(rank) {
    this->npu_offset = npu_offset;
  }
  ~ASTRASimNetwork() {}
  int sim_comm_size(AstraSim::sim_comm comm, int *size) { return 0; }
  int sim_finish() {
    // Workload completion can precede the last receiver-side qp_finish by a
    // few microseconds, especially with a validated per-flow launch override.
    // Drain the QP ledger before terminating so a legal short launch does not
    // turn into a truncated FCT file.
    static bool drain_scheduled = false;
    static uint64_t drain_start_ns = 0;
    const char* drain_env = std::getenv("SIMAI_FLOW_DRAIN");
    const bool drain_enabled = drain_env == nullptr ||
        std::strcmp(drain_env, "0") != 0;
    const uint64_t created =
        g_simai_flows_created.load(std::memory_order_relaxed);
    const uint64_t completed =
        g_simai_flows_completed.load(std::memory_order_relaxed);
    if (drain_enabled && created != completed) {
      const uint64_t now = Simulator::Now().GetNanoSeconds();
      if (drain_start_ns == 0) {
        drain_start_ns = now;
      }
      constexpr uint64_t kDrainLimitNs = 1000000000ULL;
      if (now - drain_start_ns > kDrainLimitNs) {
        std::cerr << "Flow ledger did not close within 1s: created=" << created
                  << " completed=" << completed << std::endl;
        exit(0);
      }
      if (!drain_scheduled) {
        drain_scheduled = true;
        Simulator::Schedule(MicroSeconds(10), [this]() {
          drain_scheduled = false;
          sim_finish();
        });
      }
      return 0;
    }
    for (auto it = nodeHash.begin(); it != nodeHash.end(); it++) {
      // nodeHash keys are PackPairKey(node, direction); unpack for reporting.
      const int node = static_cast<int>(it->first >> 32);
      const int direction = static_cast<int>(it->first & 0xffffffffu);
      if (direction == 0) {
        std::cout << "sim_finish on sent, " << " Thread id: " << pthread_self() << std::endl;
        cout << "All data sent from node " << node << " is " << it->second
             << "\n";
      } else {
        std::cout << "sim_finish on received, " << " Thread id: " << pthread_self() << std::endl;
        cout << "All data received by node " << node << " is " << it->second
             << "\n";
      }
    }
    exit(0);
    return 0;
  }
  double sim_time_resolution() { return 0; }
  int sim_init(AstraSim::AstraMemoryAPI *MEM) { return 0; }
  AstraSim::timespec_t sim_get_time() {
    AstraSim::timespec_t timeSpec;
    timeSpec.time_val = Simulator::Now().GetNanoSeconds();
    return timeSpec;
  }
  virtual void sim_schedule(AstraSim::timespec_t delta,
                            void (*fun_ptr)(void *fun_arg), void *fun_arg) {
    task1 t;
    t.type = 2;
    t.fun_arg = fun_arg;
    t.msg_handler = fun_ptr;
    t.schTime = delta.time_val;
    // Track the deadline so the fast-forward kernel can bound its jumps.
    const uint64_t when = Simulator::Now().GetNanoSeconds() + t.schTime;
    g_astra_pending_ns.insert(when);
    Simulator::Schedule(NanoSeconds(t.schTime), &AstraTimerTrampoline, when,
                        t.msg_handler, t.fun_arg);
    return;
  }
  virtual int sim_send(void *buffer,   
                       uint64_t count, 
                       int type,       
                       int dst,
                       int tag,                       
                       AstraSim::sim_request *request, 
                       void (*msg_handler)(void *fun_arg), void *fun_arg) {
    dst += npu_offset;
    task1 t;
    t.src = rank;
    t.dest = dst;
    t.count = count;
    t.type = 0;
    t.fun_arg = fun_arg;
    t.msg_handler = msg_handler;
    {
      #ifdef NS3_MTP
      MtpInterface::explicitCriticalSection cs;
      #endif
      sentHash[PackFlowKey(tag, t.src, t.dest)] = t;
      #ifdef NS3_MTP
      cs.ExitSection();
      #endif
    }
    SendFlow(rank, dst, count, msg_handler, fun_arg, tag, request);
    return 0;
  }
  virtual int sim_recv(void *buffer, uint64_t count, int type, int src, int tag,
                       AstraSim::sim_request *request,
                       void (*msg_handler)(void *fun_arg), void *fun_arg) {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    AstraSim::ncclFlowTag flowTag = request->flowTag;
    src += npu_offset;
    task1 t;
    t.src = src;
    t.dest = rank;
    t.count = count;
    t.type = 1;
    t.fun_arg = fun_arg;
    t.msg_handler = msg_handler;
    AstraSim::RecvPacketEventHadndlerData* ehd = (AstraSim::RecvPacketEventHadndlerData*) t.fun_arg;
    AstraSim::EventType event = ehd->event;
    tag = ehd->flowTag.tag_id;
    const auto pending_key = PackFlowKey(tag, t.src, t.dest);
    NcclLog->writeLog(NcclLogLevel::DEBUG,"[Receive event registration] src %d sim_recv on rank %d tag_id %d channdl id %d",src,rank,tag,ehd->flowTag.channel_id);
    
    if (recvHash.find(PackFlowKey(tag, t.src, t.dest)) !=
        recvHash.end()) {
      uint64_t count = recvHash[PackFlowKey(tag, t.src, t.dest)];
      if (count == t.count) {
        recvHash.erase(PackFlowKey(tag, t.src, t.dest));
        assert(ehd->flowTag.child_flow_id == -1 && ehd->flowTag.current_flow_id == -1);
        if (auto pending = receiver_pending_queue.find(pending_key);
            pending != receiver_pending_queue.end()) {
          ehd->flowTag = pending->second;
          receiver_pending_queue.erase(pending);
        }
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        DataflowNetworkTrace::Record(
            "recv_callback", src, rank, -1, t.count, ehd->flowTag);
        t.msg_handler(t.fun_arg);
        goto sim_recv_end_section;
      } else if (count > t.count) {
        recvHash[PackFlowKey(tag, t.src, t.dest)] = count - t.count;
        assert(ehd->flowTag.child_flow_id == -1 && ehd->flowTag.current_flow_id == -1);
        if (auto pending = receiver_pending_queue.find(pending_key);
            pending != receiver_pending_queue.end()) {
          ehd->flowTag = pending->second;
          receiver_pending_queue.erase(pending);
        }
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        DataflowNetworkTrace::Record(
            "recv_callback", src, rank, -1, t.count, ehd->flowTag);
        t.msg_handler(t.fun_arg);
        goto sim_recv_end_section;
      } else {
        recvHash.erase(PackFlowKey(tag, t.src, t.dest));
        t.count -= count;
        expeRecvHash[PackFlowKey(tag, t.src, t.dest)] = t;
      }
    } else {
      if (expeRecvHash.find(PackFlowKey(tag, t.src, t.dest)) ==
          expeRecvHash.end()) {
        expeRecvHash[PackFlowKey(tag, t.src, t.dest)] = t;
          NcclLog->writeLog(NcclLogLevel::DEBUG," [Packet arrived late, registering first] recvHash do not find expeRecvHash.new make src  %d dest  %d t.count:  %llu channel_id  %d current_flow_id  %d",t.src,t.dest,t.count,tag,flowTag.current_flow_id);
          
      } else {
        uint64_t expecount =
            expeRecvHash[PackFlowKey(tag, t.src, t.dest)].count;
          NcclLog->writeLog(NcclLogLevel::DEBUG," [Packet arrived late, re-registering] recvHash do not find expeRecvHash.add make src  %d dest  %d expecount:  %d t.count:  %d tag_id  %d current_flow_id  %d",t.src,t.dest,expecount,t.count,tag,flowTag.current_flow_id);
          
      }
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif

sim_recv_end_section:    
    return 0;
  }
  void handleEvent(int dst, int cnt) {
  }
};

struct user_param {
  int thread;
  string workload;
  string dataflow_serving;
  string network_topo;
  string network_conf;
  user_param() {
    thread = 1;
    workload = "";
    network_topo = "";
    network_conf = "";
  };
  ~user_param(){};
};

static int user_param_prase(int argc,char * argv[],struct user_param* user_param){
  int opt;
  static const struct option options[] = {
      {"dataflow-serving", required_argument, nullptr, 256}, {nullptr, 0, nullptr, 0}};
  while ((opt = getopt_long(argc, argv, "ht:w:g:s:n:c:", options, nullptr)) != -1) {
    switch (opt)
    {
    case 'h':
      /* code */
      std::cout<<"-t    number of threads,default 1"<<std::endl;
      std::cout<<"-w    workloads default none "<<std::endl;
      std::cout<<"-n    network topo"<<std::endl;
      std::cout<<"-c    network_conf"<<std::endl;
      return 1;
      break;
    case 256:
      user_param->dataflow_serving = optarg;
      break;
    case 't':
      user_param->thread = stoi(optarg);
      break;
    case 'w':
      user_param->workload = optarg;
      break;
    case 'n':
      user_param->network_topo = optarg;
      break;
    case 'c':
      user_param->network_conf = optarg;
      break;
    default:
      std::cerr<<"-h    help message"<<std::endl;
      return 1;
    }
  }
  return 0 ;
}

// Per-run throughput metric. Emitted from an atexit hook because sim_finish()
// calls exit(0) as soon as the last node completes, which skips everything
// after Simulator::Run().
static void ReportSimStats() {
  const uint64_t created =
      g_simai_flows_created.load(std::memory_order_relaxed);
  const uint64_t completed =
      g_simai_flows_completed.load(std::memory_order_relaxed);
  std::cout << "[SIMAI_FLOW_LEDGER] created=" << created
            << " completed=" << completed
            << " incomplete=" << (created - completed) << std::endl;
  std::cout << "[NS3_STATS] events=" << Simulator::GetEventCount()
            << " sim_time_ns=" << Simulator::Now().GetNanoSeconds() << std::endl;
}

// Select the ns-3 event scheduler. The default (MapScheduler, a std::map) is
// fine for small scenarios but becomes the bottleneck once the queue holds
// millions of events; a binary heap is typically 1.5-4x faster there.
// Override with SIMAI_NS3_SCHEDULER=map|heap|calendar|list|priority_queue.
static void ConfigureScheduler() {
  const char *env = std::getenv("SIMAI_NS3_SCHEDULER");
  std::string choice = env ? std::string(env) : std::string("heap");
  std::string type_id;
  if (choice == "heap") {
    type_id = "ns3::HeapScheduler";
  } else if (choice == "calendar") {
    type_id = "ns3::CalendarScheduler";
  } else if (choice == "list") {
    type_id = "ns3::ListScheduler";
  } else if (choice == "priority_queue") {
    type_id = "ns3::PriorityQueueScheduler";
  } else if (choice == "map") {
    type_id = "ns3::MapScheduler";
  } else {
    std::cerr << "[ns3] unknown SIMAI_NS3_SCHEDULER='" << choice
              << "', falling back to heap" << std::endl;
    type_id = "ns3::HeapScheduler";
  }
  ObjectFactory factory;
  factory.SetTypeId(type_id);
  Simulator::SetScheduler(factory);
  // Let the fast-forward kernel bound its jumps by the earliest pending
  // ASTRA-sim timer (see AstraHorizonNs in entry.h).
  wormhole::SetHorizonProvider(&AstraHorizonNs);
  std::cout << "[NS3_STATS] scheduler=" << choice << std::endl;
}

// ---------------------------------------------------------------------------
// P4b0 network-only persistent prototype.
//
// A schedule file contains: <at_ns> <src> <dst> <bytes> <tag>.
// All flows are injected into one ns-3 timeline, so queue, QCN/PFC and rate
// state are shared. This intentionally isolates the network-state question
// from the still-unimplemented request-DAG scheduler.
// ---------------------------------------------------------------------------
struct P4B0Flow {
  uint64_t at_ns;
  int src;
  int dst;
  uint64_t bytes;
  int tag;
};

static std::atomic<uint64_t> g_p4b0_completed{0};
static uint64_t g_p4b0_total = 0;
static std::set<int> g_p4b0_done_tags;
static std::mutex g_p4b0_done_mutex;

static void P4B0Complete(void *arg) {
  AstraSim::SendPacketEventHandlerData *ehd =
      static_cast<AstraSim::SendPacketEventHandlerData *>(arg);
  const int tag = ehd ? ehd->flowTag.tag_id : -1;
  {
    std::lock_guard<std::mutex> lock(g_p4b0_done_mutex);
    if (!g_p4b0_done_tags.insert(tag).second) {
      return;
    }
  }
  const uint64_t done =
      g_p4b0_completed.fetch_add(1, std::memory_order_relaxed) + 1;
  std::cout << "[P4B0_FLOW_DONE] tag=" << tag << " completed=" << done
            << " total=" << g_p4b0_total << std::endl;
}

static void P4B0Issue(ASTRASimNetwork *network, P4B0Flow flow) {
  AstraSim::sim_request request;
  memset(&request, 0, sizeof(request));
  request.srcRank = flow.src;
  request.dstRank = flow.dst;
  request.reqType = AstraSim::BFLOAT16;
  request.reqCount = flow.bytes;
  request.flowTag.channel_id = flow.tag;
  request.flowTag.chunk_id = 0;
  request.flowTag.current_flow_id = flow.tag;
  request.flowTag.child_flow_id = -1;
  request.flowTag.sender_node = flow.src;
  request.flowTag.receiver_node = flow.dst;
  request.flowTag.flow_size = flow.bytes;
  request.flowTag.tag_id = flow.tag;
  request.flowTag.algorithm = 1;  // NCCL Ring
  request.flowTag.protocol = 2;   // Simple
  request.flowTag.gpus_per_node = gpus_per_server;
  request.flowTag.nvls_on = false;
  network->sim_send(
      nullptr, flow.bytes, 0, flow.dst, flow.tag, &request,
      P4B0Complete,
      new AstraSim::SendPacketEventHandlerData(
          nullptr, flow.src, flow.dst, flow.tag));
}

static int RunP4B0(const char *path, const std::vector<ASTRASimNetwork *> &networks) {
  const bool follow = std::getenv("SIMAI_P4B0_FOLLOW") != nullptr;
  size_t seen = 0;
  bool input_closed = !follow;

  auto ingest = [&]() {
    std::ifstream stream(path);
    if (!stream.is_open()) {
      std::cerr << "[P4B0] cannot open schedule: " << path << std::endl;
      input_closed = true;
      return false;
    }
    std::string line;
    size_t index = 0;
    size_t added = 0;
    while (std::getline(stream, line)) {
      if (index++ < seen) {
        continue;
      }
      if (line == "END") {
        input_closed = true;
        ++seen;
        continue;
      }
      std::istringstream fields(line);
      P4B0Flow flow;
      if (!(fields >> flow.at_ns >> flow.src >> flow.dst >> flow.bytes >> flow.tag)) {
        continue;
      }
      if (flow.src < 0 || flow.src >= static_cast<int>(networks.size()) ||
          flow.dst < 0 || flow.dst >= static_cast<int>(networks.size())) {
        std::cerr << "[P4B0] flow rank out of range: " << flow.src << " -> "
                  << flow.dst << std::endl;
        return false;
      }
      const uint64_t now = Simulator::Now().GetNanoSeconds();
      const uint64_t at = std::max(now, flow.at_ns);
      const uint64_t delay = at - now;
      std::function<void()> issue = [networks, flow]() {
        P4B0Issue(networks[flow.src], flow);
      };
      Simulator::Schedule(NanoSeconds(delay), issue);
      ++g_p4b0_total;
      ++seen;
      ++added;
    }
    if (added) {
      std::cout << "[P4B0_APPEND] new=" << added
                << " total=" << g_p4b0_total
                << " observed=" << seen << std::endl;
    }
    return true;
  };

  if (!ingest()) {
    return 2;
  }
  std::cout << "[P4B0_STATS] mode=network_only flows=" << g_p4b0_total
            << " follow=" << (follow ? 1 : 0)
            << " schedule=" << path << std::endl;

  std::function<void()> poll = [&]() {
    if (!ingest()) {
      Simulator::Stop();
      return;
    }
    if (input_closed &&
        g_p4b0_completed.load(std::memory_order_relaxed) == g_p4b0_total) {
      const uint64_t now = Simulator::Now().GetNanoSeconds();
      std::cout << "[SIMAI_FINISH] max_finish_tick_ns=" << now
                << " rank0_finish_tick_ns=" << now
                << " ranks=" << networks.size() << " passes=1" << std::endl;
      std::cout << "[P4B0_STATS] complete=1 flows=" << g_p4b0_total
                << " sim_time_ns=" << now << std::endl;
      Simulator::Stop();
      return;
    }
    Simulator::Schedule(MicroSeconds(follow ? 100 : 10), poll);
  };
  if (input_closed && g_p4b0_total == 0) {
    const uint64_t now = Simulator::Now().GetNanoSeconds();
    std::cout << "[SIMAI_FINISH] max_finish_tick_ns=" << now
              << " rank0_finish_tick_ns=" << now
              << " ranks=" << networks.size() << " passes=1" << std::endl;
    return 0;
  }
  Simulator::Schedule(MicroSeconds(follow ? 100 : 10), poll);
  Simulator::Run();
  Simulator::Stop(Seconds(2000000000));
  Simulator::Destroy();
  return 0;
}

// ---------------------------------------------------------------------------
// P4b0 request-level persistent engine.
//
// The schedule prototype above injects pre-compiled flows; it has no request
// state. This engine adds the missing layer: each request is a DAG of
// compute -> communication ops with per-op flow lists, a per-request state
// machine, a ready/admission queue, and a KV/HBF residency budget. Requests
// are admitted FIFO subject to `SIMAI_P4B0_C` (max in flight) and
// `SIMAI_P4B0_KV_CAP_BYTES` (KV residency). The request plan file may be
// appended while the simulation runs (`SIMAI_P4B0_FOLLOW=1`), which is the
// request-level injection API used by the Python driver.
//
// Plan format (one request per block):
//   REQ <id> <arrival_ns> <kv_bytes> <n_ops>
//   OP <compute_ns> <phase:0=prefill,1=decode> <n_flows>
//   F <src> <dst> <bytes> <tag>      (n_flows times)
//   ...
//   END
// ---------------------------------------------------------------------------
struct P4B0EngineFlow {
  int src;
  int dst;
  uint64_t bytes;
  int tag;
};

struct P4B0EngineOp {
  uint64_t compute_ns = 0;
  int phase = 0;
  int stage = 0;
  size_t declared_flows = 0;
  std::vector<P4B0EngineFlow> flows;
};

struct P4B0EngineRequest {
  int id = -1;
  uint64_t arrival_ns = 0;
  uint64_t kv_bytes = 0;
  std::vector<P4B0EngineOp> ops;
  size_t next_op = 0;
  int pending = 0;
  uint64_t start_ns = 0;
  uint64_t ttft_ns = 0;
  uint64_t finish_ns = 0;
  uint64_t flows_total = 0;
  uint64_t decode_steps = 0;
  int current_stage = 0;
  bool admitted = false;
};

class P4B0RequestEngine;

// ns-3 writes `flowTag` into the handler argument through a
// SendPacketEventHandlerData* cast, so the context must really derive from it;
// a plain struct here silently overwrote the engine/request pointers.
struct P4B0FlowCtx : public AstraSim::SendPacketEventHandlerData {
  P4B0RequestEngine *engine = nullptr;
  P4B0EngineRequest *request = nullptr;
  std::atomic<bool> finished{false};
  P4B0FlowCtx(int src, int dst, int tag)
      : AstraSim::SendPacketEventHandlerData(nullptr, src, dst, tag) {}
};

static void P4B0RequestFlowDone(void *arg);

class P4B0RequestEngine {
 public:
  P4B0RequestEngine(const std::string &path,
                    const std::vector<ASTRASimNetwork *> &networks)
      : path_(path), networks_(networks) {
    const char *c = std::getenv("SIMAI_P4B0_C");
    max_inflight_ = c ? std::max(1, std::atoi(c)) : 1;
    const char *cap = std::getenv("SIMAI_P4B0_KV_CAP_BYTES");
    kv_capacity_ = cap ? std::strtoull(cap, nullptr, 10) : 0;
    follow_ = std::getenv("SIMAI_P4B0_FOLLOW") != nullptr;
    debug_ = std::getenv("SIMAI_P4B0_DEBUG") != nullptr;
    closed_ = false;
    // Stage 0 must exist before the first plan line is parsed so that
    // arrivals and TryAdmit() never index an empty queue.
    compute_busy_.assign(1, false);
    stage_queue_.resize(1);
  }

  int Run() {
    input_.open(path_);
    if (!input_.is_open()) {
      std::cerr << "[P4B0_REQ] cannot open plan: " << path_ << std::endl;
      return 2;
    }
    std::cout << "[P4B0_REQ_STATS] mode=request_dag follow=" << (follow_ ? 1 : 0)
              << " max_inflight=" << max_inflight_
              << " kv_cap_bytes=" << kv_capacity_ << std::endl;
    PollInput();
    Simulator::Schedule(MicroSeconds(100), [this]() { PollInput(); });
    Simulator::Run();
    const bool complete =
        !requests_.empty() && completed_ == requests_.size();
    // MultithreadedSimulatorImpl::Destroy() walks m_destroyEvents and segfaults
    // on entries scheduled by the MTP wrapper in this binary, and a plain
    // return from main crashes in ns-3's static NodeList destructor. Emit the
    // ledger here and leave the process without running either teardown; all
    // FCT rows are already written by qp_finish, so flush stdio first.
    ReportSimStats();
    fflush(nullptr);
    if (!complete) {
      std::cerr << "[P4B0_ERROR] incomplete: completed=" << completed_
                << " requests=" << requests_.size()
                << " inflight=" << inflight_
                << " pending_arrivals=" << arrivals_pending_ << std::endl;
      std::_Exit(3);
    }
    std::_Exit(0);
  }

  void OnFlowDone(P4B0EngineRequest *request) {
    if (issuing_ > 0 && debug_) {
      std::cout << "[P4B0_SYNC_DONE] id=" << request->id
                << " t=" << Now() << std::endl;
    }
    if (--request->pending == 0) {
      if (request->next_op < request->ops.size()) {
        LogStep(request, request->ops[request->next_op].phase);
      }
      ++request->next_op;
      RequireSlot(request);
    }
  }

 private:
  static uint64_t Now() { return Simulator::Now().GetNanoSeconds(); }

  void PollInput() {
    if (!read_done_) {
      input_.clear();
      input_.seekg(0, std::ios::end);
      std::streamoff size = input_.tellg();
      if (size > read_pos_) {
        input_.seekg(read_pos_);
        std::string chunk(static_cast<size_t>(size - read_pos_), '\0');
        input_.read(&chunk[0], chunk.size());
        read_pos_ = size;
        buffer_ += chunk;
      }
      size_t start = 0;
      size_t newline;
      while ((newline = buffer_.find('\n', start)) != std::string::npos) {
        HandleLine(buffer_.substr(start, newline - start));
        start = newline + 1;
      }
      buffer_.erase(0, start);
      // A static plan is complete once the first read consumed it, even if the
      // writer omitted END; a followed plan stays open until END shows up.
      if (!follow_ && !closed_) {
        closed_ = true;
      }
      read_done_ = closed_;
    }
    TryAdmit();
    CheckDone();
    if (!closed_) {
      Simulator::Schedule(MicroSeconds(100), [this]() { PollInput(); });
    }
  }

  void HandleLine(const std::string &line) {
    std::istringstream fields(line);
    std::string kind;
    if (!(fields >> kind)) {
      return;
    }
    if (kind == "REQ") {
      int id;
      uint64_t arrival = 0;
      uint64_t kv = 0;
      size_t nops = 0;
      if (!(fields >> id >> arrival >> kv >> nops)) {
        return;
      }
      CommitCurrent();
      if (current_) {
        std::cerr << "[P4B0_REQ] truncated request block before REQ " << id
                  << "; keeping partial block" << std::endl;
        return;
      }
      current_ = std::make_unique<P4B0EngineRequest>();
      current_->id = id;
      current_->arrival_ns = arrival;
      current_->kv_bytes = kv;
      declared_ops_ = nops;
    } else if (kind == "OP") {
      uint64_t compute = 0;
      int phase = 0;
      int stage = 0;
      size_t nflows = 0;
      if (!current_ || !(fields >> compute >> phase)) {
        return;
      }
      // Legacy 3-column rows (compute phase nflows) keep stage 0; the PP form
      // adds a stage column: (compute phase stage nflows).
      if (!(fields >> stage)) {
        stage = 0;
        if (!(fields >> nflows)) {
          return;
        }
      } else if (!(fields >> nflows)) {
        nflows = static_cast<size_t>(stage);
        stage = 0;
      }
      if (current_->ops.size() >= declared_ops_) {
        return;
      }
      P4B0EngineOp op;
      op.compute_ns = compute;
      op.phase = phase;
      op.stage = stage;
      op.declared_flows = nflows;
      op.flows.reserve(nflows);
      current_->ops.push_back(std::move(op));
    } else if (kind == "F") {
      P4B0EngineFlow flow;
      if (!current_ || current_->ops.empty() ||
          current_->ops.back().flows.size() >=
              current_->ops.back().declared_flows ||
          !(fields >> flow.src >> flow.dst >> flow.bytes >> flow.tag)) {
        return;
      }
      current_->ops.back().flows.push_back(flow);
    } else if (kind == "END") {
      CommitCurrent();
      closed_ = true;
      return;
    }
    CommitCurrent();
  }

  void CommitCurrent() {
    if (!current_ || current_->ops.size() != declared_ops_) {
      return;
    }
    for (const P4B0EngineOp &op : current_->ops) {
      if (op.flows.size() != op.declared_flows) {
        return;
      }
    }
    for (const P4B0EngineOp &op : current_->ops) {
      current_->flows_total += op.flows.size();
      pp_ = std::max(pp_, op.stage + 1);
    }
    if (static_cast<int>(compute_busy_.size()) < pp_) {
      compute_busy_.resize(pp_, false);
      stage_queue_.resize(pp_);
    }
    P4B0EngineRequest *request = current_.get();
    requests_.push_back(std::move(current_));
    current_.reset();
    declared_ops_ = 0;
    // A request enters the stage that owns its first op (stage 0 unless the
    // plan pins a replica to another compute calendar).
    const int entry_stage = request->ops.empty() ? 0 : request->ops.front().stage;
    const uint64_t now = Now();
    if (request->arrival_ns <= now) {
      stage_queue_[entry_stage].push_back(request);
      TryAdmit();
    } else {
      ++arrivals_pending_;
      const uint64_t delay = request->arrival_ns - now;
      Simulator::Schedule(NanoSeconds(delay), [this, request]() {
        --arrivals_pending_;
        const int entry_stage =
            request->ops.empty() ? 0 : request->ops.front().stage;
        stage_queue_[entry_stage].push_back(request);
        TryAdmit();
        CheckDone();
      });
    }
    std::cout << "[P4B0_ARRIVAL] id=" << request->id
              << " arrival_ns=" << request->arrival_ns
              << " kv_bytes=" << request->kv_bytes
              << " ops=" << request->ops.size()
              << " flows=" << request->flows_total
              << " decode_steps=" << request->decode_steps << std::endl;
  }

  // Per-stage compute occupancy: at most one op's compute per stage at a
  // time. The slot is released as soon as compute finishes, so other
  // requests' flows keep overlapping; a request re-acquires a slot for its
  // next op. This is the compute calendar: PP=1 with C>1 no longer runs C
  // requests "on all GPUs at once".
  void TryAdmit() {
    for (int stage = 0; stage < pp_; ++stage) {
      while (!stage_queue_[stage].empty() ||
             (stage == 0 && !reentry_.empty())) {
        if (compute_busy_[stage]) {
          break;
        }
        const bool from_reentry = (stage == 0 && !reentry_.empty());
        P4B0EngineRequest *request = from_reentry
            ? reentry_.front()
            : stage_queue_[stage].front();
        if (stage == 0 && !request->admitted && inflight_ >= max_inflight_) {
          break;
        }
        if (stage == 0 && !request->admitted && kv_capacity_ > 0 &&
            kv_used_ + request->kv_bytes > kv_capacity_) {
          if (inflight_ == 0) {
            std::cerr << "[P4B0_REQ] KV deadlock: id=" << request->id
                      << " kv_bytes=" << request->kv_bytes
                      << " used=" << kv_used_
                      << " cap=" << kv_capacity_ << std::endl;
            Simulator::Stop();
          }
          break;
        }
        if (from_reentry) {
          reentry_.pop_front();
        } else {
          stage_queue_[stage].pop_front();
        }
        compute_busy_[stage] = true;
        request->current_stage = stage;
        if (!request->admitted) {
          request->admitted = true;
          ++inflight_;
          kv_used_ += request->kv_bytes;
          kv_peak_ = std::max(kv_peak_, kv_used_);
          request->start_ns = Now();
          std::cout << "[P4B0_ADMIT] id=" << request->id
                    << " start_ns=" << request->start_ns
                    << " inflight=" << inflight_ << " kv_used=" << kv_used_
                    << " kv_cap=" << kv_capacity_ << std::endl;
        } else if (stage != 0) {
          std::cout << "[P4B0_STAGE] id=" << request->id
                    << " stage=" << stage << " t=" << Now() << std::endl;
        }
        StartCompute(request);
      }
    }
  }

  void LogStep(P4B0EngineRequest *request, int phase) {
    if (phase != 1) {
      return;
    }
    ++request->decode_steps;
    std::cout << "[P4B0_STEP] id=" << request->id
              << " step=" << request->decode_steps
              << " t=" << Now() << std::endl;
  }

  void StartCompute(P4B0EngineRequest *request) {
    if (request->next_op >= request->ops.size()) {
      FinishRequest(request);
      return;
    }
    const P4B0EngineOp &op = request->ops[request->next_op];
    if (op.phase == 1 && request->ttft_ns == 0) {
      request->ttft_ns = Now();
    }
    const uint64_t delay = std::max<uint64_t>(1, op.compute_ns);
    Simulator::Schedule(NanoSeconds(delay), [this, request]() {
      OnComputeDone(request);
    });
  }

  // Queue the request for the stage that owns its next op.
  void RequireSlot(P4B0EngineRequest *request) {
    if (request->next_op >= request->ops.size()) {
      FinishRequest(request);
      return;
    }
    const int stage = request->ops[request->next_op].stage;
    request->current_stage = stage;
    if (stage == 0 && request->admitted) {
      reentry_.push_back(request);
    } else {
      stage_queue_[stage].push_back(request);
    }
    TryAdmit();
    CheckDone();
  }

  void OnComputeDone(P4B0EngineRequest *request) {
    P4B0EngineOp &op = request->ops[request->next_op];
    if (request->current_stage < static_cast<int>(compute_busy_.size())) {
      compute_busy_[request->current_stage] = false;
    }
    if (debug_) {
      std::cout << "[P4B0_OP] id=" << request->id
                << " op=" << request->next_op << " t=" << Now()
                << " flows=" << op.flows.size()
                << " phase=" << op.phase << std::endl;
    }
    if (op.flows.empty()) {
      LogStep(request, op.phase);
      ++request->next_op;
      RequireSlot(request);
      return;
    }
    request->pending = static_cast<int>(op.flows.size());
    for (const P4B0EngineFlow &flow : op.flows) {
      IssueFlow(request, flow);
    }
  }

  void IssueFlow(P4B0EngineRequest *request, const P4B0EngineFlow &flow) {
    ++issuing_;
    struct IssuingGuard {
      int &depth;
      explicit IssuingGuard(int &value) : depth(value) {}
      ~IssuingGuard() { --depth; }
    } guard(issuing_);
    if (flow.src < 0 || flow.src >= static_cast<int>(networks_.size()) ||
        flow.dst < 0 || flow.dst >= static_cast<int>(networks_.size())) {
      std::cerr << "[P4B0_REQ] flow rank out of range: " << flow.src << " -> "
                << flow.dst << std::endl;
      return;
    }
    AstraSim::sim_request sim_request;
    memset(&sim_request, 0, sizeof(sim_request));
    sim_request.srcRank = flow.src;
    sim_request.dstRank = flow.dst;
    sim_request.reqType = AstraSim::BFLOAT16;
    sim_request.reqCount = flow.bytes;
    sim_request.flowTag.channel_id = flow.tag;
    sim_request.flowTag.chunk_id = 0;
    sim_request.flowTag.current_flow_id = flow.tag;
    sim_request.flowTag.child_flow_id = -1;
    sim_request.flowTag.sender_node = flow.src;
    sim_request.flowTag.receiver_node = flow.dst;
    sim_request.flowTag.flow_size = flow.bytes;
    sim_request.flowTag.tag_id = flow.tag;
    sim_request.flowTag.algorithm = 1;  // NCCL Ring
    sim_request.flowTag.protocol = 2;   // Simple
    sim_request.flowTag.gpus_per_node = gpus_per_server;
    sim_request.flowTag.nvls_on = false;
    flow_ctx_.push_back(std::make_unique<P4B0FlowCtx>(
        flow.src, flow.dst, flow.tag));
    P4B0FlowCtx *ctx = flow_ctx_.back().get();
    ctx->engine = this;
    ctx->request = request;
    ++flows_scheduled_;
    networks_[flow.src]->sim_send(
        nullptr, flow.bytes, 0, flow.dst, flow.tag, &sim_request,
        P4B0RequestFlowDone,
        static_cast<AstraSim::SendPacketEventHandlerData *>(ctx));
  }

  void FinishRequest(P4B0EngineRequest *request) {
    request->finish_ns = Now();
    if (request->ttft_ns == 0) {
      // Prefill-only requests never enter a decode op; their first output is
      // available when the request completes.
      request->ttft_ns = request->finish_ns;
    }
    kv_used_ = kv_used_ >= request->kv_bytes ? kv_used_ - request->kv_bytes : 0;
    if (inflight_ > 0) {
      --inflight_;
    }
    ++completed_;
    std::cout << "[P4B0_REQ] id=" << request->id
              << " arrival_ns=" << request->arrival_ns
              << " start_ns=" << request->start_ns
              << " ttft_ns=" << request->ttft_ns
              << " finish_ns=" << request->finish_ns
              << " kv_bytes=" << request->kv_bytes
              << " ops=" << request->ops.size()
              << " flows=" << request->flows_total
              << " decode_steps=" << request->decode_steps << std::endl;
    TryAdmit();
    CheckDone();
  }

  void CheckDone() {
    if (!closed_ || current_ || arrivals_pending_ != 0 ||
        completed_ != requests_.size()) {
      return;
    }
    if (stop_reported_) {
      return;
    }
    // AstraSim fires the send handler when the last chunk leaves the sender,
    // while the ledger counts receiver-side qp_finish. Drain the tail so the
    // P0 gate sees created == completed == FCT rows before the timeline stops.
    const uint64_t created =
        g_simai_flows_created.load(std::memory_order_relaxed);
    const uint64_t finished =
        g_simai_flows_completed.load(std::memory_order_relaxed);
    if (created != finished) {
      if (!drain_scheduled_) {
        drain_scheduled_ = true;
        Simulator::Schedule(MicroSeconds(10), [this]() {
          drain_scheduled_ = false;
          CheckDone();
        });
      }
      return;
    }
    stop_reported_ = true;
    const uint64_t now = Now();
    std::cout << "[SIMAI_FINISH] max_finish_tick_ns=" << now
              << " rank0_finish_tick_ns=" << now
              << " ranks=" << networks_.size() << " passes=1" << std::endl;
    std::cout << "[P4B0_STATS] mode=request_dag requests=" << requests_.size()
              << " completed=" << completed_
              << " flows=" << flows_scheduled_
              << " max_inflight=" << max_inflight_
              << " kv_cap_bytes=" << kv_capacity_
              << " kv_peak_bytes=" << kv_peak_
              << " sim_time_ns=" << now << std::endl;
    Simulator::Stop();
  }

  std::string path_;
  std::vector<ASTRASimNetwork *> networks_;
  std::ifstream input_;
  std::streamoff read_pos_ = 0;
  std::string buffer_;
  std::unique_ptr<P4B0EngineRequest> current_;
  size_t declared_ops_ = 0;
  std::vector<std::unique_ptr<P4B0EngineRequest>> requests_;
  std::vector<std::unique_ptr<P4B0FlowCtx>> flow_ctx_;
  std::deque<P4B0EngineRequest *> ready_;
  std::vector<bool> compute_busy_;
  std::vector<std::deque<P4B0EngineRequest *>> stage_queue_;
  std::deque<P4B0EngineRequest *> reentry_;
  int pp_ = 1;
  size_t arrivals_pending_ = 0;
  size_t completed_ = 0;
  int inflight_ = 0;
  int max_inflight_ = 1;
  uint64_t kv_capacity_ = 0;
  uint64_t kv_used_ = 0;
  uint64_t kv_peak_ = 0;
  uint64_t flows_scheduled_ = 0;
  int issuing_ = 0;
  bool debug_ = false;
  bool follow_ = false;
  bool closed_ = false;
  bool read_done_ = false;
  bool drain_scheduled_ = false;
  bool stop_reported_ = false;
};

static void P4B0RequestFlowDone(void *arg) {
  AstraSim::SendPacketEventHandlerData *ehd =
      static_cast<AstraSim::SendPacketEventHandlerData *>(arg);
  if (ehd == nullptr) {
    return;
  }
  P4B0FlowCtx *ctx = static_cast<P4B0FlowCtx *>(ehd);
  if (ctx->engine == nullptr) {
    return;
  }
  // AstraSim may deliver the handler more than once for one flow; count the
  // first completion only so the per-op barrier cannot underflow.
  if (ctx->finished.exchange(true)) {
    return;
  }
  ctx->engine->OnFlowDone(ctx->request);
}

#include "DataflowReference.h"
#include "NativeDataflowServing.h"

int main(int argc, char *argv[]) {
  struct user_param user_param;
  if (std::getenv("AS_LOG_NAME") == nullptr) {
    MockNcclLog::set_log_name("SimAI.log");
  }
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  NcclLog->writeLog(NcclLogLevel::INFO," init SimAI.log ");
  if(user_param_prase(argc,argv,&user_param)){
    return 0;
  }
  #ifdef NS3_MTP
  MtpInterface::Enable(user_param.thread);
  #endif

  ConfigureScheduler();
  std::atexit(ReportSimStats);

  main1(user_param.network_topo,user_param.network_conf);
  int nodes_num = node_num - switch_num;
  int gpu_num = node_num - nvswitch_num - switch_num;

  std::map<int, int> node2nvswitch; 
  for(int i = 0; i < gpu_num; ++ i) {
    node2nvswitch[i] = gpu_num + i / gpus_per_server;
  }
  for(int i = gpu_num; i < gpu_num + nvswitch_num; ++ i){
    node2nvswitch[i] = i;
    NVswitchs.push_back(i);
  } 

  LogComponentEnable("OnOffApplication", LOG_LEVEL_INFO);
  LogComponentEnable("PacketSink", LOG_LEVEL_INFO);
  LogComponentEnable("GENERIC_SIMULATION", LOG_LEVEL_INFO);

  if (!user_param.dataflow_serving.empty()) {
    if (user_param.thread != 1 || packet_payload_size != 1024) {
      std::cerr << "[DATAFLOW_SERVING_ERROR] native serving requires one thread and MTU 1024\n";
      return 3;
    }
    setenv("SIMAI_NATIVE_DATAFLOW_SERVING", "1", 1);
  }
  std::vector<ASTRASimNetwork *> networks(nodes_num, nullptr);
  std::vector<AstraSim::Sys *> systems(nodes_num, nullptr);

  for (int j = 0; j < nodes_num; j++) {
    networks[j] =
        new ASTRASimNetwork(j ,0);
    systems[j ] = new AstraSim::Sys(
        networks[j], 
        nullptr,                  
        j,                        
        0,               
        1,                        
        {nodes_num},        
        {1},          
        "", 
        user_param.workload, 
        1, 
        1,          
        1,          
        1,
        0,                 
        RESULT_PATH, 
        "test1",            
        true,               
        false,               
        gpu_type,
        {gpu_num},
        NVswitchs,
        gpus_per_server
    );
    systems[j ]->nvswitch_id = node2nvswitch[j];
    systems[j ]->num_gpus = nodes_num - nvswitch_num;
  }
  if (user_param.dataflow_serving.empty() &&
      (systems[0]->workload->usesPdHandoff() || systems[0]->workload->usesLocalPd()) &&
      (user_param.thread != 1 || systems[0]->workload->all_gpus != gpu_num)) {
    std::cerr << "P/D Dataflow requires one ns-3 thread and a topology containing exactly its GPU ranks"
              << std::endl;
    return 1;
  }
  if (!user_param.dataflow_serving.empty()) {
    NativeDataflowServing serving(networks, systems, gpu_num, user_param.workload);
    return serving.Run(user_param.dataflow_serving);
  }
  const char *dataflow_reference = std::getenv("SIMAI_DATAFLOW_REFERENCE");
  if (dataflow_reference != nullptr) {
    if (user_param.thread != 1 || packet_payload_size != 1024) {
      std::cerr << "[DFREF_ERROR] reference requires one thread and a 1024 B payload"
                << std::endl;
      return 2;
    }
    DataflowReference reference(networks, systems, gpu_num);
    return reference.Run(dataflow_reference);
  }
  const char *p4b0_requests = std::getenv("SIMAI_P4B0_REQUESTS");
  if (p4b0_requests != nullptr) {
    P4B0RequestEngine engine(p4b0_requests, networks);
    return engine.Run();
  }
  const char *p4b0_schedule = std::getenv("SIMAI_P4B0_SCHEDULE");
  if (p4b0_schedule != nullptr) {
    return RunP4B0(p4b0_schedule, networks);
  }

  for (int i = 0; i < nodes_num; i++) {
    systems[i]->workload->fire();
  }
  std::cout << "simulator run " << std::endl;

  Simulator::Run();
  Simulator::Stop(Seconds(2000000000));
  Simulator::Destroy();
  
  #ifdef NS3_MPI
  MpiInterface::Disable ();
  #endif
  return 0;
}
