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

#ifndef __ENTRY_H__
#define __ENTRY_H__

#undef PGO_TRAINING
#define PATH_TO_PGO_CONFIG "path_to_pgo_config"
#define _QPS_PER_CONNECTION_  1
#include "common.h"
#include "astra-sim/workload/MoeExecutionGraph.hh"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/error-model.h"
#include "ns3/global-route-manager.h"
#include "ns3/internet-module.h"
#include "ns3/ipv4-static-routing-helper.h"
#include "ns3/packet.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/qbb-helper.h"
#include <fstream>
#include <iostream>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <ns3/rdma-client-helper.h>
#include <ns3/rdma-client.h>
#include <ns3/rdma-driver.h>
#include <ns3/rdma.h>
#include <ns3/sim-setting.h>
#include <ns3/switch-node.h>
#include <time.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#ifdef NS3_MTP
#include "ns3/mtp-interface.h"
#endif
#include <set>

// ---------------------------------------------------------------------------
// ASTRA-sim timer horizon.
//
// Every compute completion is scheduled through sim_schedule().  Keeping the
// pending deadlines in a multiset lets the ns-3 side ask "when can the next
// collective possibly start?" — the earliest pending tick.  A packet-level
// fast-forward must never jump past that instant, otherwise it would skip over
// the arrival of new flows.
// ---------------------------------------------------------------------------
std::multiset<uint64_t> g_astra_pending_ns;

uint64_t AstraHorizonNs() {
  return g_astra_pending_ns.empty() ? ~0ull : *g_astra_pending_ns.begin();
}

void AstraTimerTrampoline(uint64_t when, void (*fn)(void *), void *arg) {
  std::multiset<uint64_t>::iterator it = g_astra_pending_ns.find(when);
  if (it != g_astra_pending_ns.end()) g_astra_pending_ns.erase(it);
  fn(arg);
}
#include"SimCCL/mock/MockNcclQps.h"
#include "SimCCL/mock/MockNcclLog.h"
using namespace ns3;
using namespace std;


// These bookkeeping tables are touched 3-6 times for every packet and ACK, so
// they use a packed 64-bit key plus hashing instead of std::map keyed on nested
// std::pair (two red-black-tree descents per lookup).
//   PackFlowKey(a, b, c) replaces std::make_pair(a, std::make_pair(b, c))
//   PackPairKey(a, b)    replaces std::make_pair(a, b)
static inline uint64_t PackFlowKey(int a, int b, int c) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
         (static_cast<uint64_t>(static_cast<uint16_t>(b)) << 16) |
         static_cast<uint64_t>(static_cast<uint16_t>(c));
}
static inline uint64_t PackPairKey(int a, int b) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(b));
}

// Network trace supplement for single-request DataFlow profiles. QP events
// share a (src, dst, port) key. Logical callbacks have port=-1, since a
// callback may correspond to more than one QP.
class DataflowNetworkTrace {
 public:
  static bool Enabled() { return Path() != nullptr && *Path() != '\0'; }

  static void Record(const char* event, int src, int dst, int port,
                     uint64_t bytes, const AstraSim::ncclFlowTag& tag,
                     int64_t launch_ns = -1, int64_t op = -1,
                     uint64_t wire_bytes = 0, uint64_t rtt_ns = 0,
                     uint64_t bandwidth_bps = 0) {
    if (!Enabled()) return;

    static DataflowNetworkTrace trace(Path());
    std::lock_guard<std::mutex> lock(trace.mutex_);
    trace.output_ << event << ',' << Simulator::Now().GetNanoSeconds() << ','
                  << src << ',' << dst << ',' << port << ',' << bytes << ','
                  << tag.tag_id << ',' << tag.current_flow_id << ','
                  << tag.channel_id << ',' << tag.chunk_id << ','
                  << tag.algorithm << ',' << tag.protocol << ',' << launch_ns
                  << ',' << Kind(tag.tag_id) << ',' << op << ',' << wire_bytes
                  << ',' << rtt_ns << ',' << bandwidth_bps << ','
                  << (tag.nvls_on ? 1 : 0) << ',' << tag.gpus_per_node << ',';
    auto separator = "";
    for (int child : tag.tree_flow_list) {
      trace.output_ << separator << child;
      separator = ";";
    }
    trace.output_ << '\n';
    if (!trace.output_) {
      throw std::runtime_error("cannot write DataFlow network trace");
    }
  }

 private:
  static const char* Path() {
    static const char* path = std::getenv("SIMAI_DATAFLOW_NETWORK_TRACE");
    return path;
  }

  explicit DataflowNetworkTrace(const char* path) : output_(path) {
    if (!output_) {
      throw std::runtime_error(std::string("cannot open DataFlow network trace: ")
                               + path);
    }
    output_ << "event,tick_ns,src,dst,port,bytes,tag,flow_id,channel,chunk,"
               "algorithm,protocol,launch_ns,kind,op,wire_bytes,rtt_ns,"
               "bandwidth_bps,nvls,gpus_per_node,child_flow_ids\n";
  }

  static const char* Kind(int tag) {
    if (tag >= 0x71000000) return "ep";
    if (tag >= 0x70000000) return "pp";
    if (AstraSim::Moe::IsGraphTag(tag)) return "graph";
    return "collective";
  }

  std::ofstream output_;
  std::mutex mutex_;
};

// key: PackFlowKey(tag, sender_node, receiver_node)
std::unordered_map<uint64_t, AstraSim::ncclFlowTag> receiver_pending_queue;


// key: PackFlowKey(port, src, dst)
std::unordered_map<uint64_t, AstraSim::ncclFlowTag> sender_src_port_map; 
struct task1 {
  int src;
  int dest;
  int type;
  uint64_t count;
  void *fun_arg;
  void (*msg_handler)(void *fun_arg);
  double schTime; 
};
// key: PackFlowKey(tag, sender_node, receiver_node)
std::unordered_map<uint64_t, struct task1> expeRecvHash;
std::unordered_map<uint64_t, uint64_t> recvHash;
std::unordered_map<uint64_t, struct task1> sentHash;
// key: PackPairKey(node, direction)
std::unordered_map<uint64_t, int64_t> nodeHash;

// Concurrent collective instances can reuse the flow IDs of a cached model.
// Each instance has its own tag, shared by all QPs for the logical flow.
struct FlowCompletionKey {
  uint64_t tagged_endpoints;
  int flow_id;

  bool operator==(const FlowCompletionKey& other) const {
    return tagged_endpoints == other.tagged_endpoints && flow_id == other.flow_id;
  }
};

struct FlowCompletionHash {
  size_t operator()(const FlowCompletionKey& key) const {
    const auto endpoints = std::hash<uint64_t>{}(key.tagged_endpoints);
    const auto flow = std::hash<int>{}(key.flow_id);
    return endpoints ^ (flow + 0x9e3779b9u + (endpoints << 6) + (endpoints >> 2));
  }
};

static FlowCompletionKey MakeFlowCompletionKey(
    const AstraSim::ncclFlowTag& tag, int src, int dst) {
  return {PackFlowKey(tag.tag_id, src, dst), tag.current_flow_id};
}

std::unordered_map<FlowCompletionKey, int, FlowCompletionHash> waiting_to_sent_callback;
std::unordered_map<FlowCompletionKey, int, FlowCompletionHash> waiting_to_notify_receiver;
std::unordered_map<FlowCompletionKey, uint64_t, FlowCompletionHash> received_chunksize;
std::unordered_map<FlowCompletionKey, uint64_t, FlowCompletionHash> sent_chunksize;

// P0 completion ledger. "created" counts every RDMA QP handed to ns-3 in
// SendFlow(); "completed" counts qp_finish() calls (one FCT row each). A
// successful run must satisfy created == completed == FCT rows. Keeping the
// counters in the simulator, rather than inferring them from output length,
// gives the validity gate an independent truncation check.
std::atomic<uint64_t> g_simai_flows_created{0};
std::atomic<uint64_t> g_simai_flows_completed{0};
bool is_sending_finished(const FlowCompletionKey& key) {
  auto it = waiting_to_sent_callback.find(key);
  if (it != waiting_to_sent_callback.end()) {
    if (--it->second == 0) {
      waiting_to_sent_callback.erase(it);
      return true;
    }
  }
  return false;
}

bool is_receive_finished(const FlowCompletionKey& key) {
  auto it = waiting_to_notify_receiver.find(key);
  if (it != waiting_to_notify_receiver.end()) {
    if (--it->second == 0) {
      waiting_to_notify_receiver.erase(it);
      return true;
    }
  }
  return false;
}

void SendFlow(int src, int dst, uint64_t maxPacketCount,
              void (*msg_handler)(void *fun_arg), void *fun_arg, int tag, AstraSim::sim_request *request) {
  MockNcclLog*NcclLog = MockNcclLog::getInstance();
  uint64_t PacketCount=((maxPacketCount+_QPS_PER_CONNECTION_-1)/_QPS_PER_CONNECTION_);
  uint64_t leftPacketCount = maxPacketCount;
  for(int index = 0 ;index<_QPS_PER_CONNECTION_;index++){
  uint64_t real_PacketCount = min(PacketCount,leftPacketCount);
  leftPacketCount-=real_PacketCount;
  g_simai_flows_created.fetch_add(1, std::memory_order_relaxed);
  uint32_t port = portNumber[src][dst]++; 
    {
      #ifdef NS3_MTP
      MtpInterface::explicitCriticalSection cs;
      #endif
      sender_src_port_map[PackFlowKey(port, src, dst)] = request->flowTag;
      #ifdef NS3_MTP
      cs.ExitSection();
      #endif
    }
  int flow_id = request->flowTag.current_flow_id;
  bool nvls_on = request->flowTag.nvls_on;
  int pg = 3, dport = 100;

  // send_lat bucketing: select latency based on (algorithm, protocol) from NCCL v2.30 tuning.
  // Formula: send_lat_ns = (baseLatencies[algo][proto] + hwLatencies[hw][algo][proto]) * 1000
  // Source: nccl-2.30/src/graph/tuning.cc L150-174
  // Table value 0 = unsupported (algo, proto) combo → use default fallback.
  // NVLINK table: for same-node (intra-node) communication
  static const int send_lat_table_nvlink[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat(0.6,1.25,4) */  {7400, 15250, 12400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat(0.6,1.9,3.4) */  {7200, 15900, 11800},
    /* CollNetDir: baseLat(0)+hwLat(0,0,3.7)              */  {0, 0, 3700},
    /* CollNetChn: baseLat(0)+hwLat(0,0,2.8)              */  {0, 0, 2800},
    /* NVLS:       baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* NVLS_TREE:  baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* PAT:        baseLat(8)+hwLat(0,0,4), Simple-only   */  {0, 0, 12000},
  };
  // NET table: for cross-node (inter-node) communication
  static const int send_lat_table_net[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat_NET(5,8.5,14)   */  {11800, 22500, 22400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat_NET(2.7,4,14)    */  {9300, 18000, 22400},
    /* CollNetDir: baseLat(0)+hwLat_NET(0,0,31)               */  {0, 0, 31000},
    /* CollNetChn: baseLat(0)+hwLat_NET(0,0,30)               */  {0, 0, 30000},
    /* NVLS:       baseLat(0)+hwLat_NET(0,0,18)               */  {0, 0, 18000},
    /* NVLS_TREE:  baseLat(0)+hwLat_NET(0,0,20.9)             */  {0, 0, 20900},
    /* PAT:        baseLat(8)+hwLat_NET(0,0,14), Simple-only  */  {0, 0, 22000},
  };

  int send_lat = 6000; // default fallback (6 μs)
  int algo = request->flowTag.algorithm;
  int proto = request->flowTag.protocol;
  if (algo >= 0 && algo < 7 && proto >= 0 && proto < 3) {
    // Dynamic link type detection: use gpus_per_node from flowTag (set by NcclFlowModel)
    int gpus_per_node = request->flowTag.gpus_per_node;
    if (gpus_per_node <= 0) gpus_per_node = 8; // fallback for v2.20 / backward compat
    bool same_node = (src / gpus_per_node) == (dst / gpus_per_node);
    const int (*table)[3] = same_node ? send_lat_table_nvlink : send_lat_table_net;
    int table_val = table[algo][proto];
    if (table_val > 0) { // 0 = unsupported combo, keep default
      send_lat = table_val;
    }
  }
  // A validated per-flow profile outranks the generic algo/protocol table but
  // remains below AS_SEND_LAT.  It carries only the uncovered launch/host
  // portion; ns-3 still computes wire serialization itself.
  if (request->flowTag.has_start_latency) {
    send_lat = static_cast<int>(request->flowTag.start_latency_ns);
  }
  // AS_SEND_LAT env var overrides everything (highest priority, for A/B experiments).
  // Unit: nanoseconds, same as the tables above. The ns-3 time base here is
  // nanoseconds (AstraSimNetwork.cc schedules with NanoSeconds and nothing ever
  // calls Time::SetResolution(Time::PS)), so the value is fed to NanoSeconds()
  // as-is. It used to be multiplied by 1000 ("ns -> ps") and passed to
  // Time(<int>), which turned every 7.2 us chunk delay into 7.2 ms -- a 1000x
  // inflation that alone made collective comm look like 99% of a run.
  const char* send_lat_env = std::getenv("AS_SEND_LAT");
  if (send_lat_env) {
    try {
      send_lat = std::stoi(send_lat_env);
    } catch (const std::invalid_argument& e) {
      NcclLog->writeLog(NcclLogLevel::ERROR,"send_lat set error");
      exit(-1);
    }
  }
  flow_input.idx++;
  if(real_PacketCount == 0) real_PacketCount = 1;
  if (DataflowNetworkTrace::Enabled()) {
    DataflowNetworkTrace::Record(
        "issue", src, dst, port, real_PacketCount, request->flowTag,
        Simulator::Now().GetNanoSeconds() + send_lat, request->layerNum);
  }
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," [Packet sending event]  %dSendFlow to  %d channelid:  %d flow_id  %d srcip  %d dstip  %d size:  %llu at the tick:  %d",src,dst,tag,flow_id,serverAddress[src],serverAddress[dst],maxPacketCount,AstraSim::Sys::boostedTick());
    NcclLog->writeLog(NcclLogLevel::DEBUG," request->flowTag [Packet sending event]  %dSendFlow to  %d tag_id:  %d flow_id  %d srcip  %d dstip  %d size:  %llu at the tick:  %d",request->flowTag.sender_node,request->flowTag.receiver_node,request->flowTag.tag_id,request->flowTag.current_flow_id,serverAddress[src],serverAddress[dst],maxPacketCount,AstraSim::Sys::boostedTick());
  RdmaClientHelper clientHelper(
      pg, serverAddress[src], serverAddress[dst], port, dport, real_PacketCount,
      has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(src)][n.Get(dst)]) : 0,
      global_t == 1 ? maxRtt : pairRtt[src][dst], msg_handler, fun_arg, tag,
      src, dst);
  if(nvls_on) clientHelper.SetAttribute("NVLS_enable", UintegerValue (1));
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    ApplicationContainer appCon = clientHelper.Install(n.Get(src));
    appCon.Start(NanoSeconds(send_lat));
    const auto key = MakeFlowCompletionKey(request->flowTag, src, dst);
    ++waiting_to_sent_callback[key];
    const int pending_receives = ++waiting_to_notify_receiver[key];
    NcclLog->writeLog(NcclLogLevel::DEBUG,
                      "waiting_to_notify_receiver tag %d flow %d src %d dst %d count %d",
                      request->flowTag.tag_id, key.flow_id, src, dst, pending_receives);
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  }
}

void notify_receiver_receive_data(int sender_node, int receiver_node,
                                  uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;   
    #endif                         
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," %d notify recevier:  %d message size:  %llu",sender_node,receiver_node,message_size);
    int tag = flowTag.tag_id;   
    if (expeRecvHash.find(PackFlowKey(tag, sender_node, receiver_node)) != expeRecvHash.end()) {
      task1 t2 =
          expeRecvHash[PackFlowKey(tag, sender_node, receiver_node)];
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," %d notify recevier:  %d message size:  %llu t2.count:  %llu channle id:  %d",sender_node,receiver_node,message_size,t2.count,flowTag.channel_id);
      AstraSim::RecvPacketEventHadndlerData* ehd = (AstraSim::RecvPacketEventHadndlerData*) t2.fun_arg;
      if (message_size == t2.count) {
        NcclLog->writeLog(NcclLogLevel::DEBUG," message_size = t2.count expeRecvHash.erase  %d notify recevier:  %d message size:  %llu channel_id  %d",sender_node,receiver_node,message_size,tag);
        expeRecvHash.erase(PackFlowKey(tag, sender_node, receiver_node));
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        assert(ehd->flowTag.current_flow_id == -1 && ehd->flowTag.child_flow_id == -1);
        ehd->flowTag = flowTag;
        DataflowNetworkTrace::Record(
            "recv_callback", sender_node, receiver_node, -1, t2.count, flowTag);
        t2.msg_handler(t2.fun_arg);
        goto receiver_end_1st_section;
      } else if (message_size > t2.count) {
        recvHash[PackFlowKey(tag, sender_node, receiver_node)] =
            message_size - t2.count;
        NcclLog->writeLog(NcclLogLevel::DEBUG,"message_size > t2.count expeRecvHash.erase %d notify recevier:  %d message size:  %llu channel_id  %d",sender_node,receiver_node,message_size,tag);
        expeRecvHash.erase(PackFlowKey(tag, sender_node, receiver_node));
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        assert(ehd->flowTag.current_flow_id == -1 && ehd->flowTag.child_flow_id == -1);
        ehd->flowTag = flowTag;
        DataflowNetworkTrace::Record(
            "recv_callback", sender_node, receiver_node, -1, t2.count, flowTag);
        t2.msg_handler(t2.fun_arg);
        goto receiver_end_1st_section;
      } else {
        t2.count -= message_size;
        expeRecvHash[PackFlowKey(tag, sender_node, receiver_node)] = t2;
      }
    } else {
      receiver_pending_queue[PackFlowKey(tag, sender_node, receiver_node)] = flowTag;
      if (recvHash.find(PackFlowKey(tag, sender_node, receiver_node)) ==
          recvHash.end()) {
        recvHash[PackFlowKey(tag, sender_node, receiver_node)] =
            message_size;
      } else {
        recvHash[PackFlowKey(tag, sender_node, receiver_node)] +=
            message_size;
      }
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  receiver_end_1st_section:
    {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs2;
    #endif  
    if (nodeHash.find(PackPairKey(receiver_node, 1)) == nodeHash.end()) {
      nodeHash[PackPairKey(receiver_node, 1)] = message_size;
    } else {
      nodeHash[PackPairKey(receiver_node, 1)] += message_size;
    }
    #ifdef NS3_MTP
    cs2.ExitSection();
    #endif
    }
  }
}

void notify_sender_sending_finished(int sender_node, int receiver_node,
                                    uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  { 
    MockNcclLog * NcclLog = MockNcclLog::getInstance();
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif    
    int tag = flowTag.tag_id;        
    if (sentHash.find(PackFlowKey(tag, sender_node, receiver_node)) !=
      sentHash.end()) {
      task1 t2 = sentHash[PackFlowKey(tag, sender_node, receiver_node)];
      AstraSim::SendPacketEventHandlerData* ehd = (AstraSim::SendPacketEventHandlerData*) t2.fun_arg;
      ehd->flowTag=flowTag;   
      if (t2.count == message_size) {
        sentHash.erase(PackFlowKey(tag, sender_node, receiver_node));
        if (nodeHash.find(PackPairKey(sender_node, 0)) == nodeHash.end()) {
          nodeHash[PackPairKey(sender_node, 0)] = message_size;
        } else {
          nodeHash[PackPairKey(sender_node, 0)] += message_size;
        }
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        DataflowNetworkTrace::Record(
            "send_callback", sender_node, receiver_node, -1, t2.count, flowTag);
        t2.msg_handler(t2.fun_arg);
        goto sender_end_1st_section;
      }else{
        NcclLog->writeLog(NcclLogLevel::ERROR,"sentHash msg size != sender_node %d receiver_node %d message_size %lu flow_id ",sender_node,receiver_node,message_size);
      }
    }else{
      NcclLog->writeLog(NcclLogLevel::ERROR,"sentHash cann't find sender_node %d receiver_node %d message_size %lu",sender_node,receiver_node,message_size);
    }       
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
sender_end_1st_section:
  return;
}


void notify_sender_packet_arrivered_receiver(int sender_node, int receiver_node,
                                    uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  int tag = flowTag.channel_id;
  if (sentHash.find(PackFlowKey(tag, sender_node, receiver_node)) !=
      sentHash.end()) {
    task1 t2 = sentHash[PackFlowKey(tag, sender_node, receiver_node)];
    AstraSim::SendPacketEventHandlerData* ehd = (AstraSim::SendPacketEventHandlerData*) t2.fun_arg;
    ehd->flowTag=flowTag;
    if (t2.count == message_size) {
      sentHash.erase(PackFlowKey(tag, sender_node, receiver_node));
      if (nodeHash.find(PackPairKey(sender_node, 0)) == nodeHash.end()) {
        nodeHash[PackPairKey(sender_node, 0)] = message_size;
      } else {
        nodeHash[PackPairKey(sender_node, 0)] += message_size;
      }
      t2.msg_handler(t2.fun_arg);
    }
  }
}

void qp_finish(FILE *fout, Ptr<RdmaQueuePair> q) {
  uint32_t sid = ip_to_node_id(q->sip), did = ip_to_node_id(q->dip);
  uint64_t base_rtt = pairRtt[sid][did], b = pairBw[sid][did];
  uint32_t total_bytes =
      q->m_size +
      ((q->m_size - 1) / packet_payload_size + 1) *
          (CustomHeader::GetStaticWholeHeaderSize() -
           IntHeader::GetStaticSize()); 
  uint64_t standalone_fct = base_rtt + total_bytes * 8000000000lu / b;
  fprintf(fout, "%08x %08x %u %u %lu %lu %lu %lu\n", q->sip.Get(), q->dip.Get(),
          q->sport, q->dport, q->m_size, q->startTime.GetTimeStep(),
          (Simulator::Now() - q->startTime).GetTimeStep(), standalone_fct);
  fflush(fout);
  g_simai_flows_completed.fetch_add(1, std::memory_order_relaxed);

  AstraSim::ncclFlowTag flowTag;
  uint64_t notify_size;
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    Ptr<Node> dstNode = n.Get(did);
    Ptr<RdmaDriver> rdma = dstNode->GetObject<RdmaDriver>();
    rdma->m_rdma->DeleteRxQp(q->sip.Get(), q->m_pg, q->sport);
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG,"qp finish, src:  %d did:  %d port:  %d total bytes:  %llu at the tick:  %d",sid,did,q->sport,q->m_size,AstraSim::Sys::boostedTick());
    if (sender_src_port_map.find(PackFlowKey(q->sport, sid, did)) ==
        sender_src_port_map.end()) {
      NcclLog->writeLog(NcclLogLevel::ERROR,"could not find the tag, there must be something wrong");
      exit(-1);
    }
    flowTag = sender_src_port_map[PackFlowKey(q->sport, sid, did)];
    DataflowNetworkTrace::Record(
        "rx_complete", sid, did, q->sport, q->m_size, flowTag,
        q->startTime.GetNanoSeconds(), -1, total_bytes, base_rtt, b);
    const auto key = MakeFlowCompletionKey(flowTag, sid, did);
    received_chunksize[key] += q->m_size;
    if (!is_receive_finished(key)) {
      #ifdef NS3_MTP
      cs.ExitSection();
      #endif
      return; 
    }
    notify_size = received_chunksize.at(key);
    received_chunksize.erase(key);
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  notify_receiver_receive_data(sid, did, notify_size, flowTag);
}

void send_finish(FILE *fout, Ptr<RdmaQueuePair> q) {
  uint32_t sid = ip_to_node_id(q->sip), did = ip_to_node_id(q->dip);
  AstraSim::ncclFlowTag flowTag;
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  NcclLog->writeLog(NcclLogLevel::DEBUG,"[Packet sent from NIC] send finish, src:  %d did:  %d port:  %d srcip  %d dstip  %d total bytes:  %llu at the tick:  %d",sid,did,q->sport,q->sip,q->dip,q->m_size,AstraSim::Sys::boostedTick());
  uint64_t all_sent_chunksize;
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    flowTag = sender_src_port_map[PackFlowKey(q->sport, sid, did)];
    DataflowNetworkTrace::Record(
        "tx_complete", sid, did, q->sport, q->m_size, flowTag,
        q->startTime.GetNanoSeconds());
    const auto key = MakeFlowCompletionKey(flowTag, sid, did);
    sent_chunksize[key] += q->m_size;
    if (!is_sending_finished(key)) {
      #ifdef NS3_MTP
      cs.ExitSection();
      #endif
      return;
    }
    all_sent_chunksize = sent_chunksize.at(key);
    sent_chunksize.erase(key);
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  notify_sender_sending_finished(sid, did, all_sent_chunksize, flowTag);
}

int main1(string network_topo,string network_conf) {
  clock_t begint, endt;
  begint = clock();

  if (!ReadConf(network_topo,network_conf))
    return -1;
  SetConfig();
  SetupNetwork(qp_finish,send_finish);

std::cout << "Running Simulation.\n";
  fflush(stdout);
  NS_LOG_INFO("Run Simulation.");

  endt = clock();
  return 0;
}
#endif
