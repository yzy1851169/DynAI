#ifndef ASTRA_SIM_NS3_DATAFLOW_REFERENCE_H
#define ASTRA_SIM_NS3_DATAFLOW_REFERENCE_H

#include "astra-sim/system/memory/HbmCalibratedModel.hh"

// This driver executes dependency edges in ns-3, using the same HBM and
// transport implementations as production DataFlow. It shares the input
// graph with the offline composer, but none of its resource scheduling.
class DataflowReference {
 public:
  DataflowReference(const std::vector<ASTRASimNetwork*>& networks,
                    const std::vector<AstraSim::Sys*>& systems, int gpu_count)
      : networks_(networks), hbm_(gpu_count), compute_(gpu_count) {
    streams_.reserve(gpu_count);
    for (int rank = 0; rank < gpu_count; ++rank) {
      streams_.push_back(std::make_unique<ReferenceStream>(systems[rank]));
    }
  }

  int Run(const std::string& path) {
    try {
      Load(path);
      for (size_t id = 0; id < events_.size(); ++id) {
        if (events_[id].pending == 0) Schedule(id);
      }
      Simulator::Stop(NanoSeconds(limit_ns_));
      Simulator::Run();
    } catch (const std::exception& error) {
      std::cerr << "[DFREF_ERROR] " << error.what() << std::endl;
    }
    if (!finished_) {
      std::cerr << "[DFREF_ERROR] completed=" << completed_
                << " expected=" << events_.size()
                << " ns=" << Now() << std::endl;
    }
    ReportSimStats();
    // The MTP build leaves teardown to the process, as in P4B0RequestEngine.
    fflush(nullptr);
    std::_Exit(finished_ ? 0 : 3);
  }

 private:
  using Hbm = AstraSim::Memory::HbmCalibratedModel;

  struct Successor {
    size_t id;
    uint64_t lag_ns;
  };

  struct Event {
    int request = 0;
    char kind = 0;
    int rank = -1;
    int peer = -1;
    uint64_t amount = 0;
    uint64_t release_ns = 0;
    int algorithm = 0;
    int protocol = 0;
    int step = -3;
    size_t pending = 0;
    uint64_t start_ns = 0;
    std::vector<Successor> successors;
  };

  struct HbmRank {
    std::unique_ptr<Hbm> model;
    EventId wake;
  };

  struct ComputeRank {
    bool busy = false;
    std::deque<size_t> waiting;
  };

  struct SendContext : AstraSim::SendPacketEventHandlerData {
    SendContext(int src, int dst, int tag)
        : SendPacketEventHandlerData(nullptr, src, dst, tag) {}
  };

  struct ReferenceStream : AstraSim::BaseStream {
    explicit ReferenceStream(AstraSim::Sys* sys) : BaseStream(0, sys, {}) {}
    void call(AstraSim::EventType, AstraSim::CallData*) override {}
    void consume(AstraSim::RecvPacketEventHadndlerData*) override {}
    void sendcallback(AstraSim::SendPacketEventHandlerData*) override {}
    void init() override {}
  };

  struct ReceiveContext : AstraSim::RecvPacketEventHadndlerData {
    ReceiveContext(ReferenceStream* stream, AstraSim::ncclFlowTag tag,
                   DataflowReference* owner, size_t id)
        : RecvPacketEventHadndlerData(stream, AstraSim::EventType::PacketReceived, tag),
          reference(owner), event_id(id) {}
    DataflowReference* reference;
    size_t event_id;
    bool done = false;
  };

  static uint64_t Now() { return Simulator::Now().GetNanoSeconds(); }

  bool ValidRank(int rank) const {
    return rank >= 0 && static_cast<size_t>(rank) < hbm_.size();
  }

  static bool IsMemory(char kind) { return kind == 'R' || kind == 'W'; }

  void Load(const std::string& path) {
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line) || line != "DFREF 1") {
      throw std::runtime_error("expected DFREF 1 header in " + path);
    }
    std::vector<std::tuple<size_t, size_t, uint64_t>> edges;
    size_t line_number = 1;
    while (std::getline(input, line)) {
      ++line_number;
      std::istringstream fields(line);
      std::string kind;
      if (!(fields >> kind) || kind[0] == '#') continue;
      auto fail = [&]() {
        throw std::runtime_error("invalid reference plan line " +
                                 std::to_string(line_number));
      };
      if (kind == "H") {
        int rank;
        double peak;
        uint32_t pcs, burst;
        std::string preset;
        if (!(fields >> rank >> peak >> pcs >> burst >> preset) ||
            !ValidRank(rank) || hbm_[rank].model) fail();
        auto config = Hbm::Preset(preset, peak, pcs, burst);
        fields >> std::ws;
        if (!fields.eof()) {
          int pc_cap;
          if (!(fields >> config.eff_read >> config.eff_write >> config.eff_rw >>
                config.base_lat_read_ns >> config.base_lat_write_ns >> pc_cap) ||
              (pc_cap != 0 && pc_cap != 1)) fail();
          config.small_req_pc_cap = pc_cap != 0;
        }
        hbm_[rank].model = std::make_unique<Hbm>(config);
      } else if (kind == "LIMIT") {
        if (!(fields >> limit_ns_) || !limit_ns_ || limit_ns_ > INT64_MAX) fail();
      } else if (kind == "E") {
        size_t id;
        Event event;
        if (!(fields >> id >> event.request >> event.kind >> event.rank >>
              event.peer >> event.amount >> event.release_ns >> event.algorithm >>
              event.protocol >> event.step >> event.pending) ||
            id != events_.size() || id >= INT32_MAX ||
            event.request < 0 || event.release_ns > INT64_MAX ||
            event.pending > INT32_MAX ||
            std::string("CRWFTM").find(event.kind) == std::string::npos) fail();
        if ((event.kind == 'C' || IsMemory(event.kind) || event.kind == 'F') &&
            !ValidRank(event.rank)) fail();
        if (event.kind == 'F' && (!ValidRank(event.peer) || event.rank == event.peer ||
                                 event.amount == 0)) fail();
        if ((event.kind == 'C' || event.kind == 'T') && event.amount > INT64_MAX) fail();
        for (size_t i = 0; i < event.pending; ++i) {
          size_t pred;
          uint64_t lag;
          if (!(fields >> pred >> lag) || lag > INT64_MAX) fail();
          edges.emplace_back(pred, id, lag);
        }
        events_.push_back(std::move(event));
      } else {
        fail();
      }
      std::string unexpected;
      if (fields >> unexpected) fail();
    }
    if (events_.empty()) throw std::runtime_error("reference plan has no events");
    for (const auto& edge : edges) {
      const auto [pred, id, lag] = edge;
      if (pred >= events_.size()) {
        throw std::runtime_error("reference plan dependency is outside event list");
      }
      events_[pred].successors.push_back({id, lag});
    }
    ValidateGraph();
  }

  void ValidateGraph() const {
    std::vector<size_t> pending;
    std::vector<size_t> ready;
    pending.reserve(events_.size());
    for (size_t id = 0; id < events_.size(); ++id) {
      const auto& event = events_[id];
      if (IsMemory(event.kind) && !hbm_[event.rank].model) {
        throw std::runtime_error("HBM event requires a per-rank HBM profile");
      }
      pending.push_back(event.pending);
      if (event.pending == 0) ready.push_back(id);
    }
    for (size_t i = 0; i < ready.size(); ++i) {
      for (const auto& successor : events_[ready[i]].successors) {
        if (--pending[successor.id] == 0) ready.push_back(successor.id);
      }
    }
    if (ready.size() != events_.size()) {
      throw std::runtime_error("reference plan has a dependency cycle");
    }
  }

  void Schedule(size_t id) {
    const uint64_t now = Now();
    const uint64_t when = events_[id].release_ns;
    if (when > limit_ns_) throw std::runtime_error("event exceeds reference time limit");
    Simulator::Schedule(NanoSeconds(when > now ? when - now : 0ULL),
                        &DataflowReference::Start, this, id);
  }

  void Start(size_t id) {
    auto& event = events_[id];
    event.start_ns = Now();
    if (event.kind == 'C') {
      compute_[event.rank].waiting.push_back(id);
      StartCompute(event.rank);
    } else if (IsMemory(event.kind)) {
      auto& rank = hbm_[event.rank];
      rank.model->Submit(event.amount, event.kind == 'W', Now(),
                         [this, id](uint64_t) { Complete(id); });
      ArmHbm(event.rank);
    } else if (event.kind == 'F') {
      Send(id, event);
    } else {
      const uint64_t delay = event.kind == 'T' ? event.amount : 0;
      Simulator::Schedule(NanoSeconds(delay), &DataflowReference::Complete, this, id);
    }
  }

  void StartCompute(int rank) {
    auto& queue = compute_[rank];
    if (queue.busy || queue.waiting.empty()) return;
    const size_t id = queue.waiting.front();
    queue.waiting.pop_front();
    queue.busy = true;
    events_[id].start_ns = Now();
    Simulator::Schedule(NanoSeconds(events_[id].amount), [this, id, rank]() {
      compute_[rank].busy = false;
      Complete(id);
      StartCompute(rank);
    });
  }

  void ArmHbm(int rank) {
    auto& state = hbm_[rank];
    if (state.wake.IsRunning()) Simulator::Cancel(state.wake);
    const uint64_t next = state.model->NextEventNs();
    if (next == Hbm::Idle) return;
    const uint64_t now = Now();
    state.wake = Simulator::Schedule(NanoSeconds(next > now ? next - now : 0ULL),
                                     &DataflowReference::StepHbm, this, rank);
  }

  void StepHbm(int rank) {
    hbm_[rank].model->Step(Now());
    ArmHbm(rank);
  }

  static void Sent(void*) {}

  static void Received(void* arg) {
    auto* base = static_cast<AstraSim::RecvPacketEventHadndlerData*>(arg);
    auto* ctx = static_cast<ReceiveContext*>(base);
    if (ctx->done) return;
    ctx->done = true;
    ctx->reference->Complete(ctx->event_id);
  }

  void Send(size_t id, const Event& event) {
    const int tag = static_cast<int>(id);
    AstraSim::sim_request request{};
    request.srcRank = event.rank;
    request.dstRank = event.peer;
    request.reqType = AstraSim::BFLOAT16;
    request.reqCount = event.amount;
    request.flowTag.current_flow_id = tag;
    request.flowTag.child_flow_id = -1;
    request.flowTag.sender_node = event.rank;
    request.flowTag.receiver_node = event.peer;
    request.flowTag.flow_size = event.amount;
    request.flowTag.tag_id = tag;
    request.flowTag.algorithm = event.algorithm;
    request.flowTag.protocol = event.protocol;
    request.flowTag.gpus_per_node = gpus_per_server;
    // The plan's dependency lags already include launch latency and reach the
    // first packet's recorded wire launch.
    request.flowTag.has_start_latency = true;
    request.flowTag.start_latency_ns = 0;
    auto receive_tag = request.flowTag;
    receive_tag.current_flow_id = -1;
    auto recv = std::make_unique<ReceiveContext>(streams_[event.peer].get(),
                                                receive_tag, this, id);
    networks_[event.peer]->sim_recv(nullptr, event.amount, 0, event.rank, tag, &request,
                                  Received, recv.get());
    receives_.push_back(std::move(recv));
    auto send = std::make_unique<SendContext>(event.rank, event.peer, tag);
    networks_[event.rank]->sim_send(nullptr, event.amount, 0, event.peer, tag, &request,
                                  Sent, send.get());
    sends_.push_back(std::move(send));
  }

  void Complete(size_t id) {
    auto& event = events_[id];
    const uint64_t now = Now();
    std::cout << "DFREF_EVENT " << id << ',' << event.request << ',' << event.kind
              << ',' << event.start_ns << ',' << now << '\n';
    if (event.kind == 'M') {
      std::cout << "DFREF_MARKER " << id << ',' << event.request << ','
                << event.step << ',' << now << '\n';
    }
    for (const auto& successor : event.successors) {
      auto& next = events_[successor.id];
      if (successor.lag_ns > limit_ns_ - now) {
        throw std::runtime_error("dependency exceeds reference time limit");
      }
      next.release_ns = std::max(next.release_ns, now + successor.lag_ns);
      if (--next.pending == 0) Schedule(successor.id);
    }
    if (++completed_ == events_.size()) {
      completion_ns_ = now;
      Finish();
    }
  }

  void Finish() {
    if (g_simai_flows_created.load(std::memory_order_relaxed) !=
        g_simai_flows_completed.load(std::memory_order_relaxed)) {
      Simulator::Schedule(MicroSeconds(10), &DataflowReference::Finish, this);
      return;
    }
    finished_ = true;
    std::cout << "all passes finished (DataFlow reference)" << '\n'
              << "[SIMAI_FINISH] max_finish_tick_ns=" << completion_ns_
              << " rank0_finish_tick_ns=" << completion_ns_
              << " ranks=" << hbm_.size() << " passes=1" << std::endl;
    Simulator::Stop();
  }

  const std::vector<ASTRASimNetwork*>& networks_;
  std::vector<Event> events_;
  std::vector<HbmRank> hbm_;
  std::vector<ComputeRank> compute_;
  std::vector<std::unique_ptr<ReferenceStream>> streams_;
  std::vector<std::unique_ptr<SendContext>> sends_;
  std::vector<std::unique_ptr<ReceiveContext>> receives_;
  size_t completed_ = 0;
  uint64_t completion_ns_ = 0;
  uint64_t limit_ns_ = 60'000'000'000ULL;
  bool finished_ = false;
};

#endif
