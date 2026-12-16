#ifndef ASTRA_SIM_NS3_NATIVE_DATAFLOW_SERVING_H
#define ASTRA_SIM_NS3_NATIVE_DATAFLOW_SERVING_H

#define BOOST_BIND_GLOBAL_PLACEHOLDERS
#include <algorithm>
#include <boost/property_tree/json_parser.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "astra-sim/system/memory/MemoryRouter.hh"
#include "astra-sim/workload/DataflowServingScheduler.hh"

// Executes layer-based Astra DataFlow Workloads for admitted requests across
// all GPUs in the configured serving group(s), supporting independent requests,
// phase-based continuous batching, and 16-GPU (2x8) P/D disaggregation with
// 3-stage per-rank (PP, EP, TP) KV handoff (source HBM read -> ns-3 P2P ->
// destination HBM write).
class NativeDataflowServing {
 public:
  using Scheduler = AstraSim::Dataflow::ServingScheduler;
  using Workload = AstraSim::Workload;

  NativeDataflowServing(const std::vector<ASTRASimNetwork*>& networks,
                        const std::vector<AstraSim::Sys*>& systems,
                        int gpu_num, std::string workload)
      : networks_(networks.begin(), networks.begin() + gpu_num),
        systems_(systems.begin(), systems.begin() + gpu_num),
        gpu_num_(gpu_num),
        workload_(std::move(workload)),
        compute_(gpu_num),
        current_kv_bytes_(gpu_num, 0),
        peak_kv_bytes_(gpu_num, 0) {}

  int Run(const std::string& filename) {
    try {
      Load(filename);
      Simulator::Run();
      if (!scheduler_->Drained() || finished_ != inputs_) {
        throw std::runtime_error("native workload stopped before requests drained");
      }
      uint64_t max_hbm_peak = 0;
      uint64_t total_fifo_wait_ns = 0;
      for (int r = 0; r < gpu_num_; ++r) {
        const uint64_t pa =
            AstraSim::Memory::MemoryRouter::Instance().PeakHbmActive(systems_[r]->id);
        if (pa > max_hbm_peak) max_hbm_peak = pa;
        total_fifo_wait_ns += compute_[r].total_wait_ns;
      }
      std::cout << "[DATAFLOW_SERVING_SUMMARY] ranks=" << gpu_num_
                << " pd_split=" << (pd_split_ ? 1 : 0)
                << " requests=" << finished_
                << " batches=" << batches_completed_
                << " handoffs=" << handoffs_completed_
                << " max_finish_ns=" << last_finish_
                << " max_hbm_peak_active=" << max_hbm_peak
                << " total_compute_fifo_wait_ns=" << total_fifo_wait_ns;
      for (int r = 0; r < gpu_num_; ++r) {
        std::cout << " peak_kv_rank" << r << "=" << peak_kv_bytes_[r];
      }
      std::cout << '\n';
      std::cout << "all passes finished (native Dataflow serving)\n"
                << "[SIMAI_FINISH] max_finish_tick_ns=" << last_finish_
                << " rank0_finish_tick_ns=" << last_finish_
                << " ranks=" << gpu_num_ << " passes=" << finished_ << std::endl;
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "[DATAFLOW_SERVING_ERROR] " << error.what() << std::endl;
      return 3;
    }
  }

 private:
  struct ComputeItem {
    AstraSim::Tick duration;
    uint64_t batch_id;
    std::function<void()> done;
    uint64_t enqueue_ns = 0;
  };

  struct ComputeQueue {
    bool busy = false;
    uint64_t total_wait_ns = 0;
    std::deque<ComputeItem> pending;
  };

  struct HandoffSendCtx : AstraSim::SendPacketEventHandlerData {
    HandoffSendCtx(int src, int dst, int tag)
        : SendPacketEventHandlerData(nullptr, src, dst, tag) {}
  };

  struct HandoffStream : AstraSim::BaseStream {
    explicit HandoffStream(AstraSim::Sys* sys) : BaseStream(0, sys, {}) {}
    void call(AstraSim::EventType, AstraSim::CallData*) override {}
    void consume(AstraSim::RecvPacketEventHadndlerData*) override {}
    void sendcallback(AstraSim::SendPacketEventHandlerData*) override {}
    void init() override {}
  };

  struct HandoffRecvCtx : AstraSim::RecvPacketEventHadndlerData {
    HandoffRecvCtx(HandoffStream* stream, AstraSim::ncclFlowTag tag,
                   std::function<void()> cb)
        : RecvPacketEventHadndlerData(stream, AstraSim::EventType::PacketReceived, tag),
          on_recv(std::move(cb)) {}
    std::function<void()> on_recv;
  };

  static void OnHandoffSendDone(void* arg) {
    delete static_cast<HandoffSendCtx*>(arg);
  }

  static void OnHandoffRecvDone(void* arg) {
    auto* ctx = static_cast<HandoffRecvCtx*>(arg);
    auto cb = std::move(ctx->on_recv);
    delete ctx;
    if (cb) cb();
  }

  struct RequestState {
    uint64_t id = 0;
    uint64_t arrival = 0;
    uint64_t started = 0;
    uint64_t handoff_done_ns = 0;
    uint64_t first_decode_start_ns = 0;
    uint64_t first = 0;
    uint64_t last = 0;
    uint32_t input_tokens = 0;
    uint32_t output_tokens = 0;
    uint32_t decoded = 0;
    bool kv_reserved_p = false;
    bool kv_reserved_d = false;
    std::vector<uint64_t> reserved_bytes;
    std::vector<std::map<std::string, uint64_t>> tensor_sizes;
  };

  struct IndependentExec {
    std::vector<std::unique_ptr<Workload>> workloads;
    std::shared_ptr<AstraSim::DataflowRankBarriers> barriers;
    uint64_t batch = 0;
    uint32_t context_slot = 0;
    int finished_ranks = 0;
  };

  struct BatchExec {
    Scheduler::Batch batch;
    int group_base = 0;
    std::vector<std::unique_ptr<Workload>> workloads;
    std::shared_ptr<AstraSim::DataflowRankBarriers> barriers;
    uint32_t context_slot = 0;
    uint64_t start_ns = 0;
    uint64_t total_tokens = 0;
    uint64_t context_sum = 0;
    int finished_ranks = 0;
  };

  struct HandoffExec {
    uint64_t req_id = 0;
    uint32_t slot = 0;
    int finished_ranks = 0;
    uint64_t max_write_done_ns = 0;
  };

  static uint64_t AlignedTotalBytes(const std::map<std::string, uint64_t>& sizes,
                                    uint64_t capacity) {
    uint64_t bytes = 0;
    for (const auto& tensor : sizes) {
      const auto aligned = (tensor.second + 4095) / 4096 * 4096;
      if (aligned > capacity - bytes) {
        throw std::invalid_argument("serving request exceeds rank tensor capacity");
      }
      bytes += aligned;
    }
    return bytes;
  }

  void Load(const std::string& filename) {
    namespace pt = boost::property_tree;
    pt::ptree manifest;
    pt::read_json(filename, manifest);
    mode_ = manifest.get<std::string>("mode", "independent");
    if (mode_ != "independent" && mode_ != "continuous_batching") {
      throw std::invalid_argument("unsupported serving mode: " + mode_);
    }
    const bool batching = (mode_ == "continuous_batching");
    pd_split_ = manifest.get<bool>("pd_split", false);
    if (pd_split_) {
      if (gpu_num_ != 16) {
        throw std::invalid_argument("pd_split requires 16 GPUs (2x8 TP2/PP2/EP2)");
      }
      group_size_ = 8;
      handoff_streams_.reserve(gpu_num_);
      for (int r = 0; r < gpu_num_; ++r) {
        handoff_streams_.push_back(std::make_unique<HandoffStream>(systems_[r]));
      }
    } else {
      group_size_ = gpu_num_;
    }

    template_prompt_ = manifest.get<uint32_t>("input_tokens", 32);
    template_decode_ = manifest.get<uint32_t>("decode_steps", 2);
    log_compute_ = manifest.get<bool>("log_compute_intervals", false);

    const auto prefill_limit = manifest.get<size_t>("prefill_max_requests", 8);
    const auto prefill_tok_limit = manifest.get<uint64_t>("prefill_max_tokens", 8192);
    const auto decode_limit = manifest.get<size_t>("decode_max_requests", 16);
    const auto kv_override = manifest.get<uint64_t>("kv_capacity_override_bytes", 0);
    const auto decode_kv_override = manifest.get<uint64_t>("decode_kv_capacity_override_bytes", 0);

    for (int r = 0; r < gpu_num_; ++r) {
      if (!systems_[r]->workload->supportsServingTemplate(0, 0)) {
        throw std::invalid_argument("serving template incompatible on rank " + std::to_string(r));
      }
    }

    auto& memory = AstraSim::Memory::MemoryRouter::Instance();
    std::vector<uint64_t> prefill_caps(group_size_);
    std::vector<uint64_t> decode_caps;
    for (int k = 0; k < group_size_; ++k) {
      const auto phys_cap = memory.RequestTensorCapacity(systems_[k]->id);
      prefill_caps[k] = (kv_override > 0 && kv_override < phys_cap) ? kv_override : phys_cap;
    }
    if (pd_split_) {
      decode_caps.resize(group_size_);
      for (int k = 0; k < group_size_; ++k) {
        const auto phys_cap = memory.RequestTensorCapacity(systems_[group_size_ + k]->id);
        const auto eff_override = decode_kv_override > 0 ? decode_kv_override : kv_override;
        decode_caps[k] = (eff_override > 0 && eff_override < phys_cap) ? eff_override : phys_cap;
      }
    }

    Scheduler::Config cfg;
    cfg.prefill_kv = prefill_caps;
    cfg.decode_kv = decode_caps;
    cfg.batching = batching;
    cfg.prefill_limit = prefill_limit;
    cfg.prefill_token_limit = prefill_tok_limit;
    cfg.decode_limit = decode_limit;
    scheduler_ = std::make_unique<Scheduler>(std::move(cfg));

    const std::filesystem::path req_spec(manifest.get<std::string>("requests"));
    const auto path = req_spec.is_absolute()
                          ? req_spec
                          : std::filesystem::path(filename).parent_path() / req_spec;
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read requests " + path.string());

    std::vector<Scheduler::Request> requests;
    std::string line;
    bool all_match_template = true;
    while (std::getline(input, line)) {
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      pt::ptree row;
      std::istringstream fields(line);
      pt::read_json(fields, row);
      const auto in_toks = row.get<uint32_t>("input_toks");
      const auto out_toks = row.get<uint32_t>("output_toks");
      const auto cached_toks = row.get<uint32_t>("cached_toks", 0);
      if (cached_toks != 0) {
        throw std::invalid_argument("cached_toks not yet supported in native serving");
      }
      if (in_toks != template_prompt_ || out_toks != template_decode_) {
        all_match_template = false;
      }
      auto arrival = row.get<int64_t>("arrival_time_ns");
      if (arrival < 0) throw std::invalid_argument("negative request arrival");

      std::vector<uint64_t> kv_bytes(group_size_, 0);
      for (int k = 0; k < group_size_; ++k) {
        const auto sizes = systems_[k]->workload->servingTensorSizes(in_toks, out_toks);
        const uint64_t cap = pd_split_ ? std::min(prefill_caps[k], decode_caps[k]) : prefill_caps[k];
        kv_bytes[k] = AlignedTotalBytes(sizes, cap);
      }
      requests.push_back({requests.size(), static_cast<uint64_t>(arrival),
                          in_toks, out_toks, std::move(kv_bytes)});
    }
    if (requests.empty()) throw std::invalid_argument("empty serving requests");
    use_batch_exec_ = pd_split_ || batching || !all_match_template;

    std::stable_sort(requests.begin(), requests.end(), [](const auto& a, const auto& b) {
      return a.arrival_ns < b.arrival_ns;
    });
    inputs_ = requests.size();
    for (const auto& request : requests) {
      Simulator::Schedule(NanoSeconds(request.arrival_ns), [this, request]() {
        auto& st = requests_[request.id];
        st.id = request.id;
        st.arrival = request.arrival_ns;
        st.input_tokens = request.input_tokens;
        st.output_tokens = request.output_tokens;
        st.reserved_bytes = request.kv_bytes;
        scheduler_->Arrive(request);
        Dispatch();
      });
    }
  }

  void ReserveRequestKvOnGroup(RequestState& st, int group_idx) {
    bool& flag = (group_idx == 0) ? st.kv_reserved_p : st.kv_reserved_d;
    if (flag) return;
    const int base = group_idx * group_size_;
    auto& memory = AstraSim::Memory::MemoryRouter::Instance();
    if (st.tensor_sizes.empty()) {
      st.tensor_sizes.resize(group_size_);
      for (int k = 0; k < group_size_; ++k) {
        st.tensor_sizes[k] =
            systems_[k]->workload->servingTensorSizes(st.input_tokens, st.output_tokens);
      }
    }
    int reserved_count = 0;
    for (int k = 0; k < group_size_; ++k) {
      const int r = base + k;
      if (!memory.ReserveRequestTensors(systems_[r]->id, st.id, st.tensor_sizes[k])) {
        for (int j = 0; j < reserved_count; ++j) {
          memory.ReleaseRequestTensors(systems_[base + j]->id, st.id);
          current_kv_bytes_[base + j] -= st.reserved_bytes[j];
        }
        throw std::logic_error("request reservation disagrees with serving admission on rank " +
                               std::to_string(r));
      }
      current_kv_bytes_[r] += st.reserved_bytes[k];
      if (current_kv_bytes_[r] > peak_kv_bytes_[r]) {
        peak_kv_bytes_[r] = current_kv_bytes_[r];
      }
      ++reserved_count;
    }
    flag = true;
  }

  void ReleaseRequestKvOnGroup(RequestState& st, int group_idx) {
    bool& flag = (group_idx == 0) ? st.kv_reserved_p : st.kv_reserved_d;
    if (!flag) return;
    const int base = group_idx * group_size_;
    auto& memory = AstraSim::Memory::MemoryRouter::Instance();
    for (int k = 0; k < group_size_; ++k) {
      const int r = base + k;
      memory.ReleaseRequestTensors(systems_[r]->id, st.id);
      current_kv_bytes_[r] -= st.reserved_bytes[k];
    }
    flag = false;
  }

  void Dispatch() {
    if (!use_batch_exec_) {
      DispatchFixedIndependent();
      return;
    }
    bool progressed = true;
    while (progressed) {
      progressed = false;
      if (pd_split_) {
        while (auto req_id = scheduler_->DispatchHandoff()) {
          StartHandoff(*req_id);
          progressed = true;
        }
      }
      for (auto phase : {Scheduler::Phase::Prefill, Scheduler::Phase::Decode}) {
        if (auto batch = scheduler_->Dispatch(phase)) {
          LaunchBatch(std::move(*batch));
          progressed = true;
        }
      }
    }
  }

  void StartHandoff(uint64_t req_id) {
    auto& st = requests_.at(req_id);
    // Step 1: Atomically reserve destination KV on Decode group (ranks 8..15).
    ReserveRequestKvOnGroup(st, /*group_idx=*/1);

    auto& hoff = handoff_execs_[req_id];
    hoff.req_id = req_id;
    hoff.slot = next_handoff_slot_++;
    hoff.finished_ranks = 0;
    hoff.max_write_done_ns = 0;

    auto& memory = AstraSim::Memory::MemoryRouter::Instance();
    static constexpr int kHandoffTagBase = 0x7A000000;

    for (int k = 0; k < group_size_; ++k) {
      const int src_rank = k;
      const int dst_rank = group_size_ + k;
      std::map<std::string, uint64_t> kv_spans;
      uint64_t kv_bytes = 0;
      for (const auto& kv : st.tensor_sizes[k]) {
        if (kv.first.compare(0, 3, "kv.") == 0) {
          kv_spans.emplace(kv.first, kv.second);
          kv_bytes += kv.second;
        }
      }
      if (kv_bytes == 0) kv_bytes = 4096;
      const int tag = kHandoffTagBase + static_cast<int>(hoff.slot % 1024) * 16 + k;

      // Step 2: Source HBM read on Prefill rank.
      memory.TransferRequestKv(
          systems_[src_rank]->id, req_id, kv_spans, /*write=*/false,
          [this, req_id, k, src_rank, dst_rank, tag, kv_spans, kv_bytes]() {
            // Step 3: ns-3 P2P transfer from (PP, EP, TP) src_rank -> dst_rank.
            AstraSim::sim_request req{};
            req.srcRank = src_rank;
            req.dstRank = dst_rank;
            req.tag = tag;
            req.reqType = AstraSim::UINT8;
            req.reqCount = kv_bytes;
            req.vnet = 0;
            req.layerNum = 0;
            req.flowTag.channel_id = 0;
            req.flowTag.chunk_id = 0;
            req.flowTag.current_flow_id = tag;
            req.flowTag.child_flow_id = -1;
            req.flowTag.sender_node = src_rank;
            req.flowTag.receiver_node = dst_rank;
            req.flowTag.flow_size = kv_bytes;
            req.flowTag.tag_id = tag;
            req.flowTag.nvls_on = false;
            req.flowTag.algorithm = 1;
            req.flowTag.protocol = 0;
            req.flowTag.gpus_per_node = systems_[src_rank]->ngpus_per_node;

            auto* recv_ctx = new HandoffRecvCtx(
                handoff_streams_[dst_rank].get(), req.flowTag,
                [this, req_id, k, src_rank, dst_rank, kv_spans, kv_bytes]() {
                  // Step 4: Destination HBM write on Decode rank.
                  AstraSim::Memory::MemoryRouter::Instance().TransferRequestKv(
                      systems_[dst_rank]->id, req_id, kv_spans, /*write=*/true,
                      [this, req_id, k, src_rank, dst_rank, kv_bytes]() {
                        const uint64_t now = Simulator::Now().GetNanoSeconds();
                        std::cout << "[DATAFLOW_SERVING_HANDOFF_RANK] req=" << req_id
                                  << " local_rank=" << k
                                  << " src=" << src_rank
                                  << " dst=" << dst_rank
                                  << " src_read_bytes=" << kv_bytes
                                  << " net_tx_bytes=" << kv_bytes
                                  << " dst_write_bytes=" << kv_bytes
                                  << " dst_write_done_ns=" << now << '\n';
                        auto& h = handoff_execs_.at(req_id);
                        if (now > h.max_write_done_ns) h.max_write_done_ns = now;
                        if (++h.finished_ranks < group_size_) return;

                        // Step 5: All destination ranks written -> release source KV & enable decode.
                        auto& rstate = requests_.at(req_id);
                        rstate.handoff_done_ns = h.max_write_done_ns;
                        ReleaseRequestKvOnGroup(rstate, /*group_idx=*/0);
                        scheduler_->CompleteHandoff(req_id);
                        ++handoffs_completed_;
                        Simulator::ScheduleNow([this, req_id]() {
                          handoff_execs_.erase(req_id);
                          Dispatch();
                        });
                      });
                });
            networks_[dst_rank]->sim_recv(
                AstraSim::Sys::dummy_data, kv_bytes, AstraSim::UINT8, src_rank, tag,
                &req, &NativeDataflowServing::OnHandoffRecvDone, recv_ctx);

            auto* send_ctx = new HandoffSendCtx(src_rank, dst_rank, tag);
            networks_[src_rank]->sim_send(
                AstraSim::Sys::dummy_data, kv_bytes, AstraSim::UINT8, dst_rank, tag,
                &req, &NativeDataflowServing::OnHandoffSendDone, send_ctx);
          });
    }
  }

  void LaunchBatch(Scheduler::Batch batch) {
    const uint64_t bid = batch.id;
    auto& exec = batch_execs_[bid];
    exec.batch = std::move(batch);
    exec.context_slot = next_slot_++;
    exec.start_ns = Simulator::Now().GetNanoSeconds();
    exec.barriers = std::make_shared<AstraSim::DataflowRankBarriers>();
    exec.workloads.resize(group_size_);

    const bool is_prefill = (exec.batch.phase == Scheduler::Phase::Prefill);
    exec.group_base = (pd_split_ && !is_prefill) ? group_size_ : 0;

    uint64_t total_tokens = 0;
    uint64_t context_sum = 0;
    for (const auto& w : exec.batch.requests) {
      auto& st = requests_.at(w.request);
      if (is_prefill) {
        ReserveRequestKvOnGroup(st, /*group_idx=*/0);
        if (st.started == 0) st.started = exec.start_ns;
        total_tokens += st.input_tokens;
      } else {
        if (st.first_decode_start_ns == 0) st.first_decode_start_ns = exec.start_ns;
        total_tokens += 1;
      }
      context_sum += w.context_tokens;
    }
    exec.total_tokens = total_tokens;
    exec.context_sum = context_sum;

    double compute_scale = 1.0;
    if (is_prefill) {
      compute_scale = static_cast<double>(total_tokens) /
                      std::max<uint32_t>(1, template_prompt_);
    } else {
      const double base_ctx = std::max<double>(1.0, template_prompt_);
      const double tok_factor = static_cast<double>(exec.batch.requests.size());
      const double ctx_factor = static_cast<double>(context_sum) / base_ctx;
      compute_scale = std::max(tok_factor, 0.5 * (tok_factor + ctx_factor));
    }

    AstraSim::Memory::BatchScaling base_scaling;
    base_scaling.mode = AstraSim::Memory::BatchScaling::Mode::Trace;
    if (const char* env_scale = std::getenv("SIMAI_SERVING_BATCH_SCALING")) {
      const std::string mode_str(env_scale);
      if (mode_str == "legacy") {
        base_scaling.mode = AstraSim::Memory::BatchScaling::Mode::Legacy;
      } else if (mode_str == "analytical") {
        base_scaling.mode = AstraSim::Memory::BatchScaling::Mode::Analytical;
      } else if (mode_str == "trace") {
        base_scaling.mode = AstraSim::Memory::BatchScaling::Mode::Trace;
      }
    }
    if (base_scaling.mode != AstraSim::Memory::BatchScaling::Mode::Legacy) {
      const double tmpl_toks = is_prefill ? static_cast<double>(std::max<uint32_t>(1, template_prompt_)) : 1.0;
      const double batch_toks = static_cast<double>(std::max<uint64_t>(1, total_tokens));
      base_scaling.token_scale = batch_toks / tmpl_toks;
      base_scaling.kv_read_scale = is_prefill
          ? 1.0
          : (static_cast<double>(context_sum) / static_cast<double>(std::max<uint32_t>(1, template_prompt_)));
      base_scaling.kv_write_scale = is_prefill
          ? (batch_toks / static_cast<double>(std::max<uint32_t>(1, template_prompt_)))
          : static_cast<double>(exec.batch.requests.size());
      // Expected active local experts: E_local * (1 - (1 - k/E)^T)
      constexpr double kE = 128.0;
      constexpr double kK = 8.0;
      const double p_tmpl = 1.0 - std::pow(1.0 - kK / kE, tmpl_toks);
      const double p_batch = 1.0 - std::pow(1.0 - kK / kE, batch_toks);
      base_scaling.moe_weight_scale = (p_tmpl > 0.0) ? (p_batch / p_tmpl) : 1.0;
      base_scaling.num_experts = 128;
      base_scaling.top_k = 8;
      base_scaling.ep_size = (group_size_ >= 4) ? 2 : 1;
      if (base_scaling.mode == AstraSim::Memory::BatchScaling::Mode::Trace) {
        base_scaling.token_spans.reserve(exec.batch.requests.size());
        for (const auto& w : exec.batch.requests) {
          const auto& st = requests_.at(w.request);
          if (is_prefill) {
            base_scaling.token_spans.push_back({w.request, 0, st.input_tokens});
          } else {
            base_scaling.token_spans.push_back({w.request, w.context_tokens, 1});
          }
        }
      }
    }

    const uint64_t anchor_req = exec.batch.requests.front().request;
    for (int k = 0; k < group_size_; ++k) {
      const int phys_r = exec.group_base + k;
      auto rank_scaling = base_scaling;
      if (rank_scaling.ep_size > 1) {
        // TP2/PP2/EP2 layout: local_rank k -> tp = k % 2, ep = (k / 2) % 2
        rank_scaling.ep_rank = static_cast<uint32_t>((k / 2) % rank_scaling.ep_size);
      }
      Workload::ServingExecution context{
          anchor_req,
          exec.context_slot,
          exec.group_base,
          /*batch_mode=*/true,
          is_prefill,
          compute_scale,
          std::move(rank_scaling),
          [this, phys_r, bid](AstraSim::Tick ticks, std::function<void()> done) {
            compute_[phys_r].pending.push_back(
                {ticks, bid, std::move(done), Simulator::Now().GetNanoSeconds()});
            StartCompute(phys_r);
          },
          nullptr,
          [this, bid]() { BatchRankFinish(bid); },
      };
      exec.workloads[k] = std::make_unique<Workload>(
          "serving", systems_[phys_r], workload_, 1, 1, 0, ".", false,
          exec.barriers, std::move(context));
      if (!exec.workloads[k]->initialized) {
        throw std::runtime_error("cannot instantiate batch workload on rank " +
                                 std::to_string(phys_r));
      }
    }
    for (int k = 0; k < group_size_; ++k) {
      exec.workloads[k]->fire();
    }
  }

  void BatchRankFinish(uint64_t bid) {
    auto& exec = batch_execs_.at(bid);
    if (++exec.finished_ranks < group_size_) return;

    const uint64_t now = Simulator::Now().GetNanoSeconds();
    const bool is_prefill = (exec.batch.phase == Scheduler::Phase::Prefill);
    ++batches_completed_;

    std::cout << "[DATAFLOW_SERVING_BATCH] id=" << bid
              << " phase=" << (is_prefill ? "prefill" : "decode")
              << " group_base=" << exec.group_base
              << " members=";
    for (size_t i = 0; i < exec.batch.requests.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << exec.batch.requests[i].request;
    }
    std::cout << " size=" << exec.batch.requests.size()
              << " tokens=" << exec.total_tokens
              << " context_sum=" << exec.context_sum
              << " start_ns=" << exec.start_ns
              << " finish_ns=" << now << '\n';

    for (const auto& w : exec.batch.requests) {
      auto& st = requests_.at(w.request);
      if (!is_prefill) {
        ++st.decoded;
        st.last = now;
        if (st.decoded == 1) st.first = now;
        if (st.decoded == st.output_tokens) {
          ReleaseRequestKvOnGroup(st, pd_split_ ? 1 : 0);
          ++finished_;
          last_finish_ = now;
          std::cout << "[DATAFLOW_SERVING_REQUEST] id=" << st.id
                    << " input_tokens=" << st.input_tokens
                    << " output_tokens=" << st.output_tokens
                    << " arrival_ns=" << st.arrival
                    << " start_ns=" << st.started
                    << " handoff_done_ns=" << st.handoff_done_ns
                    << " first_decode_start_ns=" << st.first_decode_start_ns
                    << " first_token_ns=" << st.first
                    << " last_token_ns=" << st.last
                    << " finish_ns=" << now
                    << " tokens=" << st.decoded << '\n';
        }
      }
    }

    scheduler_->Complete(bid);
    Simulator::ScheduleNow([this, bid]() {
      batch_execs_.erase(bid);
      if (finished_ == inputs_ && scheduler_->Drained()) Simulator::Stop();
      else Dispatch();
    });
  }

  void DispatchFixedIndependent() {
    while (auto batch = scheduler_->Dispatch(Scheduler::Phase::Prefill)) {
      const auto id = batch->requests.front().request;
      auto& st = requests_.at(id);
      auto& entry = indep_execs_[id];
      entry.batch = batch->id;
      entry.context_slot = next_slot_++;
      entry.barriers = std::make_shared<AstraSim::DataflowRankBarriers>();
      entry.workloads.resize(group_size_);

      ReserveRequestKvOnGroup(st, 0);
      st.started = Simulator::Now().GetNanoSeconds();
      for (int r = 0; r < group_size_; ++r) {
        Workload::ServingExecution context{
            id,
            entry.context_slot,
            0,
            /*batch_mode=*/false,
            /*is_prefill_batch=*/true,
            1.0,
            {},
            [this, r, bid = entry.batch](AstraSim::Tick ticks, std::function<void()> done) {
              compute_[r].pending.push_back(
                  {ticks, bid, std::move(done), Simulator::Now().GetNanoSeconds()});
              StartCompute(r);
            },
            [this, id, r](int pass) {
              if (r == 0) IndepPassComplete(id, pass);
            },
            [this, id]() { IndepRankFinish(id); },
        };
        entry.workloads[r] = std::make_unique<Workload>(
            "serving", systems_[r], workload_, 1, 1, 0, ".", false,
            entry.barriers, std::move(context));
        if (!entry.workloads[r]->initialized) {
          throw std::runtime_error("cannot instantiate serving workload on rank " +
                                   std::to_string(r));
        }
      }
      for (int r = 0; r < group_size_; ++r) {
        entry.workloads[r]->fire();
      }
    }
    while (auto batch = scheduler_->Dispatch(Scheduler::Phase::Decode)) {
      auto& entry = indep_execs_.at(batch->requests.front().request);
      entry.batch = batch->id;
      for (int r = 0; r < group_size_; ++r) {
        entry.workloads[r]->call(AstraSim::EventType::General, nullptr);
      }
    }
  }

  void IndepPassComplete(uint64_t id, int pass) {
    auto& st = requests_.at(id);
    auto& entry = indep_execs_.at(id);
    if (pass != 0) {
      ++st.decoded;
      st.last = Simulator::Now().GetNanoSeconds();
      if (st.decoded == 1) st.first = st.last;
    }
    if (pass + 1 == entry.workloads[0]->TOTAL_PASS) return;
    scheduler_->Complete(entry.batch);
    Simulator::ScheduleNow(&NativeDataflowServing::Dispatch, this);
  }

  void IndepRankFinish(uint64_t id) {
    auto& entry = indep_execs_.at(id);
    if (++entry.finished_ranks < group_size_) return;
    auto& st = requests_.at(id);
    ReleaseRequestKvOnGroup(st, 0);
    scheduler_->Complete(entry.batch);
    ++finished_;
    last_finish_ = Simulator::Now().GetNanoSeconds();
    std::cout << "[DATAFLOW_SERVING_REQUEST] id=" << st.id
              << " input_tokens=" << st.input_tokens
              << " output_tokens=" << st.output_tokens
              << " arrival_ns=" << st.arrival
              << " start_ns=" << st.started
              << " first_token_ns=" << st.first
              << " last_token_ns=" << st.last
              << " finish_ns=" << last_finish_
              << " tokens=" << st.decoded << '\n';
    Simulator::ScheduleNow([this, id]() {
      indep_execs_.erase(id);
      if (finished_ == inputs_ && scheduler_->Drained()) Simulator::Stop();
      else Dispatch();
    });
  }

  void StartCompute(int rank) {
    auto& q = compute_[rank];
    if (q.busy || q.pending.empty()) return;
    q.busy = true;
    auto next = std::move(q.pending.front());
    q.pending.pop_front();
    const uint64_t start_ns = Simulator::Now().GetNanoSeconds();
    if (start_ns > next.enqueue_ns) {
      q.total_wait_ns += (start_ns - next.enqueue_ns);
    }
    const uint64_t end_ns = start_ns + next.duration;
    if (log_compute_) {
      std::cout << "[DATAFLOW_SERVING_COMPUTE] rank=" << rank
                << " batch=" << next.batch_id
                << " start_ns=" << start_ns
                << " end_ns=" << end_ns << '\n';
    }
    Simulator::Schedule(NanoSeconds(next.duration),
                        [this, rank, done = std::move(next.done)]() {
                          compute_[rank].busy = false;
                          done();
                          StartCompute(rank);
                        });
  }

  std::vector<ASTRASimNetwork*> networks_;
  std::vector<AstraSim::Sys*> systems_;
  int gpu_num_ = 0;
  int group_size_ = 0;
  bool pd_split_ = false;
  std::string workload_;
  std::string mode_;
  uint32_t template_prompt_ = 32;
  uint32_t template_decode_ = 2;
  bool use_batch_exec_ = false;
  bool log_compute_ = false;
  std::vector<ComputeQueue> compute_;
  std::vector<uint64_t> current_kv_bytes_;
  std::vector<uint64_t> peak_kv_bytes_;
  std::vector<std::unique_ptr<HandoffStream>> handoff_streams_;
  std::map<uint64_t, RequestState> requests_;
  std::map<uint64_t, IndependentExec> indep_execs_;
  std::map<uint64_t, BatchExec> batch_execs_;
  std::map<uint64_t, HandoffExec> handoff_execs_;
  std::unique_ptr<Scheduler> scheduler_;
  size_t inputs_ = 0, finished_ = 0, batches_completed_ = 0, handoffs_completed_ = 0;
  uint64_t last_finish_ = 0;
  uint32_t next_slot_ = 0;
  uint32_t next_handoff_slot_ = 0;
};

#endif
