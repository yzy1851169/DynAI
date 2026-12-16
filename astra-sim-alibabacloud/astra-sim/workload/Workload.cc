/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "Workload.hh"
#include "CSVWriter.hh"
#include "Layer.hh"
#include "SimCCL/mock/MockNcclLog.h"
#include "astra-sim/system/AstraParamParse.hh"
#include "astra-sim/system/hbf/NodeHBFPool.hh"
#include "astra-sim/system/memory/MemoryRouter.hh"
#include "astra-sim/system/RecvPacketEventHadndlerData.hh"
#include "astra-sim/system/SendPacketEventHandlerData.hh"
#include "astra-sim/workload/DataflowTrace.hh"
#include "astra-sim/workload/InferenceMetrics.hh"
#include "astra-sim/workload/InferenceP2PStream.hh"
#include "astra-sim/workload/MoeExecutionGraph.hh"
#include "astra-sim/workload/MoeScheduler.hh"
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace AstraSim {
namespace {
std::shared_ptr<DataflowRankBarriers> LegacyRankBarriers() {
  static const auto barriers = std::make_shared<DataflowRankBarriers>();
  return barriers;
}

bool InferenceTraceEnabled() {
  static const bool enabled = std::getenv("SIMAI_INFERENCE_TRACE") != nullptr;
  return enabled;
}
}  // namespace
Workload::~Workload() {
  if (end_to_end != nullptr) {
    delete end_to_end;
  }
  if (detailed != nullptr) {
    delete detailed;
  }
  if (dimension_utilization != nullptr) {
    delete dimension_utilization;
  }
  for (int i = 0; i < SIZE; i++) {
    delete layers[i];
  }
  if (layers != nullptr) {
    delete[] layers;
  }
  if (p2p_stream != nullptr) {
    p2p_stream->detach();
    p2p_stream = nullptr;
  }
  if (moe_graph_scheduler != nullptr) {
    delete moe_graph_scheduler;
    moe_graph_scheduler = nullptr;
  }
  delete pd_decode_scheduler;
}

Moe::Scheduler* Workload::makeMoeScheduler(const std::string& directory, int op_offset) {
  const auto graph_path = directory + "/rank_" + std::to_string(generator->id) + ".graph.tsv";
  Moe::ExecutionGraph graph;
  std::string error;
  if (!graph.Load(graph_path, generator->id, &error)) {
    Sys::sys_panic(error);
  }
  for (auto& node : graph.nodes) {
    if (node.dataflow_op >= 0) {
      node.dataflow_op += op_offset;
    }
  }
  const auto latency = graph.start_latency_ns;
  return new Moe::Scheduler(
      generator, graph,
      [this, latency](bool send, int peer, int tag, uint64_t bytes,
                      int algorithm, int protocol) {
        issueP2P(send, peer, tag, bytes, algorithm, protocol, -1, -1, latency);
      },
      [this]() { onMoeGraphComplete(); },
      dataflow_enabled ? &dataflow : nullptr, generator->id);
}
Workload::Workload(
    std::string run_name,
    Sys* generator,
    std::string name,
    int TOTAL_PASS,
    int total_rows,
    int stat_row,
    std::string path,
    bool seprate_log, std::shared_ptr<DataflowRankBarriers> barriers,
    std::optional<ServingExecution> execution)
    : rank_barriers(barriers ? std::move(barriers) : LegacyRankBarriers()),
      serving(std::move(execution)) {
  this->initialized = false;
  this->layers = nullptr;
  this->SIZE = 0;
  this->counter = 0;
  this->delay_loaded = false;
  this->checkpoint_initiated = false;
  this->collective_issued = false;
  this->hbf_enabled = false;
  this->hbf_pending_layer = -1;
  this->hbf_pass_counter = -1;
  this->stage_begin = 0;
  this->stage_end = 0;
  this->tp_size = 1;
  this->pp_size = 1;
  this->pp_stage = 0;
  this->tp_rank = 0;
  this->pp_comm_bytes = 0;
  this->pp_recv_issued = false;
  this->pp_recv_done = true;
  this->pp_send_issued = false;
  this->pp_send_done = true;
  this->ep_p2p_enabled = false;
  this->moe_workload_version = 1;
  this->exact_small_comm = false;
  this->ep_outstanding = 0;
  this->ep_send_outstanding = 0;
  this->ep_recv_outstanding = 0;
  this->ep_active_layer = -1;
  this->ep_active_phase = static_cast<int>(EpPhase::Forward);
  this->ep_peer_cursor = 0;
  this->ep_current_op = 0;
  this->ep_tag_pass = -1;
  this->p2p_stream = nullptr;
  this->current_state = LoopState::Forward_Pass;
  this->generator = generator;
  this->TOTAL_PASS = TOTAL_PASS;
  this->pass_counter = 0;
  this->index = 0;
  this->waiting_for_comm = 0;
  end_to_end = nullptr;
  detailed = nullptr;
  dimension_utilization = nullptr;
  this->path = path;
  this->stat_row = stat_row;
  this->seprate_log = seprate_log;
  HBF::NodeHBFManager& hbf_manager = HBF::NodeHBFManager::Instance();
  this->hbf_enabled =
      hbf_manager.enabled() &&
      generator->id <
          static_cast<int>(hbf_manager.params().total_ranks);
  this->dataflow_enabled = false;
  this->dataflow_pending_op = -1;
  this->dataflow_pass_counter = -1;
  this->moe_graph_enabled = false;
  this->moe_graph_started = false;
  this->moe_graph_scheduler = nullptr;
  this->initialized = initialize_workload(name);
  if (this->initialized == false) {
    return;
  }
  this->configureStageLayout();
  if (moe_workload_version == 3 &&
      (all_gpus <= 0 || generator->id < all_gpus)) {
    if (moe_graph_dir.empty()) {
      std::cerr << "moe_workload_version=3 requires moe_graph_dir"
                << std::endl;
      exit(1);
    }
    if (pp_size != 1 && !usesPdHandoff()) {
      std::cerr << "MoE graph v1 supports PP=1 only" << std::endl;
      exit(1);
    }
    moe_graph_scheduler = makeMoeScheduler(
        usesPdHandoff() && pp_stage == 1 ? pd_decode_graph_dir : moe_graph_dir, 0);
    if (usesLocalPd()) {
      if (pd_decode_graph_dir.empty()) {
        Sys::sys_panic("combined MoE graph requires a decode graph");
      }
      pd_decode_scheduler = makeMoeScheduler(pd_decode_graph_dir, dataflow.ops().size() / 2);
    }
    moe_graph_enabled = true;
  }
  if (parallelismPolicy == ParallelismPolicy::DistributedInference ||
      moe_graph_enabled ||
      (moe_workload_version >= 2 && ep_p2p_enabled &&
       parallelismPolicy == ParallelismPolicy::TransformerFwdInBckwd)) {
    this->p2p_stream = new InferenceP2PStream(generator, this);
  }
  this->total_rows = total_rows;
  this->run_name = run_name;
  this->registered_for_finished_streams = false;
  #ifndef PHY_MTP
  if (generator->id == 0 && seprate_log) {
    std::cout << "stat path: " << path << " ,total rows: " << total_rows
              << " ,stat row: " << stat_row << std::endl;
      detailed = new CSVWriter(path, "detailed_"+std::to_string(generator->total_nodes)+".csv");
      end_to_end = new CSVWriter(path, "EndToEnd.csv");
      // The per-dimension utilisation timeline materialises one row per 10us of
      // simulated time (2.5M rows / ~60MB for a 25s prefill, plus a 2.5M-node
      // list built at report time) and is not consumed by the aggregation step.
      // Keep it opt-in: SIMAI_DIMENSION_UTIL=1 restores the old behaviour.
      const char* dimension_env = std::getenv("SIMAI_DIMENSION_UTIL");
      if (dimension_env != nullptr && std::atoi(dimension_env) != 0) {
        dimension_utilization =
            new CSVWriter(path, run_name + "_dimension_utilization_"+std::to_string(generator->npu_offset)+".csv");
      }
      if (stat_row == 0) {
        initialize_stat_files();
      }
  }
  #endif
}
void Workload::initialize_stat_files() {
  #ifdef NS3_MPI
  detailed->initialize_csv(SIZE * total_rows + 20, 50);
  #endif
  #ifdef NS3_MTP 
  detailed->initialize_csv(SIZE * total_rows + 20, 50);
  #endif
  end_to_end->initialize_csv(SIZE * total_rows + 20, 50);
}
void Workload::call(EventType event, CallData* data) {
  if (moe_graph_enabled) {
    if (usesPdHandoff()) {
      check_for_sim_end();
      if (current_state == LoopState::Wait_For_Sim_Finish || !ensurePipelineInput()) {
        return;
      }
      if (pd_graph_finished) {
        if (finishPipelineStage()) {
          generator->register_event(this, EventType::General, nullptr, 1);
        }
        return;
      }
      if (!moe_graph_started) {
        if (pp_stage == 1 && pd_graph_step == 0) {
          std::cout << "[PD_DECODE_START] rank=" << generator->id
                    << " tick=" << Sys::boostedTick() << std::endl;
        }
        Memory::MemoryRouter::Instance().SetPass(generator->id, pd_graph_step);
        moe_graph_scheduler->reset();
      }
    }
    if (usesLocalPd()) {
      check_for_sim_end();
      if (current_state == LoopState::Wait_For_Sim_Finish || pd_waiting_for_group) {
        return;
      }
      if (!moe_graph_started && pass_counter > 0) {
        Memory::MemoryRouter::Instance().SetPass(generator->id, pass_counter - 1);
        pd_decode_scheduler->reset();
        moe_graph_started = true;
        pd_decode_scheduler->start();
        return;
      }
    }
    if (!moe_graph_started) {
      moe_graph_started = true;
      moe_graph_scheduler->start();
    }
    return;
  }
  if (counter > 0) {
    if(generator->id == 0) std::cout << "counter > 0" << std::endl;
    generator->try_register_event(
        this, EventType::Workload_Wait, NULL, counter);
    return;
  }
  if (parallelismPolicy == ParallelismPolicy::Data) {
    iterate_data_parallel();
  } else if (parallelismPolicy == ParallelismPolicy::Transformer) {
    iterate_hybrid_parallel_Transformer();
  } else if (
      parallelismPolicy == ParallelismPolicy::DLRM ||
      parallelismPolicy == ParallelismPolicy::DLRMEnhanced) {
    iterate_hybrid_parallel_DLRM();
  } else if (parallelismPolicy == ParallelismPolicy::MicroBenchmark) {
    iterate_micro_benchmark();
  } else if (parallelismPolicy == ParallelismPolicy::Model) {
    iterate_model_parallel();
  } else if (parallelismPolicy == ParallelismPolicy::HybridDataModel) {
    iterate_hybrid_parallel_data_model();
  } else if (parallelismPolicy == ParallelismPolicy::HybridModelData) {
    iterate_hybrid_parallel_model_data();
  } else if (parallelismPolicy == ParallelismPolicy::DistributedInference) {
    iterate_distributed_inference();
  } else if (parallelismPolicy == ParallelismPolicy::TransformerFwdInBckwd) {
    iterate_hybrid_parallel_Transformer_fwd_in_bckwd();
  } else if (parallelismPolicy == ParallelismPolicy::HybridCustomized) {
    iterate_hybrid_parallel_customized();
  } else {
    Sys::sys_panic("No known parallelism!");
  }
}
void Workload::report() {
  double total_compute = 0;
  double total_exposed = 0;
  // #ifdef ANALYTI
  double pre_bubble_time = 0;
  double DP_comm = 0;
  double DP_EP_comm = 0;
  double Expose_TP_comm = 0;
  double Expose_EP_comm = 0;
  // #endif
  std::vector<double> total_fwd_time = {0, 0, 0};
  std::vector<double> total_wg_time = {0, 0, 0};
  std::vector<double> total_ig_time = {0, 0, 0};
  AstraSimDataAPI astraSimDataAPI;
  astraSimDataAPI.run_name = run_name;
  astraSimDataAPI.workload_finished_time = ((double)Sys::boostedTick()) / FREQ;
  std::cout<<"workload stats for the job scheduled at NPU offset: "
            <<generator->npu_offset<<std::endl;
  for (int i = 0; i < SIZE; i++) {
    #ifdef ANALYTI
    astraSimDataAPI.layers_stats.push_back(layers[i]->report(
        run_name,
        i,
        total_rows,
        stat_row,
        detailed,
        end_to_end,
        total_compute,
        total_exposed,
        pre_bubble_time,
        DP_comm,
        DP_EP_comm,
        Expose_TP_comm,
        Expose_EP_comm,
        this->seprate_log));
    #else
    astraSimDataAPI.layers_stats.push_back(layers[i]->report(
        run_name,
        i,
        total_rows,
        stat_row,
        detailed,
        end_to_end,
        total_compute,
        total_exposed,
        this->seprate_log,
        total_fwd_time,
        total_wg_time,
        total_ig_time,
        pre_bubble_time,
        DP_comm,
        DP_EP_comm,
        Expose_TP_comm,
        Expose_EP_comm));
    #endif
  }
  astraSimDataAPI.total_compute = total_compute;
  astraSimDataAPI.total_exposed_comm = total_exposed;
  astraSimDataAPI.avg_chunk_latency_per_logical_dimension =
      generator->scheduler_unit->get_average_latency_per_dimension();
  for (auto& latency :
       astraSimDataAPI.avg_chunk_latency_per_logical_dimension) {
    latency /= FREQ;
  }
  std::cout << "*************************" << std::endl;
  // Legacy line: report() only runs on rank 0, so this tick is stage 0's
  // completion, not the global end of a PP run. Keep the number right after the
  // colon so existing parsers keep matching; use [SIMAI_FINISH] for the global
  // value.
  std::cout << "all passes finished at time: " << Sys::boostedTick()
            << " (rank 0, stage 0), id of first layer: " << layers[0]->id
            << std::endl;
  generator->NI->pass_front_end_report(astraSimDataAPI);
  #ifdef NS3_MTP 
  if (this->seprate_log) {
    std::list<std::list<std::pair<uint64_t, double>>> dims;
    for (int i = 0; i < generator->scheduler_unit->usage.size(); i++) {
      dims.push_back(
          generator->scheduler_unit->usage[i].report_percentage(10000));
    }
    if (dimension_utilization) dimension_utilization->finalize_csv(dims);
  }
  #endif
  #ifdef NS3_MPI 
  if (this->seprate_log) {
    std::list<std::list<std::pair<uint64_t, double>>> dims;
    for (int i = 0; i < generator->scheduler_unit->usage.size(); i++) {
      dims.push_back(
          generator->scheduler_unit->usage[i].report_percentage(10000));
    }
    if (dimension_utilization) dimension_utilization->finalize_csv(dims);
  }
  #endif
}
void Workload::check_for_sim_end() {
  if (pass_counter == TOTAL_PASS) {
    current_state = LoopState::Wait_For_Sim_Finish;
    if (serving) {
      if (!serving->finish || serving_waiting_for_drain) return;
      serving_waiting_for_drain = true;
      const auto finish = [this]() {
        auto done = std::move(serving->finish);
        if (done) done();
      };
      if (Memory::MemoryRouter::Instance().RequestTensorsDrained(
              generator->id, serving->request_id, finish)) finish();
      return;
    }
    if (generator->streams_finished != generator->streams_injected &&
        registered_for_finished_streams == false) {
      generator->register_for_finished_stream(this);
      registered_for_finished_streams = true;
      layers[0]->is_weight_grad_comm_finished_blocking();
      return;
    }
    if (generator->streams_finished == generator->streams_injected) {
      if (dataflow_enabled && !Memory::MemoryRouter::Instance().HbmDrained(
              generator->id, [this]() { check_for_sim_end(); })) {
        return;
      }
      if (DataflowTrace::Enabled() && !dataflow_trace_finished) {
        const Tick now = Sys::boostedTick();
        DataflowTrace::Record("rank_finish", generator->id,
                              {pass_counter, -1}, now, now, 0, "");
        dataflow_trace_finished = true;
      }
      #ifndef PHY_MTP
      // Every rank records its own completion tick; Flush() reduces them to
      // the global finish (max over ranks). Only rank 0 writes the CSV and the
      // per-rank report, otherwise the files would be interleaved.
      InferenceMetrics::Instance().Record("complete", pass_counter, 0,
                                          generator->id);
      if (generator->id == 0) {
        InferenceMetrics::Instance().Flush();
        report();
      }
      #endif
      generator->workload_finished();
      return;
    }
  }
  return;
}
void Workload::iterate_micro_benchmark() {
  assert(index >= 0);
  assert(index < SIZE);
  if (current_state != LoopState::Wait_For_Sim_Finish) {
    for (pass_counter = 0; pass_counter < TOTAL_PASS; pass_counter++) {
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::None, CollectiveBarrier::Non_Blocking);
    }
  }
  check_for_sim_end();
}
void Workload::iterate_data_parallel() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    index++;
    delay_loaded = false;
    if (index >= SIZE) {
      current_state = LoopState::Weight_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    delay_loaded = false;
    layers[index]->issue_weight_grad_comm(
        SchedulingPolicy::None, CollectiveBarrier::Non_Blocking);
    if (index == 0) {
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    delay_loaded = false;
    index--;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_customized() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::FIFO, CollectiveBarrier::Non_Blocking);
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued && index > 0) {
      collective_issued = true;
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Non_Blocking);
    }
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_data_model() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::FIFO, CollectiveBarrier::Non_Blocking);
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued && index > 0) {
      collective_issued = true;
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Non_Blocking);
    }
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_model_data() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::FIFO, CollectiveBarrier::Non_Blocking);
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued && index > 0) {
      collective_issued = true;
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Non_Blocking);
    }
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
bool Workload::ensureCurrentLayerWeights() {
  if (dataflow_enabled) {
    return ensureOpInputsReady(index);
  }
  if (!hbf_enabled) {
    return true;
  }
  if (InferenceTraceEnabled()) {
    std::cout << "[trace] rank=" << generator->id << " weights index=" << index
              << " weight_layer=" << weightLayerId(index)
              << " tick=" << Sys::boostedTick() << std::endl;
  }
  HBF::NodeHBFManager& hbf_manager = HBF::NodeHBFManager::Instance();
  if (hbf_manager.params().mode == HBF::MemoryMode::HBM_ONLY) {
    return true;
  }
  if (hbf_pass_counter != pass_counter) {
    hbf_ready_layers.clear();
    hbf_prefetched_layers.clear();
    hbf_pending_layer = -1;
    hbf_pass_counter = pass_counter;
  }
  if (hbf_ready_layers.find(index) != hbf_ready_layers.end()) {
    return true;
  }
  const int weight_layer = weightLayerId(index);
  if (weight_layer < 0) {
    hbf_ready_layers.insert(index);
    return true;
  }
  if (hbf_pending_layer == index) {
    return false;
  }

  const uint64_t layer_id = static_cast<uint64_t>(weight_layer);
  const int requested_index = index;
  const bool ready = hbf_manager.EnsureLayerReady(
      layer_id, generator->id, Sys::boostedTick(), generator,
      [this, requested_index]() {
        hbf_ready_layers.insert(requested_index);
        hbf_pending_layer = -1;
        call(EventType::General, nullptr);
      });
  if (ready) {
    hbf_ready_layers.insert(index);
    return true;
  }
  hbf_pending_layer = index;
  return false;
}

bool Workload::ensureOpInputsReady(int op_index) {
  if (!dataflow_enabled || op_index < 0 || op_index >= SIZE) {
    return true;
  }
  if (dataflow_pass_counter != pass_counter) {
    dataflow_ready_ops.clear();
    dataflow_prefetched_ops.clear();
    dataflow_pending_op = -1;
    dataflow_pass_counter = pass_counter;
  }
  if (dataflow_ready_ops.find(op_index) != dataflow_ready_ops.end()) {
    return true;
  }
  if (dataflow_pending_op == op_index) {
    return false;
  }
  const std::string op_id = layers[op_index]->id;
  const Dataflow::OpSpec* op = dataflow.FindOp(op_id);
  if (op == nullptr) {
    // Ops without a dataflow entry (e.g. embedding) have no inputs to gate.
    dataflow_ready_ops.insert(op_index);
    return true;
  }
  const int requested_index = op_index;
  const auto op_pass = usesLocalPd() && pass_counter > 0 ? pass_counter - 1 : pass_counter;
  Tick ready_tick = 0;
  const bool ready_now = Memory::MemoryRouter::Instance().EnsureOpInputsReady(
      *op, static_cast<uint32_t>(generator->id), Sys::boostedTick(), generator,
      [this, requested_index]() {
        dataflow_ready_ops.insert(requested_index);
        dataflow_pending_op = -1;
        call(EventType::General, nullptr);
      },
      &ready_tick, op_pass,
      serving ? std::optional<uint64_t>(serving->request_id) : std::nullopt,
      (serving && serving->batch_mode) ? &serving->batch_scaling : nullptr);
  if (ready_now) {
    dataflow_ready_ops.insert(op_index);
    return true;
  }
  dataflow_pending_op = op_index;
  return false;
}

void Workload::prefetchNextLayerWeights() {
  if (dataflow_enabled) {
    const int op_pass = usesLocalPd() && pass_counter > 0 ? pass_counter - 1 : pass_counter;
    int next_index = index + 1;
    uint32_t consumer_pass = static_cast<uint32_t>(op_pass);
    if (next_index >= SIZE) {
      // Cross-step: the last layer hands the next pass's first layer a
      // lookahead, otherwise every step opens cold on L0.
      if (pass_counter + 1 >= TOTAL_PASS) {
        return;
      }
      next_index = 0;
      consumer_pass = static_cast<uint32_t>(op_pass + 1);
    }
    if (dataflow_prefetched_ops.find(next_index) !=
        dataflow_prefetched_ops.end()) {
      return;
    }
    const Dataflow::OpSpec* next = dataflow.FindOp(layers[next_index]->id);
    if (next != nullptr) {
      dataflow_prefetched_ops.insert(next_index);
      const Tick now = Sys::boostedTick();
      // The current op's compute is the window available for the prefetch.
      const Tick consumer_est = now + layers[index]->fwd_pass_compute_time;
      Memory::MemoryRouter::Instance().PrefetchNextOp(
          *next, static_cast<uint32_t>(generator->id), now, consumer_est,
          consumer_pass,
          serving ? std::optional<uint64_t>(serving->request_id) : std::nullopt);
    }
    return;
  }
  if (!hbf_enabled) {
    return;
  }
  HBF::NodeHBFManager& hbf_manager = HBF::NodeHBFManager::Instance();
  if (!hbf_manager.is_hybrid() || index + 1 >= SIZE) {
    return;
  }
  if (hbf_prefetched_layers.find(index + 1) != hbf_prefetched_layers.end()) {
    return;
  }
  const int next_weight_layer = weightLayerId(index + 1);
  if (next_weight_layer < 0) {
    return;
  }
  const uint64_t next_layer_id = static_cast<uint64_t>(next_weight_layer);
  hbf_manager.PrefetchLayer(next_layer_id, generator->id, Sys::boostedTick(),
                            generator);
  hbf_prefetched_layers.insert(index + 1);
}

void Workload::releaseCurrentLayerWeights() {
  if (!hbf_enabled) {
    return;
  }
  HBF::NodeHBFManager& hbf_manager = HBF::NodeHBFManager::Instance();
  if (hbf_manager.params().mode == HBF::MemoryMode::HBM_ONLY) {
    return;
  }
  const int weight_layer = weightLayerId(index);
  if (weight_layer < 0) {
    return;
  }
  hbf_manager.ReleaseLayer(static_cast<uint64_t>(weight_layer),
                           generator->id);
}

int Workload::weightLayerId(int layer_index) const {
  if (layer_index < 0 ||
      layer_index >= static_cast<int>(layer_weight_ids.size())) {
    return -1;
  }
  return layer_weight_ids[layer_index];
}

void Workload::configureStageLayout() {
  tp_size = model_parallel_npu_group > 0 ? model_parallel_npu_group : 1;
  pp_size = pipeline_model_parallelism > 0 ? pipeline_model_parallelism : 1;
  const int group_base = serving ? serving->group_rank_base : 0;
  const int local_id = (all_gpus > 0 && generator->id >= all_gpus && !serving &&
                        std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") != nullptr)
                           ? (generator->id % all_gpus)
                           : (generator->id - group_base);
  const int stage_width = tp_size * std::max(1, expert_parallel_npu_group);
  pp_stage = pp_size == 1 ? 0 : local_id / stage_width;
  tp_rank = local_id % tp_size;
  if (usesPdHandoff() &&
      (parallelismPolicy != ParallelismPolicy::DistributedInference ||
       UserParam::getInstance()->mode == ModeType::ANALYTICAL ||
       pp_size != 2 || expert_parallel_npu_group != 1 ||
       all_gpus != 2 * tp_size || TOTAL_PASS != 1 || stage_sizes.size() != 2 ||
       stage_sizes[0] <= 0 || stage_sizes[1] <= 0 ||
       (moe_workload_version != 1 &&
        (moe_workload_version != 3 || tp_size != 1 || pd_split_graph_steps <= 0 ||
         pd_decode_graph_dir.empty())))) {
    Sys::sys_panic("P/D requires ns-3 Dataflow with two equal TP groups, EP=1 and one pass");
  }
  if (all_gpus > 0 && (local_id < 0 || local_id >= all_gpus)) {
    stage_begin = 0;
    stage_end = 0;
    pp_recv_done = true;
    pp_send_done = true;
    return;
  }
  if (stage_sizes.empty()) {
    if (pp_size == 1) {
      stage_sizes.push_back(SIZE);
    } else if (SIZE == 80 && pp_size == 32) {
      for (int stage = 0; stage < pp_size; ++stage) {
        stage_sizes.push_back(stage % 2 == 0 ? 3 : 2);
      }
    } else {
      const int base = SIZE / pp_size;
      const int remainder = SIZE % pp_size;
      for (int stage = 0; stage < pp_size; ++stage) {
        stage_sizes.push_back(base + (stage < remainder ? 1 : 0));
      }
    }
  }
  if (static_cast<int>(stage_sizes.size()) != pp_size) {
    Sys::sys_panic("stage_sizes count does not match PP size");
  }
  int total = 0;
  stage_begin = 0;
  for (int stage = 0; stage < pp_size; ++stage) {
    if (stage < pp_stage) {
      stage_begin += stage_sizes[stage];
    }
    total += stage_sizes[stage];
  }
  if (total * (usesLocalPd() ? 2 : 1) != SIZE) {
    Sys::sys_panic("stage_sizes do not cover the whole workload");
  }
  stage_end = stage_begin + stage_sizes[pp_stage];
  pp_comm_bytes = pp_commsize / tp_size;
  if (usesLocalPd()) {
    if (!dataflow_enabled || TOTAL_PASS != pd_local_steps + 1 ||
        Memory::MemoryRouter::Instance().op_overlap_alpha() != 0) {
      Sys::sys_panic("local P/D requires Dataflow and serial KV readiness");
    }
    pd_decode_offset = total;
    Memory::MemoryRouter::Instance().SetActivationBlocking(true);
    std::ifstream compute(dataflow_dir + "/decode_compute.txt");
    pd_decode_compute.assign(pd_local_steps, std::vector<Tick>(total));
    for (auto& step : pd_decode_compute) {
      for (auto& duration : step) {
        if (!(compute >> duration)) {
          Sys::sys_panic("invalid local P/D decode compute table");
        }
      }
    }
  }
  if (usesPdHandoff()) {
    if (!dataflow_enabled || dataflow.HbmReadBandwidthBps() <= 0 ||
        Memory::MemoryRouter::Instance().op_overlap_alpha() != 0) {
      Sys::sys_panic("P/D requires a Dataflow HBM tier and SIMAI_OP_OVERLAP_ALPHA=0");
    }
    Memory::MemoryRouter::Instance().SetActivationBlocking(true);
    pp_comm_bytes = pd_kv_bytes;
    if (pp_stage == 1 && pd_split_decode_steps > 0 &&
        (stage_end - stage_begin) % pd_split_decode_steps != 0) {
      Sys::sys_panic("split P/D decode rows do not match the declared step count");
    }
  }
  if (pp_comm_bytes == 0 && pp_size > 1) {
    pp_comm_bytes = 1;
  }
  pp_recv_done = (pp_stage == 0);
  pp_send_done = (pp_stage == pp_size - 1);
}

bool Workload::ensurePipelineInput() {
  static const int kPPTagBase = 0x70000000;
  if (pp_size <= 1 || pp_stage == 0 || pp_recv_done) {
    return true;
  }
  if (!pp_recv_issued) {
    const int source_stage = pp_stage - 1;
    const int group_base = serving ? serving->group_rank_base : 0;
    const int local_id = generator->id - group_base;
    const int stage_width = tp_size * std::max(1, expert_parallel_npu_group);
    const int local_rank = local_id % stage_width;
    const int src = group_base + source_stage * stage_width + local_rank;
    const int slot_offset = serving ? static_cast<int>(serving->context_slot % 64) * 262144 : 0;
    const int pass_offset = serving ? (pass_counter % 256) * 1024 : (pass_counter % 1024) * 16384;
    const int tag = kPPTagBase + slot_offset + pass_offset +
        source_stage * 100 + local_rank;
    pp_recv_issued = true;
    issueP2P(false, src, tag, pp_comm_bytes);
  }
  if (usesPdHandoff() && pd_recv_ready != 0 &&
      Sys::boostedTick() >= pd_recv_ready && !pd_waiting_for_group) {
    std::lock_guard<std::mutex> lock(rank_barriers->mutex);
    auto& pd_ready_receivers = rank_barriers->pd_ready_receivers;
    pd_waiting_for_group = true;
    pd_ready_receivers.push_back(this);
    if (pd_ready_receivers.size() == static_cast<size_t>(tp_size)) {
      std::cout << "[PD_KV_READY] tick=" << Sys::boostedTick() << std::endl;
      for (auto* receiver : pd_ready_receivers) {
        InferenceMetrics::Instance().Record("pd_kv_ready", 0, receiver->index,
                                            receiver->generator->id);
        receiver->pp_recv_done = true;
        receiver->generator->register_event(receiver, EventType::General, nullptr, 1);
      }
      pd_ready_receivers.clear();
    }
  }
  return false;
}

bool Workload::finishPipelineStage() {
  static const int kPPTagBase = 0x70000000;
  if (pp_stage + 1 < pp_size) {
    if (!pp_send_issued) {
      const int group_base = serving ? serving->group_rank_base : 0;
      const int local_id = generator->id - group_base;
      const int stage_width = tp_size * std::max(1, expert_parallel_npu_group);
      const int local_rank = local_id % stage_width;
      const int dst = group_base + (pp_stage + 1) * stage_width + local_rank;
      const int slot_offset = serving ? static_cast<int>(serving->context_slot % 64) * 262144 : 0;
      const int pass_offset = serving ? (pass_counter % 256) * 1024 : (pass_counter % 1024) * 16384;
      const int tag = kPPTagBase + slot_offset + pass_offset +
          pp_stage * 100 + local_rank;
      if (usesPdHandoff()) {
        const Tick now = Sys::boostedTick();
        if (pd_send_ready == 0) {
          InferenceMetrics::Instance().Record("pd_prefill_complete", 0, index,
                                              generator->id);
          std::cout << "[PD_PREFILL_DONE] rank=" << generator->id
                    << " tick=" << now << std::endl;
          auto& memory = Memory::MemoryRouter::Instance();
          if (memory.detailed()) {
            pd_send_ready = std::numeric_limits<Tick>::max();
            memory.DetailedKvHandoff(generator->id, pp_comm_bytes, false,
                                     [this]() {
              pd_send_ready = Sys::boostedTick();
              call(EventType::General, nullptr);
            });
            return false;
          }
          pd_send_ready = memory.ReadKvForHandoff(
              generator->id, pp_comm_bytes, now);
        }
        if (pd_send_ready == std::numeric_limits<Tick>::max()) return false;
        if (pd_send_ready > now) {
          Tick delay = pd_send_ready - now;
          generator->try_register_event(this, EventType::General, nullptr, delay);
          return false;
        }
        std::cout << "[PD_KV_SEND] rank=" << generator->id << " dst=" << dst
                  << " bytes=" << pp_comm_bytes << " tick=" << now << std::endl;
      }
      pp_send_issued = true;
      issueP2P(true, dst, tag, pp_comm_bytes);
      return false;
    }
    if (!pp_send_done) {
      return false;
    }
  }
  if (usesLocalPd()) {
    return finishLocalPdStep();
  }
  if (pp_size > 1 && pass_counter + 1 < TOTAL_PASS) {
    std::lock_guard<std::mutex> lock(rank_barriers->mutex);
    auto& pp_pass_completed = rank_barriers->pp_pass_completed;
    if (pd_waiting_for_group) return false;
    pd_waiting_for_group = true;
    pp_pass_completed.push_back(this);
    if (pp_pass_completed.size() < static_cast<size_t>(all_gpus)) return false;
    // A new autoregressive pass starts only after the last stage completes.
    for (auto* rank : pp_pass_completed) {
      if (DataflowTrace::Enabled()) {
        const Tick now = Sys::boostedTick();
        DataflowTrace::Record("pass", rank->generator->id,
                              {rank->pass_counter, rank->index}, now, now, 0, "");
      }
      InferenceMetrics::Instance().Record("pass_complete", rank->pass_counter,
                                          rank->index, rank->generator->id);
      ++rank->pass_counter;
      rank->index = rank->stage_begin;
      rank->delay_loaded = false;
      rank->collective_issued = false;
      rank->pp_recv_issued = rank->pp_send_issued = false;
      rank->pp_recv_done = rank->pp_stage == 0;
      rank->pp_send_done = rank->pp_stage + 1 == rank->pp_size;
      rank->pd_waiting_for_group = false;
      rank->generator->register_event(rank, EventType::General, nullptr, 1);
    }
    pp_pass_completed.clear();
    return false;
  }
  if (DataflowTrace::Enabled()) {
    const Tick now = Sys::boostedTick();
    DataflowTrace::Record("pass", generator->id, {pass_counter, index},
                          now, now, 0, "");
  }
  pass_counter++;
  index = stage_begin;
  InferenceMetrics::Instance().Record("pass_complete", pass_counter - 1,
                                      index, generator->id);
  return true;
}

bool Workload::finishLocalPdStep() {
  std::lock_guard<std::mutex> lock(rank_barriers->mutex);
  auto& pd_local_completed = rank_barriers->pd_local_completed;
  if (pd_waiting_for_group) {
    return false;
  }
  pd_waiting_for_group = true;
  pd_local_completed.push_back(this);
  if (pd_local_completed.size() != static_cast<size_t>(all_gpus)) {
    return false;
  }
  for (auto* rank : pd_local_completed) {
    InferenceMetrics::Instance().Record("pass_complete", rank->pass_counter,
                                        rank->index, rank->generator->id);
    if (rank->serving && rank->serving->pass_complete) {
      rank->serving->pass_complete(rank->pass_counter);
    }
    if (++rank->pass_counter == 1) {
      rank->stage_begin += rank->pd_decode_offset;
      rank->stage_end += rank->pd_decode_offset;
      rank->pp_comm_bytes = rank->pd_decode_pp_bytes / rank->tp_size;
    }
    rank->index = rank->stage_begin;
    rank->delay_loaded = false;
    rank->collective_issued = false;
    rank->moe_graph_started = false;
    rank->pp_recv_issued = rank->pp_send_issued = false;
    rank->pp_recv_done = rank->pp_stage == 0;
    rank->pp_send_done = rank->pp_stage + 1 == rank->pp_size;
    rank->pd_waiting_for_group = false;
    if (!rank->serving || rank->pass_counter == rank->TOTAL_PASS) {
      rank->generator->register_event(rank, EventType::General, nullptr, 1);
    }
  }
  pd_local_completed.clear();
  return false;
}

void Workload::issueP2P(bool is_send, int peer, int tag, uint64_t bytes,
                        int algorithm, int protocol,
                        int channel_id, int chunk_id,
                        int64_t start_latency_ns) {
  if (bytes == 0) {
    return;
  }
  sim_request request;
  request.srcRank = is_send ? generator->id : peer;
  request.dstRank = is_send ? peer : generator->id;
  request.tag = tag;
  request.reqType = UINT8;
  request.reqCount = bytes;
  request.vnet = 0;
  request.layerNum = index;
  request.flowTag.channel_id = channel_id >= 0 ? channel_id : 0;
  request.flowTag.chunk_id = chunk_id >= 0 ? chunk_id : 0;
  request.flowTag.current_flow_id = tag;
  request.flowTag.child_flow_id = -1;
  request.flowTag.sender_node = request.srcRank;
  request.flowTag.receiver_node = request.dstRank;
  request.flowTag.flow_size = bytes;
  request.flowTag.tag_id = tag;
  request.flowTag.nvls_on = false;
  request.flowTag.algorithm = algorithm >= 0 ? algorithm : 1;
  request.flowTag.protocol = protocol >= 0 ? protocol : 0;
  if (start_latency_ns >= 0) {
    request.flowTag.start_latency_ns =
        static_cast<uint64_t>(start_latency_ns);
    request.flowTag.has_start_latency = true;
  }
  request.flowTag.gpus_per_node = generator->ngpus_per_node;

  if (is_send) {
    SendPacketEventHandlerData* event = new SendPacketEventHandlerData(
        p2p_stream, generator->id, peer, tag,
        EventType::Inference_P2P_Send_Complete);
    generator->front_end_sim_send(
        0, Sys::dummy_data, bytes, UINT8, peer, tag, &request, &Sys::handleEvent,
        event);
  } else {
    RecvPacketEventHadndlerData* event = new RecvPacketEventHadndlerData(
        p2p_stream, generator->id, EventType::Inference_P2P_Recv_Complete, 0, 0);
    event->flowTag.tag_id = tag;
    event->flowTag.child_flow_id = -1;
    event->flowTag.current_flow_id = -1;
    event->flowTag.channel_id = 0;
    generator->front_end_sim_recv(
        0, Sys::dummy_data, bytes, UINT8, peer, tag, &request, &Sys::handleEvent,
        event);
  }
}

void Workload::loadRankComputeOverrides() {
  if (rank_compute_dir.empty()) {
    return;
  }
  if (all_gpus > 0 && generator->id >= all_gpus &&
      std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") == nullptr) {
    return;
  }
  const int file_rank = (all_gpus > 0 && generator->id >= all_gpus)
                            ? (generator->id % all_gpus)
                            : generator->id;
  std::ostringstream compute_path;
  compute_path << rank_compute_dir << "/rank_" << file_rank
               << ".compute.csv";
  std::ifstream input(compute_path.str().c_str());
  if (!input.good()) {
    std::cerr << "Unable to open rank compute override: "
              << compute_path.str() << std::endl;
    exit(1);
  }
  std::map<std::pair<std::string, int>, Tick> resolved;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::stringstream stream(line);
    std::string pass_field, row_field, phase_field, compute_field;
    std::getline(stream, pass_field, ',');
    std::getline(stream, row_field, ',');
    std::getline(stream, phase_field, ',');
    std::getline(stream, compute_field, ',');
    if (compute_field.empty()) {
      std::cerr << "Malformed rank compute override: " << line << std::endl;
      exit(1);
    }
    const int row = std::stoi(row_field);
    const Tick compute = static_cast<Tick>(std::stoull(compute_field));
    if (row < 0 || row >= SIZE || compute <= 0) {
      std::cerr << "Invalid rank compute override: " << line << std::endl;
      exit(1);
    }
    for (char& ch : phase_field) {
      ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    const std::string phase = phase_field == "FORWARD_IN_BACKPASS"
        ? "FORWARD"
        : phase_field;
    const auto key = std::make_pair(phase, row);
    auto found = resolved.find(key);
    if (found != resolved.end() && found->second != compute) {
      std::cerr << "Per-pass compute variation is not supported yet for row "
                << row << " phase " << phase << std::endl;
      exit(1);
    }
    resolved[key] = compute;
  }
  for (const auto& entry : resolved) {
    const std::string& phase = entry.first.first;
    const int row = entry.first.second;
    const Tick compute = entry.second;
    if (phase == "FORWARD") {
      layers[row]->fwd_pass_compute_time = compute;
    } else if (phase == "INPUT_GRADIENT") {
      layers[row]->input_grad_compute_time = compute;
    } else if (phase == "WEIGHT_GRADIENT") {
      layers[row]->weight_grad_compute_time = compute;
    } else {
      std::cerr << "Unknown rank compute phase: " << phase << std::endl;
      exit(1);
    }
  }
}

void Workload::issueEpAllToAll(int layer_index, int op,
                               EpPhase phase) {
  static const int kEPTagBase = 0x71000000;
  if (InferenceTraceEnabled()) {
    std::cout << "[trace] rank=" << generator->id << " ep_issue index="
              << layer_index << " op=" << op
              << " tick=" << Sys::boostedTick() << std::endl;
  }
  ep_active_layer = layer_index;
  ep_active_phase = static_cast<int>(phase);
  ep_current_op = op;
  ep_peer_cursor = 0;
  ep_outstanding = 0;
  ep_send_outstanding = 0;
  ep_recv_outstanding = 0;
  ep_issue_tick = Sys::boostedTick();
  const int matrix_index = layer_index * 2 + op;
  const int group_base = serving ? serving->group_rank_base : 0;
  const int stage_base = group_base + pp_stage * tp_size * expert_parallel_npu_group;
  const std::vector<std::vector<uint64_t> >& send_matrix =
      phase == EpPhase::Forward ? ep_send_bytes : ep_bwd_send_bytes;
  const std::vector<std::vector<uint64_t> >& recv_matrix =
      phase == EpPhase::Forward ? ep_recv_bytes : ep_bwd_recv_bytes;
  const int tag_phase_base = kEPTagBase +
      static_cast<int>(phase) * 0x01000000;
  if (moe_workload_version >= 2 && ep_tag_pass != pass_counter) {
    ep_tags.clear();
    ep_tag_pass = pass_counter;
  }
  // v2 tags carry pass, phase, route row (dispatch vs combine) and the source
  // rank, so a replayed pass can never match a stale flow from another pass or
  // from the other AllToAll of the same layer. The base stays in the EP tag
  // window that onP2PComplete dispatches on; v1 keeps its original encoding
  // byte for byte so the legacy golden still replays.
  auto make_ep_tag = [&](int source) -> int {
    if (moe_workload_version < 2) {
      return tag_phase_base + layer_index * 1000 + source;
    }
    const int row = layer_index * 2 + op;
    if (op < 0 || op > 1 || row >= 4096 || source < 0 || source >= 512) {
      std::cerr << "EP tag space exhausted: layer " << layer_index
                << " op " << op << " source " << source << std::endl;
      exit(1);
    }
    // Layout (32-bit int): pass (4 MiB stride, 32 passes) | phase (2 MiB) |
    // row (512 stride, 4096 rows) | source (9 bits).
    // When serving multiple overlapping requests, mix context_slot into the
    // 32-slot pass stride (16 concurrent slots x 2 alternating passes).
    const int stride_slot = serving
        ? static_cast<int>(((serving->context_slot % 16) * 2 + (pass_counter & 1)) % 32)
        : (pass_counter % 32);
    return kEPTagBase + stride_slot * 0x00400000 +
        static_cast<int>(phase) * 0x00200000 + row * 0x00000200 + source;
  };
  int transport_algorithm = 1;
  int transport_protocol = 0;
  if (moe_workload_version >= 2) {
    uint64_t collective_bytes = 0;
    for (int peer_ep = 0; peer_ep < expert_parallel_npu_group; ++peer_ep) {
      const int peer = stage_base + peer_ep * tp_size + tp_rank;
      collective_bytes += send_matrix[matrix_index][peer - group_base];
    }
    // Match the v2.30 RING protocol ladder.  This changes startup latency only;
    // it does not claim that the ns-3 datapath implements LL/LL128/SIMPLE.
    transport_protocol = collective_bytes <= 4194304ULL ? 0
        : (collective_bytes <= 16777216ULL ? 1 : 2);
  }

  // A hardware all-to-all exchanges with every peer concurrently: post all
  // receives first, then issue all sends.  v2 waits for both directions;
  // legacy keeps the receive-only completion rule for replay compatibility.
  for (int source_ep = 0; source_ep < expert_parallel_npu_group; ++source_ep) {
    const int peer = stage_base + source_ep * tp_size + tp_rank;
    if (peer == generator->id) {
      continue;
    }
    const uint64_t recv_bytes = recv_matrix[matrix_index][peer - group_base];
    if (recv_bytes > 0) {
      const int tag = make_ep_tag(peer);
      if (moe_workload_version >= 2 &&
          !ep_tags.insert(std::make_tuple(tag, 0, peer)).second) {
        std::cerr << "EP tag conflict on recv: pass " << pass_counter
                  << " phase " << static_cast<int>(phase) << " layer "
                  << layer_index << " op " << op << " peer " << peer
                  << std::endl;
        exit(1);
      }
      int peer_algorithm = transport_algorithm;
      int peer_protocol = transport_protocol;
      int peer_channel = -1;
      int peer_chunk = -1;
      int64_t peer_launch = -1;
      const int profile_status = Layer::MoETransportForPeer(
          peer, recv_bytes, &peer_algorithm, &peer_protocol,
          &peer_channel, &peer_chunk, &peer_launch);
      if (profile_status < 0) {
        std::cerr << "No per-flow transport profile for rank "
                  << generator->id << " peer " << peer << " bytes "
                  << recv_bytes << std::endl;
        exit(1);
      }
      if (profile_status > 0) {
        issueP2P(false, peer, tag, recv_bytes,
                 peer_algorithm, peer_protocol, peer_channel, peer_chunk,
                 profile_status == 2 ? peer_launch : -1);
      } else {
        issueP2P(false, peer, tag, recv_bytes,
                 transport_algorithm, transport_protocol);
      }
      ep_recv_outstanding++;
      ep_outstanding++;
    }
  }
  for (int destination_ep = 0; destination_ep < expert_parallel_npu_group;
       ++destination_ep) {
    const int peer = stage_base + destination_ep * tp_size + tp_rank;
    if (peer == generator->id) {
      continue;
    }
    const uint64_t send_bytes = send_matrix[matrix_index][peer - group_base];
    if (send_bytes > 0) {
      const int tag = make_ep_tag(generator->id);
      if (moe_workload_version >= 2 &&
          !ep_tags.insert(std::make_tuple(tag, 1, peer)).second) {
        std::cerr << "EP tag conflict on send: pass " << pass_counter
                  << " phase " << static_cast<int>(phase) << " layer "
                  << layer_index << " op " << op << " peer " << peer
                  << std::endl;
        exit(1);
      }
      int peer_algorithm = transport_algorithm;
      int peer_protocol = transport_protocol;
      int peer_channel = -1;
      int peer_chunk = -1;
      int64_t peer_launch = -1;
      const int profile_status = Layer::MoETransportForPeer(
          peer, send_bytes, &peer_algorithm, &peer_protocol,
          &peer_channel, &peer_chunk, &peer_launch);
      if (profile_status < 0) {
        std::cerr << "No per-flow transport profile for rank "
                  << generator->id << " peer " << peer << " bytes "
                  << send_bytes << std::endl;
        exit(1);
      }
      if (profile_status > 0) {
        issueP2P(true, peer, tag, send_bytes,
                 peer_algorithm, peer_protocol, peer_channel, peer_chunk,
                 profile_status == 2 ? peer_launch : -1);
      } else {
        issueP2P(true, peer, tag, send_bytes,
                 transport_algorithm, transport_protocol);
      }
      if (moe_workload_version >= 2) {
        ep_send_outstanding++;
        ep_outstanding++;
      }
    }
  }
  if (ep_outstanding == 0) {
    maybeFinishEpAllToAll();
  }
}

void Workload::maybeFinishEpAllToAll() {
  if (ep_active_layer < 0) {
    return;
  }
  if (ep_recv_outstanding > 0) {
    return;
  }
  if (moe_workload_version >= 2 && ep_send_outstanding > 0) {
    return;
  }
  if (ep_active_layer < SIZE) {
    const Tick exposed = Sys::boostedTick() - ep_issue_tick;
    if (ep_active_phase == static_cast<int>(EpPhase::InputGradient)) {
      layers[ep_active_layer]->add_external_ig_wait(exposed);
    } else {
      layers[ep_active_layer]->add_external_fwd_wait(exposed);
    }
  }
  ep_active_layer = -1;
  ep_outstanding = 0;
  ep_send_outstanding = 0;
  ep_recv_outstanding = 0;
  generator->register_event(this, EventType::General, nullptr, 1);
}

void Workload::onP2PComplete(bool is_send, int tag) {
  static const int kPPTagBase = 0x70000000;
  static const int kEPTagBase = 0x71000000;
  if (moe_graph_enabled && Moe::IsGraphTag(tag)) {
    auto* scheduler = usesLocalPd() && pass_counter > 0 ? pd_decode_scheduler : moe_graph_scheduler;
    scheduler->onFlowComplete(tag, is_send);
    return;
  }
  if (InferenceTraceEnabled()) {
    std::cout << "[trace] rank=" << generator->id << " p2p_done send=" << is_send
              << " tag=0x" << std::hex << tag << std::dec
              << " tick=" << Sys::boostedTick() << " ep_layer="
              << ep_active_layer << " ep_outstanding=" << ep_outstanding
              << std::endl;
  }
  if (tag >= kPPTagBase && tag < kEPTagBase) {
    if (is_send) {
      pp_send_done = true;
    } else if (usesPdHandoff()) {
      if (pd_recv_ready != 0) {
        return;
      }
      const Tick now = Sys::boostedTick();
      auto& memory = Memory::MemoryRouter::Instance();
      if (memory.detailed()) {
        pd_recv_ready = std::numeric_limits<Tick>::max();
        memory.DetailedKvHandoff(generator->id, pp_comm_bytes, true, [this, now]() {
          pd_recv_ready = Sys::boostedTick();
          std::cout << "[PD_KV_RECV] rank=" << generator->id
                    << " bytes=" << pp_comm_bytes << " tick=" << now
                    << " hbm_ready=" << pd_recv_ready << std::endl;
          call(EventType::General, nullptr);
        });
        return;
      }
      pd_recv_ready = memory.WriteReceivedKv(
          generator->id, pp_comm_bytes, now);
      std::cout << "[PD_KV_RECV] rank=" << generator->id
                << " bytes=" << pp_comm_bytes << " tick=" << now
                << " hbm_ready=" << pd_recv_ready << std::endl;
      if (pd_recv_ready > now) {
        Tick delay = pd_recv_ready - now;
        generator->try_register_event(this, EventType::General, nullptr, delay);
        return;
      }
    } else {
      pp_recv_done = true;
    }
    call(EventType::General, nullptr);
    return;
  }
  if (tag >= kEPTagBase && ep_active_layer >= 0) {
    if (is_send) {
      if (moe_workload_version >= 2 && ep_send_outstanding > 0) {
        ep_send_outstanding--;
        if (ep_outstanding > 0) {
          ep_outstanding--;
        }
        maybeFinishEpAllToAll();
      }
      return;
    }
    if (ep_recv_outstanding > 0) {
      ep_recv_outstanding--;
    }
    if (ep_outstanding > 0) {
      ep_outstanding--;
    }
    maybeFinishEpAllToAll();
  }
}

void Workload::onMoeGraphComplete() {
  if (usesLocalPd()) {
    finishLocalPdStep();
    return;
  }
  if (usesPdHandoff()) {
    if (pp_stage == 1) {
      InferenceMetrics::Instance().Record("pd_decode_step_complete", pd_graph_step,
                                          index, generator->id);
    }
    if (pp_stage == 1 && ++pd_graph_step < pd_split_graph_steps) {
      moe_graph_started = false;
    } else {
      pd_graph_finished = true;
    }
    generator->register_event(this, EventType::General, nullptr, 1);
    return;
  }
  InferenceMetrics::Instance().Record(
      "pass_complete", pass_counter, 0, generator->id);
  pass_counter++;
  if (pass_counter < TOTAL_PASS) {
    Memory::MemoryRouter::Instance().SetPass(generator->id, pass_counter);
    moe_graph_scheduler->reset();
    moe_graph_scheduler->start();
    return;
  }
  current_state = LoopState::Wait_For_Sim_Finish;
  check_for_sim_end();
}

void Workload::iterate_distributed_inference() {
  assert(index >= 0);
  assert(index < SIZE);
  if (InferenceTraceEnabled()) {
    std::cout << "[trace] rank=" << generator->id << " iterate index=" << index
              << " pass=" << pass_counter << " tick=" << Sys::boostedTick()
              << " state=" << static_cast<int>(current_state)
              << " collective_issued=" << collective_issued
              << " delay_loaded=" << delay_loaded << std::endl;
  }
  check_for_sim_end();
  if (current_state == LoopState::Wait_For_Sim_Finish) {
    return;
  }
  if (serving_compute_pending) return;
  if ((usesLocalPd() && pd_waiting_for_group) || !ensurePipelineInput()) {
    return;
  }
  const bool trace_dataflow = DataflowTrace::Enabled();
  const DataflowTrace::Context trace_context{pass_counter, index};
  const DataflowTrace::Scope trace_scope(
      trace_dataflow ? trace_context : DataflowTrace::Context{});
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (trace_dataflow && !dataflow_trace_active && !collective_issued) {
      dataflow_trace_op_start = Sys::boostedTick();
      dataflow_trace_active = true;
    }
    if (!ensureCurrentLayerWeights()) {
      return;
    }
    prefetchNextLayerWeights();
    if (delay_loaded == false) {
      if (trace_dataflow) {
        dataflow_trace_compute_start = Sys::boostedTick();
        DataflowTrace::Record("memory_wait", generator->id, trace_context,
                              dataflow_trace_op_start, dataflow_trace_compute_start,
                              0, "");
      }
      if (usesPdHandoff() && pp_stage == 1 && index == stage_begin) {
        std::cout << "[PD_DECODE_START] rank=" << generator->id
                  << " tick=" << Sys::boostedTick() << std::endl;
      }
      if (usesLocalPd() && pass_counter > 0) {
        layers[index]->fwd_pass_compute_time =
            pd_decode_compute[pass_counter - 1][index - pd_decode_offset];
      }
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
      if (serving && counter > 0) {
        const auto scaled = serving->compute_scale != 1.0
            ? std::max<Tick>(1, static_cast<Tick>(std::llround(counter * serving->compute_scale)))
            : counter;
        counter = 0;
        serving_compute_pending = true;
        serving->compute(scaled, [this]() {
          serving_compute_pending = false;
          call(EventType::General, nullptr);
        });
        return;
      }
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      if (trace_dataflow) {
        dataflow_trace_comm_start = Sys::boostedTick();
        DataflowTrace::Record("compute", generator->id, trace_context,
                              dataflow_trace_compute_start, dataflow_trace_comm_start,
                              0, "");
      }
      releaseCurrentLayerWeights();
      if (dataflow_enabled) {
        const auto* op = dataflow.FindOp(layers[index]->id);
        if (op != nullptr) {
          const auto op_pass = usesLocalPd() && pass_counter > 0 ? pass_counter - 1 : pass_counter;
          Memory::MemoryRouter::Instance().RecordKvWrites(
              *op, generator->id, Sys::boostedTick(), false, op_pass,
              serving ? std::optional<uint64_t>(serving->request_id) : std::nullopt,
              (serving && serving->batch_mode) ? &serving->batch_scaling : nullptr);
        }
      }
      collective_issued = true;
      if (ep_p2p_enabled &&
          layers[index]->fwd_pass_comm_type == ComType::All_to_All) {
        int ep_op = 0;
        if (layers[index]->id.find("moe_expert") != std::string::npos) {
          ep_op = 1;
        }
        issueEpAllToAll(index, ep_op);
        return;
      }
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    if (trace_dataflow && dataflow_trace_active) {
      const Tick now = Sys::boostedTick();
      const auto type = layers[index]->fwd_pass_comm_type;
      const char* comm = type == ComType::None ? "none" :
          (ep_p2p_enabled && type == ComType::All_to_All ? "ep" : "tp");
      DataflowTrace::Record("comm", generator->id, trace_context,
                            dataflow_trace_comm_start, now, 0, comm);
      DataflowTrace::Record("op", generator->id, trace_context,
                            dataflow_trace_op_start, now, 0, layers[index]->id);
      dataflow_trace_active = false;
    }
    if (usesPdHandoff() && pp_stage == 1 && pd_split_decode_steps > 0) {
      const int step_rows = (stage_end - stage_begin) / pd_split_decode_steps;
      const int completed_rows = index + 1 - stage_begin;
      if (completed_rows % step_rows == 0) {
        InferenceMetrics::Instance().Record("pd_decode_step_complete",
            completed_rows / step_rows - 1, index, generator->id);
      }
    }
    if (index + 1 < stage_end) {
      index++;
      delay_loaded = false;
      collective_issued = false;
      generator->register_event(this, EventType::General, NULL, 1);
      return;
    }
    if (!finishPipelineStage()) {
      return;
    }
    delay_loaded = false;
    collective_issued = false;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_model_parallel() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      std::vector<bool> involved_dimensions{true, true, true};
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued && index > 0) {
      collective_issued = true;
      std::vector<bool> involved_dimensions{true, true, true};
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Non_Blocking);
    }
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_Transformer() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::FIFO, CollectiveBarrier::Non_Blocking);
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Blocking);
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_Transformer_fwd_in_bckwd() {
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (!ensureCurrentLayerWeights()) {
      return;
    }
    prefetchNextLayerWeights();
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      releaseCurrentLayerWeights();
      collective_issued = true;
      if(layers[index]->fwd_pass_comm_size < 4096 && layers[index]->fwd_pass_comm_size >0 && !exact_small_comm){
        layers[index]->fwd_pass_comm_size = 4096;
      }
      if (ep_p2p_enabled &&
          layers[index]->fwd_pass_comm_type == ComType::All_to_All) {
        issueEpAllToAll(index, 0, EpPhase::Forward);
        return;
      }
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Input_Gradient;
      index--;
    }
    NcclLog->writeLog(NcclLogLevel::DEBUG,"workload::call fwd_pass register_event EventType::General ");
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::FIFO, CollectiveBarrier::Non_Blocking);
    }
    if (!layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    collective_issued = false;
    delay_loaded = false;
    if (index >= 0) {
      index--;
    }
    if (index == -1) {
      index = 0;
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Input_Gradient) {
    if (layers[index]->needs_fwd_in_bckwd_initiation && !checkpoint_initiated) {
      int tmp = index;
      while (!layers[index--]->is_checkpoint)
        ;
      index++;
      current_state = LoopState::Forward_In_BackPass;
      checkpoint_initiated = true;
      generator->register_event(this, EventType::General, NULL, 1);
      if (generator->id == 0) {
        std::cout << "***** info, initiating fwd_in_bkwd starting from layer:"
                  << index << " to layer: " << tmp
                  << " ,at time: " << Sys::boostedTick() << std::endl;
      }
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      if (ep_p2p_enabled &&
          layers[index]->input_grad_comm_type == ComType::All_to_All) {
        issueEpAllToAll(index, 0, EpPhase::InputGradient);
        return;
      }
      layers[index]->issue_input_grad_comm(
          SchedulingPolicy::LIFO, CollectiveBarrier::Blocking);
      return;
    }
    checkpoint_initiated = false;
    collective_issued = false;
    delay_loaded = false;
    current_state = LoopState::Weight_Gradient;
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Forward_In_BackPass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      if (ep_p2p_enabled &&
          layers[index]->fwd_pass_comm_type == ComType::All_to_All) {
        issueEpAllToAll(index, 0, EpPhase::Forward);
        return;
      }
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::None, CollectiveBarrier::Blocking);
      return;
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (layers[index]->needs_fwd_in_bckwd_initiation) {
      current_state = LoopState::Input_Gradient;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  }
}
void Workload::iterate_hybrid_parallel_DLRM() {
  assert(index >= 0);
  assert(index < SIZE);
  check_for_sim_end();
  if (current_state == LoopState::Forward_Pass) {
    if (!layers[index]->is_weight_grad_comm_finished_blocking()) {
      return;
    }
    if (delay_loaded == false) {
      counter = layers[index]->get_fwd_pass_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued &&
        layers[index]->fwd_pass_comm_type == ComType::All_to_All) {
      collective_issued = true;
      layers[index]->issue_forward_pass_comm(
          SchedulingPolicy::HIGHEST, CollectiveBarrier::Non_Blocking);

    } else if (index == DLRM_LAST_BOTTOM_LAYER) {
      if (!layers[0]->is_fwd_pass_comm_finished_blocking()) {
        return;
      }
    }
    index++;
    delay_loaded = false;
    collective_issued = false;
    if (index >= SIZE) {
      current_state = LoopState::Weight_Gradient;
      index--;
    }
    if (generator->id == 0) {
      std::cout << "*************************layer changed to: " << index
                << std::endl;
    }
    generator->register_event(this, EventType::General, NULL, 1);
    return;
  } else if (current_state == LoopState::Weight_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_weight_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (!collective_issued) {
      collective_issued = true;
      layers[index]->issue_weight_grad_comm(
          SchedulingPolicy::None, CollectiveBarrier::Non_Blocking);
    }
    if (parallelismPolicy == ParallelismPolicy::DLRM &&
        !layers[index]->is_input_grad_comm_finished_blocking()) {
      return;
    }
    if (index == 0) {
      if (generator->id == 0) {
        std::cout << "pass: " << pass_counter
                  << " finished at time: " << Sys::boostedTick() << std::endl;
      }
      pass_counter++;
      current_state = LoopState::Forward_Pass;
    } else {
      current_state = LoopState::Input_Gradient;
    }
    delay_loaded = false;
    collective_issued = false;
    generator->register_event(this, EventType::General, NULL, 1);
  } else if (current_state == LoopState::Input_Gradient) {
    if (delay_loaded == false) {
      counter = layers[index]->get_input_grad_compute();
      delay_loaded = true;
    }
    if (counter > 0) {
      generator->try_register_event(
          this, EventType::Workload_Wait, NULL, counter);
      return;
    }
    if (index == DLRM_LAST_BOTTOM_LAYER + 1) {
      layers[0]->issue_input_grad_comm(
          SchedulingPolicy::HIGHEST, CollectiveBarrier::Non_Blocking);
    }
    index--;
    if (generator->id == 0) {
      std::cout << "*************************layer changed to: " << index
                << " in ig" << std::endl;
    }
    current_state = LoopState::Weight_Gradient;
    collective_issued = false;
    delay_loaded = false;
    generator->register_event(this, EventType::General, NULL, 1);
  }
}
int Workload::get_layer_numbers(std::string workload_input) {
  std::ifstream inFile;
  inFile.open("workload_inputs/" + workload_input);
  if (!inFile) {
    std::cerr << "Unable to open file: " << workload_input << std::endl;
    std::cerr << "This error is fatal. Please check your path and filename."
              << std::endl;
    exit(1);
  } else {
    std::cout << "Success in opening workload file" << std::endl;
  }
  std::string dummyLine;
  std::getline(inFile, dummyLine);
  int layers;
  inFile >> layers;
  inFile.close();
  return layers;
}
ParallelismPolicy Workload::decode_parallelsim(std::string parallelism) {
  if (parallelism == "DATA")
    return ParallelismPolicy::Data;
  else if (parallelism == "HYBRID_TRANSFORMER")
    return ParallelismPolicy::Transformer;
  else if (parallelism == "HYBRID_TRANSFORMER_FWD_IN_BCKWD")
    return ParallelismPolicy::TransformerFwdInBckwd;
  else if (parallelism == "HYBRID_DLRM")
    return ParallelismPolicy::DLRM;
  else if (parallelism == "HYBRID_DLRM_ENHANCED")
    return ParallelismPolicy ::DLRMEnhanced;
  else if (parallelism == "MODEL")
    return ParallelismPolicy::Model;
  else if (parallelism == "HYBRID_DATA_MODEL")
    return ParallelismPolicy::HybridDataModel;
  else if (parallelism == "HYBRID_MODEL_DATA")
    return ParallelismPolicy::HybridModelData;
  else if (parallelism == "HYBRID_CUSTOMIZED")
    return ParallelismPolicy::HybridCustomized;
  else if (parallelism == "MICRO")
    return ParallelismPolicy::MicroBenchmark;
  else if (parallelism == "DISTRIBUTED_INFERENCE")
    return ParallelismPolicy::DistributedInference;
  else
    return ParallelismPolicy::None;
}
std::map<std::string, std::vector<bool>> Workload::decode_involved_dimensions(
    ParallelismPolicy policy,
    int model_parallel_npu_group) {
  std::map<std::string, std::vector<bool>> result;
  std::vector<bool> none{
      false, false, false, false, false, false, false, false, false, false};
  std::vector<bool> all{
      true, true, true, true, true, true, true, true, true, true};
  if (policy == ParallelismPolicy::All) {
    result["fwd"] = all;
    result["ig"] = all;
    result["wg"] = all;
  } else if (
      policy == ParallelismPolicy::Data || policy == ParallelismPolicy::DLRM ||
      policy == ParallelismPolicy::DLRMEnhanced ||
      policy == ParallelismPolicy::MicroBenchmark) {
    result["fwd"] = none;
    result["ig"] = none;
    result["wg"] = all;
  } else if (
      policy == ParallelismPolicy::Model ||
      policy == ParallelismPolicy::DistributedInference) {
    result["fwd"] = all;
    result["ig"] = all;
    result["wg"] = none;
  } else if (policy == ParallelismPolicy::HybridModelData) {
    std::vector<bool> data{
        true, false, false, false, false, false, false, false, false, false};
    std::vector<bool> model{
        false, true, true, true, true, true, true, true, true, true};
    result["fwd"] = model;
    result["ig"] = model;
    result["wg"] = data;
  } else if (policy == ParallelismPolicy::HybridDataModel) {
    std::vector<bool> model{
        true, false, false, false, false, false, false, false, false, false};
    std::vector<bool> data{
        false, true, true, true, true, true, true, true, true, true};
    result["fwd"] = model;
    result["ig"] = model;
    result["wg"] = data;
  } else if (
      policy == ParallelismPolicy::TransformerFwdInBckwd ||
      policy == ParallelismPolicy::Transformer) {
    int model_parallel_boundary =
        generator->break_dimension(model_parallel_npu_group);
    std::vector<bool> model;
    std::vector<bool> data;
    for (int i = 0; i <= model_parallel_boundary; i++) {
      model.push_back(true);
      data.push_back(false);
    }
    for (int i = model_parallel_boundary + 1; i < 10; i++) {
      model.push_back(false);
      data.push_back(true);
    }
    result["fwd"] = model;
    result["ig"] = model;
    result["wg"] = data;
  }
  return result;
}
bool Workload::initialize_workload(std::string name) {
  std::map<int, bool> chekpoints;
  std::map<int, bool> need_checkpoint_initiation;
  std::ifstream inFile;
  inFile.open(name);
  if (!inFile) {
    std::cerr << "Unable to open file: " << name << std::endl;
    std::cerr << "######### Exiting because unable to open the workload input "
                 "file #########"
              << std::endl;
    std::cerr << "This error is fatal. Please check your path and filename."
              << std::endl;
    exit(1);
  } else {
    if (generator->id == 0) {
      std::cout << "Success in opening workload file" << std::endl;
    }
  }
 std::string firstline;
  std::getline(inFile,firstline);
  // std::cout << "First line is : '" << firstline << "'" << std::endl;
  std::istringstream iss(firstline);
  std:string token;
  std::vector<std::string> tokens;
  // bool findparallesimPolcy = false;
  
  while (iss >> token) {
        tokens.push_back(token);
        // std::cout << "Token is : '" << token << "'" << std::endl;
    }



  if(!tokens.empty()){
    parallelismPolicy = decode_parallelsim(tokens[0]);
  }

  if (parallelismPolicy == ParallelismPolicy::TransformerFwdInBckwd ||
      parallelismPolicy == ParallelismPolicy::Transformer ||
      parallelismPolicy == ParallelismPolicy::DistributedInference) {
        for (size_t i = 1; i < tokens.size(); i = i+1){
          if(tokens[i]=="model_parallel_NPU_group:"){
            model_parallel_npu_group = std::stoi(tokens[i+1]);
            if (generator->id == 0) {
              std::cout <<"model_parallel_NPU_group is " << model_parallel_npu_group << std::endl;
            }
          }else if(tokens[i]=="ep:"){
            expert_parallel_npu_group = std::stoi(tokens[i+1]);
          }else if(tokens[i]== "pp:"){
            pipeline_model_parallelism = std::stoi(tokens[i+1]);
          }else if(tokens[i]=="vpp:"){
            vpp = std::stoi(tokens[i+1]);
          }else if(tokens[i]=="ga:"){
            GA = std::stoi(tokens[i+1]);
          }else if(tokens[i]=="all_gpus:"){
            all_gpus = std::stoi(tokens[i+1]);
          }else if(tokens[i]=="stage_sizes:"){
            stage_sizes.clear();
            std::stringstream stage_stream(tokens[i+1]);
            std::string stage_value;
            while (std::getline(stage_stream, stage_value, ',')) {
              if (!stage_value.empty()) {
                stage_sizes.push_back(std::stoi(stage_value));
              }
            }
          }else if(tokens[i]=="ep_matrix_dir:"){
            ep_matrix_dir = tokens[i+1];
          }else if(tokens[i]=="ep_matrix_bwd_dir:"){
            ep_matrix_bwd_dir = tokens[i+1];
          }else if(tokens[i]=="rank_compute_dir:"){
            rank_compute_dir = tokens[i+1];
          }else if(tokens[i]=="moe_comm_profile:"){
            moe_comm_profile_path = tokens[i+1];
          }else if(tokens[i]=="moe_graph_dir:"){
            moe_graph_dir = tokens[i+1];
          }else if(tokens[i]=="moe_workload_version:"){
            moe_workload_version = std::stoi(tokens[i+1]);
            if (moe_workload_version < 1 || moe_workload_version > 3) {
              std::cerr << "Unsupported moe_workload_version: "
                        << moe_workload_version << std::endl;
              exit(1);
            }
            exact_small_comm = moe_workload_version >= 2;
          }else if(tokens[i]=="dataflow_dir:"){
            dataflow_dir = tokens[i+1];
          }else if(tokens[i]=="pd_kv_bytes:"){
            const std::string& value = tokens.at(i + 1);
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
                (pd_kv_bytes = std::stoull(value)) == 0) {
              Sys::sys_panic("pd_kv_bytes must be a positive byte count");
            }
          }else if(tokens[i]=="pd_local_steps:"){
            pd_local_steps = std::stoi(tokens.at(i + 1));
          }else if(tokens[i]=="pd_decode_pp_bytes:"){
            pd_decode_pp_bytes = std::stoull(tokens.at(i + 1));
          }else if(tokens[i]=="pd_decode_graph_dir:"){
            pd_decode_graph_dir = tokens.at(i + 1);
          }else if(tokens[i]=="pd_split_graph_steps:"){
            pd_split_graph_steps = std::stoi(tokens.at(i + 1));
          }else if(tokens[i]=="pd_split_decode_steps:"){
            pd_split_decode_steps = std::stoi(tokens.at(i + 1));
          }else if(tokens[i]=="passes:"){
            TOTAL_PASS = std::stoi(tokens[i+1]);
          }
        }

        if(parallelismPolicy == ParallelismPolicy::TransformerFwdInBckwd){
          if (generator->id == 0) {
            std::cout << "checkpoints layers are: ";
          }
          for(size_t i = 1; i < tokens.size(); i = i+1){
            if(tokens[i]=="checkpoints:"){
              int account = std::stoi(tokens[i+1]);
              while(account-- >0){
                int j = 2;
                int layer = std::stoi(tokens[i+j]);
                chekpoints[layer] = true;
                if (generator->id == 0) {
                  std::cout << layer << ", ";
                }
                j++;
              }
                
            }else if(tokens[i]=="checkpoint_initiates:"){
                if (generator->id == 0) {
                  std::cout << std::endl;
                  std::cout << "layers initiating fwd_in_bckwd are: ";
                }
                int account = std::stoi(tokens[i+1]);
                while(account-- >0){
                  int j = 2;
                  int layer = std::stoi(tokens[i+j]);
                  need_checkpoint_initiation[layer] = true;
                  if (generator->id == 0) {
                    std::cout << layer << ", ";
                  }
                  j++;
                }
                if (generator->id == 0) {
                  std::cout << std::endl;
                }
              }
            }
          }
      }else if(parallelismPolicy == ParallelismPolicy::DLRM ||
                parallelismPolicy == ParallelismPolicy::DLRMEnhanced){
                  for (size_t i = 1; i < tokens.size(); i = i+1){
                    if(tokens[i]=="DLRM_LAST_BOTTOM_LAYER:"){
                      DLRM_LAST_BOTTOM_LAYER = std::stoi(tokens[i+1]);
                    }
                  }
                if (generator->id == 0) {
                  std::cout
                  << "****************** info: DLRM workload last bottom layer is: "
                  << DLRM_LAST_BOTTOM_LAYER << std::endl;
                }
        }else if (parallelismPolicy == ParallelismPolicy::None) {
          #ifndef PHY_MTP
          std::cerr << "######### Exiting because unable to decode the workload "
                 "parallelization strategy #########"
                  << std::endl;
          inFile.close();
          exit(1);
          #else
          parallelismPolicy = ParallelismPolicy::TransformerFwdInBckwd;
          #endif
  }
  std::map<std::string, std::vector<bool>> general_involved_dimensions =
      decode_involved_dimensions(parallelismPolicy, model_parallel_npu_group);
  pp_commsize = 0;
  for (size_t i = 1; i < tokens.size(); i = i+1){
    if(tokens[i]=="pp_comm"||tokens[i]=="pp_comm:"){
      // pp_comm can exceed INT_MAX for large batches; keep the full 32-bit range.
      pp_commsize = static_cast<uint32_t>(std::stoull(tokens[i+1]));
    }
  }
  if (generator->id == 0) {
      std::cout <<"pp_commize:"<< pp_commsize << std::endl;
  }
  if(generator->id == 0){
    if (model_parallel_npu_group == 0 || expert_parallel_npu_group == 0 || pipeline_model_parallelism == 0 
        || vpp==0 || GA == 0 || all_gpus == 0 ||(pipeline_model_parallelism !=1 && pp_commsize ==0)||(pipeline_model_parallelism == 1 && pp_commsize !=0)){
          std::cerr << "*****Warining: Input workload format mismatch. It may cause simulation error. Pleased use the latest AICB to generate.*****" << std::endl;
      }
  }        
  run_type = tokens[0];
  std::string secondline;
  std::getline(inFile,secondline);

  int lines;
  // std::cout << "Second line content: '" << secondline << "'" << std::endl;
  lines = std::stoi(secondline);


  SIZE = lines;
  layers = new Layer*[SIZE];
  for (int i = 0; i < lines; i++) {
    std::string id;
    inFile >> id;
    int depen;
    inFile >> depen;
    layer_weight_ids.push_back(depen);

    Tick fp_compute_time;
    inFile >> fp_compute_time;
    std::string fp_comm_type_s;
    inFile >> fp_comm_type_s;
    uint64_t fp_comm_size;
    inFile >> fp_comm_size;

    Tick ig_compute_time;
    inFile >> ig_compute_time;
    std::string ig_comm_type_s;
    inFile >> ig_comm_type_s;
    uint64_t ig_comm_size;
    inFile >> ig_comm_size;

    Tick wg_compute_time;
    inFile >> wg_compute_time;
    std::string wg_comm_type_s;
    inFile >> wg_comm_type_s;
    uint64_t wg_comm_size;
    inFile >> wg_comm_size;
    Tick wg_update_time;
    inFile >> wg_update_time;

    ParallelismPolicy specific_policy = ParallelismPolicy::None;
    std::map<std::string, std::vector<bool>> selected_involved_dimensions;
    ComType fp_type = ComType::None;
    ComType ig_type = ComType::None;
    ComType wg_type = ComType::None;
    MockNccl::GroupType fp_group_type = MockNccl::GroupType::NONE;
    MockNccl::GroupType ig_group_type = MockNccl::GroupType::NONE;
    MockNccl::GroupType wg_group_type = MockNccl::GroupType::NONE;
    if (wg_comm_type_s.substr(0,9) == "ALLREDUCE") {
      wg_type = ComType::All_Reduce;
      if(wg_comm_type_s == "ALLREDUCE"){
        wg_group_type = MockNccl::GroupType::DP;
      } else if(wg_comm_type_s == "ALLREDUCE_EP"){
        wg_group_type = MockNccl::GroupType::EP;
      } else if(wg_comm_type_s == "ALLREDUCE_DP_EP"){
        wg_group_type = MockNccl::GroupType::DP_EP;
      } else{
        wg_group_type = MockNccl::GroupType::NONE;
      }
    } else if (wg_comm_type_s.substr(0,8) == "ALLTOALL") {
      wg_type = ComType::All_to_All;
      if(wg_comm_type_s == "ALLTOALL"){
        wg_group_type = MockNccl::GroupType::DP;
      } else if(wg_comm_type_s == "ALLTOALL_EP" ||
                wg_comm_type_s == "ALLTOALLV_EP"){
        wg_group_type = MockNccl::GroupType::EP;
      } else if(wg_comm_type_s == "ALLTOALL_DP_EP"){
        wg_group_type = MockNccl::GroupType::DP_EP;
      } else{
        wg_group_type = MockNccl::GroupType::NONE;
      }
    } else if (wg_comm_type_s.substr(0,17) == "ALLREDUCEALLTOALL") {
      wg_type = ComType::All_Reduce_All_to_All;
      if(wg_comm_type_s == "ALLREDUCEALLTOALL"){
        wg_group_type = MockNccl::GroupType::DP;
      } else if(wg_comm_type_s == "ALLREDUCEALLTOALL_EP"){
        wg_group_type = MockNccl::GroupType::EP;
      } else if(wg_comm_type_s == "ALLREDUCEALLTOALL_DP_EP"){
        wg_group_type = MockNccl::GroupType::DP_EP;
      } else{
        wg_group_type = MockNccl::GroupType::NONE;
      }
    } else if (wg_comm_type_s.substr(0,9) == "ALLGATHER") {
      wg_type = ComType::All_Gather;
      if(wg_comm_type_s == "ALLGATHER"){
        wg_group_type = MockNccl::GroupType::DP;
      } else if(wg_comm_type_s == "ALLGATHER_EP"){
        wg_group_type = MockNccl::GroupType::EP;
      } else if(wg_comm_type_s == "ALLGATHER_DP_EP"){
        wg_group_type = MockNccl::GroupType::DP_EP;
      } else{
        wg_group_type = MockNccl::GroupType::NONE;
      }
    } else if (wg_comm_type_s.substr(0,13) == "REDUCESCATTER") {
      wg_type = ComType::Reduce_Scatter;
      if(wg_comm_type_s == "REDUCESCATTER"){
        wg_group_type = MockNccl::GroupType::DP;
      } else if(wg_comm_type_s == "REDUCESCATTER_EP"){
        wg_group_type = MockNccl::GroupType::EP;
      } else if(wg_comm_type_s == "REDUCESCATTER_DP_EP"){
        wg_group_type = MockNccl::GroupType::DP_EP;
      } else{
        wg_group_type = MockNccl::GroupType::NONE;
      }
    }

    // generate flow model

    if (ig_comm_type_s.substr(0,9) == "ALLREDUCE") {
      ig_type = ComType::All_Reduce;
      if(ig_comm_type_s == "ALLREDUCE"){
        ig_group_type = MockNccl::GroupType::TP;
      } else if(ig_comm_type_s == "ALLREDUCE_EP"){
        ig_group_type = MockNccl::GroupType::EP;
      } else if(ig_comm_type_s == "ALLREDUCE_DP_EP"){
        ig_group_type = MockNccl::GroupType::DP_EP;
      } else{
        ig_group_type = MockNccl::GroupType::NONE;
      }
    } else if (ig_comm_type_s.substr(0,8) == "ALLTOALL") {
      ig_type = ComType::All_to_All;
      if(ig_comm_type_s == "ALLTOALL"){
        ig_group_type = MockNccl::GroupType::TP;
      } else if(ig_comm_type_s == "ALLTOALL_EP" ||
                ig_comm_type_s == "ALLTOALLV_EP"){
        ig_group_type = MockNccl::GroupType::EP;
      } else if(ig_comm_type_s == "ALLTOALL_DP_EP"){
        ig_group_type = MockNccl::GroupType::DP_EP;
      } else{
        ig_group_type = MockNccl::GroupType::NONE;
      }
    } else if (ig_comm_type_s.substr(0,17) == "ALLREDUCEALLTOALL") {
      ig_type = ComType::All_Reduce_All_to_All;
      if(ig_comm_type_s == "ALLREDUCEALLTOALL"){
        ig_group_type = MockNccl::GroupType::TP;
      } else if(ig_comm_type_s == "ALLREDUCEALLTOALL_EP"){
        ig_group_type = MockNccl::GroupType::EP;
      } else if(ig_comm_type_s == "ALLREDUCEALLTOALL_DP_EP"){
        ig_group_type = MockNccl::GroupType::DP_EP;
      } else{
        ig_group_type = MockNccl::GroupType::NONE;
      }
    } else if (ig_comm_type_s.substr(0,9) == "ALLGATHER") {
      ig_type = ComType::All_Gather;
      if(ig_comm_type_s == "ALLGATHER"){
        ig_group_type = MockNccl::GroupType::TP;
      } else if(ig_comm_type_s == "ALLGATHER_EP"){
        ig_group_type = MockNccl::GroupType::EP;
      } else if(ig_comm_type_s == "ALLGATHER_DP_EP"){
        ig_group_type = MockNccl::GroupType::DP_EP;
      } else{
        ig_group_type = MockNccl::GroupType::NONE;
      }
    } else if (ig_comm_type_s.substr(0,13) == "REDUCESCATTER") {
      ig_type = ComType::Reduce_Scatter;
      if(ig_comm_type_s == "REDUCESCATTER"){
        ig_group_type = MockNccl::GroupType::TP;
      } else if(ig_comm_type_s == "REDUCESCATTER_EP"){
        ig_group_type = MockNccl::GroupType::EP;
      } else if(ig_comm_type_s == "REDUCESCATTER_DP_EP"){
        ig_group_type = MockNccl::GroupType::DP_EP;
      } else{
        ig_group_type = MockNccl::GroupType::NONE;
      }
    }

    if (fp_comm_type_s.substr(0,9) == "ALLREDUCE") {
      fp_type = ComType::All_Reduce;
      if(fp_comm_type_s == "ALLREDUCE"){
        fp_group_type = MockNccl::GroupType::TP;
      } else if(fp_comm_type_s == "ALLREDUCE_EP"){
        fp_group_type = MockNccl::GroupType::EP;
      } else if(fp_comm_type_s == "ALLREDUCE_DP_EP"){
        fp_group_type = MockNccl::GroupType::DP_EP;
      } else{
        fp_group_type = MockNccl::GroupType::NONE;
      }
    } else if (fp_comm_type_s.substr(0,8) == "ALLTOALL") {
      fp_type = ComType::All_to_All;
      if(fp_comm_type_s == "ALLTOALL"){
        fp_group_type = MockNccl::GroupType::TP;
      } else if(fp_comm_type_s == "ALLTOALL_EP" ||
                fp_comm_type_s == "ALLTOALLV_EP"){
        fp_group_type = MockNccl::GroupType::EP;
      } else if(fp_comm_type_s == "ALLTOALL_DP_EP"){
        fp_group_type = MockNccl::GroupType::DP_EP;
      } else{
        fp_group_type = MockNccl::GroupType::NONE;
      }
    } else if (fp_comm_type_s.substr(0,17) == "ALLREDUCEALLTOALL") {
      fp_type = ComType::All_Reduce_All_to_All;
      if(fp_comm_type_s == "ALLREDUCEALLTOALL"){
        fp_group_type = MockNccl::GroupType::TP;
      } else if(fp_comm_type_s == "ALLREDUCEALLTOALL_EP"){
        fp_group_type = MockNccl::GroupType::EP;
      } else if(fp_comm_type_s == "ALLREDUCEALLTOALL_DP_EP"){
        fp_group_type = MockNccl::GroupType::DP_EP;
      } else{
        fp_group_type = MockNccl::GroupType::NONE;
      }
    } else if (fp_comm_type_s.substr(0,9) == "ALLGATHER") {
      fp_type = ComType::All_Gather;
      if(fp_comm_type_s == "ALLGATHER"){
        fp_group_type = MockNccl::GroupType::TP;
      } else if(fp_comm_type_s == "ALLGATHER_EP"){
        fp_group_type = MockNccl::GroupType::EP;
      } else if(fp_comm_type_s == "ALLGATHER_DP_EP"){
        fp_group_type = MockNccl::GroupType::DP_EP;
      } else{
        fp_group_type = MockNccl::GroupType::NONE;
      }
    } else if (fp_comm_type_s.substr(0,13) == "REDUCESCATTER") {
      fp_type = ComType::Reduce_Scatter;
      if(fp_comm_type_s == "REDUCESCATTER"){
        fp_group_type = MockNccl::GroupType::TP;
      } else if(fp_comm_type_s == "REDUCESCATTER_EP"){
        fp_group_type = MockNccl::GroupType::EP;
      } else if(fp_comm_type_s == "REDUCESCATTER_DP_EP"){
        fp_group_type = MockNccl::GroupType::DP_EP;
      } else{
        fp_group_type = MockNccl::GroupType::NONE;
      }
    }
    if (generator->id == 0) {
      std::cout << "id: " << id << " , depen: " << depen
                << " , wg_comp_time: " << wg_compute_time << std::endl;
    }
    if (parallelismPolicy == ParallelismPolicy::HybridCustomized) {
      std::string specific_parallelsim;
      inFile >> specific_parallelsim;
      specific_policy = decode_parallelsim(specific_parallelsim);
    }
    if ((parallelismPolicy == ParallelismPolicy::DLRM ||
         parallelismPolicy == ParallelismPolicy::DLRMEnhanced) &&
        i == 0) {
      specific_policy = ParallelismPolicy::All;
    }
    if (specific_policy != ParallelismPolicy::None) {
      selected_involved_dimensions =
          decode_involved_dimensions(specific_policy, model_parallel_npu_group);
    } else {
      selected_involved_dimensions = general_involved_dimensions;
    }
    Layer* l = new Layer(
        id,
        i,
        generator,
        this,
        fp_compute_time * generator->compute_scale,
        fp_type,
        fp_group_type,
        fp_comm_size * generator->comm_scale,
        selected_involved_dimensions["fwd"],
        ig_compute_time * generator->compute_scale,
        ig_type,
        ig_group_type,
        ig_comm_size * generator->comm_scale,
        selected_involved_dimensions["ig"],
        wg_compute_time * generator->compute_scale,
        wg_type,
        wg_group_type,
        wg_comm_size * generator->comm_scale,
        selected_involved_dimensions["wg"],
        wg_update_time,
        specific_policy);
    if (chekpoints.find(i) != chekpoints.end()) {
      l->is_checkpoint = true;
    }
    if (need_checkpoint_initiation.find(i) !=
        need_checkpoint_initiation.end()) {
      l->needs_fwd_in_bckwd_initiation = true;
    }
    layers[i] = l;
  }
  if (generator->id == 0) {
    std::cout << "type: " << run_type << " ,num passes: " << TOTAL_PASS
              << " ,lines: " << lines
              << " compute scale: " << generator->compute_scale
              << " ,comm scale: " << generator->comm_scale << std::endl;
  }
  if (!moe_comm_profile_path.empty()) {
    std::string profile_error;
    if (!Layer::LoadMoECommProfile(moe_comm_profile_path, &profile_error)) {
      std::cerr << profile_error << std::endl;
      exit(1);
    }
  }
  const int world_size =
      all_gpus > 0 ? all_gpus
                   : (generator->all_gpus.empty() ? 1
                                                  : generator->all_gpus[0]);
  ep_send_bytes.assign(SIZE * 2, std::vector<uint64_t>(world_size, 0));
  ep_recv_bytes.assign(SIZE * 2, std::vector<uint64_t>(world_size, 0));
  ep_bwd_send_bytes.assign(SIZE * 2, std::vector<uint64_t>(world_size, 0));
  ep_bwd_recv_bytes.assign(SIZE * 2, std::vector<uint64_t>(world_size, 0));
  loadRankComputeOverrides();
  const bool serving_env = std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") != nullptr;
  if (!ep_matrix_dir.empty() && expert_parallel_npu_group > 1 &&
      (generator->id < world_size || serving_env)) {
    const int file_rank = (all_gpus > 0 && generator->id >= all_gpus &&
                           std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") != nullptr)
                              ? (generator->id % all_gpus)
                              : generator->id;
    std::ostringstream ep_path;
    ep_path << ep_matrix_dir << "/rank_" << file_rank << ".csv";
    std::ifstream ep_input(ep_path.str().c_str());
    if (!ep_input.good()) {
      std::cerr << "Unable to open EP matrix: " << ep_path.str() << std::endl;
      exit(1);
    }
    std::string ep_line;
    while (std::getline(ep_input, ep_line)) {
      if (ep_line.empty() || ep_line[0] == '#') {
        continue;
      }
      std::stringstream ep_stream(ep_line);
      std::string layer_field;
      std::string op_field;
      std::string peer_field;
      std::string send_field;
      std::string recv_field;
      std::getline(ep_stream, layer_field, ',');
      std::getline(ep_stream, op_field, ',');
      std::getline(ep_stream, peer_field, ',');
      std::getline(ep_stream, send_field, ',');
      std::getline(ep_stream, recv_field, ',');
      const int matrix_layer = std::stoi(layer_field);
      const int matrix_op = std::stoi(op_field);
      const int matrix_peer = std::stoi(peer_field);
      const int matrix_index = matrix_layer * 2 + matrix_op;
      if (matrix_index < 0 || matrix_index >= SIZE * 2 ||
          matrix_peer < 0 || matrix_peer >= world_size) {
        continue;
      }
      ep_send_bytes[matrix_index][matrix_peer] =
          std::strtoull(send_field.c_str(), nullptr, 10);
      ep_recv_bytes[matrix_index][matrix_peer] =
          std::strtoull(recv_field.c_str(), nullptr, 10);
    }
    ep_p2p_enabled = true;
  }
  if (!ep_matrix_bwd_dir.empty() && expert_parallel_npu_group > 1 &&
      generator->id < world_size) {
    std::ostringstream ep_path;
    ep_path << ep_matrix_bwd_dir << "/rank_" << generator->id << ".csv";
    std::ifstream ep_input(ep_path.str().c_str());
    if (!ep_input.good()) {
      std::cerr << "Unable to open backward EP matrix: " << ep_path.str()
                << std::endl;
      exit(1);
    }
    std::string ep_line;
    while (std::getline(ep_input, ep_line)) {
      if (ep_line.empty() || ep_line[0] == '#') {
        continue;
      }
      std::stringstream ep_stream(ep_line);
      std::string layer_field, op_field, peer_field, send_field, recv_field;
      std::getline(ep_stream, layer_field, ',');
      std::getline(ep_stream, op_field, ',');
      std::getline(ep_stream, peer_field, ',');
      std::getline(ep_stream, send_field, ',');
      std::getline(ep_stream, recv_field, ',');
      const int matrix_layer = std::stoi(layer_field);
      const int matrix_op = std::stoi(op_field);
      const int matrix_peer = std::stoi(peer_field);
      const int matrix_index = matrix_layer * 2 + matrix_op;
      if (matrix_index < 0 || matrix_index >= SIZE * 2 ||
          matrix_peer < 0 || matrix_peer >= world_size) {
        continue;
      }
      ep_bwd_send_bytes[matrix_index][matrix_peer] =
          std::strtoull(send_field.c_str(), nullptr, 10);
      ep_bwd_recv_bytes[matrix_index][matrix_peer] =
          std::strtoull(recv_field.c_str(), nullptr, 10);
    }
    ep_p2p_enabled = true;
  }
  if (moe_workload_version >= 2 && ep_p2p_enabled &&
      UserParam::getInstance()->mode == ModeType::ANALYTICAL) {
    std::cerr << "ALLTOALLV_EP is not supported by the Analytical backend"
              << std::endl;
    exit(1);
  }
  if (!dataflow_dir.empty() && (generator->id < world_size || serving_env)) {
    std::string dataflow_error;
    const int df_rank = (all_gpus > 0 && generator->id >= all_gpus && serving_env)
                            ? (generator->id % all_gpus)
                            : generator->id;
    if (!dataflow.Load(dataflow_dir, df_rank, &dataflow_error)) {
      std::cerr << "[dataflow] " << dataflow_error << std::endl;
      exit(1);
    }
    dataflow_enabled = true;
    const uint32_t total_ranks = std::max<uint32_t>(
        static_cast<uint32_t>(world_size),
        generator->all_gpus.empty() ? 1u : static_cast<uint32_t>(generator->all_gpus[0]));
    const bool ns3 =
#ifdef PHY_RDMA
        false;
#else
        UserParam::getInstance()->mode != ModeType::ANALYTICAL;
#endif
    Memory::MemoryRouter::Instance().Configure(total_ranks, ns3);
    if (!serving) {
      Memory::MemoryRouter::Instance().RegisterManifest(
          static_cast<uint32_t>(generator->id), &dataflow, TOTAL_PASS, generator,
          std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") != nullptr);
    }
  }
  inFile.close();
  return true;
}
bool Workload::supportsServingTemplate(uint32_t prompt, uint32_t decode) const {
  if (!initialized || !dataflow_enabled || !usesLocalPd() || usesPdHandoff() ||
      moe_graph_enabled || all_gpus < 1 ||
      (decode > 0 && decode != static_cast<uint32_t>(pd_local_steps))) return false;
  if (prompt > 0) {
    for (const auto& tensor : dataflow.tensors()) {
      if (tensor.id.compare(0, 3, "kv.") == 0 && tensor.bytes_per_pass) {
        if (tensor.bytes != uint64_t{prompt} * tensor.bytes_per_pass) return false;
      }
    }
  }
  return true;
}

std::map<std::string, uint64_t> Workload::servingTensorSizes(
    uint32_t input_toks, uint32_t output_toks) const {
  std::map<std::string, uint64_t> result;
  for (const auto& tensor : dataflow.tensors()) {
    auto key = tensor.id;
    uint64_t bytes = tensor.bytes;
    if (key.compare(0, 3, "kv.") == 0) {
      if (key.rfind(".read") == key.size() - 5) {
        key.resize(key.size() - 5);
        const uint64_t template_kv =
            bytes + tensor.bytes_per_pass * (1 + uint64_t{static_cast<uint32_t>(TOTAL_PASS)});
        if (input_toks > 0 && output_toks > 0 && tensor.bytes_per_pass > 0) {
          bytes = std::max(
              template_kv,
              tensor.bytes_per_pass * (uint64_t{input_toks} + uint64_t{output_toks} + 1));
        } else {
          bytes = template_kv;
        }
      } else if (key.rfind(".write") == key.size() - 6) {
        key.resize(key.size() - 6);
      }
      if (key.size() >= 8 && key.compare(key.size() - 8, 8, ".prefill") == 0) {
        key.resize(key.size() - 8);
      }
    } else if (tensor.lifetime == Dataflow::Lifetime::Persistent) {
      continue;
    }
    if (bytes) result[key] = std::max(result[key], bytes);
  }
  return result;
}

void Workload::fire() {
  const int group_base = serving ? serving->group_rank_base : 0;
  const int local_id = generator->id - group_base;
  if (all_gpus > 0 && (local_id < 0 || local_id >= all_gpus)) {
    return;
  }
  if (serving && serving->batch_mode) {
    TOTAL_PASS = 1;
    if (!serving->is_prefill_batch && pd_decode_offset > 0) {
      stage_begin += pd_decode_offset;
      stage_end += pd_decode_offset;
      index = stage_begin;
      pp_comm_bytes = pd_decode_pp_bytes / tp_size;
    }
    if (serving->batch_scaling.mode != Memory::BatchScaling::Mode::Legacy &&
        serving->batch_scaling.token_scale != 1.0) {
      const double ts = serving->batch_scaling.token_scale;
      if (pp_comm_bytes > 0) {
        pp_comm_bytes = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::llround(pp_comm_bytes * ts)));
      }
      for (int i = stage_begin; i < stage_end && i < SIZE; ++i) {
        if (layers[i] && layers[i]->fwd_pass_comm_size > 0) {
          layers[i]->fwd_pass_comm_size = std::max<uint64_t>(
              1, static_cast<uint64_t>(std::llround(layers[i]->fwd_pass_comm_size * ts)));
        }
      }
    }
  }
  if (DataflowTrace::Enabled()) {
    if (!dataflow_enabled || !Memory::MemoryRouter::Instance().detailed() ||
        parallelismPolicy != ParallelismPolicy::DistributedInference ||
        usesLocalPd() || usesPdHandoff() || moe_graph_enabled) {
      throw std::runtime_error(
          "Dataflow event traces require detailed layer-based distributed inference");
    }
    const Tick now = Sys::boostedTick();
    DataflowTrace::Record("rank_start", generator->id, {-1, -1}, now, now, 0, "");
  }
  if (parallelismPolicy == ParallelismPolicy::DistributedInference) {
    if (stage_begin >= stage_end) {
      return;
    }
    index = stage_begin;
    delay_loaded = false;
    collective_issued = false;
    InferenceMetrics::Instance().Record("arrival", pass_counter, index,
                                        generator->id);
  }
  call(EventType::General, NULL);
}
} // namespace AstraSim
