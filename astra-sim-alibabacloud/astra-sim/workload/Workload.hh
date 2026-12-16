/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __WORKLOAD_HH__
#define __WORKLOAD_HH__

#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <functional>
#include <optional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include "astra-sim/system/Callable.hh"
#include "astra-sim/system/memory/MemoryRouter.hh"

namespace AstraSim {
class Workload;
class Sys;
class Callable;
class Layer;
class CSVWriter;
class InferenceP2PStream;
namespace Moe {
class Scheduler;
}
} // namespace AstraSim

#include "astra-sim/system/AstraSimDataAPI.hh"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/workload/DataflowManifest.hh"

namespace AstraSim {
enum class ParallelismPolicy {
  MicroBenchmark,
  Data,
  Transformer,
  TransformerFwdInBckwd,
  DLRM,
  DLRMEnhanced,
  Model,
  HybridDataModel,
  HybridModelData,
  HybridCustomized,
  DistributedInference,
  All,
  None
};

// One barrier set per execution across ranks. The same rank can participate
// in different sets when more than one workload is active on its Sys.
struct DataflowRankBarriers {
  std::mutex mutex;
  std::vector<Workload*> pd_ready_receivers;
  std::vector<Workload*> pd_local_completed;
  std::vector<Workload*> pp_pass_completed;
};

class Workload : Callable {
 public:
  enum class LoopState {
    Forward_Pass,
    Weight_Gradient,
    Input_Gradient,
    Wait_For_Sim_Finish,
    Forward_In_BackPass
  };
  enum class EpPhase {
    Forward = 0,
    InputGradient = 1
  };
  ~Workload();
  Layer** layers;
  int SIZE;
  Sys* generator;
  std::string run_type;
  Tick counter;
  int index;
  LoopState current_state;
  bool delay_loaded;
  bool seprate_log;
  bool checkpoint_initiated;
  bool collective_issued;
  bool initialized;
  bool hbf_enabled;
  bool dataflow_enabled;
  std::string dataflow_dir;
  Dataflow::Manifest dataflow;
  std::string moe_graph_dir;
  bool moe_graph_enabled;
  bool moe_graph_started;
  Moe::Scheduler* moe_graph_scheduler;
  Moe::Scheduler* pd_decode_scheduler = nullptr;
  std::string pd_decode_graph_dir;
  Moe::Scheduler* makeMoeScheduler(const std::string& directory, int op_offset);
  std::set<int> dataflow_ready_ops;
  std::set<int> dataflow_prefetched_ops;
  int dataflow_pending_op;
  int dataflow_pass_counter;
  int hbf_pending_layer;
  int hbf_pass_counter;
  std::set<int> hbf_ready_layers;
  std::set<int> hbf_prefetched_layers;
  int stage_begin;
  int stage_end;
  int tp_size;
  int pp_size;
  int pp_stage;
  int tp_rank;
  uint64_t pp_comm_bytes;
  bool pp_recv_issued;
  bool pp_recv_done;
  bool pp_send_issued;
  bool pp_send_done;
  uint64_t pd_kv_bytes = 0;
  int pd_local_steps = 0;
  int pd_split_graph_steps = 0;
  int pd_graph_step = 0;
  int pd_split_decode_steps = 0;
  bool pd_graph_finished = false;
  int pd_decode_offset = 0;
  uint64_t pd_decode_pp_bytes = 0;
  std::vector<std::vector<Tick>> pd_decode_compute;
  Tick pd_send_ready = 0;
  Tick pd_recv_ready = 0;
  bool pd_waiting_for_group = false;
  std::vector<int> stage_sizes;
  std::shared_ptr<DataflowRankBarriers> rank_barriers;
  bool ep_p2p_enabled;
  bool dataflow_trace_active = false;
  bool dataflow_trace_finished = false;
  Tick dataflow_trace_op_start = 0;
  Tick dataflow_trace_compute_start = 0;
  Tick dataflow_trace_comm_start = 0;
  std::string ep_matrix_dir;
  std::string ep_matrix_bwd_dir;
  std::string rank_compute_dir;
  std::string moe_comm_profile_path;
  int moe_workload_version;
  bool exact_small_comm;
  std::vector<std::vector<uint64_t> > ep_send_bytes;
  std::vector<std::vector<uint64_t> > ep_recv_bytes;
  std::vector<std::vector<uint64_t> > ep_bwd_send_bytes;
  std::vector<std::vector<uint64_t> > ep_bwd_recv_bytes;
  int ep_outstanding;
  int ep_send_outstanding;
  int ep_recv_outstanding;
  int ep_active_layer;
  int ep_active_phase;
  int ep_peer_cursor;
  int ep_current_op;
  // Tick at which the current EP all-to-all was issued; used to charge the
  // exposed (non-overlapped) wait to the issuing layer so that Expose_EP_comm
  // stops reading 0 for MoE runs.
  Tick ep_issue_tick;
  // v2 EP flow tags issued during the current pass. A tag names the source of
  // the flow, so identity is (tag, role, peer); the pass index is folded into
  // the tag modulo the encoding width, so the set is cleared per pass and any
  // duplicate identity is a hard error.
  std::set<std::tuple<int, int, int> > ep_tags;
  int ep_tag_pass;
  InferenceP2PStream* p2p_stream;
  int TOTAL_PASS;
  int DLRM_LAST_BOTTOM_LAYER;
  int pass_counter;
  int pending_collectives;
  int model_parallel_npu_group;   // TP Size
  int expert_parallel_npu_group;  //Ep Size
  int pipeline_model_parallelism; //PP Size
  int GA;                         //Ga_Size
  int all_gpus;
  int vpp;
  uint32_t pp_commsize;
  ParallelismPolicy parallelismPolicy;
  Tick waiting_for_comm;
  struct ServingExecution {
    uint64_t request_id;
    uint32_t context_slot = 0;
    int group_rank_base = 0;
    bool batch_mode = false;
    bool is_prefill_batch = true;
    double compute_scale = 1.0;
    Memory::BatchScaling batch_scaling;
    std::function<void(Tick, std::function<void()>)> compute;
    std::function<void(int)> pass_complete;
    std::function<void()> finish;
  };
  bool supportsServingTemplate(uint32_t prompt, uint32_t decode) const;
  std::map<std::string, uint64_t> servingTensorSizes(
      uint32_t input_toks = 0, uint32_t output_toks = 0) const;
  std::optional<ServingExecution> serving;
  bool serving_compute_pending = false;
  bool serving_waiting_for_drain = false;
  Workload(
      std::string run_name,
      Sys* generator,
      std::string name,
      int TOTAL_PASS,
      int total_rows,
      int stat_row,
      std::string path,
      bool seprate_log, std::shared_ptr<DataflowRankBarriers> barriers = {},
      std::optional<ServingExecution> execution = std::nullopt);
  ParallelismPolicy decode_parallelsim(std::string parallelism);
  void call(EventType event, CallData* data);
  void iterate_micro_benchmark();
  void iterate_data_parallel();
  void iterate_hybrid_parallel_Transformer();
  void iterate_hybrid_parallel_Transformer_fwd_in_bckwd();
  void iterate_hybrid_parallel_DLRM();
  void iterate_hybrid_parallel_data_model();
  void iterate_hybrid_parallel_model_data();
  void iterate_hybrid_parallel_customized();
  void iterate_model_parallel();
  void iterate_distributed_inference();
  bool ensureCurrentLayerWeights();
  bool ensureOpInputsReady(int op_index);
  int weightLayerId(int layer_index) const;
  void prefetchNextLayerWeights();
  void releaseCurrentLayerWeights();
  void onP2PComplete(bool is_send, int tag);
  bool usesPdHandoff() const { return pd_kv_bytes != 0; }
  bool usesLocalPd() const { return pd_local_steps > 0; }
  bool finishLocalPdStep();
  void onMoeGraphComplete();
  bool ensurePipelineInput();
  bool finishPipelineStage();
  void issueEpAllToAll(int layer_index, int op,
                       EpPhase phase = EpPhase::Forward);
  void maybeFinishEpAllToAll();
  void loadRankComputeOverrides();
  void issueP2P(bool is_send, int peer, int tag, uint64_t bytes,
                int algorithm = -1, int protocol = -1,
                int channel_id = -1, int chunk_id = -1,
                int64_t start_latency_ns = -1);
  void configureStageLayout();
  bool initialize_workload(std::string name);
  void initialize_stat_files();
  std::map<std::string, std::vector<bool>> decode_involved_dimensions(
      ParallelismPolicy policy,
      int model_parallel_npu_group);
  void fire();
  void report();
  void check_for_sim_end();
  static int get_layer_numbers(std::string workload_input);
  CSVWriter* detailed;
  CSVWriter* end_to_end;
  CSVWriter* dimension_utilization;
  std::string path;
  std::string run_name;
  int stat_row;
  int total_rows;
  std::vector<int> layer_weight_ids;
  bool registered_for_finished_streams;
};
} // namespace AstraSim
#endif
