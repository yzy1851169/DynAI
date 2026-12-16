#include "astra-sim/system/memory/MemoryRouter.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include "astra-sim/system/memory/HbmCalibratedModel.hh"
#include "astra-sim/system/memory/HbmController.hh"

#include "astra-sim/system/Callable.hh"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/system/hbf/NodeHBFPool.hh"
#include "astra-sim/system/memory/PrefetchScheduler.hh"
#include "astra-sim/workload/DataflowManifest.hh"
#include "astra-sim/workload/DataflowTrace.hh"

namespace AstraSim {
namespace Memory {
namespace {

class RouterCompletionEvent : public Callable {
 public:
  explicit RouterCompletionEvent(const std::function<void()>& callback)
      : callback_(callback) {}

  void call(EventType type, CallData* data) {
    (void)type;
    (void)data;
    callback_();
    delete this;
  }

 private:
  std::function<void()> callback_;
};

bool EnvFlag(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return false;
  }
  const std::string text(value);
  return !text.empty() && text != "0";
}

// Same parsing as EnvFlag but absent means on. Used by switches whose default
// is the physically correct behaviour and which only exist to A/B it away.
bool EnvFlagDefaultOn(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return true;
  }
  const std::string text(value);
  return !text.empty() && text != "0";
}

bool ParseWeightTensorId(const std::string& id, uint64_t* layer,
                         uint64_t* block_id) {
  if (id.size() < 6 || id.compare(0, 3, "w.l") != 0) {
    return false;
  }
  const size_t dot = id.find(".b", 3);
  if (dot == std::string::npos || dot == 3) {
    return false;
  }
  *layer = std::strtoull(id.substr(3, dot - 3).c_str(), nullptr, 10);
  *block_id = std::strtoull(id.substr(dot + 2).c_str(), nullptr, 10);
  return true;
}

std::string JoinFields(const std::vector<std::string>& fields) {
  std::string line;
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      line += ",";
    }
    line += fields[i];
  }
  return line;
}

std::string Uint(uint64_t value) {
  std::ostringstream stream;
  stream << value;
  return stream.str();
}

// Chunk tensors share their parent block's bytes and page range, but the HBM
// cache is keyed by block id alone, so each chunk needs a key of its own.
// Manifests number blocks far below this stride (a 94-layer MoE rank holds
// ~1600 blocks), so the composite key cannot collide with a real block.
const uint64_t kChunkKeyStride = 1ull << 16;
const uint64_t kChunkPageBytes = 4096;

// Page cadence of one chunk. Mirrors scripts/hbf/generate_dataflow.py
// `chunk_spans`: the block's pages are shared out evenly (the first
// pages % N chunks carry one extra page) and the last chunk takes whatever
// bytes remain in the final page.
HBF::WeightBlock MakeChunkBlock(const HBF::WeightBlock& parent,
                                const Dataflow::TensorSpec& tensor) {
  const uint64_t pages = (parent.bytes + kChunkPageBytes - 1) / kChunkPageBytes;
  uint64_t count = tensor.chunk_count == 0 ? 1 : tensor.chunk_count;
  if (count > pages) {
    count = pages;
  }
  if (tensor.chunk_index >= count) {
    throw std::runtime_error(
        "dataflow tensor " + tensor.id + " chunk index " +
        Uint(tensor.chunk_index) + " is outside the clamped chunk count " +
        Uint(count));
  }
  const uint64_t per_chunk_pages = pages / count;
  const uint64_t remainder = pages % count;
  const uint64_t index = tensor.chunk_index;
  const uint64_t page_offset =
      index * per_chunk_pages + std::min(index, remainder);
  const uint64_t chunk_pages = per_chunk_pages + (index < remainder ? 1 : 0);
  HBF::WeightBlock chunk = parent;
  chunk.block_id = parent.block_id * kChunkKeyStride + index;
  chunk.bytes = tensor.bytes;
  chunk.page_begin = parent.page_begin + page_offset;
  chunk.num_pages = chunk_pages;
  chunk.byte_offset = 0;
  return chunk;
}

const RouterCounters kEmptyCounters;

}  // namespace

struct DetailedHbmRank {
  struct Region { uint64_t address, bytes; };
  struct Weight {
    Region region;
    uint64_t payload;
    bool cached;
    bool prefetched;
    bool ready = false;
    unsigned readers = 0;
    Tick touched = 0;
    std::vector<std::function<void()>> waiting;
    Tick staging_acquired = 0;
    DataflowTrace::Context trace_owner;
  };

  DetailedHbmRank(HbmController::Config config, Sys* owner)
      : controller(config), burst(config.burst_bytes), sys(owner) {}

  HbmController controller;
  std::unique_ptr<HbmCalibratedModel> calibrated;
  uint32_t burst;
  Sys* sys;
  Tick wake = HbmController::Idle;
  HbmController::Cycle next = HbmController::Idle;
  uint64_t pending = 0;
  std::function<void()> on_drained;
  std::vector<Tick> latency;
  uint64_t completed_bytes[2]{};
  uint64_t traffic_bytes[static_cast<size_t>(HbmTraffic::Count)][2]{};
  Tick last_read = 0, last_write = 0;
  Tick first_arrival = HbmController::Idle, last_completion = 0;
  std::vector<std::function<void()>> completed;
  struct TensorState {
    std::map<std::string, Region> tensors;
    std::map<std::string, uint64_t> kv_pending;
    std::map<std::string, std::vector<std::function<void()>>> kv_waiters;
    uint64_t pending = 0;
    std::function<void()> on_drained;
  };
  TensorState single_request;
  std::map<uint64_t, TensorState> requests;
  std::map<uint64_t, uint64_t> request_free;
  TensorState& Request(std::optional<uint64_t> id) {
    return id ? requests.at(*id) : single_request;
  }
  std::map<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>, Weight> weights;
  std::map<uint64_t, uint64_t> cache_free, staging_free;
  uint64_t staging_slot_bytes = 0;
  unsigned staging_in_use = 0, staging_peak = 0;
  uint64_t staging_waits = 0, inflight_merges = 0;
  std::deque<std::function<void()>> staging_waiters;
  // HBM-side lookahead: one entry per tensor id that the *next* op will read
  // from HBM (KV slice or HBM-resident weight). The read still consumes HBM
  // bandwidth; it just happens while the previous op computes, and the
  // consumer then skips its own read. `done` entries are hits, `waiters` mark
  // a lookahead that did not land in time.
  struct Lookahead {
    uint64_t bytes = 0;
    uint64_t address = 0;
    Tick ready = 0;   // completion tick, valid once done
    bool kv = false;
    bool done = false;
    std::vector<std::function<void()>> waiters;
  };
  std::map<std::string, Lookahead> lookahead;
  // One budget per class: a 35 MB weight entry must not fill the KV budget.
  uint64_t lookahead_bytes = 0;
  uint64_t lookahead_kv_used = 0;
  uint64_t lookahead_weight_used = 0;
  uint64_t lookahead_peak = 0;
  uint64_t lookahead_kv_limit = 0;
  uint64_t lookahead_weight_limit = 0;
  void ReleaseLookahead(std::map<std::string, Lookahead>::iterator it) {
    if (it->second.kv) {
      lookahead_kv_used -= it->second.bytes;
    } else {
      lookahead_weight_used -= it->second.bytes;
    }
    lookahead_bytes -= it->second.bytes;
    lookahead.erase(it);
  }
};

namespace {
uint64_t Aligned(uint64_t bytes, uint32_t burst) {
  if (bytes > UINT64_MAX - burst) throw std::overflow_error("HBM range too large");
  return (bytes + burst - 1) / burst * burst;
}

uint64_t AllocateRegion(std::map<uint64_t, uint64_t>& free, uint64_t bytes) {
  for (auto it = free.begin(); it != free.end(); ++it) {
    if (it->second < bytes) continue;
    const auto address = it->first;
    const auto remaining = it->second - bytes;
    free.erase(it);
    if (remaining) free.emplace(address + bytes, remaining);
    return address;
  }
  return HbmController::Idle;
}

void FreeRegion(std::map<uint64_t, uint64_t>& free, uint64_t address, uint64_t bytes) {
  auto next = free.lower_bound(address);
  if (next != free.end() && address + bytes == next->first) {
    bytes += next->second;
    next = free.erase(next);
  }
  if (next != free.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == address) {
      prev->second += bytes;
      return;
    }
  }
  free.emplace(address, bytes);
}

std::string KvKey(std::string id) {
  const auto dot = id.rfind('.');
  if (dot == std::string::npos) return id;
  const auto suffix = id.substr(dot);
  if (suffix == ".read" || suffix == ".write") id.resize(dot);
  const std::string prefill = ".prefill";
  if (id.size() >= prefill.size() &&
      id.compare(id.size() - prefill.size(), prefill.size(), prefill) == 0) {
    id.resize(id.size() - prefill.size());
  }
  return id;
}

HbmController::Config DetailedConfig(uint64_t capacity, double bandwidth,
                                    bool bank_row) {
  HbmController::Config config;
  config.bank_row = bank_row;
  config.capacity = capacity;
  const char* path = std::getenv("SIMAI_HBM_CONFIG");
  constexpr uint64_t stack_bytes = 16000000000ULL;
  if (capacity && capacity % stack_bytes == 0 && capacity / stack_bytes <= 6) {
    config.stacks = capacity / stack_bytes;
  }
  if (path && *path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error(std::string("cannot open HBM config: ") + path);
    std::map<std::string, uint64_t> values;
    std::string line;
    while (std::getline(input, line)) {
      std::istringstream fields(line.substr(0, line.find('#')));
      std::string key, value, extra;
      if (!(fields >> key)) continue;
      if (!(fields >> value) || (fields >> extra)) {
        throw std::runtime_error("HBM config expects one value for " + key);
      }
      if (key == "mapping") {
        config.mapping = value;
        continue;
      }
      if (value.find_first_not_of("0123456789") != std::string::npos ||
          !values.emplace(key, std::stoull(value)).second) {
        throw std::runtime_error("invalid or duplicate HBM config field " + key);
      }
    }
    auto set = [&values](const char* key, auto& field) {
      auto it = values.find(key);
      if (it == values.end()) return;
      using Type = std::remove_reference_t<decltype(field)>;
      if (it->second > std::numeric_limits<Type>::max()) {
        throw std::runtime_error(std::string("HBM config out of range: ") + key);
      }
      field = static_cast<Type>(it->second);
      values.erase(it);
    };
    set("stacks", config.stacks);
    set("channels", config.channels);
    set("pseudo_channels", config.pseudo_channels);
    set("groups", config.groups);
    set("banks_per_group", config.banks);
    set("columns", config.columns);
    set("burst_bytes", config.burst_bytes);
    set("queue_depth", config.depth);
    set("cycle_ps", config.cycle_ps);
    set("burst_cycles", config.burst);
    set("tRCDRD", config.rcd_read);
    set("tRCDWR", config.rcd_write);
    set("tRP", config.rp);
    set("tRAS", config.ras);
    set("tRC", config.rc);
    set("tRRDS", config.rrd_short);
    set("tRRDL", config.rrd_long);
    set("tFAW", config.faw);
    set("tCCDS", config.ccd_short);
    set("tCCDL", config.ccd_long);
    set("tRTP", config.rtp);
    set("tWR", config.wr);
    set("tWTRS", config.wtr_short);
    set("tWTRL", config.wtr_long);
    set("tRTW", config.rtw);
    set("RL", config.rl);
    set("WL", config.wl);
    set("tREFI", config.refi);
    set("tRFC", config.rfc);
    set("frfcfs", config.frfcfs);
    set("refresh", config.refresh);
    set("refresh_stagger", config.refresh_stagger);
    set("turnaround", config.turnaround);
    set("xor_shift", config.xor_shift);
    if (!values.empty()) throw std::runtime_error("unknown HBM field " + values.begin()->first);
  } else {
    if (!config.stacks || !(bandwidth > 0)) {
      throw std::runtime_error("HBM capacity requires SIMAI_HBM_CONFIG or explicit bandwidth mode");
    }
    const auto reference_cycle = config.cycle_ps;
    config.cycle_ps = static_cast<uint64_t>(std::ceil(
        config.stacks * config.channels * config.pseudo_channels *
        config.burst_bytes * 1e12L / (config.burst * static_cast<long double>(bandwidth))));
    const auto scale = [&](uint64_t& timing) {
      timing = (timing * reference_cycle + config.cycle_ps - 1) / config.cycle_ps;
    };
    for (auto* timing : {&config.rcd_read, &config.rcd_write, &config.rp,
                         &config.ras, &config.wr, &config.rtp, &config.rl,
                         &config.wl, &config.faw, &config.rfc, &config.rtw,
                         &config.wtr_short, &config.wtr_long}) {
      scale(*timing);
    }
    config.rc = config.ras + config.rp;
    config.refi = config.refi * reference_cycle / config.cycle_ps;
  }
  return config;
}
}  // namespace

void MemoryRouter::ConfigureDetailedRank(
    uint32_t rank, uint32_t passes, Sys* sys, bool request_scoped) {
  const auto& manifest = *manifests_[rank];
  const auto* tier = manifest.FindTier("hbm");
  const auto& manager = HBF::NodeHBFManager::Instance();
  const auto& params = manager.params();
  if (!tier || !(tier->bandwidth_Bps > 0)) {
    throw std::runtime_error("detailed Dataflow requires an HBM tier and bandwidth");
  }
  const auto capacity = params.hbm_capacity_bytes_per_gpu
      ? params.hbm_capacity_bytes_per_gpu : tier->capacity_bytes;
  if (tier->capacity_bytes > capacity ||
      (manager.enabled() && params.LedgerConfigured() &&
       tier->capacity_bytes != manager.hbm_ledger().budget_bytes)) {
    throw std::runtime_error("detailed Dataflow HBM capacity disagrees with the ledger");
  }
  const char* override = std::getenv("SIMAI_HBM_CONFIG");
  if ((!override || !*override) && sys->gpu_type != GPUType::H20) {
    throw std::runtime_error("this GPU needs SIMAI_HBM_CONFIG or explicit bandwidth mode");
  }
  auto config = DetailedConfig(capacity, tier->bandwidth_Bps, model_ == "bank_row");
  auto state = std::make_shared<DetailedHbmRank>(config, sys);
  if (model_ == "calibrated_bw") {
    const char* preset_env = std::getenv("SIMAI_HBM_PRESET");
    const std::string preset_name = preset_env && *preset_env ? preset_env : "default";
    const uint32_t total_pcs = config.stacks * config.channels * config.pseudo_channels;
    auto cal_cfg = HbmCalibratedModel::Preset(
        preset_name, tier->bandwidth_Bps, total_pcs, config.burst_bytes);
    auto override_double = [](const char* name, double& target) {
      if (const char* v = std::getenv(name); v && *v) target = std::atof(v);
    };
    override_double("SIMAI_HBM_EFF_READ", cal_cfg.eff_read);
    override_double("SIMAI_HBM_EFF_WRITE", cal_cfg.eff_write);
    override_double("SIMAI_HBM_EFF_RW", cal_cfg.eff_rw);
    override_double("SIMAI_HBM_BASE_LAT_READ_NS", cal_cfg.base_lat_read_ns);
    override_double("SIMAI_HBM_BASE_LAT_WRITE_NS", cal_cfg.base_lat_write_ns);
    if (const char* v = std::getenv("SIMAI_HBM_SMALL_REQ_PC_CAP"); v && *v) {
      cal_cfg.small_req_pc_cap = (std::string(v) != "0");
    }
    state->calibrated = std::make_unique<HbmCalibratedModel>(cal_cfg);
    if (DataflowTrace::Enabled()) {
      std::ostringstream detail;
      detail.precision(17);
      detail << "model=calibrated_bw,peak_Bps=" << cal_cfg.peak_Bps
             << ",total_pcs=" << cal_cfg.total_pcs
             << ",burst_bytes=" << cal_cfg.burst_bytes
             << ",eff_read=" << cal_cfg.eff_read
             << ",eff_write=" << cal_cfg.eff_write << ",eff_rw=" << cal_cfg.eff_rw
             << ",base_lat_read_ns=" << cal_cfg.base_lat_read_ns
             << ",base_lat_write_ns=" << cal_cfg.base_lat_write_ns
             << ",small_req_pc_cap=" << cal_cfg.small_req_pc_cap;
      DataflowTrace::Record("hbm_config", rank, {-1, -1}, 0, 0,
                            tier->capacity_bytes, detail.str());
    }
    if (rank == 0) {
      std::cout << "[hbm] calibrated_bw preset=" << preset_name
                << " peak_Bps=" << cal_cfg.peak_Bps
                << " pcs=" << cal_cfg.total_pcs
                << " eff_r=" << cal_cfg.eff_read
                << " eff_w=" << cal_cfg.eff_write
                << " eff_rw=" << cal_cfg.eff_rw
                << " lat_r_ns=" << cal_cfg.base_lat_read_ns
                << " lat_w_ns=" << cal_cfg.base_lat_write_ns
                << " pc_cap=" << cal_cfg.small_req_pc_cap << std::endl;
    }
  }
  const bool backed = manager.enabled() && !manager.is_hbm_only();
  const auto cache = backed ? params.hbm_cache_capacity_bytes_per_gpu : 0;
  const bool cpu_backed = manager.enabled() && params.CpuTierConfigured();
  const auto staging = backed || cpu_backed ? params.staging_bytes_per_gpu : 0;
  uint32_t staging_slots = 2;
  if (const char* depth = std::getenv("SIMAI_STAGING_DEPTH"); depth && *depth) {
    const int parsed = std::atoi(depth);
    if (parsed > 0) staging_slots = static_cast<uint32_t>(parsed);
  }
  if (cpu_backed && staging) {
    if (staging % (staging_slots * state->burst)) {
      throw std::runtime_error("Dataflow staging requires aligned prefetch buffers");
    }
    state->staging_slot_bytes = staging / staging_slots;
  }
  const bool streams_weights = std::any_of(
      manifest.tensors().begin(), manifest.tensors().end(),
      [backed, cpu_backed](const auto& tensor) {
        return (tensor.home == "hbf" && backed) ||
               (tensor.home == "cpu" && cpu_backed);
      });
  if (cache > tier->capacity_bytes || staging > tier->capacity_bytes - cache ||
      (streams_weights && staging == 0)) {
    throw std::runtime_error("detailed Dataflow requires a feasible HBF staging budget");
  }
  const auto end = tier->capacity_bytes - tier->capacity_bytes % state->burst;
  const auto staging_begin = end - Aligned(staging, state->burst);
  const auto cache_begin = staging_begin - Aligned(cache, state->burst);
  if (staging_begin > end || cache_begin > staging_begin) {
    throw std::runtime_error("aligned HBM staging and cache exceed HBM budget");
  }

  std::map<std::string, uint64_t> sizes;
  for (const auto& tensor : manifest.tensors()) {
    if ((tensor.home == "hbf" && backed) ||
        (tensor.home == "cpu" && cpu_backed)) continue;
    const bool kv = tensor.id.compare(0, 3, "kv.") == 0;
    if (request_scoped && (kv || tensor.lifetime != Dataflow::Lifetime::Persistent)) continue;
    const auto key = kv ? KvKey(tensor.id) : tensor.id;
    if (tensor.bytes_per_pass &&
        passes > (UINT64_MAX - tensor.bytes) / tensor.bytes_per_pass) {
      throw std::overflow_error("HBM KV layout overflow");
    }
    auto bytes = tensor.bytes + tensor.bytes_per_pass * passes;
    if (key != tensor.id && tensor.id.rfind(".read") != std::string::npos) {
      bytes += tensor.bytes_per_pass;
    }
    sizes[key] = std::max(sizes[key], bytes);
  }
  uint64_t address = 0;
  for (const auto& size : sizes) {
    const auto bytes = Aligned(size.second, state->burst);
    if (bytes > cache_begin - address) {
      throw std::runtime_error("synthetic HBM tensor layout exceeds budget at " + size.first);
    }
    state->single_request.tensors.emplace(size.first, DetailedHbmRank::Region{address, bytes});
    address += bytes;
  }
  if (cache_begin > address) state->request_free.emplace(address, cache_begin - address);
  if (cache) state->cache_free.emplace(cache_begin, cache);
  if (staging) state->staging_free.emplace(staging_begin, staging);
  // HBM-side lookahead budgets. They are L2/SMEM-side and deliberately NOT
  // deducted from the six-slot HBM ledger, so enabling prefetch never moves
  // the weight waterline or the resident-weight bytes of a capture.
  if (prefetch_full_) {
    uint64_t kv_layer_bytes = 0;
    for (const auto& tensor : manifest.tensors()) {
      if (tensor.id.compare(0, 3, "kv.") != 0) continue;
      kv_layer_bytes = std::max<uint64_t>(
          kv_layer_bytes, tensor.bytes + tensor.bytes_per_pass * passes);
    }
    const char* kv_layers = std::getenv("SIMAI_LOOKAHEAD_KV_LAYERS");
    const int depth = kv_layers && *kv_layers ? std::max(1, std::atoi(kv_layers)) : 2;
    state->lookahead_kv_limit = kv_layer_bytes * static_cast<uint64_t>(depth);
    const char* weight_mb = std::getenv("SIMAI_LOOKAHEAD_WEIGHT_MB");
    const double megabytes = weight_mb && *weight_mb ? std::atof(weight_mb) : 128.0;
    state->lookahead_weight_limit =
        megabytes > 0.0 ? static_cast<uint64_t>(megabytes * 1024.0 * 1024.0) : 0;
  }
  if (DataflowTrace::Enabled()) {
    std::ostringstream detail;
    detail.precision(17);
    detail << "staging_bytes=" << staging
           << ",staging_slot_bytes=" << state->staging_slot_bytes
           << ",staging_slots=" << staging_slots
           << ",cache_bytes=" << cache
           << ",lookahead_kv_bytes=" << state->lookahead_kv_limit
           << ",lookahead_weight_bytes=" << state->lookahead_weight_limit
           << ",prefetch_policy=" << (prefetch_full_ ? "full" : "legacy")
           << ",gpus_per_node=" << params.gpus_per_node
           << ",weight_bytes=" << params.hbm_resident_weight_bytes_per_gpu
           << ",kv_bytes=" << params.kv_bytes_per_gpu
           << ",activation_bytes=" << params.activation_bytes_per_gpu
           << ",hbf_host_Bps=" << params.HostInterfaceBytesPerNs() * 1e9
           << ",hbf_nand_Bps=" << params.NandPeakBandwidthBps()
           << ",hbf_gpu_link_Bps=" << params.GpuLinkBytesPerNs() * 1e9
           << ",cpu_dram_Bps=" << params.cpu_tier_read_bandwidth_Bps
           << ",cpu_link_Bps=" << params.cpu_link_read_bandwidth_Bps
           << ",cpu_link_latency_ns=" << params.cpu_link_latency_ns;
    DataflowTrace::Record("storage_config", rank, {-1, -1}, 0, 0, 0, detail.str());
  }
  detailed_ranks_[rank] = std::move(state);
  if (rank == 0) {
    std::cout << "[hbm] layout=synthetic_tensor_layout capacity=" << capacity
              << " stacks=" << config.stacks << " cycle_ps=" << config.cycle_ps
              << " mapping=" << config.mapping << " queue_depth=" << config.depth
              << " parameter_source=" << (override && *override ? override : "hbm3_reference_h20")
              << std::endl;
  }
}

void MemoryRouter::WakeDetailed(uint32_t rank, Tick when) {
  auto& state = *detailed_ranks_.at(rank);
  if (when >= state.wake) return;
  state.wake = when;
  Tick delay = when - Sys::boostedTick();
  state.sys->try_register_event(new RouterCompletionEvent([this, rank, when]() {
    auto& state = *detailed_ranks_.at(rank);
    if (when != state.wake) return;
    state.wake = HbmController::Idle;
    const Tick now = Sys::boostedTick();
    if (state.calibrated) {
      const uint64_t next_ns = state.calibrated->Step(now);
      auto callbacks = std::move(state.completed);
      state.completed.clear();
      for (auto& callback : callbacks) callback();
      const uint64_t after_ns = state.calibrated->NextEventNs();
      const uint64_t wake_ns = std::min(next_ns, after_ns);
      if (wake_ns != HbmCalibratedModel::Idle) {
        WakeDetailed(rank, std::max<Tick>(now + 1, wake_ns));
      }
      return;
    }
    while (state.next != HbmController::Idle &&
           state.controller.ToNs(state.next) <= now) {
      state.next = state.controller.Step(state.next);
    }
    auto callbacks = std::move(state.completed);
    state.completed.clear();
    for (auto& callback : callbacks) callback();
    if (state.next != HbmController::Idle) {
      WakeDetailed(rank, std::max<Tick>(now + 1, state.controller.ToNs(state.next)));
    }
  }), EventType::HBF_Read_Complete, nullptr, delay);
}

void MemoryRouter::SubmitDetailed(uint32_t rank, uint64_t address, uint64_t bytes,
                                  bool write, Tick arrival, HbmTraffic traffic,
                                  std::function<void()> completion,
                                  const char* detail_tag) {
  if (!bytes) {
    completion();
    return;
  }
  auto& state = *detailed_ranks_.at(rank);
  auto& counters = counters_[rank];
  if (write) counters.hbm_write_bytes += bytes;
  else counters.hbm_read_bytes += bytes;
  state.first_arrival = std::min(state.first_arrival, arrival);
  ++state.pending;
  const auto trace_owner = DataflowTrace::Current();
  const auto finish = [&state, rank, arrival, bytes, write, traffic, trace_owner,
                       detail_tag, completion = std::move(completion)]() {
    --state.pending;
    state.completed_bytes[write] += bytes;
    state.traffic_bytes[static_cast<size_t>(traffic)][write] += bytes;
    state.last_completion = Sys::boostedTick();
    state.latency.push_back(state.last_completion - arrival);
    if (DataflowTrace::Enabled()) {
      static const char* kinds[] = {"weight", "kv", "activation", "workspace", "staging"};
      const std::string detail = detail_tag != nullptr ? std::string(detail_tag)
          : std::string(kinds[static_cast<size_t>(traffic)]) + (write ? ":write" : ":read");
      DataflowTrace::Record("hbm", rank, trace_owner, arrival,
                            state.last_completion, bytes, detail);
    }
    completion();
    if (!state.pending && state.on_drained) {
      auto callback = std::move(state.on_drained);
      state.on_drained = {};
      callback();
    }
  };
  if (model_ == "calibrated_bw") {
    state.calibrated->Submit(bytes, write, arrival,
        [&state, finish](uint64_t) { state.completed.push_back(finish); });
    const uint64_t next_ns = state.calibrated->NextEventNs();
    if (next_ns != HbmCalibratedModel::Idle) {
      WakeDetailed(rank, std::max<Tick>(Sys::boostedTick() + 1, next_ns));
    }
    return;
  }
  if (model_ == "matched_bandwidth") {
    auto& available = write ? state.last_write : state.last_read;
    const auto* manifest = manifests_[rank];
    const auto bandwidth = write ? manifest->HbmWriteBandwidthBps()
                                 : manifest->HbmReadBandwidthBps();
    available = std::max(arrival, available) +
                static_cast<Tick>(std::ceil(bytes * 1e9 / bandwidth));
    Tick delay = available - Sys::boostedTick();
    state.sys->try_register_event(new RouterCompletionEvent(finish),
                                  EventType::HBF_Read_Complete, nullptr, delay);
    return;
  }
  const auto cycle = state.controller.ToCycle(arrival);
  state.controller.Submit(address, bytes, write, cycle,
      [&state, finish](HbmController::Cycle) { state.completed.push_back(finish); });
  state.next = std::min(state.next, cycle);
  WakeDetailed(rank, std::max<Tick>(Sys::boostedTick() + 1, state.controller.ToNs(state.next)));
}

void MemoryRouter::DetailedWeight(uint32_t rank, const HBF::WeightBlock& block,
                                  bool prefetch, std::function<void()> completion) {
  auto& state = *detailed_ranks_.at(rank);
  const Tick now = Sys::boostedTick();
  auto* counters = &counters_[rank];
  const auto key = std::make_tuple(block.block_id, block.page_begin, block.byte_offset, block.bytes);
  const auto trace_owner = DataflowTrace::Current();
  const std::string trace_block = DataflowTrace::Enabled() ?
      std::string(block.tier == HBF::WeightTier::CPU ? "cpu:" : "hbf:") +
          Uint(block.block_id) + ":" + Uint(block.page_begin) + ":" +
          Uint(block.byte_offset) + ":" + Uint(block.bytes) : "";
  const auto read = [this, rank, key, bytes = block.bytes, completion,
                     trace_owner, trace_block, now]() {
    const DataflowTrace::Scope trace_scope(trace_owner);
    auto& state = *detailed_ranks_[rank];
    auto& weight = state.weights.at(key);
    SubmitDetailed(rank, weight.region.address, bytes, false, Sys::boostedTick(), HbmTraffic::Weight,
        [this, rank, key, completion, trace_owner, trace_block, now, bytes]() {
          auto& state = *detailed_ranks_[rank];
          auto entry = state.weights.find(key);
          if (DataflowTrace::Enabled()) {
            DataflowTrace::Record("weight_use", rank, trace_owner, now,
                                  Sys::boostedTick(), bytes, trace_block);
          }
          if (--entry->second.readers == 0 && !entry->second.cached) {
            if (DataflowTrace::Enabled()) {
              DataflowTrace::Record("staging", rank, entry->second.trace_owner,
                                    entry->second.staging_acquired, Sys::boostedTick(),
                                    entry->second.region.bytes, trace_block);
            }
            FreeRegion(state.staging_free, entry->second.region.address,
                       entry->second.region.bytes);
            --state.staging_in_use;
            state.weights.erase(entry);
            if (state.staging_slot_bytes) {
              while (!state.staging_free.empty() && !state.staging_waiters.empty()) {
                auto next = std::move(state.staging_waiters.front());
                state.staging_waiters.pop_front();
                next();
              }
            } else {
              auto waiting = std::move(state.staging_waiters);
              state.staging_waiters.clear();
              for (auto& next : waiting) next();
            }
          }
          completion();
        });
  };
  auto existing = state.weights.find(key);
  if (existing != state.weights.end()) {
    if (prefetch) return;
    auto& weight = existing->second;
    ++weight.readers;
    weight.touched = now;
    if (weight.prefetched) {
      weight.prefetched = false;
      if (weight.ready) {
        ++counters->prefetch_useful;
        counters->prefetch_useful_bytes += block.bytes;
      } else {
        ++counters->prefetch_late;
        counters->prefetch_late_bytes += block.bytes;
      }
    }
    if (weight.ready) {
      ++counters->weight_hits;
      read();
    } else {
      ++state.inflight_merges;
      weight.waiting.push_back(read);
    }
    return;
  }

  const auto bytes = Aligned(block.bytes, state.burst);
  auto address = AllocateRegion(state.cache_free, bytes);
  while (!prefetch && address == HbmController::Idle) {
    auto victim = state.weights.end();
    for (auto it = state.weights.begin(); it != state.weights.end(); ++it) {
      const auto& weight = it->second;
      if (weight.cached && weight.ready && weight.readers == 0 &&
          (victim == state.weights.end() || weight.touched < victim->second.touched)) {
        victim = it;
      }
    }
    if (victim == state.weights.end()) break;
    FreeRegion(state.cache_free, victim->second.region.address, victim->second.region.bytes);
    if (victim->second.prefetched) {
      ++counters->prefetch_wasted;
      counters->prefetch_wasted_bytes += victim->second.payload;
      counters->prefetch_evicted_bytes += victim->second.payload;
    }
    state.weights.erase(victim);
    address = AllocateRegion(state.cache_free, bytes);
  }
  const bool cached = address != HbmController::Idle;
  uint64_t allocation = bytes;
  if (!cached) {
    if (state.staging_slot_bytes) {
      if (bytes > state.staging_slot_bytes) {
        throw std::runtime_error("weight block exceeds Dataflow staging slot");
      }
      // Prefetch admission is bounded by the staging slots themselves: the
      // sweep stops as soon as AllocateRegion fails, so a full staging area no
      // longer blocks the very first lookahead (the pre-fix single-in-flight
      // rule capped coverage at one block per layer).
      allocation = state.staging_slot_bytes;
    } else if (prefetch) return;
    address = AllocateRegion(state.staging_free, allocation);
    if (address == HbmController::Idle) {
      if (prefetch) return;
      if (bytes > HBF::NodeHBFManager::Instance().params().staging_bytes_per_gpu) {
        throw std::runtime_error("HBF block is larger than detailed HBM staging");
      }
      ++state.staging_waits;
      state.staging_waiters.push_back([this, rank, block, completion,
                                      trace_owner, trace_block, now]() {
        const DataflowTrace::Scope trace_scope(trace_owner);
        if (DataflowTrace::Enabled()) {
          DataflowTrace::Record("staging_wait", rank, trace_owner, now,
                                Sys::boostedTick(), block.bytes, trace_block);
        }
        DetailedWeight(rank, block, false, completion);
      });
      return;
    }
  }
  if (!cached) {
    state.staging_peak = std::max(state.staging_peak, ++state.staging_in_use);
  }
  auto& weight = state.weights.emplace(key, DetailedHbmRank::Weight{
      {address, allocation}, block.bytes, cached, prefetch, false, prefetch ? 0u : 1u,
      now, {}, now, trace_owner}).first->second;
  if (!prefetch) {
    weight.waiting.push_back(read);
    ++counters->weight_fetches;
  } else {
    ++counters->prefetch_issued;
    counters->prefetch_issued_bytes += block.bytes;
  }
  const Tick arrival = HBF::NodeHBFManager::Instance().FetchDataflowBlock(
      block, rank, now, prefetch);
  if (DataflowTrace::Enabled()) {
    DataflowTrace::Record("weight_fetch", rank, trace_owner, now, arrival,
                          block.bytes, trace_block + (prefetch ? ":prefetch" : ":demand"));
  }
  SubmitDetailed(rank, address, block.bytes, true, arrival, HbmTraffic::Staging, [this, rank, key]() {
    auto& weight = detailed_ranks_[rank]->weights.at(key);
    weight.ready = true;
    auto waiting = std::move(weight.waiting);
    weight.waiting.clear();
    for (auto& reader : waiting) reader();
  });
}

namespace {

uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::vector<uint32_t> SampleActiveLocalExperts(const BatchScaling& scaling,
                                               uint32_t layer) {
  const uint32_t E = std::max<uint32_t>(1, scaling.num_experts);
  const uint32_t ep = std::max<uint32_t>(1, scaling.ep_size);
  const uint32_t E_local = std::max<uint32_t>(1, E / ep);
  const uint32_t K = std::min<uint32_t>(scaling.top_k, E);
  const uint32_t local_begin = (scaling.ep_rank % ep) * E_local;
  const uint32_t local_end = local_begin + E_local;
  std::vector<bool> active(E_local, false);
  uint32_t count = 0;
  for (const auto& span : scaling.token_spans) {
    for (uint32_t t = 0; t < span.token_count && count < E_local; ++t) {
      uint64_t state = scaling.routing_seed ^
                       (static_cast<uint64_t>(layer) * 0x9e3779b97f4a7c15ULL) ^
                       (span.req_id * 0xbf58476d1ce4e5b9ULL) ^
                       (static_cast<uint64_t>(span.token_pos_start + t) * 0x94d049bb133111ebULL);
      uint32_t picked = 0;
      uint32_t chosen[32];
      const uint32_t k_cap = std::min<uint32_t>(K, 32);
      while (picked < k_cap) {
        state = SplitMix64(state);
        const uint32_t e = static_cast<uint32_t>(state % E);
        bool dup = false;
        for (uint32_t j = 0; j < picked; ++j) {
          if (chosen[j] == e) { dup = true; break; }
        }
        if (dup) continue;
        chosen[picked++] = e;
        if (e >= local_begin && e < local_end) {
          const uint32_t le = e - local_begin;
          if (!active[le]) {
            active[le] = true;
            ++count;
          }
        }
      }
    }
  }
  std::vector<uint32_t> result;
  result.reserve(count);
  for (uint32_t le = 0; le < E_local; ++le) {
    if (active[le]) result.push_back(le);
  }
  return result;
}

}  // namespace

uint64_t MemoryRouter::PeakHbmActive(uint32_t rank) const {
  if (rank >= detailed_ranks_.size() || !detailed_ranks_[rank] ||
      !detailed_ranks_[rank]->calibrated) {
    return 0;
  }
  return detailed_ranks_[rank]->calibrated->stats().peak_active;
}

bool MemoryRouter::EnsureDetailedInputs(const Dataflow::OpSpec& op, uint32_t rank,
                                       Tick now, uint32_t pass,
                                       const std::function<void()>& callback,
                                       std::optional<uint64_t> request,
                                       const BatchScaling* scaling) {
  const auto& manifest = *manifests_[rank];
  auto& state = *detailed_ranks_[rank];
  auto& tensors = state.Request(request);
  auto& manager = HBF::NodeHBFManager::Instance();
  const bool has_scaling =
      (scaling != nullptr && scaling->mode != BatchScaling::Mode::Legacy);
  const bool is_moe_expert_op = (op.id.compare(0, 11, "moe_expert_") == 0);
  auto pending = std::make_shared<size_t>(1);
  const auto complete = [this, rank, now, pending, callback]() {
    if (--*pending != 0) return;
    counters_[rank].op_wait_ns += Sys::boostedTick() - now;
    callback();
  };

  bool trace_moe_handled = false;
  if (has_scaling && scaling->mode == BatchScaling::Mode::Trace && is_moe_expert_op &&
      !scaling->token_spans.empty()) {
    uint64_t template_expert_bytes = 0;
    uint64_t layer = 0;
    uint64_t base_addr = 0;
    for (const auto& id : op.inputs) {
      if (id.compare(0, 3, "w.l") != 0) continue;
      const auto& tensor = *manifest.FindTensor(id);
      template_expert_bytes = tensor.bytes;
      uint64_t bid = 0;
      if (ParseWeightTensorId(id, &layer, &bid)) {
        auto it = state.single_request.tensors.find(id);
        if (it != state.single_request.tensors.end()) base_addr = it->second.address;
      }
      break;
    }
    if (template_expert_bytes > 0) {
      trace_moe_handled = true;
      const uint32_t E = std::max<uint32_t>(1, scaling->num_experts);
      const uint32_t ep = std::max<uint32_t>(1, scaling->ep_size);
      const uint32_t E_local = std::max<uint32_t>(1, E / ep);
      const auto local_experts = SampleActiveLocalExperts(*scaling, static_cast<uint32_t>(layer));
      for (uint32_t le : local_experts) {
        ++*pending;
        const uint64_t block_id = layer * (1 + E_local) + 1 + le;
        HBF::WeightBlock block;
        if (manager.enabled() && !manager.is_hbm_only() &&
            manager.FindBlock(layer, block_id, rank, &block) &&
            (block.tier == HBF::WeightTier::HBF || block.tier == HBF::WeightTier::CPU)) {
          DetailedWeight(rank, block, false, complete);
        } else {
          SubmitDetailed(rank, base_addr + static_cast<uint64_t>(le) * template_expert_bytes,
                         template_expert_bytes, false, Sys::boostedTick(), HbmTraffic::Weight,
                         complete);
        }
      }
    }
  }

  for (const auto& id : op.inputs) {
    if (trace_moe_handled && id.compare(0, 3, "w.l") == 0) continue;
    const auto& tensor = *manifest.FindTensor(id);
    const bool cpu_weight = tensor.home == "cpu";
    if ((cpu_weight && (!manager.enabled() || !manager.cpu_tier_enabled())) ||
        (!cpu_weight && tensor.home != "hbf" && tensor.home != "hbm")) {
      throw std::runtime_error("unsupported detailed Dataflow tensor home " + tensor.home);
    }
    uint64_t bytes = tensor.bytes + tensor.bytes_per_pass * pass;
    if (!bytes) continue;
    const bool kv = id.compare(0, 3, "kv.") == 0;
    const bool is_weight = id.compare(0, 3, "w.l") == 0;
    const bool is_workspace = id.compare(0, 10, "workspace.") == 0;
    if (has_scaling) {
      if (kv && scaling->kv_read_scale != 1.0) {
        bytes = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(bytes * scaling->kv_read_scale)));
      } else if (is_moe_expert_op && is_weight && scaling->mode == BatchScaling::Mode::Analytical &&
                 scaling->moe_weight_scale != 1.0) {
        bytes = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(bytes * scaling->moe_weight_scale)));
      } else if (!kv && !is_weight && !is_workspace && tensor.home == "hbm" &&
                 tensor.lifetime != Dataflow::Lifetime::Persistent && scaling->token_scale != 1.0) {
        bytes = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(bytes * scaling->token_scale)));
      }
    }
    ++*pending;
    if (cpu_weight || (tensor.home == "hbf" && manager.enabled() && !manager.is_hbm_only())) {
      uint64_t layer, block_id;
      HBF::WeightBlock block;
      if (!ParseWeightTensorId(id, &layer, &block_id) ||
          !manager.FindBlock(layer, block_id, rank, &block) ||
          (cpu_weight != (block.tier == HBF::WeightTier::CPU))) {
        throw std::runtime_error("detailed Dataflow weight placement disagrees for " + id);
      }
      if (tensor.chunk_count > 1) block = MakeChunkBlock(block, tensor);
      if (has_scaling && is_moe_expert_op && scaling->mode == BatchScaling::Mode::Analytical &&
          scaling->moe_weight_scale != 1.0) {
        block.bytes = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::llround(block.bytes * scaling->moe_weight_scale)));
      }
      DetailedWeight(rank, block, false, complete);
      continue;
    }
    const auto key = kv ? KvKey(id) : id;
    const bool scoped = request && (kv || tensor.lifetime != Dataflow::Lifetime::Persistent);
    const auto region = (scoped ? tensors : state.single_request).tensors.at(key);
    if (!kv && tensor.home == "hbm" && tensor.lifetime != Dataflow::Lifetime::Persistent) {
      ++counters_[rank].activation_reads;
    }
    if (!has_scaling && bytes > region.bytes) throw std::runtime_error("HBM read exceeds tensor " + id);
    auto traffic = HbmTraffic::Activation;
    if (kv) traffic = HbmTraffic::Kv;
    else if (is_weight) traffic = HbmTraffic::Weight;
    else if (is_workspace) traffic = HbmTraffic::Workspace;
    if (scoped) ++tensors.pending;
    if (prefetch_full_ && (kv || (is_weight && tensor.home == "hbm"))) {
      auto entry = state.lookahead.find(id);
      if (entry != state.lookahead.end()) {
        if (entry->second.bytes == bytes) {
          const uint64_t hit_bytes = entry->second.bytes;
          const auto finish_consumed = [this, rank, scoped, request, complete]() {
            if (scoped) --detailed_ranks_[rank]->Request(request).pending;
            complete();
            if (scoped) NotifyRequestDrained(rank, *request);
          };
          if (entry->second.done) {
            auto& hit_counters = counters_[rank];
            if (kv) {
              ++hit_counters.kv_prefetch_useful;
              hit_counters.kv_prefetch_useful_bytes += hit_bytes;
            } else {
              ++hit_counters.weight_prefetch_useful;
              hit_counters.weight_prefetch_useful_bytes += hit_bytes;
            }
            state.ReleaseLookahead(entry);
            // Defer the completion: calling it inline would re-enter the
            // workload iterator while this input loop is still running.
            if (state.sys != nullptr) {
              Tick defer = 1;
              state.sys->try_register_event(new RouterCompletionEvent(finish_consumed),
                                            EventType::HBF_Read_Complete, nullptr, defer);
            } else {
              finish_consumed();
            }
          } else {
            // The consumer arrived while the lookahead is still in flight, so
            // this one is late by construction and buys nothing.
            const std::string waiter_key = id;
            entry->second.waiters.push_back(
                [this, rank, waiter_key, finish_consumed, kv, hit_bytes]() {
                  auto& st = *detailed_ranks_[rank];
                  auto it = st.lookahead.find(waiter_key);
                  if (it != st.lookahead.end()) {
                    st.ReleaseLookahead(it);
                  }
                  auto& late_counters = counters_[rank];
                  if (kv) {
                    ++late_counters.kv_prefetch_late;
                    late_counters.kv_prefetch_late_bytes += hit_bytes;
                  } else {
                    ++late_counters.weight_prefetch_late;
                    late_counters.weight_prefetch_late_bytes += hit_bytes;
                  }
                  finish_consumed();
                });
          }
          continue;
        }
        // Pass-dependent bytes moved between prefetch and consume; drop the
        // stale entry and fall back to the demand read.
        auto& waste = counters_[rank];
        if (entry->second.kv) {
          ++waste.kv_prefetch_wasted;
          waste.kv_prefetch_wasted_bytes += entry->second.bytes;
        } else {
          ++waste.weight_prefetch_wasted;
          waste.weight_prefetch_wasted_bytes += entry->second.bytes;
        }
        state.ReleaseLookahead(entry);
      }
    }
    const auto read = [this, rank, region, bytes, traffic, complete, scoped, request,
                       trace_owner = DataflowTrace::Current()]() {
      const DataflowTrace::Scope trace_scope(trace_owner);
      SubmitDetailed(rank, region.address, bytes, false, Sys::boostedTick(), traffic,
                     [this, rank, scoped, request, complete]() {
                       if (scoped) --detailed_ranks_[rank]->Request(request).pending;
                       complete();
                       if (scoped) NotifyRequestDrained(rank, *request);
                     });
    };
    if (kv && tensors.kv_pending.count(key)) tensors.kv_waiters[key].push_back(read);
    else read();
  }
  if (--*pending == 0) return true;
  if (!callback) throw std::runtime_error("detailed HBM requires completion callback");
  ++counters_[rank].op_waits;
  return false;
}

uint64_t MemoryRouter::RequestTensorCapacity(uint32_t rank) const {
  uint64_t total = 0;
  for (const auto& extent : detailed_ranks_.at(rank)->request_free) total += extent.second;
  return total;
}

bool MemoryRouter::ReserveRequestTensors(
    uint32_t rank, uint64_t request, const std::map<std::string, uint64_t>& sizes) {
  auto& state = *detailed_ranks_.at(rank);
  if (state.requests.count(request)) throw std::logic_error("duplicate request tensor allocation");
  DetailedHbmRank::TensorState allocation;
  auto free = state.request_free;
  for (const auto& item : sizes) {
    if (item.first.empty() || !item.second) {
      throw std::invalid_argument("invalid Dataflow request tensor");
    }
    const auto bytes = Aligned(item.second, state.burst);
    const auto address = AllocateRegion(free, bytes);
    if (address == HbmController::Idle) return false;
    allocation.tensors.emplace(item.first, DetailedHbmRank::Region{address, item.second});
  }
  state.requests.emplace(request, std::move(allocation));
  state.request_free.swap(free);
  return true;
}

void MemoryRouter::ReleaseRequestTensors(uint32_t rank, uint64_t request) {
  auto& state = *detailed_ranks_.at(rank);
  const auto& allocation = state.requests.at(request);
  if (allocation.pending || allocation.on_drained ||
      !allocation.kv_pending.empty() || !allocation.kv_waiters.empty()) {
    throw std::logic_error("Dataflow request tensors have pending accesses");
  }
  for (const auto& item : allocation.tensors) {
    FreeRegion(state.request_free, item.second.address, Aligned(item.second.bytes, state.burst));
  }
  state.requests.erase(request);
}

bool MemoryRouter::RequestTensorsDrained(
    uint32_t rank, uint64_t request, const std::function<void()>& callback) {
  auto& state = detailed_ranks_.at(rank)->requests.at(request);
  if (!state.pending && state.kv_pending.empty()) return true;
  if (state.on_drained || !callback) {
    throw std::logic_error("invalid Dataflow request drain callback");
  }
  state.on_drained = callback;
  return false;
}

void MemoryRouter::NotifyRequestDrained(uint32_t rank, uint64_t request) {
  auto& requests = detailed_ranks_.at(rank)->requests;
  const auto it = requests.find(request);
  if (it == requests.end()) return;
  auto& state = it->second;
  if (!state.pending && state.kv_pending.empty() && state.on_drained) {
    auto callback = std::move(state.on_drained);
    state.on_drained = {};
    callback();
  }
}

void MemoryRouter::TransferRequestKv(
    uint32_t rank, uint64_t request, const std::map<std::string, uint64_t>& spans,
    bool write, std::function<void()> completion) {
  auto& allocation = detailed_ranks_.at(rank)->requests.at(request);
  if (spans.empty() || !completion) throw std::invalid_argument("empty Dataflow KV handoff");
  for (const auto& item : spans) {
    const auto& region = allocation.tensors.at(item.first);
    if (item.first.compare(0, 3, "kv.") || !item.second || item.second > region.bytes ||
        allocation.kv_pending.count(item.first)) {
      throw std::invalid_argument("invalid or unready Dataflow KV handoff span");
    }
  }
  auto remaining = std::make_shared<size_t>(spans.size());
  const Tick now = Sys::boostedTick();
  allocation.pending += spans.size();
  for (const auto& item : spans) {
    if (write) ++allocation.kv_pending[item.first];
    SubmitDetailed(rank, allocation.tensors.at(item.first).address, item.second,
                   write, now, HbmTraffic::Kv,
                   [this, rank, request, key = item.first, write, remaining, completion]() {
      auto& state = detailed_ranks_.at(rank)->requests.at(request);
      --state.pending;
      if (write) CompleteRequestKvWrite(rank, request, key);
      if (--*remaining == 0) completion();
      NotifyRequestDrained(rank, request);
    });
  }
}

void MemoryRouter::CompleteRequestKvWrite(
    uint32_t rank, std::optional<uint64_t> request, const std::string& key) {
  auto& state = detailed_ranks_.at(rank)->Request(request);
  if (--state.kv_pending.at(key) != 0) return;
  state.kv_pending.erase(key);
  auto waiters = state.kv_waiters.extract(key);
  if (waiters) for (auto& waiter : waiters.mapped()) waiter();
}

void MemoryRouter::DetailedKvHandoff(uint32_t rank, uint64_t bytes, bool write,
                                     std::function<void()> completion) {
  auto& state = detailed_ranks_.at(rank)->single_request;
  std::vector<DetailedHbmRank::Region> regions;
  for (const auto& tensor : manifests_[rank]->tensors()) {
    if (tensor.id.compare(0, 3, "kv.") != 0 ||
        tensor.id.size() < 6 ||
        tensor.id.compare(tensor.id.size() - (write ? 5 : 6),
                          write ? 5 : 6, write ? ".read" : ".write") != 0) {
      continue;
    }
    const auto count = std::min(bytes, tensor.bytes);
    if (!count) continue;
    regions.push_back({state.tensors.at(KvKey(tensor.id)).address, count});
    bytes -= count;
  }
  if (bytes || regions.empty()) {
    throw std::runtime_error("P/D handoff bytes disagree with detailed HBM KV regions");
  }
  auto pending = std::make_shared<size_t>(regions.size());
  const auto done = [pending, completion]() { if (--*pending == 0) completion(); };
  const auto now = Sys::boostedTick();
  if (!write && !state.kv_pending.empty()) {
    auto keys = std::vector<std::string>();
    for (const auto& pending_write : state.kv_pending) keys.push_back(pending_write.first);
    auto writes = std::make_shared<size_t>(keys.size());
    for (const auto& key : keys) {
      state.kv_waiters[key].push_back([this, rank, regions, done, writes]() {
        if (--*writes != 0) return;
        for (const auto& region : regions) {
          SubmitDetailed(rank, region.address, region.bytes, false, Sys::boostedTick(), HbmTraffic::Kv, done);
        }
      });
    }
    return;
  }
  for (const auto& region : regions) {
    SubmitDetailed(rank, region.address, region.bytes, write, now, HbmTraffic::Kv, done);
  }
}

bool MemoryRouter::HbmDrained(uint32_t rank, const std::function<void()>& callback) {
  if (!detailed() || rank >= detailed_ranks_.size() || !detailed_ranks_[rank]) return true;
  auto& state = *detailed_ranks_[rank];
  if (!state.pending) {
    if (!state.staging_waiters.empty()) throw std::logic_error("HBM staging did not drain");
    return true;
  }
  state.on_drained = callback;
  return false;
}

void MemoryRouter::WriteDetailedStats(const std::string& path) {
  std::ofstream out(path);
  std::ofstream channels;
  if (model_ != "matched_bandwidth") {
    channels.open(path + ".channels.csv");
    channels << "rank,channel,pseudo_channel,bus_bytes,achieved_Bps,peak_Bps,utilization\n";
  }
  out << "rank,model,layout,read_payload_bytes,write_payload_bytes,read_bus_bytes,"
         "write_bus_bytes,row_hits,row_misses,row_conflicts,refreshes,transactions,"
         "queue_cycles,service_cycles,controller_steps,peak_queued,pending,span_ns,request_avg_ns,request_p50_ns,request_p95_ns,request_p99_ns,"
         "weight_read_bytes,kv_read_bytes,kv_write_bytes,activation_read_bytes,"
         "workspace_read_bytes,hbf_staging_write_bytes,staging_peak,staging_waits,inflight_merges\n";
  for (uint32_t rank = 0; rank < detailed_ranks_.size(); ++rank) {
    if (!detailed_ranks_[rank]) continue;
    const auto& state = *detailed_ranks_[rank];
    const auto& stats = state.controller.stats();
    const auto span = state.last_completion > state.first_arrival
                          ? state.last_completion - state.first_arrival : 0;
    if (channels) {
      const double peak = state.controller.pseudo_channel_peak_Bps();
      for (size_t ch = 0; ch < state.controller.channel_count(); ++ch) {
        for (uint32_t pc = 0; pc < state.controller.pseudo_channel_count(); ++pc) {
          const auto bytes = state.controller.pseudo_channel_bus_bytes(ch, pc);
          const double achieved = span ? bytes * 1e9 / span : 0;
          channels << rank << ',' << ch << ',' << pc << ',' << bytes << ','
                   << achieved << ',' << peak << ',' << achieved / peak << '\n';
        }
      }
    }
    auto latency = state.latency;
    std::sort(latency.begin(), latency.end());
    long double sum = 0;
    for (auto entry : latency) sum += entry;
    const auto percentile = [&](size_t p) {
      return latency.empty() ? std::string("null") :
          Uint(latency[(latency.size() * p + 99) / 100 - 1]);
    };
    const auto traffic = [&state](HbmTraffic kind, bool write) {
      return state.traffic_bytes[static_cast<size_t>(kind)][write];
    };
    const auto controller_metric = [this](uint64_t value) {
      return model_ == "matched_bandwidth" ? "null" : Uint(value);
    };
    const auto metric = [this](uint64_t value) {
      return model_ == "bank_row" ? Uint(value) : "null";
    };
    out << rank << ',' << model_ << ",synthetic_tensor_layout,"
        << state.completed_bytes[0] << ',' << state.completed_bytes[1]
        << ',' << controller_metric(stats.bus_bytes[0])
        << ',' << controller_metric(stats.bus_bytes[1]) << ','
        << metric(stats.hits) << ',' << metric(stats.misses) << ','
        << metric(stats.conflicts) << ',' << metric(stats.refreshes) << ','
        << controller_metric(stats.transactions) << ',' << controller_metric(stats.queue_cycles)
        << ',' << controller_metric(stats.service_cycles) << ',' << controller_metric(stats.steps)
        << ',' << controller_metric(stats.peak_queued) << ',' << state.pending
        << ',' << span
        << ',' << (latency.empty() ? "null" : std::to_string(
                      static_cast<double>(sum / latency.size())))
        << ',' << percentile(50) << ',' << percentile(95) << ',' << percentile(99)
        << ',' << traffic(HbmTraffic::Weight, false)
        << ',' << traffic(HbmTraffic::Kv, false)
        << ',' << traffic(HbmTraffic::Kv, true)
        << ',' << traffic(HbmTraffic::Activation, false)
        << ',' << traffic(HbmTraffic::Workspace, false)
        << ',' << traffic(HbmTraffic::Staging, true)
        << ',' << state.staging_peak << ',' << state.staging_waits
        << ',' << state.inflight_merges
        << '\n';
  }
}

MemoryRouter::MemoryRouter() {}

MemoryRouter& MemoryRouter::Instance() {
  static MemoryRouter instance;
  return instance;
}

void MemoryRouter::Configure(uint32_t total_ranks, bool ns3) {
  if (enabled_ && total_ranks_ == total_ranks) {
    return;
  }
  const char* selected = std::getenv("SIMAI_HBM_MODEL");
  // Production default: calibrated_bw (O(N log N) request-level shared-bus model).
  // Use SIMAI_HBM_MODEL=bank_row (with mapping bank-first) for offline short-trace validation.
  model_ = ns3 ? (selected ? selected : "calibrated_bw") : "bandwidth";
  if (model_ != "bandwidth" && model_ != "channel" && model_ != "bank_row" &&
      model_ != "matched_bandwidth" && model_ != "calibrated_bw") {
    throw std::runtime_error("unknown SIMAI_HBM_MODEL: " + model_);
  }
  detailed_ranks_.assign(total_ranks, nullptr);
  total_ranks_ = total_ranks;
  hbm_read_.assign(total_ranks, Calendar());
  hbm_write_.assign(total_ranks, Calendar());
  counters_.assign(total_ranks, RouterCounters());
  manifests_.assign(total_ranks, nullptr);
  prefetched_.assign(total_ranks, std::map<std::string, Tick>());
  passes_.assign(total_ranks, 0);
  kv_writes_.resize(total_ranks);
  activation_blocking_ = EnvFlag("SIMAI_ACTIVATION_BLOCKING");
  fill_write_billing_ = EnvFlag("SIMAI_HBM_FILL_BILLING");
  hbm_weight_billing_ = EnvFlagDefaultOn("SIMAI_HBM_WEIGHT_BILLING");
  // Full prefetch policy is the default; the legacy single-block path stays
  // reachable for A/B against the pre-fix captures.
  const char* prefetch_policy = std::getenv("SIMAI_DATAFLOW_PREFETCH_POLICY");
  prefetch_full_ = prefetch_policy == nullptr ||
                   std::string(prefetch_policy) != "legacy";
  const char* lead_ratio = std::getenv("SIMAI_PREFETCH_LEAD_RATIO");
  prefetch_lead_ratio_ = lead_ratio != nullptr ? std::atof(lead_ratio) : 0.5;
  if (prefetch_lead_ratio_ < 0.0) {
    prefetch_lead_ratio_ = 0.0;
  }
  if (prefetch_lead_ratio_ > 1.0) {
    prefetch_lead_ratio_ = 1.0;
  }
  // Fraction of an op's compute that may start before its last input lands.
  // Absent or 0 restores the strictly serial gate; the value is clamped so a
  // typo can only move the result between "serial" and "fully streamed".
  const char* alpha_env = std::getenv("SIMAI_OP_OVERLAP_ALPHA");
  op_overlap_alpha_ = alpha_env != nullptr ? std::atof(alpha_env) : 0.0;
  if (op_overlap_alpha_ < 0.0) {
    op_overlap_alpha_ = 0.0;
  }
  if (op_overlap_alpha_ > 1.0) {
    op_overlap_alpha_ = 1.0;
  }
  if (detailed()) {
    if (op_overlap_alpha_ != 0) {
      throw std::runtime_error("detailed Dataflow requires SIMAI_OP_OVERLAP_ALPHA=0");
    }
    activation_blocking_ = fill_write_billing_ = hbm_weight_billing_ = true;
  }
  std::cout << "[dataflow] hbm_model=" << model_ << std::endl;
  std::cout << "[dataflow] op_overlap_alpha=" << op_overlap_alpha_ << std::endl;
  enabled_ = true;
  std::atexit([]() { MemoryRouter::Instance().WriteStats(); });
}

void MemoryRouter::RegisterManifest(uint32_t rank,
                                    const Dataflow::Manifest* manifest,
                                    uint32_t passes, Sys* sys, bool request_scoped) {
  if (rank >= manifests_.size()) {
    return;
  }
  if (EnvFlag("SIMAI_DATAFLOW_HIGH_FIDELITY")) {
    auto& manager = HBF::NodeHBFManager::Instance();
    const auto& params = manager.params();
    const auto* hbm = manifest->FindTier("hbm");
    if (!manager.enabled() || hbm == nullptr || hbm->bandwidth_Bps <= 0 ||
        (params.LedgerConfigured() &&
         hbm->capacity_bytes != manager.hbm_ledger().budget_bytes)) {
      throw std::runtime_error(
          "DataFlow HBM topology disagrees with the runtime HBM budget");
    }
    if (!manager.is_hbm_only()) {
      const auto* hbf = manifest->FindTier("hbf");
      if (hbf == nullptr ||
          hbf->capacity_bytes !=
              params.capacity_per_stack_bytes * params.stacks_per_node ||
          hbf->bandwidth_Bps != params.host_interface_read_bandwidth_Bps) {
        throw std::runtime_error(
            "DataFlow HBF topology disagrees with the runtime HBF configuration");
      }
    }
  }
  manifests_[rank] = manifest;
  if (request_scoped && !detailed()) {
    throw std::invalid_argument("request-scoped tensors need detailed Dataflow");
  }
  if (detailed()) ConfigureDetailedRank(rank, passes, sys, request_scoped);
}

Tick MemoryRouter::AdvanceRead(uint32_t rank, uint64_t bytes, Tick now) {
  if (rank >= manifests_.size() || manifests_[rank] == nullptr) {
    return now;
  }
  const double bandwidth = manifests_[rank]->HbmReadBandwidthBps();
  if (bandwidth <= 0.0) {
    return now;
  }
  Calendar* calendar = &hbm_read_[rank];
  const uint64_t duration = static_cast<uint64_t>(
      std::ceil(static_cast<double>(bytes) * 1e9 / bandwidth));
  const Tick start = std::max(now, calendar->available);
  calendar->available = start + duration;
  calendar->busy_ns += duration;
  counters_[rank].hbm_read_busy_ns += duration;
  return calendar->available;
}

Tick MemoryRouter::AdvanceWrite(uint32_t rank, uint64_t bytes, Tick now) {
  if (rank >= manifests_.size() || manifests_[rank] == nullptr) {
    return now;
  }
  const double bandwidth = manifests_[rank]->HbmWriteBandwidthBps();
  if (bandwidth <= 0.0) {
    return now;
  }
  Calendar* calendar = &hbm_write_[rank];
  const uint64_t duration = static_cast<uint64_t>(
      std::ceil(static_cast<double>(bytes) * 1e9 / bandwidth));
  const Tick start = std::max(now, calendar->available);
  calendar->available = start + duration;
  calendar->busy_ns += duration;
  counters_[rank].hbm_write_busy_ns += duration;
  return calendar->available;
}

std::function<Tick(uint64_t, Tick)> MemoryRouter::FillWriter(uint32_t rank) {
  if (!fill_write_billing_) {
    return {};
  }
  return [this, rank](uint64_t bytes, Tick arrival) {
    counters_[rank].hbm_write_bytes += bytes;
    return AdvanceWrite(rank, bytes, arrival);
  };
}

Tick MemoryRouter::ConsumeTensorRead(const Dataflow::TensorSpec& tensor,
                                     uint32_t rank, Tick now, uint32_t pass) {
  if (rank >= counters_.size()) {
    return now;
  }
  const uint64_t bytes = tensor.bytes + tensor.bytes_per_pass * pass;
  counters_[rank].hbm_read_bytes += bytes;
  if (tensor.lifetime != Dataflow::Lifetime::Persistent) {
    counters_[rank].activation_reads++;
  }
  const auto prior_write = kv_writes_[rank].find(tensor.id);
  if (prior_write != kv_writes_[rank].end()) {
    now = std::max(now, prior_write->second);
  }
  return AdvanceRead(rank, bytes, now);
}

void MemoryRouter::SetPass(uint32_t rank, uint32_t pass) {
  if (rank < passes_.size()) {
    passes_[rank] = pass;
  }
}

Tick MemoryRouter::ReadKvForHandoff(uint32_t rank, uint64_t bytes, Tick now) {
  counters_.at(rank).hbm_read_bytes += bytes;
  return AdvanceRead(rank, bytes, std::max(now, hbm_write_.at(rank).available));
}

Tick MemoryRouter::WriteReceivedKv(uint32_t rank, uint64_t bytes, Tick now) {
  counters_.at(rank).hbm_write_bytes += bytes;
  return AdvanceWrite(rank, bytes, now);
}

void MemoryRouter::RecordKvWrites(const Dataflow::OpSpec& op, uint32_t rank,
                                  Tick now, bool audit_only,
                                  std::optional<uint32_t> pass,
                                  std::optional<uint64_t> request,
                                  const BatchScaling* scaling) {
  if (!activation_blocking_ || rank >= manifests_.size() ||
      manifests_[rank] == nullptr) {
    return;
  }
  if (request && (!detailed() || audit_only)) {
    throw std::logic_error("request KV writes need detailed Dataflow");
  }
  const bool has_scaling =
      (scaling != nullptr && scaling->mode != BatchScaling::Mode::Legacy);
  const std::string suffix = ".write";
  for (const auto& id : op.outputs) {
    if (id.compare(0, 3, "kv.") != 0 || id.size() <= suffix.size() ||
        id.compare(id.size() - suffix.size(), suffix.size(), suffix) != 0) {
      continue;
    }
    const auto* tensor = manifests_[rank]->FindTensor(id);
    if (tensor == nullptr) {
      continue;
    }
    if (detailed() && !audit_only) {
      auto& state = detailed_ranks_[rank]->Request(request);
      if (!tensor->bytes) continue;
      uint64_t write_bytes = tensor->bytes;
      if (has_scaling && scaling->kv_write_scale != 1.0) {
        write_bytes = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::llround(write_bytes * scaling->kv_write_scale)));
      }
      const auto key = KvKey(id);
      const auto region = state.tensors.at(key);
      const auto* read = manifests_[rank]->FindTensor(key + ".read");
      const bool prefill = id.find(".prefill.write") != std::string::npos;
      const uint64_t offset = read && read->bytes_per_pass && !prefill
          ? read->bytes + read->bytes_per_pass * pass.value_or(passes_[rank]) : 0;
      if (!has_scaling && (offset > region.bytes || write_bytes > region.bytes - offset)) {
        throw std::runtime_error("HBM write exceeds KV region " + id);
      }
      ++state.kv_pending[key];
      SubmitDetailed(rank, region.address + (has_scaling ? 0 : offset), write_bytes, true, now, HbmTraffic::Kv,
                     [this, rank, key, request]() {
        CompleteRequestKvWrite(rank, request, key);
        if (request) NotifyRequestDrained(rank, *request);
      });
      continue;
    }
    counters_[rank].hbm_write_bytes += tensor->bytes;
    if (!audit_only) {
      std::string key = id.substr(0, id.size() - suffix.size());
      const std::string prefill = ".prefill";
      if (key.size() >= prefill.size() &&
          key.compare(key.size() - prefill.size(), prefill.size(), prefill) == 0) {
        key.erase(key.size() - prefill.size());
      }
      kv_writes_[rank][key + ".read"] = AdvanceWrite(rank, tensor->bytes, now);
    }
  }
}

void MemoryRouter::AuditOpInputs(const Dataflow::OpSpec& op, uint32_t rank) {
  if (!enabled_ || rank >= total_ranks_ || rank >= manifests_.size() ||
      manifests_[rank] == nullptr) {
    return;
  }
  const Dataflow::Manifest& manifest = *manifests_[rank];
  for (size_t i = 0; i < op.inputs.size(); ++i) {
    const Dataflow::TensorSpec* tensor = manifest.FindTensor(op.inputs[i]);
    if (tensor == nullptr) {
      throw std::runtime_error("dataflow op " + op.id +
                               " references unknown tensor " + op.inputs[i]);
    }
    counters_[rank].hbm_read_bytes += tensor->bytes +
                                      tensor->bytes_per_pass * passes_[rank];
    if (tensor->home == "hbm") {
      if (tensor->lifetime != Dataflow::Lifetime::Persistent) {
        counters_[rank].activation_reads++;
      }
    } else if (tensor->home == "hbf") {
      counters_[rank].weight_hits++;
    }
  }
}

bool MemoryRouter::EnsureOpInputsReady(
    const Dataflow::OpSpec& op, uint32_t rank, Tick now, Sys* sys,
    const std::function<void()>& callback, Tick* ready_tick,
    std::optional<uint32_t> pass, std::optional<uint64_t> request,
    const BatchScaling* scaling) {
  if (ready_tick != nullptr) {
    *ready_tick = now;
  }
  if (!enabled_ || rank >= total_ranks_ || rank >= manifests_.size() ||
      manifests_[rank] == nullptr) {
    return true;
  }
  const Dataflow::Manifest& manifest = *manifests_[rank];
  const auto op_pass = pass.value_or(passes_[rank]);
  if (detailed()) return EnsureDetailedInputs(op, rank, now, op_pass, callback, request, scaling);
  if (request) throw std::logic_error("request tensors need detailed Dataflow");
  Tick ready = now;
  // Earliest and latest gating input. Their difference is the window compute
  // may be pulled into; `note` keeps both in step with `ready`.
  Tick first_ready = now;
  bool have_gating_input = false;
  const std::function<void(Tick)> note = [&](Tick tick) {
    if (!have_gating_input || tick < first_ready) {
      first_ready = tick;
    }
    have_gating_input = true;
    ready = std::max(ready, tick);
  };
  std::vector<HBF::WeightBlock> blocks;
  // Chunked weight tensors are fetched one by one so each reports its own
  // ready tick; the merged batch below cannot express that cadence.
  uint64_t chunk_fetched_bytes = 0;
  bool chunk_input = false;
  const auto bill_hybrid_read = [&](uint64_t bytes, Tick arrival) {
    if (!activation_blocking_ || !hbm_weight_billing_) {
      return arrival;
    }
    counters_[rank].hbm_read_bytes += bytes;
    return AdvanceRead(rank, bytes, arrival);
  };

  for (size_t i = 0; i < op.inputs.size(); ++i) {
    const Dataflow::TensorSpec* tensor = manifest.FindTensor(op.inputs[i]);
    if (tensor == nullptr) {
      throw std::runtime_error("dataflow op " + op.id +
                               " references unknown tensor " + op.inputs[i]);
    }
    if (tensor->home == "hbm") {
      const Tick read_ready = ConsumeTensorRead(*tensor, rank, now, op_pass);
      if (activation_blocking_) {
        note(read_ready);
      }
      continue;
    }
    if (tensor->home == "hbf") {
      if (!HBF::NodeHBFManager::Instance().enabled() ||
          HBF::NodeHBFManager::Instance().is_hbm_only()) {
        // HBM_ONLY keeps every weight resident; no HBF traffic is produced.
        counters_[rank].weight_hits++;
        if (hbm_weight_billing_) {
          // Resident is not free: the op still streams the weight bytes out of
          // HBM, and at b=1 that read is the binding term of the step. Bill it
          // on the same per-rank calendar as activations and gate the op on it,
          // since a matmul cannot start before its weights arrive.
          const Tick read_ready = ConsumeTensorRead(*tensor, rank, now, op_pass);
          note(read_ready);
        }
        continue;
      }
      uint64_t layer = 0;
      uint64_t block_id = 0;
      if (!ParseWeightTensorId(tensor->id, &layer, &block_id)) {
        throw std::runtime_error("dataflow tensor " + tensor->id +
                                 " is not a weight block");
      }
      std::map<std::string, Tick>& pending = prefetched_[rank];
      std::map<std::string, Tick>::iterator prefetched =
          pending.find(tensor->id);
      if (prefetched != pending.end()) {
        if (prefetched->second <= now) {
          counters_[rank].prefetch_useful++;
          counters_[rank].prefetch_useful_bytes += tensor->bytes;
        } else {
          counters_[rank].prefetch_late++;
          counters_[rank].prefetch_late_bytes += tensor->bytes;
        }
        pending.erase(prefetched);
      }
      HBF::WeightBlock block;
      if (!HBF::NodeHBFManager::Instance().FindBlock(layer, block_id, rank,
                                                     &block)) {
        throw std::runtime_error("dataflow tensor " + tensor->id +
                                 " has no HBF weight block for rank " +
                                 std::to_string(rank));
      }
      if (tensor->chunk_count > 1) {
        // One page-aligned slice of the block: own cache key, own fetch, own
        // ready tick. The op still waits for the last slice before its compute
        // *finishes*, but not before it starts (see the alpha gate below).
        if (block.block_id >= kChunkKeyStride) {
          throw std::runtime_error(
              "dataflow tensor " + tensor->id + " block id " +
              Uint(block.block_id) + " exceeds the chunk key stride");
        }
        if (HBF::NodeHBFManager::Instance().params().page_size_bytes !=
            kChunkPageBytes) {
          throw std::runtime_error(
              "chunked weight tensor " + tensor->id +
              " needs page_size_bytes " + Uint(kChunkPageBytes) +
              " to match the generator, got " +
              Uint(HBF::NodeHBFManager::Instance()
                      .params()
                      .page_size_bytes));
        }
        const HBF::WeightBlock chunk = MakeChunkBlock(block, *tensor);
        std::vector<HBF::WeightBlock> single(1, chunk);
        Tick chunk_ready = now;
        uint64_t fetched = 0;
        HBF::NodeHBFManager::Instance().EnsureBlocksReady(
            single, rank, now, &chunk_ready, &fetched, false, FillWriter(rank));
        // The dataflow path has no post-compute release hook, so a chunk would
        // otherwise pin one cache entry per layer for the whole run.
        HBF::NodeHBFManager::Instance().UnpinBlock(chunk.block_id, rank);
        chunk_input = true;
        chunk_fetched_bytes += fetched;
        note(bill_hybrid_read(chunk.bytes, chunk_ready));
        continue;
      }
      blocks.push_back(block);
      continue;
    }
    throw std::runtime_error("dataflow tensor " + tensor->id + " home " +
                             tensor->home +
                             " is not implemented in schema v1 "
                             "(CpuDramTier/RemoteTier unsupported)");
  }

  if (!blocks.empty()) {
    Tick hbf_ready = now;
    uint64_t fetched_bytes = 0;
    HBF::NodeHBFManager::Instance().EnsureBlocksReady(
        blocks, rank, now, &hbf_ready, &fetched_bytes, false, FillWriter(rank));
    uint64_t bytes = 0;
    for (const auto& block : blocks) {
      bytes += block.bytes;
    }
    note(bill_hybrid_read(bytes, hbf_ready));
    if (fetched_bytes > 0) {
      counters_[rank].weight_fetches++;
    } else {
      counters_[rank].weight_hits++;
    }
  }
  if (chunk_input) {
    if (chunk_fetched_bytes > 0) {
      counters_[rank].weight_fetches++;
    } else {
      counters_[rank].weight_hits++;
    }
  }

  // Intra-op overlap. `alpha * compute` of the wait may be hidden behind the
  // compute itself, which turns the serial finish (last + compute) into
  // max(first + compute, last). Alpha stays a pure bound unless the manifest
  // actually publishes a spread by chunking: one indivisible block has no
  // evidence of partial availability, so there alpha is the A/B knob only.
  // Calendars, byte counts and counters are untouched either way.
  if (op_overlap_alpha_ > 0.0 && have_gating_input && ready > now) {
    const Tick spread = ready > first_ready ? ready - first_ready : 0;
    uint64_t overlap = static_cast<uint64_t>(
        op_overlap_alpha_ * static_cast<double>(op.compute_ns));
    if (spread > 0 && overlap > spread) {
      overlap = spread;
    }
    const uint64_t wait = ready - now;
    if (overlap > wait) {
      overlap = wait;
    }
    ready = ready - overlap;
  }

  if (ready_tick != nullptr) {
    *ready_tick = ready;
  }
  if (ready <= now || !callback) {
    return ready <= now;
  }
  counters_[rank].op_waits++;
  counters_[rank].op_wait_ns += (ready - now);
  if (sys == nullptr) {
    throw std::runtime_error("dataflow completion requires a Sys");
  }
  const Tick delay = ready - now;
  if (delay > static_cast<Tick>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("dataflow completion delay exceeds Sys range");
  }
  sys->register_event(new RouterCompletionEvent(callback),
                      EventType::HBF_Read_Complete, nullptr,
                      static_cast<int>(delay));
  return false;
}

void MemoryRouter::PrefetchOp(const Dataflow::OpSpec& op, uint32_t rank,
                              Tick now, Tick consumer_est) {
  if (!enabled_ || rank >= total_ranks_ || rank >= manifests_.size() ||
      manifests_[rank] == nullptr) {
    return;
  }
  const char* prefetch_env = std::getenv("SIMAI_DATAFLOW_PREFETCH");
  if (prefetch_env != nullptr && std::string(prefetch_env) == "0") {
    return;
  }
  auto& manager = HBF::NodeHBFManager::Instance();
  if (!manager.enabled()) return;
  if (detailed() && detailed_ranks_[rank]->staging_slot_bytes) {
    for (const auto& id : op.inputs) {
      const auto* tensor = manifests_[rank]->FindTensor(id);
      if (!tensor || (tensor->home != "hbf" && tensor->home != "cpu")) continue;
      uint64_t layer, block_id;
      HBF::WeightBlock block;
      if (!ParseWeightTensorId(id, &layer, &block_id) ||
          !manager.FindBlock(layer, block_id, rank, &block)) {
        throw std::runtime_error("prefetch missing weight placement for " + id);
      }
      if (tensor->chunk_count > 1) block = MakeChunkBlock(block, *tensor);
      DetailedWeight(rank, block, true, {});
      break;
    }
    return;
  }
  if (manager.is_hbm_only()) return;
  // Without HBM cache capacity the fetched block cannot stay resident, so a
  // prefetch would only duplicate the consumer read.
  if (HBF::NodeHBFManager::Instance().params().hbm_cache_capacity_bytes_per_gpu ==
      0) {
    return;
  }
  const Dataflow::Manifest& manifest = *manifests_[rank];
  std::vector<HBF::WeightBlock> blocks;
  std::vector<std::string> tensor_ids;
  uint64_t total_bytes = 0;
  for (size_t i = 0; i < op.inputs.size(); ++i) {
    const Dataflow::TensorSpec* tensor = manifest.FindTensor(op.inputs[i]);
    if (tensor == nullptr || tensor->home != "hbf") {
      continue;
    }
    uint64_t layer = 0;
    uint64_t block_id = 0;
    if (!ParseWeightTensorId(tensor->id, &layer, &block_id)) {
      continue;
    }
    HBF::WeightBlock block;
    if (!HBF::NodeHBFManager::Instance().FindBlock(layer, block_id, rank,
                                                   &block)) {
      continue;
    }
    // Prefetch is whole-request granularity, so a chunked op still admits all
    // of its slices at once; the ids and cache keys must match what the
    // consumer will look up, otherwise every prefetch reads as wasted.
    if (tensor->chunk_count > 1) {
      if (block.block_id >= kChunkKeyStride) {
        throw std::runtime_error(
            "dataflow tensor " + tensor->id + " block id " +
            Uint(block.block_id) + " exceeds the chunk key stride");
      }
      block = MakeChunkBlock(block, *tensor);
    }
    blocks.push_back(block);
    tensor_ids.push_back(tensor->id);
    total_bytes += block.bytes;
  }
  if (blocks.empty()) {
    return;
  }
  const char* ratio_env = std::getenv("SIMAI_PREFETCH_LEAD_RATIO");
  const double lead_ratio = ratio_env != nullptr ? std::atof(ratio_env) : 0.5;
  const double host_bytes_per_ns =
      HBF::NodeHBFManager::Instance().params().host_interface_read_bandwidth_Bps /
      1e9;
  const uint64_t window =
      consumer_est > now ? static_cast<uint64_t>(consumer_est - now) : 0;
  uint64_t free = 0;
  if (detailed()) {
    for (const auto& region : detailed_ranks_[rank]->cache_free) free += region.second;
  } else {
    free = HBF::NodeHBFManager::Instance().cache_free_bytes(rank);
  }
  const PrefetchDecision decision = PrefetchScheduler::Evaluate(
      total_bytes, free,
      detailed() ? 0 : HBF::NodeHBFManager::Instance().cache_evictable_bytes(rank, now),
      window, host_bytes_per_ns, lead_ratio);
  if (!decision.issue) {
    return;
  }

  if (detailed()) {
    for (const auto& block : blocks) DetailedWeight(rank, block, true, {});
    return;
  }
  Tick ready = now;
  uint64_t fetched_bytes = 0;
  HBF::NodeHBFManager::Instance().EnsureBlocksReady(
      blocks, rank, now, &ready, &fetched_bytes, true, FillWriter(rank));
  if (fetched_bytes == 0) {
    return;
  }
  counters_[rank].prefetch_issued++;
  counters_[rank].prefetch_issued_bytes += fetched_bytes;
  for (size_t i = 0; i < tensor_ids.size(); ++i) {
    prefetched_[rank][tensor_ids[i]] = ready;
  }
}

bool MemoryRouter::PrefetchLookahead(uint32_t rank, const std::string& key,
                                     uint64_t address, uint64_t bytes, bool kv,
                                     Tick now, Tick consumer_est) {
  auto& state = *detailed_ranks_.at(rank);
  auto& counters = counters_[rank];
  if (!bytes || state.lookahead.count(key)) {
    return false;
  }
  const uint64_t limit = kv ? state.lookahead_kv_limit : state.lookahead_weight_limit;
  uint64_t& used = kv ? state.lookahead_kv_used : state.lookahead_weight_used;
  if (limit == 0 || bytes > limit || used + bytes > limit) {
    return false;
  }
  const double bandwidth = manifests_[rank]->HbmReadBandwidthBps();
  if (bandwidth <= 0.0) {
    return false;
  }
  // A zero window means the manifest carries no compute estimate for that
  // layer; issuing there is a demand read in disguise, so reject it and keep
  // the issued/useful accounting honest.
  const uint64_t need = static_cast<uint64_t>(
      std::ceil(static_cast<double>(bytes) * 1e9 / bandwidth));
  const Tick window = consumer_est > now ? consumer_est - now : 0;
  if (window == 0 ||
      static_cast<double>(need) * prefetch_lead_ratio_ > static_cast<double>(window)) {
    return false;
  }
  DetailedHbmRank::Lookahead entry;
  entry.bytes = bytes;
  entry.address = address;
  entry.kv = kv;
  state.lookahead.emplace(key, entry);
  used += bytes;
  state.lookahead_bytes += bytes;
  state.lookahead_peak = std::max(state.lookahead_peak, state.lookahead_bytes);
  counters.lookahead_peak_bytes = std::max(counters.lookahead_peak_bytes,
                                           state.lookahead_peak);
  if (kv) {
    ++counters.kv_prefetch_issued;
    counters.kv_prefetch_issued_bytes += bytes;
  } else {
    ++counters.weight_prefetch_issued;
    counters.weight_prefetch_issued_bytes += bytes;
  }
  SubmitDetailed(rank, address, bytes, false, now,
                 kv ? HbmTraffic::Kv : HbmTraffic::Weight,
                 [this, rank, key]() {
                   auto& st = *detailed_ranks_[rank];
                   auto it = st.lookahead.find(key);
                   if (it == st.lookahead.end()) return;
                   it->second.done = true;
                   it->second.ready = Sys::boostedTick();
                   auto waiters = std::move(it->second.waiters);
                   it->second.waiters.clear();
                   for (auto& waiter : waiters) waiter();
                 },
                 kv ? "kv:prefetch" : "weight:prefetch");
  return true;
}

void MemoryRouter::PrefetchNextOp(const Dataflow::OpSpec& op, uint32_t rank,
                                  Tick now, Tick consumer_est,
                                  uint32_t consumer_pass,
                                  std::optional<uint64_t> request) {
  if (!enabled_ || rank >= total_ranks_ || rank >= manifests_.size() ||
      manifests_[rank] == nullptr) {
    return;
  }
  if (!EnvFlagDefaultOn("SIMAI_DATAFLOW_PREFETCH")) {
    return;
  }
  auto& manager = HBF::NodeHBFManager::Instance();
  if (!manager.enabled()) return;
  if (!prefetch_full_ || !detailed() || !detailed_ranks_[rank]) {
    // Historical policy: one HBF block per op with one in flight, no lookahead.
    PrefetchOp(op, rank, now, consumer_est);
    return;
  }
  const Dataflow::Manifest& manifest = *manifests_[rank];
  const bool hbf_backed = !manager.is_hbm_only();
  if (!hbf_backed) {
    // Pure-HBM ratios keep the legacy path: their resident-weight reads already
    // saturate the layer head, and issuing a whole layer of lookaheads there
    // measurably regresses throughput (0:6 T -14% in the 2026-12 retest).
    PrefetchOp(op, rank, now, consumer_est);
    return;
  }
  for (const auto& id : op.inputs) {
    const Dataflow::TensorSpec* tensor = manifest.FindTensor(id);
    if (tensor == nullptr) continue;
    if (hbf_backed && (tensor->home == "hbf" || tensor->home == "cpu")) {
      uint64_t layer = 0;
      uint64_t block_id = 0;
      HBF::WeightBlock block;
      if (!ParseWeightTensorId(id, &layer, &block_id) ||
          !manager.FindBlock(layer, block_id, rank, &block)) {
        throw std::runtime_error("prefetch missing weight placement for " + id);
      }
      if (tensor->chunk_count > 1) block = MakeChunkBlock(block, *tensor);
      // Staging admits what fits; a full staging area ends the HBF sweep.
      DetailedWeight(rank, block, true, {});
      continue;
    }
    const bool kv = id.compare(0, 3, "kv.") == 0;
    const bool is_weight = id.compare(0, 3, "w.l") == 0;
    if (!kv && !is_weight) continue;
    if (tensor->home != "hbm") continue;
    uint64_t bytes = tensor->bytes + tensor->bytes_per_pass * consumer_pass;
    if (!bytes) continue;
    const auto& tensors = detailed_ranks_[rank]->Request(request).tensors;
    const auto region = tensors.find(kv ? KvKey(id) : id);
    if (region == tensors.end()) continue;
    PrefetchLookahead(rank, id, region->second.address, bytes, kv, now, consumer_est);
  }
}

void MemoryRouter::WriteStats() {
  if (!enabled_ || stats_written_) {
    return;
  }
  const char* path = std::getenv("SIMAI_DATAFLOW_STATS");
  if (path == nullptr || std::string(path).empty()) {
    return;
  }
  WriteStatsLocked(path);
  if (detailed()) WriteDetailedStats(std::string(path) + ".hbm.csv");
  stats_written_ = true;
}

void MemoryRouter::WriteStatsLocked(const std::string& path) {
  std::ofstream output(path.c_str());
  if (!output.good()) {
    std::cerr << "[dataflow] cannot write stats CSV: " << path << std::endl;
    return;
  }
  std::vector<std::string> header;
  header.push_back("model_version");
  header.push_back("row_type");
  header.push_back("rank");
  header.push_back("hbm_read_bytes");
  header.push_back("hbm_write_bytes");
  header.push_back("hbm_read_busy_ns");
  header.push_back("hbm_write_busy_ns");
  header.push_back("activation_reads");
  header.push_back("weight_hits");
  header.push_back("weight_fetches");
  header.push_back("op_waits");
  header.push_back("op_wait_ns");
  header.push_back("prefetch_issued");
  header.push_back("prefetch_useful");
  header.push_back("prefetch_late");
  header.push_back("prefetch_wasted");
  header.push_back("prefetch_issued_bytes");
  header.push_back("prefetch_useful_bytes");
  header.push_back("prefetch_late_bytes");
  header.push_back("prefetch_wasted_bytes");
  header.push_back("prefetch_evicted_bytes");
  header.push_back("prefetch_balance_bytes");
  header.push_back("kv_prefetch_issued");
  header.push_back("kv_prefetch_useful");
  header.push_back("kv_prefetch_late");
  header.push_back("kv_prefetch_wasted");
  header.push_back("kv_prefetch_issued_bytes");
  header.push_back("kv_prefetch_useful_bytes");
  header.push_back("kv_prefetch_late_bytes");
  header.push_back("kv_prefetch_wasted_bytes");
  header.push_back("weight_prefetch_issued");
  header.push_back("weight_prefetch_useful");
  header.push_back("weight_prefetch_late");
  header.push_back("weight_prefetch_wasted");
  header.push_back("weight_prefetch_issued_bytes");
  header.push_back("weight_prefetch_useful_bytes");
  header.push_back("weight_prefetch_late_bytes");
  header.push_back("weight_prefetch_wasted_bytes");
  header.push_back("lookahead_peak_bytes");
  output << JoinFields(header) << "\n";
  for (uint32_t rank = 0; rank < counters_.size(); ++rank) {
    RouterCounters& c = counters_[rank];
    if (detailed() && detailed_ranks_[rank]) {
      for (const auto& entry : detailed_ranks_[rank]->weights) {
        if (!entry.second.prefetched) continue;
        ++c.prefetch_wasted;
        c.prefetch_wasted_bytes += entry.second.payload;
      }
      // Lookahead entries that never got consumed before the run ended.
      for (const auto& entry : detailed_ranks_[rank]->lookahead) {
        if (entry.second.kv) {
          ++c.kv_prefetch_wasted;
          c.kv_prefetch_wasted_bytes += entry.second.bytes;
        } else {
          ++c.weight_prefetch_wasted;
          c.weight_prefetch_wasted_bytes += entry.second.bytes;
        }
      }
    } else {
      // Any prefetched tensor still pending at simulation end was never consumed.
      uint64_t unconsumed_bytes = 0;
      const Dataflow::Manifest* manifest =
          rank < manifests_.size() ? manifests_[rank] : nullptr;
      std::map<std::string, Tick>& pending = prefetched_[rank];
      for (std::map<std::string, Tick>::const_iterator it = pending.begin();
           it != pending.end(); ++it) {
        const Dataflow::TensorSpec* tensor =
            manifest != nullptr ? manifest->FindTensor(it->first) : nullptr;
        if (tensor != nullptr) {
          unconsumed_bytes += tensor->bytes;
        }
      }
      c.prefetch_wasted_bytes = unconsumed_bytes;
      c.prefetch_evicted_bytes =
          HBF::NodeHBFManager::Instance().wasted_prefetch_bytes(rank);
    }
    const uint64_t accounted = c.prefetch_useful_bytes +
                               c.prefetch_late_bytes + c.prefetch_wasted_bytes;
    c.prefetch_balance_bytes =
        c.prefetch_issued_bytes > accounted
            ? c.prefetch_issued_bytes - accounted
            : accounted - c.prefetch_issued_bytes;
    // Lookahead conservation: every issued byte is useful, late or wasted.
    const auto check_lookahead = [rank](const char* tag, uint64_t issued,
                                        uint64_t useful, uint64_t late,
                                        uint64_t wasted) {
      if (issued != useful + late + wasted) {
        std::cerr << "[dataflow] rank " << rank << " " << tag
                  << " lookahead conservation broken: issued=" << issued
                  << " useful=" << useful << " late=" << late
                  << " wasted=" << wasted << std::endl;
      }
    };
    check_lookahead("kv", c.kv_prefetch_issued_bytes, c.kv_prefetch_useful_bytes,
                    c.kv_prefetch_late_bytes, c.kv_prefetch_wasted_bytes);
    check_lookahead("weight", c.weight_prefetch_issued_bytes,
                    c.weight_prefetch_useful_bytes, c.weight_prefetch_late_bytes,
                    c.weight_prefetch_wasted_bytes);
    std::string conservation_error;
    if (!PrefetchScheduler::CheckConservation(
            c.prefetch_issued_bytes, c.prefetch_useful_bytes,
            c.prefetch_late_bytes, c.prefetch_wasted_bytes, 0,
            &conservation_error)) {
      std::cerr << "[dataflow] rank " << rank << " " << conservation_error
                << std::endl;
    }
    std::vector<std::string> row;
    row.push_back("schema-v1");
    row.push_back("rank");
    row.push_back(Uint(rank));
    row.push_back(Uint(c.hbm_read_bytes));
    row.push_back(Uint(c.hbm_write_bytes));
    row.push_back(Uint(c.hbm_read_busy_ns));
    row.push_back(Uint(c.hbm_write_busy_ns));
    row.push_back(Uint(c.activation_reads));
    row.push_back(Uint(c.weight_hits));
    row.push_back(Uint(c.weight_fetches));
    row.push_back(Uint(c.op_waits));
    row.push_back(Uint(c.op_wait_ns));
    row.push_back(Uint(c.prefetch_issued));
    row.push_back(Uint(c.prefetch_useful));
    row.push_back(Uint(c.prefetch_late));
    row.push_back(Uint(c.prefetch_wasted));
    row.push_back(Uint(c.prefetch_issued_bytes));
    row.push_back(Uint(c.prefetch_useful_bytes));
    row.push_back(Uint(c.prefetch_late_bytes));
    row.push_back(Uint(c.prefetch_wasted_bytes));
    row.push_back(Uint(c.prefetch_evicted_bytes));
    row.push_back(Uint(c.prefetch_balance_bytes));
    row.push_back(Uint(c.kv_prefetch_issued));
    row.push_back(Uint(c.kv_prefetch_useful));
    row.push_back(Uint(c.kv_prefetch_late));
    row.push_back(Uint(c.kv_prefetch_wasted));
    row.push_back(Uint(c.kv_prefetch_issued_bytes));
    row.push_back(Uint(c.kv_prefetch_useful_bytes));
    row.push_back(Uint(c.kv_prefetch_late_bytes));
    row.push_back(Uint(c.kv_prefetch_wasted_bytes));
    row.push_back(Uint(c.weight_prefetch_issued));
    row.push_back(Uint(c.weight_prefetch_useful));
    row.push_back(Uint(c.weight_prefetch_late));
    row.push_back(Uint(c.weight_prefetch_wasted));
    row.push_back(Uint(c.weight_prefetch_issued_bytes));
    row.push_back(Uint(c.weight_prefetch_useful_bytes));
    row.push_back(Uint(c.weight_prefetch_late_bytes));
    row.push_back(Uint(c.weight_prefetch_wasted_bytes));
    row.push_back(Uint(c.lookahead_peak_bytes));
    output << JoinFields(row) << "\n";
  }
}

const RouterCounters& MemoryRouter::counters(uint32_t rank) const {
  if (rank >= counters_.size()) {
    return kEmptyCounters;
  }
  return counters_[rank];
}

}  // namespace Memory
}  // namespace AstraSim
