#include "astra-sim/system/hbf/NodeHBFPool.hh"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "astra-sim/system/Callable.hh"
#include "astra-sim/system/Sys.hh"

namespace AstraSim {
namespace HBF {
namespace {

class HBFCompletionEvent : public Callable {
 public:
  explicit HBFCompletionEvent(const std::function<void()>& callback)
      : callback_(callback) {}

  void call(EventType type, CallData* data) {
    (void)type;
    (void)data;
    if (std::getenv("SIMAI_INFERENCE_TRACE") != nullptr) {
      std::cout << "[trace] hbf_complete tick=" << Sys::boostedTick()
                << std::endl;
    }
    callback_();
    delete this;
  }

 private:
  std::function<void()> callback_;
};

uint64_t SafeAdd(uint64_t left, uint64_t right) {
  if (right > std::numeric_limits<uint64_t>::max() - left) {
    return std::numeric_limits<uint64_t>::max();
  }
  return left + right;
}

}  // namespace

NodeHBFPool::NodeHBFPool(const HBFParams& params, Tick now)
    : params_(params), controller_(params) {
  (void)now;
  if (params_.CpuTierConfigured()) {
    cpu_.reset(new CpuDramTier(params_, params_.gpus_per_node));
  }
}

HBFServiceResult NodeHBFPool::ScheduleRead(
    uint32_t local_rank, const std::vector<WeightBlock>& blocks, Tick now) {
  return controller_.ScheduleRead(local_rank, blocks, now);
}

HBFServiceResult NodeHBFPool::ScheduleWrite(uint32_t local_rank, uint64_t bytes,
                                            Tick now) {
  return controller_.ScheduleWrite(local_rank, bytes, now);
}

CpuReadResult NodeHBFPool::ScheduleCpuRead(uint32_t local_rank, uint64_t bytes,
                                           Tick now) {
  if (!cpu_) {
    throw std::runtime_error(
        "CPU tier read requested but the tier is not configured "
        "(cpu_tier_capacity_bytes_per_node / cpu_tier_read_bandwidth_Bps / "
        "cpu_link_read_bandwidth_Bps)");
  }
  return cpu_->ScheduleRead(local_rank, bytes, now);
}

NodeHBFManager& NodeHBFManager::Instance() {
  static NodeHBFManager manager;
  return manager;
}

NodeHBFManager::NodeHBFManager()
    : initialized_(false),
      enabled_(false),
      capacity_feasible_(true),
      stats_written_(false) {}

bool NodeHBFManager::ResolveFromEnvironment(uint32_t total_ranks,
                                            uint32_t gpus_per_node) {
  const char* config_path = std::getenv("SIMAI_HBF_CONFIG");
  if (config_path == nullptr || config_path[0] == '\0') {
    params_.total_ranks = total_ranks;
    params_.gpus_per_node = gpus_per_node;
    enabled_ = false;
    return false;
  }

  std::string error;
  std::vector<std::string> warnings;
  HBFParams params;
  if (!LoadHBFParams(config_path, &params, &warnings, &error)) {
    throw std::runtime_error("Failed to load SIMAI_HBF_CONFIG: " + error);
  }
  for (size_t i = 0; i < warnings.size(); ++i) {
    std::cerr << "[HBF] warning: " << warnings[i] << std::endl;
  }
  params.total_ranks = total_ranks;
  params.gpus_per_node = gpus_per_node;
  params_ = params;

  const char* stats_override = std::getenv("SIMAI_HBF_STATS");
  if (stats_override != nullptr && stats_override[0] != '\0') {
    params_.stats_csv = stats_override;
  }
  // The CPU tier writes its own file; the runner redirects it per phase the
  // same way it redirects hbf_stats.csv.
  const char* cpu_stats_override = std::getenv("SIMAI_CPU_TIER_STATS");
  if (cpu_stats_override != nullptr && cpu_stats_override[0] != '\0') {
    params_.cpu_tier_stats_csv = cpu_stats_override;
  }

  // Price the HBM budget before anything else decides feasibility: the same
  // arithmetic the generator's precheck used, re-added from declared terms.
  hbm_ledger_ = ComputeHbmLedger(params_);

  if (params_.mode == MemoryMode::DISABLED) {
    enabled_ = false;
    return false;
  }
  if (params_.mode == MemoryMode::HBM_HBF_HYBRID &&
      params_.hbm_cache_capacity_bytes_per_gpu == 0 && !params_.CpuTierConfigured()) {
    throw std::runtime_error(
        "HBM_HBF_HYBRID requires hbm_cache_capacity_bytes_per_gpu > 0");
  }

  const uint32_t node_count =
      (total_ranks + gpus_per_node - 1) / gpus_per_node;
  for (uint32_t node = 0; node < node_count; ++node) {
    HBFParams local_params = params_;
    local_params.total_ranks = gpus_per_node;
    pools_.push_back(new NodeHBFPool(local_params, 0));
  }
  for (uint32_t rank = 0; rank < total_ranks; ++rank) {
    const uint64_t cache_capacity =
        params_.mode == MemoryMode::HBM_HBF_HYBRID
            ? params_.hbm_cache_capacity_bytes_per_gpu
            : 0;
    caches_.push_back(new GPUWeightCache(cache_capacity, 0));
    WeightPlacement* placement = new WeightPlacement();
    if ((params_.mode != MemoryMode::HBM_ONLY || params_.CpuTierConfigured()) &&
        !placement->LoadRank(params_.weight_manifest_dir, rank,
                             params_.page_size_bytes, &error)) {
      throw std::runtime_error("Failed to load HBF weight placement: " + error);
    }
    if (params_.mode == MemoryMode::HBF_ONLY &&
        params_.staging_bytes_per_gpu > 0 &&
        placement->max_block_bytes() > params_.staging_bytes_per_gpu) {
      capacity_feasible_ = false;
    }
    placements_.push_back(placement);
  }
  layer_wait_start_.assign(total_ranks, 0);

  // HBF capacity is charged on HBF-resident bytes only; host-resident blocks
  // are bounded by the CPU tier capacity instead.
  std::vector<uint64_t> node_bytes(node_count, 0);
  std::vector<uint64_t> node_cpu_bytes(node_count, 0);
  for (uint32_t rank = 0; rank < total_ranks; ++rank) {
    const uint32_t node = rank / gpus_per_node;
    const uint64_t hbf_bytes = placements_[rank]->hbf_bytes();
    if (hbf_bytes > std::numeric_limits<uint64_t>::max() - node_bytes[node]) {
      node_bytes[node] = std::numeric_limits<uint64_t>::max();
    } else {
      node_bytes[node] += hbf_bytes;
    }
    const uint64_t cpu_bytes = placements_[rank]->cpu_bytes();
    if (cpu_bytes > 0 && !params_.CpuTierConfigured()) {
      throw std::runtime_error(
          "weight manifest places " + std::to_string(cpu_bytes) +
          " bytes on tier cpu, but the CPU tier is not configured");
    }
    if (cpu_bytes >
        std::numeric_limits<uint64_t>::max() - node_cpu_bytes[node]) {
      node_cpu_bytes[node] = std::numeric_limits<uint64_t>::max();
    } else {
      node_cpu_bytes[node] += cpu_bytes;
    }
    if (pools_[node]->cpu_tier() != nullptr) {
      pools_[node]->cpu_tier()->SetDramResidentBytes(node_cpu_bytes[node]);
      pools_[node]->cpu_tier()->SetRankResidentBytes(LocalRankOf(rank), cpu_bytes);
    }
  }
  for (uint32_t node = 0; node < node_count; ++node) {
    const uint64_t hbf_capacity = params_.mode == MemoryMode::HBM_ONLY
        ? 0 : params_.CapacityPerNodeBytes();
    if (node_bytes[node] > hbf_capacity) {
      capacity_feasible_ = false;
    }
    if (node_cpu_bytes[node] > params_.cpu_tier_capacity_bytes_per_node) {
      capacity_feasible_ = false;
    }
  }
  enabled_ = true;
  WarnHbmLedger();
  return true;
}

void NodeHBFManager::Initialize(uint32_t total_ranks,
                                uint32_t gpus_per_node) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    if (params_.total_ranks != total_ranks ||
        params_.gpus_per_node != gpus_per_node) {
      throw std::runtime_error(
          "HBF manager was initialized with inconsistent rank topology");
    }
    return;
  }
  if (total_ranks == 0 || gpus_per_node == 0) {
    throw std::runtime_error("HBF manager requires positive ranks per node");
  }
  ResolveFromEnvironment(total_ranks, gpus_per_node);
  initialized_ = true;
  if (enabled_ && (!params_.stats_csv.empty() ||
                   !CapacityStatsPath().empty())) {
    std::atexit([]() { NodeHBFManager::Instance().WriteStats(); });
  }
}

HBFServiceResult NodeHBFManager::SubmitBlocks(
    uint32_t rank, const std::vector<WeightBlock>& blocks, Tick now,
    bool prefetch, const std::function<Tick(uint64_t, Tick)>& fill,
    bool reserve_cache) {
  HBFServiceResult result = pools_[NodeOf(rank)]->ScheduleRead(
      LocalRankOf(rank), blocks, now);

  GPUWeightCache* cache = caches_[rank];
  for (size_t i = 0; reserve_cache && i < blocks.size(); ++i) {
    Tick ready_tick =
        i < result.blocks.size() ? result.blocks[i].ready_tick
                                 : result.ready_tick;
    if (fill) {
      ready_tick = fill(blocks[i].bytes, ready_tick);
      result.ready_tick = std::max(result.ready_tick, ready_tick);
    }
    cache->Reserve(blocks[i].block_id, blocks[i].bytes, ready_tick, now,
                   prefetch);
  }
  HBFCounters* counters = cache->mutable_counters();
  counters->requests++;
  counters->read_bytes = SafeAdd(counters->read_bytes, result.requested_bytes);
  counters->unique_pages =
      SafeAdd(counters->unique_pages, result.unique_pages);
  counters->page_buffer_hits =
      SafeAdd(counters->page_buffer_hits, result.page_buffer_hits);
  counters->inflight_page_hits =
      SafeAdd(counters->inflight_page_hits, result.pending_fill_waits);
  if (prefetch) {
    counters->prefetch_requests++;
    counters->prefetch_bytes =
        SafeAdd(counters->prefetch_bytes, result.requested_bytes);
  } else {
    counters->consumer_requests++;
  }
  return result;
}

bool NodeHBFManager::EnsureLayerReady(uint64_t layer_id, uint32_t rank,
                                      Tick now, Sys* sys,
                                      const std::function<void()>& callback) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || params_.mode == MemoryMode::HBM_ONLY) {
    return true;
  }
  if (rank >= placements_.size()) {
    throw std::runtime_error("HBF request rank has no weight placement");
  }
  if (!capacity_feasible_) {
    throw std::runtime_error(
        "weight placement exceeds the configured capacity (HBF or CPU tier); "
        "see capacity_per_stack_bytes and cpu_tier_capacity_bytes_per_node");
  }

  const std::vector<WeightBlock>& blocks = placements_[rank]->BlocksFor(layer_id);
  if (blocks.empty()) {
    return true;
  }

  std::vector<WeightBlock> missing;
  missing.reserve(blocks.size());
  std::vector<WeightBlock> cpu_blocks;
  Tick ready_tick = now;
  bool all_resident = true;
  GPUWeightCache* cache = caches_[rank];
  HBFCounters* counters = cache->mutable_counters();
  counters->layer_cache_requests++;
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].tier == WeightTier::CPU) {
      // Host-resident blocks bypass the HBM weight cache entirely: they are
      // read from DRAM on every use, so they are never "resident".
      cpu_blocks.push_back(blocks[i]);
      continue;
    }
    const CacheLookupResult lookup =
        cache->Lookup(blocks[i].block_id, blocks[i].bytes, now, true);
    if (lookup.status == CacheLookupStatus::HIT) {
      continue;
    }
    all_resident = false;
    if (lookup.status == CacheLookupStatus::INFLIGHT) {
      ready_tick = std::max(ready_tick, lookup.ready_tick);
    } else {
      missing.push_back(blocks[i]);
    }
  }

  // Both tiers progress independently and the layer is ready at the later of
  // the two, mirroring how NAND and Host Interface are combined per block.
  if (!cpu_blocks.empty()) {
    all_resident = false;
    uint64_t cpu_bytes = 0;
    for (size_t i = 0; i < cpu_blocks.size(); ++i) {
      cpu_bytes += cpu_blocks[i].bytes;
    }
    NodeHBFPool* pool = pools_[NodeOf(rank)];
    const CpuReadResult cpu =
        pool->ScheduleCpuRead(LocalRankOf(rank), cpu_bytes, now);
    ready_tick = std::max(ready_tick, cpu.ready_tick);
  }

  if (all_resident) {
    counters->layer_cache_hits++;
    return true;
  }
  if (!missing.empty()) {
    HBFServiceResult service = SubmitBlocks(rank, missing, now, false);
    ready_tick = std::max(ready_tick, service.ready_tick);
  }
  if (ready_tick <= now) {
    counters->layer_cache_hits++;
    return true;
  }

  const uint64_t wait = ready_tick - now;
  counters->weight_wait_ns = SafeAdd(counters->weight_wait_ns, wait);
  counters->max_weight_wait_ns =
      std::max(counters->max_weight_wait_ns, wait);
  for (size_t i = 0; i < missing.size(); ++i) {
    cache->Pin(missing[i].block_id);
  }

  if (!callback) {
    return false;
  }
  if (sys == nullptr) {
    throw std::runtime_error("HBF completion callback requires a Sys");
  }
  HBFCompletionEvent* event = new HBFCompletionEvent(callback);
  const Tick delay = ready_tick - now;
  if (delay > static_cast<Tick>(std::numeric_limits<int>::max())) {
    delete event;
    throw std::runtime_error("HBF completion delay exceeds Sys event range");
  }
  sys->register_event(event, EventType::HBF_Read_Complete, nullptr,
                      static_cast<int>(delay));
  return false;
}

bool NodeHBFManager::EnsureBlocksReady(
    const std::vector<WeightBlock>& blocks, uint32_t rank, Tick now,
    Tick* ready_tick, uint64_t* fetched_bytes, bool prefetch,
    const std::function<Tick(uint64_t, Tick)>& fill) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ready_tick != nullptr) {
    *ready_tick = now;
  }
  if (fetched_bytes != nullptr) {
    *fetched_bytes = 0;
  }
  if (!enabled_ || params_.mode == MemoryMode::HBM_ONLY) {
    return true;
  }
  if (rank >= caches_.size()) {
    return true;
  }
  if (!capacity_feasible_) {
    throw std::runtime_error(
        "weight placement exceeds the configured capacity (HBF or CPU tier); "
        "see capacity_per_stack_bytes and cpu_tier_capacity_bytes_per_node");
  }
  if (blocks.empty()) {
    return true;
  }

  Tick ready = now;
  GPUWeightCache* cache = caches_[rank];
  std::vector<WeightBlock> missing;
  missing.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].tier == WeightTier::CPU) {
      // The dataflow path has no CPU home yet: it keeps failing closed rather
      // than serving these blocks for free.
      throw std::runtime_error(
          "tier cpu blocks are not supported on the dataflow path; use the "
          "layer-granular HBF path or move the tensor home back to hbf");
    }
    const CacheLookupResult lookup =
        cache->Lookup(blocks[i].block_id, blocks[i].bytes, now, true);
    if (lookup.status == CacheLookupStatus::HIT) {
      continue;
    }
    if (lookup.status == CacheLookupStatus::INFLIGHT) {
      ready = std::max(ready, lookup.ready_tick);
    } else {
      missing.push_back(blocks[i]);
    }
  }
  if (!missing.empty()) {
    HBFServiceResult service = SubmitBlocks(rank, missing, now, prefetch, fill);
    ready = std::max(ready, service.ready_tick);
    if (fetched_bytes != nullptr) {
      for (size_t i = 0; i < missing.size(); ++i) {
        *fetched_bytes += missing[i].bytes;
      }
    }
  }
  if (ready_tick != nullptr) {
    *ready_tick = ready;
  }
  if (ready <= now) {
    return true;
  }
  // Prefetched blocks stay evictable until a consumer pins them; pinning at
  // prefetch time would leak pins because the consumer only unpins once.
  if (!prefetch) {
    for (size_t i = 0; i < blocks.size(); ++i) {
      cache->Pin(blocks[i].block_id);
    }
  }
  return false;
}

Tick NodeHBFManager::FetchDataflowBlock(const WeightBlock& block, uint32_t rank,
                                       Tick now, bool prefetch) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || !capacity_feasible_ || rank >= caches_.size()) {
    throw std::runtime_error("invalid weight source for detailed Dataflow");
  }
  if (block.tier == WeightTier::CPU) {
    return pools_[NodeOf(rank)]->ScheduleCpuRead(
        LocalRankOf(rank), block.bytes, now).ready_tick;
  }
  return SubmitBlocks(rank, {block}, now, prefetch, {}, false).ready_tick;
}

bool NodeHBFManager::FindBlock(uint64_t layer_id, uint64_t block_id,
                               uint32_t rank, WeightBlock* out) const {
  if (!enabled_ || out == nullptr || rank >= placements_.size()) {
    return false;
  }
  return placements_[rank]->FindBlock(layer_id, block_id, out);
}

uint64_t NodeHBFManager::cache_free_bytes(uint32_t rank) const {
  if (!enabled_ || rank >= caches_.size()) {
    return 0;
  }
  const GPUWeightCache* cache = caches_[rank];
  if (cache->capacity_bytes() <= cache->used_bytes()) {
    return 0;
  }
  return cache->capacity_bytes() - cache->used_bytes();
}

uint64_t NodeHBFManager::cache_evictable_bytes(uint32_t rank, Tick now) const {
  if (!enabled_ || rank >= caches_.size()) {
    return 0;
  }
  return caches_[rank]->EvictableBytes(now);
}

uint64_t NodeHBFManager::wasted_prefetch_bytes(uint32_t rank) const {
  if (!enabled_ || rank >= caches_.size()) {
    return 0;
  }
  return caches_[rank]->counters().wasted_prefetch_bytes;
}

void NodeHBFManager::PrefetchLayer(uint64_t layer_id, uint32_t rank, Tick now,
                                   Sys* sys) {
  (void)sys;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || params_.mode != MemoryMode::HBM_HBF_HYBRID) {
    return;
  }
  if (rank >= placements_.size()) {
    return;
  }
  const std::vector<WeightBlock>& blocks = placements_[rank]->BlocksFor(layer_id);
  if (blocks.empty()) {
    return;
  }

  GPUWeightCache* cache = caches_[rank];
  std::vector<WeightBlock> missing;
  missing.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    // CPU-tier blocks have no HBM cache to prefetch into; their demand read
    // already pays the link and DRAM time, so prefetching them would bill the
    // same bytes twice.
    if (blocks[i].tier == WeightTier::CPU) {
      continue;
    }
    const CacheLookupResult lookup =
        cache->Lookup(blocks[i].block_id, blocks[i].bytes, now, false);
    if (lookup.status == CacheLookupStatus::MISS) {
      missing.push_back(blocks[i]);
    }
  }
  if (!missing.empty()) {
    SubmitBlocks(rank, missing, now, true);
  }
}

void NodeHBFManager::ReleaseLayer(uint64_t layer_id, uint32_t rank) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || rank >= placements_.size()) {
    return;
  }
  const std::vector<WeightBlock>& blocks = placements_[rank]->BlocksFor(layer_id);
  for (size_t i = 0; i < blocks.size(); ++i) {
    caches_[rank]->Unpin(blocks[i].block_id);
  }
}

void NodeHBFManager::UnpinBlock(uint64_t block_id, uint32_t rank) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || rank >= caches_.size()) {
    return;
  }
  caches_[rank]->Unpin(block_id);
}

uint64_t NodeHBFManager::LayerWeightBytes(uint64_t layer_id,
                                          uint32_t rank) const {
  if (!enabled_ || rank >= placements_.size()) {
    return 0;
  }
  return placements_[rank]->BytesForLayer(layer_id);
}

namespace {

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

}  // namespace

void NodeHBFManager::WriteStats() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_ || stats_written_) {
    return;
  }
  if (!params_.stats_csv.empty()) {
    WriteStatsLocked(params_.stats_csv);
  }
  const std::string capacity_path = CapacityStatsPath();
  if (!capacity_path.empty()) {
    WriteCapacityStatsLocked(capacity_path);
  }
  stats_written_ = true;
}

std::string NodeHBFManager::CapacityStatsPath() const {
  const char* override_path = std::getenv("SIMAI_CAPACITY_STATS");
  if (override_path != nullptr && override_path[0] != '\0') {
    return std::string(override_path);
  }
  // With no ledger there is nothing to say; keep the run directory clean
  // instead of emitting a file of zeros.
  if (!hbm_ledger_.configured || params_.stats_csv.empty()) {
    return std::string();
  }
  const size_t slash = params_.stats_csv.find_last_of("/\\");
  const std::string dir = slash == std::string::npos
                              ? std::string()
                              : params_.stats_csv.substr(0, slash + 1);
  return dir + "capacity_ledger.csv";
}

void NodeHBFManager::WarnHbmLedger() const {
  if (!hbm_ledger_.configured) {
    return;
  }
  const HbmLedger& ledger = hbm_ledger_;
  if (ledger.over_budget) {
    std::cerr << "[HBM] WARNING capacity ledger over budget: resident "
              << ledger.resident_bytes << " B > budget "
              << ledger.budget_bytes << " B (capacity "
              << ledger.capacity_bytes << " B - reserve "
              << ledger.reserve_bytes << " B), over by "
              << (ledger.resident_bytes - ledger.budget_bytes)
              << " B; weight " << ledger.weight_bytes << " + kv "
              << ledger.kv_bytes << " + staging " << ledger.staging_bytes
              << " + activation " << ledger.activation_bytes
              << " (mode " << MemoryModeName(params_.mode) << ")" << std::endl;
    return;
  }
  if (ledger.tight) {
    std::cerr << "[HBM] WARNING capacity ledger headroom "
              << ledger.headroom_bytes << " B is under 10% of budget "
              << ledger.budget_bytes << " B (utilization "
              << ledger.utilization << "); weight " << ledger.weight_bytes
              << " + kv " << ledger.kv_bytes << " + staging "
              << ledger.staging_bytes << " + activation "
              << ledger.activation_bytes << std::endl;
  }
}

void NodeHBFManager::WriteCapacityStatsLocked(const std::string& path) {
  bool write_header = true;
  std::ifstream existing(path.c_str());
  if (existing.good() && existing.peek() != std::ifstream::traits_type::eof()) {
    write_header = false;
  }
  existing.close();

  std::ofstream output(path.c_str(), std::ios::app);
  if (!output.good()) {
    std::cerr << "[HBM] cannot write capacity ledger CSV: " << path
              << std::endl;
    return;
  }
  if (write_header) {
    output << "model_version,row_type,capacity_model_version,rank,node,"
              "hbm_capacity_bytes_per_gpu,reserve_bytes_per_gpu,"
              "budget_bytes_per_gpu,hbm_resident_weight_bytes_per_gpu,"
              "kv_bytes_per_gpu,staging_bytes_per_gpu,"
              "activation_bytes_per_gpu,resident_bytes_per_gpu,"
              "headroom_bytes_per_gpu,utilization,verdict\n";
  }
  const char* verdict = hbm_ledger_.over_budget
                            ? "CAPACITY_INFEASIBLE"
                            : (hbm_ledger_.tight ? "FEASIBLE_TIGHT"
                                                 : "FEASIBLE");
  for (uint32_t rank = 0; rank < params_.total_ranks; ++rank) {
    std::ostringstream row;
    row << kModelVersion << ",ledger,2," << rank << "," << NodeOf(rank) << ","
        << hbm_ledger_.capacity_bytes << "," << hbm_ledger_.reserve_bytes
        << "," << hbm_ledger_.budget_bytes << "," << hbm_ledger_.weight_bytes
        << "," << hbm_ledger_.kv_bytes << "," << hbm_ledger_.staging_bytes
        << "," << hbm_ledger_.activation_bytes << ","
        << hbm_ledger_.resident_bytes << "," << hbm_ledger_.headroom_bytes
        << "," << hbm_ledger_.utilization << "," << verdict;
    output << row.str() << "\n";
  }
}

void NodeHBFManager::WriteStatsLocked(const std::string& path) {
  bool write_header = true;
  std::ifstream existing(path.c_str());
  if (existing.good() && existing.peek() != std::ifstream::traits_type::eof()) {
    write_header = false;
  }
  existing.close();

  std::ofstream output(path.c_str(), std::ios::app);
  if (!output.good()) {
    std::cerr << "[HBF] cannot write stats CSV: " << path << std::endl;
    return;
  }
  if (write_header) {
    output << JoinFields(HBFStats::HeaderFields()) << "\n";
  }
  for (uint32_t node = 0; node < pools_.size(); ++node) {
    const HBFController* controller = pools_[node]->controller();
    const HBFStats& stats = controller->stats();
    output << JoinFields(stats.NodeRowFields(params_, node, controller->nand(),
                                             controller->host_interface(),
                                             controller->mocs()))
           << "\n";
    for (uint32_t channel = 0; channel < params_.host_channels; ++channel) {
      output << JoinFields(stats.ChannelRowFields(
                 node, channel, controller->host_interface()))
             << "\n";
    }
  }
  for (uint32_t rank = 0; rank < caches_.size(); ++rank) {
    output << JoinFields(RankRowFields(params_, NodeOf(rank), rank,
                                       caches_[rank]->counters()))
           << "\n";
  }
  if (!params_.cpu_tier_stats_csv.empty()) {
    WriteCpuTierStatsLocked(params_.cpu_tier_stats_csv);
  }
}

void NodeHBFManager::WriteCpuTierStatsLocked(const std::string& path) {
  bool write_header = true;
  std::ifstream existing(path.c_str());
  if (existing.good() && existing.peek() != std::ifstream::traits_type::eof()) {
    write_header = false;
  }
  existing.close();

  std::ofstream output(path.c_str(), std::ios::app);
  if (!output.good()) {
    std::cerr << "[HBF] cannot write CPU tier stats CSV: " << path
              << std::endl;
    return;
  }
  if (write_header) {
    output << "model_version,row_type,node,rank,gpus_per_node,cpu_read_bytes,"
              "link_busy_ns,dram_busy_ns,link_utilization,dram_utilization,"
              "link_wait_ns,dram_wait_ns,capacity_bytes,resident_bytes,"
              "elapsed_ns,read_latency_p50_ns,read_latency_p99_ns\n";
  }
  for (uint32_t node = 0; node < pools_.size(); ++node) {
    const CpuDramTier* cpu = pools_[node]->cpu_tier();
    if (cpu == nullptr) {
      continue;
    }
    const CpuTierCounters& counters = cpu->counters();
    const Tick start = counters.first_request == kUnknown ? 0
                                                          : counters.first_request;
    const Tick end = counters.last_completion;
    std::ostringstream row;
    row << kModelVersion << ",node," << node << "," << 0 << ","
        << cpu->gpus_per_node() << "," << counters.read_bytes << ","
        << counters.link_busy_ns << "," << counters.dram_busy_ns << ","
        << cpu->LinkUtilization(start, end) << ","
        << cpu->DramUtilization(start, end) << "," << counters.link_wait_ns
        << "," << counters.dram_wait_ns << "," << cpu->capacity_bytes() << ","
        << cpu->dram_resident_bytes() << "," << counters.elapsed_ns() << ","
        << cpu->ReadLatencyP50() << "," << cpu->ReadLatencyP99();
    output << row.str() << "\n";
    // Rank rows carry per-GPU link accounting and the bytes that rank spilled
    // to host memory; utilization and node-level media terms stay zero here.
    for (uint32_t local = 0; local < cpu->gpus_per_node(); ++local) {
      const CpuRankCounters& rank_counters = cpu->rank_counters(local);
      std::ostringstream rank_row;
      rank_row << kModelVersion << ",rank," << node << "," << local << ","
               << cpu->gpus_per_node() << "," << rank_counters.read_bytes
               << "," << rank_counters.link_busy_ns << "," << 0 << "," << 0.0
               << "," << 0.0 << "," << rank_counters.link_wait_ns << ","
               << 0 << "," << cpu->capacity_bytes() << ","
               << rank_counters.resident_bytes << "," << counters.elapsed_ns()
               << "," << 0 << "," << 0;
      output << rank_row.str() << "\n";
    }
  }
}

}  // namespace HBF
}  // namespace AstraSim
