#include "astra-sim/system/hbf/HBFStats.hh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace AstraSim {
namespace HBF {
namespace {

enum Column {
  kColModelVersion = 0,
  kColRowType,
  kColNode,
  kColRank,
  kColChannel,
  kColMode,
  kColElapsed,
  kColHostReadBytes,
  kColHostBandwidth,
  kColHostUtilization,
  kColNandSensedBytes,
  kColNandBandwidth,
  kColNandUtilization,
  kColMediaAmplification,
  kColCacheHitCommands,
  kColCacheMissCommands,
  kColCacheHitRateCommands,
  kColCacheHitBytes,
  kColCacheMissRequestedBytes,
  kColCacheHitRateBytes,
  kColEvictions,
  kColPendingFillWaits,
  kColBankWaitMean,
  kColBankWaitP50,
  kColBankWaitP99,
  kColReadLatencyMean,
  kColReadLatencyP50,
  kColReadLatencyP99,
  kColMocsMode,
  kColMocsSupported,
  kColMocsSelected,
  kColMocsPeak,
  kColMocsMean,
  kColMocsStall,
  kColChannelBytes,
  kColChannelUtilization,
  kColChannelBusy,
  kColLinkModeled,
  kColInternalFillModeled,
  kColWriteBytes,
  kColWeightWait,
  kColMaxWeightWait,
  kColLayerCacheRequests,
  kColLayerCacheHits,
  kColPrefetchRequests,
  kColPrefetchBytes,
  kColUsefulPrefetchBytes,
  kColLatePrefetchBytes,
  kColWastedPrefetchBytes,
  kColCacheFillBytes,
  kColCacheEvictedBytes,
  kColSampleCount,
  kColCount
};

std::string Uint(uint64_t value) {
  std::ostringstream stream;
  stream << value;
  return stream.str();
}

std::string Fixed(double value, int precision) {
  if (!std::isfinite(value)) {
    value = 0.0;
  }
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(precision) << value;
  return stream.str();
}

double Ratio(uint64_t numerator, uint64_t denominator) {
  if (denominator == 0) {
    return 0.0;
  }
  return static_cast<double>(numerator) / static_cast<double>(denominator);
}

std::vector<std::string> BlankRow() {
  return std::vector<std::string>(kColCount, "0");
}

void SetRowBase(std::vector<std::string>* fields, const char* row_type,
                uint32_t node) {
  (*fields)[kColModelVersion] = kModelVersion;
  (*fields)[kColRowType] = row_type;
  (*fields)[kColNode] = Uint(node);
}

}  // namespace

uint64_t LatencySampler::NextRandom() {
  rng_state_ = rng_state_ * 6364136223846793005ULL + 1442695040888963407ULL;
  return rng_state_ >> 11;
}

void LatencySampler::Add(uint64_t value) {
  count_++;
  sum_ += value;
  if (samples_.size() < kCapacity) {
    samples_.push_back(value);
    return;
  }
  const uint64_t slot = NextRandom() % count_;
  if (slot < samples_.size()) {
    samples_[slot] = value;
  }
}

uint64_t LatencySampler::Mean() const {
  if (count_ == 0) {
    return 0;
  }
  return sum_ / count_;
}

uint64_t LatencySampler::Percentile(double percent) const {
  if (samples_.empty()) {
    return 0;
  }
  const double clamped = std::min(100.0, std::max(0.0, percent));
  size_t index = static_cast<size_t>(
      std::ceil(clamped / 100.0 * static_cast<double>(samples_.size())));
  if (index == 0) {
    index = 1;
  }
  if (index > samples_.size()) {
    index = samples_.size();
  }
  std::vector<uint64_t> copy(samples_);
  std::nth_element(copy.begin(), copy.begin() + (index - 1), copy.end());
  return copy[index - 1];
}

uint64_t HBFStats::elapsed_ns() const {
  if (first_request_ == kUnknown || last_completion_ <= first_request_) {
    return 0;
  }
  return last_completion_ - first_request_;
}

void HBFStats::Touch(Tick issued_at, Tick ready_tick) {
  if (first_request_ == kUnknown || issued_at < first_request_) {
    first_request_ = issued_at;
  }
  last_completion_ = std::max(last_completion_, ready_tick);
}

void HBFStats::ObserveRead(const HBFServiceResult& result, Tick issued_at) {
  reads_++;
  host_read_bytes_ += result.host_read_bytes;
  nand_sensed_bytes_ += result.nand_sensed_bytes;
  cache_hit_commands_ += result.cache_hit_commands;
  cache_miss_commands_ += result.cache_miss_commands;
  cache_hit_bytes_ += result.cache_hit_bytes;
  cache_miss_requested_bytes_ += result.cache_miss_requested_bytes;
  page_buffer_hits_ += result.page_buffer_hits;
  pending_fill_waits_ += result.pending_fill_waits;
  page_buffer_evictions_ += result.page_buffer_evictions;
  admission_stall_ns_ += result.admission_stall_ns;
  host_iface_wait_ns_ += result.host_iface_wait_ns;
  host_iface_transfer_ns_ += result.host_iface_transfer_ns;
  link_wait_ns_ += result.link_wait_ns;
  link_transfer_ns_ += result.link_transfer_ns;
  bank_wait_.Add(result.bank_wait_ns_max);
  read_latency_.Add(result.e2e_ns);
  Touch(issued_at, result.ready_tick);
}

void HBFStats::ObserveWrite(uint64_t bytes, Tick ready_tick) {
  writes_++;
  write_bytes_ += bytes;
  Touch(ready_tick, ready_tick);
}

std::vector<std::string> HBFStats::HeaderFields() {
  std::vector<std::string> fields(kColCount);
  fields[kColModelVersion] = "model_version";
  fields[kColRowType] = "row_type";
  fields[kColNode] = "node";
  fields[kColRank] = "rank";
  fields[kColChannel] = "channel";
  fields[kColMode] = "mode";
  fields[kColElapsed] = "elapsed_ns";
  fields[kColHostReadBytes] = "host_read_bytes";
  fields[kColHostBandwidth] = "host_interface_read_bandwidth_Bps";
  fields[kColHostUtilization] = "host_interface_utilization";
  fields[kColNandSensedBytes] = "nand_sensed_bytes";
  fields[kColNandBandwidth] = "nand_sense_bandwidth_Bps";
  fields[kColNandUtilization] = "nand_sense_utilization";
  fields[kColMediaAmplification] = "media_amplification";
  fields[kColCacheHitCommands] = "cache_hit_commands";
  fields[kColCacheMissCommands] = "cache_miss_commands";
  fields[kColCacheHitRateCommands] = "cache_hit_rate_commands";
  fields[kColCacheHitBytes] = "cache_hit_bytes";
  fields[kColCacheMissRequestedBytes] = "cache_miss_requested_bytes";
  fields[kColCacheHitRateBytes] = "cache_hit_rate_bytes";
  fields[kColEvictions] = "page_buffer_evictions";
  fields[kColPendingFillWaits] = "pending_fill_waits";
  fields[kColBankWaitMean] = "bank_queue_wait_mean_ns";
  fields[kColBankWaitP50] = "bank_queue_wait_p50_ns";
  fields[kColBankWaitP99] = "bank_queue_wait_p99_ns";
  fields[kColReadLatencyMean] = "read_latency_mean_ns";
  fields[kColReadLatencyP50] = "read_latency_p50_ns";
  fields[kColReadLatencyP99] = "read_latency_p99_ns";
  fields[kColMocsMode] = "mocs_mode";
  fields[kColMocsSupported] = "mocs_supported_commands";
  fields[kColMocsSelected] = "mocs_selected_commands";
  fields[kColMocsPeak] = "mocs_peak_outstanding";
  fields[kColMocsMean] = "mocs_mean_outstanding";
  fields[kColMocsStall] = "mocs_stall_ns";
  fields[kColChannelBytes] = "channel_read_bytes";
  fields[kColChannelUtilization] = "channel_utilization";
  fields[kColChannelBusy] = "channel_busy_ns";
  fields[kColLinkModeled] = "link_modeled";
  fields[kColInternalFillModeled] = "internal_fill_modeled";
  fields[kColWriteBytes] = "write_bytes";
  fields[kColWeightWait] = "weight_wait_ns";
  fields[kColMaxWeightWait] = "max_weight_wait_ns";
  fields[kColLayerCacheRequests] = "layer_cache_requests";
  fields[kColLayerCacheHits] = "layer_cache_hits";
  fields[kColPrefetchRequests] = "prefetch_requests";
  fields[kColPrefetchBytes] = "prefetch_bytes";
  fields[kColUsefulPrefetchBytes] = "useful_prefetch_bytes";
  fields[kColLatePrefetchBytes] = "late_prefetch_bytes";
  fields[kColWastedPrefetchBytes] = "wasted_prefetch_bytes";
  fields[kColCacheFillBytes] = "cache_fill_bytes";
  fields[kColCacheEvictedBytes] = "cache_evicted_bytes";
  fields[kColSampleCount] = "sample_count";
  return fields;
}

std::vector<std::string> HBFStats::NodeRowFields(
    const HBFParams& params, uint32_t node, const HBFNandArray& nand,
    const HBFHostInterface& host, const HBFMocsQueue& mocs) const {
  std::vector<std::string> fields = BlankRow();
  SetRowBase(&fields, "node", node);
  fields[kColMode] = MemoryModeName(params.mode);
  const uint64_t elapsed = elapsed_ns();
  fields[kColElapsed] = Uint(elapsed);
  fields[kColHostReadBytes] = Uint(host_read_bytes_);
  fields[kColHostBandwidth] = Uint(
      elapsed == 0 ? 0
                   : static_cast<uint64_t>(std::llround(
                         static_cast<double>(host_read_bytes_) * 1e9 /
                         static_cast<double>(elapsed))));
  fields[kColHostUtilization] = Fixed(
      host.Utilization(first_request_, last_completion_), 6);
  fields[kColNandSensedBytes] = Uint(nand_sensed_bytes_);
  fields[kColNandBandwidth] = Uint(
      elapsed == 0 ? 0
                   : static_cast<uint64_t>(std::llround(
                         static_cast<double>(nand_sensed_bytes_) * 1e9 /
                         static_cast<double>(elapsed))));
  double nand_utilization = 0.0;
  if (elapsed > 0 && nand.bank_count() > 0) {
    nand_utilization =
        Ratio(nand.sense_busy_ns(),
              elapsed * static_cast<uint64_t>(nand.bank_count()));
    nand_utilization = std::min(1.0, nand_utilization);
  }
  fields[kColNandUtilization] = Fixed(nand_utilization, 6);
  fields[kColMediaAmplification] = Fixed(
      Ratio(nand_sensed_bytes_, host_read_bytes_), 6);
  fields[kColCacheHitCommands] = Uint(cache_hit_commands_);
  fields[kColCacheMissCommands] = Uint(cache_miss_commands_);
  fields[kColCacheHitRateCommands] = Fixed(
      Ratio(cache_hit_commands_, cache_hit_commands_ + cache_miss_commands_),
      6);
  fields[kColCacheHitBytes] = Uint(cache_hit_bytes_);
  fields[kColCacheMissRequestedBytes] = Uint(cache_miss_requested_bytes_);
  fields[kColCacheHitRateBytes] = Fixed(
      Ratio(cache_hit_bytes_, cache_hit_bytes_ + cache_miss_requested_bytes_),
      6);
  fields[kColEvictions] = Uint(page_buffer_evictions_);
  fields[kColPendingFillWaits] = Uint(pending_fill_waits_);
  fields[kColBankWaitMean] = Uint(bank_wait_.Mean());
  fields[kColBankWaitP50] = Uint(bank_wait_.Percentile(50.0));
  fields[kColBankWaitP99] = Uint(bank_wait_.Percentile(99.0));
  fields[kColReadLatencyMean] = Uint(read_latency_.Mean());
  fields[kColReadLatencyP50] = Uint(read_latency_.Percentile(50.0));
  fields[kColReadLatencyP99] = Uint(read_latency_.Percentile(99.0));
  fields[kColMocsMode] = mocs.ModeName();
  fields[kColMocsSupported] = Uint(params.mocs_supported_commands);
  fields[kColMocsSelected] = Uint(params.mocs_selected_commands);
  fields[kColMocsPeak] = Uint(mocs.peak_outstanding());
  fields[kColMocsMean] =
      Fixed(mocs.MeanOutstanding(first_request_, last_completion_), 6);
  fields[kColMocsStall] = Uint(mocs.stall_ns());
  fields[kColLinkModeled] = params.LinkModeled() ? "1" : "0";
  fields[kColInternalFillModeled] = params.InternalFillModeled() ? "1" : "0";
  fields[kColWriteBytes] = Uint(write_bytes_);
  fields[kColSampleCount] = Uint(read_latency_.count());
  return fields;
}

std::vector<std::string> HBFStats::ChannelRowFields(
    uint32_t node, uint32_t channel, const HBFHostInterface& host) const {
  std::vector<std::string> fields = BlankRow();
  SetRowBase(&fields, "channel", node);
  fields[kColChannel] = Uint(channel);
  fields[kColElapsed] = Uint(elapsed_ns());
  fields[kColChannelBytes] = Uint(host.channel_bytes(channel));
  fields[kColChannelBusy] = Uint(host.channel_busy_ns(channel));
  fields[kColChannelUtilization] = Fixed(
      host.ChannelUtilization(channel, first_request_, last_completion_), 6);
  return fields;
}

std::vector<std::string> RankRowFields(const HBFParams& params, uint32_t node,
                                       uint32_t rank,
                                       const HBFCounters& counters) {
  std::vector<std::string> fields = BlankRow();
  SetRowBase(&fields, "rank", node);
  fields[kColRank] = Uint(rank);
  fields[kColMode] = MemoryModeName(params.mode);
  fields[kColHostReadBytes] = Uint(counters.read_bytes);
  fields[kColNandSensedBytes] =
      Uint(counters.unique_pages * params.page_size_bytes);
  fields[kColCacheHitCommands] = Uint(counters.cache_request_hits);
  fields[kColCacheMissCommands] = Uint(counters.cache_request_misses);
  fields[kColCacheHitBytes] = Uint(counters.cache_hit_bytes);
  fields[kColCacheMissRequestedBytes] = Uint(counters.cache_miss_bytes);
  fields[kColPendingFillWaits] = Uint(counters.inflight_page_hits);
  fields[kColWriteBytes] = Uint(counters.write_bytes);
  fields[kColWeightWait] = Uint(counters.weight_wait_ns);
  fields[kColMaxWeightWait] = Uint(counters.max_weight_wait_ns);
  fields[kColLayerCacheRequests] = Uint(counters.layer_cache_requests);
  fields[kColLayerCacheHits] = Uint(counters.layer_cache_hits);
  fields[kColPrefetchRequests] = Uint(counters.prefetch_requests);
  fields[kColPrefetchBytes] = Uint(counters.prefetch_bytes);
  fields[kColUsefulPrefetchBytes] = Uint(counters.useful_prefetch_bytes);
  fields[kColLatePrefetchBytes] = Uint(counters.late_prefetch_bytes);
  fields[kColWastedPrefetchBytes] = Uint(counters.wasted_prefetch_bytes);
  fields[kColCacheFillBytes] = Uint(counters.cache_fill_bytes);
  fields[kColCacheEvictedBytes] = Uint(counters.cache_evicted_bytes);
  return fields;
}

}  // namespace HBF
}  // namespace AstraSim