#include "astra-sim/system/hbf/HBFController.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace AstraSim {
namespace HBF {
namespace {

const uint64_t kTransferUnitBytes = 64;

uint64_t RoundUp(uint64_t value, uint64_t unit) {
  if (unit == 0) {
    return value;
  }
  return ((value + unit - 1) / unit) * unit;
}

uint64_t CountInCongruence(uint64_t begin, uint64_t end, uint64_t offset,
                           uint64_t period) {
  if (end <= begin || period == 0) {
    return 0;
  }
  const uint64_t last = end - 1;
  if (last < offset) {
    return 0;
  }
  const uint64_t hi = (last - offset) / period;
  uint64_t lo = 0;
  if (begin > offset) {
    lo = (begin - 1 - offset) / period + 1;
  }
  if (hi < lo) {
    return 0;
  }
  return hi - lo + 1;
}

bool Contains(const std::vector<uint64_t>& sorted, uint64_t value) {
  return std::binary_search(sorted.begin(), sorted.end(), value);
}

}  // namespace

HBFController::HBFController(const HBFParams& params)
    : params_(params),
      nand_(params),
      host_(params),
      link_calendars_(params.total_ranks) {
  mocs_.Configure(params_.mocs_mode, params_.OutstandingLimit());
}

Tick HBFController::AdvanceCalendar(Calendar* calendar, uint64_t bytes,
                                    double bytes_per_ns, Tick now,
                                    uint64_t* wait_ns, uint64_t* transfer_ns) {
  if (bytes == 0) {
    return now;
  }
  if (bytes_per_ns <= 0.0) {
    throw std::runtime_error("HBF calendar has zero bandwidth");
  }
  const Tick duration =
      static_cast<Tick>(std::ceil(static_cast<double>(bytes) / bytes_per_ns));
  const Tick start = std::max(now, calendar->available);
  calendar->available = start + duration;
  calendar->busy_ns += duration;
  if (wait_ns != nullptr) {
    *wait_ns = start - now;
  }
  if (transfer_ns != nullptr) {
    *transfer_ns = duration;
  }
  return calendar->available;
}

HBFServiceResult HBFController::ScheduleRead(
    uint32_t rank, const std::vector<WeightBlock>& blocks, Tick now) {
  if (rank >= link_calendars_.size()) {
    throw std::runtime_error("HBF request rank exceeds configured rank count");
  }

  HBFServiceResult result;
  result.ready_tick = now;
  result.blocks.assign(blocks.size(), HBFBlockResult());
  if (blocks.empty()) {
    return result;
  }

  const uint64_t page_size = params_.page_size_bytes;
  std::vector<PageRange> ranges;
  ranges.reserve(blocks.size());
  uint64_t host_total = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    const WeightBlock& block = blocks[i];
    if (block.bytes == 0) {
      throw std::runtime_error("HBF weight block has zero bytes");
    }
    const uint64_t pages = block.PageCount(page_size);
    const uint64_t host_bytes = RoundUp(block.bytes, kTransferUnitBytes);
    HBFBlockResult& block_result = result.blocks[i];
    block_result.host_bytes = host_bytes;
    block_result.pages = pages;
    result.requested_bytes += block.bytes;
    host_total += host_bytes;
    PageRange range;
    range.begin = block.page_begin;
    range.end = block.page_begin + pages;
    ranges.push_back(range);
  }

  std::sort(ranges.begin(), ranges.end(),
            [](const PageRange& left, const PageRange& right) {
              return left.begin < right.begin;
            });
  std::vector<PageRange> merged;
  for (size_t i = 0; i < ranges.size(); ++i) {
    // Merge touching ranges as well as overlapping ones. The batch is a set
    // union either way, but keeping adjacent blocks separate made
    // HBFNandArray::CountPagesOfBankLE rescan one range per block for every
    // probed page (weight blocks are laid out contiguously, so the per-batch
    // range list collapsed to a single entry after this merge).
    if (merged.empty() || ranges[i].begin > merged.back().end) {
      merged.push_back(ranges[i]);
    } else {
      merged.back().end = std::max(merged.back().end, ranges[i].end);
    }
  }

  const Tick admit = mocs_.Admit(now);
  result.admission_stall_ns = admit - now;

  const NandBatchOutcome nand = nand_.AccessRanges(merged, admit);
  result.nand_sensed_bytes = nand.sensed_bytes;
  result.unique_pages = nand.sensed;
  result.page_buffer_hits = nand.hits;
  result.pending_fill_waits = nand.pending;
  result.page_buffer_evictions = nand.evictions;
  result.bank_wait_ns_max = nand.bank_wait_ns_max;
  result.bank_wait_ns_sum = nand.bank_wait_ns_sum;
  result.sense_busy_ns = nand.sense_busy_ns;
  result.sense_service_ns_max =
      nand.sensed > 0 ? params_.NandSenseServiceNs() : 0;

  const uint64_t period = static_cast<uint64_t>(params_.host_channels) *
                          params_.banks_per_channel;
  const uint32_t capacity = params_.cache_buffers_per_bank;

  for (size_t i = 0; i < blocks.size(); ++i) {
    HBFBlockResult& block_result = result.blocks[i];
    const uint64_t begin = blocks[i].page_begin;
    const uint64_t end = begin + block_result.pages;
    const uint64_t hits = nand_.CountResidentInRange(begin, end);
    const uint64_t pending = nand_.CountPendingInRange(begin, end);
    block_result.hit_pages = hits;
    block_result.pending_pages = pending;
    block_result.sensed_pages =
        block_result.pages >= hits + pending
            ? block_result.pages - hits - pending
            : 0;
    block_result.command_hit =
        block_result.sensed_pages == 0 && pending == 0;

    Tick ready = admit;
    if (hits > 0) {
      ready = std::max(ready, admit + params_.cache_hit_latency_ns);
    }
    for (size_t p = 0; p < nand_.batch_pending().size(); ++p) {
      const uint64_t page = nand_.batch_pending()[p];
      if (page < begin || page >= end) {
        continue;
      }
      const NandPageOutcome outcome = nand_.PageReady(page);
      ready = std::max(ready, outcome.ready);
    }

    if (block_result.pages > 0) {
      const uint64_t last = end - 1;
      const uint64_t touched = std::min<uint64_t>(block_result.pages, period);
      for (uint64_t k = 0; k < touched; ++k) {
        const uint64_t probe = begin + k;
        uint64_t page = probe + ((last - probe) / period) * period;
        for (uint32_t step = 0; step <= capacity; ++step) {
          if (page < begin) {
            break;
          }
          if (!Contains(nand_.batch_hits(), page) &&
              !Contains(nand_.batch_pending(), page)) {
            ready = std::max(ready, nand_.PageReady(page).ready);
            break;
          }
          if (page < period) {
            break;
          }
          page -= period;
        }
      }
    }
    block_result.ready_tick = ready;
    if (block_result.command_hit) {
      ++result.cache_hit_commands;
      result.cache_hit_bytes += block_result.host_bytes;
    } else {
      ++result.cache_miss_commands;
      result.cache_miss_requested_bytes += block_result.host_bytes;
    }
  }
  result.host_read_bytes = host_total;

  // Host Interface: payload is spread over the channels that own the pages.
  std::vector<uint64_t> channel_bytes(params_.host_channels, 0);
  std::vector<std::vector<uint64_t> > block_channel_bytes(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    HBFBlockResult& block_result = result.blocks[i];
    block_channel_bytes[i].assign(params_.host_channels, 0);
    if (block_result.pages == 0) {
      continue;
    }
    const uint64_t begin = blocks[i].page_begin;
    const uint64_t end = begin + block_result.pages;
    uint64_t allocated = 0;
    uint32_t first_channel = params_.host_channels;
    uint32_t busiest_channel = 0;
    uint64_t busiest = 0;
    for (uint32_t channel = 0; channel < params_.host_channels; ++channel) {
      const uint64_t pages = CountInCongruence(begin, end, channel,
                                               params_.host_channels);
      if (pages == 0) {
        continue;
      }
      const uint64_t bytes = block_result.host_bytes * pages /
                             block_result.pages;
      block_channel_bytes[i][channel] = bytes;
      channel_bytes[channel] += bytes;
      allocated += bytes;
      if (first_channel == params_.host_channels) {
        first_channel = channel;
      }
      if (pages > busiest) {
        busiest = pages;
        busiest_channel = channel;
      }
    }
    const uint64_t remainder = block_result.host_bytes - allocated;
    if (remainder > 0) {
      const uint32_t target =
          first_channel == params_.host_channels ? busiest_channel
                                                 : first_channel;
      block_channel_bytes[i][target] += remainder;
      channel_bytes[target] += remainder;
    }
  }

  std::vector<HBFHostInterface::AdvanceResult> channel_results(
      params_.host_channels);
  for (uint32_t channel = 0; channel < params_.host_channels; ++channel) {
    channel_results[channel] = host_.Advance(channel, channel_bytes[channel],
                                             admit);
    result.host_iface_wait_ns = std::max<uint64_t>(
        result.host_iface_wait_ns,
        static_cast<uint64_t>(channel_results[channel].wait));
    result.host_iface_transfer_ns = std::max<uint64_t>(
        result.host_iface_transfer_ns,
        static_cast<uint64_t>(channel_results[channel].transfer));
  }

  Tick link_ready = admit;
  if (params_.LinkModeled()) {
    link_ready = AdvanceCalendar(&link_calendars_[rank], host_total,
                                 params_.GpuLinkBytesPerNs(), admit,
                                 &result.link_wait_ns,
                                 &result.link_transfer_ns);
  }
  Tick fill_ready = admit;
  if (params_.InternalFillModeled()) {
    uint64_t wait = 0;
    uint64_t transfer = 0;
    fill_ready = AdvanceCalendar(&internal_fill_, nand.sensed_bytes,
                                 params_.InternalFillBytesPerNs(), admit,
                                 &wait, &transfer);
    result.internal_fill_ns = transfer;
  }

  for (size_t i = 0; i < blocks.size(); ++i) {
    HBFBlockResult& block_result = result.blocks[i];
    Tick host_ready = admit;
    for (uint32_t channel = 0; channel < params_.host_channels; ++channel) {
      if (block_channel_bytes[i][channel] == 0) {
        continue;
      }
      host_ready = std::max(host_ready, channel_results[channel].ready);
    }
    block_result.ready_tick = std::max(
        block_result.ready_tick,
        std::max(host_ready, std::max(link_ready, fill_ready)));
    result.ready_tick = std::max(result.ready_tick, block_result.ready_tick);
  }

  result.e2e_ns = result.ready_tick - now;
  mocs_.Complete(result.ready_tick);
  stats_.ObserveRead(result, now);
  read_ready_at_ = std::max(read_ready_at_, result.ready_tick);
  return result;
}

HBFServiceResult HBFController::ScheduleWrite(uint32_t rank, uint64_t bytes,
                                              Tick now) {
  if (rank >= link_calendars_.size()) {
    throw std::runtime_error("HBF write rank exceeds configured rank count");
  }
  if (bytes == 0) {
    throw std::runtime_error("HBF write has zero bytes");
  }
  if (params_.WriteBytesPerNs() <= 0.0) {
    throw std::runtime_error("HBF write bandwidth is zero");
  }

  HBFServiceResult result;
  result.requested_bytes = bytes;
  result.unique_pages =
      (bytes + params_.page_size_bytes - 1) / params_.page_size_bytes;

  const Tick media_ns = static_cast<Tick>(
      std::ceil(static_cast<double>(bytes) / params_.WriteBytesPerNs()));
  const Tick media_end = std::max(now, media_write_available_) + media_ns;
  media_write_available_ = media_end;

  Tick link_ready = now;
  if (params_.LinkModeled()) {
    link_ready = AdvanceCalendar(&link_calendars_[rank], bytes,
                                 params_.GpuLinkBytesPerNs(), now,
                                 &result.link_wait_ns,
                                 &result.link_transfer_ns);
  }

  result.ready_tick =
      std::max(now + params_.write_latency_ns, std::max(media_end, link_ready));
  result.e2e_ns = result.ready_tick - now;
  stats_.ObserveWrite(bytes, result.ready_tick);
  write_ready_at_ = std::max(write_ready_at_, result.ready_tick);
  return result;
}

double HBFController::HostInterfaceUtilization(Tick start, Tick end) const {
  return host_.Utilization(start, end);
}

double HBFController::NandSenseUtilization(Tick start, Tick end) const {
  if (end <= start || nand_.bank_count() == 0) {
    return 0.0;
  }
  const double capacity =
      static_cast<double>(end - start) * nand_.bank_count();
  const double utilization =
      static_cast<double>(nand_.sense_busy_ns()) / capacity;
  return std::min(1.0, utilization);
}

}  // namespace HBF
}  // namespace AstraSim