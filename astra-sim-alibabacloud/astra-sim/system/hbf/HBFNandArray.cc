#include "astra-sim/system/hbf/HBFNandArray.hh"

#include <algorithm>
#include <stdexcept>

namespace AstraSim {
namespace HBF {
namespace {

uint64_t CountCongruent(uint64_t begin, uint64_t end, uint64_t offset,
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

uint64_t CountSortedLE(const std::vector<uint64_t>& sorted, uint64_t value) {
  return static_cast<uint64_t>(
      std::upper_bound(sorted.begin(), sorted.end(), value) -
      sorted.begin());
}

}  // namespace

HBFNandArray::HBFNandArray(const HBFParams& params)
    : params_(params),
      service_ns_(params.NandSenseServiceNs()),
      interval_ns_(params.SameBankSenseIntervalNs()),
      banks_(static_cast<size_t>(params.host_channels) *
             params.banks_per_channel) {
  if (interval_ns_ < service_ns_ || service_ns_ == 0) {
    throw std::runtime_error("invalid NAND Sense timing configuration");
  }
}

uint32_t HBFNandArray::BankIndex(uint64_t page) const {
  const uint64_t channel = page % params_.host_channels;
  const uint64_t bank = (page / params_.host_channels) % params_.banks_per_channel;
  return static_cast<uint32_t>(channel * params_.banks_per_channel + bank);
}

HBFNandArray::BankState& HBFNandArray::Bank(uint64_t page) {
  return banks_[BankIndex(page)];
}

const HBFNandArray::BankState& HBFNandArray::Bank(uint64_t page) const {
  return banks_[BankIndex(page)];
}

uint64_t HBFNandArray::CountPagesInBank(const std::vector<PageRange>& ranges,
                                        uint32_t channel,
                                        uint32_t bank) const {
  const uint64_t period =
      static_cast<uint64_t>(params_.host_channels) * params_.banks_per_channel;
  // page -> (channel, bank) is channel = page % C, bank = (page / C) % B, so a
  // bank owns the pages p with p congruent to channel + C * bank modulo C * B.
  const uint64_t offset =
      static_cast<uint64_t>(channel) + params_.host_channels * bank;
  uint64_t total = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    total += CountCongruent(ranges[i].begin, ranges[i].end, offset, period);
  }
  return total;
}

uint64_t HBFNandArray::CountPagesLE(const std::vector<PageRange>& ranges,
                                    uint64_t page) const {
  uint64_t total = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (ranges[i].begin > page) {
      break;
    }
    const uint64_t last =
        ranges[i].end - 1 < page ? ranges[i].end - 1 : page;
    total += last - ranges[i].begin + 1;
  }
  return total;
}

uint64_t HBFNandArray::CountPagesOfBankLE(uint64_t page) const {
  const uint64_t channels = params_.host_channels;
  const uint64_t banks = params_.banks_per_channel;
  const uint64_t period = channels * banks;
  const uint64_t offset = (page % channels) + channels * ((page / channels) % banks);
  uint64_t total = 0;
  for (size_t i = 0; i < batch_ranges_.size(); ++i) {
    if (batch_ranges_[i].begin > page) {
      break;
    }
    const uint64_t end =
        std::min(batch_ranges_[i].end, page + 1);
    if (end <= batch_ranges_[i].begin) {
      continue;
    }
    total += CountCongruent(batch_ranges_[i].begin, end, offset, period);
  }
  return total;
}

bool HBFNandArray::SameBank(uint64_t left, uint64_t right) const {
  const uint64_t channels = params_.host_channels;
  const uint64_t banks = params_.banks_per_channel;
  return (left % channels) == (right % channels) &&
         ((left / channels) % banks) == ((right / channels) % banks);
}

void HBFNandArray::EnsureBankIndex() const {
  if (bank_index_valid_) {
    return;
  }
  const size_t count = banks_.size();
  hits_by_bank_.assign(count, std::vector<uint64_t>());
  pending_by_bank_.assign(count, std::vector<uint64_t>());
  for (size_t i = 0; i < batch_hits_.size(); ++i) {
    hits_by_bank_[BankIndex(batch_hits_[i])].push_back(batch_hits_[i]);
  }
  for (size_t i = 0; i < batch_pending_.size(); ++i) {
    pending_by_bank_[BankIndex(batch_pending_[i])].push_back(
        batch_pending_[i]);
  }
  // batch_hits_/batch_pending_ are globally sorted, so appending by bank keeps
  // every per-bank view sorted without another sort.
  bank_index_valid_ = true;
}

uint64_t HBFNandArray::CountSameBankLE(
    const std::vector<std::vector<uint64_t> >& by_bank, uint64_t page) const {
  const std::vector<uint64_t>& entries = by_bank[BankIndex(page)];
  return static_cast<uint64_t>(
      std::upper_bound(entries.begin(), entries.end(), page) -
      entries.begin());
}

Tick HBFNandArray::MissFillDone(uint64_t page, Tick bank_start) const {
  const uint64_t before = CountPagesOfBankLE(page);
  EnsureBankIndex();
  const uint64_t resident = CountSameBankLE(hits_by_bank_, page) +
                            CountSameBankLE(pending_by_bank_, page);
  const uint64_t index = before - resident - 1;
  return bank_start + index * interval_ns_ + service_ns_;
}

void HBFNandArray::ClassifySlots(BankState* bank,
                                 const std::vector<PageRange>& ranges,
                                 uint64_t now, uint64_t* hits,
                                 uint64_t* pending,
                                 std::vector<Slot>* snapshot) {
  snapshot->clear();
  for (size_t i = 0; i < bank->slots.size(); ++i) {
    const Slot& slot = bank->slots[i];
    snapshot->push_back(slot);
    bool inside = false;
    for (size_t r = 0; r < ranges.size(); ++r) {
      if (slot.tag >= ranges[r].begin && slot.tag < ranges[r].end) {
        inside = true;
        break;
      }
      if (ranges[r].begin > slot.tag) {
        break;
      }
    }
    if (!inside) {
      continue;
    }
    if (slot.fill_done <= now) {
      ++(*hits);
      batch_hits_.push_back(slot.tag);
    } else {
      ++(*pending);
      batch_pending_.push_back(slot.tag);
      batch_pending_ticks_.push_back(std::make_pair(slot.tag, slot.fill_done));
    }
  }
}

uint64_t HBFNandArray::CountResidentInRange(uint64_t begin,
                                            uint64_t end) const {
  if (end <= begin) {
    return 0;
  }
  const uint64_t lower =
      begin == 0 ? 0 : CountSortedLE(batch_hits_, begin - 1);
  return CountSortedLE(batch_hits_, end - 1) - lower;
}

uint64_t HBFNandArray::CountPendingInRange(uint64_t begin,
                                           uint64_t end) const {
  if (end <= begin) {
    return 0;
  }
  const uint64_t lower =
      begin == 0 ? 0 : CountSortedLE(batch_pending_, begin - 1);
  return CountSortedLE(batch_pending_, end - 1) - lower;
}

std::vector<uint64_t> HBFNandArray::ResidentPages() const {
  std::vector<uint64_t> pages;
  for (size_t bank = 0; bank < banks_.size(); ++bank) {
    for (size_t slot = 0; slot < banks_[bank].slots.size(); ++slot) {
      pages.push_back(banks_[bank].slots[slot].tag);
    }
  }
  std::sort(pages.begin(), pages.end());
  return pages;
}

std::vector<std::vector<uint64_t> > HBFNandArray::SlotDump() const {
  std::vector<std::vector<uint64_t> > dump;
  for (size_t bank = 0; bank < banks_.size(); ++bank) {
    for (size_t slot = 0; slot < banks_[bank].slots.size(); ++slot) {
      std::vector<uint64_t> row;
      row.push_back(static_cast<uint64_t>(bank));
      row.push_back(banks_[bank].slots[slot].tag);
      row.push_back(banks_[bank].slots[slot].fill_done);
      dump.push_back(row);
    }
  }
  return dump;
}

NandPageOutcome HBFNandArray::PageReady(uint64_t page) const {
  NandPageOutcome outcome;
  outcome.ready = batch_now_;
  if (batch_ranges_.empty()) {
    return outcome;
  }
  if (std::binary_search(batch_hits_.begin(), batch_hits_.end(), page)) {
    outcome.hit = true;
    outcome.ready = batch_now_ + params_.cache_hit_latency_ns;
    return outcome;
  }
  // batch_pending_ticks_ is sorted by page id (see AccessRanges), so the
  // per-page lookup is a lower_bound instead of a linear rescan of the batch.
  const std::pair<uint64_t, Tick> probe(page, 0);
  const std::vector<std::pair<uint64_t, Tick> >::const_iterator pending_it =
      std::lower_bound(batch_pending_ticks_.begin(),
                       batch_pending_ticks_.end(), probe);
  if (pending_it != batch_pending_ticks_.end() &&
      pending_it->first == page) {
    outcome.pending = true;
    outcome.ready = pending_it->second;
    return outcome;
  }
  const BankPlan& plan = batch_plans_[BankIndex(page)];
  if (!plan.active) {
    return outcome;
  }
  outcome.ready = MissFillDone(page, plan.start);
  return outcome;
}

void HBFNandArray::UpdateSlots(BankState* bank, uint32_t channel,
                               uint32_t bank_id,
                               const std::vector<PageRange>& ranges,
                               Tick bank_start, uint64_t* evictions) {
  const uint32_t capacity = params_.cache_buffers_per_bank;
  const uint64_t period =
      static_cast<uint64_t>(params_.host_channels) * params_.banks_per_channel;
  const uint64_t offset =
      static_cast<uint64_t>(channel) + params_.host_channels * bank_id;

  std::vector<uint64_t> tail;  // ascending, at most `capacity` pages
  for (size_t index = ranges.size(); index > 0 && tail.size() < capacity;) {
    --index;
    const PageRange& range = ranges[index];
    if (range.end <= offset) {
      continue;
    }
    const uint64_t highest = range.end - 1;
    if (highest < offset) {
      continue;
    }
    uint64_t page = offset + ((highest - offset) / period) * period;
    while (tail.size() < capacity) {
      if (page < range.begin) {
        break;
      }
      tail.push_back(page);
      if (page < period) {
        break;
      }
      page -= period;
    }
  }
  std::reverse(tail.begin(), tail.end());

  std::vector<Slot> final_slots;
  if (tail.size() < capacity) {
    for (size_t i = 0; i < bank->slots.size(); ++i) {
      if (std::find(tail.begin(), tail.end(), bank->slots[i].tag) ==
          tail.end()) {
        final_slots.push_back(bank->slots[i]);
      }
    }
    if (final_slots.size() + tail.size() > capacity) {
      final_slots.erase(final_slots.begin(),
                        final_slots.begin() +
                            (final_slots.size() + tail.size() - capacity));
    }
  }
  for (size_t i = 0; i < tail.size(); ++i) {
    Slot slot;
    slot.tag = tail[i];
    bool reused = false;
    for (size_t existing = 0; existing < bank->slots.size(); ++existing) {
      if (bank->slots[existing].tag == tail[i]) {
        slot.fill_done = bank->slots[existing].fill_done;
        reused = true;
        break;
      }
    }
    if (!reused) {
      slot.fill_done = MissFillDone(tail[i], bank_start);
    }
    final_slots.push_back(slot);
  }

  for (size_t i = 0; i < bank->slots.size(); ++i) {
    bool kept = false;
    for (size_t f = 0; f < final_slots.size(); ++f) {
      if (final_slots[f].tag == bank->slots[i].tag) {
        kept = true;
        break;
      }
    }
    if (!kept) {
      ++(*evictions);
    }
  }
  bank->slots.swap(final_slots);
}

NandBatchOutcome HBFNandArray::AccessRanges(
    const std::vector<PageRange>& ranges, Tick now) {
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (ranges[i].end <= ranges[i].begin) {
      throw std::runtime_error("HBF page range is empty or reversed");
    }
    if (i > 0 && ranges[i].begin < ranges[i - 1].end) {
      throw std::runtime_error("HBF page ranges are not merged");
    }
  }

  batch_ranges_ = ranges;
  batch_now_ = now;
  batch_hits_.clear();
  batch_pending_.clear();
  batch_pending_ticks_.clear();
  bank_index_valid_ = false;
  batch_plans_.assign(banks_.size(), BankPlan());

  NandBatchOutcome outcome;
  outcome.pages = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    outcome.pages += ranges[i].end - ranges[i].begin;
  }
  if (outcome.pages == 0) {
    return outcome;
  }

  std::vector<uint64_t> bank_pages(banks_.size(), 0);
  std::vector<std::vector<Slot> > snapshots(banks_.size());
  std::vector<uint64_t> hits_per_bank(banks_.size(), 0);
  std::vector<uint64_t> pending_per_bank(banks_.size(), 0);

  for (uint32_t channel = 0; channel < params_.host_channels; ++channel) {
    for (uint32_t bank = 0; bank < params_.banks_per_channel; ++bank) {
      const uint32_t index =
          channel * params_.banks_per_channel + bank;
      const uint64_t pages = CountPagesInBank(ranges, channel, bank);
      if (pages == 0) {
        continue;
      }
      bank_pages[index] = pages;
      ClassifySlots(&banks_[index], ranges, now, &hits_per_bank[index],
                    &pending_per_bank[index], &snapshots[index]);
    }
  }
  std::sort(batch_hits_.begin(), batch_hits_.end());
  std::sort(batch_pending_.begin(), batch_pending_.end());
  std::sort(batch_pending_ticks_.begin(), batch_pending_ticks_.end());

  outcome.hits = batch_hits_.size();
  outcome.pending = batch_pending_.size();

  for (uint32_t index = 0; index < banks_.size(); ++index) {
    if (bank_pages[index] == 0) {
      continue;
    }
    const uint32_t channel = index / params_.banks_per_channel;
    const uint32_t bank_id = index % params_.banks_per_channel;
    BankState& bank = banks_[index];
    const uint64_t misses =
        bank_pages[index] - hits_per_bank[index] - pending_per_bank[index];
    BankPlan& plan = batch_plans_[index];
    plan.active = true;
    plan.start = std::max(now, bank.available);
    if (misses > 0) {
      const Tick last_start = plan.start + (misses - 1) * interval_ns_;
      bank.available = plan.start + misses * interval_ns_;
      outcome.ready = std::max(outcome.ready, last_start + service_ns_);
      outcome.sense_busy_ns += misses * service_ns_;
      outcome.bank_wait_ns_max = std::max<uint64_t>(
          outcome.bank_wait_ns_max, static_cast<uint64_t>(last_start - now));
      outcome.bank_wait_ns_sum +=
          misses * (plan.start - now) +
          interval_ns_ * misses * (misses - 1) / 2;
      sense_ops_ += misses;
      pages_sensed_ += misses;
      sense_busy_ns_ += misses * service_ns_;
    }
    UpdateSlots(&bank, channel, bank_id, ranges, plan.start,
                    &outcome.evictions);
  }

  if (outcome.hits > 0) {
    outcome.ready =
        std::max(outcome.ready, now + params_.cache_hit_latency_ns);
  }
  for (size_t i = 0; i < batch_pending_ticks_.size(); ++i) {
    outcome.ready =
        std::max(outcome.ready, batch_pending_ticks_[i].second);
  }

  outcome.sensed = outcome.pages - outcome.hits - outcome.pending;
  outcome.sensed_bytes = outcome.sensed * params_.page_size_bytes;

  evictions_ += outcome.evictions;
  pending_fill_waits_ += outcome.pending;
  return outcome;
}

NandBatchOutcome HBFNandArray::AccessPages(const std::vector<uint64_t>& pages,
                                           Tick now) {
  NandBatchOutcome outcome;
  outcome.pages = pages.size();
  last_fills_.clear();
  batch_ranges_.clear();
  batch_hits_.clear();
  batch_pending_.clear();
  batch_pending_ticks_.clear();
  bank_index_valid_ = false;
  batch_plans_.assign(banks_.size(), BankPlan());
  batch_now_ = now;
  if (pages.empty()) {
    return outcome;
  }

  // The reference path works on the sorted page sequence and derives the
  // batch ranges by scanning it, so it shares no cycle arithmetic with
  // AccessRanges.
  std::vector<uint64_t> sequence(pages);
  std::sort(sequence.begin(), sequence.end());
  for (size_t i = 0; i < sequence.size(); ++i) {
    if (batch_ranges_.empty() || sequence[i] >= batch_ranges_.back().end) {
      PageRange range;
      range.begin = sequence[i];
      range.end = sequence[i] + 1;
      batch_ranges_.push_back(range);
    } else {
      batch_ranges_.back().end = sequence[i] + 1;
    }
  }

  std::vector<std::vector<Slot> > start_slots(banks_.size());
  for (size_t i = 0; i < banks_.size(); ++i) {
    start_slots[i] = banks_[i].slots;
  }

  // Phase 1: classify every page against the pre-batch cache state.
  for (size_t i = 0; i < sequence.size(); ++i) {
    const uint64_t page = sequence[i];
    const uint32_t index = BankIndex(page);
    const std::vector<Slot>& slots = start_slots[index];
    for (size_t s = 0; s < slots.size(); ++s) {
      if (slots[s].tag != page) {
        continue;
      }
      last_fills_[page] = slots[s].fill_done;
      if (slots[s].fill_done <= now) {
        ++outcome.hits;
        batch_hits_.push_back(page);
        outcome.ready =
            std::max(outcome.ready, now + params_.cache_hit_latency_ns);
        last_fills_[page] = now + params_.cache_hit_latency_ns;
      } else {
        ++outcome.pending;
        batch_pending_.push_back(page);
        batch_pending_ticks_.push_back(
            std::make_pair(page, slots[s].fill_done));
        outcome.ready = std::max(outcome.ready, slots[s].fill_done);
      }
      break;
    }
  }

  // Phase 2: misses are serialized per bank in ascending page order.
  for (size_t i = 0; i < sequence.size(); ++i) {
    const uint64_t page = sequence[i];
    if (last_fills_.find(page) != last_fills_.end()) {
      continue;
    }
    const uint32_t index = BankIndex(page);
    BankState& bank = banks_[index];
    const Tick start = std::max(now, bank.available);
    if (!batch_plans_[index].active) {
      batch_plans_[index].active = true;
      batch_plans_[index].start = start;
    }
    bank.available = start + interval_ns_;
    const Tick fill = start + service_ns_;
    last_fills_[page] = fill;
    ++outcome.sensed;
    outcome.ready = std::max(outcome.ready, fill);
    outcome.sense_busy_ns += service_ns_;
    outcome.bank_wait_ns_max = std::max<uint64_t>(
        outcome.bank_wait_ns_max, static_cast<uint64_t>(start - now));
    outcome.bank_wait_ns_sum += start - now;
  }

  // Phase 3: commit the final cache state from the per-bank page sequences.
  std::vector<std::vector<uint64_t> > bank_sequence(banks_.size());
  for (size_t i = 0; i < sequence.size(); ++i) {
    bank_sequence[BankIndex(sequence[i])].push_back(sequence[i]);
  }
  const uint32_t capacity = params_.cache_buffers_per_bank;
  for (size_t index = 0; index < banks_.size(); ++index) {
    const std::vector<uint64_t>& seq = bank_sequence[index];
    if (seq.empty()) {
      continue;
    }
    const size_t keep =
        std::min<size_t>(capacity, static_cast<size_t>(seq.size()));
    std::vector<Slot> final_slots;
    if (keep < capacity) {
      for (size_t s = 0; s < start_slots[index].size(); ++s) {
        if (std::find(seq.begin(), seq.end(), start_slots[index][s].tag) ==
            seq.end()) {
          final_slots.push_back(start_slots[index][s]);
        }
      }
      if (final_slots.size() + keep > capacity) {
        final_slots.erase(
            final_slots.begin(),
            final_slots.begin() +
                (final_slots.size() + keep - capacity));
      }
    }
    for (size_t k = seq.size() - keep; k < seq.size(); ++k) {
      Slot slot;
      slot.tag = seq[k];
      slot.fill_done = last_fills_[seq[k]];
      for (size_t s = 0; s < start_slots[index].size(); ++s) {
        if (start_slots[index][s].tag == seq[k]) {
          slot.fill_done = start_slots[index][s].fill_done;
          break;
        }
      }
      final_slots.push_back(slot);
    }
    for (size_t s = 0; s < start_slots[index].size(); ++s) {
      bool kept = false;
      for (size_t f = 0; f < final_slots.size(); ++f) {
        if (final_slots[f].tag == start_slots[index][s].tag) {
          kept = true;
          break;
        }
      }
      if (!kept) {
        ++outcome.evictions;
      }
    }
    banks_[index].slots.swap(final_slots);
  }
  outcome.sensed_bytes = outcome.sensed * params_.page_size_bytes;
  return outcome;
}

}  // namespace HBF
}  // namespace AstraSim