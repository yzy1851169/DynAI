#include "astra-sim/system/hbf/GPUWeightCache.hh"

#include <algorithm>

namespace AstraSim {
namespace HBF {

GPUWeightCache::GPUWeightCache(uint64_t capacity_bytes, Tick now)
    : capacity_bytes_(capacity_bytes), used_bytes_(0) {
  (void)now;
}

bool GPUWeightCache::Contains(uint64_t block_id, Tick now) const {
  std::map<uint64_t, Entry>::const_iterator it = entries_.find(block_id);
  return it != entries_.end() && it->second.ready_tick <= now;
}

CacheLookupResult GPUWeightCache::Lookup(uint64_t block_id, uint64_t bytes,
                                         Tick now, bool consumer) {
  CacheLookupResult result;
  std::map<uint64_t, Entry>::iterator it = entries_.find(block_id);
  if (it == entries_.end()) {
    if (consumer) {
      counters_.cache_request_misses++;
      counters_.cache_miss_bytes += bytes;
    }
    return result;
  }

  Entry& entry = it->second;
  result.ready_tick = entry.ready_tick;
  result.prefetched = entry.prefetched;
  entry.last_use = now;
  if (entry.ready_tick > now) {
    result.status = CacheLookupStatus::INFLIGHT;
    if (consumer) {
      counters_.cache_request_misses++;
      counters_.cache_miss_bytes += bytes;
      if (entry.prefetched) {
        counters_.late_prefetch_bytes += entry.bytes;
        if (!entry.used) {
          counters_.useful_prefetch_bytes += entry.bytes;
          entry.used = true;
        }
      }
    }
    return result;
  }

  result.status = CacheLookupStatus::HIT;
  if (consumer) {
    counters_.cache_request_hits++;
    counters_.cache_hit_bytes += bytes;
  }
  if (entry.prefetched && !entry.used) {
    counters_.useful_prefetch_bytes += entry.bytes;
    entry.used = true;
  }
  return result;
}

uint64_t GPUWeightCache::EvictableBytes(Tick now) const {
  uint64_t bytes = 0;
  for (std::map<uint64_t, Entry>::const_iterator it = entries_.begin();
       it != entries_.end(); ++it) {
    if (!it->second.pinned && it->second.ready_tick <= now) {
      bytes += it->second.bytes;
    }
  }
  return bytes;
}

bool GPUWeightCache::Reserve(uint64_t block_id, uint64_t bytes,
                             Tick ready_tick, Tick now, bool prefetch) {
  if (bytes == 0 || capacity_bytes_ == 0 || bytes > capacity_bytes_) {
    return false;
  }
  std::map<uint64_t, Entry>::iterator existing = entries_.find(block_id);
  if (existing != entries_.end()) {
    if (!prefetch) {
      existing->second.prefetched = false;
      existing->second.ready_tick = ready_tick;
    }
    return true;
  }
  if (!EvictFor(bytes, now, prefetch)) {
    return false;
  }

  Entry entry;
  entry.bytes = bytes;
  entry.ready_tick = ready_tick;
  entry.last_use = now;
  entry.prefetched = prefetch;
  entries_[block_id] = entry;
  used_bytes_ += bytes;
  counters_.cache_fill_bytes += bytes;
  return true;
}

void GPUWeightCache::Pin(uint64_t block_id) {
  std::map<uint64_t, Entry>::iterator it = entries_.find(block_id);
  if (it != entries_.end()) {
    it->second.pinned = true;
  }
}

void GPUWeightCache::Unpin(uint64_t block_id) {
  std::map<uint64_t, Entry>::iterator it = entries_.find(block_id);
  if (it != entries_.end()) {
    it->second.pinned = false;
  }
}

bool GPUWeightCache::EvictFor(uint64_t required_bytes, Tick now,
                              bool prefetch_only) {
  while (used_bytes_ + required_bytes > capacity_bytes_) {
    std::map<uint64_t, Entry>::iterator victim = entries_.end();
    for (std::map<uint64_t, Entry>::iterator it = entries_.begin();
         it != entries_.end(); ++it) {
      const Entry& entry = it->second;
      if (entry.ready_tick > now || entry.pinned) {
        continue;
      }
      if (prefetch_only && !entry.prefetched) {
        continue;
      }
      if (victim == entries_.end() ||
          entry.last_use < victim->second.last_use ||
          (entry.last_use == victim->second.last_use &&
           it->first < victim->first)) {
        victim = it;
      }
    }
    if (victim == entries_.end()) {
      return false;
    }
    EvictEntry(victim);
  }
  return true;
}

void GPUWeightCache::EvictEntry(std::map<uint64_t, Entry>::iterator it) {
  if (it->second.prefetched && !it->second.used) {
    counters_.wasted_prefetch_bytes += it->second.bytes;
  }
  counters_.cache_evicted_bytes += it->second.bytes;
  used_bytes_ -= it->second.bytes;
  entries_.erase(it);
}

}  // namespace HBF
}  // namespace AstraSim
