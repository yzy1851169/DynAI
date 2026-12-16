#include "dataflow_replay_core.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace simai_hbf {

namespace {

enum Action : uint8_t {
  ACT_ARRIVAL = 0,
  ACT_READY = 1,
  ACT_DONE = 2,
  ACT_HBM,
};

using AstraSim::Memory::HbmCalibratedModel;
using EventId = uint64_t;
constexpr EventId kNoEvent = UINT64_MAX;

// A request reuses local event IDs only after its current segment has drained.
EventId event_id(uint32_t request, uint32_t local) {
  return (static_cast<EventId>(request) << 32) | local;
}

struct HeapItem {
  double time;
  uint64_t seq;
  EventId value;
  uint8_t action;
  uint64_t generation;

  bool operator>(const HeapItem& other) const noexcept {
    if (time != other.time) return time > other.time;
    return seq > other.seq;
  }
};

struct HolderKey {
  uint32_t req;
  uint32_t resource;
  uint32_t slot_key;

  bool operator==(const HolderKey& o) const noexcept {
    return req == o.req && resource == o.resource && slot_key == o.slot_key;
  }
};

struct HolderKeyHash {
  size_t operator()(const HolderKey& k) const noexcept {
    uint64_t h = (static_cast<uint64_t>(k.req) << 32) ^ k.resource;
    h ^= static_cast<uint64_t>(k.slot_key) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<size_t>(h);
  }
};

struct LeaseKey {
  uint32_t resource;
  uint32_t req;       // 0 if shared
  uint32_t key;       // share_key if shared, slot_key if private
  uint8_t is_shared;

  bool operator==(const LeaseKey& o) const noexcept {
    return resource == o.resource && req == o.req && key == o.key &&
           is_shared == o.is_shared;
  }
};

struct LeaseKeyHash {
  size_t operator()(const LeaseKey& k) const noexcept {
    uint64_t h = (static_cast<uint64_t>(k.resource) << 32) ^ k.key;
    h ^= (static_cast<uint64_t>(k.req) << 1) ^ k.is_shared;
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= h >> 29;
    return static_cast<size_t>(h);
  }
};

struct MergeKey {
  uint32_t base_key;
  uint64_t lease_id;

  bool operator==(const MergeKey& o) const noexcept {
    return base_key == o.base_key && lease_id == o.lease_id;
  }
};

struct MergeKeyHash {
  size_t operator()(const MergeKey& k) const noexcept {
    uint64_t h = k.lease_id ^ (static_cast<uint64_t>(k.base_key) * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

struct EventState {
  uint32_t req_idx = 0;
  uint32_t local_idx = 0;
  uint32_t remaining_deps = 0;
  EventId blocker = kNoEvent;
  double ready = 0.0;
  double start = 0.0;
  double end = 0.0;
  double remaining_bytes = 0.0;
  double rate = 0.0;
  double nominal_rate = 0.0;
  uint64_t staging_lease = 0;
  bool merged = false;
};

struct RequestState {
  uint32_t template_idx = 0;
  EventId finish_event = kNoEvent;
  EventId terminal_event = kNoEvent;
  uint32_t pending = 0;
  double arrival = 0.0;
  double start = 0.0;
  double finish = 0.0;
  std::vector<std::pair<int64_t, double>> tokens;
  std::vector<EventState> events;
  size_t segment_span = 0;
  uint32_t segment_repeat = 0;
  std::unordered_map<uint32_t, int64_t> traffic;
  std::vector<LeaseKey> private_leases;
  int64_t merged_transfers = 0;
  bool completed = false;
};

struct HbmRank {
  explicit HbmRank(const HbmCalibratedModel::Config& config) : model(config) {}
  HbmCalibratedModel model;
  uint64_t generation = 0;
  std::vector<EventId> completed;
};

class Engine {
 public:
  Engine(const ReplayInput& in, const std::vector<RequestInput>& requests)
      : in_(in), requests_(requests) {
    if (requests_.empty()) {
      throw ReplayValueError("expected at least one request");
    }
    max_inflight_ = in_.max_inflight ? in_.max_inflight
                                     : static_cast<uint32_t>(requests_.size());
    num_resources_ = static_cast<uint32_t>(
        std::max(in_.capacities.size(), in_.staging_slots.size()));
    kv_used_.assign(in_.kv_capacity.size(), 0);
    kv_peak_.assign(in_.kv_capacity.size(), 0);
    staging_used_.assign(num_resources_, 0);
    staging_peak_.assign(num_resources_, 0);
    staging_queues_.resize(num_resources_);
    compute_queues_.resize(in_.num_compute_ranks);
    compute_busy_.assign(in_.num_compute_ranks, 0);

    res_users_.resize(num_resources_);
    res_in_touched_.assign(num_resources_, 0);
    res_limits_.assign(num_resources_, 0.0);
    res_residual_.assign(num_resources_, 0.0);
    res_slope_.assign(num_resources_, 0.0);

    hbm_.resize(in_.num_compute_ranks);
    for (const auto& [rank, config] : in_.hbm_configs) {
      try {
        hbm_.at(rank) = std::make_unique<HbmRank>(config);
      } catch (const std::invalid_argument&) {
        throw ReplayValueError("invalid calibrated HBM config");
      }
    }

    reqs_.resize(requests_.size());
    for (uint32_t r = 0; r < requests_.size(); ++r) {
      const auto& ri = requests_[r];
      for (const auto& kv : ri.kv_bytes) {
        if (kv.first < in_.kv_capacity.size() && in_.kv_capacity[kv.first] >= 0 &&
            kv.second > in_.kv_capacity[kv.first]) {
          throw ReplayValueError("request exceeds rank KV capacity");
        }
      }
      reqs_[r].arrival = ri.arrival_ns;
      if (!in_.streaming) {
        load_events(r, ri.template_idx);
      } else if (ri.segments.empty()) {
        throw ReplayValueError("request has no segments");
      } else {
        for (const auto& span : ri.segments) {
          if (span.template_idx >= in_.templates.size() || span.count == 0) {
            throw ReplayValueError("invalid segment template index or repeat count");
          }
        }
      }
      schedule(ri.arrival_ns, ACT_ARRIVAL, r);
    }
  }

  ReplayOutput run() {
    while (true) {
      while (!queue_.empty() || !active_.empty()) {
        advance();
        while (!queue_.empty() && queue_.top().time <= now_) {
          HeapItem item = queue_.top();
          queue_.pop();
          switch (item.action) {
            case ACT_ARRIVAL:
              admission_queue_.push_back(item.value);
              admit();
              admission_queue_peak_ = std::max(
                  admission_queue_peak_, static_cast<uint32_t>(admission_queue_.size()));
              break;
            case ACT_HBM:
              step_hbm(item.value, item.generation);
              break;
            case ACT_READY:
              issue(item.value);
              break;
            case ACT_DONE:
              done(item.value);
              break;
          }
        }
      }
      if (!break_staging_deadlock()) {
        break;
      }
    }

    for (const auto& request : reqs_) {
      if (request.pending != 0 || (in_.streaming && !request.completed)) {
        throw ReplayValueError(
            "unfinished DataFlow requests: check graph and capacity");
      }
    }
    if (!staging_holders_.empty()) {
      throw ReplayValueError("unreleased DataFlow staging leases");
    }

    ReplayOutput out;
    out.drained_tick_ns = now_;
    out.kv_peak = kv_peak_;
    out.staging_peak = staging_peak_;
    out.inflight_peak = inflight_peak_;
    out.admission_queue_peak = admission_queue_peak_;
    out.requests.resize(reqs_.size());

    double min_arrival = std::numeric_limits<double>::infinity();
    double max_finish = -std::numeric_limits<double>::infinity();

    for (uint32_t r = 0; r < reqs_.size(); ++r) {
      auto& rs = reqs_[r];
      auto& rr = out.requests[r];
      rr.arrival_ns = rs.arrival;
      rr.start_ns = rs.start;
      EventId end_ev = rs.finish_event != kNoEvent ? rs.finish_event : rs.terminal_event;
      rr.finish_ns = in_.streaming ? rs.finish : event(end_ev).end;
      min_arrival = std::min(min_arrival, rr.arrival_ns);
      max_finish = std::max(max_finish, rr.finish_ns);

      rr.tokens = std::move(rs.tokens);
      if (in_.streaming) {
        rr.transfer_bytes.assign(rs.traffic.begin(), rs.traffic.end());
        rr.merged_transfers = rs.merged_transfers;
        continue;
      }

      std::sort(rr.tokens.begin(), rr.tokens.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      const auto& tmpl = in_.templates[rs.template_idx];
      // Critical path
      std::unordered_map<uint32_t, double> cp_group;
      std::unordered_map<uint32_t, double> cp_res;
      double dep_gap = 0.0;
      EventId cur = end_ev;
      while (cur != kNoEvent) {
        const auto& es = event(cur);
        const auto& spec = tmpl.events[es.local_idx];
        double exposed = es.end - es.ready;
        cp_group[spec.group_id] += exposed;
        if (spec.res_set_id != UINT32_MAX) {
          cp_res[spec.res_set_id] += exposed;
        }
        EventId prev = es.blocker;
        double before = prev != kNoEvent ? event(prev).end : rs.start;
        dep_gap += es.ready - before;
        cur = prev;
      }
      rr.dependency_gap_ns = dep_gap;
      rr.critical_path.assign(cp_group.begin(), cp_group.end());
      rr.critical_path_by_resource_set.assign(cp_res.begin(), cp_res.end());

      // Traffic & merged count
      std::unordered_map<uint32_t, int64_t> traffic;
      int64_t merged_cnt = 0;
      for (uint32_t i = 0; i < rs.events.size(); ++i) {
        const auto& es = rs.events[i];
        const auto& spec = tmpl.events[i];
        if (es.merged) {
          ++merged_cnt;
        } else if (spec.bytes > 0) {
          traffic[spec.group_id] += spec.bytes;
        }
      }
      rr.merged_transfers = merged_cnt;
      rr.transfer_bytes.assign(traffic.begin(), traffic.end());
    }

    out.makespan_ns = max_finish - min_arrival;

    if (in_.include_events) {
      for (const auto& request : reqs_) {
        for (const auto& state : request.events) {
          out.events.push_back({state.ready, state.start, state.end, state.merged});
        }
      }
    }
    return out;
  }

 private:
  const EventSpec& spec_of(const EventState& es) const noexcept {
    return in_.templates[reqs_[es.req_idx].template_idx].events[es.local_idx];
  }

  EventState& event(EventId id) noexcept {
    return reqs_[id >> 32].events[static_cast<uint32_t>(id)];
  }

  void schedule(double time, uint8_t action, EventId value, uint64_t generation = 0) {
    if (!in_.hbm_configs.empty()) time = std::ceil(time);
    queue_.push(HeapItem{time, seq_++, value, action, generation});
  }

  void load_events(uint32_t request, uint32_t template_idx) {
    const auto& tmpl = in_.templates.at(template_idx);
    if (tmpl.events.empty()) throw ReplayValueError("request has no events");
    auto& rs = reqs_[request];
    rs.template_idx = template_idx;
    rs.finish_event = tmpl.finish_event_local < 0
                          ? kNoEvent : event_id(request, tmpl.finish_event_local);
    rs.terminal_event = kNoEvent;
    rs.pending = static_cast<uint32_t>(tmpl.events.size());
    rs.events.clear();
    rs.events.resize(tmpl.events.size());
    for (uint32_t i = 0; i < rs.events.size(); ++i) {
      auto& state = rs.events[i];
      state.req_idx = request;
      state.local_idx = i;
      state.remaining_deps = tmpl.events[i].initial_remaining_deps;
      state.ready = tmpl.events[i].release_ns;
    }
  }

  void schedule_roots(uint32_t request) {
    auto& states = reqs_[request].events;
    for (uint32_t i = 0; i < states.size(); ++i) {
      auto& state = states[i];
      state.ready += now_;
      if (state.remaining_deps == 0) {
        schedule(state.ready, ACT_READY, event_id(request, i));
      }
    }
  }

  bool start_segment(uint32_t request) {
    auto& rs = reqs_[request];
    const auto& spans = requests_[request].segments;
    if (rs.segment_span == spans.size()) return false;
    const auto& span = spans[rs.segment_span];
    load_events(request, span.template_idx);
    if (++rs.segment_repeat == span.count) {
      ++rs.segment_span;
      rs.segment_repeat = 0;
    }
    schedule_roots(request);
    return true;
  }

  void arm_hbm(uint32_t rank, uint64_t tick) {
    auto& state = *hbm_[rank];
    ++state.generation;
    if (tick != HbmCalibratedModel::Idle) {
      schedule(tick, ACT_HBM, rank, state.generation);
    }
  }

  void step_hbm(uint32_t rank, uint64_t generation) {
    auto& state = *hbm_[rank];
    if (state.generation != generation) return;
    state.completed.clear();
    const auto next = state.model.Step(static_cast<uint64_t>(now_));
    // Apply completions in model callback order after Step returns, as in Python.
    for (EventId id : state.completed) done(id);
    arm_hbm(rank, next);
  }

  void admit() {
    while (!admission_queue_.empty() && inflight_ < max_inflight_) {
      uint32_t r = admission_queue_.front();
      const auto& ri = requests_[r];
      for (const auto& kv : ri.kv_bytes) {
        if (kv.first < in_.kv_capacity.size() && in_.kv_capacity[kv.first] >= 0 &&
            kv_used_[kv.first] + kv.second > in_.kv_capacity[kv.first]) {
          return;
        }
      }
      admission_queue_.pop_front();
      ++inflight_;
      inflight_peak_ = std::max(inflight_, inflight_peak_);
      auto& rs = reqs_[r];
      rs.start = now_;
      for (const auto& kv : ri.kv_bytes) {
        if (kv.first >= kv_used_.size()) {
          kv_used_.resize(kv.first + 1, 0);
          kv_peak_.resize(kv.first + 1, 0);
        }
        kv_used_[kv.first] += kv.second;
        if (kv_used_[kv.first] > kv_peak_[kv.first]) {
          kv_peak_[kv.first] = kv_used_[kv.first];
        }
      }
      if (in_.streaming) {
        start_segment(r);
      } else {
        schedule_roots(r);
      }
    }
  }

  void start_compute(int32_t rank) {
    if (compute_busy_[rank] || compute_queues_[rank].empty()) return;
    EventId gid = compute_queues_[rank].front();
    compute_queues_[rank].pop_front();
    compute_busy_[rank] = 1;
    auto& es = event(gid);
    es.start = now_;
    schedule(now_ + spec_of(es).duration_ns, ACT_DONE, gid);
  }

  uint64_t get_or_create_lease(const LeaseKey& lk) {
    auto it = lease_ids_.find(lk);
    if (it != lease_ids_.end()) return it->second;
    uint64_t id = next_lease_id_++;
    lease_ids_.emplace(lk, id);
    if (in_.streaming && !lk.is_shared) reqs_[lk.req].private_leases.push_back(lk);
    return id;
  }

  void admit_staging(uint32_t resource) {
    auto& q = staging_queues_[resource];
    size_t n = q.size();
    for (size_t i = 0; i < n; ++i) {
      EventId gid = q.front();
      q.pop_front();
      auto& es = event(gid);
      const auto& spec = spec_of(es);
      HolderKey holder{es.req_idx, resource, spec.slot_key};
      if (staging_holders_.find(holder) != staging_holders_.end()) {
        throw ReplayValueError("staging slot already held");
      }
      LeaseKey lk{resource, spec.has_share_key ? 0u : es.req_idx,
                  spec.has_share_key ? spec.share_key : spec.slot_key,
                  static_cast<uint8_t>(spec.has_share_key ? 1 : 0)};
      uint64_t lease_id = get_or_create_lease(lk);
      if (staging_refs_.find(lease_id) == staging_refs_.end()) {
        if (staging_used_[resource] >= in_.staging_slots[resource]) {
          q.push_back(gid);
          continue;
        }
        ++staging_used_[resource];
        if (staging_used_[resource] > staging_peak_[resource]) {
          staging_peak_[resource] = staging_used_[resource];
        }
      }
      es.start = now_;
      staging_holders_.emplace(holder, lease_id);
      ++staging_refs_[lease_id];
      schedule(now_, ACT_DONE, gid);
    }
  }

  bool break_staging_deadlock() {
    bool found = false;
    uint32_t best_req = UINT32_MAX;
    uint32_t best_res = UINT32_MAX;
    size_t best_pos = 0;
    for (uint32_t res = 0; res < staging_queues_.size(); ++res) {
      const auto& q = staging_queues_[res];
      for (size_t i = 0; i < q.size(); ++i) {
        const auto& es = event(q[i]);
        if (!found || es.req_idx < best_req) {
          found = true;
          best_req = es.req_idx;
          best_res = res;
          best_pos = i;
        }
      }
    }
    if (!found) {
      return false;
    }
    auto& q = staging_queues_[best_res];
    EventId gid = q[best_pos];
    q.erase(q.begin() + static_cast<std::ptrdiff_t>(best_pos));
    auto& es = event(gid);
    const auto& spec = spec_of(es);
    HolderKey holder{es.req_idx, best_res, spec.slot_key};
    if (staging_holders_.find(holder) != staging_holders_.end()) {
      throw ReplayValueError("staging slot already held");
    }
    LeaseKey lk{best_res, spec.has_share_key ? 0u : es.req_idx,
                spec.has_share_key ? spec.share_key : spec.slot_key,
                static_cast<uint8_t>(spec.has_share_key ? 1 : 0)};
    uint64_t lease_id = get_or_create_lease(lk);
    if (staging_refs_.find(lease_id) == staging_refs_.end()) {
      ++staging_used_[best_res];
      if (staging_used_[best_res] > staging_peak_[best_res]) {
        staging_peak_[best_res] = staging_used_[best_res];
      }
    }
    es.start = now_;
    staging_holders_.emplace(holder, lease_id);
    ++staging_refs_[lease_id];
    schedule(now_, ACT_DONE, gid);
    return true;
  }

  void handle_staging(EventId gid) {
    const auto& es = event(gid);
    const auto& tmpl = in_.templates[reqs_[es.req_idx].template_idx];
    const auto& spec = tmpl.events[es.local_idx];
    if (spec.res_count != 1) {
      throw ReplayValueError("staging event requires exactly one resource");
    }
    uint32_t resource = tmpl.event_resources[spec.res_offset];
    if (resource >= in_.staging_slots.size() || in_.staging_slots[resource] <= 0) {
      throw ReplayValueError("missing slot count for staging resource");
    }
    if (spec.kind == EventKind::STAGE_ACQUIRE) {
      staging_queues_[resource].push_back(gid);
      admit_staging(resource);
      return;
    }
    HolderKey key{es.req_idx, resource, spec.slot_key};
    auto it = staging_holders_.find(key);
    if (it == staging_holders_.end()) {
      throw ReplayValueError("unmatched staging release");
    }
    uint64_t lease_id = it->second;
    staging_holders_.erase(it);
    auto& ref = staging_refs_[lease_id];
    --ref;
    if (ref == 0) {
      staging_refs_.erase(lease_id);
      staging_resident_transfers_.erase(lease_id);
      --staging_used_[resource];
    }
    schedule(now_, ACT_DONE, gid);
    admit_staging(resource);
  }

  void issue(EventId gid) {
    auto& es = event(gid);
    const auto& tmpl = in_.templates[reqs_[es.req_idx].template_idx];
    const auto& spec = tmpl.events[es.local_idx];
    es.start = now_;
    if (spec.kind == EventKind::COMPUTE) {
      compute_queues_[spec.compute_rank].push_back(gid);
      start_compute(spec.compute_rank);
      return;
    }
    if (spec.kind == EventKind::STAGE_ACQUIRE ||
        spec.kind == EventKind::STAGE_RELEASE) {
      handle_staging(gid);
      return;
    }
    if (spec.has_merge_key) {
      uint64_t lease_id = 0;
      if (spec.has_stage_resource) {
        HolderKey holder{es.req_idx, spec.stage_resource, spec.slot_key};
        auto hit = staging_holders_.find(holder);
        if (hit == staging_holders_.end()) {
          throw ReplayValueError("transfer has no staging lease");
        }
        lease_id = hit->second;
        es.staging_lease = lease_id;
        MergeKey mk{spec.base_merge_key, lease_id};
        auto rit = staging_resident_transfers_.find(lease_id);
        if (rit != staging_resident_transfers_.end() &&
            rit->second.find(mk) != rit->second.end()) {
          es.merged = true;
          schedule(now_, ACT_DONE, gid);
          return;
        }
      }
      MergeKey mk{spec.base_merge_key, lease_id};
      auto sit = shared_transfers_.find(mk);
      if (sit != shared_transfers_.end()) {
        es.merged = true;
        followers_[sit->second].push_back(gid);
        return;
      }
      shared_transfers_.emplace(mk, gid);
    }
    if (!in_.hbm_configs.empty() && spec.bytes > 0 &&
        (spec.kind == EventKind::HBM_READ || spec.kind == EventKind::HBM_WRITE)) {
      if (spec.hbm_rank >= hbm_.size() || !hbm_[spec.hbm_rank]) {
        throw ReplayValueError("missing calibrated HBM configuration for event rank");
      }
      auto& state = *hbm_[spec.hbm_rank];
      state.model.Submit(spec.bytes, spec.kind == EventKind::HBM_WRITE,
                         static_cast<uint64_t>(now_), [&state, gid](uint64_t) {
                           state.completed.push_back(gid);
                         });
      auto next = state.model.NextEventNs();
      if (next == HbmCalibratedModel::Idle) {
        throw ReplayValueError("calibrated HBM rejected a replay transfer");
      }
      arm_hbm(spec.hbm_rank, next);
      return;
    }
    double service = spec.duration_ns - spec.fixed_latency_ns;
    if (spec.res_count == 0 || !in_.has_any_capacity || spec.bytes == 0 ||
        service == 0.0) {
      schedule(now_ + spec.duration_ns, ACT_DONE, gid);
      return;
    }
    for (uint32_t i = 0; i < spec.res_count; ++i) {
      uint32_t rid = tmpl.event_resources[spec.res_offset + i];
      if (rid >= in_.capacities.size() || !in_.capacities[rid].configured) {
        throw ReplayValueError("missing capacity for resource");
      }
    }
    es.remaining_bytes = static_cast<double>(spec.bytes);
    es.nominal_rate = static_cast<double>(spec.bytes) / service;
    es.rate = es.nominal_rate;
    active_.push_back(gid);
    rates_dirty_ = true;
  }

  void done(EventId gid) {
    auto& es = event(gid);
    es.end = now_;
    auto& rs = reqs_[es.req_idx];
    const auto& tmpl = in_.templates[rs.template_idx];
    const auto& spec = tmpl.events[es.local_idx];
    --rs.pending;
    rs.terminal_event = gid;

    if (spec.kind == EventKind::COMPUTE) {
      compute_busy_[spec.compute_rank] = 0;
      if (in_.hbm_configs.empty()) start_compute(spec.compute_rank);
    }
    if (spec.kind == EventKind::TOKEN) {
      rs.tokens.emplace_back(spec.pass, now_);
    }
    if (spec.has_merge_key && !es.merged) {
      MergeKey mk{spec.base_merge_key, es.staging_lease};
      shared_transfers_.erase(mk);
      if (es.staging_lease != 0) {
        staging_resident_transfers_[es.staging_lease].insert(mk);
      }
      auto fit = followers_.find(gid);
      if (fit != followers_.end()) {
        for (EventId f : fit->second) {
          schedule(now_, ACT_DONE, f);
        }
        followers_.erase(fit);
      }
    }

    uint32_t dep_end = spec.dep_offset + spec.dep_count;
    for (uint32_t d = spec.dep_offset; d < dep_end; ++d) {
      EventId dep_gid = event_id(es.req_idx, tmpl.dep_targets[d]);
      auto& dep = event(dep_gid);
      double ready = now_ + tmpl.dep_lags[d];
      if (ready > dep.ready ||
          (ready == dep.ready &&
           (dep.blocker == kNoEvent || es.end > event(dep.blocker).end))) {
        dep.ready = ready;
        dep.blocker = gid;
      }
      --dep.remaining_deps;
      if (dep.remaining_deps == 0) {
        schedule(dep.ready, ACT_READY, dep_gid);
      }
    }

    if (!in_.hbm_configs.empty() && spec.kind == EventKind::COMPUTE) {
      start_compute(spec.compute_rank);
    }
    if (in_.streaming) {
      if (es.merged) {
        ++rs.merged_transfers;
      } else if (spec.bytes > 0) {
        rs.traffic[spec.group_id] += spec.bytes;
      }
      const auto request = es.req_idx;
      if (rs.pending == 0 && !start_segment(request)) {
        rs.finish = now_;
        rs.completed = true;
        std::vector<EventState>().swap(rs.events);
        for (const auto& key : rs.private_leases) {
          auto lease = lease_ids_.find(key);
          staging_resident_transfers_.erase(lease->second);
          lease_ids_.erase(lease);
        }
        std::vector<LeaseKey>().swap(rs.private_leases);
        release(request);
      }
    } else if (gid == rs.finish_event || (rs.finish_event == kNoEvent && rs.pending == 0)) {
      release(es.req_idx);
    }
  }

  void release(uint32_t request) {
    --inflight_;
    for (const auto& kv : requests_[request].kv_bytes) {
      kv_used_[kv.first] -= kv.second;
    }
    admit();
  }

  void compute_rates() {
    rates_dirty_ = false;
    if (active_.empty()) return;

    touched_res_.clear();
    for (uint32_t a = 0; a < active_.size(); ++a) {
      EventId gid = active_[a];
      auto& es = event(gid);
      es.rate = es.nominal_rate;
      const auto& tmpl = in_.templates[reqs_[es.req_idx].template_idx];
      const auto& spec = tmpl.events[es.local_idx];
      for (uint32_t i = 0; i < spec.res_count; ++i) {
        uint32_t rid = tmpl.event_resources[spec.res_offset + i];
        if (!res_in_touched_[rid]) {
          res_in_touched_[rid] = 1;
          touched_res_.push_back(rid);
        }
        res_users_[rid].push_back(a);
      }
    }

    shared_res_.clear();
    for (uint32_t rid : touched_res_) {
      const auto& users = res_users_[rid];
      if (users.size() > 1) {
        uint32_t first_req = event(active_[users[0]]).req_idx;
        for (size_t i = 1; i < users.size(); ++i) {
          if (event(active_[users[i]]).req_idx != first_req) {
            shared_res_.push_back(rid);
            break;
          }
        }
      }
    }

    if (shared_res_.empty()) {
      for (uint32_t rid : touched_res_) {
        res_users_[rid].clear();
        res_in_touched_[rid] = 0;
      }
      return;
    }

    constrained_.assign(active_.size(), 0);
    size_t constrained_count = 0;
    for (uint32_t rid : shared_res_) {
      const auto& cap = in_.capacities[rid];
      double limit = cap.scalar;
      if (cap.directional) {
        const auto& users = res_users_[rid];
        Direction first_dir = spec_of(event(active_[users[0]])).direction;
        bool same = true;
        for (size_t i = 1; i < users.size(); ++i) {
          if (spec_of(event(active_[users[i]])).direction != first_dir) {
            same = false;
            break;
          }
        }
        limit = cap.dir[same ? static_cast<uint8_t>(first_dir)
                             : static_cast<uint8_t>(Direction::MIXED)];
      }
      res_limits_[rid] = limit;
      res_residual_[rid] = limit;
      for (uint32_t a : res_users_[rid]) {
        if (!constrained_[a]) {
          constrained_[a] = 1;
          ++constrained_count;
        }
      }
    }

    double fraction = 0.0;
    while (constrained_count > 0) {
      double step = 1.0 - fraction;
      for (uint32_t rid : shared_res_) {
        double slope = 0.0;
        for (uint32_t a : res_users_[rid]) {
          if (constrained_[a]) {
            slope += event(active_[a]).nominal_rate;
          }
        }
        res_slope_[rid] = slope;
        if (slope > 0.0) {
          double cand = std::max(0.0, res_residual_[rid]) / slope;
          if (cand < step) step = cand;
        }
      }
      fraction += step;
      if (fraction >= 1.0) break;

      bool advanced = false;
      for (uint32_t rid : shared_res_) {
        double slope = res_slope_[rid];
        if (slope == 0.0) continue;
        res_residual_[rid] -= step * slope;
        if (res_residual_[rid] > 1e-12 * res_limits_[rid]) continue;
        for (uint32_t a : res_users_[rid]) {
          if (constrained_[a]) {
            constrained_[a] = 0;
            --constrained_count;
            event(active_[a]).rate = event(active_[a]).nominal_rate * fraction;
            advanced = true;
          }
        }
      }
      if (!advanced) {
        for (uint32_t rid : touched_res_) {
          res_users_[rid].clear();
          res_in_touched_[rid] = 0;
        }
        throw ReplayRuntimeError("DataFlow resource allocation failed to advance");
      }
    }

    for (uint32_t rid : touched_res_) {
      res_users_[rid].clear();
      res_in_touched_[rid] = 0;
    }
  }

  void advance() {
    double next_event =
        queue_.empty() ? std::numeric_limits<double>::infinity() : queue_.top().time;
    if (rates_dirty_) {
      compute_rates();
    }
    double next_transfer = std::numeric_limits<double>::infinity();
    for (EventId gid : active_) {
      const auto& es = event(gid);
      if (es.rate > 0.0) {
        double t = es.remaining_bytes / es.rate;
        if (t < next_transfer) next_transfer = t;
      }
    }
    double dt_event = next_event - now_;
    double elapsed = std::min(dt_event, next_transfer);
    if (!std::isfinite(elapsed)) {
      throw ReplayValueError("DataFlow replay stalled with unfinished transfers");
    }
    if (dt_event <= next_transfer) {
      now_ = next_event;
    } else {
      now_ += elapsed;
    }

    if (!active_.empty()) {
      size_t write_idx = 0;
      for (size_t i = 0; i < active_.size(); ++i) {
        EventId gid = active_[i];
        auto& es = event(gid);
        const auto& spec = spec_of(es);
        es.remaining_bytes -= es.rate * elapsed;
        double tol = std::max(1e-9, static_cast<double>(spec.bytes) * 1e-12);
        if (es.remaining_bytes <= tol) {
          schedule(now_ + spec.fixed_latency_ns, ACT_DONE, gid);
          rates_dirty_ = true;
        } else {
          active_[write_idx++] = gid;
        }
      }
      active_.resize(write_idx);
    }
  }

  const ReplayInput& in_;
  const std::vector<RequestInput>& requests_;
  uint32_t max_inflight_ = 0;
  uint32_t num_resources_ = 0;
  uint32_t inflight_ = 0;
  uint32_t inflight_peak_ = 0;
  uint32_t admission_queue_peak_ = 0;
  double now_ = 0.0;
  uint64_t seq_ = 0;
  uint64_t next_lease_id_ = 1;
  bool rates_dirty_ = false;

  std::vector<RequestState> reqs_;
  std::vector<EventId> active_;
  std::vector<std::unique_ptr<HbmRank>> hbm_;
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> queue_;
  std::deque<uint32_t> admission_queue_;

  std::vector<int64_t> kv_used_;
  std::vector<int64_t> kv_peak_;
  std::vector<int64_t> staging_used_;
  std::vector<int64_t> staging_peak_;
  std::vector<std::deque<EventId>> staging_queues_;
  std::vector<std::deque<EventId>> compute_queues_;
  std::vector<uint8_t> compute_busy_;

  std::unordered_map<HolderKey, uint64_t, HolderKeyHash> staging_holders_;
  std::unordered_map<LeaseKey, uint64_t, LeaseKeyHash> lease_ids_;
  std::unordered_map<uint64_t, int64_t> staging_refs_;
  std::unordered_map<uint64_t, std::unordered_set<MergeKey, MergeKeyHash>>
      staging_resident_transfers_;
  std::unordered_map<MergeKey, EventId, MergeKeyHash> shared_transfers_;
  std::unordered_map<EventId, std::vector<EventId>> followers_;

  // Scratch buffers for compute_rates()
  std::vector<std::vector<uint32_t>> res_users_;
  std::vector<uint8_t> res_in_touched_;
  std::vector<uint32_t> touched_res_;
  std::vector<uint32_t> shared_res_;
  std::vector<uint8_t> constrained_;
  std::vector<double> res_limits_;
  std::vector<double> res_residual_;
  std::vector<double> res_slope_;
};

}  // namespace

ReplayOutput run_replay(const ReplayInput& input) {
  return run_replay(input, input.requests);
}

ReplayOutput run_replay(const ReplayInput& input,
                        const std::vector<RequestInput>& requests) {
  Engine engine(input, requests);
  return engine.run();
}

}  // namespace simai_hbf
