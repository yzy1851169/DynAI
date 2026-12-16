#include "astra-sim/system/memory/HbmCalibratedModel.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace AstraSim::Memory {

HbmCalibratedModel::Config HbmCalibratedModel::Preset(const std::string& name,
                                                      double peak_Bps,
                                                      uint32_t total_pcs,
                                                      uint32_t burst_bytes) {
  Config c;
  c.peak_Bps = peak_Bps;
  c.total_pcs = total_pcs;
  c.burst_bytes = burst_bytes;
  if (name == "default" || name.empty()) {
    c.eff_read = 0.88;
    c.eff_write = 0.87;
    c.eff_rw = 0.75;
    c.base_lat_read_ns = 35.0;
    c.base_lat_write_ns = 19.0;
    c.small_req_pc_cap = true;
  } else if (name == "conservative") {
    c.eff_read = 0.84;
    c.eff_write = 0.84;
    c.eff_rw = 0.67;
    c.base_lat_read_ns = 45.0;
    c.base_lat_write_ns = 25.0;
    c.small_req_pc_cap = true;
  } else if (name == "optimistic") {
    c.eff_read = 0.94;
    c.eff_write = 0.94;
    c.eff_rw = 0.82;
    c.base_lat_read_ns = 25.0;
    c.base_lat_write_ns = 14.0;
    c.small_req_pc_cap = true;
  } else {
    throw std::invalid_argument("unknown SIMAI_HBM_PRESET: " + name);
  }
  return c;
}

HbmCalibratedModel::HbmCalibratedModel(Config config) : config_(config) {
  if (!(config_.peak_Bps > 0.0) || !config_.total_pcs || !config_.burst_bytes ||
      !(config_.eff_read > 0.0) || !(config_.eff_write > 0.0) ||
      !(config_.eff_rw > 0.0) || config_.base_lat_read_ns < 0.0 ||
      config_.base_lat_write_ns < 0.0) {
    throw std::invalid_argument("invalid HbmCalibratedModel configuration");
  }
}

double HbmCalibratedModel::ComputeCapBps(uint64_t bytes, bool write) const {
  const double dir_Bps =
      config_.peak_Bps * (write ? config_.eff_write : config_.eff_read);
  if (!config_.small_req_pc_cap) return dir_Bps;
  const uint64_t bursts = (bytes + config_.burst_bytes - 1) / config_.burst_bytes;
  const double pc_frac =
      std::min(1.0, static_cast<double>(bursts) / static_cast<double>(config_.total_pcs));
  return dir_Bps * pc_frac;
}

void HbmCalibratedModel::Submit(uint64_t bytes, bool write, uint64_t arrival_ns,
                                Completion completion) {
  if (static_cast<double>(arrival_ns) + 1e-6 < now_ns_) {
    throw std::logic_error("HbmCalibratedModel request arrival moved backwards");
  }
  if (!bytes) {
    if (completion) completion(arrival_ns);
    return;
  }
  Request req;
  req.total_bytes = bytes;
  req.remaining_bytes = static_cast<double>(bytes);
  req.write = write;
  req.arrival_ns = arrival_ns;
  req.cap_Bps = ComputeCapBps(bytes, write);
  req.completion = std::move(completion);
  pending_arrivals_.emplace(arrival_ns, std::move(req));
}

void HbmCalibratedModel::ComputeRates(std::vector<double>& rates) const {
  const size_t n = active_.size();
  rates.assign(n, 0.0);
  if (n == 0) return;

  bool has_read = false;
  bool has_write = false;
  for (const auto& r : active_) {
    if (r.write) has_write = true;
    else has_read = true;
  }
  const double pool_Bps =
      (has_read && has_write)
          ? config_.peak_Bps * config_.eff_rw
          : config_.peak_Bps * (has_write ? config_.eff_write : config_.eff_read);

  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return active_[a].cap_Bps < active_[b].cap_Bps;
  });

  double remaining_bw = pool_Bps;
  for (size_t i = 0; i < n; ++i) {
    const size_t rem = n - i;
    const double fair = remaining_bw / static_cast<double>(rem);
    const size_t idx = order[i];
    if (active_[idx].cap_Bps <= fair) {
      rates[idx] = active_[idx].cap_Bps;
      remaining_bw -= active_[idx].cap_Bps;
      if (remaining_bw < 0.0) remaining_bw = 0.0;
    } else {
      for (size_t j = i; j < n; ++j) {
        rates[order[j]] = fair;
      }
      break;
    }
  }
}

double HbmCalibratedModel::EarliestTransferFinishNs(
    const std::vector<double>& rates) const {
  double best = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < active_.size(); ++i) {
    if (rates[i] <= 0.0) continue;
    const double dt_ns = (active_[i].remaining_bytes * 1e9) / rates[i];
    const double finish_ns = now_ns_ + dt_ns;
    // A residual transfer can be smaller than one representable absolute
    // time increment. Schedule the next representable tick so Step advances.
    const double next_ns = finish_ns > now_ns_
        ? finish_ns
        : std::nextafter(now_ns_, std::numeric_limits<double>::infinity());
    best = std::min(best, next_ns);
  }
  return best;
}

void HbmCalibratedModel::AdvanceActive(double dt_ns,
                                       const std::vector<double>& rates) {
  if (dt_ns <= 0.0 || active_.empty()) return;
  for (size_t i = 0; i < active_.size(); ++i) {
    active_[i].remaining_bytes -= rates[i] * (dt_ns * 1e-9);
    if (active_[i].remaining_bytes < 0.0) active_[i].remaining_bytes = 0.0;
  }
}

void HbmCalibratedModel::AdmitDue(double now_ns) {
  while (!pending_arrivals_.empty() &&
         static_cast<double>(pending_arrivals_.begin()->first) <= now_ns + 1e-9) {
    auto node = pending_arrivals_.extract(pending_arrivals_.begin());
    active_.push_back(std::move(node.mapped()));
    stats_.peak_active = std::max<uint64_t>(stats_.peak_active, active_.size());
  }
}

void HbmCalibratedModel::DrainCompletedTransfers(double now_ns) {
  size_t write_idx = 0;
  for (size_t i = 0; i < active_.size(); ++i) {
    const double tol = std::max(1e-3, static_cast<double>(active_[i].total_bytes) * 1e-12);
    if (active_[i].remaining_bytes <= tol) {
      const double lat = active_[i].write ? config_.base_lat_write_ns
                                          : config_.base_lat_read_ns;
      const double done_ns = now_ns + lat;
      pipeline_completions_.emplace(
          done_ns,
          PipelineDone{active_[i].arrival_ns, active_[i].total_bytes,
                       active_[i].write, std::move(active_[i].completion)});
    } else {
      if (write_idx != i) active_[write_idx] = std::move(active_[i]);
      ++write_idx;
    }
  }
  active_.resize(write_idx);
}

void HbmCalibratedModel::FireDuePipeline(
    double now_ns, std::vector<std::pair<uint64_t, Completion>>& ready) {
  while (!pipeline_completions_.empty() &&
         pipeline_completions_.begin()->first <= now_ns + 1e-9) {
    auto node = pipeline_completions_.extract(pipeline_completions_.begin());
    const uint64_t finish_ns = std::max<uint64_t>(
        node.mapped().arrival_ns,
        static_cast<uint64_t>(std::llround(node.key())));
    ++stats_.requests;
    stats_.bytes[node.mapped().write] += node.mapped().total_bytes;
    if (node.mapped().completion) {
      ready.emplace_back(finish_ns, std::move(node.mapped().completion));
    }
  }
}

uint64_t HbmCalibratedModel::NextEventNs() const {
  double best = std::numeric_limits<double>::infinity();
  if (!pending_arrivals_.empty()) {
    best = std::min(best, static_cast<double>(pending_arrivals_.begin()->first));
  }
  if (!pipeline_completions_.empty()) {
    best = std::min(best, pipeline_completions_.begin()->first);
  }
  if (!active_.empty()) {
    std::vector<double> rates;
    ComputeRates(rates);
    best = std::min(best, EarliestTransferFinishNs(rates));
  }
  if (!std::isfinite(best)) return Idle;
  if (best <= 0.0) return 0;
  return static_cast<uint64_t>(std::ceil(best));
}

uint64_t HbmCalibratedModel::Step(uint64_t now_ns) {
  const double target = static_cast<double>(now_ns);
  if (target + 1e-6 < now_ns_) {
    throw std::logic_error("HbmCalibratedModel clock moved backwards");
  }
  ++stats_.steps;
  std::vector<std::pair<uint64_t, Completion>> ready;
  std::vector<double> rates;

  for (;;) {
    AdmitDue(now_ns_);
    DrainCompletedTransfers(now_ns_);
    FireDuePipeline(now_ns_, ready);

    double next_ev = std::numeric_limits<double>::infinity();
    if (!pending_arrivals_.empty()) {
      next_ev = std::min(next_ev, static_cast<double>(pending_arrivals_.begin()->first));
    }
    if (!pipeline_completions_.empty()) {
      next_ev = std::min(next_ev, pipeline_completions_.begin()->first);
    }
    if (!active_.empty()) {
      ComputeRates(rates);
      next_ev = std::min(next_ev, EarliestTransferFinishNs(rates));
    }

    if (next_ev > target + 1e-9) {
      if (target > now_ns_) {
        if (!active_.empty()) {
          ComputeRates(rates);
          AdvanceActive(target - now_ns_, rates);
        }
        now_ns_ = target;
      }
      break;
    }

    const double step_to = std::max(now_ns_, next_ev);
    if (step_to > now_ns_ && !active_.empty()) {
      AdvanceActive(step_to - now_ns_, rates);
    }
    now_ns_ = step_to;
  }

  for (auto& item : ready) {
    item.second(item.first);
  }
  return NextEventNs();
}

}  // namespace AstraSim::Memory
