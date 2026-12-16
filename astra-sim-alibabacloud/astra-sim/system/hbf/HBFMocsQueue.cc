#include "astra-sim/system/hbf/HBFMocsQueue.hh"

#include <algorithm>

namespace AstraSim {
namespace HBF {

HBFMocsQueue::HBFMocsQueue()
    : enabled_(false),
      limit_(0),
      last_tick_(0),
      area_(0.0),
      stall_ns_(0),
      peak_outstanding_(0) {}

void HBFMocsQueue::Configure(MocsMode mode, uint32_t limit) {
  enabled_ = mode == MocsMode::LIMITED && limit > 0;
  limit_ = limit;
}

void HBFMocsQueue::AdvanceTo(Tick now) {
  if (now <= last_tick_) {
    return;
  }
  while (!outstanding_.empty() && *outstanding_.begin() <= now) {
    const Tick head = *outstanding_.begin();
    area_ += static_cast<double>(outstanding_.size()) *
             static_cast<double>(head - last_tick_);
    last_tick_ = head;
    outstanding_.erase(outstanding_.begin());
  }
  area_ += static_cast<double>(outstanding_.size()) *
           static_cast<double>(now - last_tick_);
  last_tick_ = now;
}

Tick HBFMocsQueue::Admit(Tick now) {
  AdvanceTo(now);
  if (!enabled_) {
    return now;
  }
  if (outstanding_.size() < limit_) {
    return now;
  }
  const Tick release = *outstanding_.begin();
  AdvanceTo(release);
  stall_ns_ += release - now;
  return release;
}

void HBFMocsQueue::Complete(Tick ready) {
  if (!enabled_) {
    return;
  }
  outstanding_.insert(ready);
  peak_outstanding_ = std::max(
      peak_outstanding_, static_cast<uint32_t>(outstanding_.size()));
}

double HBFMocsQueue::MeanOutstanding(Tick start, Tick end) const {
  if (!enabled_ || end <= start) {
    return 0.0;
  }
  double area = area_;
  if (end > last_tick_) {
    area += static_cast<double>(outstanding_.size()) *
            static_cast<double>(end - last_tick_);
  }
  const double mean = area / static_cast<double>(end - start);
  return std::min(static_cast<double>(limit_), std::max(0.0, mean));
}

}  // namespace HBF
}  // namespace AstraSim