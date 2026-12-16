#include "astra-sim/system/hbf/HBFHostInterface.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace AstraSim {
namespace HBF {

HBFHostInterface::HBFHostInterface(const HBFParams& params)
    : bandwidth_bytes_per_ns_(params.HostChannelBytesPerNs()),
      channels_(params.host_channels) {
  if (bandwidth_bytes_per_ns_ <= 0.0) {
    throw std::runtime_error("HBF host channel bandwidth is zero");
  }
}

uint64_t HBFHostInterface::total_bytes() const {
  uint64_t total = 0;
  for (size_t i = 0; i < channels_.size(); ++i) {
    total += channels_[i].bytes;
  }
  return total;
}

HBFHostInterface::AdvanceResult HBFHostInterface::Advance(uint32_t channel,
                                                          uint64_t bytes,
                                                          Tick now) {
  if (channel >= channels_.size()) {
    throw std::runtime_error("HBF host channel index out of range");
  }
  AdvanceResult result;
  result.ready = now;
  if (bytes == 0) {
    return result;
  }
  ChannelState& state = channels_[channel];
  const Tick transfer = static_cast<Tick>(
      std::ceil(static_cast<double>(bytes) / bandwidth_bytes_per_ns_));
  const Tick start = std::max(now, state.available);
  result.wait = start - now;
  result.transfer = transfer;
  result.ready = start + transfer;
  state.available = result.ready;
  state.busy_ns += transfer;
  state.bytes += bytes;
  return result;
}

double HBFHostInterface::ChannelUtilization(uint32_t channel, Tick start,
                                            Tick end) const {
  if (end <= start || channel >= channels_.size()) {
    return 0.0;
  }
  const double capacity = static_cast<double>(end - start);
  return std::min(1.0,
                  static_cast<double>(channels_[channel].busy_ns) / capacity);
}

double HBFHostInterface::Utilization(Tick start, Tick end) const {
  if (end <= start || channels_.empty()) {
    return 0.0;
  }
  uint64_t busy = 0;
  for (size_t i = 0; i < channels_.size(); ++i) {
    busy += channels_[i].busy_ns;
  }
  const double capacity =
      static_cast<double>(end - start) * channels_.size();
  return std::min(1.0, static_cast<double>(busy) / capacity);
}

}  // namespace HBF
}  // namespace AstraSim