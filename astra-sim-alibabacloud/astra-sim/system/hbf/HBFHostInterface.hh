/******************************************************************************
OCP Host Interface model: one independent bandwidth calendar per Host Channel
(HBF_Modeling_Spec_v1.0 sections 2.2 and 5.1).
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_HOST_INTERFACE_HH__
#define __ASTRA_SIM_HBF_HOST_INTERFACE_HH__

#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

class HBFHostInterface {
 public:
  struct AdvanceResult {
    Tick ready = 0;
    Tick wait = 0;
    Tick transfer = 0;
  };

  explicit HBFHostInterface(const HBFParams& params);

  // Transfers `bytes` of host payload on one channel. Hits and misses both
  // consume this resource; a request cannot borrow another channel's calendar.
  AdvanceResult Advance(uint32_t channel, uint64_t bytes, Tick now);

  uint32_t channel_count() const {
    return static_cast<uint32_t>(channels_.size());
  }
  double channel_bandwidth_bytes_per_ns() const {
    return bandwidth_bytes_per_ns_;
  }
  uint64_t channel_bytes(uint32_t channel) const {
    return channels_[channel].bytes;
  }
  uint64_t channel_busy_ns(uint32_t channel) const {
    return channels_[channel].busy_ns;
  }
  uint64_t total_bytes() const;
  double ChannelUtilization(uint32_t channel, Tick start, Tick end) const;
  double Utilization(Tick start, Tick end) const;

 private:
  struct ChannelState {
    Tick available = 0;
    uint64_t busy_ns = 0;
    uint64_t bytes = 0;
  };

  double bandwidth_bytes_per_ns_;
  std::vector<ChannelState> channels_;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_HOST_INTERFACE_HH__