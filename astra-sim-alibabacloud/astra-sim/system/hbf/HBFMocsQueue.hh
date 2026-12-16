/******************************************************************************
OCP MOCS admission model: outstanding-command credits
(HBF_Modeling_Spec_v1.0 section 6).
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_MOCS_QUEUE_HH__
#define __ASTRA_SIM_HBF_MOCS_QUEUE_HH__

#include <set>
#include <string>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

class HBFMocsQueue {
 public:
  HBFMocsQueue();

  void Configure(MocsMode mode, uint32_t limit);

  // Returns the tick at which a command issued at `now` may start. A full
  // credit window delays the command until the earliest completion.
  Tick Admit(Tick now);
  // Registers the completion tick of the most recently admitted command.
  void Complete(Tick ready);

  bool enabled() const { return enabled_; }
  uint32_t limit() const { return limit_; }
  uint64_t stall_ns() const { return stall_ns_; }
  uint32_t peak_outstanding() const { return peak_outstanding_; }
  uint64_t last_tick() const { return last_tick_; }
  double MeanOutstanding(Tick start, Tick end) const;
  std::string ModeName() const { return enabled_ ? "limited" : "unbounded"; }

 private:
  void AdvanceTo(Tick now);

  bool enabled_;
  uint32_t limit_;
  std::multiset<Tick> outstanding_;
  Tick last_tick_;
  double area_;
  uint64_t stall_ns_;
  uint32_t peak_outstanding_;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_MOCS_QUEUE_HH__