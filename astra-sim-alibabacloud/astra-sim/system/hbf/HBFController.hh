/******************************************************************************
Read-path orchestrator for one Node-local HBF pool.

Resources stay separate, as required by HBF_Modeling_Spec_v1.0 section 5.1:
  * HBFNandArray       - per-bank Sense calendars and the page cache
  * HBFHostInterface   - per-Host-Channel payload calendars
  * HBFMocsQueue       - outstanding-command admission
  * optional GPU link / internal fill calendars (only when configured)
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_CONTROLLER_HH__
#define __ASTRA_SIM_HBF_CONTROLLER_HH__

#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFHostInterface.hh"
#include "astra-sim/system/hbf/HBFMocsQueue.hh"
#include "astra-sim/system/hbf/HBFNandArray.hh"
#include "astra-sim/system/hbf/HBFStats.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

class HBFController {
 public:
  explicit HBFController(const HBFParams& params);

  HBFServiceResult ScheduleRead(uint32_t rank,
                                const std::vector<WeightBlock>& blocks,
                                Tick now);
  // Write path is a project scenario, not part of the read-path spec.
  HBFServiceResult ScheduleWrite(uint32_t rank, uint64_t bytes, Tick now);

  double HostInterfaceUtilization(Tick start, Tick end) const;
  double NandSenseUtilization(Tick start, Tick end) const;
  uint64_t NandPeakBandwidthBps() const {
    return params_.NandPeakBandwidthBps();
  }

  const HBFParams& params() const { return params_; }
  const HBFStats& stats() const { return stats_; }
  const HBFNandArray& nand() const { return nand_; }
  const HBFHostInterface& host_interface() const { return host_; }
  const HBFMocsQueue& mocs() const { return mocs_; }
  Tick ReadReadyAt() const { return read_ready_at_; }
  Tick WriteReadyAt() const { return write_ready_at_; }

 private:
  struct Calendar {
    Tick available = 0;
    Tick busy_ns = 0;
  };

  Tick AdvanceCalendar(Calendar* calendar, uint64_t bytes,
                       double bytes_per_ns, Tick now, uint64_t* wait_ns,
                       uint64_t* transfer_ns);

  HBFParams params_;
  HBFNandArray nand_;
  HBFHostInterface host_;
  HBFMocsQueue mocs_;
  HBFStats stats_;
  std::vector<Calendar> link_calendars_;
  Calendar internal_fill_;
  Tick media_write_available_ = 0;
  Tick read_ready_at_ = 0;
  Tick write_ready_at_ = 0;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_CONTROLLER_HH__