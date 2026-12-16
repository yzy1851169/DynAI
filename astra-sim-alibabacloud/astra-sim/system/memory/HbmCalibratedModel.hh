#ifndef ASTRA_SIM_HBM_CALIBRATED_MODEL_HH
#define ASTRA_SIM_HBM_CALIBRATED_MODEL_HH

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace AstraSim::Memory {

// Request-level, event-driven HBM model with:
//   1. True arrival-time admission (no future-arrival calendar reservation).
//   2. Single half-duplex shared bandwidth pool with direction-dependent
//      calibrated efficiency (eta_R, eta_W, eta_RW).
//   3. Water-filling Max-Min Fair Share with optional small-request PC cap.
//   4. Additive per-direction base pipeline latency (L_R, L_W).
// Complexity is O(N log N) in logical request count, independent of total bytes.
class HbmCalibratedModel {
 public:
  using Completion = std::function<void(uint64_t)>;
  static constexpr uint64_t Idle = UINT64_MAX;

  struct Config {
    double peak_Bps = 4e12;
    uint32_t total_pcs = 192;
    uint32_t burst_bytes = 32;
    double eff_read = 0.88;
    double eff_write = 0.87;
    double eff_rw = 0.75;
    double base_lat_read_ns = 35.0;
    double base_lat_write_ns = 19.0;
    bool small_req_pc_cap = true;
  };

  struct Stats {
    uint64_t requests = 0;
    uint64_t bytes[2]{};
    uint64_t steps = 0;
    uint64_t peak_active = 0;
  };

  static Config Preset(const std::string& name, double peak_Bps,
                       uint32_t total_pcs, uint32_t burst_bytes = 32);

  explicit HbmCalibratedModel(Config config);

  void Submit(uint64_t bytes, bool write, uint64_t arrival_ns,
              Completion completion);
  uint64_t Step(uint64_t now_ns);
  uint64_t NextEventNs() const;
  const Stats& stats() const { return stats_; }
  const Config& config() const { return config_; }

 private:
  struct Request {
    uint64_t total_bytes = 0;
    double remaining_bytes = 0.0;
    bool write = false;
    uint64_t arrival_ns = 0;
    double cap_Bps = 0.0;
    Completion completion;
  };

  struct PipelineDone {
    uint64_t arrival_ns = 0;
    uint64_t total_bytes = 0;
    bool write = false;
    Completion completion;
  };

  double ComputeCapBps(uint64_t bytes, bool write) const;
  void ComputeRates(std::vector<double>& rates) const;
  double EarliestTransferFinishNs(const std::vector<double>& rates) const;
  void AdvanceActive(double dt_ns, const std::vector<double>& rates);
  void AdmitDue(double now_ns);
  void DrainCompletedTransfers(double now_ns);
  void FireDuePipeline(double now_ns, std::vector<std::pair<uint64_t, Completion>>& ready);

  Config config_;
  double now_ns_ = 0.0;
  Stats stats_;
  std::multimap<uint64_t, Request> pending_arrivals_;
  std::vector<Request> active_;
  std::multimap<double, PipelineDone> pipeline_completions_;
};

}  // namespace AstraSim::Memory

#endif  // ASTRA_SIM_HBM_CALIBRATED_MODEL_HH
