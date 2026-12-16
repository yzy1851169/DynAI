#ifndef __ASTRA_SIM_INFERENCE_METRICS_HH__
#define __ASTRA_SIM_INFERENCE_METRICS_HH__

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "astra-sim/system/Common.hh"

namespace AstraSim {

// Records request-level inference events (arrival, per-pass commit, completion)
// so that TTFT/TPOT/throughput can be derived from measured ticks instead of
// phase totals.
//
// Every rank records; Flush() emits the cross-rank aggregate:
//   arrival       -> min tick per (pass, index)
//   pass_complete -> max tick per (pass, index)
//   complete      -> max tick per pass
// Without this, PP runs report stage 0's finish instead of the global end.
//
// Disabled unless SIMAI_INFERENCE_METRICS names an output path.
class InferenceMetrics {
 public:
  static InferenceMetrics& Instance();

  bool enabled() const { return enabled_; }
  void Record(const std::string& kind, int pass, int index, int rank);
  void Flush();

  bool HasData();
  bool HasComplete();
  uint64_t MaxFinishTick();
  uint64_t Rank0FinishTick();
  int RankCount();
  int PassCount();

 private:
  struct Row {
    std::string kind;
    int pass;
    int index;
    int rank;
    uint64_t tick;
  };

  InferenceMetrics();
  static void AtExitReport();
  void WritePerRankFile();

  bool enabled_;
  std::string path_;
  std::mutex mutex_;
  std::vector<Row> rows_;
};

}  // namespace AstraSim

#endif