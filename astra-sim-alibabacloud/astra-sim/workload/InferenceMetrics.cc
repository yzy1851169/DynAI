#include "astra-sim/workload/InferenceMetrics.hh"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <utility>

#include "astra-sim/system/Sys.hh"

namespace AstraSim {

namespace {

struct Aggregated {
  uint64_t tick;
  int count;
};

int KindRank(const std::string& kind) {
  if (kind == "arrival") return 0;
  if (kind == "pass_complete") return 1;
  if (kind == "complete") return 2;
  return 3;
}

bool KindLess(const std::string& lhs, const std::string& rhs) {
  const int left = KindRank(lhs);
  const int right = KindRank(rhs);
  if (left != right) return left < right;
  return lhs < rhs;
}

bool PerRankEnabled() {
  const char* flag = std::getenv("SIMAI_INFERENCE_METRICS_PER_RANK");
  if (flag == nullptr || flag[0] == '\0') return false;
  return std::string(flag) != "0";
}

}  // namespace

InferenceMetrics& InferenceMetrics::Instance() {
  // Intentionally leaked: the atexit reporter runs during process teardown,
  // after function-local statics would already have been destroyed.
  static InferenceMetrics* metrics = new InferenceMetrics();
  return *metrics;
}

InferenceMetrics::InferenceMetrics() : enabled_(false) {
  const char* path = std::getenv("SIMAI_INFERENCE_METRICS");
  if (path != nullptr && path[0] != '\0') {
    enabled_ = true;
    path_ = path;
    std::atexit(&InferenceMetrics::AtExitReport);
  }
}

void InferenceMetrics::Record(const std::string& kind, int pass, int index,
                              int rank) {
  if (!enabled_) {
    return;
  }
  std::lock_guard<std::mutex> guard(mutex_);
  Row row;
  row.kind = kind;
  row.pass = pass;
  row.index = index;
  row.rank = rank;
  row.tick = Sys::boostedTick();
  rows_.push_back(row);
}

void InferenceMetrics::Flush() {
  if (!enabled_ || path_.empty()) {
    return;
  }
  std::lock_guard<std::mutex> guard(mutex_);

  // Cross-rank aggregate. PP runs finish stage by stage, so every downstream
  // stage records a later tick; only max/min reductions make the file describe
  // the request instead of whichever rank happened to be instrumented.
  std::map<int, Aggregated> arrivals;
  std::map<int, int> arrival_index;
  std::map<std::pair<int, int>, Aggregated> pass_completes;
  std::map<int, Aggregated> completes;
  for (size_t i = 0; i < rows_.size(); ++i) {
    const Row& row = rows_[i];
    if (row.kind == "arrival") {
      std::map<int, Aggregated>::iterator it = arrivals.find(row.pass);
      if (it == arrivals.end()) {
        Aggregated agg = {row.tick, 1};
        arrivals[row.pass] = agg;
        arrival_index[row.pass] = row.index;
      } else {
        it->second.count += 1;
        if (row.tick < it->second.tick) {
          it->second.tick = row.tick;
          arrival_index[row.pass] = row.index;
        }
      }
    } else if (row.kind == "pass_complete") {
      const std::pair<int, int> key(row.pass, row.index);
      std::map<std::pair<int, int>, Aggregated>::iterator it =
          pass_completes.find(key);
      if (it == pass_completes.end()) {
        Aggregated agg = {row.tick, 1};
        pass_completes[key] = agg;
      } else {
        it->second.tick = std::max(it->second.tick, row.tick);
        it->second.count += 1;
      }
    } else if (row.kind == "complete") {
      std::map<int, Aggregated>::iterator it = completes.find(row.pass);
      if (it == completes.end()) {
        Aggregated agg = {row.tick, 1};
        completes[row.pass] = agg;
      } else {
        it->second.tick = std::max(it->second.tick, row.tick);
        it->second.count += 1;
      }
    }
  }

  std::ofstream output(path_.c_str(), std::ios::trunc);
  if (!output.good()) {
    return;
  }
  output << "kind,pass,index,tick_ns,rank_count\n";
  for (std::map<int, Aggregated>::const_iterator it = arrivals.begin();
       it != arrivals.end(); ++it) {
    output << "arrival," << it->first << "," << arrival_index[it->first] << ","
           << it->second.tick << "," << it->second.count << "\n";
  }
  for (std::map<std::pair<int, int>, Aggregated>::const_iterator it =
           pass_completes.begin();
       it != pass_completes.end(); ++it) {
    output << "pass_complete," << it->first.first << "," << it->first.second
           << "," << it->second.tick << "," << it->second.count << "\n";
  }
  for (std::map<int, Aggregated>::const_iterator it = completes.begin();
       it != completes.end(); ++it) {
    output << "complete," << it->first << ",0," << it->second.tick << ","
           << it->second.count << "\n";
  }

  WritePerRankFile();
}

void InferenceMetrics::WritePerRankFile() {
  if (!PerRankEnabled()) {
    return;
  }
  std::ofstream output((path_ + ".per_rank.csv").c_str(), std::ios::trunc);
  if (!output.good()) {
    return;
  }
  std::vector<Row> sorted = rows_;
  std::stable_sort(sorted.begin(), sorted.end(),
                   [](const Row& lhs, const Row& rhs) {
                     if (lhs.kind != rhs.kind) {
                       return KindLess(lhs.kind, rhs.kind);
                     }
                     if (lhs.pass != rhs.pass) return lhs.pass < rhs.pass;
                     if (lhs.index != rhs.index) return lhs.index < rhs.index;
                     return lhs.rank < rhs.rank;
                   });
  output << "kind,pass,index,rank,tick_ns\n";
  for (size_t i = 0; i < sorted.size(); ++i) {
    const Row& row = sorted[i];
    output << row.kind << "," << row.pass << "," << row.index << "," << row.rank
           << "," << row.tick << "\n";
  }
}

bool InferenceMetrics::HasData() {
  std::lock_guard<std::mutex> guard(mutex_);
  return !rows_.empty();
}

bool InferenceMetrics::HasComplete() {
  std::lock_guard<std::mutex> guard(mutex_);
  for (size_t i = 0; i < rows_.size(); ++i) {
    if (rows_[i].kind == "complete") return true;
  }
  return false;
}

uint64_t InferenceMetrics::MaxFinishTick() {
  std::lock_guard<std::mutex> guard(mutex_);
  uint64_t max_tick = 0;
  for (size_t i = 0; i < rows_.size(); ++i) {
    if (rows_[i].kind != "complete") continue;
    max_tick = std::max(max_tick, rows_[i].tick);
  }
  return max_tick;
}

uint64_t InferenceMetrics::Rank0FinishTick() {
  std::lock_guard<std::mutex> guard(mutex_);
  uint64_t rank0_tick = 0;
  for (size_t i = 0; i < rows_.size(); ++i) {
    if (rows_[i].kind != "complete" || rows_[i].rank != 0) continue;
    rank0_tick = std::max(rank0_tick, rows_[i].tick);
  }
  return rank0_tick;
}

int InferenceMetrics::RankCount() {
  std::lock_guard<std::mutex> guard(mutex_);
  std::set<int> ranks;
  for (size_t i = 0; i < rows_.size(); ++i) {
    ranks.insert(rows_[i].rank);
  }
  return static_cast<int>(ranks.size());
}

int InferenceMetrics::PassCount() {
  std::lock_guard<std::mutex> guard(mutex_);
  std::set<int> passes;
  for (size_t i = 0; i < rows_.size(); ++i) {
    if (rows_[i].kind == "pass_complete") passes.insert(rows_[i].pass);
  }
  if (passes.empty()) {
    for (size_t i = 0; i < rows_.size(); ++i) {
      passes.insert(rows_[i].pass);
    }
  }
  return static_cast<int>(passes.size());
}

void InferenceMetrics::AtExitReport() {
  // Printed from an atexit hook because the ns-3 frontend exits inside
  // sim_finish(), and it must not depend on the ns-3 stats printer.
  InferenceMetrics& metrics = Instance();
  if (!metrics.enabled()) {
    return;
  }
  // Re-flush here: rank 0 finishes its own stage long before the downstream PP
  // stages, so its early Flush() only contains stage 0's events.
  metrics.Flush();
  if (!metrics.HasComplete()) {
    return;
  }
  std::cout << "[SIMAI_FINISH] max_finish_tick_ns=" << metrics.MaxFinishTick()
            << " rank0_finish_tick_ns=" << metrics.Rank0FinishTick()
            << " ranks=" << metrics.RankCount()
            << " passes=" << metrics.PassCount() << std::endl;
}

}  // namespace AstraSim