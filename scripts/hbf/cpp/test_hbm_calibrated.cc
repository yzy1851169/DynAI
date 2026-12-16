#include "astra-sim/system/memory/HbmCalibratedModel.hh"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using AstraSim::Memory::HbmCalibratedModel;

namespace {

void RunToDrain(HbmCalibratedModel& m) {
  uint64_t next = m.NextEventNs();
  while (next != HbmCalibratedModel::Idle) {
    next = m.Step(next);
  }
}

void TestFutureArrivalDoesNotBlockEarlier() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel m(cfg);
  uint64_t done_late = 0, done_early = 0;
  // Submit future HBF staging write first (arrival = 39521),
  // then earlier HBF staging write (arrival = 36890), matching Phase 0 rank 6 trace.
  m.Submit(4608, true, 39521, [&](uint64_t t) { done_late = t; });
  m.Submit(4608, true, 36890, [&](uint64_t t) { done_early = t; });
  RunToDrain(m);
  assert(done_early > 36890 && done_early < 37000);
  assert(done_late > 39521 && done_late < 39600);
  assert(done_early < done_late);
  std::cout << "[PASS] TestFutureArrivalDoesNotBlockEarlier: early="
            << done_early << " late=" << done_late << "\n";
}

void TestMixedRwRespectsHalfDuplexCap() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel m(cfg);
  const uint64_t sz = 8ULL * 1024 * 1024;  // 8 MB read + 8 MB write = 16 MB
  uint64_t done_r = 0, done_w = 0;
  m.Submit(sz, false, 0, [&](uint64_t t) { done_r = t; });
  m.Submit(sz, true, 0, [&](uint64_t t) { done_w = t; });
  RunToDrain(m);
  const uint64_t finish = std::max(done_r, done_w);
  const double eff_bw = static_cast<double>(2 * sz) * 1e9 / static_cast<double>(finish);
  const double max_allowed = cfg.peak_Bps * cfg.eff_rw * 1.01;
  assert(eff_bw <= max_allowed);
  // Expected transfer time: 16MB / (0.75 * 4 TB/s) = 5592 ns + base_lat (~35 ns).
  assert(finish >= 5500 && finish <= 5700);
  std::cout << "[PASS] TestMixedRwRespectsHalfDuplexCap: finish=" << finish
            << " ns, eff_ratio=" << (eff_bw / cfg.peak_Bps) << "\n";
}

void TestConcurrentFairShareConservation() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel m(cfg);
  const uint64_t sz = 4ULL * 1024 * 1024;
  std::vector<uint64_t> done(4, 0);
  for (int i = 0; i < 4; ++i) {
    m.Submit(sz, false, 0, [&, i](uint64_t t) { done[i] = t; });
  }
  RunToDrain(m);
  for (int i = 1; i < 4; ++i) {
    assert(done[i] == done[0]);
  }
  // 16 MB / (0.88 * 4 TB/s) = 4766 ns + 35 ns = 4801 ns.
  assert(done[0] >= 4780 && done[0] <= 4820);
  assert(m.stats().bytes[0] == 4 * sz);
  std::cout << "[PASS] TestConcurrentFairShareConservation: done=" << done[0]
            << " ns\n";
}

void TestManySmallRequestsNoCeilExplosion() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel m(cfg);
  uint64_t max_done = 0;
  for (int i = 0; i < 1000; ++i) {
    m.Submit(32, false, 0, [&](uint64_t t) {
      if (t > max_done) max_done = t;
    });
  }
  RunToDrain(m);
  // 32 KB total across 1000 concurrent 32 B requests:
  // Transfer = 32000 B / (0.88 * 4 TB/s) = ~9.1 ns + 35 ns base latency = ~44 ns!
  // Old matched_bandwidth with 1ns ceil would give 1000 ns!
  assert(max_done >= 40 && max_done <= 60);
  assert(m.stats().requests == 1000);
  std::cout << "[PASS] TestManySmallRequestsNoCeilExplosion: max_done="
            << max_done << " ns (no 1000ns ceil explosion)\n";
}

void TestTransferMakesProgressAtLargeTick() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel model(cfg);
  constexpr uint64_t arrival_ns = 8000000000ULL;
  constexpr uint64_t bytes = 6368;
  uint64_t done = 0;
  model.Submit(bytes, false, arrival_ns, [&](uint64_t t) { done = t; });
  RunToDrain(model);
  assert(done == arrival_ns + 37);
  assert(model.stats().bytes[0] == bytes);
}

void TestZeroByteAndBoundary() {
  auto cfg = HbmCalibratedModel::Preset("default", 4e12, 192, 32);
  HbmCalibratedModel m(cfg);
  uint64_t zero_done = 999;
  m.Submit(0, false, 123, [&](uint64_t t) { zero_done = t; });
  assert(zero_done == 123);
  uint64_t odd_done = 0;
  m.Submit(33, true, 100, [&](uint64_t t) { odd_done = t; });
  RunToDrain(m);
  assert(odd_done >= 119 && odd_done <= 125);
  std::cout << "[PASS] TestZeroByteAndBoundary: zero=" << zero_done
            << " odd=" << odd_done << "\n";
}

}  // namespace

int main() {
  TestFutureArrivalDoesNotBlockEarlier();
  TestMixedRwRespectsHalfDuplexCap();
  TestConcurrentFairShareConservation();
  TestManySmallRequestsNoCeilExplosion();
  TestZeroByteAndBoundary();
  TestTransferMakesProgressAtLargeTick();
  std::cout << "ALL HbmCalibratedModel UNIT TESTS PASSED\n";
  return 0;
}
