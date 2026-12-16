#include "astra-sim/system/memory/HbmController.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using AstraSim::Memory::HbmController;
using Cycle = HbmController::Cycle;

namespace {

// Match 6-stack H20 4 TB/s timing from MemoryRouter::DetailedConfig.
HbmController::Config MakeH20Config(uint32_t stacks = 6,
                                    const std::string& mapping = "bank-first",
                                    uint32_t depth = 32,
                                    bool refresh = true,
                                    bool stagger = false) {
  HbmController::Config c;
  c.stacks = stacks;
  c.channels = 16;
  c.pseudo_channels = 2;
  c.groups = 4;
  c.banks = 4;
  c.columns = 32;
  c.burst_bytes = 32;
  c.depth = depth;
  c.capacity = uint64_t{stacks} * 16ULL * (1ULL << 30);
  // Scaled from 625 ps reference to 768 ps (4 TB/s across 6 stacks = 192 PCs).
  c.cycle_ps = 768;
  c.burst = 2;
  c.rcd_read = 26;
  c.rcd_write = 13;
  c.rp = 22;
  c.ras = 37;
  c.rc = 59;
  c.rrd_short = 4;
  c.rrd_long = 5;
  c.faw = 20;
  c.ccd_short = 2;
  c.ccd_long = 4;
  c.rtp = 8;
  c.wr = 27;
  c.wtr_short = 6;
  c.wtr_long = 9;
  c.rtw = 14;
  c.rl = 17;
  c.wl = 9;
  c.refi = 5078;
  c.rfc = 456;
  c.bank_row = true;
  c.frfcfs = true;
  c.refresh = refresh;
  c.refresh_stagger = stagger;
  c.turnaround = true;
  c.mapping = mapping;
  return c;
}

double PeakBps(const HbmController::Config& c) {
  return static_cast<double>(c.stacks) * c.channels * c.pseudo_channels *
         c.burst_bytes * 1e12 / (c.burst * c.cycle_ps);
}

struct RunResult {
  uint64_t finish_ns = 0;
  double eff_bw_ratio = 0.0;
  uint64_t bytes = 0;
  double mean_lat_ns = 0.0;
};

RunResult RunSingle(const HbmController::Config& c, uint64_t bytes, bool write) {
  HbmController m(c);
  uint64_t done_ck = 0;
  m.Submit(0, bytes, write, 0, [&](Cycle end) { done_ck = end; });
  for (Cycle t = 0; t != HbmController::Idle;) t = m.Step(t);
  const uint64_t finish_ns = m.ToNs(done_ck);
  const double bw = static_cast<double>(bytes) * 1e9 / static_cast<double>(finish_ns);
  return {finish_ns, bw / PeakBps(c), bytes, static_cast<double>(finish_ns)};
}

RunResult RunMixedRW(const HbmController::Config& c, uint64_t total_bytes,
                     double read_frac) {
  HbmController m(c);
  const uint64_t chunk = 256 * 1024;  // 256 KB per logical request
  const uint64_t n = total_bytes / chunk;
  const uint64_t n_read = static_cast<uint64_t>(std::llround(n * read_frac));
  const uint64_t n_write = n - n_read;
  uint64_t max_end = 0;
  double lat_sum = 0.0;
  uint64_t addr = 0;
  // Interleave read and write requests at t=0 across distinct address regions.
  uint64_t r = 0, w = 0;
  for (uint64_t i = 0; i < n; ++i) {
    bool is_write = false;
    if (r >= n_read) is_write = true;
    else if (w >= n_write) is_write = false;
    else is_write = (static_cast<double>(w) / std::max<uint64_t>(1, n_write)) <
                    (static_cast<double>(r) / std::max<uint64_t>(1, n_read));
    if (is_write) ++w;
    else ++r;
    m.Submit(addr, chunk, is_write, 0, [&](Cycle end) {
      max_end = std::max(max_end, end);
      lat_sum += m.ToNs(end);
    });
    addr += chunk;
  }
  for (Cycle t = 0; t != HbmController::Idle;) t = m.Step(t);
  const uint64_t finish_ns = m.ToNs(max_end);
  const double bw = static_cast<double>(n * chunk) * 1e9 / static_cast<double>(finish_ns);
  return {finish_ns, bw / PeakBps(c), n * chunk, lat_sum / n};
}

}  // namespace

int main() {
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "suite,case,mapping,depth,refresh,bytes,finish_ns,eff_bw_ratio,mean_lat_ns\n";

  // 1 & 2: Long sequential read & write (16 MB on 6 stacks = 192 PCs).
  const uint64_t seq_bytes = 16ULL * 1024 * 1024;
  for (const std::string& mapping : {"channel-first", "bank-first"}) {
    for (uint32_t depth : {16u, 32u, 64u, 128u}) {
      for (int ref_mode = 0; ref_mode < 3; ++ref_mode) {
        const bool ref_on = (ref_mode != 2);
        const bool stagger = (ref_mode == 1);
        const char* ref_name = ref_mode == 0 ? "sync" : (ref_mode == 1 ? "stagger" : "off");
        if (mapping == "channel-first" && (depth != 32 || ref_mode != 0)) continue;
        auto cfg = MakeH20Config(6, mapping, depth, ref_on, stagger);
        auto rr = RunSingle(cfg, seq_bytes, false);
        std::cout << "seq_read,16MB," << mapping << "," << depth << "," << ref_name << ","
                  << rr.bytes << "," << rr.finish_ns << "," << rr.eff_bw_ratio << ","
                  << rr.mean_lat_ns << "\n";
        auto rw = RunSingle(cfg, seq_bytes, true);
        std::cout << "seq_write,16MB," << mapping << "," << depth << "," << ref_name << ","
                  << rw.bytes << "," << rw.finish_ns << "," << rw.eff_bw_ratio << ","
                  << rw.mean_lat_ns << "\n";
      }
    }
  }

  // 3: Mixed R/W concurrent (16 MB total, 256 KB chunks).
  for (double rf : {0.8, 0.5, 0.2}) {
    for (int ref_mode = 0; ref_mode < 3; ++ref_mode) {
      const bool ref_on = (ref_mode != 2);
      const bool stagger = (ref_mode == 1);
      const char* ref_name = ref_mode == 0 ? "sync" : (ref_mode == 1 ? "stagger" : "off");
      auto cfg = MakeH20Config(6, "bank-first", 64, ref_on, stagger);
      auto rm = RunMixedRW(cfg, seq_bytes, rf);
      std::cout << "mixed_rw,r" << static_cast<int>(rf * 10) << "w" << static_cast<int>((1 - rf) * 10)
                << ",bank-first,64," << ref_name << "," << rm.bytes << "," << rm.finish_ns << ","
                << rm.eff_bw_ratio << "," << rm.mean_lat_ns << "\n";
    }
  }

  // 4: Size ramp (32 B to 16 MB) on bank-first, depth=64, stagger refresh.
  auto ramp_cfg = MakeH20Config(6, "bank-first", 64, true, true);
  for (uint64_t sz : {32ULL, 256ULL, 1024ULL, 4096ULL, 16384ULL, 65536ULL,
                      262144ULL, 1048576ULL, 4194304ULL, 16777216ULL}) {
    auto rr = RunSingle(ramp_cfg, sz, false);
    std::cout << "ramp_read," << sz << ",bank-first,64,stagger," << rr.bytes << ","
              << rr.finish_ns << "," << rr.eff_bw_ratio << "," << rr.mean_lat_ns << "\n";
    auto rw = RunSingle(ramp_cfg, sz, true);
    std::cout << "ramp_write," << sz << ",bank-first,64,stagger," << rw.bytes << ","
              << rw.finish_ns << "," << rw.eff_bw_ratio << "," << rw.mean_lat_ns << "\n";
  }

  return 0;
}
