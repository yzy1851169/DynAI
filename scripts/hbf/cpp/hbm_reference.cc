#include "astra-sim/system/memory/HbmController.hh"

#include "ramulator/base/config.h"
#include "ramulator/base/factory.h"
#include "ramulator/memory_system/i_memory_system.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

using AstraSim::Memory::HbmController;
using Cycle = HbmController::Cycle;

namespace {
struct Arrival { Cycle cycle; uint64_t address; bool write = false; };

uint64_t ReferenceAddress(HbmController::Address address) {
  // One channel. RoBaRaCoCh consumes Column, PC, SID, BG, Bank, Row.
  return 32 * (address.column + 32 *
      (address.pc + 2 * 2 * (address.group + 4 * (address.bank + 4 * address.row))));
}

void Compare(const char* label, const std::vector<Arrival>& trace,
             const char* config_path, bool refresh = false) {
  auto config = Ramulator::Config::parse_config_file(config_path);
  std::unique_ptr<Ramulator::IMemorySystem> memory(
      Ramulator::Factory::create_memory_system(config));
  std::unique_ptr<Ramulator::IFrontEnd> frontend(Ramulator::Factory::create_frontend(config));
  frontend->connect_memory_system(memory.get());
  memory->connect_frontend(frontend.get());

  HbmController::Config preset;
  preset.stacks = 1;
  preset.channels = 1;
  preset.capacity = 1ULL << 30;
  preset.refresh = refresh;
  HbmController simai(preset);
  std::vector<Cycle> simai_cycles(trace.size()), reference_ticks(trace.size());
  for (size_t i = 0; i < trace.size(); ++i) {
    simai.Submit(trace[i].address, 32, trace[i].write, trace[i].cycle,
                  [&, i](Cycle completion) { simai_cycles[i] = completion; });
  }
  for (Cycle next = 0; next != HbmController::Idle;) next = simai.Step(next);
  size_t submitted = 0, completed = 0;
  for (Cycle tick = 0; completed < trace.size(); ++tick) {
    if (tick >= 100000) throw std::runtime_error("Ramulator replay did not drain");
    while (submitted < trace.size() && trace[submitted].cycle * 2 <= tick) {
      const auto address = ReferenceAddress(simai.Decode(trace[submitted].address));
      const auto type = trace[submitted].write ? Ramulator::Request::Type::Write
                                               : Ramulator::Request::Type::Read;
      if (!frontend->receive_external_requests(
              type, address, 0,
              [&, i = submitted](Ramulator::Request&) {
                // Ramulator reports writes at WR issue, SimAI at the end of the burst.
                reference_ticks[i] = tick + (trace[i].write ? 2 * (preset.wl + preset.burst) : 0);
                ++completed;
              }, 32)) {
        break;
      }
      ++submitted;
    }
    memory->tick();
  }
  memory->update_stats_recursive();
  Cycle simai_sum = 0, reference_sum = 0;
  for (size_t i = 0; i < trace.size(); ++i) {
    if (!simai_cycles[i]) throw std::runtime_error("SimAI replay did not drain");
    simai_sum += simai_cycles[i] - trace[i].cycle;
    reference_sum += reference_ticks[i] - trace[i].cycle * 2;
  }
  const auto& stats = simai.stats();
  std::cout << label << ',' << trace.size() << ','
            << double(simai_sum) / trace.size() << ','
            << 0.5 * reference_sum / trace.size() << ','
            << *std::max_element(simai_cycles.begin(), simai_cycles.end()) << ','
            << 0.5 * *std::max_element(reference_ticks.begin(), reference_ticks.end())
            << ',' << stats.hits << ',' << stats.conflicts << '\n';
  memory->print_stats(std::cerr);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    throw std::invalid_argument("expected Ramulator config and optional refresh config");
  }
  std::cout << "case,requests,simai_mean_ck,ramulator_mean_ck,simai_finish_ck,"
               "ramulator_finish_ck,simai_hits,simai_conflicts\n";
  Compare("cold", {{0, 0}}, argv[1]);
  Compare("row_hit", {{0, 0}, {128, 64}}, argv[1]);
  Compare("row_conflict", {{0, 0}, {128, 32768}}, argv[1]);
  std::vector<Arrival> sequential;
  for (uint64_t i = 0; i < 256; ++i) sequential.push_back({i, 32 * i});
  Compare("sequential", sequential, argv[1]);
  Compare("write_read", {{0, 0, true}, {24, 64}}, argv[1]);
  Compare("read_write", {{0, 0}, {48, 64, true}}, argv[1]);
  if (argc == 3) {
    Compare("refresh", {{0, 0}, {6240, 64}, {6241, 128}}, argv[2], true);
  }
}
