#include "astra-sim/system/memory/HbmController.hh"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using AstraSim::Memory::HbmController;
using Cycle = HbmController::Cycle;

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

Cycle Drain(HbmController& controller, Cycle next = 0) {
  Cycle last = next;
  while (next != HbmController::Idle) {
    Check(next >= last, "HBM event order");
    last = next;
    next = controller.Step(next);
  }
  return last;
}

HbmController::Config Config() {
  HbmController::Config config;
  config.stacks = 1;
  config.channels = 2;
  config.groups = 2;
  config.banks = 2;
  config.columns = 4;
  config.capacity = 1 << 27;
  config.refresh = false;
  return config;
}

void CheckMicrobenchmarks() {
  auto config = Config();
  HbmController controller(config);
  const auto stride = config.burst_bytes * config.channels *
                      config.pseudo_channels * config.columns;
  const auto row_stride = stride * config.groups * config.banks;
  Cycle first = 0, hit = 0, conflict = 0;
  controller.Submit(0, 32, false, 0, [&](Cycle done) { first = done; });
  auto last = Drain(controller);
  Check(first == config.rcd_read + config.rl + config.burst, "closed row read latency");
  controller.Submit(0, 32, false, last + 1, [&](Cycle done) { hit = done; });
  const Cycle hit_at = last + 1;
  last = Drain(controller, hit_at);
  Check(hit - hit_at == config.rl + config.burst, "row hit latency");
  const Cycle conflict_at = last + 1;
  controller.Submit(row_stride, 32, false, conflict_at,
                    [&](Cycle done) { conflict = done; });
  Drain(controller, conflict_at);
  Check(conflict - conflict_at >= config.rp + config.rcd_read + config.rl + config.burst,
        "row conflict latency");
  Check(controller.stats().hits == 1 && controller.stats().misses == 1 &&
        controller.stats().conflicts == 1, "row classification");

  auto complete_pair = [&](uint64_t second, bool write, bool refresh, bool turn) {
    auto preset = config;
    preset.refresh = refresh;
    preset.turnaround = turn;
    preset.refi = 120;
    preset.rfc = 50;
    HbmController model(preset);
    Cycle a = 0, b = 0;
    const Cycle arrival = refresh ? preset.refi : 0;
    model.Submit(0, 32, false, arrival, [&](Cycle done) { a = done; });
    model.Submit(second, 32, write, arrival, [&](Cycle done) { b = done; });
    Drain(model);
    Check(a && b, "undrained request");
    if (refresh) Check(model.stats().refreshes != 0, "refresh did not run");
    return std::max(a, b) - arrival;
  };
  Check(complete_pair(32, false, false, true) <
        complete_pair(0, false, false, true), "channel parallelism");
  Check(complete_pair(64, false, false, true) <
        complete_pair(0, false, false, true), "pseudo-channel parallelism");
  Check(complete_pair(0, true, false, true) >
        complete_pair(0, true, false, false), "mixed read/write turnaround");
  Check(complete_pair(0, false, true, true) >
        complete_pair(0, false, false, true), "refresh did not block service");

  // A controller on a second GPU must never alter either completion time.
  HbmController gpu0(config), gpu1(config);
  Cycle gpu0_done = 0, gpu1_done = 0;
  gpu0.Submit(0, 32, false, 0, [&](Cycle done) { gpu0_done = done; });
  gpu1.Submit(0, 32, false, 0, [&](Cycle done) { gpu1_done = done; });
  Drain(gpu0);
  Drain(gpu1);
  Check(gpu0_done == first && gpu1_done == first, "separate GPU resources");

  config.channels = 3;
  config.depth = 2;
  for (const auto* mapping : {"channel-first", "bank-first", "row-locality-aware", "xor"}) {
    config.mapping = mapping;
    HbmController model(config);
    uint32_t completions = 0;
    model.Submit(3, 4097, false, 0, [&](Cycle) { ++completions; });
    model.Submit(67, 257, true, 1, [&](Cycle) { ++completions; });
    Drain(model);
    Check(completions == 2 && model.stats().bytes[0] == 4097 &&
          model.stats().bytes[1] == 257, "payload accounting");
    Check(model.stats().bus_bytes[0] == 4128 && model.stats().bus_bytes[1] == 288,
          "partial burst accounting");
    Check(model.stats().peak_queued <= 2, "queue exceeded configured depth");
  }
}

void Replay(const char* path) {
  std::ifstream trace(path);
  if (!trace) throw std::runtime_error("cannot open HBM replay trace");
  auto config = Config();
  config.refresh = true;
  HbmController controller(config);
  std::cout << "request_id,arrival_cycle,completion_cycle,address,bytes,operation\n";
  Cycle arrival;
  uint64_t address, bytes, id = 0;
  std::string op;
  while (trace >> arrival >> address >> bytes >> op) {
    if (!bytes || (op != "R" && op != "W")) {
      throw std::runtime_error("HBM replay expects nonzero size and R/W operation");
    }
    controller.Submit(address, bytes, op == "W", arrival,
                      [=, request = id++](Cycle done) {
      std::cout << request << ',' << arrival << ',' << done << ','
                << address << ',' << bytes << ',' << op << '\n';
    });
  }
  if (!trace.eof()) throw std::runtime_error("malformed HBM replay trace");
  Drain(controller);
}

void Benchmark(uint64_t bytes) {
  auto config = Config();
  config.stacks = 2;
  config.channels = 16;
  config.columns = 32;
  config.groups = config.banks = 4;
  config.depth = 32;
  config.refresh = true;
  std::cout << "model,rep,wall_ms,completion_cycle,transactions,controller_steps\n";
  for (const auto* model : {"bandwidth", "channel", "bank_row"}) {
    const std::string mode(model);
    config.bank_row = mode == "bank_row";
    for (int rep = 1; rep <= 3; ++rep) {
      const auto start = std::chrono::steady_clock::now();
      Cycle done = 0;
      HbmController::Stats stats;
      if (mode == "bandwidth") {
        const auto bus_bytes = uint64_t{config.stacks} * config.channels *
                               config.pseudo_channels * config.burst_bytes;
        for (int i = 0; i < 16; ++i) {
          done += (bytes / 16 + bus_bytes - 1) / bus_bytes * config.burst;
        }
      } else {
        HbmController controller(config);
        Cycle next = 0;
        for (int i = 0; i < 16; ++i) {
          controller.Submit(i * (bytes / 16), bytes / 16, i % 4 == 0, next,
                            [&](Cycle cycle) { done = cycle; });
          next = Drain(controller, next);
        }
        Check(controller.stats().bytes[0] + controller.stats().bytes[1] == bytes,
              "benchmark did not drain");
        stats = controller.stats();
      }
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      std::cout << model << ',' << rep << ',' << ms << ',' << done << ','
                << stats.transactions << ',' << stats.steps << '\n';
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  CheckMicrobenchmarks();
  if (argc == 3 && std::string(argv[1]) == "--replay") Replay(argv[2]);
  else if (argc == 2) Benchmark(std::stoull(argv[1]));
  else if (argc != 1) throw std::invalid_argument("expected [bytes | --replay path]");
  else std::cout << "PASS HBM controller microbenchmarks\n";
}
