#ifndef ASTRA_SIM_HBM_CONTROLLER_HH
#define ASTRA_SIM_HBM_CONTROLLER_HH

#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace AstraSim::Memory {

class HbmController {
 public:
  using Cycle = uint64_t;
  using Completion = std::function<void(Cycle)>;
  static constexpr Cycle Idle = UINT64_MAX;

  struct Config {
    uint32_t stacks = 0;
    uint32_t channels = 16;
    uint32_t pseudo_channels = 2;
    uint32_t groups = 4;
    uint32_t banks = 4;
    uint32_t columns = 32;
    uint32_t burst_bytes = 32;
    uint32_t depth = 32;
    uint64_t capacity = 0;
    uint64_t cycle_ps = 625;
    Cycle burst = 2;
    Cycle rcd_read = 31, rcd_write = 15, rp = 26, ras = 45, rc = 71;
    Cycle rrd_short = 4, rrd_long = 5, faw = 24;
    Cycle ccd_short = 2, ccd_long = 4;
    Cycle rtp = 9, wr = 33, wtr_short = 7, wtr_long = 10, rtw = 17;
    Cycle rl = 20, wl = 10, refi = 6240, rfc = 560;
    bool bank_row = true, frfcfs = true, refresh = true, turnaround = true;
    bool refresh_stagger = false;
    std::string mapping = "channel-first";
    unsigned xor_shift = 0;
  };

  struct Address {
    uint32_t channel, pc, group, bank, column;
    uint64_t row;
  };
  struct Stats {
    uint64_t bytes[2]{}, bus_bytes[2]{}, commands[4]{};
    uint64_t hits = 0, misses = 0, conflicts = 0, refreshes = 0;
    uint64_t transactions = 0, queue_cycles = 0, service_cycles = 0;
    uint64_t steps = 0, peak_queued = 0;
  };

  explicit HbmController(Config config);
  Address Decode(uint64_t address) const;
  Cycle ToCycle(uint64_t ns) const;
  uint64_t ToNs(Cycle cycle) const;
  void Submit(uint64_t address, uint64_t bytes, bool write, Cycle arrival,
              Completion completion);
  Cycle Step(Cycle now);
  const Stats& stats() const { return stats_; }
  size_t channel_count() const { return channels_.size(); }
  uint32_t pseudo_channel_count() const { return config_.pseudo_channels; }
  uint64_t pseudo_channel_bus_bytes(size_t channel, size_t pc) const;
  double pseudo_channel_peak_Bps() const;

 private:
  struct Request {
    uint64_t cursor, end, outstanding;
    bool write;
    Cycle arrival;
    Completion completion;
  };
  struct Transaction {
    Address address;
    std::shared_ptr<Request> request;
    uint32_t bytes;
    Cycle queued;
    Cycle started = Idle;
  };
  struct Bank {
    uint64_t row = Idle;
    Cycle act = 0, pre = 0, opened = 0;
    bool needs_column = false;
  };
  struct Pc {
    std::vector<Bank> banks;
    std::vector<Cycle> group_act, group_column, group_write_data;
    std::deque<Cycle> activations;
    Cycle act = 0, column = 0, bus = 0, last_column = 0, last_write_end = 0;
    bool used = false, last_write = false;
    uint64_t bus_bytes = 0;
  };
  struct Channel {
    std::vector<Pc> pcs;
    std::list<Transaction> queue;
    Cycle row_command = 0, column_command = 0, refresh = 0, blocked = 0;
    Cycle next_command = 0;
  };
  enum Command { Activate, Precharge, Read, Write };
  struct Candidate {
    Cycle at = Idle;
    Command command = Activate;
  };

  Candidate Earliest(Channel& channel, const Transaction& tx) const;
  void Issue(Channel& channel, std::list<Transaction>::iterator tx,
             Command command, Cycle now);
  void Admit(Cycle now, Cycle& next);
  Cycle Refresh(Channel& channel, Cycle now);

  Config config_;
  Cycle now_ = 0;
  Stats stats_;
  std::vector<Channel> channels_;
  std::list<std::shared_ptr<Request>> input_;
  std::multimap<Cycle, Transaction> completions_;
};
}  // namespace AstraSim::Memory
#endif
