#include "astra-sim/system/memory/HbmController.hh"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace AstraSim::Memory {
namespace {
uint64_t RoundUp(unsigned __int128 value, uint64_t divisor) {
  const auto result = (value + divisor - 1) / divisor;
  if (result >= HbmController::Idle) {
    throw std::overflow_error("HBM time exceeds the supported range");
  }
  return static_cast<uint64_t>(result);
}
}  // namespace

HbmController::HbmController(Config config) : config_(std::move(config)) {
  const uint64_t channels = uint64_t{config_.channels} * config_.stacks;
  if (!channels || channels > UINT32_MAX || !config_.capacity ||
      !config_.depth || !config_.pseudo_channels || !config_.groups ||
      !config_.banks || !config_.columns || !config_.burst_bytes ||
      !config_.cycle_ps || !config_.burst || config_.capacity % config_.burst_bytes ||
      (config_.bank_row && config_.refresh && (!config_.rfc || config_.refi <= config_.rfc + config_.rp)) ||
      config_.xor_shift >= 64) {
    throw std::invalid_argument("invalid HBM organization or timing");
  }
  if (config_.mapping != "channel-first" && config_.mapping != "bank-first" &&
      config_.mapping != "row-locality-aware" && config_.mapping != "xor") {
    throw std::invalid_argument("unknown HBM address mapping");
  }
  channels_.resize(channels);
  for (size_t i = 0; i < channels_.size(); ++i) {
    auto& channel = channels_[i];
    if (config_.bank_row && config_.refresh) {
      channel.refresh = config_.refresh_stagger
          ? std::max<Cycle>(1, config_.refi * (i + 1) / channels_.size())
          : config_.refi;
    } else {
      channel.refresh = Idle;
    }
    channel.pcs.resize(config_.pseudo_channels);
    for (auto& pc : channel.pcs) {
      pc.banks.resize(uint64_t{config_.banks} * config_.groups);
      pc.group_act.resize(config_.groups);
      pc.group_column.resize(config_.groups);
      pc.group_write_data.resize(config_.groups);
    }
  }
}

HbmController::Address HbmController::Decode(uint64_t address) const {
  if (address >= config_.capacity) {
    throw std::out_of_range("HBM address exceeds GPU capacity");
  }
  uint64_t index = address / config_.burst_bytes;
  const auto take = [&index](uint32_t count) {
    const auto digit = static_cast<uint32_t>(index % count);
    index /= count;
    return digit;
  };
  Address result{};
  if (config_.mapping == "row-locality-aware") result.column = take(config_.columns);
  result.channel = take(static_cast<uint32_t>(channels_.size()));
  result.pc = take(config_.pseudo_channels);
  if (config_.mapping == "channel-first" || config_.mapping == "xor") {
    result.column = take(config_.columns);
  }
  result.group = take(config_.groups);
  result.bank = take(config_.banks);
  if (config_.mapping == "bank-first") result.column = take(config_.columns);
  result.row = index;
  if (config_.mapping == "xor") {
    result.channel = (result.channel + ((result.row >> config_.xor_shift) %
                      channels_.size())) % channels_.size();
  }
  return result;
}

uint64_t HbmController::pseudo_channel_bus_bytes(size_t channel, size_t pc) const {
  return channels_.at(channel).pcs.at(pc).bus_bytes;
}

double HbmController::pseudo_channel_peak_Bps() const {
  return config_.burst_bytes * 1e12 / (config_.burst * config_.cycle_ps);
}

HbmController::Cycle HbmController::ToCycle(uint64_t ns) const {
  return RoundUp(static_cast<unsigned __int128>(ns) * 1000, config_.cycle_ps);
}
uint64_t HbmController::ToNs(Cycle cycle) const {
  return RoundUp(static_cast<unsigned __int128>(cycle) * config_.cycle_ps, 1000);
}

void HbmController::Submit(uint64_t address, uint64_t bytes, bool write,
                           Cycle arrival, Completion completion) {
  if (arrival < now_ || address > config_.capacity ||
      bytes > config_.capacity - address) {
    throw std::out_of_range("HBM request has invalid address, size, or arrival");
  }
  if (!bytes) {
    completion(arrival);
    return;
  }
  const auto last = (address + bytes - 1) / config_.burst_bytes;
  const auto count = last - address / config_.burst_bytes + 1;
  input_.push_back(std::make_shared<Request>(
      Request{address, address + bytes, count, write, arrival, std::move(completion)}));
}

void HbmController::Admit(Cycle now, Cycle& next) {
  for (auto it = input_.begin(); it != input_.end();) {
    const auto request = *it;
    if (request->arrival > now) {
      next = std::min(next, request->arrival);
      ++it;
      continue;
    }
    const uint64_t window = channels_.size();
    for (uint64_t admitted = 0; request->cursor < request->end && admitted < window;
         ++admitted) {
      const auto address = Decode(request->cursor);
      auto& queue = channels_[address.channel].queue;
      if (queue.size() == config_.depth) break;
      const auto bytes = std::min<uint64_t>(
          config_.burst_bytes - request->cursor % config_.burst_bytes,
          request->end - request->cursor);
      queue.push_back({address, request, static_cast<uint32_t>(bytes), now});
      channels_[address.channel].next_command = now;
      request->cursor += bytes;
      stats_.peak_queued = std::max<uint64_t>(stats_.peak_queued, queue.size());
    }
    if (request->cursor == request->end) it = input_.erase(it);
    else {
      const auto channel = Decode(request->cursor).channel;
      if (channels_[channel].queue.size() < config_.depth) {
        next = std::min(next, now + 1);
      }
      ++it;
    }
  }
}

HbmController::Candidate HbmController::Earliest(Channel& channel,
                                                  const Transaction& tx) const {
  const auto& address = tx.address;
  const auto& pc = channel.pcs[address.pc];
  const auto& bank = pc.banks[address.group * config_.banks + address.bank];
  const bool write = tx.request->write;
  if (config_.bank_row && bank.row != address.row) {
    if (bank.row != Idle) {
      if (bank.needs_column) return {};
      return {std::max({bank.pre, channel.row_command, channel.blocked}), Precharge};
    }
    Cycle at = std::max({bank.act, pc.act, pc.group_act[address.group],
                         channel.row_command, channel.blocked});
    if (pc.activations.size() == 4) {
      at = std::max(at, pc.activations.front() + config_.faw);
    }
    return {at, Activate};
  }
  const Cycle latency = write ? config_.wl : config_.rl;
  Cycle turnaround = 0;
  if (config_.bank_row && config_.turnaround && pc.used) {
    if (pc.last_write && !write) turnaround = pc.last_write_end + config_.wtr_short;
    if (!pc.last_write && write) turnaround = pc.last_column + config_.rtw;
    if (!write && pc.group_write_data[address.group]) {
      turnaround = std::max(turnaround,
          pc.group_write_data[address.group] + config_.wtr_long);
    }
  }
  const Cycle bank_column = config_.bank_row
      ? bank.opened + (write ? config_.rcd_write : config_.rcd_read) : 0;
  const Cycle at = std::max({bank_column, pc.column, pc.group_column[address.group],
                            channel.column_command, channel.blocked,
                            turnaround, pc.bus > latency ? pc.bus - latency : 0});
  return {at, write ? Write : Read};
}

void HbmController::Issue(Channel& channel, std::list<Transaction>::iterator it,
                          Command command, Cycle now) {
  auto& tx = *it;
  const auto& address = tx.address;
  auto& pc = channel.pcs[address.pc];
  auto& bank = pc.banks[address.group * config_.banks + address.bank];
  ++stats_.commands[command];
  if (tx.started == Idle) {
    tx.started = now;
    stats_.queue_cycles += now - tx.queued;
    if (config_.bank_row) {
      if (command == Precharge) ++stats_.conflicts;
      else if (command == Activate) ++stats_.misses;
      else ++stats_.hits;
    }
  }
  if (command == Activate) {
    channel.row_command = now + 2;
    bank.row = address.row;
    bank.pre = now + config_.ras;
    bank.act = now + config_.rc;
    bank.opened = now;
    bank.needs_column = true;
    pc.act = now + config_.rrd_short;
    pc.group_act[address.group] = now + config_.rrd_long;
    if (pc.activations.size() == 4) pc.activations.pop_front();
    pc.activations.push_back(now);
    return;
  }
  if (command == Precharge) {
    channel.row_command = now + 1;
    bank.row = Idle;
    bank.needs_column = false;
    bank.act = std::max(bank.act, now + config_.rp);
    return;
  }
  const bool write = command == Write;
  const Cycle done = now + (write ? config_.wl : config_.rl) + config_.burst;
  channel.column_command = now + 1;
  bank.needs_column = false;
  pc.bus = done;
  pc.bus_bytes += config_.burst_bytes;
  pc.used = true;
  pc.last_write = write;
  pc.last_column = now;
  if (write) pc.last_write_end = done;
  if (config_.bank_row) {
    pc.column = now + config_.ccd_short;
    pc.group_column[address.group] = now + config_.ccd_long;
    bank.pre = std::max(bank.pre, write ? done + config_.wr : now + config_.rtp);
    if (write) pc.group_write_data[address.group] = done;
  }
  stats_.service_cycles += done - tx.started;
  completions_.emplace(done, std::move(tx));
  channel.queue.erase(it);
}

HbmController::Cycle HbmController::Refresh(Channel& channel, Cycle now) {
  Cycle at = std::max({channel.refresh, channel.row_command, channel.column_command,
                      channel.blocked});
  for (const auto& pc : channel.pcs) {
    at = std::max(at, pc.bus);
    for (const auto& bank : pc.banks) {
      if (bank.row != Idle) at = std::max(at, bank.pre);
      else at = std::max(at, bank.act);
    }
  }
  if (at > now) return at;
  bool precharge = false;
  for (auto& pc : channel.pcs) {
    for (auto& bank : pc.banks) {
      if (bank.row == Idle) continue;
      bank.row = Idle;
      bank.needs_column = false;
      bank.act = std::max(bank.act, at + config_.rp);
      precharge = true;
    }
  }
  if (precharge) {
    channel.row_command = at + 1;
    at += config_.rp;
    if (at > now) return at;
  }
  // A channel with no work does not wake the simulator for periodic refresh.
  // When it next receives a request, account for the elapsed idle refreshes.
  const Cycle elapsed = (now - at) / config_.refi;
  const Cycle last_refresh = at + elapsed * config_.refi;
  channel.blocked = last_refresh + config_.rfc;
  channel.refresh = last_refresh + config_.refi;
  channel.next_command = channel.blocked;
  stats_.refreshes += elapsed + 1;
  return channel.blocked;
}

HbmController::Cycle HbmController::Step(Cycle now) {
  if (now < now_) throw std::logic_error("HBM clock moved backwards");
  now_ = now;
  ++stats_.steps;
  while (!completions_.empty() && completions_.begin()->first <= now) {
    auto entry = completions_.extract(completions_.begin());
    const auto& tx = entry.mapped();
    auto& request = *tx.request;
    stats_.bytes[request.write] += tx.bytes;
    stats_.bus_bytes[request.write] += config_.burst_bytes;
    ++stats_.transactions;
    if (--request.outstanding == 0) request.completion(entry.key());
  }

  Cycle next = Idle;
  Admit(now, next);
  for (auto& channel : channels_) {
    if (channel.queue.empty()) continue;
    if (channel.refresh <= now) {
      const auto ready = Refresh(channel, now);
      if (ready > now) {
        next = std::min(next, ready);
        continue;
      }
    }
    next = std::min(next, channel.refresh);
    if (channel.next_command > now) {
      next = std::min(next, channel.next_command);
      continue;
    }
    for (;;) {
      if (channel.queue.empty()) break;
      const auto busy_until = config_.bank_row
          ? std::min(channel.row_command, channel.column_command)
          : channel.column_command;
      if (busy_until > now) {
        channel.next_command = busy_until;
        next = std::min(next, busy_until);
        break;
      }
      Cycle candidate_next = Idle;
      auto choice = channel.queue.end();
      Candidate selected;
      for (auto it = channel.queue.begin(); it != channel.queue.end(); ++it) {
        auto candidate = Earliest(channel, *it);
        if (candidate.at > now) {
          candidate_next = std::min(candidate_next, candidate.at);
          if (!config_.frfcfs) break;
          continue;
        }
        if (choice == channel.queue.end() ||
            (candidate.command >= Read && selected.command < Read)) {
          choice = it;
          selected = candidate;
        }
        if (!config_.frfcfs || selected.command >= Read) break;
      }
      if (choice == channel.queue.end()) {
        channel.next_command = candidate_next;
        next = std::min(next, candidate_next);
        break;
      }
      Issue(channel, choice, selected.command, now);
      if (selected.command >= Read && !input_.empty()) {
        next = std::min(next, now + 1);
      }
    }
  }
  if (!completions_.empty()) next = std::min(next, completions_.begin()->first);
  return next;
}
}  // namespace AstraSim::Memory
