#ifndef ASTRA_SIM_DATAFLOW_SERVING_SCHEDULER_HH
#define ASTRA_SIM_DATAFLOW_SERVING_SCHEDULER_HH

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace AstraSim::Dataflow {

// Control-plane state for a single Dataflow replica. The executor owns all
// compute and I/O events and reports completions after their callbacks drain.
class ServingScheduler {
 public:
  enum class Phase : unsigned { Prefill, Decode };

  struct Request {
    uint64_t id;
    uint64_t arrival_ns;
    uint32_t input_tokens;
    uint32_t output_tokens;
    std::vector<uint64_t> kv_bytes;
  };

  struct Config {
    std::vector<uint64_t> prefill_kv;
    std::vector<uint64_t> decode_kv;  // Empty when both phases share the pool.
    bool batching = false;
    size_t prefill_limit = 8;
    uint64_t prefill_token_limit = 8192;
    size_t decode_limit = 16;
  };

  struct Work {
    uint64_t request;
    uint32_t context_tokens;
  };

  struct Batch {
    uint64_t id;
    Phase phase;
    std::vector<Work> requests;
  };

  explicit ServingScheduler(Config config)
      : config_(std::move(config)), prefill_free_(config_.prefill_kv),
        decode_free_(config_.decode_kv) {
    if (prefill_free_.empty() ||
        (split() && prefill_free_.size() != decode_free_.size()) ||
        !config_.prefill_limit || !config_.prefill_token_limit || !config_.decode_limit) {
      throw std::invalid_argument("invalid Dataflow serving capacity");
    }
  }

  void Arrive(Request request) {
    if (!request.input_tokens || !request.output_tokens ||
        uint64_t{request.input_tokens} + request.output_tokens > UINT32_MAX ||
        request.kv_bytes.size() != prefill_free_.size() ||
        !Fits(request.kv_bytes, config_.prefill_kv) ||
        (split() && !Fits(request.kv_bytes, config_.decode_kv))) {
      throw std::invalid_argument("request cannot fit the Dataflow serving configuration");
    }
    const auto id = request.id;
    if (last_arrival_ && request.arrival_ns < *last_arrival_) {
      throw std::invalid_argument("Dataflow request arrival moved backwards");
    }
    const auto arrival = request.arrival_ns;
    if (!requests_.emplace(id, State{std::move(request)}).second) {
      throw std::invalid_argument("duplicate Dataflow request ID");
    }
    last_arrival_ = arrival;
    waiting_.push_back(id);
    Admit();
  }

  std::optional<Batch> Dispatch(Phase phase) {
    auto index = Index(phase);
    auto& ready = ready_[index];
    if (ready.empty()) return std::nullopt;
    if (config_.batching) {
      if (split()) {
        if (outstanding_[index]) return std::nullopt;
      } else if (outstanding_[0] + outstanding_[1] > 0) {
        return std::nullopt;
      }
    }
    if (config_.batching && !split() && phase != next_phase_) {
      const auto other = Index(next_phase_);
      if (!ready_[other].empty()) return std::nullopt;
    }
    const size_t limit = !config_.batching ? 1 :
        (phase == Phase::Prefill ? config_.prefill_limit : config_.decode_limit);
    Batch batch{next_batch_++, phase, {}};
    uint64_t prompt_tokens = 0;
    while (!ready.empty() && batch.requests.size() < limit) {
      auto& state = requests_.at(ready.front());
      if (phase == Phase::Prefill && !batch.requests.empty() &&
          prompt_tokens + state.request.input_tokens > config_.prefill_token_limit) break;
      prompt_tokens += state.request.input_tokens;
      batch.requests.push_back({ready.front(), state.request.input_tokens + state.decoded});
      ready.pop_front();
    }
    active_.emplace(batch.id, batch);
    ++outstanding_[index];
    next_phase_ = phase == Phase::Prefill ? Phase::Decode : Phase::Prefill;
    return batch;
  }

  // Prefill completion includes visibility of all prompt KV writes. Decode
  // completion includes the token's KV write and all request I/O callbacks.
  void Complete(uint64_t batch_id) {
    auto batch = active_.extract(batch_id);
    if (batch.empty()) throw std::logic_error("unknown or completed Dataflow batch");
    auto phase = batch.mapped().phase;
    --outstanding_[Index(phase)];
    for (const auto& work : batch.mapped().requests) {
      auto& state = requests_.at(work.request);
      if (phase == Phase::Prefill) {
        if (split()) {
          handoff_waiting_.push_back(work.request);
        } else {
          ready_[Index(Phase::Decode)].push_back(work.request);
        }
      } else if (++state.decoded < state.request.output_tokens) {
        ready_[Index(Phase::Decode)].push_back(work.request);
      } else {
        Release(state.request.kv_bytes, split() ? decode_free_ : prefill_free_);
        state.finished = true;
        --live_;
      }
    }
    Admit();
  }

  // Reserve destination KV before returning work to the transfer executor.
  std::optional<uint64_t> DispatchHandoff() {
    if (handoff_waiting_.empty()) return std::nullopt;
    const auto id = handoff_waiting_.front();
    auto& state = requests_.at(id);
    if (!Fits(state.request.kv_bytes, decode_free_)) return std::nullopt;
    Reserve(state.request.kv_bytes, decode_free_);
    state.in_handoff = true;
    handoff_waiting_.pop_front();
    return id;
  }

  // The executor calls this only after all destination KV writes complete.
  void CompleteHandoff(uint64_t id) {
    auto& state = requests_.at(id);
    if (!state.in_handoff) throw std::logic_error("Dataflow handoff is not active");
    state.in_handoff = false;
    Release(state.request.kv_bytes, prefill_free_);
    ready_[Index(Phase::Decode)].push_back(id);
    Admit();
  }

  bool Drained() const { return waiting_.empty() && live_ == 0; }
  bool Finished(uint64_t id) const { return requests_.at(id).finished; }

 private:
  struct State {
    Request request;
    uint32_t decoded = 0;
    bool in_handoff = false;
    bool finished = false;
  };

  static unsigned Index(Phase phase) { return static_cast<unsigned>(phase); }
  bool split() const { return !config_.decode_kv.empty(); }

  static bool Fits(const std::vector<uint64_t>& bytes, const std::vector<uint64_t>& free) {
    for (size_t rank = 0; rank < bytes.size(); ++rank) {
      if (bytes[rank] > free[rank]) return false;
    }
    return true;
  }

  static void Reserve(const std::vector<uint64_t>& bytes, std::vector<uint64_t>& free) {
    for (size_t rank = 0; rank < bytes.size(); ++rank) free[rank] -= bytes[rank];
  }

  static void Release(const std::vector<uint64_t>& bytes, std::vector<uint64_t>& free) {
    for (size_t rank = 0; rank < bytes.size(); ++rank) free[rank] += bytes[rank];
  }

  void Admit() {
    auto& ready = ready_[Index(Phase::Prefill)];
    while (!waiting_.empty()) {
      const auto id = waiting_.front();
      const auto& state = requests_.at(id);
      if (!Fits(state.request.kv_bytes, prefill_free_)) return;
      Reserve(state.request.kv_bytes, prefill_free_);
      waiting_.pop_front();
      ready.push_back(id);
      ++live_;
    }
  }

  Config config_;
  std::vector<uint64_t> prefill_free_, decode_free_;
  std::map<uint64_t, State> requests_;
  std::map<uint64_t, Batch> active_;
  std::deque<uint64_t> waiting_, handoff_waiting_;
  std::array<std::deque<uint64_t>, 2> ready_;
  std::array<size_t, 2> outstanding_{};
  std::optional<uint64_t> last_arrival_;
  uint64_t next_batch_ = 0;
  size_t live_ = 0;
  Phase next_phase_ = Phase::Prefill;
};

}  // namespace AstraSim::Dataflow

#endif
