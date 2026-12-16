#include "astra-sim/workload/DataflowServingScheduler.hh"

#include <cassert>

using AstraSim::Dataflow::ServingScheduler;
using Phase = ServingScheduler::Phase;

int main() {
  {
    ServingScheduler scheduler({{6, 8}, {}});
    scheduler.Arrive({9, 1, 4, 2, {6, 7}});
    scheduler.Arrive({2, 1, 5, 1, {1, 1}});
    auto first = scheduler.Dispatch(Phase::Prefill).value();
    assert(first.requests[0].request == 9);
    assert(!scheduler.Dispatch(Phase::Prefill));
    scheduler.Complete(first.id);
    auto token = scheduler.Dispatch(Phase::Decode).value();
    assert(token.requests[0].context_tokens == 4);
    scheduler.Complete(token.id);
    token = scheduler.Dispatch(Phase::Decode).value();
    assert(token.requests[0].context_tokens == 5);
    scheduler.Complete(token.id);
    assert(scheduler.Finished(9));
    first = scheduler.Dispatch(Phase::Prefill).value();
    assert(first.requests[0].request == 2);
    scheduler.Complete(first.id);
    scheduler.Complete(scheduler.Dispatch(Phase::Decode)->id);
    assert(scheduler.Drained());
  }
  {
    ServingScheduler scheduler({{10}, {}, true, 8, 8, 16});
    scheduler.Arrive({1, 0, 4, 1, {2}});
    scheduler.Arrive({2, 0, 4, 2, {2}});
    scheduler.Arrive({3, 0, 9, 1, {2}});
    auto first = scheduler.Dispatch(Phase::Prefill).value();
    assert(first.requests.size() == 2);
    assert(!scheduler.Dispatch(Phase::Prefill));
    scheduler.Complete(first.id);
    assert(!scheduler.Dispatch(Phase::Prefill));
    auto decode = scheduler.Dispatch(Phase::Decode).value();
    assert(decode.requests.size() == 2);
    // Same-group continuous batching executes one batch step at a time.
    assert(!scheduler.Dispatch(Phase::Prefill));
    scheduler.Complete(decode.id);
    auto second = scheduler.Dispatch(Phase::Prefill).value();
    assert(second.requests.size() == 1 && second.requests[0].request == 3);
    assert(!scheduler.Dispatch(Phase::Decode));
    scheduler.Complete(second.id);
    decode = scheduler.Dispatch(Phase::Decode).value();
    assert(decode.requests.size() == 2 && decode.requests[0].context_tokens == 5);
    scheduler.Complete(decode.id);
    assert(scheduler.Drained());
  }
  {
    ServingScheduler scheduler({{10, 5}, {5, 3}});
    try {
      scheduler.Arrive({1, 0, 4, 1, {4, 4}});
      assert(false && "request that cannot fit the decode group must fail");
    } catch (const std::invalid_argument&) {
      assert(scheduler.Drained());
    }
    scheduler.Arrive({1, 0, 4, 1, {4, 3}});
    try {
      scheduler.Arrive({1, 0, 4, 1, {4, 3}});
      assert(false && "duplicate request must fail");
    } catch (const std::invalid_argument&) {
      assert(!scheduler.Drained());
    }
  }
  for (bool batching : {false, true}) {
    ServingScheduler scheduler({{8, 12}, {4, 4}, batching});
    scheduler.Arrive({7, 0, 8, 1, {4, 3}});
    scheduler.Arrive({8, 0, 8, 1, {4, 3}});
    auto first = scheduler.Dispatch(Phase::Prefill).value();
    scheduler.Complete(first.id);
    if (!batching) scheduler.Complete(scheduler.Dispatch(Phase::Prefill)->id);
    assert(scheduler.DispatchHandoff() == 7);
    assert(!scheduler.DispatchHandoff());
    assert(!scheduler.Dispatch(Phase::Decode));
    scheduler.CompleteHandoff(7);
    assert(!scheduler.DispatchHandoff());
    scheduler.Complete(scheduler.Dispatch(Phase::Decode)->id);
    assert(scheduler.DispatchHandoff() == 8);
    scheduler.CompleteHandoff(8);
    scheduler.Complete(scheduler.Dispatch(Phase::Decode)->id);
    assert(scheduler.Drained());
  }
}
