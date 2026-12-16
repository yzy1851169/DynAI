#include "dataflow_replay_core.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace simai_hbf;

static bool approx(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps;
}

static void test_multi_resource_progressive_sharing() {
  ReplayInput in;
  in.capacities.resize(2);
  in.capacities[0] = {true, false, 10.0, {0, 0, 0}};  // hbm:0
  in.capacities[1] = {true, false, 6.0, {0, 0, 0}};   // link:0
  in.has_any_capacity = true;

  // Template 0: uses both hbm:0 and link:0
  {
    RequestTemplate t;
    EventSpec e;
    e.duration_ns = 10.0;
    e.bytes = 100;
    e.res_offset = 0;
    e.res_count = 2;
    t.event_resources = {0, 1};
    t.events.push_back(e);
    in.templates.push_back(t);
  }
  // Template 1: uses hbm:0
  {
    RequestTemplate t;
    EventSpec e;
    e.duration_ns = 10.0;
    e.bytes = 100;
    e.res_offset = 0;
    e.res_count = 1;
    t.event_resources = {0};
    t.events.push_back(e);
    in.templates.push_back(t);
  }
  // Template 2: uses link:0
  {
    RequestTemplate t;
    EventSpec e;
    e.duration_ns = 10.0;
    e.bytes = 100;
    e.res_offset = 0;
    e.res_count = 1;
    t.event_resources = {1};
    t.events.push_back(e);
    in.templates.push_back(t);
  }

  in.requests.push_back({0, 0.0, {}});
  in.requests.push_back({1, 0.0, {}});
  in.requests.push_back({2, 0.0, {}});

  auto out = run_replay(in);
  assert(approx(out.requests[0].finish_ns, 100.0 / 3.0));
  assert(approx(out.requests[1].finish_ns, 100.0 / 7.0));
  assert(approx(out.requests[2].finish_ns, 100.0 / 3.0));
}

static void test_directional_hbm() {
  ReplayInput in;
  in.capacities.resize(1);
  in.capacities[0] = {true, true, 0.0, {12.0, 11.0, 8.0}};
  in.has_any_capacity = true;

  for (Direction d : {Direction::READ, Direction::WRITE}) {
    RequestTemplate t;
    EventSpec e;
    e.direction = d;
    e.duration_ns = 10.0;
    e.bytes = 100;
    e.res_offset = 0;
    e.res_count = 1;
    t.event_resources = {0};
    t.events.push_back(e);
    in.templates.push_back(t);
  }
  in.requests.push_back({0, 0.0, {}});
  in.requests.push_back({1, 0.0, {}});

  auto out = run_replay(in);
  assert(approx(out.requests[0].finish_ns, 25.0));
  assert(approx(out.requests[1].finish_ns, 25.0));
}

int main() {
  test_multi_resource_progressive_sharing();
  test_directional_hbm();
  std::cout << "test_dataflow_replay_core: ALL PASSED\n";
  return 0;
}
