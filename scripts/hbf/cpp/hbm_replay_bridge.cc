#include "astra-sim/system/memory/HbmCalibratedModel.hh"

#include <vector>

using AstraSim::Memory::HbmCalibratedModel;

namespace {
struct ReplayHbm {
  explicit ReplayHbm(HbmCalibratedModel::Config config) : model(config) {}
  HbmCalibratedModel model;
  std::vector<uint64_t> completed;
};
}  // namespace

extern "C" {

void* hbm_replay_create(double peak, uint32_t pcs, uint32_t burst,
                        double read, double write, double mixed,
                        double read_latency, double write_latency, bool pc_cap) {
  try {
    return new ReplayHbm({peak, pcs, burst, read, write, mixed,
                          read_latency, write_latency, pc_cap});
  } catch (...) {
    return nullptr;
  }
}

void hbm_replay_destroy(void* handle) {
  delete static_cast<ReplayHbm*>(handle);
}

uint64_t hbm_replay_submit(void* handle, uint64_t bytes, bool write,
                           uint64_t tick, uint64_t id) {
  auto& state = *static_cast<ReplayHbm*>(handle);
  try {
    state.model.Submit(bytes, write, tick, [&state, id](uint64_t) {
      state.completed.push_back(id);
    });
    return state.model.NextEventNs();
  } catch (...) {
    return HbmCalibratedModel::Idle;
  }
}

bool hbm_replay_step(void* handle, uint64_t tick, uint64_t* next,
                     const uint64_t** ids, size_t* size) {
  auto& state = *static_cast<ReplayHbm*>(handle);
  try {
    state.completed.clear();
    *next = state.model.Step(tick);
    *ids = state.completed.data();
    *size = state.completed.size();
    return true;
  } catch (...) {
    return false;
  }
}

}  // extern "C"
