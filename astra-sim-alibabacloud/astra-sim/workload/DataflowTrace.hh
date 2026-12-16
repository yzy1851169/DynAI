#ifndef ASTRA_SIM_WORKLOAD_DATAFLOW_TRACE_HH
#define ASTRA_SIM_WORKLOAD_DATAFLOW_TRACE_HH

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace AstraSim {
namespace DataflowTrace {

struct Context {
  int pass = -1;
  int op = -1;
};

inline const char* Path() {
  static const char* path = std::getenv("SIMAI_DATAFLOW_TRACE");
  return path;
}

inline bool Enabled() {
  return Path() && *Path();
}

inline Context& Current() {
  static thread_local Context context;
  return context;
}

// Carry the owning operator across deferred input submissions and callbacks.
class Scope {
 public:
  explicit Scope(Context context) : previous_(Current()) { Current() = context; }
  ~Scope() { Current() = previous_; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  Context previous_;
};

inline void Record(const char* kind, int rank, Context context, uint64_t begin,
                   uint64_t end, uint64_t bytes, const std::string& detail) {
  if (!Enabled()) return;
  static std::mutex mutex;
  const std::lock_guard<std::mutex> lock(mutex);
  static std::ofstream out = [] {
    std::ofstream stream(Path());
    if (!stream) throw std::runtime_error("cannot open Dataflow trace output");
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream << "kind\trank\tpass\top\ttick_ns\tend_ns\tbytes\tdetail\n";
    return stream;
  }();
  out << kind << '\t' << rank << '\t' << context.pass << '\t' << context.op
      << '\t' << begin << '\t' << end << '\t' << bytes << '\t' << detail << '\n';
}

}  // namespace DataflowTrace
}  // namespace AstraSim

#endif
