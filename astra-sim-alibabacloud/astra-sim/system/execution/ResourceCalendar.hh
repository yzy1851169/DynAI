#ifndef __ASTRA_SIM_EXECUTION_RESOURCE_CALENDAR_HH__
#define __ASTRA_SIM_EXECUTION_RESOURCE_CALENDAR_HH__

#include <cstdint>

namespace AstraSim {
namespace Execution {

class CapacityCalendar {
 public:
  CapacityCalendar() : capacity_(0), used_(0) {}
  explicit CapacityCalendar(int capacity)
      : capacity_(capacity > 0 ? capacity : 0), used_(0) {}

  void reset(int capacity) {
    capacity_ = capacity > 0 ? capacity : 0;
    used_ = 0;
  }

  bool available(int units) const {
    return units <= 0 || used_ + units <= capacity_;
  }

  bool acquire(int units) {
    if (!available(units)) {
      return false;
    }
    used_ += units;
    return true;
  }

  void release(int units) {
    if (units <= 0) {
      return;
    }
    used_ -= units;
    if (used_ < 0) {
      used_ = 0;
    }
  }

  int capacity() const { return capacity_; }
  int used() const { return used_; }

 private:
  int capacity_;
  int used_;
};

} // namespace Execution
} // namespace AstraSim

#endif
