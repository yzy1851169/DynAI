/******************************************************************************
NAND array model: per-bank Sense calendar plus the two-entry Base Die page
cache described by HBF_Modeling_Spec_v1.0 sections 4.3 - 4.5.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_NAND_ARRAY_HH__
#define __ASTRA_SIM_HBF_NAND_ARRAY_HH__

#include <map>
#include <utility>
#include <vector>

#include "astra-sim/system/Common.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

struct PageRange {
  uint64_t begin = 0;  // inclusive page id
  uint64_t end = 0;    // exclusive page id
};

struct NandPageOutcome {
  bool hit = false;
  bool pending = false;
  Tick ready = 0;
};

struct NandBatchOutcome {
  uint64_t pages = 0;
  uint64_t hits = 0;
  uint64_t pending = 0;
  uint64_t sensed = 0;
  uint64_t sensed_bytes = 0;
  uint64_t evictions = 0;
  Tick ready = 0;
  uint64_t bank_wait_ns_max = 0;
  uint64_t bank_wait_ns_sum = 0;
  uint64_t sense_busy_ns = 0;
};

class HBFNandArray {
 public:
  explicit HBFNandArray(const HBFParams& params);

  // Production path: exact interval accounting over merged page ranges.
  // `ranges` must be sorted and non-overlapping.
  NandBatchOutcome AccessRanges(const std::vector<PageRange>& ranges, Tick now);
  // Reference path used only by the equivalence tests.
  NandBatchOutcome AccessPages(const std::vector<uint64_t>& pages, Tick now);

  // Ready tick of one page inside the most recent AccessRanges batch.
  NandPageOutcome PageReady(uint64_t page) const;

  // Pre-batch resident pages inside the batch ranges (sorted, unique).
  const std::vector<uint64_t>& batch_hits() const { return batch_hits_; }
  const std::vector<uint64_t>& batch_pending() const {
    return batch_pending_;
  }
  uint64_t CountResidentInRange(uint64_t begin, uint64_t end) const;
  uint64_t CountPendingInRange(uint64_t begin, uint64_t end) const;

  const std::vector<PageRange>& batch_ranges() const { return batch_ranges_; }
  Tick batch_now() const { return batch_now_; }

  std::vector<uint64_t> ResidentPages() const;
    // Test hook: (bank index, page tag, fill_done) for every resident slot.
  std::vector<std::vector<uint64_t> > SlotDump() const;
  // Test hook: page -> completion tick produced by the last AccessPages call.
  const std::map<uint64_t, Tick>& last_fills() const { return last_fills_; }

  uint32_t channels() const { return params_.host_channels; }
  uint32_t banks_per_channel() const { return params_.banks_per_channel; }
  uint32_t bank_count() const {
    return params_.host_channels * params_.banks_per_channel;
  }
  uint64_t page_size() const { return params_.page_size_bytes; }
  uint64_t sense_busy_ns() const { return sense_busy_ns_; }
  uint64_t sense_ops() const { return sense_ops_; }
  uint64_t pages_sensed() const { return pages_sensed_; }
  uint64_t evictions() const { return evictions_; }
  uint64_t pending_fill_waits() const { return pending_fill_waits_; }

 private:
  struct Slot {
    uint64_t tag = 0;
    Tick fill_done = 0;
  };
  struct BankState {
    Tick available = 0;
    std::vector<Slot> slots;  // LRU first, MRU last
  };
  struct BankPlan {
    bool active = false;
    Tick start = 0;
  };

  BankState& Bank(uint64_t page);
  const BankState& Bank(uint64_t page) const;
  uint32_t BankIndex(uint64_t page) const;
  uint64_t CountPagesInBank(const std::vector<PageRange>& ranges,
                            uint32_t channel, uint32_t bank) const;
  uint64_t CountPagesLE(const std::vector<PageRange>& ranges,
                        uint64_t page) const;
  uint64_t CountPagesOfBankLE(uint64_t page) const;
  bool SameBank(uint64_t left, uint64_t right) const;
  Tick MissFillDone(uint64_t page, Tick bank_start) const;
  // Per-bank sorted indexes over batch_hits_/batch_pending_. MissFillDone runs
  // once per probed page, so the "entries of the same bank <= page" counts must
  // not rescan the whole batch vectors (O(n) per page made this the dominant
  // cost of HBF runs); with the index they are two upper_bounds.
  void EnsureBankIndex() const;
  uint64_t CountSameBankLE(
      const std::vector<std::vector<uint64_t> >& by_bank,
      uint64_t page) const;
  void ClassifySlots(BankState* bank, const std::vector<PageRange>& ranges,
                     uint64_t now, uint64_t* hits, uint64_t* pending,
                     std::vector<Slot>* snapshot);
  void UpdateSlots(BankState* bank, uint32_t channel, uint32_t bank_id,
                   const std::vector<PageRange>& ranges, Tick bank_start,
                   uint64_t* evictions);

  HBFParams params_;
  uint64_t service_ns_;
  uint64_t interval_ns_;
  std::vector<BankState> banks_;

  std::vector<PageRange> batch_ranges_;
  std::vector<BankPlan> batch_plans_;
  std::vector<uint64_t> batch_hits_;
  std::vector<uint64_t> batch_pending_;
  std::vector<std::pair<uint64_t, Tick> > batch_pending_ticks_;
  // Lazily rebuilt per-bank views of batch_hits_/batch_pending_; invalidated
  // whenever either batch vector is cleared.
  mutable bool bank_index_valid_ = false;
  mutable std::vector<std::vector<uint64_t> > hits_by_bank_;
  mutable std::vector<std::vector<uint64_t> > pending_by_bank_;
  Tick batch_now_ = 0;
  std::map<uint64_t, Tick> last_fills_;

  uint64_t sense_busy_ns_ = 0;
  uint64_t sense_ops_ = 0;
  uint64_t pages_sensed_ = 0;
  uint64_t evictions_ = 0;
  uint64_t pending_fill_waits_ = 0;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_NAND_ARRAY_HH__