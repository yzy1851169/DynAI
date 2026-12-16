/******************************************************************************
Per-rank layer/expert weight placement manifest.
*******************************************************************************/

#ifndef __ASTRA_SIM_HBF_WEIGHT_PLACEMENT_HH__
#define __ASTRA_SIM_HBF_WEIGHT_PLACEMENT_HH__

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "astra-sim/system/hbf/HBFTypes.hh"

namespace AstraSim {
namespace HBF {

class WeightPlacement {
 public:
  bool LoadRank(const std::string& manifest_dir, uint32_t rank,
                uint64_t page_bytes, std::string* error);
  bool HasLayer(uint64_t layer_id) const;
  const std::vector<WeightBlock>& BlocksFor(uint64_t layer_id) const;
  bool FindBlock(uint64_t layer_id, uint64_t block_id, WeightBlock* out) const;
  uint64_t BytesForLayer(uint64_t layer_id) const;
  uint64_t BytesForLayer(uint64_t layer_id, WeightTier tier) const;
  uint64_t total_bytes() const { return total_bytes_; }
  uint64_t BytesForTier(WeightTier tier) const {
    return tier == WeightTier::CPU ? cpu_bytes_ : hbf_bytes_;
  }
  uint64_t hbf_bytes() const { return hbf_bytes_; }
  uint64_t cpu_bytes() const { return cpu_bytes_; }
  uint64_t block_count() const { return block_count_; }
  // Staging is an HBF-only budget, so the maximum block size must ignore the
  // CPU tier: a large host-resident expert must not make HBF staging look
  // infeasible.
  uint64_t max_block_bytes() const { return max_block_bytes_; }
  uint64_t max_cpu_block_bytes() const { return max_cpu_block_bytes_; }

 private:
  std::map<uint64_t, std::vector<WeightBlock> > layers_;
  uint64_t total_bytes_ = 0;
  uint64_t hbf_bytes_ = 0;
  uint64_t cpu_bytes_ = 0;
  uint64_t block_count_ = 0;
  uint64_t max_block_bytes_ = 0;
  uint64_t max_cpu_block_bytes_ = 0;
};

}  // namespace HBF
}  // namespace AstraSim

#endif  // __ASTRA_SIM_HBF_WEIGHT_PLACEMENT_HH__
