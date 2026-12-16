/******************************************************************************
Operator-level dataflow manifest (schema v1).

Reads the side-car files produced by scripts/hbf/generate_dataflow.py:
  memory_topology.txt
  rank_<r>/tensor_table.txt
  rank_<r>/op_table.txt

The manifest is static: it describes tensors, their home tier and the op DAG.
Runtime residency is resolved by MemoryRouter, not stored here.
*******************************************************************************/

#ifndef __ASTRA_SIM_WORKLOAD_DATAFLOW_MANIFEST_HH__
#define __ASTRA_SIM_WORKLOAD_DATAFLOW_MANIFEST_HH__

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace AstraSim {
namespace Dataflow {

enum class Lifetime { Persistent, Request, Op };

struct TensorSpec {
  std::string id;
  uint64_t bytes = 0;
  uint64_t bytes_per_pass = 0;
  std::string home;
  bool cacheable = false;
  Lifetime lifetime = Lifetime::Op;
  int producer = -1;
  // Page-aligned slice of the weight block named by `id`. chunk_count=1 is the
  // whole block and the pre-chunk layout, so every existing manifest keeps its
  // current meaning.
  uint32_t chunk_index = 0;
  uint32_t chunk_count = 1;
};

struct OpSpec {
  std::string id;
  int layer = -1;
  uint64_t compute_ns = 1;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<std::string> deps;
};

struct TierSpec {
  std::string id;
  std::string kind;
  std::string scope;
  int domain = 0;
  uint64_t capacity_bytes = 0;
  double bandwidth_Bps = 0.0;
  uint64_t latency_ns = 0;
  bool cache = false;
};

class Manifest {
 public:
  bool Load(const std::string& dir, uint32_t rank, std::string* error);
  bool loaded() const { return loaded_; }
  const std::string& root() const { return root_; }

  const TensorSpec* FindTensor(const std::string& id) const;
  const OpSpec* FindOp(const std::string& id) const;
  const TierSpec* FindTier(const std::string& id) const;

  const std::vector<TensorSpec>& tensors() const { return tensors_; }
  const std::vector<OpSpec>& ops() const { return ops_; }
  const std::vector<TierSpec>& tiers() const { return tiers_; }

  double HbmReadBandwidthBps() const;
  double HbmWriteBandwidthBps() const;

 private:
  bool ParseTopology(const std::string& path, std::string* error);
  bool ParseTensors(const std::string& path, std::string* error);
  bool ParseOps(const std::string& path, std::string* error);
  bool Validate(std::string* error) const;
  bool HasCycle(std::string* error) const;

  bool loaded_ = false;
  std::string root_;
  std::vector<TensorSpec> tensors_;
  std::vector<OpSpec> ops_;
  std::vector<TierSpec> tiers_;
  std::map<std::string, size_t> tensor_index_;
  std::map<std::string, size_t> op_index_;
  std::map<std::string, size_t> tier_index_;
};

}  // namespace Dataflow
}  // namespace AstraSim

#endif  // __ASTRA_SIM_WORKLOAD_DATAFLOW_MANIFEST_HH__
