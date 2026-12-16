#include "astra-sim/workload/DataflowManifest.hh"

#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace AstraSim {
namespace Dataflow {
namespace {

std::vector<std::string> SplitCsv(const std::string& text) {
  std::vector<std::string> out;
  if (text.empty() || text == "-") {
    return out;
  }
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

bool ParseLifetime(const std::string& text, Lifetime* out) {
  if (text == "persistent") {
    *out = Lifetime::Persistent;
    return true;
  }
  if (text == "request") {
    *out = Lifetime::Request;
    return true;
  }
  if (text == "op") {
    *out = Lifetime::Op;
    return true;
  }
  return false;
}

std::string LineError(const std::string& path, int line, const std::string& msg) {
  std::ostringstream stream;
  stream << path << ":" << line << ": " << msg;
  return stream.str();
}

}  // namespace

bool Manifest::Load(const std::string& dir, uint32_t rank, std::string* error) {
  root_ = dir;
  const std::string topology = dir + "/memory_topology.txt";
  const std::string tensor_table =
      dir + "/rank_" + std::to_string(rank) + "/tensor_table.txt";
  const std::string op_table =
      dir + "/rank_" + std::to_string(rank) + "/op_table.txt";

  if (!ParseTopology(topology, error)) {
    return false;
  }
  if (!ParseTensors(tensor_table, error)) {
    return false;
  }
  if (!ParseOps(op_table, error)) {
    return false;
  }
  if (!Validate(error)) {
    return false;
  }
  loaded_ = true;
  return true;
}

bool Manifest::ParseTopology(const std::string& path, std::string* error) {
  std::ifstream stream(path);
  if (!stream.is_open()) {
    if (error) {
      *error = "cannot open " + path;
    }
    return false;
  }
  std::string line;
  int line_no = 0;
  bool version_seen = false;
  while (std::getline(stream, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::stringstream tokens(line);
    std::string head;
    tokens >> head;
    if (head == "schema_version") {
      int version = 0;
      tokens >> version;
      if (version != 1) {
        if (error) {
          *error = LineError(path, line_no, "unsupported schema_version");
        }
        return false;
      }
      version_seen = true;
      continue;
    }
    if (head == "link") {
      // v1 keeps links informational; cross-tier billing is handled by tiers.
      continue;
    }
    if (head != "tier") {
      if (error) {
        *error = LineError(path, line_no, "unknown record '" + head + "'");
      }
      return false;
    }
    TierSpec tier;
    tokens >> tier.id;
    std::string key;
    while (tokens >> key) {
      if (key == "kind") {
        tokens >> tier.kind;
      } else if (key == "scope") {
        tokens >> tier.scope;
      } else if (key == "domain") {
        tokens >> tier.domain;
      } else if (key == "capacity_bytes") {
        tokens >> tier.capacity_bytes;
      } else if (key == "bandwidth_Bps") {
        tokens >> tier.bandwidth_Bps;
      } else if (key == "latency_ns") {
        tokens >> tier.latency_ns;
      } else if (key == "cache") {
        int flag = 0;
        tokens >> flag;
        tier.cache = flag != 0;
      } else {
        if (error) {
          *error = LineError(path, line_no, "unknown tier key '" + key + "'");
        }
        return false;
      }
    }
    if (tier.id.empty()) {
      if (error) {
        *error = LineError(path, line_no, "tier without id");
      }
      return false;
    }
    if (tier.kind != "hbm" && tier.kind != "hbf" && tier.kind != "cpu" &&
        tier.kind != "remote") {
      if (error) {
        *error = LineError(path, line_no, "unknown tier kind '" + tier.kind + "'");
      }
      return false;
    }
    if (tier_index_.find(tier.id) != tier_index_.end()) {
      if (error) {
        *error = LineError(path, line_no, "duplicate tier '" + tier.id + "'");
      }
      return false;
    }
    tier_index_[tier.id] = tiers_.size();
    tiers_.push_back(tier);
  }
  if (!version_seen) {
    if (error) {
      *error = path + ": missing schema_version";
    }
    return false;
  }
  if (tiers_.empty()) {
    if (error) {
      *error = path + ": no tier records";
    }
    return false;
  }
  return true;
}

bool Manifest::ParseTensors(const std::string& path, std::string* error) {
  std::ifstream stream(path);
  if (!stream.is_open()) {
    if (error) {
      *error = "cannot open " + path;
    }
    return false;
  }
  std::string line;
  int line_no = 0;
  while (std::getline(stream, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::stringstream tokens(line);
    std::string head;
    tokens >> head;
    if (head == "schema_version") {
      continue;
    }
    if (head != "tensor") {
      if (error) {
        *error = LineError(path, line_no, "unknown record '" + head + "'");
      }
      return false;
    }
    TensorSpec tensor;
    tokens >> tensor.id;
    std::string key;
    while (tokens >> key) {
      if (key == "bytes") {
        tokens >> tensor.bytes;
      } else if (key == "bytes_per_pass") {
        tokens >> tensor.bytes_per_pass;
      } else if (key == "home") {
        tokens >> tensor.home;
      } else if (key == "cacheable") {
        int flag = 0;
        tokens >> flag;
        tensor.cacheable = flag != 0;
      } else if (key == "lifetime") {
        std::string value;
        tokens >> value;
        if (!ParseLifetime(value, &tensor.lifetime)) {
          if (error) {
            *error = LineError(path, line_no, "unknown lifetime '" + value + "'");
          }
          return false;
        }
      } else if (key == "producer") {
        tokens >> tensor.producer;
      } else if (key == "chunk") {
        // `chunk <index> <count>`: this tensor is one page-aligned slice of the
        // weight block named by the id.
        tokens >> tensor.chunk_index;
        tokens >> tensor.chunk_count;
        if (tensor.chunk_count == 0 ||
            tensor.chunk_index >= tensor.chunk_count) {
          if (error) {
            *error = LineError(path, line_no,
                               "chunk index/count out of range");
          }
          return false;
        }
      } else {
        if (error) {
          *error = LineError(path, line_no, "unknown tensor key '" + key + "'");
        }
        return false;
      }
    }
    if (tensor.id.empty() || tensor.bytes == 0) {
      if (error) {
        *error = LineError(path, line_no, "tensor needs id and positive bytes");
      }
      return false;
    }
    if (tensor_index_.find(tensor.id) != tensor_index_.end()) {
      if (error) {
        *error = LineError(path, line_no, "duplicate tensor '" + tensor.id + "'");
      }
      return false;
    }
    tensor_index_[tensor.id] = tensors_.size();
    tensors_.push_back(tensor);
  }
  return true;
}

bool Manifest::ParseOps(const std::string& path, std::string* error) {
  std::ifstream stream(path);
  if (!stream.is_open()) {
    if (error) {
      *error = "cannot open " + path;
    }
    return false;
  }
  std::string line;
  int line_no = 0;
  while (std::getline(stream, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::stringstream tokens(line);
    std::string head;
    tokens >> head;
    if (head == "schema_version") {
      continue;
    }
    if (head != "op") {
      if (error) {
        *error = LineError(path, line_no, "unknown record '" + head + "'");
      }
      return false;
    }
    OpSpec op;
    tokens >> op.id;
    std::string key;
    while (tokens >> key) {
      if (key == "layer") {
        tokens >> op.layer;
      } else if (key == "compute_ns") {
        tokens >> op.compute_ns;
      } else if (key == "inputs") {
        std::string value;
        tokens >> value;
        op.inputs = SplitCsv(value);
      } else if (key == "outputs") {
        std::string value;
        tokens >> value;
        op.outputs = SplitCsv(value);
      } else if (key == "deps") {
        std::string value;
        tokens >> value;
        op.deps = SplitCsv(value);
      } else {
        if (error) {
          *error = LineError(path, line_no, "unknown op key '" + key + "'");
        }
        return false;
      }
    }
    if (op.id.empty()) {
      if (error) {
        *error = LineError(path, line_no, "op without id");
      }
      return false;
    }
    if (op.compute_ns == 0) {
      op.compute_ns = 1;
    }
    if (op_index_.find(op.id) != op_index_.end()) {
      if (error) {
        *error = LineError(path, line_no, "duplicate op '" + op.id + "'");
      }
      return false;
    }
    op_index_[op.id] = ops_.size();
    ops_.push_back(op);
  }
  return true;
}

bool Manifest::Validate(std::string* error) const {
  for (size_t i = 0; i < tensors_.size(); ++i) {
    const TensorSpec& tensor = tensors_[i];
    std::map<std::string, size_t>::const_iterator tier =
        tier_index_.find(tensor.home);
    if (tier == tier_index_.end()) {
      if (error) {
        *error = "tensor " + tensor.id + " references unknown tier " + tensor.home;
      }
      return false;
    }
    const TierSpec& home = tiers_[tier->second];
    // HBM is both the cache for HBF-backed weights and the authoritative tier
    // for activations/KV. Only cacheable tensors need a non-cache home so an
    // eviction always has something to fall back to.
    if (tensor.cacheable && home.cache) {
      if (error) {
        *error = "tensor " + tensor.id + " is cacheable but home " +
                 tensor.home + " is a cache tier";
      }
      return false;
    }
    if (home.kind == "remote" ||
        (home.kind == "cpu" &&
         (!tensor.cacheable || tensor.lifetime != Lifetime::Persistent ||
          tensor.id.compare(0, 3, "w.l") != 0))) {
      if (error) {
        *error = "tensor " + tensor.id + " home " + tensor.home +
                 " is not implemented in schema v1";
      }
      return false;
    }
  }
  for (size_t i = 0; i < ops_.size(); ++i) {
    const OpSpec& op = ops_[i];
    for (size_t j = 0; j < op.inputs.size(); ++j) {
      if (tensor_index_.find(op.inputs[j]) == tensor_index_.end()) {
        if (error) {
          *error = "op " + op.id + " input " + op.inputs[j] + " is undefined";
        }
        return false;
      }
    }
    for (size_t j = 0; j < op.outputs.size(); ++j) {
      if (tensor_index_.find(op.outputs[j]) == tensor_index_.end()) {
        if (error) {
          *error = "op " + op.id + " output " + op.outputs[j] + " is undefined";
        }
        return false;
      }
    }
    for (size_t j = 0; j < op.deps.size(); ++j) {
      if (op_index_.find(op.deps[j]) == op_index_.end()) {
        if (error) {
          *error = "op " + op.id + " dep " + op.deps[j] + " is undefined";
        }
        return false;
      }
    }
  }
  return HasCycle(error);
}

bool Manifest::HasCycle(std::string* error) const {
  std::map<std::string, int> state;
  for (size_t i = 0; i < ops_.size(); ++i) {
    state[ops_[i].id] = 0;
  }
  std::vector<std::string> stack;
  for (size_t i = 0; i < ops_.size(); ++i) {
    if (state[ops_[i].id] != 0) {
      continue;
    }
    stack.push_back(ops_[i].id);
    while (!stack.empty()) {
      const std::string current = stack.back();
      if (state[current] == 0) {
        state[current] = 1;
      }
      std::map<std::string, size_t>::const_iterator it = op_index_.find(current);
      if (it == op_index_.end()) {
        stack.pop_back();
        continue;
      }
      const OpSpec& op = ops_[it->second];
      bool descended = false;
      for (size_t j = 0; j < op.deps.size(); ++j) {
        const std::string& dep = op.deps[j];
        if (state[dep] == 1) {
          if (error) {
            *error = "dependency cycle through op " + dep;
          }
          return false;
        }
        if (state[dep] == 0) {
          stack.push_back(dep);
          descended = true;
          break;
        }
      }
      if (!descended) {
        state[current] = 2;
        stack.pop_back();
      }
    }
  }
  return true;
}

const TensorSpec* Manifest::FindTensor(const std::string& id) const {
  std::map<std::string, size_t>::const_iterator it = tensor_index_.find(id);
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const OpSpec* Manifest::FindOp(const std::string& id) const {
  std::map<std::string, size_t>::const_iterator it = op_index_.find(id);
  return it == op_index_.end() ? nullptr : &ops_[it->second];
}

const TierSpec* Manifest::FindTier(const std::string& id) const {
  std::map<std::string, size_t>::const_iterator it = tier_index_.find(id);
  return it == tier_index_.end() ? nullptr : &tiers_[it->second];
}

double Manifest::HbmReadBandwidthBps() const {
  for (size_t i = 0; i < tiers_.size(); ++i) {
    if (tiers_[i].kind == "hbm") {
      return tiers_[i].bandwidth_Bps;
    }
  }
  return 0.0;
}

double Manifest::HbmWriteBandwidthBps() const {
  return HbmReadBandwidthBps();
}

}  // namespace Dataflow
}  // namespace AstraSim
