#include "astra-sim/system/hbf/WeightPlacement.hh"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace AstraSim {
namespace HBF {
namespace {

const std::vector<WeightBlock> kEmptyBlocks;

std::string LowerCopy(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return value;
}

}  // namespace

bool WeightPlacement::LoadRank(const std::string& manifest_dir,
                               uint32_t rank, uint64_t page_bytes,
                               std::string* error) {
  layers_.clear();
  total_bytes_ = 0;
  block_count_ = 0;
  max_block_bytes_ = 0;
  if (manifest_dir.empty()) {
    if (error != nullptr) {
      *error = "weight_manifest_dir is empty";
    }
    return false;
  }

  std::ostringstream path;
  path << manifest_dir << "/rank_" << rank << ".txt";
  std::ifstream input(path.str().c_str());
  if (!input.good() && rank >= 8 &&
      std::getenv("SIMAI_NATIVE_DATAFLOW_SERVING") != nullptr) {
    std::ostringstream fallback;
    fallback << manifest_dir << "/rank_" << (rank % 8) << ".txt";
    input.open(fallback.str().c_str());
  }
  if (!input.good()) {
    if (error != nullptr) {
      *error = "cannot open weight manifest: " + path.str();
    }
    return false;
  }

  uint64_t next_page = 0;
  std::string line;
  while (std::getline(input, line)) {
    const size_t comment = line.find('#');
    if (comment != std::string::npos) {
      line = line.substr(0, comment);
    }
    std::istringstream stream(line);
    WeightBlock block;
    block.layer_id = std::numeric_limits<uint64_t>::max();
    block.page_begin = std::numeric_limits<uint64_t>::max();
    std::string token;
    std::map<std::string, std::string> fields;
    while (stream >> token) {
      const size_t colon = token.find(':');
      if (colon != std::string::npos) {
        fields[token.substr(0, colon)] = token.substr(colon + 1);
      } else {
        std::string value;
        if (stream >> value) {
          fields[token] = value;
        }
      }
    }
    if (fields.empty()) {
      continue;
    }

    std::map<std::string, std::string>::const_iterator layer_it =
        fields.find("layer");
    std::map<std::string, std::string>::const_iterator bytes_it =
        fields.find("bytes");
    if (layer_it == fields.end() || bytes_it == fields.end()) {
      if (error != nullptr) {
        *error = "manifest line requires layer and bytes: " + line;
      }
      return false;
    }
    block.layer_id = std::strtoull(layer_it->second.c_str(), nullptr, 10);
    if (!ParseByteSize(bytes_it->second, &block.bytes) || block.bytes == 0) {
      if (error != nullptr) {
        *error = "invalid bytes in manifest line: " + line;
      }
      return false;
    }

    std::map<std::string, std::string>::const_iterator it =
        fields.find("block");
    if (it != fields.end()) {
      block.block_id = std::strtoull(it->second.c_str(), nullptr, 10);
    } else {
      block.block_id = block_count_;
    }
    it = fields.find("expert");
    if (it != fields.end()) {
      block.expert_id = std::strtoll(it->second.c_str(), nullptr, 10);
    }
    it = fields.find("page_begin");
    if (it != fields.end()) {
      block.page_begin = std::strtoull(it->second.c_str(), nullptr, 10);
    } else {
      block.page_begin = next_page;
    }
    it = fields.find("byte_offset");
    if (it != fields.end()) {
      block.byte_offset = std::strtoull(it->second.c_str(), nullptr, 10);
    }
    // `tier` is optional and defaults to HBF. An unknown value is an error: a
    // typo must not silently put a host-resident block on the HBF calendar.
    it = fields.find("tier");
    if (it != fields.end()) {
      const std::string tier = LowerCopy(it->second);
      if (tier == "hbf") {
        block.tier = WeightTier::HBF;
      } else if (tier == "cpu") {
        block.tier = WeightTier::CPU;
      } else {
        if (error != nullptr) {
          *error = "unsupported tier '" + it->second + "' in manifest line: " +
                   line;
        }
        return false;
      }
    }
    block.num_pages = block.PageCount(page_bytes);
    next_page = block.page_begin + block.num_pages;
    layers_[block.layer_id].push_back(block);
    total_bytes_ += block.bytes;
    if (block.tier == WeightTier::CPU) {
      cpu_bytes_ += block.bytes;
      max_cpu_block_bytes_ = std::max(max_cpu_block_bytes_, block.bytes);
    } else {
      hbf_bytes_ += block.bytes;
      max_block_bytes_ = std::max(max_block_bytes_, block.bytes);
    }
    block_count_++;
  }
  return true;
}

bool WeightPlacement::HasLayer(uint64_t layer_id) const {
  return layers_.find(layer_id) != layers_.end();
}

const std::vector<WeightBlock>& WeightPlacement::BlocksFor(
    uint64_t layer_id) const {
  std::map<uint64_t, std::vector<WeightBlock> >::const_iterator it =
      layers_.find(layer_id);
  if (it == layers_.end()) {
    return kEmptyBlocks;
  }
  return it->second;
}

bool WeightPlacement::FindBlock(uint64_t layer_id, uint64_t block_id,
                                WeightBlock* out) const {
  if (out == nullptr) {
    return false;
  }
  const std::vector<WeightBlock>& blocks = BlocksFor(layer_id);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].block_id == block_id) {
      *out = blocks[i];
      return true;
    }
  }
  return false;
}

uint64_t WeightPlacement::BytesForLayer(uint64_t layer_id) const {
  const std::vector<WeightBlock>& blocks = BlocksFor(layer_id);
  uint64_t bytes = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    bytes += blocks[i].bytes;
  }
  return bytes;
}

uint64_t WeightPlacement::BytesForLayer(uint64_t layer_id,
                                        WeightTier tier) const {
  const std::vector<WeightBlock>& blocks = BlocksFor(layer_id);
  uint64_t bytes = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].tier == tier) {
      bytes += blocks[i].bytes;
    }
  }
  return bytes;
}

}  // namespace HBF
}  // namespace AstraSim
