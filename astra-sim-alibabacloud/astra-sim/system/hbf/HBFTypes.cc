#include "astra-sim/system/hbf/HBFTypes.hh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace AstraSim {
namespace HBF {

const char* const kModelVersion = "spec-v1.1-stack";

namespace {

std::string Trim(const std::string& input) {
  size_t begin = 0;
  while (begin < input.size() &&
         std::isspace(static_cast<unsigned char>(input[begin]))) {
    begin++;
  }
  size_t end = input.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(input[end - 1]))) {
    end--;
  }
  return input.substr(begin, end - begin);
}

std::string Lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return value;
}

bool ParseDouble(const std::string& value, double* result) {
  char* end = nullptr;
  errno = 0;
  double parsed = std::strtod(value.c_str(), &end);
  if (errno != 0 || end == value.c_str() || *end != '\0' || parsed < 0) {
    return false;
  }
  *result = parsed;
  return true;
}

bool ParseUint64(const std::string& value, uint64_t* result) {
  char* end = nullptr;
  errno = 0;
  unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
  if (errno != 0 || end == value.c_str() || *end != '\0') {
    return false;
  }
  *result = static_cast<uint64_t>(parsed);
  return true;
}

bool ParseMocsEncoding(const std::string& value, uint32_t* commands) {
  char* end = nullptr;
  errno = 0;
  unsigned long long encoding = std::strtoull(value.c_str(), &end, 0);
  if (errno != 0 || end == value.c_str() || *end != '\0') {
    return false;
  }
  switch (encoding) {
    case 0x0:
      *commands = 1;
      return true;
    case 0x7:
      *commands = 256;
      return true;
    case 0x8:
      *commands = 512;
      return true;
    case 0x9:
      *commands = 1024;
      return true;
    case 0xA:
      *commands = 2048;
      return true;
    case 0xB:
      *commands = 4096;
      return true;
    case 0xC:
      *commands = 8192;
      return true;
    case 0xD:
      *commands = 16384;
      return true;
    default:
      return false;
  }
}

std::string RemovedKeyHint(const std::string& key) {
  if (key == "read_bandwidth_bytes_per_ns") {
    return "use host_interface_read_bandwidth_Bps (bytes/second)";
  }
  if (key == "read_latency_ns" || key == "read_latency_us" ||
      key == "media_read_page_latency_ns") {
    return "use nand_sense_service_time_us";
  }
  if (key == "channels_per_node") {
    return "use host_channels";
  }
  if (key == "page_bytes" || key == "media_read_page_bytes") {
    return "use page_size_bytes";
  }
  if (key == "capacity_per_node" || key == "capacity_per_node_bytes") {
    return "use capacity_per_stack_bytes";
  }
  if (key == "page_buffers_per_bank") {
    return "use cache_buffers_per_bank";
  }
  if (key == "mocs_credits") {
    return "use max_outstanding_commands (unbounded or a positive integer) "
           "or mocs_selected_encoding";
  }
  if (key == "link_bandwidth_bytes_per_ns_per_gpu") {
    return "use gpu_to_hbf_link_bandwidth_Bps (bytes/second)";
  }
  if (key == "write_bandwidth_bytes_per_ns") {
    return "use write_bandwidth_Bps (bytes/second)";
  }
  return "";
}

double MicrosecondsToNanoseconds(double us) {
  return us * 1000.0;
}

}  // namespace

uint64_t HBFParams::NandSenseServiceNs() const {
  return static_cast<uint64_t>(
      std::llround(MicrosecondsToNanoseconds(nand_sense_service_time_us)));
}

uint64_t HBFParams::SameBankSenseIntervalNs() const {
  if (same_bank_sense_interval_us <= 0.0) {
    return NandSenseServiceNs();
  }
  return static_cast<uint64_t>(
      std::llround(MicrosecondsToNanoseconds(same_bank_sense_interval_us)));
}

double HBFParams::HostInterfaceBytesPerNs() const {
  return host_interface_read_bandwidth_Bps / 1e9;
}

double HBFParams::HostChannelBytesPerNs() const {
  return host_channel_read_bandwidth_Bps / 1e9;
}

double HBFParams::InternalFillBytesPerNs() const {
  return internal_fill_bandwidth_Bps / 1e9;
}

double HBFParams::GpuLinkBytesPerNs() const {
  return gpu_to_hbf_link_bandwidth_Bps / 1e9;
}

double HBFParams::WriteBytesPerNs() const {
  return write_bandwidth_Bps / 1e9;
}

uint64_t HBFParams::CapacityPerNodeBytes() const {
  if (stacks_per_node == 0) {
    return 0;
  }
  if (capacity_per_stack_bytes >
      std::numeric_limits<uint64_t>::max() / stacks_per_node) {
    return std::numeric_limits<uint64_t>::max();
  }
  return capacity_per_stack_bytes * stacks_per_node;
}

uint32_t HBFParams::ChannelsPerStack() const {
  if (channels_per_stack > 0) {
    return channels_per_stack;
  }
  if (stacks_per_node == 0) {
    return host_channels;
  }
  return host_channels / stacks_per_node;
}

uint32_t HBFParams::OutstandingLimit() const {
  if (max_outstanding_commands > 0) {
    return max_outstanding_commands;
  }
  if (mocs_selected_commands > 0) {
    return mocs_selected_commands;
  }
  return mocs_supported_commands;
}

uint64_t HBFParams::NandPeakBandwidthBps() const {
  const uint64_t interval_ns = SameBankSenseIntervalNs();
  if (interval_ns == 0 || host_channels == 0 || banks_per_channel == 0) {
    return 0;
  }
  const uint64_t parallel =
      static_cast<uint64_t>(host_channels) * banks_per_channel;
  const double bytes_per_ns =
      static_cast<double>(parallel * page_size_bytes) /
      static_cast<double>(interval_ns);
  return static_cast<uint64_t>(std::llround(bytes_per_ns * 1e9));
}

std::string MemoryModeName(MemoryMode mode) {
  switch (mode) {
    case MemoryMode::HBM_ONLY:
      return "HBM_ONLY";
    case MemoryMode::HBF_ONLY:
      return "HBF_ONLY";
    case MemoryMode::HBM_HBF_HYBRID:
      return "HBM_HBF_HYBRID";
    default:
      return "DISABLED";
  }
}

bool ParseMemoryMode(const std::string& value, MemoryMode* mode) {
  const std::string normalized = Lower(Trim(value));
  if (normalized == "hbm_only" || normalized == "hbm-only") {
    *mode = MemoryMode::HBM_ONLY;
  } else if (normalized == "hbf_only" || normalized == "hbf-only") {
    *mode = MemoryMode::HBF_ONLY;
  } else if (
      normalized == "hbm_hbf_hybrid" || normalized == "hbm-hbf-hybrid" ||
      normalized == "hybrid") {
    *mode = MemoryMode::HBM_HBF_HYBRID;
  } else if (normalized == "disabled" || normalized == "off") {
    *mode = MemoryMode::DISABLED;
  } else {
    return false;
  }
  return true;
}

bool ParseByteSize(const std::string& value, uint64_t* bytes) {
  const std::string text = Trim(value);
  if (text.empty()) {
    return false;
  }
  size_t suffix_begin = text.size();
  while (suffix_begin > 0 &&
         (std::isalpha(static_cast<unsigned char>(text[suffix_begin - 1])) ||
          text[suffix_begin - 1] == ' ')) {
    suffix_begin--;
  }
  const std::string number = Trim(text.substr(0, suffix_begin));
  const std::string suffix = Lower(Trim(text.substr(suffix_begin)));

  double multiplier = 1.0;
  if (suffix.empty() || suffix == "b" || suffix == "byte" ||
      suffix == "bytes") {
    multiplier = 1.0;
  } else if (suffix == "kb") {
    multiplier = 1e3;
  } else if (suffix == "kib") {
    multiplier = 1024.0;
  } else if (suffix == "mb") {
    multiplier = 1e6;
  } else if (suffix == "mib") {
    multiplier = 1024.0 * 1024.0;
  } else if (suffix == "gb") {
    multiplier = 1e9;
  } else if (suffix == "gib") {
    multiplier = 1024.0 * 1024.0 * 1024.0;
  } else if (suffix == "tb") {
    multiplier = 1e12;
  } else if (suffix == "tib") {
    multiplier = 1024.0 * 1024.0 * 1024.0 * 1024.0;
  } else {
    return false;
  }

  double parsed = 0.0;
  if (!ParseDouble(number, &parsed)) {
    return false;
  }
  const double result = parsed * multiplier;
  if (result < 0.0 ||
      result > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return false;
  }
  *bytes = static_cast<uint64_t>(std::llround(result));
  return true;
}

bool ParseBandwidth(const std::string& value, double* bytes_per_second) {
  std::string text = Trim(value);
  if (text.empty()) {
    return false;
  }
  const std::string lowered = Lower(text);
  if (lowered.size() >= 2 &&
      lowered.compare(lowered.size() - 2, 2, "/s") == 0) {
    text = Trim(text.substr(0, text.size() - 2));
  }
  uint64_t bytes = 0;
  if (!ParseByteSize(text, &bytes)) {
    return false;
  }
  *bytes_per_second = static_cast<double>(bytes);
  return true;
}

bool LoadHBFParams(const std::string& path, HBFParams* params,
                   std::vector<std::string>* warnings, std::string* error) {
  if (params == nullptr) {
    if (error != nullptr) {
      *error = "HBF params output pointer is null";
    }
    return false;
  }
  std::ifstream input(path.c_str());
  if (!input.good()) {
    if (error != nullptr) {
      *error = "cannot open HBF config: " + path;
    }
    return false;
  }

  bool seen_cache_buffer_size = false;
  bool seen_host_channel_bandwidth = false;
  bool seen_host_interface_bandwidth = false;
  bool seen_mocs_supported = false;
  bool seen_mocs_selected = false;
  bool seen_max_outstanding = false;

  std::string line;
  uint64_t line_number = 0;
  while (std::getline(input, line)) {
    line_number++;
    const size_t comment = line.find('#');
    if (comment != std::string::npos) {
      line = line.substr(0, comment);
    }
    line = Trim(line);
    if (line.empty()) {
      continue;
    }

    std::string key;
    std::string value;
    const size_t colon = line.find(':');
    const size_t equals = line.find('=');
    size_t separator = std::string::npos;
    if (equals != std::string::npos &&
        (colon == std::string::npos || equals < colon)) {
      separator = equals;
    } else {
      separator = colon;
    }
    if (separator != std::string::npos) {
      key = Trim(line.substr(0, separator));
      value = Trim(line.substr(separator + 1));
    } else {
      std::istringstream stream(line);
      stream >> key >> value;
    }
    if (key.empty() || value.empty()) {
      continue;
    }
    const std::string normalized = Lower(key);
    const std::string location = " at line " + std::to_string(line_number);
    double double_value = 0.0;
    uint64_t uint_value = 0;

    if (normalized == "mode" || normalized == "memory_mode") {
      if (!ParseMemoryMode(value, &params->mode)) {
        const std::string requested = Lower(Trim(value));
        if (requested == "hbf_backed" || requested == "hbf-backed") {
          *error = "memory mode HBF_BACKED was renamed to HBF_ONLY" + location;
        } else {
          *error = "invalid memory mode" + location;
        }
        return false;
      }
    } else if (normalized == "stacks_per_node") {
      if (!ParseUint64(value, &uint_value)) {
        *error = "invalid stacks_per_node" + location;
        return false;
      }
      params->stacks_per_node = static_cast<uint32_t>(uint_value);
    } else if (normalized == "channels_per_stack") {
      if (!ParseUint64(value, &uint_value) || uint_value == 0) {
        *error = "invalid channels_per_stack" + location;
        return false;
      }
      params->channels_per_stack = static_cast<uint32_t>(uint_value);
    } else if (normalized == "capacity_per_stack_bytes") {
      if (!ParseByteSize(value, &params->capacity_per_stack_bytes)) {
        *error = "invalid capacity_per_stack_bytes" + location;
        return false;
      }
    } else if (normalized == "speed_grade") {
      if (!ParseUint64(value, &uint_value)) {
        *error = "invalid speed_grade" + location;
        return false;
      }
      params->speed_grade = static_cast<uint32_t>(uint_value);
    } else if (normalized == "host_channels") {
      if (!ParseUint64(value, &uint_value) || uint_value == 0) {
        *error = "invalid host_channels" + location;
        return false;
      }
      params->host_channels = static_cast<uint32_t>(uint_value);
    } else if (normalized == "host_channel_read_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid host_channel_read_bandwidth_Bps" + location;
        return false;
      }
      params->host_channel_read_bandwidth_Bps = double_value;
      seen_host_channel_bandwidth = true;
    } else if (normalized == "host_interface_read_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid host_interface_read_bandwidth_Bps" + location;
        return false;
      }
      params->host_interface_read_bandwidth_Bps = double_value;
      seen_host_interface_bandwidth = true;
    } else if (normalized == "page_size_bytes") {
      if (!ParseByteSize(value, &params->page_size_bytes) ||
          params->page_size_bytes == 0) {
        *error = "invalid page_size_bytes" + location;
        return false;
      }
    } else if (normalized == "banks_per_channel") {
      if (!ParseUint64(value, &uint_value) || uint_value == 0) {
        *error = "invalid banks_per_channel" + location;
        return false;
      }
      params->banks_per_channel = static_cast<uint32_t>(uint_value);
    } else if (normalized == "nand_sense_service_time_us") {
      if (!ParseDouble(value, &double_value) || double_value <= 0.0) {
        *error = "invalid nand_sense_service_time_us" + location;
        return false;
      }
      params->nand_sense_service_time_us = double_value;
    } else if (normalized == "same_bank_sense_interval_us") {
      if (!ParseDouble(value, &double_value) || double_value <= 0.0) {
        *error = "invalid same_bank_sense_interval_us" + location;
        return false;
      }
      params->same_bank_sense_interval_us = double_value;
    } else if (normalized == "cache_buffers_per_bank") {
      if (!ParseUint64(value, &uint_value) || uint_value == 0) {
        *error = "invalid cache_buffers_per_bank" + location;
        return false;
      }
      params->cache_buffers_per_bank = static_cast<uint32_t>(uint_value);
    } else if (normalized == "cache_buffer_size_bytes") {
      if (!ParseByteSize(value, &params->cache_buffer_size_bytes) ||
          params->cache_buffer_size_bytes == 0) {
        *error = "invalid cache_buffer_size_bytes" + location;
        return false;
      }
      seen_cache_buffer_size = true;
    } else if (normalized == "cache_hit_latency_ns") {
      if (!ParseUint64(value, &params->cache_hit_latency_ns)) {
        *error = "invalid cache_hit_latency_ns" + location;
        return false;
      }
    } else if (normalized == "cache_replacement_policy") {
      params->cache_replacement_policy = Lower(Trim(value));
    } else if (normalized == "mocs_supported_encoding") {
      if (!ParseMocsEncoding(value, &params->mocs_supported_commands)) {
        *error = "invalid mocs_supported_encoding" + location +
                 " (expected 0x0, 0x7..0xD)";
        return false;
      }
      seen_mocs_supported = true;
    } else if (normalized == "mocs_selected_encoding") {
      if (!ParseMocsEncoding(value, &params->mocs_selected_commands)) {
        *error = "invalid mocs_selected_encoding" + location +
                 " (expected 0x0, 0x7..0xD)";
        return false;
      }
      seen_mocs_selected = true;
    } else if (normalized == "max_outstanding_commands") {
      const std::string normalized_value = Lower(Trim(value));
      if (normalized_value == "unbounded" || normalized_value == "disabled" ||
          normalized_value == "none") {
        params->max_outstanding_commands = 0;
      } else {
        if (!ParseUint64(value, &uint_value) || uint_value == 0) {
          *error = "invalid max_outstanding_commands" + location +
                   " (use a positive integer or unbounded)";
          return false;
        }
        params->max_outstanding_commands = static_cast<uint32_t>(uint_value);
      }
      seen_max_outstanding = true;
    } else if (normalized == "internal_fill_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid internal_fill_bandwidth_Bps" + location;
        return false;
      }
      params->internal_fill_bandwidth_Bps = double_value;
    } else if (normalized == "gpu_to_hbf_link_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid gpu_to_hbf_link_bandwidth_Bps" + location;
        return false;
      }
      params->gpu_to_hbf_link_bandwidth_Bps = double_value;
    } else if (normalized == "write_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid write_bandwidth_Bps" + location;
        return false;
      }
      params->write_bandwidth_Bps = double_value;
    } else if (normalized == "write_latency_ns") {
      if (!ParseUint64(value, &params->write_latency_ns)) {
        *error = "invalid write_latency_ns" + location;
        return false;
      }
    } else if (normalized == "hbm_cache_capacity_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->hbm_cache_capacity_bytes_per_gpu)) {
        *error = "invalid hbm_cache_capacity_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "staging_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->staging_bytes_per_gpu)) {
        *error = "invalid staging_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "hbm_capacity_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->hbm_capacity_bytes_per_gpu)) {
        *error = "invalid hbm_capacity_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "reserve_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->reserve_bytes_per_gpu)) {
        *error = "invalid reserve_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "hbm_resident_weight_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->hbm_resident_weight_bytes_per_gpu)) {
        *error = "invalid hbm_resident_weight_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "kv_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->kv_bytes_per_gpu)) {
        *error = "invalid kv_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "activation_bytes_per_gpu") {
      if (!ParseByteSize(value, &params->activation_bytes_per_gpu)) {
        *error = "invalid activation_bytes_per_gpu" + location;
        return false;
      }
    } else if (normalized == "weight_manifest_dir") {
      params->weight_manifest_dir = value;
    } else if (normalized == "stats_csv") {
      params->stats_csv = value;
    } else if (normalized == "cpu_tier_capacity_bytes_per_node") {
      // `unlimited` mirrors `max_outstanding_commands unbounded`: the overflow
      // study cares about the link and DRAM bandwidth, so the capacity limit is
      // opt-in rather than a modelling default.
      const std::string lowered = Lower(value);
      if (lowered == "unlimited" || lowered == "unbounded") {
        params->cpu_tier_capacity_bytes_per_node =
            std::numeric_limits<uint64_t>::max();
      } else if (!ParseByteSize(value,
                                &params->cpu_tier_capacity_bytes_per_node)) {
        *error = "invalid cpu_tier_capacity_bytes_per_node" + location;
        return false;
      }
    } else if (normalized == "cpu_tier_read_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid cpu_tier_read_bandwidth_Bps" + location;
        return false;
      }
      params->cpu_tier_read_bandwidth_Bps = double_value;
    } else if (normalized == "cpu_link_read_bandwidth_bps") {
      if (!ParseBandwidth(value, &double_value)) {
        *error = "invalid cpu_link_read_bandwidth_Bps" + location;
        return false;
      }
      params->cpu_link_read_bandwidth_Bps = double_value;
    } else if (normalized == "cpu_link_latency_ns") {
      if (!ParseUint64(value, &uint_value)) {
        *error = "invalid cpu_link_latency_ns" + location;
        return false;
      }
      params->cpu_link_latency_ns = uint_value;
    } else if (normalized == "cpu_overflow_policy") {
      if (value != "hbf_first") {
        *error = "cpu_overflow_policy only supports 'hbf_first', got '" +
                 value + "'" + location;
        return false;
      }
      params->cpu_overflow_policy = value;
    } else if (normalized == "cpu_tier_stats_csv") {
      params->cpu_tier_stats_csv = value;
    } else {
      const std::string hint = RemovedKeyHint(normalized);
      *error = "unknown HBF config key '" + key + "'" + location;
      if (!hint.empty()) {
        *error += "; " + hint;
      }
      return false;
    }
  }

  if (!seen_cache_buffer_size) {
    params->cache_buffer_size_bytes = params->page_size_bytes;
  }
  if (params->same_bank_sense_interval_us <= 0.0) {
    params->same_bank_sense_interval_us = params->nand_sense_service_time_us;
  }
  if (params->host_interface_read_bandwidth_Bps <= 0.0 &&
      params->host_channel_read_bandwidth_Bps > 0.0) {
    params->host_interface_read_bandwidth_Bps =
        params->host_channel_read_bandwidth_Bps * params->host_channels;
  }
  if (params->host_channel_read_bandwidth_Bps <= 0.0 &&
      params->host_interface_read_bandwidth_Bps > 0.0 &&
      params->host_channels > 0) {
    params->host_channel_read_bandwidth_Bps =
        params->host_interface_read_bandwidth_Bps / params->host_channels;
  }

  if (seen_mocs_selected && !seen_mocs_supported) {
    params->mocs_supported_commands = params->mocs_selected_commands;
  }
  if (seen_max_outstanding &&
      (seen_mocs_selected || seen_mocs_supported) &&
      params->max_outstanding_commands > 0) {
    if (error != nullptr) {
      *error =
          "max_outstanding_commands cannot be combined with MOCS encodings";
    }
    return false;
  }
  params->mocs_mode = params->OutstandingLimit() > 0 ? MocsMode::LIMITED
                                                     : MocsMode::UNBOUNDED;

  // The CPU overflow tier needs all three numbers at once: without a media
  // bandwidth or a link bandwidth the "spill" would be free, which is exactly
  // the modelling error this tier exists to remove. A partially configured
  // block is a config error rather than a silent disable.
  if (!params->CpuTierConfigured()) {
    const bool any_cpu_key =
        params->cpu_tier_capacity_bytes_per_node > 0 ||
        params->cpu_tier_read_bandwidth_Bps > 0.0 ||
        params->cpu_link_read_bandwidth_Bps > 0.0 ||
        params->cpu_link_latency_ns > 0;
    if (any_cpu_key) {
      if (error != nullptr) {
        *error =
            "cpu tier needs cpu_tier_capacity_bytes_per_node > 0, "
            "cpu_tier_read_bandwidth_Bps > 0 and "
            "cpu_link_read_bandwidth_Bps > 0 together";
      }
      return false;
    }
  }

  if (params->mode == MemoryMode::DISABLED) {
    return true;
  }
  // HBM_ONLY performs no HBF reads; a zero-stack declaration is normalized to
  // one inert device so channel/bank statistics stay well defined.
  if (params->stacks_per_node == 0 && params->mode == MemoryMode::HBM_ONLY) {
    params->stacks_per_node = 1;
  }

  const uint64_t node_capacity = params->CapacityPerNodeBytes();
  if (node_capacity == 0) {
    if (error != nullptr) {
      *error = "HBF config requires capacity_per_stack_bytes > 0";
    }
    return false;
  }
  if (params->stacks_per_node == 0) {
    if (error != nullptr) {
      *error =
          "stacks_per_node must be >= 1 unless mode is HBM_ONLY";
    }
    return false;
  }
  if (params->host_channels % params->stacks_per_node != 0) {
    if (error != nullptr) {
      std::ostringstream message;
      message << "host_channels (" << params->host_channels
              << ") must be divisible by stacks_per_node ("
              << params->stacks_per_node << ")";
      *error = message.str();
    }
    return false;
  }
  const uint32_t channels_per_stack = params->ChannelsPerStack();
  if (channels_per_stack * params->stacks_per_node != params->host_channels) {
    if (error != nullptr) {
      std::ostringstream message;
      message << "channels_per_stack (" << channels_per_stack
              << ") x stacks_per_node (" << params->stacks_per_node
              << ") disagrees with host_channels (" << params->host_channels
              << ")";
      *error = message.str();
    }
    return false;
  }
  if (params->speed_grade < 1 || params->speed_grade > 3) {
    if (error != nullptr) {
      *error = "speed_grade must be 1, 2 or 3";
    }
    return false;
  }
  if (params->host_channels == 0 || params->banks_per_channel == 0) {
    if (error != nullptr) {
      *error = "HBF config requires positive channel and bank counts";
    }
    return false;
  }
  if (params->host_interface_read_bandwidth_Bps <= 0.0 ||
      params->host_channel_read_bandwidth_Bps <= 0.0) {
    if (error != nullptr) {
      *error = "HBF config requires positive host interface bandwidth";
    }
    return false;
  }
  const double interface_from_channels =
      params->host_channel_read_bandwidth_Bps * params->host_channels;
  const double tolerance =
      std::max(1.0, interface_from_channels * 1e-6);
  if (std::fabs(interface_from_channels -
                params->host_interface_read_bandwidth_Bps) > tolerance) {
    if (error != nullptr) {
      std::ostringstream message;
      message << "host_channel_read_bandwidth_Bps x host_channels ("
              << interface_from_channels
              << " B/s) disagrees with host_interface_read_bandwidth_Bps ("
              << params->host_interface_read_bandwidth_Bps << " B/s)";
      *error = message.str();
    }
    return false;
  }
  if (params->page_size_bytes == 0 || params->page_size_bytes % 64 != 0) {
    if (error != nullptr) {
      *error = "page_size_bytes must be a positive multiple of 64";
    }
    return false;
  }
  if (params->cache_buffer_size_bytes != params->page_size_bytes) {
    if (error != nullptr) {
      *error =
          "cache_buffer_size_bytes must equal page_size_bytes in this model";
    }
    return false;
  }
  if (params->stacks_per_node > 1 &&
      params->capacity_per_stack_bytes % params->page_size_bytes != 0) {
    if (error != nullptr) {
      *error =
          "capacity_per_stack_bytes must be a multiple of page_size_bytes "
          "when stacks_per_node > 1";
    }
    return false;
  }
  if (params->nand_sense_service_time_us <= 0.0) {
    if (error != nullptr) {
      *error = "HBF config requires nand_sense_service_time_us > 0";
    }
    return false;
  }
  if (params->SameBankSenseIntervalNs() < params->NandSenseServiceNs()) {
    if (error != nullptr) {
      *error =
          "same_bank_sense_interval_us must be >= nand_sense_service_time_us";
    }
    return false;
  }
  if (params->cache_replacement_policy != "lru") {
    if (error != nullptr) {
      *error = "cache_replacement_policy only supports 'lru'";
    }
    return false;
  }
  if (params->cache_buffers_per_bank < 1) {
    if (error != nullptr) {
      *error = "cache_buffers_per_bank must be >= 1";
    }
    return false;
  }
  if (params->mocs_mode == MocsMode::LIMITED &&
      params->mocs_selected_commands > 0 &&
      params->mocs_supported_commands > 0 &&
      params->mocs_selected_commands > params->mocs_supported_commands) {
    if (error != nullptr) {
      *error = "mocs_selected_encoding exceeds mocs_supported_encoding";
    }
    return false;
  }
  if (params->write_bandwidth_Bps <= 0.0) {
    if (error != nullptr) {
      *error = "write_bandwidth_Bps must be positive";
    }
    return false;
  }

  if (warnings != nullptr) {
    static const uint32_t kGradeChannels[4] = {0, 8, 16, 16};
    static const double kGradeChannelBps[4] = {0.0, 48e9, 96e9, 192e9};
    const uint32_t grade = params->speed_grade;
    if (grade >= 1 && grade <= 3) {
      const uint32_t grade_channels = params->ChannelsPerStack();
      if (grade_channels != kGradeChannels[grade]) {
        std::ostringstream message;
        message << "speed_grade " << grade << " expects "
                << kGradeChannels[grade] << " channels per stack, config has "
                << grade_channels;
        warnings->push_back(message.str());
      }
      const double expected_channel = kGradeChannelBps[grade];
      if (std::fabs(params->host_channel_read_bandwidth_Bps -
                    expected_channel) >
          std::max(1.0, expected_channel * 1e-6)) {
        std::ostringstream message;
        message << "speed_grade " << grade << " reference channel bandwidth is "
                << expected_channel << " B/s, config has "
                << params->host_channel_read_bandwidth_Bps;
        warnings->push_back(message.str());
      }
    }
    if (params->capacity_per_stack_bytes > (512ULL << 30)) {
      std::ostringstream message;
      message << "capacity_per_stack_bytes "
              << params->capacity_per_stack_bytes
              << " exceeds the OCP 512 GiB reference cube; treat it as "
                 "SCALED_MULTI_DEVICE_EQUIVALENT";
      warnings->push_back(message.str());
    }
    const uint64_t nand_peak = params->NandPeakBandwidthBps();
    if (nand_peak > 0 &&
        params->host_interface_read_bandwidth_Bps >
            static_cast<double>(nand_peak)) {
      std::ostringstream message;
      message << "nand_sense_peak=" << (nand_peak / 1e9)
              << " GB/s binds below host_interface_read_bandwidth="
              << (params->host_interface_read_bandwidth_Bps / 1e9) << " GB/s";
      warnings->push_back(message.str());
    }
    if (params->LinkModeled() && params->gpus_per_node > 0) {
      const double partitioned =
          params->gpu_to_hbf_link_bandwidth_Bps * params->gpus_per_node;
      if (std::fabs(partitioned - params->host_interface_read_bandwidth_Bps) <=
          params->host_interface_read_bandwidth_Bps * 0.05) {
        warnings->push_back(
            "gpu_to_hbf_link_bandwidth_Bps x gpus_per_node approximates "
            "host_interface_read_bandwidth_Bps; this is the same physical "
            "link counted twice (spec 5.1)");
      }
    }
  }
  return true;
}

HbmLedger ComputeHbmLedger(const HBFParams& params) {
  HbmLedger ledger;
  if (!params.LedgerConfigured()) {
    return ledger;
  }
  ledger.configured = true;
  ledger.capacity_bytes = params.hbm_capacity_bytes_per_gpu;
  ledger.reserve_bytes = params.reserve_bytes_per_gpu;
  ledger.budget_bytes = ledger.capacity_bytes - ledger.reserve_bytes;
  ledger.weight_bytes = params.hbm_resident_weight_bytes_per_gpu;
  ledger.kv_bytes = params.kv_bytes_per_gpu;
  ledger.staging_bytes = params.staging_bytes_per_gpu;
  ledger.activation_bytes = params.activation_bytes_per_gpu;
  ledger.resident_bytes = ledger.weight_bytes + ledger.kv_bytes +
                          ledger.staging_bytes + ledger.activation_bytes;
  // Signed on purpose: the whole point of the ledger is to show a negative
  // headroom instead of hiding it behind an unsigned clamp.
  ledger.headroom_bytes = static_cast<int64_t>(ledger.budget_bytes) -
                          static_cast<int64_t>(ledger.resident_bytes);
  ledger.utilization = ledger.budget_bytes > 0
                           ? static_cast<double>(ledger.resident_bytes) /
                                 static_cast<double>(ledger.budget_bytes)
                           : 0.0;
  ledger.over_budget = ledger.resident_bytes > ledger.budget_bytes;
  // The 10% tight band mirrors TIGHT_HEADROOM_FRACTION in capacity_ledger.py.
  ledger.tight = !ledger.over_budget &&
                 ledger.headroom_bytes * 10 <
                     static_cast<int64_t>(ledger.budget_bytes);
  return ledger;
}

}  // namespace HBF
}  // namespace AstraSim