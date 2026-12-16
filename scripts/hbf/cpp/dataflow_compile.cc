#include "dataflow_compile.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dataflow_replay_core.hpp"

namespace simai_hbf {

namespace {

static std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

static void split_line(const std::string& line, char delim,
                       std::vector<std::string>& out) {
  out.clear();
  size_t start = 0;
  size_t n = line.size();
  while (n > 0 && (line[n - 1] == '\r' || line[n - 1] == '\n')) --n;
  while (start <= n) {
    size_t pos = line.find(delim, start);
    if (pos == std::string::npos || pos >= n) {
      out.emplace_back(line.data() + start, n - start);
      break;
    }
    out.emplace_back(line.data() + start, pos - start);
    start = pos + 1;
  }
}

static int64_t parse_i64(const std::string& s) {
  return std::strtoll(s.c_str(), nullptr, 10);
}

static double parse_f64(const std::string& s) {
  return std::strtod(s.c_str(), nullptr);
}

struct OpKey {
  int32_t rank;
  int64_t step;
  int32_t op;
  bool operator<(const OpKey& o) const noexcept {
    if (rank != o.rank) return rank < o.rank;
    if (step != o.step) return step < o.step;
    return op < o.op;
  }
  bool operator==(const OpKey& o) const noexcept {
    return rank == o.rank && step == o.step && op == o.op;
  }
};

struct OpKeyHash {
  size_t operator()(const OpKey& k) const noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.rank)) << 32) ^
                 static_cast<uint32_t>(k.op);
    h ^= static_cast<uint64_t>(k.step) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    return static_cast<size_t>(h);
  }
};

struct TransferRow {
  OpKey key;
  std::string kind;
  int64_t start;
  int64_t end;
  int64_t bytes;
  std::string detail;
};

struct StagingRow {
  OpKey key;
  int64_t start;
  int64_t end;
  std::string detail;
};

struct PerOpEntry {
  int64_t comm_start;
  int64_t comm_end;
  uint32_t compute_idx;
  uint32_t post_idx;
  std::string group;
};

struct FlowKey {
  int64_t pass;
  int32_t op;
  int64_t flow_id;
  bool operator==(const FlowKey& o) const noexcept {
    return pass == o.pass && op == o.op && flow_id == o.flow_id;
  }
};

struct FlowKeyHash {
  size_t operator()(const FlowKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.flow_id) ^
                 (static_cast<uint64_t>(k.pass) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(k.op)) << 17);
    h ^= h >> 29;
    return static_cast<size_t>(h);
  }
};

struct NetPortKey {
  int32_t src;
  int32_t dst;
  int32_t port;
  bool operator==(const NetPortKey& o) const noexcept {
    return src == o.src && dst == o.dst && port == o.port;
  }
};

struct NetPortKeyHash {
  size_t operator()(const NetPortKey& k) const noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.src)) << 40) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(k.dst)) << 20) ^
                 static_cast<uint32_t>(k.port);
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= h >> 31;
    return static_cast<size_t>(h);
  }
};

struct IssueRow {
  int64_t tick_ns;
  int64_t bytes;
  int32_t algorithm;
  int32_t protocol;
  std::string kind;
  int32_t op;
  int64_t flow_id;
  std::string child_flow_ids;
};

static uint32_t add_event(CompiledPhase& out, const std::string& phase,
                          const std::string& prefix, int64_t origin,
                          const std::string& kind, int32_t rank, int64_t step,
                          int64_t start, int64_t end) {
  if (start < 0 || start > end) {
    throw ReplayValueError("invalid " + kind + " window");
  }
  uint32_t idx = static_cast<uint32_t>(out.events.size());
  out.events.emplace_back();
  auto& ev = out.events.back();
  ev.id = prefix + std::to_string(idx);
  ev.kind = kind;
  ev.rank = rank;
  ev.pass = step;
  ev.phase = phase;
  ev.release_ns = origin + start;
  ev.duration_ns = end - start;
  ev.start_bound = start;
  ev.end_bound = end;
  return idx;
}

static void link_event(CompiledPhase& out, int64_t parent_idx, uint32_t child_idx) {
  if (parent_idx < 0) return;
  uint32_t pid = static_cast<uint32_t>(parent_idx);
  int64_t ready = out.events[pid].end_bound;
  int64_t start = out.events[child_idx].start_bound;
  if (ready <= start) {
    auto& deps = out.events[child_idx].deps;
    int64_t lag = start - ready;
    for (auto& kv : deps) {
      if (kv.first == pid) {
        kv.second = lag;
        return;
      }
    }
    deps.emplace_back(pid, lag);
  }
}

static bool has_dep(const CompiledEvent& ev, uint32_t pid) {
  for (const auto& kv : ev.deps) {
    if (kv.first == pid) return true;
  }
  return false;
}

}  // namespace

CompiledPhase compile_phase_cpp(const std::string& directory,
                                const CompileMetaInput& meta,
                                int64_t origin) {
  CompiledPhase out;
  const std::string prefix = meta.phase + ":";

  std::map<OpKey, std::pair<int64_t, int64_t>> op_rows;
  std::unordered_map<OpKey, std::pair<int64_t, int64_t>, OpKeyHash> compute_rows;
  std::unordered_map<OpKey, std::tuple<int64_t, int64_t, std::string>, OpKeyHash> comm_rows;
  std::vector<TransferRow> transfers;
  std::vector<StagingRow> staging;
  std::map<std::pair<int32_t, int64_t>, int64_t> pass_ticks;
  std::map<std::pair<int32_t, std::string>, std::vector<std::pair<int64_t, OpKey>>> weight_uses;

  // 1. Read dataflow.tsv
  {
    std::ifstream in(directory + "/dataflow.tsv");
    if (!in.is_open()) {
      throw ReplayValueError("cannot open dataflow.tsv in " + directory);
    }
    std::string line;
    std::vector<std::string> cols;
    if (!std::getline(in, line)) {
      throw ReplayValueError("empty dataflow.tsv in " + directory);
    }
    split_line(line, '\t', cols);
    std::unordered_map<std::string, int> col_idx;
    for (size_t i = 0; i < cols.size(); ++i) col_idx[cols[i]] = static_cast<int>(i);
    int c_kind = col_idx["kind"];
    int c_rank = col_idx["rank"];
    int c_pass = col_idx["pass"];
    int c_op = col_idx["op"];
    int c_start = col_idx["tick_ns"];
    int c_end = col_idx["end_ns"];
    int c_bytes = col_idx["bytes"];
    int c_detail = col_idx["detail"];

    while (std::getline(in, line)) {
      if (line.empty()) continue;
      split_line(line, '\t', cols);
      if (cols.size() <= static_cast<size_t>(c_detail)) continue;
      const std::string& kind = cols[c_kind];
      int32_t rank = static_cast<int32_t>(parse_i64(cols[c_rank]));
      int64_t step = parse_i64(cols[c_pass]);
      int32_t op = static_cast<int32_t>(parse_i64(cols[c_op]));
      int64_t start = parse_i64(cols[c_start]);
      int64_t end = parse_i64(cols[c_end]);
      int64_t bytes = parse_i64(cols[c_bytes]);
      const std::string& detail = cols[c_detail];
      OpKey key{rank, step, op};

      if (kind == "op") {
        op_rows[key] = {start, end};
      } else if (kind == "compute") {
        compute_rows[key] = {start, end};
      } else if (kind == "comm") {
        comm_rows[key] = {start, end, detail};
      } else if (kind == "hbm" || kind == "weight_fetch") {
        transfers.push_back({key, kind, start, end, bytes, detail});
      } else if (kind == "storage_config" || kind == "hbm_config") {
        auto& target = (kind == "storage_config") ? out.storage[rank] : out.hbm_configs[rank];
        target.clear();
        size_t pos = 0;
        while (pos <= detail.size()) {
          size_t comma = detail.find(',', pos);
          std::string item = (comma == std::string::npos)
                                 ? detail.substr(pos)
                                 : detail.substr(pos, comma - pos);
          size_t eq = item.find('=');
          if (eq != std::string::npos) {
            target[item.substr(0, eq)] = item.substr(eq + 1);
          }
          if (comma == std::string::npos) break;
          pos = comma + 1;
        }
      } else if (kind == "staging") {
        staging.push_back({key, start, end, detail});
      } else if (kind == "weight_use") {
        weight_uses[{rank, detail}].emplace_back(end, key);
      } else if (kind == "pass") {
        pass_ticks[{rank, step}] = end;
      }
    }
  }

  if (op_rows.empty() || compute_rows.empty()) {
    throw ReplayValueError("no compute timeline in " + directory);
  }
  bool has_hbm = false;
  for (const auto& t : transfers) {
    if (t.kind == "hbm") {
      has_hbm = true;
      break;
    }
  }
  if (out.hbm_configs.empty() || !has_hbm) {
    throw ReplayValueError(
        "high-fidelity HBM events are required for DataFlow input: " + directory);
  }

  for (const auto& t : transfers) {
    if (t.kind != "hbm") continue;
    if (t.detail == "kv:write") {
      out.kv_write_by_rank[t.key.rank] += t.bytes;
    } else if ((t.detail == "kv:read" || t.detail == "kv:prefetch") &&
               t.key.step == 0) {
      // A lookahead KV read is the same bytes as the demand read it replaces,
      // so the initial-KV ledger must count both or the replay-side check sees
      // a short ledger as soon as prefetch is enabled.
      out.kv_init_read_by_rank[t.key.rank] += t.bytes;
    }
  }

  // 2. Build op/compute/wait backbone
  std::map<std::pair<int32_t, int32_t>, std::vector<PerOpEntry>> per_op;
  std::unordered_map<OpKey, std::tuple<uint32_t, uint32_t, uint32_t>, OpKeyHash> op_events;
  std::map<int32_t, int64_t> last_by_rank;
  std::map<int64_t, std::map<int32_t, uint32_t>> pass_ends;
  std::map<std::pair<int32_t, int64_t>, std::vector<uint32_t>> compute_starts;

  for (const auto& kv : op_rows) {
    const OpKey& key = kv.first;
    int64_t start = kv.second.first;
    int64_t end = kv.second.second;
    auto cit = compute_rows.find(key);
    if (cit == compute_rows.end()) {
      throw ReplayValueError("op has no compute record: " + directory);
    }
    int64_t comp_start = cit->second.first;
    int64_t comp_end = cit->second.second;
    uint32_t begin = add_event(out, meta.phase, prefix, origin, "wait",
                               key.rank, key.step, start, start);
    uint32_t compute = add_event(out, meta.phase, prefix, origin, "compute",
                                 key.rank, key.step, comp_start, comp_end);
    uint32_t post = add_event(out, meta.phase, prefix, origin, "wait",
                              key.rank, key.step, end, end);
    auto lit = last_by_rank.find(key.rank);
    if (lit != last_by_rank.end()) link_event(out, lit->second, begin);
    link_event(out, begin, compute);
    link_event(out, compute, post);
    last_by_rank[key.rank] = static_cast<int64_t>(post);
    pass_ends[key.step][key.rank] = post;
    op_events[key] = {begin, compute, post};
    compute_starts[{key.rank, comp_start}].push_back(compute);

    auto cmit = comm_rows.find(key);
    int64_t comm_start = comp_end;
    int64_t comm_end = end;
    std::string group = "none";
    if (cmit != comm_rows.end()) {
      comm_start = std::get<0>(cmit->second);
      comm_end = std::get<1>(cmit->second);
      group = std::get<2>(cmit->second);
    }
    per_op[{key.rank, key.op}].push_back({comm_start, comm_end, compute, post, group});
  }

  // 3. Transfers (HBM / HBF / CPU)
  std::stable_sort(transfers.begin(), transfers.end(),
                   [](const TransferRow& a, const TransferRow& b) {
                     return a.start < b.start;
                   });
  std::unordered_map<OpKey, std::vector<uint32_t>, OpKeyHash> transfer_events;
  for (const auto& t : transfers) {
    std::string direction;
    std::string resource;
    std::string kind;
    if (t.kind == "hbm") {
      direction = (t.detail.find("write") != std::string::npos) ? "write" : "read";
      resource = "hbm:" + std::to_string(t.key.rank);
      kind = "hbm_" + direction;
    } else {
      size_t colon = t.detail.find(':');
      std::string tier = to_lower(colon == std::string::npos ? t.detail : t.detail.substr(0, colon));
      if (tier != "hbf" && tier != "cpu") {
        throw ReplayValueError("unknown weight tier " + tier);
      }
      resource = tier + ":" + std::to_string(t.key.rank / meta.gpus_per_node);
      kind = tier;
    }
    auto oit = op_events.find(t.key);
    if (oit == op_events.end()) {
      std::string dlow = to_lower(t.detail);
      if (t.kind == "weight_fetch" || dlow.find("staging") != std::string::npos) {
        throw ReplayValueError("offload event lacks operator attribution in " + directory);
      }
      continue;
    }
    uint32_t begin = std::get<0>(oit->second);
    uint32_t compute = std::get<1>(oit->second);
    uint32_t post = std::get<2>(oit->second);
    double latency = 0.0;
    if (kind.rfind("hbm_", 0) == 0) {
      latency = parse_f64(out.hbm_configs[t.key.rank]["base_lat_" + direction + "_ns"]);
    } else if (kind == "cpu") {
      latency = parse_f64(out.storage[t.key.rank]["cpu_link_latency_ns"]);
    }
    uint32_t node = add_event(out, meta.phase, prefix, origin, kind,
                              t.key.rank, t.key.step, t.start, t.end);
    auto& ev = out.events[node];
    ev.has_bytes = true;
    ev.bytes = t.bytes;
    ev.has_fixed_latency = true;
    ev.fixed_latency_ns = std::min(latency, static_cast<double>(t.end - t.start));
    ev.resources.push_back(resource);
    ev.has_detail = true;
    ev.detail = t.detail;
    if (t.kind == "hbm") {
      ev.has_direction = true;
      ev.direction = direction;
    }
    if (t.kind == "weight_fetch") {
      size_t rcolon = t.detail.rfind(':');
      std::string base = (rcolon == std::string::npos) ? t.detail : t.detail.substr(0, rcolon);
      ev.has_merge_key = true;
      ev.merge_key = std::to_string(t.key.rank) + ":" + base;
    }
    link_event(out, begin, node);
    std::string dlow = to_lower(t.detail);
    if (kind == "hbm_write" && dlow.find("staging") == std::string::npos) {
      link_event(out, compute, node);
    }
    link_event(out, node, compute);
    link_event(out, node, post);
    transfer_events[t.key].push_back(node);
  }

  for (const auto& kv : transfer_events) {
    std::vector<uint32_t> loads, fills;
    for (uint32_t idx : kv.second) {
      const auto& ev = out.events[idx];
      if (ev.kind == "hbf" || ev.kind == "cpu") {
        loads.push_back(idx);
      } else if (ev.kind == "hbm_write" && ev.detail.find("staging") != std::string::npos) {
        fills.push_back(idx);
      }
    }
    for (uint32_t fill : fills) {
      for (uint32_t load : loads) {
        if (out.events[load].end_bound == out.events[fill].start_bound) {
          link_event(out, load, fill);
        }
      }
    }
  }

  // 4. Staging lifecycle
  for (const auto& s : staging) {
    std::string target_mk = std::to_string(s.key.rank) + ":" + s.detail;
    std::vector<uint32_t> candidates;
    auto tit = transfer_events.find(s.key);
    if (tit != transfer_events.end()) {
      for (uint32_t idx : tit->second) {
        const auto& ev = out.events[idx];
        if (ev.has_merge_key && ev.merge_key == target_mk && ev.start_bound == s.start) {
          candidates.push_back(idx);
        }
      }
    }
    if (candidates.size() != 1) {
      throw ReplayValueError("staging lifecycle is missing its transfer in " + directory);
    }
    uint32_t load = candidates[0];
    std::string slot_id = out.events[load].id;
    std::string resource = "staging:" + std::to_string(s.key.rank);
    uint32_t acquire = add_event(out, meta.phase, prefix, origin, "stage_acquire",
                                 s.key.rank, s.key.step, s.start, s.start);
    out.events[acquire].resources.push_back(resource);
    out.events[acquire].has_slot_key = true;
    out.events[acquire].slot_key = slot_id;
    out.events[acquire].has_share_key = true;
    out.events[acquire].share_key = s.detail;

    uint32_t release = add_event(out, meta.phase, prefix, origin, "stage_release",
                                 s.key.rank, s.key.step, s.end, s.end);
    out.events[release].resources.push_back(resource);
    out.events[release].has_slot_key = true;
    out.events[release].slot_key = slot_id;

    link_event(out, std::get<0>(op_events[s.key]), acquire);
    link_event(out, acquire, load);
    out.events[load].has_stage_resource = true;
    out.events[load].stage_resource = resource;
    out.events[load].has_slot_key = true;
    out.events[load].slot_key = slot_id;

    std::vector<uint32_t> fills;
    for (uint32_t idx : transfer_events[s.key]) {
      const auto& ev = out.events[idx];
      if (ev.kind == "hbm_write" && ev.detail.find("staging") != std::string::npos &&
          has_dep(ev, load)) {
        fills.push_back(idx);
      }
    }
    if (!fills.empty()) {
      for (uint32_t fill : fills) {
        out.events[fill].has_merge_key = true;
        out.events[fill].merge_key = out.events[load].merge_key;
        out.events[fill].has_stage_resource = true;
        out.events[fill].stage_resource = resource;
        out.events[fill].has_slot_key = true;
        out.events[fill].slot_key = slot_id;
        link_event(out, fill, release);
      }
    } else {
      link_event(out, load, release);
    }

    auto wuit = weight_uses.find({s.key.rank, s.detail});
    if (wuit != weight_uses.end()) {
      for (const auto& wu : wuit->second) {
        int64_t when = wu.first;
        if (when < s.start || when > s.end) continue;
        auto ctit = transfer_events.find(wu.second);
        if (ctit == transfer_events.end()) continue;
        for (uint32_t ev_idx : ctit->second) {
          if (out.events[ev_idx].kind == "hbm_read" &&
              out.events[ev_idx].end_bound == when) {
            for (uint32_t fill : fills) link_event(out, fill, ev_idx);
            link_event(out, ev_idx, release);
          }
        }
      }
    }
    auto csit = compute_starts.find({s.key.rank, s.end});
    if (csit != compute_starts.end()) {
      for (uint32_t comp : csit->second) link_event(out, release, comp);
    }
  }

  // 5. Read network.csv
  std::map<std::pair<int32_t, int32_t>, std::vector<int64_t>> deadlines;
  for (const auto& kv : per_op) {
    auto& d = deadlines[kv.first];
    d.reserve(kv.second.size());
    for (const auto& row : kv.second) d.push_back(row.comm_start);
  }

  std::unordered_map<FlowKey, std::vector<uint32_t>, FlowKeyHash> flow_nodes;
  std::vector<std::pair<uint32_t, FlowKey>> child_edges;
  int64_t flow_count = 0;

  {
    std::ifstream in(directory + "/network.csv");
    if (!in.is_open()) {
      throw ReplayValueError("cannot open network.csv in " + directory);
    }
    std::string line;
    std::vector<std::string> cols;
    if (!std::getline(in, line)) {
      throw ReplayValueError("empty network.csv in " + directory);
    }
    split_line(line, ',', cols);
    std::unordered_map<std::string, int> col_idx;
    for (size_t i = 0; i < cols.size(); ++i) col_idx[cols[i]] = static_cast<int>(i);
    int c_event = col_idx["event"];
    int c_tick = col_idx["tick_ns"];
    int c_src = col_idx["src"];
    int c_dst = col_idx["dst"];
    int c_port = col_idx["port"];
    int c_bytes = col_idx["bytes"];
    int c_flow_id = col_idx["flow_id"];
    int c_algo = col_idx["algorithm"];
    int c_proto = col_idx["protocol"];
    int c_launch = col_idx["launch_ns"];
    int c_kind = col_idx["kind"];
    int c_op = col_idx["op"];
    int c_wire = col_idx["wire_bytes"];
    int c_rtt = col_idx["rtt_ns"];
    int c_child = col_idx["child_flow_ids"];

    std::unordered_map<NetPortKey, IssueRow, NetPortKeyHash> issue_map;

    while (std::getline(in, line)) {
      if (line.empty()) continue;
      split_line(line, ',', cols);
      if (cols.size() <= static_cast<size_t>(c_child)) continue;
      const std::string& ev_type = cols[c_event];
      NetPortKey key{static_cast<int32_t>(parse_i64(cols[c_src])),
                     static_cast<int32_t>(parse_i64(cols[c_dst])),
                     static_cast<int32_t>(parse_i64(cols[c_port]))};
      if (ev_type == "issue") {
        issue_map[key] = IssueRow{
            parse_i64(cols[c_tick]),
            parse_i64(cols[c_bytes]),
            static_cast<int32_t>(parse_i64(cols[c_algo])),
            static_cast<int32_t>(parse_i64(cols[c_proto])),
            cols[c_kind],
            static_cast<int32_t>(parse_i64(cols[c_op])),
            parse_i64(cols[c_flow_id]),
            cols[c_child],
        };
      } else if (ev_type == "rx_complete") {
        auto it = issue_map.find(key);
        if (it == issue_map.end()) {
          throw ReplayValueError("rx_complete without matching issue in " + directory);
        }
        IssueRow first = std::move(it->second);
        issue_map.erase(it);

        ++flow_count;
        int64_t start = parse_i64(cols[c_launch]);
        int64_t end = parse_i64(cols[c_tick]);
        int64_t rtt = parse_i64(cols[c_rtt]);
        int64_t wire_bytes = parse_i64(cols[c_wire]);

        bool local = (key.src / meta.gpus_per_node) == (key.dst / meta.gpus_per_node);
        std::string domain = local ? "local" : "fabric";
        std::string group = (first.kind == "collective") ? "tp" : first.kind;
        if (group != "tp" && group != "ep") {
          throw ReplayValueError("unsupported network traffic type " + group);
        }

        uint32_t node = add_event(out, meta.phase, prefix, origin, "network",
                                  key.src, -1, start, end);
        auto& ev = out.events[node];
        ev.has_bytes = true;
        ev.bytes = wire_bytes ? wire_bytes : first.bytes;
        ev.has_payload_bytes = true;
        ev.payload_bytes = first.bytes;
        ev.has_fixed_latency = true;
        ev.fixed_latency_ns = static_cast<double>(std::min(rtt, end - start));
        ev.resources.push_back(domain + ":out:" + std::to_string(key.src));
        ev.resources.push_back(domain + ":in:" + std::to_string(key.dst));
        ev.has_peer = true;
        ev.peer = key.dst;
        ev.has_algorithm = true;
        ev.algorithm = first.algorithm;
        ev.has_protocol = true;
        ev.protocol = first.protocol;
        ev.has_group = true;
        ev.group = group;
        ev.has_launch_gap = true;
        ev.launch_gap_ns = std::max<int64_t>(0, start - first.tick_ns);

        int32_t ranks_pair[2] = {key.src, key.dst};
        for (int32_t rank : ranks_pair) {
          auto dit = deadlines.find({rank, first.op});
          if (dit != deadlines.end()) {
            const auto& dl = dit->second;
            auto pos = static_cast<int64_t>(
                std::upper_bound(dl.begin(), dl.end(), start) - dl.begin()) - 1;
            if (pos >= 0) {
              const auto& entry = per_op[{rank, first.op}][static_cast<size_t>(pos)];
              if (first.tick_ns <= entry.comm_end && entry.group == group) {
                link_event(out, entry.compute_idx, node);
                link_event(out, node, entry.post_idx);
                out.events[node].pass = out.events[entry.compute_idx].pass;
              }
            }
          }
        }
        if (group == "tp" && first.flow_id >= 0 && out.events[node].pass >= 0) {
          flow_nodes[{out.events[node].pass, first.op, first.flow_id}].push_back(node);
          if (!first.child_flow_ids.empty()) {
            size_t pos = 0;
            while (pos < first.child_flow_ids.size()) {
              size_t semi = first.child_flow_ids.find(';', pos);
              std::string tok = (semi == std::string::npos)
                                    ? first.child_flow_ids.substr(pos)
                                    : first.child_flow_ids.substr(pos, semi - pos);
              if (!tok.empty()) {
                child_edges.emplace_back(
                    node, FlowKey{out.events[node].pass, first.op, parse_i64(tok)});
              }
              if (semi == std::string::npos) break;
              pos = semi + 1;
            }
          }
        }
      }
    }
    if (!issue_map.empty()) {
      throw ReplayValueError(std::to_string(issue_map.size()) +
                             " unclosed network events: " + directory + "/network.csv");
    }
  }

  for (const auto& ce : child_edges) {
    auto it = flow_nodes.find(ce.second);
    if (it != flow_nodes.end()) {
      for (uint32_t child : it->second) link_event(out, ce.first, child);
    }
  }
  if (flow_count != meta.flows) {
    throw ReplayValueError("network trace/FCT mismatch in " + directory);
  }

  // 6. Tokens & terminal
  for (const auto& kv : pass_ends) {
    int64_t step = kv.first;
    const auto& rank_ends = kv.second;
    if (static_cast<int32_t>(rank_ends.size()) != meta.ranks) {
      throw ReplayValueError("missing rank in pass in " + directory);
    }
    int64_t tick = 0;
    for (const auto& re : rank_ends) {
      int64_t e = out.events[re.second].end_bound;
      auto ptit = pass_ticks.find({re.first, step});
      int64_t pt = (ptit != pass_ticks.end()) ? ptit->second : 0;
      tick = std::max(tick, std::max(e, pt));
    }
    if (meta.phase == "decode") {
      uint32_t token = add_event(out, meta.phase, prefix, origin, "token", -1, step, tick, tick);
      for (const auto& re : rank_ends) link_event(out, re.second, token);
    }
  }

  int64_t finish = meta.completion_ns;
  for (const auto& kv : last_by_rank) {
    if (out.events[static_cast<size_t>(kv.second)].end_bound > finish) {
      throw ReplayValueError("op ends after workload finish in " + directory);
    }
  }
  out.terminal_idx = add_event(out, meta.phase, prefix, origin,
                               meta.phase == "decode" ? "finish" : "wait",
                               -1, -1, finish, finish);
  for (const auto& kv : last_by_rank) {
    link_event(out, kv.second, out.terminal_idx);
  }
  if (static_cast<int32_t>(pass_ends.size()) != meta.passes ||
      static_cast<int32_t>(last_by_rank.size()) != meta.ranks) {
    throw ReplayValueError("missing pass or rank in " + directory);
  }
  return out;
}

}  // namespace simai_hbf
