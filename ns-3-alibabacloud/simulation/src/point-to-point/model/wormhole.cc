#include "wormhole.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#include <ns3/data-rate.h>
#include <ns3/node-list.h>
#include <ns3/simulator.h>

#include "nvswitch-node.h"
#include "rdma-driver.h"
#include "switch-node.h"
#include "rdma-hw.h"
#include "rdma-queue-pair.h"

namespace ns3 {
namespace wormhole {
namespace {

Config BuildConfig() {
  Config c;
  // On by default: the steady-state fast-forward pays for itself on any
  // workload with >= 16 MiB flows and is bit-identical when nothing qualifies.
  // Set SIMAI_WORMHOLE=0 to restore the pure packet-level behaviour.
  c.enable = true;
  c.theta = 0.02;
  c.sample_interval_ns = 5000;
  c.sample_min_bytes = 4ull << 20;
  c.window_samples = 1;
  c.min_window_ns = 20000;
  c.min_bytes = 16ull << 20;
  c.log_qps = false;
  // On by default as well; SIMAI_WH_SKIP=0 keeps the observation counters but
  // never fast-forwards.
  c.skip = true;
  c.min_skip_ns = 20000;
  c.max_skip_ns = 1000000;
  c.horizon = true;
  c.strict = false;
  c.debug = false;

  const char *env = std::getenv("SIMAI_WORMHOLE");
  if (env != nullptr) {
    c.enable = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_THETA")) != nullptr) {
    double v = std::atof(env);
    if (v > 0.0 && v < 1.0) c.theta = v;
  }
  if ((env = std::getenv("SIMAI_WH_SAMPLE_NS")) != nullptr) {
    long long v = std::atoll(env);
    if (v > 0) c.sample_interval_ns = (uint64_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_SAMPLE_BYTES")) != nullptr) {
    long long v = std::atoll(env);
    if (v >= 0) c.sample_min_bytes = (uint64_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_WINDOW")) != nullptr) {
    int v = std::atoi(env);
    if (v >= 1 && v <= 64) c.window_samples = (uint32_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_MIN_WINDOW_NS")) != nullptr) {
    long long v = std::atoll(env);
    if (v >= 0) c.min_window_ns = (uint64_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_MIN_BYTES")) != nullptr) {
    long long v = std::atoll(env);
    if (v >= 0) c.min_bytes = (uint64_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_LOG_QPS")) != nullptr) {
    c.log_qps = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_SKIP")) != nullptr) {
    c.skip = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_HORIZON")) != nullptr) {
    c.horizon = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_VERIFY_STRICT")) != nullptr) {
    c.strict = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_DEBUG")) != nullptr) {
    c.debug = (std::atoi(env) != 0);
  }
  if ((env = std::getenv("SIMAI_WH_MIN_SKIP_NS")) != nullptr) {
    long long v = std::atoll(env);
    if (v >= 0) c.min_skip_ns = (uint64_t)v;
  }
  if ((env = std::getenv("SIMAI_WH_MAX_SKIP_NS")) != nullptr) {
    long long v = std::atoll(env);
    if (v >= 0) c.max_skip_ns = (uint64_t)v;
  }
  return c;
}

Stats &MutableStats() {
  static Stats s;
  return s;
}

// Live flows of the whole simulation, with the owner needed to complete them.
struct LiveQp {
  RdmaHw *hw;
  Ptr<RdmaQueuePair> qp;
};

std::vector<LiveQp> &Live() {
  static std::vector<LiveQp> v;
  return v;
}

int g_skip_pending = 0;

uint64_t (*g_horizon)() = nullptr;

}  // namespace

const Config &GetConfig() {
  static const Config c = BuildConfig();
  static bool atexit_registered = false;
  if (!atexit_registered) {
    atexit_registered = true;
    std::atexit(&PrintStats);
  }
  return c;
}

const Stats &GetStats() { return MutableStats(); }

void SetHorizonProvider(uint64_t (*fn)()) { g_horizon = fn; }

void PrintStats() {
  static bool printed = false;
  if (printed) return;
  printed = true;
  const Config &c = GetConfig();
  const Stats &s = GetStats();
  const double eligible_ratio =
      s.bytes_total > 0 ? (double)s.bytes_eligible / (double)s.bytes_total : 0.0;
  const double steady_ratio =
      s.bytes_total > 0 ? (double)s.bytes_steady / (double)s.bytes_total : 0.0;
  const double window_ratio =
      s.windows_total > 0 ? (double)s.windows_steady / (double)s.windows_total : 0.0;
  const double mean_fluct = s.fluct_n > 0 ? s.fluct_sum / (double)s.fluct_n : 0.0;
  const double bar_ok_ratio =
      s.bar_checks > 0 ? (double)s.bar_ok / (double)s.bar_checks : 0.0;
  std::printf(
      "[WH_STATS] enabled=%d theta=%.4f qps=%llu eligible_qps=%llu steady_qps=%llu "
      "skip_eligible_qps=%llu bytes_total=%llu bytes_eligible=%llu bytes_steady=%llu "
      "eligible_bytes_ratio=%.4f steady_bytes_ratio=%.4f window_pass_ratio=%.4f "
      "mean_fluct=%.5f windows=%llu skip_rounds=%llu skip_bytes=%llu "
      "skip_ns=%llu skip_aborted=%llu\n",
      c.enable ? 1 : 0, c.theta, (unsigned long long)s.qps,
      (unsigned long long)s.qps_eligible, (unsigned long long)s.qps_steady,
      (unsigned long long)s.skip_opportunities, (unsigned long long)s.bytes_total,
      (unsigned long long)s.bytes_eligible, (unsigned long long)s.bytes_steady,
      eligible_ratio, steady_ratio, window_ratio, mean_fluct,
      (unsigned long long)s.windows_total, (unsigned long long)s.skip_rounds,
      (unsigned long long)s.skip_bytes, (unsigned long long)s.skip_ns,
      (unsigned long long)s.skip_aborted);
  std::printf(
      "[WH_BARRIER] checks=%llu ok=%llu (%.4f) block_warm=%llu block_unsteady=%llu "
      "block_small=%llu\n",
      (unsigned long long)s.bar_checks, (unsigned long long)s.bar_ok, bar_ok_ratio,
      (unsigned long long)s.bar_block_warm,
      (unsigned long long)s.bar_block_unsteady,
      (unsigned long long)s.bar_block_small);
  std::printf("[WH_BARRIER2] block_frozen=%llu\n",
              (unsigned long long)s.bar_block_frozen);
  std::printf("[WH_RX] ack=%llu nack=%llu dup=%llu nack_recovered=%llu\n",
              (unsigned long long)s.rx_ack, (unsigned long long)s.rx_nack,
              (unsigned long long)s.rx_dup, (unsigned long long)s.nack_recovered);
  std::printf("[WH_PATH] ok=%llu bad=%llu\n",
              (unsigned long long)s.path_ok, (unsigned long long)s.path_bad);
  std::fflush(stdout);
}

void OnAck(Ptr<RdmaQueuePair> qp, uint64_t now_ns) {
  const Config &c = GetConfig();
  if (!c.enable || qp == nullptr) return;
  // A flow below the eligibility floor can never be fast-forwarded, so it is
  // not worth observing either: this keeps the default-on mode free for
  // small-message workloads (decode steps, 4 MiB TP/MoE flows).
  if (qp->m_size < c.min_bytes) return;

  // Bytes carried since the previous call.  `snd_nxt` is advanced when a packet
  // is built, so this counts bytes that really entered the pipe.
  const uint64_t delta = qp->snd_nxt >= qp->wh_last_snd_nxt
                             ? qp->snd_nxt - qp->wh_last_snd_nxt
                             : 0;
  qp->wh_last_snd_nxt = qp->snd_nxt;

  if (qp->wh_win_start_ns == 0) {
    // Seed the first window.
    qp->wh_win_start_ns = now_ns == 0 ? 1 : now_ns;
    qp->wh_win_bytes = 0;
    return;
  }

  qp->wh_win_bytes += delta;
  const uint64_t span = now_ns - qp->wh_win_start_ns;

  // A window is only closed once it carries enough bytes: a rate measured over
  // fewer bytes is dominated by packet granularity (one 32 KiB packet out of a
  // 4 MiB window is already 0.8%), which would make a genuinely stable flow
  // look unstable and silently disable the optimisation.
  if (qp->wh_win_bytes < c.sample_min_bytes || span < c.sample_interval_ns ||
      span < c.min_window_ns) {
    return;
  }

  const double rate = (double)qp->wh_win_bytes * 8.0 * 1e9 / (double)span;

  // Close the window for the byte accounting: these bytes were carried while
  // the previous verdict was in force.
  if (qp->wh_steady) {
    qp->wh_steady_bytes += qp->wh_win_bytes;
    qp->wh_steady_ns += span;
  }
  qp->wh_win_start_ns = now_ns;
  qp->wh_win_bytes = 0;

  if (!qp->wh_has_prev) {
    qp->wh_has_prev = true;
    qp->wh_prev_rate_bps = (uint64_t)rate;
    return;
  }

  // Steady-state criterion: two consecutive windows must deliver the same rate.
  // Comparing adjacent windows (instead of the spread of l raw samples) keeps
  // the detection lag at one window and still averages out packet granularity.
  const double prev = (double)qp->wh_prev_rate_bps;
  const double hi = rate > prev ? rate : prev;
  const double fluct = hi > 0.0 ? std::fabs(rate - prev) / hi : 1.0;
  qp->wh_prev_rate_bps = (uint64_t)rate;

  Stats &s = MutableStats();
  s.windows_total++;
  s.fluct_sum += fluct;
  s.fluct_n++;
  qp->wh_windows_total++;

  if (fluct < c.theta) {
    s.windows_steady++;
    qp->wh_windows_steady++;
    if (qp->wh_consec_pass < 0xffffffffu) qp->wh_consec_pass++;
    if (!qp->wh_steady && qp->wh_consec_pass >= c.window_samples) {
      qp->wh_steady = true;
      qp->wh_last_steady_sample_ns = now_ns;
    }
  } else {
    qp->wh_consec_pass = 0;
    qp->wh_steady = false;
  }

  if (qp->wh_steady) MaybeSkip(now_ns);
}

void OnQpComplete(Ptr<RdmaQueuePair> qp, uint64_t now_ns) {
  const Config &c = GetConfig();
  if (!c.enable || qp == nullptr) return;

  if (qp->wh_steady && qp->wh_win_start_ns != 0) {
    qp->wh_steady_bytes += qp->wh_win_bytes;
    qp->wh_steady_ns += now_ns - qp->wh_win_start_ns;
    qp->wh_win_bytes = 0;
    qp->wh_steady = false;
  }

  Stats &s = MutableStats();
  s.qps++;
  s.bytes_total += qp->m_size;
  const bool eligible = qp->m_size >= c.min_bytes;
  if (eligible) {
    s.qps_eligible++;
    s.bytes_eligible += qp->m_size;
  }
  const bool saw_steady = qp->wh_windows_steady > 0;
  if (saw_steady) s.qps_steady++;
  if (saw_steady && eligible) s.skip_opportunities++;
  s.bytes_steady += qp->wh_steady_bytes;

  if (c.log_qps) {
    const double fct_ns = qp->startTime.GetNanoSeconds() > 0
                              ? (double)(now_ns - (uint64_t)qp->startTime.GetNanoSeconds())
                              : 0.0;
    const double ratio = fct_ns > 0 ? (double)qp->wh_steady_ns / fct_ns : 0.0;
    const double byte_ratio =
        qp->m_size > 0 ? (double)qp->wh_steady_bytes / (double)qp->m_size : 0.0;
    std::printf(
        "[WH] sip=%08x dip=%08x size=%llu fct_ns=%.0f steady_ns=%llu "
        "steady_bytes=%llu time_ratio=%.4f byte_ratio=%.4f windows=%u/%u\n",
        qp->sip.Get(), qp->dip.Get(), (unsigned long long)qp->m_size, fct_ns,
        (unsigned long long)qp->wh_steady_ns,
        (unsigned long long)qp->wh_steady_bytes, ratio, byte_ratio,
        qp->wh_windows_steady, qp->wh_windows_total);
  }
}

void OnRxVerdict(int kind) {
  if (!GetConfig().enable) return;
  Stats &s = MutableStats();
  if (kind == 1) s.rx_ack++;
  else if (kind == 2) s.rx_nack++;
  else s.rx_dup++;
}

void OnNackRecovered() {
  if (!GetConfig().enable) return;
  MutableStats().nack_recovered++;
}

void OnQpCreated(RdmaHw *hw, Ptr<RdmaQueuePair> qp) {
  if (!GetConfig().enable || qp == nullptr) return;
  MutableStats().active_qps++;
  LiveQp e;
  e.hw = hw;
  e.qp = qp;
  Live().push_back(e);
}

void OnQpDeleted(Ptr<RdmaQueuePair> qp) {
  if (!GetConfig().enable) return;
  Stats &s = MutableStats();
  if (s.active_qps > 0) s.active_qps--;
  if (qp == nullptr) return;
  std::vector<LiveQp> &live = Live();
  for (size_t i = 0; i < live.size(); i++) {
    if (live[i].qp == qp) {
      live.erase(live.begin() + i);
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Fast-forward (P1/P2)
//
// The jump is only allowed when *every* live flow of the simulation is steady.
// That is the strongest form of the paper's port-level partition: if no flow is
// outside the skipped set, no flow can be starved of the bandwidth the skipped
// ones stop consuming, so the jump cannot bias a non-skipped flow.
//
// Bytes are accounted the same way the packet path does it: `snd_nxt` counts
// bytes already committed to the wire, so the remaining bytes of a flow are
// `m_size - snd_nxt`, and the jump simply credits `R_hat * dT` of them.
// ---------------------------------------------------------------------------

namespace {

bool IsLive(Ptr<RdmaQueuePair> qp) {
  const std::vector<LiveQp> &live = Live();
  for (size_t i = 0; i < live.size(); i++) {
    if (live[i].qp == qp) return true;
  }
  return false;
}

void ResetSteady(Ptr<RdmaQueuePair> qp) {
  qp->wh_steady = false;
  qp->wh_consec_pass = 0;
  qp->wh_has_prev = false;
  qp->wh_win_start_ns = 0;
  qp->wh_win_bytes = 0;
  qp->wh_prev_rate_bps = 0;
}

// Complete one flow at its own steady-state finish time.  Every flow of a
// partition is fast-forwarded independently so ASTRA-sim releases the next
// collective at per-flow instants; completing a whole partition at one instant
// was measured to inflate the event count on multi-hop topologies.
void CompleteOne(RdmaHw *hw, Ptr<RdmaQueuePair> qp) {
  Stats &s = MutableStats();
  const Config &c = GetConfig();
  if (hw == nullptr || qp == nullptr || !IsLive(qp)) return;
  if (!qp->wh_frozen) return;  // already completed

  const uint64_t saved = qp->wh_saved_snd_nxt;
  const uint64_t unsent = qp->m_size > saved ? qp->m_size - saved : 0;
  qp->wh_frozen = false;
  qp->snd_nxt = qp->m_size;

  // The skipped bytes are modelled as delivered, so the receiver's expected
  // sequence must advance with the sender's; otherwise the peer keeps ACKing
  // the old offset and the flow can never finish.
  Ptr<Node> dstNode = NodeList::GetNode(qp->m_dest);
  if (dstNode != nullptr) {
    Ptr<RdmaDriver> drv = dstNode->GetObject<RdmaDriver>();
    if (drv != nullptr && drv->m_rdma != nullptr) {
      Ptr<RdmaRxQueuePair> rx = drv->m_rdma->GetRxQp(
          qp->sip.Get(), qp->dip.Get(), qp->sport, qp->dport, qp->m_pg, false);
      if (rx != nullptr && rx->ReceiverNextExpectedSeq < qp->m_size) {
        rx->ReceiverNextExpectedSeq = qp->m_size;
      }
    }
  }
  qp->Acknowledge(qp->m_size);
  // Byte conservation, buffered-queue conservation and monotonic time are the
  // three invariants a jump must preserve.  The queue side is enforced by the
  // freeze (the device never dequeues a frozen qp); these are the sender-side
  // and receiver-side halves.
  if (c.strict) {
    bool ok = qp->snd_nxt == qp->m_size && qp->IsFinished();
    if (ok && dstNode != nullptr) {
      Ptr<RdmaDriver> drv2 = dstNode->GetObject<RdmaDriver>();
      if (drv2 != nullptr && drv2->m_rdma != nullptr) {
        Ptr<RdmaRxQueuePair> rx2 = drv2->m_rdma->GetRxQp(
            qp->sip.Get(), qp->dip.Get(), qp->sport, qp->dport, qp->m_pg, false);
        if (rx2 != nullptr) ok = rx2->ReceiverNextExpectedSeq >= qp->m_size;
      }
    }
    if (!ok) {
      std::printf("[WH_VIOLATION] snd_nxt=%llu size=%llu finished=%d\n",
                  (unsigned long long)qp->snd_nxt,
                  (unsigned long long)qp->m_size, (int)qp->IsFinished());
      std::fflush(stdout);
      std::exit(2);
    }
  }
  s.skip_bytes += unsent;
  hw->SendComplete(qp);  // sender-side tail: ASTRA-sim send handler
  hw->QpComplete(qp);    // receiver-side: ASTRA-sim recv handler
  s.skip_rounds++;
}

void PlanJump(const std::vector<LiveQp> &snap) {
  if (g_skip_pending > 0) g_skip_pending--;
  const Config &c = GetConfig();
  Stats &st = MutableStats();
  if (snap.empty()) return;

  uint64_t max_need = 0;
  for (size_t i = 0; i < snap.size(); i++) {
    Ptr<RdmaQueuePair> qp = snap[i].qp;
    if (qp == nullptr || !qp->wh_steady || qp->wh_prev_rate_bps == 0) {
      st.skip_aborted++;
      return;
    }
    const uint64_t unsent = qp->m_size > qp->snd_nxt ? qp->m_size - qp->snd_nxt : 0;
    // No per-flow byte gate: a flow with little left still gets finished at its
    // own deadline.  Gating on the remaining bytes here used to reject the
    // whole partition (b2 b64: 207k aborts), leaving most of the steady period
    // on the packet path.  The only worthwhile gate is the jump duration.
    const double need_ns =
        (double)unsent * 8.0 * 1e9 / (double)qp->wh_prev_rate_bps;
    const uint64_t need_ns_u = (uint64_t)need_ns + 1;
    if (need_ns_u > max_need) max_need = need_ns_u;
  }
  if (max_need == 0) return;
  if (c.max_skip_ns != 0 && max_need > c.max_skip_ns) {
    st.skip_aborted++;
    return;
  }
  // Bound the window by the earliest pending ASTRA-sim timer: past that
  // instant a new collective may start, so the steady assumption ends.
  if (c.horizon && g_horizon != nullptr) {
    const uint64_t now = Simulator::Now().GetNanoSeconds();
    const uint64_t horizon = g_horizon();
    if (horizon != ~0ull) {
      if (horizon <= now || max_need > horizon - now) {
        st.skip_aborted++;
        return;
      }
    }
  }

  // Freeze the partition first, then finish each flow at its own deadline.
  for (size_t i = 0; i < snap.size(); i++) {
    Ptr<RdmaQueuePair> qp = snap[i].qp;
    qp->wh_saved_snd_nxt = qp->snd_nxt;
    qp->wh_frozen = true;
  }
  for (size_t i = 0; i < snap.size(); i++) {
    RdmaHw *hw = snap[i].hw;
    Ptr<RdmaQueuePair> qp = snap[i].qp;
    const uint64_t unsent = qp->m_size > qp->wh_saved_snd_nxt
                                ? qp->m_size - qp->wh_saved_snd_nxt
                                : 0;
    const double need_ns =
        (double)unsent * 8.0 * 1e9 / (double)qp->wh_prev_rate_bps;
    uint64_t need_u = (uint64_t)need_ns + 1;
    if (need_u < c.min_skip_ns) need_u = c.min_skip_ns;
    Simulator::Schedule(NanoSeconds(need_u), &CompleteOne, hw, qp);
  }
  st.skip_ns += max_need;
  if (c.debug) {
    std::printf("[WH_DBG] plan n=%zu max_need_us=%.1f\n", snap.size(),
                (double)max_need / 1000.0);
    std::fflush(stdout);
  }
}

// Port-level partitioning (paper §4.1): two flows belong to the same
// partition when their paths share a link.
struct PathEntry {
  bool ok;
  std::vector<uint64_t> ports;
};

std::map<std::tuple<uint32_t, uint32_t, uint16_t>, PathEntry> &PathCache() {
  static std::map<std::tuple<uint32_t, uint32_t, uint16_t>, PathEntry> m;
  return m;
}

uint64_t PortId(Ptr<Node> n, uint32_t iface) {
  return ((uint64_t)n->GetId() << 32) | iface;
}

bool ComputePath(RdmaHw *hw, Ptr<RdmaQueuePair> qp, std::vector<uint64_t> &out) {
  out.clear();
  if (hw == nullptr || qp == nullptr) return false;
  Ptr<Node> dst = NodeList::GetNode(qp->m_dest);
  Ptr<Node> cur = NodeList::GetNode(qp->m_src);
  if (dst == nullptr || cur == nullptr) return false;
  if (cur == dst) return true;

  const uint32_t nic = hw->GetNicIdxOfQp(qp);
  if (nic >= hw->m_nic.size() || hw->m_nic[nic].dev == nullptr) return false;
  Ptr<QbbNetDevice> dev = hw->m_nic[nic].dev;

  // Hosts keep two tables: m_rtTable for inter-node egress and
  // m_rtTable_nxthop_nvswitch for the in-server path through the NVSwitch.
  bool nicMatchesRoute = false;
  const std::unordered_map<uint32_t, std::vector<int> > *tables[2] = {
      &hw->m_rtTable, &hw->m_rtTable_nxthop_nvswitch};
  for (int t = 0; t < 2 && !nicMatchesRoute; t++) {
    std::unordered_map<uint32_t, std::vector<int> >::const_iterator rt =
        tables[t]->find(qp->dip.Get());
    if (rt == tables[t]->end()) continue;
    for (size_t k = 0; k < rt->second.size(); k++) {
      if ((uint32_t)rt->second[k] == dev->GetIfIndex()) {
        nicMatchesRoute = true;
        break;
      }
    }
  }
  if (GetConfig().enable) {
    if (nicMatchesRoute) MutableStats().path_ok++;
    else MutableStats().path_bad++;
  }

  for (int hop = 0; hop < 16; hop++) {
    out.push_back(PortId(cur, dev->GetIfIndex()));
    Ptr<Channel> ch = dev->GetChannel();
    if (ch == nullptr) return false;
    Ptr<NetDevice> peer =
        (ch->GetDevice(0) == dev) ? ch->GetDevice(1) : ch->GetDevice(0);
    if (peer == nullptr) return false;
    cur = peer->GetNode();
    if (cur == dst) return true;

    int egress = -1;
    if (cur->GetNodeType() == 1) {
      egress = DynamicCast<SwitchNode>(cur)->EgressFor(
          qp->sip.Get(), qp->dip.Get(), qp->sport, qp->dport, 0x11);
    } else if (cur->GetNodeType() == 2) {
      egress = DynamicCast<NVSwitchNode>(cur)->EgressFor(
          qp->sip.Get(), qp->dip.Get(), qp->sport, qp->dport, 0x11);
    } else {
      return false;
    }
    if (egress < 0) return false;
    dev = DynamicCast<QbbNetDevice>(cur->GetDevice(egress));
    if (dev == nullptr) return false;
  }
  return false;
}

const PathEntry &PathOf(RdmaHw *hw, Ptr<RdmaQueuePair> qp) {
  std::map<std::tuple<uint32_t, uint32_t, uint16_t>, PathEntry> &cache = PathCache();
  std::tuple<uint32_t, uint32_t, uint16_t> key(qp->m_src, qp->m_dest, qp->sport);
  std::map<std::tuple<uint32_t, uint32_t, uint16_t>, PathEntry>::iterator it =
      cache.find(key);
  if (it != cache.end()) return it->second;
  if (cache.size() > 20000) cache.clear();
  PathEntry e;
  e.ok = ComputePath(hw, qp, e.ports);
  return cache.insert(std::make_pair(key, e)).first->second;
}

void ScheduleJump(const std::vector<LiveQp> &snap) {
  g_skip_pending++;
  Simulator::Schedule(NanoSeconds(0), &PlanJump, snap);
}

}  // namespace

void MaybeSkip(uint64_t now_ns) {
  (void)now_ns;
  const Config &c = GetConfig();
  if (!c.enable || !c.skip || g_skip_pending > 0) return;

  std::vector<LiveQp> &live = Live();
  if (live.empty()) return;

  Stats &st = MutableStats();
  st.bar_checks++;

  // Union-find over the live flows, joined by shared ports.
  const size_t n = live.size();
  std::vector<size_t> parent(n);
  for (size_t i = 0; i < n; i++) parent[i] = i;

  std::map<uint64_t, size_t> portOwner;
  bool pathsKnown = true;
  for (size_t i = 0; i < n; i++) {
    const PathEntry &pe = PathOf(live[i].hw, live[i].qp);
    if (!pe.ok) {
      pathsKnown = false;
      break;
    }
    for (size_t k = 0; k < pe.ports.size(); k++) {
      std::map<uint64_t, size_t>::iterator it = portOwner.find(pe.ports[k]);
      if (it == portOwner.end()) {
        portOwner[pe.ports[k]] = i;
      } else {
        // union(i, it->second) by root
        size_t a = i, b = it->second;
        while (parent[a] != a) a = parent[a];
        while (parent[b] != b) b = parent[b];
        if (a != b) parent[a] = b;
      }
    }
  }
  if (!pathsKnown) {
    // Unknown path: fall back to one global partition, which is what the
    // previous version always used.
    for (size_t i = 1; i < n; i++) parent[i] = 0;
  }

  std::map<size_t, std::vector<LiveQp> > groups;
  for (size_t i = 0; i < n; i++) {
    size_t r = i;
    while (parent[r] != r) r = parent[r];
    groups[r].push_back(live[i]);
  }

  for (std::map<size_t, std::vector<LiveQp> >::iterator g = groups.begin();
       g != groups.end(); ++g) {
    const std::vector<LiveQp> &snap = g->second;
    bool allSteady = true, allEligible = true, warm = false, hasWork = false;
    bool anyFrozen = false;
    for (size_t k = 0; k < snap.size(); k++) {
      Ptr<RdmaQueuePair> q = snap[k].qp;
      if (q == nullptr) continue;
      if (q->wh_frozen) {
        // A jump is already in flight for this partition; re-planning it only
        // schedules duplicate completions and was the dominant source of the
        // leftover event inflation.
        anyFrozen = true;
        break;
      }
      if (q->m_size < c.min_bytes) {
        allEligible = false;
        break;
      }
      if (q->m_size > q->snd_nxt) {
        hasWork = true;
      }
      if (!q->wh_steady) {
        allSteady = false;
        warm = (!q->wh_has_prev || q->wh_windows_steady == 0);
        break;
      }
    }
    if (anyFrozen) {
      st.bar_block_frozen++;
      continue;
    }
    if (!hasWork) {
      // Nothing left worth skipping in this partition.
      st.bar_block_small++;
      continue;
    }
    if (!allEligible) {
      st.bar_block_small++;
      continue;
    }
    if (!allSteady) {
      if (warm) st.bar_block_warm++;
      else st.bar_block_unsteady++;
      continue;
    }
    st.bar_ok++;
    ScheduleJump(snap);
    return;  // one partition per evaluation: concurrent jumps interact through
             // ASTRA-sim's collective release and were observed to stall
  }
}

}  // namespace wormhole
}  // namespace ns3