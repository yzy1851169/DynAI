/*
 * Wormhole: steady-state observation for packet-level network simulation.
 *
 * Stage P0 -- measurement only.
 *
 * This module never schedules, cancels or re-times an event, so enabling it
 * cannot change any simulation result.  It classifies, per flow, the periods
 * during which the sender's pacing rate is stable, and reports how many bytes
 * were sent inside such periods.  That ratio is the hard upper bound on the
 * benefit of the fast-forward implementation (P1/P2) and is used as the
 * go/no-go gate before any skipping code is written.
 *
 * Steady-state criterion follows the rate-based rule of
 * "Supercharging Packet-level Network Simulation of Large Model Training via
 * Memoization and Fast-Forwarding" (NSDI'26), Section 5.1.2:  a flow is steady
 * when the relative fluctuation of its sending rate over a sliding window of
 * `window_samples` samples is below `theta`.
 *
 * Configuration (environment variables, all optional):
 *   SIMAI_WORMHOLE=1          enable observation (default 0 = fully inert)
 *   SIMAI_WH_THETA=0.02       rate fluctuation threshold (default 0.02)
 *   SIMAI_WH_SAMPLE_NS=1000   minimum interval between two samples
 *   SIMAI_WH_WINDOW=16        samples per judgement window
 *   SIMAI_WH_MIN_WINDOW_NS=32000  min time span before a judgement is trusted
 *   SIMAI_WH_MIN_BYTES=16777216   flows smaller than this are "ineligible"
 *   SIMAI_WH_LOG_QPS=1        emit one [WH] line per completed flow
 */

#ifndef WORMHOLE_H
#define WORMHOLE_H

#include <stdint.h>

#include <ns3/ptr.h>

namespace ns3 {

class RdmaQueuePair;
class RdmaHw;

namespace wormhole {

struct Config {
  bool enable;                   // master switch, default off
  double theta;                  // tolerated relative rate fluctuation
  uint64_t sample_interval_ns;   // min spacing between two rate samples
  uint64_t sample_min_bytes;     // min bytes carried by one sample (de-quantise)
  uint32_t window_samples;       // samples used by one judgement
  uint64_t min_window_ns;        // minimum observation span before trusting it
  uint64_t min_bytes;            // eligibility floor on flow size
  bool log_qps;                  // per-flow log line
  // --- fast-forward (P1/P2) -----------------------------------------------
  bool skip;                     // SIMAI_WH_SKIP=1, default off
  uint64_t min_skip_ns;          // jumps shorter than this are not worth it
  uint64_t max_skip_ns;          // hard cap on one jump (0 = no cap)
  bool horizon;                  // bound jumps by the next pending ASTRA-sim timer
  bool strict;                   // SIMAI_WH_VERIFY_STRICT: abort on invariant breach
  bool debug;                    // SIMAI_WH_DEBUG=1
};

const Config &GetConfig();

// Aggregated counters, dumped once at process exit as a single [WH_STATS] line.
struct Stats {
  uint64_t qps;                    // all completed queue pairs
  uint64_t qps_eligible;           // size >= min_bytes
  uint64_t qps_steady;             // at least one steady window confirmed
  uint64_t bytes_total;            // bytes carried by all flows
  uint64_t bytes_eligible;         // bytes carried by eligible flows
  uint64_t bytes_steady;           // bytes sent while classified steady
  uint64_t windows_total;          // judgement windows evaluated
  uint64_t windows_steady;         // judgement windows that passed
  double fluct_sum;                 // sum of observed fluctuation ratios
  uint64_t fluct_n;
  uint64_t active_qps;             // currently alive queue pairs
  uint64_t skip_opportunities;     // flows that were steady + eligible
  uint64_t skip_rounds;            // executed jumps
  uint64_t skip_bytes;             // bytes fast-forwarded
  uint64_t skip_ns;                // simulation time fast-forwarded
  uint64_t skip_aborted;           // jump attempts rejected by a guard
  // why the global barrier did not fire when a flow became steady
  uint64_t bar_checks;             // MaybeSkip evaluations
  uint64_t bar_block_warm;         // blocked: some live flow still warming up
  uint64_t bar_block_unsteady;     // blocked: some live flow judged unsteady
  uint64_t bar_block_small;        // blocked: some live flow below min_bytes
  uint64_t bar_block_frozen;       // blocked: partition already has a jump in flight
  uint64_t bar_ok;                 // all live flows steady -> jump scheduled
  // packet-level side effects, to attribute the event-count anomaly
  uint64_t rx_ack;                 // in-order segments -> ACK
  uint64_t rx_nack;                // gap detected -> NACK
  uint64_t rx_dup;                 // duplicate (seq < expected)
  uint64_t nack_recovered;         // sender received a NACK
  uint64_t path_ok;                // paths that matched the routing table
  uint64_t path_bad;               // paths rejected by the routing sanity check
};

const Stats &GetStats();

// Print the aggregate line.  Registered on atexit the first time GetConfig()
// runs, and also callable explicitly.
void PrintStats();

// --- hooks ----------------------------------------------------------------

// Called once per ACK, before the ack is applied.  Samples qp->m_rate at most
// every sample_interval_ns and updates the qp's steady-state bookkeeping.
void OnAck(Ptr<RdmaQueuePair> qp, uint64_t now_ns);

// Called right before a queue pair is removed; folds its bookkeeping into the
// aggregate counters.
void OnQpComplete(Ptr<RdmaQueuePair> qp, uint64_t now_ns);

// Packet-level counters used to attribute the event-count anomaly.
void OnRxVerdict(int kind);   // 1=ack 2=nack 3=dup
void OnNackRecovered();

// Live queue-pair accounting.  The owner is remembered so that a fast-forward
// can complete a flow and restart its pacing without a global lookup.
void OnQpCreated(RdmaHw *hw, Ptr<RdmaQueuePair> qp);
void OnQpDeleted(Ptr<RdmaQueuePair> qp);

// Fast-forward entry point.  Called after a verdict; does nothing unless
// SIMAI_WH_SKIP=1 and every active flow of the simulation is steady (the
// packet-level network therefore has no non-skipped traffic to be starved).
// The jump itself is deferred to a zero-delay event so that it never runs
// inside the ACK path.
void MaybeSkip(uint64_t now_ns);

// Optional: the earliest instant at which a new flow can appear (ASTRA-sim's
// next pending timer).  When set, no jump may extend past it.
void SetHorizonProvider(uint64_t (*fn)());

}  // namespace wormhole
}  // namespace ns3

#endif  // WORMHOLE_H