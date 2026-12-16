#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "astra-sim/system/hbf/GPUWeightCache.hh"
#include "astra-sim/system/hbf/HBFController.hh"
#include "astra-sim/system/hbf/HBFHostInterface.hh"
#include "astra-sim/system/hbf/HBFNandArray.hh"
#include "astra-sim/system/hbf/HBFStats.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"
#include "astra-sim/system/hbf/NodeHBFPool.hh"
#include "astra-sim/system/hbf/WeightPlacement.hh"
#include "astra-sim/system/memory/PrefetchScheduler.hh"

using namespace AstraSim;
using namespace AstraSim::HBF;

namespace {

const uint64_t kServiceNs = 2000;
const uint64_t kPageBytes = 4096;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    std::exit(1);
  }
  std::cout << "PASS: " << message << std::endl;
}

HBFParams MakeParams() {
  HBFParams params;
  params.mode = MemoryMode::HBF_ONLY;
  params.capacity_per_stack_bytes = 1ULL << 30;
  params.speed_grade = 2;
  params.host_channels = 16;
  params.host_channel_read_bandwidth_Bps = 96.0e9;
  params.host_interface_read_bandwidth_Bps = 1536.0e9;
  params.page_size_bytes = kPageBytes;
  params.banks_per_channel = 16;
  params.nand_sense_service_time_us = 2.0;
  params.same_bank_sense_interval_us = 2.0;
  params.cache_buffers_per_bank = 2;
  params.cache_buffer_size_bytes = kPageBytes;
  params.cache_hit_latency_ns = 0;
  params.cache_replacement_policy = "lru";
  params.mocs_mode = MocsMode::UNBOUNDED;
  params.write_bandwidth_Bps = 8.0e9;
  params.write_latency_ns = 50000;
  params.gpus_per_node = 2;
  params.total_ranks = 2;
  return params;
}

WeightBlock MakeBlock(uint64_t id, uint64_t bytes, uint64_t page_begin) {
  WeightBlock block;
  block.block_id = id;
  block.layer_id = id;
  block.bytes = bytes;
  block.page_begin = page_begin;
  block.num_pages = block.PageCount(kPageBytes);
  return block;
}

PageRange MakeRange(uint64_t begin, uint64_t end) {
  PageRange range;
  range.begin = begin;
  range.end = end;
  return range;
}

std::vector<WeightBlock> OneBlock(uint64_t page, uint64_t bytes) {
  return std::vector<WeightBlock>(1, MakeBlock(1, bytes, page));
}

std::string TempDir() {
  const char* root = std::getenv("SIMAI_HBF_TEST_TMP");
  std::ostringstream path;
  path << (root == nullptr ? "/tmp" : root) << "/simai_hbf_microbench_"
       << static_cast<long>(getpid());
  return path.str();
}

void WriteFile(const std::string& path, const std::string& content) {
  std::ofstream output(path.c_str(), std::ios::trunc);
  Check(output.good(), "open " + path);
  output << content;
}

uint64_t PageOnBank(uint32_t channel, uint32_t bank) {
  return static_cast<uint64_t>(channel) + 16 * bank;
}

void TestConfig(const std::string& root) {
  const std::string canonical = root + "/hbf.conf";
  WriteFile(canonical,
            "mode HBM_HBF_HYBRID\n"
            "stacks_per_node 1\n"
            "capacity_per_stack_bytes 8TB\n"
            "speed_grade 2\n"
            "host_channels 16\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "page_size_bytes 4096\n"
            "banks_per_channel 16\n"
            "nand_sense_service_time_us 2.0\n"
            "same_bank_sense_interval_us 2.0\n"
            "cache_buffers_per_bank 2\n"
            "cache_buffer_size_bytes 4096\n"
            "cache_hit_latency_ns 0\n"
            "cache_replacement_policy lru\n"
            "mocs_supported_encoding 0x9\n"
            "mocs_selected_encoding 0x8\n"
            "internal_fill_bandwidth_Bps 0\n"
            "write_bandwidth_Bps 8GB/s\n"
            "write_latency_ns 50000\n"
            "hbm_cache_capacity_bytes_per_gpu 64MiB\n"
            "weight_manifest_dir " + root + "/weights\n");
  HBFParams parsed;
  std::vector<std::string> warnings;
  std::string error;
  Check(LoadHBFParams(canonical, &parsed, &warnings, &error),
        "[spec-7] parse canonical HBF config");
  Check(parsed.mode == MemoryMode::HBM_HBF_HYBRID, "[spec-7] parse mode");
  Check(parsed.capacity_per_stack_bytes == 8000000000000ULL,
        "[spec-7] parse 8 TB capacity_per_stack_bytes");
  Check(parsed.NandSenseServiceNs() == kServiceNs,
        "[spec-7] nand_sense_service_time_us to ns");
  Check(parsed.SameBankSenseIntervalNs() == kServiceNs,
        "[spec-7] same_bank_sense_interval_us to ns");
  Check(parsed.HostChannelBytesPerNs() == 96.0,
        "[spec-2.2] host channel bytes per ns");
  Check(parsed.HostInterfaceBytesPerNs() == 1536.0,
        "[spec-2.2] host interface bytes per ns");
  Check(parsed.mocs_mode == MocsMode::LIMITED && parsed.OutstandingLimit() == 512,
        "[spec-6] MOCS selected encoding resolves to 512");
  Check(parsed.NandPeakBandwidthBps() == 524288000000ULL,
        "[spec-5.2] 16x16 banks at 2us derive 524.3 GB/s");
  Check(!parsed.LinkModeled() && !parsed.InternalFillModeled(),
        "[spec-2.3] optional link/fill stay unmodeled unless configured");
  Check(parsed.mocs_mode == MocsMode::LIMITED,
        "[spec-6] MOCS encodings enable the credit window");

  const std::string old_key = root + "/old.conf";
  WriteFile(old_key,
            "mode HBF_ONLY\n"
            "capacity_per_stack_bytes 8TB\n"
            "host_channels 16\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "page_size_bytes 4096\n"
            "banks_per_channel 16\n"
            "read_latency_ns 2000\n");
  HBFParams rejected;
  Check(!LoadHBFParams(old_key, &rejected, &warnings, &error),
        "[spec-7] legacy read_latency_ns key is rejected");
  Check(error.find("nand_sense_service_time_us") != std::string::npos,
        "[spec-7] rejection names the canonical replacement");

  const std::string old_mocs = root + "/old_mocs.conf";
  WriteFile(old_mocs,
            "mode HBF_ONLY\n"
            "capacity_per_stack_bytes 8TB\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2\n"
            "mocs_credits 0\n");
  HBFParams rejected_mocs;
  Check(!LoadHBFParams(old_mocs, &rejected_mocs, &warnings, &error),
        "[spec-6] legacy mocs_credits key is rejected");
  Check(error.find("max_outstanding_commands") != std::string::npos,
        "[spec-6] rejection points at max_outstanding_commands");

  const std::string bad_mocs = root + "/mocs.conf";
  WriteFile(bad_mocs,
            "mode HBF_ONLY\n"
            "capacity_per_stack_bytes 8TB\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2\n"
            "mocs_supported_encoding 0x7\n"
            "mocs_selected_encoding 0x9\n");
  HBFParams bad;
  Check(!LoadHBFParams(bad_mocs, &bad, &warnings, &error),
        "[spec-6] selected MOCS above supported is rejected");

  const std::string one_credit = root + "/mocs_one.conf";
  WriteFile(one_credit,
            "mode HBF_ONLY\n"
            "capacity_per_stack_bytes 8TB\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2\n"
            "mocs_selected_encoding 0x0\n");
  HBFParams single;
  Check(LoadHBFParams(one_credit, &single, &warnings, &error),
        "[spec-6] parse MOCS 0x0");
  Check(single.OutstandingLimit() == 1,
        "[spec-6] raw encoding 0x0 means one outstanding command");

  const std::string weights = root + "/weights";
  std::ostringstream manifest;
  manifest << "layer 0 block 0 bytes 8192 page_begin 0\n";
  manifest << "layer 1 block 1 bytes 4096 page_begin 4\n";
  WriteFile(weights + "/rank_0.txt", manifest.str());
  WeightPlacement placement;
  Check(placement.LoadRank(weights, 0, kPageBytes, &error),
        "[spec-7] load rank weight manifest");
  Check(placement.HasLayer(0) && placement.HasLayer(1),
        "[spec-7] manifest layer lookup");
  Check(placement.BytesForLayer(0) == 8192, "[spec-3.1] manifest byte accounting");
  Check(placement.block_count() == 2, "[spec-3.1] manifest block count");
}

void TestStackConfig(const std::string& root) {
  const std::string two = root + "/two_stacks.conf";
  WriteFile(two,
            "mode HBF_ONLY\n"
            "stacks_per_node 2\n"
            "channels_per_stack 16\n"
            "capacity_per_stack_bytes 1GiB\n"
            "speed_grade 2\n"
            "host_channels 32\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 3072GB/s\n"
            "page_size_bytes 4096\n"
            "banks_per_channel 16\n"
            "nand_sense_service_time_us 2.0\n"
            "same_bank_sense_interval_us 2.0\n"
            "cache_buffers_per_bank 2\n"
            "cache_buffer_size_bytes 4096\n"
            "write_bandwidth_Bps 8GB/s\n");
  HBFParams parsed;
  std::vector<std::string> warnings;
  std::string error;
  Check(LoadHBFParams(two, &parsed, &warnings, &error),
        "[stack] parse two-stack config");
  Check(parsed.stacks_per_node == 2 && parsed.ChannelsPerStack() == 16,
        "[stack] two stacks keep 16 channels each");
  Check(parsed.CapacityPerNodeBytes() == (2ULL << 30),
        "[stack] node capacity is stacks x capacity_per_stack_bytes");
  Check(parsed.NandPeakBandwidthBps() == 2 * 524288000000ULL,
        "[stack] NAND peak scales with node channel count");

  const std::string derived = root + "/two_stacks_derived.conf";
  WriteFile(derived,
            "mode HBF_ONLY\n"
            "stacks_per_node 2\n"
            "capacity_per_stack_bytes 1GiB\n"
            "speed_grade 2\n"
            "host_channels 32\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 3072GB/s\n"
            "page_size_bytes 4096\n"
            "banks_per_channel 16\n"
            "nand_sense_service_time_us 2.0\n"
            "same_bank_sense_interval_us 2.0\n"
            "cache_buffers_per_bank 2\n"
            "cache_buffer_size_bytes 4096\n"
            "write_bandwidth_Bps 8GB/s\n");
  HBFParams derived_params;
  Check(LoadHBFParams(derived, &derived_params, &warnings, &error),
        "[stack] channels_per_stack is optional");
  Check(derived_params.ChannelsPerStack() == 16,
        "[stack] channels_per_stack derives from host_channels / stacks");

  const std::string mismatch = root + "/two_stacks_mismatch.conf";
  WriteFile(mismatch,
            "mode HBF_ONLY\n"
            "stacks_per_node 2\n"
            "channels_per_stack 16\n"
            "capacity_per_stack_bytes 1GiB\n"
            "host_channels 16\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2.0\n");
  HBFParams rejected;
  Check(!LoadHBFParams(mismatch, &rejected, &warnings, &error),
        "[stack] channels_per_stack x stacks must equal host_channels");

  const std::string uneven = root + "/two_stacks_uneven.conf";
  WriteFile(uneven,
            "mode HBF_ONLY\n"
            "stacks_per_node 2\n"
            "capacity_per_stack_bytes 1GiB\n"
            "host_channels 17\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 1632GB/s\n"
            "nand_sense_service_time_us 2.0\n");
  Check(!LoadHBFParams(uneven, &rejected, &warnings, &error),
        "[stack] host_channels must divide evenly across stacks");
  Check(error.find("divisible") != std::string::npos,
        "[stack] uneven channel split names the constraint");

  const std::string zero_stacks = root + "/zero_stacks.conf";
  WriteFile(zero_stacks,
            "mode HBF_ONLY\n"
            "stacks_per_node 0\n"
            "capacity_per_stack_bytes 1GiB\n"
            "host_channels 16\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2.0\n");
  Check(!LoadHBFParams(zero_stacks, &rejected, &warnings, &error),
        "[stack] zero stacks is rejected outside HBM_ONLY");

  const std::string zero_hbm_only = root + "/zero_stacks_hbm_only.conf";
  WriteFile(zero_hbm_only,
            "mode HBM_ONLY\n"
            "stacks_per_node 0\n"
            "capacity_per_stack_bytes 1GiB\n"
            "host_channels 16\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "nand_sense_service_time_us 2.0\n"
            "write_bandwidth_Bps 8GB/s\n");
  HBFParams hbm_only_params;
  Check(LoadHBFParams(zero_hbm_only, &hbm_only_params, &warnings, &error),
        "[stack] HBM_ONLY accepts stacks_per_node 0");
  Check(hbm_only_params.stacks_per_node == 1,
        "[stack] HBM_ONLY normalizes zero stacks to one inert device");

  const std::string unaligned = root + "/two_stacks_unaligned.conf";
  WriteFile(unaligned,
            "mode HBF_ONLY\n"
            "stacks_per_node 2\n"
            "capacity_per_stack_bytes 1048576001\n"
            "host_channels 32\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 3072GB/s\n"
            "page_size_bytes 4096\n"
            "nand_sense_service_time_us 2.0\n");
  Check(!LoadHBFParams(unaligned, &rejected, &warnings, &error),
        "[stack] per-stack capacity must be page aligned");
  Check(error.find("multiple of page_size_bytes") != std::string::npos,
        "[stack] unaligned capacity names the constraint");

  HBFParams stacked = MakeParams();
  stacked.stacks_per_node = 2;
  stacked.channels_per_stack = 16;
  stacked.host_channels = 32;
  stacked.host_interface_read_bandwidth_Bps = 3072.0e9;
  HBFController controller(stacked);
  const HBFServiceResult single =
      controller.ScheduleRead(0, OneBlock(0, kPageBytes), 0);
  Check(single.ready_tick == kServiceNs,
        "[stack] a page still completes within one sense service time");
  Check(single.host_read_bytes == kPageBytes,
        "[stack] stack count does not change per-request byte accounting");
}

void TestRepeatedPageHit() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page = 12345;
  const HBFServiceResult first = controller.ScheduleRead(0, OneBlock(page, kPageBytes), 0);
  Check(first.unique_pages == 1, "[spec-9.1] first access senses one page");
  Check(first.ready_tick == kServiceNs,
        "[spec-9.1] cold page completes after one Sense service time");

  const HBFServiceResult second =
      controller.ScheduleRead(0, OneBlock(page, kPageBytes), first.ready_tick);
  Check(second.unique_pages == 0, "[spec-9.1] resident page causes no new Sense");
  Check(second.page_buffer_hits == 1, "[spec-9.1] resident page is a cache hit");
  Check(second.host_iface_transfer_ns > 0 &&
            second.ready_tick == first.ready_tick + second.host_iface_transfer_ns,
        "[spec-4.2] hit bypasses Sense but still consumes Host Interface");
}

void TestTwoPageResidency() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page_a = PageOnBank(0, 0);
  const uint64_t page_b = page_a + 256;  // same bank, next Sense period
  Check(controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), 0).unique_pages == 1,
        "[spec-9.2] page A sensed");
  Check(controller.ScheduleRead(0, OneBlock(page_b, kPageBytes), kServiceNs)
                .unique_pages == 1,
        "[spec-9.2] page B sensed");
  const HBFServiceResult again_a =
      controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), 2 * kServiceNs);
  const HBFServiceResult again_b =
      controller.ScheduleRead(0, OneBlock(page_b, kPageBytes), 2 * kServiceNs);
  Check(again_a.page_buffer_hits == 1 && again_b.page_buffer_hits == 1,
        "[spec-9.2] both pages stay resident in the two buffers");
  Check(controller.stats().page_buffer_evictions() == 0,
        "[spec-9.2] no eviction while two pages fit");
}

void TestThirdPageEviction() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page_a = PageOnBank(0, 0);
  const uint64_t page_b = page_a + 256;
  const uint64_t page_c = page_a + 512;
  controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), 0);
  controller.ScheduleRead(0, OneBlock(page_b, kPageBytes), kServiceNs);
  const HBFServiceResult third =
      controller.ScheduleRead(0, OneBlock(page_c, kPageBytes), 2 * kServiceNs);
  Check(third.unique_pages == 1, "[spec-9.3] third page needs a Sense");
  Check(controller.stats().page_buffer_evictions() == 1,
        "[spec-9.3] third page evicts exactly one resident entry");
  const HBFServiceResult lru_victim =
      controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), 3 * kServiceNs);
  Check(lru_victim.unique_pages == 1 && lru_victim.page_buffer_hits == 0,
        "[spec-9.3] LRU victim is the least recently used page");
  Check(controller.stats().page_buffer_evictions() == 2,
        "[spec-9.3] eviction accounting stays deterministic");
}

void TestSameBankSerialization() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page_a = PageOnBank(3, 5);
  const uint64_t page_b = page_a + 256;
  std::vector<WeightBlock> blocks;
  blocks.push_back(MakeBlock(1, kPageBytes, page_a));
  blocks.push_back(MakeBlock(2, kPageBytes, page_b));
  const HBFServiceResult result = controller.ScheduleRead(0, blocks, 0);
  Check(result.unique_pages == 2, "[spec-9.4] two misses on one bank");
  Check(result.ready_tick == kServiceNs + kServiceNs,
        "[spec-9.4] same-bank Senses do not overlap");
  Check(result.blocks[0].ready_tick == kServiceNs &&
            result.blocks[1].ready_tick == 2 * kServiceNs,
        "[spec-9.4] per-command completion follows the bank calendar");
}

void TestDifferentBankParallelism() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  std::vector<WeightBlock> blocks;
  blocks.push_back(MakeBlock(1, kPageBytes, PageOnBank(0, 0)));
  blocks.push_back(MakeBlock(2, kPageBytes, PageOnBank(1, 1)));
  const HBFServiceResult result = controller.ScheduleRead(0, blocks, 0);
  Check(result.unique_pages == 2, "[spec-9.5] two misses on independent banks");
  Check(result.ready_tick == kServiceNs,
        "[spec-9.5] independent banks Sense concurrently");
}

void TestChannelIndependence() {
  HBFParams params = MakeParams();
  HBFHostInterface host(params);
  const uint64_t payload = 96 * 100000;  // 100 us on one channel
  const HBFHostInterface::AdvanceResult busy = host.Advance(0, payload, 0);
  Check(busy.ready == 100000, "[spec-9.6] channel 0 transfer time");
  const HBFHostInterface::AdvanceResult other = host.Advance(1, kPageBytes, 0);
  Check(other.wait == 0, "[spec-9.6] channel 1 does not borrow channel 0 queue");
  Check(other.ready == static_cast<Tick>(std::ceil(
                            static_cast<double>(kPageBytes) / 96.0)),
        "[spec-9.6] channel 1 starts immediately with its own calendar");
  Check(host.Utilization(0, 100000) <= 1.0,
        "[spec-9.6] aggregate utilization stays bounded");
}

void TestHitBypass() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page_a = PageOnBank(7, 7);
  const uint64_t page_b = page_a + 256;
  const HBFServiceResult miss = controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), 0);
  const Tick hit_tick = miss.ready_tick;
  const HBFServiceResult hit = controller.ScheduleRead(0, OneBlock(page_a, kPageBytes), hit_tick);
  Check(hit.page_buffer_hits == 1, "[spec-9.7] hit served from the page buffer");
  const HBFServiceResult follow =
      controller.ScheduleRead(0, OneBlock(page_b, kPageBytes), hit_tick);
  Check(follow.ready_tick >= hit_tick + kServiceNs &&
            follow.ready_tick < hit_tick + 2 * kServiceNs,
        "[spec-9.7] hit does not advance the bank Sense calendar");
}

void TestPendingFill() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t page = PageOnBank(9, 9);
  const HBFServiceResult first = controller.ScheduleRead(0, OneBlock(page, kPageBytes), 0);
  const HBFServiceResult pending =
      controller.ScheduleRead(0, OneBlock(page, kPageBytes), 500);
  Check(pending.page_buffer_hits == 0, "[spec-9.8] pending fill is not a hit");
  Check(pending.pending_fill_waits == 1, "[spec-9.8] pending fill is counted");
  Check(pending.unique_pages == 0, "[spec-9.8] pending fill issues no second Sense");
  Check(pending.ready_tick == first.ready_tick,
        "[spec-9.8] pending fill completes with the original Sense");
  const HBFServiceResult after =
      controller.ScheduleRead(0, OneBlock(page, kPageBytes), first.ready_tick);
  Check(after.page_buffer_hits == 1, "[spec-9.8] page is a hit after fill completes");
}

void TestMocs() {
  HBFParams params = MakeParams();
  params.mocs_mode = MocsMode::LIMITED;
  params.mocs_selected_commands = 1;
  params.mocs_supported_commands = 1;
  params.max_outstanding_commands = 1;
  HBFController controller(params);
  const HBFServiceResult first =
      controller.ScheduleRead(0, OneBlock(PageOnBank(0, 0), kPageBytes), 0);
  const HBFServiceResult second =
      controller.ScheduleRead(0, OneBlock(PageOnBank(1, 0), kPageBytes), 0);
  Check(second.admission_stall_ns == kServiceNs,
        "[spec-9.9] second command waits for the single credit");
  Check(second.ready_tick == 2 * kServiceNs,
        "[spec-9.9] stalled command starts after the first completes");
  Check(controller.mocs().peak_outstanding() == 1,
        "[spec-9.9] outstanding commands never exceed the selected limit");

  HBFParams unbounded = MakeParams();
  HBFController parallel(unbounded);
  const HBFServiceResult a =
      parallel.ScheduleRead(0, OneBlock(PageOnBank(0, 0), kPageBytes), 0);
  const HBFServiceResult b =
      parallel.ScheduleRead(0, OneBlock(PageOnBank(1, 0), kPageBytes), 0);
  Check(a.ready_tick == b.ready_tick && b.admission_stall_ns == 0,
        "[spec-6] unbounded mode admits commands immediately");
}

void TestByteConservation() {
  HBFParams params = MakeParams();
  HBFController controller(params);
  const uint64_t bytes = 2 * kPageBytes + 100;  // three pages, partial tail
  const uint64_t host_bytes = ((bytes + 63) / 64) * 64;  // 64 B transfer units
  const HBFServiceResult miss = controller.ScheduleRead(0, OneBlock(4000, bytes), 0);
  Check(miss.host_read_bytes == host_bytes,
        "[spec-9.10] host payload is counted in 64 B transfer units");
  Check(miss.nand_sensed_bytes == 3 * kPageBytes,
        "[spec-9.10] media counts whole sensed pages");
  Check(miss.cache_miss_requested_bytes == host_bytes,
        "[spec-9.10] miss command bytes accounted");
  Check(controller.host_interface().total_bytes() == host_bytes,
        "[spec-9.10] host interface bytes equal payload bytes");
  const HBFServiceResult hit = controller.ScheduleRead(0, OneBlock(4000, bytes), miss.ready_tick);
  Check(hit.page_buffer_hits == 3, "[spec-9.10] all three pages resident");
  Check(hit.nand_sensed_bytes == 0, "[spec-9.10] hit adds no sensed bytes");
  Check(hit.host_read_bytes == host_bytes,
        "[spec-9.10] hit still consumes payload bytes");
  Check(controller.host_interface().total_bytes() == 2 * host_bytes,
        "[spec-9.10] hits consume Host Interface bandwidth");
  Check(controller.stats().host_read_bytes() == 2 * host_bytes,
        "[spec-9.10] host_read_bytes accumulates hits and misses");
  Check(controller.stats().nand_sensed_bytes() == 3 * kPageBytes,
        "[spec-9.10] nand_sensed_bytes accumulates misses only");
  Check(controller.stats().page_buffer_evictions() == 0,
        "[spec-9.10] no eviction for a single resident batch");
}

uint64_t NextRandom(uint64_t* state) {
  *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
  return *state >> 17;
}

void TestRangeEquivalence() {
  HBFParams params = MakeParams();
  params.cache_buffers_per_bank = 2;
  uint64_t state = 0x5eed1234ULL;
  for (int iteration = 0; iteration < 200; ++iteration) {
    HBFNandArray by_range(params);
    HBFNandArray by_page(params);
    Tick clock = 0;
    const int warmups = static_cast<int>(NextRandom(&state) % 6);
    for (int warmup = 0; warmup < warmups; ++warmup) {
      const uint64_t page = NextRandom(&state) % 4096;
      std::vector<uint64_t> single(1, page);
      by_range.AccessRanges(std::vector<PageRange>(1, MakeRange(page, page + 1)),
                            clock);
      by_page.AccessPages(single, clock);
      clock += 500 + NextRandom(&state) % 4000;
    }
    const int block_count = static_cast<int>(1 + NextRandom(&state) % 4);
    std::vector<PageRange> ranges;
    for (int block = 0; block < block_count; ++block) {
      const uint64_t start = NextRandom(&state) % 4096;
      const uint64_t length = 1 + NextRandom(&state) % 40;
      ranges.push_back(MakeRange(start, start + length));
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const PageRange& left, const PageRange& right) {
                return left.begin < right.begin;
              });
    std::vector<PageRange> merged;
    for (size_t i = 0; i < ranges.size(); ++i) {
      if (merged.empty() || ranges[i].begin >= merged.back().end) {
        merged.push_back(ranges[i]);
      } else {
        merged.back().end = std::max(merged.back().end, ranges[i].end);
      }
    }
    std::vector<uint64_t> pages;
    for (size_t i = 0; i < merged.size(); ++i) {
      for (uint64_t page = merged[i].begin; page < merged[i].end; ++page) {
        pages.push_back(page);
      }
    }
    const NandBatchOutcome range_outcome = by_range.AccessRanges(merged, clock);
    const NandBatchOutcome page_outcome = by_page.AccessPages(pages, clock);
    Check(range_outcome.pages == page_outcome.pages &&
              range_outcome.hits == page_outcome.hits &&
              range_outcome.pending == page_outcome.pending &&
              range_outcome.sensed == page_outcome.sensed &&
              range_outcome.sensed_bytes == page_outcome.sensed_bytes &&
              range_outcome.evictions == page_outcome.evictions &&
              range_outcome.ready == page_outcome.ready &&
              range_outcome.bank_wait_ns_max == page_outcome.bank_wait_ns_max,
          "[spec-3.1] range accounting matches the per-page reference");
    Check(by_range.ResidentPages() == by_page.ResidentPages(),
          "[spec-4.4] range accounting keeps an identical cache state");
    for (size_t i = 0; i < pages.size(); ++i) {
      std::map<uint64_t, Tick>::const_iterator fill =
          by_page.last_fills().find(pages[i]);
      Check(fill != by_page.last_fills().end() &&
                by_range.PageReady(pages[i]).ready == fill->second,
            "[spec-4.3] PageReady matches the sequential fill time");
    }
    std::vector<PageRange> merged_ranges = merged;
    const NandBatchOutcome replay = by_range.AccessRanges(merged_ranges, clock);
    const NandBatchOutcome replay_pages = by_page.AccessPages(pages, clock);
    Check(replay.ready == replay_pages.ready, "[spec-9.1] replay stays stable");
  }
  std::cout << "PASS: [spec-3.1] 200 randomized range/per-page equivalence cases"
            << std::endl;
}

void TestWritePath() {
  HBFParams low = MakeParams();
  low.write_bandwidth_Bps = 8.0e9;
  HBFController low_controller(low);
  const HBFServiceResult low_write = low_controller.ScheduleWrite(0, 1ULL << 20, 0);
  Check(low_write.ready_tick >= low.write_latency_ns,
        "[spec-1] write completion keeps the project latency floor");
  Check(low_write.ready_tick == 131072,
        "[spec-1] 8 GB/s sustained write accounting");

  HBFParams high = low;
  high.write_bandwidth_Bps = 41.0e9;
  HBFController high_controller(high);
  const HBFServiceResult high_write =
      high_controller.ScheduleWrite(0, 1ULL << 20, 0);
  Check(high_write.ready_tick == high.write_latency_ns,
        "[spec-1] 41 GB/s write is latency-floor limited");
}

void TestCache() {
  GPUWeightCache cache(1ULL << 20, 0);
  Check(cache.Reserve(1, kPageBytes, 100, 0, true), "hbm cache prefetch reserve");
  const CacheLookupResult inflight = cache.Lookup(1, kPageBytes, 50, true);
  Check(inflight.status == CacheLookupStatus::INFLIGHT,
        "hbm cache prefetch is in flight before ready");
  Check(cache.counters().late_prefetch_bytes == kPageBytes,
        "hbm cache late prefetch accounting");
  const CacheLookupResult hit = cache.Lookup(1, kPageBytes, 100, true);
  Check(hit.status == CacheLookupStatus::HIT, "hbm cache hit after fill");
  Check(cache.counters().useful_prefetch_bytes == kPageBytes,
        "hbm cache useful prefetch accounting");

  GPUWeightCache small(kPageBytes, 0);
  Check(small.Reserve(10, kPageBytes, 100, 0, true),
        "hbm cache wasted prefetch reserve");
  Check(small.Reserve(11, kPageBytes, 101, 101, false),
        "hbm cache consumer evicts prefetched entry");
  Check(small.counters().wasted_prefetch_bytes == kPageBytes,
        "hbm cache wasted prefetch accounting");
}

std::string JoinCsv(const std::vector<std::string>& fields) {
  std::string line;
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      line += ",";
    }
    line += fields[i];
  }
  return line;
}

void TestManager(const std::string& root) {
  const std::string weights = root + "/manager_weights";
  WriteFile(weights + "/rank_0.txt",
            "layer 0 block 0 bytes 8192 page_begin 0\n"
            "layer 1 block 1 bytes 4096 page_begin 4\n");
  WriteFile(weights + "/rank_1.txt",
            "layer 0 block 2 bytes 8192 page_begin 1000\n");
  const std::string config_path = root + "/manager.conf";
  WriteFile(config_path,
            "mode HBM_HBF_HYBRID\n"
            "capacity_per_stack_bytes 8TB\n"
            "host_interface_read_bandwidth_Bps 1536GB/s\n"
            "page_size_bytes 4096\n"
            "nand_sense_service_time_us 2.0\n"
            "same_bank_sense_interval_us 2.0\n"
            "cache_buffers_per_bank 2\n"
            "cache_hit_latency_ns 0\n"
            "hbm_cache_capacity_bytes_per_gpu 64KiB\n"
            "max_outstanding_commands unbounded\n"
            "weight_manifest_dir " + weights + "\n"
            "stats_csv " + root + "/stats.csv\n");
  setenv("SIMAI_HBF_CONFIG", config_path.c_str(), 1);
  setenv("SIMAI_HBF_STATS", (root + "/stats.csv").c_str(), 1);

  NodeHBFManager& manager = NodeHBFManager::Instance();
  manager.Initialize(2, 2);
  Check(manager.enabled(), "[spec-7] manager loads HBF config");
  Check(manager.capacity_feasible(), "[spec-5.1] manager weight capacity feasible");
  Check(!manager.EnsureLayerReady(0, 0, 0, nullptr, std::function<void()>()),
        "[spec-5.4] first weight read is asynchronous");
  Check(!manager.EnsureLayerReady(0, 1, 0, nullptr, std::function<void()>()),
        "[spec-4.5] rank 1 shares the Node HBF request timeline");
  Check(manager.EnsureLayerReady(0, 0, 10000, nullptr,
                                 std::function<void()>()),
        "[spec-4.2] cache hit after completion");
  Check(manager.LayerWeightBytes(0, 0) == 8192,
        "[spec-3.1] manager exposes per-rank layer bytes");

  manager.PrefetchLayer(1, 0, 10000, nullptr);
  Check(!manager.EnsureLayerReady(1, 0, 10000, nullptr,
                                  std::function<void()>()),
        "[spec-4.4] prefetched layer is still in flight");
  Check(manager.EnsureLayerReady(1, 0, 20000, nullptr,
                                 std::function<void()>()),
        "[spec-4.4] prefetched layer becomes resident");
  manager.ReleaseLayer(0, 0);
  manager.ReleaseLayer(1, 0);
  manager.WriteStats();

  std::ifstream stats((root + "/stats.csv").c_str());
  Check(stats.good(), "[spec-8] manager writes the stats CSV");
  std::string header;
  std::getline(stats, header);
  Check(header.find("host_interface_utilization") != std::string::npos,
        "[spec-8] stats expose host_interface_utilization");
  Check(header.find("nand_sense_utilization") != std::string::npos,
        "[spec-8] stats expose nand_sense_utilization");
  Check(header.find("page_buffer_evictions") != std::string::npos,
        "[spec-8] stats expose page_buffer_evictions");
  Check(header.find("read_latency_p99_ns") != std::string::npos,
        "[spec-8] stats expose latency percentiles");
  Check(header.find("aggregate_read_utilization") == std::string::npos,
        "[spec-8] no unlabeled single utilization column");

  std::vector<std::string> columns;
  std::istringstream header_stream(header);
  std::string column;
  while (std::getline(header_stream, column, ',')) {
    columns.push_back(column);
  }
  size_t host_index = 0;
  size_t channel_index = 0;
  size_t nand_index = 0;
  size_t amplification_index = 0;
  size_t hit_index = 0;
  size_t miss_index = 0;
  size_t elapsed_index = 0;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i] == "host_read_bytes") {
      host_index = i;
    }
    if (columns[i] == "channel_read_bytes") {
      channel_index = i;
    }
    if (columns[i] == "nand_sensed_bytes") {
      nand_index = i;
    }
    if (columns[i] == "media_amplification") {
      amplification_index = i;
    }
    if (columns[i] == "cache_hit_commands") {
      hit_index = i;
    }
    if (columns[i] == "cache_miss_commands") {
      miss_index = i;
    }
    if (columns[i] == "elapsed_ns") {
      elapsed_index = i;
    }
  }
  bool has_node_row = false;
  bool has_channel_row = false;
  bool has_rank_row = false;
  uint64_t channel_bytes = 0;
  uint64_t node_bytes = 0;
  uint64_t node_nand_bytes = 0;
  uint64_t node_commands = 0;
  uint64_t node_elapsed = 0;
  double node_amplification = 0.0;
  while (std::getline(stats, header)) {
    std::vector<std::string> fields;
    std::istringstream line_stream(header);
    while (std::getline(line_stream, column, ',')) {
      fields.push_back(column);
    }
    if (fields.size() != columns.size()) {
      continue;
    }
    if (fields[1] == "node") {
      has_node_row = true;
      node_bytes = std::strtoull(fields[host_index].c_str(), nullptr, 10);
      node_nand_bytes = std::strtoull(fields[nand_index].c_str(), nullptr, 10);
      node_commands = std::strtoull(fields[hit_index].c_str(), nullptr, 10) +
                      std::strtoull(fields[miss_index].c_str(), nullptr, 10);
      node_elapsed = std::strtoull(fields[elapsed_index].c_str(), nullptr, 10);
      node_amplification = std::strtod(fields[amplification_index].c_str(),
                                       nullptr);
    } else if (fields[1] == "channel") {
      has_channel_row = true;
      channel_bytes +=
          std::strtoull(fields[channel_index].c_str(), nullptr, 10);
    } else if (fields[1] == "rank") {
      has_rank_row = true;
    }
  }
  Check(has_node_row && has_channel_row && has_rank_row,
        "[spec-8] stats contain node, channel and rank rows");
  Check(node_bytes == channel_bytes,
        "[spec-8] per-channel bytes sum to host_read_bytes");
  Check(node_elapsed > 0 && node_commands > 0,
        "[spec-8] node row reports a non-empty observation window");
  const double expected_amplification =
      node_bytes == 0 ? 0.0
                      : static_cast<double>(node_nand_bytes) /
                            static_cast<double>(node_bytes);
  Check(std::fabs(node_amplification - expected_amplification) <= 1e-6,
        "[spec-8] media_amplification equals nand_sensed/host_read");
  unsetenv("SIMAI_HBF_CONFIG");
  unsetenv("SIMAI_HBF_STATS");
}

void TestPrefetchConservation() {
  std::string error;
  Check(AstraSim::Memory::PrefetchScheduler::CheckConservation(
            100, 60, 30, 10, 0, &error),
        "[dataflow] prefetch bytes conserve useful+late+wasted");
  Check(!AstraSim::Memory::PrefetchScheduler::CheckConservation(
            100, 60, 30, 5, 0, &error),
        "[dataflow] prefetch byte leak is rejected");
  const AstraSim::Memory::PrefetchDecision issue =
      AstraSim::Memory::PrefetchScheduler::Evaluate(1024, 4096, 0, 10000,
                                                    1024.0, 0.5);
  Check(issue.issue, "[dataflow] prefetch issues on a sufficient window");
  const AstraSim::Memory::PrefetchDecision short_window =
      AstraSim::Memory::PrefetchScheduler::Evaluate(1024, 4096, 0, 100, 1.0,
                                                    0.5);
  Check(!short_window.issue,
        "[dataflow] prefetch skips a too-short window");
  const AstraSim::Memory::PrefetchDecision full_cache =
      AstraSim::Memory::PrefetchScheduler::Evaluate(4096, 1024, 0, 10000,
                                                    1024.0, 0.5);
  Check(!full_cache.issue, "[dataflow] prefetch skips a full cache");
  const AstraSim::Memory::PrefetchDecision evictable =
      AstraSim::Memory::PrefetchScheduler::Evaluate(4096, 1024, 3072, 10000,
                                                    1024.0, 0.5);
  Check(evictable.issue,
        "[dataflow] prefetch accepts reclaimable cache bytes");
}

}  // namespace

void TestCpuTier(const std::string& root) {
  // --- config: all three numbers are required together ---------------------
  const std::string full = root + "/cpu_tier.conf";
  WriteFile(full,
            "mode HBF_ONLY\n"
            "stacks_per_node 4\n"
            "capacity_per_stack_bytes 96GiB\n"
            "speed_grade 2\n"
            "host_channels 64\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "host_interface_read_bandwidth_Bps 6144GB/s\n"
            "page_size_bytes 4096\n"
            "banks_per_channel 16\n"
            "nand_sense_service_time_us 2.0\n"
            "cpu_tier_capacity_bytes_per_node 2TB\n"
            "cpu_tier_read_bandwidth_Bps 716.8GB/s\n"
            "cpu_link_read_bandwidth_Bps 64GB/s\n"
            "cpu_link_latency_ns 1000\n"
            "weight_manifest_dir " + root + "/weights\n");
  HBFParams params;
  std::vector<std::string> warnings;
  std::string error;
  Check(LoadHBFParams(full, &params, &warnings, &error),
        "[cpu-tier] parse a complete cpu tier block");
  Check(params.CpuTierConfigured(), "[cpu-tier] tier reports configured");
  Check(params.CpuDramBytesPerNs() == 716.8,
        "[cpu-tier] node DRAM bandwidth to bytes/ns");
  Check(params.CpuLinkBytesPerNs() == 64.0,
        "[cpu-tier] per-rank link bandwidth to bytes/ns");
  Check(params.cpu_overflow_policy == "hbf_first",
        "[cpu-tier] placement policy defaults to hbf_first");

  const std::string partial = root + "/cpu_partial.conf";
  WriteFile(partial,
            "mode HBF_ONLY\n"
            "stacks_per_node 4\n"
            "capacity_per_stack_bytes 96GiB\n"
            "host_channels 64\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "cpu_tier_read_bandwidth_Bps 716.8GB/s\n");
  HBFParams partial_params;
  Check(!LoadHBFParams(partial, &partial_params, &warnings, &error),
        "[cpu-tier] a partial cpu tier block is rejected");

  const std::string bad_policy = root + "/cpu_policy.conf";
  WriteFile(bad_policy,
            "mode HBF_ONLY\n"
            "stacks_per_node 4\n"
            "capacity_per_stack_bytes 96GiB\n"
            "host_channels 64\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "cpu_tier_capacity_bytes_per_node 2TB\n"
            "cpu_tier_read_bandwidth_Bps 716.8GB/s\n"
            "cpu_link_read_bandwidth_Bps 64GB/s\n"
            "cpu_overflow_policy hbf_last\n");
  HBFParams bad_params;
  Check(!LoadHBFParams(bad_policy, &bad_params, &warnings, &error),
        "[cpu-tier] only hbf_first placement is accepted");

  // `unlimited` is the default for the overflow study: capacity must not gate
  // a bandwidth question.
  const std::string unlimited = root + "/cpu_unlimited.conf";
  WriteFile(unlimited,
            "mode HBF_ONLY\n"
            "stacks_per_node 4\n"
            "capacity_per_stack_bytes 96GiB\n"
            "host_channels 64\n"
            "host_channel_read_bandwidth_Bps 96GB/s\n"
            "nand_sense_service_time_us 2.0\n"
            "cpu_tier_capacity_bytes_per_node unlimited\n"
            "cpu_tier_read_bandwidth_Bps 716.8GB/s\n"
            "cpu_link_read_bandwidth_Bps 64GB/s\n");
  HBFParams unlimited_params;
  Check(LoadHBFParams(unlimited, &unlimited_params, &warnings, &error),
        "[cpu-tier] capacity accepts the unlimited token");
  Check(unlimited_params.CpuTierConfigured() &&
            unlimited_params.cpu_tier_capacity_bytes_per_node ==
                std::numeric_limits<uint64_t>::max(),
        "[cpu-tier] unlimited capacity never gates a placement");

  // --- calendars: per-rank link, per-node DRAM ----------------------------
  HBFParams tier_params = params;
  tier_params.gpus_per_node = 8;
  tier_params.total_ranks = 8;
  CpuDramTier tier(tier_params, 8);
  const uint64_t block = 64ULL << 20;
  const CpuReadResult first = tier.ScheduleRead(0, block, 0);
  const uint64_t link_ns = 1048576;  // 64 MiB / 64 GB/s
  const uint64_t dram_ns = 93622;    // 64 MiB / 716.8 GB/s
  Check(first.link_transfer_ns == link_ns && first.dram_transfer_ns == dram_ns,
        "[cpu-tier] link and DRAM transfers are priced separately");
  Check(first.ready_tick == link_ns + 1000,
        "[cpu-tier] ready = max(link, dram) + link latency");

  const CpuReadResult parallel = tier.ScheduleRead(1, block, 0);
  Check(parallel.ready_tick == first.ready_tick,
        "[cpu-tier] a second rank uses its own link calendar");

  const CpuReadResult serial = tier.ScheduleRead(0, block, first.ready_tick);
  Check(serial.ready_tick == first.ready_tick + link_ns + 1000,
        "[cpu-tier] the same rank serializes on its own link");
  Check(tier.rank_counters(0).read_bytes == 2 * block &&
            tier.rank_counters(1).read_bytes == block,
        "[cpu-tier] per-rank read bytes are attributed to the right GPU");
  Check(tier.rank_counters(0).resident_bytes + tier.rank_counters(1).resident_bytes
            == tier.dram_resident_bytes(),
        "[cpu-tier] per-rank spill bytes add up to the node total");
  Check(tier.ReadLatencyP50() > 0 && tier.ReadLatencyP99() >= tier.ReadLatencyP50(),
        "[cpu-tier] read latency percentiles are sampled");

  // Eight ranks at t=0: DRAM must accumulate, so the last one is later than
  // the first even though every link is independent.
  HBFParams shared_params = tier_params;
  CpuDramTier shared(shared_params, 8);
  Tick last = 0;
  for (uint32_t rank = 0; rank < 8; ++rank) {
    last = shared.ScheduleRead(rank, block, 0).ready_tick;
  }
  Check(last == link_ns + 1000,
        "[cpu-tier] with a wide DRAM the link still binds at 8 ranks");
  Check(shared.DramUtilization(0, last) > 0.0,
        "[cpu-tier] DRAM busy time is accounted");

  HBFParams narrow_params = tier_params;
  narrow_params.cpu_tier_read_bandwidth_Bps = 64.0e9;  // DRAM == link
  CpuDramTier narrow(narrow_params, 8);
  Tick narrow_last = 0;
  for (uint32_t rank = 0; rank < 8; ++rank) {
    narrow_last = narrow.ScheduleRead(rank, block, 0).ready_tick;
  }
  Check(narrow_last == 8 * link_ns + 1000,
        "[cpu-tier] a narrow DRAM serializes all eight ranks");

  // --- manifest: tier annotation -----------------------------------------
  const std::string tier_dir = root + "/tier_weights";
  Check(std::system(("mkdir -p " + tier_dir).c_str()) == 0,
        "[cpu-tier] create tier manifest dir");
  WriteFile(tier_dir + "/rank_0.txt",
            "layer 0 block 0 bytes 4096 page_begin 0\n"
            "layer 0 block 1 bytes 8192 page_begin 1 tier cpu\n"
            "layer 1 block 2 bytes 2048 page_begin 3\n");
  WeightPlacement placement;
  Check(placement.LoadRank(tier_dir, 0, kPageBytes, &error),
        "[cpu-tier] manifest with tier cpu parses");
  Check(placement.hbf_bytes() == 4096 + 2048 && placement.cpu_bytes() == 8192,
        "[cpu-tier] bytes are split per tier");
  Check(placement.BytesForLayer(0, WeightTier::CPU) == 8192,
        "[cpu-tier] per-layer tier bytes");
  Check(placement.max_block_bytes() == 4096,
        "[cpu-tier] staging ignores host-resident blocks");

  WriteFile(tier_dir + "/rank_1.txt", "layer 0 block 0 bytes 4096 tier remote\n");
  WeightPlacement rejected;
  Check(!rejected.LoadRank(tier_dir, 1, kPageBytes, &error),
        "[cpu-tier] an unknown tier value is rejected");
}

int main() {
  const std::string root = TempDir();
  const std::string command = "mkdir -p " + root + "/weights " +
                              root + "/manager_weights";
  Check(std::system(command.c_str()) == 0, "create microbenchmark temp dirs");
  TestConfig(root);
  TestStackConfig(root);
  TestRepeatedPageHit();
  TestTwoPageResidency();
  TestThirdPageEviction();
  TestSameBankSerialization();
  TestDifferentBankParallelism();
  TestChannelIndependence();
  TestHitBypass();
  TestPendingFill();
  TestMocs();
  TestByteConservation();
  TestRangeEquivalence();
  TestWritePath();
  TestCache();
  TestPrefetchConservation();
  TestManager(root);
  TestCpuTier(root);
  std::cout << "HBF microbenchmark: ALL PASS" << std::endl;
  return 0;
}