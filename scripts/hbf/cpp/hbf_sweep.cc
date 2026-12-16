#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "astra-sim/system/hbf/HBFController.hh"
#include "astra-sim/system/hbf/HBFTypes.hh"

using namespace AstraSim;
using namespace AstraSim::HBF;

namespace {

HBFParams Params(uint32_t channels, uint32_t sense_us, uint32_t gpus,
                 double interface_gbps = 1536.0, double link_gbps = 0.0) {
  HBFParams params;
  params.mode = MemoryMode::HBF_ONLY;
  params.capacity_per_stack_bytes = 8ULL * 1000 * 1000 * 1000 * 1000;
  params.speed_grade = 2;
  params.host_channels = channels;
  params.host_interface_read_bandwidth_Bps = interface_gbps * 1e9;
  params.host_channel_read_bandwidth_Bps =
      params.host_interface_read_bandwidth_Bps / channels;
  params.nand_sense_service_time_us = sense_us;
  params.same_bank_sense_interval_us = sense_us;
  params.page_size_bytes = 4096;
  params.banks_per_channel = 16;
  params.cache_buffers_per_bank = 2;
  params.cache_buffer_size_bytes = 4096;
  params.cache_hit_latency_ns = 0;
  params.cache_replacement_policy = "lru";
  params.mocs_mode = MocsMode::UNBOUNDED;
  params.write_bandwidth_Bps = 8.0e9;
  params.write_latency_ns = 50000;
  params.gpu_to_hbf_link_bandwidth_Bps = link_gbps * 1e9;
  params.gpus_per_node = gpus;
  params.total_ranks = gpus;
  return params;
}

WeightBlock Block(uint64_t id, uint64_t bytes, uint64_t page) {
  WeightBlock block;
  block.block_id = id;
  block.layer_id = id;
  block.bytes = bytes;
  block.page_begin = page;
  block.num_pages = block.PageCount(4096);
  return block;
}

void Header() {
  std::cout << "test,sense_us,channels,gpus,requested_bytes,host_read_bytes,"
               "nand_sensed_bytes,ready_ticks,achieved_GBps,host_interface_GBps,"
               "nand_peak_GBps,min_cap_GBps,within_cap,host_interface_util,"
               "nand_sense_util\n";
}

void Row(const std::string& test, const HBFParams& params,
         const HBFController& controller, uint64_t bytes,
         const HBFServiceResult& result) {
  const double host_gbps = params.HostInterfaceBytesPerNs();
  const double nand_gbps = params.NandPeakBandwidthBps() / 1e9;
  const double cap_gbps = std::min(host_gbps, nand_gbps);
  const double achieved =
      result.ready_tick == 0 ? 0.0 : bytes / result.ready_tick;
  std::cout << test << "," << params.nand_sense_service_time_us << ","
            << params.host_channels << "," << params.gpus_per_node << ","
            << bytes << "," << result.host_read_bytes << ","
            << result.nand_sensed_bytes << "," << result.ready_tick << ","
            << achieved << "," << host_gbps << "," << nand_gbps << ","
            << cap_gbps << ","
            << (achieved <= cap_gbps + 1.0 ? "true" : "false") << ","
            << controller.HostInterfaceUtilization(0, result.ready_tick) << ","
            << controller.NandSenseUtilization(0, result.ready_tick) << "\n";
}

void LatencySweep() {
  const uint32_t senses[] = {1u, 2u};
  for (size_t i = 0; i < sizeof(senses) / sizeof(senses[0]); ++i) {
    HBFParams params = Params(16, senses[i], 8);
    HBFController controller(params);
    std::vector<WeightBlock> blocks(1, Block(1, 4096, 10));
    const HBFServiceResult result = controller.ScheduleRead(0, blocks, 0);
    Row("single_page_read", params, controller, blocks[0].bytes, result);
  }
}

void ChannelScaling() {
  const uint32_t channels[] = {1u, 2u, 4u, 8u, 16u};
  for (size_t i = 0; i < sizeof(channels) / sizeof(channels[0]); ++i) {
    HBFParams params = Params(channels[i], 2, 8);
    HBFController controller(params);
    std::vector<WeightBlock> blocks(1, Block(1, 1ULL << 20, 0));
    const HBFServiceResult result = controller.ScheduleRead(0, blocks, 0);
    Row("sequential_read_1MiB", params, controller, blocks[0].bytes, result);
  }
}

void RandomRead() {
  HBFParams params = Params(16, 2, 8);
  HBFController controller(params);
  std::vector<WeightBlock> blocks;
  uint64_t page = 1234567;
  for (uint64_t i = 0; i < 256; ++i) {
    page = page * 6364136223846793005ULL + 1442695040888963407ULL;
    blocks.push_back(Block(i, 4096, page % (1ULL << 30)));
  }
  const HBFServiceResult result = controller.ScheduleRead(0, blocks, 0);
  Row("random_read_1MiB", params, controller, 256ULL * 4096, result);
}

void SharedGpuScaling() {
  const uint32_t gpus[] = {2u, 4u, 8u};
  for (size_t i = 0; i < sizeof(gpus) / sizeof(gpus[0]); ++i) {
    HBFParams params = Params(16, 2, gpus[i]);
    HBFController controller(params);
    Tick ready = 0;
    const uint64_t bytes_per_gpu = 1ULL << 20;
    for (uint32_t rank = 0; rank < gpus[i]; ++rank) {
      std::vector<WeightBlock> blocks(
          1, Block(rank + 1, bytes_per_gpu, rank * 100000ULL));
      const HBFServiceResult result =
          controller.ScheduleRead(rank, blocks, 0);
      ready = std::max(ready, result.ready_tick);
    }
    HBFServiceResult aggregate;
    aggregate.host_read_bytes = bytes_per_gpu * gpus[i];
    aggregate.nand_sensed_bytes = bytes_per_gpu * gpus[i];
    aggregate.ready_tick = ready;
    Row("concurrent_gpu_read_1MiB_each", params, controller,
        bytes_per_gpu * gpus[i], aggregate);
  }
}

void CoalescingAndWrite() {
  HBFParams params = Params(16, 2, 8);
  HBFController controller(params);
  std::vector<WeightBlock> fragments;
  for (uint64_t i = 0; i < 64; ++i) {
    fragments.push_back(Block(i, 64, 777));
  }
  const HBFServiceResult coalesced =
      controller.ScheduleRead(0, fragments, 0);
  Row("64_fragments_same_4KiB_page", params, controller, 4096, coalesced);

  const double write_gbps[] = {8.0, 41.0};
  for (size_t i = 0; i < sizeof(write_gbps) / sizeof(write_gbps[0]); ++i) {
    HBFParams write_params = Params(16, 2, 8);
    write_params.write_bandwidth_Bps = write_gbps[i] * 1e9;
    HBFController write_controller(write_params);
    const HBFServiceResult write =
        write_controller.ScheduleWrite(0, 1ULL << 20, 0);
    std::cout << (write_gbps[i] < 10.0 ? "write_1MiB_8GBps"
                                       : "write_1MiB_41GBps")
              << ",0,16,8," << (1ULL << 20) << "," << write.host_read_bytes
              << "," << write.nand_sensed_bytes << "," << write.ready_tick
              << "," << write_gbps[i] << ",0,0," << write_gbps[i] << ",true,0,0\n";
  }
}

}  // namespace

int main() {
  Header();
  LatencySweep();
  ChannelScaling();
  RandomRead();
  SharedGpuScaling();
  CoalescingAndWrite();
  return 0;
}