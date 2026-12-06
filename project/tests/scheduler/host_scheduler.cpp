// Execute the real scheduler header with CPU warp collectives and mock mailboxes.
#include "host_warp.hpp"
#include "../../../csrc/include/flashmoe/scheduler.cuh"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint subscribers = 96, primarySlots = subscribers * 3;
using flashmoe::TQSignal;
constexpr uint width = 3;

void exercise(uint processors, uint queues, uint parents, bool delay, bool affinity = false) {
  using namespace flashmoe;
  std::vector<uint> status(processors), heads(queues), primary(subscribers);
  std::vector<TQSignal> boxes(processors);
  std::vector<Task> descriptors(primarySlots);
  for (uint i=0; i<primarySlots; ++i) descriptors[i].ingredients.localExpertIdx = i%16;
  const auto signal = [&](uint p) { return std::atomic_ref<uint64_t>(
      *reinterpret_cast<uint64_t*>(&boxes[p])); };
  for (uint epoch=0; epoch<2; ++epoch) {
    std::fill(primary.begin(), primary.end(), 0);
    std::vector<uint> ring(processors), interruptScratch(processors, 1), intr(subscribers/32);
    std::iota(ring.begin(), ring.end(), 0U);
    std::vector<BitSet> bits(nSI(queues, 32));
    const uint slots = primarySlots + queues * width;
    std::vector<uint> expected(slots), visits(slots);
    for (uint q=0; q<parents; ++q)
      for (uint j=0; j<1+q%3; ++j) expected[q+j*subscribers] = 1;
    for (uint g=0; g<queues; ++g)
      for (uint j=0; j<(g%4); ++j) expected[primarySlots+g*width+j] = 1;
    const uint actualBound = std::accumulate(expected.begin(), expected.end(), 0U);
    // Model the subscriber's upper-bound correction during an empty pass.
    uint bound = actualBound + 1;
    const cuda::fast_mod_div<uint> divisor{processors};
    std::atomic<uint> launched = 0;
    std::vector<std::thread> lanes;
    for (uint lane=0; lane<32; ++lane) {
      lanes.emplace_back([&,lane] {
        threadIdx.x = lane;
        ++launched;
        scheduler::start<subscribers>(interruptScratch.data(), bits.data(), processors,
            divisor, width, primarySlots, queues, intr.data(), primary.data(), heads.data(),
            &bound, ring.data(), status.data(), boxes.data(), affinity ? descriptors.data() : nullptr, 16, 1);
      });
    }
    while (launched.load() != 32) std::this_thread::yield();
    std::vector<uint> previous(processors), executing(processors), ticks(processors);
    std::vector<bool> stopped(processors);
    uint finished = 0, published = 0;
    bool corrected = false;
    // One mock driver services publishers and all processors. Each processor accepts
    // a new mailbox before completing its captured task, just as on the device.
    while (finished != processors) {
      if (published < parents) {
        const uint q = published++;
        std::atomic_ref<uint>(primary[q]).store(1+q%3, std::memory_order_release);
      } else if (!corrected) {
        std::atomic_ref<uint>(bound).fetch_sub(1, std::memory_order_relaxed);
        corrected = true;
      }
      for (uint p=0; p<processors; ++p) {
        if (stopped[p]) continue;
        if (ticks[p]) {
          if (--ticks[p]) continue;
          const uint id = executing[p];
          if (id >= slots || visits[id]++ || !expected[id])
            throw std::runtime_error("Invalid or duplicate task");
          if (id < parents)
            for (uint g=id; g<queues; g+=parents)
              if (g%4) std::atomic_ref<uint>(heads[g]).store(g%4, std::memory_order_release);
        }
        const auto msg = std::bit_cast<TQSignal>(signal(p).load(std::memory_order_acquire));
        if (msg.interrupt) {
          signal(p).store(0, std::memory_order_relaxed);
          stopped[p] = true;
          ++finished;
        } else if (msg.signal != previous[p]) {
          executing[p] = msg.signal-1;
          previous[p] = msg.signal;
          std::atomic_ref<uint>(status[p]).store(ready, std::memory_order_relaxed);
          ticks[p] = delay ? 2 + p%5 : 1;
        }
      }
      std::this_thread::yield();
    }
    for (auto& lane : lanes) lane.join();
    if (visits != expected || std::count(intr.begin(), intr.end(), 1U) != subscribers/32 ||
        std::count(status.begin(), status.end(), 0U) != processors ||
        std::count(heads.begin(), heads.end(), 0U) != queues)
      throw std::runtime_error("Lost task, credit, queue head or interrupt");
#if FLASHMOE_SCHED_PROFILE
    const auto& w = scheduler::lastCounters[0];
#if FLASHMOE_AFFINITY_TRIAL == 6
    unsigned long long claims = 0;
    for (const auto& lane : scheduler::lastCounters) {
      if (lane.claims > lane.exchanges || lane.exchanges > lane.probes)
        throw std::runtime_error("Invalid guarded refill counters");
      claims += lane.claims;
    }
    if (claims != actualBound) throw std::runtime_error("Missing acceptance credit");
#endif
    const uint groups = queues / 64;
    const uint passes = groups + (!(FLASHMOE_SCHED_SKIP_TAIL || FLASHMOE_AFFINITY_TRIAL==1) || !groups || queues%64 ? 1 : 0);
    if (w.assigned != actualBound || (!affinity && w.passes != passes*w.sweeps) || w.taskScans > w.passes)
      throw std::runtime_error("Invalid scheduler counters");
#endif
  }
}
}
int main() {
  exercise(1, 0, 0, false);
  exercise(7, 0, 5, true);
  exercise(1, 1, 1, true);
  exercise(7, 31, 9, true);
  exercise(32, 63, 7, true);
  exercise(33, 64, 10, false);
  exercise(5, 65, 3, true);
  exercise(33, 128, 9, true);
  exercise(31, 129, 12, false);
  exercise(31, 192, 12, true);
  exercise(33, 256, 17, false);
  exercise(7,16,9,true,true);
  exercise(33,64,10,true,true);
  exercise(5,65,3,true,true);
  std::cout << "14 scenarios x 2 consecutive epochs passed\n";
}
