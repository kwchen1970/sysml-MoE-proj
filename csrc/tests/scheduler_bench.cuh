// Team 36 benchmark controls. All file I/O and checks happen outside GPU timing.
#pragma once
#include <array>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace scheduler_bench {
class SeedSource {
  const char* setting = std::getenv("FLASHMOE_AB_SEED");
  std::random_device entropy;
  std::mt19937 generator;
public:
  explicit SeedSource(unsigned rank) {
    if (!setting) return;
    const std::string_view s(setting);
    uint32_t seed{};
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), seed);
    if (error != std::errc{} || end != s.data() + s.size())
      throw std::invalid_argument("FLASHMOE_AB_SEED must be a uint32");
    std::seed_seq seq{seed, static_cast<uint32_t>(rank)};
    generator.seed(seq);
  }
  uint32_t operator()() { return setting ? generator() : entropy(); }
  bool paired() const { return setting != nullptr; }
};

// The gate reserves slots with atomics. Identical RNG seeds can still admit
// different tokens when an expert fills up. Share the actual gate output.
inline void shareRouting(const int rank, int world, size_t S, size_t H, size_t I,
                         size_t E, size_t k, size_t EC, size_t rounded,
                         int* dCounts, flashmoe::TPS* dIds, cudaStream_t stream) {
  const char* write = std::getenv("FLASHMOE_AB_ROUTE_WRITE");
  const char* read = std::getenv("FLASHMOE_AB_ROUTE_READ");
  if (!write && !read) return;
  const char* seed = std::getenv("FLASHMOE_AB_SEED");
  if ((write && read) || !seed) throw std::invalid_argument("Invalid paired routing controls");
  static_assert(sizeof(flashmoe::TPS) == 8 && sizeof(int) == 4);
  const auto file = std::filesystem::path(write ? write : read) /
                    ("rank-" + std::to_string(rank) + ".bin");
  const std::array<uint64_t, 11> header{1, static_cast<uint64_t>(rank),
      static_cast<uint64_t>(world), S, H, I, E, k, EC, rounded, std::stoull(seed)};
  std::vector<int> counts(E);
  std::vector<flashmoe::TPS> ids(E * rounded);
  const auto cb = counts.size() * sizeof(int), ib = ids.size() * sizeof(ids[0]);
  if (write) {
    if (std::filesystem::exists(file)) throw std::runtime_error("Routing fixture exists");
    CHECK_CUDA(cudaMemcpyAsync(counts.data(), dCounts, cb, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(ids.data(), dIds, ib, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    out.write(reinterpret_cast<const char*>(counts.data()), cb);
    out.write(reinterpret_cast<const char*>(ids.data()), ib);
    out.close();
  } else {
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto got = header;
    in.read(reinterpret_cast<char*>(got.data()), sizeof(got));
    if (got != header || std::filesystem::file_size(file) != sizeof(header) + cb + ib)
      throw std::runtime_error("Routing fixture dimensions, seed or length differ");
    in.read(reinterpret_cast<char*>(counts.data()), cb);
    in.read(reinterpret_cast<char*>(ids.data()), ib);
    CHECK_CUDA(cudaMemcpyAsync(dCounts, counts.data(), cb, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(dIds, ids.data(), ib, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }
}

#if FLASHMOE_SCHED_PROFILE
inline void printCounters(int rank, cudaStream_t stream) {
  using namespace flashmoe::scheduler;
  Counters lanes[32];
  CHECK_CUDA(cudaMemcpyFromSymbolAsync(lanes, lastCounters, sizeof(lanes), 0,
                                      cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  unsigned long long probes = 0, exchanges = 0, claims = 0, headLoads = 0;
  for (const auto& lane : lanes) {
    headLoads += lane.headLoads;
    probes += lane.probes;
    exchanges += lane.exchanges;
    claims += lane.claims;
  }
  const auto& w = lanes[0];
  std::printf("SCHED_COUNTERS,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
              rank, w.sweeps, w.passes, w.taskScans, w.refills, w.assigned,
              probes, exchanges, claims, headLoads, w.cycles, w.refillCycles, w.histCycles,
              w.selectCycles, w.emptyCalls, w.emptyWindows);
}
#endif
}
