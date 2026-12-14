// Exercise the benchmark's real seed and fixture code with host memory copies.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
using cudaStream_t = int;
enum Direction { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice };
inline int cudaMemcpyAsync(void* to, const void* from, size_t n, Direction, int) {
  std::memcpy(to, from, n);
  return 0;
}
inline int cudaStreamSynchronize(int) { return 0; }
#define CHECK_CUDA(operation) do { if ((operation) != 0) std::abort(); } while (false)
namespace flashmoe { struct alignas(8) TPS { uint32_t tokenIdx; float probability; }; }
#include "../../../csrc/tests/scheduler_bench.cuh"

int main(int argc, char** argv) {
  assert(argc == 2);
  setenv("FLASHMOE_AB_SEED", "4294967295", 1);
  scheduler_bench::SeedSource a(0), b(0), c(1);
  bool different = false;
  for (int i=0; i<16; ++i) {
    const auto x = a();
    assert(x == b());
    different |= x != c();
  }
  assert(different);
  std::vector<int> counts{2, 1};
  std::vector<flashmoe::TPS> ids{{1,.3f},{0,.4f},{1,.7f},{0,0.f}};
  const auto original = ids;
  auto transfer = [&] {
    scheduler_bench::shareRouting(0, 1, 2, 8, 8, 2, 2, 2, 2, counts.data(), ids.data(), 0);
  };
  setenv("FLASHMOE_AB_ROUTE_WRITE", argv[1], 1);
  transfer();
  bool rejected = false;
  try { transfer(); } catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
  unsetenv("FLASHMOE_AB_ROUTE_WRITE");
  setenv("FLASHMOE_AB_ROUTE_READ", argv[1], 1);
  counts.assign(2, 0);
  ids.assign(4, {});
  transfer();
  assert(counts[0] == 2 && counts[1] == 1);
  assert(!std::memcmp(ids.data(), original.data(), ids.size()*sizeof(ids[0])));
  setenv("FLASHMOE_AB_SEED", "7", 1);
  rejected = false;
  try { transfer(); } catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
  std::cout << "Seed streams, routing replay, overwrite and wrong-seed checks passed\n";
}
