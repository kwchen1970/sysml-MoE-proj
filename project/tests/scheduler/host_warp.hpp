// Functional substitutes for the subset of CUDA/CUB used by scheduler.cuh.
// One CPU thread per lane, one warp. These do not model SIMT timing or GPU scopes.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>

#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) alignas(n)
using uint = unsigned int;
struct LaneId { uint x; };
inline thread_local LaneId threadIdx{};
inline std::barrier<> rendezvous(32);
inline std::array<uint, 32> scratchValues{};

inline void __syncwarp() { rendezvous.arrive_and_wait(); }
inline uint __shfl_sync(uint, uint v, int source) {
  scratchValues[threadIdx.x] = v;
  __syncwarp();
  const auto result = scratchValues[source];
  __syncwarp();
  return result;
}
inline bool __any_sync(uint, bool predicate) {
  scratchValues[threadIdx.x] = predicate;
  __syncwarp();
  const bool result = std::any_of(scratchValues.begin(), scratchValues.end(),
                                  [](uint x){ return x != 0; });
  __syncwarp();
  return result;
}
inline uint atomicExch(uint* address, uint value) {
  return std::atomic_ref<uint>(*address).exchange(value, std::memory_order_relaxed);
}
inline uint atomicAdd(uint* address, uint value) {
  return std::atomic_ref<uint>(*address).fetch_add(value, std::memory_order_relaxed);
}
inline unsigned long long clock64() { return 0; } // functional test only
inline uint umin(uint x, uint y) { return std::min(x, y); }

namespace cub {
template<class T> struct WarpScan {
  struct TempStorage {};
  explicit WarpScan(TempStorage&) {}
  void InclusiveSum(T value, T& inclusive, T& total) {
    scratchValues[threadIdx.x] = value;
    __syncwarp();
    total = 0;
    for (uint i=0; i<32; ++i) {
      total += scratchValues[i];
      if (i == threadIdx.x) inclusive = total;
    }
    __syncwarp();
  }
};
}
namespace cuda {
namespace std = ::std;
enum scope { thread_scope_block, thread_scope_device };
template<class T, scope> using atomic_ref = ::std::atomic_ref<T>;
using ::std::memory_order_acquire;
using ::std::memory_order_release;
using ::std::memory_order_relaxed;
template<class T> struct fast_mod_div {
  T divisor;
  friend T operator%(T x, fast_mod_div d) { return x % d.divisor; }
};
}
namespace cutlass {
template<class T, int N, bool = false> struct Array : std::array<T, N> {
  static constexpr uint size() { return N; }
};
template<class T, int N, int Alignment> struct AlignedArray;
}
namespace cute {
using std::min;
template<class E, class L> struct Tensor;
template<class T> constexpr bool is_rmem_v = false;
}
