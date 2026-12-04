#ifndef FLASHMOE_BT_DIAG_CUH
#define FLASHMOE_BT_DIAG_CUH
// BT-COMM-5 diagnostic only: scales the bytes of inter-node puts to measure wire-byte elasticity.
// Anything other than 100 breaks correctness by design; the committed default is 100 (no-op).
#ifndef BT_DIAG_DISPATCH_PCT
#define BT_DIAG_DISPATCH_PCT 100
#endif
#ifndef BT_DIAG_RETURN_PCT
#define BT_DIAG_RETURN_PCT 100
#endif
namespace flashmoe {
  __host__ __device__ __forceinline__
  constexpr size_t btDiagScale(const size_t bytes, const unsigned pct) {
    return pct == 100U ? bytes : ((bytes * pct) / 100U) & ~static_cast<size_t>(15);
  }
}
#endif
