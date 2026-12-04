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
// BT-COMM-7: 1 = inter-node data put (nbi) + fence + separate signal op; 0 = fused nvshmem_putmem_signal_nbi.
#ifndef BT_COMM_SIGNAL_MODE
#define BT_COMM_SIGNAL_MODE 1
#endif
#include <nvshmem.h>
#include <nvshmemx.h>
namespace flashmoe {
  __device__ __forceinline__
  void btPutSignal(void* dst, const void* src, const size_t bytes, uint64_t* sig, const uint64_t val, const int pe) {
    if constexpr (BT_COMM_SIGNAL_MODE == 0) {
      nvshmem_putmem_signal_nbi(dst, src, bytes, sig, val, NVSHMEM_SIGNAL_SET, pe);
    }
    else {
      nvshmem_putmem_nbi(dst, src, bytes, pe);
      nvshmem_fence();
      nvshmemx_signal_op(sig, val, NVSHMEM_SIGNAL_SET, pe);
    }
  }

  __host__ __device__ __forceinline__
  constexpr size_t btDiagScale(const size_t bytes, const unsigned pct) {
    return pct == 100U ? bytes : ((bytes * pct) / 100U) & ~static_cast<size_t>(15);
  }
}
#endif
