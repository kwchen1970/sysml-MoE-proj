/******************************************************************************
 * Wire compression for inter-node FlashMoE dispatch/return payloads.
 *
 * Layout (contiguous, FLASHMOE_WIRE_PUT_ALIGN put size, default 64 B):
 *   int8_t data[nRows * H]
 *   pad to ALIGN
 *   float  scales[nRows]     // per-row absmax / 127
 *   pad put length to ALIGN
 *
 * GEMM/combine still see bf16: cast at put (quantize) and after get (dequant).
 * Compile with -DFLASHMOE_WIRE_COMPRESS=1. NVLink / local paths are untouched.
 *
 * Return short-put path: in-place chunked quantize + putmem_nbi + fence +
 * signal_op (not fused putmem_signal). Never fall back to full bf16 put length.
 *
 * In-place bf16↔int8 aliases the same bytes: int8[idx] clobbers Element[idx/2].
 * Quantize: read→barrier→write in register-backed chunks (K=16).
 * Dequant: high→low alone is safe for a single thread, but a warp/CTA stripe
 * with L<=31 still has same-round alias races (idx writes clobber i8[2*idx]
 * owned by another lane). Always read→barrier→write with a uniform trip count.
 ******************************************************************************/
#ifndef FLASHMOE_WIRE_COMPRESS_CUH
#define FLASHMOE_WIRE_COMPRESS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <nvshmem.h>
#include <nvshmemx.h>

#ifndef FLASHMOE_WIRE_COMPRESS
#define FLASHMOE_WIRE_COMPRESS 0
#endif
// Per-hop gates (default follow FLASHMOE_WIRE_COMPRESS). Use to A/B which
// Slingshot hop corrupts: -DFLASHMOE_WIRE_COMPRESS_RETURN=0 → dispatch-only, etc.
#ifndef FLASHMOE_WIRE_COMPRESS_DISPATCH
#define FLASHMOE_WIRE_COMPRESS_DISPATCH FLASHMOE_WIRE_COMPRESS
#endif
#ifndef FLASHMOE_WIRE_COMPRESS_RETURN
#define FLASHMOE_WIRE_COMPRESS_RETURN FLASHMOE_WIRE_COMPRESS
#endif
#ifndef FLASHMOE_WIRE_PUT_ALIGN
#define FLASHMOE_WIRE_PUT_ALIGN 64u
#endif

namespace flashmoe::wire {

__host__ __device__ __forceinline__
constexpr bool enabled() {
  return FLASHMOE_WIRE_COMPRESS != 0;
}

__host__ __device__ __forceinline__
constexpr bool dispatchEnabled() {
  return FLASHMOE_WIRE_COMPRESS_DISPATCH != 0;
}

__host__ __device__ __forceinline__
constexpr bool returnEnabled() {
  return FLASHMOE_WIRE_COMPRESS_RETURN != 0;
}

/// Byte offset of the scales[] array: int8 payload rounded up to PUT_ALIGN.
__host__ __device__ __forceinline__
constexpr size_t scaleOffsetBytes(const unsigned nRows, const unsigned H) {
  const size_t nElem = static_cast<size_t>(nRows) * static_cast<size_t>(H);
  constexpr size_t A = static_cast<size_t>(FLASHMOE_WIRE_PUT_ALIGN);
  return (nElem + (A - 1u)) & ~(A - 1u);
}

__host__ __device__ __forceinline__
constexpr size_t payloadBytes(const unsigned nRows, const unsigned H) {
  const size_t raw = scaleOffsetBytes(nRows, H)
                   + static_cast<size_t>(nRows) * sizeof(float);
  // wirecomp7 @ 64 B: WIRE_BYTES ratio≈0.501 (authentic) but g8/g16 err≈61–84%
  // with fused putmem_signal_nbi. Override with -DFLASHMOE_WIRE_PUT_ALIGN=256|4096.
  constexpr size_t A = static_cast<size_t>(FLASHMOE_WIRE_PUT_ALIGN);
  return (raw + (A - 1u)) & ~(A - 1u);
}

/// Split put + fence + signal (BT-COMM-7). Fused putmem_signal_nbi + short
/// payloadBytes → ~61–84% err on CXI (wirecomp6r/7). Device nvshmem_quiet()
/// and blocking putmem+signal both SEGV'd on this stack (wirecomp8/8b) —
/// nbi+fence+signal_op is the known-safe split path (COMM-7 T0 err=0).
/// No FULLPUT.
__device__ __forceinline__
void putMemThenSignal(void* dst, const void* src, const size_t bytes,
                      uint64_t* sig, const uint64_t val, const int pe) {
  nvshmem_putmem_nbi(dst, src, bytes, pe);
  nvshmem_fence();
  nvshmemx_signal_op(sig, val, NVSHMEM_SIGNAL_SET, pe);
}

__host__ __device__ __forceinline__
constexpr size_t scaleScratchBytes(const unsigned maxRows) {
  return static_cast<size_t>(maxRows) * sizeof(float);
}

/// Runtime authenticity: sum of NVSHMEM put lengths vs uncompressed bf16 windows.
struct PutStats {
  unsigned long long putBytes;
  unsigned long long fullBytes;
  unsigned long long nPuts;
};

// Defined in csrc/tests/flashmoe.cu (single TU) to avoid duplicate device symbols.
extern __device__ PutStats gPutStats;

__device__ __forceinline__
void recordPut(const size_t putBytes, const size_t fullBytes) {
  atomicAdd(&gPutStats.putBytes, static_cast<unsigned long long>(putBytes));
  atomicAdd(&gPutStats.fullBytes, static_cast<unsigned long long>(fullBytes));
  atomicAdd(&gPutStats.nPuts, 1ull);
}

// Host helpers (implemented in flashmoe.cu).
void resetPutStats();
PutStats fetchPutStats();

__device__ __forceinline__ float toFloat(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float toFloat(const __half v) { return __half2float(v); }
__device__ __forceinline__ float toFloat(const float v) { return v; }

__device__ __forceinline__ __nv_bfloat16 fromFloatBf16(const float v) { return __float2bfloat16(v); }
__device__ __forceinline__ __half fromFloatHalf(const float v) { return __float2half(v); }

template <typename Element>
__device__ __forceinline__ Element fromFloat(const float v);

template <>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(const float v) { return fromFloatBf16(v); }
template <>
__device__ __forceinline__ __half fromFloat<__half>(const float v) { return fromFloatHalf(v); }
template <>
__device__ __forceinline__ float fromFloat<float>(const float v) { return v; }

/// CTA-cooperative out-of-place: bf16/half src[nRows,H] -> int8+scales at dst.
/// src and dst must not alias (return packs into idle GEMM0 staging strip).
template <typename Element>
__device__ __forceinline__
void quantizeCtaTo(const Element* __restrict__ src,
                   void* __restrict__ dst,
                   float* __restrict__ scaleSmem,
                   const unsigned nRows,
                   const unsigned H,
                   const unsigned threads) {
  if (nRows == 0 || H == 0) return;
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    float amax = 0.f;
    const Element* row = src + static_cast<size_t>(r) * H;
    for (unsigned c = 0; c < H; ++c) {
      amax = fmaxf(amax, fabsf(toFloat(row[c])));
    }
    scaleSmem[r] = amax > 0.f ? (amax / 127.f) : 1.f;
  }
  __syncthreads();

  auto* __restrict__ i8 = reinterpret_cast<int8_t*>(dst);
  const size_t nElem = static_cast<size_t>(nRows) * H;
  const size_t scaleOff = scaleOffsetBytes(nRows, H);
  for (size_t idx = threadIdx.x; idx < nElem; idx += threads) {
    const unsigned r = static_cast<unsigned>(idx / H);
    const float v = toFloat(src[idx]);
    int qi = __float2int_rn(v / scaleSmem[r]);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    i8[idx] = static_cast<int8_t>(qi);
  }
  __syncthreads();
  // Zero pad between int8 and ALIGN-aligned scales (and trailing put pad).
  for (size_t idx = nElem + threadIdx.x; idx < scaleOff; idx += threads) {
    i8[idx] = 0;
  }
  __syncthreads();

  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8 + scaleOff);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();
  const size_t putLen = payloadBytes(nRows, H);
  for (size_t idx = scaleOff + static_cast<size_t>(nRows) * sizeof(float) + threadIdx.x;
       idx < putLen; idx += threads) {
    i8[idx] = 0;
  }
  __syncthreads();
}

/// In-place wrapper: safe via chunked read→barrier→write.
template <typename Element>
__device__ __forceinline__
void quantizeCta(Element* __restrict__ buf,
                 float* __restrict__ scaleSmem,
                 const unsigned nRows,
                 const unsigned H,
                 const unsigned threads) {
  if (nRows == 0 || H == 0) return;
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    float amax = 0.f;
    const Element* row = buf + static_cast<size_t>(r) * H;
    for (unsigned c = 0; c < H; ++c) {
      amax = fmaxf(amax, fabsf(toFloat(row[c])));
    }
    scaleSmem[r] = amax > 0.f ? (amax / 127.f) : 1.f;
  }
  __syncthreads();

  auto* __restrict__ i8 = reinterpret_cast<int8_t*>(buf);
  const size_t nElem = static_cast<size_t>(nRows) * H;
  const size_t scaleOff = scaleOffsetBytes(nRows, H);
  constexpr unsigned K = 16u;
  const size_t chunk = static_cast<size_t>(threads) * K;
  for (size_t base = 0; base < nElem; base += chunk) {
    int8_t q[K];
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) {
      q[k] = 0;
      const size_t idx = base + static_cast<size_t>(k) * threads + threadIdx.x;
      if (idx < nElem) {
        const unsigned r = static_cast<unsigned>(idx / H);
        const float v = toFloat(buf[idx]);
        int qi = __float2int_rn(v / scaleSmem[r]);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[k] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) {
      const size_t idx = base + static_cast<size_t>(k) * threads + threadIdx.x;
      if (idx < nElem) {
        i8[idx] = q[k];
      }
    }
    __syncthreads();
  }

  for (size_t idx = nElem + threadIdx.x; idx < scaleOff; idx += threads) {
    i8[idx] = 0;
  }
  __syncthreads();
  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8 + scaleOff);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();
}

__device__ __forceinline__
void groupBarrier(const unsigned stride) {
  if (stride >= 32u) {
    __syncwarp();
  }
}

/// Group-cooperative in-place dequant (warp or CTA). scaleSmem length >= nRows.
template <typename Element>
__device__ __forceinline__
void dequantGroup(Element* __restrict__ buf,
                  float* __restrict__ scaleSmem,
                  const unsigned nRows,
                  const unsigned H,
                  const unsigned lane,
                  const unsigned stride) {
  if (nRows == 0 || H == 0) return;
  auto* __restrict__ i8 = reinterpret_cast<int8_t*>(buf);
  const size_t nElem = static_cast<size_t>(nRows) * H;
  const float* __restrict__ scalesIn =
    reinterpret_cast<const float*>(i8 + scaleOffsetBytes(nRows, H));
  for (unsigned r = lane; r < nRows; r += stride) {
    scaleSmem[r] = scalesIn[r];
  }
  groupBarrier(stride);

  // Uniform trip count so __syncwarp cannot hang when lanes would otherwise
  // exit the high→low loop at different iterations.
  const int nIters = static_cast<int>((nElem + stride - 1) / stride);
  for (int iter = 0; iter < nIters; ++iter) {
    const int idx = static_cast<int>(nElem) - 1 - static_cast<int>(lane)
                  - iter * static_cast<int>(stride);
    Element e{};
    const bool active = idx >= 0;
    if (active) {
      const unsigned r = static_cast<unsigned>(idx) / H;
      const float v = static_cast<float>(i8[idx]) * scaleSmem[r];
      e = fromFloat<Element>(v);
    }
    groupBarrier(stride);
    if (active) {
      buf[idx] = e;
    }
    groupBarrier(stride);
  }
}

/// CTA wrapper around dequantGroup.
template <typename Element>
__device__ __forceinline__
void dequantCta(Element* __restrict__ buf,
                float* __restrict__ scaleSmem,
                const unsigned nRows,
                const unsigned H,
                const unsigned threads) {
  if (nRows == 0 || H == 0) return;
  auto* __restrict__ i8 = reinterpret_cast<int8_t*>(buf);
  const size_t nElem = static_cast<size_t>(nRows) * H;
  const float* __restrict__ scalesIn =
    reinterpret_cast<const float*>(i8 + scaleOffsetBytes(nRows, H));
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scaleSmem[r] = scalesIn[r];
  }
  __syncthreads();

  const int nIters = static_cast<int>((nElem + threads - 1) / threads);
  for (int iter = 0; iter < nIters; ++iter) {
    const int idx = static_cast<int>(nElem) - 1 - static_cast<int>(threadIdx.x)
                  - iter * static_cast<int>(threads);
    Element e{};
    const bool active = idx >= 0;
    if (active) {
      const unsigned r = static_cast<unsigned>(idx) / H;
      const float v = static_cast<float>(i8[idx]) * scaleSmem[r];
      e = fromFloat<Element>(v);
    }
    __syncthreads();
    if (active) {
      buf[idx] = e;
    }
    __syncthreads();
  }
}

/// Host/CPU roundtrip for unit tests (Element = float storage in test).
inline void quantizeHost(const float* in, int8_t* outI8, float* outScales,
                         const unsigned nRows, const unsigned H) {
  for (unsigned r = 0; r < nRows; ++r) {
    float amax = 0.f;
    for (unsigned c = 0; c < H; ++c) {
      amax = fmaxf(amax, fabsf(in[r * H + c]));
    }
    const float s = amax > 0.f ? (amax / 127.f) : 1.f;
    outScales[r] = s;
    for (unsigned c = 0; c < H; ++c) {
      int q = static_cast<int>(lroundf(in[r * H + c] / s));
      q = q < -127 ? -127 : (q > 127 ? 127 : q);
      outI8[r * H + c] = static_cast<int8_t>(q);
    }
  }
}

inline void dequantHost(const int8_t* inI8, const float* scales, float* out,
                        const unsigned nRows, const unsigned H) {
  for (unsigned r = 0; r < nRows; ++r) {
    const float s = scales[r];
    for (unsigned c = 0; c < H; ++c) {
      out[r * H + c] = static_cast<float>(inI8[r * H + c]) * s;
    }
  }
}

} // namespace flashmoe::wire

#endif // FLASHMOE_WIRE_COMPRESS_CUH
