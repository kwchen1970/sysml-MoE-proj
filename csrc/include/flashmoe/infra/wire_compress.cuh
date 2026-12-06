/******************************************************************************
 * Wire compression for inter-node FlashMoE dispatch/return payloads.
 *
 * Layout (contiguous scales; 64 B aligned put size only):
 *   int8_t data[nRows * H]
 *   float  scales[nRows]     // per-row absmax / 127  (immediately after int8)
 *   zero-pad put length to 64 B
 *
 * Do NOT insert mid-payload pad between int8 and scales — that shifted the
 * trailer vs wirecomp5r/7 decode and correlated with ~61% isclose miss.
 *
 * GEMM/combine still see bf16: cast at put (quantize) and after get (dequant).
 * Compile with -DFLASHMOE_WIRE_COMPRESS=1. NVLink / local paths are untouched.
 *
 * Return short-put path: OOP quantize into symmetric-heap <0,0> + fused
 * nvshmem_putmem_signal_nbi at payloadBytes (never full bf16).
 * GEMM0 staging (cData[0]/cudaMalloc) as put src SEGVs on CXI (wirecomp8e).
 * Split signal_op (quiet/blocking putmem/nbi+fence) also SEGV'd.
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

/// Scales sit immediately after int8 (wirecomp5r/7). No mid-payload pad.
__host__ __device__ __forceinline__
constexpr size_t scaleOffsetBytes(const unsigned nRows, const unsigned H) {
  return static_cast<size_t>(nRows) * static_cast<size_t>(H);
}

__host__ __device__ __forceinline__
constexpr size_t payloadBytes(const unsigned nRows, const unsigned H) {
  const size_t raw = scaleOffsetBytes(nRows, H)
                   + static_cast<size_t>(nRows) * sizeof(float);
  // 64 B put-length align only (CXI). Trailer pad is zeroed explicitly.
  return (raw + 63u) & ~static_cast<size_t>(63);
}


/// OOP short put: fused putmem_signal_nbi (no separate signal_op).
/// signal_op / quiet / blocking-putmem paths SEGV'd on CXI return hop.
__device__ __forceinline__
void putMemThenSignal(void* dst, const void* src, const size_t bytes,
                      uint64_t* sig, const uint64_t val, const int pe) {
  nvshmem_putmem_signal_nbi(dst, src, bytes, sig, val, NVSHMEM_SIGNAL_SET, pe);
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
/// src and dst must not alias (dispatch uses stage-1 send cell as dst scratch).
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

  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8 + scaleOff);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();
  // Explicit zero pad of trailing putBytes beyond scales (inside put length).
  const size_t putLen = payloadBytes(nRows, H);
  for (size_t idx = scaleOff + static_cast<size_t>(nRows) * sizeof(float) + threadIdx.x;
       idx < putLen; idx += threads) {
    i8[idx] = 0;
  }
  __syncthreads();
}

/// In-place wrapper (return path): safe via chunked read→barrier→write.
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

  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8 + scaleOff);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();
  // Explicit zero pad of trailing putBytes beyond scales (inside put length).
  const size_t putLen = payloadBytes(nRows, H);
  for (size_t idx = scaleOff + static_cast<size_t>(nRows) * sizeof(float) + threadIdx.x;
       idx < putLen; idx += threads) {
    i8[idx] = 0;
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
