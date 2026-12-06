/******************************************************************************
 * Wire compression for inter-node FlashMoE dispatch/return payloads.
 *
 * Layout SCALES-FIRST (put length rounded to FLASHMOE_WIRE_PUT_ALIGN, default 64):
 *   float  scales[nRows]     // critical metadata in the first bytes of the put
 *   int8_t data[nRows * H]
 *   pad put length to ALIGN
 *
 * Decode lever after data-first short-put ~61% err on CXI (wirecomp7 / sp_oob):
 * keep fused putmem_signal_nbi + short payloadBytes; put scales at the head so
 * a truncated/corrupt tail cannot drop the scale trailer. No quiet / blocking
 * putmem / OOP→GEMM0 staging (those SEGV'd on CXI).
 *
 * In-place pack: (1) chunked data-first int8 into prefix (proven safe),
 * (2) high→low shift int8 up by scaleBytes, (3) write scales at front.
 ******************************************************************************/
#ifndef FLASHMOE_WIRE_COMPRESS_CUH
#define FLASHMOE_WIRE_COMPRESS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#ifndef FLASHMOE_WIRE_COMPRESS
#define FLASHMOE_WIRE_COMPRESS 0
#endif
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

/// Scales-first: scales begin at byte 0.
__host__ __device__ __forceinline__
constexpr size_t scaleOffsetBytes(const unsigned /*nRows*/, const unsigned /*H*/) {
  return 0u;
}

/// Byte offset of int8 payload after the scale header.
__host__ __device__ __forceinline__
constexpr size_t dataOffsetBytes(const unsigned nRows, const unsigned /*H*/) {
  return static_cast<size_t>(nRows) * sizeof(float);
}

__host__ __device__ __forceinline__
constexpr size_t payloadBytes(const unsigned nRows, const unsigned H) {
  const size_t raw = dataOffsetBytes(nRows, H)
                   + static_cast<size_t>(nRows) * static_cast<size_t>(H);
  constexpr size_t A = static_cast<size_t>(FLASHMOE_WIRE_PUT_ALIGN);
  return (raw + (A - 1u)) & ~(A - 1u);
}

__host__ __device__ __forceinline__
constexpr bool payloadFitsWindow(const unsigned nRows, const unsigned H,
                                 const size_t elementBytes) {
  return payloadBytes(nRows, H) <= static_cast<size_t>(nRows) * H * elementBytes;
}

__host__ __device__ __forceinline__
constexpr size_t scaleScratchBytes(const unsigned maxRows) {
  return static_cast<size_t>(maxRows) * sizeof(float);
}

struct PutStats {
  unsigned long long putBytes;
  unsigned long long fullBytes;
  unsigned long long nPuts;
  // Split send/recv so cross-rank sums can diagnose CXI vs decode:
  // sum_r(sendChk) == sum_r(recvChk) ⇒ payload intact on wire.
  unsigned long long sendChk;
  unsigned long long sendChkBytes;
  unsigned long long recvChk;
  unsigned long long recvChkBytes;
};

extern __device__ PutStats gPutStats;

__device__ __forceinline__
void recordPut(const size_t putBytes, const size_t fullBytes) {
  atomicAdd(&gPutStats.putBytes, static_cast<unsigned long long>(putBytes));
  atomicAdd(&gPutStats.fullBytes, static_cast<unsigned long long>(fullBytes));
  atomicAdd(&gPutStats.nPuts, 1ull);
}

/// FNV-1a over packed payload for CXI short-put authenticity diagnosis.
/// Caller must invoke from a single thread (processor thread0 / subscriber lane).
__device__ __forceinline__
unsigned long long payloadChecksum(const void* __restrict__ p, const size_t nBytes) {
  const auto* b = reinterpret_cast<const unsigned char*>(p);
  unsigned long long h = 1469598103934665603ull; // FNV offset
  for (size_t i = 0; i < nBytes; ++i) {
    h ^= static_cast<unsigned long long>(b[i]);
    h *= 1099511628211ull;
  }
  return h;
}

__device__ __forceinline__
void recordSendChecksum(const unsigned long long chk, const size_t nBytes) {
  atomicAdd(&gPutStats.sendChk, chk);
  atomicAdd(&gPutStats.sendChkBytes, static_cast<unsigned long long>(nBytes));
}

__device__ __forceinline__
void recordRecvChecksum(const unsigned long long chk, const size_t nBytes) {
  atomicAdd(&gPutStats.recvChk, chk);
  atomicAdd(&gPutStats.recvChkBytes, static_cast<unsigned long long>(nBytes));
}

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

/// Out-of-place: bf16 src → scales-first int8+scales at dst (no alias).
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
  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();

  const size_t nElem = static_cast<size_t>(nRows) * H;
  const size_t dataOff = dataOffsetBytes(nRows, H);
  for (size_t idx = threadIdx.x; idx < nElem; idx += threads) {
    const unsigned r = static_cast<unsigned>(idx / H);
    const float v = toFloat(src[idx]);
    int qi = __float2int_rn(v / scaleSmem[r]);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    i8[dataOff + idx] = static_cast<int8_t>(qi);
  }
  __syncthreads();

  const size_t putLen = payloadBytes(nRows, H);
  for (size_t idx = dataOff + nElem + threadIdx.x; idx < putLen; idx += threads) {
    i8[idx] = 0;
  }
  __syncthreads();
}

/// In-place scales-first: chunked data-first int8, high→low shift, scales at head.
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
  const size_t dataOff = dataOffsetBytes(nRows, H);

  // (1) Proven chunked data-first int8 into i8[0..nElem).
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

  // (2) High→low shift int8 up by dataOff. Dest idx+dataOff > idx, so remaining
  //     sources at ≤idx are never overwritten.
  const int nIters = static_cast<int>((nElem + threads - 1) / threads);
  for (int iter = 0; iter < nIters; ++iter) {
    const int idx = static_cast<int>(nElem) - 1 - static_cast<int>(threadIdx.x)
                  - iter * static_cast<int>(threads);
    int8_t v = 0;
    const bool active = idx >= 0;
    if (active) {
      v = i8[idx];
    }
    __syncthreads();
    if (active) {
      i8[static_cast<size_t>(idx) + dataOff] = v;
    }
    __syncthreads();
  }

  // (3) Scales at head (overwrites vacated int8 prefix).
  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8);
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

/// Dequant scales-first: scales at byte 0, int8 at dataOffsetBytes.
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
  const size_t dataOff = dataOffsetBytes(nRows, H);
  const float* __restrict__ scalesIn = reinterpret_cast<const float*>(i8);
  for (unsigned r = lane; r < nRows; r += stride) {
    scaleSmem[r] = scalesIn[r];
  }
  groupBarrier(stride);

  const int nIters = static_cast<int>((nElem + stride - 1) / stride);
  for (int iter = 0; iter < nIters; ++iter) {
    const int idx = static_cast<int>(nElem) - 1 - static_cast<int>(lane)
                  - iter * static_cast<int>(stride);
    Element e{};
    const bool active = idx >= 0;
    if (active) {
      const unsigned r = static_cast<unsigned>(idx) / H;
      const float v = static_cast<float>(i8[dataOff + static_cast<size_t>(idx)]) * scaleSmem[r];
      e = fromFloat<Element>(v);
    }
    groupBarrier(stride);
    if (active) {
      buf[idx] = e;
    }
    groupBarrier(stride);
  }
}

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
  const size_t dataOff = dataOffsetBytes(nRows, H);
  const float* __restrict__ scalesIn = reinterpret_cast<const float*>(i8);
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
      const float v = static_cast<float>(i8[dataOff + static_cast<size_t>(idx)]) * scaleSmem[r];
      e = fromFloat<Element>(v);
    }
    __syncthreads();
    if (active) {
      buf[idx] = e;
    }
    __syncthreads();
  }
}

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
