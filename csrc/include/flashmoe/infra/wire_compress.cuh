/******************************************************************************
 * Wire compression for inter-node FlashMoE dispatch/return payloads.
 *
 * Layout (contiguous, 16 B aligned put size):
 *   int8_t data[nRows * H]
 *   float  scales[nRows]     // per-row absmax / 127
 *
 * GEMM/combine still see bf16: cast at put (quantize) and after get (dequant).
 * Compile with -DFLASHMOE_WIRE_COMPRESS=1. NVLink / local paths are untouched.
 ******************************************************************************/
#ifndef FLASHMOE_WIRE_COMPRESS_CUH
#define FLASHMOE_WIRE_COMPRESS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#ifndef FLASHMOE_WIRE_COMPRESS
#define FLASHMOE_WIRE_COMPRESS 0
#endif

namespace flashmoe::wire {

__host__ __device__ __forceinline__
constexpr bool enabled() {
  return FLASHMOE_WIRE_COMPRESS != 0;
}

__host__ __device__ __forceinline__
constexpr size_t payloadBytes(const unsigned nRows, const unsigned H) {
  const size_t raw = static_cast<size_t>(nRows) * static_cast<size_t>(H)
                   + static_cast<size_t>(nRows) * sizeof(float);
  return (raw + 15u) & ~static_cast<size_t>(15);
}

__host__ __device__ __forceinline__
constexpr size_t scaleScratchBytes(const unsigned maxRows) {
  return static_cast<size_t>(maxRows) * sizeof(float);
}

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

/// CTA-cooperative: bf16/half [nRows,H] -> int8 + scales in-place. scaleSmem length >= nRows.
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
  for (size_t idx = threadIdx.x; idx < nElem; idx += threads) {
    const unsigned r = static_cast<unsigned>(idx / H);
    const float v = toFloat(buf[idx]);
    int q = __float2int_rn(v / scaleSmem[r]);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    i8[idx] = static_cast<int8_t>(q);
  }
  __syncthreads();

  auto* __restrict__ scalesOut = reinterpret_cast<float*>(i8 + nElem);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scalesOut[r] = scaleSmem[r];
  }
  __syncthreads();
}

/// Group-cooperative in-place dequant (warp or CTA). scaleSmem length >= nRows.
/// Safe against overlapping int8/scale/bf16 regions by parking scales in smem first.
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
  const float* __restrict__ scalesIn = reinterpret_cast<const float*>(i8 + nElem);
  for (unsigned r = lane; r < nRows; r += stride) {
    scaleSmem[r] = scalesIn[r];
  }
  if (stride >= 32) {
    __syncwarp();
  }
  // Full CTA path uses __syncthreads at caller when stride == blockDim.
  // Expand high→low so unread int8 is not overwritten.
  for (int idx = static_cast<int>(nElem) - 1 - static_cast<int>(lane);
       idx >= 0;
       idx -= static_cast<int>(stride)) {
    const unsigned r = static_cast<unsigned>(idx) / H;
    const float v = static_cast<float>(i8[idx]) * scaleSmem[r];
    buf[idx] = fromFloat<Element>(v);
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
  if (nRows == 0) return;
  auto* __restrict__ i8 = reinterpret_cast<int8_t*>(buf);
  const size_t nElem = static_cast<size_t>(nRows) * H;
  const float* __restrict__ scalesIn = reinterpret_cast<const float*>(i8 + nElem);
  for (unsigned r = threadIdx.x; r < nRows; r += threads) {
    scaleSmem[r] = scalesIn[r];
  }
  __syncthreads();
  for (int idx = static_cast<int>(nElem) - 1 - static_cast<int>(threadIdx.x);
       idx >= 0;
       idx -= static_cast<int>(threads)) {
    const unsigned r = static_cast<unsigned>(idx) / H;
    const float v = static_cast<float>(i8[idx]) * scaleSmem[r];
    buf[idx] = fromFloat<Element>(v);
  }
  __syncthreads();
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
