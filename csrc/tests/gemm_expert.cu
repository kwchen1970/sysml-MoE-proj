// Expert-shaped GEMM microbench (breakthrough GEMM lane, BT-GEMM-1).
//
// One GPU, no NVSHMEM, no scheduler. Every expert has its own weights, so the
// weight footprint (E * 3 * I * H bf16) streams from DRAM like the megakernel.
//   GEMM0 (gated): Y0[e] = (X0[e] Wu[e]^T + bu) * silu(X0[e] Wg[e]^T + bg)   M=EC, N=I, K=H
//   GEMM1:         Y1[e] = Y0[e] Wd[e]^T + bd                                M=EC, N=H, K=I
// Weights are stored [N][K] (K contiguous), i.e. col-major KxN as in the megakernel.
//
// Variants:
//   cur_*   : flashmoe::tile::CollectiveMainloop (cuBLASDx) with the production epilogues.
//   sm80_*  : CuTe SM80 multistage mainloop (cp.async, swizzled smem, ldmatrix,
//             smem->rmem double buffering, one __syncthreads per k-tile).
//   cublas_*: strided-batched cuBLAS GEMM only (no epilogue), the ceiling.
// All kernels are persistent: grid = min(tiles, ctasPerSM * SMs), tile = blockIdx + i*grid,
// tile order expert-major then (M tile, N tile) row-major, like idx2Coord.
//
// usage: gemm_expert [E] [EC] [H] [I] [runs]

#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#ifdef PFN_cuTensorMapEncodeTiled
#undef PFN_cuTensorMapEncodeTiled
#endif
#ifdef PFN_cuTensorMapEncodeIm2col
#undef PFN_cuTensorMapEncodeIm2col
#endif
#define PFN_cuTensorMapEncodeTiled PFN_cuTensorMapEncodeTiled_v12000
#define PFN_cuTensorMapEncodeIm2col PFN_cuTensorMapEncodeIm2col_v12000
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cublas_v2.h>

#include "../include/flashmoe/tile.cuh"
#include <cute/tensor.hpp>

using Element = __nv_bfloat16;
using Accum = float;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// ---------------------------------------------------------------------------
// Data init / checks
// ---------------------------------------------------------------------------
__global__ void randFill(Element* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    p[i] = __float2bfloat16(((h & 0xFFFFFF) / float(0xFFFFFF) * 2.f - 1.f) * scale);
  }
}

// both: [E][M][2I] (gate | up), bias [E][2I] -> out [E][M][I]
__global__ void refGated(const Element* both, const Element* bg, const Element* bu, Element* out,
                         int E, int M, int I) {
  const size_t n = (size_t)E * M * I;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
    const int i = idx % I;
    const size_t em = idx / I;
    const int e = em / M;
    const float g = __bfloat162float(both[em * 2 * I + i]) + __bfloat162float(bg[(size_t)e * I + i]);
    const float u = __bfloat162float(both[em * 2 * I + I + i]) + __bfloat162float(bu[(size_t)e * I + i]);
    out[idx] = __float2bfloat16(u * silu(g));
  }
}

__global__ void refBias(Element* c, const Element* bias, int E, int M, int N) {
  const size_t n = (size_t)E * M * N;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
    const int j = idx % N;
    const int e = idx / ((size_t)M * N);
    c[idx] = __float2bfloat16(__bfloat162float(c[idx]) + __bfloat162float(bias[(size_t)e * N + j]));
  }
}

// counts |a-b| > atol + rtol*|b| (the testFlashMoE isclose rule)
__global__ void mismatch(const Element* a, const Element* b, size_t n, float rtol, float atol,
                         unsigned long long* bad) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float x = __bfloat162float(a[i]);
    const float y = __bfloat162float(b[i]);
    if (!(fabsf(x - y) <= atol + rtol * fabsf(y))) ++local;
  }
  atomicAdd(bad, local);
}

// ---------------------------------------------------------------------------
// Current production tile (cuBLASDx CollectiveMainloop)
// ---------------------------------------------------------------------------
template <typename Tile, int MinB>
__global__ void __launch_bounds__(Tile::Threads::value, MinB)
kCurG0(const Element* __restrict__ X, const Element* __restrict__ W, const Element* __restrict__ bias,
       Element* __restrict__ Y, int E, int M, int N, int K) {
  using BLAS = typename Tile::BLAS;
  constexpr int bM = cublasdx::size_of<BLAS>::m;
  constexpr int bN = cublasdx::size_of<BLAS>::n;
  extern __shared__ __align__(16) cuda::std::byte wsG0[];
  constexpr Tile tile{};
  constexpr flashmoe::Converter<Accum, Element> loadConv{};
  constexpr flashmoe::Converter<Element, Accum> storeConv{};
  const int per = (M / bM) * (N / bN);
  for (int t = blockIdx.x; t < E * per; t += gridDim.x) {
    const int e = t / per;
    const int tileIdx = t % per;
    const Element* a = X + (size_t)e * M * K;
    const Element* bG = W + (size_t)e * 2 * N * K;
    const Element* bU = bG + (size_t)N * K;
    const Element* biasG = bias + (size_t)e * 2 * N;
    const Element* biasU = biasG + N;
    Element* c = Y + (size_t)e * M * N;
    const auto coord = flashmoe::tile::idx2Coord(M / bM, N / bN, tileIdx);
    auto accGate = BLAS::suggest_accumulator();
    auto accUp = BLAS::suggest_accumulator();
    tile.gated(wsG0, a, bG, bU, accGate, accUp, M, N, K, coord);
    const auto gD = flashmoe::tile::getBias<bM, bN>(biasG, M, N, cute::select<0, 1>(coord));
    auto d_frag = cublasdx::make_fragment_like<Element>(accGate.get_results());
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gD, d_frag, accGate);
    const auto c_frag = accGate.get_results();
    constexpr int n = cublasdx::size(c_frag);
    auto gate_act = cublasdx::make_fragment_like<Element>(accGate.get_results());
    for (int i = 0; i < n; ++i) gate_act(i) = storeConv(silu(c_frag(i) + loadConv(d_frag(i))));
    auto cv = accUp.get_results();
    const auto gV = flashmoe::tile::getBias<bM, bN>(biasU, M, N, cute::select<0, 1>(coord));
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gV, d_frag, accUp);
    for (int i = 0; i < n; ++i) d_frag(i) = storeConv((cv(i) + loadConv(d_frag(i))) * loadConv(gate_act(i)));
    auto gC = flashmoe::tile::getC<bM, bN, cublasdx::arrangement_of_v_c<BLAS>>(c, M, N, cute::select<0, 1>(coord));
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, gC, accUp);
    __syncthreads();
  }
}

template <typename Tile, int MinB>
__global__ void __launch_bounds__(Tile::Threads::value, MinB)
kCurG1(const Element* __restrict__ X, const Element* __restrict__ W, const Element* __restrict__ bias,
       Element* __restrict__ Y, int E, int M, int N, int K) {
  using BLAS = typename Tile::BLAS;
  constexpr int bM = cublasdx::size_of<BLAS>::m;
  constexpr int bN = cublasdx::size_of<BLAS>::n;
  extern __shared__ __align__(16) cuda::std::byte wsG1[];
  constexpr Tile tile{};
  constexpr flashmoe::Converter<Accum, Element> loadConv{};
  constexpr flashmoe::Converter<Element, Accum> storeConv{};
  const int per = (M / bM) * (N / bN);
  for (int t = blockIdx.x; t < E * per; t += gridDim.x) {
    const int e = t / per;
    const int tileIdx = t % per;
    const Element* a = X + (size_t)e * M * K;
    const Element* b = W + (size_t)e * N * K;
    Element* c = Y + (size_t)e * M * N;
    const auto coord = flashmoe::tile::idx2Coord(M / bM, N / bN, tileIdx);
    auto acc = BLAS::suggest_accumulator();
    tile(wsG1, a, b, acc, M, N, K, coord);
    const auto gD = flashmoe::tile::getBias<bM, bN>(bias + (size_t)e * N, M, N, cute::select<0, 1>(coord));
    auto d_frag = cublasdx::make_fragment_like<Element>(acc.get_results());
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gD, d_frag, acc);
    const auto c_frag = acc.get_results();
    constexpr int n = cublasdx::size(c_frag);
    for (int i = 0; i < n; ++i) d_frag(i) = storeConv(c_frag(i) + loadConv(d_frag(i)));
    // production non-fused GEMM1 path: rmem -> smem -> gmem
    auto gC = flashmoe::tile::getC<bM, bN, cublasdx::arrangement_of_v_c<BLAS>>(c, M, N, cute::select<0, 1>(coord));
    auto sC = cublasdx::make_tensor(reinterpret_cast<Element*>(wsG1), BLAS::suggest_layout_smem_c());
    __syncthreads();
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, sC, acc);
    __syncthreads();
    cublasdx::copy<BLAS, cublasdx::alignment_of<BLAS>::c>(sC, gC);
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// CuTe SM80 multistage mainloop
// ---------------------------------------------------------------------------
namespace sm80 {
using namespace cute;
using T = cutlass::bfloat16_t;

template <int BM_, int BN_, int BK_, int STAGES_, int WM_, int WN_, bool GATED_>
struct Cfg {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, kStages = STAGES_;
  static constexpr bool kGated = GATED_;
  static constexpr int kThreads = WM_ * WN_ * 32;
  static_assert(BK == 32 || BK == 64);
  static_assert(STAGES_ >= 2);
  using SmemAtom = cuda::std::conditional_t<BK == 64,
    decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{})),
    decltype(composition(Swizzle<2, 3, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}))>;
  using SmemA = decltype(tile_to_shape(SmemAtom{}, make_shape(Int<BM>{}, Int<BK>{}, Int<kStages>{})));
  using SmemB = decltype(tile_to_shape(SmemAtom{}, make_shape(Int<BN>{}, Int<BK>{}, Int<kStages>{})));
  static constexpr int kThrK = BK / 8;
  using G2S = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, T>{},
    Layout<Shape<Int<kThreads / kThrK>, Int<kThrK>>, Stride<Int<kThrK>, _1>>{},
    Layout<Shape<_1, _8>>{}));
  using MMA = decltype(make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{},
    Layout<Shape<Int<WM_>, Int<WN_>, _1>>{},
    Tile<Int<16 * WM_>, Int<16 * WN_>, _16>{}));
  using S2R = Copy_Atom<SM75_U32x4_LDSM_N, T>;
  static constexpr int kSmemA = cosize_v<SmemA>;
  static constexpr int kSmemB = cosize_v<SmemB>;
  static constexpr int kSmemBytes = (kSmemA + (kGated ? 2 : 1) * kSmemB) * sizeof(T);
};

// gA: (BM,BK,k) gB*: (BN,BK,k) gmem tiles. acc1 unused unless gated.
template <class C, class GA, class GB, class Acc>
__device__ __forceinline__
void mainloop(T* smem, const GA& gA, const GB& gB0, const GB& gB1, Acc& acc0, Acc& acc1, int kTiles) {
  constexpr bool G = C::kGated;
  constexpr int P = C::kStages;
  Tensor sA = make_tensor(make_smem_ptr(smem), typename C::SmemA{});
  Tensor sB0 = make_tensor(make_smem_ptr(smem + C::kSmemA), typename C::SmemB{});
  Tensor sB1 = make_tensor(make_smem_ptr(smem + C::kSmemA + C::kSmemB), typename C::SmemB{});

  typename C::G2S g2s;
  auto thrG2S = g2s.get_slice(threadIdx.x);
  Tensor tAgA = thrG2S.partition_S(gA);
  Tensor tAsA = thrG2S.partition_D(sA);
  Tensor tBgB0 = thrG2S.partition_S(gB0);
  Tensor tBsB0 = thrG2S.partition_D(sB0);
  Tensor tBgB1 = thrG2S.partition_S(gB1);
  Tensor tBsB1 = thrG2S.partition_D(sB1);

  typename C::MMA mma;
  auto thrMma = mma.get_slice(threadIdx.x);
  Tensor tCrA = thrMma.partition_fragment_A(sA(_, _, 0));
  Tensor tCrB0 = thrMma.partition_fragment_B(sB0(_, _, 0));
  Tensor tCrB1 = thrMma.partition_fragment_B(sB1(_, _, 0));

  auto s2rA = make_tiled_copy_A(typename C::S2R{}, mma);
  auto thrS2rA = s2rA.get_slice(threadIdx.x);
  Tensor tXsA = thrS2rA.partition_S(sA);
  Tensor tXrA = thrS2rA.retile_D(tCrA);
  auto s2rB = make_tiled_copy_B(typename C::S2R{}, mma);
  auto thrS2rB = s2rB.get_slice(threadIdx.x);
  Tensor tXsB0 = thrS2rB.partition_S(sB0);
  Tensor tXrB0 = thrS2rB.retile_D(tCrB0);
  Tensor tXsB1 = thrS2rB.partition_S(sB1);
  Tensor tXrB1 = thrS2rB.retile_D(tCrB1);

  clear(acc0);
  if constexpr (G) clear(acc1);

  int kNext = 0;
  int kCount = kTiles;
  CUTE_UNROLL
  for (int p = 0; p < P - 1; ++p) {
    if (kCount > 0) {
      copy(g2s, tAgA(_, _, _, kNext), tAsA(_, _, _, p));
      copy(g2s, tBgB0(_, _, _, kNext), tBsB0(_, _, _, p));
      if constexpr (G) copy(g2s, tBgB1(_, _, _, kNext), tBsB1(_, _, _, p));
    }
    cp_async_fence();
    --kCount;
    ++kNext;
  }

  int rd = 0;
  int wr = P - 1;
  Tensor tXsA_p = tXsA(_, _, _, rd);
  Tensor tXsB0_p = tXsB0(_, _, _, rd);
  Tensor tXsB1_p = tXsB1(_, _, _, rd);
  constexpr int KB = size<2>(tCrA);
  if constexpr (KB > 1) {
    cp_async_wait<P - 2>();
    __syncthreads();
    copy(s2rA, tXsA_p(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
    copy(s2rB, tXsB0_p(_, _, Int<0>{}), tXrB0(_, _, Int<0>{}));
    if constexpr (G) copy(s2rB, tXsB1_p(_, _, Int<0>{}), tXrB1(_, _, Int<0>{}));
  }

  CUTE_NO_UNROLL
  while (kCount > -(P - 1)) {
    CUTE_UNROLL
    for (int kb = 0; kb < KB; ++kb) {
      if (kb == KB - 1) {
        tXsA_p = tXsA(_, _, _, rd);
        tXsB0_p = tXsB0(_, _, _, rd);
        if constexpr (G) tXsB1_p = tXsB1(_, _, _, rd);
        cp_async_wait<P - 2>();
        __syncthreads();
      }
      const int kbn = (kb + 1) % KB;
      copy(s2rA, tXsA_p(_, _, kbn), tXrA(_, _, kbn));
      copy(s2rB, tXsB0_p(_, _, kbn), tXrB0(_, _, kbn));
      if constexpr (G) copy(s2rB, tXsB1_p(_, _, kbn), tXrB1(_, _, kbn));
      if (kb == 0) {
        if (kCount > 0) {
          copy(g2s, tAgA(_, _, _, kNext), tAsA(_, _, _, wr));
          copy(g2s, tBgB0(_, _, _, kNext), tBsB0(_, _, _, wr));
          if constexpr (G) copy(g2s, tBgB1(_, _, _, kNext), tBsB1(_, _, _, wr));
        }
        cp_async_fence();
        --kCount;
        ++kNext;
        wr = rd;
        rd = (rd == P - 1) ? 0 : rd + 1;
      }
      gemm(mma, tCrA(_, _, kb), tCrB0(_, _, kb), acc0);
      if constexpr (G) gemm(mma, tCrA(_, _, kb), tCrB1(_, _, kb), acc1);
    }
  }
  cp_async_wait<0>();
  __syncthreads();
}

template <class C>
__device__ __forceinline__ auto gTileA(const Element* p, int M, int K, int mt) {
  Tensor m = make_tensor(make_gmem_ptr(reinterpret_cast<const T*>(p)), make_shape(M, K), make_stride(K, _1{}));
  return local_tile(m, make_shape(Int<C::BM>{}, Int<C::BK>{}), make_coord(mt, _));
}
template <class C>
__device__ __forceinline__ auto gTileB(const Element* p, int N, int K, int nt) {
  Tensor m = make_tensor(make_gmem_ptr(reinterpret_cast<const T*>(p)), make_shape(N, K), make_stride(K, _1{}));
  return local_tile(m, make_shape(Int<C::BN>{}, Int<C::BK>{}), make_coord(nt, _));
}

template <class C, int MinB>
__global__ void __launch_bounds__(C::kThreads, MinB)
kG1(const Element* __restrict__ X, const Element* __restrict__ W, const Element* __restrict__ bias,
    Element* __restrict__ Y, int E, int M, int N, int K) {
  extern __shared__ __align__(128) uint8_t smemG1[];
  T* smem = reinterpret_cast<T*>(smemG1);
  const int tilesN = N / C::BN;
  const int per = (M / C::BM) * tilesN;
  typename C::MMA mma;
  auto thrMma = mma.get_slice(threadIdx.x);
  auto acc = partition_fragment_C(mma, Shape<Int<C::BM>, Int<C::BN>>{});
  for (int t = blockIdx.x; t < E * per; t += gridDim.x) {
    const int e = t / per;
    const int r = t % per;
    const int mt = r / tilesN;
    const int nt = r % tilesN;
    auto gA = gTileA<C>(X + (size_t)e * M * K, M, K, mt);
    auto gB = gTileB<C>(W + (size_t)e * N * K, N, K, nt);
    mainloop<C>(smem, gA, gB, gB, acc, acc, K / C::BK);
    Tensor mC = make_tensor(make_gmem_ptr(Y + (size_t)e * M * N), make_shape(M, N), make_stride(N, _1{}));
    Tensor gC = local_tile(mC, Shape<Int<C::BM>, Int<C::BN>>{}, make_coord(mt, nt));
    Tensor mD = make_tensor(make_gmem_ptr(bias + (size_t)e * N), make_shape(M, N), make_stride(_0{}, _1{}));
    Tensor gD = local_tile(mD, Shape<Int<C::BM>, Int<C::BN>>{}, make_coord(mt, nt));
    Tensor tCgC = thrMma.partition_C(gC);
    Tensor tCgD = thrMma.partition_C(gD);
    CUTE_UNROLL
    for (int i = 0; i < size(acc); i += 2) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&tCgD(i)));
      *reinterpret_cast<__nv_bfloat162*>(&tCgC(i)) =
        __float22bfloat162_rn(make_float2(acc(i) + bv.x, acc(i + 1) + bv.y));
    }
  }
}

template <class C, int MinB>
__global__ void __launch_bounds__(C::kThreads, MinB)
kG0(const Element* __restrict__ X, const Element* __restrict__ W, const Element* __restrict__ bias,
    Element* __restrict__ Y, int E, int M, int N, int K) {
  extern __shared__ __align__(128) uint8_t smemG0[];
  T* smem = reinterpret_cast<T*>(smemG0);
  const int tilesN = N / C::BN;
  const int per = (M / C::BM) * tilesN;
  typename C::MMA mma;
  auto thrMma = mma.get_slice(threadIdx.x);
  auto accG = partition_fragment_C(mma, Shape<Int<C::BM>, Int<C::BN>>{});
  auto accU = partition_fragment_C(mma, Shape<Int<C::BM>, Int<C::BN>>{});
  for (int t = blockIdx.x; t < E * per; t += gridDim.x) {
    const int e = t / per;
    const int r = t % per;
    const int mt = r / tilesN;
    const int nt = r % tilesN;
    const Element* wG = W + (size_t)e * 2 * N * K;
    auto gA = gTileA<C>(X + (size_t)e * M * K, M, K, mt);
    auto gBg = gTileB<C>(wG, N, K, nt);
    auto gBu = gTileB<C>(wG + (size_t)N * K, N, K, nt);
    mainloop<C>(smem, gA, gBg, gBu, accG, accU, K / C::BK);
    Tensor mC = make_tensor(make_gmem_ptr(Y + (size_t)e * M * N), make_shape(M, N), make_stride(N, _1{}));
    Tensor gC = local_tile(mC, Shape<Int<C::BM>, Int<C::BN>>{}, make_coord(mt, nt));
    const Element* bG = bias + (size_t)e * 2 * N;
    Tensor mDg = make_tensor(make_gmem_ptr(bG), make_shape(M, N), make_stride(_0{}, _1{}));
    Tensor mDu = make_tensor(make_gmem_ptr(bG + N), make_shape(M, N), make_stride(_0{}, _1{}));
    Tensor tCgC = thrMma.partition_C(gC);
    Tensor tCgDg = thrMma.partition_C(local_tile(mDg, Shape<Int<C::BM>, Int<C::BN>>{}, make_coord(mt, nt)));
    Tensor tCgDu = thrMma.partition_C(local_tile(mDu, Shape<Int<C::BM>, Int<C::BN>>{}, make_coord(mt, nt)));
    CUTE_UNROLL
    for (int i = 0; i < size(accG); i += 2) {
      const float2 bg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&tCgDg(i)));
      const float2 bu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&tCgDu(i)));
      // match production rounding: silu(gate) is rounded to bf16 before the multiply
      const float g0 = __bfloat162float(__float2bfloat16(silu(accG(i) + bg.x)));
      const float g1 = __bfloat162float(__float2bfloat16(silu(accG(i + 1) + bg.y)));
      *reinterpret_cast<__nv_bfloat162*>(&tCgC(i)) =
        __float22bfloat162_rn(make_float2((accU(i) + bu.x) * g0, (accU(i + 1) + bu.y) * g1));
    }
  }
}
} // namespace sm80

// ---------------------------------------------------------------------------
// Host harness
// ---------------------------------------------------------------------------
struct Bufs {
  int E, M, H, I;
  Element *X0, *Wgu, *b0, *Y0, *Wd, *b1, *Y1, *refBoth, *refY0, *refY1;
  unsigned long long* bad;
};

static int gSMs = 108;
static int gRuns = 20;
static cublasHandle_t gBlas;

template <typename Launch>
float timeMs(Launch&& launch) {
  for (int i = 0; i < 3; ++i) launch();
  CK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int i = 0; i < gRuns; ++i) launch();
  cudaEventRecord(b);
  CK(cudaEventSynchronize(b));
  float ms = 0;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms / gRuns;
}

double errPct(const Element* out, const Element* ref, size_t n, unsigned long long* bad) {
  CK(cudaMemset(bad, 0, sizeof(unsigned long long)));
  mismatch<<<1024, 256>>>(out, ref, n, 8e-2f, 8e-3f, bad);
  unsigned long long h = 0;
  CK(cudaMemcpy(&h, bad, sizeof(h), cudaMemcpyDeviceToHost));
  return 100.0 * (double)h / (double)n;
}

template <typename K>
void report(const char* name, const char* gemm, K kernel, int threads, int smem, int ctasPerSM, int tiles,
            float ms, double flops, double err) {
  cudaFuncAttributes fa{};
  cudaFuncGetAttributes(&fa, kernel);
  int bps = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kernel, threads, smem);
  const int used = std::min(bps, ctasPerSM);
  printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.1f,%.1f,%.4f\n", name, gemm, threads, fa.numRegs,
         (int)fa.localSizeBytes, smem, bps, used, used * threads / 32, tiles, ms, flops / (ms * 1e9),
         100.0 * flops / (ms * 1e9) / 312.0, err);
  fflush(stdout);
}

template <typename K>
int prep(K kernel, int threads, int smem, int ctasPerSM, int tiles) {
  CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int bps = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kernel, threads, smem));
  if (bps == 0) {
    printf("kernel does not fit (smem %d)\n", smem);
    exit(1);
  }
  return std::min(tiles, std::min(bps, ctasPerSM) * gSMs);
}

template <int bM, int bN, int bK, int pS, int threads, int MinB>
void runCurG0(const char* name, Bufs& b, int ctasPerSM) {
  using Tile = flashmoe::tile::CollectiveMainloop<bM, bN, bK, 800, Element, Accum, threads, pS>;
  constexpr int smem = Tile::SharedSizeABGated::value;
  auto k = kCurG0<Tile, MinB>;
  const int tiles = b.E * (b.M / bM) * (b.I / bN);
  const int blocks = prep(k, threads, smem, ctasPerSM, tiles);
  auto launch = [&] { k<<<blocks, threads, smem>>>(b.X0, b.Wgu, b.b0, b.Y0, b.E, b.M, b.I, b.H); };
  const float ms = timeMs(launch);
  CK(cudaMemset(b.Y0, 0, sizeof(Element) * b.E * b.M * b.I));
  launch();
  CK(cudaDeviceSynchronize());
  const double err = errPct(b.Y0, b.refY0, (size_t)b.E * b.M * b.I, b.bad);
  report(name, "G0", k, threads, smem, ctasPerSM, tiles, ms, 4.0 * b.E * b.M * b.I * b.H, err);
}

template <int bM, int bN, int bK, int pS, int threads, int MinB>
void runCurG1(const char* name, Bufs& b, int ctasPerSM) {
  using Tile = flashmoe::tile::CollectiveMainloop<bM, bN, bK, 800, Element, Accum, threads, pS>;
  constexpr int smem = cute::max(Tile::SharedSizeAB::value, Tile::SharedSizeC::value);
  auto k = kCurG1<Tile, MinB>;
  const int tiles = b.E * (b.M / bM) * (b.H / bN);
  const int blocks = prep(k, threads, smem, ctasPerSM, tiles);
  auto launch = [&] { k<<<blocks, threads, smem>>>(b.refY0, b.Wd, b.b1, b.Y1, b.E, b.M, b.H, b.I); };
  const float ms = timeMs(launch);
  CK(cudaMemset(b.Y1, 0, sizeof(Element) * b.E * b.M * b.H));
  launch();
  CK(cudaDeviceSynchronize());
  const double err = errPct(b.Y1, b.refY1, (size_t)b.E * b.M * b.H, b.bad);
  report(name, "G1", k, threads, smem, ctasPerSM, tiles, ms, 2.0 * b.E * b.M * b.I * b.H, err);
}

template <int BM, int BN, int BK, int ST, int WM, int WN, int MinB>
void runNewG0(const char* name, Bufs& b, int ctasPerSM) {
  using C = sm80::Cfg<BM, BN, BK, ST, WM, WN, true>;
  constexpr int smem = C::kSmemBytes;
  auto k = sm80::kG0<C, MinB>;
  const int tiles = b.E * (b.M / BM) * (b.I / BN);
  const int blocks = prep(k, C::kThreads, smem, ctasPerSM, tiles);
  auto launch = [&] { k<<<blocks, C::kThreads, smem>>>(b.X0, b.Wgu, b.b0, b.Y0, b.E, b.M, b.I, b.H); };
  const float ms = timeMs(launch);
  CK(cudaMemset(b.Y0, 0, sizeof(Element) * b.E * b.M * b.I));
  launch();
  CK(cudaDeviceSynchronize());
  const double err = errPct(b.Y0, b.refY0, (size_t)b.E * b.M * b.I, b.bad);
  report(name, "G0", k, C::kThreads, smem, ctasPerSM, tiles, ms, 4.0 * b.E * b.M * b.I * b.H, err);
}

template <int BM, int BN, int BK, int ST, int WM, int WN, int MinB>
void runNewG1(const char* name, Bufs& b, int ctasPerSM) {
  using C = sm80::Cfg<BM, BN, BK, ST, WM, WN, false>;
  constexpr int smem = C::kSmemBytes;
  auto k = sm80::kG1<C, MinB>;
  const int tiles = b.E * (b.M / BM) * (b.H / BN);
  const int blocks = prep(k, C::kThreads, smem, ctasPerSM, tiles);
  auto launch = [&] { k<<<blocks, C::kThreads, smem>>>(b.refY0, b.Wd, b.b1, b.Y1, b.E, b.M, b.H, b.I); };
  const float ms = timeMs(launch);
  CK(cudaMemset(b.Y1, 0, sizeof(Element) * b.E * b.M * b.H));
  launch();
  CK(cudaDeviceSynchronize());
  const double err = errPct(b.Y1, b.refY1, (size_t)b.E * b.M * b.H, b.bad);
  report(name, "G1", k, C::kThreads, smem, ctasPerSM, tiles, ms, 2.0 * b.E * b.M * b.I * b.H, err);
}

// row-major C[M][N] = X[M][K] * W[N][K]^T  ==  col-major C^T(N x M) = W^T... -> op(A)=T on W (ld K)
void blasBatched(const Element* W, long long strideW, const Element* X, long long strideX, Element* C,
                 long long strideC, int M, int N, int K, int E) {
  const float one = 1.f, zero = 0.f;
  cublasStatus_t s = cublasGemmStridedBatchedEx(gBlas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
    W, CUDA_R_16BF, K, strideW, X, CUDA_R_16BF, K, strideX, &zero, C, CUDA_R_16BF, N, strideC, E,
    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (s != CUBLAS_STATUS_SUCCESS) {
    printf("cublas %d\n", (int)s);
    exit(1);
  }
}

int main(int argc, char** argv) {
  int E = argc > 1 ? atoi(argv[1]) : 32;
  int M = argc > 2 ? atoi(argv[2]) : 256;
  int H = argc > 3 ? atoi(argv[3]) : 2048;
  int I = argc > 4 ? atoi(argv[4]) : 2048;
  gRuns = argc > 5 ? atoi(argv[5]) : 20;
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  // cudaDeviceProp fields are unreliable with this header mix (reports 1 SM); query attributes.
  CK(cudaDeviceGetAttribute(&gSMs, cudaDevAttrMultiProcessorCount, 0));
  int l2 = 0;
  CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  printf("# gpu %s sms %d l2 %d MiB  E %d EC %d H %d I %d runs %d\n", prop.name, gSMs,
         l2 >> 20, E, M, H, I, gRuns);
  printf("# weights %.1f MiB (streamed), activations X0 %.1f MiB\n",
         3.0 * E * H * I * 2 / 1048576.0, (double)E * M * H * 2 / 1048576.0);
  cublasCreate(&gBlas);

  Bufs b{E, M, H, I};
  const size_t nX0 = (size_t)E * M * H, nW = (size_t)E * I * H, nY0 = (size_t)E * M * I, nY1 = (size_t)E * M * H;
  CK(cudaMalloc(&b.X0, nX0 * 2));
  CK(cudaMalloc(&b.Wgu, 2 * nW * 2));
  CK(cudaMalloc(&b.b0, (size_t)E * 2 * I * 2));
  CK(cudaMalloc(&b.Y0, nY0 * 2));
  CK(cudaMalloc(&b.Wd, nW * 2));
  CK(cudaMalloc(&b.b1, (size_t)E * H * 2));
  CK(cudaMalloc(&b.Y1, nY1 * 2));
  CK(cudaMalloc(&b.refBoth, 2 * nY0 * 2));
  CK(cudaMalloc(&b.refY0, nY0 * 2));
  CK(cudaMalloc(&b.refY1, nY1 * 2));
  CK(cudaMalloc(&b.bad, sizeof(unsigned long long)));
  // scales keep |acc| ~ O(1) so the 8e-2 relative check is meaningful
  randFill<<<2048, 256>>>(b.X0, nX0, 1u, 1.0f);
  randFill<<<2048, 256>>>(b.Wgu, 2 * nW, 2u, 1.0f / sqrtf((float)H));
  randFill<<<2048, 256>>>(b.b0, (size_t)E * 2 * I, 3u, 0.5f);
  randFill<<<2048, 256>>>(b.Wd, nW, 4u, 1.0f / sqrtf((float)I));
  randFill<<<2048, 256>>>(b.b1, (size_t)E * H, 5u, 0.5f);
  CK(cudaDeviceSynchronize());

  // references (cuBLAS + elementwise). b0 is [E][2I]: gate bias then up bias per expert.
  {
    blasBatched(b.Wgu, 2LL * I * H, b.X0, (long long)M * H, b.refBoth, 2LL * M * I, M, 2 * I, H, E);
    CK(cudaDeviceSynchronize());
    // refGated wants bg/bu as [E][I] with stride I; build compact copies
    Element *bg, *bu;
    CK(cudaMalloc(&bg, (size_t)E * I * 2));
    CK(cudaMalloc(&bu, (size_t)E * I * 2));
    CK(cudaMemcpy2D(bg, I * 2, b.b0, 2 * I * 2, I * 2, E, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2D(bu, I * 2, b.b0 + I, 2 * I * 2, I * 2, E, cudaMemcpyDeviceToDevice));
    refGated<<<2048, 256>>>(b.refBoth, bg, bu, b.refY0, E, M, I);
    blasBatched(b.Wd, (long long)H * I, b.refY0, (long long)M * I, b.refY1, (long long)M * H, M, H, I, E);
    refBias<<<2048, 256>>>(b.refY1, b.b1, E, M, H);
    CK(cudaDeviceSynchronize());
    cudaFree(bg);
    cudaFree(bu);
  }

  printf("kernel,gemm,threads,regs,localB,smem,bps,ctasPerSM,warpsPerSM,tiles,ms,tflops,pctPeak,err_pct\n");
  {
    const double f0 = 4.0 * E * M * I * H, f1 = 2.0 * E * M * I * H;
    float ms0 = timeMs([&] {
      blasBatched(b.Wgu, 2LL * I * H, b.X0, (long long)M * H, b.refBoth, 2LL * M * I, M, 2 * I, H, E);
    });
    printf("cublas_g0_noepi,G0,0,0,0,0,0,0,0,0,%.4f,%.1f,%.1f,0\n", ms0, f0 / (ms0 * 1e9), 100 * f0 / (ms0 * 1e9) / 312.0);
    float ms1 = timeMs([&] {
      blasBatched(b.Wd, (long long)H * I, b.refY0, (long long)M * I, b.Y1, (long long)M * H, M, H, I, E);
    });
    printf("cublas_g1_noepi,G1,0,0,0,0,0,0,0,0,%.4f,%.1f,%.1f,0\n", ms1, f1 / (ms1 * 1e9), 100 * f1 / (ms1 * 1e9) / 312.0);
    fflush(stdout);
  }

  // ---- production tiles (EPI47F 1-GPU config: G0 shared-A 128x64x64 pS0=2, G1 128x128x64 pS1=1, 128 thr, 2 CTA/SM)
  runCurG0<128, 64, 64, 2, 128, 1>("cur_g0_prod", b, 2);
  runCurG1<128, 128, 64, 1, 128, 1>("cur_g1_prod", b, 2);
  runCurG1<128, 128, 64, 2, 128, 1>("cur_g1_ps2", b, 2);
  // cuBLASDx at bK=32: same 64 KB with 4 stages (G0, G1) and same 32 KB as prod G1 with 2 stages
  runCurG0<128, 64, 32, 4, 128, 1>("cur_g0_k32s4", b, 2);
  runCurG1<128, 128, 32, 4, 128, 1>("cur_g1_k32s4", b, 2);
  runCurG1<128, 128, 32, 2, 128, 1>("cur_g1_k32s2", b, 2);

  // ---- CuTe SM80 multistage, 4 warps (same thread count as production)
  runNewG0<128, 64, 32, 4, 2, 2, 2>("sm80_g0_4w_k32s4", b, 2);
  runNewG0<128, 64, 64, 2, 2, 2, 2>("sm80_g0_4w_k64s2", b, 2);
  runNewG0<128, 64, 32, 3, 2, 2, 2>("sm80_g0_4w_k32s3", b, 2);
  runNewG1<128, 128, 32, 4, 2, 2, 2>("sm80_g1_4w_k32s4", b, 2);
  runNewG1<128, 128, 64, 2, 2, 2, 2>("sm80_g1_4w_k64s2", b, 2);
  runNewG1<128, 128, 32, 3, 2, 2, 2>("sm80_g1_4w_k32s3", b, 2);
  runNewG1<128, 128, 32, 2, 2, 2, 2>("sm80_g1_4w_k32s2", b, 2);

  // ---- CuTe SM80 multistage, 8 warps x 2 CTA/SM = 16 warps/SM (regs capped at 128)
  runNewG0<128, 64, 32, 4, 4, 2, 2>("sm80_g0_8w_k32s4", b, 2);
  runNewG0<128, 64, 64, 2, 4, 2, 2>("sm80_g0_8w_k64s2", b, 2);
  runNewG1<128, 128, 32, 4, 2, 4, 2>("sm80_g1_8w_k32s4", b, 2);
  runNewG1<128, 128, 64, 2, 2, 4, 2>("sm80_g1_8w_k64s2", b, 2);
  runNewG1<128, 128, 32, 4, 4, 2, 2>("sm80_g1_8w42_k32s4", b, 2);

  // ---- production tile with 256 threads (cuBLASDx BlockDim<256>)
  runCurG0<128, 64, 64, 2, 256, 2>("cur_g0_t256", b, 2);
  runCurG1<128, 128, 64, 1, 256, 2>("cur_g1_t256", b, 2);

  CK(cudaDeviceSynchronize());
  printf("DONE\n");
  return 0;
}
