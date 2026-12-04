/******************************************************************************
 * Copyright (c) 2026, Osayamen Jonathan Aimuyo.
 ******************************************************************************/
//
// Created by osayamen on 12/25/25.
//

#ifndef FLASHMOE_TILE_CUH
#define FLASHMOE_TILE_CUH
#include <cublasdx.hpp>
#include <cutlass/numeric_conversion.h>

namespace flashmoe::heuristics {
  template<int M, int Arch>
  consteval int getTileM() {
    static_assert(M >= 16);
    constexpr int cap = (Arch >= 900 && M >= 4096) ? 256 : 128;

    for (const int t : {128, 96, 64, 48, 32, 16}) {
      if (t <= cap && t <= M && (M % t == 0)) {
        return t;
      }
    }
    return 16;
  }
  template<int M, int Arch>
  consteval int getMoETileM() {
    if constexpr (Arch >= 900 && M >= 4096 && M % 2 == 0) {
      return 256;
    }
    if (M >= 128) {
      return 128;
    }
    if (M >= 64 && M < 128) {
      return 64;
    }
    if (M >= 32 && M < 64) {
      return 32;
    }
    return 16;
  }
  template<int N, typename Element>
  consteval int getTileN() {
    static_assert(N > 0 && N % 8 == 0);
    constexpr int cap = (sizeof(Element) <= 2) ? 128 : 64;

    for (const int t : {128, 96, 64, 48, 32, 24, 16, 8}) {
      if (t <= cap && t <= N && (N % t == 0)) {
        return t;
      }
    }
    return 8;
  }
  template<int N, int cap>
  consteval int getGateTileN() {
    static_assert(N > 0 && N % 8 == 0);

    for (const int t : {128, 96, 64, 48, 32, 24, 16, 8}) {
      if (t <= cap && t <= N && (N % t == 0)) {
        return t;
      }
    }
    return 8;
  }

  template<int K, typename Element>
  consteval int getGateTileK() {
    static_assert(K > 0 && K % 16 == 0);
    constexpr int cap = cuda::std::is_same_v<Element, double> ? 32 : 64;
    for (const int t : {128, 96, 64, 48, 32, 24, 16}) {
      if (t <= cap && t <= K && (K % t == 0)) {
        return t;
      }
    }
    return 16;
  }

  template<int K, int cap>
  consteval int getTileK() {
    static_assert(K > 0 && K % 16 == 0);
    for (const int t : {128, 96, 64, 48, 32, 24, 16}) {
      if (t <= cap && t <= K && (K % t == 0)) {
        return t;
      }
    }
    return 16;
  }

  template<int K, int bK, int Arch>
  consteval int getPipeStages() {
    static_assert(K % bK == 0);
    constexpr int cap = (Arch>= 900 ? 3 : Arch >= 800 ? 2 : 1);
    constexpr int stages = K / bK;
    return stages >= cap ? cap : stages;
  }
}

namespace flashmoe
{
  enum class CombineMode {
    single, // top k = 1
    plural // top k > 1
  };
  enum class MLPMatmulType {
    gated = 0,
    vanilla = 1
  };
  template<int m>
  consteval MLPMatmulType defineMLPType() {
    static_assert(m == 0 || m == 1, "Invalid MLPMatmulType enum value");
    if constexpr(m == 0) {
      return MLPMatmulType::gated;
    }
    else {
      return MLPMatmulType::vanilla;
    }
  }
  template<int t>
  struct DataType {
    static_assert(t >= 0 && t < 4, "Invalid datatype constant");
  };

  template<>
  struct DataType<0> {
    using Type = __nv_bfloat16;
  };
  template<>
  struct DataType<1> {
    using Type = __half;
  };
  template<>
  struct DataType<2> {
    using Type = float;
  };
  template<>
  struct DataType<3> {
    using Type = double;
  };

  template <typename T, typename S>
  struct Converter {
    __device__ auto operator()(const S& x) const {
      return static_cast<T>(x);
    }
  };

  template <>
  struct Converter<__half, float> {
    __device__ auto operator()(const float& x) const {
      return __float2half(x);
    }
  };

  template <>
  struct Converter<float, __half> {
    __device__ auto operator()(const __half& x) const {
      return __half2float(x);
    }
  };

  template <>
  struct Converter<__nv_bfloat16, float> {
    __device__ auto operator()(const float& x) const {
      return __float2bfloat16(x);
    }
  };

  template <>
  struct Converter<float, __nv_bfloat16> {
    __device__ auto operator()(const __nv_bfloat16& x) const {
      return __bfloat162float(x);
    }
  };

  template <>
  struct Converter<float2, __half2> {
    __device__ auto operator()(const __half2& x) const {
      return __half22float2(x);
    }
  };

  template <>
  struct Converter<__half2, float2> {
    __device__ auto operator()(const float2& x) const {
      return __float22half2_rn(x);
    }
  };

  template <>
  struct Converter<float2, __nv_bfloat162> {
    __device__ auto operator()(const __nv_bfloat162& x) const {
      return __bfloat1622float2(x);
    }
  };

  template <>
  struct Converter<__nv_bfloat162, float2> {
    __device__ auto operator()(const float2& x) const {
      return __float22bfloat162_rn(x);
    }
  };

  template <>
  struct Converter<float, double> {
    __device__ auto operator()(const double& x) const {
      return __double2float_rn(x);
    }
  };

  template <>
  struct Converter<cublasdx::tfloat32_t, float> {
    __device__ auto operator()(const float& x) const {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      uint32_t storage = cuda::std::bit_cast<uint32_t>(x);
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(storage) : "r"(storage));
      return cuda::std::bit_cast<cublasdx::tfloat32_t>(storage);
#else
      constexpr cutlass::NumericConverter<cutlass::tfloat32_t, float> c{};
      return cuda::std::bit_cast<cublasdx::tfloat32_t>(c(x));
#endif
    }
  };


  template <class T>
  struct isTensor : cuda::std::false_type {
  };

  template <class Engine, class Layout>
  struct isTensor<cute::Tensor<Engine, Layout>> : cuda::std::true_type {
  };

  template <class Engine, class Layout>
  struct isTensor<const cute::Tensor<Engine, Layout>> : cuda::std::true_type {
  };
}

namespace flashmoe::tile
{
  constexpr int MAX_ALIGN = 16;

  template <int N>
  __device__ __forceinline__
  void cpWait() {
    cute::cp_async_wait<N>();
    __syncthreads();
  }

  __device__ __forceinline__
  void cpFence() {
    cute::cp_async_fence();
  }

  __device__ __forceinline__
  constexpr auto idx2Coord(const int& tilesM, const int& tilesN, const int& tileIdx) {
    const auto tileCoord = cute::idx2crd(tileIdx, cute::make_shape(tilesM, tilesN),
                                         cute::make_stride(tilesN, cute::_1{}));
    return cute::make_coord(cute::get<0>(tileCoord), cute::get<1>(tileCoord), cute::_);
  }

  template <int tRow, int tCol, cublasdx::arrangement ar, typename Element, typename TileCoord>
  __device__ __forceinline__
  constexpr auto get(const Element* __restrict__ const& p, const int& nRow, const int& nCol,
                     const TileCoord& tileCoord) {
    const auto stride = cute::conditional_return<ar == cublasdx::row_major>
      (cute::make_stride(nCol, cute::_1{}), cute::make_stride(cute::_1{}, nRow));
    const auto m = cute::make_tensor(cute::make_gmem_ptr(p),
                                     cute::make_layout(cute::make_shape(nRow, nCol), stride));
    return cute::local_tile(m, cute::Shape<cute::Int<tRow>, cute::Int<tCol>>{}, tileCoord);
  }

  template <int tRow, int tCol, cublasdx::arrangement ar, typename Element, typename TileCoord>
  __device__ __forceinline__
  constexpr auto getC(Element* __restrict__ const& p, const int& nRow, const int& nCol, const TileCoord& tileCoord) {
    const auto stride = cute::conditional_return<ar == cublasdx::row_major>
      (cute::make_stride(nCol, cute::_1{}), cute::make_stride(cute::_1{}, nRow));
    auto m = cute::make_tensor(cute::make_gmem_ptr(p),
                               cute::make_layout(cute::make_shape(nRow, nCol), stride));
    return cute::local_tile(m, cute::Shape<cute::Int<tRow>, cute::Int<tCol>>{}, tileCoord);
  }

  template <int bM, int bN, typename Element, typename TileCoord>
  __device__ __forceinline__
  constexpr auto getBias(const Element* __restrict__ const& bias, const int& M, const int& N,
                         const TileCoord& tileCoord) {
    // broadcast from {1, N} -> {M, N}
    const auto mD = cute::make_tensor(cute::make_gmem_ptr(bias),
                                      cute::make_layout(cute::make_shape(M, N), cute::Stride<cute::_0, cute::_1>{}));
    return cute::local_tile(mD, cute::Shape<cute::Int<bM>, cute::Int<bN>>{}, cute::select<0, 1>(tileCoord));
  }

  template <int offset, typename Tensor, typename Element>
  __device__ __forceinline__
  void update_buffer(Tensor& tensor, Element* __restrict__ const& base_ptr, const int& stage) {
    tensor.data() = base_ptr + (stage * offset);
  }

  template <int stage, int offset, typename Tensor, typename Element>
  __device__ __forceinline__
  void update_buffer(Tensor& tensor, Element* __restrict__ const& base_ptr) {
    tensor.data() = base_ptr + (stage * offset);
  }

  template <cublasdx::arrangement ar, int bM, int bK>
  constexpr int ldA = ar == cublasdx::row_major ? bK : bM;
  template <cublasdx::arrangement br, int bK, int bN>
  constexpr int ldB = br == cublasdx::col_major ? bK : bN;
  template <cublasdx::arrangement cr, int bM, int bN>
  constexpr int ldC = cr == cublasdx::row_major ? bN : bM;

  template <
    int bM, int bN, int bK, // tile shape
    int Arch, // compute capability
    typename Element, // type for A and B
    typename MMA_C, // compute type
    cublasdx::arrangement ar = cublasdx::row_major,
    cublasdx::arrangement br = cublasdx::col_major,
    cublasdx::arrangement cr = cublasdx::row_major,
    int aAlignment = MAX_ALIGN,
    int bAlignment = MAX_ALIGN,
    int cAlignment = MAX_ALIGN
  >
  constexpr int suggest_thread_count() {
    using GhostBLAS = decltype(
      cublasdx::Size<bM, bN, bK>() +
      cublasdx::Precision<Element, Element, MMA_C>() +
      cublasdx::Type<cublasdx::type::real>() +
      cublasdx::Function<cublasdx::function::MM>() +
      cublasdx::Arrangement<ar, br, cr>() +
      cublasdx::Block() +
      cublasdx::Alignment<aAlignment, bAlignment, cAlignment>() +
      cublasdx::StaticBlockDim() +
      cublasdx::EnableInputStreaming() +
      cublasdx::SM<Arch, Arch >= 900 ? cublasdx::sm_modifier::arch_specific : cublasdx::sm_modifier::generic>());
    return GhostBLAS::max_threads_per_block;
  }

  enum class TF32Compute {
    yes,
    no
  };

  template <
    int bM, int bN, int bK, // tile shape
    int Arch, // compute capability
    typename Element, // type for A and B
    typename MMA_C, // compute type
    int threads,
    int pipeStages = 1, // pipeline stages
    TF32Compute tfc = TF32Compute::yes,
    cublasdx::arrangement ar = cublasdx::row_major,
    cublasdx::arrangement br = cublasdx::col_major,
    cublasdx::arrangement cr = cublasdx::row_major,
    int aAlignment = MAX_ALIGN,
    int bAlignment = MAX_ALIGN,
    int cAlignment = MAX_ALIGN
  >
    requires(pipeStages > 0 && Arch >= 700)
  struct CollectiveMainloop {
    using TranslatedElement = cuda::std::conditional_t<
      tfc == TF32Compute::yes && cuda::std::is_same_v<Element, float>, cublasdx::tfloat32_t, Element>;
    using BLAS = cuda::std::conditional_t<cuda::std::is_same_v<TranslatedElement, Element>,
      decltype(
        cublasdx::Size<bM, bN, bK>() +
        cublasdx::Precision<Element, Element, MMA_C>() +
        cublasdx::Type<cublasdx::type::real>() +
        cublasdx::Function<cublasdx::function::MM>() +
        cublasdx::Arrangement<ar, br, cr>() +
        cublasdx::Block() +
        cublasdx::Alignment<aAlignment, bAlignment, cAlignment>() +
        cublasdx::BlockDim<threads>() +
        cublasdx::StaticBlockDim() +
        cublasdx::EnableInputStreaming() +
        cublasdx::SM<Arch, Arch >= 900 ? cublasdx::sm_modifier::arch_specific : cublasdx::sm_modifier::generic>()),
      decltype(
        cublasdx::Size<bM, bN, bK>() +
        cublasdx::Precision<TranslatedElement, TranslatedElement, MMA_C>() +
        cublasdx::Type<cublasdx::type::real>() +
        cublasdx::Function<cublasdx::function::MM>() +
        cublasdx::Arrangement<ar, br, cr>() +
        cublasdx::Block() +
        cublasdx::Alignment<aAlignment, bAlignment, cAlignment>() +
        cublasdx::BlockDim<threads>() +
        cublasdx::StaticBlockDim() +
        cublasdx::SM<Arch, Arch >= 900 ? cublasdx::sm_modifier::arch_specific : cublasdx::sm_modifier::generic>())>;
    using TileArch = cute::Int<Arch>;
    using Threads = cute::Int<threads>;
    using TileShape = cute::Shape<cute::Int<bM>, cute::Int<bN>, cute::Int<bK>>;
    using GeneralAlignment = cute::Int<cute::max(aAlignment, bAlignment, cAlignment)>;
    using SharedSizeAB = cute::Int<cutlass::round_up(bK * pipeStages * (bM + bN) * sizeof(Element), GeneralAlignment::value)>;
    // Gate+up share A: size from real smem layouts (cosize), not the geometric bound.
    using SharedSizeABGated = cute::Int<cutlass::round_up(
      (cublasdx::cosize(BLAS::suggest_layout_smem_a())
        + 2 * cublasdx::cosize(BLAS::suggest_layout_smem_b()))
      * pipeStages * sizeof(Element), GeneralAlignment::value)>;
    using SharedSizeC = cute::Int<cutlass::round_up(bM * bN * sizeof(Element), GeneralAlignment::value)>;
    using CArr = cute::C<cr>;
    using AAlign = cute::Int<aAlignment>;
    using BAlign = cute::Int<bAlignment>;
    using CAlign = cute::Int<cAlignment>;
    using AccumType = MMA_C;
    using PipeStages = cute::Int<pipeStages>;

    template <typename Accumulator, typename TileCoord>
      requires(cute::rank_v<TileCoord> == 3 && cublasdx::is_blas_execution_v<BLAS>)
    __device__ __forceinline__
    void operator()(void* __restrict__ const& workspace,
                    const Element* __restrict__ const& a,
                    const Element* __restrict__ const& b,
                    Accumulator& accumulator,
                    const int& M, const int& N, const int& K, const TileCoord& tileCoord) const {
      using TransformType = cuda::std::conditional_t<cuda::std::is_same_v<TranslatedElement, Element>,
                                                     cublasdx::identity, Converter<TranslatedElement, Element>>;
      constexpr TransformType transformOp{};
      // assert(__isShared(workspace));
      accumulator.clear();
      const int tilesK = K / bK;
      const auto gA = tile::get<bM, bK, ar>(a, M, K, cute::select<0, 2>(tileCoord)); //  M, K
      const auto gB = tile::get<bK, bN, br>(b, K, N, cute::select<2, 1>(tileCoord)); // K, N
      constexpr auto sASS = cublasdx::cosize(BLAS::suggest_layout_smem_a());
      constexpr auto sBSS = cublasdx::cosize(BLAS::suggest_layout_smem_b());
      auto* __restrict__ sAP = static_cast<Element*>(workspace);
      auto* __restrict__ sBP = sAP + (sASS * pipeStages);
      auto sA = cublasdx::make_tensor(sAP, BLAS::suggest_layout_smem_a());
      auto sB = cublasdx::make_tensor(sBP, BLAS::suggest_layout_smem_b());
      // prime pipeline
      cute::for_each(cute::make_int_sequence<pipeStages>{}, [&](auto stage) {
        update_buffer<stage, sASS>(sA, sAP);
        update_buffer<stage, sBSS>(sB, sBP);
        cublasdx::copy<BLAS, aAlignment>(gA(cute::_, cute::_, stage), sA);
        cublasdx::copy<BLAS, bAlignment>(gB(cute::_, cute::_, stage), sB);
        cpFence();
      });
      // mainloop
      for (int kStage = pipeStages; kStage < tilesK; ++kStage) {
        const int ps = kStage % pipeStages;
        update_buffer<sASS>(sA, sAP, ps);
        update_buffer<sBSS>(sB, sBP, ps);
        cpWait<pipeStages - 1>();
        BLAS().execute(sA, sB, accumulator, transformOp, transformOp);
        __syncthreads();
        cublasdx::copy<BLAS, aAlignment>(gA(cute::_, cute::_, kStage), sA);
        cublasdx::copy<BLAS, bAlignment>(gB(cute::_, cute::_, kStage), sB);
        cpFence();
      }
      // tail
      cute::for_each(cute::make_int_sequence<pipeStages>{}, [&](auto stage) {
        const int ps = (tilesK + stage) % pipeStages;
        update_buffer<sASS>(sA, sAP, ps);
        update_buffer<sBSS>(sB, sBP, ps);
        cpWait<(pipeStages - 1) - stage>();
        BLAS().execute(sA, sB, accumulator, transformOp, transformOp);
      });
    }

    // Gated MLP: one A load feeds both gate and up weight tiles.
    template <typename Accumulator, typename TileCoord>
      requires(cute::rank_v<TileCoord> == 3 && cublasdx::is_blas_execution_v<BLAS>)
    __device__ __forceinline__
    void gated(void* __restrict__ const& workspace,
               const Element* __restrict__ const& a,
               const Element* __restrict__ const& bGate,
               const Element* __restrict__ const& bUp,
               Accumulator& accGate,
               Accumulator& accUp,
               const int& M, const int& N, const int& K, const TileCoord& tileCoord) const {
      using TransformType = cuda::std::conditional_t<cuda::std::is_same_v<TranslatedElement, Element>,
                                                     cublasdx::identity, Converter<TranslatedElement, Element>>;
      constexpr TransformType transformOp{};
      accGate.clear();
      accUp.clear();
      const int tilesK = K / bK;
      const auto gA = tile::get<bM, bK, ar>(a, M, K, cute::select<0, 2>(tileCoord));
      const auto gBg = tile::get<bK, bN, br>(bGate, K, N, cute::select<2, 1>(tileCoord));
      const auto gBu = tile::get<bK, bN, br>(bUp, K, N, cute::select<2, 1>(tileCoord));
      constexpr auto sASS = cublasdx::cosize(BLAS::suggest_layout_smem_a());
      constexpr auto sBSS = cublasdx::cosize(BLAS::suggest_layout_smem_b());
      auto* __restrict__ sAP = static_cast<Element*>(workspace);
      auto* __restrict__ sBGP = sAP + (sASS * pipeStages);
      auto* __restrict__ sBUP = sBGP + (sBSS * pipeStages);
      auto sA = cublasdx::make_tensor(sAP, BLAS::suggest_layout_smem_a());
      auto sBg = cublasdx::make_tensor(sBGP, BLAS::suggest_layout_smem_b());
      auto sBu = cublasdx::make_tensor(sBUP, BLAS::suggest_layout_smem_b());
      cute::for_each(cute::make_int_sequence<pipeStages>{}, [&](auto stage) {
        update_buffer<stage, sASS>(sA, sAP);
        update_buffer<stage, sBSS>(sBg, sBGP);
        update_buffer<stage, sBSS>(sBu, sBUP);
        cublasdx::copy<BLAS, aAlignment>(gA(cute::_, cute::_, stage), sA);
        cublasdx::copy<BLAS, bAlignment>(gBg(cute::_, cute::_, stage), sBg);
        cublasdx::copy<BLAS, bAlignment>(gBu(cute::_, cute::_, stage), sBu);
        cpFence();
      });
      for (int kStage = pipeStages; kStage < tilesK; ++kStage) {
        const int ps = kStage % pipeStages;
        update_buffer<sASS>(sA, sAP, ps);
        update_buffer<sBSS>(sBg, sBGP, ps);
        update_buffer<sBSS>(sBu, sBUP, ps);
        cpWait<pipeStages - 1>();
        BLAS().execute(sA, sBg, accGate, transformOp, transformOp);
        BLAS().execute(sA, sBu, accUp, transformOp, transformOp);
        __syncthreads();
        cublasdx::copy<BLAS, aAlignment>(gA(cute::_, cute::_, kStage), sA);
        cublasdx::copy<BLAS, bAlignment>(gBg(cute::_, cute::_, kStage), sBg);
        cublasdx::copy<BLAS, bAlignment>(gBu(cute::_, cute::_, kStage), sBu);
        cpFence();
      }
      cute::for_each(cute::make_int_sequence<pipeStages>{}, [&](auto stage) {
        const int ps = (tilesK + stage) % pipeStages;
        update_buffer<sASS>(sA, sAP, ps);
        update_buffer<sBSS>(sBg, sBGP, ps);
        update_buffer<sBSS>(sBu, sBUP, ps);
        cpWait<(pipeStages - 1) - stage>();
        BLAS().execute(sA, sBg, accGate, transformOp, transformOp);
        BLAS().execute(sA, sBu, accUp, transformOp, transformOp);
      });
    }
  };
}

// BT-GEMM-2: CuTe SM80 multistage mainloop (cp.async into swizzled K-major smem, ldmatrix with
// smem->rmem double buffering, P-1 k-tiles in flight during the MMAs, one barrier per k-tile).
// Gated: the A fragment is loaded once per k-block and feeds both gate and up MMAs.
// 2x2 warps (128 threads), bK=32. A is [M][K], B is [N][K] (K contiguous), as in CollectiveMainloop.
namespace flashmoe::tile::sm80
{
  template <typename Element> struct Types;
  template <> struct Types<__nv_bfloat16> {
    using T = cutlass::bfloat16_t;
    using MMAOp = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  };
  template <> struct Types<__half> {
    using T = cutlass::half_t;
    using MMAOp = cute::SM80_16x8x16_F32F16F16F32_TN;
  };

  template <typename Element, int Arch, int threads>
  constexpr bool enabled = Arch >= 800 && threads == 128 &&
    (cuda::std::is_same_v<Element, __nv_bfloat16> || cuda::std::is_same_v<Element, __half>);

  constexpr int BK = 32;

  // deepest pipeline (<= 4 stages) whose A + B stages fit in budget bytes
  template <typename Element, int BM, int BN, bool gated>
  consteval int stagesFor(const int budget) {
    const int perStage = (BM + (gated ? 2 : 1) * BN) * BK * static_cast<int>(sizeof(Element));
    const int s = budget / perStage;
    return s >= 4 ? 4 : s;
  }

  template <typename Element, int BM_, int BN_, int STAGES_, bool GATED_>
  struct Cfg {
    static_assert(STAGES_ >= 2);
    using T = typename Types<Element>::T;
    static constexpr int BM = BM_, BN = BN_, kStages = STAGES_;
    static constexpr bool kGated = GATED_;
    static constexpr int kThreads = 128;
    using SmemAtom = decltype(cute::composition(cute::Swizzle<2, 3, 3>{},
      cute::Layout<cute::Shape<cute::_8, cute::_32>, cute::Stride<cute::_32, cute::_1>>{}));
    using SmemA = decltype(cute::tile_to_shape(SmemAtom{},
      cute::make_shape(cute::Int<BM>{}, cute::Int<BK>{}, cute::Int<kStages>{})));
    using SmemB = decltype(cute::tile_to_shape(SmemAtom{},
      cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}, cute::Int<kStages>{})));
    using G2S = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, T>{},
      cute::Layout<cute::Shape<cute::Int<kThreads / (BK / 8)>, cute::Int<BK / 8>>,
                   cute::Stride<cute::Int<BK / 8>, cute::_1>>{},
      cute::Layout<cute::Shape<cute::_1, cute::_8>>{}));
    using MMA = decltype(cute::make_tiled_mma(typename Types<Element>::MMAOp{},
      cute::Layout<cute::Shape<cute::_2, cute::_2, cute::_1>>{},
      cute::Tile<cute::_32, cute::_32, cute::_16>{}));
    using S2R = cute::Copy_Atom<cute::SM75_U32x4_LDSM_N, T>;
    static constexpr int kSmemA = cute::cosize_v<SmemA>;
    static constexpr int kSmemB = cute::cosize_v<SmemB>;
    static constexpr int kSmemBytes = (kSmemA + (kGated ? 2 : 1) * kSmemB) * static_cast<int>(sizeof(T));
  };

  template <class C>
  __device__ __forceinline__
  auto accumulator() {
    return cute::partition_fragment_C(typename C::MMA{}, cute::Shape<cute::Int<C::BM>, cute::Int<C::BN>>{});
  }

  // (BM, BK, k) tile of row-major [M][K]
  template <class C, typename Element>
  __device__ __forceinline__
  auto gTileA(const Element* __restrict__ const& p, const int& M, const int& K, const int& mt) {
    using T = typename C::T;
    const auto m = cute::make_tensor(cute::make_gmem_ptr(reinterpret_cast<const T*>(p)),
      cute::make_shape(M, K), cute::make_stride(K, cute::_1{}));
    return cute::local_tile(m, cute::make_shape(cute::Int<C::BM>{}, cute::Int<BK>{}), cute::make_coord(mt, cute::_));
  }

  // (BN, BK, k) tile of [N][K]
  template <class C, typename Element>
  __device__ __forceinline__
  auto gTileB(const Element* __restrict__ const& p, const int& N, const int& K, const int& nt) {
    using T = typename C::T;
    const auto m = cute::make_tensor(cute::make_gmem_ptr(reinterpret_cast<const T*>(p)),
      cute::make_shape(N, K), cute::make_stride(K, cute::_1{}));
    return cute::local_tile(m, cute::make_shape(cute::Int<C::BN>{}, cute::Int<BK>{}), cute::make_coord(nt, cute::_));
  }

  // Leaves all cp.async groups drained and the CTA synchronized, so workspace is reusable on return.
  template <class C, class GA, class GB, class Acc>
  __device__ __forceinline__
  void mainloop(void* __restrict__ const& workspace, const GA& gA, const GB& gB0, const GB& gB1,
                Acc& acc0, Acc& acc1, const int& kTiles) {
    using namespace cute;
    using T = typename C::T;
    constexpr bool G = C::kGated;
    constexpr int P = C::kStages;
    auto* __restrict__ smem = static_cast<T*>(workspace);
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
    if constexpr (G) {
      clear(acc1);
    }

    int kNext = 0;
    int kCount = kTiles;
    CUTE_UNROLL
    for (int p = 0; p < P - 1; ++p) {
      if (kCount > 0) {
        copy(g2s, tAgA(_, _, _, kNext), tAsA(_, _, _, p));
        copy(g2s, tBgB0(_, _, _, kNext), tBsB0(_, _, _, p));
        if constexpr (G) {
          copy(g2s, tBgB1(_, _, _, kNext), tBsB1(_, _, _, p));
        }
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
    static_assert(KB > 1);
    cp_async_wait<P - 2>();
    __syncthreads();
    copy(s2rA, tXsA_p(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
    copy(s2rB, tXsB0_p(_, _, Int<0>{}), tXrB0(_, _, Int<0>{}));
    if constexpr (G) {
      copy(s2rB, tXsB1_p(_, _, Int<0>{}), tXrB1(_, _, Int<0>{}));
    }

    CUTE_NO_UNROLL
    while (kCount > -(P - 1)) {
      CUTE_UNROLL
      for (int kb = 0; kb < KB; ++kb) {
        if (kb == KB - 1) {
          tXsA_p = tXsA(_, _, _, rd);
          tXsB0_p = tXsB0(_, _, _, rd);
          if constexpr (G) {
            tXsB1_p = tXsB1(_, _, _, rd);
          }
          cp_async_wait<P - 2>();
          __syncthreads();
        }
        const int kbn = (kb + 1) % KB;
        copy(s2rA, tXsA_p(_, _, kbn), tXrA(_, _, kbn));
        copy(s2rB, tXsB0_p(_, _, kbn), tXrB0(_, _, kbn));
        if constexpr (G) {
          copy(s2rB, tXsB1_p(_, _, kbn), tXrB1(_, _, kbn));
        }
        if (kb == 0) {
          if (kCount > 0) {
            copy(g2s, tAgA(_, _, _, kNext), tAsA(_, _, _, wr));
            copy(g2s, tBgB0(_, _, _, kNext), tBsB0(_, _, _, wr));
            if constexpr (G) {
              copy(g2s, tBgB1(_, _, _, kNext), tBsB1(_, _, _, wr));
            }
          }
          cp_async_fence();
          --kCount;
          ++kNext;
          wr = rd;
          rd = (rd == P - 1) ? 0 : rd + 1;
        }
        gemm(mma, tCrA(_, _, kb), tCrB0(_, _, kb), acc0);
        if constexpr (G) {
          gemm(mma, tCrA(_, _, kb), tCrB1(_, _, kb), acc1);
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
  }
}
#endif //FLASHMOE_TILE_CUH
