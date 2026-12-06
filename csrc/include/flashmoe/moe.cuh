/******************************************************************************
 * Copyright (c) 2026, Osayamen Jonathan Aimuyo.
 ******************************************************************************/

#ifndef FLASHMOE_MOE_CUH
#define FLASHMOE_MOE_CUH

#include "infra/activation.cuh"

#include "context.cuh"
#include "dedup.cuh"
#include "dispatch.cuh"
#include "gate.cuh"
#include "processor.cuh"
#include "os.cuh"

#include <stdexcept>

namespace flashmoe {
  __device__ __host__ constexpr int MAX_DISPATCH_BLOCKS = 128;
}
namespace flashmoe::moe
{
  template <
    typename Element, // data type = {fp32, fp16, bf16, fp64}
    int arch, //  GPU Architecture, Volta - Blackwell (700 - 1200), See cuBLASDx docs
    int _threads, // see tile::suggest_thread_count
    CombineMode cm, // plural, if k > 1; single otherwise
    MLPMatmulType mt, // Gated MLP or Vanilla FFN
    typename GEMM0Tile, // cute::Shape<bM,bN,bK,pipeStages>
    typename GEMM1Tile, // cute::Shape<bM,bN,bK,pipeStages>
    int processor_state_size = scheduler::PROCESSOR_STATE_SIZE // ceil(#CTAS / WARP_SIZE)
  >
  struct MoEConfig {
    static_assert(cute::is_tuple_v<GEMM0Tile> && cute::rank_v<GEMM0Tile> == 4);
    using G0TS = GEMM0Tile;
    static_assert(cute::is_tuple_v<GEMM1Tile> && cute::rank_v<GEMM1Tile> == 4);
    using G1TS = GEMM1Tile;
    static_assert(cute::get<0>(GEMM0Tile{}) == cute::get<0>(GEMM1Tile{}));
    using Arch = cute::Int<arch>;
    using Threads = cute::Int<_threads>;
    using CM = cute::C<cm>;
    using MT = cute::C<mt>;
    using DType = Element;
    using AccumType = cuda::std::conditional_t<cuda::std::is_same_v<Element, double>, double, float>;
    using PSS = cute::Int<processor_state_size>;
  };

  __host__ __device__ __forceinline__
  constexpr auto dispatchSuperBlockSize(const uint& E) {
    return cute::ceil_div(MAX_DISPATCH_BLOCKS, cute::max(E, 4));
  }

  __host__ __forceinline__
  auto checkAlignment(const void *const&p, const bool supports32 = false) {
    const auto alignment = supports32 ? 32 : 16;
    if (p == nullptr || !cuda::is_aligned(p, alignment)) {
      printf("Pointer is not %d-byte aligned\n", alignment);
      cuda::std::terminate();
    }
  }

  template<typename Config>
  __host__ __forceinline__
  constexpr uint kernelSMEM(const uint& E, const uint& EC, const int& world,
    const uint& numLocalExperts, const uint& tilesN1) {
    constexpr int bM0 = cute::get<0>(typename Config::G0TS{});
    constexpr int bN0 = cute::get<1>(typename Config::G0TS{});
    constexpr int bK0 = cute::get<2>(typename Config::G0TS{});
    constexpr int pSK0 = cute::get<3>(typename Config::G0TS{});

    constexpr int bM1 = cute::get<0>(typename Config::G1TS{});
    constexpr int bN1 = cute::get<1>(typename Config::G1TS{});
    constexpr int bK1 = cute::get<2>(typename Config::G1TS{});
    constexpr int pSK1 = cute::get<3>(typename Config::G1TS{});
    constexpr int threads = Config::Threads::value;
    constexpr auto mt = Config::MT::value;
    static_assert(bM0 == bM1);

    using Element = Config::DType;

    constexpr int bM = bM0;
    using TileG0 = tile::CollectiveMainloop<bM0, bN0, bK0, Config::Arch::value, Element,
      typename Config::AccumType, threads, pSK0>;
    // Shared-A (bN0<=64): NCU10 reg-gate frees gateCache; wide two-pass keeps it.
    constexpr auto gemm0AB = (mt == MLPMatmulType::gated && bN0 <= 64)
      ? TileG0::SharedSizeABGated::value
      : TileG0::SharedSizeAB::value;
    constexpr auto gateCacheBytes = (mt == MLPMatmulType::gated && bN0 > 64)
      ? sizeof(Element) * bM * bN0 : 0;
    constexpr auto GEMM0Sz = cutlass::round_up(cute::max(gemm0AB, sizeof(Element) * bM * bN0)
      + gateCacheBytes, MAX_ALIGNMENT);
    constexpr auto GEMM1Sz = cutlass::round_up(cute::max(sizeof(Element) * bK1 * pSK1 * (bM + bN1),
      sizeof(Element) * bM * bN1), MAX_ALIGNMENT);
    const auto dispatchSz = E * (sizeof(PEL) + sizeof(int));
    const auto OSSz = os::getSharedSize<threads, bM>(world, numLocalExperts, E, EC, tilesN1);
    const auto taskSz = sizeof(Task) * tilesN1;
    constexpr auto combineSz = cutlass::round_up(sizeof(Element) * bM * bN1, MAX_ALIGNMENT);
    return cute::max(GEMM0Sz, GEMM1Sz, dispatchSz, OSSz, taskSz, combineSz);
  }

  template<int bM, int bN0, int bN1>
  __host__ __forceinline__
  constexpr auto kernelBlocks(const uint& S, const uint& H, const uint& I, const uint& E,
    const uint& k, const int& blocksPerSM, const int& numSMs) {
    const auto processorBlocks = cute::ceil_div(S * k, bM) * ((I / bN0) + (H / bN1));
    const auto dispatchBlocks = cute::min(dispatchSuperBlockSize(E) * E, MAX_DISPATCH_BLOCKS);
    // EPI32: occupancy>2 can exceed scheduler::MAX_PROCESSORS (256 @ PSS=8). Cap grid.
    const auto hwCap = blocksPerSM * numSMs;
    const auto schedCap = scheduler::MAX_PROCESSORS + 1; // processors = blocks-1
    return cute::max(cute::min(cute::max(processorBlocks, dispatchBlocks) + 1, cute::min(hwCap, schedCap)), 2);
  }
  struct KernelArgs {
    __host__ __forceinline__
    KernelArgs(const cuda::std::byte* const& tokens,
      const cuda::std::byte* const& expert_up_weights, const cuda::std::byte* const& expert_up_v_weights,
      const cuda::std::byte* const& bias_up, const cuda::std::byte* const& bias_up_v,
      const cuda::std::byte* const& expert_down_weights,
      const cuda::std::byte* const& bias_down,
      const int* const& expert_counts, cuda::std::byte* const& moe_out,
      const size_t& s, const size_t& h, const size_t& i, const size_t& e, const size_t& ec,
      const int& arch, const MLPMatmulType& m, const int& bM, const float& swishAlpha, const float& swishBeta,
      const bool check = true, cuda::std::byte* const moe_out_b = nullptr)
      : tokens(tokens),
        expertUpWeights(expert_up_weights),
        expertUpVWeights(expert_up_v_weights),
        biasUp(bias_up), biasUpV(bias_up_v),
        expertDownWeights(expert_down_weights),
        biasDown(bias_down),
        expertCounts(expert_counts),
        moeOut(moe_out),
        S(static_cast<uint>(s)),
        H(static_cast<uint>(h)),
        I(static_cast<uint>(i)),
        E(static_cast<uint>(e)),
        EC(static_cast<uint>(ec)),
        flagColStride(cute::ceil_div(EC, bM) * E),
        swishAlpha(swishAlpha), swishBeta(swishBeta),
        moeOutB(moe_out_b) {
      if (check) {
        const auto supports32 = arch >= 1000;
        checkAlignment(tokens, supports32);
        checkAlignment(expert_up_weights);
        if (m == MLPMatmulType::gated) {
          checkAlignment(expert_up_v_weights);
          checkAlignment(bias_up_v);
        }
        checkAlignment(expert_down_weights);
        checkAlignment(bias_up);
        checkAlignment(bias_down);
        checkAlignment(expert_counts);
        checkAlignment(moe_out);
      }
    }

    const cuda::std::byte* const tokens; // [S, H]
    const cuda::std::byte* const expertUpWeights; // [num_local_experts, H, I]
    const cuda::std::byte* const expertUpVWeights; // [num_local_experts, H, I]
    const cuda::std::byte* const biasUp; // [num_local_experts, I]
    const cuda::std::byte* const biasUpV; // [num_local_experts, I]
    const cuda::std::byte* const expertDownWeights; // [num_local_experts, I, H]
    const cuda::std::byte* const biasDown; // [num_local_experts, H]
    const int* const expertCounts; // [E]
    cuda::std::byte* const moeOut; //  [S, H]
    const uint S; // sequence length
    const uint H; // token hidden dimension
    const uint I; // FFN intermediate size
    const uint E; // total number of experts
    const uint EC; // expert capacity
    const uint flagColStride; // ceil(EC / bM) * E
    const float swishAlpha = 1.f;
    const float swishBeta = 1.f;
    cuda::std::byte* const moeOutB = nullptr; // second microbatch output; unused unless Pipe2
  };

  template <
    typename Config,
    Activation a,
    Topology topo,
    bool Pipe2 = false
  >
  // EPI47: bounds=1. Dispatch CTA share 75%→62.5% (5/8). Abandon EPI46 pS1=2 rematch.
  // ≠ warp-TPS / launch_bounds / dyn TPS / pS1=2 / EPI38 dispatch50 / PreferL1 / pS0=1.
  __launch_bounds__(Config::Threads::value, 1)
  __global__  void forward(const __grid_constant__ KernelArgs kArgs, const __grid_constant__ Context ctx) {
    FLASHMOE_TRACE_BEGIN();
    using DataType = Config::DType;
    extern __shared__ __align__(MAX_ALIGNMENT) cuda::std::byte flashWorkspace[];
    // unpack pointers
    const auto* __restrict__ tokens = reinterpret_cast<const DataType*>(kArgs.tokens);
    constexpr int bM0 = cute::get<0>(typename Config::G0TS{});
    constexpr int bN0 = cute::get<1>(typename Config::G0TS{});
    constexpr int bK0 = cute::get<2>(typename Config::G0TS{});
    constexpr int pS0 = cute::get<3>(typename Config::G0TS{});

    constexpr int bM1 = cute::get<0>(typename Config::G1TS{});
    constexpr int bN1 = cute::get<1>(typename Config::G1TS{});
    constexpr int bK1 = cute::get<2>(typename Config::G1TS{});
    constexpr int pS1 = cute::get<3>(typename Config::G1TS{});
    static_assert(bM0 == bM1);
    constexpr int bM = bM0;
    constexpr int arch = Config::Arch::value;
    constexpr int threads = Config::Threads::value;
    const auto roundEC = cute::ceil_div(ctx.EC, bM) * bM;
    const auto symHeap = Heap{
      ctx.symHeap, ctx.nLx, roundEC, kArgs.H, sizeof(DataType)
    };
    const uint ddF = (topo == Topology::MIXED && ctx.dd.enabled) ? ctx.dd.G * (ctx.dd.nodes - 1) : 0U;
    const auto processors = gridDim.x - 1 - ddF;
    const auto dispatchProcessors = cute::max((processors * 5) / 8, 1); // EPI47: 62.5%
    const auto superBlockSize = min(dispatchSuperBlockSize(kArgs.E), dispatchProcessors);
    const auto dispatchBlocks = cuda::round_down(cute::min(superBlockSize * kArgs.E, MAX_DISPATCH_BLOCKS, dispatchProcessors), superBlockSize);
    if (blockIdx.x == gridDim.x - 1) {
      // call OS
      constexpr auto subscriberCount = threads - scheduler::SCHEDULER_COUNT;
      static_assert(subscriberCount > 0 && subscriberCount % WARP_SIZE == 0);
      os::start<topo, subscriberCount, threads, bM, Config::PSS::value, DataType, Pipe2>(flashWorkspace,
        kArgs.expertCounts, symHeap, ctx, kArgs.EC,kArgs.I / bN0, kArgs.H / bN1, dispatchBlocks,
        kArgs.E, kArgs.I, processors, Pipe2 ? ctx.pipe : nullptr);
      FLASHMOE_TRACE_FINISH();
      return;
    }
    const auto stateNumber = ctx.stateNumbers[blockIdx.x];
    if (topo == Topology::MIXED && blockIdx.x >= processors) {
      dedup::forwardRole<threads, bM>(ctx.dd, symHeap, ctx.pel, ctx.epRank, ctx.nLx, kArgs.H,
        roundEC, processors, stateNumber);
      if constexpr (Pipe2) {
        if (ctx.pipe != nullptr && ctx.pipe->dd.enabled) {
          if (!threadIdx.x) {
            uint spins = 0;
            cuda::atomic_ref<uint, cuda::thread_scope_device> ph{ctx.pipe->phase};
            while (ph.load(cuda::memory_order_acquire) == 0u) {
              if (++spins > 2000000000u) {
                printf("pipe2: forwarder missed batch1\n");
                __trap();
              }
            }
          }
          __syncthreads();
          const Heap heapB{ctx.pipe->symHeap, static_cast<uint>(ctx.nLx), static_cast<uint>(roundEC),
                           ctx.pipe->H, sizeof(DataType)};
          dedup::forwardRole<threads, bM>(ctx.pipe->dd, heapB, ctx.pipe->pel, ctx.epRank, ctx.nLx, kArgs.H,
            roundEC, processors, stateNumber);
        }
      }
      if (!threadIdx.x) {
        ctx.stateNumbers[blockIdx.x] = sbs::next(stateNumber);
      }
      FLASHMOE_TRACE_FINISH();
      return;
    }
    if (blockIdx.x < dispatchBlocks) {
      // dispatch
      dispatch<topo, Config::Threads::value, bM, bN0>(kArgs.H, kArgs.E, symHeap, kArgs.EC, roundEC,
        ctx.epRank, ctx.world, superBlockSize, dispatchBlocks, tokens, ctx.signals, kArgs.expertCounts,
        ctx.tokenIndices, ctx.dispatchSync, ctx.pel, flashWorkspace, stateNumber, ctx.dd);
      if constexpr (Pipe2) {
        __syncthreads();
        if (!threadIdx.x && ctx.pipe != nullptr) {
          atomicAdd(&ctx.pipe->dispatch0, 1u);
        }
      }
    }
    const auto pA = processor::ProcessorArgs{
      ctx.statusQueue + blockIdx.x,
      ctx.tqs + blockIdx.x,
      ctx.gTqHeads,
      ctx.tQ,
      ctx.pTq,
      ctx.tileSync
    };
    using AccumType = Config::AccumType;
    using GEMM0Act = ActivationType<AccumType, a>::AT;
    const auto tilesN0 = kArgs.I / bN0;
    const auto tilesN1 = kArgs.H / bN1;

    const auto ecTilesM = cute::ceil_div(kArgs.EC, bM);
    using TileGEMM0 = tile::CollectiveMainloop<bM0, bN0, bK0, arch, DataType, AccumType, threads, pS0>;
    using TileGEMM1 = tile::CollectiveMainloop<bM1, bN1, bK1, arch, DataType, AccumType, threads, pS1>;
    static_assert(cuda::std::is_invocable_r_v<AccumType, GEMM0Act, AccumType>, "Activation should be elementwise");
    auto producerBM = cute::make_tensor(cute::make_gmem_ptr(ctx.producerCombineBitMap),
    cute::make_layout(cute::make_shape(static_cast<uint>(ctx.world),
      static_cast<uint>(ctx.nLx), ecTilesM, tilesN1), cute::LayoutRight{}));
    const auto* __restrict__ expertUp = reinterpret_cast<const DataType*>(kArgs.expertUpWeights);
    const auto* __restrict__ expertUpV = reinterpret_cast<const DataType*>(kArgs.expertUpVWeights);
    const auto* __restrict__ biasUp = reinterpret_cast<const DataType*>(kArgs.biasUp);
    const auto* __restrict__ biasUpV = reinterpret_cast<const DataType*>(kArgs.biasUpV);
    const auto* __restrict__ expertDown = reinterpret_cast<const DataType*>(kArgs.expertDownWeights);
    const auto* __restrict__ biasDown = reinterpret_cast<const DataType*>(kArgs.biasDown);
    auto* __restrict__ moeOut = reinterpret_cast<DataType*>(kArgs.moeOut);
    // processor
    processor::start<Config::MT::value, topo, threads, Config::CM::value, TileGEMM0, TileGEMM1, GEMM0Act, DataType, decltype(producerBM), Pipe2>
    (flashWorkspace, kArgs.S, kArgs.H, kArgs.I, roundEC, kArgs.flagColStride, tilesN0, tilesN1,
      expertUp, expertUpV,  biasUp, biasUpV,
      static_cast<AccumType>(kArgs.swishAlpha), static_cast<AccumType>(kArgs.swishBeta),
      expertDown, biasDown, ctx.tokenIndices, moeOut,
      reinterpret_cast<DataType*>(ctx.scratchOut), producerBM,
      ctx.consumerCombineBitMap, static_cast<uint>(kArgs.E), static_cast<uint>(ecTilesM),
      static_cast<uint>(ctx.world), stateNumber, symHeap, pA,
      Pipe2 ? ctx.pipe : nullptr, static_cast<uint>(dispatchBlocks), static_cast<uint>(superBlockSize));
    __syncthreads();
    if (!threadIdx.x) {
      // for the next epoch
      ctx.stateNumbers[blockIdx.x] = sbs::next(stateNumber);
    }
    FLASHMOE_TRACE_FINISH();
  }

  // moeOut += scratch (CombineMode::pair): the rank-1 expert contribution of every token.
  template <typename Element>
  __global__ void pairReduce(Element* __restrict__ out, const Element* __restrict__ scratch, const size_t nVec) {
    constexpr int vw = 16 / sizeof(Element);
    const auto i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nVec) {
      auto* o = reinterpret_cast<uint4*>(out) + i;
      uint4 a = *o;
      const uint4 b = reinterpret_cast<const uint4*>(scratch)[i];
      auto* pa = reinterpret_cast<Element*>(&a);
      const auto* pb = reinterpret_cast<const Element*>(&b);
      #pragma unroll
      for (int j = 0; j < vw; ++j) {
        pa[j] = static_cast<Element>(static_cast<float>(pa[j]) + static_cast<float>(pb[j]));
      }
      *o = a;
    }
  }

  template <
    typename Config,
    Topology topo,
    Activation a,
    bool Pipe2 = false
  >
  __host__ __forceinline__
  void forwardHost(const KernelArgs& kArgs, const Context& ctx, cudaStream_t stream) {
    if constexpr (Pipe2) {
      if (ctx.pipe == nullptr || kArgs.moeOutB == nullptr) {
        throw std::runtime_error("BT_PIPE2 forward requested but the context has no second batch");
      }
      cudaMemsetAsync(ctx.pipe, 0, PipeState::COUNTER_BYTES, stream);
    }
    if constexpr (Config::CM::value == CombineMode::plural || Config::CM::value == CombineMode::pair) {
      cudaMemsetAsync(kArgs.moeOut, 0, sizeof(typename Config::DType) * kArgs.S * static_cast<size_t>(kArgs.H), stream);
      if constexpr (Pipe2) {
        cudaMemsetAsync(kArgs.moeOutB, 0, sizeof(typename Config::DType) * kArgs.S * static_cast<size_t>(kArgs.H), stream);
      }
    }
    if constexpr (Config::CM::value == CombineMode::pair) {
      cudaMemsetAsync(ctx.scratchOut, 0, sizeof(typename Config::DType) * kArgs.S * static_cast<size_t>(kArgs.H), stream);
      if constexpr (Pipe2) {
        cudaMemsetAsync(ctx.scratchOutB, 0, sizeof(typename Config::DType) * kArgs.S * static_cast<size_t>(kArgs.H), stream);
      }
    }
    if constexpr (topo == Topology::MIXED) {
      if (ctx.dd.enabled) {
        const auto bM = cute::get<0>(typename Config::G0TS{});
        const int roundEC = cute::ceil_div(ctx.EC, static_cast<uint>(bM)) * bM;
        dedup::buildMaps(ctx.tokenIndices, kArgs.expertCounts, ctx.dd, ctx.E, ctx.EC, roundEC, stream);
        if constexpr (Pipe2) {
          dedup::buildMaps(ctx.tokenIndicesB, ctx.expertCountsB, ctx.ddB, ctx.E, ctx.EC, roundEC, stream);
        }
      }
    }
    auto smem = ctx.smemSize;
    if constexpr (Pipe2) {
      constexpr int threads = Config::Threads::value;
      constexpr int bM = cute::get<0>(typename Config::G0TS{});
      constexpr int bN1 = cute::get<1>(typename Config::G1TS{});
      const auto osBytes = os::getSharedSize<threads, bM>(ctx.world, ctx.nLx, ctx.E, ctx.EC,
        kArgs.H / bN1, 2);
      if (osBytes > smem) {
        smem = static_cast<uint>(osBytes);
      }
    }
    if constexpr (Pipe2) {
      cudaFuncSetAttribute(forward<Config, a, topo, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(smem));
    }
    forward<Config, a, topo, Pipe2><<<ctx.blocks, Config::Threads::value, smem, stream>>>(kArgs, ctx);
    if constexpr (Config::CM::value == CombineMode::pair) {
      using DT = typename Config::DType;
      constexpr int vw = 16 / sizeof(DT);
      const size_t nVec = (static_cast<size_t>(kArgs.S) * kArgs.H) / vw;
      pairReduce<DT><<<static_cast<uint>((nVec + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<DT*>(kArgs.moeOut), reinterpret_cast<const DT*>(ctx.scratchOut), nVec);
      if constexpr (Pipe2) {
        pairReduce<DT><<<static_cast<uint>((nVec + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<DT*>(kArgs.moeOutB), reinterpret_cast<const DT*>(ctx.scratchOutB), nVec);
      }
    }
  }
}
#endif //FLASHMOE_MOE_CUH
