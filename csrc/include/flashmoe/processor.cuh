/******************************************************************************
 * Copyright (c) 2026, Osayamen Jonathan Aimuyo.
 ******************************************************************************/
//
// Created by osayamen on 7/13/24.
//

#ifndef FLASHMOE_COMPUTE_CUH
#define FLASHMOE_COMPUTE_CUH
#include <cuda/atomic>
#include <nvshmem.h>

#include "combine.cuh" //  combine function
#include "dispatch.cuh"
#include "infra/bitset.cuh"
#include "infra/constants.cuh"
#include "infra/heap.cuh"
#include "infra/packed.cuh"
#include "infra/pipe.cuh"
#include "infra/signal.cuh"
#include "infra/task.cuh"
#include "tile.cuh" // cublasdx and tileGEMM
#include "infra/tq.cuh"
#include "infra/project_trace.cuh"

namespace flashmoe::processor
{
  // fused GEMM, epilogue and data transfer
  // ARCH6: WriteGmem=false keeps the C tile in workspace smem for fused combine (no staging store).
  template <
    typename TileGEMM,
    typename Activation,
    typename Element,
    typename ElementC,
    bool WriteGmem = true
  >
  __forceinline__ __device__
  void fGET(void* __restrict__ const& workspace,
            const Element* __restrict__ const& a,
            const Element* __restrict__ const& b,
            ElementC* __restrict__ const& c,
            const ElementC* __restrict__ const& bias,
            const int& M, const int& N, const int& K, const int& tileIdx) {
    using BLAS = TileGEMM::BLAS;
    auto accumulator = BLAS::suggest_accumulator();
    using BM = cute::Int<cublasdx::size_of<BLAS>::m>;
    using BN = cute::Int<cublasdx::size_of<BLAS>::n>;
    const auto tileCoord = tile::idx2Coord(M / BM{}, N / BN{}, tileIdx);
    // compute Tile
    constexpr TileGEMM tileMainloop{};
    tileMainloop(workspace, a, b, accumulator, M, N, K, tileCoord);
    // gmem -> rmem: prefetch bias
    const auto gD = tile::getBias<BM{}, BN{}>(bias, M, N, cute::select<0, 1>(tileCoord));
    auto d_frag = cublasdx::make_fragment_like<ElementC>(accumulator.get_results());
    cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gD, d_frag, accumulator);
    // Epilogue
    constexpr Activation act{}; // activation function like relu, etc
    // ElementC -> accum type
    constexpr Converter<typename decltype(accumulator)::value_type, ElementC> loadConv{};
    // accum type -> ElementC
    constexpr Converter<ElementC, typename decltype(accumulator)::value_type> storeConv{};
    const auto c_frag = accumulator.get_results();
    constexpr int accum_size = cublasdx::size(c_frag);
    cute::for_each(cute::make_int_sequence<accum_size>{}, [&c_frag, &d_frag](auto i) {
      d_frag(i) = storeConv(act(c_frag(i) + loadConv(d_frag(i))));
    });
    // rmem -> smem (combine-compatible dense row-major when !WriteGmem)
    if constexpr (!WriteGmem) {
      using SCL = cute::Layout<cute::Shape<BM, BN>, cute::Stride<BN, cute::_1>>;
      auto sC = cute::make_tensor(cute::make_smem_ptr(static_cast<ElementC*>(workspace)), SCL{});
      __syncthreads();
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, sC, accumulator);
      __syncthreads();
    }
    else {
      auto gC = tile::getC<BM{}, BN{}, cublasdx::arrangement_of_v_c<BLAS>>(c, M, N, cute::select<0, 1>(tileCoord));
      auto sC = cublasdx::make_tensor(static_cast<ElementC*>(workspace), BLAS::suggest_layout_smem_c());
      __syncthreads();
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, sC, accumulator);
      __syncthreads();
      cublasdx::copy<BLAS, cublasdx::alignment_of<BLAS>::c>(sC, gC);
    }
  }

  template <
    typename TileGEMM,
    typename Activation,
    typename Element,
    typename ElementC
  >
  __forceinline__ __device__
  void fGET_gated(cuda::std::byte* __restrict__ const& workspace,
            const Element* __restrict__ const& a,
            const Element* __restrict__ const& b,
            const Element* __restrict__ const& bV,
            ElementC* __restrict__ const& c,
            const ElementC* __restrict__ const& bias,
            const ElementC* __restrict__ const& biasV,
            const typename TileGEMM::AccumType& swishAlpha,
            const typename TileGEMM::AccumType& swishBeta,
            const int& M, const int& N, const int& K, const int& tileIdx) {
    using BLAS = TileGEMM::BLAS;
    using BM = cute::Int<cublasdx::size_of<BLAS>::m>;
    using BN = cute::Int<cublasdx::size_of<BLAS>::n>;
    constexpr Activation act{};
    constexpr Converter<typename TileGEMM::AccumType, ElementC> loadConv{};
    constexpr Converter<ElementC, typename TileGEMM::AccumType> storeConv{};
    const auto tileCoord = tile::idx2Coord(M / BM{}, N / BN{}, tileIdx);
    constexpr TileGEMM tileMainloop{};
    // bN<=64: shared-A (two accumulators fit). Wider tiles: classic two-pass.
    // NCU10: ElementC reg-resident silu(gate) frees gateCache; spend that smem
    // on GEMM0 pS=2 (wired in flashmoe.cu) to deepen the async K pipeline.
    if constexpr (BN{} <= 64) {
      auto accGate = BLAS::suggest_accumulator();
      auto accUp = BLAS::suggest_accumulator();
      tileMainloop.gated(workspace, a, b, bV, accGate, accUp, M, N, K, tileCoord);
      const auto gD = tile::getBias<BM{}, BN{}>(bias, M, N, cute::select<0, 1>(tileCoord));
      auto d_frag = cublasdx::make_fragment_like<ElementC>(accGate.get_results());
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gD, d_frag, accGate);
      const auto c_frag = accGate.get_results();
      constexpr int accum_size = cublasdx::size(c_frag);
      auto gate_act = cublasdx::make_fragment_like<ElementC>(accGate.get_results());
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        const auto g = (c_frag(i) + loadConv(d_frag(i))) * swishBeta;
        gate_act(i) = storeConv(swishAlpha * act(g));
      });
      auto cv_frag = accUp.get_results();
      const auto gV = tile::getBias<BM{}, BN{}>(biasV, M, N, cute::select<0, 1>(tileCoord));
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gV, d_frag, accUp);
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        cv_frag(i) = cv_frag(i) + loadConv(d_frag(i));
      });
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        d_frag(i) = storeConv(cv_frag(i) * loadConv(gate_act(i)));
      });
      auto gC = tile::getC<BM{}, BN{}, cublasdx::arrangement_of_v_c<BLAS>>(c, M, N, cute::select<0, 1>(tileCoord));
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, gC, accUp);
    } else {
      auto* __restrict__ gateCache = workspace + cutlass::round_up(cute::max(TileGEMM::SharedSizeC::value,
          TileGEMM::SharedSizeAB::value), TileGEMM::GeneralAlignment::value);
      auto accumulator = BLAS::suggest_accumulator();
      tileMainloop(workspace, a, b, accumulator, M, N, K, tileCoord);
      __syncthreads();
      const auto gD = tile::getBias<BM{}, BN{}>(bias, M, N, cute::select<0, 1>(tileCoord));
      auto d_frag = cublasdx::make_fragment_like<ElementC>(accumulator.get_results());
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gD, d_frag, accumulator);
      const auto c_frag = accumulator.get_results();
      constexpr int accum_size = cublasdx::size(c_frag);
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        const auto g = (c_frag(i) + loadConv(d_frag(i))) * swishBeta;
        d_frag(i) = storeConv(swishAlpha * act(g));
      });
      auto sGate = cublasdx::make_tensor(reinterpret_cast<ElementC*>(gateCache), BLAS::suggest_layout_smem_c());
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, sGate, accumulator);
      tileMainloop(workspace, a, bV, accumulator, M, N, K, tileCoord);
      auto cv_frag = accumulator.get_results();
      const auto gV = tile::getBias<BM{}, BN{}>(biasV, M, N, cute::select<0, 1>(tileCoord));
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(gV, d_frag, accumulator);
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        cv_frag(i) = cv_frag(i) + loadConv(d_frag(i));
      });
      __syncthreads();
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(sGate, d_frag, accumulator);
      cute::for_each(cute::make_int_sequence<accum_size>{}, [&](auto i) {
        d_frag(i) = storeConv(cv_frag(i) * loadConv(d_frag(i)));
      });
      // Direct rmem->gmem on two-pass (HYB14): skip sC bounce.
      auto gC = tile::getC<BM{}, BN{}, cublasdx::arrangement_of_v_c<BLAS>>(c, M, N, cute::select<0, 1>(tileCoord));
      cublasdx::copy_fragment<cublasdx::alignment_of<BLAS>::c>(d_frag, gC, accumulator);
    }
  }

  struct ProcessorArgs {
    unsigned int* const sQ = nullptr;
    uint64_t* const pDB = nullptr;
    unsigned int* const tQH = nullptr;
    Task* const tQ = nullptr;
    Task* const ptQ = nullptr;
    unsigned int* const tQS = nullptr;

    ProcessorArgs() = default;
    __device__ __forceinline__
    ProcessorArgs(unsigned int* const& sq,
                  TQSignal* const& pdb,
                  unsigned int* const& tqh,
                  Task* const& tq,
                  Task* const& ptq,
                  unsigned int* const& tqs) :
      sQ(sq), pDB(reinterpret_cast<uint64_t*>(pdb)), tQH(tqh), tQ(tq), ptQ(ptq), tQS(tqs) {
    }
  };

  template <bool Pipe2, typename PBM>
  __device__ __forceinline__
  uint8_t consumeProdBit(const PBM& bm, uint8_t* const raw, const bool batch1,
                         const uint peer, const uint lei, const uint m, const uint n,
                         const uint nLx, const uint ecTilesM, const uint tilesN1) {
    if constexpr (Pipe2) {
      if (batch1) {
        const size_t idx = ((static_cast<size_t>(peer) * nLx + lei) * ecTilesM + m) * tilesN1 + n;
        const uint8_t prev = raw[idx];
        const auto bit = static_cast<uint8_t>(prev == 0 ? 1 : 0);
        raw[idx] = bit;
        return bit;
      }
    }
    const auto prev = static_cast<uint8_t>(bm(peer, lei, m, n));
    const auto bit = static_cast<uint8_t>(prev == 0 ? 1 : 0);
    bm(peer, lei, m, n) = bit;
    return bit;
  }

  template <
    PeerConnectivity p,
    int threads,
    bool Pipe2 = false
  >
  __device__ __forceinline__
  void notifyNext(void* __restrict__ const& workspace, const Task& task, Task* __restrict__ const& tQ,
                  const uint& tasks, const uint& flagColStride,
                  const uint& offset, uint* __restrict__ const& tQH,
                  PipeState* const pipe = nullptr) {
    auto ingredients = task.ingredients;
    ingredients.taskType = TaskType::GEMM1;
    // registers -> shared memory
    static_assert(sizeof(Task) % sizeof(uint4) == 0 && alignof(Task) % sizeof(uint4) == 0);
    static_assert(cuda::std::is_trivially_copyable_v<Task>);
    using TVT = cutlass::AlignedArray<uint4, sizeof(Task) / sizeof(uint4), alignof(Task)>;
    auto* __restrict__ sTQ = static_cast<TVT*>(workspace);
    for (int i = threadIdx.x; i < tasks; i += threads) {
      const auto tvv = cuda::std::bit_cast<TVT>(
        Task{
          ingredients, task.cData[0], task.cData, task.rcData,
          task.flags + (p == PeerConnectivity::remote ? 0 : i * flagColStride), // col-major indexing
          task.syncIdx, offset + i
      });
      sTQ[i] = tvv;
    }
    __syncthreads();
    // shared memory to global memory
    constexpr int nRows = sizeof(Task) / sizeof(uint4);
    const uint numElems = tasks * nRows; // TODO <- store this in constant memory
    // project TaskQ as a [tasks, nRows] matrix of 128B elements
    auto gT = cute::make_tensor(cute::make_gmem_ptr(reinterpret_cast<uint4*>(tQ)),
                                cute::make_layout(cute::make_shape(tasks, nRows), cute::LayoutRight{}));
    auto sT = cute::make_tensor(cute::make_smem_ptr(static_cast<uint4*>(workspace)),
                                cute::make_layout(cute::make_shape(tasks, nRows), cute::LayoutRight{}));
    for (int i = threadIdx.x; i < numElems; i += threads) {
      const auto rowIdx = i / nRows;
      const auto colIdx = i % nRows;
      gT(rowIdx, colIdx) = sT(rowIdx, colIdx);
    }
    __syncthreads();
    if (!threadIdx.x) {
      cuda::atomic_ref<uint, cuda::thread_scope_device> tqh{*(tQH + task.syncIdx)};
      // notify scheduler
      cuda::std::ignore = tqh.fetch_add(tasks, cuda::memory_order_release);
      if constexpr (Pipe2) {
        pipeNotePublished(pipe, tasks);
      }
    }
  }

  template <
    MLPMatmulType mt,
    Topology topo,
    int threads,
    CombineMode combineMode,
    typename TileGEMM0, // Descriptor for GEMM0
    typename TileGEMM1, // Descriptor for GEMM1
    typename Activation, // Activation function after GEMM0
    typename Element,
    typename PBM,
    bool Pipe2 = false
  >
  __device__ __forceinline__
  void start(cuda::std::byte* __restrict__ const& workspace, // shared memory
             const int& S, // sequence length
             const int& H, // token hidden dimension
             const int& I, // FFN intermediate size
             const uint& roundEC,
             const uint& flagColStride, // ecTilesM * E
             const uint& tilesN0, // I / bN0
             const uint& tilesN1, // H / bN1
             const Element* __restrict__ const& expertUpWeights, // [num_local_experts, H, I]
             const Element* __restrict__ const& expertUpVWeights, // [num_local_experts, H, I]
             const Element* __restrict__ const& biasUp, // [num_local_experts, I]
             const Element* __restrict__ const& biasUpV, // [num_local_experts, I]
             const typename TileGEMM0::AccumType& swishAlpha,
             const typename TileGEMM0::AccumType& swishBeta,
             const Element* __restrict__ const& expertDownWeights, // [num_local_experts, I, H]
             const Element* __restrict__ const& biasDown, // [num_local_experts, H]
             const TPS* __restrict__ const& tokenIndices, // [E, roundEC]
             Element* __restrict__ const& moeOutput,
             Element* __restrict__ const& moeOutput2, // CombineMode::pair scratch, else unused
             const PBM& producerBitMap,
             BitSet* __restrict__ const& consumerCombineBitMap, // ARCH5 sense flips
             const uint& E,
             const uint& ecTilesM,
             const uint& world, // ARCH6 fuse is 1-GPU-only; multi-GPU needs paper combine path
             const uint8_t& stateNumber,
             const Heap& symHeap, const ProcessorArgs& pA,
             PipeState* const pipe = nullptr,
             const uint pipeDispatchBlocks = 0,
             const uint pipeSuperBlock = 0) {
    static_assert(sizeof(Task) % sizeof(uint4) == 0 && alignof(Task) % alignof(uint4) == 0);
    static_assert(cuda::std::is_trivially_copyable_v<Task>);
    __shared__ Task currentTask;
    __shared__ uint globalInterrupt;
    __shared__ uint enqueue;
    __shared__ uint pipeWake;
    __shared__ uint didPipeDispatch;
    TQSignal tqs{0U, 0U};
    static_assert(sizeof(TQSignal) == sizeof(uint64_t) && alignof(TQSignal) == alignof(uint64_t));
    static_assert(sizeof(SignalPayload<PacketStage::last>) == sizeof(uint64_t) &&
      alignof(SignalPayload<PacketStage::last>) == alignof(uint64_t));
    if (!threadIdx.x) {
      globalInterrupt = 0U;
      enqueue = 0U;
      pipeWake = 0U;
      didPipeDispatch = 0U;
    }
    if constexpr (!Pipe2) {
      (void)pipe;
      (void)pipeDispatchBlocks;
      (void)pipeSuperBlock;
    }
    __syncthreads();
    using SQT = cuda::std::underlying_type_t<flashmoe::ReadySignal>;
    constexpr auto taskWidth = sizeof(Task) / sizeof(uint4);
    const size_t expertWeightSize = static_cast<size_t>(I) * H;
    static_assert(taskWidth > 0 && taskWidth < WARP_SIZE);
    while (!tqs.interrupt) {
      FLASHMOE_TRACE_STATE(flashmoe::project_trace::wait);
      if (threadIdx.x / WARP_SIZE == 0) {
        if (threadIdx.x == 0) {
          cuda::atomic_ref<uint64_t, cuda::thread_scope_device> doorbell{*pA.pDB};
          // await new task from scheduler
          auto payload = cuda::std::bit_cast<TQSignal>(doorbell.load(cuda::memory_order_acquire));
          if constexpr (Pipe2) {
            pipeWake = 0U;
          }
          while (payload.signal == tqs.signal && payload.interrupt == 0) {
            payload = cuda::std::bit_cast<TQSignal>(doorbell.load(cuda::memory_order_acquire));
            if constexpr (Pipe2) {
              // Batch 0 compute has drained and the scheduler admitted batch 1.
              // Dispatch CTAs leave the doorbell spin without consuming a task.
              if (payload.signal == tqs.signal && payload.interrupt == 0 && pipeWake == 0
                  && !didPipeDispatch && blockIdx.x < pipeDispatchBlocks && pipe != nullptr) {
                cuda::atomic_ref<uint, cuda::thread_scope_device> ph{pipe->phase};
                if (ph.load(cuda::memory_order_acquire) == 1u) {
                  pipeWake = 1U;
                  break;
                }
              }
            }
          }
          FLASHMOE_TRACE_STATE(flashmoe::project_trace::other);
          if constexpr (Pipe2) {
            if (pipeWake) {
              globalInterrupt = 0U;
            }
            else if (payload.interrupt) {
              constexpr auto TQSZero = cuda::std::bit_cast<uint64_t>(TQSignal{0, 0});
              doorbell.store(TQSZero, cuda::memory_order_relaxed);
              globalInterrupt = payload.interrupt;
              tqs = payload;
            }
            else {
              cuda::atomic_ref<SQT, cuda::thread_scope_device> sqd{*pA.sQ};
              sqd.store(flashmoe::ready, cuda::memory_order_relaxed);
              globalInterrupt = payload.interrupt;
              tqs = payload;
            }
          }
          else {
            if (payload.interrupt) {
              // we need to clear out our mailbox to ensure it's ready for a subsequent epoch
              constexpr auto TQSZero = cuda::std::bit_cast<uint64_t>(TQSignal{0, 0});
              doorbell.store(TQSZero, cuda::memory_order_relaxed);
            }
            else {
              cuda::atomic_ref<SQT, cuda::thread_scope_device> sqd{*pA.sQ};
              // Eagerly indicate readiness for the next task
              sqd.store(flashmoe::ready, cuda::memory_order_relaxed);
            }
            globalInterrupt = payload.interrupt;
            // replace old payload with new one
            tqs = payload;
          }
        }
        __syncwarp();
        if constexpr (!Pipe2) {
          auto payload = cuda::std::bit_cast<uint64_t>(tqs);
          // broadcast new payload from thread 0 to other threads in the warp
          payload = __shfl_sync(0xffffffff, payload, 0);
          tqs = cuda::std::bit_cast<TQSignal>(payload);
          const auto* __restrict__ gtQ = pA.tQ + tqs.decodeSig();
          if (!tqs.interrupt && threadIdx.x < taskWidth) {
            reinterpret_cast<uint4*>(&currentTask)[threadIdx.x] = reinterpret_cast<const uint4*>(gtQ)[threadIdx.x];
          }
        }
        else if (!pipeWake) {
          auto payload = cuda::std::bit_cast<uint64_t>(tqs);
          payload = __shfl_sync(0xffffffff, payload, 0);
          tqs = cuda::std::bit_cast<TQSignal>(payload);
          const auto* __restrict__ gtQ = pA.tQ + tqs.decodeSig();
          if (!tqs.interrupt && threadIdx.x < taskWidth) {
            reinterpret_cast<uint4*>(&currentTask)[threadIdx.x] = reinterpret_cast<const uint4*>(gtQ)[threadIdx.x];
          }
        }
      }
      __syncthreads();
      if constexpr (Pipe2) {
        if (pipeWake) {
          constexpr int bM = cute::get<0>(typename TileGEMM0::TileShape{});
          constexpr int bN0 = cute::get<1>(typename TileGEMM0::TileShape{});
          Heap heapB{pipe->symHeap, pipe->nLx, roundEC, static_cast<uint>(H), sizeof(Element)};
          const int eArg = static_cast<int>(E);
          flashmoe::dispatch<topo, threads, bM, bN0>(
            H, eArg, heapB, static_cast<int>(pipe->EC), static_cast<int>(roundEC),
            static_cast<int>(pipe->epRank), static_cast<int>(world),
            static_cast<int>(pipeSuperBlock), static_cast<int>(pipeDispatchBlocks),
            reinterpret_cast<const Element*>(pipe->tokens), pipe->signals, pipe->expertCounts,
            pipe->tokenIndices, pipe->dispatchSync, pipe->pel, workspace, stateNumber, pipe->dd);
          __syncthreads();
          if (!threadIdx.x) {
            didPipeDispatch = 1U;
          }
          __syncthreads();
          continue;
        }
      }
      tqs.interrupt = globalInterrupt;
      if (!tqs.interrupt) {
        FLASHMOE_TRACE_STATE(flashmoe::project_trace::task,
          static_cast<unsigned>(currentTask.getTaskType()), currentTask.tileIdx);
        // shared -> registers
        switch (const auto task = currentTask; task.getTaskType()) {
        case TaskType::GEMM0: {
          const auto* aP = reinterpret_cast<const Element*>(task.aData);
          const auto* bP = expertUpWeights + expertWeightSize * task.localExpertIdx();
          auto* __restrict__ cP = reinterpret_cast<Element*>(task.cData[0]);
          const auto* __restrict__ biasP = biasUp + static_cast<size_t>(I) * task.localExpertIdx();
          if constexpr (mt == MLPMatmulType::vanilla) {
            fGET<TileGEMM0, Activation>(workspace, aP, bP, cP, biasP, task.M(), I, H, task.tileIdx);
          }
          else {
            const auto* bPv = expertUpVWeights + expertWeightSize * task.localExpertIdx();
            const auto* __restrict__ biasPv = biasUpV + static_cast<size_t>(I) * task.localExpertIdx();
            fGET_gated<TileGEMM0, Activation>(workspace, aP, bP, bPv, cP, biasP, biasPv,
              swishAlpha, swishBeta, task.M(), I, H, task.tileIdx);
          }
          __syncthreads();
          if (!threadIdx.x) {
            cuda::atomic_ref<uint, cuda::thread_scope_device> tileSync{*(pA.tQS + task.syncIdx)};
            const auto isLast = tileSync.fetch_add(1, cuda::memory_order_acq_rel) + 1 == tilesN0;
            enqueue = isLast;
            if (isLast && (topo == Topology::NVLINK_ONLY || !task.isPeerRemote())) {
              // clear the counter as it would no longer be used in this epoch
              tileSync.store(0, cuda::memory_order_relaxed);
            }
          }
          __syncthreads();
          if (enqueue) {
            const auto offset = tilesN1 * (task.tileIdx / tilesN0);
            auto* __restrict__ tQ = pA.ptQ + (task.syncIdx * tilesN1);
            if (topo == Topology::MIXED && task.isPeerRemote()) {
              notifyNext<PeerConnectivity::remote, threads, Pipe2>(workspace, task, tQ, tilesN1, flagColStride,
                offset, pA.tQH, pipe);
            }
            else {
              notifyNext<PeerConnectivity::p2p, threads, Pipe2>(workspace, task, tQ, tilesN1, flagColStride,
                offset, pA.tQH, pipe);
            }
          }
          __syncthreads();
        }
        break;
        case TaskType::GEMM1: {
          const auto* aP = reinterpret_cast<const Element*>(task.aData);
          const auto* bP = expertDownWeights + expertWeightSize * task.localExpertIdx();
          auto* __restrict__ cP = reinterpret_cast<Element*>(task.cData[1]);
          const auto* __restrict__ biasP = biasDown + static_cast<size_t>(H) * task.localExpertIdx();
          constexpr int bM = cute::get<0>(typename TileGEMM1::TileShape{});
          constexpr int bN = cute::get<1>(typename TileGEMM1::TileShape{});
          constexpr int Arch = TileGEMM1::TileArch::value;
          const auto mCoord = task.tileIdx / tilesN1;
          const auto nCoord = task.tileIdx % tilesN1;
          // ARCH6 smem-fuse combine is correct only for world==1 (all tokens/experts local).
          // On multi-GPU NVLINK it wrote into the compute rank's moeOutput with home-rank
          // token indices (~97% error vs reference). Fall back to paper flag+combine path.
          const bool fuseCombine = (topo == Topology::NVLINK_ONLY) && (world <= 1);
          bool batch1 = false;
          uint nLxB = 0;
          uint8_t* rawBM = nullptr;
          if constexpr (Pipe2) {
            batch1 = task.batchId() != 0 && pipe != nullptr;
            if (batch1) {
              rawBM = pipe->producerBM;
              nLxB = pipe->nLx;
            }
          }
          if (fuseCombine) {
            // ARCH6: GEMM1 C stays in smem → combine with SkipGmemLoad (no staging round-trip).
            fGET<TileGEMM1, cublasdx::identity, Element, Element, false>(
              workspace, aP, bP, cP, biasP, task.M(), H, I, task.tileIdx);
            const auto tokenBatchStart = static_cast<uint>(mCoord) * static_cast<uint>(bM);
            const TPS* idBase = tokenIndices;
            Element* out = moeOutput;
            Element* out2 = moeOutput2;
            BitSet* cbm = consumerCombineBitMap;
            if constexpr (Pipe2) {
              if (batch1) {
                idBase = pipe->tokenIndices;
                out = reinterpret_cast<Element*>(pipe->moeOut);
                out2 = reinterpret_cast<Element*>(pipe->scratch);
                cbm = pipe->consumerBM;
              }
            }
            const auto* __restrict__ tokenIds = idBase
              + (static_cast<size_t>(task.expertIdx()) * roundEC + tokenBatchStart);
            const auto tileCoord = cute::make_coord(cute::_0{}, nCoord);
            const auto* __restrict__ slotRank = reinterpret_cast<const uint8_t*>(idBase + static_cast<size_t>(E) * roundEC)
              + (static_cast<size_t>(task.expertIdx()) * roundEC + tokenBatchStart);
            combine<bM, bN, Arch, threads, combineMode, true>(S, H, workspace, tokenIds, out,
              static_cast<const Element*>(nullptr), task.tileSize(), tileCoord, slotRank, out2);
            if (!threadIdx.x) {
              consumeProdBit<Pipe2>(producerBitMap, rawBM, batch1, task.localPeerIdx(),
                task.localExpertIdx(), static_cast<uint>(mCoord), static_cast<uint>(nCoord),
                nLxB, ecTilesM, tilesN1);
              // No flag store — subscriber pre-visits combine flags; sense flipped in-place.
              constexpr uint subCount = threads - WARP_SIZE;
              const auto flagIdx = static_cast<uint>(nCoord) * flagColStride
                + static_cast<uint>(task.expertIdx()) * ecTilesM + static_cast<uint>(mCoord);
              const auto slotIdx = flagIdx / subCount;
              const auto sBIdx = (flagIdx % subCount) + (slotIdx / 32u) * subCount;
              const auto bIdx = slotIdx % 32u;
              cuda::atomic_ref<uint, cuda::thread_scope_device> senseWord{cbm[sBIdx].storage};
              senseWord.fetch_xor(1u << bIdx, cuda::memory_order_relaxed);
            }
          }
          else {
            fGET<TileGEMM1, cublasdx::identity>(workspace, aP, bP, cP, biasP, task.M(), H, I, task.tileIdx);
            __syncthreads();
            if (!threadIdx.x) {
              if (topo == Topology::MIXED && task.isPeerRemote()) {
                cuda::atomic_ref<uint, cuda::thread_scope_device> tileSync{*(pA.tQS + task.syncIdx)};
                const auto doTransfer = tileSync.fetch_add(1,cuda::memory_order_acq_rel) + 1 == (tilesN0 + tilesN1);
                if (doTransfer) {
                  const auto producerBit = consumeProdBit<Pipe2>(producerBitMap, rawBM, batch1,
                    task.localPeerIdx(), task.localExpertIdx(), static_cast<uint>(mCoord), 0u,
                    nLxB, ecTilesM, tilesN1);
                  const auto flagSignal = SignalPayload<PacketStage::last>{
                    static_cast<uint>(mCoord), task.tileSize(), producerBit, stateNumber,
                  };
                  const auto sigPayload = cuda::std::bit_cast<uint64_t>(flagSignal);
                  tileSync.store(0, cuda::memory_order_relaxed);
                  const auto symOffset = static_cast<size_t>(bM) * mCoord * H * sizeof(Element);
                  nvshmem_putmem_signal_nbi(task.rcData + symOffset,
                                            task.cData[1] + symOffset,
                                            static_cast<size_t>(task.tileSize() * H) * sizeof(Element),
                                            task.flags, sigPayload, NVSHMEM_SIGNAL_SET, task.pe());
                }
              }
              else {
                // NVLINK (incl. multi-GPU) and local MIXED: flag home rank to run combine.
                const auto producerBit = consumeProdBit<Pipe2>(producerBitMap, rawBM, batch1,
                  task.localPeerIdx(), task.localExpertIdx(), static_cast<uint>(mCoord),
                  static_cast<uint>(nCoord), nLxB, ecTilesM, tilesN1);
                const auto flagSignal = SignalPayload<PacketStage::last>{
                  static_cast<uint>(mCoord), task.tileSize(), producerBit, stateNumber,
                };
                cuda::atomic_ref<uint64_t, cuda::thread_scope_system> remoteFlags{*task.flags};
                remoteFlags.store(cuda::std::bit_cast<uint64_t>(flagSignal), cuda::memory_order_release);
              }
            }
            __syncthreads();
          }
        }
        break;
        case TaskType::combine: {
          const auto tileCoord = cute::make_coord(cute::_0{}, task.combineTileIdx());
          bool batch1 = false;
          if constexpr (Pipe2) {
            batch1 = task.batchId() != 0 && pipe != nullptr;
          }
          const Heap heapB = (Pipe2 && batch1)
            ? Heap{pipe->symHeap, pipe->nLx, roundEC, static_cast<uint>(H), sizeof(Element)}
            : symHeap;
          const auto& heapUse = (Pipe2 && batch1) ? heapB : symHeap;
          const auto* __restrict__ tokens = reinterpret_cast<Element*>(heapUse.template advance<1, 1>(task.epRank(),
            task.localExpertIdx(), static_cast<int>(task.tokenBatchStart())));
          using Tiler = TileGEMM1::TileShape;
          constexpr int bM = cute::get<0>(Tiler{});
          constexpr int bN = cute::get<1>(Tiler{});
          constexpr int Arch = TileGEMM1::TileArch::value;
          const TPS* idBase = tokenIndices;
          Element* out = moeOutput;
          Element* out2 = moeOutput2;
          if constexpr (Pipe2) {
            if (batch1) {
              idBase = pipe->tokenIndices;
              out = reinterpret_cast<Element*>(pipe->moeOut);
              out2 = reinterpret_cast<Element*>(pipe->scratch);
            }
          }
          // tIds has shape [E, roundEC] with a row-major layout
          const auto* __restrict__ tokenIds = idBase + (task.expertIdx() * roundEC + task.tokenBatchStart());
          const auto* __restrict__ slotRank = reinterpret_cast<const uint8_t*>(idBase + static_cast<size_t>(E) * roundEC)
            + (static_cast<size_t>(task.expertIdx()) * roundEC + task.tokenBatchStart());
          combine<bM, bN, Arch, threads, combineMode>(S, H, workspace, tokenIds, out, tokens, task.tileSize(),
          tileCoord, slotRank, out2);
        }
        break;
        }
        if constexpr (Pipe2) {
          __syncthreads();
          if (!threadIdx.x && pipe != nullptr) {
            __threadfence();
            atomicAdd(&pipe->completed, 1u);
          }
        }
#if FLASHMOE_PROJECT_TRACE
        __syncthreads(); // trace boundary includes completion by all task threads
        FLASHMOE_TRACE_STATE(flashmoe::project_trace::other);
#endif
      }
    }
    FLASHMOE_TRACE_STATE(flashmoe::project_trace::other);
  }
}
#endif //FLASHMOE_COMPUTE_CUH
