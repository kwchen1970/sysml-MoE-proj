/******************************************************************************
 * Copyright (c) 2026, Osayamen Jonathan Aimuyo.
 ******************************************************************************/

//
// Created by Jonathan on 7/4/24.
//

#ifndef FLASHMOE_SUBSCRIBER_CUH
#define FLASHMOE_SUBSCRIBER_CUH
#include <cuda/atomic>
#include <nvshmem.h>

#include "infra/atomics.cuh"
#include "infra/bitset.cuh"
#include "infra/dq.cuh"
#include "infra/fuse8_params.cuh"
#include "infra/heap.cuh"
#include "infra/signal.cuh"
#include "infra/structures.cuh"
#include "infra/task.cuh"

namespace flashmoe::subscriber
{
  struct Args {
    uint64_t* const flags; // symmetric global
    Task* const tQ; // global
    cuda::std::byte* const GEMM0Staging;
    BitSet* const senseBitSets; // shared
    BitSet* const visitedSet; // shared
    uint* interrupt; // shared
    unsigned int* const tQHead; // shared
    const PLI* const pL; // shared
    const LXI* const lX; // shared
    const ELI* const eL; // shared
    uint* const status; // shared
    uint* const taskCount; // shared
    const int world; // ep world
    const int nLx; // number of local experts
    const uint gfSfC; // global first stage flag count -> global expert slots * epWorld
    const int epRank;
    const uint roundEC;
    const uint E; // number of experts
    const uint I; // FFN intermediate size
    const uint tilesN0; // tiles across FFN intermediate size
    const uint tilesN1; // tiles across hidden dim
    const uint ecTilesM; // ceil_div(EC, tileM)
    const uint ecSignalCount;
    const uint16_t tIdx;
    const uint8_t stateNumber;
    const fuse8::Params f8;

    __device__ __forceinline__
    Args(uint64_t* const& _signals, Task* const& tq,
         cuda::std::byte* const& gemm0Staging,
         BitSet* __restrict__ const& senseBitsets,
         BitSet* __restrict__ const& vs_,
         uint* __restrict__ const& interrupt_,
         unsigned int* __restrict__ const& tQHead_,
         const PLI* __restrict__ const& pL_,
         const LXI* __restrict__ const& lX_,
         const ELI* __restrict__ const& eL_,
         uint* __restrict__ const& status_,
         unsigned int* __restrict__ const& taskCount_,
         const int& world_,
         const int& nLx, const uint& firstStageFlagCount,
         const int& epRank_, const uint& roundEC_, const int& experts_,
         const int& ffn_i_size,
         const uint& tid_, const int& tilesN0_, const int& tilesN1_, const int& eCTilesM_,
         const uint16_t& sNo, const fuse8::Params& f8_ = {}) :
      flags(_signals),
      tQ(tq + tid_),
      GEMM0Staging(gemm0Staging),
      senseBitSets(senseBitsets),
      visitedSet(vs_),
      interrupt(interrupt_ + (tid_ / WARP_SIZE)),
      tQHead(tQHead_ + tid_),
      pL(pL_),
      lX(lX_),
      eL(eL_),
      status(status_),
      taskCount(taskCount_),
      gfSfC(firstStageFlagCount),
      world(world_),
      nLx(nLx),
      epRank(epRank_), roundEC(roundEC_),
      E(experts_), I(ffn_i_size),
      tilesN0(tilesN0_), tilesN1(tilesN1_), ecTilesM(eCTilesM_), ecSignalCount(ecTilesM * tilesN1),
      tIdx(tid_),
      stateNumber(sNo),
      f8(f8_) {
    }
  };

  __device__ __forceinline__
  bool expectedState(const uint8_t currentSense, const uint8_t receivedSense, const uint8_t currentState, const
                     uint8_t receivedState) {
    // assert(currentSense == 1 || currentSense == 0);
    // assert(receivedSense == 1 || receivedSense == 0);
    return currentSense != receivedSense && currentState == receivedState;
  }

  /// Decodes a single packet from the initial stage
  template <
    int subscriberCount,
    PacketStage s,
    PeerConnectivity p,
    int bM = -1,
    typename Element = void>
  struct Decoder {
    static_assert(s == PacketStage::initial);
    __device__ __forceinline__
    void operator()(const Args& args,
                    const Heap& heap,
                    cuda::std::byte* __restrict__ sHeap,
                    Ingredients& ingredients,
                    uint64_t* const& flags,
                    const cuda::std::byte* const& packet,
                    unsigned int const& routedTokens,
                    int const& peer, // relative to the EP group
                    const uint& laneId,
                    uint& lTQHead) const {
      static_assert(bM > 0);
      const auto qIdx = DQ::sNext<DQType::stride, subscriberCount>(lTQHead);
      const auto fTilesM = routedTokens / bM;
      // expert, peer offset
      const auto sO = args.ecTilesM * (peer * args.nLx + ingredients.localExpertIdx);
      cuda::std::array<cuda::std::byte*, GEMMs> taskResults{};
      // Staging buffer for results of GEMM0
      const size_t stagingOffset = static_cast<size_t>(args.roundEC) * args.I * sizeof(Element) *
        static_cast<size_t>(peer * args.nLx + ingredients.localExpertIdx);
      taskResults[0] = args.GEMM0Staging + stagingOffset;
      // Egress packet buffer
      auto* rcData = sHeap + heap.advanceOffset<1, 1>(args.epRank, ingredients.localExpertIdx);
      auto* intraStaging = sHeap + heap.advanceOffset<1, 0>(peer, ingredients.localExpertIdx);
      taskResults[1] = p == PeerConnectivity::remote ? intraStaging : rcData;
      const auto wT = fTilesM * args.tilesN0;
      const auto fS = wT / WARP_SIZE + (laneId < wT % WARP_SIZE);
      const auto rT = args.tilesN0 % WARP_SIZE;
      const auto lS = args.tilesN0 / WARP_SIZE + (rT > 0 ? laneId < rT : 0);
      const auto tSlice = fS + (routedTokens % bM == 0 ? 0 : lS);

      for (int i = 0; i < fS; ++i) {
        const auto tileIdx = laneId + i * WARP_SIZE;
        const auto rowIdx = tileIdx / args.tilesN0;
        const auto syncIdx = sO + rowIdx;
        ingredients.tileSize = bM;
        args.tQ[DQ::next<DQType::stride, subscriberCount>(qIdx, i)] = Task{
          ingredients, packet, taskResults, rcData, flags + rowIdx, syncIdx, tileIdx
        };
      }

      // residue tile
      if (const auto residue = routedTokens - fTilesM * bM; residue) {
        for (uint j = 0; j < lS; j++) {
          const auto tileIdx = fTilesM * args.tilesN0 + laneId + j * WARP_SIZE;
          const auto syncIdx = sO + fTilesM;
          ingredients.tileSize = static_cast<uint16_t>(residue);
          args.tQ[DQ::next<DQType::stride, subscriberCount>(qIdx, fS + j)] = Task{
            ingredients, packet, taskResults, rcData, flags + fTilesM, syncIdx, tileIdx
          };
        }
      }

      if (tSlice) {
        lTQHead += tSlice;
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> tqh{*args.tQHead};
        cuda::std::ignore = tqh.fetch_add(tSlice, cuda::memory_order_release);
      }
    }
  };


  template <int subscriberCount>
  struct Decoder<subscriberCount, PacketStage::last, PeerConnectivity::p2p> {
    __device__ __forceinline__
    void operator()(const Args& args, const Ingredients& ingredients, unsigned int& lTQHead) const {
      static_assert(alignof(Task) % alignof(Ingredients) == 0);
      // now let's decode this single tile
      // Note: we intentionally modeled the Task struct so that the below compiles to a single 128B
      // instruction rather than 4 of them, which would have been the case if we updated the entire Task object.
      auto* tQp = &((args.tQ + DQ::sNext<DQType::stride, subscriberCount>(lTQHead++))->ingredients);
      cuda::ptx::st(cuda::ptx::space_global, tQp, ingredients);
      cuda::atomic_ref<unsigned int, cuda::thread_scope_block> tqh{*args.tQHead};
      // notifies scheduler of work
      cuda::std::ignore = tqh.fetch_add(1, cuda::memory_order_release);
    }
  };

  template <int subscriberCount>
  struct Decoder<subscriberCount, PacketStage::last, PeerConnectivity::remote> {
    __device__ __forceinline__
    void operator()(const Args& args, Ingredients& ingredients, unsigned int& lTQHead) const {
      const auto qIdx = DQ::sNext<DQType::stride, subscriberCount>(lTQHead);
      for (uint i = 0; i < args.tilesN1; ++i) {
        ingredients.stash = i;
        auto* tQp = &((args.tQ + DQ::next<DQType::stride, subscriberCount>(qIdx, i))->ingredients);
        cuda::ptx::st(cuda::ptx::space_global, tQp, ingredients);
      }
      lTQHead += args.tilesN1;
      cuda::atomic_ref<unsigned int, cuda::thread_scope_block> tqh{*args.tQHead};
      cuda::std::ignore = tqh.fetch_add(args.tilesN1, cuda::memory_order_release);
    }
  };

  __device__
  enum class SubscriberStage {
    initial,
    final
  };

  // Self-correct Termination Bound
  __device__ __forceinline__
  void sTB(const Args& args, const int& peer, const int& peerTaskTiles = 0) {
    if (!atomicTAS<cuda::thread_scope_block>(args.status + peer)) {
      const auto superfluous = (args.tilesN0 + args.tilesN1) * ((args.nLx * args.ecTilesM) - peerTaskTiles);
      atomicSub_block(args.taskCount, superfluous);
    }
  }

  /// Enqueue GEMM0 for one NVLink peer slab (stock Decoder path).
  template <int subscriberCount, int bM, typename Element>
  __device__ __forceinline__
  void enqueuePeerP2P(const Args& args, const Heap& symHeap, const int peerIdx, const int myLocalExIdx,
                      const unsigned routedTokens, const uint laneId, uint& ltQHead) {
    constexpr Decoder<subscriberCount, PacketStage::initial, PeerConnectivity::p2p, bM, Element> fPd{};
    const auto lXI = args.lX[myLocalExIdx];
    const auto pLI = args.pL[peerIdx];
    const auto* packet = symHeap.advance<0, 1>(peerIdx, myLocalExIdx);
    Ingredients ingredients{};
    ingredients.localExpertIdx = myLocalExIdx;
    ingredients.expertIdx = lXI.expertIndex;
    ingredients.taskType = TaskType::GEMM0;
    ingredients.peerIdx = pLI.pe;
    ingredients.M = cute::ceil_div(routedTokens, bM) * bM;
    ingredients.stash = peerIdx;
    ingredients.isPeerRemote = 0;
    auto* nFlags = pLI.remoteSFlags + args.gfSfC + lXI.expertIndex * args.ecTilesM;
    fPd(args, symHeap, pLI.remoteSHeap, ingredients, nFlags, packet, routedTokens, peerIdx, laneId, ltQHead);
  }

  /// Phase B: gather two peer A slabs into one M-tile; weights stream once through GEMM0.
  /// Returns false (caller enqueues each peer alone) when the pair does not fit.
  template <int subscriberCount, int bM, typename Element>
  __device__ __forceinline__
  bool enqueueGatheredPair(const Args& args, const Heap& symHeap,
                           const int peer0, const int peer1, const int myLocalExIdx,
                           const unsigned tokens0, const unsigned tokens1,
                           const int pairSlot, const uint laneId, uint& ltQHead) {
    const auto lXI = args.lX[myLocalExIdx];
    const auto p0 = args.pL[peer0];
    const auto p1 = args.pL[peer1];
    const auto M0 = cute::ceil_div(tokens0, bM) * bM;
    const auto M1 = cute::ceil_div(tokens1, bM) * bM;
    const auto M = M0 + M1;
    // Ingredients::M is 32-bit; high half carries this pair's M0 so two pairs
    // of the same expert do not share one pairM0 slot.
    if (pairSlot < 0 || pairSlot >= fuse8::MAX_PAIRS || M0 >= 65536u || M >= 65536u ||
        args.f8.gatherA == nullptr) {
      return false;
    }
    const auto* pkt0 = symHeap.advance<0, 1>(peer0, myLocalExIdx);
    const auto* pkt1 = symHeap.advance<0, 1>(peer1, myLocalExIdx);
    // Row bytes = elementBytes * tokenDim (Heap token stride).
    const size_t rowBytesA = symHeap.advanceOffset<0, 1>(0, 0, 1) - symHeap.advanceOffset<0, 1>(0, 0, 0);
    const size_t pairABytes = static_cast<size_t>(2u) * args.roundEC * rowBytesA;
    const size_t pairCBytes = static_cast<size_t>(2u) * args.roundEC *
      (static_cast<size_t>(sizeof(Element)) * args.I);
    const size_t slot = static_cast<size_t>(myLocalExIdx) * static_cast<size_t>(fuse8::MAX_PAIRS) +
      static_cast<size_t>(pairSlot);
    auto* gA = args.f8.gatherA + slot * pairABytes;
    auto* gC = args.f8.gatherC + slot * pairCBytes;
    const unsigned nEl = static_cast<unsigned>(rowBytesA / sizeof(Element));
    // Warp-striped copy of A rows into contiguous gather buffer (pad rows left untouched).
    for (unsigned r = laneId; r < tokens0; r += WARP_SIZE) {
      const auto* src = reinterpret_cast<const Element*>(
        reinterpret_cast<const cuda::std::byte*>(pkt0) + static_cast<size_t>(r) * rowBytesA);
      auto* dst = reinterpret_cast<Element*>(gA + static_cast<size_t>(r) * rowBytesA);
      for (unsigned c = 0; c < nEl; ++c) dst[c] = src[c];
    }
    for (unsigned r = laneId; r < tokens1; r += WARP_SIZE) {
      const auto* src = reinterpret_cast<const Element*>(
        reinterpret_cast<const cuda::std::byte*>(pkt1) + static_cast<size_t>(r) * rowBytesA);
      auto* dst = reinterpret_cast<Element*>(gA + (static_cast<size_t>(M0) + r) * rowBytesA);
      for (unsigned c = 0; c < nEl; ++c) dst[c] = src[c];
    }
    __syncwarp();

    // Decode GEMM0 tiles over combined M; each row carries that half's peer bookkeeping.
    const auto qIdx = DQ::sNext<DQType::stride, subscriberCount>(ltQHead);
    const auto fTilesM = M / bM;
    const auto wT = fTilesM * args.tilesN0;
    const auto fS = wT / WARP_SIZE + (laneId < wT % WARP_SIZE);
    for (int i = 0; i < static_cast<int>(fS); ++i) {
      const auto tileIdx = laneId + i * WARP_SIZE;
      const auto rowIdx = tileIdx / args.tilesN0;
      const bool half1 = rowIdx >= (M0 / bM);
      const auto localRow = half1 ? rowIdx - (M0 / bM) : rowIdx;
      const auto peer = half1 ? peer1 : peer0;
      const auto& pLI = half1 ? p1 : p0;
      const auto tokens = half1 ? tokens1 : tokens0;
      const auto halfM = half1 ? M1 : M0;
      const auto sO = args.ecTilesM * (peer * args.nLx + myLocalExIdx);
      cuda::std::array<cuda::std::byte*, GEMMs> taskResults{};
      taskResults[0] = gC;
      auto* rcData = pLI.remoteSHeap + symHeap.advanceOffset<1, 1>(args.epRank, myLocalExIdx);
      taskResults[1] = rcData;
      auto* nFlags = pLI.remoteSFlags + args.gfSfC + lXI.expertIndex * args.ecTilesM;
      Ingredients ingredients{};
      ingredients.localExpertIdx = myLocalExIdx;
      ingredients.expertIdx = lXI.expertIndex;
      ingredients.taskType = TaskType::GEMM0;
      ingredients.peerIdx = pLI.pe;
      ingredients.M = (static_cast<unsigned>(M0) << 16) | static_cast<unsigned>(M);
      ingredients.stash = static_cast<uint16_t>(peer);
      ingredients.isPeerRemote = fuse8::GATHERED;
      ingredients.tileSize = bM;
      if (localRow + 1 == halfM / bM && (tokens % bM) != 0) {
        ingredients.tileSize = static_cast<uint16_t>(tokens % bM);
      }
      args.tQ[DQ::next<DQType::stride, subscriberCount>(qIdx, i)] = Task{
        ingredients, gA, taskResults, rcData, nFlags + localRow, sO + localRow, tileIdx
      };
    }
    if (fS) {
      ltQHead += fS;
      cuda::atomic_ref<unsigned int, cuda::thread_scope_block> tqh{*args.tQHead};
      cuda::std::ignore = tqh.fetch_add(fS, cuda::memory_order_release);
    }
    return true;
  }

  template <
    SubscriberStage s,
    Topology topo,
    typename Element,
    int subscriberCount,
    int bM
  >
  struct Subscriber {
    static_assert(s == SubscriberStage::initial);
    __device__ __forceinline__
    void operator()(const Heap& symHeap,
                    const Args& args,
                    uint64_t* __restrict__ const& flags,
                    BitSet* __restrict__ const& bitSet,
                    const int& stageLength,
                    uint& pending, uint& ltQHead) const {
      constexpr int sNW = subscriberCount / WARP_SIZE;
      const auto currentStateNumber = static_cast<uint16_t>(args.stateNumber);
      /// Flags has dimension [W, L], where W is expert parallel world and L is number of local experts
      constexpr Decoder<subscriberCount, PacketStage::initial, PeerConnectivity::p2p, bM, Element> fPd{};
      constexpr Decoder<subscriberCount, PacketStage::initial, PeerConnectivity::remote, bM, Element> fRd{};
      constexpr int bSw = sizeof(uint) * 8U;
      const auto laneId = args.tIdx % WARP_SIZE;
      const auto warpId = args.tIdx / WARP_SIZE;
      const bool f8Delay = args.f8.enabled && args.f8.mode >= 1 && topo == Topology::NVLINK_ONLY
        && args.world > 1 && args.world <= 4;
      for (int i = 0; i < stageLength; ++i) {
        // note we do not need to check sense bits here because it is guaranteed that
        // every mailbox covered here will always be updated per epoch by every process in the world.
        const auto vSIdx = i / bSw;
        const auto vIdx = i % bSw;
        // BT-FUSE-3: scan [W, nLx] flags expert-major so all peers' row blocks of one local
        // expert are enqueued together and share its weights in L2 (W x weight reads otherwise).
        const auto slot = warpId + i * sNW;
        const auto peerIdx = slot % args.world;
        const auto myLocalExIdx = slot / args.world;
        const auto flagIdx = peerIdx * args.nLx + myLocalExIdx;
        const auto pLI = args.pL[peerIdx];
        uint64_t signal = SignalConstants::ground;
        bool newlyReady = false;
        if (laneId == 0) {
          auto visitedSet = bitSet[warpId + vSIdx * sNW];
          if (!visitedSet.get(vIdx)) {
            if (topo == Topology::MIXED && pLI.isRemote) {
              // RDMA peer
              signal = nvshmem_signal_fetch(flags + flagIdx);
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(signal);
              if (sigPayload.stateNumber == currentStateNumber) {
                // set visited bit
                // self-correct the termination bound
                sTB(args, peerIdx, sigPayload.totalTilesM);
                visitedSet.set(vIdx);
                newlyReady = true;

                // enforce memory consistency of expected packet
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
                const bool isPacketHere = nvshmem_uint64_test(flags + flagIdx,NVSHMEM_CMP_EQ, signal);
                if (!isPacketHere) {
                  /*this scenario means that this peer sent another packet in between us
                  observing the signal and testing the signal's presence.
                  This is fine, specifically within our protocol,
                  this occurs if the producer previously sent a noop,
                  advanced to the next epoch and sent another packet.
                  we simply do nothing in this scenario as
                  we will process the new packet in the next epoch.
                  */
                  if (__builtin_expect(sigPayload.routedTokens > 0, 0)) {
                    // protocol violation
                    __trap();
                  }
                }
              }
              else if (sbs::ahead(sigPayload.stateNumber, currentStateNumber)) {
                /*
                Their sequence number is ahead of ours,
                meaning that we missed processing a preceding packet
                of theirs before they sent this current packet.
                In short, they overrode those prior sequence bits before we observed them.
                This occurrence is fine and more importantly,
                only happens if the preceding, overridden packet was a noop.
                Thus, as we catch up to them, we self-correct
                our termination bound to avoid a deadlock.
                */
                sTB(args, peerIdx);
                // set visited bit
                visitedSet.set(vIdx);
                newlyReady = true;
              }
            }
            else {
              // NVLink peer
              cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
              signal = f.load(cuda::memory_order::acquire);
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(signal);
              if (sigPayload.stateNumber == currentStateNumber) {
                sTB(args, peerIdx, sigPayload.totalTilesM);
                visitedSet.set(vIdx);
                newlyReady = true;
              }
              else if (sbs::ahead(sigPayload.stateNumber, currentStateNumber)) {
                sTB(args, peerIdx);
                // set visited bit
                visitedSet.set(vIdx);
                newlyReady = true;
              }
            }
            // update state
            bitSet[warpId + vSIdx * sNW] = visitedSet;
          }
        }
        __syncwarp();
        // broadcast received signal from leader to others
        signal = __shfl_sync(0xffffffff, signal, 0);
        newlyReady = __shfl_sync(0xffffffff, newlyReady, 0);
        const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(signal);
        const bool expected = sigPayload.stateNumber == currentStateNumber;
        const bool ahead = sbs::ahead(sigPayload.stateNumber, currentStateNumber);
        pending -= (expected || ahead)? 1 : 0;
        if (f8Delay && newlyReady) {
          if (laneId == 0) {
            atomicOr(args.f8.readyMask + myLocalExIdx, 1u << peerIdx);
          }
          __syncwarp();
          // Late arrival after this expert was already flushed: enqueue immediately.
          // Atomic load: a plain load can observe the epoch-clear line in L1 and miss the CAS.
          uint32_t flushedWord = 0;
          if (laneId == 0 && args.f8.flushState != nullptr) {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> fs{args.f8.flushState[myLocalExIdx]};
            flushedWord = fs.load(cuda::memory_order_acquire);
          }
          flushedWord = __shfl_sync(0xffffffff, flushedWord, 0);
          const bool flushed = flushedWord != 0;
          if (flushed && expected && sigPayload.routedTokens > 0) {
            enqueuePeerP2P<subscriberCount, bM, Element>(args, symHeap, peerIdx, myLocalExIdx,
              sigPayload.routedTokens, laneId, ltQHead);
          }
        }
        else if (expected && sigPayload.routedTokens > 0) {
          const auto lXI = args.lX[myLocalExIdx];
          const auto* packet = symHeap.advance<0, 1>(peerIdx, myLocalExIdx);

          Ingredients ingredients{};
          ingredients.localExpertIdx = myLocalExIdx;
          ingredients.expertIdx = lXI.expertIndex; // ARCH5: needed for fused GEMM1→combine
          ingredients.taskType = TaskType::GEMM0;
          ingredients.peerIdx = pLI.pe;
          // pad here for compatibility
          ingredients.M = cute::ceil_div(sigPayload.routedTokens, bM) * bM;
          ingredients.stash = peerIdx;
          if (topo == Topology::MIXED && pLI.isRemote) {
            // col-major indexing
            auto* nFlags = args.flags + args.gfSfC + lXI.expertIndex * args.ecTilesM;
            // frd
            ingredients.isPeerRemote = 1;
            fRd(args, symHeap, symHeap.sHeap, ingredients, nFlags, packet,
                sigPayload.routedTokens, peerIdx, laneId, ltQHead);
          }
          else {
            // col-major indexing
            auto* nFlags = pLI.remoteSFlags + args.gfSfC + lXI.expertIndex * args.ecTilesM;
            // fpd
            ingredients.isPeerRemote = 0;
            fPd(args, symHeap, pLI.remoteSHeap, ingredients, nFlags, packet,
                sigPayload.routedTokens, peerIdx, laneId, ltQHead);
          }
        }
      }

    }
  };

  // Publish readyMask writes from every subscriber warp before the flush reads them.
  // A block syncthreads is illegal here: warp 0 is inside the scheduler, not the subscriber.
  template <unsigned subscriberCount>
  __device__ __forceinline__
  void fuse8WarpBarrier() {
    constexpr unsigned nW = subscriberCount / WARP_SIZE;
    __shared__ unsigned f8Cnt;
    const unsigned laneId = threadIdx.x % WARP_SIZE;
    if (laneId == 0) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_block> cnt{f8Cnt};
      const unsigned old = cnt.fetch_add(1u, cuda::memory_order_acq_rel);
      const unsigned done = (old / nW + 1u) * nW;
      while (cnt.load(cuda::memory_order_acquire) < done) {}
    }
    __syncwarp();
  }

  /// Flush experts whose NVLink peers are all ready (or stall fallback).
  /// Called from subscriber::start on every subscriber warp, after fuse8WarpBarrier,
  /// including warps whose first-stage pending is already zero. Flushing inside the
  /// scan deadlocks: the scan can retire every flag before another warp's ready bit
  /// is visible, and start() then never re-enters the scan.
  template <int subscriberCount, int bM, typename Element>
  __device__ __forceinline__
  void flushFuse8(const Heap& symHeap, const Args& args, uint64_t* __restrict__ const& flags,
                  uint& ltQHead) {
    constexpr int sNW = subscriberCount / WARP_SIZE;
    const auto laneId = args.tIdx % WARP_SIZE;
    const auto warpId = args.tIdx / WARP_SIZE;
    const auto currentStateNumber = static_cast<uint16_t>(args.stateNumber);
    for (int e = warpId; e < args.nLx; e += sNW) {
      // Decide from the dispatch flags themselves. readyMask is a cross-warp atomicOr
      // whose plain load stays stale in L1, so a mask-based flush never fires and the
      // kernel waits forever for GEMM0 tasks.
      unsigned tok[4] = {};
      int peersWithTok[4] = {};
      int nTokPeers = 0;
      int nSeen = 0;
      const int nPeers = args.world < 4 ? args.world : 4;
      for (int p = 0; p < nPeers; ++p) {
        const auto flagIdx = p * args.nLx + e;
        uint64_t signal = SignalConstants::ground;
        if (laneId == 0) {
          cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
          signal = f.load(cuda::memory_order_acquire);
        }
        signal = __shfl_sync(0xffffffff, signal, 0);
        const auto sp = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(signal);
        const bool expected = sp.stateNumber == currentStateNumber;
        if (expected || sbs::ahead(sp.stateNumber, currentStateNumber)) {
          ++nSeen;
          if (expected && sp.routedTokens > 0) {
            peersWithTok[nTokPeers] = p;
            tok[nTokPeers] = sp.routedTokens;
            ++nTokPeers;
          }
        }
      }
      uint doFlush = 0;
      if (laneId == 0 && args.f8.flushState != nullptr) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> st{args.f8.flushState[e]};
        if (st.load(cuda::memory_order_acquire) == 0 && nSeen > 0) {
          const bool allReady = nSeen == nPeers;
          const uint stalls = atomicAdd(args.f8.stallCount + e, 1u) + 1u;
          if (allReady || stalls > fuse8::STALL_LIMIT) {
            if (atomicCAS(args.f8.flushState + e, 0u, 1u) == 0u) {
              doFlush = 1;
            }
          }
        }
      }
      doFlush = __shfl_sync(0xffffffff, doFlush, 0);
      if (!doFlush) {
        continue;
      }
      const bool doGather = args.f8.mode >= 2 && args.E >= 128 && args.f8.gatherA != nullptr
        && nTokPeers >= 2;
      if (doGather) {
        int i = 0;
        int slot = 0;
        while (i + 1 < nTokPeers) {
          const bool gathered = enqueueGatheredPair<subscriberCount, bM, Element>(
            args, symHeap, peersWithTok[i], peersWithTok[i + 1], e,
            tok[i], tok[i + 1], slot, laneId, ltQHead);
          if (!gathered) {
            enqueuePeerP2P<subscriberCount, bM, Element>(
              args, symHeap, peersWithTok[i], e, tok[i], laneId, ltQHead);
            enqueuePeerP2P<subscriberCount, bM, Element>(
              args, symHeap, peersWithTok[i + 1], e, tok[i + 1], laneId, ltQHead);
          }
          i += 2;
          ++slot;
        }
        if (i < nTokPeers) {
          enqueuePeerP2P<subscriberCount, bM, Element>(
            args, symHeap, peersWithTok[i], e, tok[i], laneId, ltQHead);
        }
      }
      else {
        for (int i = 0; i < nTokPeers; ++i) {
          enqueuePeerP2P<subscriberCount, bM, Element>(
            args, symHeap, peersWithTok[i], e, tok[i], laneId, ltQHead);
        }
      }
    }
  }

  template <int subscriberCount, int bM, typename Element>
  struct Subscriber<SubscriberStage::final, Topology::MIXED, Element, subscriberCount, bM> {
    __device__ __forceinline__
    void operator()(const Args& args,
                    BitSet* __restrict__ const& bitSet, uint64_t* __restrict__ const& flags,
                    uint& ltQHead, const uint& stageLength) const {
      constexpr int wSet = 16;
      constexpr int bSw = sizeof(uint) * 8U;
      static_assert(wSet == 16 || wSet == 32);
      const int stageTrips = static_cast<int>(stageLength) / wSet;
      constexpr Decoder<subscriberCount, PacketStage::last, PeerConnectivity::p2p> lPd{};
      constexpr Decoder<subscriberCount, PacketStage::last, PeerConnectivity::remote> lRd{};
      const auto nRows = args.ecTilesM * args.E;
      // prefetch
      for (int i = 0; i < stageTrips; ++i) {
        const uint sBIdx = args.tIdx + (i * wSet / bSw) * subscriberCount;
        auto sBS = bitSet[sBIdx];
        auto senseBitSet = args.senseBitSets[sBIdx];
        for (uint j = 0; j < wSet; ++j) {
          const auto slotIdx = i * wSet + j;
          const uint bIdx = (i * wSet + j) % bSw;
          const auto flagIdx = args.tIdx + slotIdx * subscriberCount;
          const auto expertIdx = (flagIdx % nRows) / args.ecTilesM; // col-major
          const auto lookup = args.eL[expertIdx];
          if (!sBS.get(bIdx)) {
            if (lookup.isRemote) {
              // RDMA peer
              const auto signal = nvshmem_signal_fetch(flags + flagIdx);
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(signal);
              const auto expected = expectedState(senseBitSet.get(bIdx),
                                                  sigPayload.senseBit, args.stateNumber,
                                                  sigPayload.stateNumber);
              if (expected) {
                // set visited bit
                sBS.set(bIdx);
                // flip sense bit
                senseBitSet.flip(bIdx);
                // enforce memory consistency
                const bool isPacketHere = nvshmem_uint64_test(flags + flagIdx, NVSHMEM_CMP_EQ,
                                                              signal);
                if (__builtin_expect(!isPacketHere, 0)) {
                  // protocol violation, this should be impossible
                  // if we are here, something insanely wrong has happened external to our program
                  __trap();
                }
                // construct combine ingredients
                Ingredients ingredients{};
                const auto tokenIdx = sigPayload.batchIdx * bM;
                ingredients.expertIdx = expertIdx;
                ingredients.M = tokenIdx;
                ingredients.localExpertIdx = lookup.localExpertIndex;
                ingredients.peerIdx = lookup.epRank;
                ingredients.tileSize = sigPayload.tokensM;
                ingredients.taskType = TaskType::combine;
                ingredients.isPeerRemote = 1;
                lRd(args, ingredients, ltQHead);
              }
            }
            else {
              // NVLink peer
              cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(
                f.load(cuda::memory_order_acquire));
              const auto expected = expectedState(senseBitSet.get(bIdx),
                                                  sigPayload.senseBit, args.stateNumber,
                                                  sigPayload.stateNumber);
              if (expected) {
                sBS.set(bIdx);
                // flip sense bit
                senseBitSet.flip(bIdx);
                const auto tokenIdx = sigPayload.batchIdx * bM;
                // construct combine ingredients
                Ingredients ingredients{};
                ingredients.expertIdx = expertIdx;
                ingredients.M = tokenIdx;
                ingredients.localExpertIdx = lookup.localExpertIndex;
                ingredients.peerIdx = lookup.epRank;
                ingredients.tileSize = sigPayload.tokensM;
                ingredients.stash = flagIdx / nRows; // combine tileIdx
                ingredients.taskType = TaskType::combine;
                ingredients.isPeerRemote = 0;
                lPd(args, ingredients, ltQHead);
              }
            }
          }
        }
        // checkpoint bitsets
        bitSet[sBIdx] = sBS;
        args.senseBitSets[sBIdx] = senseBitSet;
      }
      if (const auto residue = stageLength - stageTrips * wSet; residue) {
        const uint sBIdx = args.tIdx + (stageTrips * wSet / bSw) * subscriberCount;
        auto sBS = bitSet[sBIdx];
        auto senseBitSet = args.senseBitSets[sBIdx];
        for (uint j = 0; j < residue; ++j) {
          const auto slotIdx = stageTrips * wSet + j;
          const uint bIdx = (stageTrips * wSet + j) % bSw;
          const auto flagIdx = args.tIdx + slotIdx * subscriberCount;
          const auto expertIdx = (flagIdx % nRows) / args.ecTilesM; // col-major
          const auto lookup = args.eL[expertIdx];
          if (!sBS.get(bIdx)) {
            if (lookup.isRemote) {
              const auto signal = nvshmem_signal_fetch(flags + flagIdx);
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(signal);
              const auto expected = expectedState(senseBitSet.get(bIdx),
                                                  sigPayload.senseBit, args.stateNumber,
                                                  sigPayload.stateNumber);
              if (expected) {
                sBS.set(bIdx);
                // flip sense bit
                senseBitSet.flip(bIdx);
                const bool isPacketHere = nvshmem_uint64_test(flags + flagIdx, NVSHMEM_CMP_EQ,
                                                              signal);
                if (__builtin_expect(!isPacketHere, 0)) {
                  __trap();
                }
                Ingredients ingredients{};
                const auto tokenIdx = sigPayload.batchIdx * bM;
                ingredients.expertIdx = expertIdx;
                ingredients.M = tokenIdx;
                ingredients.localExpertIdx = lookup.localExpertIndex;
                ingredients.peerIdx = lookup.epRank;
                ingredients.tileSize = sigPayload.tokensM;
                ingredients.taskType = TaskType::combine;
                ingredients.isPeerRemote = 1;
                lRd(args, ingredients, ltQHead);
              }
            }
            else {
              cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
              const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(
                f.load(cuda::memory_order_acquire));
              const auto expected = expectedState(senseBitSet.get(bIdx),
                                                  sigPayload.senseBit, args.stateNumber,
                                                  sigPayload.stateNumber);
              if (expected) {
                sBS.set(bIdx);
                // flip sense bit
                senseBitSet.flip(bIdx);
                const auto tokenIdx = sigPayload.batchIdx * bM;
                // construct combine ingredients
                Ingredients ingredients{};
                ingredients.expertIdx  = expertIdx;
                ingredients.M = tokenIdx;
                ingredients.localExpertIdx = lookup.localExpertIndex;
                ingredients.peerIdx = lookup.epRank;
                ingredients.tileSize = sigPayload.tokensM;
                ingredients.stash = flagIdx / nRows;
                ingredients.taskType = TaskType::combine;
                ingredients.isPeerRemote = 0;
                lPd(args, ingredients, ltQHead);
              }
            }
          }
        }
        // update bitset
        bitSet[sBIdx] = sBS;
        args.senseBitSets[sBIdx] = senseBitSet;
      }
    }
  };

  template <int subscriberCount, int bM, typename Element>
  struct Subscriber<SubscriberStage::final, Topology::NVLINK_ONLY, Element, subscriberCount, bM> {
    // every peer is P2P-connected
    __device__ __forceinline__
    void operator()(const Args& args, BitSet* __restrict__ const& bitSet, uint64_t* __restrict__ const& flags,
    uint& ltQHead, const uint& stageLength) const {
      constexpr int wSet = 16;
      constexpr int bSw = sizeof(uint) * 8U;
      static_assert(wSet == 16 || wSet == 32);
      const uint stageTrips = stageLength / wSet;
      constexpr Decoder<subscriberCount, PacketStage::last, PeerConnectivity::p2p> lPd{};
      const auto nRows = args.ecTilesM * args.E;
      for (int i = 0; i < stageTrips; ++i) {
        const uint sBIdx = args.tIdx + (i * wSet / bSw) * subscriberCount;
        auto sBS = bitSet[sBIdx];
        auto senseBitSet = args.senseBitSets[sBIdx];
        for (uint j = 0; j < wSet; ++j) {
          const auto slotIdx = i * wSet + j;
          const uint bIdx = (i * wSet + j) % bSw;
          const auto flagIdx = args.tIdx + slotIdx * subscriberCount;
          const auto expertIdx = (flagIdx % nRows) / args.ecTilesM; // col-major
          const auto lookup = args.eL[expertIdx];
          if (!sBS.get(bIdx)) {
            // NVLink peer
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
            const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(
              f.load(cuda::memory_order_acquire));
            const auto expected = expectedState(senseBitSet.get(bIdx),
                                                sigPayload.senseBit, args.stateNumber,
                                                sigPayload.stateNumber);
            if (expected) {
              sBS.set(bIdx);
              senseBitSet.flip(bIdx);
              const auto tokenIdx = sigPayload.batchIdx * bM;
              // construct combine ingredients
              Ingredients ingredients{};
              ingredients.expertIdx = expertIdx;
              ingredients.M = tokenIdx;
              ingredients.localExpertIdx = lookup.localExpertIndex;
              ingredients.peerIdx = lookup.epRank;
              ingredients.tileSize = sigPayload.tokensM;
              ingredients.stash = flagIdx / nRows;
              ingredients.taskType = TaskType::combine;
              ingredients.isPeerRemote = 0;
              lPd(args, ingredients, ltQHead);
            }
          }
        }
        bitSet[sBIdx] = sBS;
        args.senseBitSets[sBIdx] = senseBitSet;
      }
      if (const auto residue = stageLength - stageTrips * wSet; residue) {
        const uint sBIdx = args.tIdx + (stageTrips * wSet / bSw) * subscriberCount;
        auto sBS = bitSet[sBIdx];
        auto senseBitSet = args.senseBitSets[sBIdx];
        for (uint j = 0; j < residue; ++j) {
          const uint bIdx = (stageTrips * wSet + j) % bSw;
          const auto slotIdx = stageTrips * wSet + j;
          const auto flagIdx = args.tIdx + slotIdx * subscriberCount;
          const auto expertIdx = (flagIdx % nRows) / args.ecTilesM; // col-major
          const auto lookup = args.eL[expertIdx];
          if (!sBS.get(bIdx)) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f{*(flags + flagIdx)};
            const auto sigPayload = cuda::std::bit_cast<SignalPayload<PacketStage::last>>(
              f.load(cuda::memory_order_acquire));
            const auto expected = expectedState(senseBitSet.get(bIdx),
                                                sigPayload.senseBit, args.stateNumber,
                                                sigPayload.stateNumber);
            if (expected) {
              sBS.set(bIdx);
              senseBitSet.flip(bIdx);
              const auto tokenIdx = sigPayload.batchIdx * bM;
              // construct combine ingredients
              Ingredients ingredients{};
              ingredients.expertIdx = expertIdx;
              ingredients.M = tokenIdx;
              ingredients.localExpertIdx = lookup.localExpertIndex;
              ingredients.peerIdx = lookup.epRank;
              ingredients.tileSize = sigPayload.tokensM;
              ingredients.stash = flagIdx / nRows; // combine tile idx
              ingredients.taskType = TaskType::combine;
              ingredients.isPeerRemote = 0;
              lPd(args, ingredients, ltQHead);
            }
          }
        }
        // update bitset
        bitSet[sBIdx] = sBS;
        args.senseBitSets[sBIdx] = senseBitSet;
      }
    }
  };

  template <
    Topology topo,
    unsigned int subscriberCount,
    int bM,
    typename Element
  >
    requires(subscriberCount % WARP_SIZE == 0)
  __device__ __forceinline__
  void start(const Heap& symHeap, const Args& args, const uint& firstStageBitSetLength) {
    uint ltQHead = 0; // local tQ Head

    // first stage
    constexpr auto sNW = subscriberCount / WARP_SIZE;
    const auto fSfC = args.world * args.nLx; // first stage flag count
    const auto fSl = fSfC / sNW + (args.tIdx / WARP_SIZE < fSfC % sNW);
    auto fSp = fSl; // first stage pending

    // second stage
    const auto ssfC = args.E * args.ecSignalCount;
    const auto ssL = ssfC / subscriberCount + (args.tIdx < ssfC % subscriberCount);
    constexpr Subscriber<SubscriberStage::initial, topo, Element, subscriberCount, bM> initialSubscriber{};
    constexpr Subscriber<SubscriberStage::final, topo, Element, subscriberCount, bM> finalSubscriber{};

    const auto laneId = args.tIdx % WARP_SIZE;
    const bool f8Delay = args.f8.enabled && args.f8.mode >= 1 && topo == Topology::NVLINK_ONLY
      && args.world > 1 && args.world <= 4;
    uint interrupt = 0;
    if (laneId == 0) {
      cuda::atomic_ref<uint, cuda::thread_scope_block> inr{*args.interrupt};
      interrupt = inr.load(cuda::memory_order_relaxed);
    }
    interrupt = __shfl_sync(0xffffffff, interrupt, 0);
    while (!interrupt) {
      auto* __restrict__ flags = args.flags;
      // sweep through flags by stages
      // start with the first stage
      if (fSp) {
        initialSubscriber(symHeap, args, flags, args.visitedSet, fSl, fSp, ltQHead);
      }
      // Every subscriber warp must arrive, even those whose pending is already 0,
      // or a warp that finished its scan deadlocks the ones still waiting.
      if (f8Delay) {
        fuse8WarpBarrier<subscriberCount>();
        flushFuse8<subscriberCount, bM, Element>(symHeap, args, flags, ltQHead);
      }
      flags += args.gfSfC;
      finalSubscriber(args, args.visitedSet + firstStageBitSetLength, flags, ltQHead, ssL);
      if (laneId == 0) {
        cuda::atomic_ref<uint, cuda::thread_scope_block> inr{*args.interrupt};
        interrupt = inr.load(cuda::memory_order_relaxed);
      }
      interrupt = __shfl_sync(0xffffffff, interrupt, 0);
    }
  }
}
#endif //FLASHMOE_SUBSCRIBER_CUH
