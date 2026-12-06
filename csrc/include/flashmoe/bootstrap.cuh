//
// Created by osayamen on 1/17/26.
//

#ifndef FLASHMOE_BOOTSTRAP_CUH
#define FLASHMOE_BOOTSTRAP_CUH
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <cstdio>
#include <nvshmem.h>

#include <cuda/cmath>
#include <cuda/memory>
#include <cute/int_tuple.hpp>

#include "infra/constants.cuh"
#include "infra/telemetry.cuh"
#include "infra/bitset.cuh"
#include "context.cuh"
#include "infra/atomics.cuh"
#include "infra/signal.cuh"
#include "infra/heap.cuh"
#include "infra/dedup_params.cuh"

#if !defined(CHECK_CUDA)
#  define CHECK_CUDA(e)                                      \
do {                                                         \
    cudaError_t code = (e);                                  \
    if (code != cudaSuccess) {                               \
        fprintf(stderr, "<%s:%d> %s:\n    %s: %s\n",         \
            __FILE__, __LINE__, #e,                          \
            cudaGetErrorName(code),                          \
            cudaGetErrorString(code));                       \
        fflush(stderr);                                      \
        exit(1);                                             \
    }                                                        \
} while (0)
#endif

__host__ __forceinline__
  auto checkPtrAlignment(const void *const&p, const bool supports32 = false) {
  const auto alignment = supports32 ? 32 : 16;
  if (p == nullptr || !cuda::is_aligned(p, alignment)) {
    printf("Pointer is not %d-byte aligned\n", alignment);
    cuda::std::terminate();
  }
}

namespace flashmoe {
  struct MoEArgs {
    const size_t elementBytes;
    const uint sequenceLength;
    const size_t EC;
    const uint tokenDim;
    const uint ffnIntermediateSize;
    const uint bM;
    const uint bN0;
    const uint bN1;
    const uint bK0;
    const uint bK1;
    const uint threads;
    const uint blocks; //CTAs
    const uint smemSize;
    const uint16_t epRank;
    const uint16_t epWorld;
    const uint16_t myPE; // NVSHMEM PE
    const size_t numExperts;
    const uint16_t numLocalExperts;
    const Topology topo;

    MoEArgs(const size_t &eb, const uint &S, const uint &H, const uint &I, const size_t &ec,
            const uint &bm, const uint &bn0, const uint &bn1, const uint &bk0, const uint bk1,
            const uint &_threads, const uint &ctas, const uint& sharedSize, const uint16_t &ep_rank, const uint16_t &ep_world,
            const uint16_t &mype, const uint16_t &experts,
            const uint16_t &nlx, const Topology &topo_) : elementBytes(eb), sequenceLength(S),
                                                          EC(ec),
                                                          tokenDim(H), ffnIntermediateSize(I), bM(bm), bN0(bn0),
                                                          bN1(bn1), bK0(bk0), bK1(bk1),
                                                          threads(_threads), blocks(ctas), smemSize(sharedSize), epRank(ep_rank),
                                                          epWorld(ep_world), myPE(mype), numExperts(experts),
                                                          numLocalExperts(nlx), topo(topo_) {
    }
  };

  template<int subscriberWarpSize>
  __host__ __forceinline__
  constexpr auto subscriberTQLength(const int &world, const uint &numLocalExperts, const uint &ecTilesM,
                                    const uint &E, const uint &tilesN0, const uint &tilesN1,
                                    const uint &subscriberCount) {
    const auto dispatchTaskQL = cute::ceil_div(world * numLocalExperts, subscriberCount / subscriberWarpSize) *
                                (cute::ceil_div(ecTilesM * tilesN0, subscriberWarpSize) + cute::ceil_div(
                                   tilesN0, subscriberWarpSize));
    const auto combineTaskQL = (cute::ceil_div(ecTilesM * E, subscriberCount) * tilesN1) +
                               cute::ceil_div(ecTilesM * E * tilesN1, subscriberCount);
    return static_cast<size_t>(dispatchTaskQL + combineTaskQL) * subscriberCount;
  }

  __host__ __device__ __forceinline__
  auto secondaryTQLength(const int &world, const int &numLocalExperts, const uint &ecTilesM, const uint &tilesN1) {
    return world * numLocalExperts * ecTilesM * tilesN1;
  }

  template<int subscriberCount, int subscriberWarpSize>
  __device__ __forceinline__
  constexpr auto subscriberTQLength(const int &world, const int &numLocalExperts, const uint &ecTilesM,
                                    const uint &E, const uint &tilesN0, const uint &tilesN1) {
    static_assert(subscriberCount % subscriberWarpSize == 0);
    return subscriberTQLength<subscriberWarpSize>(world, numLocalExperts, ecTilesM, E, tilesN0, tilesN1,
                                                  subscriberCount);
  }

  __global__ void bI(cuda::barrier<cuda::thread_scope_device> *db, const uint blocks) {
    init(db, blocks);
  }

  __host__ __forceinline__
  void expertParallelBookkeeping(const int *__restrict__ const&expertToEpRank,
                                 const int *__restrict__ const&epRankToGlobalRank, const uint &epWorld,
                                 const int &myPE, const uint &E, const uint &nLx,
                                 cuda::std::byte *const&sHeap, uint64_t *const&signals,
                                 PEL *const&pel, PLI *const&pli, ELI *const&eli, LXI *const&lxi,
                                 cudaStream_t stream) {
#if defined(FLASHMOE_NVTX) && FLASHMOE_NVTX
    const flashmoeRange range{"FlashMoE::expertParallelBookkeeping"};
#endif
    if (nvshmemx_init_status() == NVSHMEM_STATUS_NOT_INITIALIZED) {
      throw std::runtime_error("nvshmem is not initialized");
    }
    std::vector<uint> lxIndices(epWorld);
    std::vector<PEL> pelHost(E);
    std::vector<PLI> pliHost(epWorld);
    std::vector<ELI> eliHost(E);
    std::vector<LXI> lxiHost(nLx);

    std::ranges::fill(lxIndices.begin(), lxIndices.end(), 0);
    for (uint i = 0; i < E; ++i) {
      const auto epRank = expertToEpRank[i];
      const auto pe = epRankToGlobalRank[epRank];
      auto *rSheap = static_cast<cuda::std::byte *>(nvshmem_ptr(sHeap, pe));
      auto *rFlags = static_cast<uint64_t *>(nvshmem_ptr(signals, pe));
      const uint lxIdx = lxIndices[epRank]++;
      const auto isRemote = rSheap == nullptr;

      // PEL
      pelHost[i].isRemote = isRemote;
      pelHost[i].expertLocalIdx = lxIdx;
      pelHost[i].pe = pe;
      pelHost[i].remoteSFlags = rFlags;
      pelHost[i].remoteSHeap = rSheap;
      pelHost[i].peer = epRank;

      // ELI
      eliHost[i].epRank = epRank;
      eliHost[i].isRemote = isRemote;
      eliHost[i].localExpertIndex = lxIdx;

      // PLI
      pliHost[epRank].isRemote = isRemote;
      pliHost[epRank].pe = pe;
      pliHost[epRank].remoteSFlags = rFlags;
      pliHost[epRank].remoteSHeap = rSheap;

      //LXI
      if (pe == myPE) {
        lxiHost[lxIdx].expertIndex = i;
      }
    }

    const auto nlxUniform = lxIndices[0];
    for (uint i = 0; i < E; ++i) {
      auto pt = pelHost[i];
      pt.nLocalExperts = lxIndices[pt.peer];
      if (pt.nLocalExperts != nlxUniform) {
        // may relax this later
        throw std::runtime_error("Number of local experts should be equal across the ep group");
      }
      pelHost[i] = pt;
    }

    cudaMemcpyAsync(pel, pelHost.data(), sizeof(PEL) * pelHost.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(pli, pliHost.data(), sizeof(PLI) * pliHost.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(eli, eliHost.data(), sizeof(ELI) * eliHost.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(lxi, lxiHost.data(), sizeof(LXI) * lxiHost.size(), cudaMemcpyHostToDevice, stream);
  }

  __host__ __forceinline__
  Topology detectTopo() {
    if (nvshmemx_init_status() == NVSHMEM_STATUS_NOT_INITIALIZED) {
      throw std::runtime_error("nvshmem is not initialized");
    }
    return nvshmem_team_n_pes(NVSHMEM_TEAM_SHARED_INDEX) == nvshmem_n_pes() ? Topology::NVLINK_ONLY : Topology::MIXED;
  }

  __host__ __forceinline__
  Context initialize(const MoEArgs &args, const int &arch, const int *__restrict__ const& expertToEpRank,
                     const int *__restrict__ const&epRankToGlobalRank, cudaStream_t stream) {
#if defined(FLASHMOE_NVTX) && FLASHMOE_NVTX
    const flashmoeRange range{"FlashMoE::initialize"};
#endif
    if (args.tokenDim % args.bK0 != 0 || args.tokenDim % args.bN1 != 0) {
      throw std::runtime_error("token dimension should be multiples of tile dimensions");
    }
    if (args.ffnIntermediateSize % args.bN0 != 0 || args.ffnIntermediateSize % args.bK1 != 0) {
      throw std::runtime_error("Intermediate size should be multiples of tile dimensions");
    }
    if (args.blocks < 2) {
      throw std::runtime_error("blocks must be at least 2");
    }
    const auto processors = args.blocks - 1;
    if (processors > scheduler::MAX_PROCESSORS) {
      const auto errmsg = std::string("processor count: ").append(std::to_string(processors))
          .append(" is too high");
      throw std::runtime_error(errmsg);
    }
    // maximum tiles that a peer will send to another peer in aggregate.
    const auto maxPeerTaskTiles = cute::ceil_div(args.EC, args.bM) * args.numLocalExperts;
    if (maxPeerTaskTiles > cuda::std::numeric_limits<uint16_t>::max()) {
      throw std::runtime_error("Max peer task tiles exceeds supported limit. Inform the maintainer.");
    }
    const auto roundEC = cute::ceil_div(args.EC, args.bM) * args.bM;
    const auto ecTilesM = cute::ceil_div(roundEC, args.bM);
    const auto tilesN0 = cute::ceil_div(args.ffnIntermediateSize, args.bN0);
    const auto tilesN1 = cute::ceil_div(args.tokenDim, args.bN1);

    if (nvshmemx_init_status() == NVSHMEM_STATUS_NOT_INITIALIZED) {
      throw std::runtime_error("nvshmem is not initialized");
    }
    const bool elementBytesConditions = cutlass::ispow2(args.elementBytes) &&
                                        (args.elementBytes == 2 || args.elementBytes == 4 || args.elementBytes == 8);
    if (!elementBytesConditions) {
      throw std::runtime_error("elementBytes not supported");
    }
    // signals ~= tiles(S) * tiles(H)
    // below ensures the following calloc initializes our signals to the expected value 0
    static_assert(SignalConstants::ground == 0);
    const size_t signalLength = (args.epWorld * args.numLocalExperts) + (args.numExperts * ecTilesM * tilesN1);
    auto *signals = static_cast<uint64_t *>(nvshmem_calloc(signalLength, sizeof(uint64_t)));
    if (signals == nullptr) {
      throw std::runtime_error("failed to allocate signals via NVSHMEM");
    }
    // symmetric heap ~= 4*S*H
    const auto heapLength = args.elementBytes * HEAP_STAGES * HEAP_CELLS * static_cast<size_t>(
                              args.epWorld * args.numLocalExperts) * static_cast<size_t>(roundEC * args.tokenDim);
    auto *sHeap = static_cast<cuda::std::byte *>(nvshmem_malloc(heapLength));
    if (sHeap == nullptr) {
      throw std::runtime_error("failed to allocate heap via NVSHMEM");
    }
    const auto supports32 = arch >= 1000;
    checkPtrAlignment(sHeap, supports32);

    Task *tQ = nullptr;
    const bool threadConditions = args.threads >= WARP_SIZE * 2 && args.threads % WARP_SIZE == 0;
    if (!threadConditions) {
      throw std::runtime_error("threads not supported");
    }
    const auto subscriberCount = args.threads - WARP_SIZE;
    const char* pipeEnv = std::getenv("BT_PIPE2");
    const bool pipeWant = pipeEnv != nullptr && std::atoi(pipeEnv) != 0;
    const int qDup = pipeWant ? 2 : 1;
    const size_t tQLength = subscriberTQLength<WARP_SIZE>(args.epWorld, args.numLocalExperts, ecTilesM, args.numExperts,
                                                          tilesN0,
                                                          tilesN1, args.threads - WARP_SIZE) * static_cast<size_t>(qDup);
    const size_t secondaryTQL = secondaryTQLength(args.epWorld, args.numLocalExperts, ecTilesM, tilesN1)
      * static_cast<size_t>(qDup);
    CHECK_CUDA(cudaMallocAsync(&tQ, sizeof(Task) * (tQLength + secondaryTQL), stream));
    Task *pTq = tQ + tQLength;
    if (tQLength + secondaryTQL >= cuda::std::numeric_limits<uint>::max()) {
      throw std::runtime_error("Task Queue length should be < UINT32_MAX. Not an error: need to migrate to uint64");
    }
    const size_t gRQIdxMax = (args.numLocalExperts * args.epWorld * ecTilesM * (tilesN0 + tilesN1)) +
                             (cute::ceil_div(roundEC, args.bM) * tilesN1) + (cute::ceil_div(
                               processors, scheduler::SCHEDULER_COUNT));
    if (gRQIdxMax >= cuda::std::numeric_limits<uint>::max()) {
      // catches overflow in scheduler. See circularIdx function
      throw std::runtime_error("gRQIdxMax should be < UINT32_MAX. Not an error: need to migrate to uint64");
    }
    checkPtrAlignment(tQ);
    checkPtrAlignment(pTq);

    cuda::std::byte *GEMM0Staging = nullptr;
    const size_t stagingLength = static_cast<size_t>(args.epWorld * args.numLocalExperts * roundEC) * args.
                                 ffnIntermediateSize;
    CHECK_CUDA(cudaMallocAsync(&GEMM0Staging, stagingLength * args.elementBytes, stream));

    BitSet *consumerBitMap = nullptr;
    const auto cbmLength = nSI(args.numExperts * ecTilesM * tilesN1, subscriberCount);
    CHECK_CUDA(cudaMallocAsync(&consumerBitMap, sizeof(BitSet) * cbmLength, stream));
    CHECK_CUDA(cudaMemsetAsync(consumerBitMap, 0, sizeof(BitSet) * cbmLength, stream));

    uint8_t *producerBitMap = nullptr;
    const auto pbmLength = args.epWorld * args.numLocalExperts * ecTilesM * tilesN1;
    CHECK_CUDA(cudaMallocAsync(&producerBitMap, sizeof(uint8_t) * pbmLength, stream));
    CHECK_CUDA(cudaMemsetAsync(producerBitMap, 0, sizeof(uint8_t) * pbmLength, stream));

    PEL *pel = nullptr;
    CHECK_CUDA(cudaMallocAsync(&pel, sizeof(PEL) * args.numExperts, stream));

    PLI *pli = nullptr;
    CHECK_CUDA(cudaMallocAsync(&pli, sizeof(PLI) * args.epWorld, stream));

    ELI *eli = nullptr;
    CHECK_CUDA(cudaMallocAsync(&eli, sizeof(ELI) * args.numExperts, stream));

    LXI *lxi = nullptr;
    CHECK_CUDA(cudaMallocAsync(&lxi, sizeof(LXI) * args.numLocalExperts, stream));

    TPS *tps = nullptr;
    CHECK_CUDA(cudaMallocAsync(&tps, (sizeof(TPS) + sizeof(uint8_t)) * args.numExperts * roundEC, stream));
    cuda::std::byte* scratchOut = nullptr;
    CHECK_CUDA(cudaMallocAsync(&scratchOut, args.elementBytes * args.sequenceLength * static_cast<size_t>(args.tokenDim), stream));

    TQSignal *tqs = nullptr;
    CHECK_CUDA(cudaMallocAsync(&tqs, sizeof(TQSignal) * processors, stream));
    CHECK_CUDA(cudaMemsetAsync(tqs, 0, sizeof(TQSignal) * processors, stream));

    uint *dispatchSync = nullptr;
    CHECK_CUDA(cudaMallocAsync(&dispatchSync, sizeof(uint) * args.numExperts, stream));
    CHECK_CUDA(cudaMemsetAsync(dispatchSync, 0, sizeof(uint) * args.numExperts, stream));

    uint *gtqHeads = nullptr;
    // ~= tiles(S). Pipe2 keeps a second half for microbatch 1's GEMM1 queues.
    const size_t gtqHeadsLength = args.epWorld * args.numLocalExperts * ecTilesM * static_cast<size_t>(qDup);
    CHECK_CUDA(cudaMallocAsync(&gtqHeads, sizeof(uint) * gtqHeadsLength, stream));
    CHECK_CUDA(cudaMemsetAsync(gtqHeads, 0, sizeof(uint) * gtqHeadsLength, stream));

    uint *tileSync = nullptr;
    CHECK_CUDA(cudaMallocAsync(&tileSync, sizeof(uint) * gtqHeadsLength, stream));
    CHECK_CUDA(cudaMemsetAsync(tileSync, 0, sizeof(uint) * gtqHeadsLength, stream));

    uint *statusQ = nullptr;
    CHECK_CUDA(cudaMallocAsync(&statusQ, sizeof(uint) * processors, stream));
    static_assert(ReadySignal::observed == 0);
    CHECK_CUDA(cudaMemsetAsync(statusQ, 0, sizeof(uint) * processors, stream));

    uint8_t* stateNumbers = nullptr;
    CHECK_CUDA(cudaMallocAsync(&stateNumbers, sizeof(uint8_t) * args.blocks, stream));
    static_assert(SignalConstants::sequenceStart == 0x01);
    CHECK_CUDA(cudaMemsetAsync(stateNumbers, 0x01, sizeof(uint8_t) * args.blocks, stream));


    dedup::Params ddp{};
    uint dedupForwarders = 0;
    {
      const char* env = std::getenv("BT_DEDUP");
      const bool want = args.topo == Topology::MIXED && (env == nullptr || std::atoi(env) != 0);
      if (want) {
        const int nodeSize = nvshmem_team_n_pes(NVSHMEM_TEAM_SHARED_INDEX);
        const int world = args.epWorld;
        const int nLx = args.numLocalExperts;
        bool ok = nodeSize > 0 && world % nodeSize == 0 && world / nodeSize >= 2 &&
                  (static_cast<int>(args.numExperts) == world * nLx) &&
                  args.elementBytes == 2 && (args.tokenDim * 2) % 16 == 0 &&
                  (args.tokenDim * 2) / 16 <= static_cast<uint>(2 * args.threads);
        if (ok) {
          const long minRows = std::getenv("BT_DEDUP_MIN_ROWS") ? std::atol(std::getenv("BT_DEDUP_MIN_ROWS")) : 2048;
          const long remoteRows = static_cast<long>(args.numExperts - nodeSize * nLx) * roundEC;
          ok = remoteRows >= minRows;
          const long maxE = std::getenv("BT_DEDUP_MAX_E") ? std::atol(std::getenv("BT_DEDUP_MAX_E")) : 32;
          ok = ok && static_cast<long>(args.numExperts) <= maxE;
        }
        if (ok) {
          for (uint i = 0; i < args.numExperts; ++i) {
            ok = ok && (expertToEpRank[i] == static_cast<int>(i) / nLx);
          }
          const int myNode = args.epRank / nodeSize;
          for (int r = 0; r < world && ok; ++r) {
            const bool local = nvshmem_ptr(sHeap, epRankToGlobalRank[r]) != nullptr;
            ok = ok && (local == (r / nodeSize == myNode));
          }
        }
        if (ok) {
          const int nodes = world / nodeSize;
          const int myNode = args.epRank / nodeSize;
          const int epn = nodeSize * nLx;
          const int E = static_cast<int>(args.numExperts);
          const uint G = std::getenv("BT_DEDUP_G") ? std::atoi(std::getenv("BT_DEDUP_G")) : 4;
          const uint metaWords = epn * (2 + roundEC);
          ddp.nodeSize = nodeSize;
          ddp.nodes = nodes;
          ddp.myNode = myNode;
          ddp.epn = epn;
          ddp.G = G;
          ddp.metaWords = metaWords;
          ddp.S = args.sequenceLength;
          const size_t rowBytes = static_cast<size_t>(args.tokenDim) * args.elementBytes;
          ddp.send = static_cast<cuda::std::byte *>(nvshmem_malloc(static_cast<size_t>(E - epn) * roundEC * rowBytes));
          ddp.recv = static_cast<cuda::std::byte *>(nvshmem_malloc(static_cast<size_t>(nodes - 1) * epn * roundEC * rowBytes));
          ddp.metaSend = static_cast<uint32_t *>(nvshmem_malloc(sizeof(uint32_t) * nodes * metaWords));
          ddp.metaRecv = static_cast<uint32_t *>(nvshmem_malloc(sizeof(uint32_t) * (nodes - 1) * metaWords));
          ddp.sig = static_cast<uint64_t *>(nvshmem_calloc(static_cast<size_t>(nodes - 1) * (epn + 1), sizeof(uint64_t)));
          if (!ddp.send || !ddp.recv || !ddp.metaSend || !ddp.metaRecv || !ddp.sig) {
            throw std::runtime_error("failed to allocate dedup buffers via NVSHMEM");
          }
          CHECK_CUDA(cudaMallocAsync(&ddp.winner, sizeof(uint32_t) * nodes * args.sequenceLength, stream));
          CHECK_CUDA(cudaMallocAsync(&ddp.posOf, sizeof(uint32_t) * nodes * args.sequenceLength, stream));
          std::vector<int> mirrors(nodes);
          for (int n = 0; n < nodes; ++n) {
            mirrors[n] = epRankToGlobalRank[n * nodeSize + (args.epRank % nodeSize)];
          }
          CHECK_CUDA(cudaMallocAsync(&ddp.mirrorPe, sizeof(int) * nodes, stream));
          CHECK_CUDA(cudaMallocAsync(&ddp.putSeq, sizeof(uint32_t) * nodes, stream));
          CHECK_CUDA(cudaMemsetAsync(ddp.putSeq, 0, sizeof(uint32_t) * nodes, stream));
          ddp.ordered = std::getenv("BT_DEDUP_ORDER") ? std::atoi(std::getenv("BT_DEDUP_ORDER")) != 0 : 1;
          CHECK_CUDA(cudaMallocAsync(&ddp.fwdCnt, sizeof(uint32_t) * (nodes - 1) * epn, stream));
          CHECK_CUDA(cudaMemsetAsync(ddp.fwdCnt, 0, sizeof(uint32_t) * (nodes - 1) * epn, stream));
          CHECK_CUDA(cudaMemcpyAsync(ddp.mirrorPe, mirrors.data(), sizeof(int) * nodes, cudaMemcpyHostToDevice, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          ddp.enabled = 1;
          dedupForwarders = G * (nodes - 1);
        }
      }
    }
    CHECK_CUDA(cudaPeekAtLastError());
    expertParallelBookkeeping(expertToEpRank, epRankToGlobalRank, args.epWorld, args.myPE,
                              args.numExperts, args.numLocalExperts, sHeap, signals, pel, pli, eli, lxi, stream);

    PipeState* dPipe = nullptr;
    TPS* tokenIndicesB = nullptr;
    int* expertCountsB = nullptr;
    cuda::std::byte* scratchB = nullptr;
    dedup::Params ddB{};
    if (pipeWant) {
      const size_t signalLengthB = (args.epWorld * args.numLocalExperts) + (args.numExperts * ecTilesM * tilesN1);
      auto* signalsB = static_cast<uint64_t*>(nvshmem_calloc(signalLengthB, sizeof(uint64_t)));
      auto* sHeapB = static_cast<cuda::std::byte*>(nvshmem_malloc(heapLength));
      if (signalsB == nullptr || sHeapB == nullptr) {
        throw std::runtime_error("failed to allocate pipe2 symmetric buffers");
      }
      checkPtrAlignment(sHeapB, supports32);
      cuda::std::byte* stagingB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&stagingB, stagingLength * args.elementBytes, stream));
      BitSet* consumerB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&consumerB, sizeof(BitSet) * cbmLength, stream));
      CHECK_CUDA(cudaMemsetAsync(consumerB, 0, sizeof(BitSet) * cbmLength, stream));
      uint8_t* producerB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&producerB, sizeof(uint8_t) * pbmLength, stream));
      CHECK_CUDA(cudaMemsetAsync(producerB, 0, sizeof(uint8_t) * pbmLength, stream));
      PEL* pelB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&pelB, sizeof(PEL) * args.numExperts, stream));
      PLI* pliB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&pliB, sizeof(PLI) * args.epWorld, stream));
      uint* dispatchSyncB = nullptr;
      CHECK_CUDA(cudaMallocAsync(&dispatchSyncB, sizeof(uint) * args.numExperts, stream));
      CHECK_CUDA(cudaMemsetAsync(dispatchSyncB, 0, sizeof(uint) * args.numExperts, stream));
      CHECK_CUDA(cudaMallocAsync(&tokenIndicesB, (sizeof(TPS) + sizeof(uint8_t)) * args.numExperts * roundEC, stream));
      CHECK_CUDA(cudaMemsetAsync(tokenIndicesB, 0, (sizeof(TPS) + sizeof(uint8_t)) * args.numExperts * roundEC, stream));
      CHECK_CUDA(cudaMallocAsync(&expertCountsB, sizeof(int) * args.numExperts, stream));
      CHECK_CUDA(cudaMemsetAsync(expertCountsB, 0, sizeof(int) * args.numExperts, stream));
      CHECK_CUDA(cudaMallocAsync(&scratchB, args.elementBytes * args.sequenceLength * static_cast<size_t>(args.tokenDim), stream));
      expertParallelBookkeeping(expertToEpRank, epRankToGlobalRank, args.epWorld, args.myPE,
                                args.numExperts, args.numLocalExperts, sHeapB, signalsB, pelB, pliB, eli, lxi, stream);
      if (ddp.enabled) {
        ddB = ddp;
        const int E = static_cast<int>(args.numExperts);
        const int epn = ddp.epn;
        const int nodes = ddp.nodes;
        const size_t rowBytes = static_cast<size_t>(args.tokenDim) * args.elementBytes;
        ddB.send = static_cast<cuda::std::byte*>(nvshmem_malloc(static_cast<size_t>(E - epn) * roundEC * rowBytes));
        ddB.recv = static_cast<cuda::std::byte*>(nvshmem_malloc(static_cast<size_t>(nodes - 1) * epn * roundEC * rowBytes));
        ddB.metaSend = static_cast<uint32_t*>(nvshmem_malloc(sizeof(uint32_t) * nodes * ddp.metaWords));
        ddB.metaRecv = static_cast<uint32_t*>(nvshmem_malloc(sizeof(uint32_t) * (nodes - 1) * ddp.metaWords));
        ddB.sig = static_cast<uint64_t*>(nvshmem_calloc(static_cast<size_t>(nodes - 1) * (epn + 1), sizeof(uint64_t)));
        if (!ddB.send || !ddB.recv || !ddB.metaSend || !ddB.metaRecv || !ddB.sig) {
          throw std::runtime_error("failed to allocate pipe2 dedup buffers");
        }
        CHECK_CUDA(cudaMallocAsync(&ddB.winner, sizeof(uint32_t) * nodes * args.sequenceLength, stream));
        CHECK_CUDA(cudaMallocAsync(&ddB.posOf, sizeof(uint32_t) * nodes * args.sequenceLength, stream));
        CHECK_CUDA(cudaMallocAsync(&ddB.mirrorPe, sizeof(int) * nodes, stream));
        CHECK_CUDA(cudaMemcpyAsync(ddB.mirrorPe, ddp.mirrorPe, sizeof(int) * nodes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMallocAsync(&ddB.putSeq, sizeof(uint32_t) * nodes, stream));
        CHECK_CUDA(cudaMemsetAsync(ddB.putSeq, 0, sizeof(uint32_t) * nodes, stream));
        CHECK_CUDA(cudaMallocAsync(&ddB.fwdCnt, sizeof(uint32_t) * (nodes - 1) * epn, stream));
        CHECK_CUDA(cudaMemsetAsync(ddB.fwdCnt, 0, sizeof(uint32_t) * (nodes - 1) * epn, stream));
      }
      PipeState hostPipe{};
      hostPipe.nLx = args.numLocalExperts;
      hostPipe.H = args.tokenDim;
      hostPipe.EC = static_cast<uint>(args.EC);
      hostPipe.elementBytes = static_cast<uint>(args.elementBytes);
      hostPipe.epRank = args.epRank;
      hostPipe.symHeap = sHeapB;
      hostPipe.signals = signalsB;
      hostPipe.gemm0Staging = stagingB;
      hostPipe.tokenIndices = tokenIndicesB;
      hostPipe.scratch = scratchB;
      hostPipe.producerBM = producerB;
      hostPipe.consumerBM = consumerB;
      hostPipe.pel = pelB;
      hostPipe.pli = pliB;
      hostPipe.dispatchSync = dispatchSyncB;
      hostPipe.expertCounts = expertCountsB;
      hostPipe.dd = ddB;
      CHECK_CUDA(cudaMallocAsync(&dPipe, sizeof(PipeState), stream));
      CHECK_CUDA(cudaMemcpyAsync(dPipe, &hostPipe, sizeof(PipeState), cudaMemcpyHostToDevice, stream));
    }

    return Context{
      .symHeap = sHeap,
      .signals = signals,
      .tQ = tQ,
      .pTq = pTq,
      .GEMM0Staging = GEMM0Staging,
      .consumerCombineBitMap = consumerBitMap,
      .producerCombineBitMap = producerBitMap,
      .pel = pel,
      .pli = pli,
      .eli = eli, .lxi = lxi, .tqs = tqs,
      .dispatchSync = dispatchSync,
      .gTqHeads = gtqHeads,
      .tileSync = tileSync,
      .statusQueue = statusQ,
      .tokenIndices = tps,
      .scratchOut = scratchOut,
      .stateNumbers = stateNumbers,
      .processors_v = cuda::fast_mod_div(processors - dedupForwarders),
      .blocks = args.blocks,
      .smemSize = args.smemSize,
      .S = args.sequenceLength,
      .H = args.tokenDim,
      .I = args.ffnIntermediateSize,
      .EC = static_cast<uint>(args.EC),
      .bM = static_cast<uint16_t>(args.bM),
      .bN0 = static_cast<uint16_t>(args.bN0),
      .bN1 = static_cast<uint16_t>(args.bN1),
      .nLx = args.numLocalExperts,
      .E = static_cast<uint16_t>(args.numExperts),
      .world = args.epWorld,
      .epRank = args.epRank,
      .myPE = args.myPE,
      .topo = args.topo,
      .dd = ddp,
      .pipe = dPipe,
      .tokenIndicesB = tokenIndicesB,
      .expertCountsB = expertCountsB,
      .scratchOutB = scratchB,
      .ddB = ddB
    };
  }

  // profiling purposes
  __host__ __forceinline__ size_t getWorkspaceBytes(const MoEArgs &args) {
    const auto roundEC = cute::ceil_div(args.EC, args.bM) * args.bM;
    const auto ecTilesM = cute::ceil_div(roundEC, args.bM);
    const auto tilesN0 = cute::ceil_div(args.ffnIntermediateSize, args.bN0);
    const auto tilesN1 = cute::ceil_div(args.tokenDim, args.bN1);
    const auto subscriberCount = args.threads - WARP_SIZE;
    const auto processors = args.blocks - 1;

    size_t bytes = 0;
    bytes += sizeof(uint64_t) * (args.epWorld * args.numLocalExperts + (args.numExperts * ecTilesM * tilesN1));
    bytes += args.elementBytes * HEAP_STAGES * HEAP_CELLS * args.epWorld * args.numLocalExperts * roundEC * args.
        tokenDim;
    const size_t tQLength = subscriberTQLength<WARP_SIZE>(args.epWorld, args.numLocalExperts, ecTilesM, args.numExperts,
                                                          tilesN0,
                                                          tilesN1, args.threads - WARP_SIZE);
    const size_t secondaryTQL = secondaryTQLength(args.epWorld, args.numLocalExperts, ecTilesM, tilesN1);
    bytes += sizeof(Task) * (tQLength + secondaryTQL);
    bytes += args.elementBytes * static_cast<size_t>(args.epWorld * args.numLocalExperts * roundEC) * args.
        ffnIntermediateSize;
    bytes += sizeof(BitSet) * nSI(args.numExperts * ecTilesM * tilesN1, subscriberCount);
    bytes += sizeof(uint8_t) * args.epWorld * args.numLocalExperts * ecTilesM * tilesN1;
    bytes += sizeof(PEL) * args.numExperts;
    bytes += sizeof(PLI) * args.epWorld;
    bytes += sizeof(ELI) * args.numExperts;
    bytes += sizeof(LXI) * args.numLocalExperts;
    bytes += (sizeof(TPS) + sizeof(uint8_t)) * args.numExperts * roundEC;
    bytes += args.elementBytes * args.sequenceLength * static_cast<size_t>(args.tokenDim);
    bytes += sizeof(TQSignal) * processors;
    bytes += sizeof(uint) * args.numExperts;
    bytes += sizeof(uint) * args.epWorld * args.numLocalExperts * ecTilesM;
    bytes += sizeof(uint) * args.epWorld * args.numLocalExperts * ecTilesM;
    bytes += sizeof(uint) * processors;
    bytes += sizeof(uint8_t) * args.blocks;
    return bytes;
  }

  __host__ __forceinline__
  GateContext initializeGate(const uint &bNGate, const uint &numExperts, const uint &S, cudaStream_t stream) {
#if defined(FLASHMOE_NVTX) && FLASHMOE_NVTX
    const flashmoeRange range{"FlashMoE::initializeGate"};
#endif
    int *ecGuards = nullptr;
    CHECK_CUDA(cudaMallocAsync(&ecGuards, sizeof(int) * numExperts, stream));
    CHECK_CUDA(cudaMemsetAsync(ecGuards, flashmoe::STALE_AS_BYTE, sizeof(int) * numExperts, stream));
    SoftmaxStatePacked *ssp = nullptr;
    RingTopKPayload *rtp = nullptr;
    if (numExperts > bNGate) {
      const auto tE = cute::ceil_div(numExperts, bNGate);
      CHECK_CUDA(cudaMallocAsync(&ssp, sizeof(SoftmaxStatePacked) * S * tE, stream));
      CHECK_CUDA(cudaMemsetAsync(ssp, 0, sizeof(SoftmaxStatePacked) * S * tE, stream));

      CHECK_CUDA(cudaMallocAsync(&rtp, 2 * sizeof(RingTopKPayload) * S * tE, stream));
      CHECK_CUDA(cudaMemsetAsync(rtp, 0, 2 * sizeof(RingTopKPayload) * S * tE, stream));
    }
    return GateContext{ecGuards, ssp, rtp};
  }

  __host__ __forceinline__
  void finalizeGate(const GateContext &gCtx, cudaStream_t stream) {
#if defined(FLASHMOE_NVTX) && FLASHMOE_NVTX
    const flashmoeRange range{"FlashMoE::finalizeGate"};
#endif
    CHECK_CUDA(cudaFreeAsync(gCtx.ecGuards, stream));
    if (gCtx.ssp != nullptr) {
      CHECK_CUDA(cudaFreeAsync(gCtx.ssp, stream));
    }
    if (gCtx.rtp != nullptr) {
      CHECK_CUDA(cudaFreeAsync(gCtx.rtp, stream));
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  __host__ __forceinline__
  void finalize(const Context &ctx, cudaStream_t stream) {
#if defined(FLASHMOE_NVTX) && FLASHMOE_NVTX
    const flashmoeRange range{"FlashMoE::finalize"};
#endif
    // free workspace memory
    CHECK_CUDA(cudaFreeAsync(ctx.tQ, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.stateNumbers, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.GEMM0Staging, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.pel, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.pli, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.eli, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.lxi, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.consumerCombineBitMap, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.producerCombineBitMap, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.tokenIndices, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.scratchOut, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.tqs, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.dispatchSync, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.gTqHeads, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.tileSync, stream));
    CHECK_CUDA(cudaFreeAsync(ctx.statusQueue, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    nvshmem_free(ctx.symHeap);
    nvshmem_free(ctx.signals);
    if (ctx.pipe) {
      PipeState ps{};
      CHECK_CUDA(cudaMemcpy(&ps, ctx.pipe, sizeof(ps), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(ps.gemm0Staging));
      CHECK_CUDA(cudaFree(ps.consumerBM));
      CHECK_CUDA(cudaFree(ps.producerBM));
      CHECK_CUDA(cudaFree(ps.pel));
      CHECK_CUDA(cudaFree(ps.pli));
      CHECK_CUDA(cudaFree(ps.dispatchSync));
      CHECK_CUDA(cudaFree(ps.tokenIndices));
      CHECK_CUDA(cudaFree(const_cast<int*>(ps.expertCounts)));
      CHECK_CUDA(cudaFree(ps.scratch));
      if (ps.dd.enabled) {
        CHECK_CUDA(cudaFree(ps.dd.winner));
        CHECK_CUDA(cudaFree(ps.dd.posOf));
        CHECK_CUDA(cudaFree(ps.dd.mirrorPe));
        CHECK_CUDA(cudaFree(ps.dd.fwdCnt));
        CHECK_CUDA(cudaFree(ps.dd.putSeq));
        nvshmem_free(ps.dd.send);
        nvshmem_free(ps.dd.recv);
        nvshmem_free(ps.dd.metaSend);
        nvshmem_free(ps.dd.metaRecv);
        nvshmem_free(ps.dd.sig);
      }
      nvshmem_free(ps.symHeap);
      nvshmem_free(ps.signals);
      CHECK_CUDA(cudaFree(ctx.pipe));
    }
    if (ctx.dd.enabled) {
      CHECK_CUDA(cudaFreeAsync(ctx.dd.winner, stream));
      CHECK_CUDA(cudaFreeAsync(ctx.dd.posOf, stream));
      CHECK_CUDA(cudaFreeAsync(ctx.dd.mirrorPe, stream));
      CHECK_CUDA(cudaFreeAsync(ctx.dd.fwdCnt, stream));
      CHECK_CUDA(cudaFreeAsync(ctx.dd.putSeq, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      nvshmem_free(ctx.dd.send);
      nvshmem_free(ctx.dd.recv);
      nvshmem_free(ctx.dd.metaSend);
      nvshmem_free(ctx.dd.metaRecv);
      nvshmem_free(ctx.dd.sig);
    }
    CHECK_CUDA(cudaPeekAtLastError());
  }
}
#endif //FLASHMOE_BOOTSTRAP_CUH
