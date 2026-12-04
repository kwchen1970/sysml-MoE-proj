#ifndef FLASHMOE_DEDUP_CUH
#define FLASHMOE_DEDUP_CUH
#include <cuda_runtime.h>
#include <cuda/std/bit>
#include <nvshmem.h>

#include "infra/dedup_params.cuh"
#include "infra/heap.cuh"
#include "infra/packed.cuh"
#include "infra/signal.cuh"
#include "infra/structures.cuh"

namespace flashmoe::dedup {
  __host__ __device__ __forceinline__
  int sendIndex(const int e, const int myNode, const int epn) {
    return e < myNode * epn ? e : e - epn;
  }

  // slot of source node `src` in the receive-side arrays of destination node `dst`
  __host__ __device__ __forceinline__
  int srcSlot(const int src, const int dst) {
    return src < dst ? src : src - 1;
  }

  // phase 1: winner[N][t] = lowest expert index (within node N) that routes token t
  // phase 2: owners claim a dense position in their expert's segment
  // phase 3: non-owners resolve a reference to the winner's row
  __device__ __forceinline__
  void awaitTurn(const Params& dd, const int node, const int eNode) {
    if (dd.ordered) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> seq{dd.putSeq[node]};
      while (seq.load(cuda::memory_order_acquire) != static_cast<uint32_t>(eNode)) {
      }
    }
  }

  __device__ __forceinline__
  void passTurn(const Params& dd, const int node) {
    if (dd.ordered) {
      __threadfence();
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> seq{dd.putSeq[node]};
      seq.fetch_add(1U, cuda::memory_order_release);
    }
  }

  template <int phase>
  __global__ void mapKernel(const TPS* __restrict__ tps, const int* __restrict__ counts,
                            const Params dd, const int EC, const int roundEC) {
    const int e = blockIdx.y;
    const int N = e / dd.epn;
    if (N == dd.myNode) {
      return;
    }
    const int eNode = e - N * dd.epn;
    const int routed = min(counts[e], EC);
    uint32_t* __restrict__ meta = dd.metaSend + static_cast<size_t>(N) * dd.metaWords;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (phase == 2 && j == 0) {
      meta[eNode] = static_cast<uint32_t>(routed);
    }
    if (j >= routed) {
      return;
    }
    const uint32_t t = tps[static_cast<size_t>(e) * roundEC + j].tokenIdx;
    const size_t tIdx = static_cast<size_t>(N) * dd.S + t;
    if constexpr (phase == 1) {
      atomicMin(dd.winner + tIdx, static_cast<uint32_t>(eNode));
    }
    else if constexpr (phase == 2) {
      if (dd.winner[tIdx] == static_cast<uint32_t>(eNode)) {
        const uint32_t pos = atomicAdd(meta + dd.epn + eNode, 1U);
        dd.posOf[tIdx] = pos;
        meta[2 * dd.epn + static_cast<size_t>(eNode) * roundEC + j] =
          OWN | (static_cast<uint32_t>(eNode) << 16) | pos;
      }
    }
    else {
      const uint32_t w = dd.winner[tIdx];
      if (w != static_cast<uint32_t>(eNode)) {
        meta[2 * dd.epn + static_cast<size_t>(eNode) * roundEC + j] = (w << 16) | dd.posOf[tIdx];
      }
    }
  }

  __global__ void initKernel(const Params dd) {
    const size_t nW = static_cast<size_t>(dd.nodes) * dd.S;
    const size_t nM = static_cast<size_t>(dd.nodes) * dd.metaWords;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < nW + nM + dd.nodes; i += stride) {
      if (i < nW) {
        dd.winner[i] = 0xFFFFFFFFU;
      }
      else if (i < nW + nM) {
        dd.metaSend[i - nW] = 0U;
      }
      else {
        dd.putSeq[i - nW - nM] = 0U;
      }
    }
  }

  __host__ __forceinline__
  void buildMaps(const TPS* tps, const int* counts, const Params& dd, const int E, const int EC,
                 const int roundEC, cudaStream_t stream) {
    initKernel<<<64, 256, 0, stream>>>(dd);
    constexpr int tb = 256;
    const dim3 grid((roundEC + tb - 1) / tb, E);
    mapKernel<1><<<grid, tb, 0, stream>>>(tps, counts, dd, EC, roundEC);
    mapKernel<2><<<grid, tb, 0, stream>>>(tps, counts, dd, EC, roundEC);
    mapKernel<3><<<grid, tb, 0, stream>>>(tps, counts, dd, EC, roundEC);
  }

  template <int threads, int bM>
  __device__ __forceinline__
  void forwardRole(const Params& dd, const Heap& symHeap, const PEL* __restrict__ pel,
                   const int& epRank, const int& nLx, const int& H, const int& roundEC,
                   const int& processors, const uint16_t& stateNumber) {
    constexpr int RB = 16; // rows in flight per CTA
    const int fi = static_cast<int>(blockIdx.x) - processors;
    const int rn = fi / dd.G;
    const int f = fi % dd.G;
    const int epn = dd.epn;
    const int srcNode = rn < dd.myNode ? rn : rn + 1;
    const int rowVecs = (H * 2) / static_cast<int>(sizeof(uint4)); // bf16 / fp16 rows
    const size_t rowBytes = static_cast<size_t>(H) * 2;
    uint64_t* __restrict__ sig = dd.sig + static_cast<size_t>(rn) * (epn + 1);
    const uint32_t* __restrict__ meta = dd.metaRecv + static_cast<size_t>(rn) * dd.metaWords;
    const auto* __restrict__ recv = dd.recv;
    const int sourceRank = srcNode * dd.nodeSize + (epRank % dd.nodeSize);

    auto waitFlag = [&](const int idx) {
      if (!threadIdx.x) {
        while (true) {
          const auto p = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(nvshmem_signal_fetch(sig + idx));
          if (p.stateNumber == stateNumber) {
            break;
          }
        }
        __threadfence();
      }
      __syncthreads();
    };

    waitFlag(epn);
    int waited = -1;
    for (int eNode = 0; eNode < epn; ++eNode) {
      const int cnt = static_cast<int>(__ldcg(meta + eNode));
      for (int w = waited + 1; w <= eNode; ++w) {
        waitFlag(w);
      }
      waited = eNode;
      if (!cnt) {
        continue; // the source already sent the direct noop to the owner
      }
      const int e = dd.myNode * epn + eNode;
      const auto lI = pel[e];
      auto* __restrict__ dstBase = reinterpret_cast<uint4*>(lI.remoteSHeap +
        symHeap.advanceOffset<0, 1>(static_cast<size_t>(sourceRank), lI.expertLocalIdx));
      const uint32_t* __restrict__ refs = meta + 2 * epn + static_cast<size_t>(eNode) * roundEC;
      const int chunks = (cnt + RB - 1) / RB;
      // large experts: all G CTAs cooperate; small experts: a single owner CTA copies the whole slab
      const bool coop = chunks >= dd.G;
      if (!coop && (eNode % dd.G) != f) {
        continue;
      }
      for (int c = coop ? f : 0; c < chunks; c += coop ? dd.G : 1) {
        const int j0 = c * RB;
        uint4 buf[RB][2];
        #pragma unroll
        for (int r = 0; r < RB; ++r) {
          const int j = j0 + r;
          if (j < cnt) {
            const uint32_t ref = __ldcg(refs + j) & ~OWN;
            const size_t row = (static_cast<size_t>(rn) * epn + (ref >> 16)) * roundEC + (ref & 0xFFFFU);
            const auto* __restrict__ srcRow = reinterpret_cast<const uint4*>(recv + row * rowBytes);
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
              const int k = threadIdx.x + v * threads;
              if (k < rowVecs) {
                buf[r][v] = __ldcg(srcRow + k);
              }
            }
          }
        }
        #pragma unroll
        for (int r = 0; r < RB; ++r) {
          const int j = j0 + r;
          if (j < cnt) {
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
              const int k = threadIdx.x + v * threads;
              if (k < rowVecs) {
                dstBase[static_cast<size_t>(j) * rowVecs + k] = buf[r][v];
              }
            }
          }
        }
      }
      __syncthreads();
      if (!threadIdx.x) {
        __threadfence_system();
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> cntr{dd.fwdCnt[static_cast<size_t>(rn) * epn + eNode]};
        const uint32_t prev = coop ? cntr.fetch_add(1U, cuda::memory_order_acq_rel) : dd.G - 1U;
        if (prev + 1 == dd.G) {
          if (coop) {
            cntr.store(0U, cuda::memory_order_relaxed);
          }
          const int firstExpert = (e / nLx) * nLx - dd.myNode * epn;
          uint32_t tiles = 0;
          for (int x = 0; x < nLx; ++x) {
            const uint32_t c = __ldcg(meta + firstExpert + x);
            tiles += (c + bM - 1) / bM;
          }
          const auto payload = SignalPayload<PacketStage::initial>{
            static_cast<uint>(cnt), static_cast<uint16_t>(tiles), stateNumber
          };
          cuda::atomic_ref<uint64_t, cuda::thread_scope_system> sf{
            *(lI.remoteSFlags + static_cast<size_t>(sourceRank) * nLx + lI.expertLocalIdx)};
          sf.store(cuda::std::bit_cast<uint64_t>(payload), cuda::memory_order_release);
        }
      }
      __syncthreads();
    }
  }
}
#endif //FLASHMOE_DEDUP_CUH
