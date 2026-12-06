#ifndef FLASHMOE_RETURN_DEDUP_CUH
#define FLASHMOE_RETURN_DEDUP_CUH
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cuda/std/bit>
#include <nvshmem.h>

#include "infra/dedup_params.cuh"
#include "infra/heap.cuh"
#include "infra/packed.cuh"
#include "infra/signal.cuh"
#include "tile.cuh"

namespace flashmoe::dedup {

  __global__ void countRetPairKernel(const TPS* __restrict__ tps, const int* __restrict__ counts,
                                     const Params dd, const int EC, const int roundEC) {
    if (!dd.returnDedup) return;
    const int e = blockIdx.y, N = e / dd.epn;
    if (N == dd.myNode) return;
    const int routed = min(counts[e], EC);
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= routed) return;
    atomicAdd(dd.retPair + static_cast<size_t>(N) * dd.S + tps[static_cast<size_t>(e) * roundEC + j].tokenIdx, 1U);
  }

  __global__ void packReturnMetaKernel(const TPS* __restrict__ tps, const int* __restrict__ counts,
                                       const uint8_t* __restrict__ slotRanks, const Params dd,
                                       const int EC, const int roundEC) {
    if (!dd.returnDedup) return;
    const int e = blockIdx.y, N = e / dd.epn;
    if (N == dd.myNode) return;
    const int eNode = e - N * dd.epn;
    const int routed = min(counts[e], EC);
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= routed) return;
    const TPS v = tps[static_cast<size_t>(e) * roundEC + j];
    uint32_t* meta = dd.metaSend + static_cast<size_t>(N) * dd.metaWords;
    const uint32_t base = baseMetaWords(dd.epn, static_cast<uint32_t>(roundEC));
    const size_t slot = static_cast<size_t>(eNode) * roundEC + j;
    meta[base + slot] = v.tokenIdx;
    meta[base + static_cast<size_t>(dd.epn) * roundEC + slot] = __float_as_uint(v.probability);
    uint32_t flags = slotRanks[static_cast<size_t>(e) * roundEC + j];
    if (dd.retPair[static_cast<size_t>(N) * dd.S + v.tokenIdx] >= 2U) flags |= RET_FULL;
    meta[base + 2U * static_cast<size_t>(dd.epn) * roundEC + slot] = flags;
  }

  __host__ __forceinline__
  void buildReturnMaps(const TPS* tps, const int* counts, const Params& dd, const int E,
                       const int EC, const int roundEC, cudaStream_t stream) {
    if (!dd.returnDedup) return;
    constexpr int tb = 256;
    const dim3 grid((roundEC + tb - 1) / tb, E);
    const uint8_t* slotRanks = reinterpret_cast<const uint8_t*>(tps + static_cast<size_t>(E) * roundEC);
    countRetPairKernel<<<grid, tb, 0, stream>>>(tps, counts, dd, EC, roundEC);
    packReturnMetaKernel<<<grid, tb, 0, stream>>>(tps, counts, slotRanks, dd, EC, roundEC);
  }

  // Last GEMM1 M-tile for a remote home peer: copy staging → mirror gather, set per-expert done.
  // `routedIn` is task.M() (bM-padded); clamped to roundEC. Never remote-reads metaRecv.
  template <int threads>
  __device__ __forceinline__
  void publishReturnSlab(const Params& dd, const Heap& symHeap, const int homePeer,
                         const int localExpertIdx, const int epRank, const int nLx,
                         const int H, const int roundEC, const int routedIn) {
    const int routed = routedIn < roundEC ? routedIn : roundEC;
    if (!dd.returnDedup || routed <= 0 || !dd.retGather) return;
    const int homeNode = homePeer / dd.nodeSize;
    if (homeNode == static_cast<int>(dd.myNode)) return;
    const int rn = srcSlot(homeNode, dd.myNode);
    const int mirrorLr = homePeer % dd.nodeSize;
    const int mirrorEp = static_cast<int>(dd.myNode) * dd.nodeSize + mirrorLr;
    const int mirrorGlobalPe = dd.peOfEp[mirrorEp];
    const int eNode = (epRank % dd.nodeSize) * nLx + localExpertIdx;
    const size_t rowBytes = static_cast<size_t>(H) * 2;
    auto* src = symHeap.advance<1, 0>(homePeer, localExpertIdx);
    auto* gather = dd.retGather + (static_cast<size_t>(rn) * dd.epn + eNode) * roundEC * rowBytes;
    const size_t doneIdx = static_cast<size_t>(rn) * dd.epn + eNode;

    // Same-node mirror: prefer nvshmem_ptr (NVLink). Cross-node metaRecv ptrs illegally
    // faulted on Perlmutter+libfabric — but retGather/retDone are intra-node here.
    // Done flag: never putmem from a stack/local `uint32_t one` (unsupported source);
    // use nvshmem_uint32_p (by-value) paired with aggregator's wait_until.
    void* remoteGather = nvshmem_ptr(gather, mirrorGlobalPe);
    void* remoteDone = nvshmem_ptr(dd.retDone + doneIdx, mirrorGlobalPe);
    if (remoteGather != nullptr) {
      auto* d = reinterpret_cast<uint4*>(remoteGather);
      const auto* s = reinterpret_cast<const uint4*>(src);
      const int rowVecs = static_cast<int>(rowBytes / sizeof(uint4));
      for (int r = 0; r < routed; ++r)
        for (int k = static_cast<int>(threadIdx.x); k < rowVecs; k += threads)
          d[static_cast<size_t>(r) * rowVecs + k] = s[static_cast<size_t>(r) * rowVecs + k];
      __syncthreads();
      if (!threadIdx.x) {
        __threadfence_system();
        if (remoteDone != nullptr) {
          *static_cast<volatile uint32_t*>(remoteDone) = 1U;
          __threadfence_system();
        } else {
          nvshmem_uint32_p(dd.retDone + doneIdx, 1U, mirrorGlobalPe);
          nvshmem_quiet();
        }
      }
      __syncthreads();
    } else if (!threadIdx.x) {
      nvshmem_putmem_nbi(gather, src, static_cast<size_t>(routed) * rowBytes, mirrorGlobalPe);
      nvshmem_uint32_p(dd.retDone + doneIdx, 1U, mirrorGlobalPe);
      nvshmem_quiet();
    }
    __syncthreads();
  }

  template <int threads>
  __device__ __forceinline__
  void returnAggRole(const Params& dd, const int epRank, const int /*nLx*/, const int H,
                     const int roundEC, const int processors, const int world,
                     const uint16_t stateNumber) {
    if (!dd.returnDedup || !dd.retGather) return;
    const int fi = static_cast<int>(blockIdx.x) - processors;
    const int rn = fi / dd.G;
    if (fi % dd.G != 0) return;

    const int myLr = epRank % dd.nodeSize;
    const int srcNode = rn < dd.myNode ? rn : rn + 1;
    const int homePeer = srcNode * dd.nodeSize + myLr;
    if (homePeer >= world) return;

    // Aggregator CTA runs on the home-lr mirror, so metaRecv is local.
    const uint32_t* meta = dd.metaRecv + static_cast<size_t>(rn) * dd.metaWords;
    __shared__ uint32_t sExpect;
    if (!threadIdx.x) {
      uint32_t expect = 0;
      for (int e = 0; e < dd.epn; ++e) if (meta[e] > 0) ++expect;
      sExpect = expect;
    }
    __syncthreads();
    const uint32_t expect = sExpect;

    if (expect == 0) {
      if (!threadIdx.x) {
        const int recvSl = srcSlot(dd.myNode, srcNode);
        dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S)] = 0;
        dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S) + 1] = stateNumber;
        nvshmem_putmem_signal_nbi(
          dd.retHdrRecv + static_cast<size_t>(recvSl) * (2 + dd.S),
          dd.retHdrSend + static_cast<size_t>(rn) * (2 + dd.S), sizeof(uint32_t) * 2,
          dd.retSig + recvSl,
          cuda::std::bit_cast<uint64_t>(SignalPayload<PacketStage::initial>{0U, 0U, stateNumber}),
          NVSHMEM_SIGNAL_SET, dd.peOfEp[homePeer]);
      }
      __syncthreads();
      return;
    }

    // Wait for each expert with work. Same-node publishers store via nvshmem_ptr
    // (volatile-visible); RMA path uses uint32_p. Use nvshmem_uint32_test in a
    // bounded loop — never bare wait_until (missed publish ⇒ multi-minute hang).
    if (!threadIdx.x) {
      constexpr uint64_t kSpinCap = 500'000'000ULL;
      for (int e = 0; e < dd.epn; ++e) {
        if (meta[e] == 0) continue;
        uint32_t* donePtr = dd.retDone + static_cast<size_t>(rn) * dd.epn + e;
        uint64_t spins = 0;
        while (nvshmem_uint32_test(donePtr, NVSHMEM_CMP_NE, 0U) == 0) {
          // Also accept a plain/volatile store from an intra-node nvshmem_ptr publisher.
          if (*reinterpret_cast<volatile uint32_t*>(donePtr) != 0U) break;
          if (++spins > kSpinCap) break; // timed out → partial reduce / nonzero err
        }
      }
      for (int e = 0; e < dd.epn; ++e) {
        if (meta[e] == 0) continue;
        dd.retDone[static_cast<size_t>(rn) * dd.epn + e] = 0U;
      }
      __threadfence_system();
    }
    __syncthreads();

    const uint32_t base = baseMetaWords(dd.epn, static_cast<uint32_t>(roundEC));
    const uint32_t* tokMeta = meta + base;
    const uint32_t* probMeta = meta + base + static_cast<size_t>(dd.epn) * roundEC;
    const uint32_t* flagMeta = meta + base + 2U * static_cast<size_t>(dd.epn) * roundEC;
    const size_t rowBytes = static_cast<size_t>(H) * 2;
    const int rowVecs = static_cast<int>(rowBytes / sizeof(uint4));
    constexpr flashmoe::Converter<float, __nv_bfloat16> toF{}; // bf16 -> float
    constexpr flashmoe::Converter<__nv_bfloat16, float> toB{}; // float -> bf16

    // O(S) first/partner maps — reuse dispatch scratch (idle after buildMaps).
    // Avoids the prior O(epn²·EC²) nested unique scan (~200× latency on g8).
    uint32_t* __restrict__ firstMap = dd.posOf + static_cast<size_t>(srcNode) * dd.S;
    uint32_t* __restrict__ partnerMap = dd.winner + static_cast<size_t>(srcNode) * dd.S;
    for (uint32_t t = static_cast<uint32_t>(threadIdx.x); t < dd.S; t += threads) {
      firstMap[t] = 0xFFFFFFFFU;
      partnerMap[t] = 0xFFFFFFFFU;
    }
    __syncthreads();

    auto packEJ = [](const int e, const int j) -> uint32_t {
      return (static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(j);
    };

    // Pass 1: register first and (optional) partner slot per token.
    for (int eNode = 0; eNode < dd.epn; ++eNode) {
      const int cnt = static_cast<int>(meta[eNode] < static_cast<uint32_t>(roundEC)
                                         ? meta[eNode] : static_cast<uint32_t>(roundEC));
      for (int j = static_cast<int>(threadIdx.x); j < cnt; j += threads) {
        const uint32_t tok = tokMeta[static_cast<size_t>(eNode) * roundEC + j];
        if (tok >= dd.S) continue;
        const uint32_t packed = packEJ(eNode, j);
        const uint32_t prev = atomicCAS(firstMap + tok, 0xFFFFFFFFU, packed);
        if (prev != 0xFFFFFFFFU) {
          atomicCAS(partnerMap + tok, 0xFFFFFFFFU, packed);
        }
      }
    }
    __syncthreads();

    __shared__ uint32_t sNUnique, sTok, sFlags;
    __shared__ float sP0, sP1;
    __shared__ int sE0, sJ0, sE1, sJ1;
    if (!threadIdx.x) sNUnique = 0;
    __syncthreads();

    // Pass 2: emit one compacted row per unique token (owner = firstMap entry).
    for (int eNode = 0; eNode < dd.epn; ++eNode) {
      const int cnt = static_cast<int>(meta[eNode] < static_cast<uint32_t>(roundEC)
                                         ? meta[eNode] : static_cast<uint32_t>(roundEC));
      for (int j = 0; j < cnt; ++j) {
        const uint32_t tok = tokMeta[static_cast<size_t>(eNode) * roundEC + j];
        if (tok >= dd.S) continue;
        const uint32_t packed = packEJ(eNode, j);
        if (firstMap[tok] != packed) continue; // not the owner slot

        if (!threadIdx.x) {
          sTok = tok;
          sFlags = flagMeta[static_cast<size_t>(eNode) * roundEC + j];
          sP0 = __uint_as_float(probMeta[static_cast<size_t>(eNode) * roundEC + j]);
          sE0 = eNode; sJ0 = j; sE1 = -1; sJ1 = -1; sP1 = 0.f;
          const uint32_t partner = partnerMap[tok];
          if (partner != 0xFFFFFFFFU) {
            sE1 = static_cast<int>(partner >> 16);
            sJ1 = static_cast<int>(partner & 0xFFFFU);
            sP1 = __uint_as_float(probMeta[static_cast<size_t>(sE1) * roundEC + sJ1]);
            sFlags |= RET_FULL;
          } else if (sFlags & RET_FULL) {
            // Meta claimed full but partner missing — treat as single-sided.
            sFlags &= ~RET_FULL;
          }
        }
        __syncthreads();

        if (sNUnique >= dd.S) {
          __syncthreads();
          continue;
        }

        const auto* row0 = reinterpret_cast<const uint4*>(
          dd.retGather + (static_cast<size_t>(rn) * dd.epn + sE0) * roundEC * rowBytes +
          static_cast<size_t>(sJ0) * rowBytes);
        const uint4* row1p = (sE1 >= 0) ? reinterpret_cast<const uint4*>(
          dd.retGather + (static_cast<size_t>(rn) * dd.epn + sE1) * roundEC * rowBytes +
          static_cast<size_t>(sJ1) * rowBytes) : nullptr;
        const uint32_t outPos = sNUnique;
        auto* dst = reinterpret_cast<uint4*>(
          dd.retCompact + (static_cast<size_t>(rn) * dd.S + outPos) * rowBytes);
        for (int k = static_cast<int>(threadIdx.x); k < rowVecs; k += threads) {
          alignas(16) __nv_bfloat16 b0[8], b1[8], bo[8];
          *reinterpret_cast<uint4*>(b0) = row0[k];
          if (row1p) *reinterpret_cast<uint4*>(b1) = row1p[k];
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            float v = toF(b0[t]) * sP0;
            if (row1p) v += toF(b1[t]) * sP1;
            bo[t] = toB(v);
          }
          dst[k] = *reinterpret_cast<uint4*>(bo);
        }
        if (!threadIdx.x) {
          // flags byte: bit0 = slotRank, bit7 = RET_FULL; tok in bits 8..31
          uint32_t hdr = ((sTok & 0x00FFFFFFU) << 8) | (sFlags & 0xFFU);
          dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S) + 2 + outPos] = hdr;
          sNUnique += 1;
        }
        __syncthreads();
      }
    }

    if (!threadIdx.x) {
      dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S)] = sNUnique;
      dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S) + 1] = stateNumber;
      __threadfence();
      const int recvSl = srcSlot(dd.myNode, srcNode);
      const size_t rb = static_cast<size_t>(H) * 2;
      if (sNUnique) {
        nvshmem_putmem_nbi(dd.retRecv + static_cast<size_t>(recvSl) * dd.S * rb,
                           dd.retCompact + static_cast<size_t>(rn) * dd.S * rb,
                           static_cast<size_t>(sNUnique) * rb, dd.peOfEp[homePeer]);
      }
      nvshmem_putmem_signal_nbi(
        dd.retHdrRecv + static_cast<size_t>(recvSl) * (2 + dd.S),
        dd.retHdrSend + static_cast<size_t>(rn) * (2 + dd.S),
        sizeof(uint32_t) * (2 + sNUnique), dd.retSig + recvSl,
        cuda::std::bit_cast<uint64_t>(SignalPayload<PacketStage::initial>{sNUnique, 0U, stateNumber}),
        NVSHMEM_SIGNAL_SET, dd.peOfEp[homePeer]);
    }
    __syncthreads();
  }

  template <int threads>
  __device__ __forceinline__
  void applyReturnRole(const Params& dd, __nv_bfloat16* __restrict__ moeOut,
                       __nv_bfloat16* __restrict__ scratchOut, const int H,
                       const int processors, const uint16_t stateNumber) {
    if (!dd.returnDedup || !dd.retRecv || !moeOut) return;
    const int fi = static_cast<int>(blockIdx.x) - processors;
    const int rn = fi / dd.G;
    if (fi % dd.G != 0) return;

    const int rowVecs = (H * 2) / static_cast<int>(sizeof(uint4));
    if (!threadIdx.x) {
      constexpr uint64_t kSpinCap = 500'000'000ULL;
      uint64_t spins = 0;
      while (true) {
        const auto p = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(
          nvshmem_signal_fetch(dd.retSig + rn));
        if (p.stateNumber == stateNumber) break;
        if (++spins > kSpinCap) break; // timed out → nUnique likely 0 / wrong err
      }
      __threadfence();
    }
    __syncthreads();
    uint32_t nUnique = dd.retHdrRecv[static_cast<size_t>(rn) * (2 + dd.S)];
    if (nUnique > dd.S) nUnique = dd.S;
    const uint32_t* hdr = dd.retHdrRecv + static_cast<size_t>(rn) * (2 + dd.S) + 2;
    const auto* rows = reinterpret_cast<const uint4*>(
      dd.retRecv + static_cast<size_t>(rn) * dd.S * static_cast<size_t>(H) * 2);
    for (uint32_t i = 0; i < nUnique; ++i) {
      const uint32_t h = hdr[i];
      const uint32_t tok = (h >> 8) & 0x00FFFFFFU;
      if (tok >= dd.S) continue;
      const uint8_t slot = static_cast<uint8_t>(h & 0x7FU); // slotRank in low bits
      const bool full = (h & RET_FULL) != 0;
      __nv_bfloat16* base = (full || slot == 0) ? moeOut : (scratchOut ? scratchOut : moeOut);
      auto* dst = reinterpret_cast<uint4*>(base + static_cast<size_t>(tok) * H);
      const auto* src = rows + static_cast<size_t>(i) * rowVecs;
      for (int k = static_cast<int>(threadIdx.x); k < rowVecs; k += threads)
        dst[k] = src[k];
    }
    __syncthreads();
  }
}
#endif
