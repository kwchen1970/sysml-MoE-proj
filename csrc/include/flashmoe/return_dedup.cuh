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

  // Copy one GEMM1 M-tile into the mirror gather at row offset `mCoord * bM`.
  // Signal retDone only when `signalDone` (last M-tile for this homePeer/expert).
  // Never remote-reads metaRecv. Per-tile publish fixes multi-M residual err on g8
  // (S1024 single-tile was already err=0; S4096+ two-tile bulk copy was not).
  template <int threads>
  __device__ __forceinline__
  void publishReturnSlab(const Params& dd, const Heap& symHeap, const int homePeer,
                         const int localExpertIdx, const int epRank, const int nLx,
                         const int H, const int roundEC, const int mCoord, const int tileSize,
                         const int bM, const bool signalDone) {
    const int nRows = tileSize < 0 ? 0 : tileSize;
    if (!dd.returnDedup || nRows <= 0 || !dd.retGather) return;
    const int homeNode = homePeer / dd.nodeSize;
    if (homeNode == static_cast<int>(dd.myNode)) return;
    const int rn = srcSlot(homeNode, dd.myNode);
    const int mirrorLr = homePeer % dd.nodeSize;
    const int mirrorEp = static_cast<int>(dd.myNode) * dd.nodeSize + mirrorLr;
    const int mirrorGlobalPe = dd.peOfEp[mirrorEp];
    const int eNode = (epRank % dd.nodeSize) * nLx + localExpertIdx;
    const size_t rowBytes = static_cast<size_t>(H) * 2;
    const int rowOff = mCoord * bM;
    if (rowOff >= roundEC) return;
    const int nCopy = (rowOff + nRows <= roundEC) ? nRows : (roundEC - rowOff);
    if (nCopy <= 0) return;
    auto* src = symHeap.advance<1, 0>(homePeer, localExpertIdx);
    auto* gather = dd.retGather + (static_cast<size_t>(rn) * dd.epn + eNode) * roundEC * rowBytes;
    const size_t doneIdx = static_cast<size_t>(rn) * dd.epn + eNode;
    const size_t byteOff = static_cast<size_t>(rowOff) * rowBytes;

    void* remoteGather = nvshmem_ptr(gather + byteOff, mirrorGlobalPe);
    void* remoteDone = nvshmem_ptr(dd.retDone + doneIdx, mirrorGlobalPe);
    if (remoteGather != nullptr) {
      auto* d = reinterpret_cast<uint4*>(remoteGather);
      const auto* s = reinterpret_cast<const uint4*>(src + byteOff);
      const int rowVecs = static_cast<int>(rowBytes / sizeof(uint4));
      for (int r = 0; r < nCopy; ++r)
        for (int k = static_cast<int>(threadIdx.x); k < rowVecs; k += threads)
          d[static_cast<size_t>(r) * rowVecs + k] = s[static_cast<size_t>(r) * rowVecs + k];
      __syncthreads();
      if (!threadIdx.x && signalDone) {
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
      nvshmem_putmem_nbi(gather + byteOff, src + byteOff,
                         static_cast<size_t>(nCopy) * rowBytes, mirrorGlobalPe);
      if (signalDone) {
        nvshmem_uint32_p(dd.retDone + doneIdx, 1U, mirrorGlobalPe);
      }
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
    // (volatile-visible); RMA path uses uint32_p. Prefer wait_until so we never
    // reduce with a missing gather row (silent spin-cap timeouts caused ~0.035% err).
    if (!threadIdx.x) {
      for (int e = 0; e < dd.epn; ++e) {
        if (meta[e] == 0) continue;
        uint32_t* donePtr = dd.retDone + static_cast<size_t>(rn) * dd.epn + e;
        // Fast path: already published via volatile NVLink store.
        if (*reinterpret_cast<volatile uint32_t*>(donePtr) == 0U) {
          nvshmem_uint32_wait_until(donePtr, NVSHMEM_CMP_NE, 0U);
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

    // Pass 1.5: compact owners into a dense record list (staged at head of retCompact).
    // One row per unique token (≤ S). FULL pairs are marked and float-summed in pass 2
    // with stock pairReduce rounding (bf16 each leg, then add) to kill residual err%.
    struct __align__(8) RetRec {
      uint32_t tok, flags, ej0, ej1, p0bits, p1bits;
    };
    auto* recs = reinterpret_cast<RetRec*>(dd.retCompact + static_cast<size_t>(rn) * dd.S * rowBytes);
    __shared__ uint32_t sNUnique;
    if (!threadIdx.x) sNUnique = 0;
    __syncthreads();
    for (int eNode = 0; eNode < dd.epn; ++eNode) {
      const int cnt = static_cast<int>(meta[eNode] < static_cast<uint32_t>(roundEC)
                                         ? meta[eNode] : static_cast<uint32_t>(roundEC));
      for (int j = static_cast<int>(threadIdx.x); j < cnt; j += threads) {
        const uint32_t tok = tokMeta[static_cast<size_t>(eNode) * roundEC + j];
        if (tok >= dd.S) continue;
        const uint32_t packed = packEJ(eNode, j);
        if (firstMap[tok] != packed) continue;
        uint32_t flags = flagMeta[static_cast<size_t>(eNode) * roundEC + j];
        uint32_t ej1 = 0xFFFFFFFFU;
        uint32_t p1bits = 0;
        const uint32_t partner = partnerMap[tok];
        if (partner != 0xFFFFFFFFU) {
          ej1 = partner;
          const int e1 = static_cast<int>(partner >> 16);
          const int j1 = static_cast<int>(partner & 0xFFFFU);
          p1bits = probMeta[static_cast<size_t>(e1) * roundEC + j1];
          flags |= RET_FULL;
        } else {
          flags &= ~RET_FULL;
        }
        const uint32_t pos = atomicAdd(&sNUnique, 1U);
        if (pos < dd.S) {
          recs[pos] = RetRec{tok, flags, packed, ej1,
                             probMeta[static_cast<size_t>(eNode) * roundEC + j], p1bits};
        }
      }
    }
    __syncthreads();
    uint32_t nUnique = sNUnique;
    if (nUnique > dd.S) nUnique = dd.S;

    // Pass 2: batched scale+combine into the SAME retCompact buffer (records are
    // consumed before their bytes are overwritten — process from the tail end
    // into a side window, or copy records first). Copy records to hdr scratch.
    uint32_t* hdrOut = dd.retHdrSend + static_cast<size_t>(rn) * (2 + dd.S) + 2;
    // Spill records into winner/posOf maps temporarily? Safer: process BATCH from
    // registers/shared reading recs[i] before writing row i (row i starts at
    // retCompact+i*rowBytes; RetRec is 24B << rowBytes, so recs[0..n) live in
    // the first few rows' space. Process high indices first so we don't clobber.
    constexpr int BATCH = 8;
    __shared__ uint32_t bTok[BATCH], bFlags[BATCH], bEj0[BATCH], bEj1[BATCH], bP0[BATCH], bP1[BATCH];
    for (int base = static_cast<int>(nUnique); base > 0; ) {
      const int nBat = base < BATCH ? base : BATCH;
      base -= nBat;
      if (static_cast<int>(threadIdx.x) < nBat) {
        const RetRec r = recs[base + threadIdx.x];
        bTok[threadIdx.x] = r.tok;
        bFlags[threadIdx.x] = r.flags;
        bEj0[threadIdx.x] = r.ej0;
        bEj1[threadIdx.x] = r.ej1;
        bP0[threadIdx.x] = r.p0bits;
        bP1[threadIdx.x] = r.p1bits;
      }
      __syncthreads();
      // Each thread strides over BATCH * rowVecs elements.
      const int span = nBat * rowVecs;
      for (int idx = static_cast<int>(threadIdx.x); idx < span; idx += threads) {
        const int bi = idx / rowVecs;
        const int k = idx - bi * rowVecs;
        const int e0 = static_cast<int>(bEj0[bi] >> 16);
        const int j0 = static_cast<int>(bEj0[bi] & 0xFFFFU);
        const float p0 = __uint_as_float(bP0[bi]);
        const auto* row0 = reinterpret_cast<const uint4*>(
          dd.retGather + (static_cast<size_t>(rn) * dd.epn + e0) * roundEC * rowBytes +
          static_cast<size_t>(j0) * rowBytes);
        alignas(16) __nv_bfloat16 b0[8], b1[8], bo[8];
        *reinterpret_cast<uint4*>(b0) = row0[k];
        float p1 = 0.f;
        const bool has1 = bEj1[bi] != 0xFFFFFFFFU;
        if (has1) {
          const int e1 = static_cast<int>(bEj1[bi] >> 16);
          const int j1 = static_cast<int>(bEj1[bi] & 0xFFFFU);
          p1 = __uint_as_float(bP1[bi]);
          const auto* row1 = reinterpret_cast<const uint4*>(
            dd.retGather + (static_cast<size_t>(rn) * dd.epn + e1) * roundEC * rowBytes +
            static_cast<size_t>(j1) * rowBytes);
          *reinterpret_cast<uint4*>(b1) = row1[k];
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          // Match stock combine + pairReduce: scale→bf16 per leg, then add in float→bf16.
          // Direct float sum of both legs was a residual ~0.02% isclose miss source.
          float v = toF(toB(toF(b0[t]) * p0));
          if (has1) v += toF(toB(toF(b1[t]) * p1));
          bo[t] = toB(v);
        }
        auto* dst = reinterpret_cast<uint4*>(
          dd.retCompact + (static_cast<size_t>(rn) * dd.S + static_cast<uint32_t>(base + bi)) * rowBytes);
        dst[k] = *reinterpret_cast<uint4*>(bo);
      }
      if (static_cast<int>(threadIdx.x) < nBat) {
        const uint32_t tok = bTok[threadIdx.x];
        const uint32_t flags = bFlags[threadIdx.x];
        hdrOut[base + threadIdx.x] = ((tok & 0x00FFFFFFU) << 8) | (flags & 0xFFU);
      }
      __syncthreads();
    }

    if (!threadIdx.x) {
      dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S)] = nUnique;
      dd.retHdrSend[static_cast<size_t>(rn) * (2 + dd.S) + 1] = stateNumber;
      __threadfence();
      const int recvSl = srcSlot(dd.myNode, srcNode);
      const size_t rb = static_cast<size_t>(H) * 2;
      if (nUnique) {
        nvshmem_putmem_nbi(dd.retRecv + static_cast<size_t>(recvSl) * dd.S * rb,
                           dd.retCompact + static_cast<size_t>(rn) * dd.S * rb,
                           static_cast<size_t>(nUnique) * rb, dd.peOfEp[homePeer]);
      }
      nvshmem_putmem_signal_nbi(
        dd.retHdrRecv + static_cast<size_t>(recvSl) * (2 + dd.S),
        dd.retHdrSend + static_cast<size_t>(rn) * (2 + dd.S),
        sizeof(uint32_t) * (2 + nUnique), dd.retSig + recvSl,
        cuda::std::bit_cast<uint64_t>(SignalPayload<PacketStage::initial>{nUnique, 0U, stateNumber}),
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
    // Do not decode on timeout: retHdrRecv is not cleared each epoch, so a missed
    // signal would replay a stale nUnique/rows and show up as a small systematic err%.
    __shared__ int sGot;
    if (!threadIdx.x) {
      constexpr uint64_t kSpinCap = 500'000'000ULL;
      uint64_t spins = 0;
      int got = 0;
      while (true) {
        const auto p = cuda::std::bit_cast<SignalPayload<PacketStage::initial>>(
          nvshmem_signal_fetch(dd.retSig + rn));
        if (p.stateNumber == stateNumber) { got = 1; break; }
        if (++spins > kSpinCap) break;
      }
      sGot = got;
      __threadfence();
    }
    __syncthreads();
    if (!sGot) return;
    uint32_t nUnique = dd.retHdrRecv[static_cast<size_t>(rn) * (2 + dd.S)];
    if (nUnique > dd.S) nUnique = dd.S;
    const uint32_t* hdr = dd.retHdrRecv + static_cast<size_t>(rn) * (2 + dd.S) + 2;
    const auto* rows = reinterpret_cast<const uint4*>(
      dd.retRecv + static_cast<size_t>(rn) * dd.S * static_cast<size_t>(H) * 2);
    // Batched decode: one syncthreads per BATCH rows instead of per token.
    constexpr int BATCH = 8;
    __shared__ uint32_t bTok[BATCH];
    __shared__ int bFull[BATCH]; // 1 → moeOut, 0 → scratch, -1 → skip
    for (uint32_t base = 0; base < nUnique; base += BATCH) {
      const int nBat = static_cast<int>(nUnique - base < BATCH ? nUnique - base : BATCH);
      if (static_cast<int>(threadIdx.x) < nBat) {
        const uint32_t h = hdr[base + threadIdx.x];
        const uint32_t tok = (h >> 8) & 0x00FFFFFFU;
        bTok[threadIdx.x] = tok;
        if (tok >= dd.S) {
          bFull[threadIdx.x] = -1;
        } else {
          const uint8_t slot = static_cast<uint8_t>(h & 0x7FU);
          const bool full = (h & RET_FULL) != 0;
          bFull[threadIdx.x] = (full || slot == 0 || !scratchOut) ? 1 : 0;
        }
      }
      __syncthreads();
      const int span = nBat * rowVecs;
      for (int idx = static_cast<int>(threadIdx.x); idx < span; idx += threads) {
        const int bi = idx / rowVecs;
        const int k = idx - bi * rowVecs;
        if (bFull[bi] < 0) continue;
        __nv_bfloat16* outBase = bFull[bi] ? moeOut : scratchOut;
        auto* dst = reinterpret_cast<uint4*>(outBase + static_cast<size_t>(bTok[bi]) * H);
        dst[k] = rows[(base + static_cast<uint32_t>(bi)) * static_cast<uint32_t>(rowVecs) + k];
      }
      __syncthreads();
    }
  }
}
#endif
