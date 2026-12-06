#ifndef FLASHMOE_DEDUP_PARAMS_CUH
#define FLASHMOE_DEDUP_PARAMS_CUH
#include <cstdint>
#include <cuda/std/cstddef>

// BT-DEDUP-1: node-level token dedup for inter-node dispatch.
// BT-DEDUP-2: return-side pre-reduce (BT_RETURN_DEDUP=1) on top of DEDUP-1.
namespace flashmoe::dedup {
  constexpr uint32_t OWN = 0x80000000U;
  // Bit 7 of the return-header flags byte. Must NOT be 0x80000000: the header packs
  // tokenIdx into bits 8..31, so a high-bit RET_FULL would corrupt tok on decode.
  constexpr uint32_t RET_FULL = 0x80U; // both k=2 experts on this dest node

  struct Params {
    cuda::std::byte* send = nullptr;      // symmetric [(E - epn), roundEC, H]
    cuda::std::byte* recv = nullptr;      // symmetric [(nodes - 1), epn, roundEC, H]
    uint32_t* metaSend = nullptr;         // symmetric [nodes, metaWords]
    uint32_t* metaRecv = nullptr;         // symmetric [(nodes - 1), metaWords]
    uint64_t* sig = nullptr;              // symmetric [(nodes - 1), epn + 1]
    uint32_t* winner = nullptr;           // local [nodes, S]
    uint32_t* posOf = nullptr;            // local [nodes, S]
    int* mirrorPe = nullptr;              // device [nodes] global PE of same-lr mirror
    uint32_t* putSeq = nullptr;           // local [nodes]
    uint32_t* fwdCnt = nullptr;           // local [(nodes - 1), epn]
    uint32_t metaWords = 0;
    uint32_t S = 0;
    uint16_t nodeSize = 0;
    uint16_t nodes = 0;
    uint16_t myNode = 0;
    uint16_t epn = 0;
    uint16_t G = 0;
    uint16_t enabled = 0;
    uint16_t ordered = 0;
    // BT-DEDUP-2
    uint16_t returnDedup = 0;
    uint32_t* retPair = nullptr;          // local [nodes, S] expert-count per token on dest node
    uint32_t* retDone = nullptr;          // symmetric [(nodes-1), epn] per-expert finish flags
    uint32_t* retMCnt = nullptr;          // local [world, nLx] M-tile completion counters
    cuda::std::byte* retGather = nullptr; // symmetric [(nodes-1), epn, roundEC, H]
    cuda::std::byte* retCompact = nullptr;// local/symmetric [(nodes-1), S, H] pre-put compact
    cuda::std::byte* retRecv = nullptr;   // symmetric [(nodes-1), S, H] home landing
    uint32_t* retHdrSend = nullptr;       // symmetric [(nodes-1), 2+S]
    uint32_t* retHdrRecv = nullptr;       // symmetric [(nodes-1), 2+S]
    uint64_t* retSig = nullptr;           // symmetric [(nodes-1)]
    int* peOfEp = nullptr;                // device [world] global PE for each EP rank
  };

  // meta: [epn counts][epn nOwn][epn*roundEC rowRef]
  // + returnDedup: [epn*roundEC tokenIdx][epn*roundEC probBits][epn*roundEC flags]
  __host__ __device__ __forceinline__
  uint32_t baseMetaWords(const uint16_t epn, const uint32_t roundEC) {
    return epn * (2U + roundEC);
  }

  __host__ __device__ __forceinline__
  uint32_t fullMetaWords(const uint16_t epn, const uint32_t roundEC, const bool ret) {
    const uint32_t b = baseMetaWords(epn, roundEC);
    return ret ? b + 3U * epn * roundEC : b;
  }

  __host__ __device__ __forceinline__
  int sendIndex(const int e, const int myNode, const int epn) {
    return e < myNode * epn ? e : e - epn;
  }

  __host__ __device__ __forceinline__
  int srcSlot(const int src, const int dst) {
    return src < dst ? src : src - 1;
  }
}
#endif //FLASHMOE_DEDUP_PARAMS_CUH
