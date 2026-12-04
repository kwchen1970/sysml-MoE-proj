#ifndef FLASHMOE_DEDUP_PARAMS_CUH
#define FLASHMOE_DEDUP_PARAMS_CUH
#include <cstdint>
#include <cuda/std/cstddef>

// BT-DEDUP-1: node-level token dedup for the inter-node dispatch direction.
// A source rank gathers every distinct token needed by any expert of a remote node once ("union slab"),
// ships it with one put per (remote node, winner expert) to the same-local-rank mirror in that node,
// and the mirror fans rows out to the owning ranks over NVLink into the unchanged <0,1>(source, expert) slab.
namespace flashmoe::dedup {
  constexpr uint32_t OWN = 0x80000000U;

  struct Params {
    cuda::std::byte* send = nullptr;      // symmetric [(E - epn), roundEC, H]
    cuda::std::byte* recv = nullptr;      // symmetric [(nodes - 1), epn, roundEC, H]
    uint32_t* metaSend = nullptr;         // symmetric [nodes, metaWords]
    uint32_t* metaRecv = nullptr;         // symmetric [(nodes - 1), metaWords]
    uint64_t* sig = nullptr;              // symmetric [(nodes - 1), epn + 1]
    uint32_t* winner = nullptr;           // local [nodes, S]
    uint32_t* posOf = nullptr;            // local [nodes, S]
    int* mirrorPe = nullptr;              // device [nodes]
    uint32_t* putSeq = nullptr;           // local [nodes], reset by initKernel
    uint32_t* fwdCnt = nullptr;           // local [(nodes - 1), epn], self-resetting
    uint32_t metaWords = 0;               // epn * (2 + roundEC)
    uint32_t S = 0;
    uint16_t nodeSize = 0;
    uint16_t nodes = 0;
    uint16_t myNode = 0;
    uint16_t epn = 0;                     // experts per node
    uint16_t G = 0;                       // forwarder CTAs per remote source node
    uint16_t enabled = 0;
    uint16_t ordered = 0;                 // issue segment puts per destination node in expert order
  };
}
#endif //FLASHMOE_DEDUP_PARAMS_CUH
