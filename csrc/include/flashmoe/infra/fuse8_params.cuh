#ifndef FLASHMOE_FUSE8_PARAMS_CUH
#define FLASHMOE_FUSE8_PARAMS_CUH
#include <cstdint>
#include <cuda/std/cstddef>

// BT-FUSE-8: multi-peer weight batching on NVLINK_ONLY (world <= 4).
// Mode 1 = Phase A delay-enqueue until all local peers' dispatch flags for an expert are ready.
// Mode 2 = Phase A + Phase B gathered-A (pair peer slabs into one M-tile; weights stream once).
// Enabled only for E >= MIN_E (host gate): E=32 / g1 were flat-to-slower; win is g4 E=128.
namespace flashmoe::fuse8 {
  // Subscriber sweep iterations to wait before flushing a partially-ready expert.
  // Keep small: defer only long enough for same-expert peers to land together.
  constexpr uint32_t STALL_LIMIT = 16u;
  // Suite cases are E∈{8,16,32,128}; MIN_E=128 == E>=64 for those shapes.
  constexpr uint16_t MIN_E = 128;

  // isPeerRemote encoding for gathered GEMM0 tiles (NVLINK_ONLY only).
  constexpr uint8_t GATHERED = 2;
  // World <= 4, so at most two concurrent pairs per local expert.
  // Each pair owns its own A/C slab. M0 is packed in the GEMM0 task
  // (Ingredients::M high 16 bits) because one pairM0[nLx] slot cannot
  // describe two in-flight pairs.
  constexpr int MAX_PAIRS = 2;

  struct Params {
    cuda::std::byte* gatherA = nullptr;   // [nLx, MAX_PAIRS, 2 * roundEC, H]
    cuda::std::byte* gatherC = nullptr;   // [nLx, MAX_PAIRS, 2 * roundEC, I]
    uint32_t* readyMask = nullptr;        // [nLx] bit i => peer i arrived (device, OS-visible)
    uint32_t* flushState = nullptr;       // [nLx] 0=waiting, 1=flushed
    uint32_t* stallCount = nullptr;       // [nLx]
    uint16_t* pairM0 = nullptr;           // [nLx] padded M of first half when gathered; 0 otherwise
    uint16_t mode = 0;                    // 0 off, 1 Phase A, 2 Phase A+B
    uint16_t enabled = 0;
  };
}
#endif // FLASHMOE_FUSE8_PARAMS_CUH
