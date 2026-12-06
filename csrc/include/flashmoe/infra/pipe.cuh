//
// Two independent microbatches in one persistent launch.
// Batch 0 keeps the stock flag protocol. Batch 1 is admitted only once batch 0
// has finished dispatch and every published GEMM has completed, which is the
// Slingshot return wait (or, with no wire, the moment batch 0 compute drains).
//

#ifndef FLASHMOE_PIPE_CUH
#define FLASHMOE_PIPE_CUH

#include <cstddef>
#include <cstdint>

#include "bitset.cuh"
#include "dedup_params.cuh"

namespace flashmoe {
struct PEL;
struct PLI;
struct TPS;

struct PipeState {
  // Zeroed before every pipe launch. Pointers below are not.
  uint dispatch0 = 0;
  uint stage0 = 0;
  uint published = 0;
  uint completed = 0;
  uint phase = 0; // 0: batch 0 only, 1: batch 1 dispatch+GEMM admitted
  static constexpr size_t COUNTER_BYTES = 5 * sizeof(uint);

  uint extraBound = 0;
  // Tasks the bound counts and the subscribers never enqueue. Job 62742638
  // finished every real task at bound-512 and then waited. 512 = nLx*world*tilesN1.
  uint retireSlack = 0;
  uint nLx = 0;
  uint H = 0;
  uint EC = 0;
  uint elementBytes = 0;
  uint epRank = 0;

  cuda::std::byte* symHeap = nullptr;
  uint64_t* signals = nullptr;
  cuda::std::byte* gemm0Staging = nullptr;
  TPS* tokenIndices = nullptr;
  cuda::std::byte* scratch = nullptr;
  uint8_t* producerBM = nullptr;
  BitSet* consumerBM = nullptr;
  PEL* pel = nullptr;
  PLI* pli = nullptr;
  uint* dispatchSync = nullptr;
  const cuda::std::byte* tokens = nullptr;
  const int* expertCounts = nullptr;
  cuda::std::byte* moeOut = nullptr;
  dedup::Params dd{};
};

static_assert(offsetof(PipeState, extraBound) == PipeState::COUNTER_BYTES);

__device__ __forceinline__
void pipeNotePublished(PipeState* pipe, const unsigned n) {
  if (pipe != nullptr && n != 0u) {
    atomicAdd(&pipe->published, n);
  }
}
}
#endif
