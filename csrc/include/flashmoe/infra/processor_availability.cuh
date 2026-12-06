// Optional packed mailbox acceptance credits. OFF retains original status slots.
#pragma once
#ifndef FLASHMOE_PROCESSOR_BITMAP
#define FLASHMOE_PROCESSOR_BITMAP 0
#endif
#include <cuda/atomic>
#include "constants.cuh"
#include "tq.cuh"
namespace flashmoe::availability {
// A credit means "can accept an assignment", NOT "idle". Initial credits live
// exclusively in OS rQ, so device storage starts zero. Observe a non-interrupt
// assignment -> publish once -> scheduler consumes once. Never publish at end.
__device__ __forceinline__ void publish(unsigned* storage,unsigned pid) {
#if FLASHMOE_PROCESSOR_BITMAP
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> word{storage[pid/32]};
  word.fetch_or(1U<<(pid%32),cuda::memory_order_release);
#else
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> slot{storage[pid]};
#if defined(FLASHMOE_SELECTION_PROFILE) && FLASHMOE_SELECTION_PROFILE
  // Protect the profiler's non-atomic assigned timestamp read before credit
  // publication. This extra ordering is absent from production baseline builds.
  slot.store(flashmoe::ready,cuda::memory_order_release);
#else
  slot.store(flashmoe::ready,cuda::memory_order_relaxed);
#endif
#endif
}
// Shutdown clears just the target bit; publications to neighbors cannot be lost.
__device__ __forceinline__ bool claim_one(unsigned* storage,unsigned pid) {
#if FLASHMOE_PROCESSOR_BITMAP
  const unsigned bit=1U<<(pid%32);
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> word{storage[pid/32]};
  return (word.fetch_and(~bit,cuda::memory_order_acquire)&bit)!=0;
#else
#if defined(FLASHMOE_SELECTION_PROFILE) && FLASHMOE_SELECTION_PROFILE
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> slot{storage[pid]};
  return slot.exchange(flashmoe::observed,cuda::memory_order_acquire)==flashmoe::ready;
#else
  return atomicExch(storage+pid,flashmoe::observed)==flashmoe::ready;
#endif
#endif
}
#if FLASHMOE_PROCESSOR_BITMAP
// Atomic RMW order: OR before exchange is returned; OR after stays for next sweep.
__device__ __forceinline__ unsigned claim_word(unsigned* storage,unsigned index) {
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> word{storage[index]};
  return word.exchange(0U,cuda::memory_order_acquire);
}
#endif
}
