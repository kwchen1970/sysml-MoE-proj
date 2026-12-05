// Team 36 scheduler experiments. Header-only consumers default to the original policy.
#pragma once

#ifndef FLASHMOE_SCHED_SKIP_TAIL
#define FLASHMOE_SCHED_SKIP_TAIL 0
#endif
#ifndef FLASHMOE_SCHED_EMPTY_VOTE
#define FLASHMOE_SCHED_EMPTY_VOTE 0
#endif
#ifndef FLASHMOE_SCHED_GUARDED_POLL
#define FLASHMOE_SCHED_GUARDED_POLL 0
#endif
#ifndef FLASHMOE_SCHED_PROFILE
#define FLASHMOE_SCHED_PROFILE 0
#endif

#ifndef FLASHMOE_AFFINITY_TRIAL
#define FLASHMOE_AFFINITY_TRIAL 0
#endif
#if FLASHMOE_SCHED_EMPTY_VOTE || FLASHMOE_SCHED_GUARDED_POLL
#error "Old vote/poll switches do not target the affinity scheduler"
#endif
namespace flashmoe::scheduler {
struct Counters {
#if FLASHMOE_SCHED_PROFILE
  // Export lane 0 for warp events and clocks. Sum lane-local memory operations.
  unsigned long long sweeps, passes, taskScans, refills, assigned;
  unsigned long long probes, exchanges, claims, headLoads;
  unsigned long long cycles, refillCycles, histCycles, selectCycles, emptyCalls, emptyWindows;
#endif
};
#if FLASHMOE_SCHED_PROFILE
// One OS warp per device in the benchmark. Each lane overwrites its slot at exit.
inline __device__ Counters lastCounters[32];
#define FLASHMOE_SCHED_COUNT(statement) do { statement; } while (false)
#else
#define FLASHMOE_SCHED_COUNT(statement) ((void)0)
#endif
}
