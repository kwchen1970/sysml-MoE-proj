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

namespace flashmoe::scheduler {
struct Counters {
#if FLASHMOE_SCHED_PROFILE
  // First five are warp-uniform (export lane 0). Last three are lane-local (sum).
  unsigned long long sweeps, passes, taskScans, refills, assigned;
  unsigned long long probes, exchanges, claims;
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
