// Low-volume aggregate profiling, independently compile-time and runtime opt-in.
#pragma once
#ifndef FLASHMOE_SELECTION_PROFILE
#define FLASHMOE_SELECTION_PROFILE 0
#endif
#if FLASHMOE_SELECTION_PROFILE
#include <cuda_runtime.h>
namespace flashmoe::selection_profile {
using U64=unsigned long long;
struct Counters { U64 selection_ns=0,checks=0,hits=0,assignments=0,wait_ns=0,task_ns=0,tasks=0,last_end=0,assignment_sum_ns=0,assignment_max_ns=0; };
struct Buffer { Counters* counters; U64* assigned; unsigned os_block; };
inline __device__ Buffer active{};
__device__ __forceinline__ U64 now(){U64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
__device__ __forceinline__ Counters& state(){return active.counters[blockIdx.x==active.os_block?active.os_block+threadIdx.x:blockIdx.x];}
struct Scan {
  U64 begin=0,checks=0,hits=0;
  __device__ Scan(){if(active.counters)begin=now();}
  __device__ void check(unsigned value){if(active.counters){++checks;hits+=(value!=0);}}
  __device__ ~Scan(){if(active.counters){auto& s=state();s.selection_ns+=now()-begin;s.checks+=checks;s.hits+=hits;}}
};
__device__ __forceinline__ void assigning(unsigned pid){if(active.counters){active.assigned[pid]=now();++state().assignments;}}
__device__ __forceinline__ void observed(){if(active.counters){auto delay=now()-active.assigned[blockIdx.x];auto& s=state();s.assignment_sum_ns+=delay;if(delay>s.assignment_max_ns)s.assignment_max_ns=delay;}}
}
#define LP_SCAN(name) flashmoe::selection_profile::Scan name
#define LP_CHECK(name,v) name.check(v)
#define LP_ASSIGN(pid) flashmoe::selection_profile::assigning(pid)
#define LP_OBSERVE() flashmoe::selection_profile::observed()
#define LP_CURRENT() flashmoe::selection_profile::U64 lp_wait=0,lp_task=0
#define LP_WAIT_START() do{if(!threadIdx.x && flashmoe::selection_profile::active.counters)lp_wait=flashmoe::selection_profile::now();}while(0)
#define LP_WAIT_END() do{if(flashmoe::selection_profile::active.counters)flashmoe::selection_profile::state().wait_ns+=flashmoe::selection_profile::now()-lp_wait;}while(0)
#define LP_TASK_START() do{if(!threadIdx.x && flashmoe::selection_profile::active.counters)lp_task=flashmoe::selection_profile::now();}while(0)
#define LP_TASK_END() do{if(!threadIdx.x && flashmoe::selection_profile::active.counters){auto t=flashmoe::selection_profile::now();auto& s=flashmoe::selection_profile::state();s.task_ns+=t-lp_task;++s.tasks;s.last_end=t;}}while(0)
#else
#define LP_SCAN(name)
#define LP_CHECK(name,v) ((void)0)
#define LP_ASSIGN(pid) ((void)0)
#define LP_OBSERVE() ((void)0)
#define LP_CURRENT()
#define LP_WAIT_START() ((void)0)
#define LP_WAIT_END() ((void)0)
#define LP_TASK_START() ((void)0)
#define LP_TASK_END() ((void)0)
#endif
