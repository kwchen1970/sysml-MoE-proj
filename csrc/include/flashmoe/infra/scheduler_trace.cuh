// Optional semantic recorder, inspired by Mirage/SM Profiler writer-local buffers.
// Fresh implementation; does not import either runtime. See project/experiments/scheduler_profiling.
#pragma once
#ifndef FLASHMOE_SCHED_TRACE
#define FLASHMOE_SCHED_TRACE 0
#endif
#if FLASHMOE_SCHED_TRACE
#include <cuda_runtime.h>
#include <cstdint>
namespace flashmoe::causal {
using U64=unsigned long long;
enum Kind : unsigned { Publish, Discover, Assign, Observe, TaskStart, TaskEnd, WaitBegin,
                       ProcessorEnd, ActorBegin, ActorEnd, TaskScan, ProcessorScan, DependencyObserved, WaitEnd };
struct Event {
  U64 begin,end,key;
  unsigned kind,block,thread,sm,count,stride;
  int target,type,peer,remote,expert,tile,row;
};
struct State {
  unsigned count,dropped;
  U64 last_sample[2],scan_ns[2],checks[2],successes[2];
};
struct Buffer { Event* events; State* states; U64 task_base; unsigned capacity,os_block,writers; };
inline __device__ Buffer active{};
__device__ __forceinline__ U64 now() {
  U64 t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");return t;
}
__device__ __forceinline__ unsigned writer() {
  return blockIdx.x==active.os_block ? active.os_block+threadIdx.x : blockIdx.x;
}
__device__ __forceinline__ U64 key(const void* pointer) {
  return (reinterpret_cast<U64>(pointer)-active.task_base)/64ULL;
}
__device__ __forceinline__ void record(unsigned kind,U64 begin,U64 end,U64 task=0,
                                      unsigned count=1,unsigned stride=1,int target=-1,
                                      int type=-1,int peer=-1,int remote=-1,int expert=-1,int tile=-1,int row=-1) {
  if (!active.states) return;
  if(end<begin){auto swap=begin;begin=end;end=swap;}
  const unsigned w=writer();
  if (w>=active.writers) return;
  auto& s=active.states[w];
  if(s.count>=active.capacity){++s.dropped;return;}
  unsigned sm;asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  active.events[static_cast<size_t>(w)*active.capacity+s.count++]=
    Event{begin,end,task,kind,blockIdx.x,threadIdx.x,sm,count,stride,target,type,peer,remote,expert,tile,row};
}
struct Scan {
  unsigned category; U64 start=0,checks=0,hits=0;
  __device__ __forceinline__ explicit Scan(unsigned c):category(c) {
    if(active.states)start=now();
  }
  __device__ __forceinline__ void check(unsigned value){if(active.states){++checks;hits+=(value!=0);}}
  __device__ __forceinline__ ~Scan(){
    if(!active.states)return;
    const auto end=now();auto& s=active.states[writer()];
    s.scan_ns[category]+=end-start;s.checks[category]+=checks;s.successes[category]+=hits;
    // All checks counted; unsuccessful interval samples rate-limited per writer.
    if(hits || end-s.last_sample[category]>=10000ULL){
      record(category?ProcessorScan:TaskScan,start,end,0,
             static_cast<unsigned>(checks),static_cast<unsigned>(hits));
      s.last_sample[category]=end;
    }
  }
};
}
#define CS_NOW() flashmoe::causal::now()
#define CS_SCAN(name,category) flashmoe::causal::Scan name(category)
#define CS_CHECK(name,value) name.check(value)
#define CS_EVENT(...) flashmoe::causal::record(__VA_ARGS__)
#define CS_KEY(pointer) flashmoe::causal::key(pointer)
#define CS_PROC(...) do { if (!threadIdx.x) { CS_EVENT(__VA_ARGS__); } } while(0)
#define CS_ACTOR(kind) do { if(threadIdx.x%32==0) { auto cs_t=CS_NOW(); CS_EVENT(kind,cs_t,cs_t); } } while(0)
#define CS_DISCOVER(task,count,stride) do { if (count) { auto cs_d=CS_NOW(); CS_EVENT(flashmoe::causal::Discover,cs_d,cs_d,task,count,stride); } } while(0)
#define CS_PUBLISH(begin,ptr,count,stride,type,peer,remote) CS_EVENT(flashmoe::causal::Publish,begin,CS_NOW(),CS_KEY(ptr),count,stride,-1,type,peer,remote)
#define CS_CURRENT() flashmoe::causal::U64 cs_current_key=0
#define CS_OBSERVE(qidx) do { cs_current_key=(qidx); auto cs_t=CS_NOW(); CS_EVENT(flashmoe::causal::Observe,cs_t,cs_t,cs_current_key,1,1,blockIdx.x); } while(0)
#else
#define CS_NOW() 0ULL
#define CS_SCAN(name,category)
#define CS_CHECK(name,value) ((void)0)
#define CS_EVENT(...) ((void)0)
#define CS_KEY(pointer) 0ULL
#define CS_PROC(...) ((void)0)
#define CS_ACTOR(kind) ((void)0)
#define CS_DISCOVER(...) ((void)0)
#define CS_PUBLISH(...) ((void)0)
#define CS_CURRENT()
#define CS_OBSERVE(qidx) ((void)0)
#endif
