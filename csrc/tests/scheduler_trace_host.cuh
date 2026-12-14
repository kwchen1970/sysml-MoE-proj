// Host lifecycle for optional causal recorder; rank-local files, no hidden jobs.
#pragma once
#include "../include/flashmoe/infra/scheduler_trace.cuh"
#if FLASHMOE_SCHED_TRACE
#include <mpi.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace flashmoe::causal {
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
class Capture {
  Buffer buffer{};
  int rank,world,experts,k;
  std::string prefix;
  float before=0,on=0,after=0;
  double on_error=0;
public:
  Capture(unsigned blocks,unsigned threads,const void* tasks,int r,int w,int e,int topk):
    rank(r),world(w),experts(e),k(topk) {
    const char* p=std::getenv("FLASHMOE_CAUSAL_PREFIX");if(!p)return;
    prefix=p;if(prefix.empty())throw std::runtime_error("Empty causal output prefix");
    auto parent=std::filesystem::path(prefix).parent_path();
    if(!parent.empty())std::filesystem::create_directories(parent);
    buffer.capacity=4096;
    if(const char* cap=std::getenv("FLASHMOE_CAUSAL_CAPACITY")){
      char* end=nullptr;auto v=std::strtoul(cap,&end,10);
      if(!*cap||*end||v<128||v>65536)throw std::runtime_error("Causal capacity must be 128..65536 per writer");
      buffer.capacity=static_cast<unsigned>(v);
    }
    buffer.os_block=blocks-1;buffer.writers=blocks-1+threads;
    buffer.task_base=reinterpret_cast<U64>(tasks);
    try {
      check(cudaMalloc(reinterpret_cast<void**>(&buffer.events),sizeof(Event)*buffer.writers*buffer.capacity));
      check(cudaMalloc(reinterpret_cast<void**>(&buffer.states),sizeof(State)*buffer.writers));
      check(cudaMemset(buffer.states,0,sizeof(State)*buffer.writers));
    }catch(...){cudaFree(buffer.events);cudaFree(buffer.states);throw;}
  }
  bool requested()const{return buffer.states!=nullptr;}
  Capture(const Capture&)=delete;
  ~Capture(){
    if(buffer.states){Buffer off{};cudaMemcpyToSymbol(active,&off,sizeof(off));cudaFree(buffer.states);cudaFree(buffer.events);}
  }
  template<class Launch,class Verify> void probe(Launch launch,cudaStream_t stream,Verify verify){
    if(!requested())return;
    cudaEvent_t begin,end;check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    auto run=[&](){
      MPI_Barrier(MPI_COMM_WORLD);
      check(cudaEventRecord(begin,stream));launch();
      check(cudaEventRecord(end,stream));check(cudaEventSynchronize(end));
      float ms=0;check(cudaEventElapsedTime(&ms,begin,end));return ms;
    };
    before=run(); // same compiled code and weights, runtime recording OFF
    check(cudaMemset(buffer.states,0,sizeof(State)*buffer.writers));
    check(cudaMemcpyToSymbol(active,&buffer,sizeof(buffer)));
    on=run();
    on_error=verify(); // verify the actively recorded output before another launch overwrites it
    Buffer off{};check(cudaMemcpyToSymbol(active,&off,sizeof(off)));
    after=run();
    check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
  }
  void export_csv(double mismatch_before,double mismatch_after){
    if(!requested())return;
    const auto path=prefix+".rank"+std::to_string(rank);
    for(const char* suffix:{".events.csv",".counters.csv",".probe.csv"})
      if(std::filesystem::exists(path+suffix))throw std::runtime_error("Refusing to overwrite "+path+suffix);
    std::vector<State> states(buffer.writers);
    check(cudaMemcpy(states.data(),buffer.states,sizeof(State)*buffer.writers,cudaMemcpyDeviceToHost));
    std::ofstream events(path+".events.csv"),counters(path+".counters.csv"),probe(path+".probe.csv");
    if(!events||!counters||!probe)throw std::runtime_error("Cannot open causal outputs");
    events<<"rank,ngpu,E,k,writer,kind,begin_ns,end_ns,task_key,count,stride,block,thread,sm,target,task_type,peer,off_node,expert,tile,row_start\n";
    counters<<"rank,ngpu,E,k,writer,block,thread,category,checks,successes,scan_lane_ns,dropped\n";
    const char* names[]={"publish","discover","assign","observe","task_start","task_end","wait_begin",
      "processor_end","actor_begin","actor_end","task_scan","processor_scan","dependency_observed","wait_end"};
    unsigned dropped=0;
    for(unsigned w=0;w<buffer.writers;++w){
      const auto& s=states[w];dropped+=s.dropped;
      unsigned block=w<buffer.os_block?w:buffer.os_block;
      unsigned thread=w<buffer.os_block?0:w-buffer.os_block;
      for(unsigned c=0;c<2;++c)
        counters<<rank<<','<<world<<','<<experts<<','<<k<<','<<w<<','<<block<<','<<thread<<','<<c<<','
                <<s.checks[c]<<','<<s.successes[c]<<','<<s.scan_ns[c]<<','<<s.dropped<<'\n';
      std::vector<Event> data(s.count);
      if(s.count)check(cudaMemcpy(data.data(),buffer.events+static_cast<size_t>(w)*buffer.capacity,
                                  s.count*sizeof(Event),cudaMemcpyDeviceToHost));
      for(const auto& e:data){
        if(e.kind>WaitEnd)throw std::runtime_error("Invalid causal event kind");
        events<<rank<<','<<world<<','<<experts<<','<<k<<','<<w<<','<<names[e.kind]<<','<<e.begin<<','<<e.end<<','
              <<e.key<<','<<e.count<<','<<e.stride<<','<<e.block<<','<<e.thread<<','<<e.sm<<','
              <<e.target<<','<<e.type<<','<<e.peer<<','<<e.remote<<','<<e.expert<<','<<e.tile<<','<<e.row<<'\n';
      }
    }
    probe<<"rank,ngpu,E,k,off_before_ms,on_ms,off_after_ms,mismatch_before_pct,mismatch_after_pct,mismatch_on_pct,dropped\n";
    probe<<rank<<','<<world<<','<<experts<<','<<k<<','<<before<<','<<on<<','<<after<<','
         <<mismatch_before<<','<<mismatch_after<<','<<on_error<<','<<dropped<<'\n';
    events.flush();counters.flush();probe.flush();
    if(!events||!counters||!probe)throw std::runtime_error("Error writing causal outputs");
    if(dropped)throw std::runtime_error("Causal events dropped; increase capacity before interpretation");
  }
};
}
#endif
