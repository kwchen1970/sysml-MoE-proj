// Team-only opt-in experiment artifacts. All copies/IO occur outside timed work.
#pragma once
#include <cuda_runtime.h>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#include <cstdint>
#include <string>
#include <stdexcept>
#include "../include/flashmoe/infra/processor_availability.cuh"
#include "../include/flashmoe/infra/selection_profile.cuh"
namespace bitmap_experiment {
inline uint64_t master_seed(){
  const char* p=std::getenv("FLASHMOE_SEED");if(!p)return 0;
  uint64_t n;std::string s(p);auto r=std::from_chars(s.data(),s.data()+s.size(),n);
  if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("Invalid FLASHMOE_SEED");return n;
}
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline const char* variant(){return FLASHMOE_PROCESSOR_BITMAP?"bitmap":"baseline";}
class Artifacts {
  std::string prefix;
public:
  Artifacts(int rank,size_t S,size_t H,size_t E,size_t k,float rtol,float atol){
    if(const char* p=std::getenv("FLASHMOE_VALIDATION_PREFIX")){
      if(!*p||!std::getenv("FLASHMOE_SEED"))throw std::runtime_error("Validation requires nonempty prefix and explicit FLASHMOE_SEED");
      prefix=std::string(p)+".rank"+std::to_string(rank);
      auto dir=std::filesystem::path(prefix).parent_path();if(!dir.empty())std::filesystem::create_directories(dir);
      if(std::filesystem::exists(prefix+".metadata.json"))throw std::runtime_error("Refusing validation overwrite");
      std::ofstream f(prefix+".metadata.json");
      f<<"{\"variant\":\""<<variant()<<"\",\"seed\":"<<master_seed()<<",\"S\":"<<S<<",\"H\":"<<H<<",\"E\":"<<E<<",\"k\":"<<k<<",\"rtol\":"<<rtol<<",\"atol\":"<<atol<<",\"dtype\":\"bf16\"}";
      if(!f)throw std::runtime_error("Cannot write validation metadata");
    }
  }
  bool requested()const{return !prefix.empty();}
  void digest(const std::string& label,const void* ptr,size_t bytes,cudaStream_t stream){
    if(!requested()||!bytes)return;
    check(cudaStreamSynchronize(stream));
    std::vector<unsigned char> chunk(4*1024*1024);uint64_t hash=14695981039346656037ULL;
    for(size_t offset=0;offset<bytes;offset+=chunk.size()){
      size_t n=std::min(chunk.size(),bytes-offset);check(cudaMemcpy(chunk.data(),static_cast<const unsigned char*>(ptr)+offset,n,cudaMemcpyDeviceToHost));
      for(size_t j=0;j<n;++j){hash^=chunk[j];hash*=1099511628211ULL;}
    }
    std::ofstream f(prefix+".digests.csv",std::ios::app);f<<label<<','<<bytes<<','<<hash<<'\n';if(!f)throw std::runtime_error("Cannot write digests");
  }
  template<class T> void expert_snapshot(const std::string& stage,size_t expert,const T* ptr,size_t rows,size_t cols,cudaStream_t stream){
    if(!requested()||!std::getenv("FLASHMOE_EXPERT_SNAPSHOTS"))return;
    static_assert(sizeof(T)==2);check(cudaStreamSynchronize(stream));std::vector<T> data(rows*cols);
    check(cudaMemcpy(data.data(),ptr,data.size()*sizeof(T),cudaMemcpyDeviceToHost));
    const auto path=prefix+"."+stage+".expert"+std::to_string(expert)+".bf16";
    if(std::filesystem::exists(path))throw std::runtime_error("Refusing expert snapshot overwrite");
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));if(!f)throw std::runtime_error("Cannot write expert snapshot");
  }
  void float_snapshot(const std::string& label,const float* ptr,size_t count,cudaStream_t stream){
    if(!requested())return;check(cudaStreamSynchronize(stream));std::vector<float> data(count);
    check(cudaMemcpy(data.data(),ptr,count*sizeof(float),cudaMemcpyDeviceToHost));
    const auto path=prefix+"."+label+".f32";
    if(std::filesystem::exists(path))throw std::runtime_error("Refusing FP32 snapshot overwrite");
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(data.data()),count*sizeof(float));if(!f)throw std::runtime_error("Cannot write FP32 snapshot");
  }
  template<class T> void snapshot(const std::string& stage,const T* actual,const T* reference,size_t count,cudaStream_t stream){
    if(!requested())return;static_assert(sizeof(T)==2,"Snapshot format is raw BF16");
    check(cudaStreamSynchronize(stream));std::vector<T> data(count);
    auto dump=[&](const std::string& label,const T* ptr){
      const auto path=prefix+"."+label+".bf16";
      if(std::filesystem::exists(path))throw std::runtime_error("Refusing snapshot overwrite");
      check(cudaMemcpy(data.data(),ptr,count*sizeof(T),cudaMemcpyDeviceToHost));
      std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(data.data()),count*sizeof(T));if(!f)throw std::runtime_error("Cannot write snapshot");
    };
    dump(stage,actual);if(stage=="initial")dump("reference",reference);
  }
};
#if FLASHMOE_SELECTION_PROFILE
class Profile {
  flashmoe::selection_profile::Buffer buf{};
  std::string prefix;
  float before=0,on=0,after=0;
  unsigned writers;
public:
  Profile(unsigned blocks,unsigned threads,int rank):writers(blocks-1+threads){
    const char* p=std::getenv("FLASHMOE_SELECTION_PREFIX");if(!p)return;
    prefix=std::string(p)+".rank"+std::to_string(rank);
    auto dir=std::filesystem::path(prefix).parent_path();if(!dir.empty())std::filesystem::create_directories(dir);
    buf.os_block=blocks-1;
    try{
      check(cudaMalloc(reinterpret_cast<void**>(&buf.counters),writers*sizeof(flashmoe::selection_profile::Counters)));
      check(cudaMalloc(reinterpret_cast<void**>(&buf.assigned),(blocks-1)*sizeof(unsigned long long)));
    }catch(...){cudaFree(buf.counters);cudaFree(buf.assigned);throw;}
  }
  ~Profile(){if(buf.counters){flashmoe::selection_profile::Buffer off{};cudaMemcpyToSymbol(flashmoe::selection_profile::active,&off,sizeof(off));cudaFree(buf.assigned);cudaFree(buf.counters);}}
  template<class Launch,class Verify> void probe(Launch launch,Verify verify,cudaStream_t stream){
    if(!buf.counters)return;
    cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    auto run=[&](){check(cudaEventRecord(a,stream));launch();check(cudaEventRecord(b,stream));check(cudaEventSynchronize(b));float ms;check(cudaEventElapsedTime(&ms,a,b));return ms;};
    before=run();verify("off_before");
    check(cudaMemset(buf.counters,0,writers*sizeof(flashmoe::selection_profile::Counters)));
    check(cudaMemset(buf.assigned,0,buf.os_block*sizeof(unsigned long long)));
    check(cudaMemcpyToSymbol(flashmoe::selection_profile::active,&buf,sizeof(buf)));
    on=run();flashmoe::selection_profile::Buffer off{};check(cudaMemcpyToSymbol(flashmoe::selection_profile::active,&off,sizeof(off)));verify("on");
    after=run();verify("off_after");check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    std::vector<flashmoe::selection_profile::Counters> data(writers);check(cudaMemcpy(data.data(),buf.counters,writers*sizeof(data[0]),cudaMemcpyDeviceToHost));
    if(std::filesystem::exists(prefix+".counters.csv"))throw std::runtime_error("Refusing profile overwrite");
    std::ofstream f(prefix+".counters.csv");
    f<<"writer,role,selection_ns,checks,hits,assignments,wait_ns,task_ns,tasks,last_end,assignment_sum_ns,assignment_max_ns\n";
    for(unsigned i=0;i<writers;++i){auto& s=data[i];f<<i<<','<<(i<buf.os_block?"processor":"os")<<','<<s.selection_ns<<','<<s.checks<<','<<s.hits<<','<<s.assignments<<','<<s.wait_ns<<','<<s.task_ns<<','<<s.tasks<<','<<s.last_end<<','<<s.assignment_sum_ns<<','<<s.assignment_max_ns<<'\n';}
    std::ofstream t(prefix+".probe.csv");t<<"off_before_ms,on_ms,off_after_ms\n"<<before<<','<<on<<','<<after<<'\n';if(!f||!t)throw std::runtime_error("Cannot write profile");
  }
};
#endif
}
