// Optional single-GPU routing fixture. All file IO/copies are outside timing.
#pragma once
#include "bitmap_experiment_host.cuh"
#include "../include/flashmoe/infra/packed.cuh"
#include <array>
#include <algorithm>
#include <cmath>
#include <set>
namespace bitmap_experiment {
// Native little-endian fixed-width format v1: 17 u64 header fields, E i32
// raw counts, then E*roundEC TPS entries (u32 token + f32 probability).
// Unaccepted/padding entries are canonical zero; raw counts retain clipping.
inline bool replay_requested(){return std::getenv("FLASHMOE_ROUTING_REPLAY")!=nullptr;}
inline void routing_fixture(int* counts,flashmoe::TPS* slots,size_t S,size_t H,size_t I,size_t E,size_t k,size_t EC,size_t roundEC,size_t bM,int world,int rank,cudaStream_t stream,const char* capture_override=nullptr){
  const char* capture=capture_override?capture_override:std::getenv("FLASHMOE_ROUTING_CAPTURE");
  const char* replay=std::getenv("FLASHMOE_ROUTING_REPLAY");
  if(!capture&&!replay)return;
  if((capture&&replay)||world!=1||rank!=0||!std::getenv("FLASHMOE_SEED"))throw std::runtime_error("Routing fixture requires one GPU, explicit seed, and exactly one capture/replay path");
  if((capture&&!*capture)||(replay&&!*replay))throw std::runtime_error("Empty routing fixture path");
  static_assert(sizeof(int)==4&&sizeof(flashmoe::TPS)==8);
  const uint16_t endian=1;if(*reinterpret_cast<const uint8_t*>(&endian)!=1)throw std::runtime_error("Fixture requires little-endian host");
  const std::array<uint64_t,17> expected={0x315254454f4d4646ULL,1,S,H,I,E,k,EC,roundEC,bM,1,0,master_seed(),sizeof(flashmoe::TPS),2,800,0};
  static_assert(sizeof(expected)==17*sizeof(uint64_t));
  auto header=expected;std::vector<int> raw(E);std::vector<flashmoe::TPS> table(E*roundEC,flashmoe::TPS{0,0.f});
  check(cudaStreamSynchronize(stream));
  if(replay){
    std::ifstream f(replay,std::ios::binary);if(!f)throw std::runtime_error("Cannot open routing replay");
    f.read(reinterpret_cast<char*>(header.data()),sizeof(header));
    auto config_header=header;config_header[16]=0;
    if(!f||config_header!=expected)throw std::runtime_error("Routing replay configuration/seed/ABI mismatch");
    f.read(reinterpret_cast<char*>(raw.data()),E*sizeof(int));
    f.read(reinterpret_cast<char*>(table.data()),table.size()*sizeof(table[0]));
    if(!f||f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Truncated or oversized routing fixture");
  }else{
    check(cudaMemcpy(raw.data(),counts,E*sizeof(int),cudaMemcpyDeviceToHost));
    for(size_t e=0;e<E;++e){
      if(raw[e]<0||raw[e]>static_cast<int>(S))throw std::runtime_error("Invalid raw gate count");
      const size_t n=std::min(static_cast<size_t>(raw[e]),EC);
      check(cudaMemcpy(table.data()+e*roundEC,slots+e*roundEC,n*sizeof(table[0]),cudaMemcpyDeviceToHost));
    }
  }
  uint64_t hash=14695981039346656037ULL;auto hash_bytes=[&](const void* ptr,size_t n){auto* p=static_cast<const unsigned char*>(ptr);for(size_t i=0;i<n;++i){hash^=p[i];hash*=1099511628211ULL;}};
  uint64_t total_raw=0;std::vector<size_t> admitted_per_token(S,0);
  for(size_t e=0;e<E;++e){
    if(raw[e]<0||raw[e]>static_cast<int>(S))throw std::runtime_error("Invalid fixture count");
    total_raw+=raw[e];std::set<unsigned> seen;
    for(size_t j=0;j<roundEC;++j){const auto t=table[e*roundEC+j];
      if(j<std::min(static_cast<size_t>(raw[e]),EC)){
        if(t.tokenIdx>=S||!std::isfinite(t.probability)||t.probability<0||t.probability>1||!seen.insert(t.tokenIdx).second)throw std::runtime_error("Invalid/duplicate accepted routing entry");
        if(++admitted_per_token[t.tokenIdx]>k)throw std::runtime_error("Accepted token exceeds top-k");
      }else if(t.tokenIdx!=0||t.probability!=0)throw std::runtime_error("Noncanonical fixture padding");
    }
  }
  if(total_raw!=S*k)throw std::runtime_error("Raw routing counts do not conserve top-k assignments");
  hash_bytes(raw.data(),raw.size()*sizeof(int));hash_bytes(table.data(),table.size()*sizeof(table[0]));
  if(replay&&header[16]!=hash)throw std::runtime_error("Routing replay payload checksum mismatch");
  if(capture){
    header[16]=hash;
    std::filesystem::path path(capture);if(std::filesystem::exists(path)||std::filesystem::exists(path.string()+".json"))throw std::runtime_error("Refusing routing capture overwrite");
    if(!path.parent_path().empty())std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(header.data()),sizeof(header));f.write(reinterpret_cast<const char*>(raw.data()),raw.size()*sizeof(int));f.write(reinterpret_cast<const char*>(table.data()),table.size()*sizeof(table[0]));if(!f)throw std::runtime_error("Cannot write routing capture");
    std::ofstream m(path.string()+".json");m<<"{\"format\":1,\"payload_fnv1a64\":"<<hash<<",\"raw_counts\":[";
    for(size_t e=0;e<E;++e)m<<(e?",":"")<<raw[e];m<<"],\"accepted_counts\":[";
    for(size_t e=0;e<E;++e)m<<(e?",":"")<<std::min(static_cast<size_t>(raw[e]),EC);m<<"],\"expert_slot_offsets\":[";
    for(size_t e=0;e<=E;++e)m<<(e?",":"")<<e*roundEC;m<<"],\"timed_region_includes_replay\":false}";if(!m)throw std::runtime_error("Cannot write fixture manifest");
  }
  // Reinstall canonical fixture even for capture, so capture/replay see identical
  // padding and packed layout. No gate state is consulted after this point.
  check(cudaMemcpyAsync(counts,raw.data(),raw.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
  check(cudaMemcpyAsync(slots,table.data(),table.size()*sizeof(table[0]),cudaMemcpyHostToDevice,stream));check(cudaStreamSynchronize(stream));
  if(const char* prefix=std::getenv("FLASHMOE_VALIDATION_PREFIX")){
    std::ofstream f(std::string(prefix)+".rank0.replay.json");f<<"{\"mode\":\""<<(replay?"replay":"capture")<<"\",\"payload_fnv1a64\":"<<hash<<",\"seed\":"<<master_seed()<<",\"raw_assignment_count\":"<<total_raw<<",\"preparation_timed\":false}";if(!f)throw std::runtime_error("Cannot write replay audit");
  }
}
}
