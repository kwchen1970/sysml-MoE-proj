// Optional host-side audit of synthetic routing. No computation/scheduling changes.
#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flashmoe_occupancy {
inline void checked(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
inline std::string identifier(const char* key, const char* fallback) {
  const char* value=std::getenv(key);
  std::string result=value ? value : fallback;
  if (result.empty() || result.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.:") != std::string::npos)
    throw std::runtime_error(std::string("Invalid occupancy identifier: ")+key);
  return result;
}
// expertCounts is generated once by gate and read-only during MoE repetitions.
// Counts are source-rank/global-expert pairs, NOT already destination-aggregated.
inline void export_counts(const int* device_counts, int rank, int world,
                          size_t S, size_t H, size_t I, size_t E, size_t k,
                          size_t EC, int bM, int bN0, int bN1, cudaStream_t stream) {
  const char* prefix=std::getenv("FLASHMOE_OCCUPANCY_PREFIX");
  if (!prefix) return;
  if (!*prefix) throw std::runtime_error("Empty FLASHMOE_OCCUPANCY_PREFIX");
  std::vector<int> counts(E);
  checked(cudaMemcpyAsync(counts.data(),device_counts,E*sizeof(int),cudaMemcpyDeviceToHost,stream));
  checked(cudaStreamSynchronize(stream));
  const auto path=std::string(prefix)+".rank"+std::to_string(rank)+".csv";
  if (std::filesystem::exists(path)) throw std::runtime_error("Refusing to overwrite "+path);
  const auto parent=std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Cannot open "+path);
  out << "run_id,invocation,ngpu,source_rank,S,H,I,E,k,EC,bM,bN0,bN1,expert_id,raw_assignments\n";
  const auto run=identifier("FLASHMOE_OCCUPANCY_RUN_ID","capture");
  const auto invocation=identifier("FLASHMOE_OCCUPANCY_INVOCATION","0");
  for (size_t e=0;e<E;++e) {
    if (counts[e]<0) throw std::runtime_error("Negative expert count");
    out << run << ',' << invocation << ',' << world << ',' << rank << ','
        << S << ',' << H << ',' << I << ',' << E << ',' << k << ','
        << EC << ',' << bM << ',' << bN0 << ',' << bN1 << ',' << e << ',' << counts[e] << '\n';
  }
  out.flush();
  if (!out) throw std::runtime_error("Error writing "+path);
  std::fprintf(stderr,"[FlashMoE rank=%d] routing-count audit exported: %s\n",rank,path.c_str());
}
}
