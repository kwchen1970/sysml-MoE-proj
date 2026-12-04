// Host exporter for the optional team project recorder.
#pragma once
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include "../include/flashmoe/infra/project_trace.cuh"
#if FLASHMOE_PROJECT_TRACE
namespace flashmoe::project_trace {
inline void checked(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// Strict token strings keep exported CSV fields safe without escaping.
inline std::string token(const char* name, const char* fallback) {
  const auto* value = std::getenv(name);
  std::string s = value ? value : fallback;
  if (s.empty() || s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.:") != std::string::npos)
    throw std::runtime_error(std::string("Invalid trace identifier: ") + name);
  return s;
}
inline unsigned env_uint(const char* name, unsigned fallback, unsigned lo, unsigned hi) {
  const char* v = std::getenv(name);
  if (!v) return fallback;
  char* end = nullptr;
  const auto value = std::strtoul(v, &end, 10);
  if (!*v || *end || value < lo || value > hi)
    throw std::runtime_error(std::string(name) + " out of range");
  return static_cast<unsigned>(value);
}
inline Stamp realtime_ns() {
  timespec ts{};
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<Stamp>(ts.tv_sec) * 1000000000ULL + static_cast<Stamp>(ts.tv_nsec);
}
__global__ void read_globaltimer(Stamp* out) { *out = now(); }
class Capture {
  Buffer buffer{};
  unsigned blocks;
  int rank, world, experts;
  unsigned markCount = 0;
  Stamp* calib = nullptr;
  std::string prefix;
public:
  Capture(unsigned n, int rank_, int world_, int experts_, unsigned nLx = 0, unsigned ecTilesM = 0,
          unsigned tilesN1 = 0) : blocks(n), rank(rank_), world(world_), experts(experts_) {
    const char* path = std::getenv("FLASHMOE_TRACE_PREFIX");
    if (!path) return;
    prefix = path;
    if (prefix.empty()) throw std::runtime_error("FLASHMOE_TRACE_PREFIX must not be empty");
    const auto parent = std::filesystem::path(prefix).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    buffer.capacity = env_uint("FLASHMOE_TRACE_CAPACITY", 2048, 16, 1048576);
    const unsigned sizes[markKinds] = {
      static_cast<unsigned>(world) * nLx,
      static_cast<unsigned>(experts) * ecTilesM * tilesN1,
      static_cast<unsigned>(experts),
      static_cast<unsigned>(world) * nLx * ecTilesM,
    };
    buffer.markOffset[0] = 0;
    for (unsigned k = 0; k < markKinds; ++k) buffer.markOffset[k + 1] = buffer.markOffset[k] + sizes[k];
    markCount = buffer.markOffset[markKinds];
    // Complete setup before enabling recorder; no captured graph is involved.
    try {
      checked(cudaMalloc(reinterpret_cast<void**>(&buffer.events), sizeof(Event) * blocks * buffer.capacity));
      checked(cudaMalloc(reinterpret_cast<void**>(&buffer.lanes), sizeof(Lane) * blocks));
      checked(cudaMemset(buffer.lanes, 0, sizeof(Lane) * blocks));
      if (markCount) checked(cudaMalloc(reinterpret_cast<void**>(&buffer.marks), sizeof(Stamp) * markCount));
      checked(cudaMalloc(reinterpret_cast<void**>(&calib), sizeof(Stamp)));
      // Allocated before warmup; recording remains disabled until start().
    } catch (...) {
      cudaFree(buffer.lanes); cudaFree(buffer.events); cudaFree(buffer.marks); cudaFree(calib);
      throw;
    }
  }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  ~Capture() {
    if (buffer.lanes) {
      const Buffer off{};
      cudaMemcpyToSymbol(active, &off, sizeof(off));
      cudaFree(buffer.lanes); cudaFree(buffer.events); cudaFree(buffer.marks); cudaFree(calib);
    }
  }
  bool requested() const { return buffer.lanes != nullptr; }
  // Traced launches after the timed loop (FLASHMOE_TRACE_ITERS, default 3).
  unsigned iterations() const { return env_uint("FLASHMOE_TRACE_ITERS", 3, 1, 64); }
  void start(cudaStream_t stream) {
    if (!buffer.lanes) return;
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemset(buffer.lanes, 0, sizeof(Lane) * blocks));
    if (markCount) checked(cudaMemset(buffer.marks, 0, sizeof(Stamp) * markCount));
    checked(cudaMemcpyToSymbol(active, &buffer, sizeof(buffer)));
  }
  // Host CLOCK_REALTIME bracket around a device %globaltimer read, for cross-rank alignment.
  void calibrate(std::ostream& out, unsigned iter) {
    Stamp gt = 0;
    const auto h0 = realtime_ns();
    read_globaltimer<<<1, 1>>>(calib);
    checked(cudaMemcpy(&gt, calib, sizeof(gt), cudaMemcpyDeviceToHost));
    const auto h1 = realtime_ns();
    out << "calib," << iter << ',' << h0 << ',' << gt << ',' << h1 << '\n';
  }
  void export_csv(cudaStream_t stream, unsigned iter = 0, float iter_ms = 0.f) {
    if (!buffer.lanes) return;
    checked(cudaStreamSynchronize(stream));
    const Buffer off{};
    checked(cudaMemcpyToSymbol(active, &off, sizeof(off)));
    std::vector<Lane> lanes(blocks);
    checked(cudaMemcpy(lanes.data(), buffer.lanes, sizeof(Lane) * blocks, cudaMemcpyDeviceToHost));
    const auto run = token("FLASHMOE_TRACE_RUN_ID", "capture");
    const auto invocation = token("FLASHMOE_TRACE_INVOCATION", "0");
    const auto base = prefix + ".rank" + std::to_string(rank) + ".iter" + std::to_string(iter);
    const auto filename = base + ".csv";
    if (std::filesystem::exists(filename)) throw std::runtime_error("Refusing to overwrite trace " + filename);
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open trace " + filename);
    out << "run_id,invocation,ngpu,E,rank,block_id,sm_id,role,state,start_ns,end_ns,window_start_ns,window_end_ns,dropped_events,task_type,tile_id\n";
    const char* states[] = {"other", "wait", "task", "dispatch", "os_setup", "os_sched", "os_drain"};
    unsigned overflow = 0;
    for (unsigned b = 0; b < blocks; ++b) {
      const auto& lane = lanes[b];
      if (!lane.end || !lane.count) throw std::runtime_error("Missing block trace");
      overflow += lane.dropped;
      std::vector<Event> events(lane.count);
      checked(cudaMemcpy(events.data(), buffer.events + static_cast<size_t>(b) * buffer.capacity,
                         events.size() * sizeof(Event), cudaMemcpyDeviceToHost));
      for (const auto& e : events) {
        out << run << ',' << invocation << ',' << world << ',' << experts << ',' << rank << ',' << b << ',' << lane.sm << ','
            << (b + 1 == blocks ? "os" : "processor") << ',' << states[e.state] << ','
            << e.begin << ',' << e.end << ',' << lane.begin << ',' << lane.end << ',' << lane.dropped << ','
            << e.task_type << ',' << e.tile << '\n';
      }
    }
    out.flush();
    if (!out) throw std::runtime_error("Error writing trace " + filename);
    std::ofstream marks(base + ".marks.csv");
    if (!marks) throw std::runtime_error("Cannot open marks for " + base);
    marks << "kind,index,stamp_ns\n";
    marks << "iter_ms," << iter << ',' << iter_ms << '\n';
    calibrate(marks, iter);
    if (markCount) {
      std::vector<Stamp> m(markCount);
      checked(cudaMemcpy(m.data(), buffer.marks, sizeof(Stamp) * markCount, cudaMemcpyDeviceToHost));
      const char* kinds[] = {"arrival1", "arrival2", "dispatch_issue", "combine_put"};
      for (unsigned k = 0; k < markKinds; ++k)
        for (unsigned i = buffer.markOffset[k]; i < buffer.markOffset[k + 1]; ++i)
          if (m[i]) marks << kinds[k] << ',' << (i - buffer.markOffset[k]) << ',' << m[i] << '\n';
    }
    marks.flush();
    std::cerr << "Device trace: " << filename << "; dropped intervals=" << overflow << '\n';
    if (overflow) throw std::runtime_error("Trace buffer overflow; increase FLASHMOE_TRACE_CAPACITY");
  }
};
}
#endif
