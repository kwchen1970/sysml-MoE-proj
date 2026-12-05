// Host unit test: INT8 per-row scale roundtrip (mirrors flashmoe::wire host helpers).
// Build: c++ -O2 -std=c++17 wire_int8_roundtrip_test.cpp -o wire_int8_roundtrip_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static size_t payloadBytes(unsigned nRows, unsigned H) {
  const size_t raw = static_cast<size_t>(nRows) * H + static_cast<size_t>(nRows) * sizeof(float);
  return (raw + 15u) & ~static_cast<size_t>(15);
}

static void quantizeHost(const float* in, int8_t* outI8, float* outScales,
                         unsigned nRows, unsigned H) {
  for (unsigned r = 0; r < nRows; ++r) {
    float amax = 0.f;
    for (unsigned c = 0; c < H; ++c) amax = std::max(amax, std::fabs(in[r * H + c]));
    const float s = amax > 0.f ? (amax / 127.f) : 1.f;
    outScales[r] = s;
    for (unsigned c = 0; c < H; ++c) {
      int q = static_cast<int>(std::lround(in[r * H + c] / s));
      q = std::max(-127, std::min(127, q));
      outI8[r * H + c] = static_cast<int8_t>(q);
    }
  }
}

static void dequantHost(const int8_t* inI8, const float* scales, float* out,
                        unsigned nRows, unsigned H) {
  for (unsigned r = 0; r < nRows; ++r) {
    const float s = scales[r];
    for (unsigned c = 0; c < H; ++c)
      out[r * H + c] = static_cast<float>(inI8[r * H + c]) * s;
  }
}

int main() {
  constexpr unsigned nRows = 128;
  constexpr unsigned H = 2048;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> in(nRows * H), out(nRows * H);
  std::vector<int8_t> i8(nRows * H);
  std::vector<float> scales(nRows);
  for (auto& v : in) v = dist(rng);

  quantizeHost(in.data(), i8.data(), scales.data(), nRows, H);
  dequantHost(i8.data(), scales.data(), out.data(), nRows, H);

  double maxAbs = 0.0, sumAbs = 0.0;
  for (size_t i = 0; i < in.size(); ++i) {
    const double e = std::fabs(static_cast<double>(out[i] - in[i]));
    maxAbs = std::max(maxAbs, e);
    sumAbs += e;
  }
  const size_t bytesBf16 = static_cast<size_t>(nRows) * H * 2;
  const size_t bytesWire = payloadBytes(nRows, H);
  std::printf("rows=%u H=%u max_abs_err=%.6g mean_abs_err=%.6g\n",
              nRows, H, maxAbs, sumAbs / in.size());
  std::printf("bf16_bytes=%zu wire_bytes=%zu ratio=%.4f\n",
              bytesBf16, bytesWire, static_cast<double>(bytesWire) / bytesBf16);
  if (maxAbs > 0.02) {
    std::fprintf(stderr, "FAIL: max abs error too large\n");
    return 1;
  }
  if (bytesWire * 2 > bytesBf16 + nRows * 16) {
    std::fprintf(stderr, "FAIL: wire payload not ~0.5x bf16\n");
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
