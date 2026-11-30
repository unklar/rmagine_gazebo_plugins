#include "rmagine_gazebo_plugins/gz/sensor_noise.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace rmagine_gazebo_plugins;

namespace
{

constexpr size_t kRanges = 512 * 128;
constexpr size_t kIterations = 2000;

double Bench(CpuNoiseChain &chain, const std::vector<float> &base)
{
  std::vector<float> ranges = base;

  // Warm up, including lazy table construction. Reset to fresh ranges every
  // time so uniform_dust sees the same distance distribution as a real scan.
  for(size_t i = 0; i < 50; ++i)
  {
    ranges = base;
    chain.apply(ranges.data(), ranges.size());
  }

  double total_ms = 0.0;
  for(size_t i = 0; i < kIterations; ++i)
  {
    ranges = base;
    const auto start = std::chrono::steady_clock::now();
    chain.apply(ranges.data(), ranges.size());
    const auto stop = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(stop - start).count();
  }
  return total_ms / static_cast<double>(kIterations);
}

void FillRanges(std::vector<float> &ranges)
{
  ranges.resize(kRanges);
  for(size_t i = 0; i < ranges.size(); ++i)
  {
    ranges[i] = 0.3f + static_cast<float>(i % 10000) * 0.012f;
  }
}

}  // namespace

int main()
{
  std::vector<float> ranges;
  FillRanges(ranges);

  CpuNoiseChain empty;
  std::printf("empty        %8.4f ms/scan\n", Bench(empty, ranges));

  CpuNoiseChain gaussian({MakeGaussianNoise(0.0f, 0.01f)});
  std::printf("gaussian     %8.4f ms/scan\n", Bench(gaussian, ranges));

  CpuNoiseChain rel_gaussian({MakeRelGaussianNoise(0.0f, 0.01f, 1.0f)});
  std::printf("rel_gaussian %8.4f ms/scan\n", Bench(rel_gaussian, ranges));

  CpuNoiseChain dust({MakeUniformDustNoise(0.01f, 0.5f)});
  std::printf("uniform_dust %8.4f ms/scan\n", Bench(dust, ranges));

  return 0;
}
