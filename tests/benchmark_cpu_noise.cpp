#include "rmagine_gazebo_plugins/gz/sensor_noise.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace rmagine_gazebo_plugins;

namespace
{

constexpr size_t kRanges = 512 * 128;
constexpr size_t kIterations = 2000;

double Bench(CpuNoiseChain &chain, std::vector<float> &ranges)
{
  // Warm up, including lazy table construction.
  for(size_t i = 0; i < 50; ++i)
  {
    chain.apply(ranges.data(), ranges.size());
  }

  const auto start = std::chrono::steady_clock::now();
  for(size_t i = 0; i < kIterations; ++i)
  {
    chain.apply(ranges.data(), ranges.size());
  }
  const auto stop = std::chrono::steady_clock::now();

  const double seconds =
    std::chrono::duration<double>(stop - start).count();
  return seconds * 1000.0 / static_cast<double>(kIterations);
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
