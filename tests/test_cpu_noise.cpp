#include "rmagine_gazebo_plugins/gz/sensor_noise.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rmagine_gazebo_plugins;

namespace
{

int failures = 0;

#define CHECK(condition)                                                     \
  do                                                                         \
  {                                                                          \
    if(!(condition))                                                         \
    {                                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,           \
                   #condition);                                              \
      ++failures;                                                            \
    }                                                                        \
  } while(false)

void Stats(const std::vector<float> &values, float &mean, float &stddev)
{
  double sum = 0.0;
  for(float value : values)
  {
    sum += value;
  }
  mean = static_cast<float>(sum / static_cast<double>(values.size()));

  double variance = 0.0;
  for(float value : values)
  {
    const double delta = static_cast<double>(value) - mean;
    variance += delta * delta;
  }
  stddev = static_cast<float>(
    std::sqrt(variance / static_cast<double>(values.size())));
}

void TestEmptyChainDoesNothing()
{
  std::vector<float> ranges(4096);
  for(size_t i = 0; i < ranges.size(); ++i)
  {
    ranges[i] = 0.5f + static_cast<float>(i % 100);
  }
  const std::vector<float> original = ranges;

  CpuNoiseChain chain;
  CHECK(chain.empty());
  chain.apply(ranges.data(), ranges.size());

  CHECK(ranges == original);
}

void TestGaussianStatistics()
{
  constexpr size_t kSamples = 1 << 20;
  std::vector<float> ranges(kSamples, 10.0f);

  CpuNoiseChain chain({MakeGaussianNoise(0.5f, 0.1f)});
  CHECK(!chain.empty());
  chain.apply(ranges.data(), ranges.size());

  float mean = 0.0f;
  float stddev = 0.0f;
  Stats(ranges, mean, stddev);

  CHECK(std::fabs(mean - 10.5f) < 0.01f);
  CHECK(std::fabs(stddev - 0.1f) < 0.005f);
}

void TestRelGaussianScalesWithRange()
{
  constexpr size_t kSamples = 1 << 20;
  std::vector<float> ranges(kSamples);
  std::vector<float> near_noise;
  std::vector<float> far_noise;
  near_noise.reserve(kSamples / 2);
  far_noise.reserve(kSamples / 2);

  for(size_t i = 0; i < kSamples; ++i)
  {
    ranges[i] = (i % 2 == 0) ? 1.0f : 100.0f;
  }
  const std::vector<float> original = ranges;

  CpuNoiseChain chain({MakeRelGaussianNoise(0.0f, 0.01f, 1.0f)});
  chain.apply(ranges.data(), ranges.size());

  for(size_t i = 0; i < kSamples; ++i)
  {
    const float noise = ranges[i] - original[i];
    if(i % 2 == 0)
    {
      near_noise.push_back(noise);
    } else {
      far_noise.push_back(noise);
    }
  }

  float near_mean = 0.0f;
  float near_stddev = 0.0f;
  float far_mean = 0.0f;
  float far_stddev = 0.0f;
  Stats(near_noise, near_mean, near_stddev);
  Stats(far_noise, far_mean, far_stddev);

  CHECK(std::fabs(near_mean) < 0.002f);
  CHECK(std::fabs(far_mean) < 0.02f);
  CHECK(std::fabs(near_stddev - 0.01f) < 0.001f);
  CHECK(std::fabs(far_stddev - 1.0f) < 0.1f);
}

void TestUniformDustNoOpLayersAreDropped()
{
  CpuNoiseChain chain({
    MakeUniformDustNoise(0.0f, 0.5f),
    MakeUniformDustNoise(0.5f, 0.0f),
    MakeGaussianNoise(0.0f, 0.0f)});
  CHECK(chain.empty());
}

void TestUniformDustChangesRanges()
{
  std::vector<float> ranges(4096, 10.0f);
  const std::vector<float> original = ranges;

  CpuNoiseChain chain({MakeUniformDustNoise(1.0f, 1.0f)});
  chain.apply(ranges.data(), ranges.size());

  size_t changed = 0;
  for(size_t i = 0; i < ranges.size(); ++i)
  {
    if(ranges[i] != original[i])
    {
      ++changed;
    }
  }
  CHECK(changed > 0);
}

void TestDeterministicPerSeedAndFrame()
{
  constexpr size_t kSamples = 4096;
  std::vector<float> first(kSamples, 5.0f);
  std::vector<float> second(kSamples, 5.0f);

  CpuNoiseChain chain_a({MakeGaussianNoise(0.0f, 1.0f)}, 42);
  CpuNoiseChain chain_b({MakeGaussianNoise(0.0f, 1.0f)}, 42);
  chain_a.apply(first.data(), first.size());
  chain_b.apply(second.data(), second.size());

  CHECK(std::memcmp(first.data(), second.data(),
                    first.size() * sizeof(float)) == 0);

  chain_a.apply(first.data(), first.size());
  CHECK(std::memcmp(first.data(), second.data(),
                    first.size() * sizeof(float)) != 0);
}

void TestZeroStddevAppliesMean()
{
  std::vector<float> ranges(1024, 5.0f);
  CpuNoiseChain chain({MakeGaussianNoise(0.5f, 0.0f)});
  chain.apply(ranges.data(), ranges.size());

  for(float value : ranges)
  {
    CHECK(std::fabs(value - 5.5f) < 1e-6f);
  }
}

void TestUniformDustFractionalProbability()
{
  constexpr size_t kSamples = 1 << 20;
  std::vector<float> ranges(kSamples, 10.0f);
  CpuNoiseChain chain({MakeUniformDustNoise(0.01f, 0.5f)});
  chain.apply(ranges.data(), ranges.size());

  size_t changed = 0;
  for(float value : ranges)
  {
    if(value != 10.0f)
    {
      ++changed;
      CHECK(value >= 0.0f);
      CHECK(value <= 10.0f);
    }
  }

  const double p_hit = 1.0 - std::pow(1.0 - 0.01, 10.0);
  const double p_return =
    (1.0 - std::pow(0.5, 10.0)) / (10.0 * std::log(2.0));
  const double expected = p_hit * p_return;
  const double observed = static_cast<double>(changed) / kSamples;
  CHECK(std::fabs(observed - expected) < 0.003);
}

void TestLayerOrder()
{
  constexpr size_t kSamples = 1 << 20;
  std::vector<float> dust_then_offset(kSamples, 10.0f);
  std::vector<float> offset_then_dust(kSamples, 10.0f);

  CpuNoiseChain chain_a({
    MakeUniformDustNoise(1.0f, 1.0f),
    MakeGaussianNoise(1.0f, 0.0f)});
  CpuNoiseChain chain_b({
    MakeGaussianNoise(1.0f, 0.0f),
    MakeUniformDustNoise(1.0f, 1.0f)});
  chain_a.apply(dust_then_offset.data(), dust_then_offset.size());
  chain_b.apply(offset_then_dust.data(), offset_then_dust.size());

  float mean_a = 0.0f;
  float stddev_a = 0.0f;
  float mean_b = 0.0f;
  float stddev_b = 0.0f;
  Stats(dust_then_offset, mean_a, stddev_a);
  Stats(offset_then_dust, mean_b, stddev_b);

  CHECK(std::fabs(mean_a - 6.0f) < 0.02f);
  CHECK(std::fabs(mean_b - 5.5f) < 0.02f);
  CHECK(mean_a > mean_b + 0.3f);
}

void TestMaxRangeIsSkipped()
{
  std::vector<float> ranges;
  for(size_t i = 0; i < 1024; ++i)
  {
    ranges.push_back(5.0f);
    ranges.push_back(20000.0f);
  }
  const std::vector<float> original = ranges;

  CpuNoiseChain chain({MakeGaussianNoise(0.0f, 1.0f, 10000.0f)});
  chain.apply(ranges.data(), ranges.size());

  bool in_range_changed = false;
  for(size_t i = 0; i < ranges.size(); i += 2)
  {
    if(ranges[i] != original[i])
    {
      in_range_changed = true;
    }
    CHECK(ranges[i + 1] == original[i + 1]);
  }
  CHECK(in_range_changed);
}

}  // namespace

int main()
{
  TestEmptyChainDoesNothing();
  TestGaussianStatistics();
  TestRelGaussianScalesWithRange();
  TestUniformDustNoOpLayersAreDropped();
  TestUniformDustChangesRanges();
  TestZeroStddevAppliesMean();
  TestUniformDustFractionalProbability();
  TestLayerOrder();
  TestDeterministicPerSeedAndFrame();
  TestMaxRangeIsSkipped();

  if(failures != 0)
  {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }

  std::printf("cpu noise tests passed\n");
  return 0;
}
