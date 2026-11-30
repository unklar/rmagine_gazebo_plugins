#ifndef RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_HPP
#define RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace rmagine_gazebo_plugins
{

enum class NoiseType
{
  Gaussian,
  RelGaussian,
  UniformDust
};

struct NoiseSpec
{
  NoiseType type{NoiseType::Gaussian};
  float mean{0.0f};
  float stddev{0.0f};
  float range_exp{1.0f};
  float hit_prob{0.0f};
  float return_prob{0.0f};
  float max_range{10000.0f};
};

inline NoiseSpec MakeGaussianNoise(
  float mean,
  float stddev,
  float max_range = 10000.0f)
{
  NoiseSpec spec;
  spec.type = NoiseType::Gaussian;
  spec.mean = mean;
  spec.stddev = stddev;
  spec.max_range = max_range;
  return spec;
}

inline NoiseSpec MakeRelGaussianNoise(
  float mean,
  float stddev,
  float range_exp = 1.0f,
  float max_range = 10000.0f)
{
  NoiseSpec spec;
  spec.type = NoiseType::RelGaussian;
  spec.mean = mean;
  spec.stddev = stddev;
  spec.range_exp = range_exp;
  spec.max_range = max_range;
  return spec;
}

inline NoiseSpec MakeUniformDustNoise(
  float hit_prob,
  float return_prob,
  float max_range = 10000.0f)
{
  NoiseSpec spec;
  spec.type = NoiseType::UniformDust;
  spec.hit_prob = hit_prob;
  spec.return_prob = return_prob;
  spec.max_range = max_range;
  return spec;
}

// CPU-only implementer of the same three noise models as rmagine's CUDA
// noise classes. It is stateless on the ray level: each sample is keyed by
// (seed, frame, ray index, layer), so there is no per-ray state buffer and
// the pass is trivially parallelizable if that ever becomes worthwhile.
//
// With no layers the chain is empty and apply() returns immediately. The
// Gaussian lookup table is built lazily on the first noisy scan, so a sensor
// without <noise> performs no table setup and no per-ray work at all.
class CpuNoiseChain
{
public:
  CpuNoiseChain() = default;

  explicit CpuNoiseChain(std::vector<NoiseSpec> specs, uint32_t seed = 42)
  : seed_(seed)
  {
    layers_.reserve(specs.size());
    for(const auto &spec : specs)
    {
      Layer layer;
      if(!MakeLayer(spec, layer))
      {
        continue;
      }
      layer.layer_seed = static_cast<uint32_t>(layers_.size() + 1) * 0x9E3779B9U;
      layers_.push_back(layer);
    }
  }

  bool empty() const
  {
    return layers_.empty();
  }

  void apply(float *ranges, size_t count)
  {
    if(layers_.empty() || ranges == nullptr || count == 0)
    {
      return;
    }

    for(const auto &layer : layers_)
    {
      switch(layer.type)
      {
        case NoiseType::Gaussian:
          ApplyGaussian<false, RangeExpMode::One>(layer, ranges, count);
          break;
        case NoiseType::RelGaussian:
          switch(layer.range_exp_mode)
          {
            case RangeExpMode::One:
              ApplyGaussian<true, RangeExpMode::One>(layer, ranges, count);
              break;
            case RangeExpMode::Two:
              ApplyGaussian<true, RangeExpMode::Two>(layer, ranges, count);
              break;
            case RangeExpMode::Half:
              ApplyGaussian<true, RangeExpMode::Half>(layer, ranges, count);
              break;
            case RangeExpMode::General:
              ApplyGaussian<true, RangeExpMode::General>(layer, ranges, count);
              break;
          }
          break;
        case NoiseType::UniformDust:
          ApplyUniformDust(layer, ranges, count);
          break;
      }
    }

    ++frame_;
  }

  uint32_t frame() const
  {
    return frame_;
  }

  void reset(uint32_t frame = 0)
  {
    frame_ = frame;
  }

private:
  enum class RangeExpMode
  {
    One,
    Two,
    Half,
    General
  };

  struct Layer
  {
    NoiseType type{NoiseType::Gaussian};
    float mean{0.0f};
    float stddev{0.0f};
    float range_exp{1.0f};
    float hit_prob{0.0f};
    float return_prob{0.0f};
    float max_range{10000.0f};
    RangeExpMode range_exp_mode{RangeExpMode::One};
    float log_one_minus_hit_prob{0.0f};
    float log_return_prob{0.0f};
    bool hit_prob_is_one{false};
    bool return_prob_is_one{false};
    uint32_t layer_seed{0};
  };

  static constexpr size_t kNormalTableSize = 1u << 16;
  static constexpr uint32_t kNormalTableMask =
    static_cast<uint32_t>(kNormalTableSize - 1);

  static bool MakeLayer(const NoiseSpec &spec, Layer &layer)
  {
    layer.type = spec.type;
    layer.mean = spec.mean;
    layer.stddev = spec.stddev;
    layer.range_exp = spec.range_exp;
    layer.hit_prob = std::clamp(spec.hit_prob, 0.0f, 1.0f);
    layer.return_prob = std::clamp(spec.return_prob, 0.0f, 1.0f);
    layer.max_range = spec.max_range;

    switch(spec.type)
    {
      case NoiseType::Gaussian:
      case NoiseType::RelGaussian:
        if(layer.stddev == 0.0f && layer.mean == 0.0f)
        {
          return false;
        }
        if(spec.range_exp == 1.0f)
        {
          layer.range_exp_mode = RangeExpMode::One;
        } else if(spec.range_exp == 2.0f) {
          layer.range_exp_mode = RangeExpMode::Two;
        } else if(spec.range_exp == 0.5f) {
          layer.range_exp_mode = RangeExpMode::Half;
        } else {
          layer.range_exp_mode = RangeExpMode::General;
        }
        return true;

      case NoiseType::UniformDust:
        if(layer.hit_prob <= 0.0f || layer.return_prob <= 0.0f)
        {
          return false;
        }
        layer.hit_prob_is_one = layer.hit_prob >= 1.0f;
        layer.return_prob_is_one = layer.return_prob >= 1.0f;
        if(!layer.hit_prob_is_one)
        {
          layer.log_one_minus_hit_prob = std::log1p(-layer.hit_prob);
        }
        if(!layer.return_prob_is_one)
        {
          layer.log_return_prob = std::log(layer.return_prob);
        }
        return true;
    }

    return false;
  }

  static const std::array<float, kNormalTableSize> &NormalTable()
  {
    static const std::array<float, kNormalTableSize> table = []()
    {
      std::array<float, kNormalTableSize> values{};
      std::mt19937 rng(42);
      std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
      for(size_t i = 0; i < kNormalTableSize; i += 2)
      {
        const float u1 = 1.0f - uniform(rng);
        const float u2 = uniform(rng);
        const float radius = std::sqrt(-2.0f * std::log(u1));
        const float angle = 6.2831853071795864769f * u2;
        values[i] = radius * std::cos(angle);
        if(i + 1 < kNormalTableSize)
        {
          values[i + 1] = radius * std::sin(angle);
        }
      }
      return values;
    }();
    return table;
  }

  static inline uint32_t Hash32(uint32_t value)
  {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
  }

  static inline float Uniform(uint32_t value)
  {
    return static_cast<float>(value >> 8) * (1.0f / 16777216.0f);
  }

  template<RangeExpMode Mode>
  static inline float RangeScale(float range, float range_exp)
  {
    if constexpr(Mode == RangeExpMode::One)
    {
      return range;
    } else if constexpr(Mode == RangeExpMode::Two) {
      return range * range;
    } else if constexpr(Mode == RangeExpMode::Half) {
      return std::sqrt(range);
    } else {
      return std::pow(range, range_exp);
    }
  }

  template<bool RelGaussian, RangeExpMode Mode>
  void ApplyGaussian(
    const Layer &layer,
    float *ranges,
    size_t count)
  {
    if(layer.stddev == 0.0f)
    {
      for(size_t i = 0; i < count; ++i)
      {
        if(ranges[i] <= layer.max_range)
        {
          ranges[i] += layer.mean;
        }
      }
      return;
    }

    const auto &table = NormalTable();
    const uint32_t frame_seed =
      seed_ ^ (frame_ * 0x9E3779B9U) ^ layer.layer_seed;

    for(size_t i = 0; i < count; i += 2)
    {
      const float range0 = ranges[i];
      const float range1 = (i + 1 < count) ? ranges[i + 1] : 0.0f;
      const bool valid0 = range0 <= layer.max_range;
      const bool valid1 = (i + 1 < count) && range1 <= layer.max_range;
      if(!valid0 && !valid1)
      {
        continue;
      }

      const uint32_t hash0 = Hash32(frame_seed ^ static_cast<uint32_t>(i));
      const uint32_t hash1 = Hash32(frame_seed ^ static_cast<uint32_t>(i + 1));

      if(valid0)
      {
        const float scale = RelGaussian
          ? layer.stddev * RangeScale<Mode>(range0, layer.range_exp)
          : layer.stddev;
        ranges[i] = range0 + layer.mean + scale * table[hash0 & kNormalTableMask];
      }
      if(valid1)
      {
        const float scale = RelGaussian
          ? layer.stddev * RangeScale<Mode>(range1, layer.range_exp)
          : layer.stddev;
        ranges[i + 1] =
          range1 + layer.mean + scale * table[hash1 & kNormalTableMask];
      }
    }
  }

  void ApplyUniformDust(
    const Layer &layer,
    float *ranges,
    size_t count)
  {
    const uint32_t frame_seed =
      seed_ ^ (frame_ * 0x9E3779B9U) ^ layer.layer_seed;

    for(size_t i = 0; i < count; ++i)
    {
      float range = ranges[i];
      if(!(range <= layer.max_range))
      {
        if(range > layer.max_range)
        {
          range = layer.max_range;
        } else {
          continue;
        }
      }
      if(!(range > 0.0f))
      {
        continue;
      }

      const float p_hit = layer.hit_prob_is_one
        ? 1.0f
        : 1.0f - std::exp(layer.log_one_minus_hit_prob * range);
      if(Uniform(Hash32(frame_seed ^ static_cast<uint32_t>(i))) >= p_hit)
      {
        continue;
      }

      const float new_range = Uniform(
        Hash32(frame_seed ^ static_cast<uint32_t>(i) ^ 0x02E5BE93U)) * range;
      const float p_return = layer.return_prob_is_one
        ? 1.0f
        : std::exp(layer.log_return_prob * new_range);
      if(Uniform(Hash32(frame_seed ^ static_cast<uint32_t>(i) ^ 0x9E3779B9U))
         < p_return)
      {
        ranges[i] = new_range;
      }
    }
  }

  std::vector<Layer> layers_;
  uint32_t seed_{42};
  uint32_t frame_{0};
};

}  // namespace rmagine_gazebo_plugins

#endif  // RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_HPP
