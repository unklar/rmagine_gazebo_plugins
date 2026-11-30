#ifndef RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_CONFIG_HPP
#define RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_CONFIG_HPP

#include "rmagine_gazebo_plugins/gz/sensor_noise.hpp"

#include <sdf/Element.hh>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace rmagine_gazebo_plugins
{

// Parses repeated flat <noise> elements directly under a custom sensor.
// The shape matches the existing OptiX parser and Classic's convention:
//
//   <noise type="gaussian">
//     <mean>0.0</mean>
//     <stddev>0.01</stddev>
//   </noise>
//
// Returns an empty vector immediately when the sensor has no <noise>
// element, so callers can keep the no-noise path completely free.
inline std::vector<NoiseSpec> LoadNoiseSpecs(
  const std::shared_ptr<const sdf::Element> &_sdf)
{
  std::vector<NoiseSpec> specs;
  if(!_sdf || !_sdf->HasElement("noise"))
  {
    return specs;
  }

  auto sdf_mut = const_cast<sdf::Element*>(_sdf.get());
  auto noiseElem = sdf_mut->GetElement("noise");
  while(noiseElem)
  {
    const std::string noise_type = noiseElem->Get<std::string>("type");
    if(noise_type == "gaussian")
    {
      float mean = 0.0f;
      if(noiseElem->HasElement("mean"))
      {
        mean = noiseElem->Get<float>("mean");
      }
      const float stddev = noiseElem->Get<float>("stddev");
      specs.push_back(MakeGaussianNoise(mean, stddev));
    } else if(noise_type == "uniform_dust") {
      const float hit_prob = noiseElem->Get<float>("hit_prob");
      const float return_prob = noiseElem->Get<float>("return_prob");
      specs.push_back(MakeUniformDustNoise(hit_prob, return_prob));
    } else if(noise_type == "rel_gaussian") {
      float mean = 0.0f;
      if(noiseElem->HasElement("mean"))
      {
        mean = noiseElem->Get<float>("mean");
      }
      const float stddev = noiseElem->Get<float>("stddev");
      float range_exp = 1.0f;
      if(noiseElem->HasElement("range_exp"))
      {
        range_exp = noiseElem->Get<float>("range_exp");
      }
      specs.push_back(MakeRelGaussianNoise(mean, stddev, range_exp));
    } else {
      std::cerr << "[SensorNoiseConfig] Unknown noise type '" << noise_type
                << "' -- skipping." << std::endl;
    }
    noiseElem = noiseElem->GetNextElement("noise");
  }

  return specs;
}

}  // namespace rmagine_gazebo_plugins

#endif  // RMAGINE_GAZEBO_PLUGINS_GZ_SENSOR_NOISE_CONFIG_HPP
