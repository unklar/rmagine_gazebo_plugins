#include "rmagine_gazebo_plugins/ros/gt_localization.hpp"

#include <rclcpp/rclcpp.hpp>

#include <memory>

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rmagine_gazebo_plugins::GTLocalizationNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
