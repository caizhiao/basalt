#pragma once

#include <map>
#include <string>
#include <vector>

namespace basalt {

struct ApriltagCacheDatasetOptions {
  std::string dataset_type;
  std::string dataset_path;
  std::string x3_mcap_sensor_group;
  std::vector<std::string> x3_mcap_camera_order;
  double x3_mcap_resize_ratio = 0.375;
  int x3_downsample = 1;
};

std::string defaultApriltagCachePath(
    const ApriltagCacheDatasetOptions& options);
std::map<std::string, std::string> apriltagCacheMetadata(
    const ApriltagCacheDatasetOptions& options);

}  // namespace basalt
