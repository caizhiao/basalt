
#pragma once
#include <basalt/image/image.h>
#include <basalt/utils/sophus_utils.hpp>
#include <array>
#include <vector>

namespace basalt {

struct ApriltagDetection {
  int id = -1;
  std::array<Eigen::Vector2d, 4> corners;
  double observed_perimeter = 0.0;
};

struct ApriltagDetectorData;

class ApriltagDetector {
 public:
  ApriltagDetector(int numTags);

  ~ApriltagDetector();

  void detectTags(basalt::ManagedImage<uint16_t>& img_raw,
                  Eigen::aligned_vector<Eigen::Vector2d>& corners,
                  std::vector<int>& ids, std::vector<double>& radii,
                  Eigen::aligned_vector<Eigen::Vector2d>& corners_rejected,
                  std::vector<int>& ids_rejected,
                  std::vector<double>& radii_rejected);

  void detectTagQuads(basalt::ManagedImage<uint16_t>& img_raw,
                      std::vector<ApriltagDetection>& detections);

 private:
  ApriltagDetectorData* data;
};

}  // namespace basalt
