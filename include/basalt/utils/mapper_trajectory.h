/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include <Eigen/StdVector>
#include <sophus/se3.hpp>

namespace basalt {

struct TimedPose {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int64_t t_ns = 0;
  Sophus::SE3d T_w_i;
};

using PoseTrajectory =
    std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>>;

constexpr int64_t kMapperTrajectoryTimestampToleranceNs = 1000;

PoseTrajectory readTumTrajectory(std::istream& is,
                                 const std::string& source_name);
PoseTrajectory loadTumTrajectory(const std::string& path);

void writeTumTrajectory(std::ostream& os, const PoseTrajectory& trajectory);
void writeEurocTrajectory(std::ostream& os, const PoseTrajectory& trajectory);
void saveTumTrajectory(const std::string& path,
                       const PoseTrajectory& trajectory);
void saveEurocTrajectory(const std::string& path,
                         const PoseTrajectory& trajectory);

PoseTrajectory recoverFullRateTrajectory(
    const PoseTrajectory& vio_trajectory,
    const PoseTrajectory& optimized_keyframes,
    int64_t timestamp_tolerance_ns = kMapperTrajectoryTimestampToleranceNs,
    size_t* num_anchors_used = nullptr);

}  // namespace basalt
