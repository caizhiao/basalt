#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Geometry>

namespace basalt {

struct MapAlignmentCameraView {
  Eigen::Vector3d eye_world;
  Eigen::Vector3d target_world;
  Eigen::Vector3d up_world;
  double vertical_fov_deg = 60.0;
  double near_plane_m = 0.01;
  double far_plane_m = 10000.0;
};

struct MapAlignmentHeadFollowFrame {
  Eigen::Matrix4d T_world_follow = Eigen::Matrix4d::Identity();
  Eigen::Vector3d heading_world = Eigen::Vector3d::UnitX();
  bool used_fallback_heading = false;
};

// Re-expresses the optical camera axes (+X right, +Y down, +Z forward)
// in an origin-aligned frame (+X forward, +Y left, +Z up), then retains only
// the closest world-Z yaw for following.
MapAlignmentHeadFollowFrame computeMapAlignmentHeadFollowFrame(
    const Eigen::Matrix4d& T_world_head, const Eigen::Matrix4d& T_world_front,
    const Eigen::Vector3d& fallback_heading_world = Eigen::Vector3d::UnitX(),
    double heading_epsilon = 1e-6);

MapAlignmentCameraView computeMapAlignmentHeadTopDownView(
    const MapAlignmentHeadFollowFrame& frame, double height_m);

MapAlignmentCameraView computeMapAlignmentCameraView(
    const Eigen::Vector3d& first_tag_center_world,
    const Eigen::Vector3d& second_tag_center_world,
    const std::vector<Eigen::Vector3d>& tag_corners_world,
    const std::vector<Eigen::Vector3d>& left_trajectory_world,
    const std::vector<Eigen::Vector3d>& right_trajectory_world,
    double viewport_aspect, double vertical_fov_deg,
    double image_margin_ratio = 0.15);

// T_view_from_world must be a finite rigid transform before it is frozen for
// video export or serialized to the sidecar metadata.
bool isValidCameraModelView(const Eigen::Matrix4d& T_view_from_world,
                            double tolerance = 1e-6);

double estimateTimelineFps(const std::vector<int64_t>& timestamps,
                           const std::vector<size_t>& timeline);

}  // namespace basalt
