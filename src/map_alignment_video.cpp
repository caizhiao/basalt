#include "map_alignment_video.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace basalt {
namespace {

Eigen::Vector3d coordinateMedian(const std::vector<Eigen::Vector3d>& points) {
  if (points.empty()) {
    throw std::runtime_error(
        "cannot compute a camera view from an empty trajectory");
  }
  Eigen::Vector3d result;
  std::vector<double> values(points.size());
  for (int axis = 0; axis < 3; ++axis) {
    for (size_t i = 0; i < points.size(); ++i) {
      if (!points[i].allFinite()) {
        throw std::runtime_error("camera framing contains a non-finite point");
      }
      values[i] = points[i][axis];
    }
    const size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    result[axis] = values[middle];
    if (values.size() % 2 == 0) {
      const double lower =
          *std::max_element(values.begin(), values.begin() + middle);
      result[axis] = 0.5 * (lower + result[axis]);
    }
  }
  return result;
}

}  // namespace

MapAlignmentHeadFollowFrame computeMapAlignmentHeadFollowFrame(
    const Eigen::Matrix4d& T_world_head, const Eigen::Matrix4d& T_world_front,
    const Eigen::Vector3d& fallback_heading_world, double heading_epsilon) {
  if (!isValidCameraModelView(T_world_head) ||
      !isValidCameraModelView(T_world_front) ||
      !fallback_heading_world.allFinite() || !(heading_epsilon > 0.0) ||
      !std::isfinite(heading_epsilon)) {
    throw std::runtime_error("invalid head follow frame parameters");
  }

  const Eigen::Matrix3d R_world_front = T_world_front.topLeftCorner<3, 3>();
  const Eigen::Vector3d camera_right = R_world_front * Eigen::Vector3d::UnitX();
  const Eigen::Vector3d camera_forward =
      R_world_front * Eigen::Vector3d::UnitZ();
  // Optical camera axes are +X right, +Y down, +Z forward. The corresponding
  // head-origin axes are +X forward, +Y left, +Z up. The vector below is the
  // closest world-Z yaw to the full camera-to-origin rotation, using both the
  // forward and lateral axes so yaw stays observable while looking down.
  Eigen::Vector3d heading(camera_forward.x() - camera_right.y(),
                          camera_forward.y() + camera_right.x(), 0.0);

  MapAlignmentHeadFollowFrame result;
  if (heading.head<2>().norm() <= heading_epsilon) {
    heading = fallback_heading_world;
    heading.z() = 0.0;
    result.used_fallback_heading = true;
  }
  if (heading.head<2>().norm() <= heading_epsilon) {
    throw std::runtime_error("head follow heading is degenerate");
  }
  heading.normalize();

  const Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d left = world_up.cross(heading).normalized();
  result.T_world_follow.topLeftCorner<3, 3>().col(0) = heading;
  result.T_world_follow.topLeftCorner<3, 3>().col(1) = left;
  result.T_world_follow.topLeftCorner<3, 3>().col(2) = world_up;
  result.T_world_follow.topRightCorner<3, 1>() =
      T_world_head.topRightCorner<3, 1>();
  result.heading_world = heading;
  return result;
}

MapAlignmentCameraView computeMapAlignmentHeadTopDownView(
    const MapAlignmentHeadFollowFrame& frame, double height_m) {
  if (!isValidCameraModelView(frame.T_world_follow) ||
      !frame.heading_world.allFinite() || !(height_m > 0.0) ||
      !std::isfinite(height_m)) {
    throw std::runtime_error("invalid head top-down view parameters");
  }
  MapAlignmentCameraView view;
  view.target_world = frame.T_world_follow.topRightCorner<3, 1>();
  view.eye_world = view.target_world + height_m * Eigen::Vector3d::UnitZ();
  view.up_world = frame.heading_world.normalized();
  return view;
}

MapAlignmentCameraView computeMapAlignmentCameraView(
    const Eigen::Vector3d& first_tag_center_world,
    const Eigen::Vector3d& second_tag_center_world,
    const std::vector<Eigen::Vector3d>& tag_corners_world,
    const std::vector<Eigen::Vector3d>& left_trajectory_world,
    const std::vector<Eigen::Vector3d>& right_trajectory_world,
    double viewport_aspect, double vertical_fov_deg,
    double image_margin_ratio) {
  if (!first_tag_center_world.allFinite() ||
      !second_tag_center_world.allFinite() || !(viewport_aspect > 0.0) ||
      !std::isfinite(viewport_aspect) ||
      !(vertical_fov_deg > 0.0 && vertical_fov_deg < 180.0) ||
      !(image_margin_ratio >= 0.0 && image_margin_ratio < 1.0)) {
    throw std::runtime_error("invalid automatic camera framing parameters");
  }
  if (tag_corners_world.empty()) {
    throw std::runtime_error(
        "automatic camera framing requires AprilTag corners");
  }

  const Eigen::Vector3d tag_baseline =
      second_tag_center_world - first_tag_center_world;
  if (tag_baseline.norm() < 1e-9) {
    throw std::runtime_error(
        "automatic camera framing AprilTags are coincident");
  }
  const Eigen::Vector3d tag_midpoint =
      0.5 * (first_tag_center_world + second_tag_center_world);
  const Eigen::Vector3d trajectory_center =
      0.5 * (coordinateMedian(left_trajectory_world) +
             coordinateMedian(right_trajectory_world));
  Eigen::Vector3d forward = trajectory_center - tag_midpoint;
  if (forward.norm() < 1e-9) {
    throw std::runtime_error(
        "automatic camera framing trajectory center matches Tag midpoint");
  }
  forward.normalize();

  Eigen::Vector3d right = tag_baseline - forward * forward.dot(tag_baseline);
  if (right.norm() < 1e-9) {
    throw std::runtime_error(
        "automatic camera framing Tag baseline is parallel to view direction");
  }
  right.normalize();
  Eigen::Vector3d up = forward.cross(right).normalized();
  if (up.z() < 0.0) {
    right = -right;
    up = -up;
  }

  constexpr double kPi = 3.14159265358979323846;
  const double vertical_tangent =
      std::tan(0.5 * vertical_fov_deg * kPi / 180.0) *
      (1.0 - image_margin_ratio);
  const double horizontal_tangent = vertical_tangent * viewport_aspect;
  if (!(vertical_tangent > 0.0) || !(horizontal_tangent > 0.0)) {
    throw std::runtime_error("automatic camera framing has an invalid FOV");
  }

  MapAlignmentCameraView view;
  view.vertical_fov_deg = vertical_fov_deg;
  double distance = std::max(0.1, 0.1 * tag_baseline.norm());
  const auto include_point = [&](const Eigen::Vector3d& point) {
    if (!point.allFinite()) {
      throw std::runtime_error("camera framing contains a non-finite point");
    }
    const Eigen::Vector3d delta = point - tag_midpoint;
    const double longitudinal = delta.dot(forward);
    distance =
        std::max(distance, std::abs(delta.dot(right)) / horizontal_tangent -
                               longitudinal);
    distance = std::max(
        distance, std::abs(delta.dot(up)) / vertical_tangent - longitudinal);
    distance = std::max(distance, view.near_plane_m - longitudinal);
  };
  for (const Eigen::Vector3d& point : tag_corners_world) include_point(point);
  for (const Eigen::Vector3d& point : left_trajectory_world)
    include_point(point);
  for (const Eigen::Vector3d& point : right_trajectory_world)
    include_point(point);
  if (!std::isfinite(distance)) {
    throw std::runtime_error("automatic camera framing distance is invalid");
  }

  view.eye_world = tag_midpoint - distance * forward;
  view.target_world = view.eye_world + forward;
  view.up_world = up;
  return view;
}

bool isValidCameraModelView(const Eigen::Matrix4d& T_view_from_world,
                            double tolerance) {
  if (!(tolerance > 0.0) || !std::isfinite(tolerance) ||
      !T_view_from_world.allFinite()) {
    return false;
  }

  const Eigen::RowVector4d expected_last_row(0.0, 0.0, 0.0, 1.0);
  if ((T_view_from_world.row(3) - expected_last_row).cwiseAbs().maxCoeff() >
      tolerance) {
    return false;
  }

  const Eigen::Matrix3d rotation = T_view_from_world.topLeftCorner<3, 3>();
  const double orthonormal_error =
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity())
          .cwiseAbs()
          .maxCoeff();
  return orthonormal_error <= tolerance &&
         std::abs(rotation.determinant() - 1.0) <= tolerance;
}

double estimateTimelineFps(const std::vector<int64_t>& timestamps,
                           const std::vector<size_t>& timeline) {
  if (timeline.size() < 2) {
    throw std::runtime_error(
        "at least two timeline frames are required for FPS");
  }
  std::vector<int64_t> deltas;
  deltas.reserve(timeline.size() - 1);
  for (size_t i = 1; i < timeline.size(); ++i) {
    if (timeline[i - 1] >= timestamps.size() ||
        timeline[i] >= timestamps.size()) {
      throw std::runtime_error("timeline index is outside timestamp range");
    }
    const int64_t delta = timestamps[timeline[i]] - timestamps[timeline[i - 1]];
    if (delta <= 0) {
      throw std::runtime_error(
          "timeline timestamps must be strictly increasing");
    }
    deltas.push_back(delta);
  }
  const size_t middle = deltas.size() / 2;
  std::nth_element(deltas.begin(), deltas.begin() + middle, deltas.end());
  double median_delta_ns = static_cast<double>(deltas[middle]);
  if (deltas.size() % 2 == 0) {
    const int64_t lower =
        *std::max_element(deltas.begin(), deltas.begin() + middle);
    median_delta_ns = 0.5 * (static_cast<double>(lower) + median_delta_ns);
  }
  const double fps = 1e9 / median_delta_ns;
  if (!std::isfinite(fps) || fps < 1.0 || fps > 240.0) {
    throw std::runtime_error("derived timeline FPS is outside [1, 240]");
  }
  return fps;
}

}  // namespace basalt
