#include "map_alignment_video.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace {

void expectInsideView(const basalt::MapAlignmentCameraView& view,
                      const Eigen::Vector3d& point, double aspect,
                      double margin) {
  constexpr double kPi = 3.14159265358979323846;
  const Eigen::Vector3d forward =
      (view.target_world - view.eye_world).normalized();
  const Eigen::Vector3d right = forward.cross(view.up_world).normalized();
  const Eigen::Vector3d delta = point - view.eye_world;
  const double depth = delta.dot(forward);
  const double vertical_tangent =
      std::tan(0.5 * view.vertical_fov_deg * kPi / 180.0) * (1.0 - margin);
  ASSERT_GE(depth, view.near_plane_m - 1e-10);
  EXPECT_LE(std::abs(delta.dot(right)),
            depth * vertical_tangent * aspect + 1e-10);
  EXPECT_LE(std::abs(delta.dot(view.up_world)),
            depth * vertical_tangent + 1e-10);
}

TEST(MapAlignmentVideo, AutomaticViewContainsTagsAndTrajectories) {
  const Eigen::Vector3d first_tag(-1.0, 0.0, 0.0);
  const Eigen::Vector3d second_tag(1.0, 0.0, 0.0);
  const std::vector<Eigen::Vector3d> tag_corners = {
      {-1.1, 0.0, -0.1}, {-0.9, 0.0, -0.1}, {-0.9, 0.0, 0.1}, {-1.1, 0.0, 0.1},
      {0.9, 0.0, -0.1},  {1.1, 0.0, -0.1},  {1.1, 0.0, 0.1},  {0.9, 0.0, 0.1}};
  const std::vector<Eigen::Vector3d> left = {
      {-0.5, 1.0, -0.2}, {-0.3, 2.0, 0.4}, {-0.7, 3.0, 0.0}};
  const std::vector<Eigen::Vector3d> right = {
      {0.5, 1.0, 0.2}, {0.3, 2.0, -0.4}, {0.7, 3.0, 0.0}};
  constexpr double kAspect = 16.0 / 9.0;
  constexpr double kMargin = 0.15;

  const auto view = basalt::computeMapAlignmentCameraView(
      first_tag, second_tag, tag_corners, left, right, kAspect, 60.0, kMargin);
  EXPECT_GT(view.up_world.z(), 0.0);
  for (const auto& point : tag_corners)
    expectInsideView(view, point, kAspect, kMargin);
  for (const auto& point : left)
    expectInsideView(view, point, kAspect, kMargin);
  for (const auto& point : right)
    expectInsideView(view, point, kAspect, kMargin);

  const auto reversed = basalt::computeMapAlignmentCameraView(
      second_tag, first_tag, tag_corners, left, right, kAspect, 60.0, kMargin);
  EXPECT_NEAR((view.eye_world - reversed.eye_world).norm(), 0.0, 1e-12);
  EXPECT_NEAR((view.up_world - reversed.up_world).norm(), 0.0, 1e-12);
}

TEST(MapAlignmentVideo, AutomaticViewRejectsDegenerateGeometry) {
  const std::vector<Eigen::Vector3d> points = {{0, 0, 0}};
  EXPECT_THROW(basalt::computeMapAlignmentCameraView(
                   Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), points,
                   points, points, 1.0, 60.0),
               std::runtime_error);
  EXPECT_THROW(basalt::computeMapAlignmentCameraView(
                   Eigen::Vector3d(-1, 0, 0), Eigen::Vector3d(1, 0, 0), points,
                   points, points, 1.0, 60.0),
               std::runtime_error);
}

TEST(MapAlignmentVideo, ValidatesCameraModelView) {
  Eigen::Matrix4d T_view_from_world = Eigen::Matrix4d::Identity();
  T_view_from_world.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  T_view_from_world.topRightCorner<3, 1>() = Eigen::Vector3d(1.0, -2.0, 3.0);
  EXPECT_TRUE(basalt::isValidCameraModelView(T_view_from_world));

  Eigen::Matrix4d non_finite = T_view_from_world;
  non_finite(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(basalt::isValidCameraModelView(non_finite));

  Eigen::Matrix4d non_rigid = T_view_from_world;
  non_rigid(0, 0) *= 2.0;
  EXPECT_FALSE(basalt::isValidCameraModelView(non_rigid));

  Eigen::Matrix4d invalid_last_row = T_view_from_world;
  invalid_last_row(3, 0) = 1.0;
  EXPECT_FALSE(basalt::isValidCameraModelView(invalid_last_row));
}

TEST(MapAlignmentVideo, EstimatesMedianTimelineFps) {
  const std::vector<int64_t> timestamps = {1000000000LL, 1033367000LL,
                                           1066733000LL, 1100100000LL};
  const std::vector<size_t> timeline = {0, 1, 2, 3};
  EXPECT_NEAR(basalt::estimateTimelineFps(timestamps, timeline), 29.9698, 1e-3);
  EXPECT_THROW(basalt::estimateTimelineFps(timestamps, {0}),
               std::runtime_error);
  EXPECT_THROW(basalt::estimateTimelineFps(timestamps, {1, 1}),
               std::runtime_error);
}

}  // namespace
