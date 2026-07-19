#include "map_alignment_metrics.h"

#include <algorithm>
#include <array>
#include <string>

#include <gtest/gtest.h>

namespace {

constexpr int64_t kDtNs = 100000000;
constexpr double kTagSizeM = 0.2;

std::array<Eigen::Vector3d, 4> tagCorners(double size_m) {
  return {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size_m, 0, 0),
          Eigen::Vector3d(size_m, size_m, 0), Eigen::Vector3d(0, size_m, 0)};
}

Eigen::Vector2d projectPoint(const basalt::MapperMap& map,
                             const Sophus::SE3d& T_w_i,
                             const Eigen::Vector3d& p_w) {
  const Eigen::Vector3d p_c =
      (T_w_i * map.calibration.T_i_c[0]).inverse() * p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  Eigen::Vector2d pixel;
  EXPECT_TRUE(map.calibration.intrinsics[0].project(p_c_h, pixel));
  return pixel;
}

basalt::PoseTrajectory constantVelocityTrajectory(size_t count = 10) {
  basalt::PoseTrajectory trajectory;
  for (size_t i = 0; i < count; ++i) {
    basalt::TimedPose pose;
    pose.t_ns = static_cast<int64_t>(i) * kDtNs;
    pose.T_w_i =
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(
                         0.0, 0.0, 0.01 * static_cast<double>(i))),
                     Eigen::Vector3d(0.02 * static_cast<double>(i), 0.0, 0.0));
    trajectory.push_back(pose);
  }
  return trajectory;
}

basalt::MapperMap makeMap(const basalt::PoseTrajectory& trajectory) {
  basalt::MapperMap map;
  Eigen::Vector4d intrinsics;
  intrinsics << 200.0, 200.0, 320.0, 240.0;
  basalt::GenericCamera<double> camera =
      basalt::GenericCamera<double>::fromString("pinhole");
  camera.variant = basalt::PinholeCamera<double>(intrinsics);
  map.calibration.intrinsics.push_back(camera);
  map.calibration.T_i_c.emplace_back();
  map.calibration.resolution.emplace_back(640, 480);

  const Sophus::SE3d T_w_tag(Sophus::SO3d(), Eigen::Vector3d(-0.1, -0.1, 4.0));
  map.apriltags.push_back({7, kTagSizeM, T_w_tag,
                           static_cast<uint32_t>(trajectory.size()),
                           static_cast<uint32_t>(trajectory.size())});
  for (const basalt::TimedPose& pose : trajectory) {
    basalt::MapperMapApriltagObservation observation;
    observation.tag_id = 7;
    observation.tcid = {pose.t_ns, 0};
    const auto corners = tagCorners(kTagSizeM);
    for (size_t corner = 0; corner < corners.size(); ++corner) {
      observation.corners_px[corner] =
          projectPoint(map, pose.T_w_i, T_w_tag * corners[corner]);
    }
    map.apriltag_observations.push_back(observation);
  }
  return map;
}

void addTagObservation(basalt::MapperMap& map, int tag_id,
                       const Sophus::SE3d& T_w_tag, int64_t observation_t_ns,
                       const basalt::TimedPose& projection_pose) {
  basalt::MapperMapApriltagObservation observation;
  observation.tag_id = tag_id;
  observation.tcid = {observation_t_ns, 0};
  const auto corners = tagCorners(kTagSizeM);
  for (size_t corner = 0; corner < corners.size(); ++corner) {
    observation.corners_px[corner] =
        projectPoint(map, projection_pose.T_w_i, T_w_tag * corners[corner]);
  }
  map.apriltag_observations.push_back(observation);
}

basalt::MapAlignmentResult makeCrossReprojection() {
  basalt::MapAlignmentResult result;
  basalt::MapAlignmentResult::ApriltagObservationResult left;
  left.reference_side = true;
  left.tag_id = 7;
  left.tcid = {0, 0};
  left.valid = {true, true, true, true};
  left.corner_errors_px = {0.2, 0.5, 2.0, 20.0};
  result.apriltag_observations.push_back(left);

  basalt::MapAlignmentResult::ApriltagObservationResult right;
  right.reference_side = false;
  right.tag_id = 7;
  right.tcid = {0, 0};
  right.valid = {true, true, true, false};
  right.corner_errors_px = {1.0, 3.0, 5.0, 0.0};
  result.apriltag_observations.push_back(right);
  return result;
}

TEST(MapAlignmentMetrics, ReportsContinuitySelfAndCrossReprojection) {
  const basalt::PoseTrajectory trajectory = constantVelocityTrajectory();
  const basalt::MapperMap left = makeMap(trajectory);
  const basalt::MapperMap right = makeMap(trajectory);
  basalt::PoseTrajectory aligned_right = trajectory;
  for (basalt::TimedPose& pose : aligned_right) pose.t_ns *= 2;
  basalt::TimeSyncModel sync;
  sync.enabled = true;
  sync.type = "affine";
  sync.scale = 2.0;
  const basalt::MapAlignmentEvaluationOutput output =
      basalt::evaluateMapAlignmentMetrics(left, right, trajectory, trajectory,
                                          aligned_right,
                                          makeCrossReprojection(), sync);

  EXPECT_EQ(output.report.at("format"), "basalt_map_alignment_evaluation_v1");
  const auto& continuity = output.report.at("trajectory_continuity");
  EXPECT_TRUE(continuity.at("left").at("available").get<bool>());
  EXPECT_NEAR(continuity.at("right").at("nominal_dt_s").get<double>(), 0.2,
              1e-12);
  EXPECT_EQ(continuity.at("right").at("timebase"),
            "aligned_and_synchronized_to_left");
  EXPECT_DOUBLE_EQ(output.report.at("sync").at("scale").get<double>(), 2.0);
  EXPECT_LT(continuity.at("left")
                .at("metrics")
                .at("translation_prediction_residual_m")
                .at("max")
                .get<double>(),
            1e-12);
  EXPECT_LT(continuity.at("left")
                .at("metrics")
                .at("rotation_prediction_residual_deg")
                .at("max")
                .get<double>(),
            1e-10);

  const auto& self = output.report.at("self_reprojection_consistency");
  EXPECT_EQ(self.at("left").at("overall").at("valid_corners"), 40);
  EXPECT_LT(self.at("left").at("overall").at("rmse_px").get<double>(), 1e-12);
  EXPECT_EQ(self.at("left").at("by_camera").size(), 1);
  EXPECT_EQ(self.at("left").at("by_tag").size(), 1);

  const auto& cross = output.report.at("map_alignment_cross_reprojection");
  const auto& left_histogram = cross.at("right_map_tag_to_left_detection")
                                   .at("overall")
                                   .at("histogram_px");
  EXPECT_EQ(left_histogram.at("counts").at(0), 1);
  EXPECT_EQ(left_histogram.at("counts").at(1), 1);
  EXPECT_EQ(left_histogram.at("counts").at(3), 1);
  EXPECT_EQ(left_histogram.at("overflow_count"), 1);
  EXPECT_EQ(cross.at("left_map_tag_to_right_detection")
                .at("overall")
                .at("projection_failed_corners"),
            1);
  EXPECT_NE(output.markdown.find("# Basalt Map Alignment Evaluation"),
            std::string::npos);
  EXPECT_NE(output.markdown.find("right map tag -> left detection"),
            std::string::npos);
}

TEST(MapAlignmentMetrics, UsesFinalTrajectoryAndMatchesWithinTolerance) {
  const basalt::PoseTrajectory trajectory = constantVelocityTrajectory();
  basalt::MapperMap left = makeMap(trajectory);
  basalt::MapperMap right = makeMap(trajectory);

  const Sophus::SE3d T_w_tag_9(Sophus::SO3d(), Eigen::Vector3d(0.2, -0.1, 5.0));
  left.apriltags.push_back({9, kTagSizeM, T_w_tag_9, 2, 2});
  addTagObservation(left, 9, T_w_tag_9, trajectory.front().t_ns + 500,
                    trajectory.front());
  addTagObservation(left, 9, T_w_tag_9, trajectory.front().t_ns + 2000,
                    trajectory.front());

  basalt::PoseTrajectory shifted = trajectory;
  for (basalt::TimedPose& pose : shifted) pose.T_w_i.translation().y() += 0.1;
  const basalt::MapAlignmentEvaluationOutput output =
      basalt::evaluateMapAlignmentMetrics(
          left, right, shifted, trajectory, trajectory,
          basalt::MapAlignmentResult{}, basalt::TimeSyncModel{});

  const auto& left_self =
      output.report.at("self_reprojection_consistency").at("left");
  EXPECT_EQ(left_self.at("by_tag").size(), 2);
  const auto tag_9 = std::find_if(
      left_self.at("by_tag").begin(), left_self.at("by_tag").end(),
      [](const nlohmann::json& value) { return value.at("tag_id") == 9; });
  ASSERT_NE(tag_9, left_self.at("by_tag").end());
  EXPECT_EQ(tag_9->at("total_observations"), 2);
  EXPECT_EQ(tag_9->at("evaluated_observations"), 1);
  EXPECT_EQ(tag_9->at("unmatched_pose_observations"), 1);
  EXPECT_GT(left_self.at("overall").at("rmse_px").get<double>(), 1.0);
  EXPECT_FALSE(output.report.at("map_alignment_cross_reprojection")
                   .at("combined")
                   .at("overall")
                   .at("available")
                   .get<bool>());
}

TEST(MapAlignmentMetrics, ExcludesSamplesAcrossTimestampGaps) {
  basalt::PoseTrajectory trajectory = constantVelocityTrajectory();
  for (size_t i = 5; i < trajectory.size(); ++i) {
    trajectory[i].t_ns += 1000000000LL;
  }
  const basalt::MapperMap map = makeMap(trajectory);
  const basalt::MapAlignmentEvaluationOutput output =
      basalt::evaluateMapAlignmentMetrics(
          map, map, trajectory, trajectory, trajectory,
          basalt::MapAlignmentResult{}, basalt::TimeSyncModel{});

  EXPECT_EQ(output.report.at("trajectory_continuity")
                .at("left")
                .at("gap_excluded_samples"),
            2);
}

TEST(MapAlignmentMetrics, MarksInsufficientInputsUnavailable) {
  const basalt::PoseTrajectory trajectory = constantVelocityTrajectory(3);
  const basalt::MapperMap empty_map;
  const basalt::MapAlignmentEvaluationOutput output =
      basalt::evaluateMapAlignmentMetrics(
          empty_map, empty_map, trajectory, trajectory, trajectory,
          basalt::MapAlignmentResult{}, basalt::TimeSyncModel{});

  EXPECT_FALSE(output.report.at("trajectory_continuity")
                   .at("left")
                   .at("available")
                   .get<bool>());
  EXPECT_FALSE(output.report.at("self_reprojection_consistency")
                   .at("left")
                   .at("overall")
                   .at("available")
                   .get<bool>());
  EXPECT_EQ(output.report.at("self_reprojection_consistency")
                .at("left")
                .at("overall")
                .at("rmse_px"),
            nullptr);
}

TEST(MapAlignmentMetrics, RejectsInvalidSmoothnessThreshold) {
  basalt::MapAlignmentEvaluationOptions options;
  options.smoothness_max_dt_factor = 1.0;
  EXPECT_THROW(
      basalt::evaluateMapAlignmentMetrics(
          basalt::MapperMap{}, basalt::MapperMap{}, basalt::PoseTrajectory{},
          basalt::PoseTrajectory{}, basalt::PoseTrajectory{},
          basalt::MapAlignmentResult{}, basalt::TimeSyncModel{}, options),
      std::invalid_argument);
}

}  // namespace
