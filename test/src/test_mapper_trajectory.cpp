#include <basalt/utils/mapper_trajectory.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include <gtest/gtest.h>

namespace {

basalt::TimedPose pose(int64_t t_ns, const Sophus::SE3d& T_w_i) {
  basalt::TimedPose result;
  result.t_ns = t_ns;
  result.T_w_i = T_w_i;
  return result;
}

void expectPoseNear(const Sophus::SE3d& actual, const Sophus::SE3d& expected,
                    double tolerance = 1e-12) {
  EXPECT_LT((expected.inverse() * actual).log().norm(), tolerance);
}

TEST(MapperTrajectoryTest, IdentityCorrectionPreservesTrajectory) {
  basalt::PoseTrajectory vio;
  for (int i = 0; i < 5; ++i) {
    vio.push_back(
        pose(i * 100, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(i, 0, 0))));
  }
  basalt::PoseTrajectory keyframes = {vio[1], vio[3]};

  const basalt::PoseTrajectory recovered =
      basalt::recoverFullRateTrajectory(vio, keyframes, 0);

  ASSERT_EQ(recovered.size(), vio.size());
  for (size_t i = 0; i < vio.size(); ++i) {
    EXPECT_EQ(recovered[i].t_ns, vio[i].t_ns);
    expectPoseNear(recovered[i].T_w_i, vio[i].T_w_i);
  }
}

TEST(MapperTrajectoryTest, InterpolatesCorrectionsAndUsesBoundaryAnchors) {
  basalt::PoseTrajectory vio;
  for (int i = 0; i < 5; ++i) {
    vio.push_back(pose(i * 100, Sophus::SE3d()));
  }

  const Sophus::SE3d C0(Sophus::SO3d(), Eigen::Vector3d(1, 0, 0));
  const Sophus::SE3d C1(Sophus::SO3d(), Eigen::Vector3d(3, 0, 0));
  basalt::PoseTrajectory keyframes = {pose(100, C0), pose(300, C1)};

  const basalt::PoseTrajectory recovered =
      basalt::recoverFullRateTrajectory(vio, keyframes, 0);

  expectPoseNear(recovered[0].T_w_i, C0);
  expectPoseNear(recovered[1].T_w_i, C0);
  expectPoseNear(recovered[2].T_w_i,
                 Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(2, 0, 0)));
  expectPoseNear(recovered[3].T_w_i, C1);
  expectPoseNear(recovered[4].T_w_i, C1);
}

TEST(MapperTrajectoryTest, MatchesKeyframesWithinTimestampTolerance) {
  basalt::PoseTrajectory vio = {pose(1000, Sophus::SE3d()),
                                pose(2000, Sophus::SE3d()),
                                pose(3000, Sophus::SE3d())};
  basalt::PoseTrajectory keyframes = {pose(1001, Sophus::SE3d()),
                                      pose(2999, Sophus::SE3d())};

  EXPECT_NO_THROW(basalt::recoverFullRateTrajectory(vio, keyframes, 1));
  EXPECT_THROW(basalt::recoverFullRateTrajectory(vio, keyframes, 0),
               std::runtime_error);
}

TEST(MapperTrajectoryTest, RejectsInsufficientOrNonMonotonicInput) {
  basalt::PoseTrajectory vio = {pose(100, Sophus::SE3d()),
                                pose(200, Sophus::SE3d())};
  basalt::PoseTrajectory one_keyframe = {pose(100, Sophus::SE3d())};
  EXPECT_THROW(basalt::recoverFullRateTrajectory(vio, one_keyframe, 0),
               std::runtime_error);

  basalt::PoseTrajectory unordered = {pose(200, Sophus::SE3d()),
                                      pose(100, Sophus::SE3d())};
  basalt::PoseTrajectory keyframes = {pose(100, Sophus::SE3d()),
                                      pose(200, Sophus::SE3d())};
  EXPECT_THROW(basalt::recoverFullRateTrajectory(unordered, keyframes, 0),
               std::runtime_error);
}

TEST(MapperTrajectoryTest, ParsesAndWritesTumTrajectory) {
  std::istringstream input(
      "# timestamp tx ty tz qx qy qz qw\n"
      "1.000000001 1 2 3 0 0 0 2\n"
      "1.000000101 4 5 6 0 0 0 1\n");
  const basalt::PoseTrajectory trajectory =
      basalt::readTumTrajectory(input, "test trajectory");

  ASSERT_EQ(trajectory.size(), 2u);
  EXPECT_EQ(trajectory[0].t_ns, 1000000001LL);
  EXPECT_NEAR(trajectory[0].T_w_i.unit_quaternion().norm(), 1.0, 1e-15);

  std::ostringstream output;
  basalt::writeTumTrajectory(output, trajectory);
  std::istringstream round_trip_input(output.str());
  const basalt::PoseTrajectory round_trip =
      basalt::readTumTrajectory(round_trip_input, "round trip");
  ASSERT_EQ(round_trip.size(), trajectory.size());
  EXPECT_EQ(round_trip[0].t_ns, trajectory[0].t_ns);
  expectPoseNear(round_trip[1].T_w_i, trajectory[1].T_w_i);
}

TEST(MapperTrajectoryTest, IgnoresKeyframesOutsideVioTimeRange) {
  basalt::PoseTrajectory vio = {pose(100, Sophus::SE3d()),
                                pose(200, Sophus::SE3d()),
                                pose(300, Sophus::SE3d())};
  basalt::PoseTrajectory keyframes = {
      pose(0, Sophus::SE3d()),
      pose(100, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1, 0, 0))),
      pose(300, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(3, 0, 0))),
      pose(400, Sophus::SE3d())};

  size_t anchors_used = 0;
  const basalt::PoseTrajectory recovered =
      basalt::recoverFullRateTrajectory(vio, keyframes, 0, &anchors_used);

  EXPECT_EQ(anchors_used, 2u);
  expectPoseNear(recovered.front().T_w_i,
                 Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1, 0, 0)));
  expectPoseNear(recovered.back().T_w_i,
                 Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(3, 0, 0)));
}

TEST(MapperTrajectoryTest, WritesEurocWithNanosecondTimestamp) {
  basalt::PoseTrajectory trajectory = {
      pose(123, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1, 2, 3)))};

  std::ostringstream output;
  basalt::writeEurocTrajectory(output, trajectory);

  EXPECT_NE(output.str().find("#timestamp [ns]"), std::string::npos);
  EXPECT_NE(output.str().find("\n123,"), std::string::npos);
}

TEST(MapperTrajectoryTest, RejectsMalformedTumTrajectory) {
  std::istringstream malformed("1.0 0 0\n");
  EXPECT_THROW(basalt::readTumTrajectory(malformed, "malformed"),
               std::runtime_error);

  std::istringstream invalid_quaternion("1.0 0 0 0 0 0 0 0\n");
  EXPECT_THROW(
      basalt::readTumTrajectory(invalid_quaternion, "invalid quaternion"),
      std::runtime_error);

  std::istringstream duplicate(
      "1.0 0 0 0 0 0 0 1\n"
      "1.0 0 0 0 0 0 0 1\n");
  EXPECT_THROW(basalt::readTumTrajectory(duplicate, "duplicate"),
               std::runtime_error);
}

TEST(MapperTrajectoryTest, SmoothingPreservesStaticTrajectoryAndTimestamps) {
  basalt::PoseTrajectory trajectory;
  for (int i = 0; i < 30; ++i) {
    trajectory.push_back(
        pose(i * 33333333LL,
             Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1.0, -2.0, 0.5))));
  }
  basalt::PoseTrajectory keyframes = {trajectory[0], trajectory[10],
                                      trajectory[20], trajectory[29]};

  basalt::MapperTrajectorySmoothingDiagnostics diagnostics;
  const basalt::PoseTrajectory smoothed =
      basalt::smoothMapperTrajectory(trajectory, keyframes, {}, &diagnostics);

  ASSERT_EQ(smoothed.size(), trajectory.size());
  for (size_t i = 0; i < trajectory.size(); ++i) {
    EXPECT_EQ(smoothed[i].t_ns, trajectory[i].t_ns);
    expectPoseNear(smoothed[i].T_w_i, trajectory[i].T_w_i, 1e-9);
  }
  EXPECT_TRUE(diagnostics.converged);
  EXPECT_EQ(diagnostics.output_jump_count, 0u);
}

TEST(MapperTrajectoryTest, SmoothingRejectsIsolatedPoseJump) {
  basalt::PoseTrajectory truth;
  for (int i = 0; i < 90; ++i) {
    const double elapsed_s = i / 30.0;
    const Sophus::SO3d rotation =
        Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.2 * elapsed_s));
    truth.push_back(pose(
        i * 33333333LL,
        Sophus::SE3d(rotation,
                     Eigen::Vector3d(0.4 * elapsed_s, 0.05 * elapsed_s, 0.0))));
  }
  basalt::PoseTrajectory measured = truth;
  measured[45].T_w_i = Sophus::SE3d(
      Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.3)) * truth[45].T_w_i.so3(),
      truth[45].T_w_i.translation() + Eigen::Vector3d(0.3, -0.1, 0.05));

  basalt::PoseTrajectory keyframes;
  for (size_t i = 0; i < truth.size(); i += 7) keyframes.push_back(truth[i]);
  keyframes.push_back(truth.back());

  basalt::MapperTrajectorySmoothingOptions options;
  options.knot_interval_ns = 100000000;
  basalt::MapperTrajectorySmoothingDiagnostics diagnostics;
  const basalt::PoseTrajectory smoothed = basalt::smoothMapperTrajectory(
      measured, keyframes, options, &diagnostics);

  EXPECT_LT(
      (smoothed[45].T_w_i.translation() - truth[45].T_w_i.translation()).norm(),
      0.05);
  EXPECT_LT(
      (truth[45].T_w_i.so3().inverse() * smoothed[45].T_w_i.so3()).log().norm(),
      0.05);
  EXPECT_LT(diagnostics.output_jump_count, diagnostics.input_jump_count);
  EXPECT_LT(diagnostics.translation_rms_deviation_m, 0.05);
  EXPECT_LT(diagnostics.rotation_rms_deviation_deg, 2.0);
}

TEST(MapperTrajectoryTest, SmoothingPreservesSustainedDynamicMotion) {
  basalt::PoseTrajectory trajectory;
  for (int i = 0; i < 120; ++i) {
    const double elapsed_s = i / 30.0;
    const Eigen::Vector3d translation(0.2 * std::sin(5.0 * elapsed_s),
                                      0.1 * std::cos(4.0 * elapsed_s),
                                      0.03 * elapsed_s);
    const Sophus::SO3d rotation = Sophus::SO3d::exp(Eigen::Vector3d(
        0.15 * std::sin(4.0 * elapsed_s), 0.1 * std::cos(5.0 * elapsed_s),
        0.5 * std::sin(6.0 * elapsed_s)));
    trajectory.push_back(
        pose(i * 33333333LL, Sophus::SE3d(rotation, translation)));
  }
  basalt::PoseTrajectory keyframes;
  for (size_t i = 0; i + 1 < trajectory.size(); i += 7)
    keyframes.push_back(trajectory[i]);
  keyframes.push_back(trajectory.back());

  const basalt::PoseTrajectory smoothed =
      basalt::smoothMapperTrajectory(trajectory, keyframes);
  double translation_squared_error = 0.0;
  double rotation_squared_error = 0.0;
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const double translation_error =
        (smoothed[i].T_w_i.translation() - trajectory[i].T_w_i.translation())
            .norm();
    const double rotation_error =
        (trajectory[i].T_w_i.so3().inverse() * smoothed[i].T_w_i.so3())
            .log()
            .norm();
    translation_squared_error += translation_error * translation_error;
    rotation_squared_error += rotation_error * rotation_error;
  }
  EXPECT_LT(std::sqrt(translation_squared_error / trajectory.size()), 0.02);
  EXPECT_LT(std::sqrt(rotation_squared_error / trajectory.size()), 0.05);
}

TEST(MapperTrajectoryTest, SmoothingDoesNotBridgeTimestampGap) {
  basalt::PoseTrajectory trajectory;
  for (int i = 0; i < 12; ++i) {
    const int64_t timestamp =
        i < 6 ? i * 33333333LL : 1000000000LL + (i - 6) * 33333333LL;
    trajectory.push_back(pose(
        timestamp,
        Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.01 * i, 0.0, 0.0))));
  }
  basalt::PoseTrajectory keyframes = {trajectory[0], trajectory[5],
                                      trajectory[6], trajectory[11]};
  basalt::MapperTrajectorySmoothingDiagnostics diagnostics;
  const basalt::PoseTrajectory smoothed =
      basalt::smoothMapperTrajectory(trajectory, keyframes, {}, &diagnostics);

  EXPECT_EQ(diagnostics.segment_count, 2u);
  EXPECT_EQ(diagnostics.passthrough_segment_count, 2u);
  for (size_t i = 0; i < trajectory.size(); ++i)
    expectPoseNear(smoothed[i].T_w_i, trajectory[i].T_w_i);
}

TEST(MapperTrajectoryTest, SmoothingRejectsInvalidOptions) {
  basalt::PoseTrajectory trajectory;
  for (int i = 0; i < 8; ++i)
    trajectory.push_back(pose(i * 100, Sophus::SE3d()));
  basalt::MapperTrajectorySmoothingOptions options;
  options.knot_interval_ns = 0;
  EXPECT_THROW(basalt::smoothMapperTrajectory(trajectory, trajectory, options),
               std::invalid_argument);
  options = {};
  options.accel_huber_delta = -1.0;
  EXPECT_THROW(basalt::smoothMapperTrajectory(trajectory, trajectory, options),
               std::invalid_argument);
}

TEST(MapperTrajectoryTest, ParsesStrictNanosecondTimestamps) {
  std::istringstream input(
      "# format: basalt_image_timestamps_v1\n"
      "100\n"
      "200\n"
      "300\n");
  EXPECT_EQ(basalt::readNanosecondTimestamps(input, "timestamps"),
            (std::vector<int64_t>{100, 200, 300}));

  std::istringstream duplicate("100\n100\n");
  EXPECT_THROW(
      basalt::readNanosecondTimestamps(duplicate, "duplicate timestamps"),
      std::runtime_error);
  std::istringstream trailing("100 extra\n");
  EXPECT_THROW(
      basalt::readNanosecondTimestamps(trailing, "trailing timestamp data"),
      std::runtime_error);
}

TEST(MapperTrajectoryTest, ShortSegmentUsesSe3Interpolation) {
  basalt::PoseTrajectory trajectory;
  for (int i = 0; i < 4; ++i) {
    trajectory.push_back(
        pose(i * 100,
             Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.2 * i)),
                          Eigen::Vector3d(i, 0.0, 0.0))));
  }
  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, {50, 150, 250},
                                      true);

  ASSERT_EQ(products.image_rate.size(), 3u);
  EXPECT_EQ(products.resampling.method, "se3_interpolation");
  EXPECT_EQ(products.resampling.se3_interpolated_pose_count, 3u);
  EXPECT_NEAR(products.image_rate[0].T_w_i.translation().x(), 0.5, 1e-12);
  const Sophus::SO3d expected_rotation =
      Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.1));
  EXPECT_LT((expected_rotation.inverse() * products.image_rate[0].T_w_i.so3())
                .log()
                .norm(),
            1e-12);
}

TEST(MapperTrajectoryTest, ResamplingSkipsOutsideRangeAndTimestampGaps) {
  basalt::PoseTrajectory trajectory = {
      pose(0, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0, 0, 0))),
      pose(100, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1, 0, 0))),
      pose(1000, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(10, 0, 0))),
      pose(1100, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(11, 0, 0)))};
  const std::vector<int64_t> targets = {-10,  0,    50,   100, 500,
                                        1000, 1050, 1100, 1200};
  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, targets, false);

  ASSERT_EQ(products.image_rate.size(), 6u);
  EXPECT_EQ(products.resampling.skipped_before_range, 1u);
  EXPECT_EQ(products.resampling.skipped_after_range, 1u);
  EXPECT_EQ(products.resampling.skipped_gap, 1u);
  EXPECT_NEAR(products.image_rate[2].T_w_i.translation().x(), 1.0, 1e-12);
  EXPECT_NEAR(products.image_rate[3].T_w_i.translation().x(), 10.0, 1e-12);
}

TEST(MapperTrajectoryTest, ResamplingTrimsUnstableStartup) {
  constexpr int64_t kDtNs = 100000000;
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> targets;
  for (int i = 0; i < 30; ++i) {
    trajectory.push_back(
        pose(i * kDtNs,
             Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.1 * i, 0, 0))));
    targets.push_back(i * kDtNs);
  }
  trajectory[1].T_w_i.translation().x() = 2.0;

  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, targets, false);

  ASSERT_FALSE(products.image_rate.empty());
  EXPECT_EQ(products.resampling.startup_trim_status, "trimmed");
  EXPECT_TRUE(products.resampling.startup_stable_window_found);
  EXPECT_EQ(products.resampling.startup_trimmed_pose_count, 3u);
  EXPECT_EQ(products.image_rate.front().t_ns, 3 * kDtNs);
  EXPECT_EQ(products.resampling.startup_original_start_t_ns, 0);
  EXPECT_EQ(products.resampling.startup_kept_start_t_ns, 3 * kDtNs);
  EXPECT_EQ(products.resampling.written_pose_count, 27u);
  EXPECT_EQ(products.resampling.se3_interpolated_pose_count, 27u);
}

TEST(MapperTrajectoryTest, ResamplingKeepsStableStartup) {
  constexpr int64_t kDtNs = 100000000;
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> targets;
  for (int i = 0; i < 20; ++i) {
    trajectory.push_back(
        pose(i * kDtNs,
             Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.1 * i, 0, 0))));
    targets.push_back(i * kDtNs);
  }

  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, targets, false);

  EXPECT_EQ(products.resampling.startup_trim_status, "stable_from_start");
  EXPECT_TRUE(products.resampling.startup_stable_window_found);
  EXPECT_EQ(products.resampling.startup_trimmed_pose_count, 0u);
  EXPECT_EQ(products.image_rate.size(), trajectory.size());
}

TEST(MapperTrajectoryTest, StartupStableWindowDoesNotCrossGap) {
  constexpr int64_t kDtNs = 100000000;
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> targets;
  for (int i = 0; i < 6; ++i) {
    trajectory.push_back(
        pose(i * kDtNs,
             Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.1 * i, 0, 0))));
  }
  for (int i = 0; i < 16; ++i) {
    trajectory.push_back(pose(
        2000000000LL + i * kDtNs,
        Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.6 + 0.1 * i, 0, 0))));
  }
  for (const auto& value : trajectory) targets.push_back(value.t_ns);

  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, targets, false);

  EXPECT_EQ(products.resampling.startup_trim_status, "trimmed");
  EXPECT_EQ(products.resampling.startup_trimmed_pose_count, 6u);
  ASSERT_FALSE(products.image_rate.empty());
  EXPECT_EQ(products.image_rate.front().t_ns, 2000000000LL);
}

TEST(MapperTrajectoryTest, ResamplingKeepsTrajectoryWithoutStableWindow) {
  constexpr int64_t kDtNs = 100000000;
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> targets;
  for (int i = 0; i < 20; ++i) {
    trajectory.push_back(
        pose(i * kDtNs,
             Sophus::SE3d(Sophus::SO3d(),
                          Eigen::Vector3d(i % 2 == 0 ? 0.0 : 1.0, 0, 0))));
    targets.push_back(i * kDtNs);
  }

  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, trajectory, targets, false);

  EXPECT_EQ(products.resampling.startup_trim_status, "no_stable_window");
  EXPECT_FALSE(products.resampling.startup_stable_window_found);
  EXPECT_EQ(products.resampling.startup_trimmed_pose_count, 0u);
  EXPECT_EQ(products.image_rate.size(), trajectory.size());
}

TEST(MapperTrajectoryTest, SplineSamplesOriginalAndIntermediateTimestamps) {
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> targets;
  for (int i = 0; i < 30; ++i) {
    const int64_t t_ns = i * 33333333LL;
    trajectory.push_back(pose(
        t_ns, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(1.0, -2.0, 0.5))));
    targets.emplace_back(t_ns);
    if (i + 1 < 30) targets.emplace_back(t_ns + 16666666LL);
  }
  std::sort(targets.begin(), targets.end());
  basalt::PoseTrajectory keyframes = {trajectory[0], trajectory[10],
                                      trajectory[20], trajectory[29]};
  const basalt::MapperTrajectoryProducts products =
      basalt::buildMapperTrajectories(trajectory, keyframes, targets, true);

  ASSERT_EQ(products.image_rate.size(), targets.size());
  EXPECT_EQ(products.resampling.method, "continuous_spline");
  EXPECT_EQ(products.resampling.written_pose_count, targets.size());
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const auto it = std::lower_bound(
        products.image_rate.begin(), products.image_rate.end(),
        trajectory[i].t_ns, [](const basalt::TimedPose& value, int64_t t_ns) {
          return value.t_ns < t_ns;
        });
    ASSERT_NE(it, products.image_rate.end());
    ASSERT_EQ(it->t_ns, trajectory[i].t_ns);
    expectPoseNear(it->T_w_i, products.vio_rate[i].T_w_i, 1e-12);
  }
}

}  // namespace
