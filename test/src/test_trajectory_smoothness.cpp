#include <basalt/utils/trajectory_smoothness.h>

#include <stdexcept>

#include <gtest/gtest.h>

namespace {

basalt::PoseTrajectory constantMotionTrajectory(bool add_jump = false) {
  basalt::PoseTrajectory trajectory;
  constexpr int64_t kDtNs = 100000000;
  for (int i = 0; i < 10; ++i) {
    const double t = 0.1 * i;
    Eigen::Vector3d position(t, 0.0, 0.0);
    double angle = 0.2 * t;
    if (add_jump && i >= 5) {
      position.y() += 0.1;
      angle += 0.1;
    }
    basalt::TimedPose pose;
    pose.t_ns = i * kDtNs;
    pose.T_w_i = Sophus::SE3d(
        Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, angle)), position);
    trajectory.push_back(pose);
  }
  return trajectory;
}

TEST(TrajectorySmoothnessTest, ConstantMotionHasZeroResidual) {
  const auto result =
      basalt::analyzeTrajectorySmoothness(constantMotionTrajectory());
  for (size_t i = 0; i < result.valid.size(); ++i) {
    if (!result.valid[i]) continue;
    EXPECT_NEAR(result.translation_residual_m[i], 0.0, 1e-12);
    EXPECT_NEAR(result.rotation_residual_deg[i], 0.0, 1e-10);
  }
}

TEST(TrajectorySmoothnessTest, DetectsTranslationAndRotationJump) {
  const auto result =
      basalt::analyzeTrajectorySmoothness(constantMotionTrajectory(true));
  EXPECT_GT(result.translation_residual_m[4], 0.09);
  EXPECT_GT(result.rotation_residual_deg[4], 5.0);
}

TEST(TrajectorySmoothnessTest, ExcludesTimestampGap) {
  auto trajectory = constantMotionTrajectory();
  for (size_t i = 5; i < trajectory.size(); ++i) {
    trajectory[i].t_ns += 1000000000LL;
  }
  const auto result = basalt::analyzeTrajectorySmoothness(trajectory, 1.5);
  EXPECT_FALSE(result.valid[4]);
  EXPECT_FALSE(result.valid[5]);
  EXPECT_TRUE(result.valid[3]);
  EXPECT_TRUE(result.valid[6]);
}

TEST(TrajectorySmoothnessTest, RejectsInvalidArguments) {
  basalt::PoseTrajectory short_trajectory(3);
  EXPECT_THROW(basalt::analyzeTrajectorySmoothness(short_trajectory),
               std::invalid_argument);
  EXPECT_THROW(
      basalt::analyzeTrajectorySmoothness(constantMotionTrajectory(), 1.0),
      std::invalid_argument);
}

TEST(TrajectorySmoothnessTest, ComputesMetricStatistics) {
  const std::vector<double> values{1.0, 2.0, 3.0, 4.0, 100.0};
  const std::vector<bool> valid{true, true, true, true, false};
  const auto stats = basalt::trajectoryMetricStatistics(values, valid);
  EXPECT_EQ(stats.count, 4u);
  EXPECT_DOUBLE_EQ(stats.median, 2.5);
  EXPECT_DOUBLE_EQ(stats.max, 4.0);
}

}  // namespace
