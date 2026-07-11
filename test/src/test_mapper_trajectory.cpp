#include <basalt/utils/mapper_trajectory.h>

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

}  // namespace
