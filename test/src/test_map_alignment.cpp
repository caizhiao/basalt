#include <basalt/io/mapper_map_io.h>
#include <basalt/optimization/accumulator.h>
#include <basalt/serialization/headers_serialization.h>
#include <basalt/utils/map_alignment.h>
#include <basalt/utils/time_sync.h>

#include <limits>
#include <numeric>
#include <sstream>
#include <vector>

#include <cereal/archives/binary.hpp>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

namespace {

void expectPoseNear(const Sophus::SE3d& actual, const Sophus::SE3d& expected,
                    double tolerance = 1e-10) {
  EXPECT_LT((expected.inverse() * actual).log().norm(), tolerance);
}

TEST(MapAlignment, RecoversKnownRigidTransformWithoutScale) {
  const Sophus::SE3d expected(
      Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.1, 0.35)),
      Eigen::Vector3d(1.2, -0.7, 0.4));
  const std::vector<Eigen::Vector3d> target_points = {
      {0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}, {1, 2, 3}};
  std::vector<basalt::MapAlignmentCorrespondence> correspondences;
  for (size_t i = 0; i < target_points.size(); ++i) {
    basalt::MapAlignmentCorrespondence corr;
    corr.p_target = target_points[i];
    corr.p_reference = expected * target_points[i];
    correspondences.push_back(corr);
  }
  std::vector<size_t> indices(correspondences.size());
  std::iota(indices.begin(), indices.end(), 0);

  const Sophus::SE3d actual =
      basalt::estimateRigidTransform(correspondences, indices);
  expectPoseNear(actual, expected);
}

TEST(MapAlignment, WeightedEstimateSuppressesBadCorrespondence) {
  const Sophus::SE3d expected(
      Sophus::SO3d::exp(Eigen::Vector3d(-0.1, 0.15, 0.2)),
      Eigen::Vector3d(-0.4, 0.8, 1.1));
  std::vector<basalt::MapAlignmentCorrespondence> correspondences(5);
  const std::vector<Eigen::Vector3d> target_points = {
      {0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 1}};
  for (size_t i = 0; i < target_points.size(); ++i) {
    correspondences[i].p_target = target_points[i];
    correspondences[i].p_reference = expected * target_points[i];
  }
  correspondences.back().p_reference += Eigen::Vector3d(5, -3, 2);
  std::vector<size_t> indices(correspondences.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::vector<double> weights(indices.size(), 1.0);
  weights.back() = 1e-12;

  const Sophus::SE3d actual =
      basalt::estimateRigidTransform(correspondences, indices, &weights);
  expectPoseNear(actual, expected, 1e-10);
}

TEST(MapperMapIo, RoundTripsApriltagObservationsInVersion3) {
  basalt::MapperMap input;
  basalt::MapperMapApriltag tag;
  tag.id = 17;
  tag.size_m = 0.16;
  tag.T_w_tag =
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.1, -0.2, 0.05)),
                   Eigen::Vector3d(1.0, 2.0, 3.0));
  tag.observation_count = 1;
  tag.frame_count = 3;
  input.apriltags.push_back(tag);
  basalt::MapperMapApriltagObservation observation;
  observation.tag_id = tag.id;
  observation.tcid = {1234, 1};
  observation.corners_px = {Eigen::Vector2d(10, 20), Eigen::Vector2d(30, 20),
                            Eigen::Vector2d(30, 40), Eigen::Vector2d(10, 40)};
  input.apriltag_observations.push_back(observation);

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  {
    cereal::BinaryOutputArchive archive(stream);
    archive(input);
  }

  basalt::MapperMap output;
  {
    cereal::BinaryInputArchive archive(stream);
    archive(output);
  }
  ASSERT_EQ(output.version, basalt::kMapperMapFormatVersion);
  ASSERT_EQ(output.apriltags.size(), 1u);
  EXPECT_EQ(output.apriltags[0].id, tag.id);
  EXPECT_DOUBLE_EQ(output.apriltags[0].size_m, tag.size_m);
  expectPoseNear(output.apriltags[0].T_w_tag, tag.T_w_tag);
  EXPECT_EQ(output.apriltags[0].observation_count, tag.observation_count);
  EXPECT_EQ(output.apriltags[0].frame_count, tag.frame_count);
  ASSERT_EQ(output.apriltag_observations.size(), 1u);
  EXPECT_EQ(output.apriltag_observations[0].tag_id, observation.tag_id);
  EXPECT_EQ(output.apriltag_observations[0].tcid, observation.tcid);
  for (size_t i = 0; i < 4; ++i)
    EXPECT_EQ(output.apriltag_observations[0].corners_px[i],
              observation.corners_px[i]);
}

TEST(MapperMapIo, ReadsVersion2WithoutApriltagObservations) {
  basalt::MapperMap input;
  input.version = 2;
  input.apriltags.emplace_back();
  input.apriltag_observations.emplace_back();

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  {
    cereal::BinaryOutputArchive archive(stream);
    archive(input);
  }
  basalt::MapperMap output;
  {
    cereal::BinaryInputArchive archive(stream);
    archive(output);
  }
  EXPECT_EQ(output.version, 2u);
  EXPECT_EQ(output.apriltags.size(), 1u);
  EXPECT_TRUE(output.apriltag_observations.empty());
}

TEST(MapperMapIo, ReadsVersion1WithoutApriltags) {
  basalt::MapperMap input;
  input.version = 1;
  input.apriltags.emplace_back();

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  {
    cereal::BinaryOutputArchive archive(stream);
    archive(input);
  }

  basalt::MapperMap output;
  {
    cereal::BinaryInputArchive archive(stream);
    archive(output);
  }
  EXPECT_EQ(output.version, 1u);
  EXPECT_TRUE(output.apriltags.empty());
}

TEST(MapperMapIo, RejectsUnknownFormatVersion) {
  basalt::MapperMap map;
  map.version = basalt::kMapperMapFormatVersion + 1;
  EXPECT_THROW(basalt::validateMapperMap(map, "test map"), std::runtime_error);
}

TEST(TimeSync, IdentityAndOffsetMapTargetToReference) {
  const basalt::TimeSyncModel identity;
  EXPECT_EQ(basalt::mapTargetToReference(123456789, identity), 123456789);

  const nlohmann::json model = {{"type", "offset"},
                                {"scale", 1.0},
                                {"offset_ns", -1343249000LL},
                                {"target_anchor_ns", 1783756002880854000LL},
                                {"reference_anchor_ns", 1783756001537605000LL}};
  const basalt::TimeSyncModel sync = basalt::parseTimeSyncModel(model, true);
  EXPECT_EQ(basalt::mapTargetToReference(1783756002880854000LL, sync),
            1783756001537605000LL);
}

TEST(TimeSync, AffineUsesAnchorsWithoutIntegerOverflow) {
  basalt::TimeSyncModel sync;
  sync.enabled = true;
  sync.type = "affine";
  sync.scale = 2.0;
  sync.target_anchor_ns = std::numeric_limits<int64_t>::min() + 100;
  sync.reference_anchor_ns = 1000;
  EXPECT_EQ(basalt::mapTargetToReference(
                std::numeric_limits<int64_t>::min() + 110, sync),
            1020);
}

TEST(TimeSync, RejectsInvalidAndOverflowingModels) {
  const nlohmann::json invalid = {{"type", "affine"},
                                  {"scale", 0.0},
                                  {"offset_ns", 0},
                                  {"target_anchor_ns", 0},
                                  {"reference_anchor_ns", 0}};
  EXPECT_THROW(basalt::parseTimeSyncModel(invalid, true), std::runtime_error);

  basalt::TimeSyncModel overflow;
  overflow.enabled = true;
  overflow.type = "offset";
  overflow.offset_ns = 1;
  EXPECT_THROW(basalt::mapTargetToReference(std::numeric_limits<int64_t>::max(),
                                            overflow),
               std::runtime_error);
}

TEST(TimeSync, ComparesEffectiveOffsetModels) {
  basalt::TimeSyncModel lhs;
  lhs.enabled = true;
  lhs.type = "offset";
  lhs.offset_ns = -42;

  basalt::TimeSyncModel rhs = lhs;
  rhs.target_anchor_ns = 100;
  rhs.reference_anchor_ns = 58;
  EXPECT_TRUE(basalt::equivalentTimeSyncModels(lhs, rhs));

  rhs.offset_ns = -41;
  EXPECT_FALSE(basalt::equivalentTimeSyncModels(lhs, rhs));
}

TEST(SparseHashAccumulator, ReusesSparseMatrixAcrossDampedSolves) {
  basalt::SparseHashAccumulator<double> accumulator;
  accumulator.reset(12);

  Eigen::Matrix<double, 6, 6> diagonal0 =
      4.0 * Eigen::Matrix<double, 6, 6>::Identity();
  Eigen::Matrix<double, 6, 6> diagonal1 =
      3.0 * Eigen::Matrix<double, 6, 6>::Identity();
  Eigen::Matrix<double, 6, 6> off_diagonal =
      0.25 * Eigen::Matrix<double, 6, 6>::Identity();
  accumulator.addH<6, 6>(0, 0, diagonal0);
  accumulator.addH<6, 6>(6, 6, diagonal1);
  accumulator.addH<6, 6>(0, 6, off_diagonal);
  accumulator.addH<6, 6>(6, 0, off_diagonal);

  Eigen::Matrix<double, 6, 1> b0;
  Eigen::Matrix<double, 6, 1> b1;
  b0 << 1, 2, 3, 4, 5, 6;
  b1 << -1, -2, -3, -4, -5, -6;
  accumulator.addB<6>(0, b0);
  accumulator.addB<6>(6, b1);
  accumulator.setup_solver();

  const Eigen::VectorXd damping = Eigen::VectorXd::Constant(12, 0.1);
  const Eigen::VectorXd first = accumulator.solve(&damping);
  const Eigen::VectorXd second = accumulator.solve(&damping);

  Eigen::Matrix<double, 12, 12> dense = Eigen::Matrix<double, 12, 12>::Zero();
  dense.block<6, 6>(0, 0) = diagonal0;
  dense.block<6, 6>(6, 6) = diagonal1;
  dense.block<6, 6>(0, 6) = off_diagonal;
  dense.block<6, 6>(6, 0) = off_diagonal;
  dense.diagonal().array() += 0.1;
  Eigen::Matrix<double, 12, 1> b;
  b << b0, b1;
  const Eigen::VectorXd expected = dense.ldlt().solve(b);

  EXPECT_TRUE(first.isApprox(expected, 1e-10));
  EXPECT_TRUE(second.isApprox(expected, 1e-10));
}

}  // namespace
