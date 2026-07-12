#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/map_alignment.h>

#include <numeric>
#include <vector>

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

TEST(MapperMapIo, RejectsUnknownFormatVersion) {
  basalt::MapperMap map;
  map.version = basalt::kMapperMapFormatVersion + 1;
  EXPECT_THROW(basalt::validateMapperMap(map, "test map"), std::runtime_error);
}

}  // namespace
