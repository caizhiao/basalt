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

struct SyntheticAlignmentMaps {
  basalt::MapperMap reference;
  basalt::MapperMap target;
  Sophus::SE3d T_reference_from_target;
};

Eigen::Vector2d projectSyntheticPoint(const basalt::MapperMap& map,
                                      const Sophus::SE3d& T_w_c,
                                      const Eigen::Vector3d& p_w) {
  const Eigen::Vector3d p_c = T_w_c.inverse() * p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  Eigen::Vector2d pixel;
  if (!map.calibration.intrinsics[0].project(p_c_h, pixel))
    throw std::runtime_error("synthetic point is not projectable");
  return pixel;
}

std::array<Eigen::Vector3d, 4> syntheticTagCorners(double size_m) {
  return {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size_m, 0, 0),
          Eigen::Vector3d(size_m, size_m, 0), Eigen::Vector3d(0, size_m, 0)};
}

SyntheticAlignmentMaps makeSyntheticAlignmentMaps(bool one_sided_landmarks,
                                                  double feature_bias_px,
                                                  bool include_apriltag) {
  SyntheticAlignmentMaps maps;
  maps.T_reference_from_target =
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.03, 0.08)),
                   Eigen::Vector3d(0.25, -0.12, 0.08));

  Eigen::Vector4d intrinsics;
  intrinsics << 200.0, 200.0, 320.0, 240.0;
  basalt::GenericCamera<double> camera =
      basalt::GenericCamera<double>::fromString("pinhole");
  camera.variant = basalt::PinholeCamera<double>(intrinsics);
  for (basalt::MapperMap* map : {&maps.reference, &maps.target}) {
    map->calibration.intrinsics.push_back(camera);
    map->calibration.T_i_c.emplace_back();
    map->calibration.resolution.emplace_back(640, 480);
  }

  std::vector<Eigen::Vector3d> reference_points;
  for (size_t i = 0; i < 12; ++i) {
    const double x = -0.7 + 0.28 * static_cast<double>(i % 6);
    const double y = -0.45 + 0.45 * static_cast<double>((i / 3) % 3);
    const double z = 4.0 + 0.35 * static_cast<double>(i % 4);
    reference_points.emplace_back(x, y, z);
  }
  for (size_t i = 0; i < reference_points.size(); ++i) {
    const bool reference_has_landmark = !one_sided_landmarks || i >= 6;
    const bool target_has_landmark = !one_sided_landmarks || i < 6;
    if (reference_has_landmark) {
      maps.reference.landmarks.push_back(
          {static_cast<int64_t>(100 + i), reference_points[i], 3});
    }
    if (target_has_landmark) {
      maps.target.landmarks.push_back(
          {static_cast<int64_t>(200 + i),
           maps.T_reference_from_target.inverse() * reference_points[i], 3});
    }
  }

  for (size_t frame = 0; frame < 3; ++frame) {
    const int64_t t_ns = 1000 + static_cast<int64_t>(frame);
    const Sophus::SE3d T_reference_camera(
        Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.015 * frame, 0.0)),
        Eigen::Vector3d(0.18 * frame, 0.04 * frame, 0.0));
    const Sophus::SE3d T_target_camera =
        maps.T_reference_from_target.inverse() * T_reference_camera;
    maps.reference.keyframes.push_back({t_ns, T_reference_camera});
    maps.target.keyframes.push_back({t_ns, T_target_camera});

    basalt::MapperMapImage reference_image;
    basalt::MapperMapImage target_image;
    reference_image.tcid = {t_ns, 0};
    target_image.tcid = {t_ns, 0};
    for (size_t i = 0; i < reference_points.size(); ++i) {
      std::bitset<256> descriptor;
      for (size_t bit = 0; bit < 8; ++bit) descriptor.set(i * 8 + bit);
      Eigen::Vector2d reference_pixel = projectSyntheticPoint(
          maps.reference, T_reference_camera, reference_points[i]);
      Eigen::Vector2d target_pixel = projectSyntheticPoint(
          maps.target, T_target_camera,
          maps.T_reference_from_target.inverse() * reference_points[i]);
      if (one_sided_landmarks && i < 6) reference_pixel.x() += feature_bias_px;
      if (one_sided_landmarks && i >= 6) target_pixel.x() += feature_bias_px;
      reference_image.keypoints.corners.push_back(reference_pixel);
      target_image.keypoints.corners.push_back(target_pixel);
      reference_image.keypoints.corner_angles.push_back(0.0);
      target_image.keypoints.corner_angles.push_back(0.0);
      reference_image.keypoints.corner_descriptors.push_back(descriptor);
      target_image.keypoints.corner_descriptors.push_back(descriptor);
      reference_image.landmark_ids.push_back(
          (!one_sided_landmarks || i >= 6) ? static_cast<int64_t>(100 + i)
                                           : basalt::kInvalidMapperLandmarkId);
      target_image.landmark_ids.push_back(
          (!one_sided_landmarks || i < 6) ? static_cast<int64_t>(200 + i)
                                          : basalt::kInvalidMapperLandmarkId);
    }
    maps.reference.images.push_back(std::move(reference_image));
    maps.target.images.push_back(std::move(target_image));
  }

  if (include_apriltag) {
    constexpr double kTagSizeM = 0.3;
    const Sophus::SE3d T_reference_tag(
        Sophus::SO3d::exp(Eigen::Vector3d(0.04, -0.02, 0.01)),
        Eigen::Vector3d(-0.2, -0.15, 3.5));
    const Sophus::SE3d T_target_tag =
        maps.T_reference_from_target.inverse() * T_reference_tag;
    maps.reference.apriltags.push_back({7, kTagSizeM, T_reference_tag, 3, 3});
    maps.target.apriltags.push_back({7, kTagSizeM, T_target_tag, 3, 3});
    for (size_t frame = 0; frame < 3; ++frame) {
      basalt::MapperMapApriltagObservation reference_observation;
      basalt::MapperMapApriltagObservation target_observation;
      reference_observation.tag_id = 7;
      target_observation.tag_id = 7;
      reference_observation.tcid = maps.reference.images[frame].tcid;
      target_observation.tcid = maps.target.images[frame].tcid;
      for (size_t corner = 0; corner < 4; ++corner) {
        reference_observation.corners_px[corner] = projectSyntheticPoint(
            maps.reference, maps.reference.keyframes[frame].T_w_i,
            T_reference_tag * syntheticTagCorners(kTagSizeM)[corner]);
        target_observation.corners_px[corner] = projectSyntheticPoint(
            maps.target, maps.target.keyframes[frame].T_w_i,
            T_target_tag * syntheticTagCorners(kTagSizeM)[corner]);
      }
      maps.reference.apriltag_observations.push_back(reference_observation);
      maps.target.apriltag_observations.push_back(target_observation);
    }
  }
  return maps;
}

basalt::MapAlignmentOptions syntheticAlignmentOptions() {
  basalt::MapAlignmentOptions options;
  options.candidates_per_image = 3;
  options.bow_score_threshold = 0.0;
  options.min_descriptor_matches = 6;
  options.min_inliers = 6;
  options.min_reference_keyframes = 1;
  options.min_target_keyframes = 1;
  options.ransac_inlier_threshold_m = 0.02;
  options.feature_reprojection_gate_px = 12.0;
  options.feature_inlier_threshold_px = 8.0;
  options.min_common_apriltags = 1;
  options.min_projective_inliers = 6;
  options.min_projective_keyframes = 1;
  options.max_projective_observations_per_landmark = 3;
  options.min_projective_frame_separation_ns = 0;
  return options;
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

TEST(MapAlignment, UsesBidirectionalOneSidedLandmarks) {
  const SyntheticAlignmentMaps maps =
      makeSyntheticAlignmentMaps(true, 0.0, true);
  const basalt::MapAlignmentResult result = basalt::alignMapperMaps(
      maps.reference, maps.target, syntheticAlignmentOptions());

  expectPoseNear(result.T_reference_from_target, maps.T_reference_from_target,
                 1e-6);
  EXPECT_GE(result.reference_2d_target_3d.correspondences, 18u);
  EXPECT_GE(result.target_2d_reference_3d.correspondences, 18u);
  EXPECT_EQ(result.reference_2d_target_3d.inliers,
            result.reference_2d_target_3d.correspondences);
  EXPECT_EQ(result.target_2d_reference_3d.inliers,
            result.target_2d_reference_3d.correspondences);
  EXPECT_EQ(result.landmark_correspondences, 0u);
}

TEST(MapAlignment, StrongApriltagWeightDominatesBiasedFeatures) {
  const SyntheticAlignmentMaps maps =
      makeSyntheticAlignmentMaps(true, 6.0, true);
  basalt::MapAlignmentOptions weak_options = syntheticAlignmentOptions();
  weak_options.apriltag_weight = 1.0;
  basalt::MapAlignmentOptions strong_options = syntheticAlignmentOptions();
  strong_options.apriltag_weight = 20.0;

  const basalt::MapAlignmentResult weak =
      basalt::alignMapperMaps(maps.reference, maps.target, weak_options);
  const basalt::MapAlignmentResult strong =
      basalt::alignMapperMaps(maps.reference, maps.target, strong_options);
  const double weak_error =
      (maps.T_reference_from_target.inverse() * weak.T_reference_from_target)
          .log()
          .norm();
  const double strong_error =
      (maps.T_reference_from_target.inverse() * strong.T_reference_from_target)
          .log()
          .norm();

  EXPECT_LT(strong_error, weak_error);
  EXPECT_LT(strong.combined_apriltag_reprojection.rmse_px,
            weak.combined_apriltag_reprojection.rmse_px);
}

TEST(MapAlignment, RequiresApriltagInitializationWithoutLegacyFallback) {
  const SyntheticAlignmentMaps maps =
      makeSyntheticAlignmentMaps(false, 0.0, false);
  basalt::MapAlignmentOptions options = syntheticAlignmentOptions();
  options.use_apriltags = false;
  EXPECT_THROW(basalt::alignMapperMaps(maps.reference, maps.target, options),
               std::runtime_error);
}

TEST(MapAlignment, JointlyAlignsThreeMapsAndSharedTagPoses) {
  SyntheticAlignmentMaps maps = makeSyntheticAlignmentMaps(false, 0.0, true);
  basalt::MapperMap third = maps.reference;
  const Sophus::SE3d T_reference_from_third(
      Sophus::SO3d::exp(Eigen::Vector3d(-0.03, 0.02, -0.06)),
      Eigen::Vector3d(-0.18, 0.09, 0.04));
  for (auto& keyframe : third.keyframes)
    keyframe.T_w_i = T_reference_from_third.inverse() * keyframe.T_w_i;
  for (auto& landmark : third.landmarks)
    landmark.p_w = T_reference_from_third.inverse() * landmark.p_w;
  for (auto& tag : third.apriltags)
    tag.T_w_tag = T_reference_from_third.inverse() * tag.T_w_tag;

  const std::vector<basalt::NamedMapperMap> inputs = {
      {"head", std::cref(maps.reference)},
      {"left", std::cref(maps.target)},
      {"right", std::cref(third)}};
  const basalt::MultiMapAlignmentResult result =
      basalt::alignMapperMapSet(inputs, "head", syntheticAlignmentOptions());

  expectPoseNear(result.T_reference_from_group.at("head"), Sophus::SE3d());
  expectPoseNear(result.T_reference_from_group.at("left"),
                 maps.T_reference_from_target, 1e-6);
  expectPoseNear(result.T_reference_from_group.at("right"),
                 T_reference_from_third, 1e-6);
  ASSERT_EQ(result.T_reference_tag.size(), 1u);
  ASSERT_EQ(result.pairs.size(), 3u);
  EXPECT_EQ(result.pairs.at({"head", "left"}).alignment_method,
            "apriltag+global-projective-ba");
  EXPECT_GT(
      result.pairs.at({"head", "left"}).combined_feature_reprojection.inliers,
      0u);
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
