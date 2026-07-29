#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/apriltag.h>
#include <basalt/utils/nfr.h>
#include <basalt/vi_estimator/nfr_mapper.h>

#include <gtest/gtest.h>

#include <filesystem>

namespace {

basalt::Calibration<double> makeCalibration() {
  basalt::Calibration<double> calibration;
  Eigen::Vector4d intrinsics;
  intrinsics << 200.0, 200.0, 320.0, 240.0;
  basalt::GenericCamera<double> camera =
      basalt::GenericCamera<double>::fromString("pinhole");
  camera.variant = basalt::PinholeCamera<double>(intrinsics);
  calibration.intrinsics.push_back(camera);
  calibration.T_i_c.emplace_back();
  calibration.resolution.emplace_back(640, 480);
  return calibration;
}

void addPose(basalt::NfrMapper& mapper, int64_t t_ns,
             const Sophus::SE3d& T_w_i) {
  mapper.getFramePoses().emplace(t_ns,
                                 basalt::PoseStateWithLin<double>(t_ns, T_w_i));
}

basalt::RelPoseFactor makeFactor(int64_t t_i_ns, int64_t t_j_ns,
                                 const Sophus::SE3d& T_i_j,
                                 double information) {
  basalt::RelPoseFactor factor;
  factor.t_i_ns = t_i_ns;
  factor.t_j_ns = t_j_ns;
  factor.T_i_j = T_i_j;
  factor.cov_inv.setIdentity();
  factor.cov_inv *= information;
  return factor;
}

TEST(MapperRobustness, ApriltagRegistrationConfigRoundTrips) {
  basalt::VioConfig config;
  config.apriltag_allowed_ids = {100, 101, 109};
  config.vio_apriltag_localmap_online_registration_enabled = true;
  config.vio_apriltag_localmap_registration_min_frames = 7;
  config.vio_apriltag_localmap_registration_window_s = 0.8;
  config.vio_apriltag_localmap_registration_cluster_radius_m = 0.12;
  config.vio_apriltag_localmap_registration_max_rotation_deg = 8.0;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      "basalt_vio_config_apriltag_roundtrip.json";
  config.save(path.string());

  basalt::VioConfig loaded;
  loaded.load(path.string());
  EXPECT_EQ(loaded.apriltag_allowed_ids, config.apriltag_allowed_ids);
  EXPECT_TRUE(loaded.vio_apriltag_localmap_online_registration_enabled);
  EXPECT_EQ(loaded.vio_apriltag_localmap_registration_min_frames, 7);
  EXPECT_DOUBLE_EQ(loaded.vio_apriltag_localmap_registration_window_s, 0.8);
  EXPECT_DOUBLE_EQ(loaded.vio_apriltag_localmap_registration_cluster_radius_m,
                   0.12);
  EXPECT_DOUBLE_EQ(
      loaded.vio_apriltag_localmap_registration_max_rotation_deg, 8.0);
  std::filesystem::remove(path);
}

TEST(MapperRobustness, ApriltagAllowlistFiltersBeforePoseEstimation) {
  basalt::VioConfig config;
  config.mapper_apriltag_enabled = true;
  config.apriltag_allowed_ids = {7};
  basalt::NfrMapper mapper(makeCalibration(), config);
  addPose(mapper, 100, Sophus::SE3d());

  basalt::ApriltagDetection excluded;
  excluded.id = 8;
  mapper.add_apriltag_detections(100, 0, {excluded});

  EXPECT_TRUE(mapper.apriltag_observations.empty());
  EXPECT_EQ(mapper.apriltag_filtered_id_count, 1u);
  EXPECT_EQ(mapper.apriltag_unmapped_detection_count, 0u);
}

TEST(MapperRobustness, CovarianceChainUsesDirectAndReversedFactors) {
  basalt::VioConfig config;
  config.mapper_bootstrap_prior_mode = "covariance_chain";
  basalt::NfrMapper mapper(makeCalibration(), config);

  const Sophus::SE3d T_w_0;
  const Sophus::SE3d T_w_1(
      Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.03)),
      Eigen::Vector3d(0.1, 0.02, -0.01));
  const Sophus::SE3d T_w_2(
      Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.01, 0.05)),
      Eigen::Vector3d(0.22, 0.03, -0.02));
  addPose(mapper, 100, T_w_0);
  addPose(mapper, 200, T_w_1);
  addPose(mapper, 300, T_w_2);
  mapper.rel_pose_factors.push_back(
      makeFactor(100, 200, T_w_0.inverse() * T_w_1, 100.0));
  const basalt::RelPoseFactor reverse_input =
      makeFactor(300, 200, T_w_2.inverse() * T_w_1, 250.0);
  mapper.rel_pose_factors.push_back(reverse_input);

  const basalt::MapperPriorChainStats stats =
      mapper.replaceWithTemporalChainFactors();

  EXPECT_EQ(stats.original_factor_count, 2u);
  EXPECT_EQ(stats.chain_factor_count, 2u);
  EXPECT_EQ(stats.covariance_factor_count, 2u);
  EXPECT_EQ(stats.reversed_factor_count, 1u);
  EXPECT_EQ(stats.fallback_factor_count, 0u);
  ASSERT_EQ(mapper.rel_pose_factors.size(), 2u);
  EXPECT_LT(basalt::relPoseError(mapper.rel_pose_factors[0].T_i_j, T_w_0, T_w_1)
                .norm(),
            1e-12);
  EXPECT_LT(basalt::relPoseError(mapper.rel_pose_factors[1].T_i_j, T_w_1, T_w_2)
                .norm(),
            1e-12);
  for (const auto& factor : mapper.rel_pose_factors) {
    Eigen::SelfAdjointEigenSolver<Sophus::Matrix6d> solver(factor.cov_inv);
    EXPECT_EQ(solver.info(), Eigen::Success);
    EXPECT_TRUE(solver.eigenvalues().allFinite());
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
  }

  const Sophus::Vector6d delta =
      (Sophus::Vector6d() << 1e-5, -2e-5, 3e-5, 4e-6, -5e-6, 6e-6).finished();
  const Sophus::SE3d perturbed_T_w_2 = Sophus::se3_expd(delta) * T_w_2;
  const Sophus::Vector6d forward_error =
      basalt::relPoseError(reverse_input.T_i_j, perturbed_T_w_2, T_w_1);
  const basalt::RelPoseFactor& reversed = mapper.rel_pose_factors[1];
  const Sophus::Vector6d reversed_error =
      basalt::relPoseError(reversed.T_i_j, T_w_1, perturbed_T_w_2);
  const double forward_cost =
      forward_error.dot(reverse_input.cov_inv * forward_error);
  const double reversed_cost =
      reversed_error.dot(reversed.cov_inv * reversed_error);
  EXPECT_NEAR(reversed_cost, forward_cost, 1e-9);
}

TEST(MapperRobustness, CovarianceChainFallsBackForMissingEdge) {
  basalt::VioConfig config;
  config.mapper_bootstrap_prior_mode = "covariance_chain";
  config.mapper_bootstrap_chain_translation_std_m = 0.05;
  config.mapper_bootstrap_chain_rotation_std_deg = 2.0;
  basalt::NfrMapper mapper(makeCalibration(), config);
  addPose(mapper, 100, Sophus::SE3d());
  addPose(mapper, 200,
          Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.1, 0.0, 0.0)));

  const basalt::MapperPriorChainStats stats =
      mapper.replaceWithTemporalChainFactors();
  EXPECT_EQ(stats.covariance_factor_count, 0u);
  EXPECT_EQ(stats.fallback_factor_count, 1u);
  ASSERT_EQ(mapper.rel_pose_factors.size(), 1u);
  EXPECT_NEAR(mapper.rel_pose_factors[0].cov_inv(0, 0), 400.0, 1e-12);
}

basalt::FeatureTrack populateTrack(basalt::NfrMapper& mapper, bool dynamic) {
  basalt::FeatureTrack track;
  const Eigen::Vector3d p_w(0.0, 0.0, 4.0);
  for (int index = 0; index < 5; ++index) {
    const int64_t t_ns = 100 + 100 * index;
    const basalt::TimeCamId tcid(t_ns, 0);
    const Sophus::SE3d T_w_c = mapper.getFramePoses().at(t_ns).getPose();
    Eigen::Vector4d p_c;
    p_c << T_w_c.inverse() * p_w, 1.0;
    Eigen::Vector2d pixel;
    EXPECT_TRUE(mapper.calib.intrinsics[0].project(p_c, pixel));
    if (dynamic) pixel.y() += 10.0 * index;

    basalt::KeypointsData keypoints;
    keypoints.corners.push_back(pixel);
    Eigen::Vector4d bearing;
    EXPECT_TRUE(mapper.calib.intrinsics[0].unproject(pixel, bearing));
    keypoints.corners_3d.push_back(bearing);
    mapper.feature_corners.emplace(tcid, std::move(keypoints));
    track.emplace(tcid, 0);
  }
  return track;
}

TEST(MapperRobustness, TrackConsistencySeparatesStaticAndDynamicMotion) {
  basalt::VioConfig config;
  config.mapper_dynamic_track_filter_enabled = true;
  config.mapper_dynamic_track_min_evidence = 3;
  config.mapper_dynamic_track_reject_ratio = 0.25;
  config.mapper_dynamic_track_min_static_weight = 0.2;
  config.mapper_temporal_match_neighbors = 4;
  config.mapper_min_triangulation_dist = 0.04;
  config.mapper_pose_guided_epipolar_threshold = 1e-3;

  basalt::NfrMapper static_mapper(makeCalibration(), config);
  basalt::NfrMapper dynamic_mapper(makeCalibration(), config);
  for (int index = 0; index < 5; ++index) {
    const int64_t t_ns = 100 + 100 * index;
    const Sophus::SE3d pose(Sophus::SO3d(),
                            Eigen::Vector3d(0.05 * index, 0.0, 0.0));
    addPose(static_mapper, t_ns, pose);
    addPose(dynamic_mapper, t_ns, pose);
  }
  static_mapper.captureMotionPriorPoses();
  dynamic_mapper.captureMotionPriorPoses();

  const basalt::MapperTrackStaticScore static_score =
      static_mapper.evaluateTrackStaticConsistency(
          populateTrack(static_mapper, false));
  const basalt::MapperTrackStaticScore dynamic_score =
      dynamic_mapper.evaluateTrackStaticConsistency(
          populateTrack(dynamic_mapper, true));

  EXPECT_TRUE(static_score.sufficient_evidence);
  EXPECT_FALSE(static_score.rejected);
  EXPECT_DOUBLE_EQ(static_score.static_weight, 1.0);
  EXPECT_TRUE(dynamic_score.sufficient_evidence);
  EXPECT_TRUE(dynamic_score.rejected);
  EXPECT_DOUBLE_EQ(dynamic_score.static_weight, 0.0);
}

TEST(MapperRobustness, PureRotationHasNeutralInsufficientEvidence) {
  basalt::VioConfig config;
  config.mapper_dynamic_track_filter_enabled = true;
  basalt::NfrMapper mapper(makeCalibration(), config);
  for (int index = 0; index < 5; ++index) {
    const int64_t t_ns = 100 + 100 * index;
    addPose(
        mapper, t_ns,
        Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.01 * index, 0.0)),
                     Eigen::Vector3d::Zero()));
  }
  mapper.captureMotionPriorPoses();

  const basalt::MapperTrackStaticScore score =
      mapper.evaluateTrackStaticConsistency(populateTrack(mapper, false));
  EXPECT_FALSE(score.sufficient_evidence);
  EXPECT_FALSE(score.rejected);
  EXPECT_DOUBLE_EQ(score.static_weight, 1.0);
}

TEST(MapperRobustness, FrozenVioMapPreservesHostCameraCoordinates) {
  basalt::VioConfig config;
  basalt::NfrMapper mapper(makeCalibration(), config);
  const Sophus::SE3d T_w_i_host(
      Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.03)),
      Eigen::Vector3d(1.0, 2.0, 0.5));
  const Sophus::SE3d T_w_i_other(Sophus::SO3d(),
                                 Eigen::Vector3d(1.1, 2.0, 0.5));
  addPose(mapper, 100, T_w_i_host);
  addPose(mapper, 200, T_w_i_other);

  basalt::VioMapperTrack track;
  track.export_id = 5;
  track.vio_track_id = 99;
  track.host_tcid = basalt::TimeCamId(100, 0);
  track.p_c_host = Eigen::Vector3d(0.2, -0.1, 4.0);
  track.static_weight = 0.75;
  track.reprojection_rmse_px = 0.4;
  track.max_parallax_deg = 2.0;
  track.descriptor.set(11);
  for (const int64_t t_ns : {100, 200}) {
    const Sophus::SE3d T_w_c = mapper.getFramePoses().at(t_ns).getPose();
    const Eigen::Vector3d p_w = T_w_i_host * track.p_c_host;
    Eigen::Vector4d p_c_h;
    p_c_h << T_w_c.inverse() * p_w, 1.0;
    basalt::VioMapperTrackObservation observation;
    observation.tcid = basalt::TimeCamId(t_ns, 0);
    ASSERT_TRUE(
        mapper.calib.intrinsics[0].project(p_c_h, observation.point_px));
    observation.descriptor = track.descriptor;
    track.observations.emplace_back(std::move(observation));
  }
  track.observation_count = track.observations.size();
  basalt::VioMapperTrackPacket packet;
  packet.marginalization_t_ns = 100;
  packet.tracks.emplace_back(track);
  mapper.addVioMapperTrackPacket(packet);
  mapper.installFrozenVioMap();

  ASSERT_EQ(mapper.lmdb.numLandmarks(), 1u);
  ASSERT_EQ(mapper.feature_tracks.size(), 1u);
  EXPECT_DOUBLE_EQ(mapper.lmdb.getLandmarks().at(5).static_weight, 0.75);
  Eigen::aligned_vector<Eigen::Vector3d> points;
  std::vector<int> point_ids;
  mapper.get_current_points(points, point_ids);
  ASSERT_EQ(points.size(), track.observations.size());
  const Eigen::Vector3d expected_p_w = T_w_i_host * track.p_c_host;
  for (const Eigen::Vector3d& point : points) {
    EXPECT_TRUE(point.isApprox(expected_p_w, 1e-10));
  }

  const basalt::MapperMap map = basalt::createMapperMap("frozen-test", mapper);
  EXPECT_NO_THROW(basalt::validateMapperMap(map, "frozen-test"));
  EXPECT_EQ(map.landmarks.size(), 1u);

  const Sophus::SE3d shifted_host(
      T_w_i_host.so3(), T_w_i_host.translation() + Eigen::Vector3d::UnitX());
  mapper.getFramePoses().at(100) =
      basalt::PoseStateWithLin<double>(100, shifted_host);
  mapper.installFrozenVioMap();
  points.clear();
  point_ids.clear();
  mapper.get_current_points(points, point_ids);
  ASSERT_EQ(points.size(), track.observations.size());
  for (const Eigen::Vector3d& point : points) {
    EXPECT_TRUE(point.isApprox(shifted_host * track.p_c_host, 1e-10));
  }
}

TEST(MapperRobustness, PoseOnlyOptimizationUsesVioFactorsAndAnchorsGauge) {
  basalt::VioConfig config;
  config.mapper_use_factors = true;
  config.mapper_use_lm = false;
  basalt::NfrMapper mapper(makeCalibration(), config);
  addPose(mapper, 100, Sophus::SE3d());
  addPose(mapper, 200,
          Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.8, 0.0, 0.0)));
  addPose(mapper, 300,
          Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.2, 0.0, 0.0)));
  const Sophus::SE3d step(Sophus::SO3d(), Eigen::Vector3d(0.1, 0.0, 0.0));
  mapper.rel_pose_factors.emplace_back(makeFactor(100, 200, step, 400.0));
  mapper.rel_pose_factors.emplace_back(makeFactor(200, 300, step, 400.0));

  basalt::MapperOptimizationOptions options;
  options.use_visual = false;
  options.anchor_first_pose = true;
  options.prior_huber_thresh = 0.0;
  mapper.optimize(5, options);

  EXPECT_NEAR(mapper.getFramePoses().at(100).getPose().translation().x(), 0.0,
              1e-8);
  EXPECT_NEAR(mapper.getFramePoses().at(200).getPose().translation().x(), 0.1,
              1e-5);
  EXPECT_NEAR(mapper.getFramePoses().at(300).getPose().translation().x(), 0.2,
              1e-5);
}

TEST(MapperRobustness, VioLoopPnpPreservesSourceToTargetConvention) {
  basalt::VioConfig config;
  config.mapper_loop_closure_enabled = true;
  config.mapper_loop_min_time_separation_s = 1.0;
  config.mapper_loop_pnp_min_inliers = 4;
  config.mapper_loop_pnp_min_inlier_ratio = 0.5;
  config.mapper_loop_pnp_reproj_threshold_px = 2.0;
  config.mapper_loop_min_confirmed_keyframes = 1;
  config.mapper_num_frames_to_match = 10;
  config.mapper_frames_to_match_threshold = -1.0;
  config.mapper_max_hamming_distance = 70;
  config.mapper_second_best_test_ratio = 1.2;
  basalt::NfrMapper mapper(makeCalibration(), config);

  constexpr int64_t source_t_ns = 100;
  constexpr int64_t target_t_ns = 10000000100LL;
  const Sophus::SE3d T_w_i_source;
  const Sophus::SE3d T_w_i_target(
      Sophus::SO3d::exp(Eigen::Vector3d(0.02, -0.04, 0.03)),
      Eigen::Vector3d(0.25, -0.08, 0.04));
  addPose(mapper, source_t_ns, T_w_i_source);
  addPose(mapper, target_t_ns, T_w_i_target);

  const std::array<Eigen::Vector3d, 6> points_source = {
      Eigen::Vector3d(-0.5, -0.3, 4.0),
      Eigen::Vector3d(0.6, -0.4, 4.5),
      Eigen::Vector3d(-0.4, 0.5, 5.0),
      Eigen::Vector3d(0.5, 0.4, 5.5),
      Eigen::Vector3d(0.1, -0.1, 6.0),
      Eigen::Vector3d(-0.2, 0.2, 6.5)};
  basalt::VioMapperTrackPacket packet;
  packet.marginalization_t_ns = source_t_ns;
  for (size_t index = 0; index < points_source.size(); ++index) {
    basalt::VioMapperTrack track;
    track.export_id = static_cast<int64_t>(index);
    track.vio_track_id = static_cast<int64_t>(100 + index);
    track.host_tcid = basalt::TimeCamId(source_t_ns, 0);
    track.p_c_host = points_source[index];
    track.static_weight = 1.0;
    track.reprojection_rmse_px = 0.1;
    track.max_parallax_deg = 2.0;
    track.descriptor.set(index * 17);
    track.descriptor.set(200 + index);

    const std::array<std::pair<int64_t, Sophus::SE3d>, 2> frames = {
        std::make_pair(source_t_ns, T_w_i_source),
        std::make_pair(target_t_ns, T_w_i_target)};
    for (const auto& [t_ns, T_w_i] : frames) {
      Eigen::Vector4d p_c_h;
      p_c_h << T_w_i.inverse() * points_source[index], 1.0;
      basalt::VioMapperTrackObservation observation;
      observation.tcid = basalt::TimeCamId(t_ns, 0);
      ASSERT_TRUE(
          mapper.calib.intrinsics[0].project(p_c_h, observation.point_px));
      observation.descriptor = track.descriptor;
      track.observations.emplace_back(std::move(observation));
    }
    track.observation_count = track.observations.size();
    packet.tracks.emplace_back(std::move(track));
  }
  mapper.addVioMapperTrackPacket(packet);
  mapper.installFrozenVioMap();

  const basalt::VioPoseGraphStats stats =
      mapper.buildVioLoopClosureFactors();

  ASSERT_EQ(stats.loop_factor_count, 1u);
  ASSERT_EQ(mapper.rel_pose_factors.size(), 1u);
  const Sophus::SE3d expected_T_source_target =
      T_w_i_source.inverse() * T_w_i_target;
  EXPECT_LT(basalt::relPoseError(mapper.rel_pose_factors.front().T_i_j,
                                 T_w_i_source, T_w_i_target)
                .norm(),
            1e-5);
  EXPECT_TRUE(mapper.rel_pose_factors.front().T_i_j.matrix().isApprox(
      expected_T_source_target.matrix(), 1e-5));
}

}  // namespace
