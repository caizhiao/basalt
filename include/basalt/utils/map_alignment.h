#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <basalt/io/mapper_map_io.h>

namespace basalt {

struct MapAlignmentOptions {
  // Deprecated legacy BoW/3D-3D fields retained for source compatibility.
  // The projective alignment path does not consult them.
  size_t bow_num_bits = 16;
  size_t candidates_per_image = 30;
  double bow_score_threshold = 0.04;
  int max_hamming_distance = 70;
  double second_best_ratio = 1.2;
  size_t min_descriptor_matches = 12;
  size_t ransac_iterations = 2000;
  double ransac_inlier_threshold_m = 0.15;
  size_t min_inliers = 20;
  size_t min_reference_keyframes = 3;
  size_t min_target_keyframes = 3;
  double huber_delta_m = 0.10;
  double feature_reprojection_gate_px = 12.0;
  double feature_coarse_search_radius_px = 24.0;
  double feature_huber_delta_px = 3.0;
  double feature_inlier_threshold_px = 8.0;
  size_t min_projective_inliers = 30;
  size_t min_projective_keyframes = 5;
  size_t max_projective_observations_per_landmark = 8;
  size_t max_projective_observations_per_direction = 4000;
  int64_t min_projective_frame_separation_ns = 250000000;
  bool use_apriltags = true;
  size_t min_common_apriltags = 2;
  double apriltag_weight = 20.0;
  double apriltag_huber_delta_px = 3.0;
  double apriltag_reprojection_gate_px = 12.0;
  double apriltag_outlier_threshold_m = 0.15;
  size_t joint_refinement_iterations = 10;
};

struct MapAlignmentCorrespondence {
  Eigen::Vector3d p_reference;
  Eigen::Vector3d p_target;
  TimeCamId reference_image;
  TimeCamId target_image;
  int64_t reference_landmark_id = kInvalidMapperLandmarkId;
  int64_t target_landmark_id = kInvalidMapperLandmarkId;
};

struct MapAlignmentResult {
  Sophus::SE3d T_reference_from_target;
  std::vector<size_t> inlier_indices;
  size_t candidate_image_pairs = 0;
  size_t descriptor_matches = 0;
  size_t landmark_correspondences = 0;
  size_t reference_keyframes = 0;
  size_t target_keyframes = 0;
  double rmse_m = 0;
  double sim3_scale = 1;
  double gravity_axis_angle_rad = 0;
  std::string alignment_method = "landmarks";

  struct ReprojectionSummary {
    size_t observation_count = 0;
    size_t valid_corner_count = 0;
    size_t invalid_corner_count = 0;
    double rmse_px = 0;
    double mean_px = 0;
    double median_px = 0;
    double p90_px = 0;
    double p95_px = 0;
    double max_px = 0;
  };

  struct FeatureReprojectionSummary {
    size_t candidate_matches = 0;
    size_t correspondences = 0;
    size_t inliers = 0;
    size_t keyframes = 0;
    ReprojectionSummary inlier_reprojection;
  };

  struct ApriltagObservationResult {
    bool reference_side = true;
    int tag_id = -1;
    TimeCamId tcid;
    std::array<Eigen::Vector2d, 4> detected_px;
    std::array<Eigen::Vector2d, 4> projected_px;
    std::array<double, 4> corner_errors_px{};
    std::array<bool, 4> valid{};
    double rmse_px = 0;
  };

  struct ApriltagResult {
    int id = -1;
    double size_m = 0;
    Sophus::SE3d T_reference_tag;
    Sophus::SE3d T_reference_aligned_target_tag;
    double translation_error_m = 0;
    double rotation_error_rad = 0;
    double corner_rmse_m = 0;
    bool inlier = true;
    ReprojectionSummary reference_reprojection;
    ReprojectionSummary target_reprojection;
    ReprojectionSummary combined_reprojection;
  };

  std::vector<ApriltagResult> apriltags;
  Eigen::aligned_vector<ApriltagObservationResult> apriltag_observations;
  ReprojectionSummary reference_apriltag_reprojection;
  ReprojectionSummary target_apriltag_reprojection;
  ReprojectionSummary combined_apriltag_reprojection;
  FeatureReprojectionSummary reference_2d_target_3d;
  FeatureReprojectionSummary target_2d_reference_3d;
  FeatureReprojectionSummary combined_feature_reprojection;
};

struct NamedMapperMap {
  std::string group;
  std::reference_wrapper<const MapperMap> map;
};

struct MultiMapAlignmentResult {
  std::string reference_group;
  std::map<std::string, Sophus::SE3d> T_reference_from_group;
  std::map<int, Sophus::SE3d> T_reference_tag;
  std::map<std::pair<std::string, std::string>, MapAlignmentResult> pairs;
  size_t optimization_iterations = 0;
};

MapAlignmentResult alignMapperMaps(const MapperMap& reference,
                                   const MapperMap& target,
                                   const MapAlignmentOptions& options = {});

MultiMapAlignmentResult alignMapperMapSet(
    const std::vector<NamedMapperMap>& maps, const std::string& reference_group,
    const MapAlignmentOptions& options = {});

Sophus::SE3d estimateRigidTransform(
    const std::vector<MapAlignmentCorrespondence>& correspondences,
    const std::vector<size_t>& indices,
    const std::vector<double>* weights = nullptr);

}  // namespace basalt
