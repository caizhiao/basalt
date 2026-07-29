#include <basalt/utils/map_alignment.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <Eigen/Geometry>

#include <basalt/hash_bow/hash_bow.h>
#include <basalt/utils/keypoints.h>

namespace basalt {
namespace {

using LandmarkLookup = std::unordered_map<int64_t, Eigen::Vector3d>;
using ApriltagCorners = std::array<Eigen::Vector3d, 4>;

ApriltagCorners apriltagCorners(double size_m) {
  return {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size_m, 0, 0),
          Eigen::Vector3d(size_m, size_m, 0), Eigen::Vector3d(0, size_m, 0)};
}

struct CommonApriltag {
  const MapperMapApriltag* reference = nullptr;
  const MapperMapApriltag* target = nullptr;
  bool inlier = true;
};

std::vector<CommonApriltag> commonApriltags(const MapperMap& reference,
                                            const MapperMap& target) {
  std::unordered_map<int, const MapperMapApriltag*> reference_tags;
  for (const auto& tag : reference.apriltags)
    reference_tags.emplace(tag.id, &tag);
  std::vector<CommonApriltag> result;
  for (const auto& tag : target.apriltags) {
    const auto it = reference_tags.find(tag.id);
    if (it == reference_tags.end()) continue;
    const double tolerance =
        1e-6 * std::max({1.0, tag.size_m, it->second->size_m});
    if (std::abs(tag.size_m - it->second->size_m) > tolerance) {
      throw std::runtime_error("AprilTag " + std::to_string(tag.id) +
                               " has inconsistent sizes");
    }
    result.push_back({it->second, &tag, true});
  }
  std::sort(result.begin(), result.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.reference->id < rhs.reference->id;
  });
  return result;
}

std::vector<MapAlignmentCorrespondence> tagCorrespondences(
    const std::vector<CommonApriltag>& tags, bool inliers_only = false) {
  std::vector<MapAlignmentCorrespondence> result;
  for (const auto& tag : tags) {
    if (inliers_only && !tag.inlier) continue;
    const auto corners = apriltagCorners(tag.reference->size_m);
    for (const auto& corner : corners) {
      MapAlignmentCorrespondence correspondence;
      correspondence.p_reference = tag.reference->T_w_tag * corner;
      correspondence.p_target = tag.target->T_w_tag * corner;
      result.push_back(correspondence);
    }
  }
  return result;
}

Sophus::SE3d initializeFromApriltags(
    std::vector<CommonApriltag>& tags,
    std::vector<MapAlignmentCorrespondence>& inlier_correspondences,
    const MapAlignmentOptions& options) {
  size_t best_candidate = 0;
  size_t best_candidate_inliers = 0;
  double best_candidate_error = std::numeric_limits<double>::infinity();
  for (size_t candidate_index = 0; candidate_index < tags.size();
       ++candidate_index) {
    const Sophus::SE3d candidate =
        tags[candidate_index].reference->T_w_tag *
        tags[candidate_index].target->T_w_tag.inverse();
    size_t inliers = 0;
    double total_error = 0;
    for (const auto& tag : tags) {
      double squared_error = 0;
      for (const auto& corner : apriltagCorners(tag.reference->size_m)) {
        squared_error += (candidate * (tag.target->T_w_tag * corner) -
                          tag.reference->T_w_tag * corner)
                             .squaredNorm();
      }
      const double rms = std::sqrt(squared_error / 4.0);
      if (rms <= options.apriltag_outlier_threshold_m) {
        ++inliers;
        total_error += rms;
      }
    }
    if (inliers > best_candidate_inliers ||
        (inliers == best_candidate_inliers &&
         total_error < best_candidate_error)) {
      best_candidate = candidate_index;
      best_candidate_inliers = inliers;
      best_candidate_error = total_error;
    }
  }

  Sophus::SE3d transform = tags[best_candidate].reference->T_w_tag *
                           tags[best_candidate].target->T_w_tag.inverse();
  for (auto& tag : tags) {
    double squared_error = 0;
    for (const auto& corner : apriltagCorners(tag.reference->size_m)) {
      squared_error += (transform * (tag.target->T_w_tag * corner) -
                        tag.reference->T_w_tag * corner)
                           .squaredNorm();
    }
    tag.inlier =
        std::sqrt(squared_error / 4.0) <= options.apriltag_outlier_threshold_m;
  }
  inlier_correspondences = tagCorrespondences(tags, true);
  if (inlier_correspondences.size() < 3)
    throw std::runtime_error("common AprilTags are geometrically invalid");
  std::vector<size_t> indices(inlier_correspondences.size());
  std::iota(indices.begin(), indices.end(), 0);
  return estimateRigidTransform(inlier_correspondences, indices);
}

using PoseLookup = std::unordered_map<int64_t, Sophus::SE3d>;

PoseLookup poseLookup(const MapperMap& map) {
  PoseLookup result;
  for (const auto& keyframe : map.keyframes)
    result.emplace(keyframe.t_ns, keyframe.T_w_i);
  return result;
}

bool projectWorldPoint(const MapperMap& map, const PoseLookup& poses,
                       const TimeCamId& tcid, const Eigen::Vector3d& p_w,
                       Eigen::Vector2d& pixel) {
  const auto pose = poses.find(tcid.frame_id);
  if (pose == poses.end() || tcid.cam_id >= map.calibration.T_i_c.size() ||
      tcid.cam_id >= map.calibration.intrinsics.size())
    return false;
  const Eigen::Vector3d p_c =
      (pose->second * map.calibration.T_i_c[tcid.cam_id]).inverse() * p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  return p_c.allFinite() &&
         map.calibration.intrinsics[tcid.cam_id].project(p_c_h, pixel) &&
         pixel.allFinite();
}

MapAlignmentResult::ReprojectionSummary summarizeErrors(
    size_t observations, size_t invalid, std::vector<double> errors) {
  MapAlignmentResult::ReprojectionSummary result;
  result.observation_count = observations;
  result.invalid_corner_count = invalid;
  result.valid_corner_count = errors.size();
  if (errors.empty()) return result;
  double squared_sum = 0;
  for (double error : errors) squared_sum += error * error;
  result.rmse_px = std::sqrt(squared_sum / errors.size());
  result.mean_px =
      std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
  std::sort(errors.begin(), errors.end());
  const auto percentile = [&](double p) {
    const double index = p * static_cast<double>(errors.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(index));
    const size_t upper = static_cast<size_t>(std::ceil(index));
    const double alpha = index - lower;
    return (1.0 - alpha) * errors[lower] + alpha * errors[upper];
  };
  result.median_px = percentile(0.5);
  result.p90_px = percentile(0.9);
  result.p95_px = percentile(0.95);
  result.max_px = errors.back();
  return result;
}

struct FeatureObservation {
  bool reference_2d = true;
  TimeCamId tcid;
  size_t feature_index = 0;
  TimeCamId source_image;
  Eigen::Vector2d detected_px = Eigen::Vector2d::Zero();
  Eigen::Vector3d opposite_landmark = Eigen::Vector3d::Zero();
  int64_t opposite_landmark_id = kInvalidMapperLandmarkId;
  int descriptor_distance = 256;
  double initial_error_px = std::numeric_limits<double>::infinity();
};

using FeatureKey = std::pair<TimeCamId, size_t>;
using FeatureCandidateMap = std::map<FeatureKey, FeatureObservation>;

bool projectFeatureObservation(const MapperMap& reference,
                               const MapperMap& target,
                               const PoseLookup& reference_poses,
                               const PoseLookup& target_poses,
                               const FeatureObservation& observation,
                               const Sophus::SE3d& transform,
                               Eigen::Vector2d& projection) {
  if (observation.reference_2d) {
    return projectWorldPoint(reference, reference_poses, observation.tcid,
                             transform * observation.opposite_landmark,
                             projection);
  }
  return projectWorldPoint(target, target_poses, observation.tcid,
                           transform.inverse() * observation.opposite_landmark,
                           projection);
}

bool betterFeatureCandidate(const FeatureObservation& lhs,
                            const FeatureObservation& rhs) {
  if (lhs.descriptor_distance != rhs.descriptor_distance)
    return lhs.descriptor_distance < rhs.descriptor_distance;
  if (lhs.initial_error_px != rhs.initial_error_px)
    return lhs.initial_error_px < rhs.initial_error_px;
  if (lhs.opposite_landmark_id != rhs.opposite_landmark_id)
    return lhs.opposite_landmark_id < rhs.opposite_landmark_id;
  return lhs.source_image < rhs.source_image;
}

void retainBestFeatureCandidate(FeatureCandidateMap& candidates,
                                FeatureObservation observation) {
  const FeatureKey key{observation.tcid, observation.feature_index};
  const auto it = candidates.find(key);
  if (it == candidates.end()) {
    candidates.emplace(key, std::move(observation));
  } else if (betterFeatureCandidate(observation, it->second)) {
    it->second = std::move(observation);
  }
}

std::vector<FeatureObservation> uniqueFeatureObservations(
    const FeatureCandidateMap& candidates) {
  std::vector<FeatureObservation> ranked;
  ranked.reserve(candidates.size());
  for (const auto& entry : candidates) ranked.push_back(entry.second);
  std::sort(ranked.begin(), ranked.end(), betterFeatureCandidate);

  std::set<std::pair<TimeCamId, int64_t>> used_landmarks;
  std::vector<FeatureObservation> result;
  result.reserve(ranked.size());
  for (const FeatureObservation& observation : ranked) {
    if (used_landmarks
            .emplace(observation.tcid, observation.opposite_landmark_id)
            .second) {
      result.push_back(observation);
    }
  }
  std::sort(result.begin(), result.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.tcid, lhs.feature_index, lhs.opposite_landmark_id) <
           std::tie(rhs.tcid, rhs.feature_index, rhs.opposite_landmark_id);
  });
  return result;
}

Sophus::SE3d refineWithApriltagAndFeatureReprojection(
    const MapperMap& reference, const MapperMap& target,
    const std::vector<CommonApriltag>& tags,
    const std::vector<FeatureObservation>& reference_2d_target_3d,
    const std::vector<FeatureObservation>& target_2d_reference_3d,
    const MapAlignmentOptions& options, Sophus::SE3d transform) {
  if (tags.empty() || options.joint_refinement_iterations == 0)
    return transform;
  const PoseLookup reference_poses = poseLookup(reference);
  const PoseLookup target_poses = poseLookup(target);
  std::unordered_map<int, const CommonApriltag*> tag_lookup;
  for (const auto& tag : tags)
    if (tag.inlier) tag_lookup.emplace(tag.reference->id, &tag);

  std::unordered_map<int, std::array<size_t, 2>> tag_observation_counts;
  for (const auto& observation : reference.apriltag_observations)
    if (tag_lookup.count(observation.tag_id))
      ++tag_observation_counts[observation.tag_id][0];
  for (const auto& observation : target.apriltag_observations)
    if (tag_lookup.count(observation.tag_id))
      ++tag_observation_counts[observation.tag_id][1];
  size_t active_tags = 0;
  for (const auto& entry : tag_observation_counts)
    if (entry.second[0] + entry.second[1] > 0) ++active_tags;
  if (active_tags == 0) return transform;

  const size_t feature_directions =
      static_cast<size_t>(!reference_2d_target_3d.empty()) +
      static_cast<size_t>(!target_2d_reference_3d.empty());
  constexpr double kEpsilon = 1e-6;
  const auto huber_weight = [](double norm) {
    return norm <= 1.0 ? 1.0 : 1.0 / std::max(norm, 1e-12);
  };

  for (size_t iteration = 0; iteration < options.joint_refinement_iterations;
       ++iteration) {
    Sophus::Matrix6d H = Sophus::Matrix6d::Zero();
    Sophus::Vector6d b = Sophus::Vector6d::Zero();

    const auto accumulate_features =
        [&](const std::vector<FeatureObservation>& observations) {
          if (observations.empty()) return;
          const double base_weight =
              1.0 / (feature_directions * observations.size());
          for (const FeatureObservation& observation : observations) {
            Eigen::Vector2d projection;
            if (!projectFeatureObservation(reference, target, reference_poses,
                                           target_poses, observation, transform,
                                           projection))
              continue;
            const Eigen::Vector2d residual =
                (projection - observation.detected_px) /
                options.feature_huber_delta_px;
            Eigen::Matrix<double, 2, 6> J;
            bool valid = true;
            for (int column = 0; column < 6; ++column) {
              Sophus::Vector6d delta = Sophus::Vector6d::Zero();
              delta[column] = kEpsilon;
              Eigen::Vector2d perturbed;
              if (!projectFeatureObservation(
                      reference, target, reference_poses, target_poses,
                      observation, Sophus::SE3d::exp(delta) * transform,
                      perturbed)) {
                valid = false;
                break;
              }
              J.col(column) = (perturbed - projection) /
                              (kEpsilon * options.feature_huber_delta_px);
            }
            if (!valid) continue;
            const double weight = base_weight * huber_weight(residual.norm());
            H.noalias() += weight * J.transpose() * J;
            b.noalias() += weight * J.transpose() * residual;
          }
        };
    accumulate_features(reference_2d_target_3d);
    accumulate_features(target_2d_reference_3d);

    const auto accumulate_tag_observations = [&](const MapperMap& map,
                                                 const PoseLookup& poses,
                                                 bool reference_side) {
      for (const auto& observation : map.apriltag_observations) {
        const auto tag_it = tag_lookup.find(observation.tag_id);
        const auto count_it = tag_observation_counts.find(observation.tag_id);
        if (tag_it == tag_lookup.end() ||
            count_it == tag_observation_counts.end())
          continue;
        const size_t side = reference_side ? 0 : 1;
        const size_t side_observations = count_it->second[side];
        const size_t active_sides =
            static_cast<size_t>(count_it->second[0] > 0) +
            static_cast<size_t>(count_it->second[1] > 0);
        if (side_observations == 0 || active_sides == 0) continue;
        const CommonApriltag& tag = *tag_it->second;
        const auto corners = apriltagCorners(tag.reference->size_m);
        for (size_t corner = 0; corner < 4; ++corner) {
          const auto projection_at = [&](const Sophus::SE3d& candidate,
                                         Eigen::Vector2d& projection) {
            const Sophus::SE3d T_world_tag =
                reference_side ? candidate * tag.target->T_w_tag
                               : candidate.inverse() * tag.reference->T_w_tag;
            return projectWorldPoint(map, poses, observation.tcid,
                                     T_world_tag * corners[corner], projection);
          };
          Eigen::Vector2d projection;
          if (!projection_at(transform, projection)) continue;
          const Eigen::Vector2d residual =
              (projection - observation.corners_px[corner]) /
              options.apriltag_huber_delta_px;
          Eigen::Matrix<double, 2, 6> J;
          bool valid = true;
          for (int column = 0; column < 6; ++column) {
            Sophus::Vector6d delta = Sophus::Vector6d::Zero();
            delta[column] = kEpsilon;
            Eigen::Vector2d perturbed;
            if (!projection_at(Sophus::SE3d::exp(delta) * transform,
                               perturbed)) {
              valid = false;
              break;
            }
            J.col(column) = (perturbed - projection) /
                            (kEpsilon * options.apriltag_huber_delta_px);
          }
          if (!valid) continue;
          const double base_weight =
              options.apriltag_weight /
              (active_tags * active_sides * side_observations * 4.0);
          const double weight = base_weight * huber_weight(residual.norm());
          H.noalias() += weight * J.transpose() * J;
          b.noalias() += weight * J.transpose() * residual;
        }
      }
    };
    accumulate_tag_observations(reference, reference_poses, true);
    accumulate_tag_observations(target, target_poses, false);
    H.diagonal().array() += 1e-8;
    const Sophus::Vector6d increment = -H.ldlt().solve(b);
    if (!increment.allFinite()) break;
    transform = Sophus::SE3d::exp(increment) * transform;
    if (increment.lpNorm<Eigen::Infinity>() < 1e-8) break;
  }
  return transform;
}

struct FeatureEvaluation {
  MapAlignmentResult::FeatureReprojectionSummary summary;
  std::vector<double> inlier_errors;
  size_t invalid = 0;
};

FeatureEvaluation evaluateFeatureObservations(
    const MapperMap& reference, const MapperMap& target,
    const PoseLookup& reference_poses, const PoseLookup& target_poses,
    const std::vector<FeatureObservation>& observations,
    size_t candidate_matches, const Sophus::SE3d& transform,
    double inlier_threshold_px) {
  FeatureEvaluation result;
  result.summary.candidate_matches = candidate_matches;
  result.summary.correspondences = observations.size();
  std::set<int64_t> frames;
  for (const FeatureObservation& observation : observations) {
    Eigen::Vector2d projection;
    if (!projectFeatureObservation(reference, target, reference_poses,
                                   target_poses, observation, transform,
                                   projection)) {
      ++result.invalid;
      continue;
    }
    const double error = (projection - observation.detected_px).norm();
    if (error <= inlier_threshold_px) {
      result.inlier_errors.push_back(error);
      frames.insert(observation.tcid.frame_id);
    }
  }
  result.summary.inliers = result.inlier_errors.size();
  result.summary.keyframes = frames.size();
  result.summary.inlier_reprojection = summarizeErrors(
      result.summary.inliers, result.invalid, result.inlier_errors);
  return result;
}

LandmarkLookup landmarkLookup(const MapperMap& map) {
  LandmarkLookup result;
  result.reserve(map.landmarks.size());
  for (const auto& landmark : map.landmarks) {
    result.emplace(landmark.id, landmark.p_w);
  }
  return result;
}

bool nondegenerateSample(const std::vector<MapAlignmentCorrespondence>& corr,
                         const std::vector<size_t>& indices) {
  if (indices.size() != 3) return false;
  const Eigen::Vector3d target_cross =
      (corr[indices[1]].p_target - corr[indices[0]].p_target)
          .cross(corr[indices[2]].p_target - corr[indices[0]].p_target);
  const Eigen::Vector3d reference_cross =
      (corr[indices[1]].p_reference - corr[indices[0]].p_reference)
          .cross(corr[indices[2]].p_reference - corr[indices[0]].p_reference);
  return target_cross.squaredNorm() > 1e-8 &&
         reference_cross.squaredNorm() > 1e-8;
}

std::vector<size_t> selectInliers(
    const Sophus::SE3d& transform,
    const std::vector<MapAlignmentCorrespondence>& corr, double threshold,
    double* squared_error = nullptr) {
  std::vector<size_t> result;
  double error = 0;
  const double threshold_squared = threshold * threshold;
  for (size_t i = 0; i < corr.size(); ++i) {
    const double residual_squared =
        (transform * corr[i].p_target - corr[i].p_reference).squaredNorm();
    if (residual_squared <= threshold_squared) {
      result.push_back(i);
      error += residual_squared;
    }
  }
  if (squared_error) *squared_error = error;
  return result;
}

double estimateSim3Scale(const std::vector<MapAlignmentCorrespondence>& corr,
                         const std::vector<size_t>& inliers) {
  if (inliers.size() < 3) return 1.0;
  Eigen::Vector3d target_mean = Eigen::Vector3d::Zero();
  Eigen::Vector3d reference_mean = Eigen::Vector3d::Zero();
  for (size_t index : inliers) {
    target_mean += corr[index].p_target;
    reference_mean += corr[index].p_reference;
  }
  target_mean /= static_cast<double>(inliers.size());
  reference_mean /= static_cast<double>(inliers.size());

  const Sophus::SE3d rigid = estimateRigidTransform(corr, inliers);
  double numerator = 0;
  double denominator = 0;
  for (size_t index : inliers) {
    const Eigen::Vector3d target_centered = corr[index].p_target - target_mean;
    numerator += (corr[index].p_reference - reference_mean)
                     .dot(rigid.so3() * target_centered);
    denominator += target_centered.squaredNorm();
  }
  return denominator > 1e-12 ? numerator / denominator
                             : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

Sophus::SE3d estimateRigidTransform(
    const std::vector<MapAlignmentCorrespondence>& correspondences,
    const std::vector<size_t>& indices, const std::vector<double>* weights) {
  if (indices.size() < 3) {
    throw std::runtime_error("at least three correspondences are required");
  }
  if (weights && weights->size() != indices.size()) {
    throw std::runtime_error("alignment weight count does not match indices");
  }

  double weight_sum = 0;
  Eigen::Vector3d reference_mean = Eigen::Vector3d::Zero();
  Eigen::Vector3d target_mean = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < indices.size(); ++i) {
    const double weight = weights ? (*weights)[i] : 1.0;
    if (!(weight > 0) || !std::isfinite(weight)) continue;
    const auto& corr = correspondences.at(indices[i]);
    reference_mean += weight * corr.p_reference;
    target_mean += weight * corr.p_target;
    weight_sum += weight;
  }
  if (!(weight_sum > 0))
    throw std::runtime_error("alignment weights are empty");
  reference_mean /= weight_sum;
  target_mean /= weight_sum;

  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (size_t i = 0; i < indices.size(); ++i) {
    const double weight = weights ? (*weights)[i] : 1.0;
    if (!(weight > 0) || !std::isfinite(weight)) continue;
    const auto& corr = correspondences.at(indices[i]);
    covariance += weight * (corr.p_target - target_mean) *
                  (corr.p_reference - reference_mean).transpose();
  }

  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
  correction(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant();
  const Eigen::Matrix3d rotation =
      svd.matrixV() * correction * svd.matrixU().transpose();
  const Eigen::Vector3d translation = reference_mean - rotation * target_mean;
  return Sophus::SE3d(rotation, translation);
}

MapAlignmentResult alignMapperMapsLegacy(const MapperMap& reference,
                                         const MapperMap& target,
                                         const MapAlignmentOptions& options) {
  validateMapperMap(reference, "reference map");
  validateMapperMap(target, "target map");
  if (options.ransac_iterations == 0 ||
      !(options.ransac_inlier_threshold_m > 0) || options.min_inliers < 3 ||
      !(options.huber_delta_m > 0) ||
      !(options.feature_reprojection_gate_px > 0) ||
      !(options.feature_huber_delta_px > 0) ||
      !(options.feature_inlier_threshold_px > 0) ||
      !(options.apriltag_weight > 0) ||
      !(options.apriltag_huber_delta_px > 0) ||
      !(options.apriltag_outlier_threshold_m > 0)) {
    throw std::runtime_error("invalid map alignment options");
  }

  const LandmarkLookup reference_landmarks = landmarkLookup(reference);
  const LandmarkLookup target_landmarks = landmarkLookup(target);
  const PoseLookup reference_poses = poseLookup(reference);
  const PoseLookup target_poses = poseLookup(target);
  std::vector<CommonApriltag> common_tags =
      options.use_apriltags ? commonApriltags(reference, target)
                            : std::vector<CommonApriltag>{};
  std::vector<MapAlignmentCorrespondence> tag_correspondences =
      tagCorrespondences(common_tags);
  Sophus::SE3d transform;
  if (!tag_correspondences.empty()) {
    transform =
        initializeFromApriltags(common_tags, tag_correspondences, options);
  }
  std::unordered_map<TimeCamId, const MapperMapImage*> reference_images;
  reference_images.reserve(reference.images.size());

  HashBow<256> database(options.bow_num_bits);
  for (const MapperMapImage& image : reference.images) {
    std::vector<FeatureHash> hashes;
    HashBowVector bow;
    database.compute_bow(image.keypoints.corner_descriptors, hashes, bow);
    database.add_to_database(image.tcid, bow);
    reference_images.emplace(image.tcid, &image);
  }

  MapAlignmentResult result;
  std::vector<MapAlignmentCorrespondence> correspondences;
  FeatureCandidateMap reference_feature_candidates;
  FeatureCandidateMap target_feature_candidates;
  std::set<std::pair<int64_t, int64_t>> used_landmark_pairs;

  for (const MapperMapImage& target_image : target.images) {
    std::vector<FeatureHash> hashes;
    HashBowVector bow;
    database.compute_bow(target_image.keypoints.corner_descriptors, hashes,
                         bow);
    std::vector<std::pair<TimeCamId, double>> candidates;
    database.querry_database(bow, options.candidates_per_image, candidates);

    for (const auto& [reference_id, score] : candidates) {
      if (score < options.bow_score_threshold) continue;
      const MapperMapImage& reference_image =
          *reference_images.at(reference_id);
      std::vector<std::pair<int, int>> matches;
      matchDescriptors(reference_image.keypoints.corner_descriptors,
                       target_image.keypoints.corner_descriptors, matches,
                       options.max_hamming_distance, options.second_best_ratio);
      if (matches.size() < options.min_descriptor_matches) continue;
      ++result.candidate_image_pairs;
      result.descriptor_matches += matches.size();

      for (const auto& [reference_feature, target_feature] : matches) {
        const int64_t reference_landmark_id =
            reference_image.landmark_ids.at(reference_feature);
        const int64_t target_landmark_id =
            target_image.landmark_ids.at(target_feature);
        const auto reference_landmark =
            reference_landmarks.find(reference_landmark_id);
        const auto target_landmark = target_landmarks.find(target_landmark_id);
        const bool reference_landmark_valid =
            reference_landmark_id != kInvalidMapperLandmarkId &&
            reference_landmark != reference_landmarks.end();
        const bool target_landmark_valid =
            target_landmark_id != kInvalidMapperLandmarkId &&
            target_landmark != target_landmarks.end();
        const int descriptor_distance =
            (reference_image.keypoints.corner_descriptors.at(
                 reference_feature) ^
             target_image.keypoints.corner_descriptors.at(target_feature))
                .count();

        if (!tag_correspondences.empty() && target_landmark_valid) {
          ++result.reference_2d_target_3d.candidate_matches;
          FeatureObservation observation;
          observation.reference_2d = true;
          observation.tcid = reference_id;
          observation.feature_index = static_cast<size_t>(reference_feature);
          observation.source_image = target_image.tcid;
          observation.detected_px =
              reference_image.keypoints.corners.at(reference_feature);
          observation.opposite_landmark = target_landmark->second;
          observation.opposite_landmark_id = target_landmark_id;
          observation.descriptor_distance = descriptor_distance;
          Eigen::Vector2d projection;
          if (projectFeatureObservation(reference, target, reference_poses,
                                        target_poses, observation, transform,
                                        projection)) {
            observation.initial_error_px =
                (projection - observation.detected_px).norm();
            if (observation.initial_error_px <=
                options.feature_reprojection_gate_px) {
              retainBestFeatureCandidate(reference_feature_candidates,
                                         std::move(observation));
            }
          }
        }

        if (!tag_correspondences.empty() && reference_landmark_valid) {
          ++result.target_2d_reference_3d.candidate_matches;
          FeatureObservation observation;
          observation.reference_2d = false;
          observation.tcid = target_image.tcid;
          observation.feature_index = static_cast<size_t>(target_feature);
          observation.source_image = reference_id;
          observation.detected_px =
              target_image.keypoints.corners.at(target_feature);
          observation.opposite_landmark = reference_landmark->second;
          observation.opposite_landmark_id = reference_landmark_id;
          observation.descriptor_distance = descriptor_distance;
          Eigen::Vector2d projection;
          if (projectFeatureObservation(reference, target, reference_poses,
                                        target_poses, observation, transform,
                                        projection)) {
            observation.initial_error_px =
                (projection - observation.detected_px).norm();
            if (observation.initial_error_px <=
                options.feature_reprojection_gate_px) {
              retainBestFeatureCandidate(target_feature_candidates,
                                         std::move(observation));
            }
          }
        }

        if (!reference_landmark_valid || !target_landmark_valid ||
            !used_landmark_pairs
                 .emplace(reference_landmark_id, target_landmark_id)
                 .second) {
          continue;
        }
        correspondences.push_back(
            {reference_landmark->second, target_landmark->second, reference_id,
             target_image.tcid, reference_landmark_id, target_landmark_id});
      }
    }
  }

  result.landmark_correspondences = correspondences.size();
  const std::vector<FeatureObservation> reference_2d_target_3d =
      uniqueFeatureObservations(reference_feature_candidates);
  const std::vector<FeatureObservation> target_2d_reference_3d =
      uniqueFeatureObservations(target_feature_candidates);
  std::vector<size_t> best_inliers;
  double best_error = std::numeric_limits<double>::infinity();

  if (!tag_correspondences.empty()) {
    best_inliers = selectInliers(transform, correspondences,
                                 options.ransac_inlier_threshold_m);
    if (!reference_2d_target_3d.empty() && !target_2d_reference_3d.empty()) {
      result.alignment_method = "apriltag+bidirectional-reprojection";
    } else if (!reference_2d_target_3d.empty() ||
               !target_2d_reference_3d.empty()) {
      result.alignment_method = "apriltag+feature-reprojection";
    } else {
      result.alignment_method =
          best_inliers.empty() ? "apriltag" : "apriltag+landmarks";
    }
  } else {
    if (correspondences.size() < options.min_inliers) {
      throw std::runtime_error(
          "insufficient cross-map landmark correspondences and no common "
          "AprilTags");
    }
    std::mt19937 generator(0x5E3D2026u);
    std::uniform_int_distribution<size_t> distribution(
        0, correspondences.size() - 1);
    for (size_t iteration = 0; iteration < options.ransac_iterations;
         ++iteration) {
      std::vector<size_t> sample;
      while (sample.size() < 3) {
        const size_t index = distribution(generator);
        if (std::find(sample.begin(), sample.end(), index) == sample.end())
          sample.push_back(index);
      }
      if (!nondegenerateSample(correspondences, sample)) continue;
      const Sophus::SE3d candidate =
          estimateRigidTransform(correspondences, sample);
      double error = 0;
      std::vector<size_t> inliers =
          selectInliers(candidate, correspondences,
                        options.ransac_inlier_threshold_m, &error);
      if (inliers.size() > best_inliers.size() ||
          (inliers.size() == best_inliers.size() && error < best_error)) {
        best_inliers = std::move(inliers);
        best_error = error;
      }
    }
    if (best_inliers.size() < options.min_inliers) {
      throw std::runtime_error("SE3 RANSAC found only " +
                               std::to_string(best_inliers.size()) +
                               " inliers");
    }
    transform = estimateRigidTransform(correspondences, best_inliers);
  }

  std::vector<MapAlignmentCorrespondence> joint_correspondences;
  joint_correspondences.reserve(best_inliers.size() +
                                tag_correspondences.size());
  for (size_t index : best_inliers)
    joint_correspondences.push_back(correspondences[index]);
  joint_correspondences.insert(joint_correspondences.end(),
                               tag_correspondences.begin(),
                               tag_correspondences.end());
  std::vector<size_t> joint_indices(joint_correspondences.size());
  std::iota(joint_indices.begin(), joint_indices.end(), 0);
  for (size_t iteration = 0; iteration < options.joint_refinement_iterations;
       ++iteration) {
    std::vector<double> weights;
    weights.reserve(joint_correspondences.size());
    for (size_t index = 0; index < joint_correspondences.size(); ++index) {
      const bool tag_factor = index >= best_inliers.size();
      const double residual =
          (transform * joint_correspondences[index].p_target -
           joint_correspondences[index].p_reference)
              .norm();
      const double delta = tag_factor ? options.apriltag_outlier_threshold_m
                                      : options.huber_delta_m;
      const double group_weight =
          tag_factor ? options.apriltag_weight /
                           std::max<size_t>(1, tag_correspondences.size())
                     : 1.0 / std::max<size_t>(1, best_inliers.size());
      weights.push_back(
          group_weight *
          (residual <= delta ? 1.0 : delta / std::max(residual, 1e-12)));
    }
    transform =
        estimateRigidTransform(joint_correspondences, joint_indices, &weights);
  }
  transform = refineWithApriltagAndFeatureReprojection(
      reference, target, common_tags, reference_2d_target_3d,
      target_2d_reference_3d, options, transform);
  best_inliers = selectInliers(transform, correspondences,
                               options.ransac_inlier_threshold_m, &best_error);

  std::set<int64_t> reference_frames;
  std::set<int64_t> target_frames;
  for (size_t index : best_inliers) {
    reference_frames.insert(correspondences[index].reference_image.frame_id);
    target_frames.insert(correspondences[index].target_image.frame_id);
  }
  if (common_tags.empty() &&
      (reference_frames.size() < options.min_reference_keyframes ||
       target_frames.size() < options.min_target_keyframes)) {
    throw std::runtime_error("alignment inliers do not cover enough keyframes");
  }

  result.T_reference_from_target = transform;
  result.inlier_indices = std::move(best_inliers);
  result.reference_keyframes = reference_frames.size();
  result.target_keyframes = target_frames.size();
  result.rmse_m = result.inlier_indices.empty()
                      ? 0.0
                      : std::sqrt(best_error / result.inlier_indices.size());
  result.sim3_scale =
      result.inlier_indices.size() < 3
          ? 1.0
          : estimateSim3Scale(correspondences, result.inlier_indices);
  const double gravity_cos =
      std::clamp((transform.so3() * Eigen::Vector3d::UnitZ())
                     .dot(Eigen::Vector3d::UnitZ()),
                 -1.0, 1.0);
  result.gravity_axis_angle_rad = std::acos(gravity_cos);

  FeatureEvaluation reference_feature_evaluation = evaluateFeatureObservations(
      reference, target, reference_poses, target_poses, reference_2d_target_3d,
      result.reference_2d_target_3d.candidate_matches, transform,
      options.feature_inlier_threshold_px);
  FeatureEvaluation target_feature_evaluation = evaluateFeatureObservations(
      reference, target, reference_poses, target_poses, target_2d_reference_3d,
      result.target_2d_reference_3d.candidate_matches, transform,
      options.feature_inlier_threshold_px);
  result.reference_2d_target_3d = reference_feature_evaluation.summary;
  result.target_2d_reference_3d = target_feature_evaluation.summary;
  result.combined_feature_reprojection.candidate_matches =
      result.reference_2d_target_3d.candidate_matches +
      result.target_2d_reference_3d.candidate_matches;
  result.combined_feature_reprojection.correspondences =
      result.reference_2d_target_3d.correspondences +
      result.target_2d_reference_3d.correspondences;
  result.combined_feature_reprojection.inliers =
      result.reference_2d_target_3d.inliers +
      result.target_2d_reference_3d.inliers;
  result.combined_feature_reprojection.keyframes =
      result.reference_2d_target_3d.keyframes +
      result.target_2d_reference_3d.keyframes;
  reference_feature_evaluation.inlier_errors.insert(
      reference_feature_evaluation.inlier_errors.end(),
      target_feature_evaluation.inlier_errors.begin(),
      target_feature_evaluation.inlier_errors.end());
  result.combined_feature_reprojection.inlier_reprojection = summarizeErrors(
      result.combined_feature_reprojection.inliers,
      reference_feature_evaluation.invalid + target_feature_evaluation.invalid,
      std::move(reference_feature_evaluation.inlier_errors));

  std::unordered_map<int, size_t> tag_result_indices;
  std::unordered_map<int, std::vector<double>> reference_tag_errors;
  std::unordered_map<int, std::vector<double>> target_tag_errors;
  std::unordered_map<int, size_t> reference_tag_invalid;
  std::unordered_map<int, size_t> target_tag_invalid;
  std::unordered_map<int, size_t> reference_tag_observations;
  std::unordered_map<int, size_t> target_tag_observations;
  std::vector<double> all_reference_errors;
  std::vector<double> all_target_errors;
  size_t all_reference_invalid = 0;
  size_t all_target_invalid = 0;
  for (const auto& common : common_tags) {
    MapAlignmentResult::ApriltagResult tag_result;
    tag_result.id = common.reference->id;
    tag_result.size_m = common.reference->size_m;
    tag_result.T_reference_tag = common.reference->T_w_tag;
    tag_result.T_reference_aligned_target_tag =
        transform * common.target->T_w_tag;
    const Sophus::SE3d error = tag_result.T_reference_tag.inverse() *
                               tag_result.T_reference_aligned_target_tag;
    tag_result.translation_error_m = error.translation().norm();
    tag_result.rotation_error_rad = error.so3().log().norm();
    tag_result.inlier = common.inlier;
    double corner_error = 0;
    for (const auto& corner : apriltagCorners(tag_result.size_m)) {
      corner_error += (tag_result.T_reference_tag * corner -
                       tag_result.T_reference_aligned_target_tag * corner)
                          .squaredNorm();
    }
    tag_result.corner_rmse_m = std::sqrt(corner_error / 4.0);
    tag_result_indices.emplace(tag_result.id, result.apriltags.size());
    result.apriltags.push_back(std::move(tag_result));
  }

  auto evaluate_observations = [&](const MapperMap& observation_map,
                                   const PoseLookup& poses,
                                   bool reference_side) {
    for (const auto& observation : observation_map.apriltag_observations) {
      const auto result_it = tag_result_indices.find(observation.tag_id);
      if (result_it == tag_result_indices.end()) continue;
      const auto& tag_result = result.apriltags[result_it->second];
      const Sophus::SE3d T_observation_world_tag =
          reference_side ? tag_result.T_reference_aligned_target_tag
                         : transform.inverse() * tag_result.T_reference_tag;
      MapAlignmentResult::ApriltagObservationResult output;
      output.reference_side = reference_side;
      output.tag_id = observation.tag_id;
      output.tcid = observation.tcid;
      output.detected_px = observation.corners_px;
      for (auto& point : output.projected_px) point.setZero();
      double squared_error = 0;
      size_t valid_count = 0;
      auto& tag_errors = reference_side
                             ? reference_tag_errors[observation.tag_id]
                             : target_tag_errors[observation.tag_id];
      auto& all_errors =
          reference_side ? all_reference_errors : all_target_errors;
      for (size_t corner = 0; corner < 4; ++corner) {
        const Eigen::Vector3d p_w = T_observation_world_tag *
                                    apriltagCorners(tag_result.size_m)[corner];
        output.valid[corner] =
            projectWorldPoint(observation_map, poses, observation.tcid, p_w,
                              output.projected_px[corner]);
        if (output.valid[corner]) {
          const double error_px =
              (output.projected_px[corner] - output.detected_px[corner]).norm();
          output.corner_errors_px[corner] = error_px;
          squared_error += error_px * error_px;
          ++valid_count;
          tag_errors.push_back(error_px);
          all_errors.push_back(error_px);
        } else if (reference_side) {
          ++reference_tag_invalid[observation.tag_id];
          ++all_reference_invalid;
        } else {
          ++target_tag_invalid[observation.tag_id];
          ++all_target_invalid;
        }
      }
      output.rmse_px =
          valid_count == 0 ? 0 : std::sqrt(squared_error / valid_count);
      if (reference_side)
        ++reference_tag_observations[observation.tag_id];
      else
        ++target_tag_observations[observation.tag_id];
      result.apriltag_observations.emplace_back(std::move(output));
    }
  };
  evaluate_observations(reference, reference_poses, true);
  evaluate_observations(target, target_poses, false);

  for (auto& tag : result.apriltags) {
    tag.reference_reprojection = summarizeErrors(
        reference_tag_observations[tag.id], reference_tag_invalid[tag.id],
        reference_tag_errors[tag.id]);
    tag.target_reprojection =
        summarizeErrors(target_tag_observations[tag.id],
                        target_tag_invalid[tag.id], target_tag_errors[tag.id]);
    std::vector<double> combined = reference_tag_errors[tag.id];
    combined.insert(combined.end(), target_tag_errors[tag.id].begin(),
                    target_tag_errors[tag.id].end());
    tag.combined_reprojection = summarizeErrors(
        reference_tag_observations[tag.id] + target_tag_observations[tag.id],
        reference_tag_invalid[tag.id] + target_tag_invalid[tag.id],
        std::move(combined));
  }
  size_t reference_observations = 0;
  size_t target_observations = 0;
  for (const auto& [unused_id, count] : reference_tag_observations) {
    (void)unused_id;
    reference_observations += count;
  }
  for (const auto& [unused_id, count] : target_tag_observations) {
    (void)unused_id;
    target_observations += count;
  }
  result.reference_apriltag_reprojection = summarizeErrors(
      reference_observations, all_reference_invalid, all_reference_errors);
  result.target_apriltag_reprojection = summarizeErrors(
      target_observations, all_target_invalid, all_target_errors);
  all_reference_errors.insert(all_reference_errors.end(),
                              all_target_errors.begin(),
                              all_target_errors.end());
  result.combined_apriltag_reprojection =
      summarizeErrors(reference_observations + target_observations,
                      all_reference_invalid + all_target_invalid,
                      std::move(all_reference_errors));
  return result;
}

}  // namespace basalt
