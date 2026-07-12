#include <basalt/utils/map_alignment.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include <Eigen/Geometry>

#include <basalt/hash_bow/hash_bow.h>
#include <basalt/utils/keypoints.h>

namespace basalt {
namespace {

using LandmarkLookup = std::unordered_map<int64_t, Eigen::Vector3d>;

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

MapAlignmentResult alignMapperMaps(const MapperMap& reference,
                                   const MapperMap& target,
                                   const MapAlignmentOptions& options) {
  validateMapperMap(reference, "reference map");
  validateMapperMap(target, "target map");
  if (options.ransac_iterations == 0 ||
      !(options.ransac_inlier_threshold_m > 0) || options.min_inliers < 3) {
    throw std::runtime_error("invalid map alignment options");
  }

  const LandmarkLookup reference_landmarks = landmarkLookup(reference);
  const LandmarkLookup target_landmarks = landmarkLookup(target);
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
        if (reference_landmark_id == kInvalidMapperLandmarkId ||
            target_landmark_id == kInvalidMapperLandmarkId ||
            !used_landmark_pairs
                 .emplace(reference_landmark_id, target_landmark_id)
                 .second) {
          continue;
        }
        const auto reference_landmark =
            reference_landmarks.find(reference_landmark_id);
        const auto target_landmark = target_landmarks.find(target_landmark_id);
        if (reference_landmark == reference_landmarks.end() ||
            target_landmark == target_landmarks.end())
          continue;
        correspondences.push_back(
            {reference_landmark->second, target_landmark->second, reference_id,
             target_image.tcid, reference_landmark_id, target_landmark_id});
      }
    }
  }

  result.landmark_correspondences = correspondences.size();
  if (correspondences.size() < options.min_inliers) {
    throw std::runtime_error(
        "insufficient cross-map landmark correspondences: " +
        std::to_string(correspondences.size()));
  }

  std::mt19937 generator(0x5E3D2026u);
  std::uniform_int_distribution<size_t> distribution(
      0, correspondences.size() - 1);
  std::vector<size_t> best_inliers;
  double best_error = std::numeric_limits<double>::infinity();
  for (size_t iteration = 0; iteration < options.ransac_iterations;
       ++iteration) {
    std::vector<size_t> sample;
    while (sample.size() < 3) {
      const size_t index = distribution(generator);
      if (std::find(sample.begin(), sample.end(), index) == sample.end())
        sample.push_back(index);
    }
    if (!nondegenerateSample(correspondences, sample)) continue;

    const Sophus::SE3d transform =
        estimateRigidTransform(correspondences, sample);
    double error = 0;
    std::vector<size_t> inliers = selectInliers(
        transform, correspondences, options.ransac_inlier_threshold_m, &error);
    if (inliers.size() > best_inliers.size() ||
        (inliers.size() == best_inliers.size() && error < best_error)) {
      best_inliers = std::move(inliers);
      best_error = error;
    }
  }
  if (best_inliers.size() < options.min_inliers) {
    throw std::runtime_error("SE3 RANSAC found only " +
                             std::to_string(best_inliers.size()) + " inliers");
  }

  Sophus::SE3d transform =
      estimateRigidTransform(correspondences, best_inliers);
  for (int iteration = 0; iteration < 10; ++iteration) {
    std::vector<double> weights;
    weights.reserve(best_inliers.size());
    for (size_t index : best_inliers) {
      const double residual = (transform * correspondences[index].p_target -
                               correspondences[index].p_reference)
                                  .norm();
      weights.push_back(residual <= options.huber_delta_m
                            ? 1.0
                            : options.huber_delta_m /
                                  std::max(residual, 1e-12));
    }
    transform = estimateRigidTransform(correspondences, best_inliers, &weights);
  }
  best_inliers = selectInliers(transform, correspondences,
                               options.ransac_inlier_threshold_m, &best_error);

  std::set<int64_t> reference_frames;
  std::set<int64_t> target_frames;
  for (size_t index : best_inliers) {
    reference_frames.insert(correspondences[index].reference_image.frame_id);
    target_frames.insert(correspondences[index].target_image.frame_id);
  }
  if (reference_frames.size() < options.min_reference_keyframes ||
      target_frames.size() < options.min_target_keyframes) {
    throw std::runtime_error("alignment inliers do not cover enough keyframes");
  }

  result.T_reference_from_target = transform;
  result.inlier_indices = std::move(best_inliers);
  result.reference_keyframes = reference_frames.size();
  result.target_keyframes = target_frames.size();
  result.rmse_m = std::sqrt(best_error / result.inlier_indices.size());
  result.sim3_scale = estimateSim3Scale(correspondences, result.inlier_indices);
  const double gravity_cos =
      std::clamp((transform.so3() * Eigen::Vector3d::UnitZ())
                     .dot(Eigen::Vector3d::UnitZ()),
                 -1.0, 1.0);
  result.gravity_axis_angle_rad = std::acos(gravity_cos);
  return result;
}

}  // namespace basalt
