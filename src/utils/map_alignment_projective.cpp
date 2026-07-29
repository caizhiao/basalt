#include <basalt/utils/map_alignment.h>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <Eigen/Cholesky>

namespace basalt {
namespace {

using Descriptor = std::bitset<256>;
using PoseLookup = std::unordered_map<int64_t, Sophus::SE3d>;
using TagLookup = std::unordered_map<int, const MapperMapApriltag*>;

struct LandmarkDescriptor {
  int64_t id;
  Eigen::Vector3d p_w;
  Descriptor descriptor;
};

struct SessionData {
  std::string group;
  const MapperMap* map;
  PoseLookup poses;
  TagLookup tags;
  std::vector<LandmarkDescriptor> landmarks;
};

struct ProjectiveObservation {
  size_t source_group;
  size_t destination_group;
  int64_t landmark_id;
  Eigen::Vector3d p_source;
  TimeCamId destination_image;
  size_t destination_feature;
  Eigen::Vector2d detected_px;
  int descriptor_distance;
  double match_error_px;
};

struct DirectionMatches {
  size_t candidates = 0;
  std::vector<ProjectiveObservation> observations;
};

struct TagFactor {
  size_t group;
  int tag_id;
  const MapperMapApriltagObservation* observation;
};

struct AlignmentState {
  std::vector<Sophus::SE3d> T_reference_from_group;
  std::map<int, Sophus::SE3d> T_reference_tag;
};

struct VariableLayout {
  std::vector<int> group_offsets;
  std::map<int, int> tag_offsets;
  int dimension = 0;
};

using DirectionKey = std::pair<size_t, size_t>;

std::array<Eigen::Vector3d, 4> tagCorners(double size_m) {
  return {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size_m, 0, 0),
          Eigen::Vector3d(size_m, size_m, 0), Eigen::Vector3d(0, size_m, 0)};
}

MapAlignmentResult::ReprojectionSummary summarize(size_t observations,
                                                  size_t invalid,
                                                  std::vector<double> errors) {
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
    const size_t lo = static_cast<size_t>(std::floor(index));
    const size_t hi = static_cast<size_t>(std::ceil(index));
    return (1.0 - (index - lo)) * errors[lo] + (index - lo) * errors[hi];
  };
  result.median_px = percentile(0.5);
  result.p90_px = percentile(0.9);
  result.p95_px = percentile(0.95);
  result.max_px = errors.back();
  return result;
}

bool project(const SessionData& session, const TimeCamId& tcid,
             const Eigen::Vector3d& p_w, Eigen::Vector2d& pixel) {
  const auto pose = session.poses.find(tcid.frame_id);
  if (pose == session.poses.end() ||
      tcid.cam_id >= session.map->calibration.T_i_c.size())
    return false;
  const Eigen::Vector3d p_c =
      (pose->second * session.map->calibration.T_i_c[tcid.cam_id]).inverse() *
      p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  return p_c.allFinite() &&
         session.map->calibration.intrinsics[tcid.cam_id].project(p_c_h,
                                                                  pixel) &&
         pixel.allFinite();
}

std::vector<LandmarkDescriptor> landmarkDescriptors(const MapperMap& map) {
  std::unordered_map<int64_t, Eigen::Vector3d> positions;
  std::unordered_map<int64_t, std::vector<Descriptor>> descriptors;
  for (const auto& landmark : map.landmarks)
    positions.emplace(landmark.id, landmark.p_w);
  for (const auto& image : map.images) {
    for (size_t i = 0; i < image.landmark_ids.size(); ++i) {
      const int64_t id = image.landmark_ids[i];
      if (id != kInvalidMapperLandmarkId && positions.count(id))
        descriptors[id].push_back(image.keypoints.corner_descriptors[i]);
    }
  }
  std::vector<LandmarkDescriptor> result;
  result.reserve(descriptors.size());
  for (auto& [id, values] : descriptors) {
    size_t medoid = 0;
    size_t best_sum = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < values.size(); ++i) {
      size_t sum = 0;
      for (const Descriptor& value : values) sum += (values[i] ^ value).count();
      if (sum < best_sum) {
        best_sum = sum;
        medoid = i;
      }
    }
    result.push_back({id, positions.at(id), values[medoid]});
  }
  std::sort(result.begin(), result.end(),
            [](const auto& a, const auto& b) { return a.id < b.id; });
  return result;
}

SessionData sessionData(const NamedMapperMap& input) {
  validateMapperMap(input.map.get(), input.group + " map");
  SessionData result{input.group, &input.map.get(), {}, {}, {}};
  for (const auto& keyframe : result.map->keyframes)
    result.poses.emplace(keyframe.t_ns, keyframe.T_w_i);
  for (const auto& tag : result.map->apriltags)
    result.tags.emplace(tag.id, &tag);
  result.landmarks = landmarkDescriptors(*result.map);
  return result;
}

std::vector<int> commonTags(const SessionData& reference,
                            const SessionData& target) {
  std::vector<int> result;
  for (const auto& [id, reference_tag] : reference.tags) {
    const auto target_tag = target.tags.find(id);
    if (target_tag == target.tags.end()) continue;
    const double tolerance = 1e-6 * std::max({1.0, reference_tag->size_m,
                                              target_tag->second->size_m});
    if (std::abs(reference_tag->size_m - target_tag->second->size_m) >
        tolerance)
      throw std::runtime_error("AprilTag " + std::to_string(id) +
                               " has inconsistent sizes");
    result.push_back(id);
  }
  std::sort(result.begin(), result.end());
  return result;
}

Sophus::SE3d initializeFromTags(const SessionData& reference,
                                const SessionData& target,
                                const MapAlignmentOptions& options,
                                std::set<int>& inliers) {
  const std::vector<int> ids = commonTags(reference, target);
  if (ids.size() < options.min_common_apriltags)
    throw std::runtime_error(target.group +
                             " has insufficient common AprilTags");
  Sophus::SE3d best;
  size_t best_count = 0;
  double best_error = std::numeric_limits<double>::infinity();
  for (int candidate_id : ids) {
    const Sophus::SE3d candidate =
        reference.tags.at(candidate_id)->T_w_tag *
        target.tags.at(candidate_id)->T_w_tag.inverse();
    size_t count = 0;
    double total = 0;
    for (int id : ids) {
      double squared = 0;
      const auto corners = tagCorners(reference.tags.at(id)->size_m);
      for (const auto& corner : corners)
        squared += (candidate * (target.tags.at(id)->T_w_tag * corner) -
                    reference.tags.at(id)->T_w_tag * corner)
                       .squaredNorm();
      const double rmse = std::sqrt(squared / 4.0);
      if (rmse <= options.apriltag_outlier_threshold_m) {
        ++count;
        total += rmse;
      }
    }
    if (count > best_count || (count == best_count && total < best_error)) {
      best = candidate;
      best_count = count;
      best_error = total;
    }
  }
  std::vector<MapAlignmentCorrespondence> correspondences;
  for (int id : ids) {
    double squared = 0;
    const auto corners = tagCorners(reference.tags.at(id)->size_m);
    for (const auto& corner : corners)
      squared += (best * (target.tags.at(id)->T_w_tag * corner) -
                  reference.tags.at(id)->T_w_tag * corner)
                     .squaredNorm();
    if (std::sqrt(squared / 4.0) > options.apriltag_outlier_threshold_m)
      continue;
    inliers.insert(id);
    for (const auto& corner : corners) {
      MapAlignmentCorrespondence corr;
      corr.p_reference = reference.tags.at(id)->T_w_tag * corner;
      corr.p_target = target.tags.at(id)->T_w_tag * corner;
      correspondences.push_back(corr);
    }
  }
  if (inliers.size() < options.min_common_apriltags)
    throw std::runtime_error(target.group +
                             " has insufficient consistent AprilTags");
  std::vector<size_t> indices(correspondences.size());
  std::iota(indices.begin(), indices.end(), 0);
  return estimateRigidTransform(correspondences, indices);
}

struct ImageGrid {
  double cell_size;
  std::unordered_map<int64_t, std::vector<size_t>> cells;
  static int64_t key(int x, int y) {
    return static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
        static_cast<uint32_t>(y));
  }
  ImageGrid(const MapperMapImage& image, double radius)
      : cell_size(std::max(1.0, radius)) {
    for (size_t i = 0; i < image.keypoints.corners.size(); ++i) {
      const Eigen::Vector2d& p = image.keypoints.corners[i];
      cells[key(std::floor(p.x() / cell_size), std::floor(p.y() / cell_size))]
          .push_back(i);
    }
  }
  std::vector<size_t> query(const Eigen::Vector2d& p) const {
    std::vector<size_t> result;
    const int cx = std::floor(p.x() / cell_size);
    const int cy = std::floor(p.y() / cell_size);
    for (int y = cy - 1; y <= cy + 1; ++y)
      for (int x = cx - 1; x <= cx + 1; ++x) {
        const auto it = cells.find(key(x, y));
        if (it != cells.end())
          result.insert(result.end(), it->second.begin(), it->second.end());
      }
    return result;
  }
};

bool better(const ProjectiveObservation& a, const ProjectiveObservation& b) {
  return std::tie(a.descriptor_distance, a.match_error_px, a.landmark_id) <
         std::tie(b.descriptor_distance, b.match_error_px, b.landmark_id);
}

DirectionMatches matchDirection(const SessionData& source,
                                const SessionData& destination,
                                size_t source_index, size_t destination_index,
                                const AlignmentState& state, double radius,
                                const MapAlignmentOptions& options) {
  DirectionMatches result;
  const Sophus::SE3d T_destination_from_source =
      state.T_reference_from_group[destination_index].inverse() *
      state.T_reference_from_group[source_index];
  const double radius2 = radius * radius;
  std::vector<ProjectiveObservation> raw;
  for (const auto& image : destination.map->images) {
    if (image.keypoints.corners.empty()) continue;
    ImageGrid grid(image, radius);
    std::map<size_t, ProjectiveObservation> feature_best;
    for (const auto& landmark : source.landmarks) {
      Eigen::Vector2d projected;
      if (!project(destination, image.tcid,
                   T_destination_from_source * landmark.p_w, projected))
        continue;
      const Eigen::Vector2i resolution =
          destination.map->calibration.resolution.at(image.tcid.cam_id);
      if (projected.x() < 0 || projected.y() < 0 ||
          projected.x() >= resolution.x() || projected.y() >= resolution.y())
        continue;
      int best_distance = 500;
      int second_distance = 500;
      size_t best_feature = 0;
      double best_error = 0;
      bool found = false;
      for (size_t feature : grid.query(projected)) {
        const double error2 =
            (image.keypoints.corners[feature] - projected).squaredNorm();
        if (error2 > radius2) continue;
        const int distance =
            (landmark.descriptor ^ image.keypoints.corner_descriptors[feature])
                .count();
        if (distance <= best_distance) {
          second_distance = best_distance;
          best_distance = distance;
          best_feature = feature;
          best_error = std::sqrt(error2);
          found = true;
        } else if (distance < second_distance) {
          second_distance = distance;
        }
      }
      if (!found) continue;
      ++result.candidates;
      if (best_distance >= options.max_hamming_distance ||
          best_distance * options.second_best_ratio > second_distance)
        continue;
      ProjectiveObservation observation{source_index,
                                        destination_index,
                                        landmark.id,
                                        landmark.p_w,
                                        image.tcid,
                                        best_feature,
                                        image.keypoints.corners[best_feature],
                                        best_distance,
                                        best_error};
      const auto it = feature_best.find(best_feature);
      if (it == feature_best.end() || better(observation, it->second))
        feature_best[best_feature] = std::move(observation);
    }
    for (auto& [unused, observation] : feature_best) {
      (void)unused;
      raw.push_back(std::move(observation));
    }
  }
  std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) {
    return std::tie(a.landmark_id, a.destination_image.cam_id,
                    a.destination_image.frame_id, a.descriptor_distance) <
           std::tie(b.landmark_id, b.destination_image.cam_id,
                    b.destination_image.frame_id, b.descriptor_distance);
  });
  std::map<std::pair<int64_t, size_t>, int64_t> last;
  std::map<std::pair<int64_t, size_t>, size_t> counts;
  for (auto& observation : raw) {
    const auto key = std::make_pair(observation.landmark_id,
                                    observation.destination_image.cam_id);
    if (counts[key] >= options.max_projective_observations_per_landmark)
      continue;
    const auto previous = last.find(key);
    if (previous != last.end() &&
        observation.destination_image.frame_id - previous->second <
            options.min_projective_frame_separation_ns)
      continue;
    last[key] = observation.destination_image.frame_id;
    ++counts[key];
    result.observations.push_back(std::move(observation));
  }
  if (result.observations.size() >
      options.max_projective_observations_per_direction) {
    std::sort(result.observations.begin(), result.observations.end(),
              [](const auto& a, const auto& b) {
                return std::tie(a.destination_image.frame_id,
                                a.destination_image.cam_id, a.landmark_id) <
                       std::tie(b.destination_image.frame_id,
                                b.destination_image.cam_id, b.landmark_id);
              });
    std::vector<ProjectiveObservation> sampled;
    const double stride = double(result.observations.size()) /
                          options.max_projective_observations_per_direction;
    for (size_t i = 0; i < options.max_projective_observations_per_direction;
         ++i)
      sampled.push_back(std::move(result.observations[std::min(
          result.observations.size() - 1, size_t(std::floor(i * stride)))]));
    result.observations = std::move(sampled);
  }
  return result;
}

bool projectFeature(const std::vector<SessionData>& sessions,
                    const AlignmentState& state,
                    const ProjectiveObservation& observation,
                    Eigen::Vector2d& pixel) {
  const Sophus::SE3d T_destination_from_source =
      state.T_reference_from_group[observation.destination_group].inverse() *
      state.T_reference_from_group[observation.source_group];
  return project(sessions[observation.destination_group],
                 observation.destination_image,
                 T_destination_from_source * observation.p_source, pixel);
}

VariableLayout variableLayout(size_t groups, size_t reference,
                              const AlignmentState& state) {
  VariableLayout result;
  result.group_offsets.assign(groups, -1);
  for (size_t group = 0; group < groups; ++group) {
    if (group == reference) continue;
    result.group_offsets[group] = result.dimension;
    result.dimension += 6;
  }
  for (const auto& [id, unused] : state.T_reference_tag) {
    (void)unused;
    result.tag_offsets[id] = result.dimension;
    result.dimension += 6;
  }
  return result;
}

AlignmentState perturb(const AlignmentState& state,
                       const VariableLayout& layout,
                       const Eigen::VectorXd& increment) {
  AlignmentState result = state;
  for (size_t group = 0; group < result.T_reference_from_group.size();
       ++group) {
    const int offset = layout.group_offsets[group];
    if (offset >= 0)
      result.T_reference_from_group[group] =
          Sophus::SE3d::exp(increment.segment<6>(offset)) *
          result.T_reference_from_group[group];
  }
  for (auto& [id, pose] : result.T_reference_tag)
    pose = Sophus::SE3d::exp(increment.segment<6>(layout.tag_offsets.at(id))) *
           pose;
  return result;
}

double robustCost(double norm) {
  return norm <= 1 ? 0.5 * norm * norm : norm - 0.5;
}

double linearize(const std::vector<SessionData>& sessions,
                 const std::vector<ProjectiveObservation>& features,
                 const std::vector<TagFactor>& tags,
                 const AlignmentState& state, const VariableLayout& layout,
                 const MapAlignmentOptions& options, Eigen::MatrixXd* H,
                 Eigen::VectorXd* b) {
  if (H) H->setZero(layout.dimension, layout.dimension);
  if (b) b->setZero(layout.dimension);
  constexpr double epsilon = 1e-6;
  double cost = 0;
  std::map<DirectionKey, size_t> direction_counts;
  for (const auto& feature : features)
    ++direction_counts[{feature.source_group, feature.destination_group}];
  const double directions = std::max<size_t>(1, direction_counts.size());
  for (const auto& feature : features) {
    Eigen::Vector2d projected;
    if (!projectFeature(sessions, state, feature, projected)) continue;
    const Eigen::Vector2d residual =
        (projected - feature.detected_px) / options.feature_huber_delta_px;
    const double norm = residual.norm();
    const double base =
        1.0 / (directions * direction_counts.at({feature.source_group,
                                                 feature.destination_group}));
    cost += base * robustCost(norm);
    if (!H) continue;
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(2, layout.dimension);
    for (size_t group : {feature.source_group, feature.destination_group}) {
      const int offset = layout.group_offsets[group];
      if (offset < 0) continue;
      for (int column = 0; column < 6; ++column) {
        AlignmentState candidate = state;
        Sophus::Vector6d delta = Sophus::Vector6d::Zero();
        delta[column] = epsilon;
        candidate.T_reference_from_group[group] =
            Sophus::SE3d::exp(delta) * candidate.T_reference_from_group[group];
        Eigen::Vector2d value;
        if (projectFeature(sessions, candidate, feature, value))
          J.col(offset + column) =
              (value - projected) / (epsilon * options.feature_huber_delta_px);
      }
    }
    const double weight =
        base * (norm <= 1 ? 1.0 : 1.0 / std::max(norm, 1e-12));
    H->noalias() += weight * J.transpose() * J;
    b->noalias() += weight * J.transpose() * residual;
  }

  std::map<std::pair<size_t, int>, size_t> tag_counts;
  for (const auto& tag : tags) ++tag_counts[{tag.group, tag.tag_id}];
  const double active_tags = std::max<size_t>(1, tag_counts.size());
  for (const auto& factor : tags) {
    const SessionData& session = sessions[factor.group];
    const auto corners = tagCorners(session.tags.at(factor.tag_id)->size_m);
    const double base =
        options.apriltag_weight /
        (active_tags * tag_counts.at({factor.group, factor.tag_id}) * 4.0);
    for (size_t corner = 0; corner < 4; ++corner) {
      const Sophus::SE3d T_group_tag =
          state.T_reference_from_group[factor.group].inverse() *
          state.T_reference_tag.at(factor.tag_id);
      Eigen::Vector2d projected;
      if (!project(session, factor.observation->tcid,
                   T_group_tag * corners[corner], projected))
        continue;
      const Eigen::Vector2d residual =
          (projected - factor.observation->corners_px[corner]) /
          options.apriltag_huber_delta_px;
      const double norm = residual.norm();
      cost += base * robustCost(norm);
      if (!H) continue;
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(2, layout.dimension);
      const int group_offset = layout.group_offsets[factor.group];
      if (group_offset >= 0) {
        for (int column = 0; column < 6; ++column) {
          AlignmentState candidate = state;
          Sophus::Vector6d delta = Sophus::Vector6d::Zero();
          delta[column] = epsilon;
          candidate.T_reference_from_group[factor.group] =
              Sophus::SE3d::exp(delta) *
              candidate.T_reference_from_group[factor.group];
          const Sophus::SE3d T_candidate_tag =
              candidate.T_reference_from_group[factor.group].inverse() *
              candidate.T_reference_tag.at(factor.tag_id);
          Eigen::Vector2d value;
          if (project(session, factor.observation->tcid,
                      T_candidate_tag * corners[corner], value))
            J.col(group_offset + column) =
                (value - projected) /
                (epsilon * options.apriltag_huber_delta_px);
        }
      }
      const int tag_offset = layout.tag_offsets.at(factor.tag_id);
      for (int column = 0; column < 6; ++column) {
        AlignmentState candidate = state;
        Sophus::Vector6d delta = Sophus::Vector6d::Zero();
        delta[column] = epsilon;
        candidate.T_reference_tag[factor.tag_id] =
            Sophus::SE3d::exp(delta) *
            candidate.T_reference_tag.at(factor.tag_id);
        const Sophus::SE3d T_candidate_tag =
            candidate.T_reference_from_group[factor.group].inverse() *
            candidate.T_reference_tag.at(factor.tag_id);
        Eigen::Vector2d value;
        if (project(session, factor.observation->tcid,
                    T_candidate_tag * corners[corner], value))
          J.col(tag_offset + column) =
              (value - projected) / (epsilon * options.apriltag_huber_delta_px);
      }
      const double weight =
          base * (norm <= 1 ? 1.0 : 1.0 / std::max(norm, 1e-12));
      H->noalias() += weight * J.transpose() * J;
      b->noalias() += weight * J.transpose() * residual;
    }
  }
  return cost;
}

size_t optimize(const std::vector<SessionData>& sessions,
                const std::vector<ProjectiveObservation>& features,
                const std::vector<TagFactor>& tags,
                const VariableLayout& layout,
                const MapAlignmentOptions& options, AlignmentState& state) {
  double damping = 1e-4;
  double cost = linearize(sessions, features, tags, state, layout, options,
                          nullptr, nullptr);
  size_t accepted = 0;
  for (size_t iteration = 0; iteration < options.joint_refinement_iterations;
       ++iteration) {
    Eigen::MatrixXd H;
    Eigen::VectorXd b;
    linearize(sessions, features, tags, state, layout, options, &H, &b);
    bool success = false;
    for (size_t retry = 0; retry < 6; ++retry) {
      Eigen::MatrixXd damped = H;
      for (int i = 0; i < damped.rows(); ++i)
        damped(i, i) += damping * std::max(1.0, H(i, i)) + 1e-10;
      const Eigen::VectorXd increment = -damped.ldlt().solve(b);
      if (!increment.allFinite()) {
        damping *= 10;
        continue;
      }
      AlignmentState candidate = perturb(state, layout, increment);
      const double candidate_cost =
          linearize(sessions, features, tags, candidate, layout, options,
                    nullptr, nullptr);
      if (candidate_cost < cost) {
        state = std::move(candidate);
        cost = candidate_cost;
        damping = std::max(1e-10, damping * 0.5);
        ++accepted;
        success = true;
        if (increment.lpNorm<Eigen::Infinity>() < 1e-8) return accepted;
        break;
      }
      damping *= 10;
    }
    if (!success) break;
  }
  return accepted;
}

std::vector<TagFactor> tagFactors(const std::vector<SessionData>& sessions,
                                  const AlignmentState& state,
                                  const std::vector<std::set<int>>& inlier_tags,
                                  const MapAlignmentOptions& options) {
  std::vector<TagFactor> result;
  for (size_t group = 0; group < sessions.size(); ++group) {
    const SessionData& session = sessions[group];
    for (const auto& observation : session.map->apriltag_observations) {
      if (!inlier_tags[group].count(observation.tag_id) ||
          !state.T_reference_tag.count(observation.tag_id))
        continue;
      const auto corners =
          tagCorners(session.tags.at(observation.tag_id)->size_m);
      const Sophus::SE3d T_group_tag =
          state.T_reference_from_group[group].inverse() *
          state.T_reference_tag.at(observation.tag_id);
      double squared = 0;
      size_t valid = 0;
      for (size_t corner = 0; corner < 4; ++corner) {
        Eigen::Vector2d projected;
        if (project(session, observation.tcid, T_group_tag * corners[corner],
                    projected)) {
          squared += (projected - observation.corners_px[corner]).squaredNorm();
          ++valid;
        }
      }
      if (valid == 4 &&
          std::sqrt(squared / valid) <= options.apriltag_reprojection_gate_px)
        result.push_back({group, observation.tag_id, &observation});
    }
  }
  return result;
}

std::map<DirectionKey, DirectionMatches> allMatches(
    const std::vector<SessionData>& sessions, const AlignmentState& state,
    double radius, const MapAlignmentOptions& options) {
  std::map<DirectionKey, DirectionMatches> result;
  for (size_t source = 0; source < sessions.size(); ++source)
    for (size_t destination = 0; destination < sessions.size(); ++destination)
      if (source != destination)
        result[{source, destination}] =
            matchDirection(sessions[source], sessions[destination], source,
                           destination, state, radius, options);
  return result;
}

std::vector<ProjectiveObservation> activeFeatures(
    const std::map<DirectionKey, DirectionMatches>& directions,
    size_t reference, size_t group_count, const MapAlignmentOptions& options) {
  std::vector<ProjectiveObservation> result;
  for (size_t a = 0; a < group_count; ++a) {
    for (size_t b = a + 1; b < group_count; ++b) {
      const auto& ab = directions.at({a, b});
      const auto& ba = directions.at({b, a});
      const size_t count = ab.observations.size() + ba.observations.size();
      std::set<int64_t> frames;
      for (const auto& x : ab.observations)
        frames.insert(x.destination_image.frame_id);
      for (const auto& x : ba.observations)
        frames.insert(x.destination_image.frame_id);
      const bool valid = count >= options.min_projective_inliers &&
                         frames.size() >= options.min_projective_keyframes;
      if ((a == reference || b == reference) && !valid)
        throw std::runtime_error(
            "insufficient projective matches for required reference pair");
      if (!valid) continue;
      result.insert(result.end(), ab.observations.begin(),
                    ab.observations.end());
      result.insert(result.end(), ba.observations.begin(),
                    ba.observations.end());
    }
  }
  return result;
}

MapAlignmentResult::FeatureReprojectionSummary evaluateDirection(
    const std::vector<SessionData>& sessions, const AlignmentState& state,
    const DirectionMatches& matches, const MapAlignmentOptions& options) {
  MapAlignmentResult::FeatureReprojectionSummary result;
  result.candidate_matches = matches.candidates;
  result.correspondences = matches.observations.size();
  std::vector<double> errors;
  size_t invalid = 0;
  std::set<int64_t> frames;
  for (const auto& observation : matches.observations) {
    Eigen::Vector2d projected;
    if (!projectFeature(sessions, state, observation, projected)) {
      ++invalid;
      continue;
    }
    const double error = (projected - observation.detected_px).norm();
    if (error <= options.feature_inlier_threshold_px) {
      errors.push_back(error);
      frames.insert(observation.destination_image.frame_id);
    }
  }
  result.inliers = errors.size();
  result.keyframes = frames.size();
  result.inlier_reprojection =
      summarize(result.inliers, invalid, std::move(errors));
  return result;
}

MapAlignmentResult pairResult(
    const std::vector<SessionData>& sessions, size_t reference, size_t target,
    const AlignmentState& state,
    const std::map<DirectionKey, DirectionMatches>& directions,
    const std::vector<std::set<int>>& inlier_tags,
    const MapAlignmentOptions& options) {
  MapAlignmentResult result;
  result.T_reference_from_target =
      state.T_reference_from_group[reference].inverse() *
      state.T_reference_from_group[target];
  result.alignment_method = "apriltag+global-projective-ba";
  result.reference_2d_target_3d = evaluateDirection(
      sessions, state, directions.at({target, reference}), options);
  result.target_2d_reference_3d = evaluateDirection(
      sessions, state, directions.at({reference, target}), options);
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
  std::vector<double> feature_errors;
  for (DirectionKey key :
       {DirectionKey{target, reference}, DirectionKey{reference, target}})
    for (const auto& observation : directions.at(key).observations) {
      Eigen::Vector2d projected;
      if (projectFeature(sessions, state, observation, projected)) {
        const double error = (projected - observation.detected_px).norm();
        if (error <= options.feature_inlier_threshold_px)
          feature_errors.push_back(error);
      }
    }
  result.combined_feature_reprojection.inlier_reprojection =
      summarize(result.combined_feature_reprojection.inliers, 0,
                std::move(feature_errors));
  result.descriptor_matches =
      result.combined_feature_reprojection.correspondences;
  result.reference_keyframes = result.reference_2d_target_3d.keyframes;
  result.target_keyframes = result.target_2d_reference_3d.keyframes;
  const double gravity_cos = std::clamp(
      (result.T_reference_from_target.so3() * Eigen::Vector3d::UnitZ())
          .dot(Eigen::Vector3d::UnitZ()),
      -1.0, 1.0);
  result.gravity_axis_angle_rad = std::acos(gravity_cos);

  std::vector<int> ids;
  for (int id : inlier_tags[reference])
    if (inlier_tags[target].count(id) && state.T_reference_tag.count(id))
      ids.push_back(id);
  std::map<int, std::vector<double>> reference_tag_errors, target_tag_errors;
  std::map<int, size_t> reference_tag_observations, target_tag_observations;
  std::vector<double> all_reference_errors, all_target_errors;
  size_t reference_invalid = 0, target_invalid = 0;
  size_t reference_observations = 0, target_observations = 0;
  for (int id : ids) {
    MapAlignmentResult::ApriltagResult tag;
    tag.id = id;
    tag.size_m = sessions[reference].tags.at(id)->size_m;
    tag.T_reference_tag = state.T_reference_from_group[reference].inverse() *
                          state.T_reference_tag.at(id);
    const Sophus::SE3d T_reference_aligned_stored_target_tag =
        result.T_reference_from_target * sessions[target].tags.at(id)->T_w_tag;
    tag.T_reference_aligned_target_tag = tag.T_reference_tag;
    const Sophus::SE3d error =
        tag.T_reference_tag.inverse() * T_reference_aligned_stored_target_tag;
    tag.translation_error_m = error.translation().norm();
    tag.rotation_error_rad = error.so3().log().norm();
    double squared = 0;
    for (const auto& corner : tagCorners(tag.size_m))
      squared += (tag.T_reference_tag * corner -
                  T_reference_aligned_stored_target_tag * corner)
                     .squaredNorm();
    tag.corner_rmse_m = std::sqrt(squared / 4.0);
    result.apriltags.push_back(std::move(tag));
  }
  const auto evaluate_tags = [&](size_t group, bool reference_side) {
    const SessionData& session = sessions[group];
    for (const auto& observation : session.map->apriltag_observations) {
      if (std::find(ids.begin(), ids.end(), observation.tag_id) == ids.end())
        continue;
      const auto corners =
          tagCorners(session.tags.at(observation.tag_id)->size_m);
      const Sophus::SE3d T_group_tag =
          state.T_reference_from_group[group].inverse() *
          state.T_reference_tag.at(observation.tag_id);
      MapAlignmentResult::ApriltagObservationResult output;
      output.reference_side = reference_side;
      output.tag_id = observation.tag_id;
      output.tcid = observation.tcid;
      output.detected_px = observation.corners_px;
      double squared = 0;
      size_t valid = 0;
      for (size_t corner = 0; corner < 4; ++corner) {
        output.valid[corner] =
            project(session, observation.tcid, T_group_tag * corners[corner],
                    output.projected_px[corner]);
        if (output.valid[corner]) {
          const double error =
              (output.projected_px[corner] - output.detected_px[corner]).norm();
          output.corner_errors_px[corner] = error;
          squared += error * error;
          ++valid;
          if (reference_side) {
            all_reference_errors.push_back(error);
            reference_tag_errors[observation.tag_id].push_back(error);
          } else {
            all_target_errors.push_back(error);
            target_tag_errors[observation.tag_id].push_back(error);
          }
        } else if (reference_side)
          ++reference_invalid;
        else
          ++target_invalid;
      }
      output.rmse_px = valid ? std::sqrt(squared / valid) : 0.0;
      if (reference_side) {
        ++reference_observations;
        ++reference_tag_observations[observation.tag_id];
      } else {
        ++target_observations;
        ++target_tag_observations[observation.tag_id];
      }
      result.apriltag_observations.push_back(std::move(output));
    }
  };
  evaluate_tags(reference, true);
  evaluate_tags(target, false);
  for (auto& tag : result.apriltags) {
    tag.reference_reprojection = summarize(reference_tag_observations[tag.id],
                                           0, reference_tag_errors[tag.id]);
    tag.target_reprojection = summarize(target_tag_observations[tag.id], 0,
                                        target_tag_errors[tag.id]);
    std::vector<double> combined = reference_tag_errors[tag.id];
    combined.insert(combined.end(), target_tag_errors[tag.id].begin(),
                    target_tag_errors[tag.id].end());
    tag.combined_reprojection = summarize(
        reference_tag_observations[tag.id] + target_tag_observations[tag.id], 0,
        std::move(combined));
  }
  result.reference_apriltag_reprojection = summarize(
      reference_observations, reference_invalid, all_reference_errors);
  result.target_apriltag_reprojection =
      summarize(target_observations, target_invalid, all_target_errors);
  all_reference_errors.insert(all_reference_errors.end(),
                              all_target_errors.begin(),
                              all_target_errors.end());
  result.combined_apriltag_reprojection = summarize(
      reference_observations + target_observations,
      reference_invalid + target_invalid, std::move(all_reference_errors));
  return result;
}

void validate(const MapAlignmentOptions& options) {
  if (!options.use_apriltags)
    throw std::runtime_error(
        "projective map alignment requires AprilTag initialization");
  if (!options.min_common_apriltags ||
      !(options.feature_coarse_search_radius_px > 0) ||
      !(options.feature_reprojection_gate_px > 0) ||
      !(options.feature_huber_delta_px > 0) ||
      !(options.feature_inlier_threshold_px > 0) ||
      !options.min_projective_inliers || !options.min_projective_keyframes ||
      !options.max_projective_observations_per_landmark ||
      !options.max_projective_observations_per_direction ||
      options.min_projective_frame_separation_ns < 0 ||
      !(options.apriltag_weight > 0) ||
      !(options.apriltag_huber_delta_px > 0) ||
      !(options.apriltag_reprojection_gate_px > 0) ||
      !(options.apriltag_outlier_threshold_m > 0) ||
      !options.joint_refinement_iterations)
    throw std::runtime_error("invalid projective map alignment options");
}

}  // namespace

MultiMapAlignmentResult alignMapperMapSet(
    const std::vector<NamedMapperMap>& maps, const std::string& reference_group,
    const MapAlignmentOptions& options) {
  validate(options);
  if (maps.size() < 2)
    throw std::runtime_error("map alignment requires at least two maps");
  std::vector<SessionData> sessions;
  std::set<std::string> names;
  size_t reference = maps.size();
  for (size_t i = 0; i < maps.size(); ++i) {
    if (maps[i].group.empty() || !names.insert(maps[i].group).second)
      throw std::runtime_error("map alignment group names must be unique");
    if (maps[i].group == reference_group) reference = i;
    sessions.push_back(sessionData(maps[i]));
  }
  if (reference == maps.size())
    throw std::runtime_error("reference map group is missing");

  AlignmentState state;
  state.T_reference_from_group.assign(maps.size(), Sophus::SE3d());
  std::vector<std::set<int>> inlier_tags(maps.size());
  for (const auto& [id, unused] : sessions[reference].tags) {
    (void)unused;
    inlier_tags[reference].insert(id);
  }
  for (size_t group = 0; group < sessions.size(); ++group)
    if (group != reference)
      state.T_reference_from_group[group] = initializeFromTags(
          sessions[reference], sessions[group], options, inlier_tags[group]);
  for (const auto& [id, tag] : sessions[reference].tags) {
    size_t support = 0;
    for (const auto& ids : inlier_tags) support += ids.count(id);
    if (support >= 2) state.T_reference_tag.emplace(id, tag->T_w_tag);
  }
  if (state.T_reference_tag.size() < options.min_common_apriltags)
    throw std::runtime_error("insufficient shared AprilTags for global BA");
  for (auto& ids : inlier_tags)
    for (auto it = ids.begin(); it != ids.end();)
      if (!state.T_reference_tag.count(*it))
        it = ids.erase(it);
      else
        ++it;

  const std::vector<TagFactor> tags =
      tagFactors(sessions, state, inlier_tags, options);
  if (tags.empty())
    throw std::runtime_error("no valid AprilTag observations for global BA");
  const VariableLayout layout =
      variableLayout(sessions.size(), reference, state);
  auto directions = allMatches(
      sessions, state, options.feature_coarse_search_radius_px, options);
  auto features =
      activeFeatures(directions, reference, sessions.size(), options);
  size_t iterations =
      optimize(sessions, features, tags, layout, options, state);
  directions = allMatches(sessions, state, options.feature_reprojection_gate_px,
                          options);
  features = activeFeatures(directions, reference, sessions.size(), options);
  iterations += optimize(sessions, features, tags, layout, options, state);

  MultiMapAlignmentResult result;
  result.reference_group = reference_group;
  result.T_reference_tag = state.T_reference_tag;
  result.optimization_iterations = iterations;
  for (size_t group = 0; group < sessions.size(); ++group)
    result.T_reference_from_group.emplace(sessions[group].group,
                                          state.T_reference_from_group[group]);
  for (size_t i = 0; i < sessions.size(); ++i)
    for (size_t j = i + 1; j < sessions.size(); ++j) {
      size_t pair_reference = i, pair_target = j;
      if (j == reference) {
        pair_reference = j;
        pair_target = i;
      }
      result.pairs.emplace(std::make_pair(sessions[pair_reference].group,
                                          sessions[pair_target].group),
                           pairResult(sessions, pair_reference, pair_target,
                                      state, directions, inlier_tags, options));
    }
  return result;
}

MapAlignmentResult alignMapperMaps(const MapperMap& reference,
                                   const MapperMap& target,
                                   const MapAlignmentOptions& options) {
  const std::vector<NamedMapperMap> maps = {{"reference", std::cref(reference)},
                                            {"target", std::cref(target)}};
  MultiMapAlignmentResult result =
      alignMapperMapSet(maps, "reference", options);
  return result.pairs.at({"reference", "target"});
}

}  // namespace basalt
