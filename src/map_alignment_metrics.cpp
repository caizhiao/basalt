#include "map_alignment_metrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <basalt/utils/trajectory_smoothness.h>

namespace basalt {
namespace {

constexpr std::array<double, 9> kReprojectionHistogramEdgesPx = {
    0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0};
constexpr size_t kWorstEventCount = 10;

using ApriltagCorners = std::array<Eigen::Vector3d, 4>;

ApriltagCorners apriltagCorners(double size_m) {
  return {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size_m, 0, 0),
          Eigen::Vector3d(size_m, size_m, 0), Eigen::Vector3d(0, size_m, 0)};
}

uint64_t timestampDistance(int64_t lhs, int64_t rhs) {
  const uint64_t lhs_unsigned = static_cast<uint64_t>(lhs);
  const uint64_t rhs_unsigned = static_cast<uint64_t>(rhs);
  return lhs >= rhs ? lhs_unsigned - rhs_unsigned : rhs_unsigned - lhs_unsigned;
}

const TimedPose* nearestPose(const PoseTrajectory& trajectory, int64_t t_ns,
                             int64_t tolerance_ns) {
  if (trajectory.empty()) return nullptr;
  const auto it =
      std::lower_bound(trajectory.begin(), trajectory.end(), t_ns,
                       [](const TimedPose& pose, int64_t timestamp) {
                         return pose.t_ns < timestamp;
                       });
  const TimedPose* best = nullptr;
  uint64_t best_distance = std::numeric_limits<uint64_t>::max();
  if (it != trajectory.end()) {
    best = &*it;
    best_distance = timestampDistance(it->t_ns, t_ns);
  }
  if (it != trajectory.begin()) {
    const auto previous = std::prev(it);
    const uint64_t distance = timestampDistance(previous->t_ns, t_ns);
    if (distance < best_distance) {
      best = &*previous;
      best_distance = distance;
    }
  }
  if (best_distance > static_cast<uint64_t>(tolerance_ns)) return nullptr;
  return best;
}

bool projectWorldPoint(const MapperMap& map, const Sophus::SE3d& T_w_i,
                       size_t cam_id, const Eigen::Vector3d& p_w,
                       Eigen::Vector2d& pixel) {
  if (cam_id >= map.calibration.T_i_c.size() ||
      cam_id >= map.calibration.intrinsics.size())
    return false;
  const Sophus::SE3d T_w_c = T_w_i * map.calibration.T_i_c[cam_id];
  const Eigen::Vector3d p_c = T_w_c.inverse() * p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  return p_c.allFinite() &&
         map.calibration.intrinsics[cam_id].project(p_c_h, pixel) &&
         pixel.allFinite();
}

struct ReprojectionAccumulator {
  size_t total_observations = 0;
  size_t evaluated_observations = 0;
  size_t unmatched_pose_observations = 0;
  size_t missing_tag_observations = 0;
  size_t projection_failed_corners = 0;
  std::vector<double> errors_px;
};

struct GroupedReprojection {
  ReprojectionAccumulator overall;
  std::map<size_t, ReprojectionAccumulator> by_camera;
  std::map<int, ReprojectionAccumulator> by_tag;
};

std::array<ReprojectionAccumulator*, 3> accumulatorsFor(
    GroupedReprojection& grouped, size_t cam_id, int tag_id) {
  return {&grouped.overall, &grouped.by_camera[cam_id],
          &grouped.by_tag[tag_id]};
}

template <class Function>
void updateAccumulators(const std::array<ReprojectionAccumulator*, 3>& values,
                        Function&& function) {
  for (ReprojectionAccumulator* value : values) function(*value);
}

GroupedReprojection evaluateSelfReprojection(const MapperMap& map,
                                             const PoseTrajectory& trajectory,
                                             int64_t pose_tolerance_ns) {
  std::unordered_map<int, const MapperMapApriltag*> tags;
  tags.reserve(map.apriltags.size());
  for (const MapperMapApriltag& tag : map.apriltags) tags.emplace(tag.id, &tag);

  GroupedReprojection result;
  for (const MapperMapApriltagObservation& observation :
       map.apriltag_observations) {
    const auto accumulators =
        accumulatorsFor(result, observation.tcid.cam_id, observation.tag_id);
    updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
      ++value.total_observations;
    });

    const auto tag_it = tags.find(observation.tag_id);
    if (tag_it == tags.end()) {
      updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
        ++value.missing_tag_observations;
      });
      continue;
    }
    const TimedPose* pose =
        nearestPose(trajectory, observation.tcid.frame_id, pose_tolerance_ns);
    if (!pose) {
      updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
        ++value.unmatched_pose_observations;
      });
      continue;
    }
    updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
      ++value.evaluated_observations;
    });

    const MapperMapApriltag& tag = *tag_it->second;
    const ApriltagCorners corners = apriltagCorners(tag.size_m);
    for (size_t corner = 0; corner < corners.size(); ++corner) {
      Eigen::Vector2d projected;
      if (!projectWorldPoint(map, pose->T_w_i, observation.tcid.cam_id,
                             tag.T_w_tag * corners[corner], projected)) {
        updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
          ++value.projection_failed_corners;
        });
        continue;
      }
      const double error = (projected - observation.corners_px[corner]).norm();
      if (!std::isfinite(error)) {
        updateAccumulators(accumulators, [](ReprojectionAccumulator& value) {
          ++value.projection_failed_corners;
        });
        continue;
      }
      updateAccumulators(accumulators, [error](ReprojectionAccumulator& value) {
        value.errors_px.push_back(error);
      });
    }
  }
  return result;
}

void addCrossObservation(
    const MapAlignmentResult::ApriltagObservationResult& observation,
    GroupedReprojection& grouped, bool include_groups) {
  std::array<ReprojectionAccumulator*, 3> accumulators = {&grouped.overall,
                                                          nullptr, nullptr};
  size_t accumulator_count = 1;
  if (include_groups) {
    accumulators[1] = &grouped.by_camera[observation.tcid.cam_id];
    accumulators[2] = &grouped.by_tag[observation.tag_id];
    accumulator_count = 3;
  }
  for (size_t i = 0; i < accumulator_count; ++i) {
    ++accumulators[i]->total_observations;
    ++accumulators[i]->evaluated_observations;
  }
  for (size_t corner = 0; corner < observation.valid.size(); ++corner) {
    for (size_t i = 0; i < accumulator_count; ++i) {
      if (observation.valid[corner] &&
          std::isfinite(observation.corner_errors_px[corner])) {
        accumulators[i]->errors_px.push_back(
            observation.corner_errors_px[corner]);
      } else {
        ++accumulators[i]->projection_failed_corners;
      }
    }
  }
}

double percentile(const std::vector<double>& sorted, double fraction) {
  const double index = fraction * static_cast<double>(sorted.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(index));
  const size_t upper = static_cast<size_t>(std::ceil(index));
  const double alpha = index - static_cast<double>(lower);
  return (1.0 - alpha) * sorted[lower] + alpha * sorted[upper];
}

nlohmann::json reprojectionJson(const ReprojectionAccumulator& value) {
  nlohmann::json histogram = {
      {"edges_px", kReprojectionHistogramEdgesPx},
      {"counts",
       std::vector<size_t>(kReprojectionHistogramEdgesPx.size() - 1, 0)},
      {"overflow_count", 0}};
  std::vector<size_t> histogram_counts(kReprojectionHistogramEdgesPx.size() - 1,
                                       0);
  size_t overflow_count = 0;
  for (double error : value.errors_px) {
    const auto upper =
        std::upper_bound(kReprojectionHistogramEdgesPx.begin(),
                         kReprojectionHistogramEdgesPx.end(), error);
    if (upper == kReprojectionHistogramEdgesPx.end()) {
      ++overflow_count;
    } else {
      const size_t index = static_cast<size_t>(
          std::distance(kReprojectionHistogramEdgesPx.begin(), upper) - 1);
      ++histogram_counts[index];
    }
  }
  histogram["counts"] = histogram_counts;
  histogram["overflow_count"] = overflow_count;

  nlohmann::json result = {
      {"available", !value.errors_px.empty()},
      {"reason", value.errors_px.empty()
                     ? nlohmann::json("no valid reprojection corners")
                     : nlohmann::json(nullptr)},
      {"total_observations", value.total_observations},
      {"evaluated_observations", value.evaluated_observations},
      {"unmatched_pose_observations", value.unmatched_pose_observations},
      {"missing_tag_observations", value.missing_tag_observations},
      {"valid_corners", value.errors_px.size()},
      {"projection_failed_corners", value.projection_failed_corners},
      {"mean_px", nullptr},
      {"rmse_px", nullptr},
      {"stddev_px", nullptr},
      {"median_px", nullptr},
      {"p90_px", nullptr},
      {"p95_px", nullptr},
      {"p99_px", nullptr},
      {"max_px", nullptr},
      {"histogram_px", std::move(histogram)}};
  if (value.errors_px.empty()) return result;

  const double count = static_cast<double>(value.errors_px.size());
  const double sum =
      std::accumulate(value.errors_px.begin(), value.errors_px.end(), 0.0);
  const double squared_sum =
      std::inner_product(value.errors_px.begin(), value.errors_px.end(),
                         value.errors_px.begin(), 0.0);
  const double mean = sum / count;
  const double variance = std::max(0.0, squared_sum / count - mean * mean);
  std::vector<double> sorted = value.errors_px;
  std::sort(sorted.begin(), sorted.end());
  result["mean_px"] = mean;
  result["rmse_px"] = std::sqrt(squared_sum / count);
  result["stddev_px"] = std::sqrt(variance);
  result["median_px"] = percentile(sorted, 0.50);
  result["p90_px"] = percentile(sorted, 0.90);
  result["p95_px"] = percentile(sorted, 0.95);
  result["p99_px"] = percentile(sorted, 0.99);
  result["max_px"] = sorted.back();
  return result;
}

nlohmann::json groupedReprojectionJson(const GroupedReprojection& value) {
  nlohmann::json by_camera = nlohmann::json::array();
  for (const auto& [cam_id, accumulator] : value.by_camera) {
    nlohmann::json item = reprojectionJson(accumulator);
    item["cam_id"] = cam_id;
    by_camera.push_back(std::move(item));
  }
  nlohmann::json by_tag = nlohmann::json::array();
  for (const auto& [tag_id, accumulator] : value.by_tag) {
    nlohmann::json item = reprojectionJson(accumulator);
    item["tag_id"] = tag_id;
    by_tag.push_back(std::move(item));
  }
  return {{"overall", reprojectionJson(value.overall)},
          {"by_camera", std::move(by_camera)},
          {"by_tag", std::move(by_tag)}};
}

nlohmann::json unavailableMetricStatistics() {
  return {{"count", 0},     {"median", nullptr}, {"p95", nullptr},
          {"p99", nullptr}, {"rms", nullptr},    {"max", nullptr}};
}

nlohmann::json metricStatisticsJson(const TrajectoryMetricStatistics& value) {
  return {{"count", value.count}, {"median", value.median}, {"p95", value.p95},
          {"p99", value.p99},     {"rms", value.rms},       {"max", value.max}};
}

nlohmann::json worstEvents(const PoseTrajectory& trajectory,
                           const TrajectorySmoothnessSeries& smoothness,
                           const std::vector<double>& ranking) {
  std::vector<size_t> indices;
  indices.reserve(trajectory.size());
  for (size_t i = 0; i < trajectory.size(); ++i) {
    if (smoothness.valid[i] && std::isfinite(ranking[i])) indices.push_back(i);
  }
  std::stable_sort(indices.begin(), indices.end(),
                   [&ranking](size_t lhs, size_t rhs) {
                     return ranking[lhs] > ranking[rhs];
                   });
  if (indices.size() > kWorstEventCount) indices.resize(kWorstEventCount);

  nlohmann::json result = nlohmann::json::array();
  for (size_t rank = 0; rank < indices.size(); ++rank) {
    const size_t i = indices[rank];
    result.push_back(
        {{"rank", rank + 1},
         {"t_ns", trajectory[i].t_ns},
         {"elapsed_s", smoothness.elapsed_s[i]},
         {"translation_prediction_residual_m",
          smoothness.translation_residual_m[i]},
         {"rotation_prediction_residual_deg",
          smoothness.rotation_residual_deg[i]},
         {"linear_acceleration_mps2", smoothness.linear_acceleration_mps2[i]},
         {"angular_acceleration_radps2",
          smoothness.angular_acceleration_radps2[i]}});
  }
  return result;
}

nlohmann::json continuityJson(const PoseTrajectory& trajectory,
                              double max_dt_factor,
                              const std::string& timebase) {
  nlohmann::json result = {
      {"available", false},
      {"reason", nullptr},
      {"timebase", timebase},
      {"pose_count", trajectory.size()},
      {"duration_s", nullptr},
      {"nominal_dt_s", nullptr},
      {"valid_samples", 0},
      {"gap_excluded_samples", 0},
      {"metrics",
       {{"translation_prediction_residual_m", unavailableMetricStatistics()},
        {"rotation_prediction_residual_deg", unavailableMetricStatistics()},
        {"linear_acceleration_mps2", unavailableMetricStatistics()},
        {"angular_acceleration_radps2", unavailableMetricStatistics()}}},
      {"worst_events",
       {{"translation_prediction_residual", nlohmann::json::array()},
        {"rotation_prediction_residual", nlohmann::json::array()}}}};
  if (trajectory.size() >= 2) {
    result["duration_s"] =
        static_cast<double>(trajectory.back().t_ns - trajectory.front().t_ns) *
        1e-9;
  }
  if (trajectory.size() < 4) {
    result["reason"] = "trajectory smoothness requires at least four poses";
    return result;
  }

  try {
    const TrajectorySmoothnessSeries smoothness =
        analyzeTrajectorySmoothness(trajectory, max_dt_factor);
    const size_t valid_samples = static_cast<size_t>(
        std::count(smoothness.valid.begin(), smoothness.valid.end(), true));
    result["nominal_dt_s"] = smoothness.nominal_dt_s;
    result["valid_samples"] = valid_samples;
    result["gap_excluded_samples"] = trajectory.size() - 2 - valid_samples;
    if (valid_samples < 2) {
      result["reason"] = "fewer than two valid smoothness samples";
      return result;
    }
    result["available"] = true;
    result["metrics"]["translation_prediction_residual_m"] =
        metricStatisticsJson(trajectoryMetricStatistics(
            smoothness.translation_residual_m, smoothness.valid));
    result["metrics"]["rotation_prediction_residual_deg"] =
        metricStatisticsJson(trajectoryMetricStatistics(
            smoothness.rotation_residual_deg, smoothness.valid));
    result["metrics"]["linear_acceleration_mps2"] =
        metricStatisticsJson(trajectoryMetricStatistics(
            smoothness.linear_acceleration_mps2, smoothness.valid));
    result["metrics"]["angular_acceleration_radps2"] =
        metricStatisticsJson(trajectoryMetricStatistics(
            smoothness.angular_acceleration_radps2, smoothness.valid));
    result["worst_events"]["translation_prediction_residual"] =
        worstEvents(trajectory, smoothness, smoothness.translation_residual_m);
    result["worst_events"]["rotation_prediction_residual"] =
        worstEvents(trajectory, smoothness, smoothness.rotation_residual_deg);
  } catch (const std::exception& error) {
    result["reason"] = error.what();
  }
  return result;
}

std::string markdownNumber(const nlohmann::json& value, int precision = 4) {
  if (value.is_null()) return "N/A";
  if (value.is_number_unsigned()) return std::to_string(value.get<size_t>());
  if (value.is_number_integer()) return std::to_string(value.get<int64_t>());
  if (!value.is_number_float()) return value.dump();
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(precision) << value.get<double>();
  return stream.str();
}

std::string markdownField(const nlohmann::json& object, const char* key,
                          int precision = 4) {
  const auto it = object.find(key);
  return it == object.end() ? "N/A" : markdownNumber(*it, precision);
}

void appendReprojectionOverallTable(
    std::ostringstream& stream, const nlohmann::json& section,
    const std::vector<std::pair<std::string, std::string>>& entries) {
  stream << "| Direction | Available | Observations | Evaluated | Unmatched | "
            "Valid corners | Failed corners | RMSE px | Median px | P95 px | "
            "P99 px | Max px |\n"
         << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const auto& [key, label] : entries) {
    const nlohmann::json& value = section.at(key).at("overall");
    stream << "| " << label << " | "
           << (value.at("available").get<bool>() ? "yes" : "no") << " | "
           << markdownField(value, "total_observations", 0) << " | "
           << markdownField(value, "evaluated_observations", 0) << " | "
           << markdownField(value, "unmatched_pose_observations", 0) << " | "
           << markdownField(value, "valid_corners", 0) << " | "
           << markdownField(value, "projection_failed_corners", 0) << " | "
           << markdownField(value, "rmse_px") << " | "
           << markdownField(value, "median_px") << " | "
           << markdownField(value, "p95_px") << " | "
           << markdownField(value, "p99_px") << " | "
           << markdownField(value, "max_px") << " |\n";
  }
}

void appendReprojectionBreakdownTable(
    std::ostringstream& stream, const nlohmann::json& section,
    const std::vector<std::pair<std::string, std::string>>& entries,
    const char* array_key, const char* id_key, const char* id_label) {
  stream << "| Direction | " << id_label
         << " | Observations | Valid corners | Failed corners | RMSE px | "
            "Median px | P95 px | P99 px | Max px |\n"
         << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
  bool any = false;
  for (const auto& [key, label] : entries) {
    for (const nlohmann::json& value : section.at(key).at(array_key)) {
      any = true;
      stream << "| " << label << " | " << markdownField(value, id_key, 0)
             << " | " << markdownField(value, "total_observations", 0) << " | "
             << markdownField(value, "valid_corners", 0) << " | "
             << markdownField(value, "projection_failed_corners", 0) << " | "
             << markdownField(value, "rmse_px") << " | "
             << markdownField(value, "median_px") << " | "
             << markdownField(value, "p95_px") << " | "
             << markdownField(value, "p99_px") << " | "
             << markdownField(value, "max_px") << " |\n";
    }
  }
  if (!any)
    stream << "| N/A | N/A | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |\n";
}

std::string renderMarkdown(const nlohmann::json& report) {
  std::ostringstream stream;
  stream
      << "# Basalt Map Alignment Evaluation\n\n"
      << "Self-reprojection consistency is a drift proxy based on the same "
         "map observations; it is not independent trajectory ground truth.\n\n"
      << "## Evaluation Configuration\n\n"
      << "| Setting | Value |\n|---|---:|\n"
      << "| Smoothness model | SE(3) constant velocity |\n"
      << "| Smoothness max dt factor | "
      << markdownField(report.at("options"), "smoothness_max_dt_factor")
      << " |\n"
      << "| Observation pose tolerance ns | "
      << markdownField(report.at("options"), "observation_pose_tolerance_ns", 0)
      << " |\n\n";

  const nlohmann::json& continuity = report.at("trajectory_continuity");
  stream
      << "## Trajectory Continuity\n\n"
      << "| Side | Available | Timebase | Poses | Duration s | Nominal dt s | "
         "Valid samples | Gap-excluded samples |\n"
      << "|---|---:|---|---:|---:|---:|---:|---:|\n";
  for (const char* side : {"left", "right"}) {
    const nlohmann::json& value = continuity.at(side);
    stream << "| " << side << " | "
           << (value.at("available").get<bool>() ? "yes" : "no") << " | "
           << value.at("timebase").get<std::string>() << " | "
           << markdownField(value, "pose_count", 0) << " | "
           << markdownField(value, "duration_s") << " | "
           << markdownField(value, "nominal_dt_s", 6) << " | "
           << markdownField(value, "valid_samples", 0) << " | "
           << markdownField(value, "gap_excluded_samples", 0) << " |\n";
  }
  stream
      << "\n| Side | Metric | Unit | Count | Median | P95 | P99 | RMS | Max |\n"
      << "|---|---|---|---:|---:|---:|---:|---:|---:|\n";
  const std::array<std::array<const char*, 3>, 4> metrics = {
      {{"translation_prediction_residual_m", "Translation prediction residual",
        "m"},
       {"rotation_prediction_residual_deg", "Rotation prediction residual",
        "deg"},
       {"linear_acceleration_mps2", "Linear acceleration", "m/s^2"},
       {"angular_acceleration_radps2", "Angular acceleration", "rad/s^2"}}};
  for (const char* side : {"left", "right"}) {
    for (const auto& metric : metrics) {
      const nlohmann::json& value =
          continuity.at(side).at("metrics").at(metric[0]);
      stream << "| " << side << " | " << metric[1] << " | " << metric[2]
             << " | " << markdownField(value, "count", 0) << " | "
             << markdownField(value, "median") << " | "
             << markdownField(value, "p95") << " | "
             << markdownField(value, "p99") << " | "
             << markdownField(value, "rms") << " | "
             << markdownField(value, "max") << " |\n";
    }
  }

  stream
      << "\n### Worst Continuity Events\n\n"
      << "| Side | Ranked by | Rank | t_ns | Elapsed s | Translation residual "
         "m | Rotation residual deg | Linear accel m/s^2 | Angular accel "
         "rad/s^2 |\n"
      << "|---|---|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const char* side : {"left", "right"}) {
    const nlohmann::json& worst = continuity.at(side).at("worst_events");
    for (const auto& ranked :
         {std::pair<const char*, const char*>{"translation_prediction_residual",
                                              "translation"},
          {"rotation_prediction_residual", "rotation"}}) {
      for (const nlohmann::json& event : worst.at(ranked.first)) {
        stream << "| " << side << " | " << ranked.second << " | "
               << markdownField(event, "rank", 0) << " | "
               << markdownField(event, "t_ns", 0) << " | "
               << markdownField(event, "elapsed_s") << " | "
               << markdownField(event, "translation_prediction_residual_m")
               << " | "
               << markdownField(event, "rotation_prediction_residual_deg")
               << " | " << markdownField(event, "linear_acceleration_mps2")
               << " | " << markdownField(event, "angular_acceleration_radps2")
               << " |\n";
      }
    }
  }

  const nlohmann::json& self = report.at("self_reprojection_consistency");
  const std::vector<std::pair<std::string, std::string>> self_entries = {
      {"left", "left"}, {"right", "right"}};
  stream << "\n## Self-Reprojection Consistency\n\n"
         << "### Overall\n\n";
  appendReprojectionOverallTable(stream, self, self_entries);
  stream << "\n### Per Camera\n\n";
  appendReprojectionBreakdownTable(stream, self, self_entries, "by_camera",
                                   "cam_id", "Camera");
  stream << "\n### Per Tag\n\n";
  appendReprojectionBreakdownTable(stream, self, self_entries, "by_tag",
                                   "tag_id", "Tag");

  const nlohmann::json& cross = report.at("map_alignment_cross_reprojection");
  const std::vector<std::pair<std::string, std::string>> cross_entries = {
      {"right_map_tag_to_left_detection", "right map tag -> left detection"},
      {"left_map_tag_to_right_detection", "left map tag -> right detection"},
      {"combined", "combined"}};
  const std::vector<std::pair<std::string, std::string>> cross_breakdowns = {
      cross_entries[0], cross_entries[1]};
  stream << "\n## Map Alignment Cross-Reprojection\n\n"
         << "Cross-reprojection retains the mapper keyframe pose convention "
            "used by alignment optimization.\n\n"
         << "### Overall\n\n";
  appendReprojectionOverallTable(stream, cross, cross_entries);
  stream << "\n### Per Camera\n\n";
  appendReprojectionBreakdownTable(stream, cross, cross_breakdowns, "by_camera",
                                   "cam_id", "Camera");
  stream << "\n### Per Tag\n\n";
  appendReprojectionBreakdownTable(stream, cross, cross_breakdowns, "by_tag",
                                   "tag_id", "Tag");
  return stream.str();
}

}  // namespace

MapAlignmentEvaluationOutput evaluateMapAlignmentMetrics(
    const MapperMap& reference, const MapperMap& target,
    const PoseTrajectory& reference_trajectory,
    const PoseTrajectory& target_trajectory,
    const PoseTrajectory& aligned_target_trajectory,
    const MapAlignmentResult& alignment, const TimeSyncModel& sync,
    const MapAlignmentEvaluationOptions& options) {
  if (!(options.smoothness_max_dt_factor > 1.0) ||
      !std::isfinite(options.smoothness_max_dt_factor)) {
    throw std::invalid_argument(
        "smoothness max dt factor must be finite and greater than 1");
  }
  if (options.observation_pose_tolerance_ns < 0) {
    throw std::invalid_argument(
        "observation pose tolerance must be nonnegative");
  }

  const GroupedReprojection reference_self = evaluateSelfReprojection(
      reference, reference_trajectory, options.observation_pose_tolerance_ns);
  const GroupedReprojection target_self = evaluateSelfReprojection(
      target, target_trajectory, options.observation_pose_tolerance_ns);

  GroupedReprojection right_tag_to_left_detection;
  GroupedReprojection left_tag_to_right_detection;
  GroupedReprojection combined_cross;
  for (const MapAlignmentResult::ApriltagObservationResult& observation :
       alignment.apriltag_observations) {
    GroupedReprojection& direction = observation.reference_side
                                         ? right_tag_to_left_detection
                                         : left_tag_to_right_detection;
    addCrossObservation(observation, direction, true);
    addCrossObservation(observation, combined_cross, false);
  }

  nlohmann::json report;
  report["format"] = "basalt_map_alignment_evaluation_v1";
  report["options"] = {
      {"smoothness_model", "se3_constant_velocity"},
      {"smoothness_max_dt_factor", options.smoothness_max_dt_factor},
      {"observation_pose_tolerance_ns", options.observation_pose_tolerance_ns},
      {"reprojection_histogram_edges_px", kReprojectionHistogramEdgesPx},
      {"reprojection_histogram_overflow", ">=20 px"}};
  report["sync"] = timeSyncModelJson(sync);
  report["trajectory_continuity"] = {
      {"left", continuityJson(reference_trajectory,
                              options.smoothness_max_dt_factor, "native_left")},
      {"right", continuityJson(aligned_target_trajectory,
                               options.smoothness_max_dt_factor,
                               "aligned_and_synchronized_to_left")}};
  report["self_reprojection_consistency"] = {
      {"semantics",
       "drift proxy using each map's reconstructed tags and final native "
       "trajectory; not independent trajectory ground truth"},
      {"pose_source", "final_native_full_rate_trajectory"},
      {"left", groupedReprojectionJson(reference_self)},
      {"right", groupedReprojectionJson(target_self)}};
  report["map_alignment_cross_reprojection"] = {
      {"pose_source", "mapper_map_keyframes"},
      {"right_map_tag_to_left_detection",
       groupedReprojectionJson(right_tag_to_left_detection)},
      {"left_map_tag_to_right_detection",
       groupedReprojectionJson(left_tag_to_right_detection)},
      {"combined", groupedReprojectionJson(combined_cross)}};

  MapAlignmentEvaluationOutput output;
  output.report = std::move(report);
  output.markdown = renderMarkdown(output.report);
  return output;
}

}  // namespace basalt
