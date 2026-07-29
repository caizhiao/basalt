#include <basalt/utils/mapper_apriltag_diagnostics.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <basalt/utils/filesystem.h>

namespace basalt {
namespace {

struct ReprojectionAccumulator {
  size_t total_observations = 0;
  size_t evaluated_observations = 0;
  size_t missing_tag_observations = 0;
  size_t missing_pose_observations = 0;
  size_t projection_failed_corners = 0;
  size_t over_5_px = 0;
  size_t over_15_px = 0;
  size_t over_50_px = 0;
  std::vector<double> errors_px;
};

struct GroupedReprojection {
  ReprojectionAccumulator overall;
  std::map<size_t, ReprojectionAccumulator> by_camera;
  std::map<int, ReprojectionAccumulator> by_tag;
};

struct Snapshot {
  std::string stage;
  std::optional<int> accepted_iteration;
  std::optional<double> robust_cost;
  GroupedReprojection all_mapper_tags;
  GroupedReprojection vio_common_tags;
};

using WorldCornerMap = MapperApriltagWorldCornerMap;

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(field);
  return fields;
}

double percentile(const std::vector<double>& sorted, double fraction) {
  const double index = fraction * static_cast<double>(sorted.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(index));
  const size_t upper = static_cast<size_t>(std::ceil(index));
  const double alpha = index - static_cast<double>(lower);
  return (1.0 - alpha) * sorted[lower] + alpha * sorted[upper];
}

const TimedPose* nearestPose(const PoseTrajectory& trajectory, int64_t t_ns) {
  if (trajectory.empty()) return nullptr;
  const auto it =
      std::lower_bound(trajectory.begin(), trajectory.end(), t_ns,
                       [](const TimedPose& pose, int64_t timestamp) {
                         return pose.t_ns < timestamp;
                       });
  const TimedPose* best = nullptr;
  uint64_t best_distance = std::numeric_limits<uint64_t>::max();
  const auto consider = [&](const TimedPose& candidate) {
    const uint64_t distance = candidate.t_ns >= t_ns
                                  ? static_cast<uint64_t>(candidate.t_ns) -
                                        static_cast<uint64_t>(t_ns)
                                  : static_cast<uint64_t>(t_ns) -
                                        static_cast<uint64_t>(candidate.t_ns);
    if (distance < best_distance) {
      best = &candidate;
      best_distance = distance;
    }
  };
  if (it != trajectory.end()) consider(*it);
  if (it != trajectory.begin()) consider(*std::prev(it));
  return best_distance <=
                 static_cast<uint64_t>(kMapperTrajectoryTimestampToleranceNs)
             ? best
             : nullptr;
}

bool projectWorldPoint(const Calibration<double>& calibration,
                       const Sophus::SE3d& T_w_i, size_t cam_id,
                       const Eigen::Vector3d& p_w, Eigen::Vector2d& pixel) {
  if (cam_id >= calibration.T_i_c.size() ||
      cam_id >= calibration.intrinsics.size()) {
    return false;
  }
  const Sophus::SE3d T_w_c = T_w_i * calibration.T_i_c[cam_id];
  const Eigen::Vector3d p_c = T_w_c.inverse() * p_w;
  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  return p_c.allFinite() &&
         calibration.intrinsics[cam_id].project(p_c_h, pixel) &&
         pixel.allFinite();
}

std::array<ReprojectionAccumulator*, 3> accumulatorsFor(
    GroupedReprojection& grouped, size_t cam_id, int tag_id) {
  return {&grouped.overall, &grouped.by_camera[cam_id],
          &grouped.by_tag[tag_id]};
}

template <class Function>
void update(const std::array<ReprojectionAccumulator*, 3>& accumulators,
            Function&& function) {
  for (ReprojectionAccumulator* accumulator : accumulators) {
    function(*accumulator);
  }
}

GroupedReprojection evaluate(
    const Calibration<double>& calibration,
    const Eigen::aligned_vector<MapperApriltagObservation>& observations,
    const WorldCornerMap& tags,
    const std::function<const Sophus::SE3d*(int64_t)>& pose_for_timestamp,
    bool filter_to_present_tags = false) {
  GroupedReprojection result;
  for (const MapperApriltagObservation& observation : observations) {
    if (filter_to_present_tags && tags.count(observation.tag_id) == 0) continue;
    const auto accumulators =
        accumulatorsFor(result, observation.cam_id, observation.tag_id);
    update(accumulators, [](ReprojectionAccumulator& accumulator) {
      ++accumulator.total_observations;
    });

    const auto tag_it = tags.find(observation.tag_id);
    if (tag_it == tags.end()) {
      update(accumulators, [](ReprojectionAccumulator& accumulator) {
        ++accumulator.missing_tag_observations;
      });
      continue;
    }
    const Sophus::SE3d* pose = pose_for_timestamp(observation.t_ns);
    if (!pose) {
      update(accumulators, [](ReprojectionAccumulator& accumulator) {
        ++accumulator.missing_pose_observations;
      });
      continue;
    }
    update(accumulators, [](ReprojectionAccumulator& accumulator) {
      ++accumulator.evaluated_observations;
    });

    for (size_t corner = 0; corner < 4; ++corner) {
      Eigen::Vector2d projection;
      if (!projectWorldPoint(calibration, *pose, observation.cam_id,
                             tag_it->second.corners_w[corner], projection)) {
        update(accumulators, [](ReprojectionAccumulator& accumulator) {
          ++accumulator.projection_failed_corners;
        });
        continue;
      }
      const double error = (projection - observation.corners_px[corner]).norm();
      if (!std::isfinite(error)) {
        update(accumulators, [](ReprojectionAccumulator& accumulator) {
          ++accumulator.projection_failed_corners;
        });
        continue;
      }
      update(accumulators, [error](ReprojectionAccumulator& accumulator) {
        accumulator.errors_px.push_back(error);
        if (error > 5.0) ++accumulator.over_5_px;
        if (error > 15.0) ++accumulator.over_15_px;
        if (error > 50.0) ++accumulator.over_50_px;
      });
    }
  }
  return result;
}

WorldCornerMap mapperWorldCorners(const NfrMapper& mapper) {
  WorldCornerMap result;
  for (const auto& [tag_id, state] : mapper.apriltag_states) {
    MapperApriltagWorldCorners tag;
    tag.tag_size_m = state.size_m;
    const std::array<Eigen::Vector3d, 4> local = {
        Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(state.size_m, 0, 0),
        Eigen::Vector3d(state.size_m, state.size_m, 0),
        Eigen::Vector3d(0, state.size_m, 0)};
    for (size_t corner = 0; corner < local.size(); ++corner) {
      tag.corners_w[corner] = state.T_w_tag * local[corner];
    }
    result.emplace(tag_id, std::move(tag));
  }
  return result;
}

WorldCornerMap commonTags(const WorldCornerMap& values,
                          const WorldCornerMap& reference) {
  WorldCornerMap result;
  for (const auto& [tag_id, corners] : values) {
    if (reference.count(tag_id) != 0) result.emplace(tag_id, corners);
  }
  return result;
}

nlohmann::json observationSummaryJson(
    const Eigen::aligned_vector<MapperApriltagObservation>& observations) {
  struct Summary {
    int64_t first_t_ns = std::numeric_limits<int64_t>::max();
    int64_t last_t_ns = std::numeric_limits<int64_t>::min();
    std::set<int64_t> frames;
    std::map<size_t, size_t> camera_counts;
    size_t observation_count = 0;
  };
  std::map<int, Summary> by_tag;
  for (const auto& observation : observations) {
    Summary& summary = by_tag[observation.tag_id];
    summary.first_t_ns = std::min(summary.first_t_ns, observation.t_ns);
    summary.last_t_ns = std::max(summary.last_t_ns, observation.t_ns);
    summary.frames.insert(observation.t_ns);
    ++summary.camera_counts[observation.cam_id];
    ++summary.observation_count;
  }

  nlohmann::json result = nlohmann::json::array();
  for (const auto& [tag_id, summary] : by_tag) {
    const double span_s =
        static_cast<double>(summary.last_t_ns - summary.first_t_ns) * 1e-9;
    nlohmann::json cameras = nlohmann::json::array();
    for (const auto& [cam_id, count] : summary.camera_counts) {
      cameras.push_back({{"cam_id", cam_id}, {"observation_count", count}});
    }
    result.push_back({{"tag_id", tag_id},
                      {"first_t_ns", summary.first_t_ns},
                      {"last_t_ns", summary.last_t_ns},
                      {"time_span_s", span_s},
                      {"long_range_revisit", span_s >= 30.0},
                      {"frame_count", summary.frames.size()},
                      {"observation_count", summary.observation_count},
                      {"by_camera", std::move(cameras)}});
  }
  return result;
}

nlohmann::json statisticsJson(const ReprojectionAccumulator& value) {
  nlohmann::json result = {
      {"available", !value.errors_px.empty()},
      {"reason", value.errors_px.empty()
                     ? nlohmann::json("no valid reprojection corners")
                     : nlohmann::json(nullptr)},
      {"total_observations", value.total_observations},
      {"evaluated_observations", value.evaluated_observations},
      {"missing_tag_observations", value.missing_tag_observations},
      {"missing_pose_observations", value.missing_pose_observations},
      {"projection_failed_corners", value.projection_failed_corners},
      {"valid_corners", value.errors_px.size()},
      {"over_5_px", value.over_5_px},
      {"over_15_px", value.over_15_px},
      {"over_50_px", value.over_50_px},
      {"mean_px", nullptr},
      {"rmse_px", nullptr},
      {"median_px", nullptr},
      {"p90_px", nullptr},
      {"p95_px", nullptr},
      {"p99_px", nullptr},
      {"max_px", nullptr}};
  if (value.errors_px.empty()) return result;

  const double count = static_cast<double>(value.errors_px.size());
  const double sum =
      std::accumulate(value.errors_px.begin(), value.errors_px.end(), 0.0);
  const double squared_sum =
      std::inner_product(value.errors_px.begin(), value.errors_px.end(),
                         value.errors_px.begin(), 0.0);
  std::vector<double> sorted = value.errors_px;
  std::sort(sorted.begin(), sorted.end());
  result["mean_px"] = sum / count;
  result["rmse_px"] = std::sqrt(squared_sum / count);
  result["median_px"] = percentile(sorted, 0.50);
  result["p90_px"] = percentile(sorted, 0.90);
  result["p95_px"] = percentile(sorted, 0.95);
  result["p99_px"] = percentile(sorted, 0.99);
  result["max_px"] = sorted.back();
  return result;
}

nlohmann::json groupedJson(const GroupedReprojection& value) {
  nlohmann::json by_camera = nlohmann::json::array();
  for (const auto& [cam_id, accumulator] : value.by_camera) {
    nlohmann::json item = statisticsJson(accumulator);
    item["cam_id"] = cam_id;
    by_camera.push_back(std::move(item));
  }
  nlohmann::json by_tag = nlohmann::json::array();
  for (const auto& [tag_id, accumulator] : value.by_tag) {
    nlohmann::json item = statisticsJson(accumulator);
    item["tag_id"] = tag_id;
    by_tag.push_back(std::move(item));
  }
  return {{"overall", statisticsJson(value.overall)},
          {"by_camera", std::move(by_camera)},
          {"by_tag", std::move(by_tag)}};
}

void writeCsvRow(std::ostream& stream, const Snapshot& snapshot,
                 const std::string& scope, const std::string& group_type,
                 const std::string& group_id,
                 const ReprojectionAccumulator& accumulator) {
  const nlohmann::json stats = statisticsJson(accumulator);
  const auto field = [&stats](const char* name) {
    return stats[name].is_null() ? std::string() : stats[name].dump();
  };
  stream << snapshot.stage << ',';
  if (snapshot.accepted_iteration) stream << *snapshot.accepted_iteration;
  stream << ',' << scope << ',' << group_type << ',' << group_id << ','
         << accumulator.total_observations << ','
         << accumulator.evaluated_observations << ','
         << accumulator.missing_tag_observations << ','
         << accumulator.missing_pose_observations << ','
         << accumulator.errors_px.size() << ','
         << accumulator.projection_failed_corners << ','
         << accumulator.over_5_px << ',' << accumulator.over_15_px << ','
         << accumulator.over_50_px << ',' << field("mean_px") << ','
         << field("rmse_px") << ',' << field("median_px") << ','
         << field("p90_px") << ',' << field("p95_px") << ',' << field("p99_px")
         << ',' << field("max_px") << ',';
  if (snapshot.robust_cost)
    stream << std::setprecision(17) << *snapshot.robust_cost;
  stream << '\n';
}

void writeGroupedCsv(std::ostream& stream, const Snapshot& snapshot,
                     const std::string& scope,
                     const GroupedReprojection& grouped) {
  writeCsvRow(stream, snapshot, scope, "overall", "", grouped.overall);
  for (const auto& [cam_id, accumulator] : grouped.by_camera) {
    writeCsvRow(stream, snapshot, scope, "camera", std::to_string(cam_id),
                accumulator);
  }
  for (const auto& [tag_id, accumulator] : grouped.by_tag) {
    writeCsvRow(stream, snapshot, scope, "tag", std::to_string(tag_id),
                accumulator);
  }
}

void printSnapshot(const Snapshot& snapshot) {
  const nlohmann::json all = statisticsJson(snapshot.all_mapper_tags.overall);
  const nlohmann::json common =
      statisticsJson(snapshot.vio_common_tags.overall);
  const auto printable = [](const nlohmann::json& value) {
    return value.is_null() ? std::string("n/a") : value.dump();
  };
  std::cout << "AprilTag reprojection diagnostics: stage " << snapshot.stage;
  if (snapshot.accepted_iteration) {
    std::cout << " accepted_iter " << *snapshot.accepted_iteration;
  }
  std::cout << " all_rmse_px " << printable(all["rmse_px"]) << " all_p95_px "
            << printable(all["p95_px"]) << " common_rmse_px "
            << printable(common["rmse_px"]) << " common_p95_px "
            << printable(common["p95_px"]) << std::endl;
}

}  // namespace

struct MapperApriltagDiagnostics::Impl {
  Impl(const Calibration<double>& calibration,
       const Eigen::aligned_vector<MapperApriltagObservation>& observations,
       std::string output_directory)
      : calibration(calibration),
        observations(observations),
        output_directory(std::move(output_directory)) {}

  Calibration<double> calibration;
  Eigen::aligned_vector<MapperApriltagObservation> observations;
  std::string output_directory;
  std::string vio_corners_path;
  bool vio_available = false;
  std::string vio_unavailable_reason = "not loaded";
  WorldCornerMap vio_tags;
  std::vector<Snapshot> snapshots;
};

MapperApriltagWorldCornerMap loadMapperApriltagWorldCornersCsv(
    const std::string& path) {
  std::ifstream stream(path);
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open VIO AprilTag corners: " + path);
  }
  std::string line;
  if (!std::getline(stream, line) ||
      line != "tag_id,tag_size_m,corner_idx,x_w,y_w,z_w") {
    throw std::runtime_error("unexpected VIO AprilTag corners header: " + path);
  }

  struct Partial {
    MapperApriltagWorldCorners tag;
    std::array<bool, 4> present = {false, false, false, false};
  };
  Eigen::aligned_map<int, Partial> partials;
  size_t line_number = 1;
  while (std::getline(stream, line)) {
    ++line_number;
    if (line.empty()) continue;
    const std::vector<std::string> fields = splitCsvLine(line);
    if (fields.size() != 6) {
      throw std::runtime_error("malformed VIO AprilTag corners row " +
                               std::to_string(line_number));
    }
    try {
      const int tag_id = std::stoi(fields[0]);
      const double tag_size_m = std::stod(fields[1]);
      const int corner = std::stoi(fields[2]);
      if (corner < 0 || corner >= 4 || !std::isfinite(tag_size_m) ||
          !(tag_size_m > 0.0)) {
        throw std::runtime_error("invalid value");
      }
      Partial& partial = partials[tag_id];
      if (partial.present[corner]) throw std::runtime_error("duplicate corner");
      if (partial.tag.tag_size_m != 0.0 &&
          std::abs(partial.tag.tag_size_m - tag_size_m) > 1e-9) {
        throw std::runtime_error("inconsistent tag size");
      }
      partial.tag.tag_size_m = tag_size_m;
      Eigen::Vector3d value(std::stod(fields[3]), std::stod(fields[4]),
                            std::stod(fields[5]));
      if (!value.allFinite()) throw std::runtime_error("non-finite corner");
      partial.tag.corners_w[corner] = value;
      partial.present[corner] = true;
    } catch (const std::exception& error) {
      throw std::runtime_error("invalid VIO AprilTag corners row " +
                               std::to_string(line_number) + ": " +
                               error.what());
    }
  }

  MapperApriltagWorldCornerMap result;
  for (auto& [tag_id, partial] : partials) {
    if (std::find(partial.present.begin(), partial.present.end(), false) !=
        partial.present.end()) {
      throw std::runtime_error("VIO AprilTag " + std::to_string(tag_id) +
                               " does not contain four corners");
    }
    result.emplace(tag_id, std::move(partial.tag));
  }
  if (result.empty()) {
    throw std::runtime_error("VIO AprilTag corners file contains no tags");
  }
  return result;
}

MapperApriltagDiagnostics::MapperApriltagDiagnostics(
    const Calibration<double>& calibration,
    const Eigen::aligned_vector<MapperApriltagObservation>& observations,
    std::string output_directory)
    : impl_(std::make_shared<Impl>(calibration, observations,
                                   std::move(output_directory))) {}

void MapperApriltagDiagnostics::loadVioBaseline(
    const std::string& corners_path, const PoseTrajectory& vio_trajectory) {
  impl_->vio_corners_path = corners_path;
  impl_->vio_tags = loadMapperApriltagWorldCornersCsv(corners_path);
  impl_->vio_available = true;
  impl_->vio_unavailable_reason.clear();

  Snapshot snapshot;
  snapshot.stage = "vio_baseline";
  const auto pose_for_timestamp =
      [&vio_trajectory](int64_t t_ns) -> const Sophus::SE3d* {
    const TimedPose* pose = nearestPose(vio_trajectory, t_ns);
    return pose ? &pose->T_w_i : nullptr;
  };
  snapshot.vio_common_tags =
      evaluate(impl_->calibration, impl_->observations, impl_->vio_tags,
               pose_for_timestamp, true);
  snapshot.all_mapper_tags = snapshot.vio_common_tags;
  impl_->snapshots.push_back(std::move(snapshot));
  printSnapshot(impl_->snapshots.back());
}

void MapperApriltagDiagnostics::markVioBaselineUnavailable(
    const std::string& corners_path, const std::string& reason) {
  impl_->vio_corners_path = corners_path;
  impl_->vio_available = false;
  impl_->vio_unavailable_reason = reason;
}

void MapperApriltagDiagnostics::captureMapper(
    const std::string& stage, const NfrMapper& mapper,
    std::optional<int> accepted_iteration) {
  Snapshot snapshot;
  snapshot.stage = stage;
  snapshot.accepted_iteration = accepted_iteration;
  snapshot.robust_cost = mapper.computeApriltagError();
  const WorldCornerMap tags = mapperWorldCorners(mapper);
  const auto pose_for_timestamp =
      [&mapper](int64_t t_ns) -> const Sophus::SE3d* {
    const auto it = mapper.getFramePoses().find(t_ns);
    return it == mapper.getFramePoses().end() ? nullptr : &it->second.getPose();
  };
  snapshot.all_mapper_tags = evaluate(impl_->calibration, impl_->observations,
                                      tags, pose_for_timestamp);
  snapshot.vio_common_tags =
      evaluate(impl_->calibration, impl_->observations,
               commonTags(tags, impl_->vio_tags), pose_for_timestamp, true);
  impl_->snapshots.push_back(std::move(snapshot));
  printSnapshot(impl_->snapshots.back());
}

void MapperApriltagDiagnostics::captureTrajectory(
    const std::string& stage, const PoseTrajectory& trajectory,
    const NfrMapper& mapper) {
  Snapshot snapshot;
  snapshot.stage = stage;
  snapshot.robust_cost = mapper.computeApriltagError();
  const WorldCornerMap tags = mapperWorldCorners(mapper);
  const auto pose_for_timestamp =
      [&trajectory](int64_t t_ns) -> const Sophus::SE3d* {
    const TimedPose* pose = nearestPose(trajectory, t_ns);
    return pose ? &pose->T_w_i : nullptr;
  };
  snapshot.all_mapper_tags = evaluate(impl_->calibration, impl_->observations,
                                      tags, pose_for_timestamp);
  snapshot.vio_common_tags =
      evaluate(impl_->calibration, impl_->observations,
               commonTags(tags, impl_->vio_tags), pose_for_timestamp, true);
  impl_->snapshots.push_back(std::move(snapshot));
  printSnapshot(impl_->snapshots.back());
}

void MapperApriltagDiagnostics::write(
    bool enabled, const std::string& disabled_reason) const {
  const fs::path output_directory(impl_->output_directory);
  const fs::path json_path =
      output_directory / "mapper_apriltag_reprojection_diagnostics.json";
  const fs::path csv_path =
      output_directory / "mapper_apriltag_reprojection_diagnostics.csv";

  nlohmann::json report = {
      {"format", "basalt_mapper_apriltag_reprojection_diagnostics_v1"},
      {"enabled", enabled},
      {"disabled_reason",
       enabled ? nlohmann::json(nullptr) : nlohmann::json(disabled_reason)},
      {"residual_definition",
       "raw Euclidean pixel reprojection error without gating or robust loss"},
      {"tag_observations", observationSummaryJson(impl_->observations)},
      {"vio_baseline",
       {{"available", impl_->vio_available},
        {"corners_path", impl_->vio_corners_path},
        {"reason", impl_->vio_available
                       ? nlohmann::json(nullptr)
                       : nlohmann::json(impl_->vio_unavailable_reason)},
        {"tag_count", impl_->vio_tags.size()}}},
      {"snapshots", nlohmann::json::array()}};
  for (const Snapshot& snapshot : impl_->snapshots) {
    report["snapshots"].push_back(
        {{"stage", snapshot.stage},
         {"accepted_iteration",
          snapshot.accepted_iteration
              ? nlohmann::json(*snapshot.accepted_iteration)
              : nlohmann::json(nullptr)},
         {"robust_apriltag_cost", snapshot.robust_cost
                                      ? nlohmann::json(*snapshot.robust_cost)
                                      : nlohmann::json(nullptr)},
         {"scopes",
          {{"all_mapper_tags", groupedJson(snapshot.all_mapper_tags)},
           {"vio_common_tags", groupedJson(snapshot.vio_common_tags)}}}});
  }

  std::ofstream json_stream(json_path);
  if (!json_stream.is_open()) {
    throw std::runtime_error("unable to open AprilTag diagnostics JSON: " +
                             json_path.string());
  }
  json_stream << report.dump(2) << '\n';
  if (!json_stream) {
    throw std::runtime_error("failed to write AprilTag diagnostics JSON: " +
                             json_path.string());
  }

  std::ofstream csv_stream(csv_path);
  if (!csv_stream.is_open()) {
    throw std::runtime_error("unable to open AprilTag diagnostics CSV: " +
                             csv_path.string());
  }
  csv_stream
      << "stage,accepted_iteration,scope,group_type,group_id,"
         "total_observations,evaluated_observations,missing_tag_observations,"
         "missing_pose_observations,valid_corners,projection_failed_corners,"
         "over_5_px,over_15_px,over_50_px,mean_px,rmse_px,median_px,p90_px,"
         "p95_px,p99_px,max_px,robust_apriltag_cost\n";
  for (const Snapshot& snapshot : impl_->snapshots) {
    writeGroupedCsv(csv_stream, snapshot, "all_mapper_tags",
                    snapshot.all_mapper_tags);
    writeGroupedCsv(csv_stream, snapshot, "vio_common_tags",
                    snapshot.vio_common_tags);
  }
  if (!csv_stream) {
    throw std::runtime_error("failed to write AprilTag diagnostics CSV: " +
                             csv_path.string());
  }
  std::cout << "Saved AprilTag reprojection diagnostics in "
            << json_path.string() << " and " << csv_path.string() << std::endl;
}

}  // namespace basalt
