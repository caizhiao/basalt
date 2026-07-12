#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/map_alignment.h>
#include <basalt/utils/mapper_trajectory.h>

namespace {

struct SyncModel {
  bool enabled = false;
  std::string type = "none";
  double scale = 1.0;
  int64_t offset_ns = 0;
  int64_t target_anchor_ns = 0;
  int64_t reference_anchor_ns = 0;
};

SyncModel loadSyncModel(const std::string& path) {
  SyncModel result;
  if (path.empty()) return result;
  std::ifstream is(path);
  if (!is.is_open())
    throw std::runtime_error("unable to open sync JSON: " + path);
  const nlohmann::json root = nlohmann::json::parse(is);
  if (root.value("format", "") != "insta360_imu_spike_sync_v1") {
    throw std::runtime_error("unsupported sync JSON format");
  }
  const auto& model = root.at("model");
  result.enabled = true;
  result.type = model.at("type").get<std::string>();
  result.scale = model.at("scale").get<double>();
  result.offset_ns = model.at("offset_ns").get<int64_t>();
  result.target_anchor_ns = model.at("target_anchor_ns").get<int64_t>();
  result.reference_anchor_ns = model.at("reference_anchor_ns").get<int64_t>();
  if ((result.type != "offset" && result.type != "affine") ||
      !(result.scale > 0) || !std::isfinite(result.scale)) {
    throw std::runtime_error("invalid sync model");
  }
  return result;
}

int64_t mapTimestamp(int64_t target_t_ns, const SyncModel& model) {
  if (!model.enabled) return target_t_ns;
  long double mapped;
  if (model.type == "affine") {
    mapped = static_cast<long double>(model.reference_anchor_ns) +
             static_cast<long double>(model.scale) *
                 static_cast<long double>(target_t_ns - model.target_anchor_ns);
  } else {
    mapped = static_cast<long double>(target_t_ns) + model.offset_ns;
  }
  if (mapped < std::numeric_limits<int64_t>::min() ||
      mapped > std::numeric_limits<int64_t>::max()) {
    throw std::runtime_error("synchronized timestamp is outside int64 range");
  }
  return static_cast<int64_t>(std::llround(mapped));
}

basalt::PoseTrajectory transformTargetTrajectory(
    const basalt::PoseTrajectory& target,
    const Sophus::SE3d& T_reference_from_target, const SyncModel& sync) {
  basalt::PoseTrajectory result;
  result.reserve(target.size());
  for (const auto& pose : target) {
    basalt::TimedPose output;
    output.t_ns = mapTimestamp(pose.t_ns, sync);
    output.T_w_i = T_reference_from_target * pose.T_w_i;
    if (!result.empty() && output.t_ns <= result.back().t_ns) {
      throw std::runtime_error(
          "sync model produces non-increasing target timestamps");
    }
    result.emplace_back(std::move(output));
  }
  return result;
}

void saveMergedPly(const std::string& path, const basalt::MapperMap& reference,
                   const basalt::MapperMap& target,
                   const Sophus::SE3d& T_reference_from_target) {
  std::ofstream os(path);
  if (!os.is_open()) throw std::runtime_error("unable to write PLY: " + path);
  os << "ply\nformat ascii 1.0\nelement vertex "
     << reference.landmarks.size() + target.landmarks.size()
     << "\nproperty double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n";
  os << std::scientific << std::setprecision(12);
  for (const auto& landmark : reference.landmarks) {
    os << landmark.p_w.transpose() << " 40 120 255\n";
  }
  for (const auto& landmark : target.landmarks) {
    os << (T_reference_from_target * landmark.p_w).transpose()
       << " 255 120 40\n";
  }
  if (!os) throw std::runtime_error("failed to write PLY: " + path);
}

nlohmann::json matrixJson(const Eigen::Matrix4d& matrix) {
  nlohmann::json rows = nlohmann::json::array();
  for (int row = 0; row < 4; ++row) {
    rows.push_back(
        {matrix(row, 0), matrix(row, 1), matrix(row, 2), matrix(row, 3)});
  }
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  std::string reference_map_path;
  std::string target_map_path;
  std::string reference_trajectory_path;
  std::string target_trajectory_path;
  std::string sync_json_path;
  std::string output_dir;
  basalt::MapAlignmentOptions options;

  CLI::App app{"Align two independently optimized Basalt mapper sessions"};
  app.add_option("--reference-map", reference_map_path)->required();
  app.add_option("--target-map", target_map_path)->required();
  app.add_option("--reference-trajectory", reference_trajectory_path)
      ->required();
  app.add_option("--target-trajectory", target_trajectory_path)->required();
  app.add_option("--sync-json", sync_json_path);
  app.add_option("--output-dir", output_dir)->required();
  app.add_option("--candidates-per-image", options.candidates_per_image);
  app.add_option("--bow-score-threshold", options.bow_score_threshold);
  app.add_option("--max-hamming-distance", options.max_hamming_distance);
  app.add_option("--min-descriptor-matches", options.min_descriptor_matches);
  app.add_option("--ransac-iterations", options.ransac_iterations);
  app.add_option("--ransac-threshold-m", options.ransac_inlier_threshold_m);
  app.add_option("--min-inliers", options.min_inliers);
  app.add_option("--min-reference-keyframes", options.min_reference_keyframes);
  app.add_option("--min-target-keyframes", options.min_target_keyframes);
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    const basalt::MapperMap reference =
        basalt::loadMapperMap(reference_map_path);
    const basalt::MapperMap target = basalt::loadMapperMap(target_map_path);
    const basalt::PoseTrajectory reference_trajectory =
        basalt::loadTumTrajectory(reference_trajectory_path);
    const basalt::PoseTrajectory target_trajectory =
        basalt::loadTumTrajectory(target_trajectory_path);
    const SyncModel sync = loadSyncModel(sync_json_path);

    std::cout << "Aligning reference session " << reference.session_name
              << " with target session " << target.session_name << std::endl;
    const basalt::MapAlignmentResult alignment =
        basalt::alignMapperMaps(reference, target, options);

    basalt::fs::create_directories(output_dir);
    const basalt::fs::path output_path(output_dir);
    basalt::saveTumTrajectory(
        (output_path / "left_aligned_trajectory.txt").string(),
        reference_trajectory);
    const basalt::PoseTrajectory aligned_target = transformTargetTrajectory(
        target_trajectory, alignment.T_reference_from_target, sync);
    basalt::saveTumTrajectory(
        (output_path / "right_aligned_trajectory.txt").string(),
        aligned_target);
    saveMergedPly((output_path / "merged_map.ply").string(), reference, target,
                  alignment.T_reference_from_target);

    const Eigen::Quaterniond quaternion =
        alignment.T_reference_from_target.unit_quaternion();
    nlohmann::json report;
    report["format"] = "basalt_map_alignment_v1";
    report["transform"]["name"] = "T_world_left_from_world_right";
    report["transform"]["matrix"] =
        matrixJson(alignment.T_reference_from_target.matrix());
    report["transform"]["translation_m"] = {
        alignment.T_reference_from_target.translation().x(),
        alignment.T_reference_from_target.translation().y(),
        alignment.T_reference_from_target.translation().z()};
    report["transform"]["quaternion_xyzw"] = {quaternion.x(), quaternion.y(),
                                              quaternion.z(), quaternion.w()};
    report["quality"] = {
        {"candidate_image_pairs", alignment.candidate_image_pairs},
        {"descriptor_matches", alignment.descriptor_matches},
        {"landmark_correspondences", alignment.landmark_correspondences},
        {"inliers", alignment.inlier_indices.size()},
        {"reference_keyframes", alignment.reference_keyframes},
        {"target_keyframes", alignment.target_keyframes},
        {"rmse_m", alignment.rmse_m},
        {"sim3_diagnostic_scale", alignment.sim3_scale},
        {"gravity_axis_angle_rad", alignment.gravity_axis_angle_rad}};
    report["sync"] = {{"enabled", sync.enabled},
                      {"type", sync.type},
                      {"scale", sync.scale},
                      {"offset_ns", sync.offset_ns},
                      {"target_anchor_ns", sync.target_anchor_ns},
                      {"reference_anchor_ns", sync.reference_anchor_ns}};
    const std::string report_path = (output_path / "alignment.json").string();
    std::ofstream report_stream(report_path);
    if (!report_stream.is_open())
      throw std::runtime_error("unable to write alignment report");
    report_stream << std::setw(2) << report << '\n';

    std::cout << "Alignment succeeded with " << alignment.inlier_indices.size()
              << " inliers, RMSE " << alignment.rmse_m << " m, scale "
              << alignment.sim3_scale << std::endl;
    std::cout << "Saved aligned results in " << output_dir << std::endl;
  } catch (const std::exception& error) {
    std::cerr << "Map alignment failed: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
