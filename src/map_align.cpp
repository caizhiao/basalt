#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/map_alignment.h>
#include <basalt/utils/mapper_trajectory.h>
#include <basalt/utils/time_sync.h>

#include "map_alignment_metrics.h"

namespace {

basalt::PoseTrajectory transformTargetTrajectory(
    const basalt::PoseTrajectory& target,
    const Sophus::SE3d& T_reference_from_target,
    const basalt::TimeSyncModel& sync) {
  basalt::PoseTrajectory result;
  result.reserve(target.size());
  for (const auto& pose : target) {
    basalt::TimedPose output;
    output.t_ns = basalt::mapTargetToReference(pose.t_ns, sync);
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

nlohmann::json reprojectionJson(
    const basalt::MapAlignmentResult::ReprojectionSummary& value) {
  return {{"available", value.valid_corner_count > 0},
          {"observations", value.observation_count},
          {"valid_corners", value.valid_corner_count},
          {"invalid_corners", value.invalid_corner_count},
          {"rmse_px", value.rmse_px},
          {"mean_px", value.mean_px},
          {"median_px", value.median_px},
          {"p90_px", value.p90_px},
          {"p95_px", value.p95_px},
          {"max_px", value.max_px}};
}

nlohmann::json featureReprojectionJson(
    const basalt::MapAlignmentResult::FeatureReprojectionSummary& value) {
  return {{"candidate_matches", value.candidate_matches},
          {"correspondences", value.correspondences},
          {"inliers", value.inliers},
          {"keyframes", value.keyframes},
          {"inlier_reprojection", reprojectionJson(value.inlier_reprojection)}};
}

nlohmann::json pointsJson(const std::array<Eigen::Vector2d, 4>& points) {
  nlohmann::json result = nlohmann::json::array();
  for (const auto& point : points) result.push_back({point.x(), point.y()});
  return result;
}

struct MultiSession {
  std::string group;
  basalt::MapperMap map;
  basalt::PoseTrajectory trajectory;
  Sophus::SE3d T_reference_from_world;
};

bool validGroupName(const std::string& group) {
  return !group.empty() &&
         std::all_of(group.begin(), group.end(), [](unsigned char value) {
           return std::isalnum(value) != 0 || value == '_' || value == '-';
         });
}

nlohmann::json transformJson(const std::string& name,
                             const Sophus::SE3d& transform) {
  const Eigen::Quaterniond quaternion = transform.unit_quaternion();
  return {{"name", name},
          {"matrix", matrixJson(transform.matrix())},
          {"translation_m",
           {transform.translation().x(), transform.translation().y(),
            transform.translation().z()}},
          {"quaternion_xyzw",
           {quaternion.x(), quaternion.y(), quaternion.z(), quaternion.w()}}};
}

nlohmann::json multiAlignmentJson(const std::string& reference_group,
                                  const std::string& target_group,
                                  const basalt::MapAlignmentResult& alignment,
                                  const basalt::MapAlignmentOptions& options) {
  nlohmann::json result;
  result["transform"] = transformJson(
      "T_world_" + reference_group + "_from_world_" + target_group,
      alignment.T_reference_from_target);
  result["quality"] = {
      {"alignment_method", alignment.alignment_method},
      {"apriltag_enabled", options.use_apriltags},
      {"common_apriltags", alignment.apriltags.size()},
      {"candidate_image_pairs", alignment.candidate_image_pairs},
      {"descriptor_matches", alignment.descriptor_matches},
      {"landmark_correspondences", alignment.landmark_correspondences},
      {"inliers", alignment.inlier_indices.size()},
      {"reference_keyframes", alignment.reference_keyframes},
      {"target_keyframes", alignment.target_keyframes},
      {"rmse_m", alignment.rmse_m},
      {"sim3_diagnostic_scale", alignment.sim3_scale},
      {"gravity_axis_angle_rad", alignment.gravity_axis_angle_rad},
      {"apriltag_reprojection",
       {{"reference",
         reprojectionJson(alignment.reference_apriltag_reprojection)},
        {"target", reprojectionJson(alignment.target_apriltag_reprojection)},
        {"combined",
         reprojectionJson(alignment.combined_apriltag_reprojection)}}},
      {"feature_reprojection",
       {{"reference_2d_target_3d",
         featureReprojectionJson(alignment.reference_2d_target_3d)},
        {"target_2d_reference_3d",
         featureReprojectionJson(alignment.target_2d_reference_3d)},
        {"combined",
         featureReprojectionJson(alignment.combined_feature_reprojection)}}}};
  result["apriltags"] = nlohmann::json::array();
  for (const auto& tag : alignment.apriltags) {
    result["apriltags"].push_back(
        {{"id", tag.id},
         {"size_m", tag.size_m},
         {"inlier", tag.inlier},
         {"T_world_reference_tag", matrixJson(tag.T_reference_tag.matrix())},
         {"T_world_reference_aligned_target_tag",
          matrixJson(tag.T_reference_aligned_target_tag.matrix())},
         {"translation_error_m", tag.translation_error_m},
         {"rotation_error_rad", tag.rotation_error_rad},
         {"corner_rmse_m", tag.corner_rmse_m},
         {"reprojection",
          {{"reference", reprojectionJson(tag.reference_reprojection)},
           {"target", reprojectionJson(tag.target_reprojection)},
           {"combined", reprojectionJson(tag.combined_reprojection)}}}});
  }
  result["apriltag_observations"] = nlohmann::json::array();
  for (const auto& observation : alignment.apriltag_observations) {
    result["apriltag_observations"].push_back(
        {{"group", observation.reference_side ? reference_group : target_group},
         {"tag_id", observation.tag_id},
         {"t_ns", observation.tcid.frame_id},
         {"cam_id", observation.tcid.cam_id},
         {"detected_px", pointsJson(observation.detected_px)},
         {"projected_px", pointsJson(observation.projected_px)},
         {"corner_errors_px", observation.corner_errors_px},
         {"valid", observation.valid},
         {"rmse_px", observation.rmse_px}});
  }
  return result;
}

std::array<int, 3> multiGroupColor(const std::string& group, size_t index) {
  if (group == "left") return {40, 120, 255};
  if (group == "head") return {60, 190, 90};
  if (group == "right") return {255, 120, 40};
  static constexpr std::array<std::array<int, 3>, 3> fallback = {{
      {{180, 80, 220}},
      {{30, 190, 190}},
      {{220, 190, 40}},
  }};
  return fallback[index % fallback.size()];
}

nlohmann::json cameraResolutionsJson(const basalt::MapperMap& map) {
  nlohmann::json resolutions = nlohmann::json::array();
  for (const auto& resolution : map.calibration.resolution) {
    resolutions.push_back({resolution.x(), resolution.y()});
  }
  return resolutions;
}

void saveMultiMergedPly(const std::string& path,
                        const std::vector<MultiSession>& sessions) {
  size_t landmark_count = 0;
  for (const MultiSession& session : sessions) {
    landmark_count += session.map.landmarks.size();
  }
  std::ofstream os(path);
  if (!os.is_open()) throw std::runtime_error("unable to write PLY: " + path);
  os << "ply\nformat ascii 1.0\nelement vertex " << landmark_count
     << "\nproperty double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n";
  os << std::scientific << std::setprecision(12);
  for (size_t index = 0; index < sessions.size(); ++index) {
    const auto color = multiGroupColor(sessions[index].group, index);
    for (const auto& landmark : sessions[index].map.landmarks) {
      os << (sessions[index].T_reference_from_world * landmark.p_w).transpose()
         << ' ' << color[0] << ' ' << color[1] << ' ' << color[2] << '\n';
    }
  }
  if (!os) throw std::runtime_error("failed to write PLY: " + path);
}

void runMultiAlignment(
    const std::string& manifest_path, const std::string& output_dir,
    const basalt::MapAlignmentOptions& options,
    const basalt::MapAlignmentEvaluationOptions& evaluation_options) {
  std::ifstream manifest_stream(manifest_path);
  if (!manifest_stream.is_open()) {
    throw std::runtime_error("unable to open multi-session manifest: " +
                             manifest_path);
  }
  nlohmann::json manifest;
  manifest_stream >> manifest;
  if (manifest.value("format", "") != "basalt_multi_map_alignment_input_v1") {
    throw std::runtime_error("unsupported multi-session manifest format");
  }
  if (manifest.value("timebase", "") != "shared_mcap_global_ns") {
    throw std::runtime_error(
        "multi-session alignment requires shared MCAP global timestamps");
  }
  const std::string reference_group =
      manifest.at("reference_group").get<std::string>();
  if (!validGroupName(reference_group)) {
    throw std::runtime_error("invalid reference group name");
  }
  std::vector<MultiSession> sessions;
  std::set<std::string> groups;
  for (const auto& value : manifest.at("sessions")) {
    const std::string group = value.at("group").get<std::string>();
    if (!validGroupName(group) || !groups.insert(group).second) {
      throw std::runtime_error("invalid or duplicate session group: " + group);
    }
    sessions.push_back(
        {group, basalt::loadMapperMap(value.at("map").get<std::string>()),
         basalt::loadTumTrajectory(value.at("trajectory").get<std::string>()),
         Sophus::SE3d()});
  }
  if (sessions.size() < 2 || groups.count(reference_group) == 0) {
    throw std::runtime_error(
        "multi-session alignment requires a reference and at least one target");
  }
  const auto reference_it = std::find_if(
      sessions.begin(), sessions.end(), [&](const MultiSession& session) {
        return session.group == reference_group;
      });
  const size_t reference_index =
      static_cast<size_t>(std::distance(sessions.begin(), reference_it));
  std::vector<basalt::NamedMapperMap> alignment_maps;
  alignment_maps.reserve(sessions.size());
  for (const MultiSession& session : sessions) {
    alignment_maps.push_back({session.group, std::cref(session.map)});
  }
  const basalt::MultiMapAlignmentResult global_alignment =
      basalt::alignMapperMapSet(alignment_maps, reference_group, options);
  const basalt::TimeSyncModel shared_timebase;
  basalt::fs::create_directories(output_dir);
  const basalt::fs::path output_path(output_dir);
  basalt::saveTumTrajectory(
      (output_path / (reference_group + "_aligned_trajectory.txt")).string(),
      reference_it->trajectory);

  nlohmann::json report = {{"format", "basalt_multi_map_alignment_v3"},
                           {"reference_group", reference_group},
                           {"timebase", "shared_mcap_global_ns"},
                           {"groups", nlohmann::json::object()}};
  report["groups"][reference_group]["reference"] = true;
  report["groups"][reference_group]["trajectory_file"] =
      reference_group + "_aligned_trajectory.txt";
  report["groups"][reference_group]["cameras"]["resolution_px"] =
      cameraResolutionsJson(reference_it->map);
  report["groups"][reference_group]["transform"] = transformJson(
      "T_world_" + reference_group + "_from_world_" + reference_group,
      Sophus::SE3d());
  report["optimization"] = {
      {"method", "apriltag+global-projective-ba"},
      {"iterations", global_alignment.optimization_iterations}};
  report["shared_apriltags"] = nlohmann::json::array();
  for (const auto& [id, pose] : global_alignment.T_reference_tag) {
    report["shared_apriltags"].push_back(
        {{"id", id}, {"T_world_reference_tag", matrixJson(pose.matrix())}});
  }
  nlohmann::json evaluation_report = {
      {"format", "basalt_multi_map_alignment_evaluation_v1"},
      {"reference_group", reference_group},
      {"pairs", nlohmann::json::object()}};
  std::ostringstream evaluation_markdown;
  evaluation_markdown << "# Multi-map alignment evaluation\n\nReference: `"
                      << reference_group << "`\n";

  for (size_t index = 0; index < sessions.size(); ++index) {
    if (index == reference_index) continue;
    MultiSession& target = sessions[index];
    std::cout << "Aligning " << target.group << " to " << reference_group
              << std::endl;
    const basalt::MapAlignmentResult& alignment =
        global_alignment.pairs.at({reference_group, target.group});
    target.T_reference_from_world =
        global_alignment.T_reference_from_group.at(target.group);
    const basalt::PoseTrajectory aligned_target = transformTargetTrajectory(
        target.trajectory, target.T_reference_from_world, shared_timebase);
    basalt::saveTumTrajectory(
        (output_path / (target.group + "_aligned_trajectory.txt")).string(),
        aligned_target);
    nlohmann::json target_report =
        multiAlignmentJson(reference_group, target.group, alignment, options);
    target_report["reference"] = false;
    target_report["trajectory_file"] = target.group + "_aligned_trajectory.txt";
    target_report["cameras"]["resolution_px"] =
        cameraResolutionsJson(target.map);
    report["groups"][target.group] = std::move(target_report);
    const basalt::MapAlignmentEvaluationOutput evaluation =
        basalt::evaluateMapAlignmentMetrics(
            reference_it->map, target.map, reference_it->trajectory,
            target.trajectory, aligned_target, alignment, shared_timebase,
            evaluation_options);
    evaluation_report["pairs"][target.group] = evaluation.report;
    evaluation_markdown << "\n## " << reference_group << " to " << target.group
                        << "\n\n"
                        << evaluation.markdown;
  }
  report["pairs"] = nlohmann::json::object();
  for (const auto& [groups_pair, pair_alignment] : global_alignment.pairs) {
    report["pairs"][groups_pair.first + "-" + groups_pair.second] =
        multiAlignmentJson(groups_pair.first, groups_pair.second,
                           pair_alignment, options);
  }
  saveMultiMergedPly((output_path / "merged_map.ply").string(), sessions);

  std::ofstream report_stream(output_path / "alignment.json");
  report_stream << std::setw(2) << report << '\n';
  std::ofstream evaluation_json_stream(output_path / "evaluation_metrics.json");
  evaluation_json_stream << std::setw(2) << evaluation_report << '\n';
  std::ofstream evaluation_markdown_stream(output_path /
                                           "evaluation_metrics.md");
  evaluation_markdown_stream << evaluation_markdown.str();
  if (!report_stream || !evaluation_json_stream ||
      !evaluation_markdown_stream) {
    throw std::runtime_error("failed to write multi-map alignment reports");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string reference_map_path;
  std::string target_map_path;
  std::string reference_trajectory_path;
  std::string target_trajectory_path;
  std::string sync_json_path;
  std::string multi_session_manifest_path;
  std::string output_dir;
  basalt::MapAlignmentOptions options;
  basalt::MapAlignmentEvaluationOptions evaluation_options;

  CLI::App app{"Align independently optimized Basalt mapper sessions"};
  app.add_option("--reference-map", reference_map_path);
  app.add_option("--target-map", target_map_path);
  app.add_option("--reference-trajectory", reference_trajectory_path);
  app.add_option("--target-trajectory", target_trajectory_path);
  app.add_option("--sync-json", sync_json_path);
  app.add_option("--multi-session-manifest", multi_session_manifest_path,
                 "Versioned JSON manifest for two or more named sessions");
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
  app.add_option("--feature-reprojection-gate-px",
                 options.feature_reprojection_gate_px)
      ->check(CLI::PositiveNumber);
  app.add_option("--feature-coarse-search-radius-px",
                 options.feature_coarse_search_radius_px)
      ->check(CLI::PositiveNumber);
  app.add_option("--min-projective-inliers", options.min_projective_inliers);
  app.add_option("--min-projective-keyframes",
                 options.min_projective_keyframes);
  app.add_option("--max-projective-observations-per-landmark",
                 options.max_projective_observations_per_landmark);
  app.add_option("--max-projective-observations-per-direction",
                 options.max_projective_observations_per_direction);
  app.add_option("--feature-huber-px", options.feature_huber_delta_px)
      ->check(CLI::PositiveNumber);
  app.add_option("--feature-inlier-px", options.feature_inlier_threshold_px)
      ->check(CLI::PositiveNumber);
  app.add_flag_function(
      "--disable-apriltag",
      [&options](std::int64_t) { options.use_apriltags = false; },
      "Deprecated: projective alignment requires AprilTags and rejects this "
      "flag");
  app.add_option("--min-common-apriltags", options.min_common_apriltags);
  app.add_option("--apriltag-weight", options.apriltag_weight)
      ->check(CLI::PositiveNumber);
  app.add_option("--apriltag-huber-px", options.apriltag_huber_delta_px)
      ->check(CLI::PositiveNumber);
  app.add_option("--apriltag-reprojection-gate-px",
                 options.apriltag_reprojection_gate_px)
      ->check(CLI::PositiveNumber);
  app.add_option("--apriltag-outlier-m", options.apriltag_outlier_threshold_m)
      ->check(CLI::PositiveNumber);
  app.add_option("--smoothness-max-dt-factor",
                 evaluation_options.smoothness_max_dt_factor,
                 "Maximum adjacent dt relative to nominal dt for trajectory "
                 "smoothness samples");
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    if (!(evaluation_options.smoothness_max_dt_factor > 1.0) ||
        !std::isfinite(evaluation_options.smoothness_max_dt_factor)) {
      throw std::runtime_error(
          "--smoothness-max-dt-factor must be finite and greater than 1");
    }
    if (!multi_session_manifest_path.empty()) {
      if (!reference_map_path.empty() || !target_map_path.empty() ||
          !reference_trajectory_path.empty() ||
          !target_trajectory_path.empty() || !sync_json_path.empty()) {
        throw std::runtime_error(
            "--multi-session-manifest is mutually exclusive with pairwise "
            "inputs");
      }
      runMultiAlignment(multi_session_manifest_path, output_dir, options,
                        evaluation_options);
      std::cout << "Saved multi-map aligned results in " << output_dir
                << std::endl;
      return 0;
    }
    if (reference_map_path.empty() || target_map_path.empty() ||
        reference_trajectory_path.empty() || target_trajectory_path.empty()) {
      throw std::runtime_error(
          "pairwise map and trajectory inputs are required");
    }
    const basalt::MapperMap reference =
        basalt::loadMapperMap(reference_map_path);
    const basalt::MapperMap target = basalt::loadMapperMap(target_map_path);
    const basalt::PoseTrajectory reference_trajectory =
        basalt::loadTumTrajectory(reference_trajectory_path);
    const basalt::PoseTrajectory target_trajectory =
        basalt::loadTumTrajectory(target_trajectory_path);
    const basalt::TimeSyncModel sync =
        basalt::loadTimeSyncModel(sync_json_path);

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
    report["format"] = "basalt_map_alignment_v2";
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
        {"alignment_method", alignment.alignment_method},
        {"apriltag_enabled", options.use_apriltags},
        {"candidate_image_pairs", alignment.candidate_image_pairs},
        {"descriptor_matches", alignment.descriptor_matches},
        {"landmark_correspondences", alignment.landmark_correspondences},
        {"inliers", alignment.inlier_indices.size()},
        {"reference_keyframes", alignment.reference_keyframes},
        {"target_keyframes", alignment.target_keyframes},
        {"rmse_m", alignment.rmse_m},
        {"sim3_diagnostic_scale", alignment.sim3_scale},
        {"gravity_axis_angle_rad", alignment.gravity_axis_angle_rad}};
    report["quality"]["common_apriltags"] = alignment.apriltags.size();
    report["quality"]["apriltag_reprojection"]["left"] =
        reprojectionJson(alignment.reference_apriltag_reprojection);
    report["quality"]["apriltag_reprojection"]["right"] =
        reprojectionJson(alignment.target_apriltag_reprojection);
    report["quality"]["apriltag_reprojection"]["combined"] =
        reprojectionJson(alignment.combined_apriltag_reprojection);
    report["quality"]["feature_reprojection"]["left_2d_right_3d"] =
        featureReprojectionJson(alignment.reference_2d_target_3d);
    report["quality"]["feature_reprojection"]["right_2d_left_3d"] =
        featureReprojectionJson(alignment.target_2d_reference_3d);
    report["quality"]["feature_reprojection"]["combined"] =
        featureReprojectionJson(alignment.combined_feature_reprojection);
    report["quality"]["weights"] = {
        {"apriltag_to_feature", options.apriltag_weight}};
    report["quality"]["thresholds_px"] = {
        {"feature_reprojection_gate", options.feature_reprojection_gate_px},
        {"feature_huber", options.feature_huber_delta_px},
        {"feature_inlier", options.feature_inlier_threshold_px},
        {"apriltag_huber", options.apriltag_huber_delta_px}};
    report["cameras"]["left_resolution_px"] = nlohmann::json::array();
    for (const auto& resolution : reference.calibration.resolution)
      report["cameras"]["left_resolution_px"].push_back(
          {resolution.x(), resolution.y()});
    report["cameras"]["right_resolution_px"] = nlohmann::json::array();
    for (const auto& resolution : target.calibration.resolution)
      report["cameras"]["right_resolution_px"].push_back(
          {resolution.x(), resolution.y()});
    report["apriltags"] = nlohmann::json::array();
    for (const auto& tag : alignment.apriltags) {
      report["apriltags"].push_back(
          {{"id", tag.id},
           {"size_m", tag.size_m},
           {"inlier", tag.inlier},
           {"T_world_left_tag", matrixJson(tag.T_reference_tag.matrix())},
           {"T_world_left_aligned_right_tag",
            matrixJson(tag.T_reference_aligned_target_tag.matrix())},
           {"translation_error_m", tag.translation_error_m},
           {"rotation_error_rad", tag.rotation_error_rad},
           {"corner_rmse_m", tag.corner_rmse_m},
           {"reprojection",
            {{"left", reprojectionJson(tag.reference_reprojection)},
             {"right", reprojectionJson(tag.target_reprojection)},
             {"combined", reprojectionJson(tag.combined_reprojection)}}}});
    }
    report["apriltag_observations"] = nlohmann::json::array();
    for (const auto& observation : alignment.apriltag_observations) {
      report["apriltag_observations"].push_back(
          {{"side", observation.reference_side ? "left" : "right"},
           {"tag_id", observation.tag_id},
           {"t_ns", observation.tcid.frame_id},
           {"cam_id", observation.tcid.cam_id},
           {"detected_px", pointsJson(observation.detected_px)},
           {"projected_px", pointsJson(observation.projected_px)},
           {"corner_errors_px", observation.corner_errors_px},
           {"valid", observation.valid},
           {"rmse_px", observation.rmse_px}});
    }
    report["sync"] = basalt::timeSyncModelJson(sync);
    const std::string report_path = (output_path / "alignment.json").string();
    std::ofstream report_stream(report_path);
    if (!report_stream.is_open())
      throw std::runtime_error("unable to write alignment report");
    report_stream << std::setw(2) << report << '\n';
    if (!report_stream)
      throw std::runtime_error("failed to write alignment report");

    const basalt::MapAlignmentEvaluationOutput evaluation =
        basalt::evaluateMapAlignmentMetrics(
            reference, target, reference_trajectory, target_trajectory,
            aligned_target, alignment, sync, evaluation_options);
    const std::string evaluation_json_path =
        (output_path / "evaluation_metrics.json").string();
    std::ofstream evaluation_json_stream(evaluation_json_path);
    if (!evaluation_json_stream.is_open())
      throw std::runtime_error("unable to write evaluation metrics JSON");
    evaluation_json_stream << std::setw(2) << evaluation.report << '\n';
    if (!evaluation_json_stream)
      throw std::runtime_error("failed to write evaluation metrics JSON");

    const std::string evaluation_markdown_path =
        (output_path / "evaluation_metrics.md").string();
    std::ofstream evaluation_markdown_stream(evaluation_markdown_path);
    if (!evaluation_markdown_stream.is_open())
      throw std::runtime_error("unable to write evaluation metrics Markdown");
    evaluation_markdown_stream << evaluation.markdown;
    if (!evaluation_markdown_stream)
      throw std::runtime_error("failed to write evaluation metrics Markdown");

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
