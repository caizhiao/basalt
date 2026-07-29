/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include <sophus/se3.hpp>

#include <tbb/concurrent_unordered_map.h>

#include <pangolin/display/default_font.h>
#include <pangolin/display/image_view.h>
#include <pangolin/gl/gldraw.h>
#include <pangolin/image/image.h>
#include <pangolin/image/image_io.h>
#include <pangolin/image/typed_image.h>
#include <pangolin/pangolin.h>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <basalt/io/dataset_io.h>
#include <basalt/io/mapper_map_io.h>
#include <basalt/io/marg_data_io.h>
#include <basalt/optimization/accumulator.h>
#include <basalt/spline/se3_spline.h>
#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/feature_mask.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/imu_types.h>
#include <basalt/utils/mapper_apriltag_diagnostics.h>
#include <basalt/utils/mapper_trajectory.h>
#include <basalt/utils/nfr.h>
#include <basalt/utils/trajectory_smoothness.h>
#include <basalt/utils/vis_utils.h>
#include <basalt/vi_estimator/nfr_mapper.h>
#include <basalt/vi_estimator/vio_estimator.h>
#include <basalt/calibration/calibration.hpp>

#include <basalt/serialization/headers_serialization.h>

using basalt::POSE_SIZE;
using basalt::POSE_VEL_BIAS_SIZE;

Eigen::Vector3d g(0, 0, -9.81);

const Eigen::aligned_vector<Eigen::Vector2i> image_resolutions = {{752, 480},
                                                                  {752, 480}};

basalt::VioConfig vio_config;
basalt::NfrMapper::Ptr nrf_mapper;

Eigen::aligned_vector<Eigen::Vector3d> gt_frame_t_w_i;
std::vector<int64_t> gt_frame_t_ns, image_t_ns;

Eigen::aligned_vector<Eigen::Vector3d> mapper_points;
std::vector<int> mapper_point_ids;

Eigen::aligned_vector<Eigen::Vector3d> edges_vis;
Eigen::aligned_vector<Eigen::Vector3d> roll_pitch_vis;
Eigen::aligned_vector<Eigen::Vector3d> rel_edges_vis;
Eigen::aligned_vector<Eigen::Vector3d> keyframe_trajectory_vis;
Eigen::aligned_vector<Eigen::Vector3d> full_rate_trajectory_vis;
basalt::PoseTrajectory vio_trajectory;
basalt::PoseTrajectory optimized_keyframe_trajectory;
basalt::PoseTrajectory recovered_unsmoothed_trajectory;
basalt::PoseTrajectory vio_rate_trajectory;
basalt::PoseTrajectory full_rate_trajectory;
std::vector<int64_t> full_rate_image_timestamps;
basalt::MapperTrajectorySmoothingOptions trajectory_smoothing_options;
basalt::MapperTrajectorySmoothingDiagnostics trajectory_smoothing_diagnostics;
basalt::MapperTrajectoryResamplingDiagnostics trajectory_resampling_diagnostics;
bool trajectory_smoothing_enabled = true;
bool trajectory_smoothing_applied = false;
basalt::fs::path trajectory_output_dir;
std::string vio_trajectory_path;
std::string image_timestamps_path;
bool image_timestamps_explicit = false;
std::string vio_apriltag_corners_path;
std::string apriltag_canonical_tags_path;
std::unique_ptr<basalt::MapperApriltagDiagnostics> apriltag_diagnostics;

void draw_image_overlay(pangolin::View& v, size_t cam_id);
void draw_scene();
void load_data(const std::string& calib_path, const std::string& marg_data_path,
               bool retain_images);
void loadVioMapperTracks(const std::string& marg_data_path);
void loadApriltagCanonicalPoses();
void detect_streaming_images(const std::string& cache_path);
void runSegmentedInitialization(size_t core_keyframes,
                                size_t overlap_keyframes);
void replaceWithTemporalChainFactors();
void runGlobalPoseGraphOptimization();
basalt::MapperOptimizationOptions jointMapperOptimizationOptions(
    double visual_weight = 1.0);
void limitGlobalTrackObservations(size_t max_observations);
void processMargData(basalt::MargData& m);
void extractNonlinearFactors(basalt::MargData& m);
void computeEdgeVis();
void optimize();
void randomInc();
void randomYawInc();
void compute_error();
double alignButton();
void detect();
void match();
void tracks();
void optimize();
void filter();
void loadVioTrajectory();
void invalidateFullRateTrajectory();
void recoverFullRateTrajectory();
void recoverFullRateTrajectoryButton();
void saveFullRateTrajectory(bool tum_format);
void saveTrajectorySmoothingDiagnostics();
void initializeApriltagDiagnostics();
void captureApriltagDiagnostics(const std::string& stage);
void optimizeWithDiagnostics(const std::string& stage,
    const basalt::MapperOptimizationOptions& options);
void optimizeWithDiagnostics(const std::string& stage);
void saveTrajectoryButton();

constexpr int UI_WIDTH = 200;

basalt::Calibration<double> calib;

pangolin::Var<int> show_frame1("ui.show_frame1", 0, 0, 1);
pangolin::Var<int> show_cam1("ui.show_cam1", 0, 0, 0);
pangolin::Var<int> show_frame2("ui.show_frame2", 0, 0, 1);
pangolin::Var<int> show_cam2("ui.show_cam2", 0, 0, 0);
pangolin::Var<bool> lock_frames("ui.lock_frames", true, true);
pangolin::Var<bool> show_detected("ui.show_detected", true, true);
pangolin::Var<bool> show_matches("ui.show_matches", true, true);
pangolin::Var<bool> show_inliers("ui.show_inliers", true, true);
pangolin::Var<bool> show_ids("ui.show_ids", false, true);

pangolin::Var<int> num_opt_iter("ui.num_opt_iter", 10, 0, 20);

pangolin::Var<bool> show_gt("ui.show_gt", true, true);
pangolin::Var<bool> show_edges("ui.show_edges", true, true);
pangolin::Var<bool> show_points("ui.show_points", true, true);
pangolin::Var<bool> show_keyframe_trajectory("ui.show_keyframe_trajectory",
                                             true, true);
pangolin::Var<bool> show_full_trajectory("ui.show_full_trajectory", true, true);

using Button = pangolin::Var<std::function<void(void)>>;

Button detect_btn("ui.detect", &detect);
Button match_btn("ui.match", &match);
Button tracks_btn("ui.tracks", &tracks);
Button optimize_btn("ui.optimize", &optimize);

pangolin::Var<double> outlier_threshold("ui.outlier_threshold", 3.0, 0.01, 10);

Button filter_btn("ui.filter", &filter);
Button recover_full_traj_btn("ui.recover_full_trajectory",
                             &recoverFullRateTrajectoryButton);
Button align_btn("ui.aling_se3", &alignButton);

pangolin::Var<bool> euroc_fmt("ui.euroc_fmt", true, true);
pangolin::Var<bool> tum_rgbd_fmt("ui.tum_rgbd_fmt", false, true);
Button save_traj_btn("ui.save_traj", &saveTrajectoryButton);

pangolin::OpenGlRenderState camera;

std::string marg_data_path;
std::string mapper_apriltag_cache_path;
std::string mapper_map_output_path;
std::string mapper_mode = "auto";
double mapper_memory_budget_gb = 15.0;
int segment_core_keyframes = 800;
int segment_overlap_keyframes = 60;
int global_max_track_observations = 20;

std::vector<std::string> parseX3McapCameraOrder(const std::string& value) {
  std::vector<std::string> result;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, ',')) {
    item.erase(
        std::remove_if(item.begin(), item.end(),
                       [](unsigned char c) { return std::isspace(c) != 0; }),
        item.end());
    std::transform(item.begin(), item.end(), item.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (!item.empty()) result.emplace_back(item);
  }
  if (result.size() != 2 || result[0] == result[1] ||
      std::find(result.begin(), result.end(), "front") == result.end() ||
      std::find(result.begin(), result.end(), "back") == result.end()) {
    throw std::invalid_argument(
        "--x3-mcap-camera-order must be front,back or back,front");
  }
  return result;
}

int main(int argc, char** argv) {
  bool show_gui = true;
  std::string cam_calib_path;
  std::string result_path;
  std::string config_path;
  std::string apriltag_size_manifest_path;
  std::string x3_mcap_sensor_group;
  std::string x3_mcap_camera_order = "front,back";
  double trajectory_smoothing_knot_interval_ms = 50.0;
  double trajectory_smoothing_rotation_std_dev_deg = 1.0;
  double trajectory_smoothing_keyframe_rotation_std_dev_deg = 0.5;
  double trajectory_startup_stable_window_s = 1.0;

  CLI::App app{"App description"};

  app.add_option("--show-gui", show_gui, "Show GUI");
  app.add_option("--cam-calib", cam_calib_path,
                 "Ground-truth camera calibration used for simulation.")
      ->required();

  app.add_option("--marg-data", marg_data_path, "Path to cache folder.")
      ->required();
  app.add_option("--image-timestamps", image_timestamps_path,
                 "Optional strict-increasing image timestamps in nanoseconds; "
                 "defaults to image_timestamps_ns.txt beside --marg-data.");

  app.add_option("--config-path", config_path, "Path to config file.");
  app.add_option("--apriltag-size-manifest", apriltag_size_manifest_path,
                 "Optional per-ID AprilTag physical-size JSON.");
  app.add_option("--apriltag-cache-path", mapper_apriltag_cache_path,
                 "Optional AprilTag detection CSV. Required by feature-only "
                 "marg-data when mapper AprilTag factors are enabled.");
  app.add_option("--vio-apriltag-corners", vio_apriltag_corners_path,
                 "Optional VIO AprilTag world-corner CSV; defaults to "
                 "apriltag_localmap_corners.csv beside --marg-data.");
  app.add_option("--apriltag-canonical-tags", apriltag_canonical_tags_path,
                 "VIO canonical AprilTag JSON registry used to reject "
                 "same-ID observations at inconsistent world positions.");
  app.add_option(
      "--x3-mcap-sensor-group", x3_mcap_sensor_group,
                 "Optional X3 feature-mask sensor group: left, head, or right.");
  app.add_option("--x3-mcap-camera-order", x3_mcap_camera_order,
                 "Camera order for X3 feature masks: front,back or back,front.")
      ->default_val(x3_mcap_camera_order);

  app.add_option("--result-path", result_path, "Path to config file.");

  app.add_option("--map-output", mapper_map_output_path,
                 "Write the optimized compact mapper map.");
  app.add_option("--mapper-mode", mapper_mode,
                 "Mapper mode: auto, monolithic, or segmented.");
  app.add_option("--memory-budget-gb", mapper_memory_budget_gb,
                 "Target mapper peak resident memory in GiB; used to scale "
                 "local BA segments.");
  app.add_option("--segment-core-keyframes", segment_core_keyframes,
                 "Maximum core keyframes per local BA segment.");
  app.add_option("--segment-overlap-keyframes", segment_overlap_keyframes,
                 "Overlap keyframes on each side of a segment.");
  app.add_option("--global-max-track-observations",
                 global_max_track_observations,
                 "Maximum observations per landmark in global BA.");
  app.add_flag_function(
      "--disable-trajectory-smoothing",
      [](std::int64_t) { trajectory_smoothing_enabled = false; },
      "Disable spline smoothing and resample with SE(3) interpolation.");
  app.add_option("--trajectory-smoothing-knot-interval-ms",
                 trajectory_smoothing_knot_interval_ms,
                 "SE(3) smoothing spline knot interval in milliseconds.");
  app.add_option("--trajectory-smoothing-position-std-dev-m",
                 trajectory_smoothing_options.position_std_dev_m,
                 "Full-rate position observation standard deviation.");
  app.add_option("--trajectory-smoothing-rotation-std-dev-deg",
                 trajectory_smoothing_rotation_std_dev_deg,
                 "Full-rate orientation observation standard deviation.");
  app.add_option("--trajectory-smoothing-keyframe-position-std-dev-m",
                 trajectory_smoothing_options.keyframe_position_std_dev_m,
                 "Mapper keyframe position anchor standard deviation.");
  app.add_option("--trajectory-smoothing-keyframe-rotation-std-dev-deg",
                 trajectory_smoothing_keyframe_rotation_std_dev_deg,
                 "Mapper keyframe orientation anchor standard deviation.");
  app.add_option("--trajectory-smoothing-linear-accel-std-dev-mps2",
                 trajectory_smoothing_options.linear_accel_std_dev_mps2,
                 "World-frame linear acceleration regularizer scale.");
  app.add_option("--trajectory-smoothing-angular-accel-std-dev-radps2",
                 trajectory_smoothing_options.angular_accel_std_dev_radps2,
                 "Body-frame angular acceleration regularizer scale.");
  app.add_option("--trajectory-smoothing-pose-huber-delta",
                 trajectory_smoothing_options.pose_huber_delta,
                 "Pose residual Huber threshold in standard deviations.");
  app.add_option("--trajectory-smoothing-accel-huber-delta",
                 trajectory_smoothing_options.accel_huber_delta,
                 "Acceleration Huber threshold in standard deviations; 0 uses "
                 "a quadratic regularizer.");
  app.add_option("--trajectory-smoothing-max-iterations",
                 trajectory_smoothing_options.max_iterations,
                 "Maximum trajectory smoothing LM iterations per segment.");
  app.add_flag_function(
      "--disable-trajectory-startup-trimming",
      [](std::int64_t) {
        trajectory_smoothing_options.startup_trimming_enabled = false;
      },
      "Keep the image-rate trajectory before its first stable startup window.");
  app.add_option("--trajectory-startup-stable-window-s",
                 trajectory_startup_stable_window_s,
                 "Required jump-free startup window in seconds.");
  app.add_option(
      "--trajectory-startup-translation-jump-m",
      trajectory_smoothing_options.startup_translation_jump_threshold_m,
      "Startup translation prediction-residual threshold.");
  app.add_option(
      "--trajectory-startup-rotation-jump-deg",
      trajectory_smoothing_options.startup_rotation_jump_threshold_deg,
      "Startup rotation prediction-residual threshold.");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  }
  image_timestamps_explicit = !image_timestamps_path.empty();

  if (mapper_mode != "auto" && mapper_mode != "monolithic" &&
      mapper_mode != "segmented") {
    std::cerr << "--mapper-mode must be auto, monolithic, or segmented"
              << std::endl;
    return 1;
  }
  if (!std::isfinite(mapper_memory_budget_gb) ||
      !(mapper_memory_budget_gb > 0.0) || segment_core_keyframes < 100 ||
      segment_overlap_keyframes < 0 ||
      segment_overlap_keyframes >= segment_core_keyframes ||
      global_max_track_observations < 2) {
    std::cerr << "Invalid mapper segmentation options: memory budget must be "
                 "finite and positive, core keyframes must be at least 100, "
                 "and overlap must be smaller than the core"
              << std::endl;
    return 1;
  }

  constexpr double kPi = 3.14159265358979323846;
  const auto finite_positive = [](double value) {
    return std::isfinite(value) && value > 0.0;
  };
  if (!std::isfinite(trajectory_smoothing_knot_interval_ms) ||
      trajectory_smoothing_knot_interval_ms <= 0.0 ||
      !finite_positive(trajectory_smoothing_rotation_std_dev_deg) ||
      !finite_positive(trajectory_smoothing_keyframe_rotation_std_dev_deg) ||
      !finite_positive(trajectory_smoothing_options.position_std_dev_m) ||
      !finite_positive(
          trajectory_smoothing_options.keyframe_position_std_dev_m) ||
      !finite_positive(
          trajectory_smoothing_options.linear_accel_std_dev_mps2) ||
      !finite_positive(
          trajectory_smoothing_options.angular_accel_std_dev_radps2) ||
      !finite_positive(trajectory_smoothing_options.pose_huber_delta) ||
      !std::isfinite(trajectory_smoothing_options.accel_huber_delta) ||
      trajectory_smoothing_options.accel_huber_delta < 0.0 ||
      !finite_positive(trajectory_startup_stable_window_s) ||
      trajectory_startup_stable_window_s >
          static_cast<double>(std::numeric_limits<int64_t>::max()) * 1e-9 ||
      !finite_positive(
          trajectory_smoothing_options.startup_translation_jump_threshold_m) ||
      !finite_positive(
          trajectory_smoothing_options.startup_rotation_jump_threshold_deg) ||
      trajectory_smoothing_options.max_iterations <= 0) {
    std::cerr << "Trajectory smoothing scales and iteration count must be "
                 "finite and positive"
              << std::endl;
    return 1;
  }
  trajectory_smoothing_options.knot_interval_ns = static_cast<int64_t>(
      std::llround(trajectory_smoothing_knot_interval_ms * 1e6));
  trajectory_smoothing_options.rotation_std_dev_rad =
      trajectory_smoothing_rotation_std_dev_deg * kPi / 180.0;
  trajectory_smoothing_options.keyframe_rotation_std_dev_rad =
      trajectory_smoothing_keyframe_rotation_std_dev_deg * kPi / 180.0;
  trajectory_smoothing_options.startup_stable_window_ns = static_cast<int64_t>(
      std::llround(trajectory_startup_stable_window_s * 1e9));

  if (!config_path.empty()) {
    vio_config.load(config_path);
  }

  if (!apriltag_size_manifest_path.empty()) {
    try {
      const basalt::ApriltagSizeManifest manifest =
          basalt::loadApriltagSizeManifest(apriltag_size_manifest_path);
      vio_config.apriltag_sizes_m = manifest.tag_sizes_m;
      std::cout << "Mapper: using per-ID AprilTag sizes from "
                << apriltag_size_manifest_path << ":";
      for (const auto& [id, size_m] : vio_config.apriltag_sizes_m) {
        std::cout << " " << id << "=" << size_m << "m";
      }
      std::cout << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "Mapper: unable to load AprilTag size manifest: " << e.what()
                << std::endl;
      return 1;
    }
  }

  if (!x3_mcap_sensor_group.empty()) {
    if (config_path.empty()) {
      std::cerr << "--config-path is required when "
                   "--x3-mcap-sensor-group is set"
                << std::endl;
      return 1;
    }
    std::transform(x3_mcap_sensor_group.begin(), x3_mcap_sensor_group.end(),
                   x3_mcap_sensor_group.begin(), [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    try {
      const std::vector<std::string> camera_order =
          parseX3McapCameraOrder(x3_mcap_camera_order);
      const auto discovered_paths = basalt::discoverX3FeatureMaskPaths(
          config_path, x3_mcap_sensor_group, camera_order);
      if (discovered_paths) {
        vio_config.feature_exclusion_mask_paths = *discovered_paths;
        std::cout << "Mapper: using " << x3_mcap_sensor_group
                  << " feature masks from config directory: "
                  << (*discovered_paths)[0] << ", " << (*discovered_paths)[1]
                  << std::endl;
      } else {
        std::cout << "Mapper: no feature masks found next to config for sensor "
                     "group "
                  << x3_mcap_sensor_group
                  << "; using feature masks from the VIO config" << std::endl;
      }
    } catch (const std::exception& e) {
      std::cerr << "Mapper: " << e.what() << std::endl;
      return 1;
    }
  }

  try {
    loadVioTrajectory();
  } catch (const std::exception& e) {
    std::cerr << "Failed to load full-rate VIO trajectory: " << e.what()
              << std::endl;
    if (!show_gui) return 1;
  }

  const bool feature_only =
      basalt::fs::is_directory(basalt::fs::path(marg_data_path) / "features");
  if (show_gui && feature_only) {
    std::cerr << "Feature-only marg-data has no images; run Mapper with "
                 "--show-gui false or regenerate JPEG/raw marg-data."
              << std::endl;
    return 1;
  }

  try {
  load_data(cam_calib_path, marg_data_path, show_gui);
    if (vio_config.mapper_backend_mode == "vio_pose_graph") {
      loadVioMapperTracks(marg_data_path);
    }
  } catch (const std::exception& e) {
    std::cerr << "Failed to load Mapper input: " << e.what() << std::endl;
    return 1;
  }
  try {
    loadApriltagCanonicalPoses();
  } catch (const std::exception& e) {
    std::cerr << "Failed to load canonical AprilTag registry: " << e.what()
              << std::endl;
    return 1;
  }
  if (!show_gui) {
    try {
      detect_streaming_images(marg_data_path);
    } catch (const std::exception& e) {
      std::cerr << "Failed to load mapper visual data: " << e.what()
                << std::endl;
      return 1;
    }
  }

  initializeApriltagDiagnostics();

  computeEdgeVis();

  if (show_gui) {
    std::cout << "Loaded " << nrf_mapper->img_data.size() << " images."
              << std::endl;

    show_frame1.Meta().range[1] = nrf_mapper->img_data.size() - 1;
    show_frame2.Meta().range[1] = nrf_mapper->img_data.size() - 1;
    show_frame1.Meta().gui_changed = true;
    show_frame2.Meta().gui_changed = true;

    show_cam1.Meta().range[1] = calib.intrinsics.size() - 1;
    show_cam2.Meta().range[1] = calib.intrinsics.size() - 1;
    if (calib.intrinsics.size() > 1) show_cam2 = 1;

    for (const auto& kv : nrf_mapper->img_data) {
      image_t_ns.emplace_back(kv.first);
    }

    std::sort(image_t_ns.begin(), image_t_ns.end());
  }

  if (show_gui) {
    pangolin::CreateWindowAndBind("Main", 1800, 1000);

    glEnable(GL_DEPTH_TEST);

    pangolin::View& img_view_display =
        pangolin::CreateDisplay()
            .SetBounds(0.4, 1.0, pangolin::Attach::Pix(UI_WIDTH), 0.4)
            .SetLayout(pangolin::LayoutEqual);

    pangolin::CreatePanel("ui").SetBounds(0.0, 1.0, 0.0,
                                          pangolin::Attach::Pix(UI_WIDTH));

    std::vector<std::shared_ptr<pangolin::ImageView>> img_view;
    while (img_view.size() < calib.intrinsics.size()) {
      std::shared_ptr<pangolin::ImageView> iv(new pangolin::ImageView);

      size_t idx = img_view.size();
      img_view.push_back(iv);

      img_view_display.AddDisplay(*iv);
      iv->extern_draw_function =
          std::bind(&draw_image_overlay, std::placeholders::_1, idx);
    }

    camera = pangolin::OpenGlRenderState(
        pangolin::ProjectionMatrix(640, 480, 400, 400, 320, 240, 0.001, 10000),
        pangolin::ModelViewLookAt(-3.4, -3.7, -8.3, 2.1, 0.6, 0.2,
                                  pangolin::AxisNegY));

    //    pangolin::OpenGlRenderState camera(
    //        pangolin::ProjectionMatrixOrthographic(-30, 30, -30, 30, -30, 30),
    //        pangolin::ModelViewLookAt(-3.4, -3.7, -8.3, 2.1, 0.6, 0.2,
    //                                  pangolin::AxisNegY));

    pangolin::View& display3D =
        pangolin::CreateDisplay()
            .SetAspect(-640 / 480.0)
            .SetBounds(0.0, 1.0, 0.4, 1.0)
            .SetHandler(new pangolin::Handler3D(camera));

    while (!pangolin::ShouldQuit()) {
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

      if (lock_frames) {
        // in case of locking frames, chaning one should change the other
        if (show_frame1.GuiChanged()) {
          show_frame2 = show_frame1;
          show_frame2.Meta().gui_changed = true;
          show_frame1.Meta().gui_changed = true;
        } else if (show_frame2.GuiChanged()) {
          show_frame1 = show_frame2;
          show_frame1.Meta().gui_changed = true;
          show_frame2.Meta().gui_changed = true;
        }
      }

      display3D.Activate(camera);
      glClearColor(1.f, 1.f, 1.f, 1.0f);

      draw_scene();

      if (show_frame1.GuiChanged() || show_cam1.GuiChanged()) {
        size_t frame_id = static_cast<size_t>(show_frame1);
        int64_t timestamp = image_t_ns[frame_id];
        size_t cam_id = show_cam1;

        if (nrf_mapper->img_data.count(timestamp) > 0 &&
            nrf_mapper->img_data.at(timestamp).get()) {
          const std::vector<basalt::ImageData>& img_vec =
              nrf_mapper->img_data.at(timestamp)->img_data;

          pangolin::GlPixFormat fmt;
          fmt.glformat = GL_LUMINANCE;
          fmt.gltype = GL_UNSIGNED_SHORT;
          fmt.scalable_internal_format = GL_LUMINANCE16;

          if (img_vec[cam_id].img.get()) {
            img_view[0]->SetImage(
                img_vec[cam_id].img->ptr, img_vec[cam_id].img->w,
                img_vec[cam_id].img->h, img_vec[cam_id].img->pitch, fmt);
          } else {
            img_view[0]->Clear();
          }
        } else {
          img_view[0]->Clear();
        }
      }

      if (euroc_fmt.GuiChanged()) {
        tum_rgbd_fmt = !euroc_fmt;
      }

      if (tum_rgbd_fmt.GuiChanged()) {
        euroc_fmt = !tum_rgbd_fmt;
      }

      if (show_frame2.GuiChanged() || show_cam2.GuiChanged()) {
        size_t frame_id = static_cast<size_t>(show_frame2);
        int64_t timestamp = image_t_ns[frame_id];
        size_t cam_id = show_cam2;

        if (nrf_mapper->img_data.count(timestamp) > 0 &&
            nrf_mapper->img_data.at(timestamp).get()) {
          const std::vector<basalt::ImageData>& img_vec =
              nrf_mapper->img_data.at(timestamp)->img_data;

          pangolin::GlPixFormat fmt;
          fmt.glformat = GL_LUMINANCE;
          fmt.gltype = GL_UNSIGNED_SHORT;
          fmt.scalable_internal_format = GL_LUMINANCE16;

          if (img_vec[cam_id].img.get()) {
            img_view[1]->SetImage(
                img_vec[cam_id].img->ptr, img_vec[cam_id].img->w,
                img_vec[cam_id].img->h, img_vec[cam_id].img->pitch, fmt);
          } else {
            img_view[1]->Clear();
          }
        } else {
          img_view[1]->Clear();
        }
      }

      pangolin::FinishFrame();

      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  } else {
    auto time_start = std::chrono::high_resolution_clock::now();
    if (vio_config.mapper_backend_mode == "vio_pose_graph") {
      std::cout << "Mapper backend: VIO-driven frozen-map pose graph"
                << std::endl;
      nrf_mapper->retain_raw_matches = false;
      nrf_mapper->captureMotionPriorPoses();
      replaceWithTemporalChainFactors();
      nrf_mapper->installFrozenVioMap();
      nrf_mapper->buildVioLoopClosureFactors();
      captureApriltagDiagnostics("vio_pose_graph_initial");

      basalt::MapperOptimizationOptions pose_graph_options =
          jointMapperOptimizationOptions();
      pose_graph_options.use_visual = false;
      pose_graph_options.anchor_first_pose =
          pose_graph_options.fixed_apriltag_id < 0;
      optimizeWithDiagnostics("vio_pose_graph", pose_graph_options);

      // Reinstalling keeps p_camera_host frozen while regenerating all world
      // map points through the optimized T_world_imu host poses.
      nrf_mapper->installFrozenVioMap();
      nrf_mapper->get_current_points(mapper_points, mapper_point_ids);
      computeEdgeVis();
      captureApriltagDiagnostics("vio_pose_graph_frozen_map_final");
    } else {
      // Original full visual BA path, retained as an explicit fallback.
    nrf_mapper->retain_raw_matches = false;
      nrf_mapper->captureMotionPriorPoses();
    const bool tag_first_mapper =
        vio_config.mapper_apriltag_enabled &&
        vio_config.mapper_apriltag_bootstrap_enabled &&
        !nrf_mapper->apriltag_states.empty();
    if (tag_first_mapper) {
      replaceWithTemporalChainFactors();
      captureApriltagDiagnostics("tag_bootstrap_initial");
      runGlobalPoseGraphOptimization();
      captureApriltagDiagnostics("tag_bootstrap_final");

      nrf_mapper->feature_matches.clear();
      if (vio_config.optical_flow_rig_mode != "no_overlap_multicam") {
        nrf_mapper->match_stereo();
      }
      nrf_mapper->match_temporal_pose_guided(
          vio_config.mapper_temporal_match_neighbors);
      nrf_mapper->reset_tracks_and_landmarks();
      tracks();
        optimizeWithDiagnostics("temporal_seed_ba",
          jointMapperOptimizationOptions(
              vio_config.mapper_visual_seed_weight));

      nrf_mapper->match_all_pose_guided();
      nrf_mapper->reset_tracks_and_landmarks();
      tracks();
    } else {
      match();
      tracks();
    }
    captureApriltagDiagnostics("mapper_pre_optimization");

    nrf_mapper->feature_matches.clear();
    nrf_mapper->hash_bow_database.reset();
    for (auto& [unused_tcid, keypoints] : nrf_mapper->feature_corners) {
      (void)unused_tcid;
      keypoints.corners_3d.clear();
      keypoints.corners_3d.shrink_to_fit();
      keypoints.hashes.clear();
      keypoints.hashes.shrink_to_fit();
      keypoints.bow_vector.clear();
      keypoints.bow_vector.shrink_to_fit();
    }

    constexpr double kReferenceMemoryBudgetGiB = 15.0;
    constexpr double kReferenceCoreKeyframes = 800.0;
    const double budget_limited_core =
        std::max(100.0, kReferenceCoreKeyframes * mapper_memory_budget_gb /
                            kReferenceMemoryBudgetGiB);
    const size_t budget_scaled_core = static_cast<size_t>(std::min(
        static_cast<double>(segment_core_keyframes), budget_limited_core));
      const size_t effective_overlap =
          std::min(static_cast<size_t>(segment_overlap_keyframes),
                   budget_scaled_core / 3);

    const size_t num_keyframes = nrf_mapper->getFramePoses().size();
    const size_t planned_segments =
        (num_keyframes + budget_scaled_core - 1) / budget_scaled_core;
    size_t max_expanded_segment = 0;
    for (size_t core_begin = 0; core_begin < num_keyframes;
         core_begin += budget_scaled_core) {
      const size_t core_end =
          std::min(num_keyframes, core_begin + budget_scaled_core);
      const size_t expanded_begin =
          core_begin > effective_overlap ? core_begin - effective_overlap : 0;
      const size_t expanded_end =
          std::min(num_keyframes, core_end + effective_overlap);
      max_expanded_segment =
          std::max(max_expanded_segment, expanded_end - expanded_begin);
    }
    std::cout << "Mapper segmentation settings: budget "
              << mapper_memory_budget_gb << " GiB, configured core "
              << segment_core_keyframes << ", effective core "
              << budget_scaled_core << ", overlap " << effective_overlap
              << ", planned segments " << planned_segments
              << ", largest expanded segment " << max_expanded_segment
              << std::endl;

    const bool use_segmented =
        mapper_mode == "segmented" ||
        (mapper_mode == "auto" &&
         nrf_mapper->getFramePoses().size() > budget_scaled_core);
    if (use_segmented) {
      runSegmentedInitialization(budget_scaled_core, effective_overlap);
      captureApriltagDiagnostics("post_segmented_initialization");
    }
    limitGlobalTrackObservations(
        static_cast<size_t>(global_max_track_observations));

    optimizeWithDiagnostics("global_ba_1");
    filter();
    captureApriltagDiagnostics("post_visual_filter");
    optimizeWithDiagnostics("global_ba_2");
    }

    if (!mapper_map_output_path.empty()) {
      try {
        const std::string session_name =
            trajectory_output_dir.filename().string();
        basalt::saveMapperMap(
            mapper_map_output_path,
            basalt::createMapperMap(session_name, *nrf_mapper));
        std::cout << "Saved compact mapper map in " << mapper_map_output_path
                  << std::endl;
      } catch (const std::exception& e) {
        std::cerr << "Failed to save compact mapper map: " << e.what()
                  << std::endl;
        return 1;
      }
    }

    try {
      recoverFullRateTrajectory();
      saveFullRateTrajectory(true);
      if (apriltag_diagnostics) {
        apriltag_diagnostics->write(
            vio_config.mapper_apriltag_enabled,
            vio_config.mapper_apriltag_enabled
                ? std::string()
                : std::string("mapper AprilTag factors are disabled"));
      }
    } catch (const std::exception& e) {
      std::cerr << "Failed to recover full-rate mapper trajectory: " << e.what()
                << std::endl;
      return 1;
    }

    auto time_end = std::chrono::high_resolution_clock::now();

    if (!result_path.empty()) {
      double error = alignButton();

      auto exec_time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          time_end - time_start);

      std::ofstream os(result_path);
      {
        cereal::JSONOutputArchive ar(os);
        ar(cereal::make_nvp("rms_ate", error));
        ar(cereal::make_nvp("num_frames", nrf_mapper->getFramePoses().size()));
        ar(cereal::make_nvp("exec_time_ns", exec_time_ns.count()));
      }
      os.close();
    }
  }

  return 0;
}

void loadVioTrajectory() {
  const basalt::fs::path marg_dir =
      basalt::fs::canonical(basalt::fs::path(marg_data_path));
  trajectory_output_dir = marg_dir.parent_path();
  vio_trajectory_path = (trajectory_output_dir / "trajectory.txt").string();
  vio_trajectory = basalt::loadTumTrajectory(vio_trajectory_path);
  std::cout << "Loaded " << vio_trajectory.size() << " VIO-rate poses from "
            << vio_trajectory_path << std::endl;

  full_rate_image_timestamps.clear();
  if (!image_timestamps_explicit) {
    const basalt::fs::path candidate =
        trajectory_output_dir / "image_timestamps_ns.txt";
    if (basalt::fs::exists(candidate)) {
      image_timestamps_path = candidate.string();
    } else {
      image_timestamps_path.clear();
      std::cout << "No image_timestamps_ns.txt beside --marg-data; mapper "
                   "full trajectory will retain the VIO-rate timestamps"
                << std::endl;
    }
  }
  if (!image_timestamps_path.empty()) {
    full_rate_image_timestamps =
        basalt::loadNanosecondTimestamps(image_timestamps_path);
    std::cout << "Loaded " << full_rate_image_timestamps.size()
              << " image timestamps from " << image_timestamps_path
              << std::endl;
  }
}

void initializeApriltagDiagnostics() {
  apriltag_diagnostics = std::make_unique<basalt::MapperApriltagDiagnostics>(
      calib, nrf_mapper->apriltag_observations, trajectory_output_dir.string());

  const basalt::fs::path corners_path =
      vio_apriltag_corners_path.empty()
          ? trajectory_output_dir / "apriltag_localmap_corners.csv"
          : basalt::fs::path(vio_apriltag_corners_path);
  if (!vio_config.mapper_apriltag_enabled) {
    apriltag_diagnostics->markVioBaselineUnavailable(
        corners_path.string(), "mapper AprilTag factors are disabled");
    return;
  }
  if (!basalt::fs::exists(corners_path)) {
    apriltag_diagnostics->markVioBaselineUnavailable(
        corners_path.string(), "VIO AprilTag corners file does not exist");
    std::cout << "Mapper AprilTag diagnostics: no VIO corner baseline at "
              << corners_path.string() << std::endl;
    return;
  }
  try {
    apriltag_diagnostics->loadVioBaseline(corners_path.string(),
                                           vio_trajectory);
  } catch (const std::exception& e) {
    apriltag_diagnostics->markVioBaselineUnavailable(corners_path.string(),
                                                      e.what());
    std::cerr << "Mapper AprilTag diagnostics: unable to load VIO baseline: "
              << e.what() << std::endl;
  }
}

void captureApriltagDiagnostics(const std::string& stage) {
  if (apriltag_diagnostics) {
    apriltag_diagnostics->captureMapper(stage, *nrf_mapper);
  }
}

void invalidateFullRateTrajectory() {
  optimized_keyframe_trajectory.clear();
  recovered_unsmoothed_trajectory.clear();
  vio_rate_trajectory.clear();
  full_rate_trajectory.clear();
  full_rate_trajectory_vis.clear();
  trajectory_smoothing_diagnostics = {};
  trajectory_resampling_diagnostics = {};
  trajectory_smoothing_applied = false;
}

void recoverFullRateTrajectory() {
  if (vio_trajectory.empty()) {
    throw std::runtime_error("VIO trajectory is not available at " +
                             vio_trajectory_path);
  }

  optimized_keyframe_trajectory.clear();
  optimized_keyframe_trajectory.reserve(nrf_mapper->getFramePoses().size());
  for (const auto& kv : nrf_mapper->getFramePoses()) {
    basalt::TimedPose pose;
    pose.t_ns = kv.first;
    pose.T_w_i = kv.second.getPose();
    optimized_keyframe_trajectory.emplace_back(std::move(pose));
  }

  size_t num_anchors_used = 0;
  recovered_unsmoothed_trajectory = basalt::recoverFullRateTrajectory(
      vio_trajectory, optimized_keyframe_trajectory,
          basalt::kMapperTrajectoryTimestampToleranceNs, &num_anchors_used);
  if (apriltag_diagnostics) {
    apriltag_diagnostics->captureTrajectory("recovered_unsmoothed_vio_rate",
                                            recovered_unsmoothed_trajectory,
                                            *nrf_mapper);
  }
  basalt::MapperTrajectoryProducts products = basalt::buildMapperTrajectories(
      recovered_unsmoothed_trajectory, optimized_keyframe_trajectory,
      full_rate_image_timestamps, trajectory_smoothing_enabled,
      trajectory_smoothing_options);
  vio_rate_trajectory = std::move(products.vio_rate);
  full_rate_trajectory = std::move(products.image_rate);
  trajectory_smoothing_diagnostics = products.smoothing;
  trajectory_resampling_diagnostics = products.resampling;
  trajectory_smoothing_applied = trajectory_smoothing_enabled;
  if (apriltag_diagnostics) {
    apriltag_diagnostics->captureTrajectory("smoothed_vio_rate",
                                            vio_rate_trajectory, *nrf_mapper);
    apriltag_diagnostics->captureTrajectory("smoothed_image_rate",
                                            full_rate_trajectory, *nrf_mapper);
  }

  if (trajectory_smoothing_enabled) {
    std::cout << "Smoothed mapper VIO-rate trajectory: jumps "
              << trajectory_smoothing_diagnostics.input_jump_count << " -> "
              << trajectory_smoothing_diagnostics.output_jump_count
              << ", translation P95 "
              << trajectory_smoothing_diagnostics.input_translation_p95_m
              << " -> "
              << trajectory_smoothing_diagnostics.output_translation_p95_m
              << " m, rotation P95 "
              << trajectory_smoothing_diagnostics.input_rotation_p95_deg
              << " -> "
              << trajectory_smoothing_diagnostics.output_rotation_p95_deg
              << " deg" << std::endl;
  }

  full_rate_trajectory_vis.clear();
  full_rate_trajectory_vis.reserve(full_rate_trajectory.size());
  for (const basalt::TimedPose& pose : full_rate_trajectory) {
    full_rate_trajectory_vis.emplace_back(pose.T_w_i.translation());
  }

  const double duration_s =
      (full_rate_trajectory.back().t_ns - full_rate_trajectory.front().t_ns) *
      1e-9;
  const double rate_hz =
      duration_s > 0 ? (full_rate_trajectory.size() - 1) / duration_s : 0;
  std::cout << "Recovered mapper trajectories: " << vio_rate_trajectory.size()
            << " VIO-rate poses, " << full_rate_trajectory.size()
            << " image-rate poses (" << rate_hz
            << " Hz, method=" << trajectory_resampling_diagnostics.method
            << "), " << num_anchors_used << " keyframe anchors ("
            << optimized_keyframe_trajectory.size()
            << " mapper keyframes), skipped "
            << trajectory_resampling_diagnostics.skipped_before_range
            << " before, "
            << trajectory_resampling_diagnostics.skipped_after_range
            << " after, " << trajectory_resampling_diagnostics.skipped_gap
            << " in gaps, startup trim="
            << trajectory_resampling_diagnostics.startup_trim_status << " ("
            << trajectory_resampling_diagnostics.startup_trimmed_pose_count
            << " poses)" << std::endl;
}

void recoverFullRateTrajectoryButton() {
  try {
    recoverFullRateTrajectory();
  } catch (const std::exception& e) {
    invalidateFullRateTrajectory();
    std::cerr << "Failed to recover full-rate mapper trajectory: " << e.what()
              << std::endl;
  }
}

void saveTrajectorySmoothingDiagnostics() {
  constexpr double kRadiansToDegrees = 57.295779513082320876;
  nlohmann::json report;
  report["format"] = "basalt_mapper_trajectory_smoothing_v3";
  report["enabled"] = trajectory_smoothing_enabled;
  report["applied"] = trajectory_smoothing_applied;
  report["options"] = {
      {"knot_interval_ms",
       trajectory_smoothing_options.knot_interval_ns * 1e-6},
      {"position_std_dev_m", trajectory_smoothing_options.position_std_dev_m},
      {"rotation_std_dev_deg",
       trajectory_smoothing_options.rotation_std_dev_rad * kRadiansToDegrees},
      {"keyframe_position_std_dev_m",
       trajectory_smoothing_options.keyframe_position_std_dev_m},
      {"keyframe_rotation_std_dev_deg",
       trajectory_smoothing_options.keyframe_rotation_std_dev_rad *
           kRadiansToDegrees},
      {"linear_accel_std_dev_mps2",
       trajectory_smoothing_options.linear_accel_std_dev_mps2},
      {"angular_accel_std_dev_radps2",
       trajectory_smoothing_options.angular_accel_std_dev_radps2},
      {"pose_huber_delta", trajectory_smoothing_options.pose_huber_delta},
      {"accel_huber_delta", trajectory_smoothing_options.accel_huber_delta},
      {"max_iterations", trajectory_smoothing_options.max_iterations},
      {"max_dt_factor", trajectory_smoothing_options.max_dt_factor},
      {"startup_trimming_enabled",
       trajectory_smoothing_options.startup_trimming_enabled},
      {"startup_stable_window_s",
       trajectory_smoothing_options.startup_stable_window_ns * 1e-9},
      {"startup_translation_jump_threshold_m",
       trajectory_smoothing_options.startup_translation_jump_threshold_m},
      {"startup_rotation_jump_threshold_deg",
       trajectory_smoothing_options.startup_rotation_jump_threshold_deg}};
  if (trajectory_smoothing_applied) {
    report["optimization"] = {
        {"segments", trajectory_smoothing_diagnostics.segment_count},
        {"optimized_segments",
         trajectory_smoothing_diagnostics.optimized_segment_count},
        {"passthrough_segments",
         trajectory_smoothing_diagnostics.passthrough_segment_count},
        {"iterations", trajectory_smoothing_diagnostics.iteration_count},
        {"converged", trajectory_smoothing_diagnostics.converged},
        {"initial_objective",
         trajectory_smoothing_diagnostics.initial_objective},
        {"final_objective", trajectory_smoothing_diagnostics.final_objective}};
    report["metrics"] = {
        {"input_jump_count", trajectory_smoothing_diagnostics.input_jump_count},
        {"output_jump_count",
         trajectory_smoothing_diagnostics.output_jump_count},
        {"input_translation_p95_m",
         trajectory_smoothing_diagnostics.input_translation_p95_m},
        {"output_translation_p95_m",
         trajectory_smoothing_diagnostics.output_translation_p95_m},
        {"input_rotation_p95_deg",
         trajectory_smoothing_diagnostics.input_rotation_p95_deg},
        {"output_rotation_p95_deg",
         trajectory_smoothing_diagnostics.output_rotation_p95_deg},
        {"translation_rms_deviation_m",
         trajectory_smoothing_diagnostics.translation_rms_deviation_m},
        {"translation_max_deviation_m",
         trajectory_smoothing_diagnostics.translation_max_deviation_m},
        {"rotation_rms_deviation_deg",
         trajectory_smoothing_diagnostics.rotation_rms_deviation_deg},
        {"rotation_max_deviation_deg",
         trajectory_smoothing_diagnostics.rotation_max_deviation_deg}};
  }
  report["resampling"] = {
      {"method", trajectory_resampling_diagnostics.method},
      {"timestamp_file", image_timestamps_path},
      {"source_pose_count",
       trajectory_resampling_diagnostics.source_pose_count},
      {"requested_timestamp_count",
       trajectory_resampling_diagnostics.requested_timestamp_count},
      {"written_pose_count",
       trajectory_resampling_diagnostics.written_pose_count},
      {"skipped_before_range",
       trajectory_resampling_diagnostics.skipped_before_range},
      {"skipped_after_range",
       trajectory_resampling_diagnostics.skipped_after_range},
      {"skipped_gap", trajectory_resampling_diagnostics.skipped_gap},
      {"startup_trim_status",
       trajectory_resampling_diagnostics.startup_trim_status},
      {"startup_stable_window_found",
       trajectory_resampling_diagnostics.startup_stable_window_found},
      {"startup_trimmed_pose_count",
       trajectory_resampling_diagnostics.startup_trimmed_pose_count},
      {"startup_original_start_t_ns",
       trajectory_resampling_diagnostics.startup_original_start_t_ns},
      {"startup_kept_start_t_ns",
       trajectory_resampling_diagnostics.startup_kept_start_t_ns},
      {"spline_sampled_pose_count",
       trajectory_resampling_diagnostics.spline_sampled_pose_count},
      {"se3_interpolated_pose_count",
       trajectory_resampling_diagnostics.se3_interpolated_pose_count}};
  report["outputs"] = {
      {"mapper_keyframe_trajectory.txt", optimized_keyframe_trajectory.size()},
      {"mapper_recovered_unsmoothed_vio_rate_trajectory.txt",
       recovered_unsmoothed_trajectory.size()},
      {"mapper_vio_rate_trajectory.txt", vio_rate_trajectory.size()},
      {"mapper_full_trajectory.txt", full_rate_trajectory.size()}};
  report["mapper_prior_chain"] = {
      {"mode", vio_config.mapper_bootstrap_prior_mode},
      {"prior_weight", vio_config.mapper_prior_weight},
      {"original_factor_count",
       nrf_mapper->prior_chain_stats.original_factor_count},
      {"chain_factor_count", nrf_mapper->prior_chain_stats.chain_factor_count},
      {"covariance_factor_count",
       nrf_mapper->prior_chain_stats.covariance_factor_count},
      {"reversed_factor_count",
       nrf_mapper->prior_chain_stats.reversed_factor_count},
      {"fallback_factor_count",
       nrf_mapper->prior_chain_stats.fallback_factor_count}};
  report["mapper_dynamic_tracks"] = {
      {"enabled", vio_config.mapper_dynamic_track_filter_enabled},
      {"evaluated", nrf_mapper->dynamic_track_stats.evaluated},
      {"insufficient", nrf_mapper->dynamic_track_stats.insufficient},
      {"rejected", nrf_mapper->dynamic_track_stats.rejected},
      {"weighted", nrf_mapper->dynamic_track_stats.weighted},
      {"static", nrf_mapper->dynamic_track_stats.static_tracks}};
  const auto stage_metrics = [&](const basalt::PoseTrajectory& trajectory) {
    const basalt::TrajectorySmoothnessSeries smoothness =
        basalt::analyzeTrajectorySmoothness(
            trajectory, trajectory_smoothing_options.max_dt_factor);
    const basalt::TrajectoryMetricStatistics translation =
        basalt::trajectoryMetricStatistics(smoothness.translation_residual_m,
                                           smoothness.valid);
    const basalt::TrajectoryMetricStatistics rotation =
        basalt::trajectoryMetricStatistics(smoothness.rotation_residual_deg,
                                           smoothness.valid);
    size_t jump_count = 0;
    for (size_t i = 0; i < smoothness.valid.size(); ++i) {
      if (smoothness.valid[i] &&
          (smoothness.translation_residual_m[i] >
               trajectory_smoothing_options
                   .startup_translation_jump_threshold_m ||
           smoothness.rotation_residual_deg[i] >
               trajectory_smoothing_options
                   .startup_rotation_jump_threshold_deg)) {
        ++jump_count;
      }
    }
    return nlohmann::json{{"pose_count", trajectory.size()},
                          {"valid_cv_samples", translation.count},
                          {"translation_cv_p95_m", translation.p95},
                          {"translation_cv_p99_m", translation.p99},
                          {"translation_cv_max_m", translation.max},
                          {"rotation_cv_p95_deg", rotation.p95},
                          {"rotation_cv_p99_deg", rotation.p99},
                          {"rotation_cv_max_deg", rotation.max},
                          {"jump_count", jump_count}};
  };
  report["trajectory_stages"] = {
      {"raw_vio", stage_metrics(vio_trajectory)},
      {"optimized_keyframes", stage_metrics(optimized_keyframe_trajectory)},
      {"recovered_unsmoothed", stage_metrics(recovered_unsmoothed_trajectory)},
      {"smoothed_vio_rate", stage_metrics(vio_rate_trajectory)}};

  const basalt::fs::path output_path =
      trajectory_output_dir / "mapper_trajectory_smoothing.json";
  std::ofstream stream(output_path);
  if (!stream.is_open())
    throw std::runtime_error("Unable to open smoothing diagnostics: " +
                             output_path.string());
  stream << report.dump(2) << '\n';
  if (!stream)
    throw std::runtime_error("Failed to write smoothing diagnostics: " +
                             output_path.string());
}

void saveFullRateTrajectory(bool tum_format) {
  if (optimized_keyframe_trajectory.empty() ||
      recovered_unsmoothed_trajectory.empty() || vio_rate_trajectory.empty() ||
      full_rate_trajectory.empty()) {
    throw std::runtime_error("Mapper trajectories have not been recovered");
  }

  const basalt::fs::path full_output_path =
      trajectory_output_dir / (tum_format ? "mapper_full_trajectory.txt"
                                          : "mapper_full_trajectory.csv");
  const basalt::fs::path vio_output_path =
      trajectory_output_dir / (tum_format ? "mapper_vio_rate_trajectory.txt"
                                          : "mapper_vio_rate_trajectory.csv");
  const basalt::fs::path keyframe_output_path =
      trajectory_output_dir / (tum_format ? "mapper_keyframe_trajectory.txt"
                                          : "mapper_keyframe_trajectory.csv");
  const basalt::fs::path unsmoothed_output_path =
      trajectory_output_dir /
      (tum_format ? "mapper_recovered_unsmoothed_vio_rate_trajectory.txt"
                  : "mapper_recovered_unsmoothed_vio_rate_trajectory.csv");
  if (tum_format) {
    basalt::saveTumTrajectory(keyframe_output_path.string(),
                              optimized_keyframe_trajectory);
    basalt::saveTumTrajectory(unsmoothed_output_path.string(),
                              recovered_unsmoothed_trajectory);
    basalt::saveTumTrajectory(full_output_path.string(), full_rate_trajectory);
    basalt::saveTumTrajectory(vio_output_path.string(), vio_rate_trajectory);
  } else {
    basalt::saveEurocTrajectory(keyframe_output_path.string(),
                                optimized_keyframe_trajectory);
    basalt::saveEurocTrajectory(unsmoothed_output_path.string(),
                                recovered_unsmoothed_trajectory);
    basalt::saveEurocTrajectory(full_output_path.string(),
                                full_rate_trajectory);
    basalt::saveEurocTrajectory(vio_output_path.string(), vio_rate_trajectory);
  }
  saveTrajectorySmoothingDiagnostics();
  std::cout << "Saved mapper keyframe trajectory in "
            << keyframe_output_path.string() << ", unsmoothed trajectory in "
            << unsmoothed_output_path.string() << ", image-rate trajectory in "
            << full_output_path.string()
            << " and smoothed VIO-rate trajectory in "
            << vio_output_path.string() << std::endl;
}

void draw_image_overlay(pangolin::View& v, size_t view_id) {
  UNUSED(v);

  size_t frame_id = (view_id == 0) ? show_frame1 : show_frame2;
  size_t cam_id = (view_id == 0) ? show_cam1 : show_cam2;

  basalt::TimeCamId tcid(image_t_ns[frame_id], cam_id);

  float text_row = 20;

  if (show_detected) {
    glLineWidth(1.0);
    glColor3f(1.0, 0.0, 0.0);  // red
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    if (nrf_mapper->feature_corners.find(tcid) !=
        nrf_mapper->feature_corners.end()) {
      const basalt::KeypointsData& cr = nrf_mapper->feature_corners.at(tcid);

      for (size_t i = 0; i < cr.corners.size(); i++) {
        Eigen::Vector2d c = cr.corners[i];
        double angle = cr.corner_angles[i];
        pangolin::glDrawCirclePerimeter(c[0], c[1], 3.0);

        Eigen::Vector2d r(3, 0);
        Eigen::Rotation2Dd rot(angle);
        r = rot * r;

        pangolin::glDrawLine(c, c + r);
      }

      pangolin::default_font()
          .Text("Detected %d corners", cr.corners.size())
          .Draw(5, 20);

    } else {
      glLineWidth(1.0);

      pangolin::default_font().Text("Corners not processed").Draw(5, text_row);
    }
    text_row += 20;
  }

  if (show_matches || show_inliers) {
    glLineWidth(1.0);
    glColor3f(0.0, 0.0, 1.0);  // blue
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    size_t o_frame_id = (view_id == 0 ? show_frame2 : show_frame1);
    size_t o_cam_id = (view_id == 0 ? show_cam2 : show_cam1);

    basalt::TimeCamId o_tcid(image_t_ns[o_frame_id], o_cam_id);

    int idx = -1;

    auto it = nrf_mapper->feature_matches.find(std::make_pair(tcid, o_tcid));

    if (it != nrf_mapper->feature_matches.end()) {
      idx = 0;
    } else {
      it = nrf_mapper->feature_matches.find(std::make_pair(o_tcid, tcid));
      if (it != nrf_mapper->feature_matches.end()) {
        idx = 1;
      }
    }

    if (idx >= 0 && show_matches) {
      if (nrf_mapper->feature_corners.find(tcid) !=
          nrf_mapper->feature_corners.end()) {
        const basalt::KeypointsData& cr = nrf_mapper->feature_corners.at(tcid);

        for (size_t i = 0; i < it->second.matches.size(); i++) {
          size_t c_idx = idx == 0 ? it->second.matches[i].first
                                  : it->second.matches[i].second;

          Eigen::Vector2d c = cr.corners[c_idx];
          double angle = cr.corner_angles[c_idx];
          pangolin::glDrawCirclePerimeter(c[0], c[1], 3.0);

          Eigen::Vector2d r(3, 0);
          Eigen::Rotation2Dd rot(angle);
          r = rot * r;

          pangolin::glDrawLine(c, c + r);

          if (show_ids) {
            pangolin::default_font().Text("%d", i).Draw(c[0], c[1]);
          }
        }

        pangolin::default_font()
            .Text("Detected %d matches", it->second.matches.size())
            .Draw(5, text_row);
        text_row += 20;
      }
    }

    glColor3f(0.0, 1.0, 0.0);  // green

    if (idx >= 0 && show_inliers) {
      if (nrf_mapper->feature_corners.find(tcid) !=
          nrf_mapper->feature_corners.end()) {
        const basalt::KeypointsData& cr = nrf_mapper->feature_corners.at(tcid);

        for (size_t i = 0; i < it->second.inliers.size(); i++) {
          size_t c_idx = idx == 0 ? it->second.inliers[i].first
                                  : it->second.inliers[i].second;

          Eigen::Vector2d c = cr.corners[c_idx];
          double angle = cr.corner_angles[c_idx];
          pangolin::glDrawCirclePerimeter(c[0], c[1], 3.0);

          Eigen::Vector2d r(3, 0);
          Eigen::Rotation2Dd rot(angle);
          r = rot * r;

          pangolin::glDrawLine(c, c + r);

          if (show_ids) {
            pangolin::default_font().Text("%d", i).Draw(c[0], c[1]);
          }
        }

        pangolin::default_font()
            .Text("Detected %d inliers", it->second.inliers.size())
            .Draw(5, text_row);
        text_row += 20;
      }
    }
  }
}

void draw_scene() {
  glPointSize(3);
  glColor3f(1.0, 0.0, 0.0);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  glColor3ubv(pose_color);
  if (show_points) pangolin::glDrawPoints(mapper_points);

  glColor3ubv(gt_color);
  if (show_gt) pangolin::glDrawLineStrip(gt_frame_t_w_i);

  glColor3f(0.0, 1.0, 0.0);
  if (show_edges) pangolin::glDrawLines(edges_vis);

  glLineWidth(2);
  glColor3f(1.0, 0.0, 1.0);
  if (show_edges) pangolin::glDrawLines(roll_pitch_vis);
  glLineWidth(1);

  glColor3f(1.0, 0.0, 0.0);
  if (show_edges) pangolin::glDrawLines(rel_edges_vis);

  glLineWidth(3);
  glColor3f(0.0, 0.75, 1.0);
  if (show_full_trajectory && !full_rate_trajectory_vis.empty()) {
    pangolin::glDrawLineStrip(full_rate_trajectory_vis);
  }

  glLineWidth(2);
  glColor3f(1.0, 0.65, 0.0);
  if (show_keyframe_trajectory && !keyframe_trajectory_vis.empty()) {
    pangolin::glDrawLineStrip(keyframe_trajectory_vis);
  }
  glLineWidth(1);

  if (show_keyframe_trajectory) {
    for (const auto& kv : nrf_mapper->getFramePoses()) {
      pangolin::glDrawAxis(kv.second.getPose().matrix(), 0.1);
    }
  }

  pangolin::glDrawAxis(Sophus::SE3d().matrix(), 1.0);
}

void load_data(const std::string& calib_path, const std::string& cache_path,
               bool retain_images) {
  {
    std::ifstream os(calib_path, std::ios::binary);

    if (os.is_open()) {
      cereal::JSONInputArchive archive(os);
      archive(calib);
      std::cout << "Loaded camera with " << calib.intrinsics.size()
                << " cameras" << std::endl;

    } else {
      std::cerr << "could not load camera calibration " << calib_path
                << std::endl;
      std::abort();
    }
  }

  {
    // Load gt.
    {
      std::string p = cache_path + "/gt.cereal";
      std::ifstream is(p, std::ios::binary);

      {
        cereal::BinaryInputArchive archive(is);
        archive(gt_frame_t_ns);
        archive(gt_frame_t_w_i);
      }
      is.close();
      std::cout << "Loaded " << gt_frame_t_ns.size() << " timestamps and "
                << gt_frame_t_w_i.size() << " poses" << std::endl;
    }
  }

  nrf_mapper.reset(new basalt::NfrMapper(calib, vio_config));

  basalt::MargDataLoader mdl;
  tbb::concurrent_bounded_queue<basalt::MargData::Ptr> marg_queue;
  mdl.out_marg_queue = &marg_queue;
  marg_queue.set_capacity(2);

  mdl.start(cache_path, retain_images);

  size_t num_marg_data = 0;
  while (true) {
    basalt::MargData::Ptr data;
    marg_queue.pop(data);
    if (!data) break;

    nrf_mapper->addMargData(data);
    ++num_marg_data;
    data.reset();
  }

  nrf_mapper->printFactorCovarianceStats();
  std::cout << "Loaded " << num_marg_data << " marg data." << std::endl;
}

void loadVioMapperTracks(const std::string& cache_path) {
  const basalt::fs::path root(cache_path);
  const basalt::fs::path track_dir = root / "vio_tracks";
  if (!basalt::fs::is_directory(track_dir)) {
    throw std::runtime_error(
        "config.mapper_backend_mode=vio_pose_graph requires the versioned "
        "vio_tracks sidecar; rerun VIO with track export enabled");
  }

  std::set<int64_t> expected_timestamps;
  for (const auto& entry : basalt::fs::directory_iterator(root)) {
    if (!basalt::fs::is_regular_file(entry.path())) continue;
    const std::string stem = entry.path().stem().string();
    if (!stem.empty() &&
        std::all_of(stem.begin(), stem.end(),
                    [](unsigned char c) { return std::isdigit(c); })) {
      expected_timestamps.emplace(std::stoll(stem));
    }
  }
  if (expected_timestamps.empty()) {
    throw std::runtime_error("marg-data contains no timestamped records");
  }

  size_t loaded_tracks = 0;
  for (const int64_t t_ns : expected_timestamps) {
    const basalt::fs::path path =
        track_dir / (std::to_string(t_ns) + ".cereal");
    const basalt::VioMapperTrackPacket::Ptr packet =
        basalt::loadVioMapperTrackPacket(path.string());
    if (!packet) {
      throw std::runtime_error("missing VIO mapper track sidecar " +
                               path.string());
    }
    if (packet->marginalization_t_ns != t_ns) {
      throw std::runtime_error("VIO mapper track timestamp mismatch in " +
                               path.string());
    }
    loaded_tracks += packet->tracks.size();
    nrf_mapper->addVioMapperTrackPacket(*packet);
  }
  if (loaded_tracks == 0) {
    throw std::runtime_error(
        "VIO mapper track sidecar contains no promoted static tracks");
  }
  std::cout << "Loaded " << expected_timestamps.size()
            << " VIO mapper track packets with " << loaded_tracks << " tracks."
            << std::endl;
}

void loadApriltagCanonicalPoses() {
  if (!vio_config.apriltag_canonical_enabled) return;
  if (apriltag_canonical_tags_path.empty()) {
    throw std::runtime_error(
        "config.apriltag_canonical_enabled requires "
        "--apriltag-canonical-tags");
  }
  std::ifstream stream(apriltag_canonical_tags_path);
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open " + apriltag_canonical_tags_path);
  }
  nlohmann::json document;
  stream >> document;
  if (document.value("format", std::string()) !=
      "basalt_apriltag_canonical_tags_v1") {
    throw std::runtime_error("unsupported canonical AprilTag registry format");
  }
  Eigen::aligned_map<int, Sophus::SE3d> poses;
  const auto& tags = document.at("tags");
  if (!tags.is_array()) {
    throw std::runtime_error("canonical AprilTag tags must be an array");
  }
  for (const auto& tag : tags) {
    const int tag_id = tag.at("id").get<int>();
    if (std::find(vio_config.apriltag_canonical_ids.begin(),
                  vio_config.apriltag_canonical_ids.end(),
                  tag_id) == vio_config.apriltag_canonical_ids.end()) {
      throw std::runtime_error("registry contains an unselected AprilTag ID");
    }
    const auto& values = tag.at("T_w_tag");
    if (!values.is_array() || values.size() != 4) {
      throw std::runtime_error("canonical T_w_tag must be a 4x4 matrix");
    }
    Eigen::Matrix4d matrix;
    for (int row = 0; row < 4; ++row) {
      if (!values[row].is_array() || values[row].size() != 4) {
        throw std::runtime_error("canonical T_w_tag must be a 4x4 matrix");
      }
      for (int col = 0; col < 4; ++col) {
        matrix(row, col) = values[row][col].get<double>();
      }
    }
    if (!matrix.allFinite() ||
        (matrix.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-8) {
      throw std::runtime_error("invalid canonical T_w_tag matrix");
    }
    const Eigen::Matrix3d raw_rotation = matrix.topLeftCorner<3, 3>();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        raw_rotation, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if ((svd.singularValues().array() - 1.0).abs().maxCoeff() > 1e-3) {
      throw std::runtime_error("canonical T_w_tag rotation is not orthonormal");
    }
    Eigen::Matrix3d projected_rotation =
        svd.matrixU() * svd.matrixV().transpose();
    if (projected_rotation.determinant() < 0.0) {
      Eigen::Matrix3d corrected_u = svd.matrixU();
      corrected_u.col(2) *= -1.0;
      projected_rotation = corrected_u * svd.matrixV().transpose();
    }
    const Sophus::SO3d rotation(projected_rotation);
    if (!poses
             .emplace(tag_id,
                      Sophus::SE3d(rotation, matrix.topRightCorner<3, 1>()))
             .second) {
      throw std::runtime_error("duplicate canonical AprilTag ID");
    }
  }
  if (poses.empty()) {
    throw std::runtime_error("canonical AprilTag registry contains no poses");
  }
  nrf_mapper->setApriltagCanonicalPoses(poses);
}

void detect_streaming_images(const std::string& cache_path) {
  nrf_mapper->feature_corners.clear();
  nrf_mapper->feature_matches.clear();
  nrf_mapper->reset_apriltag_detection();

  std::shared_ptr<basalt::ApriltagDetectionCache> apriltag_cache;
  if (!mapper_apriltag_cache_path.empty()) {
    apriltag_cache = std::make_shared<basalt::ApriltagDetectionCache>();
    apriltag_cache->loadCsv(mapper_apriltag_cache_path);
    std::cout << "Mapper loaded AprilTag cache: "
              << apriltag_cache->observationCount() << " detections"
              << std::endl;
  }

  const basalt::fs::path feature_dir =
      basalt::fs::path(cache_path) / "features";
  const bool feature_only = basalt::fs::is_directory(feature_dir);
  const bool use_vio_tracks =
      vio_config.mapper_backend_mode == "vio_pose_graph";
  if (feature_only && vio_config.mapper_apriltag_enabled && !apriltag_cache) {
    throw std::runtime_error(
        "feature-only marg-data requires --apriltag-cache-path when "
        "config.mapper_apriltag_enabled is true");
  }

  std::map<int64_t, basalt::fs::path> visual_paths;
  const basalt::fs::path visual_dir =
      feature_only ? feature_dir : basalt::fs::path(cache_path) / "images";
  if (!basalt::fs::is_directory(visual_dir)) {
    throw std::runtime_error("missing mapper visual directory " +
                             visual_dir.string());
  }
  for (const auto& entry : basalt::fs::directory_iterator(visual_dir)) {
    const std::string stem = entry.path().stem().string();
    if (stem.empty() ||
        !std::all_of(stem.begin(), stem.end(),
                     [](unsigned char c) { return std::isdigit(c); })) {
      continue;
    }
    visual_paths.emplace(std::stoll(stem), entry.path());
  }

  const auto start = std::chrono::high_resolution_clock::now();
  size_t processed = 0;
  for (const auto& [timestamp, path] : visual_paths) {
    int64_t t_ns = 0;
    size_t camera_count = 0;
    if (feature_only) {
      if (use_vio_tracks) {
        t_ns = timestamp;
        camera_count = calib.intrinsics.size();
      } else {
      const basalt::MapperFeatureFrame::Ptr frame =
        basalt::loadMapperFeatureFrame(path.string());
    if (!frame) {
          throw std::runtime_error("failed to open mapper feature " +
                                   path.string());
    }
      t_ns = frame->t_ns;
      camera_count = frame->cameras.size();
      nrf_mapper->add_precomputed_keypoints(*frame);
      }
    } else {
      const basalt::OpticalFlowResult::Ptr result =
          basalt::loadOpticalFlowResult(path.string());
      if (!result || !result->input_images) {
        throw std::runtime_error("failed to open mapper image " +
                                 path.string());
      }
      t_ns = result->t_ns;
      camera_count = result->input_images->img_data.size();
      if (!use_vio_tracks) {
      nrf_mapper->detect_keypoints_for_image(t_ns, result->input_images);
      }
      if (!apriltag_cache) {
        nrf_mapper->detect_apriltags_for_image(t_ns, result->input_images);
      }
    }

    if (apriltag_cache) {
      for (size_t cam_id = 0; cam_id < camera_count; ++cam_id) {
        const auto* detections =
            apriltag_cache->find(t_ns, static_cast<int>(cam_id));
        if (detections) {
          nrf_mapper->add_apriltag_detections(t_ns, cam_id, *detections);
  }
      }
    }
    ++processed;
  }
  nrf_mapper->finalize_apriltag_detection();

  const double elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::high_resolution_clock::now() - start)
                             .count() *
                         1e-6;
  std::cout << "Stream-processed " << processed << " "
            << (feature_only ? "feature" : "image") << " timestamps and "
            << nrf_mapper->feature_corners.size() << " camera frames in "
            << elapsed << "s." << std::endl;
}

void runSegmentedInitialization(size_t core_keyframes,
                                size_t overlap_keyframes) {
  std::vector<int64_t> frame_ids;
  frame_ids.reserve(nrf_mapper->getFramePoses().size());
  for (const auto& [t_ns, unused_pose] : nrf_mapper->getFramePoses()) {
    (void)unused_pose;
    frame_ids.push_back(t_ns);
  }
  if (frame_ids.size() <= core_keyframes) return;

  const auto& global_landmarks = nrf_mapper->lmdb.getLandmarks();
  std::cout << "Segmented mapper initialization: " << frame_ids.size()
            << " keyframes, core " << core_keyframes << ", overlap "
            << overlap_keyframes << std::endl;

  size_t segment_index = 0;
  for (size_t core_begin = 0; core_begin < frame_ids.size();
       core_begin += core_keyframes, ++segment_index) {
    const size_t core_end =
        std::min(frame_ids.size(), core_begin + core_keyframes);
    const size_t expanded_begin =
        core_begin > overlap_keyframes ? core_begin - overlap_keyframes : 0;
    const size_t expanded_end =
        std::min(frame_ids.size(), core_end + overlap_keyframes);

    std::unordered_set<int64_t> active_frames;
    active_frames.reserve(expanded_end - expanded_begin);
    for (size_t i = expanded_begin; i < expanded_end; ++i) {
      active_frames.insert(frame_ids[i]);
    }

    basalt::NfrMapper local_mapper(calib, vio_config);
    for (size_t i = expanded_begin; i < expanded_end; ++i) {
      const int64_t t_ns = frame_ids[i];
      local_mapper.getFramePoses().emplace(
          t_ns, nrf_mapper->getFramePoses().at(t_ns));
    }
    for (const auto& factor : nrf_mapper->roll_pitch_factors) {
      if (active_frames.count(factor.t_ns) != 0) {
        local_mapper.roll_pitch_factors.push_back(factor);
      }
    }
    for (const auto& factor : nrf_mapper->rel_pose_factors) {
      if (active_frames.count(factor.t_i_ns) != 0 &&
          active_frames.count(factor.t_j_ns) != 0) {
        local_mapper.rel_pose_factors.push_back(factor);
      }
    }

    std::set<int> active_tag_ids;
    for (const auto& observation : nrf_mapper->apriltag_observations) {
      if (active_frames.count(observation.t_ns) == 0) continue;
      local_mapper.apriltag_observations.push_back(observation);
      active_tag_ids.insert(observation.tag_id);
    }
    for (int tag_id : active_tag_ids) {
      const auto tag = nrf_mapper->apriltag_states.find(tag_id);
      if (tag != nrf_mapper->apriltag_states.end()) {
        local_mapper.apriltag_states.emplace(*tag);
      }
    }

    size_t local_observations = 0;
    for (const auto& [landmark_id, landmark] : global_landmarks) {
      size_t selected_observations = 0;
      basalt::TimeCamId selected_host;
      for (const auto& [tcid, unused_position] : landmark.obs) {
        (void)unused_position;
        if (active_frames.count(tcid.frame_id) == 0) continue;
        if (selected_observations == 0) selected_host = tcid;
        ++selected_observations;
      }
      if (selected_observations < 2) continue;

      basalt::Keypoint<double> local_landmark = landmark;
      if (active_frames.count(landmark.host_kf_id.frame_id) == 0) {
        Eigen::Vector4d p_old_host =
            basalt::StereographicParam<double>::unproject(landmark.direction);
        p_old_host[3] = landmark.inv_dist;
        const Sophus::SE3d T_w_old_host =
            nrf_mapper->getFramePoses()
                .at(landmark.host_kf_id.frame_id)
                .getPose() *
            calib.T_i_c.at(landmark.host_kf_id.cam_id);
        const Eigen::Vector4d p_w_homogeneous =
            T_w_old_host.matrix() * p_old_host;
        if (!p_w_homogeneous.allFinite() ||
            std::abs(p_w_homogeneous[3]) < 1e-12) {
          continue;
        }

        const Eigen::Vector3d p_w =
            p_w_homogeneous.head<3>() / p_w_homogeneous[3];
        const Sophus::SE3d T_w_new_host =
            nrf_mapper->getFramePoses().at(selected_host.frame_id).getPose() *
            calib.T_i_c.at(selected_host.cam_id);
        const Eigen::Vector3d p_new_host = T_w_new_host.inverse() * p_w;
        const double distance = p_new_host.norm();
        if (!p_new_host.allFinite() || !(distance > 1e-6)) continue;

        Eigen::Vector4d rehosted;
        rehosted.head<3>() = p_new_host / distance;
        rehosted[3] = 1.0 / distance;
        local_landmark.host_kf_id = selected_host;
        local_landmark.direction =
            basalt::StereographicParam<double>::project(rehosted);
        local_landmark.inv_dist = rehosted[3];
      }

      local_mapper.lmdb.addLandmark(landmark_id, local_landmark);
      for (const auto& [tcid, position] : landmark.obs) {
        if (active_frames.count(tcid.frame_id) == 0) continue;
        basalt::KeypointObservation<double> observation;
        observation.kpt_id = static_cast<int>(landmark_id);
        observation.pos = position;
        local_mapper.lmdb.addObservation(tcid, observation);
        ++local_observations;
      }
    }

    std::cout << "  local segment " << segment_index << " frames "
              << (expanded_end - expanded_begin) << " landmarks "
              << local_mapper.lmdb.numLandmarks() << " observations "
              << local_observations << std::endl;

    basalt::MapperOptimizationOptions local_options =
        jointMapperOptimizationOptions();
    if (local_mapper.apriltag_states.count(local_options.fixed_apriltag_id) ==
        0) {
      local_options.fixed_apriltag_id =
          local_mapper.apriltag_states.empty()
              ? -1
              : local_mapper.apriltag_states.begin()->first;
    }
    local_mapper.optimize(5, local_options);
    local_mapper.filterOutliers(3.0, 4);
    local_mapper.optimize(5, local_options);

    std::vector<Sophus::SE3d> alignment_candidates;
    const size_t alignment_stride =
        std::max<size_t>(1, (expanded_end - expanded_begin) / 20);
    for (size_t i = expanded_begin; i < expanded_end; i += alignment_stride) {
      const int64_t t_ns = frame_ids[i];
      alignment_candidates.push_back(
          nrf_mapper->getFramePoses().at(t_ns).getPose() *
          local_mapper.getFramePoses().at(t_ns).getPose().inverse());
    }

    Sophus::SE3d T_global_from_segment = alignment_candidates.front();
    for (int iteration = 0; iteration < 5; ++iteration) {
      Sophus::Vector6d mean_increment = Sophus::Vector6d::Zero();
      for (const auto& candidate : alignment_candidates) {
        mean_increment += (T_global_from_segment.inverse() * candidate).log();
      }
      mean_increment /= static_cast<double>(alignment_candidates.size());
      T_global_from_segment =
          T_global_from_segment * Sophus::SE3d::exp(mean_increment);
      if (mean_increment.lpNorm<Eigen::Infinity>() < 1e-10) break;
    }

    for (size_t i = core_begin; i < core_end; ++i) {
      const int64_t t_ns = frame_ids[i];
      const Sophus::SE3d aligned_pose =
          T_global_from_segment *
          local_mapper.getFramePoses().at(t_ns).getPose();
      nrf_mapper->getFramePoses().at(t_ns) =
          basalt::PoseStateWithLin<double>(t_ns, aligned_pose);
    }
  }
}

basalt::MapperOptimizationOptions jointMapperOptimizationOptions(
    double visual_weight) {
  basalt::MapperOptimizationOptions options;
  options.visual_weight = visual_weight;
  options.prior_weight = vio_config.mapper_prior_weight;
  options.prior_huber_thresh = vio_config.mapper_prior_huber_thresh;
  if (vio_config.mapper_apriltag_enabled &&
      !nrf_mapper->apriltag_states.empty()) {
    options.apriltag_weight = vio_config.mapper_apriltag_joint_weight;
    options.apriltag_huber_thresh_px =
        vio_config.mapper_apriltag_joint_huber_px;
    options.fixed_apriltag_id =
        std::max_element(nrf_mapper->apriltag_states.begin(),
        nrf_mapper->apriltag_states.end(),
        [](const auto& lhs, const auto& rhs) {
          if (lhs.second.frame_count != rhs.second.frame_count)
                             return lhs.second.frame_count <
                                    rhs.second.frame_count;
                           return lhs.second.observation_count <
                                  rhs.second.observation_count;
                         })
            ->first;
  }
  return options;
}

void replaceWithTemporalChainFactors() {
  nrf_mapper->replaceWithTemporalChainFactors();
}

void runGlobalPoseGraphOptimization() {
  if (nrf_mapper->apriltag_states.empty()) return;
  basalt::NfrMapper pose_mapper(calib, vio_config);
  pose_mapper.getFramePoses() = nrf_mapper->getFramePoses();
  pose_mapper.roll_pitch_factors = nrf_mapper->roll_pitch_factors;
  pose_mapper.rel_pose_factors = nrf_mapper->rel_pose_factors;
  pose_mapper.apriltag_observations = nrf_mapper->apriltag_observations;
  pose_mapper.apriltag_states = nrf_mapper->apriltag_states;

  const basalt::MapperOptimizationOptions options =
      jointMapperOptimizationOptions();
  std::cout << "Running pre-match pose/AprilTag bootstrap with fixed tag "
            << options.fixed_apriltag_id << "." << std::endl;
  pose_mapper.optimize(10, options, [&](int iteration) {
    if (apriltag_diagnostics) {
      apriltag_diagnostics->captureMapper("tag_bootstrap", pose_mapper,
                                          iteration);
    }
  });

  nrf_mapper->getFramePoses() = pose_mapper.getFramePoses();
  nrf_mapper->apriltag_states = pose_mapper.apriltag_states;
}

void limitGlobalTrackObservations(size_t max_observations) {
  struct Removal {
    basalt::KeypointId landmark_id;
    std::set<basalt::TimeCamId> observations;
  };
  std::vector<Removal> removals;

  for (const auto& [landmark_id, landmark] : nrf_mapper->lmdb.getLandmarks()) {
    if (landmark.obs.size() <= max_observations) continue;

    std::vector<basalt::TimeCamId> ordered;
    ordered.reserve(landmark.obs.size());
    for (const auto& [tcid, unused_position] : landmark.obs) {
      (void)unused_position;
      ordered.push_back(tcid);
    }

    std::set<basalt::TimeCamId> keep;
    keep.insert(landmark.host_kf_id);
    const size_t sample_count = max_observations > 1 ? max_observations - 1 : 0;
    for (size_t i = 0; i < sample_count && !ordered.empty(); ++i) {
      const size_t index = sample_count == 1
                               ? ordered.size() / 2
                               : i * (ordered.size() - 1) / (sample_count - 1);
      keep.insert(ordered[index]);
    }
    for (const auto& tcid : ordered) {
      if (keep.size() >= max_observations) break;
      keep.insert(tcid);
    }

    Removal removal;
    removal.landmark_id = landmark_id;
    for (const auto& tcid : ordered) {
      if (keep.count(tcid) == 0) removal.observations.insert(tcid);
    }
    if (!removal.observations.empty()) {
      removals.emplace_back(std::move(removal));
    }
  }

  size_t removed_observations = 0;
  for (const auto& removal : removals) {
    removed_observations += removal.observations.size();
    nrf_mapper->lmdb.removeObservations(removal.landmark_id,
                                        removal.observations);
  }
  std::cout << "Global BA observation limiting removed " << removed_observations
            << " redundant observations; " << nrf_mapper->lmdb.numObservations()
            << " remain." << std::endl;
}

void computeEdgeVis() {
  edges_vis.clear();
  for (const auto& kv1 : nrf_mapper->lmdb.getObservations()) {
    for (const auto& kv2 : kv1.second) {
      Eigen::Vector3d p1 = nrf_mapper->getFramePoses()
                               .at(kv1.first.frame_id)
                               .getPose()
                               .translation();
      Eigen::Vector3d p2 = nrf_mapper->getFramePoses()
                               .at(kv2.first.frame_id)
                               .getPose()
                               .translation();

      edges_vis.emplace_back(p1);
      edges_vis.emplace_back(p2);
    }
  }

  roll_pitch_vis.clear();
  for (const auto& v : nrf_mapper->roll_pitch_factors) {
    const Sophus::SE3d& T_w_i =
        nrf_mapper->getFramePoses().at(v.t_ns).getPose();

    Eigen::Vector3d p = T_w_i.translation();
    Eigen::Vector3d d =
        v.R_w_i_meas * T_w_i.so3().inverse() * (-Eigen::Vector3d::UnitZ());

    roll_pitch_vis.emplace_back(p);
    roll_pitch_vis.emplace_back(p + 0.1 * d);
  }

  rel_edges_vis.clear();
  for (const auto& v : nrf_mapper->rel_pose_factors) {
    Eigen::Vector3d p1 =
        nrf_mapper->getFramePoses().at(v.t_i_ns).getPose().translation();
    Eigen::Vector3d p2 =
        nrf_mapper->getFramePoses().at(v.t_j_ns).getPose().translation();

    rel_edges_vis.emplace_back(p1);
    rel_edges_vis.emplace_back(p2);
  }

  keyframe_trajectory_vis.clear();
  keyframe_trajectory_vis.reserve(nrf_mapper->getFramePoses().size());
  for (const auto& kv : nrf_mapper->getFramePoses()) {
    keyframe_trajectory_vis.emplace_back(kv.second.getPose().translation());
  }
}

void optimize() {
  invalidateFullRateTrajectory();
  nrf_mapper->optimize(num_opt_iter);
  nrf_mapper->get_current_points(mapper_points, mapper_point_ids);

  computeEdgeVis();
}

void optimizeWithDiagnostics(const std::string& stage,
    const basalt::MapperOptimizationOptions& options) {
  invalidateFullRateTrajectory();
  nrf_mapper->optimize(num_opt_iter, options, [&](int iteration) {
    if (apriltag_diagnostics) {
      apriltag_diagnostics->captureMapper(stage, *nrf_mapper, iteration);
    }
  });
  captureApriltagDiagnostics(stage + "_final");
  nrf_mapper->get_current_points(mapper_points, mapper_point_ids);
  computeEdgeVis();
}

void optimizeWithDiagnostics(const std::string& stage) {
  optimizeWithDiagnostics(stage, jointMapperOptimizationOptions());
}

double alignButton() {
  Eigen::aligned_vector<Eigen::Vector3d> filter_t_w_i;
  std::vector<int64_t> filter_t_ns;

  for (const auto& kv : nrf_mapper->getFramePoses()) {
    filter_t_ns.emplace_back(kv.first);
    filter_t_w_i.emplace_back(kv.second.getPose().translation());
  }

  return basalt::alignSVD(filter_t_ns, filter_t_w_i, gt_frame_t_ns,
                          gt_frame_t_w_i);
}

void detect() {
  nrf_mapper->feature_corners.clear();
  nrf_mapper->feature_matches.clear();
  nrf_mapper->detect_keypoints();
  nrf_mapper->detect_apriltags();
}

void match() {
  nrf_mapper->feature_matches.clear();

  if (vio_config.optical_flow_rig_mode == "no_overlap_multicam") {
    std::cout << "Skipping same-timestamp stereo matching for "
              << vio_config.optical_flow_rig_mode << std::endl;
  } else {
    nrf_mapper->match_stereo();
  }

  nrf_mapper->match_all();
}

void tracks() {
  nrf_mapper->build_tracks();
  nrf_mapper->setup_opt();
  nrf_mapper->get_current_points(mapper_points, mapper_point_ids);
  //  nrf_mapper->get_current_points_with_color(mapper_points,
  //  mapper_points_color,
  //                                            mapper_point_ids);
  computeEdgeVis();
}

void filter() {
  nrf_mapper->filterOutliers(outlier_threshold, 4);
  nrf_mapper->get_current_points(mapper_points, mapper_point_ids);
}

void saveTrajectoryButton() {
  if (tum_rgbd_fmt) {
    std::ofstream os("keyframeTrajectory.txt");

    os << "# timestamp tx ty tz qx qy qz qw" << std::endl;

    for (const auto& kv : nrf_mapper->getFramePoses()) {
      const Sophus::SE3d pose = kv.second.getPose();
      os << std::scientific << std::setprecision(18) << kv.first * 1e-9 << " "
         << pose.translation().x() << " " << pose.translation().y() << " "
         << pose.translation().z() << " " << pose.unit_quaternion().x() << " "
         << pose.unit_quaternion().y() << " " << pose.unit_quaternion().z()
         << " " << pose.unit_quaternion().w() << std::endl;
    }

    os.close();

    std::cout << "Saved trajectory in TUM RGB-D Dataset format in "
                 "keyframeTrajectory.txt"
              << std::endl;
  } else {
    std::ofstream os("keyframeTrajectory.csv");

    os << "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w "
          "[],q_RS_x [],q_RS_y [],q_RS_z []"
       << std::endl;

    for (const auto& kv : nrf_mapper->getFramePoses()) {
      const Sophus::SE3d pose = kv.second.getPose();
      os << std::scientific << std::setprecision(18) << kv.first << ","
         << pose.translation().x() << "," << pose.translation().y() << ","
         << pose.translation().z() << "," << pose.unit_quaternion().w() << ","
         << pose.unit_quaternion().x() << "," << pose.unit_quaternion().y()
         << "," << pose.unit_quaternion().z() << std::endl;
    }

    os.close();

    std::cout
        << "Saved trajectory in Euroc Dataset format in keyframeTrajectory.csv"
        << std::endl;
  }

  if (full_rate_trajectory.empty()) {
    std::cerr << "Full-rate trajectory is unavailable; run "
                 "recover_full_trajectory first."
              << std::endl;
    return;
  }

  try {
    saveFullRateTrajectory(tum_rgbd_fmt);
  } catch (const std::exception& e) {
    std::cerr << "Failed to save full-rate mapper trajectory: " << e.what()
              << std::endl;
  }
}
