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
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include <fmt/format.h>

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <sophus/se3.hpp>

#include <tbb/concurrent_unordered_map.h>
#include <tbb/global_control.h>

#include <pangolin/display/default_font.h>
#include <pangolin/display/image_view.h>
#include <pangolin/gl/gldraw.h>
#include <pangolin/image/image.h>
#include <pangolin/image/image_io.h>
#include <pangolin/image/typed_image.h>
#include <pangolin/pangolin.h>

#include <CLI/CLI.hpp>

#include <opencv2/imgcodecs.hpp>

#include <basalt/io/dataset_io.h>
#include <basalt/io/dataset_io_x3.h>
#include <basalt/io/marg_data_io.h>
#include <basalt/spline/se3_spline.h>
#include <basalt/vi_estimator/vio_estimator.h>
#include <basalt/calibration/calibration.hpp>
#include <basalt/camera/double_sphere_camera.hpp>

#include <basalt/serialization/headers_serialization.h>

#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/system_utils.h>
#include <basalt/utils/vis_utils.h>
#include <basalt/utils/format.hpp>
#include <basalt/utils/time_utils.hpp>

// enable the "..."_format(...) string literal
using namespace basalt::literals;

// GUI functions
void draw_image_overlay(pangolin::View& v, size_t cam_id);
void draw_scene(pangolin::View& view);
void load_data(const std::string& calib_path);
bool next_step();
bool prev_step();
void draw_plots();
void drain_vio_plot_queue();
basalt::VioVisualizationData::Ptr get_vis_data_snapshot(int64_t t_ns);
void update_latest_gui_images(const basalt::VioVisualizationData::Ptr& data);
std::vector<basalt::ImageData> get_latest_gui_images(int64_t t_ns);
basalt::ManagedImage<uint16_t>::Ptr make_gui_gray_image(size_t cam_id);
void set_gui_image(const std::shared_ptr<pangolin::ImageView>& image_view,
                   const basalt::ImageData& img_data);
basalt::VioVisualizationData::Ptr make_lightweight_vis_data(
    const basalt::VioVisualizationData::Ptr& data);
void store_vis_data_snapshot(const basalt::VioVisualizationData::Ptr& data);
void select_single_camera_calibration(size_t cam_id);
std::vector<std::string> parseX3McapCameraOrder(const std::string& value);
bool configureX3McapFeatureMasks(const std::string& config_path,
                                 const std::string& sensor_group,
    const std::vector<std::string>& camera_order);
void validate_two_camera_calibration_for_x3_mcap();
std::vector<basalt::X3DoubleSphere> getCalibrationDsCameras();
std::vector<int> detectX3JpegPhysicalCams(const std::string& dataset_path);
std::vector<basalt::X3DoubleSphere> getConfigDsCamerasForPhysicalCams(
    const std::vector<int>& physical_cam_indices);
void applyConfigDsCalibrationOverride(
    const std::vector<basalt::X3DoubleSphere>& ds_cameras);
void alignButton();
void alignDeviceButton();
void saveTrajectoryButton();
void saveTumGroundtruth();
void writeTumTrajectoryPose(std::ostream& os, int64_t t_ns,
                            const Sophus::SE3d& pose);

namespace {

basalt::fs::path run_output_dir(".");

std::string timestampString() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
#if defined(_WIN32)
  localtime_s(&tm, &now);
#else
  localtime_r(&now, &tm);
#endif

  std::ostringstream os;
  os << std::put_time(&tm, "%Y%m%d-%H%M%S");
  return os.str();
}

basalt::fs::path createRunOutputDir(const std::string& output_path) {
  const basalt::fs::path base_dir = output_path.empty()
                                        ? basalt::fs::path(".")
                                        : basalt::fs::path(output_path);
  basalt::fs::create_directories(base_dir);

  const std::string base_name = "basalt_vio-" + timestampString();
  for (int suffix = 0; suffix < 1000; ++suffix) {
    const std::string dir_name =
        suffix == 0 ? base_name : fmt::format("{}-{:02d}", base_name, suffix);
    basalt::fs::path candidate = base_dir / dir_name;
    if (basalt::fs::create_directory(candidate)) return candidate;
  }

  throw std::runtime_error(
      "Unable to create a unique basalt_vio output directory");
}

basalt::fs::path pathInRunOutputDir(const std::string& filename) {
  return run_output_dir / filename;
}

basalt::fs::path resolveOutputPath(const std::string& path) {
  basalt::fs::path p(path);
  if (p.is_absolute()) return p;
  return run_output_dir / p;
}

void createParentDirectory(const basalt::fs::path& path) {
  const basalt::fs::path parent = path.parent_path();
  if (!parent.empty()) basalt::fs::create_directories(parent);
}

size_t saveFullRateImageTimestamps(const basalt::fs::path& path,
                                   const std::vector<int64_t>& timestamps,
                                   int64_t first_t_ns, int64_t last_t_ns,
                                   const std::string& sensor_group,
                                   const std::string& camera_order) {
  if (timestamps.empty()) {
    throw std::runtime_error(
        "X3 MCAP dataset did not provide full-rate image timestamps");
  }
  const auto begin = std::lower_bound(timestamps.begin(), timestamps.end(),
                                      first_t_ns);
  const auto end = std::upper_bound(begin, timestamps.end(), last_t_ns);
  if (begin == end) {
    throw std::runtime_error(
        "X3 MCAP processing range contains no full-rate image timestamps");
  }
  std::ofstream stream(path);
  if (!stream.is_open()) {
    throw std::runtime_error("Unable to write image timestamps: " +
                             path.string());
  }
  stream << "# format: basalt_image_timestamps_v1\n"
         << "# unit: ns\n"
         << "# scope: x3_mcap_strict_stereo_common_raw_frames\n"
         << "# sensor_group: " << sensor_group << "\n"
         << "# camera_order: " << camera_order << "\n"
         << "# selected_start_t_ns: " << first_t_ns << "\n"
         << "# selected_last_t_ns: " << last_t_ns << "\n";
  for (auto it = begin; it != end; ++it) stream << *it << '\n';
  if (!stream) {
    throw std::runtime_error("Failed to write image timestamps: " +
                             path.string());
  }
  return static_cast<size_t>(std::distance(begin, end));
}

bool isApriltagCamAllowed(const std::vector<int>& allowed_cams, int cam_id) {
  return allowed_cams.empty() ||
         std::find(allowed_cams.begin(), allowed_cams.end(), cam_id) !=
             allowed_cams.end();
}

double apriltagObservedPerimeter(
    const std::array<Eigen::Vector2d, 4>& corners) {
  double perimeter = 0.0;
  for (int i = 0; i < 4; ++i) {
    perimeter += (corners[(i + 1) % 4] - corners[i]).norm();
  }
  return perimeter;
}

bool isInsideImage(const Eigen::Vector2d& uv,
                   const Eigen::Vector2i& resolution) {
  constexpr double kEps = 1e-6;
  return uv.allFinite() && resolution.x() > 0 && resolution.y() > 0 &&
         uv.x() >= -kEps && uv.y() >= -kEps &&
         uv.x() <= static_cast<double>(resolution.x() - 1) + kEps &&
         uv.y() <= static_cast<double>(resolution.y() - 1) + kEps;
}

bool remapApriltagDetectionToActiveCamera(
    const basalt::ApriltagDetection& input,
    const basalt::GenericCamera<double>& source_camera,
    const basalt::GenericCamera<double>& target_camera,
    const Eigen::Vector2i& target_resolution,
    basalt::ApriltagDetection& output) {
  output = input;
  for (int i = 0; i < 4; ++i) {
    Eigen::Vector4d ray_source;
    if (!source_camera.unproject(input.corners[i], ray_source)) return false;

    Eigen::Vector2d uv_target;
    if (!target_camera.project(ray_source, uv_target)) return false;
    if (!isInsideImage(uv_target, target_resolution)) return false;
    output.corners[i] = uv_target;
  }

  output.observed_perimeter = apriltagObservedPerimeter(output.corners);
  return true;
}

void prepareApriltagCacheForVio(
    basalt::VioConfig& config, bool remap_raw_cache_to_active_calib,
    const Eigen::aligned_vector<basalt::GenericCamera<double>>&
        source_intrinsics,
    const basalt::Calibration<double>& active_calib) {
  if (!config.vio_init_apriltag_enabled ||
      config.vio_init_apriltag_cache_path.empty()) {
    return;
  }

  const bool has_cam_filter = !config.vio_init_apriltag_allowed_cams.empty();
  if (!has_cam_filter && !remap_raw_cache_to_active_calib) return;

  if (remap_raw_cache_to_active_calib &&
      (source_intrinsics.size() != active_calib.intrinsics.size() ||
       active_calib.intrinsics.size() != active_calib.resolution.size())) {
    std::cerr << "AprilTag cache remap requires matching source intrinsics, "
              << "active intrinsics, and active resolutions; got "
              << source_intrinsics.size() << " source intrinsics, "
              << active_calib.intrinsics.size() << " active intrinsics, and "
              << active_calib.resolution.size() << " resolutions" << std::endl;
    std::abort();
  }

  basalt::ApriltagDetectionCache input_cache;
  input_cache.loadCsv(config.vio_init_apriltag_cache_path);

  basalt::ApriltagDetectionCache output_cache;
  output_cache.setMetadata(input_cache.metadata());
  if (input_cache.hasProcessedTimestampNs()) {
    output_cache.setProcessedTimestampNs(input_cache.processedTimestampNs());
  }

  size_t kept = 0;
  size_t skipped_by_cam = 0;
  size_t dropped_by_remap = 0;
  for (const auto& kv : input_cache.frameCameraDetections()) {
    const int cam_id = kv.first.cam_id;
    if (!isApriltagCamAllowed(config.vio_init_apriltag_allowed_cams, cam_id)) {
      skipped_by_cam += kv.second.size();
      continue;
    }

    if (remap_raw_cache_to_active_calib &&
        (cam_id < 0 ||
         static_cast<size_t>(cam_id) >= source_intrinsics.size())) {
      dropped_by_remap += kv.second.size();
      continue;
    }

    for (const basalt::ApriltagDetection& detection : kv.second) {
      basalt::ApriltagDetection prepared_detection = detection;
      if (remap_raw_cache_to_active_calib) {
        if (!remapApriltagDetectionToActiveCamera(
                detection, source_intrinsics[static_cast<size_t>(cam_id)],
                active_calib.intrinsics[static_cast<size_t>(cam_id)],
                active_calib.resolution[static_cast<size_t>(cam_id)],
                prepared_detection)) {
          ++dropped_by_remap;
          continue;
        }
      }

      output_cache.add(kv.first.t_ns, cam_id, prepared_detection);
      ++kept;
    }
  }

  const basalt::fs::path prepared_path =
      pathInRunOutputDir("apriltag_detections_vio.csv");
  output_cache.writeCsv(prepared_path.string());
  std::cout << "Prepared AprilTag detection cache for VIO: source="
            << config.vio_init_apriltag_cache_path
            << " output=" << prepared_path.string() << " kept=" << kept
            << " skipped_by_cam=" << skipped_by_cam
            << " dropped_by_remap=" << dropped_by_remap
            << " remap=" << (remap_raw_cache_to_active_calib ? "true" : "false")
            << std::endl;
  config.vio_init_apriltag_cache_path = prepared_path.string();
}

class SpdlogStreamBuf : public std::streambuf {
 public:
  SpdlogStreamBuf(std::shared_ptr<spdlog::logger> logger,
                  spdlog::level::level_enum level)
      : logger_(std::move(logger)), level_(level) {}

  ~SpdlogStreamBuf() override { flushLine(); }

 protected:
  int overflow(int ch) override {
    if (ch == traits_type::eof()) return traits_type::not_eof(ch);

    if (ch == '\n') {
      flushLine();
    } else {
      line_.push_back(static_cast<char>(ch));
    }
    return ch;
  }

  int sync() override {
    flushLine();
    return 0;
  }

 private:
  void flushLine() {
    if (line_.empty()) return;
    logger_->log(level_, "{}", line_);
    line_.clear();
  }

  std::shared_ptr<spdlog::logger> logger_;
  spdlog::level::level_enum level_;
  std::string line_;
};

class ScopedSpdlogStreams {
 public:
  ScopedSpdlogStreams(std::shared_ptr<spdlog::logger> stdout_logger,
                      std::shared_ptr<spdlog::logger> stderr_logger)
      : cout_buf_(std::move(stdout_logger), spdlog::level::info),
        cerr_buf_(std::move(stderr_logger), spdlog::level::err),
        old_cout_buf_(std::cout.rdbuf(&cout_buf_)),
        old_cerr_buf_(std::cerr.rdbuf(&cerr_buf_)) {}

  ~ScopedSpdlogStreams() {
    cout_buf_.pubsync();
    cerr_buf_.pubsync();
    std::cout.rdbuf(old_cout_buf_);
    std::cerr.rdbuf(old_cerr_buf_);
    spdlog::shutdown();
  }

 private:
  SpdlogStreamBuf cout_buf_;
  SpdlogStreamBuf cerr_buf_;
  std::streambuf* old_cout_buf_;
  std::streambuf* old_cerr_buf_;
};

std::unique_ptr<ScopedSpdlogStreams> initLogging(
    const basalt::fs::path& output_dir) {
  const basalt::fs::path log_path = output_dir / "basalt_vio.log";

  auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(
      log_path.string(), true);
  file_sink->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%l] %v");

  auto stdout_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  stdout_sink->set_pattern("%v");

  auto stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
  stderr_sink->set_pattern("%v");

  auto stdout_logger = std::make_shared<spdlog::logger>(
      "basalt_vio_stdout", spdlog::sinks_init_list{stdout_sink, file_sink});
  auto stderr_logger = std::make_shared<spdlog::logger>(
      "basalt_vio_stderr", spdlog::sinks_init_list{stderr_sink, file_sink});

  stdout_logger->set_level(spdlog::level::info);
  stderr_logger->set_level(spdlog::level::err);
  stdout_logger->flush_on(spdlog::level::info);
  stderr_logger->flush_on(spdlog::level::err);

  spdlog::register_logger(stdout_logger);
  spdlog::register_logger(stderr_logger);

  return std::make_unique<ScopedSpdlogStreams>(stdout_logger, stderr_logger);
}

}  // namespace

// Pangolin variables
constexpr int UI_WIDTH = 200;

using Button = pangolin::Var<std::function<void(void)>>;

pangolin::DataLog imu_data_log, vio_data_log, error_data_log;
pangolin::Plotter* plotter;

pangolin::Var<int> show_frame("ui.show_frame", 0, 0, 1500);

pangolin::Var<bool> show_flow("ui.show_flow", false, true);
pangolin::Var<bool> show_obs("ui.show_obs", true, true);
pangolin::Var<bool> show_apriltag_overlay("ui.show_apriltag_overlay", true,
                                          true);
pangolin::Var<bool> show_ids("ui.show_ids", false, true);

pangolin::Var<bool> show_est_pos("ui.show_est_pos", true, true);
pangolin::Var<bool> show_est_vel("ui.show_est_vel", false, true);
pangolin::Var<bool> show_est_bg("ui.show_est_bg", false, true);
pangolin::Var<bool> show_est_ba("ui.show_est_ba", false, true);

pangolin::Var<bool> show_gt("ui.show_gt", true, true);

Button next_step_btn("ui.next_step", &next_step);
Button prev_step_btn("ui.prev_step", &prev_step);

pangolin::Var<bool> continue_btn("ui.continue", false, true);
pangolin::Var<bool> continue_fast("ui.continue_fast", true, true);

Button align_se3_btn("ui.align_se3", &alignButton);

pangolin::Var<bool> euroc_fmt("ui.euroc_fmt", true, true);
pangolin::Var<bool> tum_rgbd_fmt("ui.tum_rgbd_fmt", false, true);
pangolin::Var<bool> kitti_fmt("ui.kitti_fmt", false, true);
pangolin::Var<bool> save_groundtruth("ui.save_groundtruth", false, true);
Button save_traj_btn("ui.save_traj", &saveTrajectoryButton);

pangolin::Var<bool> follow("ui.follow", true, true);

// pangolin::Var<bool> record("ui.record", false, false, true);

pangolin::OpenGlRenderState camera;

// Visualization variables
tbb::concurrent_unordered_map<int64_t, basalt::VioVisualizationData::Ptr>
    vis_map;
std::deque<int64_t> vis_history_order;
std::mutex vis_map_mutex;
size_t gui_vis_history = 300;
std::mutex latest_gui_images_mutex;
int64_t latest_gui_images_t_ns = 0;
std::vector<basalt::ImageData> latest_gui_images;

tbb::concurrent_bounded_queue<basalt::VioVisualizationData::Ptr> out_vis_queue;
tbb::concurrent_bounded_queue<basalt::PoseVelBiasState<double>::Ptr>
    out_state_queue;
tbb::concurrent_bounded_queue<basalt::VioFinalizedPoseData::Ptr>
    out_finalized_pose_queue;

std::vector<int64_t> vio_t_ns;
Eigen::aligned_vector<Eigen::Vector3d> vio_t_w_i;
Eigen::aligned_vector<Sophus::SE3d> vio_T_w_i;

std::vector<int64_t> gt_t_ns;
Eigen::aligned_vector<Eigen::Vector3d> gt_t_w_i;

std::string marg_data_path;
size_t last_frame_processed = 0;

tbb::concurrent_unordered_map<int64_t, int, std::hash<int64_t>> timestamp_to_id;

std::mutex m;
std::condition_variable input_cv;
bool step_by_step = false;
size_t start_frame = 0;
size_t max_frames = 0;
double max_duration_s = 0.0;
basalt::TimestampRange processing_range;
std::mutex vio_state_mutex;
tbb::concurrent_bounded_queue<std::vector<float>> vio_plot_queue;

std::atomic<bool> terminate = false;

// VIO variables
basalt::Calibration<double> calib;

basalt::VioDatasetPtr vio_dataset;
basalt::VioConfig vio_config;
basalt::OpticalFlowBase::Ptr opt_flow_ptr;
basalt::VioEstimatorBase::Ptr vio;

struct FeatureMaskOverlayRun {
  float x0;
  float x1;
  float y0;
  float y1;
};

std::vector<std::vector<FeatureMaskOverlayRun>> feature_mask_overlay_runs;

double estimateImuUpdateRateHz(const basalt::VioDatasetPtr& dataset) {
  const auto& gyro_data = dataset->get_gyro_data();
  if (gyro_data.size() < 2) return 0.0;

  std::vector<int64_t> dt_ns;
  dt_ns.reserve(gyro_data.size() - 1);
  for (size_t i = 1; i < gyro_data.size(); ++i) {
    const int64_t dt =
        gyro_data[i].timestamp_ns - gyro_data[i - 1].timestamp_ns;
    if (dt > 0) dt_ns.emplace_back(dt);
  }
  if (dt_ns.empty()) return 0.0;

  const size_t mid = dt_ns.size() / 2;
  std::nth_element(dt_ns.begin(), dt_ns.begin() + mid, dt_ns.end());
  return 1e9 / static_cast<double>(dt_ns[mid]);
}

void logX3CalibrationSanity() {
  std::cout << "X3IO: calibration cameras=" << calib.intrinsics.size();
  for (size_t i = 0; i < calib.resolution.size(); ++i) {
    std::cout << " cam" << i << "_resolution=" << calib.resolution[i].x() << "x"
              << calib.resolution[i].y();
  }
  std::cout << std::endl;

  const double rad_to_deg = 180.0 / std::acos(-1.0);
  for (size_t i = 0; i < calib.T_i_c.size(); ++i) {
    const Sophus::SE3d& T_i_c = calib.T_i_c[i];
    const Eigen::Quaterniond q_i_c(T_i_c.so3().matrix());
    std::cout << "X3IO: calibration T_imu_cam" << i
              << " translation_imu=" << T_i_c.translation().transpose()
              << " q_xyzw=" << q_i_c.x() << " " << q_i_c.y() << " " << q_i_c.z()
              << " " << q_i_c.w() << " rot_deg_from_identity="
              << T_i_c.so3().log().norm() * rad_to_deg << std::endl;
  }

  if (!calib.T_i_c.empty() && calib.T_i_c[0].translation().norm() < 1e-9) {
    std::cout << "X3IO: calibration cam0_anchor_as_imu_origin=true "
              << "(T_imu_cam0 translation is zero; real IMU lever arm is not "
                 "represented)"
              << std::endl;
  }

  if (calib.T_i_c.size() >= 2) {
    const Sophus::SE3d T_cam0_cam1 = calib.T_i_c[0].inverse() * calib.T_i_c[1];
    const Sophus::SE3d T_cam1_cam0 = calib.T_i_c[1].inverse() * calib.T_i_c[0];
    const double baseline_m = T_cam0_cam1.translation().norm();
    const double rotation_deg = T_cam0_cam1.so3().log().norm() * rad_to_deg;
    std::cout << "X3IO: calibration T_cam0_cam1 baseline=" << baseline_m
              << " m relative_rotation=" << rotation_deg << " deg"
              << " translation_cam0=" << T_cam0_cam1.translation().transpose()
              << std::endl;
    std::cout << "X3IO: calibration T_cam1_cam0 baseline="
              << T_cam1_cam0.translation().norm() << " m relative_rotation="
              << T_cam1_cam0.so3().log().norm() * rad_to_deg << " deg"
              << " translation_cam1=" << T_cam1_cam0.translation().transpose()
              << std::endl;
  }
}

// Feed functions
bool integrateGyroRotation(int64_t start_t_ns, int64_t end_t_ns,
                           Sophus::SO3d& R_i0_i1) {
  if (!vio_dataset || end_t_ns <= start_t_ns) return false;
  const auto& gyro = vio_dataset->get_gyro_data();
  if (gyro.size() < 2 || start_t_ns < gyro.front().timestamp_ns ||
      end_t_ns > gyro.back().timestamp_ns) {
    return false;
  }

  auto interpolate = [&](int64_t t_ns, Eigen::Vector3d& value) {
    auto upper =
        std::lower_bound(gyro.begin(), gyro.end(), t_ns,
                         [](const basalt::GyroData& sample, int64_t t) {
                           return sample.timestamp_ns < t;
                         });
    if (upper == gyro.begin()) {
      value = upper->data;
      return true;
    }
    if (upper == gyro.end()) return false;
    if (upper->timestamp_ns == t_ns) {
      value = upper->data;
      return true;
    }
    const auto lower = std::prev(upper);
    const double alpha =
        static_cast<double>(t_ns - lower->timestamp_ns) /
        static_cast<double>(upper->timestamp_ns - lower->timestamp_ns);
    value = (1.0 - alpha) * lower->data + alpha * upper->data;
    return true;
  };

  Eigen::Vector3d omega0;
  if (!interpolate(start_t_ns, omega0)) return false;
  int64_t segment_start = start_t_ns;
  R_i0_i1 = Sophus::SO3d();
  auto sample = std::upper_bound(gyro.begin(), gyro.end(), start_t_ns,
                                 [](int64_t t, const basalt::GyroData& value) {
                                   return t < value.timestamp_ns;
                                 });
  while (segment_start < end_t_ns) {
    const int64_t segment_end = sample == gyro.end()
                                    ? end_t_ns
                                    : std::min(end_t_ns, sample->timestamp_ns);
    Eigen::Vector3d omega1;
    if (!interpolate(segment_end, omega1)) return false;
    const double dt = static_cast<double>(segment_end - segment_start) * 1e-9;
    if (!(dt >= 0.0) || dt > 0.01) return false;
    R_i0_i1 *= Sophus::SO3d::exp(0.5 * (omega0 + omega1) * dt);
    segment_start = segment_end;
    omega0 = omega1;
    if (sample != gyro.end() && sample->timestamp_ns <= segment_end) ++sample;
  }
  return R_i0_i1.matrix().array().isFinite().all();
}
void feed_images() {
  std::cout << "Started input_data thread " << std::endl;

  for (size_t i = processing_range.begin_index;
       i < processing_range.end_index; i++) {
    if (vio->finished || terminate) break;

    if (step_by_step) {
      std::unique_lock<std::mutex> lk(m);
      input_cv.wait(lk,
                    [&]() { return !step_by_step || show_frame >= int(i); });
    }

    basalt::OpticalFlowInput::Ptr data(new basalt::OpticalFlowInput);

    data->t_ns = vio_dataset->get_image_timestamps()[i];
    data->img_data = vio_dataset->get_image_data(data->t_ns);

    if (vio_config.optical_flow_imu_prediction && i > start_frame) {
      const int64_t previous_t_ns =
          vio_dataset->get_image_timestamps()[i - 1] + calib.cam_time_offset_ns;
      const int64_t current_t_ns = data->t_ns + calib.cam_time_offset_ns;
      Sophus::SO3d R_i_previous_i_current;
      if (integrateGyroRotation(previous_t_ns, current_t_ns,
                                R_i_previous_i_current)) {
        data->rotation_prediction.reserve(calib.T_i_c.size());
        for (const Sophus::SE3d& T_i_c : calib.T_i_c) {
          data->rotation_prediction.emplace_back(
              T_i_c.so3().inverse() * R_i_previous_i_current.inverse() *
              T_i_c.so3());
        }
      }
    }

    timestamp_to_id[data->t_ns] = i;

    opt_flow_ptr->input_queue.push(data);
  }

  // Indicate the end of the sequence
  opt_flow_ptr->input_queue.push(nullptr);

  std::cout << "Finished input_data thread " << std::endl;
}

void feed_imu() {
  const int64_t first_image_t_ns =
      vio_dataset->get_image_timestamps()[start_frame];
  int64_t last_required_imu_t_ns = processing_range.last_t_ns;
  if (calib.cam_time_offset_ns > 0 &&
      last_required_imu_t_ns >
          std::numeric_limits<int64_t>::max() - calib.cam_time_offset_ns) {
    last_required_imu_t_ns = std::numeric_limits<int64_t>::max();
  } else if (calib.cam_time_offset_ns < 0 &&
             last_required_imu_t_ns <
                 std::numeric_limits<int64_t>::min() -
                     calib.cam_time_offset_ns) {
    last_required_imu_t_ns = std::numeric_limits<int64_t>::min();
  } else {
    last_required_imu_t_ns += calib.cam_time_offset_ns;
  }

  for (size_t i = 0; i < vio_dataset->get_gyro_data().size(); i++) {
    if (vio->finished || terminate) {
      break;
    }
    if (vio_dataset->get_gyro_data()[i].timestamp_ns < first_image_t_ns) {
      continue;
    }

    basalt::ImuData<double>::Ptr data(new basalt::ImuData<double>);
    data->t_ns = vio_dataset->get_gyro_data()[i].timestamp_ns;

    data->accel = vio_dataset->get_accel_data()[i].data;
    data->gyro = vio_dataset->get_gyro_data()[i].data;

    vio->imu_data_queue.push(data);
    if (data->t_ns >= last_required_imu_t_ns) break;
  }
  vio->imu_data_queue.push(nullptr);
}

int main(int argc, char** argv) {
  bool show_gui = true;
  bool print_queue = false;
  std::string cam_calib_path;
  std::string dataset_path;
  std::string dataset_type;
  std::string config_path;
  std::string apriltag_cache_path;
  std::string apriltag_size_manifest_path;
  std::string output_path = ".";
  std::string result_path;
  std::string trajectory_fmt;
  bool trajectory_groundtruth = false;
  std::string marg_image_format = "raw";
  int marg_jpeg_quality = 95;
  int num_threads = 0;
  bool use_imu = true;
  bool use_double = false;
  size_t gui_vis_history_arg = gui_vis_history;
  int x3_cam_index = 0;
  double x3_resize_ratio = 0.25;
  int x3_downsample = 1;
  std::string x3_mcap_sensor_group;
  std::string x3_mcap_camera_order = "front,back";
  double x3_mcap_resize_ratio = 0.375;
  std::string x3_mcap_cache_dir;
  std::string x3_time_reference = "exposure_center";
  int64_t x3_cam_time_offset_ns = 0;
  bool x3_remap = false;
  std::string x3_remap_model = "none";
  bool x3_jpeg_cache_remap = false;
  Eigen::aligned_vector<basalt::GenericCamera<double>>
      x3_jpeg_cache_source_intrinsics;
  int x3_ds_width = 1280;
  int x3_ds_height = 1280;
  std::string x3_ds_mode = "ucm_like";
  double x3_ds_xi = 0.0;
  double x3_ds_alpha = 0.001;
  double x3_ds_min_f = 120.0;
  double x3_ds_max_f = 1800.0;
  int x3_ds_valid_margin_px = 12;
  double x3_ds_min_valid_fraction = 0.999;
  double x3_ds_safety_scale = 1.02;

  CLI::App app{"App description"};

  app.add_option("--show-gui", show_gui, "Show GUI");
  app.add_option("--cam-calib", cam_calib_path,
                 "Camera calibration. Optional for x3_mcap, which can generate "
                 "it from CameraInfo and /tf_static.");

  app.add_option("--dataset-path", dataset_path, "Path to dataset.")
      ->required();

  app.add_option("--dataset-type", dataset_type,
                 "Dataset type <euroc, bag, x3, x3_jpeg, x3_mcap>.")
      ->required();

  app.add_option("--marg-data", marg_data_path,
                 "Path to folder where marginalization data will be stored.");
  app.add_option("--marg-image-format", marg_image_format,
                 "Marginalization visual format: raw, jpeg, or features.");
  app.add_option("--marg-jpeg-quality", marg_jpeg_quality,
                 "JPEG quality in [1, 100] for compressed marg-data images.");

  app.add_option("--print-queue", print_queue, "Print queue.");
  app.add_option("--config-path", config_path, "Path to config file.");
  app.add_option("--apriltag-cache-path", apriltag_cache_path,
                 "Optional AprilTag detection CSV override; by default it is "
                 "derived from the dataset path and image layout.");
  app.add_option("--apriltag-size-manifest", apriltag_size_manifest_path,
                 "Optional per-ID AprilTag physical-size JSON.");
  app.add_option("--output-path", output_path,
                 "Base output directory for this run. A timestamped "
                 "basalt_vio-* directory will be created inside it.");
  app.add_option("--result-path", result_path,
                 "Path to result file where the system will write RMSE ATE.");
  app.add_option("--num-threads", num_threads, "Number of threads.");
  app.add_option("--step-by-step", step_by_step, "Path to config file.");
  app.add_option("--save-trajectory", trajectory_fmt,
                 "Save trajectory. Supported formats <tum, euroc, kitti>");
  app.add_option("--save-groundtruth", trajectory_groundtruth,
                 "In addition to trajectory, save also ground turth");
  app.add_option("--use-imu", use_imu, "Use IMU.");
  app.add_option("--use-double", use_double, "Use double not float.");
  app.add_option("--gui-vis-history", gui_vis_history_arg,
                 "Number of recent GUI visualization snapshots to keep. 0 "
                 "keeps all snapshots.");
  app.add_option("--start-frame", start_frame,
                 "First dataset image frame index to process");
  app.add_option("--max-frames", max_frames,
                 "Limit number of frames to process after --start-frame (0 "
                 "means unlimited)");
  app.add_option("--max-duration-s", max_duration_s,
                 "Limit processing time from --start-frame using image "
                 "timestamps in seconds (0 means unlimited)");
  app.add_option("--x3-cam-index", x3_cam_index,
                 "X3 physical lens index to read for dataset-type x3 or "
                 "x3_jpeg (0 or 1; -1 means all cameras for x3_jpeg).");
  app.add_option("--x3-resize-ratio", x3_resize_ratio,
                 "Image resize ratio for dataset-type x3; default 0.25 gives "
                 "720x720 for 2880x2880 input.");
  app.add_option("--x3-downsample", x3_downsample,
                 "Keep every Nth X3 image frame before VIO; default 1 keeps "
                 "the full image input frame rate.");
  app.add_option("--x3-mcap-sensor-group", x3_mcap_sensor_group,
                 "Required for dataset-type x3_mcap: left, head, or right.");
  app.add_option("--x3-mcap-camera-order", x3_mcap_camera_order,
                 "Camera topic order for dataset-type x3_mcap external "
                 "calibration cam0/cam1; default front,back.");
  app.add_option("--x3-mcap-resize-ratio", x3_mcap_resize_ratio,
                 "Image resize ratio for dataset-type x3_mcap; default 0.375 "
                 "gives 720x720 for 1920x1920 H264 frames.");
  app.add_option(
      "--x3-mcap-cache-dir", x3_mcap_cache_dir,
                 "Optional cache directory for x3_mcap temporary H264 streams.");
  app.add_option("--x3-time-reference", x3_time_reference,
                 "X3 image timestamp mode: exposure_center or frame_pts.");
  app.add_option("--x3-cam-time-offset-ns", x3_cam_time_offset_ns,
                 "Additional camera-to-IMU time offset in nanoseconds for "
                 "dataset-type x3.");
  app.add_option("--x3-remap", x3_remap,
                 "Remap X3 JPEG images from --cam-calib intrinsics to "
                 "config.x3_remap_virtual_cameras before VIO.");
  app.add_option("--x3-remap-model", x3_remap_model,
                 "Deprecated. Use --x3-remap true instead of ds_remap.");
  app.add_option(
      "--x3-ds-width", x3_ds_width,
                 "Virtual DoubleSphere remap image width for --x3-remap-model=ds_remap.");
  app.add_option(
      "--x3-ds-height", x3_ds_height,
                 "Virtual DoubleSphere remap image height for --x3-remap-model=ds_remap.");
  app.add_option(
      "--x3-ds-mode", x3_ds_mode,
                 "Virtual DS parameter mode: ucm_like, safe_default, or manual.");
  app.add_option("--x3-ds-xi", x3_ds_xi,
                 "Manual virtual DS xi when --x3-ds-mode=manual.");
  app.add_option("--x3-ds-alpha", x3_ds_alpha,
                 "Virtual DS alpha; used directly for ucm_like/manual.");
  app.add_option("--x3-ds-min-f", x3_ds_min_f,
                 "Minimum focal length for virtual DS focal search.");
  app.add_option("--x3-ds-max-f", x3_ds_max_f,
                 "Maximum focal length for virtual DS focal search.");
  app.add_option("--x3-ds-valid-margin-px", x3_ds_valid_margin_px,
                 "Raw-image margin required for valid remap pixels.");
  app.add_option("--x3-ds-min-valid-fraction", x3_ds_min_valid_fraction,
                 "Minimum sampled valid fraction during DS focal search.");
  app.add_option("--x3-ds-safety-scale", x3_ds_safety_scale,
                 "Scale applied to the chosen DS focal length.");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  }

  if (x3_downsample < 1) {
    std::cerr << "--x3-downsample must be >= 1" << std::endl;
    return 1;
  }
  if (!std::isfinite(max_duration_s) || max_duration_s < 0.0) {
    std::cerr << "--max-duration-s must be finite and non-negative"
              << std::endl;
    return 1;
  }
  if (max_duration_s > 0.0 && dataset_type != "x3_mcap") {
    std::cerr << "--max-duration-s currently supports only x3_mcap"
              << std::endl;
    return 1;
  }
  if (marg_image_format != "raw" && marg_image_format != "jpeg" &&
      marg_image_format != "features") {
    std::cerr << "--marg-image-format must be raw, jpeg, or features"
              << std::endl;
    return 1;
  }
  if (marg_jpeg_quality < 1 || marg_jpeg_quality > 100) {
    std::cerr << "--marg-jpeg-quality must be in [1, 100]" << std::endl;
    return 1;
  }

  if (x3_remap_model != "none") {
    if (x3_remap_model == "ds_remap") {
      x3_remap = true;
      std::cout << "--x3-remap-model=ds_remap is deprecated; use "
                   "--x3-remap true. The new X3 JPEG remap uses --cam-calib "
                   "as the source model and config.x3_remap_virtual_cameras "
                   "as the target model."
                << std::endl;
    } else {
      std::cerr << "Unsupported --x3-remap-model=" << x3_remap_model
                << "; use --x3-remap true/false" << std::endl;
      return 1;
    }
  }

  gui_vis_history = gui_vis_history_arg;

  std::unique_ptr<ScopedSpdlogStreams> log_redirect;
  try {
    run_output_dir = createRunOutputDir(output_path);
    log_redirect = initLogging(run_output_dir);
  } catch (const std::exception& e) {
    std::cerr << "Failed to initialize basalt_vio output directory/logging: "
              << e.what() << std::endl;
    return 1;
  }

  std::cout << "basalt_vio output directory: " << run_output_dir.string()
            << std::endl;
  if (show_gui) {
    std::cout << "GUI visualization history: "
              << (gui_vis_history == 0 ? std::string("unlimited")
                                       : std::to_string(gui_vis_history))
              << " snapshots" << std::endl;
  }

  if (!result_path.empty()) {
    const basalt::fs::path resolved_result_path =
        resolveOutputPath(result_path);
    createParentDirectory(resolved_result_path);
    result_path = resolved_result_path.string();
  }

  if (!marg_data_path.empty()) {
    const basalt::fs::path resolved_marg_data_path =
        resolveOutputPath(marg_data_path);
    createParentDirectory(resolved_marg_data_path);
    marg_data_path = resolved_marg_data_path.string();
  }

  // global thread limit is in effect until global_control object is destroyed
  std::unique_ptr<tbb::global_control> tbb_global_control;
  if (num_threads > 0) {
    tbb_global_control = std::make_unique<tbb::global_control>(
        tbb::global_control::max_allowed_parallelism, num_threads);
  }

  if (!config_path.empty()) {
    vio_config.load(config_path);

    if (vio_config.vio_enforce_realtime) {
      vio_config.vio_enforce_realtime = false;
      std::cout
          << "The option vio_config.vio_enforce_realtime was enabled, "
             "but it should only be used with the live executables (supply "
             "images at a constant framerate). This executable runs on the "
             "datasets and processes images as fast as it can, so the option "
             "will be disabled. "
          << std::endl;
    }
  }

  vio_config.vio_mapper_feature_output_enabled =
      marg_image_format == "features";

  const bool apriltag_cache_path_overridden =
      !apriltag_cache_path.empty() ||
      !vio_config.vio_init_apriltag_cache_path.empty();
  if (!apriltag_cache_path.empty()) {
    vio_config.vio_init_apriltag_cache_path = apriltag_cache_path;
  } else if (!vio_config.vio_init_apriltag_cache_path.empty()) {
    std::cerr << "Warning: config.vio_init_apriltag_cache_path is deprecated; "
                 "use --apriltag-cache-path or dataset-derived discovery"
              << std::endl;
  } else if (vio_config.vio_init_apriltag_enabled &&
             dataset_type != "x3_mcap") {
    basalt::ApriltagCacheDatasetOptions options;
    options.dataset_type = dataset_type;
    options.dataset_path = dataset_path;
    const std::string discovered = basalt::defaultApriltagCachePath(options);
    if (basalt::fs::exists(discovered)) {
      vio_config.vio_init_apriltag_cache_path = discovered;
      std::cout << "Using AprilTag detection cache: " << discovered
                << std::endl;
    }
  }

  if (!apriltag_size_manifest_path.empty()) {
    try {
      const basalt::ApriltagSizeManifest manifest =
          basalt::loadApriltagSizeManifest(apriltag_size_manifest_path);
      vio_config.apriltag_sizes_m = manifest.tag_sizes_m;
      std::cout << "Using per-ID AprilTag sizes from "
                << apriltag_size_manifest_path << ":";
      for (const auto& [id, size_m] : vio_config.apriltag_sizes_m) {
        std::cout << " " << id << "=" << size_m << "m";
      }
      std::cout << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "Unable to load AprilTag size manifest: " << e.what()
                << std::endl;
      return 1;
    }
  }

  const bool x3_mcap_auto_calibration =
      dataset_type == "x3_mcap" && cam_calib_path.empty();
  if (cam_calib_path.empty()) {
    if (!x3_mcap_auto_calibration) {
      std::cerr
          << "--cam-calib is required unless --dataset-type x3_mcap is used"
          << std::endl;
      return 1;
    }
    std::cout << "No --cam-calib provided; generating X3 MCAP calibration from "
                 "CameraInfo and /tf_static"
              << std::endl;
  } else {
    load_data(cam_calib_path);
  }

#ifdef BASALT_X3_ONLY
  if (dataset_type != "x3_jpeg" && dataset_type != "x3_mcap") {
    std::cerr << "This X3-only basalt_vio build supports only --dataset-type "
                 "x3_jpeg or x3_mcap. "
                 "Use basalt_x3_export to convert .insv inputs before running "
                 "VIO, or pass an MCAP with --dataset-type x3_mcap."
              << std::endl;
    return 1;
  }
  if (!use_imu) {
    std::cerr << "This X3-only basalt_vio build requires --use-imu true."
              << std::endl;
    return 1;
  }
#endif

  {
    if (dataset_type == "x3") {
      select_single_camera_calibration(static_cast<size_t>(x3_cam_index));

      basalt::X3IO::Options x3_options;
      x3_options.cam_index = x3_cam_index;
      x3_options.resize_ratio = x3_resize_ratio;
      x3_options.downsample = x3_downsample;
      x3_options.time_reference = x3_time_reference;
      x3_options.cam_time_offset_ns = x3_cam_time_offset_ns;
      x3_options.remap_model = x3_remap_model;
      x3_options.ds_width = x3_ds_width;
      x3_options.ds_height = x3_ds_height;
      x3_options.ds_mode = x3_ds_mode;
      x3_options.ds_xi = x3_ds_xi;
      x3_options.ds_alpha = x3_ds_alpha;
      x3_options.ds_focal_search.min_f = x3_ds_min_f;
      x3_options.ds_focal_search.max_f = x3_ds_max_f;
      x3_options.ds_focal_search.valid_margin_px = x3_ds_valid_margin_px;
      x3_options.ds_focal_search.min_valid_fraction = x3_ds_min_valid_fraction;
      x3_options.ds_focal_search.safety_scale = x3_ds_safety_scale;
      if (x3_remap_model == "ds_remap") {
        x3_options.calibration_ds_cameras =
            getConfigDsCamerasForPhysicalCams({x3_cam_index});
        applyConfigDsCalibrationOverride(x3_options.calibration_ds_cameras);
      }
      basalt::X3IO::setOptions(x3_options);
    } else if (dataset_type == "x3_jpeg") {
      basalt::X3JpegIO::Options x3_jpeg_options;
      x3_jpeg_options.downsample = x3_downsample;
      std::vector<int> selected_physical_cams;
      if (x3_cam_index >= 0) {
        select_single_camera_calibration(static_cast<size_t>(x3_cam_index));
        x3_jpeg_options.cam_indices.emplace_back(x3_cam_index);
        selected_physical_cams.emplace_back(x3_cam_index);
      } else {
        selected_physical_cams = detectX3JpegPhysicalCams(dataset_path);
        x3_jpeg_options.cam_indices = selected_physical_cams;
      }

      x3_jpeg_options.remap = x3_remap;
      if (x3_remap) {
        x3_jpeg_options.source_intrinsics = calib.intrinsics;
        x3_jpeg_options.source_resolutions = calib.resolution;
        x3_jpeg_options.virtual_ds_cameras =
            getConfigDsCamerasForPhysicalCams(selected_physical_cams);
        x3_jpeg_cache_remap = true;
        x3_jpeg_cache_source_intrinsics = x3_jpeg_options.source_intrinsics;
        applyConfigDsCalibrationOverride(x3_jpeg_options.virtual_ds_cameras);
      }
      basalt::X3JpegIO::setOptions(x3_jpeg_options);
    } else if (dataset_type == "x3_mcap") {
      std::transform(x3_mcap_sensor_group.begin(), x3_mcap_sensor_group.end(),
                     x3_mcap_sensor_group.begin(), [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                     });
      if (x3_remap) {
        std::cerr
            << "--x3-remap is not supported for --dataset-type x3_mcap; "
               "provide external calibration at the resized image resolution."
            << std::endl;
        return 1;
      }
      if (x3_mcap_sensor_group.empty()) {
        std::cerr
            << "--x3-mcap-sensor-group is required for --dataset-type x3_mcap "
               "and must be left, head, or right."
            << std::endl;
        return 1;
      }
      if (!x3_mcap_auto_calibration) {
        validate_two_camera_calibration_for_x3_mcap();
      }
      basalt::X3McapIO::Options x3_mcap_options;
      x3_mcap_options.sensor_group = x3_mcap_sensor_group;
      x3_mcap_options.camera_order =
          parseX3McapCameraOrder(x3_mcap_camera_order);
      if (!configureX3McapFeatureMasks(config_path, x3_mcap_sensor_group,
                                       x3_mcap_options.camera_order)) {
        return 1;
      }
      x3_mcap_options.resize_ratio = x3_mcap_resize_ratio;
      x3_mcap_options.downsample = x3_downsample;
      x3_mcap_options.cache_dir = x3_mcap_cache_dir;
      x3_mcap_options.auto_calibration = x3_mcap_auto_calibration;

      if (vio_config.vio_init_apriltag_enabled ||
          vio_config.vio_apriltag_localmap_enabled) {
        basalt::ApriltagCacheDatasetOptions cache_options;
        cache_options.dataset_type = dataset_type;
        cache_options.dataset_path = dataset_path;
        cache_options.x3_mcap_sensor_group = x3_mcap_sensor_group;
        cache_options.x3_mcap_camera_order = x3_mcap_options.camera_order;
        cache_options.x3_mcap_resize_ratio = x3_mcap_resize_ratio;
        cache_options.x3_downsample = x3_downsample;
        if (vio_config.vio_init_apriltag_cache_path.empty()) {
          vio_config.vio_init_apriltag_cache_path =
              basalt::defaultApriltagCachePath(cache_options);
        }

        const std::string& cache_path = vio_config.vio_init_apriltag_cache_path;
        if (!basalt::fs::exists(cache_path)) {
          if (vio_config.vio_apriltag_localmap_enabled) {
            std::cerr << "AprilTag local-map is enabled, but no matching MCAP "
                   "detection cache exists at "
                << cache_path
                << "\nGenerate it with:\n  basalt_apriltag_cache "
                   "--dataset-type x3_mcap --dataset-path "
                << dataset_path
                << (cam_calib_path.empty() ? " --config-path "
                                           : " --cam-calib ")
                << (cam_calib_path.empty() ? config_path : cam_calib_path)
                << " --x3-mcap-sensor-group " << x3_mcap_sensor_group
                << " --x3-mcap-camera-order " << x3_mcap_camera_order
                << " --x3-mcap-resize-ratio " << x3_mcap_resize_ratio
                << " --x3-downsample " << x3_downsample << std::endl;
            return 1;
          }
          vio_config.vio_init_apriltag_cache_path.clear();
        } else {
          basalt::ApriltagDetectionCache cache;
          cache.loadCsv(cache_path);
          const auto expected = basalt::apriltagCacheMetadata(cache_options);
          if (!cache.metadata().empty() && cache.metadata() != expected) {
            std::cerr << "AprilTag cache metadata does not match the active "
                         "X3 MCAP image layout: "
                      << cache_path << std::endl;
            return 1;
          }
          if (cache.metadata().empty()) {
            if (!apriltag_cache_path_overridden) {
              std::cerr << "Automatically discovered MCAP AprilTag cache has "
                           "no layout metadata: "
                        << cache_path
                        << ". Regenerate it with basalt_apriltag_cache."
                        << std::endl;
              return 1;
            }
            std::cerr << "Warning: loading explicitly selected legacy MCAP "
                         "AprilTag cache without layout metadata: "
                      << cache_path << std::endl;
          }
          std::cout << "Using AprilTag detection cache: " << cache_path
                    << std::endl;
        }
      }

      if (x3_mcap_auto_calibration) {
        const basalt::X3McapImuCam0Config& extrinsic =
            vio_config.x3_mcap_T_imu_cam0;
        const basalt::X3McapCalibrationCropConfig& crop =
            vio_config.x3_mcap_calib_crop;
        if (!crop.configured) {
          std::cerr << "Automatic X3 MCAP calibration requires "
                       "config.x3_mcap_calib_crop in --config-path"
                    << std::endl;
          return 1;
        }
        if (extrinsic.configured) {
          x3_mcap_options.T_imu_cam0 = Sophus::SE3d(
              Eigen::Quaterniond(extrinsic.qw, extrinsic.qx, extrinsic.qy,
                                 extrinsic.qz),
              Eigen::Vector3d(extrinsic.px, extrinsic.py, extrinsic.pz));
          x3_mcap_options.has_T_imu_cam0 = true;
        } else {
          std::cout << "No config.x3_mcap_T_imu_cam0 provided; using MCAP "
                       "/tf_static IMU-camera extrinsics"
                    << std::endl;
        }
        x3_mcap_options.calib_crop_src_width = crop.src_width;
        x3_mcap_options.calib_crop_src_height = crop.src_height;
        x3_mcap_options.calib_crop_dst_width = crop.dst_width;
        x3_mcap_options.calib_crop_dst_height = crop.dst_height;
        x3_mcap_options.has_calib_crop = true;
      } else {
        x3_mcap_options.expected_resolutions = calib.resolution;
      }
      x3_mcap_options.start_frame_index = start_frame;
      basalt::X3McapIO::setOptions(x3_mcap_options);
    }

    basalt::DatasetIoInterfacePtr dataset_io =
        basalt::DatasetIoFactory::getDatasetIo(dataset_type);

    dataset_io->read(dataset_path);

    if (x3_mcap_auto_calibration) {
      const std::shared_ptr<basalt::X3McapIO> x3_mcap_io =
          std::dynamic_pointer_cast<basalt::X3McapIO>(dataset_io);
      if (!x3_mcap_io || !x3_mcap_io->has_generated_calibration()) {
        std::cerr
            << "X3McapIO did not provide the requested generated calibration"
            << std::endl;
        return 1;
      }
      calib = x3_mcap_io->get_generated_calibration();
      validate_two_camera_calibration_for_x3_mcap();
    }

    vio_dataset = dataset_io->get_data();

    try {
      processing_range = basalt::selectTimestampRange(
          vio_dataset->get_image_timestamps(), start_frame, max_frames,
          max_duration_s);
    } catch (const std::exception& e) {
      std::cerr << "Unable to select VIO processing range: " << e.what()
                << std::endl;
      return 1;
    }
    std::cout << "VIO processing range: frames ["
              << processing_range.begin_index << ", "
              << processing_range.end_index << ") t_ns=["
              << processing_range.start_t_ns << ", "
              << processing_range.last_t_ns << "]";
    if (processing_range.duration_limited) {
      std::cout << " deadline_t_ns=" << processing_range.deadline_t_ns;
    }
    std::cout << std::endl;

    if (dataset_type == "x3_mcap") {
      const std::vector<int64_t>* full_rate_timestamps =
          vio_dataset->get_full_rate_image_timestamps();
      if (!full_rate_timestamps) {
        std::cerr << "X3 MCAP dataset does not expose full-rate image "
                     "timestamps"
                  << std::endl;
        return 1;
      }
      const basalt::fs::path timestamps_path =
          pathInRunOutputDir("image_timestamps_ns.txt");
      size_t saved_timestamp_count = 0;
      try {
        saved_timestamp_count = saveFullRateImageTimestamps(
            timestamps_path, *full_rate_timestamps,
            processing_range.start_t_ns, processing_range.last_t_ns,
            x3_mcap_sensor_group, x3_mcap_camera_order);
      } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
      }
      std::cout << "Saved " << saved_timestamp_count
                << " selected full-rate strict stereo-common image timestamps "
                   "to "
                << timestamps_path << std::endl;
    }

    if (dataset_type == "x3" || dataset_type == "x3_jpeg" ||
        dataset_type == "x3_mcap") {
      logX3CalibrationSanity();

      const double imu_rate_hz = estimateImuUpdateRateHz(vio_dataset);
      if (imu_rate_hz > 0.0) {
        std::cout << "X3IO: overriding calibration imu_update_rate "
                  << calib.imu_update_rate << " -> " << imu_rate_hz
                  << " Hz from dataset IMU timestamps" << std::endl;
        calib.imu_update_rate = imu_rate_hz;
      } else {
        std::cerr << "X3IO: unable to estimate IMU update rate from dataset "
                     "IMU timestamps; "
                     "keeping calibration imu_update_rate="
                  << calib.imu_update_rate << std::endl;
      }

      if (dataset_type == "x3_mcap" &&
          vio_config.x3_mcap_imu_noise.configured) {
        const basalt::X3McapImuNoiseConfig& noise =
            vio_config.x3_mcap_imu_noise;
        for (int i = 0; i < 3; ++i) {
          calib.accel_noise_std[i] = noise.accel_noise_std[i];
          calib.gyro_noise_std[i] = noise.gyro_noise_std[i];
          calib.accel_bias_std[i] = noise.accel_bias_std[i];
          calib.gyro_bias_std[i] = noise.gyro_bias_std[i];
        }
        std::cout << "X3McapIO: IMU noise source=config.x3_mcap_imu_noise"
                  << " accel_noise_std=" << calib.accel_noise_std.transpose()
                  << " gyro_noise_std=" << calib.gyro_noise_std.transpose()
                  << " accel_bias_std=" << calib.accel_bias_std.transpose()
                  << " gyro_bias_std=" << calib.gyro_bias_std.transpose()
                  << std::endl;
      }

      if (x3_mcap_auto_calibration) {
        const basalt::fs::path generated_calib_path =
            pathInRunOutputDir("calibration.json");
        std::ofstream calibration_stream(generated_calib_path,
                                         std::ios::binary);
        if (!calibration_stream.is_open()) {
          std::cerr << "Unable to write generated calibration to "
                    << generated_calib_path << std::endl;
          return 1;
        }
        cereal::JSONOutputArchive archive(calibration_stream);
        archive(calib);
        std::cout << "Saved generated X3 MCAP calibration to "
                  << generated_calib_path << std::endl;
      }
    }

    show_frame = static_cast<int>(start_frame);
    show_frame.Meta().range[1] = processing_range.end_index - 1;
    show_frame.Meta().gui_changed = true;

    prepareApriltagCacheForVio(vio_config,
                               dataset_type == "x3_jpeg" && x3_jpeg_cache_remap,
        x3_jpeg_cache_source_intrinsics, calib);

    opt_flow_ptr =
        basalt::OpticalFlowFactory::getOpticalFlow(vio_config, calib);

    for (size_t i = 0; i < vio_dataset->get_gt_pose_data().size(); i++) {
      gt_t_ns.push_back(vio_dataset->get_gt_timestamps()[i]);
      gt_t_w_i.push_back(vio_dataset->get_gt_pose_data()[i].translation());
    }
  }

  const int64_t start_t_ns = processing_range.start_t_ns;
  const bool realtime_tum_trajectory = trajectory_fmt == "tum";

  std::shared_ptr<std::ofstream> realtime_trajectory_stream;
  std::shared_ptr<std::thread> t6;

  if (realtime_tum_trajectory) {
    const basalt::fs::path trajectory_path =
        pathInRunOutputDir("trajectory.txt");
    realtime_trajectory_stream =
        std::make_shared<std::ofstream>(trajectory_path.string());
    if (!realtime_trajectory_stream->is_open()) {
      std::cerr << "Failed to open realtime trajectory file "
                << trajectory_path.string() << std::endl;
      return 1;
    }

    *realtime_trajectory_stream << "# timestamp tx ty tz qx qy qz qw"
                                << std::endl;
    realtime_trajectory_stream->flush();

    t6.reset(new std::thread([realtime_trajectory_stream]() {
      basalt::VioFinalizedPoseData::Ptr data;

      while (true) {
        out_finalized_pose_queue.pop(data);
        if (!data) break;

        writeTumTrajectoryPose(*realtime_trajectory_stream, data->t_ns,
                               data->T_w_i);
        realtime_trajectory_stream->flush();
      }

      realtime_trajectory_stream->flush();
      std::cout << "Finished realtime trajectory writer" << std::endl;
    }));
  }

  {
    vio = basalt::VioEstimatorFactory::getVioEstimator(
        vio_config, calib, basalt::constants::g, use_imu, use_double);
    vio->setDebugOutputDir(run_output_dir.string());
    vio->initialize(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

    opt_flow_ptr->output_queue = &vio->vision_data_queue;
    if (show_gui) vio->out_vis_queue = &out_vis_queue;
    vio->out_state_queue = &out_state_queue;
    if (realtime_tum_trajectory) {
      vio->out_finalized_pose_queue = &out_finalized_pose_queue;
    }
  }

  basalt::MargDataSaver::Ptr marg_data_saver;

  if (!marg_data_path.empty()) {
    basalt::MargDataSaverOptions marg_data_options;
    if (marg_image_format == "features") {
      marg_data_options.image_encoding =
          basalt::MargDataImageEncoding::MapperFeatures;
    } else if (marg_image_format == "jpeg") {
      marg_data_options.image_encoding = basalt::MargDataImageEncoding::Jpeg;
    } else {
      marg_data_options.image_encoding =
          basalt::MargDataImageEncoding::RawCereal;
    }
    marg_data_options.jpeg_quality = marg_jpeg_quality;
    marg_data_options.save_vio_mapper_tracks =
        vio_config.vio_mapper_track_export_enabled;
    std::cout << "Marg-data image format: " << marg_image_format;
    if (marg_image_format == "jpeg") {
      std::cout << " quality=" << marg_jpeg_quality;
    }
    if (marg_data_options.save_vio_mapper_tracks) {
      std::cout << " with VIO mapper tracks";
    }
    std::cout << std::endl;
    marg_data_saver.reset(
        new basalt::MargDataSaver(marg_data_path, marg_data_options));
    vio->out_marg_queue = &marg_data_saver->in_marg_queue;

    // Save gt.
    {
      std::string p = marg_data_path + "/gt.cereal";
      std::ofstream os(p, std::ios::binary);

      {
        cereal::BinaryOutputArchive archive(os);
        archive(gt_t_ns);
        archive(gt_t_w_i);
      }
      os.close();
    }
  }

  vio_data_log.Clear();
  vio_plot_queue.set_capacity(10000);

  std::thread t1(&feed_images);
  std::thread t2(&feed_imu);

  std::shared_ptr<std::thread> t3;

  if (show_gui)
    t3.reset(new std::thread([&]() {
      basalt::VioVisualizationData::Ptr data;

      while (!terminate) {
        out_vis_queue.pop(data);

        if (data.get()) {
          update_latest_gui_images(data);
          store_vis_data_snapshot(data);
        } else {
          break;
        }
      }

      std::cout << "Finished t3" << std::endl;
    }));

  std::thread t4([&]() {
    basalt::PoseVelBiasState<double>::Ptr data;

    while (!terminate) {
      out_state_queue.pop(data);

      if (!data.get()) break;

      int64_t t_ns = data->t_ns;

      // std::cerr << "t_ns " << t_ns << std::endl;
      Sophus::SE3d T_w_i = data->T_w_i;
      Eigen::Vector3d vel_w_i = data->vel_w_i;
      Eigen::Vector3d bg = data->bias_gyro;
      Eigen::Vector3d ba = data->bias_accel;

      {
        std::lock_guard<std::mutex> lock(vio_state_mutex);
        vio_t_ns.emplace_back(data->t_ns);
        vio_t_w_i.emplace_back(T_w_i.translation());
        vio_T_w_i.emplace_back(T_w_i);
      }

      if (show_gui) {
        std::vector<float> vals;
        vals.push_back((t_ns - start_t_ns) * 1e-9);

        for (int i = 0; i < 3; i++) vals.push_back(vel_w_i[i]);
        for (int i = 0; i < 3; i++) vals.push_back(T_w_i.translation()[i]);
        for (int i = 0; i < 3; i++) vals.push_back(bg[i]);
        for (int i = 0; i < 3; i++) vals.push_back(ba[i]);

        vio_plot_queue.try_push(vals);
      }
    }

    std::cout << "Finished t4" << std::endl;
  });

  std::shared_ptr<std::thread> t5;

  auto print_queue_fn = [&]() {
    std::cout << "opt_flow_ptr->input_queue "
              << opt_flow_ptr->input_queue.size()
              << " opt_flow_ptr->output_queue "
              << opt_flow_ptr->output_queue->size() << " out_state_queue "
              << out_state_queue.size() << " imu_data_queue "
              << vio->imu_data_queue.size() << std::endl;
  };

  if (print_queue) {
    t5.reset(new std::thread([&]() {
      while (!terminate) {
        print_queue_fn();
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }
    }));
  }

  auto time_start = std::chrono::high_resolution_clock::now();

  // record if we close the GUI before VIO is finished.
  bool aborted = false;

  if (show_gui) {
    pangolin::CreateWindowAndBind("Main", 1800, 1000);

    glEnable(GL_DEPTH_TEST);

    pangolin::View& main_display = pangolin::CreateDisplay().SetBounds(
        0.0, 1.0, pangolin::Attach::Pix(UI_WIDTH), 1.0);

    pangolin::View& img_view_display = pangolin::CreateDisplay()
                                           .SetBounds(0.4, 1.0, 0.0, 0.4)
                                           .SetLayout(pangolin::LayoutEqual);

    pangolin::View& plot_display = pangolin::CreateDisplay().SetBounds(
        0.0, 0.4, pangolin::Attach::Pix(UI_WIDTH), 1.0);

    plotter = new pangolin::Plotter(&imu_data_log, 0.0, 100, -10.0, 10.0, 0.01f,
                                    0.01f);
    plot_display.AddDisplay(*plotter);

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

    Eigen::Vector3d cam_p(-0.5, -3, -5);
    cam_p = vio->getT_w_i_init().so3() * calib.T_i_c[0].so3() * cam_p;

    camera = pangolin::OpenGlRenderState(
        pangolin::ProjectionMatrix(640, 480, 400, 400, 320, 240, 0.001, 10000),
        pangolin::ModelViewLookAt(cam_p[0], cam_p[1], cam_p[2], 0, 0, 0,
                                  pangolin::AxisZ));

    pangolin::View& display3D =
        pangolin::CreateDisplay()
            .SetAspect(-640 / 480.0)
            .SetBounds(0.4, 1.0, 0.4, 1.0)
            .SetHandler(new pangolin::Handler3D(camera));

    display3D.extern_draw_function = draw_scene;

    main_display.AddDisplay(img_view_display);
    main_display.AddDisplay(display3D);

    while (!pangolin::ShouldQuit()) {
      drain_vio_plot_queue();

      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

      if (follow) {
        size_t frame_id = show_frame;
        int64_t t_ns = vio_dataset->get_image_timestamps()[frame_id];
        auto vis_data = get_vis_data_snapshot(t_ns);

        if (vis_data) {
          Sophus::SE3d T_w_i;
          if (!vis_data->states.empty()) {
            T_w_i = vis_data->states.back();
          } else if (!vis_data->frames.empty()) {
            T_w_i = vis_data->frames.back();
          }
          T_w_i.so3() = Sophus::SO3d();

          camera.Follow(T_w_i.matrix());
        }
      }

      display3D.Activate(camera);
      glClearColor(1.0f, 1.0f, 1.0f, 1.0f);

      img_view_display.Activate();

      if (show_frame.GuiChanged()) {
        size_t frame_id = static_cast<size_t>(show_frame);
        int64_t timestamp = vio_dataset->get_image_timestamps()[frame_id];
        std::vector<basalt::ImageData> img_vec;

        if (dataset_type == "x3_mcap") {
          img_vec = get_latest_gui_images(timestamp);
          if (img_vec.empty()) {
            img_vec.resize(calib.intrinsics.size());
            for (size_t cam_id = 0; cam_id < img_vec.size(); cam_id++) {
              img_vec[cam_id].img = make_gui_gray_image(cam_id);
            }
          }
        } else {
          img_vec = vio_dataset->get_image_data(timestamp);
        }

        for (size_t cam_id = 0;
             cam_id < calib.intrinsics.size() && cam_id < img_vec.size();
             cam_id++) {
          set_gui_image(img_view[cam_id], img_vec[cam_id]);
        }

        draw_plots();
      }

      if (show_est_vel.GuiChanged() || show_est_pos.GuiChanged() ||
          show_est_ba.GuiChanged() || show_est_bg.GuiChanged()) {
        draw_plots();
      }

      if (euroc_fmt.GuiChanged()) {
        euroc_fmt = true;
        tum_rgbd_fmt = false;
        kitti_fmt = false;
      }

      if (tum_rgbd_fmt.GuiChanged()) {
        tum_rgbd_fmt = true;
        euroc_fmt = false;
        kitti_fmt = false;
      }

      if (kitti_fmt.GuiChanged()) {
        kitti_fmt = true;
        euroc_fmt = false;
        tum_rgbd_fmt = false;
      }

      //      if (record) {
      //        main_display.RecordOnRender(
      //            "ffmpeg:[fps=50,bps=80000000,unique_filename]///tmp/"
      //            "vio_screencap.avi");
      //        record = false;
      //      }

      pangolin::FinishFrame();

      if (continue_btn) {
        if (!next_step())
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }

      if (continue_fast) {
        int64_t t_ns = vio->last_processed_t_ns;
        if (timestamp_to_id.count(t_ns)) {
          show_frame = timestamp_to_id[t_ns];
          show_frame.Meta().gui_changed = true;
        }

        if (vio->finished) {
          continue_fast = false;
        }
      }
    }

    // If GUI closed but VIO not yet finished --> abort input queues, which in
    // turn aborts processing
    if (!vio->finished) {
      std::cout << "GUI closed but odometry still running --> aborting.\n";
      print_queue_fn();  // print queue size at time of aborting
      terminate = true;
      aborted = true;

      // Push nullptr to output queues to unblock waiting threads
      out_vis_queue.push(nullptr);
      out_state_queue.push(nullptr);
    }
  }

  // wait first for vio to complete processing
  vio->maybe_join();

  // input threads will abort when vio is finished, but might be stuck in full
  // push to full queue, so drain queue now
  vio->drain_input_queues();

  // join input threads
  t1.join();
  t2.join();

  // std::cout << "Data input finished, terminate auxiliary threads.";
  terminate = true;

  // join other threads
  if (t3) t3->join();
  t4.join();
  if (t5) t5->join();
  if (t6) t6->join();

  // after joining all threads, print final queue sizes.
  if (print_queue) {
    std::cout << "Final queue sizes:" << std::endl;
    print_queue_fn();
  }

  auto time_end = std::chrono::high_resolution_clock::now();
  const double duration_total =
      std::chrono::duration<double>(time_end - time_start).count();

  // TODO: remove this unconditional call (here for debugging);
  const double ate_rmse =
      basalt::alignSVD(vio_t_ns, vio_t_w_i, gt_t_ns, gt_t_w_i);
  vio->debug_finalize();
  std::cout << "Total runtime: {:.3f}s\n"_format(duration_total);

  {
    const size_t selected_frame_count =
        processing_range.end_index - processing_range.begin_index;
    const double selected_frame_span_s =
        static_cast<double>(processing_range.last_t_ns -
                            processing_range.start_t_ns) *
        1e-9;

    basalt::ExecutionStats stats;
    stats.add("exec_time_s", duration_total);
    stats.add("ate_rmse", ate_rmse);
    stats.add("ate_num_kfs", vio_t_w_i.size());
    stats.add("start_frame", start_frame);
    stats.add("num_frames", selected_frame_count);
    stats.add("num_dataset_frames", vio_dataset->get_image_timestamps().size());
    stats.add("max_duration_s", max_duration_s);
    stats.add("selected_frame_span_s", selected_frame_span_s);

    {
      basalt::MemoryInfo mi;
      if (get_memory_info(mi)) {
        stats.add("resident_memory_peak", mi.resident_memory_peak);
      }
    }

    stats.save_json(pathInRunOutputDir("stats_vio.json").string());
  }

  if (!aborted && !trajectory_fmt.empty()) {
    if (realtime_tum_trajectory) {
      if (trajectory_groundtruth) {
        saveTumGroundtruth();
      }
      std::cout << "Saved realtime trajectory in TUM RGB-D Dataset format in "
                << pathInRunOutputDir("trajectory.txt").string() << std::endl;
    } else {
      std::cout << "Saving trajectory..." << std::endl;

      if (trajectory_fmt == "kitti") {
        kitti_fmt = true;
        euroc_fmt = false;
        tum_rgbd_fmt = false;
      }
      if (trajectory_fmt == "euroc") {
        euroc_fmt = true;
        kitti_fmt = false;
        tum_rgbd_fmt = false;
      }

      save_groundtruth = trajectory_groundtruth;

      saveTrajectoryButton();
    }
  }

  if (!aborted && !result_path.empty()) {
    double error = basalt::alignSVD(vio_t_ns, vio_t_w_i, gt_t_ns, gt_t_w_i);

    auto exec_time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        time_end - time_start);

    std::ofstream os(result_path);
    {
      cereal::JSONOutputArchive ar(os);
      const size_t selected_frame_count =
          processing_range.end_index - processing_range.begin_index;
      ar(cereal::make_nvp("rms_ate", error));
      ar(cereal::make_nvp("start_frame", start_frame));
      ar(cereal::make_nvp("num_frames", selected_frame_count));
      ar(cereal::make_nvp("num_dataset_frames",
                          vio_dataset->get_image_timestamps().size()));
      ar(cereal::make_nvp("max_duration_s", max_duration_s));
      ar(cereal::make_nvp("selected_start_t_ns",
                          processing_range.start_t_ns));
      ar(cereal::make_nvp("selected_last_t_ns",
                          processing_range.last_t_ns));
      ar(cereal::make_nvp("selected_deadline_t_ns",
                          processing_range.deadline_t_ns));
      ar(cereal::make_nvp("exec_time_ns", exec_time_ns.count()));
    }
    os.close();
  }

  return 0;
}

void draw_image_overlay(pangolin::View& v, size_t cam_id) {
  UNUSED(v);

  //  size_t frame_id = show_frame;
  //  basalt::TimeCamId tcid =
  //      std::make_pair(vio_dataset->get_image_timestamps()[frame_id],
  //      cam_id);

  size_t frame_id = show_frame;
  auto vis_data =
      get_vis_data_snapshot(vio_dataset->get_image_timestamps()[frame_id]);

  if (cam_id < feature_mask_overlay_runs.size() &&
      cam_id < calib.resolution.size()) {
    const float width = static_cast<float>(calib.resolution[cam_id].x());
    const float height = static_cast<float>(calib.resolution[cam_id].y());
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glColor4f(1.0f, 0.35f, 0.05f, 0.15f);
    glBegin(GL_QUADS);
    for (const FeatureMaskOverlayRun& run : feature_mask_overlay_runs[cam_id]) {
      glVertex2f(run.x0 * width, run.y0 * height);
      glVertex2f(run.x1 * width, run.y0 * height);
      glVertex2f(run.x1 * width, run.y1 * height);
      glVertex2f(run.x0 * width, run.y1 * height);
    }
    glEnd();
  }

  if (show_obs) {
    glLineWidth(1.0);
    glColor3f(1.0, 0.0, 0.0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    if (vis_data && cam_id < vis_data->projections.size()) {
      const auto& points = vis_data->projections[cam_id];

      if (points.size() > 0) {
        double min_id = points[0][2], max_id = points[0][2];

        for (const auto& points2 : vis_data->projections)
          for (const auto& p : points2) {
            min_id = std::min(min_id, p[2]);
            max_id = std::max(max_id, p[2]);
          }

        for (const auto& c : points) {
          const float radius = 6.5;

          float r, g, b;
          getcolor(c[2] - min_id, max_id - min_id, b, g, r);
          glColor3f(r, g, b);

          pangolin::glDrawCirclePerimeter(c[0], c[1], radius);

          if (show_ids)
            pangolin::default_font().Text("%d", int(c[3])).Draw(c[0], c[1]);
        }
      }

      glColor3f(1.0, 0.0, 0.0);
      pangolin::default_font()
          .Text("Projected %d VIO landmarks", points.size())
          .Draw(5, 20);
    }
  }

  if (show_apriltag_overlay && vis_data &&
      cam_id < vis_data->apriltag_corners.size()) {
    const auto& corners = vis_data->apriltag_corners[cam_id];
    if (!corners.empty()) {
      struct TagOverlayGroup {
        std::array<Eigen::Vector2d, 4> detected;
        std::array<Eigen::Vector2d, 4> projected;
        std::array<bool, 4> has_detected{{false, false, false, false}};
        std::array<bool, 4> has_projected{{false, false, false, false}};
      };

      std::map<int, TagOverlayGroup> groups;
      double error_sum = 0.0;
      double error_max = 0.0;
      size_t valid_projected = 0;

      glLineWidth(1.5);
      glEnable(GL_BLEND);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

      auto draw_line = [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        glBegin(GL_LINES);
        glVertex2d(a.x(), a.y());
        glVertex2d(b.x(), b.y());
        glEnd();
      };
      auto draw_cross = [&](const Eigen::Vector2d& c, double radius) {
        draw_line(Eigen::Vector2d(c.x() - radius, c.y()),
                  Eigen::Vector2d(c.x() + radius, c.y()));
        draw_line(Eigen::Vector2d(c.x(), c.y() - radius),
                  Eigen::Vector2d(c.x(), c.y() + radius));
      };

      for (const auto& corner : corners) {
        if (corner.corner_idx < 0 || corner.corner_idx >= 4) continue;
        auto& group = groups[corner.tag_id];
        group.detected[corner.corner_idx] = corner.detected_px;
        group.has_detected[corner.corner_idx] = true;

        glColor3f(0.0f, 1.0f, 0.0f);
        pangolin::glDrawCirclePerimeter(corner.detected_px.x(),
                                        corner.detected_px.y(), 3.0f);

        if (corner.projected_valid) {
          group.projected[corner.corner_idx] = corner.projected_px;
          group.has_projected[corner.corner_idx] = true;
          error_sum += corner.reproj_error_px;
          error_max = std::max(error_max, corner.reproj_error_px);
          valid_projected++;

          glColor3f(0.0f, 0.85f, 1.0f);
          draw_cross(corner.projected_px, 4.0);
          glColor3f(1.0f, 0.85f, 0.0f);
          draw_line(corner.detected_px, corner.projected_px);
        }
      }

      for (const auto& kv : groups) {
        const TagOverlayGroup& group = kv.second;
        bool complete_detected = true;
        bool complete_projected = true;
        for (int i = 0; i < 4; i++) {
          complete_detected = complete_detected && group.has_detected[i];
          complete_projected = complete_projected && group.has_projected[i];
        }
        if (complete_detected) {
          glColor3f(0.0f, 1.0f, 0.0f);
          glBegin(GL_LINE_LOOP);
          for (int i = 0; i < 4; i++) {
            glVertex2d(group.detected[i].x(), group.detected[i].y());
          }
          glEnd();
        }
        if (complete_projected) {
          glColor3f(0.0f, 0.85f, 1.0f);
          glBegin(GL_LINE_LOOP);
          for (int i = 0; i < 4; i++) {
            glVertex2d(group.projected[i].x(), group.projected[i].y());
          }
          glEnd();
        }
        if (show_ids && complete_detected) {
          pangolin::default_font()
              .Text("tag %d", kv.first)
              .Draw(group.detected[0].x() + 5.0, group.detected[0].y() + 5.0);
        }
      }

      const double mean_error =
          valid_projected > 0 ? error_sum / static_cast<double>(valid_projected)
                                    : 0.0;
      glColor3f(0.0f, 1.0f, 0.7f);
      pangolin::default_font()
          .Text("AprilTag corners %d mean %.2f px max %.2f px",
                static_cast<int>(corners.size()), mean_error, error_max)
          .Draw(5, 40);
    }
  }

  if (show_flow) {
    glLineWidth(1.0);
    glColor3f(1.0, 0.0, 0.0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    if (vis_data) {
      const Eigen::aligned_map<basalt::KeypointId, Eigen::AffineCompact2f>&
          kp_map = vis_data->opt_flow_res->observations[cam_id];

      for (const auto& kv : kp_map) {
        Eigen::MatrixXf transformed_patch =
            kv.second.linear() * opt_flow_ptr->patch_coord;
        transformed_patch.colwise() += kv.second.translation();

        for (int i = 0; i < transformed_patch.cols(); i++) {
          const Eigen::Vector2f c = transformed_patch.col(i);
          pangolin::glDrawCirclePerimeter(c[0], c[1], 0.5f);
        }

        const Eigen::Vector2f c = kv.second.translation();

        if (show_ids)
          pangolin::default_font()
              .Text("%d", kv.first)
              .Draw(5 + c[0], 5 + c[1]);
      }

      pangolin::default_font()
          .Text("%d raw opt_flow patches", kp_map.size())
          .Draw(5, 20);
    }
  }
}

void draw_scene(pangolin::View& view) {
  UNUSED(view);
  view.Activate(camera);
  glClearColor(1.0f, 1.0f, 1.0f, 1.0f);

  glPointSize(3);
  glColor3f(1.0, 0.0, 0.0);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  glColor3ubv(cam_color);
  Eigen::aligned_vector<Eigen::Vector3d> local_vio_t_w_i;
  {
    std::lock_guard<std::mutex> lock(vio_state_mutex);
    local_vio_t_w_i = vio_t_w_i;
  }

  if (!local_vio_t_w_i.empty()) {
    size_t end = std::min(local_vio_t_w_i.size(), size_t(show_frame + 1));
    Eigen::aligned_vector<Eigen::Vector3d> sub_gt(
        local_vio_t_w_i.begin(), local_vio_t_w_i.begin() + end);
    pangolin::glDrawLineStrip(sub_gt);
  }

  glColor3ubv(gt_color);
  if (show_gt) pangolin::glDrawLineStrip(gt_t_w_i);

  size_t frame_id = show_frame;
  int64_t t_ns = vio_dataset->get_image_timestamps()[frame_id];
  auto vis_data = get_vis_data_snapshot(t_ns);

  if (vis_data) {
    for (size_t i = 0; i < calib.T_i_c.size(); i++)
      if (!vis_data->states.empty()) {
        render_camera((vis_data->states.back() * calib.T_i_c[i]).matrix(), 2.0f,
                      cam_color, 0.1f);
      } else if (!vis_data->frames.empty()) {
        render_camera((vis_data->frames.back() * calib.T_i_c[i]).matrix(), 2.0f,
                      cam_color, 0.1f);
      }

    for (const auto& p : vis_data->states)
      for (size_t i = 0; i < calib.T_i_c.size(); i++)
        render_camera((p * calib.T_i_c[i]).matrix(), 2.0f, state_color, 0.1f);

    for (const auto& p : vis_data->frames)
      for (size_t i = 0; i < calib.T_i_c.size(); i++)
        render_camera((p * calib.T_i_c[i]).matrix(), 2.0f, pose_color, 0.1f);

    glColor3ubv(pose_color);
    pangolin::glDrawPoints(vis_data->points);
  }

  pangolin::glDrawAxis(Sophus::SE3d().matrix(), 1.0);
}

void load_data(const std::string& calib_path) {
  std::ifstream os(calib_path, std::ios::binary);

  if (os.is_open()) {
    cereal::JSONInputArchive archive(os);
    archive(calib);
    std::cout << "Loaded camera with " << calib.intrinsics.size() << " cameras"
              << std::endl;

  } else {
    std::cerr << "could not load camera calibration " << calib_path
              << std::endl;
    std::abort();
  }
}

std::vector<std::string> parseX3McapCameraOrder(const std::string& value) {
  std::vector<std::string> result;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(
        std::remove_if(item.begin(), item.end(),
                       [](unsigned char c) { return std::isspace(c) != 0; }),
               item.end());
    std::transform(item.begin(), item.end(), item.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (!item.empty()) result.emplace_back(item);
  }

  if (result.size() != 2 ||
      std::find(result.begin(), result.end(), "front") == result.end() ||
      std::find(result.begin(), result.end(), "back") == result.end() ||
      result[0] == result[1]) {
    std::cerr << "--x3-mcap-camera-order must be front,back or back,front"
              << std::endl;
    std::abort();
  }
  return result;
}

bool configureX3McapFeatureMasks(const std::string& config_path,
                                 const std::string& sensor_group,
    const std::vector<std::string>& camera_order) {
  if (config_path.empty()) {
    std::cout << "X3IO: no config path available for feature mask discovery; "
                 "using feature masks from the VIO config"
              << std::endl;
    return true;
  }

  std::optional<basalt::FeatureMaskPaths> discovered_paths;
  try {
    discovered_paths = basalt::discoverX3FeatureMaskPaths(
        config_path, sensor_group, camera_order);
  } catch (const std::exception& e) {
    std::cerr << "X3IO: " << e.what() << std::endl;
    return false;
  }
  if (!discovered_paths) {
    std::cout << "X3IO: no feature masks found next to config for sensor group "
              << sensor_group << "; using feature masks from the VIO config"
              << std::endl;
    return true;
  }

  basalt::FeatureMaskPaths paths = std::move(*discovered_paths);
  feature_mask_overlay_runs.clear();
  feature_mask_overlay_runs.resize(paths.size());
  for (size_t cam_id = 0; cam_id < paths.size(); ++cam_id) {
    const cv::Mat mask = cv::imread(paths[cam_id], cv::IMREAD_GRAYSCALE);
    if (mask.empty()) {
      std::cerr << "X3IO: unable to read feature mask " << paths[cam_id]
                << std::endl;
      return false;
    }

    size_t excluded_pixels = 0;
    auto& runs = feature_mask_overlay_runs[cam_id];
    for (int y = 0; y < mask.rows; ++y) {
      const uint8_t* row = mask.ptr<uint8_t>(y);
      int x = 0;
      while (x < mask.cols) {
        while (x < mask.cols && row[x] == 0) ++x;
        const int start = x;
        while (x < mask.cols && row[x] != 0) ++x;
        if (start == x) continue;
        excluded_pixels += static_cast<size_t>(x - start);
        runs.push_back({static_cast<float>(start) / mask.cols,
                        static_cast<float>(x) / mask.cols,
                        static_cast<float>(y) / mask.rows,
                        static_cast<float>(y + 1) / mask.rows});
      }
    }

    const double excluded_fraction = static_cast<double>(excluded_pixels) /
        static_cast<double>(mask.rows * mask.cols);
    std::cout << "X3IO: feature mask cam" << cam_id << " ("
              << camera_order[cam_id] << "): " << paths[cam_id] << " "
              << mask.cols << "x" << mask.rows << ", excluded "
              << fmt::format("{:.1f}%", 100.0 * excluded_fraction) << std::endl;
  }

  vio_config.feature_exclusion_mask_paths = std::move(paths);
  return true;
}

void validate_two_camera_calibration_for_x3_mcap() {
  if (calib.intrinsics.size() != 2 || calib.T_i_c.size() != 2 ||
      calib.resolution.size() != 2) {
    std::cerr << "X3McapIO: --dataset-type x3_mcap requires external "
                 "--cam-calib with exactly two cameras matching "
                 "--x3-mcap-camera-order; got "
              << calib.intrinsics.size() << " intrinsics, "
              << calib.T_i_c.size() << " extrinsics, and "
              << calib.resolution.size() << " resolutions" << std::endl;
    std::abort();
  }
}

void select_single_camera_calibration(size_t cam_id) {
  const size_t num_cams = calib.intrinsics.size();
  if (num_cams <= 1) {
    std::cout << "Using single-camera calibration" << std::endl;
    return;
  }

  if (cam_id >= num_cams || cam_id >= calib.T_i_c.size() ||
      cam_id >= calib.resolution.size()) {
    std::cerr << "Requested camera " << cam_id << " from calibration with "
              << calib.intrinsics.size() << " intrinsics, "
              << calib.T_i_c.size() << " extrinsics, and "
              << calib.resolution.size() << " resolutions" << std::endl;
    std::abort();
  }

  Eigen::aligned_vector<Sophus::SE3d> selected_T_i_c;
  selected_T_i_c.emplace_back(calib.T_i_c[cam_id]);
  calib.T_i_c.swap(selected_T_i_c);

  Eigen::aligned_vector<basalt::GenericCamera<double>> selected_intrinsics;
  selected_intrinsics.emplace_back(calib.intrinsics[cam_id]);
  calib.intrinsics.swap(selected_intrinsics);

  Eigen::aligned_vector<Eigen::Vector2i> selected_resolution;
  selected_resolution.emplace_back(calib.resolution[cam_id]);
  calib.resolution.swap(selected_resolution);

  if (!calib.vignette.empty()) {
    if (cam_id >= calib.vignette.size()) {
      std::cerr << "Requested camera " << cam_id << " from calibration with "
                << calib.vignette.size() << " vignette entries" << std::endl;
      std::abort();
    }

    std::vector<basalt::RdSpline<1, 4, double>> selected_vignette;
    selected_vignette.emplace_back(calib.vignette[cam_id]);
    calib.vignette.swap(selected_vignette);
  }

  std::cout << "Selected calibration camera " << cam_id << " for mono VIO"
            << std::endl;
}

std::vector<basalt::X3DoubleSphere> getCalibrationDsCameras() {
  if (calib.intrinsics.size() != calib.resolution.size()) {
    std::cerr << "X3IO: DS remap requires matching calibration intrinsics and "
                 "resolutions, got "
              << calib.intrinsics.size() << " intrinsics and "
              << calib.resolution.size() << " resolutions" << std::endl;
    std::abort();
  }

  std::vector<basalt::X3DoubleSphere> result;
  result.reserve(calib.intrinsics.size());
  for (size_t cam_id = 0; cam_id < calib.intrinsics.size(); ++cam_id) {
    if (calib.intrinsics[cam_id].getName() != "ds") {
      std::cerr << "X3IO: calibration DS remap requires calibration camera "
                << cam_id << " to use ds intrinsics, got "
                << calib.intrinsics[cam_id].getName() << std::endl;
      std::abort();
    }

    const Eigen::VectorXd params = calib.intrinsics[cam_id].getParam();
    if (params.size() != 6) {
      std::cerr << "X3IO: DS calibration camera " << cam_id << " has "
                << params.size() << " parameters, expected 6" << std::endl;
      std::abort();
    }

    basalt::X3DoubleSphere ds;
    ds.width = calib.resolution[cam_id].x();
    ds.height = calib.resolution[cam_id].y();
    ds.fx = params[0];
    ds.fy = params[1];
    ds.cx = params[2];
    ds.cy = params[3];
    ds.xi = params[4];
    ds.alpha = params[5];
    result.emplace_back(ds);
  }
  return result;
}

std::vector<int> detectX3JpegPhysicalCams(const std::string& dataset_path_str) {
  const basalt::fs::path dataset_path(dataset_path_str);
  std::vector<int> result;
  for (int cam_index = 0; cam_index <= 1; ++cam_index) {
    const basalt::fs::path cam_dir =
        dataset_path / ("cam" + std::to_string(cam_index));
    if (basalt::fs::exists(cam_dir / "data.csv") &&
        basalt::fs::is_directory(cam_dir / "data")) {
      result.emplace_back(cam_index);
    }
  }

  if (result.empty()) {
    std::cerr << "X3JpegIO: no cam*/data.csv JPEG cameras found in "
              << dataset_path << std::endl;
    std::abort();
  }
  return result;
}

std::vector<basalt::X3DoubleSphere> getConfigDsCamerasForPhysicalCams(
    const std::vector<int>& physical_cam_indices) {
  if (vio_config.x3_remap_virtual_cameras.empty()) {
    std::cerr << "X3IO: --x3-remap true requires "
                 "config.x3_remap_virtual_cameras in the VIO config"
              << std::endl;
    std::abort();
  }

  std::vector<basalt::X3DoubleSphere> result;
  result.reserve(physical_cam_indices.size());
  for (const int physical_cam : physical_cam_indices) {
    if (physical_cam < 0 || static_cast<size_t>(physical_cam) >=
            vio_config.x3_remap_virtual_cameras.size()) {
      std::cerr << "X3IO: physical cam " << physical_cam
                << " has no config.x3_remap_virtual_cameras entry; got "
                << vio_config.x3_remap_virtual_cameras.size()
                << " configured camera(s)" << std::endl;
      std::abort();
    }

    const basalt::X3VirtualDsCameraConfig& cfg =
        vio_config.x3_remap_virtual_cameras[static_cast<size_t>(physical_cam)];
    basalt::X3DoubleSphere ds;
    ds.width = cfg.width;
    ds.height = cfg.height;
    ds.fx = cfg.fx;
    ds.fy = cfg.fy;
    ds.cx = cfg.cx;
    ds.cy = cfg.cy;
    ds.xi = cfg.xi;
    ds.alpha = cfg.alpha;
    result.emplace_back(ds);
  }

  return result;
}

void applyConfigDsCalibrationOverride(
    const std::vector<basalt::X3DoubleSphere>& ds_cameras) {
  if (ds_cameras.size() != calib.intrinsics.size() ||
      ds_cameras.size() != calib.resolution.size()) {
    std::cerr << "X3IO: config DS remap cameras must match the active "
                 "calibration camera count, got "
              << ds_cameras.size() << " virtual camera(s), "
              << calib.intrinsics.size() << " intrinsics, and "
              << calib.resolution.size() << " resolutions" << std::endl;
    std::abort();
  }

  for (size_t cam_id = 0; cam_id < ds_cameras.size(); ++cam_id) {
    const basalt::X3DoubleSphere& ds = ds_cameras[cam_id];
    Eigen::Matrix<double, 6, 1> params;
    params << ds.fx, ds.fy, ds.cx, ds.cy, ds.xi, ds.alpha;

    calib.intrinsics[cam_id] = basalt::GenericCamera<double>::fromString("ds");
    calib.intrinsics[cam_id].variant =
        basalt::DoubleSphereCamera<double>(params);
    calib.resolution[cam_id] = Eigen::Vector2i(ds.width, ds.height);

    std::cout << "X3IO: overriding active calibration cam " << cam_id
              << " with config DS intrinsics virtual=" << ds.width << "x"
              << ds.height << " fx=" << ds.fx << " fy=" << ds.fy
              << " cx=" << ds.cx << " cy=" << ds.cy << " xi=" << ds.xi
              << " alpha=" << ds.alpha << std::endl;
  }
}

void update_latest_gui_images(const basalt::VioVisualizationData::Ptr& data) {
  if (!data || !data->opt_flow_res || !data->opt_flow_res->input_images) return;

  std::lock_guard<std::mutex> lock(latest_gui_images_mutex);
  latest_gui_images_t_ns = data->opt_flow_res->input_images->t_ns;
  latest_gui_images = data->opt_flow_res->input_images->img_data;
}

std::vector<basalt::ImageData> get_latest_gui_images(int64_t t_ns) {
  std::lock_guard<std::mutex> lock(latest_gui_images_mutex);
  if (latest_gui_images_t_ns != t_ns) return {};
  return latest_gui_images;
}

basalt::ManagedImage<uint16_t>::Ptr make_gui_gray_image(size_t cam_id) {
  Eigen::Vector2i resolution(1, 1);
  if (cam_id < calib.resolution.size() && calib.resolution[cam_id].x() > 0 &&
      calib.resolution[cam_id].y() > 0) {
    resolution = calib.resolution[cam_id];
  }

  basalt::ManagedImage<uint16_t>::Ptr img(
      new basalt::ManagedImage<uint16_t>(resolution.x(), resolution.y()));
  std::fill(img->ptr, img->ptr + img->size(), uint16_t(32768));
  return img;
}

void set_gui_image(const std::shared_ptr<pangolin::ImageView>& image_view,
                   const basalt::ImageData& img_data) {
  if (!image_view || !img_data.img) return;

  pangolin::GlPixFormat fmt;
  fmt.glformat = GL_LUMINANCE;
  fmt.gltype = GL_UNSIGNED_SHORT;
  fmt.scalable_internal_format = GL_LUMINANCE16;

  image_view->SetImage(img_data.img->ptr, img_data.img->w, img_data.img->h,
                       img_data.img->pitch, fmt);
}

basalt::VioVisualizationData::Ptr get_vis_data_snapshot(int64_t t_ns) {
  std::lock_guard<std::mutex> lock(vis_map_mutex);
  auto it = vis_map.find(t_ns);
  if (it == vis_map.end()) return nullptr;
  return it->second;
}

basalt::VioVisualizationData::Ptr make_lightweight_vis_data(
    const basalt::VioVisualizationData::Ptr& data) {
  if (!data) return nullptr;

  basalt::VioVisualizationData::Ptr result(
      new basalt::VioVisualizationData(*data));
  if (data->opt_flow_res) {
    basalt::OpticalFlowResult::Ptr opt_flow(
        new basalt::OpticalFlowResult(*data->opt_flow_res));
    opt_flow->input_images.reset();
    result->opt_flow_res = opt_flow;
  }

  return result;
}

void store_vis_data_snapshot(const basalt::VioVisualizationData::Ptr& data) {
  basalt::VioVisualizationData::Ptr lightweight =
      make_lightweight_vis_data(data);
  if (!lightweight) return;

  std::lock_guard<std::mutex> lock(vis_map_mutex);
  const bool is_new = vis_map.find(lightweight->t_ns) == vis_map.end();
  vis_map[lightweight->t_ns] = lightweight;

  if (gui_vis_history == 0 || !is_new) return;

  vis_history_order.emplace_back(lightweight->t_ns);
  while (vis_history_order.size() > gui_vis_history) {
    const int64_t old_t_ns = vis_history_order.front();
    vis_history_order.pop_front();
    vis_map.unsafe_erase(old_t_ns);
  }
}

bool next_step() {
  std::lock_guard<std::mutex> lock(m);
  if (show_frame < int(vio_dataset->get_image_timestamps().size()) - 1) {
    show_frame = show_frame + 1;
    show_frame.Meta().gui_changed = true;
    input_cv.notify_one();
    return true;
  } else {
    return false;
  }
}

bool prev_step() {
  std::lock_guard<std::mutex> lock(m);
  if (show_frame > 1) {
    show_frame = show_frame - 1;
    show_frame.Meta().gui_changed = true;
    return true;
  } else {
    return false;
  }
}

void draw_plots() {
  plotter->ClearSeries();
  plotter->ClearMarkers();

  if (show_est_pos) {
    plotter->AddSeries("$0", "$4", pangolin::DrawingModeLine,
                       pangolin::Colour::Red(), "position x", &vio_data_log);
    plotter->AddSeries("$0", "$5", pangolin::DrawingModeLine,
                       pangolin::Colour::Green(), "position y", &vio_data_log);
    plotter->AddSeries("$0", "$6", pangolin::DrawingModeLine,
                       pangolin::Colour::Blue(), "position z", &vio_data_log);
  }

  if (show_est_vel) {
    plotter->AddSeries("$0", "$1", pangolin::DrawingModeLine,
                       pangolin::Colour::Red(), "velocity x", &vio_data_log);
    plotter->AddSeries("$0", "$2", pangolin::DrawingModeLine,
                       pangolin::Colour::Green(), "velocity y", &vio_data_log);
    plotter->AddSeries("$0", "$3", pangolin::DrawingModeLine,
                       pangolin::Colour::Blue(), "velocity z", &vio_data_log);
  }

  if (show_est_bg) {
    plotter->AddSeries("$0", "$7", pangolin::DrawingModeLine,
                       pangolin::Colour::Red(), "gyro bias x", &vio_data_log);
    plotter->AddSeries("$0", "$8", pangolin::DrawingModeLine,
                       pangolin::Colour::Green(), "gyro bias y", &vio_data_log);
    plotter->AddSeries("$0", "$9", pangolin::DrawingModeLine,
                       pangolin::Colour::Blue(), "gyro bias z", &vio_data_log);
  }

  if (show_est_ba) {
    plotter->AddSeries("$0", "$10", pangolin::DrawingModeLine,
                       pangolin::Colour::Red(), "accel bias x", &vio_data_log);
    plotter->AddSeries("$0", "$11", pangolin::DrawingModeLine,
                       pangolin::Colour::Green(), "accel bias y",
                       &vio_data_log);
    plotter->AddSeries("$0", "$12", pangolin::DrawingModeLine,
                       pangolin::Colour::Blue(), "accel bias z", &vio_data_log);
  }

  double t = vio_dataset->get_image_timestamps()[show_frame] * 1e-9;
  plotter->AddMarker(pangolin::Marker::Vertical, t, pangolin::Marker::Equal,
                     pangolin::Colour::White());
}

void drain_vio_plot_queue() {
  std::vector<float> vals;
  while (vio_plot_queue.try_pop(vals)) {
    vio_data_log.Log(vals);
  }
}

void alignButton() {
  std::vector<int64_t> local_vio_t_ns;
  Eigen::aligned_vector<Eigen::Vector3d> local_vio_t_w_i;
  {
    std::lock_guard<std::mutex> lock(vio_state_mutex);
    local_vio_t_ns = vio_t_ns;
    local_vio_t_w_i = vio_t_w_i;
  }
  basalt::alignSVD(local_vio_t_ns, local_vio_t_w_i, gt_t_ns, gt_t_w_i);
}

void writeTumTrajectoryPose(std::ostream& os, int64_t t_ns,
                            const Sophus::SE3d& pose) {
  const Eigen::Quaterniond q = pose.unit_quaternion();
  os << std::scientific << std::setprecision(18) << t_ns * 1e-9 << " "
     << pose.translation().x() << " " << pose.translation().y() << " "
     << pose.translation().z() << " " << q.x() << " " << q.y() << " " << q.z()
     << " " << q.w() << std::endl;
}

void saveTumGroundtruth() {
  const basalt::fs::path groundtruth_path =
      pathInRunOutputDir("groundtruth.txt");
  std::ofstream os(groundtruth_path.string());

  os << "# timestamp tx ty tz qx qy qz qw" << std::endl;

  for (size_t i = 0; i < gt_t_ns.size(); i++) {
    const Eigen::Vector3d& pos = gt_t_w_i[i];
    os << std::scientific << std::setprecision(18) << gt_t_ns[i] * 1e-9 << " "
       << pos.x() << " " << pos.y() << " " << pos.z() << " "
       << "0 0 0 1" << std::endl;
  }

  os.close();
}

void saveTrajectoryButton() {
  std::vector<int64_t> local_vio_t_ns;
  Eigen::aligned_vector<Sophus::SE3d> local_vio_T_w_i;
  {
    std::lock_guard<std::mutex> lock(vio_state_mutex);
    local_vio_t_ns = vio_t_ns;
    local_vio_T_w_i = vio_T_w_i;
  }

  if (tum_rgbd_fmt) {
    {
      const basalt::fs::path trajectory_path =
          pathInRunOutputDir("trajectory.txt");
      std::ofstream os(trajectory_path.string());

      os << "# timestamp tx ty tz qx qy qz qw" << std::endl;

      for (size_t i = 0; i < local_vio_t_ns.size(); i++) {
        writeTumTrajectoryPose(os, local_vio_t_ns[i], local_vio_T_w_i[i]);
      }

      os.close();
    }

    if (save_groundtruth) {
      saveTumGroundtruth();
    }

    std::cout << "Saved trajectory in TUM RGB-D Dataset format in "
        << pathInRunOutputDir("trajectory.txt").string() << std::endl;
  } else if (euroc_fmt) {
    const basalt::fs::path trajectory_path =
        pathInRunOutputDir("trajectory.csv");
    std::ofstream os(trajectory_path.string());

    os << "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w "
          "[],q_RS_x [],q_RS_y [],q_RS_z []"
       << std::endl;

    for (size_t i = 0; i < local_vio_t_ns.size(); i++) {
      const Sophus::SE3d& pose = local_vio_T_w_i[i];
      os << std::scientific << std::setprecision(18) << local_vio_t_ns[i] << ","
         << pose.translation().x() << "," << pose.translation().y() << ","
         << pose.translation().z() << "," << pose.unit_quaternion().w() << ","
         << pose.unit_quaternion().x() << "," << pose.unit_quaternion().y()
         << "," << pose.unit_quaternion().z() << std::endl;
    }

    std::cout << "Saved trajectory in Euroc Dataset format in "
              << trajectory_path.string() << std::endl;
  } else {
    const basalt::fs::path trajectory_path =
        pathInRunOutputDir("trajectory_kitti.txt");
    std::ofstream os(trajectory_path.string());

    for (size_t i = 0; i < local_vio_t_ns.size(); i++) {
      Eigen::Matrix<double, 3, 4> mat = local_vio_T_w_i[i].matrix3x4();
      os << std::scientific << std::setprecision(12) << mat.row(0) << " "
         << mat.row(1) << " " << mat.row(2) << " " << std::endl;
    }

    os.close();

    std::cout << "Saved trajectory in KITTI Dataset format in "
        << trajectory_path.string() << std::endl;
  }
}
