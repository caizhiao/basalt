/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <metaData.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <nlohmann/json.hpp>

#include <basalt/utils/filesystem.h>
#include <basalt/io/x3_offset_remap.h>

namespace {

namespace fs = basalt::fs;

constexpr double kGravity = 9.80665;
constexpr double kDefaultAccelNoiseStd = 0.10;
constexpr double kDefaultGyroNoiseStd = 0.010;
constexpr double kDefaultAccelBiasStd = 0.005;
constexpr double kDefaultGyroBiasStd = 0.0002;

struct Options {
  std::string dataset_path;
  std::string output_path;
  std::string config_path;
  std::string cam_index = "all";
  std::string input_layout = "auto";
  std::string stitched_cam_order = "auto";
  double resize_ratio = 0.25;
  std::string time_reference = "exposure_center";
  int64_t cam_time_offset_ns = 0;
  int jpeg_quality = 95;
  size_t max_frames = 0;
  int sample_step = 12;
  double valid_radius_ratio = 0.98;
  double max_theta_deg = 175.0;
  double robust_huber_px = 2.0;
  int max_iters = 60;
  bool overwrite = false;
  std::string camera_model = "kb4";
  int ds_width = 1280;
  int ds_height = 1280;
  std::string ds_mode = "ucm_like";
  double ds_xi = 0.0;
  double ds_alpha = 0.001;
  double ds_min_f = 120.0;
  double ds_max_f = 1800.0;
  int ds_valid_margin_px = 12;
  double ds_min_valid_fraction = 0.999;
  double ds_safety_scale = 1.02;
};

struct McapCalibrationProfile {
  bool enabled = false;
  double crop_width_ratio = 1.0;
  double crop_height_ratio = 1.0;
  bool has_T_imu_cam0 = false;
  Eigen::Quaterniond q_imu_cam0 = Eigen::Quaterniond::Identity();
  Eigen::Vector3d t_imu_cam0 = Eigen::Vector3d::Zero();
  std::array<double, 3> accel_noise_std = {
      kDefaultAccelNoiseStd, kDefaultAccelNoiseStd, kDefaultAccelNoiseStd};
  std::array<double, 3> gyro_noise_std = {
      kDefaultGyroNoiseStd, kDefaultGyroNoiseStd, kDefaultGyroNoiseStd};
  std::array<double, 3> accel_bias_std = {
      kDefaultAccelBiasStd, kDefaultAccelBiasStd, kDefaultAccelBiasStd};
  std::array<double, 3> gyro_bias_std = {
      kDefaultGyroBiasStd, kDefaultGyroBiasStd, kDefaultGyroBiasStd};
};

struct VideoSegment {
  fs::path video_path;
  int usable_frame_count = 0;
  int source_width = 0;
  int source_height = 0;
};

struct CameraExport {
  int cam_index = 0;
  std::vector<VideoSegment> segments;
  cv::Rect source_roi;
  bool use_source_roi = false;
  int usable_frame_count = 0;
};

struct X3V3Lens {
  double xi = 0.0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double yaw = 0.0;
  double pitch = 0.0;
  double roll = 0.0;
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double k3 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  int width = 0;
  int height = 0;
  int lens_type = 0;
};

struct TargetMapping {
  double crop_x = 0.0;
  double crop_y = 0.0;
  double crop_width = 0.0;
  double crop_height = 0.0;
  int target_width = 0;
  int target_height = 0;

  double scaleX() const { return target_width / crop_width; }
  double scaleY() const { return target_height / crop_height; }
};

struct FitSample {
  Eigen::Vector3d bearing;
  Eigen::Vector2d pixel;
};

struct FitErrorStats {
  double rms_px = 0.0;
  double median_px = 0.0;
  double max_px = 0.0;
};

struct Kb4FitResult {
  std::array<double, 8> params;
  size_t samples = 0;
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
  FitErrorStats initial_error;
  FitErrorStats final_error;
};

struct BasaltCameraExtrinsic {
  Eigen::Quaterniond q_i_c;
  Eigen::Vector3d t_i_c = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_i_c = Eigen::Matrix3d::Identity();
};

struct CalibrationDiagnostics {
  double relative_rotation_deg = std::numeric_limits<double>::quiet_NaN();
  double baseline_m = std::numeric_limits<double>::quiet_NaN();
};

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string jsonEscape(const std::string& s) {
  std::ostringstream os;
  for (const char c : s) {
    switch (c) {
      case '\\': os << "\\\\"; break;
      case '"': os << "\\\""; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default: os << c; break;
    }
  }
  return os.str();
}

McapCalibrationProfile loadMcapCalibrationProfile(const std::string& config_path) {
  McapCalibrationProfile profile;
  if (config_path.empty()) return profile;

  std::ifstream input(config_path);
  if (!input.is_open()) {
    throw std::runtime_error("Unable to open VIO config: " + config_path);
  }
  const nlohmann::json document = nlohmann::json::parse(input);
  const nlohmann::json& root = document.contains("value0")
                                   ? document.at("value0")
                                   : document;
  const auto crop_it = root.find("config.x3_mcap_calib_crop");
  if (crop_it == root.end()) {
    throw std::runtime_error(
        "--config-path must define config.x3_mcap_calib_crop for "
        "MCAP-compatible INSV export");
  }
  const double src_width = crop_it->at("src_width").get<double>();
  const double src_height = crop_it->at("src_height").get<double>();
  const double dst_width = crop_it->at("dst_width").get<double>();
  const double dst_height = crop_it->at("dst_height").get<double>();
  if (!(src_width > 0.0) || !(src_height > 0.0) || !(dst_width > 0.0) ||
      !(dst_height > 0.0) || dst_width > src_width ||
      dst_height > src_height) {
    throw std::runtime_error("Invalid config.x3_mcap_calib_crop");
  }
  profile.enabled = true;
  profile.crop_width_ratio = dst_width / src_width;
  profile.crop_height_ratio = dst_height / src_height;

  const auto extrinsic_it = root.find("config.x3_mcap_T_imu_cam0");
  if (extrinsic_it != root.end()) {
    profile.t_imu_cam0 = Eigen::Vector3d(
        extrinsic_it->at("px").get<double>(),
        extrinsic_it->at("py").get<double>(),
        extrinsic_it->at("pz").get<double>());
    profile.q_imu_cam0 = Eigen::Quaterniond(
        extrinsic_it->at("qw").get<double>(),
        extrinsic_it->at("qx").get<double>(),
        extrinsic_it->at("qy").get<double>(),
        extrinsic_it->at("qz").get<double>());
    if (!profile.t_imu_cam0.allFinite() ||
        !profile.q_imu_cam0.coeffs().allFinite() ||
        std::abs(profile.q_imu_cam0.norm() - 1.0) > 1e-6) {
      throw std::runtime_error("Invalid config.x3_mcap_T_imu_cam0");
    }
    profile.q_imu_cam0.normalize();
    profile.has_T_imu_cam0 = true;
  }

  const auto noise_it = root.find("config.x3_mcap_imu_noise");
  if (noise_it != root.end()) {
    const auto read = [&](const char* name, std::array<double, 3>& values) {
      values = noise_it->at(name).get<std::array<double, 3>>();
      for (double value : values) {
        if (!(value > 0.0) || !std::isfinite(value)) {
          throw std::runtime_error(std::string("Invalid config.x3_mcap_imu_noise.") + name);
        }
      }
    };
    read("accel_noise_std", profile.accel_noise_std);
    read("gyro_noise_std", profile.gyro_noise_std);
    read("accel_bias_std", profile.accel_bias_std);
    read("gyro_bias_std", profile.gyro_bias_std);
  }
  return profile;
}

std::vector<fs::path> listInsvFiles(const fs::path& path) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(path)) {
    if (!fs::is_regular_file(entry.status())) continue;
    const std::string ext = lower(entry.path().extension().string());
    if (ext == ".insv") files.emplace_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

fs::path selectVideoFile(const std::vector<fs::path>& files, int cam_index) {
  const std::string token = cam_index == 0 ? "_00_" : "_10_";
  for (const auto& p : files) {
    if (p.filename().string().find(token) != std::string::npos) return p;
  }
  if (cam_index >= 0 && static_cast<size_t>(cam_index) < files.size()) {
    return files[cam_index];
  }
  throw std::runtime_error("Unable to select X3 video for camera index " +
                           std::to_string(cam_index));
}

fs::path selectMetadataOwnerFile(const std::vector<fs::path>& files) {
  for (const auto& p : files) {
    if (p.filename().string().find("_00_") != std::string::npos) return p;
  }
  if (!files.empty()) return files.front();
  throw std::runtime_error("No .insv files found for X3 metadata");
}

void warnUnpairedInsvFiles(const std::vector<fs::path>& files) {
  std::vector<std::string> names;
  names.reserve(files.size());
  for (const auto& p : files) names.emplace_back(p.filename().string());

  for (const auto& name : names) {
    std::string counterpart = name;
    const size_t pos00 = counterpart.find("_00_");
    const size_t pos10 = counterpart.find("_10_");
    if (pos00 != std::string::npos) {
      counterpart.replace(pos00, 4, "_10_");
    } else if (pos10 != std::string::npos) {
      counterpart.replace(pos10, 4, "_00_");
    } else {
      continue;
    }
    if (std::find(names.begin(), names.end(), counterpart) == names.end()) {
      std::cout << "X3 export: warning: ignoring unpaired .insv file " << name
                << " (missing " << counterpart << ")" << std::endl;
    }
  }
}

std::vector<int> parseCamSelection(const std::string& selection) {
  if (lower(selection) == "all") return {0, 1};

  std::vector<int> result;
  std::stringstream ss(selection);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    const int idx = std::stoi(item);
    if (idx != 0 && idx != 1) {
      throw std::runtime_error("--x3-cam-index must be all, 0, 1, or 0,1");
    }
    if (std::find(result.begin(), result.end(), idx) == result.end()) {
      result.emplace_back(idx);
    }
  }
  if (result.empty()) {
    throw std::runtime_error("--x3-cam-index did not select any cameras");
  }
  std::sort(result.begin(), result.end());
  return result;
}

bool fileNameContains(const fs::path& path, const std::string& token) {
  return path.filename().string().find(token) != std::string::npos;
}

std::vector<int> parseManualStitchedCamOrder(const std::string& order) {
  std::vector<int> result;
  std::stringstream ss(order);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    result.emplace_back(std::stoi(item));
  }
  if (result.size() != 2 ||
      !((result[0] == 0 && result[1] == 1) ||
        (result[0] == 1 && result[1] == 0))) {
    throw std::runtime_error("--x3-stitched-cam-order must be auto, 0,1, or 1,0");
  }
  return result;
}

std::string stitchedCamOrderToString(const std::vector<int>& order) {
  if (order.size() != 2) {
    throw std::runtime_error("Resolved stitched camera order must contain two cameras");
  }
  return std::to_string(order[0]) + "," + std::to_string(order[1]);
}

std::vector<int> resolveStitchedCamOrder(
    const std::string& requested_order, const std::vector<X3V3Lens>& lenses) {
  const std::string order = lower(requested_order);
  if (order != "auto") return parseManualStitchedCamOrder(requested_order);

  std::vector<basalt::X3V3Lens> shared_lenses;
  shared_lenses.reserve(lenses.size());
  for (const auto& lens : lenses) {
    basalt::X3V3Lens shared;
    shared.xi = lens.xi;
    shared.fx = lens.fx;
    shared.fy = lens.fy;
    shared.cx = lens.cx;
    shared.cy = lens.cy;
    shared.yaw = lens.yaw;
    shared.pitch = lens.pitch;
    shared.roll = lens.roll;
    shared.tx = lens.tx;
    shared.ty = lens.ty;
    shared.tz = lens.tz;
    shared.k1 = lens.k1;
    shared.k2 = lens.k2;
    shared.k3 = lens.k3;
    shared.p1 = lens.p1;
    shared.p2 = lens.p2;
    shared.width = lens.width;
    shared.height = lens.height;
    shared.lens_type = lens.lens_type;
    shared_lenses.emplace_back(shared);
  }
  return basalt::resolveX3StitchedCamOrderByCx(shared_lenses);
}

cv::Rect stitchedRoiForCam(int cam_index, int source_width, int source_height,
                           const std::vector<int>& stitched_cam_order) {
  if (source_width <= 0 || source_height <= 0 || source_width % 2 != 0) {
    throw std::runtime_error("Invalid stitched video dimensions " +
                             std::to_string(source_width) + "x" +
                             std::to_string(source_height));
  }
  const int lens_width = source_width / 2;
  if (lens_width != source_height) {
    throw std::runtime_error("Stitched X3 layout expects two square fisheye "
                             "images, got source resolution " +
                             std::to_string(source_width) + "x" +
                             std::to_string(source_height));
  }

  const auto it =
      std::find(stitched_cam_order.begin(), stitched_cam_order.end(), cam_index);
  if (it == stitched_cam_order.end()) {
    throw std::runtime_error("Camera index " + std::to_string(cam_index) +
                             " is not present in stitched camera order");
  }
  const int position =
      static_cast<int>(std::distance(stitched_cam_order.begin(), it));
  return cv::Rect(position * lens_width, 0, lens_width, source_height);
}

std::string detectInputLayout(const std::string& requested_layout,
                              const std::vector<fs::path>& insv_files,
                              int first_video_width, int first_video_height,
                              size_t lens_count) {
  const std::string layout = lower(requested_layout);
  if (layout != "auto" && layout != "legacy_dual_file" &&
      layout != "dual_fisheye_stitched") {
    throw std::runtime_error(
        "--x3-input-layout must be auto, legacy_dual_file, or dual_fisheye_stitched");
  }
  if (layout != "auto") return layout;

  bool has_cam10_file = false;
  for (const auto& file : insv_files) {
    has_cam10_file = has_cam10_file || fileNameContains(file, "_10_");
  }

  if (!has_cam10_file && lens_count >= 2 && first_video_width > 0 &&
      first_video_height > 0 && first_video_width == 2 * first_video_height) {
    return "dual_fisheye_stitched";
  }
  return "legacy_dual_file";
}

int64_t roundToNs(double seconds) {
  return static_cast<int64_t>(std::llround(seconds * 1e9));
}

int64_t x3TimestampToNs(int64_t timestamp) { return timestamp * int64_t(1000); }

double medianRawDt(const std::vector<int64_t>& raw_ts) {
  if (raw_ts.size() < 2) return 0.0;
  std::vector<int64_t> dt;
  dt.reserve(raw_ts.size() - 1);
  for (size_t i = 1; i < raw_ts.size(); ++i) {
    const int64_t v = raw_ts[i] - raw_ts[i - 1];
    if (v > 0) dt.emplace_back(v);
  }
  if (dt.empty()) return 0.0;
  const size_t mid = dt.size() / 2;
  std::nth_element(dt.begin(), dt.begin() + mid, dt.end());
  return static_cast<double>(dt[mid]);
}

double imuRateHzFromRawTimestamps(const std::vector<int64_t>& raw_ts) {
  const double raw_dt = medianRawDt(raw_ts);
  if (!(raw_dt > 0.0)) return 0.0;
  return 1e6 / raw_dt;
}

double medianAccelNorm(const std::vector<GyroDataItem_t>& gyro_items) {
  std::vector<double> norms;
  norms.reserve(gyro_items.size());
  for (const auto& item : gyro_items) {
    Eigen::Vector3d a(item.acceleration[0], item.acceleration[1],
                      item.acceleration[2]);
    if (a.array().isFinite().all()) norms.emplace_back(a.norm());
  }
  if (norms.empty()) return 0.0;
  const size_t mid = norms.size() / 2;
  std::nth_element(norms.begin(), norms.begin() + mid, norms.end());
  return norms[mid];
}

double accelScaleFromMedianNorm(double median_norm) {
  if (median_norm > 0.5 && median_norm < 2.0) return kGravity;
  return 1.0;
}

void ensureOutputDirectory(const fs::path& output_path, bool overwrite) {
  if (fs::exists(output_path)) {
    if (!fs::is_directory(output_path)) {
      throw std::runtime_error("Output path exists and is not a directory: " +
                               output_path.string());
    }
    if (!overwrite && fs::directory_iterator(output_path) != fs::directory_iterator()) {
      throw std::runtime_error("Output directory is not empty; pass --overwrite to reuse it: " +
                               output_path.string());
    }
  } else {
    fs::create_directories(output_path);
  }
}

std::string frameFileName(size_t frame_id) {
  std::ostringstream oss;
  oss << std::setw(6) << std::setfill('0') << frame_id << ".jpg";
  return oss.str();
}

std::vector<X3V3Lens> parseV3Offset(const std::string& offset, std::string& flag) {
  std::vector<std::string> parts;
  std::stringstream ss(offset);
  std::string item;
  while (std::getline(ss, item, '_')) {
    if (!item.empty()) parts.emplace_back(item);
  }
  if (parts.empty()) throw std::runtime_error("Empty X3 V3 offset string");

  const int num_lenses = static_cast<int>(std::llround(std::stod(parts[0])));
  constexpr size_t kValuesPerLens = 19;
  const size_t min_count = 1 + static_cast<size_t>(num_lenses) * kValuesPerLens + 1;
  if (num_lenses <= 0 || parts.size() < min_count) {
    throw std::runtime_error("Malformed X3 V3 offset string: expected at least " +
                             std::to_string(min_count) + " fields, got " +
                             std::to_string(parts.size()));
  }

  std::vector<X3V3Lens> lenses;
  lenses.reserve(num_lenses);
  size_t idx = 1;
  for (int i = 0; i < num_lenses; ++i) {
    std::array<double, kValuesPerLens> v{};
    for (size_t j = 0; j < kValuesPerLens; ++j) v[j] = std::stod(parts[idx++]);
    X3V3Lens lens;
    lens.xi = v[0];
    lens.fx = v[1];
    lens.fy = v[2];
    lens.cx = v[3];
    lens.cy = v[4];
    lens.yaw = v[5];
    lens.pitch = v[6];
    lens.roll = v[7];
    lens.tx = v[8];
    lens.ty = v[9];
    lens.tz = v[10];
    lens.k1 = v[11];
    lens.k2 = v[12];
    lens.k3 = v[13];
    lens.p1 = v[14];
    lens.p2 = v[15];
    lens.width = static_cast<int>(std::llround(v[16]));
    lens.height = static_cast<int>(std::llround(v[17]));
    lens.lens_type = static_cast<int>(std::llround(v[18]));
    lenses.emplace_back(lens);
  }
  flag = parts.back();
  return lenses;
}

X3V3Lens scaleLensToImage(const X3V3Lens& lens, int width, int height) {
  if (lens.height <= 0 || width <= 0 || height <= 0) {
    throw std::runtime_error("Cannot scale X3 V3 lens with non-positive dimensions");
  }

  X3V3Lens out = lens;
  const double crop_size = static_cast<double>(lens.height);
  const double crop_x = lens.cx - 0.5 * crop_size;
  const double crop_y = lens.cy - 0.5 * crop_size;
  const double sx = static_cast<double>(width) / crop_size;
  const double sy = static_cast<double>(height) / crop_size;

  out.fx = lens.fx * sx;
  out.fy = lens.fy * sy;
  out.cx = (lens.cx - crop_x) * sx;
  out.cy = (lens.cy - crop_y) * sy;
  out.width = width;
  out.height = height;
  return out;
}

std::vector<X3V3Lens> scaleLensesToImage(const std::vector<X3V3Lens>& lenses,
                                         int width, int height) {
  std::vector<X3V3Lens> scaled;
  scaled.reserve(lenses.size());
  for (const auto& lens : lenses) {
    scaled.emplace_back(scaleLensToImage(lens, width, height));
  }
  return scaled;
}

std::vector<X3V3Lens> scaleLensesToMcapPixelDomain(
    const std::vector<X3V3Lens>& lenses, int width, int height,
    const McapCalibrationProfile& profile) {
  if (!profile.enabled) return scaleLensesToImage(lenses, width, height);
  std::vector<X3V3Lens> scaled;
  scaled.reserve(lenses.size());
  for (const X3V3Lens& lens : lenses) {
    if (lens.height <= 0) {
      throw std::runtime_error("Cannot scale X3 V3 lens with non-positive dimensions");
    }
    X3V3Lens out = lens;
    const double crop_width = lens.height * profile.crop_width_ratio;
    const double crop_height = lens.height * profile.crop_height_ratio;
    const double crop_x = lens.cx - 0.5 * crop_width;
    const double crop_y = lens.cy - 0.5 * crop_height;
    const double sx = static_cast<double>(width) / crop_width;
    const double sy = static_cast<double>(height) / crop_height;
    out.fx = lens.fx * sx;
    out.fy = lens.fy * sy;
    out.cx = (lens.cx - crop_x) * sx;
    out.cy = (lens.cy - crop_y) * sy;
    out.width = width;
    out.height = height;
    scaled.emplace_back(out);
  }
  return scaled;
}

std::string serializeV3Offset(const std::vector<X3V3Lens>& lenses,
                              const std::string& flag) {
  std::ostringstream os;
  os << std::setprecision(17);
  os << lenses.size();
  for (const auto& l : lenses) {
    os << '_' << l.xi << '_' << l.fx << '_' << l.fy << '_' << l.cx << '_'
       << l.cy << '_' << l.yaw << '_' << l.pitch << '_' << l.roll << '_'
       << l.tx << '_' << l.ty << '_' << l.tz << '_' << l.k1 << '_' << l.k2
       << '_' << l.k3 << '_' << l.p1 << '_' << l.p2 << '_' << l.width << '_'
       << l.height << '_' << l.lens_type;
  }
  os << '_' << flag;
  return os.str();
}

TargetMapping makeMapping(const X3V3Lens& lens, int target_width,
                          int target_height) {
  const double crop_size = static_cast<double>(lens.height);
  TargetMapping mapping;
  mapping.crop_width = crop_size;
  mapping.crop_height = crop_size;
  mapping.crop_x = lens.cx - 0.5 * crop_size;
  mapping.crop_y = lens.cy - 0.5 * crop_size;
  mapping.target_width = target_width;
  mapping.target_height = target_height;
  return mapping;
}

Eigen::Vector2d x3Distort(const X3V3Lens& lens, double xp, double yp) {
  const double r2 = xp * xp + yp * yp;
  const double r4 = r2 * r2;
  const double r6 = r4 * r2;
  const double radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6;
  const double xd = xp * radial + 2.0 * lens.p1 * xp * yp +
                    lens.p2 * (r2 + 2.0 * xp * xp);
  const double yd = yp * radial + 2.0 * lens.p2 * xp * yp +
                    lens.p1 * (r2 + 2.0 * yp * yp);
  return {xd, yd};
}

bool invertX3Distortion(const X3V3Lens& lens, double xd_target,
                        double yd_target, double& xp, double& yp) {
  xp = xd_target;
  yp = yd_target;
  constexpr double eps = 1e-6;
  for (int iter = 0; iter < 30; ++iter) {
    const Eigen::Vector2d d = x3Distort(lens, xp, yp);
    const double rx = d.x() - xd_target;
    const double ry = d.y() - yd_target;
    if (rx * rx + ry * ry < 1e-24) return true;

    const Eigen::Vector2d dx = x3Distort(lens, xp + eps, yp);
    const Eigen::Vector2d dy = x3Distort(lens, xp, yp + eps);
    const double j00 = (dx.x() - d.x()) / eps;
    const double j10 = (dx.y() - d.y()) / eps;
    const double j01 = (dy.x() - d.x()) / eps;
    const double j11 = (dy.y() - d.y()) / eps;
    const double det = j00 * j11 - j01 * j10;
    if (std::abs(det) < 1e-14) return false;

    double step_x = (-rx * j11 + j01 * ry) / det;
    double step_y = (j10 * rx - j00 * ry) / det;
    const double step_norm = std::hypot(step_x, step_y);
    if (step_norm > 0.5) {
      const double scale = 0.5 / step_norm;
      step_x *= scale;
      step_y *= scale;
    }
    xp += step_x;
    yp += step_y;
    if (step_x * step_x + step_y * step_y < 1e-24) return true;
  }

  const Eigen::Vector2d d = x3Distort(lens, xp, yp);
  return (d.x() - xd_target) * (d.x() - xd_target) +
             (d.y() - yd_target) * (d.y() - yd_target) <
         1e-16;
}

bool x3UnprojectTargetPixel(const X3V3Lens& lens, const TargetMapping& mapping,
                            double u, double v, Eigen::Vector3d& bearing) {
  const double u_src = mapping.crop_x + u / mapping.scaleX();
  const double v_src = mapping.crop_y + v / mapping.scaleY();
  const double xd = (u_src - lens.cx) / lens.fx;
  const double yd = (v_src - lens.cy) / lens.fy;

  double xp = 0.0;
  double yp = 0.0;
  if (!invertX3Distortion(lens, xd, yd, xp, yp)) return false;

  const double rho2 = xp * xp + yp * yp;
  const double a = rho2 + 1.0;
  const double b = 2.0 * rho2 * lens.xi;
  const double c = rho2 * lens.xi * lens.xi - 1.0;
  const double disc = b * b - 4.0 * a * c;
  if (disc < 0.0) return false;

  const double zs = (-b + std::sqrt(disc)) / (2.0 * a);
  const double scale = zs + lens.xi;
  bearing = Eigen::Vector3d(xp * scale, yp * scale, zs);
  const double norm = bearing.norm();
  if (!(norm > 0.0)) return false;
  bearing /= norm;
  return true;
}

Eigen::Vector2d kb4Project(const std::array<double, 8>& params,
                           const Eigen::Vector3d& bearing) {
  const double x = bearing.x();
  const double y = bearing.y();
  const double z = bearing.z();
  const double r = std::hypot(x, y);
  if (r < 1e-12) return {params[2], params[3]};

  const double theta = std::atan2(r, z);
  const double theta2 = theta * theta;
  double d = (((params[7] * theta2 + params[6]) * theta2 + params[5]) *
                  theta2 +
              params[4]) *
                 theta2 +
             1.0;
  d *= theta;
  const double mx = x * d / r;
  const double my = y * d / r;
  return {params[0] * mx + params[2], params[1] * my + params[3]};
}

std::vector<FitSample> buildSamples(const X3V3Lens& lens,
                                    const TargetMapping& mapping,
                                    const Options& options) {
  std::vector<FitSample> samples;
  const double cx_t = (lens.cx - mapping.crop_x) * mapping.scaleX();
  const double cy_t = (lens.cy - mapping.crop_y) * mapping.scaleY();
  const double radius = 0.5 * std::min(mapping.target_width, mapping.target_height) *
                        options.valid_radius_ratio;
  const double max_theta = options.max_theta_deg * M_PI / 180.0;
  const double half = 0.5 * options.sample_step;

  for (double y = half; y < mapping.target_height; y += options.sample_step) {
    for (double x = half; x < mapping.target_width; x += options.sample_step) {
      if ((x - cx_t) * (x - cx_t) + (y - cy_t) * (y - cy_t) >
          radius * radius) {
        continue;
      }
      Eigen::Vector3d bearing;
      if (!x3UnprojectTargetPixel(lens, mapping, x, y, bearing)) continue;
      const double theta = std::atan2(std::hypot(bearing.x(), bearing.y()),
                                      bearing.z());
      if (theta > max_theta) continue;
      samples.push_back({bearing, Eigen::Vector2d(x, y)});
    }
  }
  return samples;
}

double robustWeight(double norm, double huber_px) {
  if (huber_px <= 0.0 || norm <= huber_px) return 1.0;
  return huber_px / norm;
}

double evaluateCost(const std::array<double, 8>& params,
                    const std::vector<FitSample>& samples, double huber_px) {
  double cost = 0.0;
  for (const auto& sample : samples) {
    const Eigen::Vector2d proj = kb4Project(params, sample.bearing);
    const double n = (proj - sample.pixel).norm();
    if (huber_px > 0.0 && n > huber_px) {
      cost += huber_px * (n - 0.5 * huber_px);
    } else {
      cost += 0.5 * n * n;
    }
  }
  return cost;
}

FitErrorStats evaluateErrorStats(const std::array<double, 8>& params,
                                 const std::vector<FitSample>& samples) {
  FitErrorStats stats;
  if (samples.empty()) return stats;

  std::vector<double> errors;
  errors.reserve(samples.size());
  double sum2 = 0.0;
  for (const auto& sample : samples) {
    const Eigen::Vector2d proj = kb4Project(params, sample.bearing);
    const double e = (proj - sample.pixel).norm();
    errors.emplace_back(e);
    sum2 += e * e;
    stats.max_px = std::max(stats.max_px, e);
  }

  stats.rms_px = std::sqrt(sum2 / static_cast<double>(errors.size()));
  const size_t mid = errors.size() / 2;
  std::nth_element(errors.begin(), errors.begin() + mid, errors.end());
  stats.median_px = errors[mid];
  return stats;
}

bool solveLinearSystem(std::array<std::array<double, 8>, 8> a,
                       std::array<double, 8> b, std::array<double, 8>& x) {
  constexpr int n = 8;
  std::array<std::array<double, n + 1>, n> aug{};
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) aug[i][j] = a[i][j];
    aug[i][n] = b[i];
  }

  for (int col = 0; col < n; ++col) {
    int pivot = col;
    for (int r = col + 1; r < n; ++r) {
      if (std::abs(aug[r][col]) > std::abs(aug[pivot][col])) pivot = r;
    }
    if (std::abs(aug[pivot][col]) < 1e-20) return false;
    if (pivot != col) std::swap(aug[pivot], aug[col]);

    const double inv_pivot = 1.0 / aug[col][col];
    for (int j = col; j <= n; ++j) aug[col][j] *= inv_pivot;

    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double factor = aug[r][col];
      if (factor == 0.0) continue;
      for (int j = col; j <= n; ++j) aug[r][j] -= factor * aug[col][j];
    }
  }

  for (int i = 0; i < n; ++i) x[i] = aug[i][n];
  return true;
}

Kb4FitResult fitKb4(const X3V3Lens& lens,
                    const TargetMapping& mapping,
                    const Options& options) {
  const std::vector<FitSample> samples = buildSamples(lens, mapping, options);
  if (samples.size() < 16) {
    throw std::runtime_error("Not enough V3 samples to fit KB4 intrinsics");
  }

  std::array<double, 8> params = {lens.fx * mapping.scaleX(),
                                  lens.fy * mapping.scaleY(),
                                  (lens.cx - mapping.crop_x) * mapping.scaleX(),
                                  (lens.cy - mapping.crop_y) * mapping.scaleY(),
                                  0.0,
                                  0.0,
                                  0.0,
                                  0.0};
  const std::array<double, 8> eps = {1e-3, 1e-3, 1e-3, 1e-3,
                                    1e-6, 1e-6, 1e-6, 1e-6};
  double damping = 1e-3;
  double current_cost = evaluateCost(params, samples, options.robust_huber_px);
  const double initial_cost = current_cost;
  const FitErrorStats initial_error = evaluateErrorStats(params, samples);
  int iterations = 0;

  for (int iter = 0; iter < options.max_iters; ++iter) {
    iterations = iter + 1;
    std::array<std::array<double, 8>, 8> h{};
    std::array<double, 8> g{};

    std::vector<Eigen::Vector2d> projections;
    projections.reserve(samples.size());
    for (const auto& sample : samples) {
      projections.emplace_back(kb4Project(params, sample.bearing));
    }

    std::array<std::vector<Eigen::Vector2d>, 8> jacobians;
    for (int j = 0; j < 8; ++j) {
      jacobians[j].reserve(samples.size());
      std::array<double, 8> p2 = params;
      p2[j] += eps[j];
      for (size_t i = 0; i < samples.size(); ++i) {
        jacobians[j].emplace_back(
            (kb4Project(p2, samples[i].bearing) - projections[i]) / eps[j]);
      }
    }

    for (size_t i = 0; i < samples.size(); ++i) {
      const Eigen::Vector2d residual = projections[i] - samples[i].pixel;
      const double w = robustWeight(residual.norm(), options.robust_huber_px);
      for (int a = 0; a < 8; ++a) {
        g[a] += w * jacobians[a][i].dot(residual);
        for (int b = a; b < 8; ++b) {
          h[a][b] += w * jacobians[a][i].dot(jacobians[b][i]);
        }
      }
    }

    for (int a = 0; a < 8; ++a) {
      for (int b = 0; b < a; ++b) h[a][b] = h[b][a];
      h[a][a] += damping * std::max(1.0, h[a][a]);
    }

    std::array<double, 8> rhs{};
    for (int i = 0; i < 8; ++i) rhs[i] = -g[i];
    std::array<double, 8> delta{};
    if (!solveLinearSystem(h, rhs, delta)) {
      damping *= 10.0;
      continue;
    }

    std::array<double, 8> candidate = params;
    double delta_norm2 = 0.0;
    for (int i = 0; i < 8; ++i) {
      candidate[i] += delta[i];
      delta_norm2 += delta[i] * delta[i];
    }
    const double candidate_cost =
        evaluateCost(candidate, samples, options.robust_huber_px);
    if (std::isfinite(candidate_cost) && candidate_cost < current_cost) {
      params = candidate;
      current_cost = candidate_cost;
      damping = std::max(damping * 0.3, 1e-12);
      if (std::sqrt(delta_norm2) < 1e-9) break;
    } else {
      damping *= 10.0;
    }
  }

  return {params,
          samples.size(),
          iterations,
          initial_cost,
          current_cost,
          initial_error,
          evaluateErrorStats(params, samples)};
}

double degToRad(double deg) { return deg * M_PI / 180.0; }

Eigen::Matrix3d rotX(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << 1.0, 0.0, 0.0,
       0.0, c, -s,
       0.0, s, c;
  return r;
}

Eigen::Matrix3d rotY(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << c, 0.0, s,
       0.0, 1.0, 0.0,
       -s, 0.0, c;
  return r;
}

Eigen::Matrix3d rotZ(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << c, -s, 0.0,
       s, c, 0.0,
       0.0, 0.0, 1.0;
  return r;
}

Eigen::Matrix3d legacyRImuBody() {
  Eigen::Matrix3d r;
  r << 0.0, 0.0, -1.0,
       0.0, 1.0, 0.0,
       1.0, 0.0, 0.0;
  return r;
}

double rotationAngleDeg(const Eigen::Matrix3d& R) {
  const double c = std::max(-1.0, std::min(1.0, (R.trace() - 1.0) * 0.5));
  return std::acos(c) * 180.0 / M_PI;
}

Eigen::Matrix3d legacyV3BodyToCameraRotation(const X3V3Lens& lens) {
  return rotZ(degToRad(lens.yaw)) * rotY(degToRad(lens.pitch)) *
         rotX(degToRad(lens.roll));
}

Eigen::Matrix3d v3BodyToCameraRotation(const X3V3Lens& lens,
                                       size_t physical_cam_id,
                                       size_t num_lenses) {
  Eigen::Matrix3d R_body_to_cam =
      rotY(degToRad(lens.pitch + 90.0)) * rotZ(degToRad(lens.yaw)) *
      rotX(degToRad(lens.roll));

  // Insta360 V3 offset applies this extra rotation to the first lens in a
  // dual-lens camera. Without it the two X3 lenses appear nearly co-facing.
  if (num_lenses == 2 && physical_cam_id == 0) {
    R_body_to_cam = R_body_to_cam * rotZ(M_PI);
  }

  return R_body_to_cam;
}

Eigen::Matrix3d adjustedRImuBody(const std::vector<X3V3Lens>& lenses) {
  if (lenses.empty()) {
    throw std::runtime_error("Cannot compute IMU/body rotation without lenses");
  }

  // cam1+IMU mono VIO was validated with the legacy V3 rotation formula. Anchor
  // the IMU/body compensation to that same T_imu_cam, then use the documented
  // V3 rotation formula for every camera so the dual-lens relative rotation is
  // still back-to-back.
  const size_t reference_cam_id = lenses.size() > 1 ? 1 : 0;
  const X3V3Lens& reference_lens = lenses.at(reference_cam_id);
  const Eigen::Matrix3d R_legacy_body_to_cam =
      legacyV3BodyToCameraRotation(reference_lens);
  const Eigen::Matrix3d R_doc_body_to_cam = v3BodyToCameraRotation(
      reference_lens, reference_cam_id, lenses.size());
  return legacyRImuBody() * R_legacy_body_to_cam.transpose() *
         R_doc_body_to_cam;
}

BasaltCameraExtrinsic v3LensToBasaltTic(const X3V3Lens& lens,
                                        size_t physical_cam_id,
                                        size_t num_lenses,
                                        const Eigen::Matrix3d& R_imu_body) {
  BasaltCameraExtrinsic result;
  const Eigen::Matrix3d R_body_to_cam =
      v3BodyToCameraRotation(lens, physical_cam_id, num_lenses);

  // Basalt T_imu_cam maps camera coordinates into the IMU frame. V3 offset
  // rotations are body-to-camera; R_imu_body aligns the offset body frame with
  // the IMU frame used by Basalt.
  result.R_i_c = R_imu_body * R_body_to_cam.transpose();

  if (physical_cam_id == 0) {
    result.t_i_c.setZero();
  } else {
    // V3 T_0-n is the cam0 optical center expressed in camera-n coordinates.
    const Eigen::Vector3d T_0_n(lens.tx, lens.ty, lens.tz);
    result.t_i_c = -result.R_i_c * T_0_n;
  }

  result.q_i_c = Eigen::Quaterniond(result.R_i_c).normalized();
  return result;
}

void validateCameraSelection(const std::vector<CameraExport>& cameras,
                             const std::vector<X3V3Lens>& lenses) {
  for (const auto& camera : cameras) {
    if (camera.cam_index < 0 ||
        static_cast<size_t>(camera.cam_index) >= lenses.size()) {
      throw std::runtime_error("Camera index " +
                               std::to_string(camera.cam_index) +
                               " is outside V3 lens count " +
                               std::to_string(lenses.size()));
    }
  }
}


basalt::X3V3Lens toSharedLens(const X3V3Lens& lens) {
  basalt::X3V3Lens out;
  out.xi = lens.xi;
  out.fx = lens.fx;
  out.fy = lens.fy;
  out.cx = lens.cx;
  out.cy = lens.cy;
  out.yaw = lens.yaw;
  out.pitch = lens.pitch;
  out.roll = lens.roll;
  out.tx = lens.tx;
  out.ty = lens.ty;
  out.tz = lens.tz;
  out.k1 = lens.k1;
  out.k2 = lens.k2;
  out.k3 = lens.k3;
  out.p1 = lens.p1;
  out.p2 = lens.p2;
  out.width = lens.width;
  out.height = lens.height;
  out.lens_type = lens.lens_type;
  return out;
}

basalt::X3FocalSearchOptions makeDsFocalSearchOptions(const Options& options) {
  basalt::X3FocalSearchOptions search;
  search.min_f = options.ds_min_f;
  search.max_f = options.ds_max_f;
  search.valid_margin_px = options.ds_valid_margin_px;
  search.min_valid_fraction = options.ds_min_valid_fraction;
  search.safety_scale = options.ds_safety_scale;
  return search;
}

struct CameraIntrinsicsOut {
  bool is_ds = false;
  Kb4FitResult kb4;
  basalt::X3DoubleSphere ds;
  double ds_valid_fraction = 0.0;
};

CalibrationDiagnostics writeCalibrationJson(
    const fs::path& output_path, const std::vector<CameraExport>& cameras,
    const std::vector<X3V3Lens>& lenses, int src_width, int src_height,
    int target_width, int target_height, double imu_update_rate_hz,
    int64_t cam_time_offset_ns, const Options& options,
    const McapCalibrationProfile& profile) {
  validateCameraSelection(cameras, lenses);
  const Eigen::Matrix3d R_imu_body = adjustedRImuBody(lenses);
  std::cout << "X3 export: R_imu_body rows=[" << R_imu_body.row(0) << "] ["
            << R_imu_body.row(1) << "] [" << R_imu_body.row(2) << "]"
            << std::endl;

  std::ofstream os(output_path / "calibration.json");
  if (!os.is_open()) throw std::runtime_error("Unable to write calibration.json");

  Options fit_options = options;
  if (profile.enabled) {
    fit_options.sample_step = 12;
    fit_options.valid_radius_ratio = 0.92;
    fit_options.max_theta_deg = 175.0;
    fit_options.robust_huber_px = 0.0;
    fit_options.max_iters = 60;
  }

  std::vector<CameraIntrinsicsOut> intrinsics;
  std::vector<BasaltCameraExtrinsic> extrinsics;
  intrinsics.reserve(cameras.size());
  extrinsics.reserve(cameras.size());

  for (const auto& camera : cameras) {
    const size_t physical_cam_id = static_cast<size_t>(camera.cam_index);
    const X3V3Lens& lens = lenses.at(physical_cam_id);

    CameraIntrinsicsOut intr;
    if (options.camera_model == "kb4") {
      intr.kb4 = fitKb4(lens, makeMapping(lens, target_width, target_height),
                        fit_options);
      const auto& fit = intr.kb4;
      std::cout << "KB4 fit cam" << camera.cam_index << ": samples="
                << fit.samples << " iterations=" << fit.iterations
                << " initial_rms_px=" << fit.initial_error.rms_px
                << " final_rms_px=" << fit.final_error.rms_px
                << " median_px=" << fit.final_error.median_px
                << " max_px=" << fit.final_error.max_px
                << " robust_cost=" << fit.initial_cost << "->" << fit.final_cost
                << std::endl;
    } else if (options.camera_model == "ds_remap") {
      intr.is_ds = true;
      const basalt::X3V3Lens raw_lens = basalt::scaleX3LensToImage(
          toSharedLens(lens), src_width, src_height);
      intr.ds = basalt::makeDefaultX3DoubleSphere(
          raw_lens, target_width, target_height, options.ds_mode, options.ds_xi,
          options.ds_alpha);
      const basalt::X3FocalSearchOptions search =
          makeDsFocalSearchOptions(options);
      intr.ds = basalt::chooseX3DoubleSphereFocal(
          intr.ds, raw_lens, Eigen::Matrix3d::Identity(), search);
      const basalt::X3RemapMaps maps = basalt::buildX3OffsetToDsRemap(
          raw_lens, intr.ds, Eigen::Matrix3d::Identity(), search.valid_margin_px);
      intr.ds_valid_fraction = maps.valid_fraction;
      std::cout << "DS remap cam" << camera.cam_index << ": raw=" << src_width
                << "x" << src_height << " virtual=" << intr.ds.width << "x"
                << intr.ds.height << " fx=" << intr.ds.fx
                << " fy=" << intr.ds.fy << " cx=" << intr.ds.cx
                << " cy=" << intr.ds.cy << " xi=" << intr.ds.xi
                << " alpha=" << intr.ds.alpha
                << " valid_fraction=" << intr.ds_valid_fraction << std::endl;
    } else {
      throw std::runtime_error("Unsupported --x3-camera-model: " +
                               options.camera_model);
    }

    intrinsics.emplace_back(intr);
    BasaltCameraExtrinsic extrinsic =
        v3LensToBasaltTic(lens, physical_cam_id, lenses.size(), R_imu_body);
    std::cout << "X3 export: cam" << camera.cam_index
              << " raw_T_0_n=" << lens.tx << " " << lens.ty << " "
              << lens.tz
              << " T_imu_cam_translation=" << extrinsic.t_i_c.transpose()
              << " q_xyzw=" << extrinsic.q_i_c.x() << " "
              << extrinsic.q_i_c.y() << " " << extrinsic.q_i_c.z() << " "
              << extrinsic.q_i_c.w() << std::endl;
    extrinsics.emplace_back(extrinsic);
  }

  if (profile.has_T_imu_cam0) {
    if (extrinsics.size() != 2 || cameras[0].cam_index != 0 ||
        cameras[1].cam_index != 1) {
      throw std::runtime_error(
          "config.x3_mcap_T_imu_cam0 requires exporting physical cams 0,1");
    }
    const Eigen::Matrix3d relative_R =
        extrinsics[0].R_i_c.transpose() * extrinsics[1].R_i_c;
    const Eigen::Vector3d relative_t = extrinsics[0].R_i_c.transpose() *
        (extrinsics[1].t_i_c - extrinsics[0].t_i_c);
    extrinsics[0].R_i_c = profile.q_imu_cam0.toRotationMatrix();
    extrinsics[0].t_i_c = profile.t_imu_cam0;
    extrinsics[0].q_i_c = profile.q_imu_cam0;
    extrinsics[1].R_i_c = extrinsics[0].R_i_c * relative_R;
    extrinsics[1].t_i_c =
        extrinsics[0].t_i_c + extrinsics[0].R_i_c * relative_t;
    extrinsics[1].q_i_c = Eigen::Quaterniond(extrinsics[1].R_i_c).normalized();
    std::cout << "X3 export: extrinsic source=config anchor; T_imu_cam0 "
              << extrinsics[0].t_i_c.transpose() << std::endl;
  }

  CalibrationDiagnostics diagnostics;
  if (extrinsics.size() >= 2) {
    diagnostics.relative_rotation_deg =
        rotationAngleDeg(extrinsics[0].R_i_c.transpose() * extrinsics[1].R_i_c);
    diagnostics.baseline_m =
        (extrinsics[1].t_i_c - extrinsics[0].t_i_c).norm();
    const Eigen::Vector3d t_cam0_cam1 = extrinsics[0].R_i_c.transpose() *
                                        (extrinsics[1].t_i_c -
                                         extrinsics[0].t_i_c);
    const Eigen::Vector3d t_cam1_cam0 = extrinsics[1].R_i_c.transpose() *
                                        (extrinsics[0].t_i_c -
                                         extrinsics[1].t_i_c);

    std::cout << "X3 export: calibration relative_rotation_deg="
              << diagnostics.relative_rotation_deg
              << " baseline_m=" << diagnostics.baseline_m
              << " T_cam0_cam1_translation_cam0="
              << t_cam0_cam1.transpose()
              << " T_cam1_cam0_translation_cam1="
              << t_cam1_cam0.transpose() << std::endl;

    if (diagnostics.relative_rotation_deg < 150.0 ||
        diagnostics.relative_rotation_deg > 210.0) {
      throw std::runtime_error(
          "X3 dual-camera V3 extrinsics sanity check failed: relative "
          "rotation is " +
          std::to_string(diagnostics.relative_rotation_deg) +
          " deg, expected a back-to-back rig near 180 deg");
    }

    if (!std::isfinite(diagnostics.baseline_m) ||
        diagnostics.baseline_m < 0.005 || diagnostics.baseline_m > 0.10) {
      throw std::runtime_error(
          "X3 dual-camera V3 extrinsics sanity check failed: baseline is " +
          std::to_string(diagnostics.baseline_m) + " m");
    }
  }

  os << std::setprecision(17);
  os << "{\n  \"value0\": {\n";
  os << "    \"T_imu_cam\": [\n";
  for (size_t i = 0; i < extrinsics.size(); ++i) {
    const Eigen::Quaterniond& q = extrinsics[i].q_i_c;
    const Eigen::Vector3d& t = extrinsics[i].t_i_c;
    os << "      {\"px\": " << t.x() << ", \"py\": " << t.y()
       << ", \"pz\": " << t.z() << ", \"qx\": " << q.x()
       << ", \"qy\": " << q.y() << ", \"qz\": " << q.z()
       << ", \"qw\": " << q.w() << "}";
    os << (i + 1 == extrinsics.size() ? "\n" : ",\n");
  }
  os << "    ],\n";

  os << "    \"intrinsics\": [\n";
  for (size_t i = 0; i < intrinsics.size(); ++i) {
    if (intrinsics[i].is_ds) {
      const auto& ds = intrinsics[i].ds;
      os << "      {\"camera_type\": \"ds\", \"intrinsics\": {"
         << "\"fx\": " << ds.fx << ", \"fy\": " << ds.fy
         << ", \"cx\": " << ds.cx << ", \"cy\": " << ds.cy
         << ", \"xi\": " << ds.xi << ", \"alpha\": " << ds.alpha
         << "}}";
    } else {
      const auto& p = intrinsics[i].kb4.params;
      os << "      {\"camera_type\": \"kb4\", \"intrinsics\": {"
         << "\"fx\": " << p[0] << ", \"fy\": " << p[1]
         << ", \"cx\": " << p[2] << ", \"cy\": " << p[3]
         << ", \"k1\": " << p[4] << ", \"k2\": " << p[5]
         << ", \"k3\": " << p[6] << ", \"k4\": " << p[7]
         << "}}";
    }
    os << (i + 1 == intrinsics.size() ? "\n" : ",\n");
  }
  os << "    ],\n";

  os << "    \"resolution\": [\n";
  for (size_t i = 0; i < cameras.size(); ++i) {
    os << "      [" << target_width << ", " << target_height << "]";
    os << (i + 1 == cameras.size() ? "\n" : ",\n");
  }
  os << "    ],\n";

  os << "    \"calib_accel_bias\": [0, 0, 0, 0, 0, 0, 0, 0, 0],\n";
  os << "    \"calib_gyro_bias\": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],\n";
  os << "    \"imu_update_rate\": " << imu_update_rate_hz << ",\n";
  const auto write_noise = [&](const char* name,
                               const std::array<double, 3>& values) {
    os << "    \"" << name << "\": [" << values[0] << ", " << values[1]
       << ", " << values[2] << "],\n";
  };
  write_noise("accel_noise_std", profile.accel_noise_std);
  write_noise("gyro_noise_std", profile.gyro_noise_std);
  write_noise("accel_bias_std", profile.accel_bias_std);
  write_noise("gyro_bias_std", profile.gyro_bias_std);
  os << "    \"cam_time_offset_ns\": " << cam_time_offset_ns << ",\n";
  os << "    \"vignette\": []\n";
  os << "  }\n}\n";

  std::cout << "Wrote calibration to " << (output_path / "calibration.json")
            << std::endl;
  return diagnostics;
}

void writeV3OffsetFile(const fs::path& output_path, const std::string& v3_offset) {
  std::ofstream os(output_path / "x3_v3_offset.txt");
  if (!os.is_open()) throw std::runtime_error("Unable to write x3_v3_offset.txt");
  os << v3_offset << '\n';
}


void writeV3OffsetJson(const fs::path& output_path,
                       const std::vector<X3V3Lens>& lenses,
                       const std::string& v3_flag) {
  std::ofstream os(output_path / "x3_v3_offset.json");
  if (!os.is_open()) {
    throw std::runtime_error("Unable to write x3_v3_offset.json");
  }

  os << std::setprecision(17);
  os << "{\n  \"v3_flag\": \"" << jsonEscape(v3_flag) << "\",\n";
  os << "  \"lenses\": [\n";
  for (size_t i = 0; i < lenses.size(); ++i) {
    const auto& l = lenses[i];
    os << "    {"
       << "\"cam_index\": " << i
       << ", \"xi\": " << l.xi
       << ", \"fx\": " << l.fx
       << ", \"fy\": " << l.fy
       << ", \"cx\": " << l.cx
       << ", \"cy\": " << l.cy
       << ", \"yaw\": " << l.yaw
       << ", \"pitch\": " << l.pitch
       << ", \"roll\": " << l.roll
       << ", \"tx\": " << l.tx
       << ", \"ty\": " << l.ty
       << ", \"tz\": " << l.tz
       << ", \"k1\": " << l.k1
       << ", \"k2\": " << l.k2
       << ", \"k3\": " << l.k3
       << ", \"p1\": " << l.p1
       << ", \"p2\": " << l.p2
       << ", \"width\": " << l.width
       << ", \"height\": " << l.height
       << ", \"lens_type\": " << l.lens_type
       << "}";
    os << (i + 1 == lenses.size() ? "\n" : ",\n");
  }
  os << "  ]\n}\n";
}

cv::Mat resizeForExport(const cv::Mat& frame, int target_width,
                        int target_height,
                        const McapCalibrationProfile& profile) {
  cv::Mat color;
  if (frame.channels() == 4) {
    cv::cvtColor(frame, color, cv::COLOR_BGRA2BGR);
  } else if (frame.channels() == 1) {
    cv::cvtColor(frame, color, cv::COLOR_GRAY2BGR);
  } else {
    color = frame;
  }

  cv::Mat cropped = color;
  if (profile.enabled) {
    const int crop_width = std::clamp(
        static_cast<int>(std::llround(color.cols * profile.crop_width_ratio)),
        1, color.cols);
    const int crop_height = std::clamp(
        static_cast<int>(std::llround(color.rows * profile.crop_height_ratio)),
        1, color.rows);
    const int crop_x = (color.cols - crop_width) / 2;
    const int crop_y = (color.rows - crop_height) / 2;
    cropped = color(cv::Rect(crop_x, crop_y, crop_width, crop_height));
  }

  if (cropped.cols == target_width && cropped.rows == target_height) {
    return cropped.clone();
  }
  cv::Mat resized;
  cv::resize(cropped, resized, cv::Size(target_width, target_height), 0.0, 0.0,
             cv::INTER_AREA);
  return resized;
}

int findUsableFrameCount(cv::VideoCapture& cap, int reported_frame_count,
                         const fs::path& video_path) {
  cv::Mat tail_frame;
  const int min_tail_probe = std::max(0, reported_frame_count - 64);
  for (int i = reported_frame_count - 1; i >= min_tail_probe; --i) {
    cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(i));
    if (cap.read(tail_frame) && !tail_frame.empty()) {
      cap.set(cv::CAP_PROP_POS_FRAMES, 0.0);
      return i + 1;
    }
  }
  throw std::runtime_error("Unable to validate readable tail frames for " +
                           video_path.string());
}

VideoSegment probeVideoSegment(const fs::path& video_path, double* fps_out) {
  cv::VideoCapture probe(video_path.string(), cv::CAP_ANY);
  if (!probe.isOpened()) {
    throw std::runtime_error("OpenCV cannot open " + video_path.string());
  }

  const int reported_frame_count =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_COUNT)));
  const double fps = probe.get(cv::CAP_PROP_FPS);
  const int width =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_WIDTH)));
  const int height =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_HEIGHT)));
  if (reported_frame_count <= 0 || !(fps > 0.0) || width <= 0 || height <= 0) {
    throw std::runtime_error("Invalid video metadata for " + video_path.string());
  }

  VideoSegment segment;
  segment.video_path = video_path;
  segment.source_width = width;
  segment.source_height = height;
  segment.usable_frame_count =
      findUsableFrameCount(probe, reported_frame_count, video_path);
  if (segment.usable_frame_count != reported_frame_count) {
    std::cout << video_path.filename().string()
              << ": trimming unreadable tail frames reported="
              << reported_frame_count
              << " usable=" << segment.usable_frame_count << std::endl;
  }
  if (fps_out) *fps_out = fps;
  return segment;
}

std::vector<int64_t> buildImageTimestamps(
    int frame_count, double fps, const ins_metadata::MetaDataParser& parser,
    const std::vector<RawTimelapseItem_t>& frame_time_items,
    const std::map<int64_t, double>& exposure_by_t_ns,
    const Options& options,
    std::map<int64_t, int64_t>& exposure_by_image_t_ns) {
  const bool use_metadata_frame_times =
      static_cast<int>(frame_time_items.size()) >= frame_count;
  const int64_t first_frame_ns =
      use_metadata_frame_times
          ? x3TimestampToNs(frame_time_items.front().timestamp)
          : x3TimestampToNs(parser.GetFirstTimeStamp());

  std::vector<int64_t> timestamps;
  timestamps.reserve(frame_count);
  for (int i = 0; i < frame_count; ++i) {
    int64_t frame_t_ns = use_metadata_frame_times
                             ? x3TimestampToNs(frame_time_items[i].timestamp)
                             : first_frame_ns + roundToNs(i / fps);

    double exposure_s = 0.0;
    const auto exp_it = exposure_by_t_ns.find(frame_t_ns);
    if (exp_it != exposure_by_t_ns.end()) exposure_s = exp_it->second;

    if (options.time_reference == "exposure_center") {
      frame_t_ns += roundToNs(exposure_s * 0.5);
    }
    frame_t_ns += options.cam_time_offset_ns;

    const int64_t exposure_ns = roundToNs(exposure_s);

    if (!timestamps.empty() && frame_t_ns <= timestamps.back()) {
      frame_t_ns = timestamps.back() + 1;
    }
    exposure_by_image_t_ns[frame_t_ns] = exposure_ns;
    timestamps.emplace_back(frame_t_ns);
  }
  return timestamps;
}

void writeImuCsv(const fs::path& output_path,
                 const std::vector<GyroDataItem_t>& gyro_items) {
  fs::create_directories(output_path / "imu0");
  std::ofstream os(output_path / "imu0" / "data.csv");
  if (!os.is_open()) throw std::runtime_error("Unable to write imu0/data.csv");

  const double accel_scale = accelScaleFromMedianNorm(medianAccelNorm(gyro_items));
  os << "#timestamp [ns],gyro_x [rad/s],gyro_y [rad/s],gyro_z [rad/s],"
        "accel_x [m/s^2],accel_y [m/s^2],accel_z [m/s^2]\n";

  int64_t last_t_ns = std::numeric_limits<int64_t>::min();
  size_t written = 0;
  for (const auto& item : gyro_items) {
    const int64_t t_ns = x3TimestampToNs(item.timestamp);
    if (t_ns <= last_t_ns) continue;
    last_t_ns = t_ns;

    os << t_ns << ',' << std::setprecision(17) << item.rotation[0] << ','
       << item.rotation[1] << ',' << item.rotation[2] << ','
       << accel_scale * item.acceleration[0] << ','
       << accel_scale * item.acceleration[1] << ','
       << accel_scale * item.acceleration[2] << '\n';
    ++written;
  }
  std::cout << "Wrote " << written << " IMU samples to "
            << (output_path / "imu0" / "data.csv") << std::endl;
}

size_t exportCamera(const CameraExport& camera, const fs::path& output_path,
                    const std::vector<int64_t>& timestamps,
                    const std::map<int64_t, int64_t>& exposure_by_image_t_ns,
                    const Options& options, const McapCalibrationProfile& profile,
                    int export_width, int export_height, int& dst_width,
                    int& dst_height) {
  const fs::path cam_dir = output_path / ("cam" + std::to_string(camera.cam_index));
  const fs::path data_dir = cam_dir / "data";
  fs::create_directories(data_dir);

  std::ofstream data_csv(cam_dir / "data.csv");
  std::ofstream exposure_csv(cam_dir / "exposure.csv");
  if (!data_csv.is_open() || !exposure_csv.is_open()) {
    throw std::runtime_error("Unable to write camera CSV files for cam" +
                             std::to_string(camera.cam_index));
  }
  data_csv << "#timestamp [ns],filename\n";
  exposure_csv << "#timestamp [ns],exposure [ns]\n";

  const std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY,
                                        options.jpeg_quality};
  const size_t frame_limit =
      options.max_frames > 0 ? std::min(options.max_frames, timestamps.size())
                             : timestamps.size();

  size_t written = 0;
  for (const auto& segment : camera.segments) {
    if (written >= frame_limit) break;

    cv::VideoCapture cap(segment.video_path.string(), cv::CAP_ANY);
    if (!cap.isOpened()) {
      throw std::runtime_error("OpenCV cannot open " + segment.video_path.string());
    }

    for (int segment_frame = 0;
         segment_frame < segment.usable_frame_count && written < frame_limit;
         ++segment_frame) {
      cv::Mat frame;
      if (!cap.read(frame) || frame.empty()) {
        std::cout << "cam" << camera.cam_index << ": stopped at unreadable frame "
                  << segment_frame << " from " << segment.video_path << std::endl;
        break;
      }

      cv::Mat camera_frame;
      if (camera.use_source_roi) {
        if (camera.source_roi.x < 0 || camera.source_roi.y < 0 ||
            camera.source_roi.x + camera.source_roi.width > frame.cols ||
            camera.source_roi.y + camera.source_roi.height > frame.rows) {
          throw std::runtime_error("Camera ROI is outside frame for " +
                                   segment.video_path.string());
        }
        camera_frame = frame(camera.source_roi);
      } else {
        camera_frame = frame;
      }

      cv::Mat resized = resizeForExport(camera_frame, export_width, export_height,
                                        profile);
      dst_width = resized.cols;
      dst_height = resized.rows;

      const std::string filename = frameFileName(written);
      const fs::path image_path = data_dir / filename;
      if (!cv::imwrite(image_path.string(), resized, jpeg_params)) {
        throw std::runtime_error("Failed to write JPEG: " + image_path.string());
      }

      const int64_t t_ns = timestamps[written];
      data_csv << t_ns << ',' << filename << '\n';

      const auto exp_it = exposure_by_image_t_ns.find(t_ns);
      const int64_t exposure_ns =
          exp_it == exposure_by_image_t_ns.end() ? 0 : exp_it->second;
      exposure_csv << t_ns << ',' << exposure_ns << '\n';

      ++written;
      if (written % 100 == 0) {
        std::cout << "cam" << camera.cam_index << ": wrote " << written
                  << " frames" << std::endl;
      }
    }
  }

  std::cout << "cam" << camera.cam_index << ": wrote " << written
            << " JPEG frames to " << data_dir << std::endl;
  return written;
}

void writeDatasetManifest(const fs::path& output_path, const Options& options,
                          const std::vector<CameraExport>& cameras,
                          const std::string& input_layout,
                          const std::string& resolved_stitched_cam_order,
                          int src_width, int src_height, int lens_src_width,
                          int lens_src_height, int dst_width, int dst_height,
                          double fps, size_t imu_count, size_t image_count,
                          const fs::path& metadata_file,
                          const std::string& camera_type,
                          const std::string& firmware,
                          const std::string& serial_number,
                          const std::string& v3_flag,
                          const CalibrationDiagnostics& calibration_diagnostics,
                          const McapCalibrationProfile& profile) {
  std::ofstream os(output_path / "dataset.json");
  if (!os.is_open()) throw std::runtime_error("Unable to write dataset.json");

  os << std::setprecision(17);
  os << "{\n";
  os << "  \"dataset_type\": \"x3_jpeg\",\n";
  os << "  \"source_dataset_path\": \"" << jsonEscape(options.dataset_path) << "\",\n";
  os << "  \"metadata_file\": \"" << jsonEscape(metadata_file.string()) << "\",\n";
  os << "  \"camera_type\": \"" << jsonEscape(camera_type) << "\",\n";
  os << "  \"calibration_camera_model\": \"" << jsonEscape(options.camera_model) << "\",\n";
  os << "  \"calibration_profile\": \""
     << (profile.enabled ? "x3_mcap_compatible" : "native_insv")
     << "\",\n";
  os << "  \"calibration_config_path\": \""
     << jsonEscape(options.config_path) << "\",\n";
  os << "  \"camera_order\": [\"back\", \"front\"],\n";
  os << "  \"physical_cam0\": \"back\",\n";
  os << "  \"T_imu_cam_direction\": \"camera_to_imu\",\n";
  os << "  \"mcap_crop_ratio\": [" << profile.crop_width_ratio << ", "
     << profile.crop_height_ratio << "],\n";
  os << "  \"input_layout\": \"" << jsonEscape(input_layout) << "\",\n";
  os << "  \"stitched_cam_order\": \"" << jsonEscape(options.stitched_cam_order) << "\",\n";
  os << "  \"resolved_stitched_cam_order\": \""
     << jsonEscape(resolved_stitched_cam_order) << "\",\n";
  os << "  \"firmware\": \"" << jsonEscape(firmware) << "\",\n";
  os << "  \"serial_number\": \"" << jsonEscape(serial_number) << "\",\n";
  os << "  \"v3_offset_file\": \"x3_v3_offset.txt\",\n";
  os << "  \"v3_offset_flag\": \"" << jsonEscape(v3_flag) << "\",\n";
  os << "  \"extrinsics_conversion\": "
        "\"v3_pdf_Ry_pitch_plus_90_Rz_yaw_Rx_roll_dual_cam0_Rz_180_plus_cam1_anchored_R_imu_body\",\n";
  os << "  \"v3_relative_rotation_deg\": ";
  if (std::isfinite(calibration_diagnostics.relative_rotation_deg)) {
    os << calibration_diagnostics.relative_rotation_deg;
  } else {
    os << "null";
  }
  os << ",\n";
  os << "  \"v3_baseline_m\": ";
  if (std::isfinite(calibration_diagnostics.baseline_m)) {
    os << calibration_diagnostics.baseline_m;
  } else {
    os << "null";
  }
  os << ",\n";
  os << "  \"resize_ratio\": " << options.resize_ratio << ",\n";
  os << "  \"time_reference\": \"" << options.time_reference << "\",\n";
  os << "  \"cam_time_offset_ns\": " << options.cam_time_offset_ns << ",\n";
  os << "  \"fps\": " << fps << ",\n";
  os << "  \"source_resolution\": [" << src_width << ", " << src_height
     << "],\n";
  os << "  \"lens_source_resolution\": [" << lens_src_width << ", "
     << lens_src_height << "],\n";
  os << "  \"image_resolution\": [" << dst_width << ", " << dst_height
     << "],\n";
  os << "  \"num_images_per_camera\": " << image_count << ",\n";
  os << "  \"num_imu_samples\": " << imu_count << ",\n";
  os << "  \"cameras\": [\n";
  for (size_t i = 0; i < cameras.size(); ++i) {
    const auto& camera = cameras[i];
    os << "    {\"cam_index\": " << camera.cam_index
       << ", \"usable_frame_count\": " << camera.usable_frame_count;
    if (camera.use_source_roi) {
      os << ", \"source_roi\": [" << camera.source_roi.x << ", "
         << camera.source_roi.y << ", " << camera.source_roi.width << ", "
         << camera.source_roi.height << "]";
    } else {
      os << ", \"source_roi\": null";
    }
    os << ", \"segments\": [";
    for (size_t j = 0; j < camera.segments.size(); ++j) {
      const auto& segment = camera.segments[j];
      os << "{\"video\": \"" << jsonEscape(segment.video_path.string())
         << "\", \"source_resolution\": [" << segment.source_width << ", "
         << segment.source_height << "], \"usable_frame_count\": "
         << segment.usable_frame_count << "}";
      os << (j + 1 == camera.segments.size() ? "" : ", ");
    }
    os << "]}";
    os << (i + 1 == cameras.size() ? "\n" : ",\n");
  }
  os << "  ]\n";
  os << "}\n";
}

int run(const Options& options) {
  if (options.resize_ratio <= 0.0 || options.resize_ratio > 1.0) {
    throw std::runtime_error("--x3-resize-ratio must be in (0, 1]");
  }
  if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
    throw std::runtime_error("--jpeg-quality must be in [1, 100]");
  }
  if (options.sample_step <= 0) {
    throw std::runtime_error("--sample-step must be positive");
  }
  if (options.time_reference != "exposure_center" &&
      options.time_reference != "frame_pts") {
    throw std::runtime_error("--x3-time-reference must be exposure_center or frame_pts");
  }
  if (options.camera_model != "kb4" && options.camera_model != "ds_remap") {
    throw std::runtime_error("--x3-camera-model must be kb4 or ds_remap");
  }
  if (options.ds_width <= 0 || options.ds_height <= 0) {
    throw std::runtime_error("--x3-ds-width/height must be positive");
  }

  const McapCalibrationProfile profile =
      loadMcapCalibrationProfile(options.config_path);
  const fs::path dataset_path(options.dataset_path);
  const fs::path output_path(options.output_path);
  if (!fs::exists(dataset_path)) {
    throw std::runtime_error("Dataset path does not exist: " +
                             dataset_path.string());
  }
  ensureOutputDirectory(output_path, options.overwrite);

  std::vector<fs::path> insv_files;
  if (fs::is_regular_file(dataset_path)) {
    if (lower(dataset_path.extension().string()) != ".insv") {
      throw std::runtime_error("Dataset file is not an .insv file: " +
                               dataset_path.string());
    }
    insv_files.emplace_back(dataset_path);
  } else if (fs::is_directory(dataset_path)) {
    insv_files = listInsvFiles(dataset_path);
  } else {
    throw std::runtime_error("Dataset path is not a file or directory: " +
                             dataset_path.string());
  }
  if (insv_files.empty()) {
    throw std::runtime_error("No .insv files found in " + dataset_path.string());
  }
  const fs::path metadata_file = selectMetadataOwnerFile(insv_files);
  auto parser = std::make_shared<ins_metadata::MetaDataParser>();
  if (!parser->Parse(metadata_file.string())) {
    throw std::runtime_error("Failed to parse metadata from " + metadata_file.string());
  }

  const std::string v3_offset = parser->GetV3Offset();
  if (v3_offset.empty()) {
    throw std::runtime_error("Metadata does not contain a V3 offset: " +
                             metadata_file.string());
  }
  std::string v3_flag;
  const std::vector<X3V3Lens> lenses = parseV3Offset(v3_offset, v3_flag);

  std::vector<GyroDataItem_t> gyro_items;
  std::vector<ExposureDataItem_t> exposure_items;
  std::vector<RawTimelapseItem_t> frame_time_items;
  parser->GetGyroData(gyro_items);
  parser->GetExposureData(exposure_items);
  parser->GetTimelapsePtsData(frame_time_items);
  if (gyro_items.empty()) throw std::runtime_error("Metadata contains no IMU samples");

  std::map<int64_t, double> exposure_by_t_ns;
  for (const auto& item : exposure_items) {
    exposure_by_t_ns[x3TimestampToNs(item.timestamp)] = item.shutter_speed_s;
  }

  double first_video_fps = 0.0;
  const VideoSegment first_video = probeVideoSegment(insv_files.front(), &first_video_fps);
  const std::string input_layout = detectInputLayout(
      options.input_layout, insv_files, first_video.source_width,
      first_video.source_height, lenses.size());
  const std::vector<int> selected_cam_indices = parseCamSelection(options.cam_index);
  std::string resolved_stitched_cam_order = "n/a";

  std::vector<CameraExport> cameras;
  double fps = 0.0;
  int src_width = 0;
  int src_height = 0;
  int lens_src_width = 0;
  int lens_src_height = 0;
  int frame_count = 0;

  if (input_layout == "legacy_dual_file") {
    warnUnpairedInsvFiles(insv_files);
    frame_count = std::numeric_limits<int>::max();

    for (const int cam_index : selected_cam_indices) {
      double camera_fps = 0.0;
      VideoSegment segment =
          probeVideoSegment(selectVideoFile(insv_files, cam_index), &camera_fps);
      if (fps == 0.0) {
        fps = camera_fps;
        src_width = segment.source_width;
        src_height = segment.source_height;
        lens_src_width = segment.source_width;
        lens_src_height = segment.source_height;
      } else if (std::abs(camera_fps - fps) > 1e-6 ||
                 segment.source_width != src_width ||
                 segment.source_height != src_height) {
        throw std::runtime_error("Legacy dual-file X3 videos have inconsistent metadata");
      }

      CameraExport camera;
      camera.cam_index = cam_index;
      camera.segments.emplace_back(segment);
      camera.use_source_roi = false;
      camera.usable_frame_count = segment.usable_frame_count;
      cameras.emplace_back(camera);
      frame_count = std::min(frame_count, camera.usable_frame_count);
    }
  } else if (input_layout == "dual_fisheye_stitched") {
    if (lenses.size() < 2) {
      throw std::runtime_error(
          "dual_fisheye_stitched input requires at least two V3 offset lenses");
    }
    const std::vector<int> stitched_cam_order =
        resolveStitchedCamOrder(options.stitched_cam_order, lenses);
    resolved_stitched_cam_order = stitchedCamOrderToString(stitched_cam_order);
    for (const auto& file : insv_files) {
      if (fileNameContains(file, "_10_")) {
        throw std::runtime_error(
            "dual_fisheye_stitched input should contain only stitched _00_ segments; found " +
            file.string());
      }
    }

    std::vector<VideoSegment> stitched_segments;
    for (size_t segment_idx = 0; segment_idx < insv_files.size(); ++segment_idx) {
      double segment_fps = 0.0;
      VideoSegment segment;
      if (segment_idx == 0) {
        segment = first_video;
        segment_fps = first_video_fps;
      } else {
        segment = probeVideoSegment(insv_files[segment_idx], &segment_fps);
      }
      if (fps == 0.0) {
        fps = segment_fps;
        src_width = segment.source_width;
        src_height = segment.source_height;
      } else if (std::abs(segment_fps - fps) > 1e-6 ||
                 segment.source_width != src_width ||
                 segment.source_height != src_height) {
        throw std::runtime_error("Stitched X3 segments have inconsistent video metadata");
      }
      stitched_segments.emplace_back(segment);
      frame_count += segment.usable_frame_count;
    }

    const cv::Rect first_roi =
        stitchedRoiForCam(selected_cam_indices.front(), src_width, src_height,
                          stitched_cam_order);
    lens_src_width = first_roi.width;
    lens_src_height = first_roi.height;
    for (const int cam_index : selected_cam_indices) {
      CameraExport camera;
      camera.cam_index = cam_index;
      camera.segments = stitched_segments;
      camera.source_roi =
          stitchedRoiForCam(cam_index, src_width, src_height, stitched_cam_order);
      camera.use_source_roi = true;
      camera.usable_frame_count = frame_count;
      cameras.emplace_back(camera);
    }
  } else {
    throw std::runtime_error("Unsupported X3 input layout: " + input_layout);
  }

  if (cameras.empty() || frame_count <= 0 || !(fps > 0.0) || src_width <= 0 ||
      src_height <= 0 || lens_src_width <= 0 || lens_src_height <= 0) {
    throw std::runtime_error("Failed to initialize X3 export video layout");
  }

  const int export_width = std::max(
      1, static_cast<int>(std::llround(lens_src_width * options.resize_ratio)));
  const int export_height = std::max(
      1, static_cast<int>(std::llround(lens_src_height * options.resize_ratio)));
  const int target_width =
      options.camera_model == "ds_remap" ? options.ds_width : export_width;
  const int target_height =
      options.camera_model == "ds_remap" ? options.ds_height : export_height;

  const std::vector<X3V3Lens> export_lenses = scaleLensesToMcapPixelDomain(
      lenses, export_width, export_height, profile);
  writeV3OffsetFile(output_path, serializeV3Offset(export_lenses, v3_flag));
  writeV3OffsetJson(output_path, export_lenses, v3_flag);

  std::vector<int64_t> raw_imu_ts;
  raw_imu_ts.reserve(gyro_items.size());
  for (const auto& item : gyro_items) raw_imu_ts.emplace_back(item.timestamp);
  const double imu_rate_hz = imuRateHzFromRawTimestamps(raw_imu_ts);
  if (!(imu_rate_hz > 0.0)) {
    throw std::runtime_error("Unable to estimate IMU update rate from metadata");
  }

  std::cout << "X3 export: metadata=" << metadata_file
            << " input_layout=" << input_layout << " frames=" << frame_count
            << " fps=" << fps << " source=" << src_width << "x" << src_height
            << " lens_source=" << lens_src_width << "x" << lens_src_height
            << " export=" << export_width << "x" << export_height
            << " calib=" << target_width << "x" << target_height
            << " imu_samples=" << gyro_items.size()
            << " imu_raw_median_dt=" << medianRawDt(raw_imu_ts)
            << " imu_rate_hz=" << imu_rate_hz
            << " camera_type=" << parser->GetCameraType()
            << " serial=" << parser->GetSerialNumber() << std::endl;

  const CalibrationDiagnostics calibration_diagnostics = writeCalibrationJson(
      output_path, cameras, export_lenses, export_width, export_height, target_width,
      target_height, imu_rate_hz, options.cam_time_offset_ns, options, profile);

  std::map<int64_t, int64_t> exposure_by_image_t_ns;
  const std::vector<int64_t> image_timestamps = buildImageTimestamps(
      frame_count, fps, *parser, frame_time_items, exposure_by_t_ns, options,
      exposure_by_image_t_ns);

  writeImuCsv(output_path, gyro_items);

  int dst_width = 0;
  int dst_height = 0;
  size_t min_images = std::numeric_limits<size_t>::max();
  for (const auto& camera : cameras) {
    min_images = std::min(min_images,
                          exportCamera(camera, output_path, image_timestamps,
                                       exposure_by_image_t_ns, options, profile, export_width,
                                       export_height, dst_width, dst_height));
  }

  writeDatasetManifest(output_path, options, cameras, input_layout,
                       resolved_stitched_cam_order, src_width,
                       src_height, lens_src_width, lens_src_height, dst_width,
                       dst_height, fps, gyro_items.size(), min_images,
                       metadata_file, parser->GetCameraType(),
                       parser->GetFireWareVersion(), parser->GetSerialNumber(),
                       v3_flag, calibration_diagnostics, profile);
  std::cout << "Wrote dataset manifest to " << (output_path / "dataset.json")
            << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  CLI::App app{"Export Insta360 X3 .insv videos to resized color JPEG frames plus IMU metadata and auto-generated Basalt calibration."};
  app.add_option("--dataset-path", options.dataset_path,
                 "Directory containing X3 .insv files")
      ->required();
  app.add_option("--output-path", options.output_path,
                 "Output directory for decoded dataset")
      ->required();
  app.add_option("--config-path", options.config_path,
                 "Optional VIO config; enables MCAP-compatible crop, extrinsic anchor, and IMU noise");
  app.add_option("--x3-cam-index", options.cam_index,
                 "Camera index to export: all, 0, 1, or 0,1");
  app.add_option("--x3-input-layout", options.input_layout,
                 "Input video layout: auto, legacy_dual_file, or dual_fisheye_stitched");
  app.add_option("--x3-stitched-cam-order", options.stitched_cam_order,
                 "Physical camera order in stitched frames from left to right: auto, 0,1, or 1,0");
  app.add_option("--x3-resize-ratio", options.resize_ratio,
                 "Resize ratio applied before writing JPEG images and calibration");
  app.add_option("--x3-time-reference", options.time_reference,
                 "Image timestamp mode: exposure_center or frame_pts");
  app.add_option("--x3-cam-time-offset-ns", options.cam_time_offset_ns,
                 "Additional camera-to-IMU time offset in nanoseconds");
  app.add_option("--jpeg-quality", options.jpeg_quality,
                 "JPEG quality in [1, 100]");
  app.add_option("--max-frames", options.max_frames,
                 "Optional frame limit for testing; 0 exports all frames");
  app.add_option("--sample-step", options.sample_step,
                 "Pixel sampling step used to fit KB4 intrinsics from V3 offset");
  app.add_option("--valid-radius-ratio", options.valid_radius_ratio,
                 "Valid fisheye radius ratio used for KB4 fitting");
  app.add_option("--max-theta-deg", options.max_theta_deg,
                 "Maximum bearing angle used for KB4 fitting");
  app.add_option("--robust-huber-px", options.robust_huber_px,
                 "Huber threshold in pixels used for KB4 fitting");
  app.add_option("--max-iters", options.max_iters,
                 "Maximum LM iterations used for KB4 fitting");
  app.add_option("--x3-camera-model", options.camera_model,
                 "Calibration model to write: kb4 or ds_remap");
  app.add_option("--x3-ds-width", options.ds_width,
                 "Virtual DoubleSphere remap image width for ds_remap");
  app.add_option("--x3-ds-height", options.ds_height,
                 "Virtual DoubleSphere remap image height for ds_remap");
  app.add_option("--x3-ds-mode", options.ds_mode,
                 "Virtual DS parameter mode: ucm_like, safe_default, or manual");
  app.add_option("--x3-ds-xi", options.ds_xi,
                 "Manual virtual DS xi when --x3-ds-mode=manual");
  app.add_option("--x3-ds-alpha", options.ds_alpha,
                 "Virtual DS alpha; used directly for ucm_like/manual");
  app.add_option("--x3-ds-min-f", options.ds_min_f,
                 "Minimum focal length for virtual DS focal search");
  app.add_option("--x3-ds-max-f", options.ds_max_f,
                 "Maximum focal length for virtual DS focal search");
  app.add_option("--x3-ds-valid-margin-px", options.ds_valid_margin_px,
                 "Raw-image margin required for valid remap pixels");
  app.add_option("--x3-ds-min-valid-fraction", options.ds_min_valid_fraction,
                 "Minimum sampled valid fraction during DS focal search");
  app.add_option("--x3-ds-safety-scale", options.ds_safety_scale,
                 "Scale applied to the chosen DS focal length");
  app.add_flag("--overwrite", options.overwrite,
               "Allow writing into a non-empty output directory");

  try {
    app.parse(argc, argv);
    return run(options);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  } catch (const std::exception& e) {
    std::cerr << "basalt_x3_export: " << e.what() << std::endl;
    return 1;
  }
}
