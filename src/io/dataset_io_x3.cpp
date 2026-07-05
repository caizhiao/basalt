/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <basalt/io/dataset_io_x3.h>

#include <metaData.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace basalt {

struct X3VideoCapture {
  cv::VideoCapture value;
};

namespace {

X3IO::Options g_x3_options;

constexpr double kGravity = 9.80665;

void validateX3RemapOffsetLens(const X3V3Lens& lens, const std::string& context) {
  if (!(lens.fx > 0.0) || !(lens.fy > 0.0) || lens.width <= 0 ||
      lens.height <= 0) {
    std::cerr << context << ": invalid X3 remap offset lens fx=" << lens.fx
              << " fy=" << lens.fy << " size=" << lens.width << "x"
              << lens.height << std::endl;
    std::abort();
  }

  const double focal_ratio = lens.fx / lens.fy;
  if (lens.width == lens.height &&
      (focal_ratio < 0.75 || focal_ratio > 1.33)) {
    std::cerr << context
              << ": inconsistent resized X3 offset lens for square input; "
              << "fx/fy=" << focal_ratio << " fx=" << lens.fx
              << " fy=" << lens.fy << " cx=" << lens.cx
              << " cy=" << lens.cy << " size=" << lens.width << "x"
              << lens.height
              << ". This usually means x3_v3_offset was resized with full-frame "
                 "11904x5952 scaling instead of the fisheye square crop. "
                 "Regenerate the dataset with the fixed basalt_x3_export."
              << std::endl;
    std::abort();
  }
}

std::vector<fs::path> listInsvFiles(const fs::path& path) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(path)) {
    if (!fs::is_regular_file(entry.status())) continue;
    fs::path p = entry.path();
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".insv") files.emplace_back(p);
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
  throw std::runtime_error("Unable to select X3 video for cam index " +
                           std::to_string(cam_index));
}

fs::path selectMetadataOwnerFile(const std::vector<fs::path>& files) {
  for (const auto& p : files) {
    if (p.filename().string().find("_00_") != std::string::npos) return p;
  }
  if (!files.empty()) return files.front();
  throw std::runtime_error("No .insv files found for X3 metadata");
}

int64_t roundToNs(double seconds) {
  return static_cast<int64_t>(std::llround(seconds * 1e9));
}

int64_t x3TimestampToNs(int64_t timestamp) {
  return timestamp * int64_t(1000);
}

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

double medianDtNs(const Eigen::aligned_vector<GyroData>& gyro_data) {
  if (gyro_data.size() < 2) return 0.0;
  std::vector<int64_t> dt;
  dt.reserve(gyro_data.size() - 1);
  for (size_t i = 1; i < gyro_data.size(); ++i) {
    const int64_t v = gyro_data[i].timestamp_ns - gyro_data[i - 1].timestamp_ns;
    if (v > 0) dt.emplace_back(v);
  }
  if (dt.empty()) return 0.0;
  const size_t mid = dt.size() / 2;
  std::nth_element(dt.begin(), dt.begin() + mid, dt.end());
  return static_cast<double>(dt[mid]);
}

void makeStrictlyIncreasing(Eigen::aligned_vector<GyroData>& gyro_data,
                            Eigen::aligned_vector<AccelData>& accel_data) {
  Eigen::aligned_vector<GyroData> gyro_filtered;
  Eigen::aligned_vector<AccelData> accel_filtered;

  int64_t last_t_ns = std::numeric_limits<int64_t>::min();
  for (size_t i = 0; i < gyro_data.size() && i < accel_data.size(); ++i) {
    if (gyro_data[i].timestamp_ns <= last_t_ns) continue;
    if (accel_data[i].timestamp_ns != gyro_data[i].timestamp_ns) continue;

    gyro_filtered.emplace_back(gyro_data[i]);
    accel_filtered.emplace_back(accel_data[i]);
    last_t_ns = gyro_data[i].timestamp_ns;
  }

  const size_t dropped = gyro_data.size() - gyro_filtered.size();
  if (dropped > 0) {
    std::cout << "X3IO: dropped " << dropped
              << " non-increasing or mismatched IMU samples" << std::endl;
  }

  gyro_data.swap(gyro_filtered);
  accel_data.swap(accel_filtered);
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

void convertImageToBasalt(const cv::Mat& input, double resize_ratio,
                          ManagedImage<uint16_t>& output) {
  cv::Mat gray;
  if (input.channels() == 3) {
    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
  } else if (input.channels() == 4) {
    cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray = input;
  }

  cv::Mat resized;
  if (std::abs(resize_ratio - 1.0) > 1e-12) {
    cv::resize(gray, resized, cv::Size(), resize_ratio, resize_ratio,
               cv::INTER_AREA);
  } else {
    resized = gray;
  }

  output.Reinitialise(resized.cols, resized.rows);

  if (resized.type() == CV_8UC1) {
    const uint8_t* data_in = resized.ptr<uint8_t>();
    for (int i = 0; i < resized.cols * resized.rows; ++i) {
      output.ptr[i] = static_cast<uint16_t>(data_in[i]) << 8;
    }
  } else if (resized.type() == CV_16UC1) {
    std::memcpy(output.ptr, resized.ptr<uint16_t>(),
                resized.cols * resized.rows * sizeof(uint16_t));
  } else {
    throw std::runtime_error("Unsupported decoded X3 image type " +
                             std::to_string(resized.type()));
  }
}

}  // namespace

X3VioDataset::X3VioDataset(const Options& options) : options(options) {}

X3VioDataset::~X3VioDataset() = default;

std::vector<ImageData> X3VioDataset::get_image_data(int64_t t_ns) {
  std::vector<ImageData> res(1);

  const auto frame_it = timestamp_to_frame.find(t_ns);
  if (frame_it == timestamp_to_frame.end()) return res;

  std::lock_guard<std::mutex> lock(capture_mutex);

  if (!capture) {
    capture.reset(new X3VideoCapture);
  }
  if (!capture->value.isOpened()) {
    capture->value.open(video_path.string(), cv::CAP_ANY);
  }
  if (!capture->value.isOpened()) {
    std::cerr << "X3IO: OpenCV cannot decode " << video_path
              << ". Use an OpenCV build with FFmpeg support." << std::endl;
    std::abort();
  }

  capture->value.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(frame_it->second));

  cv::Mat frame;
  if (!capture->value.read(frame) || frame.empty()) {
    std::cerr << "X3IO: failed to read frame " << frame_it->second << " from "
              << video_path << std::endl;
    std::abort();
  }

  cv::Mat vio_frame;
  double resize_ratio = options.resize_ratio;
  if (options.remap_model == "ds_remap") {
    cv::remap(frame, vio_frame, remap_maps.map_x, remap_maps.map_y,
              cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    resize_ratio = 1.0;
  } else {
    vio_frame = frame;
  }

  res[0].img.reset(new ManagedImage<uint16_t>(dst_width, dst_height));
  convertImageToBasalt(vio_frame, resize_ratio, *res[0].img);

  const auto exp_it = exposure_s.find(t_ns);
  if (exp_it != exposure_s.end()) res[0].exposure = exp_it->second;

  return res;
}

void X3IO::setOptions(const Options& options) { g_x3_options = options; }

X3IO::Options X3IO::getOptions() { return g_x3_options; }

void X3IO::read(const std::string& path_str) {
  const fs::path dataset_path(path_str);
  if (!fs::exists(dataset_path) || !fs::is_directory(dataset_path)) {
    std::cerr << "X3IO: dataset path does not exist or is not a directory: "
              << dataset_path << std::endl;
    std::abort();
  }

  if (g_x3_options.cam_index != 0 && g_x3_options.cam_index != 1) {
    std::cerr << "X3IO: --x3-cam-index must be 0 or 1" << std::endl;
    std::abort();
  }
  if (!(g_x3_options.resize_ratio > 0.0 && g_x3_options.resize_ratio <= 1.0)) {
    std::cerr << "X3IO: --x3-resize-ratio must be in (0, 1]" << std::endl;
    std::abort();
  }
  if (g_x3_options.time_reference != "exposure_center" &&
      g_x3_options.time_reference != "frame_pts") {
    std::cerr << "X3IO: --x3-time-reference must be exposure_center or "
                 "frame_pts"
              << std::endl;
    std::abort();
  }
  if (g_x3_options.remap_model != "none" &&
      g_x3_options.remap_model != "ds_remap") {
    std::cerr << "X3IO: --x3-remap-model must be none or ds_remap"
              << std::endl;
    std::abort();
  }

  const auto insv_files = listInsvFiles(dataset_path);
  if (insv_files.empty()) {
    std::cerr << "X3IO: no .insv files found in " << dataset_path << std::endl;
    std::abort();
  }

  const fs::path video_file = selectVideoFile(insv_files, g_x3_options.cam_index);
  const fs::path metadata_file = selectMetadataOwnerFile(insv_files);

  cv::VideoCapture cap(video_file.string(), cv::CAP_ANY);
  if (!cap.isOpened()) {
    std::cerr << "X3IO: OpenCV cannot open " << video_file
              << ". Use an OpenCV build with FFmpeg support." << std::endl;
    std::abort();
  }

  const int reported_frame_count =
      static_cast<int>(std::llround(cap.get(cv::CAP_PROP_FRAME_COUNT)));
  int frame_count = reported_frame_count;
  const double fps = cap.get(cv::CAP_PROP_FPS);
  const int width =
      static_cast<int>(std::llround(cap.get(cv::CAP_PROP_FRAME_WIDTH)));
  const int height =
      static_cast<int>(std::llround(cap.get(cv::CAP_PROP_FRAME_HEIGHT)));

  if (frame_count <= 0 || !(fps > 0.0) || width <= 0 || height <= 0) {
    std::cerr << "X3IO: invalid video metadata for " << video_file
              << " frame_count=" << frame_count << " fps=" << fps
              << " size=" << width << "x" << height << std::endl;
    std::abort();
  }

  bool found_readable_tail = false;
  cv::Mat tail_frame;
  const int min_tail_probe = std::max(0, reported_frame_count - 64);
  for (int i = reported_frame_count - 1; i >= min_tail_probe; --i) {
    cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(i));
    if (cap.read(tail_frame) && !tail_frame.empty()) {
      frame_count = i + 1;
      found_readable_tail = true;
      break;
    }
  }
  if (!found_readable_tail) {
    std::cerr << "X3IO: unable to validate readable tail frames for "
              << video_file << std::endl;
    std::abort();
  }
  if (frame_count != reported_frame_count) {
    std::cout << "X3IO: trimming unreadable tail frames reported="
              << reported_frame_count << " usable=" << frame_count
              << std::endl;
  }
  cap.set(cv::CAP_PROP_POS_FRAMES, 0.0);

  auto parser = std::make_shared<ins_metadata::MetaDataParser>();
  if (!parser->Parse(metadata_file.string())) {
    std::cerr << "X3IO: failed to parse metadata from " << metadata_file
              << std::endl;
    std::abort();
  }

  std::vector<GyroDataItem_t> gyro_items;
  std::vector<ExposureDataItem_t> exposure_items;
  std::vector<RawTimelapseItem_t> frame_time_items;
  parser->GetGyroData(gyro_items);
  parser->GetExposureData(exposure_items);
  parser->GetTimelapsePtsData(frame_time_items);

  X3DoubleSphere ds_camera;
  X3RemapMaps remap_maps;
  if (g_x3_options.remap_model == "ds_remap") {
    const std::string v3_offset = parser->GetV3Offset();
    if (v3_offset.empty()) {
      std::cerr << "X3IO: metadata contains no V3 offset for DS remap"
                << std::endl;
      std::abort();
    }
    std::string v3_flag;
    const std::vector<X3V3Lens> lenses = parseX3V3Offset(v3_offset, &v3_flag);
    if (g_x3_options.cam_index < 0 ||
        static_cast<size_t>(g_x3_options.cam_index) >= lenses.size()) {
      std::cerr << "X3IO: requested cam " << g_x3_options.cam_index
                << " outside V3 lens count " << lenses.size() << std::endl;
      std::abort();
    }

    if (g_x3_options.calibration_ds_cameras.size() != 1) {
      std::cerr << "X3IO: DS remap requires exactly one calibration DS camera, got "
                << g_x3_options.calibration_ds_cameras.size() << std::endl;
      std::abort();
    }

    const X3V3Lens raw_lens = scaleX3LensToImage(
        lenses[static_cast<size_t>(g_x3_options.cam_index)], width, height);
    validateX3RemapOffsetLens(raw_lens, "X3IO");
    ds_camera = g_x3_options.calibration_ds_cameras.front();
    remap_maps = buildX3OffsetToDsRemap(
        raw_lens, ds_camera, Eigen::Matrix3d::Identity(),
        g_x3_options.ds_focal_search.valid_margin_px);
    std::cout << "X3IO: DS remap cam" << g_x3_options.cam_index
              << " using calibration DS intrinsics raw=" << width << "x" << height
              << " virtual=" << ds_camera.width << "x" << ds_camera.height
              << " fx=" << ds_camera.fx << " fy=" << ds_camera.fy
              << " cx=" << ds_camera.cx << " cy=" << ds_camera.cy
              << " xi=" << ds_camera.xi << " alpha=" << ds_camera.alpha
              << " offset_fx=" << raw_lens.fx
              << " offset_fy=" << raw_lens.fy
              << " offset_cx=" << raw_lens.cx
              << " offset_cy=" << raw_lens.cy
              << " valid_fraction=" << remap_maps.valid_fraction
              << " v3_flag=" << v3_flag << std::endl;
  }

  if (gyro_items.empty()) {
    std::cerr << "X3IO: metadata contains no IMU samples" << std::endl;
    std::abort();
  }

  std::vector<int64_t> imu_raw_ts;
  imu_raw_ts.reserve(gyro_items.size());
  for (const auto& item : gyro_items) imu_raw_ts.emplace_back(item.timestamp);
  const double imu_raw_dt = medianRawDt(imu_raw_ts);
  const double accel_scale = accelScaleFromMedianNorm(medianAccelNorm(gyro_items));

  data.reset(new X3VioDataset(g_x3_options));
  data->video_path = video_file;
  data->fps = fps;
  data->src_width = width;
  data->src_height = height;
  if (g_x3_options.remap_model == "ds_remap") {
    data->dst_width = ds_camera.width;
    data->dst_height = ds_camera.height;
    data->ds_camera = ds_camera;
    data->remap_maps = remap_maps;
  } else {
    data->dst_width = std::max(
        1, static_cast<int>(std::llround(width * g_x3_options.resize_ratio)));
    data->dst_height = std::max(
        1, static_cast<int>(std::llround(height * g_x3_options.resize_ratio)));
  }

  data->accel_data.reserve(gyro_items.size());
  data->gyro_data.reserve(gyro_items.size());
  for (const auto& item : gyro_items) {
    const int64_t t_ns = x3TimestampToNs(item.timestamp);

    data->gyro_data.emplace_back();
    data->gyro_data.back().timestamp_ns = t_ns;
    data->gyro_data.back().data =
        Eigen::Vector3d(item.rotation[0], item.rotation[1], item.rotation[2]);

    data->accel_data.emplace_back();
    data->accel_data.back().timestamp_ns = t_ns;
    data->accel_data.back().data =
        accel_scale * Eigen::Vector3d(item.acceleration[0], item.acceleration[1],
                                      item.acceleration[2]);
  }
  makeStrictlyIncreasing(data->gyro_data, data->accel_data);

  if (data->gyro_data.size() < 2) {
    std::cerr << "X3IO: not enough valid IMU samples after filtering"
              << std::endl;
    std::abort();
  }

  std::unordered_map<int64_t, double> raw_exposure_by_t_ns;
  for (const auto& item : exposure_items) {
    const int64_t t_ns = x3TimestampToNs(item.timestamp);
    raw_exposure_by_t_ns[t_ns] = item.shutter_speed_s;
  }

  const bool use_metadata_frame_times =
      static_cast<int>(frame_time_items.size()) >= frame_count;
  const int64_t first_frame_ns =
      use_metadata_frame_times
          ? x3TimestampToNs(frame_time_items.front().timestamp)
          : x3TimestampToNs(parser->GetFirstTimeStamp());
  data->first_frame_t_ns = first_frame_ns;

  data->image_timestamps.reserve(frame_count);
  for (int i = 0; i < frame_count; ++i) {
    int64_t frame_t_ns = use_metadata_frame_times
                             ? x3TimestampToNs(frame_time_items[i].timestamp)
                             : first_frame_ns + roundToNs(i / fps);

    double exposure_s = 0.0;
    const auto exact_exp = raw_exposure_by_t_ns.find(frame_t_ns);
    if (exact_exp != raw_exposure_by_t_ns.end()) exposure_s = exact_exp->second;

    if (g_x3_options.time_reference == "exposure_center") {
      frame_t_ns += roundToNs(exposure_s * 0.5);
    }
    frame_t_ns += g_x3_options.cam_time_offset_ns;

    if (!data->image_timestamps.empty() &&
        frame_t_ns <= data->image_timestamps.back()) {
      frame_t_ns = data->image_timestamps.back() + 1;
    }

    data->timestamp_to_frame[frame_t_ns] = static_cast<size_t>(i);
    data->image_timestamps.emplace_back(frame_t_ns);
    if (exposure_s > 0.0) data->exposure_s[frame_t_ns] = exposure_s;
  }

  const int64_t first_img = data->image_timestamps.front();
  const int64_t last_img = data->image_timestamps.back();
  const int64_t first_imu = data->gyro_data.front().timestamp_ns;
  const int64_t last_imu = data->gyro_data.back().timestamp_ns;
  const double imu_dt_ns = medianDtNs(data->gyro_data);
  const double imu_rate_hz = imu_dt_ns > 0.0 ? 1e9 / imu_dt_ns : 0.0;
  const double accel_raw_median_norm = medianAccelNorm(gyro_items);
  if (first_imu > first_img || last_imu < last_img) {
    std::cerr << "X3IO: IMU timestamps do not cover image timestamps. "
              << "image=[" << first_img << ", " << last_img << "] imu=["
              << first_imu << ", " << last_imu << "]" << std::endl;
    std::abort();
  }

  std::cout << "X3IO: video=" << video_file << " metadata=" << metadata_file
            << " frames=" << frame_count << " fps=" << fps << " source="
            << width << "x" << height << " resized=" << data->dst_width << "x"
            << data->dst_height << " imu_samples=" << data->gyro_data.size()
            << " imu_raw_median_dt=" << imu_raw_dt
            << " imu_rate_hz=" << imu_rate_hz
            << " accel_raw_median_norm=" << accel_raw_median_norm
            << " accel_scale=" << accel_scale << " time_reference="
            << g_x3_options.time_reference << " image_ns=[" << first_img
            << ", " << last_img << "] imu_ns=[" << first_imu << ", "
            << last_imu << "]" << std::endl;
}

}  // namespace basalt

namespace basalt {

namespace {

X3JpegIO::Options g_x3_jpeg_options;


std::string readX3OffsetTextFile(const fs::path& path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("Unable to open X3 offset file: " + path.string());
  }

  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    return line;
  }
  throw std::runtime_error("X3 offset file contains no offset string: " +
                           path.string());
}

std::vector<int> detectX3JpegCameras(const fs::path& dataset_path) {
  std::vector<int> result;
  for (int cam_index = 0; cam_index <= 1; ++cam_index) {
    const fs::path cam_dir = dataset_path / ("cam" + std::to_string(cam_index));
    if (fs::exists(cam_dir / "data.csv") && fs::is_directory(cam_dir / "data")) {
      result.emplace_back(cam_index);
    }
  }
  return result;
}

void parseTimestampFilenameCsv(
    const fs::path& csv_path, std::vector<int64_t>* timestamps,
    std::unordered_map<int64_t, std::string>* image_paths) {
  std::ifstream f(csv_path);
  if (!f.is_open()) {
    throw std::runtime_error("Unable to open image CSV: " + csv_path.string());
  }

  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::stringstream ss(line);
    std::string timestamp_str;
    std::string filename;
    if (!std::getline(ss, timestamp_str, ',') || !std::getline(ss, filename)) {
      throw std::runtime_error("Malformed image CSV line in " + csv_path.string() +
                               ": " + line);
    }

    const int64_t t_ns = std::stoll(timestamp_str);
    if (timestamps) timestamps->emplace_back(t_ns);
    (*image_paths)[t_ns] = filename;
  }
}

std::unordered_map<int64_t, double> parseExposureCsv(const fs::path& csv_path) {
  std::unordered_map<int64_t, double> result;
  if (!fs::exists(csv_path)) return result;

  std::ifstream f(csv_path);
  if (!f.is_open()) {
    throw std::runtime_error("Unable to open exposure CSV: " + csv_path.string());
  }

  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::stringstream ss(line);
    std::string timestamp_str;
    std::string exposure_str;
    if (!std::getline(ss, timestamp_str, ',') || !std::getline(ss, exposure_str)) {
      throw std::runtime_error("Malformed exposure CSV line in " + csv_path.string() +
                               ": " + line);
    }

    result[std::stoll(timestamp_str)] = std::stod(exposure_str) * 1e-9;
  }
  return result;
}

void parseX3JpegImuCsv(const fs::path& csv_path,
                       Eigen::aligned_vector<GyroData>& gyro_data,
                       Eigen::aligned_vector<AccelData>& accel_data) {
  std::ifstream f(csv_path);
  if (!f.is_open()) {
    throw std::runtime_error("Unable to open IMU CSV: " + csv_path.string());
  }

  std::string line;
  int64_t last_t_ns = std::numeric_limits<int64_t>::min();
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::stringstream ss(line);
    std::array<std::string, 7> fields;
    for (size_t i = 0; i < fields.size(); ++i) {
      if (!std::getline(ss, fields[i], ',')) {
        throw std::runtime_error("Malformed IMU CSV line in " + csv_path.string() +
                                 ": " + line);
      }
    }

    const int64_t t_ns = std::stoll(fields[0]);
    if (t_ns <= last_t_ns) continue;
    last_t_ns = t_ns;

    gyro_data.emplace_back();
    gyro_data.back().timestamp_ns = t_ns;
    gyro_data.back().data = Eigen::Vector3d(std::stod(fields[1]),
                                            std::stod(fields[2]),
                                            std::stod(fields[3]));

    accel_data.emplace_back();
    accel_data.back().timestamp_ns = t_ns;
    accel_data.back().data = Eigen::Vector3d(std::stod(fields[4]),
                                             std::stod(fields[5]),
                                             std::stod(fields[6]));
  }
}

void convertDecodedJpegToBasalt(const cv::Mat& input,
                                ManagedImage<uint16_t>& output) {
  cv::Mat gray;
  if (input.channels() == 3) {
    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
  } else if (input.channels() == 4) {
    cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray = input;
  }

  output.Reinitialise(gray.cols, gray.rows);
  if (gray.type() == CV_8UC1) {
    const uint8_t* data_in = gray.ptr<uint8_t>();
    for (int i = 0; i < gray.cols * gray.rows; ++i) {
      output.ptr[i] = static_cast<uint16_t>(data_in[i]) << 8;
    }
  } else if (gray.type() == CV_16UC1) {
    std::memcpy(output.ptr, gray.ptr<uint16_t>(),
                gray.cols * gray.rows * sizeof(uint16_t));
  } else {
    throw std::runtime_error("Unsupported X3 JPEG image type " +
                             std::to_string(gray.type()));
  }
}

}  // namespace

X3JpegVioDataset::X3JpegVioDataset(const Options& options) : options(options) {}

X3JpegVioDataset::~X3JpegVioDataset() = default;

std::vector<ImageData> X3JpegVioDataset::get_image_data(int64_t t_ns) {
  std::vector<ImageData> res(cam_dirs.size());

  for (size_t cam_id = 0; cam_id < cam_dirs.size(); ++cam_id) {
    const auto image_it = image_paths[cam_id].find(t_ns);
    if (image_it == image_paths[cam_id].end()) continue;

    const fs::path image_path = cam_dirs[cam_id] / "data" / image_it->second;
    cv::Mat img = cv::imread(image_path.string(), cv::IMREAD_UNCHANGED);
    if (img.empty()) {
      std::cerr << "X3JpegIO: failed to read " << image_path << std::endl;
      std::abort();
    }

    cv::Mat vio_img;
    if (options.remap_model == "ds_remap") {
      cv::remap(img, vio_img, remap_maps[cam_id].map_x,
                remap_maps[cam_id].map_y, cv::INTER_LINEAR,
                cv::BORDER_CONSTANT, cv::Scalar(0));
    } else {
      vio_img = img;
    }

    res[cam_id].img.reset(new ManagedImage<uint16_t>(vio_img.cols, vio_img.rows));
    convertDecodedJpegToBasalt(vio_img, *res[cam_id].img);

    const auto exp_it = exposure_s[cam_id].find(t_ns);
    if (exp_it != exposure_s[cam_id].end()) res[cam_id].exposure = exp_it->second;
  }

  return res;
}

void X3JpegIO::setOptions(const Options& options) { g_x3_jpeg_options = options; }

X3JpegIO::Options X3JpegIO::getOptions() { return g_x3_jpeg_options; }

void X3JpegIO::read(const std::string& path_str) {
  const fs::path dataset_path(path_str);
  if (!fs::exists(dataset_path) || !fs::is_directory(dataset_path)) {
    std::cerr << "X3JpegIO: dataset path does not exist or is not a directory: "
              << dataset_path << std::endl;
    std::abort();
  }

  if (g_x3_jpeg_options.remap_model != "none" &&
      g_x3_jpeg_options.remap_model != "ds_remap") {
    std::cerr << "X3JpegIO: --x3-remap-model must be none or ds_remap"
              << std::endl;
    std::abort();
  }

  std::vector<int> selected_cams = g_x3_jpeg_options.cam_indices;
  if (selected_cams.empty()) selected_cams = detectX3JpegCameras(dataset_path);
  if (selected_cams.empty()) {
    std::cerr << "X3JpegIO: no cam*/data.csv JPEG cameras found in "
              << dataset_path << std::endl;
    std::abort();
  }

  data.reset(new X3JpegVioDataset(g_x3_jpeg_options));
  data->dataset_path = dataset_path;
  data->physical_cam_indices = selected_cams;
  data->image_paths.resize(selected_cams.size());
  data->exposure_s.resize(selected_cams.size());

  std::vector<size_t> per_camera_frame_counts;
  per_camera_frame_counts.reserve(selected_cams.size());

  for (size_t logical_cam = 0; logical_cam < selected_cams.size(); ++logical_cam) {
    const int physical_cam = selected_cams[logical_cam];
    const fs::path cam_dir = dataset_path / ("cam" + std::to_string(physical_cam));
    if (!fs::exists(cam_dir / "data.csv")) {
      std::cerr << "X3JpegIO: missing " << (cam_dir / "data.csv") << std::endl;
      std::abort();
    }

    data->cam_dirs.emplace_back(cam_dir);
    parseTimestampFilenameCsv(cam_dir / "data.csv",
                              logical_cam == 0 ? &data->image_timestamps : nullptr,
                              &data->image_paths[logical_cam]);
    data->exposure_s[logical_cam] = parseExposureCsv(cam_dir / "exposure.csv");
    per_camera_frame_counts.emplace_back(data->image_paths[logical_cam].size());
  }

  if (data->image_paths.size() > 1) {
    std::vector<int64_t> common_timestamps;
    common_timestamps.reserve(data->image_timestamps.size());
    for (const int64_t t_ns : data->image_timestamps) {
      bool has_all = true;
      for (size_t cam_id = 1; cam_id < data->image_paths.size(); ++cam_id) {
        if (data->image_paths[cam_id].count(t_ns) == 0) {
          has_all = false;
          break;
        }
      }
      if (has_all) common_timestamps.emplace_back(t_ns);
    }
    if (common_timestamps.size() != data->image_timestamps.size()) {
      std::cout << "X3JpegIO: keeping " << common_timestamps.size()
                << " timestamps common to all selected cameras out of "
                << data->image_timestamps.size() << std::endl;
    }
    data->image_timestamps.swap(common_timestamps);
  }

  parseX3JpegImuCsv(dataset_path / "imu0" / "data.csv", data->gyro_data,
                    data->accel_data);
  if (data->gyro_data.size() < 2 || data->gyro_data.size() != data->accel_data.size()) {
    std::cerr << "X3JpegIO: invalid IMU data in "
              << (dataset_path / "imu0" / "data.csv") << std::endl;
    std::abort();
  }

  std::cout << "X3JpegIO: loaded " << data->image_timestamps.size()
            << " common image timestamps, " << data->cam_dirs.size()
            << " cameras, " << data->gyro_data.size() << " IMU samples from "
            << dataset_path << std::endl;

  std::cout << "X3JpegIO: selected physical cams [";
  for (size_t i = 0; i < selected_cams.size(); ++i) {
    if (i > 0) std::cout << ", ";
    std::cout << selected_cams[i];
  }
  std::cout << "] per_cam_frames=[";
  for (size_t i = 0; i < per_camera_frame_counts.size(); ++i) {
    if (i > 0) std::cout << ", ";
    std::cout << per_camera_frame_counts[i];
  }
  std::cout << "]";

  if (!data->image_timestamps.empty()) {
    std::cout << " image_ns=[" << data->image_timestamps.front() << ", "
              << data->image_timestamps.back() << "]";
  }
  std::cout << " imu_ns=[" << data->gyro_data.front().timestamp_ns << ", "
            << data->gyro_data.back().timestamp_ns << "]" << std::endl;

  if (g_x3_jpeg_options.remap_model == "ds_remap") {
    std::string v3_flag;
    const std::vector<X3V3Lens> lenses = parseX3V3Offset(
        readX3OffsetTextFile(dataset_path / "x3_v3_offset.txt"), &v3_flag);
    data->ds_cameras.resize(data->cam_dirs.size());
    data->remap_maps.resize(data->cam_dirs.size());
    if (g_x3_jpeg_options.calibration_ds_cameras.size() !=
        data->cam_dirs.size()) {
      std::cerr << "X3JpegIO: DS remap requires " << data->cam_dirs.size()
                << " calibration DS camera(s), got "
                << g_x3_jpeg_options.calibration_ds_cameras.size()
                << std::endl;
      std::abort();
    }

    if (data->image_timestamps.empty()) {
      std::cerr << "X3JpegIO: cannot build remap maps without image timestamps"
                << std::endl;
      std::abort();
    }
    const int64_t first_t_ns = data->image_timestamps.front();
    for (size_t logical_cam = 0; logical_cam < data->cam_dirs.size();
         ++logical_cam) {
      const int physical_cam = data->physical_cam_indices[logical_cam];
      if (physical_cam < 0 || static_cast<size_t>(physical_cam) >= lenses.size()) {
        std::cerr << "X3JpegIO: physical cam " << physical_cam
                  << " outside V3 lens count " << lenses.size() << std::endl;
        std::abort();
      }

      const auto image_it = data->image_paths[logical_cam].find(first_t_ns);
      if (image_it == data->image_paths[logical_cam].end()) {
        std::cerr << "X3JpegIO: missing first image for remap cam "
                  << logical_cam << std::endl;
        std::abort();
      }
      const fs::path image_path =
          data->cam_dirs[logical_cam] / "data" / image_it->second;
      const cv::Mat img = cv::imread(image_path.string(), cv::IMREAD_UNCHANGED);
      if (img.empty()) {
        std::cerr << "X3JpegIO: failed to read first image for remap: "
                  << image_path << std::endl;
        std::abort();
      }

      const X3V3Lens raw_lens = scaleX3LensToImage(
          lenses[static_cast<size_t>(physical_cam)], img.cols, img.rows);
      validateX3RemapOffsetLens(raw_lens, "X3JpegIO");
      const X3DoubleSphere ds_camera =
          g_x3_jpeg_options.calibration_ds_cameras[logical_cam];
      data->ds_cameras[logical_cam] = ds_camera;
      data->remap_maps[logical_cam] = buildX3OffsetToDsRemap(
          raw_lens, ds_camera, Eigen::Matrix3d::Identity(),
          g_x3_jpeg_options.ds_focal_search.valid_margin_px);

      std::cout << "X3JpegIO: DS remap logical cam " << logical_cam
                << " physical cam " << physical_cam
                << " using calibration DS intrinsics raw=" << img.cols
                << "x" << img.rows << " virtual=" << ds_camera.width << "x"
                << ds_camera.height << " fx=" << ds_camera.fx
                << " fy=" << ds_camera.fy << " cx=" << ds_camera.cx
                << " cy=" << ds_camera.cy << " xi=" << ds_camera.xi
                << " alpha=" << ds_camera.alpha
                << " offset_fx=" << raw_lens.fx
                << " offset_fy=" << raw_lens.fy
                << " offset_cx=" << raw_lens.cx
                << " offset_cy=" << raw_lens.cy
                << " valid_fraction="
                << data->remap_maps[logical_cam].valid_fraction
                << " v3_flag=" << v3_flag << std::endl;
    }
  }

  if (!data->image_timestamps.empty()) {
    const int64_t first_t_ns = data->image_timestamps.front();
    for (size_t logical_cam = 0; logical_cam < data->cam_dirs.size();
         ++logical_cam) {
      const auto image_it = data->image_paths[logical_cam].find(first_t_ns);
      if (image_it == data->image_paths[logical_cam].end()) continue;

      const fs::path image_path =
          data->cam_dirs[logical_cam] / "data" / image_it->second;
      const cv::Mat img = cv::imread(image_path.string(), cv::IMREAD_UNCHANGED);
      if (!img.empty()) {
        std::cout << "X3JpegIO: logical cam " << logical_cam
                  << " physical cam " << data->physical_cam_indices[logical_cam]
                  << " first image size=" << img.cols << "x" << img.rows
                  << std::endl;
      }
    }
  }
}

}  // namespace basalt
