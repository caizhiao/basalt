/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <basalt/io/dataset_io_x3.h>

#define MCAP_IMPLEMENTATION
#define MCAP_COMPRESSION_NO_LZ4
#define MCAP_COMPRESSION_NO_ZSTD
#include <mcap/reader.hpp>

#include <metaData.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <array>
#include <chrono>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <cstdlib>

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
  if (g_x3_options.downsample < 1) {
    std::cerr << "X3IO: --x3-downsample must be >= 1" << std::endl;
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
              << " using configured DS intrinsics raw=" << width << "x" << height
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

  data->image_timestamps.reserve(
      (frame_count + g_x3_options.downsample - 1) / g_x3_options.downsample);
  for (int i = 0; i < frame_count; ++i) {
    if (i % g_x3_options.downsample != 0) continue;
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
            << " frames=" << frame_count << " kept_frames="
            << data->image_timestamps.size() << " downsample="
            << g_x3_options.downsample << " fps=" << fps << " source="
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
    if (options.remap) {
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

  if (g_x3_jpeg_options.downsample < 1) {
    std::cerr << "X3JpegIO: --x3-downsample must be >= 1" << std::endl;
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

  const size_t raw_reference_frame_count = data->image_timestamps.size();
  std::vector<int64_t> selected_timestamps;
  selected_timestamps.reserve((raw_reference_frame_count +
                               g_x3_jpeg_options.downsample - 1) /
                              g_x3_jpeg_options.downsample);
  for (size_t frame_idx = 0; frame_idx < data->image_timestamps.size();
       ++frame_idx) {
    if (frame_idx % g_x3_jpeg_options.downsample != 0) continue;

    const int64_t t_ns = data->image_timestamps[frame_idx];
    bool has_all = true;
    for (size_t cam_id = 1; cam_id < data->image_paths.size(); ++cam_id) {
      if (data->image_paths[cam_id].count(t_ns) == 0) {
        has_all = false;
        break;
      }
    }
    if (has_all) selected_timestamps.emplace_back(t_ns);
  }
  if (selected_timestamps.size() != raw_reference_frame_count) {
    std::cout << "X3JpegIO: keeping " << selected_timestamps.size()
              << " timestamps after downsample="
              << g_x3_jpeg_options.downsample
              << " and common-camera filtering out of "
              << raw_reference_frame_count << std::endl;
  }
  data->image_timestamps.swap(selected_timestamps);

  parseX3JpegImuCsv(dataset_path / "imu0" / "data.csv", data->gyro_data,
                    data->accel_data);
  if (data->gyro_data.size() < 2 || data->gyro_data.size() != data->accel_data.size()) {
    std::cerr << "X3JpegIO: invalid IMU data in "
              << (dataset_path / "imu0" / "data.csv") << std::endl;
    std::abort();
  }

  std::cout << "X3JpegIO: loaded " << data->image_timestamps.size()
            << " common image timestamps, downsample="
            << g_x3_jpeg_options.downsample << ", " << data->cam_dirs.size()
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

  if (g_x3_jpeg_options.remap) {
    data->ds_cameras.resize(data->cam_dirs.size());
    data->remap_maps.resize(data->cam_dirs.size());
    if (g_x3_jpeg_options.source_intrinsics.size() != data->cam_dirs.size() ||
        g_x3_jpeg_options.source_resolutions.size() != data->cam_dirs.size() ||
        g_x3_jpeg_options.virtual_ds_cameras.size() != data->cam_dirs.size()) {
      std::cerr << "X3JpegIO: calibration remap requires "
                << data->cam_dirs.size()
                << " source intrinsics/resolutions and virtual DS camera(s), got "
                << g_x3_jpeg_options.source_intrinsics.size() << " intrinsics, "
                << g_x3_jpeg_options.source_resolutions.size()
                << " resolutions, and "
                << g_x3_jpeg_options.virtual_ds_cameras.size()
                << " virtual camera(s)" << std::endl;
      std::abort();
    }

    for (size_t logical_cam = 0; logical_cam < data->cam_dirs.size();
         ++logical_cam) {
      const int physical_cam = data->physical_cam_indices[logical_cam];
      const Eigen::Vector2i& source_resolution =
          g_x3_jpeg_options.source_resolutions[logical_cam];
      const X3DoubleSphere ds_camera =
          g_x3_jpeg_options.virtual_ds_cameras[logical_cam];

      data->ds_cameras[logical_cam] = ds_camera;
      data->remap_maps[logical_cam] = buildCalibrationToDsRemap(
          g_x3_jpeg_options.source_intrinsics[logical_cam], source_resolution,
          ds_camera);

      std::cout << "X3JpegIO: calibration remap logical cam " << logical_cam
                << " physical cam " << physical_cam
                << " source_model="
                << g_x3_jpeg_options.source_intrinsics[logical_cam].getName()
                << " source=" << source_resolution.x() << "x"
                << source_resolution.y() << " virtual=" << ds_camera.width
                << "x" << ds_camera.height << " fx=" << ds_camera.fx
                << " fy=" << ds_camera.fy << " cx=" << ds_camera.cx
                << " cy=" << ds_camera.cy << " xi=" << ds_camera.xi
                << " alpha=" << ds_camera.alpha << " valid_fraction="
                << data->remap_maps[logical_cam].valid_fraction << std::endl;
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

namespace {

X3McapIO::Options g_x3_mcap_options;

struct X3McapHeaderStamp {
  int32_t sec = 0;
  uint32_t nanosec = 0;
  std::string frame_id;
};

struct X3McapImuMsg {
  X3McapHeaderStamp header;
  Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d linear_acceleration = Eigen::Vector3d::Zero();
};

struct X3McapCompressedImageMsg {
  X3McapHeaderStamp header;
  std::string format;
  std::vector<uint8_t> data;
};

struct X3McapCameraInfoMsg {
  X3McapHeaderStamp header;
  uint32_t height = 0;
  uint32_t width = 0;
  std::string distortion_model;
  std::vector<double> distortion;
  std::array<double, 9> k{};
};

struct X3McapStaticTransform {
  X3McapHeaderStamp header;
  std::string child_frame_id;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
};

class X3McapCdrReader {
 public:
  X3McapCdrReader(const uint8_t* data, size_t size) : data_(data), size_(size) {
    if (size_ < 4)
      throw std::runtime_error(
          "CDR payload is shorter than encapsulation header");
    if (!(data_[0] == 0 && (data_[1] == 1 || data_[1] == 3))) {
      std::ostringstream os;
      os << "unsupported CDR encapsulation 0x" << std::hex
         << static_cast<int>(data_[0]) << " 0x" << static_cast<int>(data_[1])
         << "; only little-endian ROS2 CDR is supported";
      throw std::runtime_error(os.str());
    }
    offset_ = 4;
    base_ = 4;
  }

  int32_t readInt32() { return static_cast<int32_t>(readUint32()); }

  uint8_t readUint8() {
    require(1);
    return data_[offset_++];
  }

  uint32_t readUint32() {
    align(4);
    require(4);
    const uint32_t v = uint32_t(data_[offset_]) |
                       (uint32_t(data_[offset_ + 1]) << 8) |
                       (uint32_t(data_[offset_ + 2]) << 16) |
                       (uint32_t(data_[offset_ + 3]) << 24);
    offset_ += 4;
    return v;
  }

  double readFloat64() {
    align(8);
    require(8);
    uint64_t bits = 0;
    for (int i = 0; i < 8; ++i) {
      bits |= uint64_t(data_[offset_ + static_cast<size_t>(i)]) << (8 * i);
    }
    offset_ += 8;
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }

  std::string readString() {
    const uint32_t n = readUint32();
    require(n);
    std::string s(reinterpret_cast<const char*>(data_ + offset_),
                  reinterpret_cast<const char*>(data_ + offset_ + n));
    offset_ += n;
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
  }

  std::vector<uint8_t> readUint8Array() {
    const uint32_t n = readUint32();
    require(n);
    std::vector<uint8_t> result(data_ + offset_, data_ + offset_ + n);
    offset_ += n;
    return result;
  }

 private:
  void align(size_t alignment) {
    const size_t relative = offset_ - base_;
    const size_t padding = (alignment - (relative % alignment)) % alignment;
    offset_ += padding;
    if (offset_ > size_)
      throw std::runtime_error("CDR alignment moved past end of payload");
  }

  void require(size_t bytes) const {
    if (bytes > size_ || offset_ > size_ - bytes) {
      throw std::runtime_error("CDR payload ended unexpectedly");
    }
  }

  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  size_t offset_ = 0;
  size_t base_ = 0;
};

std::string lowerAscii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string x3McapNamespaceFor(const std::string& sensor_group) {
  if (sensor_group == "head") return "head";
  if (sensor_group == "left" || sensor_group == "right") {
    return sensor_group + "_glove";
  }
  throw std::runtime_error("unsupported X3 MCAP sensor group: " +
                           sensor_group);
}

std::string x3McapTopicFor(const std::string& sensor_group,
                           const std::string& camera_name) {
  return "/" + x3McapNamespaceFor(sensor_group) + "/camera_" + camera_name +
         "/h264";
}

std::string x3McapDualFisheyeTopicFor(const std::string& sensor_group) {
  return "/" + x3McapNamespaceFor(sensor_group) +
         "/camera/dual_fisheye/h264";
}

std::string x3McapImuTopicFor(const std::string& sensor_group) {
  return "/" + x3McapNamespaceFor(sensor_group) + "/imu_data";
}

uint64_t timestampFromHeaderOrLogTime(const X3McapHeaderStamp& header,
                                      uint64_t log_time_ns) {
  if (header.sec > 0 && header.nanosec < 1000000000u) {
    return uint64_t(header.sec) * 1000000000ull + uint64_t(header.nanosec);
  }
  return log_time_ns;
}

X3McapHeaderStamp readX3McapHeader(X3McapCdrReader& reader) {
  X3McapHeaderStamp header;
  header.sec = reader.readInt32();
  header.nanosec = reader.readUint32();
  header.frame_id = reader.readString();
  return header;
}

X3McapImuMsg parseX3McapImuMessage(const mcap::Message& message) {
  X3McapCdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                         static_cast<size_t>(message.dataSize));
  X3McapImuMsg msg;
  msg.header = readX3McapHeader(reader);

  for (int i = 0; i < 4; ++i) (void)reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();
  for (int i = 0; i < 3; ++i) msg.angular_velocity[i] = reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();
  for (int i = 0; i < 3; ++i) msg.linear_acceleration[i] = reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();

  return msg;
}

X3McapCompressedImageMsg parseX3McapCompressedImageMessage(
    const mcap::Message& message) {
  X3McapCdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                         static_cast<size_t>(message.dataSize));
  X3McapCompressedImageMsg msg;
  msg.header = readX3McapHeader(reader);
  msg.format = reader.readString();
  msg.data = reader.readUint8Array();
  return msg;
}

X3McapCameraInfoMsg parseX3McapCameraInfoMessage(const mcap::Message& message) {
  X3McapCdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                         static_cast<size_t>(message.dataSize));
  X3McapCameraInfoMsg msg;
  msg.header = readX3McapHeader(reader);
  msg.height = reader.readUint32();
  msg.width = reader.readUint32();
  msg.distortion_model = reader.readString();
  const uint32_t distortion_size = reader.readUint32();
  msg.distortion.reserve(distortion_size);
  for (uint32_t i = 0; i < distortion_size; ++i) {
    msg.distortion.emplace_back(reader.readFloat64());
  }
  for (double& value : msg.k) value = reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();
  for (int i = 0; i < 12; ++i) (void)reader.readFloat64();
  (void)reader.readUint32();
  (void)reader.readUint32();
  for (int i = 0; i < 4; ++i) (void)reader.readUint32();
  (void)reader.readUint8();
  return msg;
}

std::vector<X3McapStaticTransform> parseX3McapTfMessage(
    const mcap::Message& message) {
  X3McapCdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                         static_cast<size_t>(message.dataSize));
  const uint32_t count = reader.readUint32();
  std::vector<X3McapStaticTransform> transforms;
  transforms.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    X3McapStaticTransform transform;
    transform.header = readX3McapHeader(reader);
    transform.child_frame_id = reader.readString();
    for (int j = 0; j < 3; ++j) {
      transform.translation[j] = reader.readFloat64();
    }
    const double qx = reader.readFloat64();
    const double qy = reader.readFloat64();
    const double qz = reader.readFloat64();
    const double qw = reader.readFloat64();
    transform.rotation = Eigen::Quaterniond(qw, qx, qy, qz);
    transforms.emplace_back(transform);
  }
  return transforms;
}

bool cameraInfoEquivalent(const X3McapCameraInfoMsg& lhs,
                          const X3McapCameraInfoMsg& rhs) {
  if (lhs.header.frame_id != rhs.header.frame_id || lhs.height != rhs.height ||
      lhs.width != rhs.width || lhs.distortion_model != rhs.distortion_model ||
      lhs.distortion.size() != rhs.distortion.size()) {
    return false;
  }
  constexpr double kTolerance = 1e-12;
  for (size_t i = 0; i < lhs.distortion.size(); ++i) {
    if (std::abs(lhs.distortion[i] - rhs.distortion[i]) > kTolerance) {
      return false;
    }
  }
  for (size_t i = 0; i < lhs.k.size(); ++i) {
    if (std::abs(lhs.k[i] - rhs.k[i]) > kTolerance) return false;
  }
  return true;
}

Eigen::Matrix3d rotX3X(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << 1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c;
  return r;
}

Eigen::Matrix3d rotX3Y(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c;
  return r;
}

Eigen::Matrix3d rotX3Z(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d r;
  r << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0;
  return r;
}

Eigen::Vector3d legacyX3EulerZyx(const Eigen::Matrix3d& rotation) {
  const double pitch =
      std::asin(std::max(-1.0, std::min(1.0, -rotation(2, 0))));
  const double cos_pitch = std::cos(pitch);
  if (std::abs(cos_pitch) < 1e-8) {
    throw std::runtime_error(
        "X3 /tf_static rotation is at a ZYX Euler singularity");
  }
  const double yaw = std::atan2(rotation(1, 0), rotation(0, 0));
  const double roll = std::atan2(rotation(2, 1), rotation(2, 2));
  return Eigen::Vector3d(yaw, pitch, roll);
}

Eigen::Matrix3d documentedX3BodyToCamera(const Eigen::Matrix3d& legacy_rotation,
                                         const std::string& camera_name) {
  const Eigen::Vector3d euler = legacyX3EulerZyx(legacy_rotation);
  Eigen::Matrix3d rotation =
      rotX3Y(euler.y() + M_PI_2) * rotX3Z(euler.x()) * rotX3X(euler.z());
  if (camera_name == "back") rotation = rotation * rotX3Z(M_PI);
  return rotation;
}

Eigen::Vector2d distortX3McapLens(const X3V3Lens& lens, double xp, double yp) {
  const double r2 = xp * xp + yp * yp;
  const double r4 = r2 * r2;
  const double r6 = r4 * r2;
  const double radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6;
  return {
      xp * radial + 2.0 * lens.p1 * xp * yp + lens.p2 * (r2 + 2.0 * xp * xp),
      yp * radial + 2.0 * lens.p2 * xp * yp + lens.p1 * (r2 + 2.0 * yp * yp)};
}

bool unprojectX3McapLens(const X3V3Lens& lens, double u, double v,
                         Eigen::Vector3d* bearing) {
  double xp = (u - lens.cx) / lens.fx;
  double yp = (v - lens.cy) / lens.fy;
  const double xd_target = xp;
  const double yd_target = yp;
  constexpr double kEps = 1e-6;
  for (int iter = 0; iter < 30; ++iter) {
    const Eigen::Vector2d distorted = distortX3McapLens(lens, xp, yp);
    const Eigen::Vector2d residual =
        distorted - Eigen::Vector2d(xd_target, yd_target);
    if (residual.squaredNorm() < 1e-24) break;
    const Eigen::Vector2d dx = distortX3McapLens(lens, xp + kEps, yp);
    const Eigen::Vector2d dy = distortX3McapLens(lens, xp, yp + kEps);
    Eigen::Matrix2d jacobian;
    jacobian.col(0) = (dx - distorted) / kEps;
    jacobian.col(1) = (dy - distorted) / kEps;
    if (std::abs(jacobian.determinant()) < 1e-14) return false;
    Eigen::Vector2d step = jacobian.inverse() * -residual;
    if (step.norm() > 0.5) step *= 0.5 / step.norm();
    xp += step.x();
    yp += step.y();
  }

  const double rho2 = xp * xp + yp * yp;
  const double a = rho2 + 1.0;
  const double b = 2.0 * rho2 * lens.xi;
  const double c = rho2 * lens.xi * lens.xi - 1.0;
  const double discriminant = b * b - 4.0 * a * c;
  if (discriminant < 0.0) return false;
  const double z = (-b + std::sqrt(discriminant)) / (2.0 * a);
  *bearing = Eigen::Vector3d(xp * (z + lens.xi), yp * (z + lens.xi), z);
  const double norm = bearing->norm();
  if (!(norm > 0.0) || !std::isfinite(norm)) return false;
  *bearing /= norm;
  return bearing->allFinite();
}

Eigen::Vector2d projectKb4(const Eigen::Matrix<double, 8, 1>& params,
                           const Eigen::Vector3d& bearing) {
  const double radius = std::hypot(bearing.x(), bearing.y());
  if (radius < 1e-12) return {params[2], params[3]};
  const double theta = std::atan2(radius, bearing.z());
  const double theta2 = theta * theta;
  double distorted =
      (((params[7] * theta2 + params[6]) * theta2 + params[5]) * theta2 +
       params[4]) *
          theta2 +
      1.0;
  distorted *= theta;
  return {params[0] * bearing.x() * distorted / radius + params[2],
          params[1] * bearing.y() * distorted / radius + params[3]};
}

Eigen::Matrix<double, 8, 1> fitX3McapKb4(const X3V3Lens& lens) {
  struct Sample {
    Eigen::Vector3d bearing;
    Eigen::Vector2d pixel;
  };
  constexpr int kSampleStep = 12;
  constexpr double kValidRadiusRatio = 0.92;
  constexpr int kMaxIterations = 60;
  const double radius =
      0.5 * std::min(lens.width, lens.height) * kValidRadiusRatio;
  std::vector<Sample> samples;
  for (double y = 0.5 * kSampleStep; y < lens.height; y += kSampleStep) {
    for (double x = 0.5 * kSampleStep; x < lens.width; x += kSampleStep) {
      if (std::hypot(x - lens.cx, y - lens.cy) > radius) continue;
      Eigen::Vector3d bearing;
      if (!unprojectX3McapLens(lens, x, y, &bearing)) continue;
      if (std::atan2(std::hypot(bearing.x(), bearing.y()), bearing.z()) >
          175.0 * M_PI / 180.0) {
        continue;
      }
      samples.push_back({bearing, Eigen::Vector2d(x, y)});
    }
  }
  if (samples.size() < 16) {
    throw std::runtime_error(
        "not enough valid Insta360 V3 samples for KB4 fitting");
  }

  Eigen::Matrix<double, 8, 1> params;
  params << lens.fx, lens.fy, lens.cx, lens.cy, 0.0, 0.0, 0.0, 0.0;
  const Eigen::Matrix<double, 8, 1> eps =
      (Eigen::Matrix<double, 8, 1>() << 1e-3, 1e-3, 1e-3, 1e-3, 1e-6, 1e-6,
       1e-6, 1e-6)
          .finished();
  auto cost = [&](const Eigen::Matrix<double, 8, 1>& candidate) {
    double value = 0.0;
    for (const Sample& sample : samples) {
      const Eigen::Vector2d residual =
          projectKb4(candidate, sample.bearing) - sample.pixel;
      value += 0.5 * residual.squaredNorm();
    }
    return value;
  };

  double damping = 1e-3;
  double current_cost = cost(params);
  for (int iter = 0; iter < kMaxIterations; ++iter) {
    Eigen::Matrix<double, 8, 8> hessian = Eigen::Matrix<double, 8, 8>::Zero();
    Eigen::Matrix<double, 8, 1> gradient = Eigen::Matrix<double, 8, 1>::Zero();
    for (const Sample& sample : samples) {
      const Eigen::Vector2d projection = projectKb4(params, sample.bearing);
      const Eigen::Vector2d residual = projection - sample.pixel;
      Eigen::Matrix<double, 2, 8> jacobian;
      for (int column = 0; column < 8; ++column) {
        Eigen::Matrix<double, 8, 1> perturbed = params;
        perturbed[column] += eps[column];
        jacobian.col(column) =
            (projectKb4(perturbed, sample.bearing) - projection) / eps[column];
      }
      hessian.noalias() += jacobian.transpose() * jacobian;
      gradient.noalias() += jacobian.transpose() * residual;
    }
    for (int i = 0; i < 8; ++i) {
      hessian(i, i) += damping * std::max(1.0, hessian(i, i));
    }
    const Eigen::Matrix<double, 8, 1> delta =
        hessian.partialPivLu().solve(-gradient);
    if (!delta.allFinite()) {
      damping *= 10.0;
      continue;
    }
    const Eigen::Matrix<double, 8, 1> candidate = params + delta;
    const double candidate_cost = cost(candidate);
    if (std::isfinite(candidate_cost) && candidate_cost < current_cost) {
      params = candidate;
      current_cost = candidate_cost;
      damping = std::max(1e-12, damping * 0.3);
      if (delta.norm() < 1e-9) break;
    } else {
      damping *= 10.0;
    }
  }
  return params;
}

X3V3Lens x3LensFromCameraInfo(const X3McapCameraInfoMsg& info,
                              const X3McapIO::Options& options) {
  if (info.distortion_model != "insta360_v3") {
    throw std::runtime_error("CameraInfo frame " + info.header.frame_id +
                             " uses unsupported distortion_model '" +
                             info.distortion_model + "'");
  }
  if (info.distortion.size() != 6) {
    throw std::runtime_error("CameraInfo frame " + info.header.frame_id +
                             " must contain D=[xi,k1,k2,k3,p1,p2]");
  }
  if (info.width == 0 || info.height == 0 || info.width != info.height ||
      !(info.k[0] > 0.0) || !(info.k[4] > 0.0)) {
    throw std::runtime_error(
        "CameraInfo frame " + info.header.frame_id +
        " has invalid X3 image dimensions or focal lengths");
  }
  const int target_width =
      std::max(1, static_cast<int>(std::llround(info.width *
                                               options.resize_ratio)));
  const int target_height =
      std::max(1, static_cast<int>(std::llround(info.height *
                                               options.resize_ratio)));
  X3V3Lens lens;
  lens.xi = info.distortion[0];
  lens.fx = info.k[0];
  lens.fy = info.k[4];
  lens.cx = info.k[2];
  lens.cy = info.k[5];
  lens.k1 = info.distortion[1];
  lens.k2 = info.distortion[2];
  lens.k3 = info.distortion[3];
  lens.p1 = info.distortion[4];
  lens.p2 = info.distortion[5];
  lens.width = static_cast<int>(info.width);
  lens.height = static_cast<int>(info.height);

  const double crop_width =
      info.width * options.calib_crop_dst_width /
      options.calib_crop_src_width;
  const double crop_height =
      info.height * options.calib_crop_dst_height /
      options.calib_crop_src_height;
  const double crop_x = lens.cx - 0.5 * crop_width;
  const double crop_y = lens.cy - 0.5 * crop_height;
  const double scale_x = target_width / crop_width;
  const double scale_y = target_height / crop_height;
  lens.fx *= scale_x;
  lens.fy *= scale_y;
  lens.cx = (lens.cx - crop_x) * scale_x;
  lens.cy = (lens.cy - crop_y) * scale_y;
  lens.width = target_width;
  lens.height = target_height;
  return lens;
}

const X3McapStaticTransform& findX3StaticTransform(
    const std::vector<X3McapStaticTransform>& transforms,
    const std::string& parent_frame, const std::string& child_frame) {
  const X3McapStaticTransform* match = nullptr;
  for (const X3McapStaticTransform& transform : transforms) {
    if (transform.header.frame_id != parent_frame ||
        transform.child_frame_id != child_frame) {
      continue;
    }
    if (match) {
      throw std::runtime_error("duplicate /tf_static transform " +
                               parent_frame + " -> " + child_frame);
    }
    match = &transform;
  }
  if (!match) {
    throw std::runtime_error("missing /tf_static transform " + parent_frame +
                             " -> " + child_frame);
  }
  if (!match->translation.allFinite() ||
      !match->rotation.coeffs().allFinite() || match->rotation.norm() < 1e-12) {
    throw std::runtime_error("invalid /tf_static transform " + parent_frame +
                             " -> " + child_frame);
  }
  return *match;
}

Calibration<double> makeX3McapCalibration(
    const X3McapIO::Options& options,
    const std::map<std::string, X3McapCameraInfoMsg>& camera_infos,
    const std::vector<X3McapStaticTransform>& transforms) {
  const std::string sensor_namespace = x3McapNamespaceFor(options.sensor_group);
  const std::string prefix = sensor_namespace + "_";
  const std::string legacy_imu_frame = prefix + "imu_frame";
  const bool has_legacy_imu_frame = std::any_of(
      transforms.begin(), transforms.end(),
      [&](const X3McapStaticTransform& transform) {
        return transform.header.frame_id == legacy_imu_frame &&
               (transform.child_frame_id == prefix + "camera_back" ||
                transform.child_frame_id == prefix + "camera_front");
      });
  const std::string imu_frame =
      has_legacy_imu_frame ? legacy_imu_frame : prefix + "imu";
  std::map<std::string, X3V3Lens> lenses;
  std::map<std::string, Sophus::SE3d> legacy_transforms;

  for (const std::string& camera_name :
       {std::string("back"), std::string("front")}) {
    const std::string topic = "/" + sensor_namespace + "/camera_" +
                              camera_name + "/camera_info";
    const auto info_it = camera_infos.find(topic);
    if (info_it == camera_infos.end()) {
      throw std::runtime_error("missing CameraInfo topic " + topic);
    }
    const std::string camera_frame = prefix + "camera_" + camera_name;
    if (info_it->second.header.frame_id != camera_frame) {
      throw std::runtime_error(topic + " frame_id is '" +
                               info_it->second.header.frame_id +
                               "', expected '" + camera_frame + "'");
    }
    lenses[camera_name] = x3LensFromCameraInfo(info_it->second, options);
    const X3McapStaticTransform& transform =
        findX3StaticTransform(transforms, imu_frame, camera_frame);
    legacy_transforms.emplace(
        camera_name,
        Sophus::SE3d(transform.rotation.normalized(), transform.translation));
  }
  if (options.has_T_imu_cam0) {
    return X3McapIO::buildCalibration(
        lenses.at("back"), lenses.at("front"), legacy_transforms.at("back"),
        legacy_transforms.at("front"), options.T_imu_cam0,
        options.camera_order);
  }
  return X3McapIO::buildCalibration(
      lenses.at("back"), lenses.at("front"), legacy_transforms.at("back"),
      legacy_transforms.at("front"), options.camera_order);
}

bool isX3McapSchema(const mcap::MessageView& view,
                    const std::string& schema_name) {
  return view.schema && view.schema->encoding == "ros2msg" &&
         view.channel->messageEncoding == "cdr" &&
         view.schema->name == schema_name;
}

fs::path resolveSingleMcapPath(const fs::path& input_path) {
  if (fs::is_regular_file(input_path)) {
    if (lowerAscii(input_path.extension().string()) != ".mcap") {
      throw std::runtime_error(
          "x3_mcap dataset path is a file but not .mcap: " +
          input_path.string());
    }
    return input_path;
  }

  if (!fs::is_directory(input_path)) {
    throw std::runtime_error("x3_mcap dataset path does not exist: " +
                             input_path.string());
  }

  std::vector<fs::path> mcap_files;
  for (const auto& entry : fs::recursive_directory_iterator(input_path)) {
    if (!fs::is_regular_file(entry.status())) continue;
    if (lowerAscii(entry.path().extension().string()) == ".mcap") {
      mcap_files.emplace_back(entry.path());
    }
  }
  std::sort(mcap_files.begin(), mcap_files.end());

  if (mcap_files.empty()) {
    throw std::runtime_error("no .mcap file found under " +
                             input_path.string());
  }
  if (mcap_files.size() > 1) {
    throw std::runtime_error("multiple .mcap files found under " +
                             input_path.string() +
                             "; multi-file x3_mcap bags are not supported yet");
  }
  return mcap_files.front();
}

fs::path createX3McapCacheDir(const std::string& requested_cache_dir,
                              bool* owns_cache_dir) {
  if (!requested_cache_dir.empty()) {
    *owns_cache_dir = false;
    fs::create_directories(requested_cache_dir);
    return fs::path(requested_cache_dir);
  }

  const fs::path base = fs::temp_directory_path();
  const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
  for (int i = 0; i < 1000; ++i) {
    fs::path candidate = base / ("basalt_x3_mcap_" + std::to_string(now) +
                                 "_" + std::to_string(i));
    if (fs::create_directory(candidate)) {
      *owns_cache_dir = true;
      return candidate;
    }
  }
  throw std::runtime_error("unable to create temporary x3_mcap cache directory");
}

void validateX3McapOptions(const X3McapIO::Options& options) {
  if (options.sensor_group != "left" && options.sensor_group != "head" &&
      options.sensor_group != "right") {
    throw std::runtime_error(
        "--x3-mcap-sensor-group must be explicitly set to left, head, or right");
  }
  if (options.camera_order.size() != 2) {
    throw std::runtime_error("--x3-mcap-camera-order must select two cameras");
  }
  std::set<std::string> selected;
  for (const std::string& name : options.camera_order) {
    if (name != "front" && name != "back") {
      throw std::runtime_error("--x3-mcap-camera-order entries must be front or back");
    }
    selected.insert(name);
  }
  if (selected.size() != 2) {
    throw std::runtime_error("--x3-mcap-camera-order must contain front and back exactly once");
  }
  if (!(options.resize_ratio > 0.0 && options.resize_ratio <= 1.0)) {
    throw std::runtime_error("--x3-mcap-resize-ratio must be in (0, 1]");
  }
  if (options.downsample < 1) {
    throw std::runtime_error("--x3-downsample must be >= 1");
  }
  if (options.auto_calibration) {
    if (!options.has_calib_crop) {
      throw std::runtime_error(
          "x3_mcap auto calibration requires "
          "config.x3_mcap_calib_crop");
    }
    if (!std::isfinite(options.calib_crop_src_width) ||
        !std::isfinite(options.calib_crop_src_height) ||
        !std::isfinite(options.calib_crop_dst_width) ||
        !std::isfinite(options.calib_crop_dst_height) ||
        !(options.calib_crop_src_width > 0.0) ||
        !(options.calib_crop_src_height > 0.0) ||
        !(options.calib_crop_dst_width > 0.0) ||
        !(options.calib_crop_dst_height > 0.0) ||
        options.calib_crop_dst_width > options.calib_crop_src_width ||
        options.calib_crop_dst_height > options.calib_crop_src_height) {
      throw std::runtime_error("invalid x3_mcap calibration crop dimensions");
    }
    if (!options.expected_resolutions.empty()) {
      throw std::runtime_error(
          "x3_mcap auto calibration must not receive external resolutions");
    }
  } else {
    if (options.expected_resolutions.size() != 2) {
      throw std::runtime_error(
          "x3_mcap requires exactly two external calibration resolutions");
    }
    for (size_t i = 0; i < options.expected_resolutions.size(); ++i) {
      if (options.expected_resolutions[i].x() <= 0 ||
          options.expected_resolutions[i].y() <= 0) {
        throw std::runtime_error(
            "x3_mcap external calibration resolution must be positive");
      }
    }
  }
}

ManagedImage<uint16_t>::Ptr makeGrayX3McapImage(const Eigen::Vector2i& resolution) {
  ManagedImage<uint16_t>::Ptr img(
      new ManagedImage<uint16_t>(resolution.x(), resolution.y()));
  std::fill(img->ptr, img->ptr + img->size(), uint16_t(32768));
  return img;
}

ManagedImage<uint16_t>::Ptr convertX3McapFrameToBasalt(
    const cv::Mat& input, double resize_ratio, const Eigen::Vector2i& expected_resolution,
    const std::string& context) {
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

  if (resized.cols != expected_resolution.x() ||
      resized.rows != expected_resolution.y()) {
    std::ostringstream os;
    os << context << ": resized image is " << resized.cols << "x" << resized.rows
       << " but external calibration expects " << expected_resolution.x() << "x"
       << expected_resolution.y() << ". Adjust --x3-mcap-resize-ratio or --cam-calib.";
    throw std::runtime_error(os.str());
  }

  ManagedImage<uint16_t>::Ptr output(
      new ManagedImage<uint16_t>(resized.cols, resized.rows));
  if (resized.type() == CV_8UC1) {
    const uint8_t* data_in = resized.ptr<uint8_t>();
    for (int i = 0; i < resized.cols * resized.rows; ++i) {
      output->ptr[i] = static_cast<uint16_t>(data_in[i]) << 8;
    }
  } else if (resized.type() == CV_16UC1) {
    std::memcpy(output->ptr, resized.ptr<uint16_t>(),
                resized.cols * resized.rows * sizeof(uint16_t));
  } else {
    throw std::runtime_error(context + ": unsupported decoded image type " +
                             std::to_string(resized.type()));
  }
  return output;
}

}  // namespace

X3McapCameraExtrinsics X3McapIO::buildMcapCameraExtrinsics(
    const Sophus::SE3d& legacy_T_imu_back,
    const Sophus::SE3d& legacy_T_imu_front) {
  Eigen::Matrix3d legacy_imu_body;
  legacy_imu_body << 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0;
  const Eigen::Matrix3d documented_front =
      documentedX3BodyToCamera(legacy_T_imu_front.rotationMatrix(), "front");
  const Eigen::Matrix3d r_imu_body =
      legacy_imu_body * legacy_T_imu_front.rotationMatrix().transpose() *
      documented_front;

  const auto convert = [&](const Sophus::SE3d& legacy_T_imu_camera,
                           const std::string& camera_name) {
    const Eigen::Matrix3d r_i_c =
        r_imu_body * documentedX3BodyToCamera(
                         legacy_T_imu_camera.rotationMatrix(), camera_name)
                         .transpose();
    const Eigen::Vector3d t_i_c = -r_i_c * legacy_T_imu_camera.translation();
    return Sophus::SE3d(Eigen::Quaterniond(r_i_c).normalized(), t_i_c);
  };

  X3McapCameraExtrinsics result;
  result.T_imu_back = convert(legacy_T_imu_back, "back");
  result.T_imu_front = convert(legacy_T_imu_front, "front");
  return result;
}

namespace {

Calibration<double> buildX3McapCalibrationImpl(
    const X3V3Lens& back_lens, const X3V3Lens& front_lens,
    const Sophus::SE3d& legacy_T_imu_back,
    const Sophus::SE3d& legacy_T_imu_front,
    const Sophus::SE3d* configured_T_imu_cam0,
    const std::vector<std::string>& camera_order) {
  if (camera_order.size() != 2 || camera_order[0] == camera_order[1] ||
      std::find(camera_order.begin(), camera_order.end(), "back") ==
          camera_order.end() ||
      std::find(camera_order.begin(), camera_order.end(), "front") ==
          camera_order.end()) {
    throw std::runtime_error(
        "X3 calibration camera order must contain back and front");
  }
  const std::map<std::string, X3V3Lens> lenses = {{"back", back_lens},
                                                  {"front", front_lens}};
  const X3McapCameraExtrinsics mcap_extrinsics =
      X3McapIO::buildMcapCameraExtrinsics(legacy_T_imu_back,
                                          legacy_T_imu_front);
  std::map<std::string, Sophus::SE3d> mcap_T_imu_camera = {
      {"back", mcap_extrinsics.T_imu_back},
      {"front", mcap_extrinsics.T_imu_front}};

  std::map<std::string, Sophus::SE3d> final_T_imu_camera = mcap_T_imu_camera;
  if (configured_T_imu_cam0) {
    // /tf_static contributes only the rigid transform between the cameras.
    const Sophus::SE3d T_cam0_cam1 =
        mcap_T_imu_camera.at("back").inverse() * mcap_T_imu_camera.at("front");
    final_T_imu_camera = {{"back", *configured_T_imu_cam0},
                          {"front", *configured_T_imu_cam0 * T_cam0_cam1}};
    std::cout << "X3McapIO: extrinsic source=config anchor; T_imu_cam0 "
                 "translation="
              << configured_T_imu_cam0->translation().transpose()
              << "; MCAP T_cam0_cam1 translation="
              << T_cam0_cam1.translation().transpose() << std::endl;
  } else {
    std::cout << "X3McapIO: extrinsic source=MCAP /tf_static fallback; "
                 "T_imu_cam0 translation="
              << mcap_T_imu_camera.at("back").translation().transpose()
              << "; T_imu_cam1 translation="
              << mcap_T_imu_camera.at("front").translation().transpose()
              << std::endl;
  }

  Calibration<double> calibration;
  calibration.imu_update_rate = 1000.0;
  calibration.accel_noise_std.setConstant(0.1);
  calibration.gyro_noise_std.setConstant(0.01);
  calibration.accel_bias_std.setConstant(0.005);
  calibration.gyro_bias_std.setConstant(0.0002);
  calibration.cam_time_offset_ns = 0;

  for (const std::string& camera_name : camera_order) {
    const X3V3Lens& lens = lenses.at(camera_name);
    const Eigen::Matrix<double, 8, 1> kb4 = fitX3McapKb4(lens);
    GenericCamera<double> camera = GenericCamera<double>::fromString("kb4");
    camera.variant = KannalaBrandtCamera4<double>(kb4);
    calibration.intrinsics.emplace_back(camera);
    calibration.resolution.emplace_back(lens.width, lens.height);

    calibration.T_i_c.emplace_back(final_T_imu_camera.at(camera_name));
  }
  return calibration;
}

}  // namespace

Calibration<double> X3McapIO::buildCalibration(
    const X3V3Lens& back_lens, const X3V3Lens& front_lens,
    const Sophus::SE3d& legacy_T_imu_back,
    const Sophus::SE3d& legacy_T_imu_front,
    const Sophus::SE3d& configured_T_imu_cam0,
    const std::vector<std::string>& camera_order) {
  return buildX3McapCalibrationImpl(
      back_lens, front_lens, legacy_T_imu_back, legacy_T_imu_front,
      &configured_T_imu_cam0, camera_order);
}

Calibration<double> X3McapIO::buildCalibration(
    const X3V3Lens& back_lens, const X3V3Lens& front_lens,
    const Sophus::SE3d& legacy_T_imu_back,
    const Sophus::SE3d& legacy_T_imu_front,
    const std::vector<std::string>& camera_order) {
  return buildX3McapCalibrationImpl(back_lens, front_lens, legacy_T_imu_back,
                                    legacy_T_imu_front, nullptr,
                                    camera_order);
}

struct X3McapCameraDecoder {
  cv::VideoCapture capture;
};

X3McapVioDataset::X3McapVioDataset(const Options& options) : options(options) {}

X3McapVioDataset::~X3McapVioDataset() {
  decoders.clear();
  if (owns_cache_dir && !cache_dir.empty()) {
    std::error_code ec;
    fs::remove_all(cache_dir, ec);
    if (ec) {
      std::cerr << "X3McapIO: warning: failed to remove temporary cache "
                << cache_dir << ": " << ec.message() << std::endl;
    }
  }
}

std::vector<ImageData> X3McapVioDataset::get_image_data(int64_t t_ns) {
  std::vector<ImageData> res(camera_topics.size());
  const auto frame_it = timestamp_to_frame.find(t_ns);
  if (frame_it == timestamp_to_frame.end()) {
    for (size_t cam_id = 0; cam_id < res.size(); ++cam_id) {
      res[cam_id].img = makeGrayX3McapImage(options.expected_resolutions[cam_id]);
    }
    return res;
  }

  const size_t common_index = frame_it->second;
  std::lock_guard<std::mutex> lock(decode_mutex);

  auto fill_gray = [&]() {
    for (size_t cam_id = 0; cam_id < res.size(); ++cam_id) {
      res[cam_id].img = makeGrayX3McapImage(options.expected_resolutions[cam_id]);
    }
  };

  if (common_index < next_common_decode_index) {
    bool all_cached = true;
    for (size_t cam_id = 0; cam_id < camera_topics.size(); ++cam_id) {
      if (!cached_images[cam_id] || cached_common_indices[cam_id] != common_index) {
        all_cached = false;
        break;
      }
    }
    if (all_cached) {
      for (size_t cam_id = 0; cam_id < camera_topics.size(); ++cam_id) {
        res[cam_id].img = cached_images[cam_id];
      }
    } else {
      fill_gray();
    }
    return res;
  }

  if (common_index > next_common_decode_index) {
    fill_gray();
    return res;
  }

  if (dual_fisheye_stream) {
    if (decoders.empty()) decoders.resize(1);
    if (!decoders[0]) decoders[0].reset(new X3McapCameraDecoder);
    if (!decoders[0]->capture.isOpened()) {
      decoders[0]->capture.open(stream_paths[0].string(), cv::CAP_ANY);
      if (!decoders[0]->capture.isOpened()) {
        std::cerr << "X3McapIO: OpenCV cannot decode " << stream_paths[0]
                  << ". Use an OpenCV build with FFmpeg/GStreamer H264 support."
                  << std::endl;
        std::abort();
      }
    }

    const size_t target_raw_index = common_raw_frame_indices[0][common_index];
    cv::Mat frame;
    while (next_raw_decode_indices[0] <= target_raw_index) {
      frame.release();
      if (!decoders[0]->capture.read(frame) || frame.empty()) {
        std::cerr << "X3McapIO: failed to decode dual-fisheye raw frame "
                  << next_raw_decode_indices[0] << " from " << stream_paths[0]
                  << std::endl;
        std::abort();
      }
      if (next_raw_decode_indices[0] == target_raw_index) {
        if (frame.cols % 2 != 0 || frame.cols != 2 * frame.rows) {
          std::cerr << "X3McapIO: dual-fisheye frame must contain two "
                       "horizontal square images, got "
                    << frame.cols << "x" << frame.rows << std::endl;
          std::abort();
        }
        const int lens_width = frame.cols / 2;
        for (size_t cam_id = 0; cam_id < camera_topics.size(); ++cam_id) {
          const std::string& camera_name = options.camera_order[cam_id];
          const int x = camera_name == "back" ? 0 : lens_width;
          try {
            cached_images[cam_id] = convertX3McapFrameToBasalt(
                frame(cv::Rect(x, 0, lens_width, frame.rows)),
                options.resize_ratio, options.expected_resolutions[cam_id],
                "X3McapIO " + camera_topics[cam_id] + " from dual_fisheye");
          } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            std::abort();
          }
          cached_common_indices[cam_id] = common_index;
        }
      }
      ++next_raw_decode_indices[0];
    }

    for (size_t cam_id = 0; cam_id < camera_topics.size(); ++cam_id) {
      res[cam_id].img = cached_images[cam_id];
    }
    ++next_common_decode_index;
    return res;
  }

  if (decoders.empty()) decoders.resize(camera_topics.size());
  for (size_t cam_id = 0; cam_id < camera_topics.size(); ++cam_id) {
    if (!decoders[cam_id]) decoders[cam_id].reset(new X3McapCameraDecoder);
    if (!decoders[cam_id]->capture.isOpened()) {
      decoders[cam_id]->capture.open(stream_paths[cam_id].string(), cv::CAP_ANY);
      if (!decoders[cam_id]->capture.isOpened()) {
        std::cerr << "X3McapIO: OpenCV cannot decode " << stream_paths[cam_id]
                  << ". Use an OpenCV build with FFmpeg/GStreamer H264 support."
                  << std::endl;
        std::abort();
      }
    }

    const size_t target_raw_index = common_raw_frame_indices[cam_id][common_index];
    cv::Mat frame;
    while (next_raw_decode_indices[cam_id] <= target_raw_index) {
      frame.release();
      if (!decoders[cam_id]->capture.read(frame) || frame.empty()) {
        std::cerr << "X3McapIO: failed to decode raw frame "
                  << next_raw_decode_indices[cam_id] << " for "
                  << camera_topics[cam_id] << " from " << stream_paths[cam_id]
                  << std::endl;
        std::abort();
      }
      if (next_raw_decode_indices[cam_id] == target_raw_index) {
        try {
          cached_images[cam_id] = convertX3McapFrameToBasalt(
              frame, options.resize_ratio, options.expected_resolutions[cam_id],
              "X3McapIO " + camera_topics[cam_id]);
        } catch (const std::exception& e) {
          std::cerr << e.what() << std::endl;
          std::abort();
        }
        cached_common_indices[cam_id] = common_index;
      }
      ++next_raw_decode_indices[cam_id];
    }

    res[cam_id].img = cached_images[cam_id];
  }

  ++next_common_decode_index;
  return res;
}

void X3McapIO::setOptions(const Options& options) { g_x3_mcap_options = options; }

X3McapIO::Options X3McapIO::getOptions() { return g_x3_mcap_options; }

const Calibration<double>& X3McapIO::get_generated_calibration() const {
  if (!has_generated_calibration_) {
    throw std::runtime_error("X3McapIO has no generated calibration");
  }
  return generated_calibration_;
}

void X3McapIO::read(const std::string& path_str) {
  try {
    has_generated_calibration_ = false;
    validateX3McapOptions(g_x3_mcap_options);
    const fs::path input_path(path_str);
    const fs::path mcap_path = resolveSingleMcapPath(input_path);

    bool owns_cache_dir = false;
    const fs::path cache_dir = createX3McapCacheDir(g_x3_mcap_options.cache_dir,
                                                    &owns_cache_dir);

    data.reset(new X3McapVioDataset(g_x3_mcap_options));
    data->mcap_path = mcap_path;
    data->cache_dir = cache_dir;
    data->owns_cache_dir = owns_cache_dir;
    data->camera_topics.reserve(2);
    for (const std::string& camera_name : g_x3_mcap_options.camera_order) {
      data->camera_topics.emplace_back(
          x3McapTopicFor(g_x3_mcap_options.sensor_group, camera_name));
    }
    data->stream_paths = {cache_dir / "cam0.h264", cache_dir / "cam1.h264"};
    data->camera_timestamps.resize(2);
    data->common_raw_frame_indices.resize(2);

    std::vector<std::ofstream> streams(2);
    for (size_t cam_id = 0; cam_id < streams.size(); ++cam_id) {
      streams[cam_id].open(data->stream_paths[cam_id], std::ios::binary);
      if (!streams[cam_id].is_open()) {
        throw std::runtime_error("unable to write " + data->stream_paths[cam_id].string());
      }
    }

    const fs::path dual_fisheye_stream_path = cache_dir / "dual_fisheye.h264";
    std::ofstream dual_fisheye_stream(dual_fisheye_stream_path,
                                      std::ios::binary);
    if (!dual_fisheye_stream.is_open()) {
      throw std::runtime_error("unable to write " +
                               dual_fisheye_stream_path.string());
    }

    std::map<std::string, size_t> camera_topic_to_id;
    for (size_t cam_id = 0; cam_id < data->camera_topics.size(); ++cam_id) {
      camera_topic_to_id[data->camera_topics[cam_id]] = cam_id;
    }
    const std::string imu_topic = x3McapImuTopicFor(g_x3_mcap_options.sensor_group);
    const std::string dual_fisheye_topic =
        x3McapDualFisheyeTopicFor(g_x3_mcap_options.sensor_group);
    std::set<std::string> camera_info_topics;
    const std::string sensor_namespace =
        x3McapNamespaceFor(g_x3_mcap_options.sensor_group);
    for (const std::string& camera_name : {std::string("back"),
                                           std::string("front")}) {
      camera_info_topics.insert("/" + sensor_namespace + "/camera_" +
                                camera_name + "/camera_info");
    }
    std::map<std::string, X3McapCameraInfoMsg> camera_infos;
    std::vector<X3McapStaticTransform> static_transforms;

    std::vector<size_t> raw_camera_message_counts(2, 0);
    std::vector<int64_t> dual_fisheye_timestamps;
    size_t dual_fisheye_message_count = 0;
    size_t ignored_messages = 0;
    size_t total_messages = 0;

    mcap::McapReader reader;
    const auto open_status = reader.open(mcap_path.string());
    if (!open_status.ok()) {
      throw std::runtime_error("failed to open MCAP " + mcap_path.string() +
                               ": " + open_status.message);
    }

    auto on_problem = [&](const mcap::Status& status) {
      std::cerr << "X3McapIO: MCAP reader warning: " << status.message
                << std::endl;
    };

    int64_t last_imu_t_ns = std::numeric_limits<int64_t>::min();
    for (const auto& view : reader.readMessages(on_problem)) {
      ++total_messages;
      const std::string& topic = view.channel->topic;
      try {
        if (topic == imu_topic && isX3McapSchema(view, "sensor_msgs/msg/Imu")) {
          const X3McapImuMsg msg = parseX3McapImuMessage(view.message);
          const int64_t t_ns = static_cast<int64_t>(
              timestampFromHeaderOrLogTime(msg.header, view.message.logTime));
          if (t_ns <= last_imu_t_ns) continue;
          last_imu_t_ns = t_ns;

          data->gyro_data.emplace_back();
          data->gyro_data.back().timestamp_ns = t_ns;
          data->gyro_data.back().data = msg.angular_velocity;

          data->accel_data.emplace_back();
          data->accel_data.back().timestamp_ns = t_ns;
          data->accel_data.back().data = msg.linear_acceleration;
        } else if (camera_topic_to_id.count(topic) > 0 &&
                   isX3McapSchema(view, "sensor_msgs/msg/CompressedImage")) {
          const size_t cam_id = camera_topic_to_id.at(topic);
          const X3McapCompressedImageMsg msg =
              parseX3McapCompressedImageMessage(view.message);
          if (msg.format != "h264") {
            throw std::runtime_error("compressed image format is " + msg.format +
                                     ", expected h264");
          }
          streams[cam_id].write(reinterpret_cast<const char*>(msg.data.data()),
                                static_cast<std::streamsize>(msg.data.size()));
          if (!streams[cam_id].good()) {
            throw std::runtime_error("failed while writing " +
                                     data->stream_paths[cam_id].string());
          }
          const int64_t t_ns = static_cast<int64_t>(
              timestampFromHeaderOrLogTime(msg.header, view.message.logTime));
          data->camera_timestamps[cam_id].emplace_back(t_ns);
          ++raw_camera_message_counts[cam_id];
        } else if (topic == dual_fisheye_topic &&
                   isX3McapSchema(view, "sensor_msgs/msg/CompressedImage")) {
          const X3McapCompressedImageMsg msg =
              parseX3McapCompressedImageMessage(view.message);
          if (msg.format != "h264") {
            throw std::runtime_error("compressed image format is " + msg.format +
                                     ", expected h264");
          }
          dual_fisheye_stream.write(
              reinterpret_cast<const char*>(msg.data.data()),
              static_cast<std::streamsize>(msg.data.size()));
          if (!dual_fisheye_stream.good()) {
            throw std::runtime_error("failed while writing " +
                                     dual_fisheye_stream_path.string());
          }
          dual_fisheye_timestamps.emplace_back(static_cast<int64_t>(
              timestampFromHeaderOrLogTime(msg.header, view.message.logTime)));
          ++dual_fisheye_message_count;
        } else if (g_x3_mcap_options.auto_calibration &&
                   camera_info_topics.count(topic) > 0 &&
                   isX3McapSchema(view, "sensor_msgs/msg/CameraInfo")) {
          const X3McapCameraInfoMsg msg =
              parseX3McapCameraInfoMessage(view.message);
          const auto existing = camera_infos.find(topic);
          if (existing == camera_infos.end()) {
            camera_infos.emplace(topic, msg);
          } else if (!cameraInfoEquivalent(existing->second, msg)) {
            throw std::runtime_error("CameraInfo changed within MCAP topic " +
                                     topic);
          }
        } else if (g_x3_mcap_options.auto_calibration && topic == "/tf_static" &&
                   isX3McapSchema(view, "tf2_msgs/msg/TFMessage")) {
          const std::vector<X3McapStaticTransform> parsed =
              parseX3McapTfMessage(view.message);
          static_transforms.insert(static_transforms.end(), parsed.begin(),
                                   parsed.end());
        } else {
          ++ignored_messages;
        }
      } catch (const std::exception& e) {
        std::ostringstream os;
        os << "failed to parse message on " << topic << " at log_time "
           << view.message.logTime << ": " << e.what();
        throw std::runtime_error(os.str());
      }
    }
    reader.close();
    for (auto& stream : streams) stream.close();
    dual_fisheye_stream.close();

    const bool has_legacy_streams =
        raw_camera_message_counts[0] > 0 && raw_camera_message_counts[1] > 0;
    if (!has_legacy_streams && dual_fisheye_message_count > 0) {
      data->dual_fisheye_stream = true;
      data->stream_paths = {dual_fisheye_stream_path};
      data->camera_timestamps[0] = dual_fisheye_timestamps;
      data->camera_timestamps[1] = dual_fisheye_timestamps;
      raw_camera_message_counts[0] = dual_fisheye_message_count;
      raw_camera_message_counts[1] = dual_fisheye_message_count;
    }

    if (g_x3_mcap_options.auto_calibration) {
      generated_calibration_ = makeX3McapCalibration(
          g_x3_mcap_options, camera_infos, static_transforms);
      has_generated_calibration_ = true;
      data->options.expected_resolutions = generated_calibration_.resolution;
      std::cout << "X3McapIO: generated KB4 calibration from CameraInfo and "
                   "/tf_static; calibration center crop="
                << g_x3_mcap_options.calib_crop_src_width << "x"
                << g_x3_mcap_options.calib_crop_src_height << " -> "
                << g_x3_mcap_options.calib_crop_dst_width << "x"
                << g_x3_mcap_options.calib_crop_dst_height
                << std::endl;
    }

    if (data->gyro_data.size() < 2 ||
        data->gyro_data.size() != data->accel_data.size()) {
      throw std::runtime_error("not enough valid IMU samples for " + imu_topic);
    }
    for (size_t cam_id = 0; cam_id < 2; ++cam_id) {
      if (data->camera_timestamps[cam_id].empty()) {
        throw std::runtime_error("no H264 images found for " + data->camera_topics[cam_id]);
      }
    }

    std::map<int64_t, size_t> cam1_by_timestamp;
    for (size_t i = 0; i < data->camera_timestamps[1].size(); ++i) {
      cam1_by_timestamp.emplace(data->camera_timestamps[1][i], i);
    }

    int64_t last_full_rate_t_ns = std::numeric_limits<int64_t>::min();
    int64_t last_vio_t_ns = std::numeric_limits<int64_t>::min();
    for (size_t i = 0; i < data->camera_timestamps[0].size(); ++i) {
      const int64_t t_ns = data->camera_timestamps[0][i];
      const auto other = cam1_by_timestamp.find(t_ns);
      if (other == cam1_by_timestamp.end()) continue;
      if (t_ns > last_full_rate_t_ns) {
        data->full_rate_image_timestamps.emplace_back(t_ns);
        last_full_rate_t_ns = t_ns;
      }
      if (i % g_x3_mcap_options.downsample != 0 || t_ns <= last_vio_t_ns)
        continue;
      last_vio_t_ns = t_ns;
      data->timestamp_to_frame[t_ns] = data->image_timestamps.size();
      data->image_timestamps.emplace_back(t_ns);
      data->common_raw_frame_indices[0].emplace_back(i);
      data->common_raw_frame_indices[1].emplace_back(other->second);
    }

    if (data->image_timestamps.empty()) {
      throw std::runtime_error("selected X3 MCAP cameras have no common timestamps");
    }

    const int64_t first_img = data->image_timestamps.front();
    const int64_t last_img = data->image_timestamps.back();
    const int64_t first_imu = data->gyro_data.front().timestamp_ns;
    const int64_t last_imu = data->gyro_data.back().timestamp_ns;
    if (last_imu < last_img) {
      std::ostringstream os;
      os << "IMU timestamps do not cover image timestamps. image=[" << first_img
         << ", " << last_img << "] imu=[" << first_imu << ", " << last_imu
         << "]";
      throw std::runtime_error(os.str());
    }
    if (first_imu > first_img) {
      std::cerr << "X3McapIO: warning: first IMU timestamp is later than "
                   "first image timestamp; continuing with the first available "
                   "IMU sample. gap_ns="
                << first_imu - first_img << " image=[" << first_img << ", "
                << last_img << "] imu=[" << first_imu << ", " << last_imu
                << "]" << std::endl;
    }

    data->next_common_decode_index = std::min(g_x3_mcap_options.start_frame_index,
                                              data->image_timestamps.size());
    if (g_x3_mcap_options.start_timestamp_ns !=
        std::numeric_limits<int64_t>::min()) {
      const auto start_it = std::upper_bound(
          data->image_timestamps.begin(), data->image_timestamps.end(),
          g_x3_mcap_options.start_timestamp_ns);
      data->next_common_decode_index = std::max(
          data->next_common_decode_index,
          static_cast<size_t>(std::distance(data->image_timestamps.begin(),
                                            start_it)));
    }
    data->next_raw_decode_indices.assign(data->dual_fisheye_stream ? 1 : 2, 0);
    data->cached_common_indices.assign(2, std::numeric_limits<size_t>::max());
    data->cached_images.resize(2);
    data->decoders.resize(data->dual_fisheye_stream ? 1 : 2);

    const double imu_dt_ns = medianDtNs(data->gyro_data);
    const double imu_rate_hz = imu_dt_ns > 0.0 ? 1e9 / imu_dt_ns : 0.0;
    std::cout << "X3McapIO: mcap=" << mcap_path << " cache=" << cache_dir
              << " sensor_group=" << g_x3_mcap_options.sensor_group
              << " camera_order=[" << g_x3_mcap_options.camera_order[0] << ", "
              << g_x3_mcap_options.camera_order[1] << "] layout="
              << (data->dual_fisheye_stream
                      ? "dual_fisheye(left=back,right=front)"
                      : "separate_front_back")
              << " resize_ratio="
              << g_x3_mcap_options.resize_ratio << " downsample="
              << g_x3_mcap_options.downsample << " messages=" << total_messages
              << " ignored=" << ignored_messages << " common_raw_frames="
              << data->full_rate_image_timestamps.size() << " vio_frames="
              << data->image_timestamps.size() << " cam0_raw="
              << raw_camera_message_counts[0] << " cam1_raw="
              << raw_camera_message_counts[1] << " imu_samples="
              << data->gyro_data.size() << " imu_rate_hz=" << imu_rate_hz
              << " image_ns=[" << first_img << ", " << last_img << "] imu_ns=["
              << first_imu << ", " << last_imu << "]" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "X3McapIO: " << e.what() << std::endl;
    std::abort();
  }
}

}  // namespace basalt
