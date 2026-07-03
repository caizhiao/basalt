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
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace basalt {

struct X3VideoCapture {
  cv::VideoCapture value;
};

namespace {

X3IO::Options g_x3_options;

constexpr double kGravity = 9.80665;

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

int64_t timestampToNs(int64_t timestamp, double raw_dt) {
  if (raw_dt > 1e6) return timestamp;                  // nanoseconds
  if (raw_dt > 1e3) return timestamp * int64_t(1000);  // microseconds
  return timestamp * int64_t(1000000);                 // milliseconds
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

  res[0].img.reset(new ManagedImage<uint16_t>(dst_width, dst_height));
  convertImageToBasalt(frame, options.resize_ratio, *res[0].img);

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

  const int frame_count =
      static_cast<int>(std::llround(cap.get(cv::CAP_PROP_FRAME_COUNT)));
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
  data->dst_width =
      std::max(1, static_cast<int>(std::llround(width * g_x3_options.resize_ratio)));
  data->dst_height = std::max(
      1, static_cast<int>(std::llround(height * g_x3_options.resize_ratio)));

  data->accel_data.reserve(gyro_items.size());
  data->gyro_data.reserve(gyro_items.size());
  for (const auto& item : gyro_items) {
    const int64_t t_ns = timestampToNs(item.timestamp, imu_raw_dt);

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
    const int64_t t_ns = item.timestamp * int64_t(1000000);
    raw_exposure_by_t_ns[t_ns] = item.shutter_speed_s;
  }

  const bool use_metadata_frame_times =
      static_cast<int>(frame_time_items.size()) >= frame_count;
  const int64_t first_frame_ns =
      use_metadata_frame_times
          ? frame_time_items.front().timestamp * int64_t(1000000)
          : parser->GetFirstTimeStamp() * int64_t(1000000);
  data->first_frame_t_ns = first_frame_ns;

  data->image_timestamps.reserve(frame_count);
  for (int i = 0; i < frame_count; ++i) {
    int64_t frame_t_ns = use_metadata_frame_times
                             ? frame_time_items[i].timestamp * int64_t(1000000)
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
            << " accel_scale=" << accel_scale << " time_reference="
            << g_x3_options.time_reference << std::endl;
}

}  // namespace basalt
