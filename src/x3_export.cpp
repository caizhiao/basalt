/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <metaData.h>

#include <algorithm>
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

#include <basalt/utils/filesystem.h>

namespace {

namespace fs = basalt::fs;

constexpr double kGravity = 9.80665;

struct Options {
  std::string dataset_path;
  std::string output_path;
  std::string cam_index = "all";
  std::string calib_path;
  double resize_ratio = 0.25;
  std::string time_reference = "exposure_center";
  int64_t cam_time_offset_ns = 0;
  int jpeg_quality = 95;
  size_t max_frames = 0;
  bool overwrite = false;
};

struct CameraExport {
  int cam_index = 0;
  fs::path video_path;
};

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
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

cv::Mat resizeForExport(const cv::Mat& frame, double resize_ratio) {
  cv::Mat color;
  if (frame.channels() == 4) {
    cv::cvtColor(frame, color, cv::COLOR_BGRA2BGR);
  } else if (frame.channels() == 1) {
    cv::cvtColor(frame, color, cv::COLOR_GRAY2BGR);
  } else {
    color = frame;
  }

  if (std::abs(resize_ratio - 1.0) <= 1e-12) return color;

  cv::Mat resized;
  cv::resize(color, resized, cv::Size(), resize_ratio, resize_ratio,
             cv::INTER_AREA);
  return resized;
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
                    const Options& options, int& dst_width, int& dst_height) {
  cv::VideoCapture cap(camera.video_path.string(), cv::CAP_ANY);
  if (!cap.isOpened()) {
    throw std::runtime_error("OpenCV cannot open " + camera.video_path.string());
  }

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
  for (size_t frame_id = 0; frame_id < frame_limit; ++frame_id) {
    cv::Mat frame;
    if (!cap.read(frame) || frame.empty()) {
      std::cout << "cam" << camera.cam_index << ": stopped at unreadable frame "
                << frame_id << std::endl;
      break;
    }

    cv::Mat resized = resizeForExport(frame, options.resize_ratio);
    dst_width = resized.cols;
    dst_height = resized.rows;

    const std::string filename = frameFileName(frame_id);
    const fs::path image_path = data_dir / filename;
    if (!cv::imwrite(image_path.string(), resized, jpeg_params)) {
      throw std::runtime_error("Failed to write JPEG: " + image_path.string());
    }

    const int64_t t_ns = timestamps[frame_id];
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

  std::cout << "cam" << camera.cam_index << ": wrote " << written
            << " JPEG frames to " << data_dir << std::endl;
  return written;
}

void copyCalibrationIfRequested(const Options& options, const fs::path& output_path) {
  if (options.calib_path.empty()) return;
  const fs::path src(options.calib_path);
  if (!fs::exists(src)) {
    throw std::runtime_error("Calibration file does not exist: " + src.string());
  }
  fs::copy_file(src, output_path / "calibration.json",
                fs::copy_options::overwrite_existing);
  std::cout << "Copied calibration to " << (output_path / "calibration.json")
            << std::endl;
}

void writeDatasetManifest(const fs::path& output_path, const Options& options,
                          const std::vector<CameraExport>& cameras,
                          int src_width, int src_height, int dst_width,
                          int dst_height, double fps, size_t imu_count,
                          size_t image_count) {
  std::ofstream os(output_path / "dataset.json");
  if (!os.is_open()) throw std::runtime_error("Unable to write dataset.json");

  os << "{\n";
  os << "  \"dataset_type\": \"x3_jpeg\",\n";
  os << "  \"source_dataset_path\": \"" << options.dataset_path << "\",\n";
  os << "  \"resize_ratio\": " << options.resize_ratio << ",\n";
  os << "  \"time_reference\": \"" << options.time_reference << "\",\n";
  os << "  \"cam_time_offset_ns\": " << options.cam_time_offset_ns << ",\n";
  os << "  \"fps\": " << std::setprecision(17) << fps << ",\n";
  os << "  \"source_resolution\": [" << src_width << ", " << src_height
     << "],\n";
  os << "  \"image_resolution\": [" << dst_width << ", " << dst_height
     << "],\n";
  os << "  \"num_images_per_camera\": " << image_count << ",\n";
  os << "  \"num_imu_samples\": " << imu_count << ",\n";
  os << "  \"cameras\": [\n";
  for (size_t i = 0; i < cameras.size(); ++i) {
    os << "    {\"cam_index\": " << cameras[i].cam_index
       << ", \"video\": \"" << cameras[i].video_path.string() << "\"}";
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
  if (options.time_reference != "exposure_center" &&
      options.time_reference != "frame_pts") {
    throw std::runtime_error("--x3-time-reference must be exposure_center or frame_pts");
  }

  const fs::path dataset_path(options.dataset_path);
  const fs::path output_path(options.output_path);
  if (!fs::exists(dataset_path) || !fs::is_directory(dataset_path)) {
    throw std::runtime_error("Dataset path does not exist or is not a directory: " +
                             dataset_path.string());
  }
  ensureOutputDirectory(output_path, options.overwrite);

  const std::vector<fs::path> insv_files = listInsvFiles(dataset_path);
  if (insv_files.empty()) {
    throw std::runtime_error("No .insv files found in " + dataset_path.string());
  }

  std::vector<CameraExport> cameras;
  for (const int cam_index : parseCamSelection(options.cam_index)) {
    cameras.push_back({cam_index, selectVideoFile(insv_files, cam_index)});
  }

  const fs::path metadata_file = selectMetadataOwnerFile(insv_files);
  auto parser = std::make_shared<ins_metadata::MetaDataParser>();
  if (!parser->Parse(metadata_file.string())) {
    throw std::runtime_error("Failed to parse metadata from " + metadata_file.string());
  }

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

  cv::VideoCapture probe(cameras.front().video_path.string(), cv::CAP_ANY);
  if (!probe.isOpened()) {
    throw std::runtime_error("OpenCV cannot open " + cameras.front().video_path.string());
  }
  const int frame_count =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_COUNT)));
  const double fps = probe.get(cv::CAP_PROP_FPS);
  const int src_width =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_WIDTH)));
  const int src_height =
      static_cast<int>(std::llround(probe.get(cv::CAP_PROP_FRAME_HEIGHT)));
  if (frame_count <= 0 || !(fps > 0.0) || src_width <= 0 || src_height <= 0) {
    throw std::runtime_error("Invalid video metadata for " +
                             cameras.front().video_path.string());
  }

  std::vector<int64_t> raw_imu_ts;
  raw_imu_ts.reserve(gyro_items.size());
  for (const auto& item : gyro_items) raw_imu_ts.emplace_back(item.timestamp);

  std::cout << "X3 export: metadata=" << metadata_file << " frames="
            << frame_count << " fps=" << fps << " source=" << src_width
            << "x" << src_height << " imu_samples=" << gyro_items.size()
            << " imu_raw_median_dt=" << medianRawDt(raw_imu_ts) << std::endl;

  std::map<int64_t, int64_t> exposure_by_image_t_ns;
  const std::vector<int64_t> image_timestamps = buildImageTimestamps(
      frame_count, fps, *parser, frame_time_items, exposure_by_t_ns, options,
      exposure_by_image_t_ns);

  writeImuCsv(output_path, gyro_items);
  copyCalibrationIfRequested(options, output_path);

  int dst_width = 0;
  int dst_height = 0;
  size_t min_images = std::numeric_limits<size_t>::max();
  for (const auto& camera : cameras) {
    min_images = std::min(min_images,
                          exportCamera(camera, output_path, image_timestamps,
                                       exposure_by_image_t_ns, options, dst_width,
                                       dst_height));
  }

  writeDatasetManifest(output_path, options, cameras, src_width, src_height,
                       dst_width, dst_height, fps, gyro_items.size(), min_images);
  std::cout << "Wrote dataset manifest to " << (output_path / "dataset.json")
            << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  CLI::App app{"Export Insta360 X3 .insv videos to resized color JPEG frames plus IMU metadata."};
  app.add_option("--dataset-path", options.dataset_path,
                 "Directory containing X3 .insv files")
      ->required();
  app.add_option("--output-path", options.output_path,
                 "Output directory for decoded dataset")
      ->required();
  app.add_option("--x3-cam-index", options.cam_index,
                 "Camera index to export: all, 0, 1, or 0,1");
  app.add_option("--x3-resize-ratio", options.resize_ratio,
                 "Resize ratio applied before writing JPEG images");
  app.add_option("--x3-time-reference", options.time_reference,
                 "Image timestamp mode: exposure_center or frame_pts");
  app.add_option("--x3-cam-time-offset-ns", options.cam_time_offset_ns,
                 "Additional camera-to-IMU time offset in nanoseconds");
  app.add_option("--cam-calib", options.calib_path,
                 "Calibration JSON to copy to output/calibration.json");
  app.add_option("--jpeg-quality", options.jpeg_quality,
                 "JPEG quality in [1, 100]");
  app.add_option("--max-frames", options.max_frames,
                 "Optional frame limit for testing; 0 exports all frames");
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
