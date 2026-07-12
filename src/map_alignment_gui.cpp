/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#define MCAP_IMPLEMENTATION
#define MCAP_COMPRESSION_NO_LZ4
#define MCAP_COMPRESSION_NO_ZSTD
#include <mcap/reader.hpp>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <pangolin/display/default_font.h>
#include <pangolin/display/image_view.h>
#include <pangolin/gl/gldraw.h>
#include <pangolin/pangolin.h>

#include <basalt/io/dataset_io_x3.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/mapper_trajectory.h>
#include <basalt/utils/vis_utils.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace fs = basalt::fs;

constexpr size_t kNumCameras = 4;
constexpr size_t kLeftFront = 0;
constexpr size_t kLeftBack = 1;
constexpr size_t kRightFront = 2;
constexpr size_t kRightBack = 3;

const std::array<std::string, kNumCameras> kTopics = {
    "/left_glove/camera_front/h264", "/left_glove/camera_back/h264",
    "/right_glove/camera_front/h264", "/right_glove/camera_back/h264"};

const std::array<std::string, kNumCameras> kLabels = {
    "Left Front", "Left Back", "Right Front", "Right Back"};

const std::array<std::string, kNumCameras> kStreamNames = {
    "left_front.h264", "left_back.h264", "right_front.h264", "right_back.h264"};

// Pangolin LayoutEqual fills the grid in insertion order.
const std::array<size_t, kNumCameras> kDisplayOrder = {kLeftFront, kRightFront,
                                                       kLeftBack, kRightBack};

struct Options {
  std::string alignment_dir;
  std::string mcap_path;
  std::string cache_dir;
  double image_scale = 0.25;
  size_t frame_cache_size = 32;
  double max_sync_delta_ms = 50.0;
  bool validate_only = false;
};

struct MapPoint {
  Eigen::Vector3d position;
  std::array<uint8_t, 3> color{};
};

struct AlignmentData {
  basalt::PoseTrajectory left_trajectory;
  basalt::PoseTrajectory right_trajectory;
  std::vector<MapPoint> map_points;
  nlohmann::json report;
};

struct HeaderStamp {
  int32_t sec = 0;
  uint32_t nanosec = 0;
  std::string frame_id;
};

struct StaticTransform {
  HeaderStamp header;
  std::string child_frame_id;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
};

struct CompressedImage {
  HeaderStamp header;
  std::string format;
  std::vector<uint8_t> data;
};

class CdrReader {
 public:
  CdrReader(const uint8_t* data, size_t size) : data_(data), size_(size) {
    if (size_ < 4 || data_[0] != 0 || (data_[1] != 1 && data_[1] != 3)) {
      throw std::runtime_error("unsupported ROS 2 CDR encapsulation");
    }
    offset_ = 4;
    base_ = 4;
  }

  int32_t readInt32() { return static_cast<int32_t>(readUint32()); }

  double readFloat64() {
    align(8);
    require(8);
    uint64_t bits = 0;
    for (int i = 0; i < 8; ++i) {
      bits |= uint64_t(data_[offset_ + static_cast<size_t>(i)]) << (8 * i);
    }
    offset_ += 8;
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  uint32_t readUint32() {
    align(4);
    require(4);
    const uint32_t value = uint32_t(data_[offset_]) |
                           (uint32_t(data_[offset_ + 1]) << 8) |
                           (uint32_t(data_[offset_ + 2]) << 16) |
                           (uint32_t(data_[offset_ + 3]) << 24);
    offset_ += 4;
    return value;
  }

  std::string readString() {
    const uint32_t length = readUint32();
    require(length);
    std::string value(reinterpret_cast<const char*>(data_ + offset_), length);
    offset_ += length;
    if (!value.empty() && value.back() == '\0') value.pop_back();
    return value;
  }

  std::vector<uint8_t> readByteArray() {
    const uint32_t length = readUint32();
    require(length);
    std::vector<uint8_t> value(data_ + offset_, data_ + offset_ + length);
    offset_ += length;
    return value;
  }

 private:
  void align(size_t alignment) {
    const size_t relative = offset_ - base_;
    offset_ += (alignment - relative % alignment) % alignment;
    if (offset_ > size_) throw std::runtime_error("invalid CDR alignment");
  }

  void require(size_t count) const {
    if (count > size_ || offset_ > size_ - count) {
      throw std::runtime_error("truncated CDR payload");
    }
  }

  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  size_t offset_ = 0;
  size_t base_ = 0;
};

HeaderStamp readHeader(CdrReader& reader) {
  HeaderStamp header;
  header.sec = reader.readInt32();
  header.nanosec = reader.readUint32();
  header.frame_id = reader.readString();
  return header;
}

std::vector<StaticTransform> parseStaticTransforms(
    const mcap::Message& message) {
  CdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                   static_cast<size_t>(message.dataSize));
  const uint32_t count = reader.readUint32();
  std::vector<StaticTransform> transforms;
  transforms.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    StaticTransform transform;
    transform.header = readHeader(reader);
    transform.child_frame_id = reader.readString();
    for (int axis = 0; axis < 3; ++axis) {
      transform.translation[axis] = reader.readFloat64();
    }
    const double qx = reader.readFloat64();
    const double qy = reader.readFloat64();
    const double qz = reader.readFloat64();
    const double qw = reader.readFloat64();
    transform.rotation = Eigen::Quaterniond(qw, qx, qy, qz);
    transforms.push_back(transform);
  }
  return transforms;
}

CompressedImage parseCompressedImage(const mcap::Message& message) {
  CdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                   static_cast<size_t>(message.dataSize));
  CompressedImage image;
  image.header = readHeader(reader);
  image.format = reader.readString();
  image.data = reader.readByteArray();
  return image;
}

int64_t imageTimestamp(const HeaderStamp& header, uint64_t log_time_ns) {
  if (header.sec > 0 && header.nanosec < 1000000000u) {
    return int64_t(header.sec) * 1000000000LL + int64_t(header.nanosec);
  }
  if (log_time_ns > uint64_t(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("MCAP timestamp is outside int64 range");
  }
  return static_cast<int64_t>(log_time_ns);
}

bool isSchema(const mcap::MessageView& view, const std::string& name) {
  return view.schema && view.schema->encoding == "ros2msg" &&
         view.schema->name == name && view.channel->messageEncoding == "cdr";
}

bool isCompressedImageSchema(const mcap::MessageView& view) {
  return isSchema(view, "sensor_msgs/msg/CompressedImage");
}

nlohmann::json se3Json(const Sophus::SE3d& transform) {
  const Eigen::Quaterniond q = transform.unit_quaternion();
  return {{"translation",
           {transform.translation().x(), transform.translation().y(),
            transform.translation().z()}},
          {"quaternion_xyzw", {q.x(), q.y(), q.z(), q.w()}}};
}

Sophus::SE3d se3FromJson(const nlohmann::json& value) {
  const std::vector<double> translation =
      value.at("translation").get<std::vector<double>>();
  const std::vector<double> quaternion =
      value.at("quaternion_xyzw").get<std::vector<double>>();
  if (translation.size() != 3 || quaternion.size() != 4) {
    throw std::runtime_error("invalid cached SE3 dimensions");
  }
  Eigen::Quaterniond q(quaternion[3], quaternion[0], quaternion[1],
                       quaternion[2]);
  const Eigen::Vector3d t(translation[0], translation[1], translation[2]);
  if (!q.coeffs().allFinite() || q.norm() < 1e-12 || !t.allFinite()) {
    throw std::runtime_error("invalid cached SE3 values");
  }
  return Sophus::SE3d(q.normalized(), t);
}

const StaticTransform& findStaticTransform(
    const std::vector<StaticTransform>& transforms,
    const std::string& parent_frame, const std::string& child_frame) {
  const StaticTransform* match = nullptr;
  for (const StaticTransform& transform : transforms) {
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

Sophus::SE3d buildFrontExtrinsic(const std::vector<StaticTransform>& transforms,
                                 const std::string& sensor_group) {
  const std::string prefix = sensor_group + "_glove_";
  const std::string imu_frame = prefix + "imu_frame";
  const auto legacy_transform = [&](const std::string& camera_name) {
    const StaticTransform& transform = findStaticTransform(
        transforms, imu_frame, prefix + "camera_" + camera_name);
    return Sophus::SE3d(transform.rotation.normalized(), transform.translation);
  };
  const basalt::X3McapCameraExtrinsics extrinsics =
      basalt::X3McapIO::buildMcapCameraExtrinsics(legacy_transform("back"),
                                                  legacy_transform("front"));
  return extrinsics.T_imu_front;
}

int64_t fileTime(const fs::path& path) {
  return static_cast<int64_t>(
      fs::last_write_time(path).time_since_epoch().count());
}

class PlaybackCache {
 public:
  PlaybackCache(const std::string& requested_dir, const fs::path& source)
      : source_(fs::absolute(source)) {
    if (!requested_dir.empty()) {
      dir_ = fs::path(requested_dir);
      fs::create_directories(dir_);
    } else {
      owns_dir_ = true;
      const auto tick =
          std::chrono::high_resolution_clock::now().time_since_epoch().count();
      for (int attempt = 0; attempt < 1000; ++attempt) {
        dir_ = fs::temp_directory_path() /
               ("basalt_alignment_gui_" + std::to_string(tick) + "_" +
                std::to_string(attempt));
        if (fs::create_directory(dir_)) break;
      }
      if (dir_.empty() || !fs::exists(dir_)) {
        throw std::runtime_error("unable to create temporary playback cache");
      }
    }
    for (size_t i = 0; i < kNumCameras; ++i) {
      stream_paths_[i] = dir_ / kStreamNames[i];
    }
  }

  ~PlaybackCache() {
    if (!owns_dir_) return;
    std::error_code error;
    fs::remove_all(dir_, error);
    if (error) {
      std::cerr << "Warning: failed to remove playback cache " << dir_ << ": "
                << error.message() << std::endl;
    }
  }

  void prepare() {
    if (!loadManifest()) scanMcap();
    validatePairs();
  }

  const std::array<fs::path, kNumCameras>& streamPaths() const {
    return stream_paths_;
  }

  const std::array<std::vector<int64_t>, kNumCameras>& timestamps() const {
    return timestamps_;
  }

  const Sophus::SE3d& leftTImuFront() const { return T_imu_front_[0]; }
  const Sophus::SE3d& rightTImuFront() const { return T_imu_front_[1]; }

 private:
  bool loadManifest() {
    const fs::path manifest_path = dir_ / "manifest.json";
    std::ifstream stream(manifest_path);
    if (!stream.is_open()) return false;
    try {
      const nlohmann::json root = nlohmann::json::parse(stream);
      if (root.value("format", "") != "basalt_alignment_gui_cache_v2" ||
          root.value("source", "") != source_.string() ||
          root.value("source_size", uintmax_t(0)) != fs::file_size(source_) ||
          root.value("source_mtime", int64_t(0)) != fileTime(source_)) {
        return false;
      }
      for (size_t i = 0; i < kNumCameras; ++i) {
        if (!fs::exists(stream_paths_[i])) return false;
        timestamps_[i] =
            root.at("timestamps").at(i).get<std::vector<int64_t>>();
        if (timestamps_[i].empty()) return false;
      }
      T_imu_front_[0] = se3FromJson(root.at("T_imu_front").at("left"));
      T_imu_front_[1] = se3FromJson(root.at("T_imu_front").at("right"));
      std::cout << "Reusing MCAP playback cache " << dir_ << std::endl;
      return true;
    } catch (const std::exception& error) {
      std::cerr << "Ignoring invalid playback cache manifest: " << error.what()
                << std::endl;
      return false;
    }
  }

  void scanMcap() {
    std::array<std::ofstream, kNumCameras> streams;
    for (size_t i = 0; i < kNumCameras; ++i) {
      timestamps_[i].clear();
      streams[i].open(stream_paths_[i], std::ios::binary | std::ios::trunc);
      if (!streams[i].is_open()) {
        throw std::runtime_error("unable to write " +
                                 stream_paths_[i].string());
      }
    }

    std::map<std::string, size_t> topic_to_camera;
    for (size_t i = 0; i < kNumCameras; ++i) topic_to_camera[kTopics[i]] = i;
    std::vector<StaticTransform> static_transforms;

    mcap::McapReader reader;
    const auto open_status = reader.open(source_.string());
    if (!open_status.ok()) {
      throw std::runtime_error("failed to open MCAP: " + open_status.message);
    }
    auto on_problem = [](const mcap::Status& status) {
      std::cerr << "MCAP warning: " << status.message << std::endl;
    };

    size_t messages = 0;
    for (const auto& view : reader.readMessages(on_problem)) {
      ++messages;
      if (view.channel->topic == "/tf_static") {
        if (!isSchema(view, "tf2_msgs/msg/TFMessage")) {
          throw std::runtime_error("unexpected schema for /tf_static");
        }
        const std::vector<StaticTransform> parsed =
            parseStaticTransforms(view.message);
        static_transforms.insert(static_transforms.end(), parsed.begin(),
                                 parsed.end());
        continue;
      }
      const auto topic_it = topic_to_camera.find(view.channel->topic);
      if (topic_it == topic_to_camera.end()) continue;
      if (!isCompressedImageSchema(view)) {
        throw std::runtime_error("unexpected schema for " +
                                 view.channel->topic);
      }
      const CompressedImage image = parseCompressedImage(view.message);
      if (image.format != "h264") {
        throw std::runtime_error("image format on " + view.channel->topic +
                                 " is '" + image.format + "', expected h264");
      }
      const size_t camera = topic_it->second;
      streams[camera].write(reinterpret_cast<const char*>(image.data.data()),
                            static_cast<std::streamsize>(image.data.size()));
      if (!streams[camera]) {
        throw std::runtime_error("failed while writing " +
                                 stream_paths_[camera].string());
      }
      const int64_t t_ns = imageTimestamp(image.header, view.message.logTime);
      if (!timestamps_[camera].empty() && t_ns <= timestamps_[camera].back()) {
        throw std::runtime_error("non-increasing timestamps on " +
                                 kTopics[camera]);
      }
      timestamps_[camera].push_back(t_ns);
    }
    reader.close();
    for (auto& stream : streams) stream.close();
    T_imu_front_[0] = buildFrontExtrinsic(static_transforms, "left");
    T_imu_front_[1] = buildFrontExtrinsic(static_transforms, "right");

    nlohmann::json manifest;
    manifest["format"] = "basalt_alignment_gui_cache_v2";
    manifest["source"] = source_.string();
    manifest["source_size"] = fs::file_size(source_);
    manifest["source_mtime"] = fileTime(source_);
    manifest["timestamps"] = timestamps_;
    manifest["T_imu_front"] = {{"left", se3Json(T_imu_front_[0])},
                               {"right", se3Json(T_imu_front_[1])}};
    std::ofstream manifest_stream(dir_ / "manifest.json");
    if (!manifest_stream.is_open()) {
      throw std::runtime_error("unable to write playback cache manifest");
    }
    manifest_stream << manifest;
    if (!manifest_stream) {
      throw std::runtime_error("failed to write playback cache manifest");
    }
    std::cout << "Indexed " << messages << " MCAP messages into " << dir_
              << std::endl;
  }

  void validatePairs() const {
    for (size_t i = 0; i < kNumCameras; ++i) {
      if (timestamps_[i].empty()) {
        throw std::runtime_error("no H264 images found for " + kTopics[i]);
      }
    }
    if (timestamps_[kLeftFront] != timestamps_[kLeftBack]) {
      throw std::runtime_error("left front/back timestamps are not identical");
    }
    if (timestamps_[kRightFront] != timestamps_[kRightBack]) {
      throw std::runtime_error("right front/back timestamps are not identical");
    }
  }

  fs::path source_;
  fs::path dir_;
  bool owns_dir_ = false;
  std::array<fs::path, kNumCameras> stream_paths_;
  std::array<std::vector<int64_t>, kNumCameras> timestamps_;
  std::array<Sophus::SE3d, 2> T_imu_front_;
};

std::vector<MapPoint> loadPly(const fs::path& path) {
  std::ifstream stream(path);
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open PLY: " + path.string());
  }
  std::string line;
  if (!std::getline(stream, line) || line != "ply") {
    throw std::runtime_error("invalid PLY header in " + path.string());
  }
  bool ascii = false;
  bool end_header = false;
  size_t vertex_count = 0;
  while (std::getline(stream, line)) {
    std::istringstream row(line);
    std::string first;
    row >> first;
    if (first == "format") {
      std::string format;
      row >> format;
      ascii = format == "ascii";
    } else if (first == "element") {
      std::string element;
      row >> element;
      if (element == "vertex") row >> vertex_count;
    } else if (first == "end_header") {
      end_header = true;
      break;
    }
  }
  if (!ascii || !end_header || vertex_count == 0) {
    throw std::runtime_error("PLY must be non-empty ASCII vertex data");
  }

  std::vector<MapPoint> points;
  points.reserve(vertex_count);
  for (size_t i = 0; i < vertex_count; ++i) {
    MapPoint point;
    int red = 0;
    int green = 0;
    int blue = 0;
    if (!(stream >> point.position.x() >> point.position.y() >>
          point.position.z() >> red >> green >> blue)) {
      throw std::runtime_error("malformed PLY vertex " + std::to_string(i));
    }
    if (!point.position.allFinite() || red < 0 || red > 255 || green < 0 ||
        green > 255 || blue < 0 || blue > 255) {
      throw std::runtime_error("invalid PLY vertex " + std::to_string(i));
    }
    point.color = {static_cast<uint8_t>(red), static_cast<uint8_t>(green),
                   static_cast<uint8_t>(blue)};
    points.push_back(point);
  }
  return points;
}

AlignmentData loadAlignment(const fs::path& directory) {
  AlignmentData data;
  data.left_trajectory = basalt::loadTumTrajectory(
      (directory / "left_aligned_trajectory.txt").string());
  data.right_trajectory = basalt::loadTumTrajectory(
      (directory / "right_aligned_trajectory.txt").string());
  data.map_points = loadPly(directory / "merged_map.ply");
  std::ifstream report_stream(directory / "alignment.json");
  if (!report_stream.is_open()) {
    throw std::runtime_error("unable to open alignment.json");
  }
  data.report = nlohmann::json::parse(report_stream);
  if (data.report.value("format", "") != "basalt_map_alignment_v1") {
    throw std::runtime_error("unsupported alignment.json format");
  }
  return data;
}

size_t nearestTimestamp(const std::vector<int64_t>& timestamps, int64_t t_ns) {
  auto upper = std::lower_bound(timestamps.begin(), timestamps.end(), t_ns);
  if (upper == timestamps.begin()) return 0;
  if (upper == timestamps.end()) return timestamps.size() - 1;
  const size_t next = static_cast<size_t>(upper - timestamps.begin());
  const uint64_t before_delta =
      static_cast<uint64_t>(t_ns - timestamps[next - 1]);
  const uint64_t after_delta = static_cast<uint64_t>(timestamps[next] - t_ns);
  return before_delta <= after_delta ? next - 1 : next;
}

uint64_t timestampDistance(int64_t lhs, int64_t rhs) {
  return lhs >= rhs ? static_cast<uint64_t>(lhs) - static_cast<uint64_t>(rhs)
                    : static_cast<uint64_t>(rhs) - static_cast<uint64_t>(lhs);
}

Sophus::SE3d interpolatePose(const basalt::PoseTrajectory& trajectory,
                             int64_t t_ns) {
  auto upper =
      std::lower_bound(trajectory.begin(), trajectory.end(), t_ns,
                       [](const basalt::TimedPose& pose, int64_t timestamp) {
                         return pose.t_ns < timestamp;
                       });
  if (upper == trajectory.begin()) return upper->T_w_i;
  if (upper == trajectory.end()) return trajectory.back().T_w_i;
  if (upper->t_ns == t_ns) return upper->T_w_i;
  const auto lower = std::prev(upper);
  const double alpha = static_cast<double>(t_ns - lower->t_ns) /
                       static_cast<double>(upper->t_ns - lower->t_ns);
  return lower->T_w_i *
         Sophus::SE3d::exp(alpha *
                           (lower->T_w_i.inverse() * upper->T_w_i).log());
}

size_t historyEnd(const basalt::PoseTrajectory& trajectory, int64_t t_ns) {
  return static_cast<size_t>(
      std::upper_bound(trajectory.begin(), trajectory.end(), t_ns,
                       [](int64_t timestamp, const basalt::TimedPose& pose) {
                         return timestamp < pose.t_ns;
                       }) -
      trajectory.begin());
}

class StreamDecoder {
 public:
  explicit StreamDecoder(fs::path path) : path_(std::move(path)) {}

  cv::Mat decode(size_t target_index, double scale,
                 const std::function<bool()>& cancelled) {
    if (target_index < next_index_) reset();
    ensureOpen();
    cv::Mat frame;
    while (next_index_ <= target_index) {
      if (cancelled()) return {};
      frame.release();
      if (!capture_.read(frame) || frame.empty()) {
        throw std::runtime_error("failed to decode frame " +
                                 std::to_string(next_index_) + " from " +
                                 path_.string());
      }
      ++next_index_;
    }
    cv::Mat resized;
    if (std::abs(scale - 1.0) > 1e-12) {
      cv::resize(frame, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
      resized = frame;
    }
    cv::Mat rgb;
    if (resized.channels() == 3) {
      cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    } else if (resized.channels() == 4) {
      cv::cvtColor(resized, rgb, cv::COLOR_BGRA2RGB);
    } else {
      cv::cvtColor(resized, rgb, cv::COLOR_GRAY2RGB);
    }
    return rgb;
  }

 private:
  void reset() {
    capture_.release();
    next_index_ = 0;
  }

  void ensureOpen() {
    if (capture_.isOpened()) return;
    if (!capture_.open(path_.string(), cv::CAP_ANY)) {
      throw std::runtime_error("OpenCV cannot open H264 stream " +
                               path_.string());
    }
  }

  fs::path path_;
  cv::VideoCapture capture_;
  size_t next_index_ = 0;
};

struct FrameSet {
  size_t timeline_index = 0;
  size_t right_index = 0;
  int64_t left_t_ns = 0;
  int64_t right_t_ns = 0;
  std::array<cv::Mat, kNumCameras> images;
};

class DecodeWorker {
 public:
  DecodeWorker(const std::array<fs::path, kNumCameras>& paths,
               const std::array<std::vector<int64_t>, kNumCameras>& timestamps,
               std::vector<size_t> timeline, double scale, size_t cache_size)
      : timestamps_(timestamps),
        timeline_(std::move(timeline)),
        scale_(scale),
        cache_size_(cache_size) {
    for (size_t i = 0; i < kNumCameras; ++i) {
      decoders_[i] = std::make_unique<StreamDecoder>(paths[i]);
    }
    thread_ = std::thread(&DecodeWorker::run, this);
  }

  ~DecodeWorker() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    condition_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

  void request(size_t timeline_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    requested_index_ = std::min(timeline_index, timeline_.size() - 1);
    ++generation_;
    loading_ = true;
    condition_.notify_one();
  }

  std::shared_ptr<const FrameSet> latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }

  bool loading() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loading_;
  }

  std::string error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
  }

 private:
  void run() {
    uint64_t handled_generation = 0;
    while (true) {
      size_t request = 0;
      uint64_t generation = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(
            lock, [&]() { return stop_ || generation_ != handled_generation; });
        if (stop_) return;
        request = requested_index_;
        generation = generation_;
        handled_generation = generation;
        const auto cached = cache_.find(request);
        if (cached != cache_.end()) {
          latest_ = cached->second;
          loading_ = false;
          continue;
        }
      }

      auto cancelled = [&]() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stop_ || generation_ != generation;
      };

      try {
        auto frames = std::make_shared<FrameSet>();
        frames->timeline_index = request;
        const size_t left_index = timeline_[request];
        frames->left_t_ns = timestamps_[kLeftFront][left_index];
        frames->right_index =
            nearestTimestamp(timestamps_[kRightFront], frames->left_t_ns);
        frames->right_t_ns = timestamps_[kRightFront][frames->right_index];
        const std::array<size_t, kNumCameras> indices = {
            left_index, left_index, frames->right_index, frames->right_index};
        for (size_t i = 0; i < kNumCameras; ++i) {
          frames->images[i] =
              decoders_[i]->decode(indices[i], scale_, cancelled);
          if (frames->images[i].empty()) break;
        }
        if (cancelled() || frames->images.back().empty()) continue;

        std::lock_guard<std::mutex> lock(mutex_);
        cache_[request] = frames;
        cache_order_.push_back(request);
        while (cache_order_.size() > cache_size_) {
          const size_t oldest = cache_order_.front();
          cache_order_.pop_front();
          if (oldest != request) cache_.erase(oldest);
        }
        if (generation_ == generation) {
          latest_ = frames;
          loading_ = false;
          error_.clear();
        }
      } catch (const std::exception& error) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (generation_ == generation) {
          error_ = error.what();
          loading_ = false;
        }
      }
    }
  }

  const std::array<std::vector<int64_t>, kNumCameras>& timestamps_;
  std::vector<size_t> timeline_;
  double scale_ = 0.25;
  size_t cache_size_ = 32;
  std::array<std::unique_ptr<StreamDecoder>, kNumCameras> decoders_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  bool stop_ = false;
  bool loading_ = false;
  size_t requested_index_ = 0;
  uint64_t generation_ = 0;
  std::unordered_map<size_t, std::shared_ptr<FrameSet>> cache_;
  std::deque<size_t> cache_order_;
  std::shared_ptr<FrameSet> latest_;
  std::string error_;
  std::thread thread_;
};

void drawTrajectoryHistory(const basalt::PoseTrajectory& trajectory, size_t end,
                           size_t history_length,
                           const std::array<uint8_t, 3>& color, float width) {
  if (end < 2 || history_length < 2) return;
  const size_t begin = end > history_length ? end - history_length : 0;
  glColor3ub(color[0], color[1], color[2]);
  glLineWidth(width);
  glBegin(GL_LINE_STRIP);
  for (size_t i = begin; i < end; ++i) {
    const Eigen::Vector3d& p = trajectory[i].T_w_i.translation();
    glVertex3d(p.x(), p.y(), p.z());
  }
  glEnd();
}

using HandLandmarks = std::array<Eigen::Vector3d, 21>;
using HandBone = std::array<size_t, 2>;

HandLandmarks makeHandLandmarks(bool left_hand) {
  // Neutral, naturally spread adult hand in the front-camera frame. The wrist
  // is the origin and the wrist-to-middle-fingertip direction is camera +Z.
  HandLandmarks points = {{
      {0.000, 0.000, 0.000},    // wrist
      {-0.030, -0.002, 0.032},  // thumb CMC
      {-0.052, -0.004, 0.052},  // thumb MCP
      {-0.072, -0.006, 0.073},  // thumb IP
      {-0.090, -0.008, 0.094},  // thumb tip
      {-0.040, 0.000, 0.080},   // index MCP
      {-0.046, -0.002, 0.118},  // index PIP
      {-0.050, -0.004, 0.145},  // index DIP
      {-0.054, -0.006, 0.168},  // index tip
      {0.000, 0.000, 0.085},    // middle MCP
      {0.000, -0.002, 0.126},   // middle PIP
      {0.000, -0.002, 0.156},   // middle DIP
      {0.000, 0.000, 0.180},    // middle tip
      {0.025, 0.000, 0.080},    // ring MCP
      {0.030, -0.002, 0.116},   // ring PIP
      {0.034, -0.004, 0.142},   // ring DIP
      {0.038, -0.006, 0.163},   // ring tip
      {0.045, 0.000, 0.070},    // pinky MCP
      {0.054, -0.003, 0.099},   // pinky PIP
      {0.061, -0.006, 0.121},   // pinky DIP
      {0.068, -0.008, 0.140},   // pinky tip
  }};
  if (left_hand) {
    for (Eigen::Vector3d& point : points) point.x() = -point.x();
  }
  return points;
}

const std::array<HandBone, 21>& handBones() {
  static const std::array<HandBone, 21> bones = {{
      {0, 1},   {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},   {6, 7},
      {7, 8},   {5, 9},   {9, 10},  {10, 11}, {11, 12}, {9, 13},  {13, 14},
      {14, 15}, {15, 16}, {13, 17}, {17, 18}, {18, 19}, {19, 20}, {0, 17},
  }};
  return bones;
}

void validateHandSkeleton() {
  const HandLandmarks right = makeHandLandmarks(false);
  const HandLandmarks left = makeHandLandmarks(true);
  constexpr double kTolerance = 1e-12;
  if (std::abs((right[12] - right[0]).norm() - 0.18) > kTolerance ||
      std::abs(std::abs(right[17].x() - right[5].x()) - 0.085) > kTolerance) {
    throw std::runtime_error("hand skeleton dimensions are invalid");
  }
  for (size_t i = 0; i < right.size(); ++i) {
    if (!right[i].allFinite() || !left[i].allFinite() ||
        std::abs(left[i].x() + right[i].x()) > kTolerance ||
        std::abs(left[i].y() - right[i].y()) > kTolerance ||
        std::abs(left[i].z() - right[i].z()) > kTolerance) {
      throw std::runtime_error("left/right hand skeleton mirror is invalid");
    }
  }
  for (const HandBone& bone : handBones()) {
    if (bone[0] >= right.size() || bone[1] >= right.size()) {
      throw std::runtime_error("hand skeleton contains an invalid bone index");
    }
  }
}

void renderHandSkeleton(const Eigen::Matrix4d& T_world_hand, bool left_hand,
                        const std::array<uint8_t, 3>& color, float line_width,
                        double scale) {
  const HandLandmarks points = makeHandLandmarks(left_hand);
  glPushMatrix();
  glMultMatrixd(T_world_hand.data());
  glScaled(scale, scale, scale);
  glColor3ub(color[0], color[1], color[2]);
  glLineWidth(line_width);
  glBegin(GL_LINES);
  for (const HandBone& bone : handBones()) {
    const Eigen::Vector3d& start = points[bone[0]];
    const Eigen::Vector3d& end = points[bone[1]];
    glVertex3d(start.x(), start.y(), start.z());
    glVertex3d(end.x(), end.y(), end.z());
  }
  glEnd();
  glPointSize(std::max(4.0f, line_width + 3.0f));
  glBegin(GL_POINTS);
  for (const Eigen::Vector3d& point : points) {
    glVertex3d(point.x(), point.y(), point.z());
  }
  glEnd();
  glPopMatrix();
}

void drawMapPoints(const std::vector<MapPoint>& points, float point_size) {
  glPointSize(point_size);
  glBegin(GL_POINTS);
  for (const MapPoint& point : points) {
    glColor3ub(point.color[0], point.color[1], point.color[2]);
    glVertex3d(point.position.x(), point.position.y(), point.position.z());
  }
  glEnd();
}

void setImage(const std::shared_ptr<pangolin::ImageView>& view,
              const cv::Mat& rgb) {
  if (!view || rgb.empty()) return;
  pangolin::GlPixFormat format;
  format.glformat = GL_RGB;
  format.gltype = GL_UNSIGNED_BYTE;
  format.scalable_internal_format = GL_RGB8;
  view->SetImage(rgb.data, rgb.cols, rgb.rows, rgb.step, format);
}

std::string secondsString(int64_t t_ns) {
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(3) << double(t_ns) * 1e-9;
  return stream.str();
}

void logFrontExtrinsic(const std::string& sensor_group,
                       const Sophus::SE3d& T_imu_front) {
  const Eigen::Quaterniond q = T_imu_front.unit_quaternion();
  std::cout << sensor_group << " T_imu_front translation="
            << T_imu_front.translation().transpose()
            << " quaternion_xyzw=" << q.x() << " " << q.y() << " " << q.z()
            << " " << q.w() << std::endl;
}

std::vector<size_t> buildTimeline(const AlignmentData& alignment,
                                  const PlaybackCache& cache) {
  const auto& timestamps = cache.timestamps();
  const int64_t begin = std::max({alignment.left_trajectory.front().t_ns,
                                  alignment.right_trajectory.front().t_ns,
                                  timestamps[kLeftFront].front(),
                                  timestamps[kRightFront].front()});
  const int64_t end =
      std::min({alignment.left_trajectory.back().t_ns,
                alignment.right_trajectory.back().t_ns,
                timestamps[kLeftFront].back(), timestamps[kRightFront].back()});
  if (begin > end) throw std::runtime_error("inputs have no common time range");
  const auto first = std::lower_bound(timestamps[kLeftFront].begin(),
                                      timestamps[kLeftFront].end(), begin);
  const auto last = std::upper_bound(timestamps[kLeftFront].begin(),
                                     timestamps[kLeftFront].end(), end);
  std::vector<size_t> timeline;
  timeline.reserve(static_cast<size_t>(last - first));
  for (auto it = first; it != last; ++it) {
    timeline.push_back(
        static_cast<size_t>(it - timestamps[kLeftFront].begin()));
  }
  if (timeline.empty())
    throw std::runtime_error("common time range has no images");
  return timeline;
}

void validateDecode(const PlaybackCache& cache,
                    const std::vector<size_t>& timeline, double scale,
                    size_t cache_size) {
  for (size_t i = 0; i < kNumCameras; ++i) {
    std::cout << kTopics[i] << ": " << cache.timestamps()[i].size() << " frames"
              << std::endl;
  }

  DecodeWorker worker(cache.streamPaths(), cache.timestamps(), timeline, scale,
                      cache_size);
  const size_t frames_to_validate = std::min<size_t>(60, timeline.size());
  std::array<cv::Mat, kNumCameras> first_images;
  std::array<bool, kNumCameras> image_changed{};
  for (size_t frame_index = 0; frame_index < frames_to_validate;
       ++frame_index) {
    worker.request(frame_index);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::shared_ptr<const FrameSet> frames;
    while (std::chrono::steady_clock::now() < deadline) {
      frames = worker.latest();
      if (frames && frames->timeline_index == frame_index &&
          !worker.loading()) {
        break;
      }
      const std::string error = worker.error();
      if (!error.empty()) throw std::runtime_error(error);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!frames || frames->timeline_index != frame_index || worker.loading()) {
      throw std::runtime_error("timed out validating playback frame " +
                               std::to_string(frame_index));
    }
    for (size_t camera = 0; camera < kNumCameras; ++camera) {
      if (frame_index == 0) {
        first_images[camera] = frames->images[camera].clone();
      } else if (!image_changed[camera] &&
                 cv::norm(first_images[camera], frames->images[camera],
                          cv::NORM_L1) > 0.0) {
        image_changed[camera] = true;
      }
    }
  }
  for (size_t camera = 0; camera < kNumCameras; ++camera) {
    if (!image_changed[camera]) {
      throw std::runtime_error("decoded image did not change for " +
                               kTopics[camera]);
    }
  }
  const auto frames = worker.latest();
  std::cout << "Validated " << frames_to_validate
            << " synchronized frame sets at " << frames->images[0].cols << "x"
            << frames->images[0].rows << std::endl;
}

int runGui(const Options& options, const AlignmentData& alignment,
           PlaybackCache& cache, const std::vector<size_t>& timeline) {
  const auto& timestamps = cache.timestamps();
  const Sophus::SE3d& left_T_imu_front = cache.leftTImuFront();
  const Sophus::SE3d& right_T_imu_front = cache.rightTImuFront();
  DecodeWorker worker(cache.streamPaths(), timestamps, timeline,
                      options.image_scale, options.frame_cache_size);
  worker.request(0);

  pangolin::CreateWindowAndBind("Basalt Map Alignment", 1920, 1080);
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  constexpr int kUiWidth = 240;
  pangolin::CreatePanel("ui").SetBounds(0.0, 1.0, 0.0,
                                        pangolin::Attach::Pix(kUiWidth));
  pangolin::Var<bool> play("ui.play", false, true);
  pangolin::Var<int> frame("ui.frame", 0, 0,
                           static_cast<int>(timeline.size() - 1));
  pangolin::Var<double> speed("ui.speed", 1.0, 0.25, 4.0);
  pangolin::Var<bool> show_points("ui.show_points", true, true);
  pangolin::Var<bool> show_left("ui.show_left", true, true);
  pangolin::Var<bool> show_right("ui.show_right", true, true);
  pangolin::Var<bool> show_hands("ui.show_hands", true, true);
  pangolin::Var<bool> follow_left("ui.follow_left", false, true);
  pangolin::Var<bool> show_origin("ui.show_origin", true, true);
  pangolin::Var<int> history_frames(
      "ui.history_frames", 120, 2,
      static_cast<int>(std::max(alignment.left_trajectory.size(),
                                alignment.right_trajectory.size())));
  pangolin::Var<double> point_size("ui.point_size", 2.0, 1.0, 8.0);
  pangolin::Var<double> line_width("ui.line_width", 3.0, 1.0, 8.0);
  pangolin::Var<double> hand_scale("ui.hand_scale", 1.0, 0.5, 2.0);
  pangolin::Var<std::string> timestamp_text("ui.timestamp", "loading");
  pangolin::Var<std::string> sync_text("ui.right_delta", "loading");
  pangolin::Var<std::string> status_text("ui.status", "loading");

  using Button = pangolin::Var<std::function<void(void)>>;
  Button previous("ui.previous", [&]() {
    play = false;
    frame = std::max(0, int(frame) - 1);
  });
  Button next("ui.next", [&]() {
    play = false;
    frame = std::min(static_cast<int>(timeline.size() - 1), int(frame) + 1);
  });

  pangolin::OpenGlRenderState camera(
      pangolin::ProjectionMatrix(900, 800, 600, 600, 450, 400, 0.01, 10000),
      pangolin::ModelViewLookAt(-4, -7, -5, 1, 0, 0, pangolin::AxisZ));
  pangolin::View& display3d =
      pangolin::CreateDisplay()
          .SetBounds(0.0, 1.0, pangolin::Attach::Pix(kUiWidth), 0.62)
          .SetHandler(new pangolin::Handler3D(camera));
  pangolin::View& image_grid = pangolin::CreateDisplay()
                                   .SetBounds(0.0, 1.0, 0.62, 1.0)
                                   .SetLayout(pangolin::LayoutEqual);

  std::array<std::shared_ptr<pangolin::ImageView>, kNumCameras> image_views;
  for (size_t slot = 0; slot < kNumCameras; ++slot) {
    const size_t camera_index = kDisplayOrder[slot];
    image_views[camera_index] = std::make_shared<pangolin::ImageView>();
    image_grid.AddDisplay(*image_views[camera_index]);
    image_views[camera_index]->extern_draw_function =
        [camera_index](pangolin::View&) {
          glColor3f(1.0f, 1.0f, 0.0f);
          pangolin::default_font()
              .Text("%s", kLabels[camera_index].c_str())
              .Draw(12, 24);
        };
  }

  size_t requested_index = std::numeric_limits<size_t>::max();
  size_t committed_index = std::numeric_limits<size_t>::max();
  bool playback_timing_valid = false;
  double last_speed = double(speed);
  std::chrono::steady_clock::time_point next_frame_due;
  const std::array<uint8_t, 3> left_color{40, 120, 255};
  const std::array<uint8_t, 3> right_color{255, 120, 40};

  while (!pangolin::ShouldQuit()) {
    const auto now = std::chrono::steady_clock::now();
    const size_t selected = static_cast<size_t>(int(frame));
    if (selected != requested_index) {
      requested_index = selected;
      playback_timing_valid = false;
      worker.request(selected);
    }

    const std::shared_ptr<const FrameSet> frames = worker.latest();
    if (frames && frames->timeline_index == requested_index &&
        frames->timeline_index != committed_index) {
      committed_index = frames->timeline_index;
      for (size_t i = 0; i < kNumCameras; ++i) {
        setImage(image_views[i], frames->images[i]);
      }
      timestamp_text = secondsString(frames->left_t_ns);
      const double delta_ms =
          double(timestampDistance(frames->left_t_ns, frames->right_t_ns)) *
          1e-6;
      std::ostringstream delta;
      delta << std::fixed << std::setprecision(2) << delta_ms << " ms";
      if (delta_ms > options.max_sync_delta_ms) delta << " UNSYNC";
      sync_text = delta.str();
    }

    const double current_speed = double(speed);
    if (play.GuiChanged() || current_speed != last_speed) {
      playback_timing_valid = false;
      last_speed = current_speed;
    }
    if (!play) playback_timing_valid = false;

    if (play && committed_index != std::numeric_limits<size_t>::max() &&
        committed_index == requested_index && !worker.loading()) {
      if (committed_index + 1 >= timeline.size()) {
        play = false;
        playback_timing_valid = false;
      } else {
        const auto frame_duration = [&](size_t from) {
          const int64_t t0 = timestamps[kLeftFront][timeline[from]];
          const int64_t t1 = timestamps[kLeftFront][timeline[from + 1]];
          return std::chrono::duration_cast<
              std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(double(t1 - t0) * 1e-9 /
                                            current_speed));
        };
        if (!playback_timing_valid) {
          next_frame_due = now + frame_duration(committed_index);
          playback_timing_valid = true;
        }
        if (now >= next_frame_due) {
          const size_t next_index = committed_index + 1;
          frame = static_cast<int>(next_index);
          requested_index = next_index;
          worker.request(next_index);
          if (next_index + 1 < timeline.size()) {
            next_frame_due += frame_duration(next_index);
          } else {
            playback_timing_valid = false;
          }
        }
      }
    }

    const std::string decode_error = worker.error();
    status_text = decode_error.empty()
                      ? (worker.loading() ? "seeking" : "ready")
                      : decode_error;

    glClearColor(0.08f, 0.08f, 0.10f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    display3d.Activate(camera);
    const size_t display_index =
        committed_index == std::numeric_limits<size_t>::max() ? 0
                                                              : committed_index;
    const int64_t current_t_ns =
        timestamps[kLeftFront][timeline[display_index]];
    const Sophus::SE3d left_imu_pose =
        interpolatePose(alignment.left_trajectory, current_t_ns);
    const Sophus::SE3d right_imu_pose =
        interpolatePose(alignment.right_trajectory, current_t_ns);
    const Sophus::SE3d left_front_pose = left_imu_pose * left_T_imu_front;
    const Sophus::SE3d right_front_pose = right_imu_pose * right_T_imu_front;
    if (follow_left) camera.Follow(left_front_pose.matrix());
    if (show_points) drawMapPoints(alignment.map_points, float(point_size));
    if (show_left) {
      drawTrajectoryHistory(alignment.left_trajectory,
                            historyEnd(alignment.left_trajectory, current_t_ns),
                            static_cast<size_t>(int(history_frames)),
                            left_color, float(line_width));
    }
    if (show_right) {
      drawTrajectoryHistory(
          alignment.right_trajectory,
          historyEnd(alignment.right_trajectory, current_t_ns),
          static_cast<size_t>(int(history_frames)), right_color,
          float(line_width));
    }
    if (show_hands) {
      renderHandSkeleton(left_front_pose.matrix(), true, left_color,
                         float(line_width), double(hand_scale));
      renderHandSkeleton(right_front_pose.matrix(), false, right_color,
                         float(line_width), double(hand_scale));
    }
    if (show_origin) {
      pangolin::glDrawAxis(Sophus::SE3d().matrix(), 0.5);
    }
    pangolin::FinishFrame();
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  CLI::App app{
      "Visualize aligned Basalt trajectories, map points, and four X3 cameras"};
  app.add_option("--alignment-dir", options.alignment_dir)->required();
  app.add_option("--mcap", options.mcap_path)->required();
  app.add_option("--cache-dir", options.cache_dir);
  app.add_option("--image-scale", options.image_scale)
      ->check(CLI::Range(0.01, 1.0));
  app.add_option("--frame-cache-size", options.frame_cache_size)
      ->check(CLI::Range(size_t(1), size_t(512)));
  app.add_option("--max-sync-delta-ms", options.max_sync_delta_ms)
      ->check(CLI::PositiveNumber);
  app.add_flag("--validate-only", options.validate_only);
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    validateHandSkeleton();
    const AlignmentData alignment =
        loadAlignment(fs::path(options.alignment_dir));
    PlaybackCache cache(options.cache_dir, fs::path(options.mcap_path));
    cache.prepare();
    logFrontExtrinsic("left", cache.leftTImuFront());
    logFrontExtrinsic("right", cache.rightTImuFront());
    const std::vector<size_t> timeline = buildTimeline(alignment, cache);

    const auto& quality = alignment.report.at("quality");
    std::cout << "Alignment: left=" << alignment.left_trajectory.size()
              << " poses, right=" << alignment.right_trajectory.size()
              << " poses, map=" << alignment.map_points.size()
              << " points, RMSE=" << quality.value("rmse_m", 0.0)
              << " m, inliers=" << quality.value("inliers", size_t(0))
              << ", timeline=" << timeline.size() << " frames" << std::endl;
    if (options.validate_only) {
      validateDecode(cache, timeline, options.image_scale,
                     options.frame_cache_size);
      std::cout << "Validation succeeded" << std::endl;
      return 0;
    }
    return runGui(options, alignment, cache, timeline);
  } catch (const std::exception& error) {
    std::cerr << "Map alignment GUI failed: " << error.what() << std::endl;
    return 1;
  }
}
