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
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <pangolin/display/default_font.h>
#include <pangolin/display/image_view.h>
#include <pangolin/gl/gldraw.h>
#include <pangolin/pangolin.h>

#include <basalt/io/dataset_io_x3.h>
#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/mapper_trajectory.h>
#include <basalt/utils/time_sync.h>
#include <basalt/utils/trajectory_smoothness.h>
#include <basalt/utils/vis_utils.h>

#include "map_alignment_video.h"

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

constexpr size_t kNumGroups = 3;
constexpr size_t kNumCameras = 6;
constexpr size_t kLeftGroup = 0;
constexpr size_t kHeadGroup = 1;
constexpr size_t kRightGroup = 2;
constexpr size_t kLeftFront = 0;
constexpr size_t kLeftBack = 1;
constexpr size_t kHeadFront = 2;
constexpr size_t kHeadBack = 3;
constexpr size_t kRightFront = 4;
constexpr size_t kRightBack = 5;

const std::array<std::string, kNumGroups> kGroupNames = {"left", "head",
                                                         "right"};
const std::array<std::string, kNumCameras> kTopics = {
    "/left_glove/camera_front/h264",  "/left_glove/camera_back/h264",
    "/head/camera_front/h264",        "/head/camera_back/h264",
    "/right_glove/camera_front/h264", "/right_glove/camera_back/h264"};
const std::array<std::string, kNumGroups> kDualFisheyeTopics = {
    "/left_glove/camera/dual_fisheye/h264", "/head/camera/dual_fisheye/h264",
    "/right_glove/camera/dual_fisheye/h264"};
const std::array<std::string, kNumCameras> kLabels = {
    "Left Front", "Left Back",   "Head Front",
    "Head Back",  "Right Front", "Right Back"};
const std::array<std::string, kNumCameras> kStreamNames = {
    "left_front.h264", "left_back.h264",   "head_front.h264",
    "head_back.h264",  "right_front.h264", "right_back.h264"};
const std::array<std::string, kNumGroups> kDualFisheyeStreamNames = {
    "left_dual_fisheye.h264", "head_dual_fisheye.h264",
    "right_dual_fisheye.h264"};
// Pangolin LayoutEqual fills the grid in insertion order.
const std::array<size_t, kNumCameras> kDisplayOrder = {
    kLeftFront, kLeftBack, kHeadFront, kHeadBack, kRightFront, kRightBack};

size_t groupIndex(const std::string& group) {
  const auto it = std::find(kGroupNames.begin(), kGroupNames.end(), group);
  if (it == kGroupNames.end())
    throw std::runtime_error("unsupported sensor group: " + group);
  return static_cast<size_t>(it - kGroupNames.begin());
}

std::array<size_t, 2> groupCameras(size_t group) {
  return {2 * group, 2 * group + 1};
}

size_t cameraGroup(size_t camera) { return camera / 2; }
bool isBackCamera(size_t camera) { return camera % 2 == 1; }

std::array<uint8_t, 3> groupColor(size_t group) {
  static constexpr std::array<std::array<uint8_t, 3>, kNumGroups> colors = {{
      {{40, 120, 255}},
      {{60, 190, 90}},
      {{255, 120, 40}},
  }};
  return colors.at(group);
}

struct Options {
  std::string session_path;
  std::string alignment_dir;
  std::string trajectory_path;
  std::string mcap_path;
  std::string sensor_group;
  std::string sync_json_path;
  std::string cache_dir;
  double image_scale = 0.25;
  size_t frame_cache_size = 32;
  double max_sync_delta_ms = 50.0;
  double translation_jump_threshold_m = 0.03;
  double rotation_jump_threshold_deg = 3.0;
  double max_dt_factor = 1.5;
  std::string video_output_path;
  std::vector<int> view_tag_ids;
  double view_fov_deg = 60.0;
  bool validate_only = false;
};

struct MapPoint {
  Eigen::Vector3d position;
  std::array<uint8_t, 3> color{};
};

struct GuiApriltag {
  int id = -1;
  double size_m = 0;
  Sophus::SE3d T_world_reference_tag;
  Sophus::SE3d T_world_reference_aligned_target_tag;
  double corner_rmse_m = 0;
  std::string target_group = "right";
};

struct GuiApriltagObservation {
  std::string group;
  std::string target_group = "right";
  int tag_id = -1;
  int64_t t_ns = 0;
  size_t cam_id = 0;
  std::array<Eigen::Vector2d, 4> detected;
  std::array<Eigen::Vector2d, 4> projected;
  std::array<bool, 4> valid{};
  double rmse_px = 0;
};

struct AlignmentData {
  std::array<basalt::PoseTrajectory, kNumGroups> trajectories;
  std::array<bool, kNumGroups> active_groups{};
  size_t reference_group = kLeftGroup;
  bool multi = false;
  std::vector<MapPoint> map_points;
  std::vector<GuiApriltag> apriltags;
  std::vector<GuiApriltagObservation> apriltag_observations;
  std::array<Eigen::Vector2i, kNumCameras> mapper_resolutions{};
  basalt::TimeSyncModel report_sync;
  nlohmann::json report;
};

const basalt::PoseTrajectory& groupTrajectory(const AlignmentData& data,
                                              size_t group) {
  return data.trajectories.at(group);
}

basalt::PoseTrajectory& groupTrajectory(AlignmentData& data, size_t group) {
  return data.trajectories.at(group);
}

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
  const std::string sensor_namespace =
      sensor_group == "head" ? "head" : sensor_group + "_glove";
  const std::string prefix = sensor_namespace + "_";
  const std::string legacy_imu_frame = prefix + "imu_frame";
  const bool has_legacy_imu_frame = std::any_of(
      transforms.begin(), transforms.end(),
      [&](const StaticTransform& transform) {
        return transform.header.frame_id == legacy_imu_frame &&
               (transform.child_frame_id == prefix + "camera_back" ||
                transform.child_frame_id == prefix + "camera_front");
      });
  const std::string imu_frame =
      has_legacy_imu_frame ? legacy_imu_frame : prefix + "imu";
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
  PlaybackCache(const std::string& requested_dir, const fs::path& source,
                const std::vector<std::string>& groups)
      : source_(fs::absolute(source)) {
    for (const std::string& group : groups)
      active_groups_[groupIndex(group)] = true;
    if (std::none_of(active_groups_.begin(), active_groups_.end(),
                     [](bool active) { return active; }))
      throw std::runtime_error("playback cache requires an active group");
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
    for (size_t group = 0; group < kNumGroups; ++group) {
      dual_fisheye_stream_paths_[group] =
          dir_ / kDualFisheyeStreamNames[group];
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

  const std::array<bool, kNumGroups>& dualFisheyeGroups() const {
    return dual_fisheye_groups_;
  }

  const Sophus::SE3d& TImuFront(size_t group) const {
    return T_imu_front_.at(group);
  }
  const std::array<bool, kNumGroups>& activeGroups() const {
    return active_groups_;
  }

 private:
  bool loadManifest() {
    const fs::path manifest_path = dir_ / "manifest.json";
    std::ifstream stream(manifest_path);
    if (!stream.is_open()) return false;
    try {
      const nlohmann::json root = nlohmann::json::parse(stream);
      if (root.value("format", "") != "basalt_alignment_gui_cache_v4" ||
          root.value("source", "") != source_.string() ||
          root.value("source_size", uintmax_t(0)) != fs::file_size(source_) ||
          root.value("source_mtime", int64_t(0)) != fileTime(source_) ||
          root.at("active_groups").get<std::array<bool, kNumGroups>>() !=
              active_groups_) {
        return false;
      }
      dual_fisheye_groups_ =
          root.at("dual_fisheye_groups").get<std::array<bool, kNumGroups>>();
      for (size_t group = 0; group < kNumGroups; ++group) {
        if (!active_groups_[group]) continue;
        const auto cameras = groupCameras(group);
        if (dual_fisheye_groups_[group]) {
          stream_paths_[cameras[0]] = dual_fisheye_stream_paths_[group];
          stream_paths_[cameras[1]] = dual_fisheye_stream_paths_[group];
        }
        for (size_t camera : cameras) {
          if (!fs::exists(stream_paths_[camera])) return false;
          timestamps_[camera] =
              root.at("timestamps").at(camera).get<std::vector<int64_t>>();
          if (timestamps_[camera].empty()) return false;
        }
        T_imu_front_[group] =
            se3FromJson(root.at("T_imu_front").at(kGroupNames[group]));
      }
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
      if (!active_groups_[cameraGroup(i)]) continue;
      streams[i].open(stream_paths_[i], std::ios::binary | std::ios::trunc);
      if (!streams[i].is_open()) {
        throw std::runtime_error("unable to write " +
                                 stream_paths_[i].string());
      }
    }

    std::array<std::ofstream, kNumGroups> dual_fisheye_streams;
    std::array<std::vector<int64_t>, kNumGroups> dual_fisheye_timestamps;
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!active_groups_[group]) continue;
      dual_fisheye_streams[group].open(dual_fisheye_stream_paths_[group],
                                       std::ios::binary | std::ios::trunc);
      if (!dual_fisheye_streams[group].is_open()) {
        throw std::runtime_error(
            "unable to write " + dual_fisheye_stream_paths_[group].string());
      }
    }

    std::map<std::string, size_t> topic_to_camera;
    for (size_t i = 0; i < kNumCameras; ++i) {
      if (active_groups_[cameraGroup(i)]) topic_to_camera[kTopics[i]] = i;
    }
    std::map<std::string, size_t> dual_topic_to_group;
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!active_groups_[group]) continue;
      dual_topic_to_group[kDualFisheyeTopics[group]] = group;
    }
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
      const auto dual_topic_it =
          dual_topic_to_group.find(view.channel->topic);
      if (dual_topic_it != dual_topic_to_group.end()) {
        if (!isCompressedImageSchema(view)) {
          throw std::runtime_error("unexpected schema for " +
                                   view.channel->topic);
        }
        const CompressedImage image = parseCompressedImage(view.message);
        if (image.format != "h264") {
          throw std::runtime_error("image format on " + view.channel->topic +
                                   " is " + image.format + ", expected h264");
        }
        const size_t group = dual_topic_it->second;
        dual_fisheye_streams[group].write(
            reinterpret_cast<const char*>(image.data.data()),
            static_cast<std::streamsize>(image.data.size()));
        if (!dual_fisheye_streams[group]) {
          throw std::runtime_error(
              "failed while writing " +
              dual_fisheye_stream_paths_[group].string());
        }
        const int64_t t_ns =
            imageTimestamp(image.header, view.message.logTime);
        if (!dual_fisheye_timestamps[group].empty() &&
            t_ns <= dual_fisheye_timestamps[group].back()) {
          throw std::runtime_error("non-increasing timestamps on " +
                                   view.channel->topic);
        }
        dual_fisheye_timestamps[group].push_back(t_ns);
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
    for (auto& stream : dual_fisheye_streams) stream.close();
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!active_groups_[group]) continue;
      const auto cameras = groupCameras(group);
      const bool has_legacy_streams =
          !timestamps_[cameras[0]].empty() && !timestamps_[cameras[1]].empty();
      if (!has_legacy_streams && !dual_fisheye_timestamps[group].empty()) {
        dual_fisheye_groups_[group] = true;
        for (size_t camera : cameras) {
          stream_paths_[camera] = dual_fisheye_stream_paths_[group];
          timestamps_[camera] = dual_fisheye_timestamps[group];
        }
      }
      T_imu_front_[group] =
          buildFrontExtrinsic(static_transforms, kGroupNames[group]);
    }

    nlohmann::json manifest;
    manifest["format"] = "basalt_alignment_gui_cache_v4";
    manifest["source"] = source_.string();
    manifest["source_size"] = fs::file_size(source_);
    manifest["source_mtime"] = fileTime(source_);
    manifest["active_groups"] = active_groups_;
    manifest["timestamps"] = timestamps_;
    manifest["dual_fisheye_groups"] = dual_fisheye_groups_;
    manifest["T_imu_front"] = nlohmann::json::object();
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (active_groups_[group])
        manifest["T_imu_front"][kGroupNames[group]] =
            se3Json(T_imu_front_[group]);
    }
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
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!active_groups_[group]) continue;
      const auto cameras = groupCameras(group);
      for (size_t camera : cameras) {
        if (timestamps_[camera].empty())
          throw std::runtime_error("no H264 images found for " +
                                   kTopics[camera]);
      }
      if (timestamps_[cameras[0]] != timestamps_[cameras[1]])
        throw std::runtime_error(kGroupNames[group] +
                                 " front/back timestamps are not identical");
    }
  }

  fs::path source_;
  fs::path dir_;
  bool owns_dir_ = false;
  std::array<fs::path, kNumCameras> stream_paths_;
  std::array<fs::path, kNumGroups> dual_fisheye_stream_paths_;
  std::array<bool, kNumGroups> dual_fisheye_groups_{};
  std::array<bool, kNumGroups> active_groups_{};
  std::array<std::vector<int64_t>, kNumCameras> timestamps_;
  std::array<Sophus::SE3d, kNumGroups> T_imu_front_;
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

Sophus::SE3d parsePoseMatrix(const nlohmann::json& value,
                             const std::string& name) {
  if (!value.is_array() || value.size() != 4)
    throw std::runtime_error("invalid pose matrix " + name);
  Eigen::Matrix4d matrix;
  for (size_t row = 0; row < 4; ++row) {
    if (!value[row].is_array() || value[row].size() != 4)
      throw std::runtime_error("invalid pose matrix " + name);
    for (size_t col = 0; col < 4; ++col)
      matrix(row, col) = value[row][col].get<double>();
  }
  if (!matrix.allFinite())
    throw std::runtime_error("non-finite pose matrix " + name);
  return Sophus::SE3d(matrix);
}

std::array<Eigen::Vector2d, 4> parsePixelCorners(const nlohmann::json& value,
                                                 const std::string& name) {
  if (!value.is_array() || value.size() != 4)
    throw std::runtime_error("invalid pixel corners " + name);
  std::array<Eigen::Vector2d, 4> result;
  for (size_t i = 0; i < 4; ++i) {
    if (!value[i].is_array() || value[i].size() != 2)
      throw std::runtime_error("invalid pixel corners " + name);
    result[i] = {value[i][0].get<double>(), value[i][1].get<double>()};
    if (!result[i].allFinite())
      throw std::runtime_error("non-finite pixel corners " + name);
  }
  return result;
}

AlignmentData loadAlignment(const fs::path& directory) {
  AlignmentData data;
  data.map_points = loadPly(directory / "merged_map.ply");
  std::ifstream report_stream(directory / "alignment.json");
  if (!report_stream.is_open())
    throw std::runtime_error("unable to open alignment.json");
  data.report = nlohmann::json::parse(report_stream);
  const std::string format = data.report.value("format", "");
  if (format == "basalt_multi_map_alignment_v1") {
    throw std::runtime_error(
        "basalt_multi_map_alignment_v1 lacks GUI visualization fields; "
        "rerun basalt_map_align with map_alignment/input_manifest.json");
  }

  const auto parse_resolutions = [&](const nlohmann::json& values,
                                     size_t group) {
    if (!values.is_array() || values.size() != 2)
      throw std::runtime_error(
          "alignment report must contain back/front resolutions for " +
          kGroupNames[group]);
    const auto cameras = groupCameras(group);
    for (size_t mapper_cam = 0; mapper_cam < 2; ++mapper_cam) {
      if (!values[mapper_cam].is_array() || values[mapper_cam].size() != 2)
        throw std::runtime_error("invalid mapper camera resolution");
      const Eigen::Vector2i resolution(values[mapper_cam][0].get<int>(),
                                       values[mapper_cam][1].get<int>());
      if (resolution.minCoeff() <= 0)
        throw std::runtime_error("invalid mapper camera resolution");
      data.mapper_resolutions[mapper_cam == 0 ? cameras[1] : cameras[0]] =
          resolution;
    }
  };
  const auto parse_observation = [&](const nlohmann::json& value,
                                     const std::string& group,
                                     const std::string& target_group) {
    GuiApriltagObservation observation;
    observation.group = group;
    observation.target_group = target_group;
    observation.tag_id = value.at("tag_id").get<int>();
    observation.t_ns = value.at("t_ns").get<int64_t>();
    observation.cam_id = value.at("cam_id").get<size_t>();
    observation.detected =
        parsePixelCorners(value.at("detected_px"), "detected");
    observation.projected =
        parsePixelCorners(value.at("projected_px"), "projected");
    observation.valid = value.at("valid").get<std::array<bool, 4>>();
    observation.rmse_px = value.at("rmse_px").get<double>();
    if (observation.tag_id < 0 || observation.cam_id >= 2 ||
        !std::isfinite(observation.rmse_px))
      throw std::runtime_error("invalid AprilTag observation");
    data.apriltag_observations.push_back(std::move(observation));
  };

  if (format == "basalt_multi_map_alignment_v2" ||
      format == "basalt_multi_map_alignment_v3") {
    data.multi = true;
    if (data.report.value("timebase", "") != "shared_mcap_global_ns" ||
        data.report.value("reference_group", "") != "head")
      throw std::runtime_error(
          "multi alignment GUI requires Head reference and shared MCAP time");
    data.reference_group = kHeadGroup;
    const auto& groups = data.report.at("groups");
    for (size_t group = 0; group < kNumGroups; ++group) {
      const std::string& name = kGroupNames[group];
      if (!groups.contains(name))
        throw std::runtime_error("multi alignment is missing group: " + name);
      const auto& value = groups.at(name);
      const std::string expected = name + "_aligned_trajectory.txt";
      if (value.at("trajectory_file").get<std::string>() != expected)
        throw std::runtime_error("invalid trajectory file for group: " + name);
      groupTrajectory(data, group) =
          basalt::loadTumTrajectory((directory / expected).string());
      data.active_groups[group] = true;
      parse_resolutions(value.at("cameras").at("resolution_px"), group);
      if (group == data.reference_group) continue;
      for (const auto& tag_value :
           value.value("apriltags", nlohmann::json::array())) {
        GuiApriltag tag;
        tag.target_group = name;
        tag.id = tag_value.at("id").get<int>();
        tag.size_m = tag_value.at("size_m").get<double>();
        tag.T_world_reference_tag = parsePoseMatrix(
            tag_value.at("T_world_reference_tag"), "reference tag");
        tag.T_world_reference_aligned_target_tag = parsePoseMatrix(
            tag_value.at("T_world_reference_aligned_target_tag"),
            "aligned target tag");
        tag.corner_rmse_m = tag_value.at("corner_rmse_m").get<double>();
        if (tag.id < 0 || !(tag.size_m > 0) ||
            !std::isfinite(tag.corner_rmse_m))
          throw std::runtime_error("invalid multi AprilTag report entry");
        data.apriltags.push_back(std::move(tag));
      }
      for (const auto& observation :
           value.value("apriltag_observations", nlohmann::json::array())) {
        const std::string source = observation.at("group").get<std::string>();
        if (source != "head" && source != name)
          throw std::runtime_error("invalid multi AprilTag observation group");
        parse_observation(observation, source, name);
      }
    }
    return data;
  }

  if (format != "basalt_map_alignment_v1" &&
      format != "basalt_map_alignment_v2")
    throw std::runtime_error("unsupported alignment.json format: " + format);
  data.active_groups[kLeftGroup] = true;
  data.active_groups[kRightGroup] = true;
  groupTrajectory(data, kLeftGroup) = basalt::loadTumTrajectory(
      (directory / "left_aligned_trajectory.txt").string());
  groupTrajectory(data, kRightGroup) = basalt::loadTumTrajectory(
      (directory / "right_aligned_trajectory.txt").string());
  if (data.report.contains("sync")) {
    const auto& sync = data.report.at("sync");
    data.report_sync =
        basalt::parseTimeSyncModel(sync, sync.value("enabled", false));
  }
  if (format == "basalt_map_alignment_v2") {
    const auto& cameras = data.report.at("cameras");
    parse_resolutions(cameras.at("left_resolution_px"), kLeftGroup);
    parse_resolutions(cameras.at("right_resolution_px"), kRightGroup);
    for (const auto& value :
         data.report.value("apriltags", nlohmann::json::array())) {
      GuiApriltag tag;
      tag.id = value.at("id").get<int>();
      tag.size_m = value.at("size_m").get<double>();
      tag.T_world_reference_tag =
          parsePoseMatrix(value.at("T_world_left_tag"), "left tag");
      tag.T_world_reference_aligned_target_tag = parsePoseMatrix(
          value.at("T_world_left_aligned_right_tag"), "right tag");
      tag.corner_rmse_m = value.at("corner_rmse_m").get<double>();
      if (tag.id < 0 || !(tag.size_m > 0) || !std::isfinite(tag.corner_rmse_m))
        throw std::runtime_error("invalid AprilTag report entry");
      data.apriltags.push_back(std::move(tag));
    }
    for (const auto& value :
         data.report.value("apriltag_observations", nlohmann::json::array())) {
      const std::string side = value.at("side").get<std::string>();
      if (side != "left" && side != "right")
        throw std::runtime_error("invalid AprilTag observation side");
      parse_observation(value, side, "right");
    }
  }
  return data;
}

struct SessionData {
  std::string dataset_type;
  fs::path raw_path;
  basalt::PoseTrajectory trajectory;
  std::vector<int64_t> image_timestamps;
  std::array<std::vector<fs::path>, 2> image_paths;
  std::vector<MapPoint> map_points;
  std::vector<basalt::MapperMapApriltag> apriltags;
  std::string sensor_group;
};

fs::path sessionPath(const fs::path& directory, const std::string& value) {
  fs::path path(value);
  return path.is_absolute() ? path : directory / path;
}

void loadJpegCameraCsv(const fs::path& dataset, size_t camera,
                       std::vector<int64_t>& timestamps,
                       std::vector<fs::path>& paths) {
  const fs::path camera_dir = dataset / ("cam" + std::to_string(camera));
  std::ifstream stream(camera_dir / "data.csv");
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open JPEG camera CSV: " +
                             (camera_dir / "data.csv").string());
  }
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty() || line.front() == '#') continue;
    const size_t comma = line.find(',');
    if (comma == std::string::npos) {
      throw std::runtime_error("invalid JPEG camera CSV row");
    }
    timestamps.push_back(std::stoll(line.substr(0, comma)));
    paths.emplace_back(camera_dir / "data" / line.substr(comma + 1));
  }
  if (timestamps.empty()) throw std::runtime_error("JPEG camera CSV is empty");
}

SessionData loadSession(const fs::path& manifest_path) {
  std::ifstream stream(manifest_path);
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open session manifest: " +
                             manifest_path.string());
  }
  const nlohmann::json document = nlohmann::json::parse(stream);
  if (document.value("format", "") != "basalt_x3_mapper_session_v1") {
    throw std::runtime_error("unsupported session manifest format");
  }
  const auto& source = document.at("source");
  const fs::path directory = manifest_path.parent_path();
  const std::string dataset_type =
      source.at("dataset_type").get<std::string>();
  if (dataset_type != "x3_jpeg" && dataset_type != "x3_mcap") {
    throw std::runtime_error("unsupported session dataset type: " +
                             dataset_type);
  }
  const fs::path trajectory_path = sessionPath(
      directory, document.at("paths").at("trajectory").get<std::string>());
  const fs::path map_path = sessionPath(
      directory, document.at("paths").at("mapper_map").get<std::string>());

  SessionData session;
  session.dataset_type = dataset_type;
  session.raw_path = sessionPath(
      directory, source.at("raw_path").get<std::string>());
  session.sensor_group = document.at("sensor_group").get<std::string>();
  session.trajectory = basalt::loadTumTrajectory(trajectory_path.string());
  if (dataset_type == "x3_jpeg") {
    const fs::path dataset = sessionPath(
        directory, source.at("image_dataset_path").get<std::string>());
    std::array<std::vector<int64_t>, 2> timestamps;
    // The trajectory GUI slots are front,back; exported physical cameras are
    // cam0=back and cam1=front. Timestamps must remain identical.
    loadJpegCameraCsv(dataset, 1, timestamps[0], session.image_paths[0]);
    loadJpegCameraCsv(dataset, 0, timestamps[1], session.image_paths[1]);
    if (timestamps[0] != timestamps[1]) {
      throw std::runtime_error("x3_jpeg cam0/cam1 timestamps differ");
    }
    session.image_timestamps = std::move(timestamps[0]);
  }
  const basalt::MapperMap map = basalt::loadMapperMap(map_path.string());
  session.map_points.reserve(map.landmarks.size());
  session.apriltags = map.apriltags;
  for (const auto& landmark : map.landmarks) {
    if (!landmark.p_w.allFinite()) continue;
    session.map_points.push_back({landmark.p_w, {80, 190, 255}});
  }
  return session;
}

basalt::TimeSyncModel selectTimeSyncModel(const Options& options,
                                          AlignmentData& alignment) {
  if (options.sync_json_path.empty()) return alignment.report_sync;
  if (alignment.multi) {
    if (!options.sync_json_path.empty())
      throw std::runtime_error(
          "--sync-json is not valid for shared-timebase multi alignment");
    return {};
  }

  const basalt::TimeSyncModel explicit_sync =
      basalt::loadTimeSyncModel(options.sync_json_path);
  if (alignment.report_sync.enabled &&
      !basalt::equivalentTimeSyncModels(explicit_sync,
                                        alignment.report_sync)) {
    throw std::runtime_error(
        "explicit sync model differs from alignment.json: explicit=" +
        basalt::timeSyncModelDescription(explicit_sync) + ", alignment=" +
        basalt::timeSyncModelDescription(alignment.report_sync) +
        "; regenerate the alignment with the same sync JSON");
  }

  // A legacy alignment without sync stores the right trajectory in the raw
  // target clock. Map it once in memory when an explicit model is supplied.
  if (!alignment.report_sync.enabled) {
    int64_t previous = std::numeric_limits<int64_t>::min();
    for (auto& pose : groupTrajectory(alignment, kRightGroup)) {
      pose.t_ns = basalt::mapTargetToReference(pose.t_ns, explicit_sync);
      if (pose.t_ns <= previous) {
        throw std::runtime_error(
            "sync model produces non-increasing right trajectory timestamps");
      }
      previous = pose.t_ns;
    }
  }
  return explicit_sync;
}

std::array<std::vector<int64_t>, kNumCameras> referenceTimestamps(
    const std::array<std::vector<int64_t>, kNumCameras>& raw_timestamps,
    const basalt::TimeSyncModel& sync, bool multi) {
  auto result = raw_timestamps;
  if (multi) return result;
  for (size_t camera : {kRightFront, kRightBack}) {
    int64_t previous = std::numeric_limits<int64_t>::min();
    for (int64_t& timestamp : result[camera]) {
      timestamp = basalt::mapTargetToReference(timestamp, sync);
      if (timestamp <= previous) {
        throw std::runtime_error(
            "sync model produces non-increasing right camera timestamps");
      }
      previous = timestamp;
    }
  }
  return result;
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
  StreamDecoder(fs::path path, int crop_half)
      : path_(std::move(path)), crop_half_(crop_half) {}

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
    cv::Mat source = frame;
    if (crop_half_ >= 0) {
      if (frame.cols % 2 != 0 || frame.cols != 2 * frame.rows) {
        throw std::runtime_error(
            "dual-fisheye frame must contain two horizontal square images, got " +
            std::to_string(frame.cols) + "x" + std::to_string(frame.rows));
      }
      const int lens_width = frame.cols / 2;
      source = frame(cv::Rect(crop_half_ * lens_width, 0, lens_width,
                              frame.rows));
    }
    cv::Mat resized;
    if (std::abs(scale - 1.0) > 1e-12) {
      cv::resize(source, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
      resized = source;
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
  int crop_half_ = -1;
  cv::VideoCapture capture_;
  size_t next_index_ = 0;
};

struct FrameSet {
  size_t timeline_index = 0;
  int64_t reference_t_ns = 0;
  std::array<size_t, kNumGroups> group_indices{};
  std::array<int64_t, kNumGroups> group_t_ns{};
  std::array<int64_t, kNumGroups> group_reference_t_ns{};
  std::array<cv::Mat, kNumCameras> images;
  std::array<cv::Mat, kNumCameras> apriltag_images;
};

struct ApriltagFrame {
  int64_t t_ns = 0;
  std::vector<GuiApriltagObservation> observations;
};

size_t displayCameraForObservation(const std::string& group,
                                   size_t mapper_cam_id);

std::array<std::vector<ApriltagFrame>, kNumCameras> buildApriltagFrames(
    const std::vector<GuiApriltagObservation>& observations) {
  std::array<std::map<int64_t, ApriltagFrame>, kNumCameras> grouped;
  for (const auto& observation : observations) {
    const size_t camera =
        displayCameraForObservation(observation.group, observation.cam_id);
    ApriltagFrame& frame = grouped[camera][observation.t_ns];
    frame.t_ns = observation.t_ns;
    frame.observations.push_back(observation);
  }

  std::array<std::vector<ApriltagFrame>, kNumCameras> result;
  for (size_t camera = 0; camera < kNumCameras; ++camera) {
    result[camera].reserve(grouped[camera].size());
    for (auto& entry : grouped[camera]) {
      result[camera].push_back(std::move(entry.second));
    }
  }
  return result;
}

const ApriltagFrame* latestApriltagFrame(
    const std::vector<ApriltagFrame>& frames, int64_t t_ns) {
  const auto upper =
      std::upper_bound(frames.begin(), frames.end(), t_ns,
                       [](int64_t timestamp, const ApriltagFrame& frame) {
                         return timestamp < frame.t_ns;
                       });
  return upper == frames.begin() ? nullptr : &*std::prev(upper);
}

cv::Mat cropApriltagFrame(const cv::Mat& image,
                          const ApriltagFrame& apriltag_frame,
                          const Eigen::Vector2i& source_resolution) {
  if (image.empty() || source_resolution.minCoeff() <= 0) return {};
  const Eigen::Vector2d scale(double(image.cols) / source_resolution.x(),
                              double(image.rows) / source_resolution.y());
  Eigen::Vector2d minimum =
      Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector2d maximum =
      Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity());
  for (const auto& observation : apriltag_frame.observations) {
    for (size_t corner = 0; corner < 4; ++corner) {
      const Eigen::Vector2d detected =
          observation.detected[corner].cwiseProduct(scale);
      minimum = minimum.cwiseMin(detected);
      maximum = maximum.cwiseMax(detected);
      if (observation.valid[corner]) {
        const Eigen::Vector2d projected =
            observation.projected[corner].cwiseProduct(scale);
        minimum = minimum.cwiseMin(projected);
        maximum = maximum.cwiseMax(projected);
      }
    }
  }
  if (!minimum.allFinite() || !maximum.allFinite()) return {};

  constexpr double kPaddingRatio = 0.15;
  const Eigen::Vector2d padding =
      (maximum - minimum).cwiseMax(Eigen::Vector2d::Ones()) * kPaddingRatio;
  minimum -= padding;
  maximum += padding;
  const int x0 =
      std::clamp(static_cast<int>(std::floor(minimum.x())), 0, image.cols - 1);
  const int y0 =
      std::clamp(static_cast<int>(std::floor(minimum.y())), 0, image.rows - 1);
  const int x1 =
      std::clamp(static_cast<int>(std::ceil(maximum.x())), x0 + 1, image.cols);
  const int y1 =
      std::clamp(static_cast<int>(std::ceil(maximum.y())), y0 + 1, image.rows);

  constexpr int kOutputWidth = 320;
  constexpr int kOutputHeight = 240;
  const cv::Mat cropped = image(cv::Rect(x0, y0, x1 - x0, y1 - y0));
  const double output_scale = std::min(double(kOutputWidth) / cropped.cols,
                                       double(kOutputHeight) / cropped.rows);
  const int resized_width =
      std::max(1, static_cast<int>(std::lround(cropped.cols * output_scale)));
  const int resized_height =
      std::max(1, static_cast<int>(std::lround(cropped.rows * output_scale)));
  const int offset_x = (kOutputWidth - resized_width) / 2;
  const int offset_y = (kOutputHeight - resized_height) / 2;
  cv::Mat output(kOutputHeight, kOutputWidth, CV_8UC3,
                 cv::Scalar(128, 128, 128));
  cv::resize(
      cropped,
      output(cv::Rect(offset_x, offset_y, resized_width, resized_height)),
      cv::Size(resized_width, resized_height), 0.0, 0.0,
      output_scale > 1.0 ? cv::INTER_LINEAR : cv::INTER_AREA);
  const auto point = [&](const Eigen::Vector2d& pixel) {
    const Eigen::Vector2d cropped_pixel =
        pixel.cwiseProduct(scale) - Eigen::Vector2d(x0, y0);
    return cv::Point(
        offset_x +
            static_cast<int>(std::lround(output_scale * cropped_pixel.x())),
        offset_y +
            static_cast<int>(std::lround(output_scale * cropped_pixel.y())));
  };
  double projection_error_sum_px = 0.0;
  size_t projection_error_count = 0;
  for (const auto& observation : apriltag_frame.observations) {
    const auto projected_color =
        groupColor(groupIndex(observation.target_group));
    const cv::Scalar projected_scalar(projected_color[0], projected_color[1],
                                      projected_color[2]);
    for (size_t corner = 0; corner < 4; ++corner) {
      cv::circle(output, point(observation.detected[corner]), 3,
                 cv::Scalar(40, 255, 40), cv::FILLED, cv::LINE_AA);
      if (observation.valid[corner]) {
        cv::circle(output, point(observation.projected[corner]), 3,
                   projected_scalar, cv::FILLED, cv::LINE_AA);
        projection_error_sum_px +=
            (observation.detected[corner] - observation.projected[corner])
                .norm();
        ++projection_error_count;
      }
    }
  }
  std::ostringstream error_label;
  if (projection_error_count > 0) {
    error_label << "avg proj error: " << std::fixed << std::setprecision(2)
                << projection_error_sum_px / projection_error_count << " px";
  } else {
    error_label << "avg proj error: N/A";
  }
  cv::putText(output, error_label.str(), cv::Point(5, 20),
              cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 3,
              cv::LINE_AA);
  cv::putText(output, error_label.str(), cv::Point(5, 20),
              cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(40, 255, 40), 1,
              cv::LINE_AA);
  return output;
}

class DecodeWorker {
 public:
  DecodeWorker(
      const std::array<fs::path, kNumCameras>& paths,
      const std::array<std::vector<int64_t>, kNumCameras>& timestamps,
      const std::array<std::vector<int64_t>, kNumCameras>& reference_timestamps,
      std::vector<size_t> timeline, double scale, size_t cache_size,
      const std::array<bool, kNumGroups>& active_groups, size_t reference_group,
      const std::array<bool, kNumGroups>& dual_fisheye_groups,
      const std::vector<GuiApriltagObservation>& observations = {},
      const std::array<Eigen::Vector2i, kNumCameras>& mapper_resolutions = {})
      : timestamps_(timestamps),
        reference_timestamps_(reference_timestamps),
        timeline_(std::move(timeline)),
        scale_(scale),
        cache_size_(cache_size),
        active_groups_(active_groups),
        reference_group_(reference_group),
        apriltag_frames_(buildApriltagFrames(observations)),
        mapper_resolutions_(mapper_resolutions) {
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!active_groups_[group]) continue;
      for (size_t camera : groupCameras(group)) {
        const int crop_half =
            dual_fisheye_groups[group] ? (isBackCamera(camera) ? 0 : 1) : -1;
        decoders_[camera] =
            std::make_unique<StreamDecoder>(paths[camera], crop_half);
        if (!apriltag_frames_[camera].empty())
          apriltag_decoders_[camera] =
              std::make_unique<StreamDecoder>(paths[camera], crop_half);
      }
    }
    last_apriltag_t_ns_.fill(std::numeric_limits<int64_t>::min());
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
        const size_t reference_front = groupCameras(reference_group_)[0];
        frames->group_indices[reference_group_] = timeline_[request];
        frames->reference_t_ns =
            reference_timestamps_[reference_front][timeline_[request]];
        for (size_t group = 0; group < kNumGroups; ++group) {
          if (!active_groups_[group]) continue;
          const size_t front = groupCameras(group)[0];
          const size_t index =
              group == reference_group_
                  ? timeline_[request]
                  : nearestTimestamp(reference_timestamps_[front],
                                     frames->reference_t_ns);
          frames->group_indices[group] = index;
          frames->group_t_ns[group] = timestamps_[front][index];
          frames->group_reference_t_ns[group] =
              reference_timestamps_[front][index];
        }
        bool decoded = true;
        for (size_t camera = 0; camera < kNumCameras; ++camera) {
          const size_t group = cameraGroup(camera);
          if (!active_groups_[group]) continue;
          frames->images[camera] = decoders_[camera]->decode(
              frames->group_indices[group], scale_, cancelled);
          if (frames->images[camera].empty()) decoded = false;
        }
        if (cancelled() || !decoded) continue;

        for (size_t i = 0; i < kNumCameras; ++i) {
          const size_t group = cameraGroup(i);
          if (!active_groups_[group]) continue;
          const int64_t current_t_ns = frames->group_t_ns[group];
          const ApriltagFrame* apriltag_frame =
              latestApriltagFrame(apriltag_frames_[i], current_t_ns);
          if (!apriltag_frame) continue;
          if (last_apriltag_t_ns_[i] != apriltag_frame->t_ns) {
            const size_t image_index =
                nearestTimestamp(timestamps_[i], apriltag_frame->t_ns);
            cv::Mat detection_image =
                apriltag_decoders_[i]->decode(image_index, scale_, cancelled);
            if (detection_image.empty()) break;
            last_apriltag_images_[i] = cropApriltagFrame(
                detection_image, *apriltag_frame, mapper_resolutions_[i]);
            last_apriltag_t_ns_[i] = apriltag_frame->t_ns;
          }
          frames->apriltag_images[i] = last_apriltag_images_[i];
        }
        if (cancelled()) continue;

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
  const std::array<std::vector<int64_t>, kNumCameras>&
      reference_timestamps_;
  std::vector<size_t> timeline_;
  double scale_ = 0.25;
  size_t cache_size_ = 32;
  std::array<std::unique_ptr<StreamDecoder>, kNumCameras> decoders_;
  std::array<bool, kNumGroups> active_groups_{};
  size_t reference_group_ = kLeftGroup;
  std::array<std::unique_ptr<StreamDecoder>, kNumCameras> apriltag_decoders_;
  std::array<std::vector<ApriltagFrame>, kNumCameras> apriltag_frames_;
  std::array<Eigen::Vector2i, kNumCameras> mapper_resolutions_{};
  std::array<int64_t, kNumCameras> last_apriltag_t_ns_{};
  std::array<cv::Mat, kNumCameras> last_apriltag_images_;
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


struct VioFrameSet {
  size_t timeline_index = 0;
  size_t image_index = 0;
  int64_t t_ns = 0;
  std::array<cv::Mat, 2> images;
};

class VioDecodeWorker {
 public:
  VioDecodeWorker(
      const std::array<fs::path, kNumCameras>& paths,
      const std::array<std::vector<int64_t>, kNumCameras>& timestamps,
      const std::array<size_t, 2>& cameras, std::vector<size_t> timeline,
      double scale, size_t cache_size,
      const std::array<bool, kNumGroups>& dual_fisheye_groups)
      : timestamps_(timestamps),
        cameras_(cameras),
        timeline_(std::move(timeline)),
        scale_(scale),
        cache_size_(cache_size) {
    const size_t group = cameraGroup(cameras_[0]);
    for (size_t slot = 0; slot < cameras_.size(); ++slot) {
      const size_t camera = cameras_[slot];
      const int crop_half =
          dual_fisheye_groups[group] ? (isBackCamera(camera) ? 0 : 1) : -1;
      decoders_[slot] =
          std::make_unique<StreamDecoder>(paths[camera], crop_half);
    }
    thread_ = std::thread(&VioDecodeWorker::run, this);
  }

  ~VioDecodeWorker() {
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

  std::shared_ptr<const VioFrameSet> latest() const {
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
        auto frames = std::make_shared<VioFrameSet>();
        frames->timeline_index = request;
        frames->image_index = timeline_[request];
        frames->t_ns = timestamps_[cameras_[0]][frames->image_index];
        for (size_t slot = 0; slot < cameras_.size(); ++slot) {
          frames->images[slot] = decoders_[slot]->decode(
              frames->image_index, scale_, cancelled);
          if (frames->images[slot].empty()) break;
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
  std::array<size_t, 2> cameras_;
  std::vector<size_t> timeline_;
  double scale_ = 0.25;
  size_t cache_size_ = 32;
  std::array<std::unique_ptr<StreamDecoder>, 2> decoders_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  bool stop_ = false;
  bool loading_ = false;
  size_t requested_index_ = 0;
  uint64_t generation_ = 0;
  std::unordered_map<size_t, std::shared_ptr<VioFrameSet>> cache_;
  std::deque<size_t> cache_order_;
  std::shared_ptr<VioFrameSet> latest_;
  std::string error_;
  std::thread thread_;
};

class JpegVioDecodeWorker {
 public:
  JpegVioDecodeWorker(const std::array<std::vector<fs::path>, 2>& paths,
                      const std::vector<int64_t>& timestamps,
                      std::vector<size_t> timeline, double scale)
      : paths_(paths), timestamps_(timestamps),
        timeline_(std::move(timeline)), scale_(scale) {}

  void request(size_t timeline_index) {
    loading_ = true;
    error_.clear();
    try {
      auto frames = std::make_shared<VioFrameSet>();
      frames->timeline_index =
          std::min(timeline_index, timeline_.size() - 1);
      frames->image_index = timeline_[frames->timeline_index];
      frames->t_ns = timestamps_[frames->image_index];
      for (size_t slot = 0; slot < 2; ++slot) {
        cv::Mat bgr = cv::imread(paths_[slot][frames->image_index].string(),
                                cv::IMREAD_COLOR);
        if (bgr.empty()) {
          throw std::runtime_error("unable to decode JPEG: " +
                                   paths_[slot][frames->image_index].string());
        }
        cv::Mat resized;
        if (std::abs(scale_ - 1.0) > 1e-12) {
          cv::resize(bgr, resized, cv::Size(), scale_, scale_, cv::INTER_AREA);
        } else {
          resized = bgr;
        }
        cv::cvtColor(resized, frames->images[slot], cv::COLOR_BGR2RGB);
      }
      latest_ = std::move(frames);
    } catch (const std::exception& error) {
      error_ = error.what();
    }
    loading_ = false;
  }

  std::shared_ptr<const VioFrameSet> latest() const { return latest_; }
  bool loading() const { return loading_; }
  std::string error() const { return error_; }

 private:
  const std::array<std::vector<fs::path>, 2>& paths_;
  const std::vector<int64_t>& timestamps_;
  std::vector<size_t> timeline_;
  double scale_ = 1.0;
  bool loading_ = false;
  std::shared_ptr<VioFrameSet> latest_;
  std::string error_;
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

void drawApriltagSquare(const Sophus::SE3d& pose, double size,
                        const std::array<uint8_t, 3>& color, float line_width) {
  const std::array<Eigen::Vector3d, 4> corners = {
      Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(size, 0, 0),
      Eigen::Vector3d(size, size, 0), Eigen::Vector3d(0, size, 0)};
  glColor3ub(color[0], color[1], color[2]);
  glLineWidth(line_width);
  glBegin(GL_LINE_LOOP);
  for (const auto& corner : corners) {
    const Eigen::Vector3d p = pose * corner;
    glVertex3d(p.x(), p.y(), p.z());
  }
  glEnd();
  pangolin::glDrawAxis(pose.matrix(), std::max(0.05, size * 0.5));
}

void drawApriltags(const std::vector<GuiApriltag>& tags, size_t reference_group,
                   float line_width) {
  for (const auto& tag : tags) {
    drawApriltagSquare(tag.T_world_reference_tag, tag.size_m,
                       groupColor(reference_group), line_width);
    drawApriltagSquare(tag.T_world_reference_aligned_target_tag, tag.size_m,
                       groupColor(groupIndex(tag.target_group)), line_width);
    glColor3ub(tag.corner_rmse_m < 0.03 ? 40 : 255,
               tag.corner_rmse_m < 0.03 ? 220 : 60, 40);
    glBegin(GL_LINES);
    for (const auto& corner : std::array<Eigen::Vector3d, 4>{
             Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(tag.size_m, 0, 0),
             Eigen::Vector3d(tag.size_m, tag.size_m, 0),
             Eigen::Vector3d(0, tag.size_m, 0)}) {
      const Eigen::Vector3d left = tag.T_world_reference_tag * corner;
      const Eigen::Vector3d right =
          tag.T_world_reference_aligned_target_tag * corner;
      glVertex3dv(left.data());
      glVertex3dv(right.data());
    }
    glEnd();
  }
}

size_t displayCameraForObservation(const std::string& group,
                                   size_t mapper_cam_id) {
  // X3 mapper calibration order is [back, front].
  const auto cameras = groupCameras(groupIndex(group));
  return mapper_cam_id == 0 ? cameras[1] : cameras[0];
}

cv::Mat drawApriltagOverlay(
    const cv::Mat& image, size_t display_camera, int64_t timestamp,
    const Eigen::Vector2d& pixel_scale, uint64_t tolerance_ns,
    const std::vector<GuiApriltagObservation>& observations) {
  cv::Mat output = image.clone();
  for (const auto& observation : observations) {
    if (displayCameraForObservation(observation.group, observation.cam_id) !=
            display_camera ||
        timestampDistance(timestamp, observation.t_ns) > tolerance_ns)
      continue;
    const auto point = [&pixel_scale](const Eigen::Vector2d& p) {
      return cv::Point(static_cast<int>(std::lround(pixel_scale.x() * p.x())),
                       static_cast<int>(std::lround(pixel_scale.y() * p.y())));
    };
    for (size_t corner = 0; corner < 4; ++corner) {
      const auto projected_color =
          groupColor(groupIndex(observation.target_group));
      const cv::Scalar projected_scalar(projected_color[0], projected_color[1],
                                        projected_color[2]);
      const size_t next = (corner + 1) % 4;
      cv::line(output, point(observation.detected[corner]),
               point(observation.detected[next]), cv::Scalar(40, 255, 40), 2,
               cv::LINE_AA);
      if (observation.valid[corner] && observation.valid[next])
        cv::line(output, point(observation.projected[corner]),
                 point(observation.projected[next]), projected_scalar, 2,
                 cv::LINE_AA);
      if (observation.valid[corner])
        cv::line(output, point(observation.detected[corner]),
                 point(observation.projected[corner]), cv::Scalar(255, 255, 40),
                 1, cv::LINE_AA);
    }
    std::ostringstream label;
    label << observation.target_group << " tag " << observation.tag_id << " "
          << std::fixed << std::setprecision(1) << observation.rmse_px << " px";
    cv::putText(output, label.str(),
                point(observation.detected[0]) + cv::Point(4, -6),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 40), 1,
                cv::LINE_AA);
  }
  return output;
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

std::vector<size_t> buildTimeline(
    const AlignmentData& alignment,
    const std::array<std::vector<int64_t>, kNumCameras>& reference_timestamps) {
  int64_t begin = std::numeric_limits<int64_t>::min();
  int64_t end = std::numeric_limits<int64_t>::max();
  for (size_t group = 0; group < kNumGroups; ++group) {
    if (!alignment.active_groups[group]) continue;
    const auto& trajectory = groupTrajectory(alignment, group);
    const size_t front = groupCameras(group)[0];
    if (trajectory.empty() || reference_timestamps[front].empty())
      throw std::runtime_error("empty trajectory or image timestamps for " +
                               kGroupNames[group]);
    begin = std::max(begin, std::max(trajectory.front().t_ns,
                                     reference_timestamps[front].front()));
    end = std::min(end, std::min(trajectory.back().t_ns,
                                 reference_timestamps[front].back()));
  }
  if (begin > end) throw std::runtime_error("inputs have no common time range");
  const size_t reference_front = groupCameras(alignment.reference_group)[0];
  const auto& master = reference_timestamps[reference_front];
  const auto first = std::lower_bound(master.begin(), master.end(), begin);
  const auto last = std::upper_bound(master.begin(), master.end(), end);
  std::vector<size_t> timeline;
  timeline.reserve(static_cast<size_t>(last - first));
  for (auto it = first; it != last; ++it)
    timeline.push_back(static_cast<size_t>(it - master.begin()));
  if (timeline.empty())
    throw std::runtime_error("common time range has no images");
  return timeline;
}

void validateDecode(
    const AlignmentData& alignment, const PlaybackCache& cache,
    const std::array<std::vector<int64_t>, kNumCameras>& reference_timestamps,
    const std::vector<size_t>& timeline, double scale, size_t cache_size,
    double max_sync_delta_ms) {
  for (size_t camera = 0; camera < kNumCameras; ++camera) {
    if (!alignment.active_groups[cameraGroup(camera)]) continue;
    std::cout << kTopics[camera] << ": " << cache.timestamps()[camera].size()
              << " frames" << std::endl;
  }
  DecodeWorker worker(cache.streamPaths(), cache.timestamps(),
                      reference_timestamps, timeline, scale, cache_size,
                      alignment.active_groups, alignment.reference_group,
                      cache.dualFisheyeGroups());
  const size_t frames_to_validate = std::min<size_t>(60, timeline.size());
  const auto first_frame_timeout = std::chrono::seconds(
      60 * std::count(alignment.active_groups.begin(),
                      alignment.active_groups.end(), true));
  std::array<cv::Mat, kNumCameras> first_images;
  std::array<bool, kNumCameras> image_changed{};
  uint64_t max_delta_ns = 0;
  for (size_t frame_index = 0; frame_index < frames_to_validate;
       ++frame_index) {
    worker.request(frame_index);
    const auto deadline =
        std::chrono::steady_clock::now() +
        (frame_index == 0 ? first_frame_timeout : std::chrono::seconds(10));
    std::shared_ptr<const FrameSet> frames;
    while (std::chrono::steady_clock::now() < deadline) {
      frames = worker.latest();
      if (frames && frames->timeline_index == frame_index && !worker.loading())
        break;
      const std::string error = worker.error();
      if (!error.empty()) throw std::runtime_error(error);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!frames || frames->timeline_index != frame_index || worker.loading())
      throw std::runtime_error("timed out validating playback frame " +
                               std::to_string(frame_index));
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!alignment.active_groups[group]) continue;
      max_delta_ns = std::max(
          max_delta_ns, timestampDistance(frames->reference_t_ns,
                                          frames->group_reference_t_ns[group]));
    }
    for (size_t camera = 0; camera < kNumCameras; ++camera) {
      if (!alignment.active_groups[cameraGroup(camera)]) continue;
      if (frame_index == 0)
        first_images[camera] = frames->images[camera].clone();
      else if (!image_changed[camera] &&
               cv::norm(first_images[camera], frames->images[camera],
                        cv::NORM_L1) > 0.0)
        image_changed[camera] = true;
    }
  }
  for (size_t camera = 0; camera < kNumCameras; ++camera) {
    if (!alignment.active_groups[cameraGroup(camera)]) continue;
    if (!image_changed[camera])
      throw std::runtime_error("decoded image did not change for " +
                               kTopics[camera]);
  }
  const double max_delta_ms = double(max_delta_ns) * 1e-6;
  if (max_delta_ms > max_sync_delta_ms)
    throw std::runtime_error(
        "validated frame synchronization delta exceeds threshold: " +
        std::to_string(max_delta_ms) + " ms");
  const auto frames = worker.latest();
  const size_t reference_front = groupCameras(alignment.reference_group)[0];
  std::cout << "Validated " << frames_to_validate
            << " synchronized frame sets at "
            << frames->images[reference_front].cols << "x"
            << frames->images[reference_front].rows << ", max delta "
            << std::fixed << std::setprecision(3) << max_delta_ms << " ms"
            << std::endl;
}

std::array<size_t, 2> vioGroupCameras(const std::string& sensor_group) {
  if (sensor_group == "left") return {kLeftFront, kLeftBack};
  if (sensor_group == "head") return {kHeadFront, kHeadBack};
  if (sensor_group == "right") return {kRightFront, kRightBack};
  throw std::runtime_error("--sensor-group must be left, head, or right");
}

std::vector<size_t> buildVioTimeline(
    const basalt::PoseTrajectory& trajectory,
    const std::vector<int64_t>& image_timestamps) {
  if (image_timestamps.empty()) {
    throw std::runtime_error("selected camera group has no image timestamps");
  }
  std::vector<size_t> timeline;
  timeline.reserve(trajectory.size());
  for (const basalt::TimedPose& pose : trajectory) {
    if (pose.t_ns < image_timestamps.front() ||
        pose.t_ns > image_timestamps.back()) {
      continue;
    }
    const size_t image_index = nearestTimestamp(image_timestamps, pose.t_ns);
    if (timeline.empty() || timeline.back() != image_index) {
      timeline.push_back(image_index);
    }
  }
  if (timeline.empty()) {
    throw std::runtime_error(
        "trajectory and selected camera group have no common time range");
  }
  return timeline;
}

size_t nearestPoseIndex(const basalt::PoseTrajectory& trajectory,
                        int64_t t_ns) {
  const auto upper =
      std::lower_bound(trajectory.begin(), trajectory.end(), t_ns,
                       [](const basalt::TimedPose& pose, int64_t timestamp) {
                         return pose.t_ns < timestamp;
                       });
  if (upper == trajectory.begin()) return 0;
  if (upper == trajectory.end()) return trajectory.size() - 1;
  const size_t next =
      static_cast<size_t>(upper - trajectory.begin());
  return timestampDistance(trajectory[next - 1].t_ns, t_ns) <=
                 timestampDistance(trajectory[next].t_ns, t_ns)
             ? next - 1
             : next;
}

std::vector<size_t> smoothnessJumpIndices(
    const basalt::TrajectorySmoothnessSeries& smoothness,
    double translation_threshold_m, double rotation_threshold_deg) {
  std::vector<size_t> result;
  for (size_t i = 0; i < smoothness.valid.size(); ++i) {
    if (!smoothness.valid[i]) continue;
    if (smoothness.translation_residual_m[i] > translation_threshold_m ||
        smoothness.rotation_residual_deg[i] > rotation_threshold_deg) {
      result.push_back(i);
    }
  }
  return result;
}

size_t nearestVioTimelineIndex(const std::vector<int64_t>& image_timestamps,
                               const std::vector<size_t>& timeline,
                               int64_t t_ns) {
  auto upper = std::lower_bound(
      timeline.begin(), timeline.end(), t_ns,
      [&](size_t image_index, int64_t timestamp) {
        return image_timestamps[image_index] < timestamp;
      });
  if (upper == timeline.begin()) return 0;
  if (upper == timeline.end()) return timeline.size() - 1;
  const size_t next = static_cast<size_t>(upper - timeline.begin());
  return timestampDistance(image_timestamps[timeline[next - 1]], t_ns) <=
                 timestampDistance(image_timestamps[timeline[next]], t_ns)
             ? next - 1
             : next;
}

void drawVioTrajectory(
    const basalt::PoseTrajectory& trajectory,
    const basalt::TrajectorySmoothnessSeries& smoothness, size_t current_pose,
    size_t history_length, double translation_threshold_m,
    double rotation_threshold_deg, float line_width) {
  glLineWidth(std::max(1.0f, line_width * 0.5f));
  glColor4f(0.35f, 0.45f, 0.60f, 0.55f);
  glBegin(GL_LINE_STRIP);
  for (const auto& pose : trajectory) {
    const Eigen::Vector3d& p = pose.T_w_i.translation();
    glVertex3d(p.x(), p.y(), p.z());
  }
  glEnd();

  const size_t history_end = std::min(current_pose + 1, trajectory.size());
  const size_t history_begin =
      history_end > history_length ? history_end - history_length : 0;
  glLineWidth(line_width);
  glColor3ub(40, 160, 255);
  glBegin(GL_LINE_STRIP);
  for (size_t i = history_begin; i < history_end; ++i) {
    const Eigen::Vector3d& p = trajectory[i].T_w_i.translation();
    glVertex3d(p.x(), p.y(), p.z());
  }
  glEnd();

  glLineWidth(std::max(2.0f, line_width));
  glPointSize(std::max(7.0f, line_width + 5.0f));
  for (size_t i = 1; i + 1 < trajectory.size(); ++i) {
    if (!smoothness.valid[i]) continue;
    const bool translation_jump =
        smoothness.translation_residual_m[i] > translation_threshold_m;
    const bool rotation_jump =
        smoothness.rotation_residual_deg[i] > rotation_threshold_deg;
    if (!translation_jump && !rotation_jump) continue;
    if (translation_jump && rotation_jump) {
      glColor3ub(255, 220, 30);
    } else if (translation_jump) {
      glColor3ub(255, 50, 40);
    } else {
      glColor3ub(220, 60, 255);
    }
    glBegin(GL_LINES);
    for (const size_t neighbor : {i - 1, i}) {
      const Eigen::Vector3d& a = trajectory[neighbor].T_w_i.translation();
      const Eigen::Vector3d& b = trajectory[neighbor + 1].T_w_i.translation();
      glVertex3d(a.x(), a.y(), a.z());
      glVertex3d(b.x(), b.y(), b.z());
    }
    glEnd();
    const Eigen::Vector3d& p = trajectory[i].T_w_i.translation();
    glBegin(GL_POINTS);
    glVertex3d(p.x(), p.y(), p.z());
    glEnd();
  }

  const Sophus::SE3d& current = trajectory[current_pose].T_w_i;
  pangolin::glDrawAxis(current.matrix(), 0.12);
  const std::array<uint8_t, 3> current_color{40, 255, 120};
  render_camera(current.matrix(), 2.0f, current_color.data(), 0.08f);
}

template <class Worker>
void validateVioWorker(
    Worker& worker, const basalt::PoseTrajectory& trajectory,
    const std::vector<size_t>& timeline, double max_image_delta_ms) {
  const size_t count = std::min<size_t>(60, timeline.size());
  std::array<cv::Mat, 2> first_images;
  std::array<bool, 2> changed{};
  uint64_t max_delta_ns = 0;
  for (size_t i = 0; i < count; ++i) {
    worker.request(i);
    const auto deadline = std::chrono::steady_clock::now() +
                          (i == 0 ? std::chrono::seconds(60)
                                  : std::chrono::seconds(10));
    std::shared_ptr<const VioFrameSet> frames;
    while (std::chrono::steady_clock::now() < deadline) {
      frames = worker.latest();
      if (frames && frames->timeline_index == i && !worker.loading()) break;
      const std::string error = worker.error();
      if (!error.empty()) throw std::runtime_error(error);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!frames || frames->timeline_index != i || worker.loading()) {
      throw std::runtime_error("timed out validating VIO playback frame " +
                               std::to_string(i));
    }
    const size_t pose_index = nearestPoseIndex(trajectory, frames->t_ns);
    max_delta_ns = std::max(
        max_delta_ns,
        timestampDistance(trajectory[pose_index].t_ns, frames->t_ns));
    for (size_t slot = 0; slot < 2; ++slot) {
      if (i == 0) {
        first_images[slot] = frames->images[slot].clone();
      } else if (!changed[slot] &&
                 cv::norm(first_images[slot], frames->images[slot],
                          cv::NORM_L1) > 0.0) {
        changed[slot] = true;
      }
    }
  }
  for (size_t slot = 0; slot < 2; ++slot) {
    if (!changed[slot]) {
      throw std::runtime_error("decoded VIO camera image did not change");
    }
  }
  const double max_delta_ms = static_cast<double>(max_delta_ns) * 1e-6;
  if (max_delta_ms > max_image_delta_ms) {
    throw std::runtime_error(
        "trajectory/image synchronization exceeds threshold: " +
        std::to_string(max_delta_ms) + " ms");
  }
  std::cout << "Validated " << count << " VIO frame sets, max trajectory/image "
            << std::fixed << std::setprecision(3) << max_delta_ms << " ms"
            << std::endl;
}

void validateVioDecode(
    PlaybackCache& cache, const basalt::PoseTrajectory& trajectory,
    const std::array<size_t, 2>& cameras,
    const std::vector<size_t>& timeline, double scale, size_t cache_size,
    double max_image_delta_ms) {
  VioDecodeWorker worker(cache.streamPaths(), cache.timestamps(), cameras,
                         timeline, scale, cache_size,
                         cache.dualFisheyeGroups());
  validateVioWorker(worker, trajectory, timeline, max_image_delta_ms);
}

template <class Worker>
int runVioTrajectoryGui(
    const Options& options, const basalt::PoseTrajectory& trajectory,
    const basalt::TrajectorySmoothnessSeries& smoothness,
    const std::vector<int64_t>& image_timestamps, Worker& worker,
    const std::vector<size_t>& timeline,
    const std::vector<MapPoint>* map_points = nullptr,
    const std::vector<basalt::MapperMapApriltag>* apriltags = nullptr) {
  worker.request(0);

  pangolin::DataLog translation_log;
  pangolin::DataLog rotation_log;
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const float translation_cm =
        smoothness.valid[i]
            ? static_cast<float>(100.0 * smoothness.translation_residual_m[i])
            : std::numeric_limits<float>::quiet_NaN();
    const float rotation_deg =
        smoothness.valid[i]
            ? static_cast<float>(smoothness.rotation_residual_deg[i])
            : std::numeric_limits<float>::quiet_NaN();
    translation_log.Log(
        std::vector<float>{static_cast<float>(smoothness.elapsed_s[i]),
                           translation_cm});
    rotation_log.Log(
        std::vector<float>{static_cast<float>(smoothness.elapsed_s[i]),
                           rotation_deg});
  }

  const auto translation_stats = basalt::trajectoryMetricStatistics(
      smoothness.translation_residual_m, smoothness.valid);
  const auto rotation_stats = basalt::trajectoryMetricStatistics(
      smoothness.rotation_residual_deg, smoothness.valid);

  pangolin::CreateWindowAndBind("Basalt VIO Trajectory Smoothness", 1920, 1080);
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  constexpr int kUiWidth = 270;
  pangolin::CreatePanel("ui").SetBounds(
      0.0, 1.0, 0.0, pangolin::Attach::Pix(kUiWidth));
  pangolin::Var<bool> play("ui.play", false, true);
  pangolin::Var<int> frame("ui.frame", 0, 0,
                           static_cast<int>(timeline.size() - 1));
  pangolin::Var<double> speed("ui.speed", 1.0, 0.25, 4.0);
  pangolin::Var<double> translation_threshold(
      "ui.translation_jump_m", options.translation_jump_threshold_m, 0.001,
      0.20);
  pangolin::Var<double> rotation_threshold(
      "ui.rotation_jump_deg", options.rotation_jump_threshold_deg, 0.1, 15.0);
  pangolin::Var<int> history_frames(
      "ui.history_frames", 180, 2,
      static_cast<int>(trajectory.size()));
  pangolin::Var<double> line_width("ui.line_width", 3.0, 1.0, 8.0);
  pangolin::Var<bool> follow_pose("ui.follow_pose", false, true);
  pangolin::Var<bool> show_origin("ui.show_origin", true, true);
  pangolin::Var<bool> show_points("ui.show_map_points", map_points != nullptr, true);
  pangolin::Var<bool> show_session_tags(
      "ui.show_apriltags", apriltags != nullptr, true);
  pangolin::Var<double> point_size("ui.point_size", 2.0, 1.0, 8.0);
  pangolin::Var<std::string> timestamp_text("ui.timestamp", "loading");
  pangolin::Var<std::string> residual_text("ui.residual", "loading");
  pangolin::Var<std::string> jump_text("ui.jump", "loading");
  pangolin::Var<std::string> stats_text(
      "ui.statistics",
      fmt::format("P95 {:.2f}cm/{:.2f}deg P99 {:.2f}cm/{:.2f}deg",
                  100.0 * translation_stats.p95, rotation_stats.p95,
                  100.0 * translation_stats.p99, rotation_stats.p99));
  pangolin::Var<std::string> sync_text("ui.image_delta", "loading");
  pangolin::Var<std::string> status_text("ui.status", "loading");

  auto jumpTimeline = [&](bool forward) {
    const std::vector<size_t> jumps = smoothnessJumpIndices(
        smoothness, double(translation_threshold), double(rotation_threshold));
    if (jumps.empty()) return static_cast<size_t>(int(frame));
    const int64_t current_t = image_timestamps[timeline[int(frame)]];
    size_t pose_index = jumps.front();
    if (forward) {
      const auto next = std::upper_bound(
          jumps.begin(), jumps.end(), current_t,
          [&](int64_t timestamp, size_t index) {
            return timestamp < trajectory[index].t_ns;
          });
      pose_index = next == jumps.end() ? jumps.front() : *next;
    } else {
      const auto next = std::lower_bound(
          jumps.begin(), jumps.end(), current_t,
          [&](size_t index, int64_t timestamp) {
            return trajectory[index].t_ns < timestamp;
          });
      pose_index =
          next == jumps.begin() ? jumps.back() : *std::prev(next);
    }
    return nearestVioTimelineIndex(image_timestamps, timeline,
                                   trajectory[pose_index].t_ns);
  };

  using Button = pangolin::Var<std::function<void(void)>>;
  Button previous("ui.previous", [&]() {
    play = false;
    frame = std::max(0, int(frame) - 1);
  });
  Button next("ui.next", [&]() {
    play = false;
    frame = std::min(static_cast<int>(timeline.size() - 1), int(frame) + 1);
  });
  Button previous_jump("ui.previous_jump", [&]() {
    play = false;
    frame = static_cast<int>(jumpTimeline(false));
  });
  Button next_jump("ui.next_jump", [&]() {
    play = false;
    frame = static_cast<int>(jumpTimeline(true));
  });

  pangolin::OpenGlRenderState camera(
      pangolin::ProjectionMatrix(900, 800, 600, 600, 450, 400, 0.01, 10000),
      pangolin::ModelViewLookAt(-4, -7, -5, 0, 0, 0, pangolin::AxisZ));
  pangolin::View& display3d =
      pangolin::CreateDisplay()
          .SetBounds(0.0, 1.0, pangolin::Attach::Pix(kUiWidth), 0.62)
          .SetHandler(new pangolin::Handler3D(camera));
  pangolin::View& image_grid =
      pangolin::CreateDisplay()
          .SetBounds(0.55, 1.0, 0.62, 1.0)
          .SetLayout(pangolin::LayoutEqual);
  pangolin::View& translation_plot_display =
      pangolin::CreateDisplay().SetBounds(0.275, 0.55, 0.62, 1.0);
  pangolin::View& rotation_plot_display =
      pangolin::CreateDisplay().SetBounds(0.0, 0.275, 0.62, 1.0);

  const double duration_s = smoothness.elapsed_s.back();
  auto translation_plotter = std::make_unique<pangolin::Plotter>(
      &translation_log, 0.0, duration_s, 0.0,
      std::max(5.0, 110.0 * translation_stats.max), 1.0, 1.0);
  auto rotation_plotter = std::make_unique<pangolin::Plotter>(
      &rotation_log, 0.0, duration_s, 0.0,
      std::max(5.0, 1.1 * rotation_stats.max), 1.0, 1.0);
  translation_plotter->AddSeries("$0", "$1", pangolin::DrawingModeLine,
                                 pangolin::Colour::Red(),
                                 "translation residual cm");
  rotation_plotter->AddSeries("$0", "$1", pangolin::DrawingModeLine,
                              pangolin::Colour::Green(),
                              "rotation residual deg");
  translation_plot_display.AddDisplay(*translation_plotter);
  rotation_plot_display.AddDisplay(*rotation_plotter);

  std::array<std::shared_ptr<pangolin::ImageView>, 2> image_views;
  const std::array<std::string, 2> labels = {
      options.sensor_group + " Front", options.sensor_group + " Back"};
  for (size_t slot = 0; slot < 2; ++slot) {
    image_views[slot] = std::make_shared<pangolin::ImageView>();
    image_grid.AddDisplay(*image_views[slot]);
    image_views[slot]->extern_draw_function =
        [&, slot](pangolin::View&) {
          glColor3f(1.0f, 1.0f, 0.0f);
          pangolin::default_font()
              .Text("%s", labels[slot].c_str())
              .Draw(12, 24);
        };
  }

  size_t requested_index = std::numeric_limits<size_t>::max();
  size_t committed_index = std::numeric_limits<size_t>::max();
  bool playback_timing_valid = false;
  double last_speed = double(speed);
  std::chrono::steady_clock::time_point next_frame_due;

  while (!pangolin::ShouldQuit()) {
    const auto now = std::chrono::steady_clock::now();
    const size_t selected = static_cast<size_t>(int(frame));
    if (selected != requested_index) {
      requested_index = selected;
      playback_timing_valid = false;
      worker.request(selected);
    }

    const std::shared_ptr<const VioFrameSet> frames = worker.latest();
    if (frames && frames->timeline_index == requested_index &&
        frames->timeline_index != committed_index) {
      committed_index = frames->timeline_index;
      for (size_t slot = 0; slot < 2; ++slot) {
        setImage(image_views[slot], frames->images[slot]);
      }
      timestamp_text = secondsString(frames->t_ns);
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
      } else {
        const auto frame_duration = [&](size_t from) {
          const int64_t t0 = image_timestamps[timeline[from]];
          const int64_t t1 = image_timestamps[timeline[from + 1]];
          return std::chrono::duration_cast<
              std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(
                  static_cast<double>(t1 - t0) * 1e-9 / current_speed));
        };
        if (!playback_timing_valid) {
          next_frame_due = now + frame_duration(committed_index);
          playback_timing_valid = true;
        }
        if (now >= next_frame_due) {
          frame = static_cast<int>(committed_index + 1);
          playback_timing_valid = false;
        }
      }
    }

    const size_t display_index =
        committed_index == std::numeric_limits<size_t>::max() ? 0
                                                              : committed_index;
    const int64_t current_t_ns = image_timestamps[timeline[display_index]];
    const size_t pose_index = nearestPoseIndex(trajectory, current_t_ns);
    const uint64_t image_delta_ns =
        timestampDistance(trajectory[pose_index].t_ns, current_t_ns);
    const bool translation_jump =
        smoothness.valid[pose_index] &&
        smoothness.translation_residual_m[pose_index] >
            double(translation_threshold);
    const bool rotation_jump =
        smoothness.valid[pose_index] &&
        smoothness.rotation_residual_deg[pose_index] >
            double(rotation_threshold);
    const std::vector<size_t> jumps = smoothnessJumpIndices(
        smoothness, double(translation_threshold), double(rotation_threshold));
    const auto jump_it =
        std::lower_bound(jumps.begin(), jumps.end(), pose_index);
    const size_t jump_number =
        jump_it != jumps.end() && *jump_it == pose_index
            ? static_cast<size_t>(jump_it - jumps.begin()) + 1
            : 0;

    if (smoothness.valid[pose_index]) {
      residual_text = fmt::format(
          "{:.2f} cm / {:.2f} deg",
          100.0 * smoothness.translation_residual_m[pose_index],
          smoothness.rotation_residual_deg[pose_index]);
    } else {
      residual_text = "invalid/gap";
    }
    if (translation_jump && rotation_jump) {
      jump_text = fmt::format("BOTH {}/{}", jump_number, jumps.size());
    } else if (translation_jump) {
      jump_text = fmt::format("TRANSLATION {}/{}", jump_number, jumps.size());
    } else if (rotation_jump) {
      jump_text = fmt::format("ROTATION {}/{}", jump_number, jumps.size());
    } else {
      jump_text = fmt::format("normal ({} jumps)", jumps.size());
    }
    const double image_delta_ms = static_cast<double>(image_delta_ns) * 1e-6;
    sync_text = fmt::format(
        "{:.2f} ms{}", image_delta_ms,
        image_delta_ms > options.max_sync_delta_ms ? " UNSYNC" : "");

    const std::string decode_error = worker.error();
    status_text = decode_error.empty()
                      ? (worker.loading() ? "seeking" : "ready")
                      : decode_error;

    translation_plotter->ClearMarkers();
    rotation_plotter->ClearMarkers();
    const double elapsed_s = smoothness.elapsed_s[pose_index];
    translation_plotter->AddMarker(
        pangolin::Marker::Vertical, elapsed_s, pangolin::Marker::Equal,
        pangolin::Colour::White());
    translation_plotter->AddMarker(
        pangolin::Marker::Horizontal, 100.0 * double(translation_threshold),
        pangolin::Marker::Equal, pangolin::Colour::Red());
    rotation_plotter->AddMarker(
        pangolin::Marker::Vertical, elapsed_s, pangolin::Marker::Equal,
        pangolin::Colour::White());
    rotation_plotter->AddMarker(
        pangolin::Marker::Horizontal, double(rotation_threshold),
        pangolin::Marker::Equal, pangolin::Colour::Red());

    glClearColor(0.08f, 0.08f, 0.10f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    display3d.Activate(camera);
    if (follow_pose) camera.Follow(trajectory[pose_index].T_w_i.matrix());
    drawVioTrajectory(
        trajectory, smoothness, pose_index,
        static_cast<size_t>(int(history_frames)),
        double(translation_threshold), double(rotation_threshold),
        static_cast<float>(double(line_width)));
    if (map_points && show_points) {
      drawMapPoints(*map_points, static_cast<float>(double(point_size)));
    }
    if (apriltags && show_session_tags) {
      for (const auto& tag : *apriltags) {
        drawApriltagSquare(tag.T_w_tag, tag.size_m, {40, 220, 80},
                           static_cast<float>(double(line_width)));
      }
    }
    if (show_origin) pangolin::glDrawAxis(Sophus::SE3d().matrix(), 0.5);
    pangolin::FinishFrame();
  }
  return 0;
}

nlohmann::json matrixJson(const pangolin::OpenGlMatrix& matrix) {
  nlohmann::json value = nlohmann::json::array();
  for (int row = 0; row < 4; ++row) {
    nlohmann::json json_row = nlohmann::json::array();
    for (int column = 0; column < 4; ++column) {
      json_row.push_back(matrix(row, column));
    }
    value.push_back(std::move(json_row));
  }
  return value;
}

Eigen::Vector3d tagCenter(const Sophus::SE3d& pose, double size_m) {
  return pose * Eigen::Vector3d(0.5 * size_m, 0.5 * size_m, 0.0);
}

std::array<const GuiApriltag*, 2> selectViewTags(
    const AlignmentData& alignment, const std::vector<int>& requested_ids) {
  if (requested_ids.empty()) {
    std::vector<const GuiApriltag*> unique_tags;
    for (const GuiApriltag& tag : alignment.apriltags) {
      const bool already_selected =
          std::any_of(unique_tags.begin(), unique_tags.end(),
                      [&tag](const GuiApriltag* selected) {
                        return selected->id == tag.id;
                      });
      if (!already_selected) unique_tags.push_back(&tag);
    }
    if (unique_tags.size() != 2) {
      throw std::runtime_error(
          "automatic view requires exactly two AprilTags or --view-tag-ids");
    }
    return {unique_tags[0], unique_tags[1]};
  }
  if (requested_ids.size() != 2 || requested_ids[0] == requested_ids[1]) {
    throw std::runtime_error("--view-tag-ids requires two distinct IDs");
  }
  std::array<const GuiApriltag*, 2> result{};
  for (size_t slot = 0; slot < result.size(); ++slot) {
    for (const GuiApriltag& tag : alignment.apriltags) {
      if (tag.id == requested_ids[slot]) {
        result[slot] = &tag;
        break;
      }
    }
    if (!result[slot]) {
      throw std::runtime_error("AprilTag ID " +
                               std::to_string(requested_ids[slot]) +
                               " is not present in alignment.json");
    }
  }
  return result;
}

std::vector<Eigen::Vector3d> trajectoryPositions(
    const basalt::PoseTrajectory& trajectory) {
  std::vector<Eigen::Vector3d> result;
  result.reserve(trajectory.size());
  for (const basalt::TimedPose& pose : trajectory) {
    result.push_back(pose.T_w_i.translation());
  }
  return result;
}

std::vector<Eigen::Vector3d> viewTagCorners(
    const AlignmentData& alignment,
    const std::array<const GuiApriltag*, 2>& tags) {
  std::vector<Eigen::Vector3d> result;
  result.reserve(32);
  for (const GuiApriltag& candidate : alignment.apriltags) {
    if (candidate.id != tags[0]->id && candidate.id != tags[1]->id) continue;
    const GuiApriltag* tag = &candidate;
    for (const Sophus::SE3d* pose :
         {&tag->T_world_reference_tag,
          &tag->T_world_reference_aligned_target_tag}) {
      for (const Eigen::Vector3d& corner :
           std::array<Eigen::Vector3d, 4>{
               Eigen::Vector3d(0, 0, 0),
               Eigen::Vector3d(tag->size_m, 0, 0),
               Eigen::Vector3d(tag->size_m, tag->size_m, 0),
               Eigen::Vector3d(0, tag->size_m, 0)}) {
        result.push_back(*pose * corner);
      }
    }
  }
  return result;
}

Eigen::Vector3d viewTagCenter(const AlignmentData& alignment, int tag_id) {
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  size_t count = 0;
  for (const GuiApriltag& tag : alignment.apriltags) {
    if (tag.id != tag_id) continue;
    sum += tagCenter(tag.T_world_reference_tag, tag.size_m);
    sum += tagCenter(tag.T_world_reference_aligned_target_tag, tag.size_m);
    count += 2;
  }
  if (count == 0)
    throw std::runtime_error("AprilTag ID " + std::to_string(tag_id) +
                             " is not present in alignment.json");
  return sum / static_cast<double>(count);
}

class Mp4ExportSession {
 public:
  Mp4ExportSession(const fs::path& requested_path, double fps,
                   size_t start_index, size_t end_index)
      : final_path_(fs::absolute(requested_path)),
        sidecar_path_(final_path_.string() + ".json"),
        fps_(fps),
        start_index_(start_index),
        end_index_(end_index) {
    if (final_path_.extension() != ".mp4") {
      throw std::runtime_error("video output path must end in .mp4");
    }
    if (!fs::exists(final_path_.parent_path())) {
      throw std::runtime_error("video output directory does not exist: " +
                               final_path_.parent_path().string());
    }
    temp_video_path_ = final_path_.parent_path() /
                       (final_path_.filename().string() + ".tmp.mp4");
    temp_sidecar_path_ = sidecar_path_.string() + ".tmp";
    for (const fs::path& path : {final_path_, sidecar_path_, temp_video_path_,
                                 temp_sidecar_path_}) {
      if (fs::exists(path)) {
        throw std::runtime_error("refusing to overwrite existing file: " +
                                 path.string());
      }
    }

    const cv::Size size(kWidth, kHeight);
    codec_ = "avc1";
    if (!writer_.open(temp_video_path_.string(), cv::CAP_ANY,
                      cv::VideoWriter::fourcc('a', 'v', 'c', '1'), fps_, size,
                      true)) {
      removeFile(temp_video_path_);
      codec_ = "mp4v";
      if (!writer_.open(temp_video_path_.string(), cv::CAP_ANY,
                        cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps_, size,
                        true)) {
        removeFile(temp_video_path_);
        throw std::runtime_error(
            "OpenCV cannot create MP4 with avc1 or mp4v codec");
      }
      std::cerr << "Warning: avc1 encoder unavailable; using mp4v" << std::endl;
    }
    backend_ = writer_.getBackendName();
  }

  ~Mp4ExportSession() { cancel(); }

  Mp4ExportSession(const Mp4ExportSession&) = delete;
  Mp4ExportSession& operator=(const Mp4ExportSession&) = delete;

  void write(const cv::Mat& bgr) {
    if (!writer_.isOpened() || bgr.cols != kWidth || bgr.rows != kHeight ||
        bgr.type() != CV_8UC3) {
      throw std::runtime_error("invalid frame passed to MP4 exporter");
    }
    writer_.write(bgr);
    ++frames_written_;
  }

  void finish(nlohmann::json metadata) {
    if (!writer_.isOpened()) {
      throw std::runtime_error("MP4 exporter is not active");
    }
    writer_.release();
    metadata["video"]["path"] = final_path_.string();
    metadata["video"]["codec"] = codec_;
    metadata["video"]["backend"] = backend_;
    metadata["video"]["width"] = kWidth;
    metadata["video"]["height"] = kHeight;
    metadata["video"]["fps"] = fps_;
    metadata["video"]["frame_count"] = frames_written_;
    metadata["video"]["start_timeline_index"] = start_index_;
    metadata["video"]["end_timeline_index"] = end_index_;

    try {
      std::ofstream stream(temp_sidecar_path_);
      if (!stream.is_open()) {
        throw std::runtime_error("unable to create video sidecar");
      }
      stream << std::setw(2) << metadata << '\n';
      if (!stream) throw std::runtime_error("failed to write video sidecar");
      stream.close();
      fs::rename(temp_video_path_, final_path_);
      try {
        fs::rename(temp_sidecar_path_, sidecar_path_);
      } catch (...) {
        removeFile(final_path_);
        throw;
      }
      completed_ = true;
    } catch (...) {
      removeFile(temp_video_path_);
      removeFile(temp_sidecar_path_);
      throw;
    }
  }

  void cancel() noexcept {
    if (completed_) return;
    writer_.release();
    removeFile(temp_video_path_);
    removeFile(temp_sidecar_path_);
  }

  size_t framesWritten() const { return frames_written_; }
  const fs::path& finalPath() const { return final_path_; }
  const std::string& codec() const { return codec_; }
  const std::string& backend() const { return backend_; }

  static constexpr int kWidth = 1920;
  static constexpr int kHeight = 1080;

 private:
  static void removeFile(const fs::path& path) noexcept {
    if (path.empty()) return;
    std::error_code error;
    fs::remove(path, error);
  }

  fs::path final_path_;
  fs::path sidecar_path_;
  fs::path temp_video_path_;
  fs::path temp_sidecar_path_;
  cv::VideoWriter writer_;
  std::string codec_;
  std::string backend_;
  double fps_ = 0.0;
  size_t start_index_ = 0;
  size_t end_index_ = 0;
  size_t frames_written_ = 0;
  bool completed_ = false;
};

struct ExportSnapshot {
  bool show_points = false;
  bool show_left = true;
  bool show_head = true;
  bool show_right = true;
  bool show_hands = true;
  bool show_apriltags = true;
  bool show_tag_overlay = true;
  bool show_origin = true;
  int history_frames = 120;
  double point_size = 2.0;
  double line_width = 3.0;
  double hand_scale = 1.0;
  double fov_deg = 60.0;
  pangolin::OpenGlMatrix model_view;
  pangolin::OpenGlMatrix projection;
  size_t start_index = 0;
  std::vector<int> tag_ids;
  nlohmann::json metadata;
};

int runGui(
    const Options& options, const AlignmentData& alignment,
    PlaybackCache& cache,
    const std::array<std::vector<int64_t>, kNumCameras>& reference_timestamps,
    const std::vector<size_t>& timeline) {
  const size_t reference_front = groupCameras(alignment.reference_group)[0];
  const auto& timestamps = cache.timestamps();
  std::array<Sophus::SE3d, kNumGroups> T_imu_front;
  for (size_t group = 0; group < kNumGroups; ++group)
    T_imu_front[group] = cache.TImuFront(group);
  DecodeWorker worker(
      cache.streamPaths(), timestamps, reference_timestamps, timeline,
      options.image_scale, options.frame_cache_size, alignment.active_groups,
      alignment.reference_group, cache.dualFisheyeGroups(),
      alignment.apriltag_observations, alignment.mapper_resolutions);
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
  pangolin::Var<bool> show_points("ui.show_points", false, true);
  pangolin::Var<bool> show_left("ui.show_left", true, true);
  pangolin::Var<bool> show_head("ui.show_head", alignment.multi, true);
  pangolin::Var<bool> show_right("ui.show_right", true, true);
  pangolin::Var<bool> show_hands("ui.show_hands", true, true);
  pangolin::Var<bool> show_apriltags("ui.show_apriltags", true, true);
  pangolin::Var<bool> show_tag_overlay("ui.show_tag_overlay", true, true);
  pangolin::Var<bool> follow_left("ui.follow_left", false, true);
  pangolin::Var<bool> follow_head("ui.follow_head", false, true);
  pangolin::Var<bool> follow_right("ui.follow_right", false, true);
  pangolin::Var<bool> show_origin("ui.show_origin", true, true);
  size_t max_trajectory_size = 2;
  for (size_t group = 0; group < kNumGroups; ++group)
    if (alignment.active_groups[group])
      max_trajectory_size = std::max(max_trajectory_size,
                                     groupTrajectory(alignment, group).size());
  pangolin::Var<int> history_frames("ui.history_frames", 120, 2,
                                    static_cast<int>(max_trajectory_size));
  pangolin::Var<double> point_size("ui.point_size", 2.0, 1.0, 8.0);
  pangolin::Var<double> line_width("ui.line_width", 3.0, 1.0, 8.0);
  pangolin::Var<double> hand_scale("ui.hand_scale", 1.0, 0.5, 2.0);
  pangolin::Var<double> fov_deg("ui.fov_deg", options.view_fov_deg, 20.0,
                                120.0);
  const fs::path default_video_path =
      options.video_output_path.empty()
          ? fs::path(options.alignment_dir) / "map_alignment.mp4"
          : fs::path(options.video_output_path);
  pangolin::Var<std::string> video_path("ui.video_path",
                                        default_video_path.string());
  pangolin::Var<std::string> video_status("ui.video_status", "idle");
  pangolin::Var<std::string> timestamp_text("ui.timestamp", "loading");
  pangolin::Var<std::string> sync_text("ui.right_delta", "loading");
  pangolin::Var<std::string> status_text("ui.status", "loading");
  std::ostringstream tag_summary;
  tag_summary << alignment.apriltags.size() << " tags";
  if (alignment.multi) {
    for (size_t group : {kLeftGroup, kRightGroup}) {
      const auto quality = alignment.report.at("groups")
                               .at(kGroupNames[group])
                               .at("quality")
                               .at("apriltag_reprojection")
                               .value("combined", nlohmann::json::object());
      if (quality.value("available", false))
        tag_summary << " " << kGroupNames[group] << "=" << std::fixed
                    << std::setprecision(2) << quality.value("rmse_px", 0.0)
                    << "px";
    }
  } else {
    const auto quality = alignment.report.at("quality")
                             .at("apriltag_reprojection")
                             .value("combined", nlohmann::json::object());
    if (quality.value("available", false))
      tag_summary << " RMSE " << std::fixed << std::setprecision(2)
                  << quality.value("rmse_px", 0.0) << " px P95 "
                  << quality.value("p95_px", 0.0);
  }
  pangolin::Var<std::string> tag_quality_text("ui.tag_quality",
                                              tag_summary.str());

  bool export_requested = false;
  bool cancel_export_requested = false;
  bool reset_auto_view_requested = false;
  bool export_active = false;
  using Button = pangolin::Var<std::function<void(void)>>;
  Button previous("ui.previous", [&]() {
    if (export_active) return;
    play = false;
    frame = std::max(0, int(frame) - 1);
  });
  Button next("ui.next", [&]() {
    if (export_active) return;
    play = false;
    frame = std::min(static_cast<int>(timeline.size() - 1), int(frame) + 1);
  });
  Button reset_auto_view("ui.reset_auto_view",
                         [&]() { reset_auto_view_requested = true; });
  Button export_mp4("ui.export_mp4", [&]() {
    if (!export_active) export_requested = true;
  });
  Button cancel_export("ui.cancel_export", [&]() {
    if (export_active) cancel_export_requested = true;
  });

  pangolin::OpenGlRenderState camera(
      pangolin::ProjectionMatrix(900, 800, 600, 600, 450, 400, 0.01, 10000),
      pangolin::ModelViewLookAt(-4, -7, -5, 1, 0, 0, pangolin::AxisZ));
  pangolin::View& display3d =
      pangolin::CreateDisplay()
          .SetBounds(0.0, 1.0, pangolin::Attach::Pix(kUiWidth), 0.62)
          .SetHandler(new pangolin::Handler3D(camera));
  const bool show_apriltag_grid = !alignment.apriltag_observations.empty();
  pangolin::View& image_grid =
      pangolin::CreateDisplay()
          .SetBounds(show_apriltag_grid ? 0.5 : 0.0, 1.0, 0.62, 1.0)
          .SetLayout(pangolin::LayoutEqual);
  pangolin::View* apriltag_grid = nullptr;
  if (show_apriltag_grid) {
    apriltag_grid = &pangolin::CreateDisplay()
                         .SetBounds(0.0, 0.5, 0.62, 1.0)
                         .SetLayout(pangolin::LayoutEqual);
  }

  std::array<std::shared_ptr<pangolin::ImageView>, kNumCameras> image_views;
  std::array<std::shared_ptr<pangolin::ImageView>, kNumCameras>
      apriltag_image_views;
  const cv::Mat gray_apriltag_image(240, 320, CV_8UC3,
                                    cv::Scalar(128, 128, 128));
  for (size_t slot = 0; slot < kNumCameras; ++slot) {
    const size_t camera_index = kDisplayOrder[slot];
    if (!alignment.active_groups[cameraGroup(camera_index)]) continue;
    image_views[camera_index] = std::make_shared<pangolin::ImageView>();
    image_grid.AddDisplay(*image_views[camera_index]);
    image_views[camera_index]->extern_draw_function =
        [camera_index](pangolin::View&) {
          glColor3f(1.0f, 1.0f, 0.0f);
          pangolin::default_font()
              .Text("%s", kLabels[camera_index].c_str())
              .Draw(12, 24);
        };
    if (apriltag_grid) {
      apriltag_image_views[camera_index] =
          std::make_shared<pangolin::ImageView>();
      apriltag_grid->AddDisplay(*apriltag_image_views[camera_index]);
      setImage(apriltag_image_views[camera_index], gray_apriltag_image);
    }
  }

  std::vector<Eigen::Vector3d> left_trajectory_points =
      trajectoryPositions(groupTrajectory(alignment, kLeftGroup));
  const std::vector<Eigen::Vector3d> right_trajectory_points =
      trajectoryPositions(groupTrajectory(alignment, kRightGroup));
  if (alignment.active_groups[kHeadGroup]) {
    const auto head =
        trajectoryPositions(groupTrajectory(alignment, kHeadGroup));
    left_trajectory_points.insert(left_trajectory_points.end(), head.begin(),
                                  head.end());
  }
  std::array<const GuiApriltag*, 2> auto_view_tags{};
  std::vector<Eigen::Vector3d> auto_view_tag_corners;
  std::vector<int> auto_view_tag_ids;
  std::string auto_view_error;
  try {
    auto_view_tags = selectViewTags(alignment, options.view_tag_ids);
    auto_view_tag_corners = viewTagCorners(alignment, auto_view_tags);
    auto_view_tag_ids = {auto_view_tags[0]->id, auto_view_tags[1]->id};
  } catch (const std::exception& error) {
    auto_view_error = error.what();
    video_status = "auto view unavailable: " + auto_view_error;
  }

  const auto update_projection = [&]() {
    const int width = std::max(1, display3d.v.w);
    const int height = std::max(1, display3d.v.h);
    constexpr double kPi = 3.14159265358979323846;
    const double focal =
        0.5 * height / std::tan(0.5 * double(fov_deg) * kPi / 180.0);
    camera.SetProjectionMatrix(pangolin::ProjectionMatrix(
        width, height, focal, focal, 0.5 * width, 0.5 * height, 0.01,
        10000.0));
  };
  const auto apply_auto_view = [&]() {
    if (!auto_view_error.empty()) {
      video_status = "auto view unavailable: " + auto_view_error;
      return;
    }
    try {
      const Eigen::Vector3d first_center =
          viewTagCenter(alignment, auto_view_tags[0]->id);
      const Eigen::Vector3d second_center =
          viewTagCenter(alignment, auto_view_tags[1]->id);
      const double aspect =
          display3d.v.h > 0
              ? static_cast<double>(display3d.v.w) / display3d.v.h
              : (1920.0 * 0.62 - kUiWidth) / 1080.0;
      const basalt::MapAlignmentCameraView view =
          basalt::computeMapAlignmentCameraView(
              first_center, second_center, auto_view_tag_corners,
              left_trajectory_points, right_trajectory_points, aspect,
              double(fov_deg));
      update_projection();
      camera.SetModelViewMatrix(pangolin::ModelViewLookAt(
          view.eye_world.x(), view.eye_world.y(), view.eye_world.z(),
          view.target_world.x(), view.target_world.y(), view.target_world.z(),
          view.up_world.x(), view.up_world.y(), view.up_world.z()));
      video_status = fmt::format("auto view tags {}/{}", auto_view_tag_ids[0],
                                 auto_view_tag_ids[1]);
    } catch (const std::exception& error) {
      auto_view_error = error.what();
      video_status = "auto view unavailable: " + auto_view_error;
    }
  };
  apply_auto_view();

  std::unique_ptr<Mp4ExportSession> exporter;
  ExportSnapshot export_snapshot;
  size_t export_index = 0;
  size_t requested_index = std::numeric_limits<size_t>::max();
  size_t committed_index = std::numeric_limits<size_t>::max();
  bool playback_timing_valid = false;
  bool camera_follow_active = false;
  bool initialize_head_follow = false;
  Eigen::Vector3d head_follow_heading = Eigen::Vector3d::UnitX();
  double last_speed = double(speed);
  std::chrono::steady_clock::time_point next_frame_due;
  const auto stop_camera_follow = [&]() {
    if (camera_follow_active) {
      camera.Unfollow();
      camera_follow_active = false;
    }
    follow_left = false;
    follow_head = false;
    follow_right = false;
    initialize_head_follow = false;
  };

  while (!pangolin::ShouldQuit()) {
    if (follow_left.GuiChanged() && bool(follow_left)) {
      follow_head = false;
      follow_right = false;
      initialize_head_follow = false;
    } else if (follow_head.GuiChanged() && bool(follow_head)) {
      follow_left = false;
      follow_right = false;
      initialize_head_follow = true;
    } else if (follow_right.GuiChanged() && bool(follow_right)) {
      follow_left = false;
      follow_head = false;
      initialize_head_follow = false;
    }
    if (!bool(follow_left) && !bool(follow_head) && !bool(follow_right) &&
        camera_follow_active)
      stop_camera_follow();
    if (reset_auto_view_requested && !export_active) {
      reset_auto_view_requested = false;
      stop_camera_follow();
      apply_auto_view();
    }
    if (!export_active) update_projection();

    if (export_requested && !export_active) {
      export_requested = false;
      try {
        play = false;
        stop_camera_follow();
        export_snapshot.show_points = bool(show_points);
        export_snapshot.show_left = bool(show_left);
        export_snapshot.show_head = bool(show_head);
        export_snapshot.show_right = bool(show_right);
        export_snapshot.show_hands = bool(show_hands);
        export_snapshot.show_apriltags = bool(show_apriltags);
        export_snapshot.show_tag_overlay = bool(show_tag_overlay);
        export_snapshot.show_origin = bool(show_origin);
        export_snapshot.history_frames = int(history_frames);
        export_snapshot.point_size = double(point_size);
        export_snapshot.line_width = double(line_width);
        export_snapshot.hand_scale = double(hand_scale);
        export_snapshot.fov_deg = double(fov_deg);
        export_snapshot.model_view = camera.GetModelViewMatrix();
        export_snapshot.projection = camera.GetProjectionMatrix();
        export_snapshot.start_index = static_cast<size_t>(int(frame));
        export_snapshot.tag_ids = auto_view_tag_ids;
        export_index = export_snapshot.start_index;

        const Eigen::Matrix4d T_view_from_world =
            static_cast<Eigen::Matrix4d>(export_snapshot.model_view);
        if (!basalt::isValidCameraModelView(T_view_from_world)) {
          throw std::runtime_error(
              "camera model-view matrix is invalid; reset the automatic "
              "view before exporting");
        }
        const Eigen::Matrix4d T_world_from_view = T_view_from_world.inverse();
        if (!T_world_from_view.allFinite()) {
          throw std::runtime_error(
              "camera model-view matrix cannot be inverted");
        }

        const double fps =
            basalt::estimateTimelineFps(timestamps[reference_front], timeline);
        exporter = std::make_unique<Mp4ExportSession>(
            fs::path(std::string(video_path)), fps, export_index,
            timeline.size() - 1);

        export_snapshot.metadata = {
            {"format", alignment.multi ? "basalt_map_alignment_video_v2"
                                       : "basalt_map_alignment_video_v1"},
            {"source",
             {{"alignment_dir", fs::absolute(options.alignment_dir).string()},
              {"mcap", fs::absolute(options.mcap_path).string()}}},
            {"video",
             {{"start_t_ns",
               timestamps[reference_front][timeline[export_index]]},
              {"end_t_ns", timestamps[reference_front][timeline.back()]}}},
            {"camera",
             {{"matrix_convention",
               "T_view_from_world transforms world points into Pangolin/OpenGL "
               "view coordinates"},
              {"T_view_from_world", matrixJson(export_snapshot.model_view)},
              {"projection_matrix", matrixJson(export_snapshot.projection)},
              {"position_world_m",
               {T_world_from_view(0, 3), T_world_from_view(1, 3),
                T_world_from_view(2, 3)}},
              {"vertical_fov_deg", export_snapshot.fov_deg},
              {"near_plane_m", 0.01},
              {"far_plane_m", 10000.0},
              {"auto_view_tag_ids", export_snapshot.tag_ids}}},
            {"display",
             {{"show_points", export_snapshot.show_points},
              {"show_left", export_snapshot.show_left},
              {"show_head", export_snapshot.show_head},
              {"show_right", export_snapshot.show_right},
              {"show_hands", export_snapshot.show_hands},
              {"show_apriltags", export_snapshot.show_apriltags},
              {"show_tag_overlay", export_snapshot.show_tag_overlay},
              {"show_origin", export_snapshot.show_origin},
              {"history_frames", export_snapshot.history_frames},
              {"point_size", export_snapshot.point_size},
              {"line_width", export_snapshot.line_width},
              {"hand_scale", export_snapshot.hand_scale}}}};
        export_snapshot.metadata["reference_group"] =
            kGroupNames[alignment.reference_group];
        export_snapshot.metadata["groups"] = nlohmann::json::array();
        for (size_t group = 0; group < kNumGroups; ++group) {
          if (alignment.active_groups[group])
            export_snapshot.metadata["groups"].push_back(kGroupNames[group]);
        }

        export_active = true;
        frame = static_cast<int>(export_index);
        requested_index = std::numeric_limits<size_t>::max();
        video_status = fmt::format("exporting 0/{} ({}/{})",
                                   timeline.size() - export_index,
                                   exporter->codec(), exporter->backend());
      } catch (const std::exception& error) {
        exporter.reset();
        video_status = std::string("export failed: ") + error.what();
      }
    }

    if (cancel_export_requested) {
      cancel_export_requested = false;
      if (exporter) exporter->cancel();
      exporter.reset();
      export_active = false;
      video_status = "export cancelled";
    }

    if (export_active) {
      show_points = export_snapshot.show_points;
      show_left = export_snapshot.show_left;
      show_head = export_snapshot.show_head;
      show_right = export_snapshot.show_right;
      show_hands = export_snapshot.show_hands;
      show_apriltags = export_snapshot.show_apriltags;
      show_tag_overlay = export_snapshot.show_tag_overlay;
      show_origin = export_snapshot.show_origin;
      history_frames = export_snapshot.history_frames;
      point_size = export_snapshot.point_size;
      line_width = export_snapshot.line_width;
      hand_scale = export_snapshot.hand_scale;
      fov_deg = export_snapshot.fov_deg;
      camera.SetModelViewMatrix(export_snapshot.model_view);
      camera.SetProjectionMatrix(export_snapshot.projection);
      frame = static_cast<int>(export_index);
    }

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
        const size_t group = cameraGroup(i);
        if (!alignment.active_groups[group]) continue;
        const int64_t timestamp = frames->group_t_ns[group];
        if (show_tag_overlay && !alignment.apriltag_observations.empty()) {
          const cv::Mat overlay = drawApriltagOverlay(
              frames->images[i], i, timestamp,
              Eigen::Vector2d(double(frames->images[i].cols) /
                                  alignment.mapper_resolutions[i].x(),
                              double(frames->images[i].rows) /
                                  alignment.mapper_resolutions[i].y()),
              static_cast<uint64_t>(options.max_sync_delta_ms * 1e6),
              alignment.apriltag_observations);
          setImage(image_views[i], overlay);
        } else {
          setImage(image_views[i], frames->images[i]);
        }
        if (apriltag_image_views[i] && !frames->apriltag_images[i].empty()) {
          setImage(apriltag_image_views[i], frames->apriltag_images[i]);
        } else if (apriltag_image_views[i]) {
          setImage(apriltag_image_views[i], gray_apriltag_image);
        }
      }
      timestamp_text = secondsString(frames->reference_t_ns);
      uint64_t max_delta_ns = 0;
      for (size_t group = 0; group < kNumGroups; ++group)
        if (alignment.active_groups[group])
          max_delta_ns =
              std::max(max_delta_ns,
                       timestampDistance(frames->reference_t_ns,
                                         frames->group_reference_t_ns[group]));
      const double delta_ms = double(max_delta_ns) * 1e-6;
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

    if (!export_active && play &&
        committed_index != std::numeric_limits<size_t>::max() &&
        committed_index == requested_index && !worker.loading()) {
      if (committed_index + 1 >= timeline.size()) {
        play = false;
        playback_timing_valid = false;
      } else {
        const auto frame_duration = [&](size_t from) {
          const int64_t t0 = timestamps[reference_front][timeline[from]];
          const int64_t t1 = timestamps[reference_front][timeline[from + 1]];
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
    if (export_active && !decode_error.empty()) {
      if (exporter) exporter->cancel();
      exporter.reset();
      export_active = false;
      video_status = "export failed: " + decode_error;
    }

    glClearColor(0.08f, 0.08f, 0.10f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    display3d.Activate(camera);
    const size_t display_index =
        committed_index == std::numeric_limits<size_t>::max() ? 0
                                                              : committed_index;
    const int64_t current_t_ns =
        timestamps[reference_front][timeline[display_index]];
    std::array<Sophus::SE3d, kNumGroups> imu_poses;
    std::array<Sophus::SE3d, kNumGroups> front_poses;
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!alignment.active_groups[group]) continue;
      imu_poses[group] =
          interpolatePose(groupTrajectory(alignment, group), current_t_ns);
      front_poses[group] = imu_poses[group] * T_imu_front[group];
    }
    const std::array<bool, kNumGroups> follow_groups = {
        bool(follow_left), bool(follow_head), bool(follow_right)};
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!alignment.active_groups[group] || !follow_groups[group]) continue;
      if (group == kHeadGroup) {
        const basalt::MapAlignmentHeadFollowFrame follow_frame =
            basalt::computeMapAlignmentHeadFollowFrame(
                imu_poses[group].matrix(), front_poses[group].matrix(),
                head_follow_heading);
        head_follow_heading = follow_frame.heading_world;
        if (initialize_head_follow) {
          const Eigen::Matrix4d T_view_from_world =
              static_cast<Eigen::Matrix4d>(camera.GetModelViewMatrix());
          double height_m = 2.0;
          if (basalt::isValidCameraModelView(T_view_from_world)) {
            const Eigen::Vector3d eye_world =
                T_view_from_world.inverse().topRightCorner<3, 1>();
            height_m =
                (eye_world - follow_frame.T_world_follow.topRightCorner<3, 1>())
                    .norm();
          }
          if (!(height_m > 0.1) || !std::isfinite(height_m)) height_m = 2.0;
          const basalt::MapAlignmentCameraView view =
              basalt::computeMapAlignmentHeadTopDownView(follow_frame,
                                                         height_m);
          if (camera_follow_active) camera.Unfollow();
          camera.SetModelViewMatrix(pangolin::ModelViewLookAt(
              view.eye_world.x(), view.eye_world.y(), view.eye_world.z(),
              view.target_world.x(), view.target_world.y(),
              view.target_world.z(), view.up_world.x(), view.up_world.y(),
              view.up_world.z()));
          initialize_head_follow = false;
        }
        camera.Follow(follow_frame.T_world_follow);
      } else {
        camera.Follow(front_poses[group].matrix());
      }
      camera_follow_active = true;
      break;
    }
    if (show_points) drawMapPoints(alignment.map_points, float(point_size));
    if (show_apriltags)
      drawApriltags(alignment.apriltags, alignment.reference_group,
                    float(line_width));
    const std::array<bool, kNumGroups> show_groups = {
        bool(show_left), bool(show_head), bool(show_right)};
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (!alignment.active_groups[group] || !show_groups[group]) continue;
      const auto& trajectory = groupTrajectory(alignment, group);
      drawTrajectoryHistory(trajectory, historyEnd(trajectory, current_t_ns),
                            static_cast<size_t>(int(history_frames)),
                            groupColor(group), float(line_width));
    }
    if (show_hands) {
      if (alignment.active_groups[kLeftGroup] && show_left)
        renderHandSkeleton(front_poses[kLeftGroup].matrix(), true,
                           groupColor(kLeftGroup), float(line_width),
                           double(hand_scale));
      if (alignment.active_groups[kRightGroup] && show_right)
        renderHandSkeleton(front_poses[kRightGroup].matrix(), false,
                           groupColor(kRightGroup), float(line_width),
                           double(hand_scale));
    }
    if (alignment.active_groups[kHeadGroup] && show_head)
      pangolin::glDrawAxis(front_poses[kHeadGroup].matrix(), 0.18);
    if (show_origin) {
      pangolin::glDrawAxis(Sophus::SE3d().matrix(), 0.5);
    }

    const bool export_frame_ready =
        export_active && exporter && committed_index == export_index &&
        !worker.loading() && decode_error.empty();
    if (export_active && exporter) {
      video_status = fmt::format(
          "exporting {}/{} ({}/{})", exporter->framesWritten(),
          timeline.size() - export_snapshot.start_index, exporter->codec(),
          exporter->backend());
    }
    if (export_frame_ready) {
      try {
        pangolin::DisplayBase().Render();
        const pangolin::TypedImage rgb_frame = pangolin::ReadFramebuffer(
            pangolin::DisplayBase().v, "RGB24");
        cv::Mat rgb(rgb_frame.h, rgb_frame.w, CV_8UC3, rgb_frame.ptr,
                    rgb_frame.pitch);
        cv::Mat upright_rgb;
        cv::flip(rgb, upright_rgb, 0);
        cv::Mat bgr;
        cv::cvtColor(upright_rgb, bgr, cv::COLOR_RGB2BGR);
        if (bgr.cols != Mp4ExportSession::kWidth ||
            bgr.rows != Mp4ExportSession::kHeight) {
          cv::resize(bgr, bgr,
                     cv::Size(Mp4ExportSession::kWidth,
                              Mp4ExportSession::kHeight),
                     0.0, 0.0, cv::INTER_AREA);
        }
        exporter->write(bgr);
        if (export_index + 1 >= timeline.size()) {
          const fs::path completed_path = exporter->finalPath();
          exporter->finish(export_snapshot.metadata);
          exporter.reset();
          export_active = false;
          video_status = "saved " + completed_path.string();
        } else {
          ++export_index;
          frame = static_cast<int>(export_index);
        }
      } catch (const std::exception& error) {
        if (exporter) exporter->cancel();
        exporter.reset();
        export_active = false;
        video_status = std::string("export failed: ") + error.what();
      }
    }
    pangolin::FinishFrame();
  }
  return 0;
}

int runSessionMode(const Options& options) {
  SessionData session = loadSession(fs::path(options.session_path));
  Options session_options = options;
  session_options.sensor_group = session.sensor_group;
  const auto smoothness = basalt::analyzeTrajectorySmoothness(
      session.trajectory, options.max_dt_factor);

  if (session.dataset_type == "x3_jpeg") {
    const std::vector<size_t> timeline =
        buildVioTimeline(session.trajectory, session.image_timestamps);
    std::cout << "Session: type=x3_jpeg side=" << session.sensor_group
              << " poses=" << session.trajectory.size()
              << " map_points=" << session.map_points.size()
              << " tags=" << session.apriltags.size()
              << " frames=" << timeline.size() << std::endl;
    JpegVioDecodeWorker worker(session.image_paths, session.image_timestamps,
                               timeline, options.image_scale);
    if (options.validate_only) {
      validateVioWorker(worker, session.trajectory, timeline,
                        options.max_sync_delta_ms);
      std::cout << "Map session GUI validation succeeded" << std::endl;
      return 0;
    }
    return runVioTrajectoryGui(
        session_options, session.trajectory, smoothness,
        session.image_timestamps, worker, timeline, &session.map_points,
        &session.apriltags);
  }

  const std::array<size_t, 2> cameras =
      vioGroupCameras(session.sensor_group);
  PlaybackCache cache(options.cache_dir, session.raw_path,
                      {session.sensor_group});
  cache.prepare();
  if (cache.timestamps()[cameras[0]] != cache.timestamps()[cameras[1]]) {
    throw std::runtime_error(session.sensor_group +
                             " front/back timestamps are not identical");
  }
  const auto& image_timestamps = cache.timestamps()[cameras[0]];
  const std::vector<size_t> timeline =
      buildVioTimeline(session.trajectory, image_timestamps);
  std::cout << "Session: type=x3_mcap side=" << session.sensor_group
            << " poses=" << session.trajectory.size()
            << " map_points=" << session.map_points.size()
            << " frames=" << timeline.size() << std::endl;
  if (options.validate_only) {
    validateVioDecode(cache, session.trajectory, cameras, timeline,
                      options.image_scale, options.frame_cache_size,
                      options.max_sync_delta_ms);
    std::cout << "Map session GUI validation succeeded" << std::endl;
    return 0;
  }
  VioDecodeWorker worker(cache.streamPaths(), cache.timestamps(), cameras,
                         timeline, options.image_scale,
                         options.frame_cache_size, cache.dualFisheyeGroups());
  return runVioTrajectoryGui(
      session_options, session.trajectory, smoothness, image_timestamps,
      worker, timeline, &session.map_points, &session.apriltags);
}

}  // namespace

int alignmentMain(int argc, char** argv) {
  Options options;
  CLI::App app{
      "Visualize an aligned dual map or one Basalt mapper session"};
  app.add_option("--session", options.session_path,
                 "Single-session manifest generated by the X3 pipeline");
  app.add_option("--alignment-dir", options.alignment_dir);
  app.add_option("--mcap", options.mcap_path);
  app.add_option("--sync-json", options.sync_json_path,
                 "Right/target to left/reference time synchronization JSON");
  app.add_option("--cache-dir", options.cache_dir);
  app.add_option("--image-scale", options.image_scale)
      ->check(CLI::Range(0.01, 1.0));
  app.add_option("--frame-cache-size", options.frame_cache_size)
      ->check(CLI::Range(size_t(1), size_t(512)));
  app.add_option("--max-sync-delta-ms", options.max_sync_delta_ms)
      ->check(CLI::PositiveNumber);
  app.add_option("--translation-jump-threshold-m",
                 options.translation_jump_threshold_m)
      ->check(CLI::PositiveNumber);
  app.add_option("--rotation-jump-threshold-deg",
                 options.rotation_jump_threshold_deg)
      ->check(CLI::PositiveNumber);
  app.add_option("--max-dt-factor", options.max_dt_factor)
      ->check(CLI::Range(1.000001, 100.0));
  app.add_option("--video-output", options.video_output_path,
                 "MP4 output path; defaults to <alignment-dir>/map_alignment.mp4");
  app.add_option("--view-tag-ids", options.view_tag_ids,
                 "Two AprilTag IDs used for automatic camera framing")
      ->expected(2);
  app.add_option("--view-fov-deg", options.view_fov_deg,
                 "Initial vertical field of view for the 3D view")
      ->check(CLI::Range(20.0, 120.0));
  app.add_flag("--validate-only", options.validate_only);
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    if (!options.session_path.empty()) {
      if (!options.alignment_dir.empty() || !options.mcap_path.empty()) {
        throw std::runtime_error(
            "--session cannot be combined with --alignment-dir or --mcap");
      }
      return runSessionMode(options);
    }
    if (options.alignment_dir.empty() || options.mcap_path.empty()) {
      throw std::runtime_error(
          "provide --session, or both --alignment-dir and --mcap");
    }
    validateHandSkeleton();
    AlignmentData alignment = loadAlignment(fs::path(options.alignment_dir));
    const basalt::TimeSyncModel sync =
        selectTimeSyncModel(options, alignment);
    std::cout << "Time sync source="
              << (options.sync_json_path.empty() ? "alignment.json"
                                                 : options.sync_json_path)
              << ": " << basalt::timeSyncModelDescription(sync) << std::endl;
    std::vector<std::string> active_groups;
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (alignment.active_groups[group])
        active_groups.push_back(kGroupNames[group]);
    }
    PlaybackCache cache(options.cache_dir, fs::path(options.mcap_path),
                        active_groups);
    cache.prepare();
    const auto reference_timestamps =
        referenceTimestamps(cache.timestamps(), sync, alignment.multi);
    for (size_t group = 0; group < kNumGroups; ++group)
      if (alignment.active_groups[group])
        logFrontExtrinsic(kGroupNames[group], cache.TImuFront(group));
    const std::vector<size_t> timeline =
        buildTimeline(alignment, reference_timestamps);

    std::ostringstream alignment_summary;
    alignment_summary << "Alignment:";
    for (size_t group = 0; group < kNumGroups; ++group) {
      if (alignment.active_groups[group])
        alignment_summary << " " << kGroupNames[group] << "="
                          << groupTrajectory(alignment, group).size()
                          << " poses,";
    }
    alignment_summary << " map=" << alignment.map_points.size() << " points";
    if (alignment.multi) {
      for (size_t group = 0; group < kNumGroups; ++group) {
        if (!alignment.active_groups[group] ||
            group == alignment.reference_group)
          continue;
        const auto& quality =
            alignment.report.at("groups").at(kGroupNames[group]).at("quality");
        const auto feature =
            quality.value("feature_reprojection", nlohmann::json::object())
                .value("combined", nlohmann::json::object());
        const auto errors =
            feature.value("inlier_reprojection", nlohmann::json::object());
        if (alignment.report.value("format", "") ==
            "basalt_multi_map_alignment_v3") {
          alignment_summary
              << ", " << kGroupNames[group]
              << " 2D-3D RMSE=" << errors.value("rmse_px", 0.0)
              << " px, inliers=" << feature.value("inliers", size_t(0));
        } else {
          alignment_summary
              << ", " << kGroupNames[group]
              << " 3D RMSE=" << quality.value("rmse_m", 0.0)
              << " m, inliers=" << quality.value("inliers", size_t(0));
        }
      }
    } else {
      const auto& quality = alignment.report.at("quality");
      alignment_summary << ", 3D RMSE=" << quality.value("rmse_m", 0.0)
                        << " m, 3D inliers="
                        << quality.value("inliers", size_t(0));
      const auto combined_feature_quality =
          quality.value("feature_reprojection", nlohmann::json::object())
              .value("combined", nlohmann::json::object());
      const auto feature_errors = combined_feature_quality.value(
          "inlier_reprojection", nlohmann::json::object());
      if (feature_errors.value("available", false))
        alignment_summary << ", 2D-3D RMSE="
                          << feature_errors.value("rmse_px", 0.0)
                          << " px, 2D-3D inliers="
                          << combined_feature_quality.value("inliers",
                                                            size_t(0));
    }
    alignment_summary << ", timeline=" << timeline.size() << " frames";
    std::cout << alignment_summary.str() << std::endl;
    if (options.validate_only) {
      validateDecode(alignment, cache, reference_timestamps, timeline,
                     options.image_scale, options.frame_cache_size,
                     options.max_sync_delta_ms);
      std::cout << "Validation succeeded" << std::endl;
      return 0;
    }
    return runGui(options, alignment, cache, reference_timestamps, timeline);
  } catch (const std::exception& error) {
    std::cerr << "Map alignment GUI failed: " << error.what() << std::endl;
    return 1;
  }
}


int vioTrajectoryMain(int argc, char** argv) {
  Options options;
  CLI::App app{
      "Visualize one Basalt VIO trajectory with synchronized X3 images and "
      "smoothness diagnostics"};
  app.add_option("--trajectory", options.trajectory_path,
                 "TUM VIO trajectory file")
      ->required();
  app.add_option("--mcap", options.mcap_path)->required();
  app.add_option("--sensor-group", options.sensor_group,
                 "X3 image sensor group: left, head, or right")
      ->required();
  app.add_option("--cache-dir", options.cache_dir);
  app.add_option("--image-scale", options.image_scale)
      ->check(CLI::Range(0.01, 1.0));
  app.add_option("--frame-cache-size", options.frame_cache_size)
      ->check(CLI::Range(size_t(1), size_t(512)));
  app.add_option("--max-image-delta-ms", options.max_sync_delta_ms)
      ->check(CLI::PositiveNumber);
  app.add_option("--translation-jump-threshold-m",
                 options.translation_jump_threshold_m)
      ->check(CLI::PositiveNumber);
  app.add_option("--rotation-jump-threshold-deg",
                 options.rotation_jump_threshold_deg)
      ->check(CLI::PositiveNumber);
  app.add_option("--max-dt-factor", options.max_dt_factor)
      ->check(CLI::Range(1.000001, 100.0));
  app.add_flag("--validate-only", options.validate_only);
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& error) {
    return app.exit(error);
  }

  try {
    std::transform(options.sensor_group.begin(), options.sensor_group.end(),
                   options.sensor_group.begin(), [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    const std::array<size_t, 2> cameras =
        vioGroupCameras(options.sensor_group);
    const basalt::PoseTrajectory trajectory =
        basalt::loadTumTrajectory(options.trajectory_path);
    const basalt::TrajectorySmoothnessSeries smoothness =
        basalt::analyzeTrajectorySmoothness(trajectory, options.max_dt_factor);
    const auto translation_stats = basalt::trajectoryMetricStatistics(
        smoothness.translation_residual_m, smoothness.valid);
    const auto rotation_stats = basalt::trajectoryMetricStatistics(
        smoothness.rotation_residual_deg, smoothness.valid);
    const std::vector<size_t> jumps = smoothnessJumpIndices(
        smoothness, options.translation_jump_threshold_m,
        options.rotation_jump_threshold_deg);

    std::cout << "Trajectory: " << trajectory.size() << " poses, "
              << smoothness.elapsed_s.back() << " s, nominal dt "
              << smoothness.nominal_dt_s << " s, valid samples "
              << translation_stats.count << std::endl;
    std::cout << "Translation residual: P95=" << translation_stats.p95
              << " m P99=" << translation_stats.p99
              << " m max=" << translation_stats.max << " m" << std::endl;
    std::cout << "Rotation residual: P95=" << rotation_stats.p95
              << " deg P99=" << rotation_stats.p99
              << " deg max=" << rotation_stats.max << " deg" << std::endl;
    std::cout << "Jump samples: " << jumps.size() << " at thresholds "
              << options.translation_jump_threshold_m << " m / "
              << options.rotation_jump_threshold_deg << " deg" << std::endl;

    PlaybackCache cache(options.cache_dir, fs::path(options.mcap_path),
                        {options.sensor_group});
    cache.prepare();
    if (cache.timestamps()[cameras[0]] !=
        cache.timestamps()[cameras[1]]) {
      throw std::runtime_error(options.sensor_group +
                               " front/back timestamps are not identical");
    }
    const std::vector<size_t> timeline =
        buildVioTimeline(trajectory, cache.timestamps()[cameras[0]]);
    std::cout << "Selected " << options.sensor_group << " image group: "
              << timeline.size() << " frames in trajectory time range"
              << std::endl;

    if (options.validate_only) {
      validateVioDecode(cache, trajectory, cameras, timeline,
                        options.image_scale, options.frame_cache_size,
                        options.max_sync_delta_ms);
      std::cout << "VIO trajectory GUI validation succeeded" << std::endl;
      return 0;
    }
    VioDecodeWorker worker(cache.streamPaths(), cache.timestamps(), cameras,
                           timeline, options.image_scale,
                           options.frame_cache_size, cache.dualFisheyeGroups());
    return runVioTrajectoryGui(options, trajectory, smoothness,
                               cache.timestamps()[cameras[0]], worker, timeline);
  } catch (const std::exception& error) {
    std::cerr << "VIO trajectory GUI failed: " << error.what() << std::endl;
    return 1;
  }
}

int main(int argc, char** argv) {
#ifdef BASALT_VIO_TRAJECTORY_GUI_ONLY
  return vioTrajectoryMain(argc, argv);
#else
  return alignmentMain(argc, argv);
#endif
}
