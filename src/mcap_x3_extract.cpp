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

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Options {
  std::string input_path;
  std::string output_path;
  bool overwrite = false;
  size_t max_frames_per_topic = 0;
  int jpeg_quality = 95;
};

struct HeaderStamp {
  int32_t sec = 0;
  uint32_t nanosec = 0;
  std::string frame_id;
};

struct ImuMsg {
  HeaderStamp header;
  std::array<double, 3> angular_velocity{};
  std::array<double, 3> linear_acceleration{};
};

struct CompressedImageMsg {
  HeaderStamp header;
  std::string format;
  std::vector<uint8_t> data;
};

struct ImuTrack {
  std::string topic;
  std::string dir_name;
  fs::path csv_path;
  std::ofstream csv;
  uint64_t last_timestamp_ns = 0;
  bool has_last_timestamp = false;
  size_t written = 0;
  size_t dropped_non_increasing = 0;
};

struct H264Track {
  std::string topic;
  std::string dir_name;
  fs::path stream_path;
  fs::path cam_dir;
  fs::path data_dir;
  std::ofstream stream;
  std::vector<uint64_t> timestamps_ns;
  std::string frame_id;
  std::string format;
  size_t payloads_written = 0;
  size_t payloads_skipped_by_limit = 0;
  size_t frames_written = 0;
  size_t extra_decoded_frames = 0;
};

struct ExportStats {
  size_t total_messages = 0;
  size_t ignored_messages = 0;
  std::map<std::string, size_t> ignored_by_topic;
  std::vector<std::string> warnings;
};

class CdrReader {
 public:
  CdrReader(const uint8_t* data, size_t size) : data_(data), size_(size) {
    if (size_ < 4) throw std::runtime_error("CDR payload is shorter than encapsulation header");

    // ROS 2 CDR payloads in this dataset use little-endian CDR encapsulation.
    if (!(data_[0] == 0 && (data_[1] == 1 || data_[1] == 3))) {
      std::ostringstream os;
      os << "Unsupported CDR encapsulation bytes 0x" << std::hex
         << static_cast<int>(data_[0]) << " 0x" << static_cast<int>(data_[1])
         << "; only little-endian CDR is supported";
      throw std::runtime_error(os.str());
    }
    offset_ = 4;
    base_ = 4;
  }

  int32_t readInt32() { return static_cast<int32_t>(readUint32()); }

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
    const uint32_t size = readUint32();
    require(size);
    std::string s(reinterpret_cast<const char*>(data_ + offset_),
                  reinterpret_cast<const char*>(data_ + offset_ + size));
    offset_ += size;
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
  }

  std::vector<uint8_t> readUint8Array() {
    const uint32_t size = readUint32();
    require(size);
    std::vector<uint8_t> result(data_ + offset_, data_ + offset_ + size);
    offset_ += size;
    return result;
  }

 private:
  void align(size_t alignment) {
    const size_t relative = offset_ - base_;
    const size_t padding = (alignment - (relative % alignment)) % alignment;
    offset_ += padding;
    if (offset_ > size_) throw std::runtime_error("CDR alignment moved past end of payload");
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

std::string sanitizeName(const std::string& topic) {
  std::string result;
  result.reserve(topic.size());
  for (const char c : topic) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9')) {
      result.push_back(c);
    } else if (!result.empty() && result.back() != '_') {
      result.push_back('_');
    }
  }
  while (!result.empty() && result.front() == '_') result.erase(result.begin());
  while (!result.empty() && result.back() == '_') result.pop_back();
  return result.empty() ? "topic" : result;
}

std::string imuDirName(const std::string& topic) {
  if (topic == "/left_glove/imu_data") return "imu_left";
  if (topic == "/right_glove/imu_data") return "imu_right";
  return "imu_" + sanitizeName(topic);
}

std::string cameraDirName(const std::string& topic) {
  if (topic == "/left_glove/camera_back/h264") return "cam_left_back";
  if (topic == "/left_glove/camera_front/h264") return "cam_left_front";
  if (topic == "/right_glove/camera_back/h264") return "cam_right_back";
  if (topic == "/right_glove/camera_front/h264") return "cam_right_front";
  return "cam_" + sanitizeName(topic);
}

std::string frameFileName(size_t index) {
  std::ostringstream os;
  os << std::setw(10) << std::setfill('0') << index << ".jpg";
  return os.str();
}

uint64_t timestampFromHeaderOrLogTime(const HeaderStamp& header, uint64_t log_time_ns) {
  if (header.sec > 0 && header.nanosec < 1000000000u) {
    return uint64_t(header.sec) * 1000000000ull + uint64_t(header.nanosec);
  }
  return log_time_ns;
}

HeaderStamp readHeader(CdrReader& reader) {
  HeaderStamp header;
  header.sec = reader.readInt32();
  header.nanosec = reader.readUint32();
  header.frame_id = reader.readString();
  return header;
}

ImuMsg parseImuMessage(const mcap::Message& message) {
  CdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                   static_cast<size_t>(message.dataSize));
  ImuMsg msg;
  msg.header = readHeader(reader);

  for (int i = 0; i < 4; ++i) (void)reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();
  for (double& v : msg.angular_velocity) v = reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();
  for (double& v : msg.linear_acceleration) v = reader.readFloat64();
  for (int i = 0; i < 9; ++i) (void)reader.readFloat64();

  return msg;
}

CompressedImageMsg parseCompressedImageMessage(const mcap::Message& message) {
  CdrReader reader(reinterpret_cast<const uint8_t*>(message.data),
                   static_cast<size_t>(message.dataSize));
  CompressedImageMsg msg;
  msg.header = readHeader(reader);
  msg.format = reader.readString();
  msg.data = reader.readUint8Array();
  return msg;
}

bool isSupportedSchema(const mcap::MessageView& view, const std::string& schema_name) {
  return view.schema && view.schema->encoding == "ros2msg" &&
         view.channel->messageEncoding == "cdr" && view.schema->name == schema_name;
}

ImuTrack& getImuTrack(std::map<std::string, std::unique_ptr<ImuTrack>>& tracks,
                      const fs::path& output_dir, const std::string& topic) {
  auto it = tracks.find(topic);
  if (it != tracks.end()) return *it->second;

  auto track = std::make_unique<ImuTrack>();
  track->topic = topic;
  track->dir_name = imuDirName(topic);
  const fs::path imu_dir = output_dir / track->dir_name;
  fs::create_directories(imu_dir);
  track->csv_path = imu_dir / "data.csv";
  track->csv.open(track->csv_path);
  if (!track->csv.is_open()) {
    throw std::runtime_error("Unable to write " + track->csv_path.string());
  }
  track->csv << "#timestamp [ns],gyro_x [rad/s],gyro_y [rad/s],gyro_z [rad/s],"
                "accel_x [m/s^2],accel_y [m/s^2],accel_z [m/s^2]\n";
  auto [inserted_it, inserted] = tracks.emplace(topic, std::move(track));
  (void)inserted;
  return *inserted_it->second;
}

H264Track& getH264Track(std::map<std::string, std::unique_ptr<H264Track>>& tracks,
                        const fs::path& output_dir, const std::string& topic) {
  auto it = tracks.find(topic);
  if (it != tracks.end()) return *it->second;

  auto track = std::make_unique<H264Track>();
  track->topic = topic;
  track->dir_name = cameraDirName(topic);
  track->cam_dir = output_dir / track->dir_name;
  track->data_dir = track->cam_dir / "data";
  fs::create_directories(track->data_dir);
  const fs::path stream_dir = output_dir / "_streams";
  fs::create_directories(stream_dir);
  track->stream_path = stream_dir / (track->dir_name + ".h264");
  track->stream.open(track->stream_path, std::ios::binary);
  if (!track->stream.is_open()) {
    throw std::runtime_error("Unable to write " + track->stream_path.string());
  }
  auto [inserted_it, inserted] = tracks.emplace(topic, std::move(track));
  (void)inserted;
  return *inserted_it->second;
}

void writeImuMessage(ImuTrack& track, const ImuMsg& msg, uint64_t timestamp_ns) {
  if (track.has_last_timestamp && timestamp_ns <= track.last_timestamp_ns) {
    ++track.dropped_non_increasing;
    return;
  }
  track.has_last_timestamp = true;
  track.last_timestamp_ns = timestamp_ns;

  track.csv << timestamp_ns << ',' << std::setprecision(17)
            << msg.angular_velocity[0] << ',' << msg.angular_velocity[1] << ','
            << msg.angular_velocity[2] << ',' << msg.linear_acceleration[0] << ','
            << msg.linear_acceleration[1] << ',' << msg.linear_acceleration[2]
            << '\n';
  ++track.written;
}

void appendCompressedImage(H264Track& track, const CompressedImageMsg& msg,
                           uint64_t timestamp_ns, size_t max_frames_per_topic,
                           ExportStats& stats) {
  if (track.format.empty()) track.format = msg.format;
  if (track.frame_id.empty()) track.frame_id = msg.header.frame_id;

  if (msg.format != "h264") {
    ++stats.ignored_messages;
    stats.warnings.emplace_back("Ignoring non-H264 compressed image on " + track.topic +
                                " with format '" + msg.format + "'");
    return;
  }

  if (max_frames_per_topic > 0 && track.timestamps_ns.size() >= max_frames_per_topic) {
    ++track.payloads_skipped_by_limit;
    return;
  }

  if (!msg.data.empty()) {
    track.stream.write(reinterpret_cast<const char*>(msg.data.data()),
                       static_cast<std::streamsize>(msg.data.size()));
    if (!track.stream.good()) {
      throw std::runtime_error("Failed while writing " + track.stream_path.string());
    }
  }
  track.timestamps_ns.emplace_back(timestamp_ns);
  ++track.payloads_written;
}

void decodeH264Streams(std::map<std::string, std::unique_ptr<H264Track>>& tracks,
                       int jpeg_quality, ExportStats& stats) {
  const std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality};

  for (auto& [topic, track_ptr] : tracks) {
    H264Track& track = *track_ptr;
    track.stream.close();

    cv::VideoCapture cap(track.stream_path.string(), cv::CAP_ANY);
    if (!cap.isOpened()) {
      throw std::runtime_error(
          "OpenCV cannot open H264 stream " + track.stream_path.string() +
          ". Check that this OpenCV build has an FFmpeg or GStreamer H264 backend.");
    }

    std::ofstream data_csv(track.cam_dir / "data.csv");
    if (!data_csv.is_open()) {
      throw std::runtime_error("Unable to write " + (track.cam_dir / "data.csv").string());
    }
    data_csv << "#timestamp [ns],filename\n";

    cv::Mat frame;
    size_t decoded_index = 0;
    while (cap.read(frame)) {
      if (frame.empty()) continue;
      if (decoded_index >= track.timestamps_ns.size()) {
        ++track.extra_decoded_frames;
        ++decoded_index;
        continue;
      }

      const std::string filename = frameFileName(decoded_index);
      const fs::path image_path = track.data_dir / filename;
      if (!cv::imwrite(image_path.string(), frame, jpeg_params)) {
        throw std::runtime_error("Failed to write JPEG " + image_path.string());
      }
      data_csv << track.timestamps_ns[decoded_index] << ',' << filename << '\n';
      ++track.frames_written;
      ++decoded_index;
    }

    if (track.frames_written != track.timestamps_ns.size()) {
      std::ostringstream os;
      os << topic << ": decoded " << track.frames_written << " frames for "
         << track.timestamps_ns.size() << " H264 payloads";
      stats.warnings.emplace_back(os.str());
    }
    if (track.extra_decoded_frames > 0) {
      std::ostringstream os;
      os << topic << ": decoded " << track.extra_decoded_frames
         << " extra frames without matching MCAP timestamps";
      stats.warnings.emplace_back(os.str());
    }
  }
}

void writeManifest(const fs::path& output_dir, const Options& options,
                   const std::map<std::string, std::unique_ptr<ImuTrack>>& imu_tracks,
                   const std::map<std::string, std::unique_ptr<H264Track>>& h264_tracks,
                   const ExportStats& stats) {
  const fs::path path = output_dir / "manifest.json";
  std::ofstream os(path);
  if (!os.is_open()) throw std::runtime_error("Unable to write " + path.string());

  os << "{\n";
  os << "  \"input\": \"" << jsonEscape(options.input_path) << "\",\n";
  os << "  \"total_messages\": " << stats.total_messages << ",\n";
  os << "  \"ignored_messages\": " << stats.ignored_messages << ",\n";

  os << "  \"imu_tracks\": [\n";
  bool first = true;
  for (const auto& [topic, track_ptr] : imu_tracks) {
    const ImuTrack& track = *track_ptr;
    if (!first) os << ",\n";
    first = false;
    os << "    {\"topic\": \"" << jsonEscape(topic) << "\", \"directory\": \""
       << jsonEscape(track.dir_name) << "\", \"written\": " << track.written
       << ", \"dropped_non_increasing\": " << track.dropped_non_increasing << "}";
  }
  os << "\n  ],\n";

  os << "  \"h264_tracks\": [\n";
  first = true;
  for (const auto& [topic, track_ptr] : h264_tracks) {
    const H264Track& track = *track_ptr;
    if (!first) os << ",\n";
    first = false;
    os << "    {\"topic\": \"" << jsonEscape(topic) << "\", \"directory\": \""
       << jsonEscape(track.dir_name) << "\", \"frame_id\": \""
       << jsonEscape(track.frame_id) << "\", \"payloads_written\": "
       << track.payloads_written << ", \"payloads_skipped_by_limit\": "
       << track.payloads_skipped_by_limit << ", \"frames_written\": "
       << track.frames_written << "}";
  }
  os << "\n  ],\n";

  os << "  \"warnings\": [\n";
  for (size_t i = 0; i < stats.warnings.size(); ++i) {
    os << "    \"" << jsonEscape(stats.warnings[i]) << "\"";
    if (i + 1 < stats.warnings.size()) os << ',';
    os << '\n';
  }
  os << "  ]\n";
  os << "}\n";
}

void prepareOutputDirectory(const fs::path& output_dir, bool overwrite) {
  const fs::path absolute_output = fs::absolute(output_dir);
  if (absolute_output == absolute_output.root_path()) {
    throw std::runtime_error("Refusing to use filesystem root as output path");
  }

  if (fs::exists(output_dir)) {
    if (!overwrite) {
      throw std::runtime_error("Output path already exists: " + output_dir.string() +
                               ". Use --overwrite to replace it.");
    }
    fs::remove_all(output_dir);
  }
  fs::create_directories(output_dir);
}

void validateOptions(const Options& options) {
  if (options.input_path.empty()) throw std::runtime_error("--input is required");
  if (options.output_path.empty()) throw std::runtime_error("--output is required");
  if (!fs::is_regular_file(options.input_path)) {
    throw std::runtime_error("Input MCAP file does not exist: " + options.input_path);
  }
  if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
    throw std::runtime_error("--jpeg-quality must be in [1, 100]");
  }
}

int run(const Options& options) {
  validateOptions(options);

  const fs::path output_dir(options.output_path);
  prepareOutputDirectory(output_dir, options.overwrite);

  mcap::McapReader reader;
  const auto open_status = reader.open(options.input_path);
  if (!open_status.ok()) {
    throw std::runtime_error("Failed to open MCAP: " + open_status.message);
  }

  std::map<std::string, std::unique_ptr<ImuTrack>> imu_tracks;
  std::map<std::string, std::unique_ptr<H264Track>> h264_tracks;
  ExportStats stats;

  auto on_problem = [&](const mcap::Status& status) {
    stats.warnings.emplace_back("MCAP reader problem: " + status.message);
  };

  for (const auto& view : reader.readMessages(on_problem)) {
    ++stats.total_messages;

    if (!view.schema) {
      ++stats.ignored_messages;
      ++stats.ignored_by_topic[view.channel->topic];
      continue;
    }

    const std::string& topic = view.channel->topic;
    try {
      if (isSupportedSchema(view, "sensor_msgs/msg/Imu")) {
        ImuMsg msg = parseImuMessage(view.message);
        const uint64_t t_ns = timestampFromHeaderOrLogTime(msg.header, view.message.logTime);
        ImuTrack& track = getImuTrack(imu_tracks, output_dir, topic);
        writeImuMessage(track, msg, t_ns);
      } else if (isSupportedSchema(view, "sensor_msgs/msg/CompressedImage")) {
        CompressedImageMsg msg = parseCompressedImageMessage(view.message);
        const uint64_t t_ns = timestampFromHeaderOrLogTime(msg.header, view.message.logTime);
        H264Track& track = getH264Track(h264_tracks, output_dir, topic);
        appendCompressedImage(track, msg, t_ns, options.max_frames_per_topic, stats);
      } else {
        ++stats.ignored_messages;
        ++stats.ignored_by_topic[topic];
      }
    } catch (const std::exception& e) {
      std::ostringstream os;
      os << "Failed to parse message on " << topic << " at log_time "
         << view.message.logTime << ": " << e.what();
      throw std::runtime_error(os.str());
    }
  }

  reader.close();

  decodeH264Streams(h264_tracks, options.jpeg_quality, stats);
  writeManifest(output_dir, options, imu_tracks, h264_tracks, stats);

  std::cout << "Read " << stats.total_messages << " MCAP messages" << std::endl;
  for (const auto& [topic, track_ptr] : imu_tracks) {
    const ImuTrack& track = *track_ptr;
    std::cout << topic << ": wrote " << track.written << " IMU samples to "
              << track.csv_path << std::endl;
  }
  for (const auto& [topic, track_ptr] : h264_tracks) {
    const H264Track& track = *track_ptr;
    std::cout << topic << ": wrote " << track.frames_written << " JPEG frames to "
              << track.data_dir << std::endl;
  }
  for (const std::string& warning : stats.warnings) {
    std::cout << "warning: " << warning << std::endl;
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;

  CLI::App app{"Export Insta360 X3 ROS2 MCAP data to sequential JPG images and IMU CSV files."};
  app.add_option("--input", options.input_path, "Input MCAP file")->required();
  app.add_option("--output", options.output_path, "Output directory")->required();
  app.add_flag("--overwrite", options.overwrite, "Replace output directory if it already exists");
  app.add_option("--max-frames-per-topic", options.max_frames_per_topic,
                 "Maximum H264 payloads to export per image topic; 0 exports all");
  app.add_option("--jpeg-quality", options.jpeg_quality, "JPEG quality in [1, 100]");

  try {
    app.parse(argc, argv);
    return run(options);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  } catch (const std::exception& e) {
    std::cerr << "basalt_mcap_x3_extract: " << e.what() << std::endl;
    return 1;
  }
}
