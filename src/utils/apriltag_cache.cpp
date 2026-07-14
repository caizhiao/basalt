#include <basalt/utils/apriltag_cache.h>

#include <basalt/utils/filesystem.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace basalt {

namespace {

constexpr const char* kHeader = "# basalt_apriltag_cache_v1";
constexpr const char* kProcessedPrefix = "# processed_t_ns=";
constexpr const char* kMetadataPrefix = "# meta.";

std::string normalizedRatio(double ratio) {
  std::ostringstream os;
  os << std::setprecision(12) << ratio;
  std::string value = os.str();
  std::replace(value.begin(), value.end(), '.', 'p');
  std::replace(value.begin(), value.end(), '-', 'm');
  return value;
}

fs::path resolveMcapPath(const fs::path& input) {
  if (fs::is_regular_file(input)) return input;
  if (!fs::is_directory(input)) return input;
  std::vector<fs::path> matches;
  for (const auto& entry : fs::recursive_directory_iterator(input)) {
    if (fs::is_regular_file(entry.status()) &&
        entry.path().extension() == ".mcap") {
      matches.emplace_back(entry.path());
    }
  }
  std::sort(matches.begin(), matches.end());
  if (matches.size() != 1) {
    throw std::runtime_error("Expected exactly one .mcap file under " +
                             input.string() + ", found " +
                             std::to_string(matches.size()));
  }
  return matches.front();
}

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream ss(line);
  std::string field;
  while (std::getline(ss, field, ',')) fields.emplace_back(field);
  return fields;
}

}  // namespace

std::string defaultApriltagCachePath(
    const ApriltagCacheDatasetOptions& options) {
  const fs::path input(options.dataset_path);
  if (options.dataset_type != "x3_mcap") {
    return (input / "apriltag_detections.csv").string();
  }
  if (options.x3_mcap_camera_order.size() != 2 ||
      options.x3_mcap_sensor_group.empty() || options.x3_downsample < 1) {
    throw std::runtime_error(
        "Incomplete X3 MCAP options for AprilTag cache path");
  }
  const fs::path mcap = resolveMcapPath(input);
  const std::string filename =
      mcap.stem().string() + ".apriltag_detections.x3_mcap." +
      options.x3_mcap_sensor_group + "." +
      options.x3_mcap_camera_order[0] + "-" +
      options.x3_mcap_camera_order[1] + ".r" +
      normalizedRatio(options.x3_mcap_resize_ratio) + ".d" +
      std::to_string(options.x3_downsample) + ".csv";
  return (mcap.parent_path() / filename).string();
}

std::map<std::string, std::string> apriltagCacheMetadata(
    const ApriltagCacheDatasetOptions& options) {
  std::map<std::string, std::string> result;
  result["dataset_type"] = options.dataset_type;
  if (options.dataset_type == "x3_mcap") {
    result["x3_mcap_sensor_group"] = options.x3_mcap_sensor_group;
    if (options.x3_mcap_camera_order.size() == 2) {
      result["x3_mcap_camera_order"] = options.x3_mcap_camera_order[0] + "," +
                                       options.x3_mcap_camera_order[1];
    }
    result["x3_mcap_resize_ratio"] =
        normalizedRatio(options.x3_mcap_resize_ratio);
    result["x3_downsample"] = std::to_string(options.x3_downsample);
  }
  return result;
}

size_t ApriltagCacheKeyHash::operator()(const ApriltagCacheKey& key) const {
  const size_t h0 = std::hash<int64_t>{}(key.t_ns);
  const size_t h1 = std::hash<int>{}(key.cam_id);
  return h0 ^ (h1 + 0x9e3779b97f4a7c15ULL + (h0 << 6) + (h0 >> 2));
}

void ApriltagDetectionCache::clear() {
  detections_by_frame_cam.clear();
  observation_count = 0;
  has_processed_t_ns = false;
  processed_t_ns = std::numeric_limits<int64_t>::min();
  metadata_.clear();
}

void ApriltagDetectionCache::add(int64_t t_ns, int cam_id,
                                 const ApriltagDetection& detection) {
  ApriltagCacheKey key;
  key.t_ns = t_ns;
  key.cam_id = cam_id;
  detections_by_frame_cam[key].emplace_back(detection);
  observation_count++;
}

const ApriltagDetectionCache::DetectionVector* ApriltagDetectionCache::find(
    int64_t t_ns, int cam_id) const {
  ApriltagCacheKey key;
  key.t_ns = t_ns;
  key.cam_id = cam_id;
  const auto it = detections_by_frame_cam.find(key);
  return it == detections_by_frame_cam.end() ? nullptr : &it->second;
}

void ApriltagDetectionCache::setProcessedTimestampNs(int64_t t_ns) {
  if (!has_processed_t_ns || t_ns > processed_t_ns) {
    processed_t_ns = t_ns;
    has_processed_t_ns = true;
  }
}

bool ApriltagDetectionCache::maxDetectionTimestampNs(int64_t& t_ns) const {
  if (detections_by_frame_cam.empty()) return false;
  t_ns = std::numeric_limits<int64_t>::min();
  for (const auto& kv : detections_by_frame_cam) {
    t_ns = std::max(t_ns, kv.first.t_ns);
  }
  return true;
}

void ApriltagDetectionCache::loadCsv(const std::string& path) {
  clear();

  std::ifstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("Unable to open AprilTag cache: " + path);
  }

  std::string line;
  bool saw_header = false;
  size_t line_no = 0;
  while (std::getline(f, line)) {
    line_no++;
    if (line.empty()) continue;
    if (line[0] == '#') {
      if (line == kHeader) saw_header = true;
      if (line.rfind(kProcessedPrefix, 0) == 0) {
        setProcessedTimestampNs(std::stoll(line.substr(std::strlen(kProcessedPrefix))));
      }
      if (line.rfind(kMetadataPrefix, 0) == 0) {
        const size_t equals = line.find('=', std::strlen(kMetadataPrefix));
        if (equals != std::string::npos) {
          metadata_[line.substr(std::strlen(kMetadataPrefix),
                                equals - std::strlen(kMetadataPrefix))] =
              line.substr(equals + 1);
        }
      }
      continue;
    }

    const std::vector<std::string> fields = splitCsvLine(line);
    if (fields.size() != 12) {
      throw std::runtime_error("Malformed AprilTag cache line " +
                               std::to_string(line_no) + " in " + path +
                               ": expected 12 fields");
    }

    ApriltagDetection detection;
    const int64_t t_ns = std::stoll(fields[0]);
    const int cam_id = std::stoi(fields[1]);
    detection.id = std::stoi(fields[2]);
    for (int i = 0; i < 4; i++) {
      detection.corners[i] =
          Eigen::Vector2d(std::stod(fields[3 + 2 * i]),
                          std::stod(fields[4 + 2 * i]));
    }
    detection.observed_perimeter = std::stod(fields[11]);
    add(t_ns, cam_id, detection);
  }

  if (!saw_header) {
    throw std::runtime_error("AprilTag cache missing header '" +
                             std::string(kHeader) + "': " + path);
  }
}

void ApriltagDetectionCache::writeCsv(const std::string& path) const {
  const fs::path output_path(path);
  const fs::path parent = output_path.parent_path();
  if (!parent.empty()) fs::create_directories(parent);

  std::vector<ApriltagCacheKey> keys;
  keys.reserve(detections_by_frame_cam.size());
  for (const auto& kv : detections_by_frame_cam) keys.emplace_back(kv.first);
  std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
    if (a.t_ns != b.t_ns) return a.t_ns < b.t_ns;
    return a.cam_id < b.cam_id;
  });

  std::ofstream os(path);
  if (!os.is_open()) {
    throw std::runtime_error("Unable to write AprilTag cache: " + path);
  }

  os << kHeader << '\n';
  if (has_processed_t_ns) os << kProcessedPrefix << processed_t_ns << '\n';
  for (const auto& item : metadata_) {
    os << kMetadataPrefix << item.first << '=' << item.second << '\n';
  }
  os << "# t_ns,cam_id,tag_id,c0_x,c0_y,c1_x,c1_y,c2_x,c2_y,c3_x,c3_y,"
        "observed_perimeter\n";
  os << std::setprecision(17);
  for (const ApriltagCacheKey& key : keys) {
    const auto it = detections_by_frame_cam.find(key);
    if (it == detections_by_frame_cam.end()) continue;
    std::vector<ApriltagDetection> detections = it->second;
    std::sort(detections.begin(), detections.end(),
              [](const auto& a, const auto& b) { return a.id < b.id; });
    for (const ApriltagDetection& detection : detections) {
      os << key.t_ns << ',' << key.cam_id << ',' << detection.id;
      for (const Eigen::Vector2d& corner : detection.corners) {
        os << ',' << corner.x() << ',' << corner.y();
      }
      os << ',' << detection.observed_perimeter << '\n';
    }
  }
}

}  // namespace basalt
