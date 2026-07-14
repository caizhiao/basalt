#pragma once

#include <basalt/utils/apriltag.h>
#include <basalt/utils/apriltag_cache_path.h>

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt {

struct ApriltagCacheKey {
  int64_t t_ns = 0;
  int cam_id = 0;

  bool operator==(const ApriltagCacheKey& other) const {
    return t_ns == other.t_ns && cam_id == other.cam_id;
  }
};

struct ApriltagCacheKeyHash {
  size_t operator()(const ApriltagCacheKey& key) const;
};

class ApriltagDetectionCache {
 public:
  using DetectionVector = std::vector<ApriltagDetection>;
  using DetectionMap =
      std::unordered_map<ApriltagCacheKey, DetectionVector, ApriltagCacheKeyHash>;

  void clear();
  void add(int64_t t_ns, int cam_id, const ApriltagDetection& detection);

  const DetectionVector* find(int64_t t_ns, int cam_id) const;

  size_t observationCount() const { return observation_count; }
  size_t frameCameraCount() const { return detections_by_frame_cam.size(); }
  const DetectionMap& frameCameraDetections() const {
    return detections_by_frame_cam;
  }
  bool empty() const { return observation_count == 0; }
  bool hasProcessedTimestampNs() const { return has_processed_t_ns; }
  int64_t processedTimestampNs() const { return processed_t_ns; }
  void setProcessedTimestampNs(int64_t t_ns);
  bool maxDetectionTimestampNs(int64_t& t_ns) const;
  void setMetadata(const std::map<std::string, std::string>& value) {
    metadata_ = value;
  }
  const std::map<std::string, std::string>& metadata() const {
    return metadata_;
  }

  void loadCsv(const std::string& path);
  void writeCsv(const std::string& path) const;

 private:
  DetectionMap detections_by_frame_cam;
  size_t observation_count = 0;
  bool has_processed_t_ns = false;
  int64_t processed_t_ns = std::numeric_limits<int64_t>::min();
  std::map<std::string, std::string> metadata_;
};

}  // namespace basalt
