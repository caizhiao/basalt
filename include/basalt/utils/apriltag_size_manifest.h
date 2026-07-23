#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt {

class ApriltagDetectionCache;

using ApriltagSizeMap = std::map<int, double>;

struct ApriltagSizeManifestTag {
  int id = -1;
  double size_m = 0.0;
  size_t observation_count = 0;
  size_t frame_camera_count = 0;
};

struct ApriltagSizeManifestPairValidation {
  int small_tag_id = -1;
  int large_tag_id = -1;
  size_t shared_observation_count = 0;
  double expected_perimeter_ratio = 0.0;
  double median_perimeter_ratio = 0.0;
  double relative_ratio_error = 0.0;
  std::string status;
};

struct ApriltagSizeManifest {
  std::string family = "tag36h11";
  std::string source_cache;
  ApriltagSizeMap tag_sizes_m;
  std::vector<ApriltagSizeManifestTag> tags;
  std::map<int, size_t> unmapped_observation_counts;
  std::vector<ApriltagSizeManifestPairValidation> pair_validations;
};

ApriltagSizeMap parseApriltagSizeSpecs(
    const std::vector<std::string>& specs);

std::string defaultApriltagSizeManifestPath(
    const std::string& cache_path);

ApriltagSizeManifest buildApriltagSizeManifest(
    const ApriltagDetectionCache& cache, const ApriltagSizeMap& tag_sizes_m,
    const std::string& source_cache, size_t min_shared_observations = 10,
    double max_relative_ratio_error = 0.25);

void writeApriltagSizeManifest(const std::string& path,
                               const ApriltagSizeManifest& manifest);

ApriltagSizeManifest loadApriltagSizeManifest(const std::string& path);

std::optional<double> apriltagSizeForId(const ApriltagSizeMap& tag_sizes_m,
                                        int tag_id,
                                        double legacy_size_m);

}  // namespace basalt
