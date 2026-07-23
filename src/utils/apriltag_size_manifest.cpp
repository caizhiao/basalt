#include <basalt/utils/apriltag_size_manifest.h>

#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/filesystem.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace basalt {
namespace {

constexpr const char* kManifestFormat = "basalt_apriltag_size_manifest_v1";

double median(std::vector<double> values) {
  if (values.empty()) {
    throw std::runtime_error("Cannot compute median of an empty vector");
  }
  const size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  const double upper = values[middle];
  if (values.size() % 2 != 0) return upper;
  std::nth_element(values.begin(), values.begin() + middle - 1,
                   values.begin() + middle);
  return 0.5 * (values[middle - 1] + upper);
}

void validateTagSize(int id, double size_m, const std::string& context) {
  if (id < 0) {
    throw std::runtime_error(context + ": tag ID must be non-negative");
  }
  if (!std::isfinite(size_m) || !(size_m > 0.0)) {
    throw std::runtime_error(context +
                             ": tag size must be finite and positive");
  }
}

}  // namespace

ApriltagSizeMap parseApriltagSizeSpecs(
    const std::vector<std::string>& specs) {
  ApriltagSizeMap result;
  for (const std::string& spec : specs) {
    const size_t colon = spec.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size() ||
        spec.find(':', colon + 1) != std::string::npos) {
      throw std::runtime_error(
          "Invalid --tag-size '" + spec + "'; expected ID:METERS");
    }
    size_t id_end = 0;
    size_t size_end = 0;
    const int id = std::stoi(spec.substr(0, colon), &id_end);
    const double size_m = std::stod(spec.substr(colon + 1), &size_end);
    if (id_end != colon || size_end != spec.size() - colon - 1) {
      throw std::runtime_error(
          "Invalid --tag-size '" + spec + "'; expected ID:METERS");
    }
    validateTagSize(id, size_m, "Invalid --tag-size '" + spec + "'");
    if (!result.emplace(id, size_m).second) {
      throw std::runtime_error("Duplicate --tag-size ID " +
                               std::to_string(id));
    }
  }
  return result;
}

std::string defaultApriltagSizeManifestPath(const std::string& cache_path) {
  fs::path result(cache_path);
  result.replace_extension(".tag_sizes.json");
  return result.string();
}

ApriltagSizeManifest buildApriltagSizeManifest(
    const ApriltagDetectionCache& cache, const ApriltagSizeMap& tag_sizes_m,
    const std::string& source_cache, size_t min_shared_observations,
    double max_relative_ratio_error) {
  if (tag_sizes_m.empty()) {
    throw std::runtime_error("AprilTag size manifest requires at least one tag");
  }
  if (!std::isfinite(max_relative_ratio_error) ||
      max_relative_ratio_error < 0.0) {
    throw std::runtime_error(
        "AprilTag size ratio tolerance must be finite and non-negative");
  }
  for (const auto& [id, size_m] : tag_sizes_m) {
    validateTagSize(id, size_m, "Invalid AprilTag size mapping");
  }

  using FrameKey = std::pair<int64_t, int>;
  std::map<FrameKey, std::map<int, double>> perimeter_by_frame;
  std::map<int, size_t> observation_counts;
  std::map<int, std::set<FrameKey>> frames_by_tag;
  for (const auto& [key, detections] : cache.frameCameraDetections()) {
    const FrameKey frame{key.t_ns, key.cam_id};
    for (const ApriltagDetection& detection : detections) {
      ++observation_counts[detection.id];
      frames_by_tag[detection.id].insert(frame);
      if (std::isfinite(detection.observed_perimeter) &&
          detection.observed_perimeter > 0.0) {
        perimeter_by_frame[frame][detection.id] =
            detection.observed_perimeter;
      }
    }
  }

  ApriltagSizeManifest manifest;
  manifest.source_cache = source_cache;
  manifest.tag_sizes_m = tag_sizes_m;
  for (const auto& [id, size_m] : tag_sizes_m) {
    ApriltagSizeManifestTag tag;
    tag.id = id;
    tag.size_m = size_m;
    tag.observation_count = observation_counts[id];
    tag.frame_camera_count = frames_by_tag[id].size();
    manifest.tags.emplace_back(tag);
  }
  for (const auto& [id, count] : observation_counts) {
    if (tag_sizes_m.count(id) == 0) {
      manifest.unmapped_observation_counts[id] = count;
    }
  }

  for (auto first_it = tag_sizes_m.begin(); first_it != tag_sizes_m.end();
       ++first_it) {
    for (auto second_it = std::next(first_it);
         second_it != tag_sizes_m.end(); ++second_it) {
      int small_id = first_it->first;
      int large_id = second_it->first;
      double small_size = first_it->second;
      double large_size = second_it->second;
      if (small_size > large_size) {
        std::swap(small_id, large_id);
        std::swap(small_size, large_size);
      }

      std::vector<double> ratios;
      for (const auto& [unused_frame, perimeters] : perimeter_by_frame) {
        (void)unused_frame;
        const auto small_perimeter = perimeters.find(small_id);
        const auto large_perimeter = perimeters.find(large_id);
        if (small_perimeter == perimeters.end() ||
            large_perimeter == perimeters.end()) {
          continue;
        }
        ratios.emplace_back(large_perimeter->second /
                            small_perimeter->second);
      }

      ApriltagSizeManifestPairValidation validation;
      validation.small_tag_id = small_id;
      validation.large_tag_id = large_id;
      validation.shared_observation_count = ratios.size();
      validation.expected_perimeter_ratio = large_size / small_size;
      if (ratios.size() < min_shared_observations) {
        validation.status = "insufficient_samples";
      } else {
        validation.median_perimeter_ratio = median(std::move(ratios));
        validation.relative_ratio_error =
            std::abs(validation.median_perimeter_ratio /
                         validation.expected_perimeter_ratio -
                     1.0);
        validation.status =
            validation.relative_ratio_error <= max_relative_ratio_error
                ? "passed"
                : "failed";
      }
      manifest.pair_validations.emplace_back(validation);
    }
  }

  for (const auto& validation : manifest.pair_validations) {
    if (validation.status == "failed") {
      std::ostringstream os;
      os << "AprilTag size validation failed for IDs "
         << validation.small_tag_id << " and " << validation.large_tag_id
         << ": expected perimeter ratio "
         << validation.expected_perimeter_ratio << ", observed median "
         << validation.median_perimeter_ratio << " (relative error "
         << validation.relative_ratio_error << ")";
      throw std::runtime_error(os.str());
    }
  }
  return manifest;
}

void writeApriltagSizeManifest(const std::string& path,
                               const ApriltagSizeManifest& manifest) {
  nlohmann::json tags = nlohmann::json::array();
  for (const auto& tag : manifest.tags) {
    tags.push_back({{"id", tag.id},
                    {"size_m", tag.size_m},
                    {"observation_count", tag.observation_count},
                    {"frame_camera_count", tag.frame_camera_count}});
  }
  nlohmann::json unmapped = nlohmann::json::array();
  for (const auto& [id, count] : manifest.unmapped_observation_counts) {
    unmapped.push_back({{"id", id}, {"observation_count", count}});
  }
  nlohmann::json validations = nlohmann::json::array();
  for (const auto& validation : manifest.pair_validations) {
    validations.push_back(
        {{"small_tag_id", validation.small_tag_id},
         {"large_tag_id", validation.large_tag_id},
         {"shared_observation_count", validation.shared_observation_count},
         {"expected_perimeter_ratio", validation.expected_perimeter_ratio},
         {"median_perimeter_ratio", validation.median_perimeter_ratio},
         {"relative_ratio_error", validation.relative_ratio_error},
         {"status", validation.status}});
  }
  const nlohmann::json document = {
      {"format", kManifestFormat},
      {"family", manifest.family},
      {"source_cache", manifest.source_cache},
      {"tags", std::move(tags)},
      {"unmapped_detections", std::move(unmapped)},
      {"validation",
       {{"method", "same_frame_observed_perimeter_ratio"},
        {"pairs", std::move(validations)}}}};

  const fs::path output(path);
  const fs::path parent = output.parent_path();
  if (!parent.empty()) fs::create_directories(parent);
  const std::string temporary = path + ".tmp";
  {
    std::ofstream os(temporary);
    if (!os.is_open()) {
      throw std::runtime_error("Unable to write AprilTag size manifest: " +
                               temporary);
    }
    os << document.dump(2) << '\n';
    if (!os.good()) {
      throw std::runtime_error("Failed while writing AprilTag size manifest: " +
                               temporary);
    }
  }
  if (std::rename(temporary.c_str(), path.c_str()) != 0) {
    std::remove(temporary.c_str());
    throw std::runtime_error("Unable to replace AprilTag size manifest: " +
                             path);
  }
}

ApriltagSizeManifest loadApriltagSizeManifest(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("Unable to open AprilTag size manifest: " + path);
  }
  nlohmann::json document;
  input >> document;
  if (!document.is_object() ||
      document.value("format", std::string()) != kManifestFormat) {
    throw std::runtime_error("Unsupported AprilTag size manifest: " + path);
  }
  const auto tags_it = document.find("tags");
  if (tags_it == document.end() || !tags_it->is_array() || tags_it->empty()) {
    throw std::runtime_error("AprilTag size manifest has no tags: " + path);
  }

  ApriltagSizeManifest manifest;
  manifest.family = document.value("family", std::string());
  manifest.source_cache = document.value("source_cache", std::string());
  if (manifest.family != "tag36h11") {
    throw std::runtime_error("Unsupported AprilTag family in manifest: " +
                             manifest.family);
  }
  for (const auto& value : *tags_it) {
    if (!value.is_object() || !value.contains("id") ||
        !value.contains("size_m")) {
      throw std::runtime_error("Malformed tag entry in manifest: " + path);
    }
    ApriltagSizeManifestTag tag;
    tag.id = value.at("id").get<int>();
    tag.size_m = value.at("size_m").get<double>();
    tag.observation_count = value.value("observation_count", size_t(0));
    tag.frame_camera_count = value.value("frame_camera_count", size_t(0));
    validateTagSize(tag.id, tag.size_m,
                    "Invalid tag entry in manifest " + path);
    if (!manifest.tag_sizes_m.emplace(tag.id, tag.size_m).second) {
      throw std::runtime_error("Duplicate tag ID in manifest: " +
                               std::to_string(tag.id));
    }
    manifest.tags.emplace_back(tag);
  }
  return manifest;
}

std::optional<double> apriltagSizeForId(const ApriltagSizeMap& tag_sizes_m,
                                        int tag_id,
                                        double legacy_size_m) {
  if (tag_sizes_m.empty()) {
    if (!std::isfinite(legacy_size_m) || !(legacy_size_m > 0.0)) {
      return std::nullopt;
    }
    return legacy_size_m;
  }
  const auto it = tag_sizes_m.find(tag_id);
  return it == tag_sizes_m.end() ? std::nullopt
                                : std::optional<double>(it->second);
}

}  // namespace basalt
