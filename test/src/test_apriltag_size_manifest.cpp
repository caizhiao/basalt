#include <gtest/gtest.h>

#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/apriltag_size_manifest.h>

#include <chrono>
#include <filesystem>

namespace {

basalt::ApriltagDetection detection(int id, double perimeter) {
  basalt::ApriltagDetection result;
  result.id = id;
  result.observed_perimeter = perimeter;
  return result;
}

basalt::ApriltagDetectionCache makeCache(size_t shared_frames) {
  basalt::ApriltagDetectionCache cache;
  for (size_t i = 0; i < shared_frames; ++i) {
    const int64_t t_ns = 1000000000LL + static_cast<int64_t>(i) * 1000000LL;
    cache.add(t_ns, 1, detection(100, 100.0 + static_cast<double>(i)));
    cache.add(t_ns, 1, detection(102, 200.0 + 2.0 * static_cast<double>(i)));
  }
  cache.add(2000000000LL, 1, detection(0, 50.0));
  return cache;
}

}  // namespace

TEST(ApriltagSizeManifest, ParsesStrictRepeatableSpecs) {
  const auto sizes =
      basalt::parseApriltagSizeSpecs({"100:0.25", "102:0.45"});
  ASSERT_EQ(sizes.size(), 2u);
  EXPECT_DOUBLE_EQ(sizes.at(100), 0.25);
  EXPECT_DOUBLE_EQ(sizes.at(102), 0.45);
  EXPECT_THROW(basalt::parseApriltagSizeSpecs({"100:0.25", "100:0.45"}),
               std::runtime_error);
  EXPECT_THROW(basalt::parseApriltagSizeSpecs({"-1:0.25"}),
               std::runtime_error);
  EXPECT_THROW(basalt::parseApriltagSizeSpecs({"100:0"}),
               std::runtime_error);
}

TEST(ApriltagSizeManifest, ValidatesSameFramePerimeterRatio) {
  const auto manifest = basalt::buildApriltagSizeManifest(
      makeCache(12), {{100, 0.25}, {102, 0.45}}, "detections.csv");
  ASSERT_EQ(manifest.pair_validations.size(), 1u);
  const auto& validation = manifest.pair_validations.front();
  EXPECT_EQ(validation.small_tag_id, 100);
  EXPECT_EQ(validation.large_tag_id, 102);
  EXPECT_EQ(validation.shared_observation_count, 12u);
  EXPECT_EQ(validation.status, "passed");
  EXPECT_NEAR(validation.median_perimeter_ratio, 2.0, 1e-12);
  ASSERT_EQ(manifest.unmapped_observation_counts.size(), 1u);
  EXPECT_EQ(manifest.unmapped_observation_counts.at(0), 1u);
}

TEST(ApriltagSizeManifest, RejectsSwappedPhysicalSizes) {
  EXPECT_THROW(basalt::buildApriltagSizeManifest(
                   makeCache(12), {{100, 0.45}, {102, 0.25}},
                   "detections.csv"),
               std::runtime_error);
}

TEST(ApriltagSizeManifest, KeepsExplicitMappingWhenEvidenceIsInsufficient) {
  const auto manifest = basalt::buildApriltagSizeManifest(
      makeCache(2), {{100, 0.25}, {102, 0.45}}, "detections.csv");
  ASSERT_EQ(manifest.pair_validations.size(), 1u);
  EXPECT_EQ(manifest.pair_validations.front().status,
            "insufficient_samples");
}

TEST(ApriltagSizeManifest, RoundTripsConsumerFieldsAndFiltersUnknownIds) {
  const auto manifest = basalt::buildApriltagSizeManifest(
      makeCache(12), {{100, 0.25}, {102, 0.45}}, "detections.csv");
  const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("basalt_apriltag_sizes_" + std::to_string(nonce) + ".json");
  basalt::writeApriltagSizeManifest(path.string(), manifest);
  const auto loaded = basalt::loadApriltagSizeManifest(path.string());
  std::filesystem::remove(path);

  EXPECT_EQ(loaded.tag_sizes_m, manifest.tag_sizes_m);
  EXPECT_DOUBLE_EQ(
      *basalt::apriltagSizeForId(loaded.tag_sizes_m, 100, 0.16), 0.25);
  EXPECT_FALSE(basalt::apriltagSizeForId(loaded.tag_sizes_m, 0, 0.16));
  EXPECT_DOUBLE_EQ(*basalt::apriltagSizeForId({}, 0, 0.16), 0.16);
}
