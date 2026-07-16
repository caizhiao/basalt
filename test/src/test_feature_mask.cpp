#include <gtest/gtest.h>

#include <basalt/utils/feature_mask.h>

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>

namespace {

class TemporaryDirectory {
 public:
  TemporaryDirectory()
      : path(std::filesystem::temp_directory_path() /
             ("basalt_x3_feature_mask_" +
              std::to_string(std::chrono::steady_clock::now()
                                 .time_since_epoch()
                                 .count()))) {
    std::filesystem::create_directories(path);
  }

  ~TemporaryDirectory() { std::filesystem::remove_all(path); }

  std::filesystem::path path;
};

void touch(const std::filesystem::path& path) {
  std::ofstream stream(path);
  stream << "mask";
}

basalt::FeatureMask makeMask(double margin_px = 0.0) {
  basalt::FeatureMaskPolygons polygons(2);
  polygons[1].push_back(
      {{{0.25, 0.25}}, {{0.75, 0.25}}, {{0.75, 0.75}}, {{0.25, 0.75}}});
  return basalt::FeatureMask(std::move(polygons), margin_px);
}

TEST(FeatureMask, ExcludesOnlyConfiguredCameraAndPolygon) {
  const basalt::FeatureMask mask = makeMask();
  EXPECT_FALSE(mask.excludes(0, 50, 50, 101, 101));
  EXPECT_TRUE(mask.excludes(1, 50, 50, 101, 101));
  EXPECT_FALSE(mask.excludes(1, 10, 10, 101, 101));
}

TEST(FeatureMask, MarginIsMeasuredInPixels) {
  const basalt::FeatureMask mask = makeMask(5.0);
  EXPECT_TRUE(mask.excludes(1, 21, 50, 101, 101));
  EXPECT_FALSE(mask.excludes(1, 19, 50, 101, 101));
}

TEST(FeatureMask, NormalizedCoordinatesScaleWithResolution) {
  const basalt::FeatureMask mask = makeMask();
  EXPECT_TRUE(mask.excludes(1, 100, 50, 201, 101));
  EXPECT_FALSE(mask.excludes(1, 20, 50, 201, 101));
}

TEST(FeatureMask, LoadsBinaryImageAndScalesCoordinates) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "basalt_feature_mask_test.png";
  cv::Mat image(3, 3, CV_8UC1, cv::Scalar(0));
  image.at<uint8_t>(1, 1) = 255;
  ASSERT_TRUE(cv::imwrite(path.string(), image));

  const basalt::FeatureMask mask({}, 0.0, {path.string()});
  EXPECT_TRUE(mask.excludes(0, 1, 1, 3, 3));
  EXPECT_TRUE(mask.excludes(0, 2, 2, 5, 5));
  EXPECT_FALSE(mask.excludes(0, 0, 0, 5, 5));
  std::filesystem::remove(path);
}

TEST(FeatureMask, RejectsMissingImage) {
  EXPECT_THROW(basalt::FeatureMask({}, 0.0, {"/tmp/missing_mask.png"}),
               std::invalid_argument);
}

TEST(FeatureMask, RejectsMalformedConfiguration) {
  basalt::FeatureMaskPolygons polygons(1);
  polygons[0].push_back({{{0.0, 0.0}}, {{1.1, 0.0}}, {{0.0, 1.0}}});
  EXPECT_THROW(basalt::FeatureMask(polygons, 0.0), std::invalid_argument);
  EXPECT_THROW(basalt::FeatureMask({}, -1.0), std::invalid_argument);
}

TEST(X3FeatureMaskDiscovery, SelectsSensorGroupInCameraOrder) {
  TemporaryDirectory directory;
  const std::filesystem::path config_path = directory.path / "vio.json";
  touch(config_path);
  touch(directory.path / "feature_mask_left_back.png");
  touch(directory.path / "feature_mask_left_front.png");
  touch(directory.path / "feature_mask_right_back.png");
  touch(directory.path / "feature_mask_right_front.png");

  const std::vector<std::string> back_front = {"back", "front"};
  const auto left = basalt::discoverX3FeatureMaskPaths(
      config_path.string(), "left", back_front);
  ASSERT_TRUE(left);
  EXPECT_EQ((*left)[0],
            (directory.path / "feature_mask_left_back.png").string());
  EXPECT_EQ((*left)[1],
            (directory.path / "feature_mask_left_front.png").string());

  const std::vector<std::string> front_back = {"front", "back"};
  const auto right = basalt::discoverX3FeatureMaskPaths(
      config_path.string(), "right", front_back);
  ASSERT_TRUE(right);
  EXPECT_EQ((*right)[0],
            (directory.path / "feature_mask_right_front.png").string());
  EXPECT_EQ((*right)[1],
            (directory.path / "feature_mask_right_back.png").string());
}

TEST(X3FeatureMaskDiscovery, HandlesMissingAndInvalidPairs) {
  TemporaryDirectory directory;
  const std::filesystem::path config_path = directory.path / "vio.json";
  touch(config_path);
  const std::vector<std::string> back_front = {"back", "front"};

  EXPECT_FALSE(basalt::discoverX3FeatureMaskPaths(
      config_path.string(), "left", back_front));

  touch(directory.path / "feature_mask_left_back.png");
  EXPECT_THROW(basalt::discoverX3FeatureMaskPaths(
                   config_path.string(), "left", back_front),
               std::invalid_argument);

  const std::vector<std::string> invalid_order = {"front", "front"};
  EXPECT_THROW(basalt::discoverX3FeatureMaskPaths(
                   config_path.string(), "right", invalid_order),
               std::invalid_argument);
  EXPECT_THROW(basalt::discoverX3FeatureMaskPaths(
                   config_path.string(), "center", back_front),
               std::invalid_argument);
}

}  // namespace
