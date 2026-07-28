#include <gtest/gtest.h>

#include <basalt/optical_flow/frame_to_frame_optical_flow.h>
#include <basalt/optical_flow/patterns.h>
#include <basalt/utils/feature_mask.h>
#include <basalt/utils/keypoints.h>

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>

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

basalt::FeatureMask makeCamera0Mask(
    std::initializer_list<std::array<double, 2>> polygon) {
  basalt::FeatureMaskPolygons polygons(1);
  polygons[0].emplace_back(polygon);
  return basalt::FeatureMask(std::move(polygons), 0.0);
}

void fillTexturedImage(basalt::ManagedImage<uint16_t>& image) {
  uint32_t state = 0x12345678u;
  for (size_t y = 0; y < image.h; ++y) {
    for (size_t x = 0; x < image.w; ++x) {
      state = state * 1664525u + 1013904223u;
      image(x, y) = static_cast<uint16_t>(state >> 16);
    }
  }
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

TEST(FeatureMask, ExistingTrackInsideMaskRemainsTrackable) {
  constexpr size_t kImageSize = 96;
  basalt::VioConfig config;
  config.optical_flow_rig_mode = "no_overlap_multicam";
  config.optical_flow_levels = 1;
  config.feature_exclusion_margin_px = 0.0;
  config.feature_exclusion_polygons_normalized.resize(1);
  config.feature_exclusion_polygons_normalized[0].push_back(
      {{{0.4, 0.4}}, {{0.6, 0.4}}, {{0.6, 0.6}}, {{0.4, 0.6}}});

  basalt::Calibration<double> calibration;
  Eigen::Vector4d intrinsics;
  intrinsics << 50.0, 50.0, 48.0, 48.0;
  basalt::GenericCamera<double> camera =
      basalt::GenericCamera<double>::fromString("pinhole");
  camera.variant = basalt::PinholeCamera<double>(intrinsics);
  calibration.intrinsics.emplace_back(camera);
  calibration.T_i_c.emplace_back();
  calibration.resolution.emplace_back(kImageSize, kImageSize);

  using Tracker = basalt::FrameToFrameOpticalFlow<float, basalt::Pattern51>;
  Tracker tracker(config, calibration);

  basalt::ManagedImage<uint16_t> image(kImageSize, kImageSize);
  fillTexturedImage(image);
  basalt::ManagedImagePyr<uint16_t> pyramid(image, config.optical_flow_levels);

  Eigen::aligned_map<basalt::KeypointId, Eigen::AffineCompact2f> source;
  Eigen::AffineCompact2f transform;
  transform.setIdentity();
  transform.translation() = Eigen::Vector2f(48.0f, 48.0f);
  source.emplace(7, transform);

  Eigen::aligned_map<basalt::KeypointId, Eigen::AffineCompact2f> target;
  tracker.trackPoints(pyramid, pyramid, source, target, 0);
  tracker.input_queue.push(nullptr);

  ASSERT_EQ(target.size(), 1u);
  EXPECT_EQ(target.count(7), 1u);
  EXPECT_NEAR(target.at(7).translation().x(), 48.0f, 1e-3f);
  EXPECT_NEAR(target.at(7).translation().y(), 48.0f, 1e-3f);
}

TEST(FeatureMask, MaskedExistingPointStillOccupiesDetectionCell) {
  constexpr size_t kImageSize = 96;
  constexpr int kCellSize = 48;
  basalt::ManagedImage<uint16_t> image(kImageSize, kImageSize);
  fillTexturedImage(image);
  const basalt::Image<const uint16_t> image_view(image.ptr, image.w, image.h,
                                                 image.pitch);

  const basalt::FeatureMask mask =
      makeCamera0Mask({{{0.2, 0.2}}, {{0.3, 0.2}}, {{0.3, 0.3}}, {{0.2, 0.3}}});

  basalt::KeypointsData without_existing_point;
  basalt::detectKeypoints(image_view, without_existing_point, kCellSize, 1, {},
                          &mask, 0);
  ASSERT_TRUE(std::any_of(
      without_existing_point.corners.begin(),
      without_existing_point.corners.end(), [](const Eigen::Vector2d& point) {
        return point.x() < kCellSize && point.y() < kCellSize;
      }));

  const Eigen::aligned_vector<Eigen::Vector2d> current_points = {
      Eigen::Vector2d(24.0, 24.0)};
  ASSERT_TRUE(mask.excludes(0, current_points[0].x(), current_points[0].y(),
                            kImageSize, kImageSize));

  basalt::KeypointsData with_existing_point;
  basalt::detectKeypoints(image_view, with_existing_point, kCellSize, 1,
                          current_points, &mask, 0);

  EXPECT_TRUE(std::none_of(
      with_existing_point.corners.begin(), with_existing_point.corners.end(),
      [](const Eigen::Vector2d& point) {
        return point.x() < kCellSize && point.y() < kCellSize;
      }));
  for (const Eigen::Vector2d& point : with_existing_point.corners) {
    EXPECT_FALSE(
        mask.excludes(0, point.x(), point.y(), kImageSize, kImageSize));
  }
}

TEST(X3FeatureMaskDiscovery, SelectsSensorGroupInCameraOrder) {
  TemporaryDirectory directory;
  const std::filesystem::path config_path = directory.path / "vio.json";
  touch(config_path);
  touch(directory.path / "feature_mask_left_back.png");
  touch(directory.path / "feature_mask_left_front.png");
  touch(directory.path / "feature_mask_head_back.png");
  touch(directory.path / "feature_mask_head_front.png");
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
  const auto head = basalt::discoverX3FeatureMaskPaths(
      config_path.string(), "head", front_back);
  ASSERT_TRUE(head);
  EXPECT_EQ((*head)[0],
            (directory.path / "feature_mask_head_front.png").string());
  EXPECT_EQ((*head)[1],
            (directory.path / "feature_mask_head_back.png").string());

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
