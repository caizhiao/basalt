#include <basalt/io/x3_offset_remap.h>

#include <gtest/gtest.h>

namespace {

const char* kX3Offset =
    "2_1.948170_4632.500_4632.440_2974.450_3002.040_-0.607_0.424_"
    "89.699_0.000000_0.000000_0.000000_0.38222012_1.40834558_"
    "-4.29504728_-0.00123611_-0.00004470_11904_5952_71_1.948170_"
    "4648.090_4647.040_8933.680_2997.550_0.655_0.421_88.970_"
    "-0.000115_0.000008_-0.026833_0.38707820_1.30091214_-4.01642227_"
    "-0.00156534_0.00049387_11904_5952_71_199424";

}  // namespace

TEST(X3OffsetRemap, ParsesV3Offset) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);

  ASSERT_EQ(lenses.size(), 2);
  EXPECT_EQ(flag, "199424");
  EXPECT_EQ(lenses[0].width, 11904);
  EXPECT_EQ(lenses[0].height, 5952);
  EXPECT_NEAR(lenses[1].tx, -0.000115, 1e-12);
  EXPECT_NEAR(lenses[1].tz, -0.026833, 1e-12);
}


TEST(X3OffsetRemap, ScalesV3OffsetThroughFisheyeSquareCrop) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);

  const basalt::X3V3Lens cam0 = basalt::scaleX3LensToImage(lenses[0], 720, 720);
  const basalt::X3V3Lens cam1 = basalt::scaleX3LensToImage(lenses[1], 720, 720);

  EXPECT_NEAR(cam0.fx, 560.383064516129, 1e-9);
  EXPECT_NEAR(cam0.fy, 560.375806451613, 1e-9);
  EXPECT_NEAR(cam0.cx, 360.0, 1e-12);
  EXPECT_NEAR(cam0.cy, 360.0, 1e-12);
  EXPECT_EQ(cam0.width, 720);
  EXPECT_EQ(cam0.height, 720);

  EXPECT_NEAR(cam1.fx, 562.268951612903, 1e-9);
  EXPECT_NEAR(cam1.fy, 562.141935483871, 1e-9);
  EXPECT_NEAR(cam1.cx, 360.0, 1e-12);
  EXPECT_NEAR(cam1.cy, 360.0, 1e-12);
  EXPECT_EQ(cam1.width, 720);
  EXPECT_EQ(cam1.height, 720);
}

TEST(X3OffsetRemap, ResolvesStitchedCamOrderByRawCx) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);

  const std::vector<int> order = basalt::resolveX3StitchedCamOrderByCx(lenses);

  ASSERT_EQ(order.size(), 2);
  EXPECT_EQ(order[0], 0);
  EXPECT_EQ(order[1], 1);
}

TEST(X3OffsetRemap, ResolvesSwappedStitchedCamOrderByRawCx) {
  std::string flag;
  std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);
  std::swap(lenses[0].cx, lenses[1].cx);

  const std::vector<int> order = basalt::resolveX3StitchedCamOrderByCx(lenses);

  ASSERT_EQ(order.size(), 2);
  EXPECT_EQ(order[0], 1);
  EXPECT_EQ(order[1], 0);
}

TEST(X3OffsetRemap, StitchedDualFisheyeUsesSingleLensCropForIntrinsics) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);

  const basalt::X3V3Lens cam0 = basalt::scaleX3LensToImage(lenses[0], 480, 480);
  const basalt::X3V3Lens cam1 = basalt::scaleX3LensToImage(lenses[1], 480, 480);

  EXPECT_NEAR(cam0.cx, 240.0, 1e-12);
  EXPECT_NEAR(cam0.cy, 240.0, 1e-12);
  EXPECT_NEAR(cam1.cx, 240.0, 1e-12);
  EXPECT_NEAR(cam1.cy, 240.0, 1e-12);
  EXPECT_EQ(cam0.width, 480);
  EXPECT_EQ(cam0.height, 480);
  EXPECT_EQ(cam1.width, 480);
  EXPECT_EQ(cam1.height, 480);
}

TEST(X3OffsetRemap, DoubleSphereCenterUnprojectsForward) {
  basalt::X3DoubleSphere ds;
  ds.width = 320;
  ds.height = 320;
  ds.fx = 120.0;
  ds.fy = 120.0;
  ds.cx = 159.5;
  ds.cy = 159.5;
  ds.xi = 0.0;
  ds.alpha = 0.5;

  Eigen::Vector3d ray;
  ASSERT_TRUE(basalt::unprojectDoubleSphere(ds, Eigen::Vector2d(ds.cx, ds.cy),
                                            &ray));
  EXPECT_NEAR(ray.x(), 0.0, 1e-12);
  EXPECT_NEAR(ray.y(), 0.0, 1e-12);
  EXPECT_NEAR(ray.z(), 1.0, 1e-12);
}

TEST(X3OffsetRemap, BuildsValidRemapForSampleX3Lens) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);
  const basalt::X3V3Lens raw = basalt::scaleX3LensToImage(lenses[0], 2880, 2880);

  basalt::X3DoubleSphere ds = basalt::makeDefaultX3DoubleSphere(
      raw, 320, 320, "ucm_like", 0.0, 0.001);

  basalt::X3FocalSearchOptions search;
  search.min_f = 30.0;
  search.max_f = 800.0;
  search.valid_margin_px = 4;
  search.boundary_samples_per_edge = 32;
  search.grid_samples_x = 16;
  search.grid_samples_y = 16;
  search.min_valid_fraction = 0.99;

  ds = basalt::chooseX3DoubleSphereFocal(
      ds, raw, Eigen::Matrix3d::Identity(), search);
  const basalt::X3RemapMaps maps = basalt::buildX3OffsetToDsRemap(
      raw, ds, Eigen::Matrix3d::Identity(), search.valid_margin_px);

  EXPECT_GT(ds.fx, search.min_f);
  EXPECT_GT(maps.valid_fraction, 0.98);
  ASSERT_EQ(maps.map_x.type(), CV_32FC1);
  ASSERT_EQ(maps.map_y.type(), CV_32FC1);
  EXPECT_EQ(maps.map_x.cols, ds.width);
  EXPECT_EQ(maps.map_x.rows, ds.height);
}
TEST(X3OffsetRemap, BuildsRemapWithFixedCalibrationDsForResizedJpeg) {
  std::string flag;
  const std::vector<basalt::X3V3Lens> lenses =
      basalt::parseX3V3Offset(kX3Offset, &flag);
  const basalt::X3V3Lens raw = basalt::scaleX3LensToImage(lenses[1], 720, 720);

  basalt::X3DoubleSphere ds;
  ds.width = 640;
  ds.height = 640;
  ds.fx = 258.7258853152598;
  ds.fy = 258.7258853152598;
  ds.cx = 319.5;
  ds.cy = 319.5;
  ds.xi = 0.95;
  ds.alpha = 0.001;

  const basalt::X3RemapMaps maps = basalt::buildX3OffsetToDsRemap(
      raw, ds, Eigen::Matrix3d::Identity(), 12);

  EXPECT_DOUBLE_EQ(ds.fx, 258.7258853152598);
  EXPECT_GT(maps.valid_fraction, 0.90);
  EXPECT_EQ(maps.map_x.cols, 640);
  EXPECT_EQ(maps.map_x.rows, 640);
  EXPECT_EQ(maps.map_y.cols, 640);
  EXPECT_EQ(maps.map_y.rows, 640);
}
