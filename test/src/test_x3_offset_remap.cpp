#include <basalt/io/dataset_io_x3.h>
#include <basalt/io/x3_offset_remap.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/vio_config.h>

#include <gtest/gtest.h>

#include <chrono>
#include <fstream>
#include <string>
#include <vector>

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


TEST(X3OffsetRemap, CalibrationToDsRemapIdentityForSameDsCamera) {
  basalt::X3DoubleSphere ds;
  ds.width = 32;
  ds.height = 24;
  ds.fx = 18.0;
  ds.fy = 18.0;
  ds.cx = 15.5;
  ds.cy = 11.5;
  ds.xi = 0.0;
  ds.alpha = 0.5;

  Eigen::Matrix<double, 6, 1> params;
  params << ds.fx, ds.fy, ds.cx, ds.cy, ds.xi, ds.alpha;
  basalt::GenericCamera<double> source =
      basalt::GenericCamera<double>::fromString("ds");
  source.variant = basalt::DoubleSphereCamera<double>(params);

  const basalt::X3RemapMaps maps = basalt::buildCalibrationToDsRemap(
      source, Eigen::Vector2i(ds.width, ds.height), ds);

  EXPECT_DOUBLE_EQ(maps.valid_fraction, 1.0);
  ASSERT_EQ(maps.map_x.cols, ds.width);
  ASSERT_EQ(maps.map_x.rows, ds.height);
  ASSERT_EQ(maps.map_y.cols, ds.width);
  ASSERT_EQ(maps.map_y.rows, ds.height);

  for (int y : {0, 7, 15, 23}) {
    for (int x : {0, 9, 17, 31}) {
      EXPECT_NEAR(maps.map_x.at<float>(y, x), static_cast<float>(x), 1e-4f);
      EXPECT_NEAR(maps.map_y.at<float>(y, x), static_cast<float>(y), 1e-4f);
      EXPECT_EQ(maps.valid_mask.at<uint8_t>(y, x), 255);
    }
  }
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


TEST(X3OffsetRemap, LoadsVirtualDsCamerasFromVioConfig) {
  const std::string path = "/tmp/basalt_x3_virtual_ds_config_test.json";

  basalt::VioConfig defaults;
  defaults.save(path);

  std::ifstream is(path);
  std::string text((std::istreambuf_iterator<char>(is)),
                   std::istreambuf_iterator<char>());
  const std::string marker = "\n    }\n}";
  const size_t pos = text.rfind(marker);
  ASSERT_NE(pos, std::string::npos);
  text.insert(pos,
              R"json(,
        "config.x3_remap_virtual_cameras": [
            {"width": 720, "height": 720, "fx": 202.5, "fy": 202.4,
             "cx": 358.4, "cy": 361.2, "xi": 0.0044, "alpha": 0.5888},
            {"width": 720, "height": 720, "fx": 203.1, "fy": 203.3,
             "cx": 359.0, "cy": 358.0, "xi": 0.0049, "alpha": 0.5959}
        ])json");
  std::ofstream os(path);
  os << text;
  os.close();

  basalt::VioConfig config;
  config.load(path);

  ASSERT_EQ(config.x3_remap_virtual_cameras.size(), 2);
  EXPECT_EQ(config.x3_remap_virtual_cameras[0].width, 720);
  EXPECT_DOUBLE_EQ(config.x3_remap_virtual_cameras[0].fx, 202.5);
  EXPECT_DOUBLE_EQ(config.x3_remap_virtual_cameras[0].alpha, 0.5888);
  EXPECT_EQ(config.x3_remap_virtual_cameras[1].height, 720);
  EXPECT_DOUBLE_EQ(config.x3_remap_virtual_cameras[1].fy, 203.3);
  EXPECT_DOUBLE_EQ(config.x3_remap_virtual_cameras[1].xi, 0.0049);
}


TEST(X3JpegIO, DownsamplesReferenceFramesBeforeVio) {
  const basalt::fs::path root =
      basalt::fs::temp_directory_path() /
      ("basalt_x3_jpeg_downsample_test_" +
       std::to_string(std::chrono::steady_clock::now()
                          .time_since_epoch()
                          .count()));

  basalt::fs::create_directories(root / "cam0" / "data");
  basalt::fs::create_directories(root / "cam1" / "data");
  basalt::fs::create_directories(root / "imu0");

  const std::string image_csv =
      "1000000000,000000.pgm\n"
      "2000000000,000001.pgm\n"
      "3000000000,000002.pgm\n"
      "4000000000,000003.pgm\n"
      "5000000000,000004.pgm\n";
  {
    std::ofstream cam0((root / "cam0" / "data.csv").string());
    cam0 << image_csv;
    std::ofstream cam1((root / "cam1" / "data.csv").string());
    cam1 << image_csv;

    const std::vector<std::string> image_names = {
        "000000.pgm", "000001.pgm", "000002.pgm", "000003.pgm",
        "000004.pgm"};
    for (const std::string& image_name : image_names) {
      const std::string pgm = "P2\n1 1\n255\n128\n";
      std::ofstream cam0_image((root / "cam0" / "data" / image_name).string());
      cam0_image << pgm;
      std::ofstream cam1_image((root / "cam1" / "data" / image_name).string());
      cam1_image << pgm;
    }
    std::ofstream imu((root / "imu0" / "data.csv").string());
    imu << "500000000,0,0,0,0,0,9.8\n"
        << "5500000000,0,0,0,0,0,9.8\n";
  }

  basalt::X3JpegIO::Options options;
  options.cam_indices = {0, 1};
  options.downsample = 2;
  basalt::X3JpegIO::setOptions(options);

  basalt::X3JpegIO io;
  io.read(root.string());
  const std::vector<int64_t>& timestamps =
      io.get_data()->get_image_timestamps();

  ASSERT_EQ(timestamps.size(), 3);
  EXPECT_EQ(timestamps[0], 1000000000);
  EXPECT_EQ(timestamps[1], 3000000000);
  EXPECT_EQ(timestamps[2], 5000000000);

  options.downsample = 1;
  basalt::X3JpegIO::setOptions(options);
  basalt::X3JpegIO io_full_rate;
  io_full_rate.read(root.string());
  const std::vector<int64_t>& full_rate_timestamps =
      io_full_rate.get_data()->get_image_timestamps();

  ASSERT_EQ(full_rate_timestamps.size(), 5);
  EXPECT_EQ(full_rate_timestamps.front(), 1000000000);
  EXPECT_EQ(full_rate_timestamps.back(), 5000000000);

  basalt::fs::remove_all(root);
}
