#include <basalt/io/dataset_io_x3.h>
#include <basalt/io/x3_offset_remap.h>
#include <basalt/utils/apriltag_cache_path.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/vio_config.h>

#include <gtest/gtest.h>

#include <sys/resource.h>
#include <chrono>
#include <cstdio>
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
  ASSERT_TRUE(
      basalt::unprojectDoubleSphere(ds, Eigen::Vector2d(ds.cx, ds.cy), &ray));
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
  const basalt::X3V3Lens raw =
      basalt::scaleX3LensToImage(lenses[0], 2880, 2880);

  basalt::X3DoubleSphere ds =
      basalt::makeDefaultX3DoubleSphere(raw, 320, 320, "ucm_like", 0.0, 0.001);

  basalt::X3FocalSearchOptions search;
  search.min_f = 30.0;
  search.max_f = 800.0;
  search.valid_margin_px = 4;
  search.boundary_samples_per_edge = 32;
  search.grid_samples_x = 16;
  search.grid_samples_y = 16;
  search.min_valid_fraction = 0.99;

  ds = basalt::chooseX3DoubleSphereFocal(ds, raw, Eigen::Matrix3d::Identity(),
                                         search);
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

  const basalt::X3RemapMaps maps =
      basalt::buildX3OffsetToDsRemap(raw, ds, Eigen::Matrix3d::Identity(), 12);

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
        ],
        "config.x3_mcap_T_imu_cam0": {
            "px": 0.0062, "py": 0.0077, "pz": 0.0276,
            "qx": 0.5, "qy": 0.5, "qz": -0.5, "qw": 0.5
        },
        "config.x3_mcap_calib_crop": {
            "src_width": 7680, "src_height": 7680,
            "dst_width": 7424, "dst_height": 7424
        },
        "config.x3_mcap_imu_noise": {
            "accel_noise_std": [0.1, 0.11, 0.12],
            "gyro_noise_std": [0.01, 0.011, 0.012],
            "accel_bias_std": [0.005, 0.006, 0.007],
            "gyro_bias_std": [0.0002, 0.0003, 0.0004]
        })json");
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
  EXPECT_TRUE(config.x3_mcap_T_imu_cam0.configured);
  EXPECT_DOUBLE_EQ(config.x3_mcap_T_imu_cam0.px, 0.0062);
  EXPECT_DOUBLE_EQ(config.x3_mcap_T_imu_cam0.qz, -0.5);
  EXPECT_TRUE(config.x3_mcap_calib_crop.configured);
  EXPECT_DOUBLE_EQ(config.x3_mcap_calib_crop.src_width, 7680.0);
  EXPECT_DOUBLE_EQ(config.x3_mcap_calib_crop.dst_width, 7424.0);
  EXPECT_TRUE(config.x3_mcap_imu_noise.configured);
  EXPECT_DOUBLE_EQ(config.x3_mcap_imu_noise.accel_noise_std[1], 0.11);
  EXPECT_DOUBLE_EQ(config.x3_mcap_imu_noise.gyro_noise_std[2], 0.012);
  EXPECT_DOUBLE_EQ(config.x3_mcap_imu_noise.accel_bias_std[0], 0.005);
  EXPECT_DOUBLE_EQ(config.x3_mcap_imu_noise.gyro_bias_std[2], 0.0004);
}

TEST(X3OffsetRemap, HighDynamicVioConfigRoundTrips) {
  const std::string path = "/tmp/basalt_x3_high_dynamic_config_test.json";
  basalt::VioConfig expected;
  expected.optical_flow_imu_prediction = true;
  expected.vio_imu_consistency_enabled = true;
  expected.vio_imu_consistency_std_px = 2.5;
  expected.vio_imu_consistency_chi2_thresh = 7.5;
  expected.vio_track_static_ema = 0.7;
  expected.vio_track_min_static_weight = 0.3;
  expected.vio_camera_reliability_min_inliers = 17;
  expected.vio_camera_reliability_min_inlier_ratio = 0.4;
  expected.vio_camera_reliability_min_coverage = 0.35;
  expected.vio_camera_reliability_enable_frames = 6;
  expected.vio_camera_reliability_disable_frames = 4;
  expected.vio_imu_coast_max_s = 0.25;
  expected.vio_visual_update_guard_enabled = true;
  expected.vio_visual_update_guard_max_translation_m = 0.4;
  expected.vio_visual_update_guard_max_rotation_deg = 8.0;
  expected.vio_visual_update_guard_max_gyro_bias_delta = 0.04;
  expected.vio_visual_update_guard_max_accel_bias_delta = 0.4;
  expected.mapper_prior_weight = 2.0;
  expected.mapper_bootstrap_prior_mode = "covariance_chain";
  expected.mapper_dynamic_track_filter_enabled = true;
  expected.mapper_dynamic_track_min_evidence = 4;
  expected.mapper_dynamic_track_reject_ratio = 0.35;
  expected.mapper_dynamic_track_min_static_weight = 0.25;
  expected.vio_mapper_track_export_enabled = true;
  expected.vio_feature_localmap_enabled = true;
  expected.vio_mapper_export_min_static_weight = 0.65;
  expected.mapper_backend_mode = "vio_pose_graph";
  expected.mapper_loop_pnp_min_inliers = 24;
  expected.mapper_loop_min_confirmed_keyframes = 4;
  expected.save(path);

  basalt::VioConfig actual;
  actual.load(path);
  EXPECT_TRUE(actual.optical_flow_imu_prediction);
  EXPECT_TRUE(actual.vio_imu_consistency_enabled);
  EXPECT_DOUBLE_EQ(actual.vio_imu_consistency_std_px, 2.5);
  EXPECT_DOUBLE_EQ(actual.vio_imu_consistency_chi2_thresh, 7.5);
  EXPECT_DOUBLE_EQ(actual.vio_track_static_ema, 0.7);
  EXPECT_DOUBLE_EQ(actual.vio_track_min_static_weight, 0.3);
  EXPECT_EQ(actual.vio_camera_reliability_min_inliers, 17);
  EXPECT_DOUBLE_EQ(actual.vio_camera_reliability_min_inlier_ratio, 0.4);
  EXPECT_DOUBLE_EQ(actual.vio_camera_reliability_min_coverage, 0.35);
  EXPECT_EQ(actual.vio_camera_reliability_enable_frames, 6);
  EXPECT_EQ(actual.vio_camera_reliability_disable_frames, 4);
  EXPECT_DOUBLE_EQ(actual.vio_imu_coast_max_s, 0.25);
  EXPECT_TRUE(actual.vio_visual_update_guard_enabled);
  EXPECT_DOUBLE_EQ(actual.vio_visual_update_guard_max_translation_m, 0.4);
  EXPECT_DOUBLE_EQ(actual.vio_visual_update_guard_max_rotation_deg, 8.0);
  EXPECT_DOUBLE_EQ(actual.vio_visual_update_guard_max_gyro_bias_delta, 0.04);
  EXPECT_DOUBLE_EQ(actual.vio_visual_update_guard_max_accel_bias_delta, 0.4);
  EXPECT_DOUBLE_EQ(actual.mapper_prior_weight, 2.0);
  EXPECT_EQ(actual.mapper_bootstrap_prior_mode, "covariance_chain");
  EXPECT_TRUE(actual.mapper_dynamic_track_filter_enabled);
  EXPECT_EQ(actual.mapper_dynamic_track_min_evidence, 4);
  EXPECT_DOUBLE_EQ(actual.mapper_dynamic_track_reject_ratio, 0.35);
  EXPECT_DOUBLE_EQ(actual.mapper_dynamic_track_min_static_weight, 0.25);
  EXPECT_TRUE(actual.vio_mapper_track_export_enabled);
  EXPECT_DOUBLE_EQ(actual.vio_mapper_export_min_static_weight, 0.65);
  EXPECT_EQ(actual.mapper_backend_mode, "vio_pose_graph");
  EXPECT_EQ(actual.mapper_loop_pnp_min_inliers, 24);
  EXPECT_EQ(actual.mapper_loop_min_confirmed_keyframes, 4);
  std::remove(path.c_str());
}

TEST(X3OffsetRemap, McapImuNoiseConfigIsOptional) {
  basalt::VioConfig config;
  EXPECT_FALSE(config.x3_mcap_imu_noise.configured);
}

TEST(X3OffsetRemap, RejectsIncompleteMcapImuNoiseConfig) {
  const std::string path = "/tmp/basalt_x3_incomplete_imu_noise_test.json";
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
        "config.x3_mcap_imu_noise": {
            "accel_noise_std": [0.1, 0.1, 0.1],
            "gyro_noise_std": [0.01, 0.01, 0.01],
            "accel_bias_std": [0.005, 0.005, 0.005]
        })json");
  std::ofstream os(path);
  os << text;
  os.close();

  EXPECT_DEATH(
      {
        rlimit no_core;
        no_core.rlim_cur = 0;
        no_core.rlim_max = 0;
        ASSERT_EQ(setrlimit(RLIMIT_CORE, &no_core), 0);
        basalt::VioConfig config;
        config.load(path);
      },
      "config.x3_mcap_imu_noise.gyro_bias_std must be an array");
}

TEST(X3OffsetRemap, RejectsInvalidMcapImuNoiseConfigValue) {
  const std::string path = "/tmp/basalt_x3_invalid_imu_noise_test.json";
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
        "config.x3_mcap_imu_noise": {
            "accel_noise_std": [0.1, 0.0, 0.1],
            "gyro_noise_std": [0.01, 0.01, 0.01],
            "accel_bias_std": [0.005, 0.005, 0.005],
            "gyro_bias_std": [0.0002, 0.0002, 0.0002]
        })json");
  std::ofstream os(path);
  os << text;
  os.close();

  EXPECT_DEATH(
      {
        rlimit no_core;
        no_core.rlim_cur = 0;
        no_core.rlim_max = 0;
        ASSERT_EQ(setrlimit(RLIMIT_CORE, &no_core), 0);
        basalt::VioConfig config;
        config.load(path);
      },
      "config.x3_mcap_imu_noise.accel_noise_std\\[1\\] must be finite and > 0");
}

TEST(X3OffsetRemap, RejectsInvalidMcapCalibrationCropConfig) {
  const std::string path = "/tmp/basalt_x3_invalid_crop_config_test.json";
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
        "config.x3_mcap_calib_crop": {
            "src_width": 7680, "src_height": 7680,
            "dst_width": 8000, "dst_height": 7424
        })json");
  std::ofstream os(path);
  os << text;
  os.close();

  EXPECT_DEATH(
      {
        rlimit no_core;
        no_core.rlim_cur = 0;
        no_core.rlim_max = 0;
        ASSERT_EQ(setrlimit(RLIMIT_CORE, &no_core), 0);
        basalt::VioConfig config;
        config.load(path);
      },
      "Invalid config.x3_mcap_calib_crop values");
}

TEST(X3JpegIO, DownsamplesReferenceFramesBeforeVio) {
  const basalt::fs::path root =
      basalt::fs::temp_directory_path() /
      ("basalt_x3_jpeg_downsample_test_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));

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
        "000000.pgm", "000001.pgm", "000002.pgm", "000003.pgm", "000004.pgm"};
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

TEST(X3McapCalibration, MatchesLeftBackFrontReference) {
  basalt::X3V3Lens back;
  back.xi = 1.94817;
  constexpr double kVideo4kCropCompensation = 7680.0 / 7424.0;
  back.fx = 558.5685483870968 * kVideo4kCropCompensation;
  back.fy = 558.4947580645162 * kVideo4kCropCompensation;
  back.cx = 360.0;
  back.cy = 360.0;
  back.k1 = 0.38186866;
  back.k2 = 1.39073443;
  back.k3 = -4.25254345;
  back.p1 = -0.00075778;
  back.p2 = -0.00115692;
  back.width = 720;
  back.height = 720;

  basalt::X3V3Lens front;
  front.xi = 1.94817;
  front.fx = 558.1826612903227 * kVideo4kCropCompensation;
  front.fy = 558.2068548387098 * kVideo4kCropCompensation;
  front.cx = 360.0;
  front.cy = 360.0;
  front.k1 = 0.39105055;
  front.k2 = 1.22361326;
  front.k3 = -3.84896445;
  front.p1 = -0.00155974;
  front.p2 = -0.00013665;
  front.width = 720;
  front.height = 720;

  const Sophus::SE3d legacy_back(
      Eigen::Quaterniond(0.7065264553071575, 0.7076862544903736,
                         0.0006851516504263878, 0.0002524355470899044),
      Eigen::Vector3d::Zero());
  const Sophus::SE3d legacy_front(
      Eigen::Quaterniond(0.712736385629867, 0.7014319034210512,
                         0.0001330868470485386, 0.0003342907209401884),
      Eigen::Vector3d(-0.00124, 0.00002, -0.026504));
  const Sophus::SE3d configured_T_imu_cam0(
      Eigen::Quaterniond(0.5012696320044011, 0.4986502698482789,
                         0.4991382182925183, -0.5009368258075877),
      Eigen::Vector3d(0.006214452803840719, 0.007715905422232676,
                      0.02761665850563181));

  const basalt::Calibration<double> calibration =
      basalt::X3McapIO::buildCalibration(back, front, legacy_back, legacy_front,
                                         configured_T_imu_cam0,
                                         {"back", "front"});
  ASSERT_EQ(calibration.intrinsics.size(), 2);
  ASSERT_EQ(calibration.T_i_c.size(), 2);
  ASSERT_EQ(calibration.resolution.size(), 2);

  const std::array<Eigen::Matrix<double, 8, 1>, 2> reference_intrinsics = {
      (Eigen::Matrix<double, 8, 1>() << 196.05305914511052, 196.02744546471564,
       359.81400959382313, 359.8781775936691, 0.04468721555486226,
       0.01835012810676121, -0.012105008544041883, 0.0010201374274674982)
          .finished(),
      (Eigen::Matrix<double, 8, 1>() << 195.90855197067896, 195.9161513925785,
       359.97797761676753, 359.7486342170044, 0.04606302243661146,
       0.015519651100998117, -0.011019575528128616, 0.0009081094854998706)
          .finished()};
  for (size_t camera = 0; camera < 2; ++camera) {
    EXPECT_EQ(calibration.intrinsics[camera].getName(), "kb4");
    const Eigen::VectorXd params = calibration.intrinsics[camera].getParam();
    ASSERT_EQ(params.size(), 8);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(params[i], reference_intrinsics[camera][i], 0.02);
    }
    for (int i = 4; i < 8; ++i) {
      EXPECT_NEAR(params[i], reference_intrinsics[camera][i], 1e-4);
    }
    EXPECT_EQ(calibration.resolution[camera], Eigen::Vector2i(720, 720));
  }

  const Sophus::SE3d reference_back(
      Eigen::Quaterniond(0.5012228056935314, 0.4918746439756505,
                         0.5077034425518943, -0.4990713857630861),
      Eigen::Vector3d::Zero());
  const Sophus::SE3d reference_front(
      Eigen::Quaterniond(0.5038866248652342, -0.4957508762139483,
                         -0.5040748380893038, -0.4962236346852775),
      Eigen::Vector3d(-0.0004445213032229264, 0.026499932842718194,
                      0.0012473877273754173));
  const basalt::X3McapCameraExtrinsics named_extrinsics =
      basalt::X3McapIO::buildMcapCameraExtrinsics(legacy_back, legacy_front);
  EXPECT_TRUE(named_extrinsics.T_imu_back.matrix().isApprox(
      reference_back.matrix(), 1e-12));
  EXPECT_TRUE(named_extrinsics.T_imu_front.matrix().isApprox(
      reference_front.matrix(), 1e-12));
  const Sophus::SE3d test_T_world_imu(
      Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(1.0, 2.0, 3.0));
  EXPECT_TRUE(
      (test_T_world_imu * named_extrinsics.T_imu_front)
          .matrix()
          .isApprox((test_T_world_imu * reference_front).matrix(), 1e-12));

  const Sophus::SE3d reference_T_cam0_cam1 =
      reference_back.inverse() * reference_front;
  EXPECT_TRUE(calibration.T_i_c[0].matrix().isApprox(
      configured_T_imu_cam0.matrix(), 1e-12));
  EXPECT_TRUE((calibration.T_i_c[0].inverse() * calibration.T_i_c[1])
                  .matrix()
                  .isApprox(reference_T_cam0_cam1.matrix(), 1e-12));
  EXPECT_TRUE(calibration.T_i_c[1].matrix().isApprox(
      (configured_T_imu_cam0 * reference_T_cam0_cam1).matrix(), 1e-12));

  const basalt::Calibration<double> fallback_calibration =
      basalt::X3McapIO::buildCalibration(back, front, legacy_back, legacy_front,
                                         {"back", "front"});
  EXPECT_TRUE(fallback_calibration.T_i_c[0].matrix().isApprox(
      reference_back.matrix(), 1e-12));
  EXPECT_TRUE(fallback_calibration.T_i_c[1].matrix().isApprox(
      reference_front.matrix(), 1e-12));
  const basalt::Calibration<double> reversed_fallback_calibration =
      basalt::X3McapIO::buildCalibration(back, front, legacy_back, legacy_front,
                                         {"front", "back"});
  EXPECT_TRUE(reversed_fallback_calibration.T_i_c[0].matrix().isApprox(
      reference_front.matrix(), 1e-12));
  EXPECT_TRUE(reversed_fallback_calibration.T_i_c[1].matrix().isApprox(
      reference_back.matrix(), 1e-12));
  EXPECT_DOUBLE_EQ(calibration.imu_update_rate, 1000.0);
  EXPECT_TRUE(calibration.accel_noise_std.isConstant(0.1));
  EXPECT_TRUE(calibration.gyro_noise_std.isConstant(0.01));
  EXPECT_TRUE(calibration.accel_bias_std.isConstant(0.005));
  EXPECT_TRUE(calibration.gyro_bias_std.isConstant(0.0002));
  EXPECT_EQ(calibration.cam_time_offset_ns, 0);

  EXPECT_THROW(basalt::X3McapIO::buildCalibration(
                   back, front, legacy_back, legacy_front,
                   configured_T_imu_cam0, {"back", "back"}),
               std::runtime_error);
  const Sophus::SE3d translated_back(legacy_back.unit_quaternion(),
                                     Eigen::Vector3d(0.01, 0.0, 0.0));
  const basalt::Calibration<double> translated_calibration =
      basalt::X3McapIO::buildCalibration(back, front, translated_back,
                                         legacy_front, configured_T_imu_cam0,
          {"back", "front"});
  EXPECT_TRUE(translated_calibration.T_i_c[0].matrix().isApprox(
      configured_T_imu_cam0.matrix(), 1e-12));

  const basalt::Calibration<double> reversed_calibration =
      basalt::X3McapIO::buildCalibration(back, front, legacy_back, legacy_front,
                                         configured_T_imu_cam0,
          {"front", "back"});
  EXPECT_TRUE(reversed_calibration.T_i_c[0].matrix().isApprox(
      calibration.T_i_c[1].matrix(), 1e-12));
  EXPECT_TRUE(reversed_calibration.T_i_c[1].matrix().isApprox(
      calibration.T_i_c[0].matrix(), 1e-12));
}

TEST(X3ApriltagCache, DefaultPathAndMetadataMatchImageLayout) {
  basalt::ApriltagCacheDatasetOptions options;
  options.dataset_type = "x3_mcap";
  options.dataset_path = "/data/recording.mcap";
  options.x3_mcap_sensor_group = "right";
  options.x3_mcap_camera_order = {"back", "front"};
  options.x3_mcap_resize_ratio = 0.375;
  options.x3_downsample = 2;

  EXPECT_EQ(basalt::defaultApriltagCachePath(options),
            "/data/recording.apriltag_detections.x3_mcap.right."
            "back-front.r0p375.d2.csv");
  const auto metadata = basalt::apriltagCacheMetadata(options);
  EXPECT_EQ(metadata.at("dataset_type"), "x3_mcap");
  EXPECT_EQ(metadata.at("x3_mcap_sensor_group"), "right");
  EXPECT_EQ(metadata.at("x3_mcap_camera_order"), "back,front");
  EXPECT_EQ(metadata.at("x3_mcap_resize_ratio"), "0p375");
  EXPECT_EQ(metadata.at("x3_downsample"), "2");
}
