#include <gtest/gtest.h>

#include <basalt/io/marg_data_io.h>

#include <basalt/utils/keypoints.h>
#include <basalt/utils/vio_config.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

TEST(MargDataIo, MapperExportExcludesFeatureLocalMapByDefault) {
  const basalt::VioConfig config;
  EXPECT_FALSE(config.vio_feature_localmap_include_in_mapper_marg);
}

constexpr int64_t kTimestampNs = 123456789;
constexpr size_t kWidth = 96;
constexpr size_t kHeight = 64;

class TemporaryDirectory {
 public:
  TemporaryDirectory()
      : path(std::filesystem::temp_directory_path() /
             ("basalt_marg_data_io_" +
              std::to_string(std::chrono::steady_clock::now()
                                 .time_since_epoch()
                                 .count()))) {
    std::filesystem::create_directories(path);
  }

  ~TemporaryDirectory() { std::filesystem::remove_all(path); }

  std::filesystem::path path;
};

TEST(MargDataIo, MapperExportFeatureLocalMapLegacyOptInLoadsFromConfig) {
  TemporaryDirectory temp;
  const std::filesystem::path config_path = temp.path / "vio_config.json";

  basalt::VioConfig saved_config;
  saved_config.save(config_path.string());

  std::ifstream input(config_path);
  std::string document((std::istreambuf_iterator<char>(input)),
                       std::istreambuf_iterator<char>());
  input.close();
  const std::string marker = "\"config.vio_obs_std_dev\"";
  const size_t marker_pos = document.find(marker);
  ASSERT_NE(marker_pos, std::string::npos);
  document.insert(
      marker_pos,
      "\"config.vio_feature_localmap_include_in_mapper_marg\": true,\n");
  std::ofstream(config_path) << document;

  basalt::VioConfig loaded_config;
  loaded_config.load(config_path.string());
  EXPECT_TRUE(loaded_config.vio_feature_localmap_include_in_mapper_marg);
}

basalt::OpticalFlowResult::Ptr makeOpticalFlowResult() {
  auto result = std::make_shared<basalt::OpticalFlowResult>();
  result->t_ns = kTimestampNs;
  result->observations.resize(2);
  result->observations[0].emplace(42, Eigen::AffineCompact2f::Identity());
  result->input_images = std::make_shared<basalt::OpticalFlowInput>();
  result->input_images->t_ns = kTimestampNs;
  result->input_images->img_data.resize(2);

  for (size_t cam = 0; cam < 2; ++cam) {
    basalt::ImageData& data = result->input_images->img_data[cam];
    data.exposure = 0.001 * static_cast<double>(cam + 1);
    data.img =
        std::make_shared<basalt::ManagedImage<uint16_t>>(kWidth, kHeight);
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        const uint8_t value =
            static_cast<uint8_t>((2 * x + y + 17 * cam) % 256);
        (*data.img)(x, y) = static_cast<uint16_t>(value) << 8;
      }
    }
  }
  return result;
}

basalt::MargData::Ptr makeMargData(
    const basalt::OpticalFlowResult::Ptr& result) {
  auto data = std::make_shared<basalt::MargData>();
  data->kfs_all.insert(kTimestampNs);
  data->kfs_to_marg.insert(kTimestampNs);
  data->use_imu = true;
  data->opt_flow_res.push_back(result);
  return data;
}

std::filesystem::path saveRecord(const std::filesystem::path& directory,
                                 const basalt::MargDataSaverOptions& options,
                                 const basalt::OpticalFlowResult::Ptr& result) {
  {
    basalt::MargDataSaver saver(directory.string(), options);
    saver.in_marg_queue.push(makeMargData(result));
    saver.in_marg_queue.push(nullptr);
  }
  return directory / "images" / (std::to_string(kTimestampNs) + ".cereal");
}

TEST(MargDataIo, RawFormatRemainsPixelExact) {
  TemporaryDirectory temporary;
  const auto original = makeOpticalFlowResult();
  basalt::MargDataSaverOptions options;
  const std::filesystem::path record_path =
      saveRecord(temporary.path / "raw", options, original);

  const auto loaded = basalt::loadOpticalFlowResult(record_path.string());
  ASSERT_TRUE(loaded);
  ASSERT_TRUE(loaded->input_images);
  ASSERT_EQ(loaded->input_images->img_data.size(), 2u);
  EXPECT_EQ(loaded->t_ns, original->t_ns);
  EXPECT_EQ(loaded->observations.size(), original->observations.size());
  for (size_t cam = 0; cam < 2; ++cam) {
    const auto& expected = original->input_images->img_data[cam];
    const auto& actual = loaded->input_images->img_data[cam];
    ASSERT_TRUE(actual.img);
    EXPECT_DOUBLE_EQ(actual.exposure, expected.exposure);
    EXPECT_EQ(actual.img->w, expected.img->w);
    EXPECT_EQ(actual.img->h, expected.img->h);
    for (size_t i = 0; i < expected.img->size(); ++i) {
      ASSERT_EQ(actual.img->ptr[i], expected.img->ptr[i]);
    }
  }
}

TEST(MargDataIo, JpegFormatPreservesMetadataAndHighImageQuality) {
  TemporaryDirectory temporary;
  const auto original = makeOpticalFlowResult();
  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::Jpeg;
  options.jpeg_quality = 95;
  const std::filesystem::path jpeg_path =
      saveRecord(temporary.path / "jpeg", options, original);

  basalt::MargDataSaverOptions raw_options;
  const std::filesystem::path raw_path =
      saveRecord(temporary.path / "raw", raw_options, original);
  EXPECT_LT(std::filesystem::file_size(jpeg_path),
            std::filesystem::file_size(raw_path) / 2);

  const auto loaded = basalt::loadOpticalFlowResult(jpeg_path.string());
  ASSERT_TRUE(loaded);
  ASSERT_TRUE(loaded->input_images);
  ASSERT_EQ(loaded->input_images->img_data.size(), 2u);
  EXPECT_EQ(loaded->t_ns, original->t_ns);
  EXPECT_EQ(loaded->input_images->t_ns, original->input_images->t_ns);
  EXPECT_EQ(loaded->observations.size(), original->observations.size());
  ASSERT_EQ(loaded->observations[0].count(42), 1u);
  EXPECT_TRUE(loaded->observations[0].at(42).matrix().isApprox(
      original->observations[0].at(42).matrix()));

  for (size_t cam = 0; cam < 2; ++cam) {
    const auto& expected = original->input_images->img_data[cam];
    const auto& actual = loaded->input_images->img_data[cam];
    ASSERT_TRUE(actual.img);
    EXPECT_DOUBLE_EQ(actual.exposure, expected.exposure);
    ASSERT_EQ(actual.img->w, expected.img->w);
    ASSERT_EQ(actual.img->h, expected.img->h);

    double squared_error = 0.0;
    for (size_t i = 0; i < expected.img->size(); ++i) {
      EXPECT_EQ(actual.img->ptr[i] & 0xffu, 0u);
      const double difference = static_cast<double>(actual.img->ptr[i] >> 8) -
                                static_cast<double>(expected.img->ptr[i] >> 8);
      squared_error += difference * difference;
    }
    const double mse = squared_error / expected.img->size();
    const double psnr = 10.0 * std::log10(255.0 * 255.0 / mse);
    EXPECT_GT(psnr, 40.0);
  }
}

TEST(MargDataIo, LoaderAttachesJpegImagesToMargData) {
  TemporaryDirectory temporary;
  const auto original = makeOpticalFlowResult();
  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::Jpeg;
  saveRecord(temporary.path / "jpeg", options, original);

  tbb::concurrent_bounded_queue<basalt::MargData::Ptr> queue;
  queue.set_capacity(2);
  basalt::MargDataLoader loader;
  loader.out_marg_queue = &queue;
  loader.start((temporary.path / "jpeg").string(), true);

  basalt::MargData::Ptr loaded;
  queue.pop(loaded);
  ASSERT_TRUE(loaded);
  ASSERT_EQ(loaded->opt_flow_res.size(), 1u);
  ASSERT_TRUE(loaded->opt_flow_res[0]);
  ASSERT_TRUE(loaded->opt_flow_res[0]->input_images);
  ASSERT_EQ(loaded->opt_flow_res[0]->input_images->img_data.size(), 2u);
  EXPECT_TRUE(loaded->opt_flow_res[0]->input_images->img_data[0].img);
  queue.pop(loaded);
  EXPECT_FALSE(loaded);
}

TEST(MargDataIo, RejectsInvalidJpegQualityBeforeCreatingOutput) {
  TemporaryDirectory temporary;
  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::Jpeg;
  options.jpeg_quality = 0;
  const std::filesystem::path output = temporary.path / "invalid";
  EXPECT_THROW(basalt::MargDataSaver(output.string(), options),
               std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(output));
}

basalt::MapperFeatureFrame::Ptr makeMapperFeatureFrame() {
  auto frame = std::make_shared<basalt::MapperFeatureFrame>();
  frame->t_ns = kTimestampNs;
  frame->cameras.resize(2);
  for (size_t cam = 0; cam < frame->cameras.size(); ++cam) {
    auto& camera = frame->cameras[cam];
    camera.width = kWidth;
    camera.height = kHeight;
    basalt::MapperFeature feature;
    feature.x = 24.5f + static_cast<float>(cam);
    feature.y = 31.25f;
    feature.angle = 0.25f + static_cast<float>(cam);
    for (size_t i = 0; i < feature.descriptor.size(); ++i) {
      feature.descriptor[i] = static_cast<uint8_t>(i + 3 * cam);
    }
    camera.features.emplace_back(feature);
  }
  return frame;
}

TEST(MargDataIo, FeatureOnlyStoresNoImagesAndRoundTrips) {
  TemporaryDirectory temporary;
  const auto original = makeOpticalFlowResult();
  const auto features = makeMapperFeatureFrame();
  auto marg = makeMargData(original);
  marg->mapper_feature_res.emplace_back(features);

  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::MapperFeatures;
  const std::filesystem::path output = temporary.path / "features";
  {
    basalt::MargDataSaver saver(output.string(), options);
    saver.in_marg_queue.push(marg);
    saver.in_marg_queue.push(nullptr);
  }

  EXPECT_FALSE(std::filesystem::exists(output / "images"));
  EXPECT_TRUE(
      std::filesystem::is_regular_file(output / "features" / "manifest.json"));
  const std::filesystem::path record =
      output / "features" / (std::to_string(kTimestampNs) + ".cereal");
  ASSERT_TRUE(std::filesystem::is_regular_file(record));
  EXPECT_LT(std::filesystem::file_size(record),
            kWidth * kHeight * sizeof(uint16_t));

  const auto loaded = basalt::loadMapperFeatureFrame(record.string());
  ASSERT_TRUE(loaded);
  ASSERT_EQ(loaded->t_ns, features->t_ns);
  ASSERT_EQ(loaded->cameras.size(), features->cameras.size());
  for (size_t cam = 0; cam < loaded->cameras.size(); ++cam) {
    ASSERT_EQ(loaded->cameras[cam].features.size(), 1u);
    EXPECT_EQ(loaded->cameras[cam].width, kWidth);
    EXPECT_EQ(loaded->cameras[cam].height, kHeight);
    EXPECT_FLOAT_EQ(loaded->cameras[cam].features[0].x,
                    features->cameras[cam].features[0].x);
    EXPECT_FLOAT_EQ(loaded->cameras[cam].features[0].y,
                    features->cameras[cam].features[0].y);
    EXPECT_FLOAT_EQ(loaded->cameras[cam].features[0].angle,
                    features->cameras[cam].features[0].angle);
    EXPECT_EQ(loaded->cameras[cam].features[0].descriptor,
              features->cameras[cam].features[0].descriptor);
  }
}

TEST(MargDataIo, VioMapperTrackSidecarRoundTripsSeparately) {
  TemporaryDirectory temporary;
  auto marg = makeMargData(makeOpticalFlowResult());
  marg->mapper_track_packet = std::make_shared<basalt::VioMapperTrackPacket>();
  marg->mapper_track_packet->marginalization_t_ns = kTimestampNs;

  basalt::VioMapperTrack track;
  track.export_id = 7;
  track.vio_track_id = 42;
  track.host_tcid = basalt::TimeCamId(kTimestampNs, 0);
  track.p_c_host = Eigen::Vector3d(0.25, -0.1, 3.0);
  track.static_weight = 0.8;
  track.reprojection_rmse_px = 0.45;
  track.max_parallax_deg = 2.5;
  track.descriptor.set(3);
  track.descriptor.set(129);
  for (int index = 0; index < 3; ++index) {
    basalt::VioMapperTrackObservation observation;
    observation.tcid = basalt::TimeCamId(kTimestampNs + index, 0);
    observation.point_px = Eigen::Vector2d(20.0 + index, 30.0 - index);
    observation.descriptor = track.descriptor;
    observation.descriptor.flip(index);
    track.observations.emplace_back(std::move(observation));
  }
  track.observation_count = track.observations.size();
  marg->mapper_track_packet->tracks.emplace_back(track);

  basalt::MargDataSaverOptions options;
  options.save_vio_mapper_tracks = true;
  const std::filesystem::path output = temporary.path / "vio_tracks";
  {
    basalt::MargDataSaver saver(output.string(), options);
    saver.in_marg_queue.push(marg);
    saver.in_marg_queue.push(nullptr);
  }

  EXPECT_TRUE(std::filesystem::is_regular_file(output / "vio_tracks" /
                                               "manifest.json"));
  const std::filesystem::path record =
      output / "vio_tracks" / (std::to_string(kTimestampNs) + ".cereal");
  const auto loaded = basalt::loadVioMapperTrackPacket(record.string());
  ASSERT_TRUE(loaded);
  ASSERT_EQ(loaded->version, basalt::kVioMapperTracksFormatVersion);
  ASSERT_EQ(loaded->marginalization_t_ns, kTimestampNs);
  ASSERT_EQ(loaded->tracks.size(), 1u);
  const auto& loaded_track = loaded->tracks.front();
  EXPECT_EQ(loaded_track.export_id, track.export_id);
  EXPECT_EQ(loaded_track.vio_track_id, track.vio_track_id);
  EXPECT_EQ(loaded_track.host_tcid, track.host_tcid);
  EXPECT_TRUE(loaded_track.p_c_host.isApprox(track.p_c_host));
  EXPECT_DOUBLE_EQ(loaded_track.static_weight, track.static_weight);
  EXPECT_EQ(loaded_track.descriptor, track.descriptor);
  ASSERT_EQ(loaded_track.observations.size(), track.observations.size());
  for (size_t index = 0; index < track.observations.size(); ++index) {
    EXPECT_EQ(loaded_track.observations[index].tcid,
              track.observations[index].tcid);
    EXPECT_TRUE(loaded_track.observations[index].point_px.isApprox(
        track.observations[index].point_px));
    EXPECT_EQ(loaded_track.observations[index].descriptor,
              track.observations[index].descriptor);
  }

  tbb::concurrent_bounded_queue<basalt::MargData::Ptr> queue;
  queue.set_capacity(2);
  basalt::MargDataLoader loader;
  loader.out_marg_queue = &queue;
  loader.start(output.string(), false);
  basalt::MargData::Ptr loaded_marg;
  queue.pop(loaded_marg);
  ASSERT_TRUE(loaded_marg);
  EXPECT_FALSE(loaded_marg->mapper_track_packet);
  queue.pop(loaded_marg);
  EXPECT_FALSE(loaded_marg);
}

TEST(MargDataIo, FeatureRecordMatchesMapperDetectionExactly) {
  const auto flow = makeOpticalFlowResult();
  for (size_t cam = 0; cam < flow->input_images->img_data.size(); ++cam) {
    auto& image = *flow->input_images->img_data[cam].img;
    for (size_t y = 0; y < image.h; ++y) {
      for (size_t x = 0; x < image.w; ++x) {
        const uint16_t checker = ((x / 6 + y / 6 + cam) % 2) ? 0xffff : 0;
        image(x, y) = checker;
      }
    }
  }

  const auto features = basalt::detectMapperFeatures(
      kTimestampNs, flow->input_images, 100, nullptr);
  ASSERT_TRUE(features);
  ASSERT_EQ(features->cameras.size(), flow->input_images->img_data.size());
  for (size_t cam = 0; cam < features->cameras.size(); ++cam) {
    const auto& image = flow->input_images->img_data[cam].img;
    const auto view = image->Reinterpret<const uint16_t>();
    basalt::KeypointsData direct;
    basalt::detectKeypointsMapping(view, direct, 100, nullptr, cam);
    basalt::computeAngles(view, direct, true);
    basalt::computeDescriptors(view, direct);

    const basalt::KeypointsData restored =
        basalt::keypointsFromMapperFeatures(features->cameras[cam]);
    ASSERT_FALSE(restored.corners.empty());
    ASSERT_EQ(restored.corners.size(), direct.corners.size());
    ASSERT_EQ(restored.corner_descriptors.size(),
              direct.corner_descriptors.size());
    for (size_t i = 0; i < direct.corners.size(); ++i) {
      EXPECT_TRUE(restored.corners[i].isApprox(direct.corners[i], 1e-5));
      EXPECT_NEAR(restored.corner_angles[i], direct.corner_angles[i], 1e-6);
      EXPECT_EQ(restored.corner_descriptors[i], direct.corner_descriptors[i]);
    }
  }
}

TEST(MargDataIo, FeatureOnlyRejectsImageAttachingLoader) {
  TemporaryDirectory temporary;
  auto marg = makeMargData(makeOpticalFlowResult());
  marg->mapper_feature_res.emplace_back(makeMapperFeatureFrame());
  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::MapperFeatures;
  const std::filesystem::path output = temporary.path / "features";
  {
    basalt::MargDataSaver saver(output.string(), options);
    saver.in_marg_queue.push(marg);
    saver.in_marg_queue.push(nullptr);
  }

  basalt::MargDataLoader loader;
  EXPECT_THROW(loader.start(output.string(), true), std::invalid_argument);
}

TEST(MargDataIo, RejectsInvalidFeatureCoordinate) {
  TemporaryDirectory temporary;
  auto features = makeMapperFeatureFrame();
  features->cameras[0].features[0].x = static_cast<float>(kWidth);
  auto marg = makeMargData(makeOpticalFlowResult());
  marg->mapper_feature_res.emplace_back(features);
  basalt::MargDataSaverOptions options;
  options.image_encoding = basalt::MargDataImageEncoding::MapperFeatures;
  const std::filesystem::path output = temporary.path / "features";
  {
    basalt::MargDataSaver saver(output.string(), options);
    saver.in_marg_queue.push(marg);
    saver.in_marg_queue.push(nullptr);
  }
  const std::filesystem::path record =
      output / "features" / (std::to_string(kTimestampNs) + ".cereal");
  EXPECT_THROW(basalt::loadMapperFeatureFrame(record.string()),
               std::runtime_error);
}

TEST(MargDataIo, ReportsTruncatedJpegRecord) {
  TemporaryDirectory temporary;
  const std::filesystem::path path = temporary.path / "truncated.cereal";
  {
    std::ofstream stream(path, std::ios::binary);
    stream.write("BASALTJ1", 8);
  }
  EXPECT_THROW(basalt::loadOpticalFlowResult(path.string()),
               std::runtime_error);
}

}  // namespace
