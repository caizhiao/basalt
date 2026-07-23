#include <gtest/gtest.h>

#include <basalt/io/marg_data_io.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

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
