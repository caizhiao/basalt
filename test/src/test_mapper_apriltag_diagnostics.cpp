#include <basalt/utils/mapper_apriltag_diagnostics.h>

#include <chrono>
#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace {

constexpr double kTagSizeM = 0.5;

struct FixtureData {
  basalt::Calibration<double> calibration;
  basalt::VioConfig config;
  basalt::NfrMapper mapper;

  FixtureData() : calibration(makeCalibration()), mapper(calibration, config) {
    mapper.getFramePoses().emplace(
        1000, basalt::PoseStateWithLin<double>(1000, Sophus::SE3d()));

    basalt::MapperApriltagState state;
    state.size_m = kTagSizeM;
    state.T_w_tag =
        Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-0.25, -0.25, 4.0));
    mapper.apriltag_states.emplace(7, state);

    basalt::MapperApriltagObservation observation;
    observation.t_ns = 1000;
    observation.cam_id = 0;
    observation.tag_id = 7;
    observation.tag_size_m = kTagSizeM;
    const std::array<Eigen::Vector3d, 4> local = {
        Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(kTagSizeM, 0, 0),
        Eigen::Vector3d(kTagSizeM, kTagSizeM, 0),
        Eigen::Vector3d(0, kTagSizeM, 0)};
    for (size_t corner = 0; corner < local.size(); ++corner) {
      Eigen::Vector4d p_c;
      p_c << state.T_w_tag * local[corner], 1.0;
      if (!calibration.intrinsics[0].project(p_c,
                                             observation.corners_px[corner])) {
        throw std::runtime_error("synthetic projection failed");
      }
    }
    mapper.apriltag_observations.push_back(observation);
  }

  static basalt::Calibration<double> makeCalibration() {
    basalt::Calibration<double> calibration;
    Eigen::Vector4d intrinsics;
    intrinsics << 200.0, 200.0, 320.0, 240.0;
    basalt::GenericCamera<double> camera =
        basalt::GenericCamera<double>::fromString("pinhole");
    camera.variant = basalt::PinholeCamera<double>(intrinsics);
    calibration.intrinsics.push_back(camera);
    calibration.T_i_c.emplace_back();
    calibration.resolution.emplace_back(640, 480);
    return calibration;
  }
};

std::filesystem::path temporaryDirectory() {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("basalt_mapper_apriltag_diagnostics_" + std::to_string(nonce));
  std::filesystem::create_directories(path);
  return path;
}

void writeCorners(const std::filesystem::path& path,
                  const basalt::MapperApriltagState& state) {
  std::ofstream stream(path);
  stream << "tag_id,tag_size_m,corner_idx,x_w,y_w,z_w\n";
  const std::array<Eigen::Vector3d, 4> local = {
      Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(kTagSizeM, 0, 0),
      Eigen::Vector3d(kTagSizeM, kTagSizeM, 0),
      Eigen::Vector3d(0, kTagSizeM, 0)};
  for (size_t corner = 0; corner < local.size(); ++corner) {
    const Eigen::Vector3d value = state.T_w_tag * local[corner];
    stream << "7," << kTagSizeM << ',' << corner << ',' << value.x() << ','
           << value.y() << ',' << value.z() << '\n';
  }
}

}  // namespace

TEST(MapperApriltagDiagnostics, WritesRawStageAndGroupedStatistics) {
  FixtureData data;
  const std::filesystem::path directory = temporaryDirectory();
  const std::filesystem::path corners_path = directory / "corners.csv";
  writeCorners(corners_path, data.mapper.apriltag_states.at(7));

  basalt::MapperApriltagObservation revisit =
      data.mapper.apriltag_observations.front();
  revisit.t_ns += 31000000000LL;
  revisit.cam_id = 1;
  data.mapper.apriltag_observations.push_back(revisit);

  basalt::PoseTrajectory trajectory = {{1000, Sophus::SE3d()}};
  basalt::MapperApriltagDiagnostics diagnostics(
      data.calibration, data.mapper.apriltag_observations, directory.string());
  diagnostics.loadVioBaseline(corners_path.string(), trajectory);
  diagnostics.captureMapper("exact", data.mapper);

  data.mapper.getFramePoses().at(1000) = basalt::PoseStateWithLin<double>(
      1000, Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(0.2, 0, 0)));
  diagnostics.captureMapper("perturbed", data.mapper, 2);
  diagnostics.write(true);

  std::ifstream report_stream(directory /
                              "mapper_apriltag_reprojection_diagnostics.json");
  const nlohmann::json report = nlohmann::json::parse(report_stream);
  EXPECT_EQ(report.at("format"),
            "basalt_mapper_apriltag_reprojection_diagnostics_v1");
  ASSERT_EQ(report.at("tag_observations").size(), 1);
  const auto& observation_summary = report.at("tag_observations").at(0);
  EXPECT_EQ(observation_summary.at("tag_id"), 7);
  EXPECT_EQ(observation_summary.at("frame_count"), 2);
  EXPECT_TRUE(observation_summary.at("long_range_revisit").get<bool>());
  EXPECT_DOUBLE_EQ(observation_summary.at("time_span_s").get<double>(), 31.0);
  ASSERT_EQ(observation_summary.at("by_camera").size(), 2);
  EXPECT_EQ(observation_summary.at("by_camera").at(0).at("cam_id"), 0);
  ASSERT_EQ(report.at("snapshots").size(), 3);
  const auto& exact = report.at("snapshots").at(1);
  EXPECT_EQ(exact.at("stage"), "exact");
  EXPECT_LT(exact.at("scopes")
                .at("all_mapper_tags")
                .at("overall")
                .at("rmse_px")
                .get<double>(),
            1e-12);
  const auto& perturbed = report.at("snapshots").at(2);
  EXPECT_EQ(perturbed.at("accepted_iteration"), 2);
  EXPECT_GT(perturbed.at("scopes")
                .at("vio_common_tags")
                .at("overall")
                .at("rmse_px")
                .get<double>(),
            1.0);
  EXPECT_EQ(perturbed.at("scopes")
                .at("all_mapper_tags")
                .at("overall")
                .at("over_5_px"),
            4);
  EXPECT_EQ(perturbed.at("scopes").at("all_mapper_tags").at("by_tag").size(),
            1);
  EXPECT_TRUE(std::filesystem::file_size(
                  directory / "mapper_apriltag_reprojection_diagnostics.csv") >
              100);
  std::filesystem::remove_all(directory);
}

TEST(MapperApriltagDiagnostics, WritesDisabledReportAndCsvHeader) {
  FixtureData data;
  const std::filesystem::path directory = temporaryDirectory();
  basalt::MapperApriltagDiagnostics diagnostics(
      data.calibration, data.mapper.apriltag_observations, directory.string());
  diagnostics.markVioBaselineUnavailable("missing.csv", "not found");
  diagnostics.write(false, "mapper AprilTag factors are disabled");

  std::ifstream report_stream(directory /
                              "mapper_apriltag_reprojection_diagnostics.json");
  const nlohmann::json report = nlohmann::json::parse(report_stream);
  EXPECT_FALSE(report.at("enabled").get<bool>());
  EXPECT_EQ(report.at("snapshots").size(), 0);
  std::ifstream csv_stream(directory /
                           "mapper_apriltag_reprojection_diagnostics.csv");
  std::string header;
  ASSERT_TRUE(std::getline(csv_stream, header));
  EXPECT_NE(header.find("robust_apriltag_cost"), std::string::npos);
  std::filesystem::remove_all(directory);
}

TEST(MapperApriltagDiagnostics, RejectsIncompleteCornerCsv) {
  const std::filesystem::path directory = temporaryDirectory();
  const std::filesystem::path path = directory / "incomplete.csv";
  {
    std::ofstream stream(path);
    stream << "tag_id,tag_size_m,corner_idx,x_w,y_w,z_w\n"
              "7,0.5,0,0,0,4\n";
  }
  EXPECT_THROW(basalt::loadMapperApriltagWorldCornersCsv(path.string()),
               std::runtime_error);
  std::filesystem::remove_all(directory);
}


TEST(MapperApriltagOptimization, FixedTagRemovesGaugeAndCorrectsFramePose) {
  FixtureData data;
  data.mapper.config.mapper_apriltag_enabled = true;
  data.mapper.config.mapper_use_lm = true;
  data.mapper.getFramePoses().at(1000) = basalt::PoseStateWithLin<double>(
      1000,
      Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.01, -0.02, 0.01)),
                     Eigen::Vector3d(0.1, -0.05, 0.02)));
  const Sophus::SE3d fixed_tag = data.mapper.apriltag_states.at(7).T_w_tag;

  basalt::MapperOptimizationOptions options;
  options.fixed_apriltag_id = 7;
  options.apriltag_weight = 4.0;
  options.apriltag_huber_thresh_px = 6.0;
  data.mapper.optimize(10, options);

  EXPECT_LT((fixed_tag.inverse() *
             data.mapper.apriltag_states.at(7).T_w_tag)
                .log()
                .norm(),
            1e-12);
  EXPECT_LT(data.mapper.getFramePoses().at(1000).getPose().log().norm(), 1e-3);
}
