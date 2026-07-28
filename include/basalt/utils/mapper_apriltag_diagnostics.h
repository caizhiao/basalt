/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include <Eigen/StdVector>

#include <basalt/utils/mapper_trajectory.h>
#include <basalt/vi_estimator/nfr_mapper.h>
#include <basalt/calibration/calibration.hpp>

namespace basalt {

struct MapperApriltagWorldCorners {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double tag_size_m = 0.0;
  std::array<Eigen::Vector3d, 4> corners_w;
};

using MapperApriltagWorldCornerMap =
    Eigen::aligned_map<int, MapperApriltagWorldCorners>;

MapperApriltagWorldCornerMap loadMapperApriltagWorldCornersCsv(
    const std::string& path);

class MapperApriltagDiagnostics {
 public:
  MapperApriltagDiagnostics(
      const Calibration<double>& calibration,
      const Eigen::aligned_vector<MapperApriltagObservation>& observations,
      std::string output_directory);

  void loadVioBaseline(const std::string& corners_path,
                       const PoseTrajectory& vio_trajectory);

  void markVioBaselineUnavailable(const std::string& corners_path,
                                  const std::string& reason);

  void captureMapper(const std::string& stage, const NfrMapper& mapper,
                     std::optional<int> accepted_iteration = std::nullopt);

  void captureTrajectory(const std::string& stage,
                         const PoseTrajectory& trajectory,
                         const NfrMapper& mapper);

  void write(bool enabled, const std::string& disabled_reason = "") const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace basalt
