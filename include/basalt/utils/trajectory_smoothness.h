#pragma once

#include <cstddef>
#include <vector>

#include <basalt/utils/mapper_trajectory.h>

namespace basalt {

struct TrajectorySmoothnessSeries {
  double nominal_dt_s = 0.0;
  std::vector<double> elapsed_s;
  std::vector<double> translation_residual_m;
  std::vector<double> rotation_residual_deg;
  std::vector<double> linear_acceleration_mps2;
  std::vector<double> angular_acceleration_radps2;
  std::vector<bool> valid;
};

struct TrajectoryMetricStatistics {
  size_t count = 0;
  double median = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double rms = 0.0;
  double max = 0.0;
};

TrajectorySmoothnessSeries analyzeTrajectorySmoothness(
    const PoseTrajectory& trajectory, double max_dt_factor = 1.5);

TrajectoryMetricStatistics trajectoryMetricStatistics(
    const std::vector<double>& values, const std::vector<bool>& valid);

}  // namespace basalt
