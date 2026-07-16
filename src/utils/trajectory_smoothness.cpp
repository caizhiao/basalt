#include <basalt/utils/trajectory_smoothness.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace basalt {
namespace {

double percentile(const std::vector<double>& sorted, double percent) {
  const double index = percent * 0.01 * static_cast<double>(sorted.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(index));
  const size_t upper = static_cast<size_t>(std::ceil(index));
  const double alpha = index - static_cast<double>(lower);
  return (1.0 - alpha) * sorted[lower] + alpha * sorted[upper];
}

}  // namespace

TrajectorySmoothnessSeries analyzeTrajectorySmoothness(
    const PoseTrajectory& trajectory, double max_dt_factor) {
  if (trajectory.size() < 4) {
    throw std::invalid_argument(
        "trajectory smoothness requires at least four poses");
  }
  if (!(max_dt_factor > 1.0) || !std::isfinite(max_dt_factor)) {
    throw std::invalid_argument("max_dt_factor must be finite and greater than 1");
  }

  const size_t count = trajectory.size();
  std::vector<double> dt_s(count - 1);
  for (size_t i = 0; i + 1 < count; ++i) {
    const int64_t dt_ns = trajectory[i + 1].t_ns - trajectory[i].t_ns;
    if (dt_ns <= 0) {
      throw std::invalid_argument("trajectory timestamps must be increasing");
    }
    dt_s[i] = static_cast<double>(dt_ns) * 1e-9;
  }
  std::vector<double> sorted_dt = dt_s;
  std::sort(sorted_dt.begin(), sorted_dt.end());
  const size_t middle = sorted_dt.size() / 2;
  const double nominal_dt_s = sorted_dt.size() % 2 == 0
                                  ? 0.5 * (sorted_dt[middle - 1] +
                                           sorted_dt[middle])
                                  : sorted_dt[middle];

  const double nan = std::numeric_limits<double>::quiet_NaN();
  TrajectorySmoothnessSeries result;
  result.nominal_dt_s = nominal_dt_s;
  result.elapsed_s.resize(count);
  result.translation_residual_m.assign(count, nan);
  result.rotation_residual_deg.assign(count, nan);
  result.linear_acceleration_mps2.assign(count, nan);
  result.angular_acceleration_radps2.assign(count, nan);
  result.valid.assign(count, false);

  for (size_t i = 0; i < count; ++i) {
    result.elapsed_s[i] =
        static_cast<double>(trajectory[i].t_ns - trajectory.front().t_ns) *
        1e-9;
  }

  const double kRadToDeg = 180.0 / std::acos(-1.0);
  for (size_t i = 1; i + 1 < count; ++i) {
    const double previous_dt = dt_s[i - 1];
    const double current_dt = dt_s[i];
    if (previous_dt > max_dt_factor * nominal_dt_s ||
        current_dt > max_dt_factor * nominal_dt_s) {
      continue;
    }

    const Eigen::Vector3d previous_velocity =
        (trajectory[i].T_w_i.translation() -
         trajectory[i - 1].T_w_i.translation()) /
        previous_dt;
    const Eigen::Vector3d current_velocity =
        (trajectory[i + 1].T_w_i.translation() -
         trajectory[i].T_w_i.translation()) /
        current_dt;
    result.translation_residual_m[i] =
        ((trajectory[i + 1].T_w_i.translation() -
          trajectory[i].T_w_i.translation()) -
         previous_velocity * current_dt)
            .norm();
    result.linear_acceleration_mps2[i] =
        (current_velocity - previous_velocity).norm() /
        (0.5 * (previous_dt + current_dt));

    const Sophus::SO3d& previous_rotation = trajectory[i - 1].T_w_i.so3();
    const Sophus::SO3d& current_rotation = trajectory[i].T_w_i.so3();
    const Sophus::SO3d& next_rotation = trajectory[i + 1].T_w_i.so3();
    const Eigen::Vector3d previous_omega_body =
        (previous_rotation.inverse() * current_rotation).log() / previous_dt;
    const Eigen::Vector3d previous_omega_world =
        previous_rotation * previous_omega_body;
    const Eigen::Vector3d previous_omega_current_body =
        current_rotation.inverse() * previous_omega_world;
    const Eigen::Vector3d current_omega_body =
        (current_rotation.inverse() * next_rotation).log() / current_dt;
    const Eigen::Vector3d current_omega_world =
        current_rotation * current_omega_body;
    const Sophus::SO3d predicted_delta =
        Sophus::SO3d::exp(previous_omega_current_body * current_dt);
    const Sophus::SO3d actual_delta =
        current_rotation.inverse() * next_rotation;
    result.rotation_residual_deg[i] =
        (predicted_delta.inverse() * actual_delta).log().norm() * kRadToDeg;
    result.angular_acceleration_radps2[i] =
        (current_omega_world - previous_omega_world).norm() /
        (0.5 * (previous_dt + current_dt));
    result.valid[i] = true;
  }
  return result;
}

TrajectoryMetricStatistics trajectoryMetricStatistics(
    const std::vector<double>& values, const std::vector<bool>& valid) {
  if (values.size() != valid.size()) {
    throw std::invalid_argument("metric values and validity sizes differ");
  }
  std::vector<double> selected;
  selected.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (valid[i] && std::isfinite(values[i])) selected.push_back(values[i]);
  }
  if (selected.size() < 2) {
    throw std::invalid_argument("fewer than two valid smoothness samples");
  }
  std::sort(selected.begin(), selected.end());
  TrajectoryMetricStatistics result;
  result.count = selected.size();
  result.median = percentile(selected, 50.0);
  result.p95 = percentile(selected, 95.0);
  result.p99 = percentile(selected, 99.0);
  result.max = selected.back();
  const double sum_squares =
      std::inner_product(selected.begin(), selected.end(), selected.begin(),
                         0.0);
  result.rms = std::sqrt(sum_squares / static_cast<double>(selected.size()));
  return result;
}

}  // namespace basalt
