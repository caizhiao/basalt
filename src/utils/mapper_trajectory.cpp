/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <basalt/utils/mapper_trajectory.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#include <basalt/optimization/accumulator.h>
#include <basalt/spline/rd_spline.h>
#include <basalt/spline/so3_spline.h>
#include <basalt/utils/trajectory_smoothness.h>

namespace basalt {
namespace {

void validateTrajectory(const PoseTrajectory& trajectory,
                        const std::string& name) {
  if (trajectory.empty()) {
    throw std::runtime_error(name + " is empty");
  }

  for (size_t i = 0; i < trajectory.size(); ++i) {
    const TimedPose& pose = trajectory[i];
    if (!pose.T_w_i.matrix().allFinite()) {
      throw std::runtime_error(name + " contains a non-finite pose at index " +
                               std::to_string(i));
    }
    if (i > 0 && trajectory[i - 1].t_ns >= pose.t_ns) {
      throw std::runtime_error(name +
                               " timestamps must be strictly increasing");
    }
  }
}

uint64_t timestampDistance(int64_t lhs, int64_t rhs) {
  const uint64_t lhs_unsigned = static_cast<uint64_t>(lhs);
  const uint64_t rhs_unsigned = static_cast<uint64_t>(rhs);
  return lhs >= rhs ? lhs_unsigned - rhs_unsigned : rhs_unsigned - lhs_unsigned;
}

size_t findMatchingPose(const PoseTrajectory& trajectory, int64_t t_ns,
                        int64_t tolerance_ns) {
  auto it = std::lower_bound(trajectory.begin(), trajectory.end(), t_ns,
                             [](const TimedPose& pose, int64_t timestamp) {
                               return pose.t_ns < timestamp;
                             });

  size_t best_index = trajectory.size();
  uint64_t best_distance = std::numeric_limits<uint64_t>::max();

  if (it != trajectory.end()) {
    best_index = static_cast<size_t>(std::distance(trajectory.begin(), it));
    best_distance = timestampDistance(it->t_ns, t_ns);
  }
  if (it != trajectory.begin()) {
    const auto prev = std::prev(it);
    const uint64_t distance = timestampDistance(prev->t_ns, t_ns);
    if (distance < best_distance) {
      best_index = static_cast<size_t>(std::distance(trajectory.begin(), prev));
      best_distance = distance;
    }
  }

  if (best_index == trajectory.size() ||
      best_distance > static_cast<uint64_t>(tolerance_ns)) {
    std::ostringstream os;
    os << "No VIO trajectory pose within " << tolerance_ns
       << " ns of mapper keyframe " << t_ns;
    throw std::runtime_error(os.str());
  }
  return best_index;
}

void writeTimestamp(std::ostream& os, int64_t t_ns) {
  int64_t seconds = t_ns / 1000000000LL;
  int64_t nanoseconds = t_ns % 1000000000LL;
  if (nanoseconds < 0) {
    --seconds;
    nanoseconds += 1000000000LL;
  }
  os << seconds << '.' << std::setfill('0') << std::setw(9) << nanoseconds
     << std::setfill(' ');
}

void ensureWritable(const std::ofstream& os, const std::string& path) {
  if (!os.is_open()) {
    throw std::runtime_error("Unable to open trajectory output: " + path);
  }
}

}  // namespace

PoseTrajectory readTumTrajectory(std::istream& is,
                                 const std::string& source_name) {
  PoseTrajectory trajectory;
  std::string line;
  size_t line_number = 0;

  while (std::getline(is, line)) {
    ++line_number;
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') continue;

    std::istringstream line_stream(line);
    long double timestamp_s;
    double tx, ty, tz, qx, qy, qz, qw;
    if (!(line_stream >> timestamp_s >> tx >> ty >> tz >> qx >> qy >> qz >>
          qw)) {
      throw std::runtime_error(source_name +
                               ": malformed TUM trajectory line " +
                               std::to_string(line_number));
    }

    std::string trailing;
    if (line_stream >> trailing) {
      throw std::runtime_error(source_name +
                               ": unexpected data on TUM trajectory line " +
                               std::to_string(line_number));
    }

    if (!std::isfinite(timestamp_s) || !std::isfinite(tx) ||
        !std::isfinite(ty) || !std::isfinite(tz) || !std::isfinite(qx) ||
        !std::isfinite(qy) || !std::isfinite(qz) || !std::isfinite(qw)) {
      throw std::runtime_error(source_name +
                               ": non-finite value on TUM trajectory line " +
                               std::to_string(line_number));
    }

    constexpr long double kNsPerSecond = 1000000000.0L;
    const long double timestamp_ns = timestamp_s * kNsPerSecond;
    if (timestamp_ns <
            static_cast<long double>(std::numeric_limits<int64_t>::min()) ||
        timestamp_ns >
            static_cast<long double>(std::numeric_limits<int64_t>::max())) {
      throw std::runtime_error(source_name +
                               ": timestamp is outside int64 nanosecond range");
    }

    Eigen::Quaterniond quaternion(qw, qx, qy, qz);
    const double quaternion_norm = quaternion.norm();
    if (!std::isfinite(quaternion_norm) || quaternion_norm < 1e-12) {
      throw std::runtime_error(source_name +
                               ": invalid quaternion on TUM trajectory line " +
                               std::to_string(line_number));
    }
    quaternion.normalize();

    TimedPose pose;
    pose.t_ns = static_cast<int64_t>(std::llround(timestamp_ns));
    pose.T_w_i = Sophus::SE3d(quaternion, Eigen::Vector3d(tx, ty, tz));
    trajectory.emplace_back(std::move(pose));
  }

  validateTrajectory(trajectory, source_name);
  return trajectory;
}

PoseTrajectory loadTumTrajectory(const std::string& path) {
  std::ifstream is(path);
  if (!is.is_open()) {
    throw std::runtime_error("Unable to open VIO trajectory: " + path);
  }
  return readTumTrajectory(is, path);
}

std::vector<int64_t> readNanosecondTimestamps(std::istream& is,
                                              const std::string& source_name) {
  std::vector<int64_t> timestamps;
  std::string line;
  size_t line_number = 0;
  while (std::getline(is, line)) {
    ++line_number;
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') continue;

    std::istringstream line_stream(line);
    int64_t t_ns = 0;
    if (!(line_stream >> t_ns)) {
      throw std::runtime_error(source_name + ": malformed timestamp line " +
                               std::to_string(line_number));
    }
    std::string trailing;
    if (line_stream >> trailing) {
      throw std::runtime_error(source_name +
                               ": unexpected data on timestamp line " +
                               std::to_string(line_number));
    }
    if (!timestamps.empty() && timestamps.back() >= t_ns) {
      throw std::runtime_error(source_name +
                               ": timestamps must be strictly increasing");
    }
    timestamps.emplace_back(t_ns);
  }
  if (timestamps.empty()) {
    throw std::runtime_error(source_name + " contains no timestamps");
  }
  return timestamps;
}

std::vector<int64_t> loadNanosecondTimestamps(const std::string& path) {
  std::ifstream is(path);
  if (!is.is_open()) {
    throw std::runtime_error("Unable to open image timestamps: " + path);
  }
  return readNanosecondTimestamps(is, path);
}

void writeTumTrajectory(std::ostream& os, const PoseTrajectory& trajectory) {
  validateTrajectory(trajectory, "TUM output trajectory");
  os << "# timestamp tx ty tz qx qy qz qw\n";
  for (const TimedPose& timed_pose : trajectory) {
    const Sophus::SE3d& pose = timed_pose.T_w_i;
    const Eigen::Quaterniond q = pose.unit_quaternion();
    writeTimestamp(os, timed_pose.t_ns);
    os << ' ' << std::scientific << std::setprecision(18)
       << pose.translation().x() << ' ' << pose.translation().y() << ' '
       << pose.translation().z() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z()
       << ' ' << q.w() << '\n';
  }
}

void writeEurocTrajectory(std::ostream& os, const PoseTrajectory& trajectory) {
  validateTrajectory(trajectory, "EuRoC output trajectory");
  os << "#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w "
        "[],q_RS_x [],q_RS_y [],q_RS_z []\n";
  for (const TimedPose& timed_pose : trajectory) {
    const Sophus::SE3d& pose = timed_pose.T_w_i;
    const Eigen::Quaterniond q = pose.unit_quaternion();
    os << timed_pose.t_ns << ',' << std::scientific << std::setprecision(18)
       << pose.translation().x() << ',' << pose.translation().y() << ','
       << pose.translation().z() << ',' << q.w() << ',' << q.x() << ',' << q.y()
       << ',' << q.z() << '\n';
  }
}

void saveTumTrajectory(const std::string& path,
                       const PoseTrajectory& trajectory) {
  std::ofstream os(path);
  ensureWritable(os, path);
  writeTumTrajectory(os, trajectory);
  if (!os) throw std::runtime_error("Failed to write trajectory: " + path);
}

void saveEurocTrajectory(const std::string& path,
                         const PoseTrajectory& trajectory) {
  std::ofstream os(path);
  ensureWritable(os, path);
  writeEurocTrajectory(os, trajectory);
  if (!os) throw std::runtime_error("Failed to write trajectory: " + path);
}

PoseTrajectory recoverFullRateTrajectory(
    const PoseTrajectory& vio_trajectory,
    const PoseTrajectory& optimized_keyframes, int64_t timestamp_tolerance_ns,
    size_t* num_anchors_used) {
  if (timestamp_tolerance_ns < 0) {
    throw std::runtime_error(
        "Trajectory timestamp tolerance must be nonnegative");
  }
  validateTrajectory(vio_trajectory, "VIO trajectory");
  validateTrajectory(optimized_keyframes, "optimized keyframe trajectory");
  if (optimized_keyframes.size() < 2) {
    throw std::runtime_error(
        "At least two optimized keyframes are required to recover a "
        "trajectory");
  }

  struct CorrectionAnchor {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    size_t vio_index;
    Sophus::SE3d correction;
    Sophus::SE3d optimized_pose;
  };
  std::vector<CorrectionAnchor, Eigen::aligned_allocator<CorrectionAnchor>>
      anchors;
  anchors.reserve(optimized_keyframes.size());

  for (const TimedPose& keyframe : optimized_keyframes) {
    const bool before_vio =
        keyframe.t_ns < vio_trajectory.front().t_ns &&
        timestampDistance(keyframe.t_ns, vio_trajectory.front().t_ns) >
            static_cast<uint64_t>(timestamp_tolerance_ns);
    const bool after_vio =
        keyframe.t_ns > vio_trajectory.back().t_ns &&
        timestampDistance(keyframe.t_ns, vio_trajectory.back().t_ns) >
            static_cast<uint64_t>(timestamp_tolerance_ns);
    if (before_vio || after_vio) continue;

    const size_t vio_index =
        findMatchingPose(vio_trajectory, keyframe.t_ns, timestamp_tolerance_ns);
    if (!anchors.empty() && anchors.back().vio_index >= vio_index) {
      throw std::runtime_error(
          "Mapper keyframes do not map uniquely to increasing VIO poses");
    }

    const Sophus::SE3d correction =
        keyframe.T_w_i * vio_trajectory[vio_index].T_w_i.inverse();
    anchors.push_back({vio_index, correction, keyframe.T_w_i});
  }

  if (anchors.size() < 2) {
    throw std::runtime_error(
        "Fewer than two mapper keyframes overlap the VIO trajectory");
  }
  if (num_anchors_used) *num_anchors_used = anchors.size();

  PoseTrajectory recovered = vio_trajectory;
  size_t segment = 0;
  for (size_t i = 0; i < recovered.size(); ++i) {
    while (segment + 1 < anchors.size() && i > anchors[segment + 1].vio_index) {
      ++segment;
    }

    if (i <= anchors.front().vio_index) {
      recovered[i].T_w_i = anchors.front().correction * vio_trajectory[i].T_w_i;
    } else if (i >= anchors.back().vio_index) {
      recovered[i].T_w_i = anchors.back().correction * vio_trajectory[i].T_w_i;
    } else if (i == anchors[segment].vio_index) {
      recovered[i].T_w_i = anchors[segment].optimized_pose;
    } else if (i == anchors[segment + 1].vio_index) {
      recovered[i].T_w_i = anchors[segment + 1].optimized_pose;
    } else {
      const int64_t t0_ns = vio_trajectory[anchors[segment].vio_index].t_ns;
      const int64_t t1_ns = vio_trajectory[anchors[segment + 1].vio_index].t_ns;
      const double alpha = static_cast<double>(vio_trajectory[i].t_ns - t0_ns) /
                           static_cast<double>(t1_ns - t0_ns);
      const Sophus::SE3d& C0 = anchors[segment].correction;
      const Sophus::SE3d& C1 = anchors[segment + 1].correction;
      const Sophus::SE3d correction =
          C0 * Sophus::SE3d::exp(alpha * (C0.inverse() * C1).log());
      recovered[i].T_w_i = correction * vio_trajectory[i].T_w_i;
    }
  }

  for (const CorrectionAnchor& anchor : anchors) {
    recovered[anchor.vio_index].T_w_i = anchor.optimized_pose;
  }

  validateTrajectory(recovered, "recovered full-rate trajectory");
  return recovered;
}

namespace {

constexpr int kSmoothingSplineOrder = 5;
constexpr size_t kMinimumSmoothingSegmentPoses = 8;
constexpr double kRadiansToDegrees = 57.295779513082320876;

using PositionSpline = RdSpline<3, kSmoothingSplineOrder, double>;
using OrientationSpline = So3Spline<kSmoothingSplineOrder, double>;
using Matrix36 = Eigen::Matrix<double, 3, 6>;

struct TrajectorySpline {
  TrajectorySpline(int64_t knot_interval_ns, int64_t start_time_ns)
      : position(knot_interval_ns, start_time_ns),
        orientation(knot_interval_ns, start_time_ns) {}

  PositionSpline position;
  OrientationSpline orientation;
};

struct SegmentFitResult {
  size_t iterations = 0;
  bool converged = false;
  double initial_objective = 0.0;
  double final_objective = 0.0;
};

double huberWeight(double residual_norm, double std_dev, double delta) {
  const double normalized = residual_norm / std_dev;
  const double robust_weight = normalized > delta ? delta / normalized : 1.0;
  return robust_weight / (std_dev * std_dev);
}

double huberCost(double residual_norm, double std_dev, double delta) {
  const double normalized = residual_norm / std_dev;
  if (normalized <= delta) return 0.5 * normalized * normalized;
  return delta * (normalized - 0.5 * delta);
}

Sophus::SE3d interpolateTrajectoryPose(const PoseTrajectory& trajectory,
                                       size_t begin, size_t end, int64_t t_ns) {
  if (t_ns <= trajectory[begin].t_ns) return trajectory[begin].T_w_i;
  if (t_ns >= trajectory[end - 1].t_ns) return trajectory[end - 1].T_w_i;

  auto upper =
      std::lower_bound(trajectory.begin() + static_cast<std::ptrdiff_t>(begin),
                       trajectory.begin() + static_cast<std::ptrdiff_t>(end),
                       t_ns, [](const TimedPose& pose, int64_t timestamp) {
                         return pose.t_ns < timestamp;
                       });
  if (upper->t_ns == t_ns) return upper->T_w_i;
  const auto lower = std::prev(upper);
  const double alpha = static_cast<double>(t_ns - lower->t_ns) /
                       static_cast<double>(upper->t_ns - lower->t_ns);
  const Eigen::Vector3d translation =
      (1.0 - alpha) * lower->T_w_i.translation() +
      alpha * upper->T_w_i.translation();
  const Sophus::SO3d rotation =
      lower->T_w_i.so3() *
      Sophus::SO3d::exp(
          alpha * (lower->T_w_i.so3().inverse() * upper->T_w_i.so3()).log());
  return Sophus::SE3d(rotation, translation);
}

TrajectorySpline initializeSpline(const PoseTrajectory& trajectory,
                                  size_t begin, size_t end,
                                  int64_t knot_interval_ns) {
  const int64_t start_time_ns = trajectory[begin].t_ns;
  const int64_t duration_ns = trajectory[end - 1].t_ns - start_time_ns;
  const size_t spline_intervals =
      static_cast<size_t>(duration_ns / knot_interval_ns) + 1;
  const size_t num_knots = spline_intervals + kSmoothingSplineOrder - 1;
  const int center = (kSmoothingSplineOrder - 1) / 2;

  TrajectorySpline spline(knot_interval_ns, start_time_ns);
  spline.position.resize(num_knots);
  spline.orientation.resize(num_knots);
  for (size_t knot = 0; knot < num_knots; ++knot) {
    const int64_t offset =
        (static_cast<int64_t>(knot) - center) * knot_interval_ns;
    const int64_t sample_time_ns = std::clamp(
        start_time_ns + offset, start_time_ns, trajectory[end - 1].t_ns);
    const Sophus::SE3d pose =
        interpolateTrajectoryPose(trajectory, begin, end, sample_time_ns);
    spline.position.getKnot(static_cast<int>(knot)) = pose.translation();
    spline.orientation.getKnot(static_cast<int>(knot)) = pose.so3();
  }
  return spline;
}

void addPositionResidual(SparseHashAccumulator<double>& accumulator,
                         const PositionSpline::JacobianStruct& jacobian,
                         const Eigen::Vector3d& residual, double weight) {
  std::array<Matrix36, kSmoothingSplineOrder> jacobians;
  for (int i = 0; i < kSmoothingSplineOrder; ++i) {
    jacobians[i].setZero();
    jacobians[i].template topLeftCorner<3, 3>() =
        jacobian.d_val_d_knot[i] * Eigen::Matrix3d::Identity();
    const int index = 6 * static_cast<int>(jacobian.start_idx + i);
    accumulator.addB<6>(index, weight * jacobians[i].transpose() * residual);
  }
  for (int i = 0; i < kSmoothingSplineOrder; ++i) {
    const int row = 6 * static_cast<int>(jacobian.start_idx + i);
    for (int j = 0; j < kSmoothingSplineOrder; ++j) {
      const int column = 6 * static_cast<int>(jacobian.start_idx + j);
      accumulator.addH<6, 6>(row, column,
                             weight * jacobians[i].transpose() * jacobians[j]);
    }
  }
}

void addOrientationResidual(SparseHashAccumulator<double>& accumulator,
                            const OrientationSpline::JacobianStruct& jacobian,
                            const Eigen::Vector3d& residual, double weight) {
  std::array<Matrix36, kSmoothingSplineOrder> jacobians;
  for (int i = 0; i < kSmoothingSplineOrder; ++i) {
    jacobians[i].setZero();
    jacobians[i].template bottomRightCorner<3, 3>() = jacobian.d_val_d_knot[i];
    const int index = 6 * static_cast<int>(jacobian.start_idx + i);
    accumulator.addB<6>(index, weight * jacobians[i].transpose() * residual);
  }
  for (int i = 0; i < kSmoothingSplineOrder; ++i) {
    const int row = 6 * static_cast<int>(jacobian.start_idx + i);
    for (int j = 0; j < kSmoothingSplineOrder; ++j) {
      const int column = 6 * static_cast<int>(jacobian.start_idx + j);
      accumulator.addH<6, 6>(row, column,
                             weight * jacobians[i].transpose() * jacobians[j]);
    }
  }
}

Eigen::Vector3d orientationResidual(
    const OrientationSpline& spline, int64_t t_ns,
    const Sophus::SO3d& measured_orientation,
    OrientationSpline::JacobianStruct* jacobian = nullptr) {
  const Sophus::SO3d orientation = spline.evaluate(t_ns, jacobian);
  const Eigen::Vector3d residual =
      (orientation * measured_orientation.inverse()).log();
  if (jacobian) {
    Eigen::Matrix3d left_jacobian;
    Sophus::leftJacobianSO3(residual, left_jacobian);
    for (auto& knot_jacobian : jacobian->d_val_d_knot)
      knot_jacobian = left_jacobian * knot_jacobian;
  }
  return residual;
}

void addPoseLinearization(SparseHashAccumulator<double>& accumulator,
                          const TrajectorySpline& spline,
                          const TimedPose& measurement,
                          double position_std_dev_m,
                          double rotation_std_dev_rad, double huber_delta,
                          bool robust = true) {
  PositionSpline::JacobianStruct position_jacobian;
  const Eigen::Vector3d position_residual =
      spline.position.evaluate(measurement.t_ns, &position_jacobian) -
      measurement.T_w_i.translation();
  addPositionResidual(
      accumulator, position_jacobian, position_residual,
      robust ? huberWeight(position_residual.norm(), position_std_dev_m,
                           huber_delta)
             : 1.0 / (position_std_dev_m * position_std_dev_m));

  OrientationSpline::JacobianStruct orientation_jacobian;
  const Eigen::Vector3d orientation_residual =
      orientationResidual(spline.orientation, measurement.t_ns,
                          measurement.T_w_i.so3(), &orientation_jacobian);
  addOrientationResidual(accumulator, orientation_jacobian,
                         orientation_residual,
                         robust
                             ? huberWeight(orientation_residual.norm(),
                                           rotation_std_dev_rad, huber_delta)
                             : 1.0 / (rotation_std_dev_rad *
                                      rotation_std_dev_rad));
}

void addAccelerationLinearization(
    SparseHashAccumulator<double>& accumulator, const TrajectorySpline& spline,
    int64_t t_ns, const MapperTrajectorySmoothingOptions& options) {
  PositionSpline::JacobianStruct position_jacobian;
  const Eigen::Vector3d linear_acceleration =
      spline.position.acceleration(t_ns, &position_jacobian);
  const double linear_accel_weight =
      options.accel_huber_delta > 0.0
          ? huberWeight(linear_acceleration.norm(),
                        options.linear_accel_std_dev_mps2,
                        options.accel_huber_delta)
          : 1.0 / (options.linear_accel_std_dev_mps2 *
                   options.linear_accel_std_dev_mps2);
  addPositionResidual(accumulator, position_jacobian, linear_acceleration,
                      linear_accel_weight);

  OrientationSpline::JacobianStruct orientation_jacobian;
  const Eigen::Vector3d angular_acceleration =
      spline.orientation.accelerationBody(t_ns, &orientation_jacobian);
  const double angular_accel_weight =
      options.accel_huber_delta > 0.0
          ? huberWeight(angular_acceleration.norm(),
                        options.angular_accel_std_dev_radps2,
                        options.accel_huber_delta)
          : 1.0 / (options.angular_accel_std_dev_radps2 *
                   options.angular_accel_std_dev_radps2);
  addOrientationResidual(accumulator, orientation_jacobian,
                         angular_acceleration, angular_accel_weight);
}

std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>> segmentAnchors(
    const PoseTrajectory& optimized_keyframes, int64_t begin_t_ns,
    int64_t end_t_ns) {
  std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>> anchors;
  for (const TimedPose& pose : optimized_keyframes) {
    if (pose.t_ns >= begin_t_ns && pose.t_ns <= end_t_ns)
      anchors.push_back(pose);
  }
  return anchors;
}

double poseObjective(const TrajectorySpline& spline,
                     const TimedPose& measurement, double position_std_dev_m,
                     double rotation_std_dev_rad, double huber_delta,
                     bool robust = true) {
  const Eigen::Vector3d position_residual =
      spline.position.evaluate(measurement.t_ns) -
      measurement.T_w_i.translation();
  const Eigen::Vector3d orientation_residual = orientationResidual(
      spline.orientation, measurement.t_ns, measurement.T_w_i.so3());
  const double position_norm = position_residual.norm() / position_std_dev_m;
  const double rotation_norm =
      orientation_residual.norm() / rotation_std_dev_rad;
  return robust
             ? huberCost(position_residual.norm(), position_std_dev_m,
                         huber_delta) +
                   huberCost(orientation_residual.norm(),
                             rotation_std_dev_rad, huber_delta)
             : 0.5 * (position_norm * position_norm +
                      rotation_norm * rotation_norm);
}

double segmentObjective(
    const TrajectorySpline& spline, const PoseTrajectory& trajectory,
    size_t begin, size_t end,
    const std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>>& anchors,
    const MapperTrajectorySmoothingOptions& options) {
  double objective = 0.0;
  for (size_t i = begin; i < end; ++i) {
    objective +=
        poseObjective(spline, trajectory[i], options.position_std_dev_m,
                      options.rotation_std_dev_rad, options.pose_huber_delta);
    const double linear_accel_norm =
        spline.position.acceleration(trajectory[i].t_ns).norm();
    const double angular_accel_norm =
        spline.orientation.accelerationBody(trajectory[i].t_ns).norm();
    if (options.accel_huber_delta > 0.0) {
      objective += huberCost(linear_accel_norm,
                             options.linear_accel_std_dev_mps2,
                             options.accel_huber_delta);
      objective += huberCost(angular_accel_norm,
                             options.angular_accel_std_dev_radps2,
                             options.accel_huber_delta);
    } else {
      const double normalized_linear =
          linear_accel_norm / options.linear_accel_std_dev_mps2;
      const double normalized_angular =
          angular_accel_norm / options.angular_accel_std_dev_radps2;
      objective += 0.5 * (normalized_linear * normalized_linear +
                          normalized_angular * normalized_angular);
    }
  }
  for (const TimedPose& anchor : anchors) {
    objective += poseObjective(
        spline, anchor, options.keyframe_position_std_dev_m,
        options.keyframe_rotation_std_dev_rad, options.pose_huber_delta,
        false);
  }
  objective += poseObjective(
      spline, trajectory[begin], options.keyframe_position_std_dev_m,
      options.keyframe_rotation_std_dev_rad, options.pose_huber_delta, false);
  objective += poseObjective(
      spline, trajectory[end - 1], options.keyframe_position_std_dev_m,
      options.keyframe_rotation_std_dev_rad, options.pose_huber_delta, false);
  return objective;
}

void linearizeSegment(
    SparseHashAccumulator<double>& accumulator, const TrajectorySpline& spline,
    const PoseTrajectory& trajectory, size_t begin, size_t end,
    const std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>>& anchors,
    const MapperTrajectorySmoothingOptions& options) {
  accumulator.reset(6 * static_cast<int>(spline.position.numKnots()));
  for (size_t i = begin; i < end; ++i) {
    addPoseLinearization(
        accumulator, spline, trajectory[i], options.position_std_dev_m,
        options.rotation_std_dev_rad, options.pose_huber_delta);
    addAccelerationLinearization(accumulator, spline, trajectory[i].t_ns,
                                 options);
  }
  for (const TimedPose& anchor : anchors) {
    addPoseLinearization(
        accumulator, spline, anchor, options.keyframe_position_std_dev_m,
        options.keyframe_rotation_std_dev_rad, options.pose_huber_delta,
        false);
  }
  addPoseLinearization(accumulator, spline, trajectory[begin],
                       options.keyframe_position_std_dev_m,
                       options.keyframe_rotation_std_dev_rad,
                       options.pose_huber_delta, false);
  addPoseLinearization(accumulator, spline, trajectory[end - 1],
                       options.keyframe_position_std_dev_m,
                       options.keyframe_rotation_std_dev_rad,
                       options.pose_huber_delta, false);
}

using PositionKnots = Eigen::aligned_vector<Eigen::Vector3d>;
using OrientationKnots = Eigen::aligned_vector<Sophus::SO3d>;

void backupKnots(const TrajectorySpline& spline, PositionKnots& positions,
                 OrientationKnots& orientations) {
  positions.clear();
  orientations.clear();
  positions.reserve(spline.position.numKnots());
  orientations.reserve(spline.orientation.getKnots().size());
  for (size_t i = 0; i < spline.position.numKnots(); ++i) {
    positions.push_back(spline.position.getKnot(static_cast<int>(i)));
    orientations.push_back(spline.orientation.getKnot(static_cast<int>(i)));
  }
}

void restoreKnots(TrajectorySpline& spline, const PositionKnots& positions,
                  const OrientationKnots& orientations) {
  for (size_t i = 0; i < positions.size(); ++i) {
    spline.position.getKnot(static_cast<int>(i)) = positions[i];
    spline.orientation.getKnot(static_cast<int>(i)) = orientations[i];
  }
}

void applyIncrement(TrajectorySpline& spline,
                    const Eigen::VectorXd& increment) {
  for (size_t i = 0; i < spline.position.numKnots(); ++i) {
    const Eigen::Vector3d translation_increment =
        increment.segment<3>(6 * static_cast<int>(i));
    const Eigen::Vector3d rotation_increment =
        increment.segment<3>(6 * static_cast<int>(i) + 3);
    spline.position.getKnot(static_cast<int>(i)) -= translation_increment;
    spline.orientation.getKnot(static_cast<int>(i)) =
        Sophus::SO3d::exp(-rotation_increment) *
        spline.orientation.getKnot(static_cast<int>(i));
  }
}

SegmentFitResult fitSegment(
    TrajectorySpline& spline, const PoseTrajectory& trajectory, size_t begin,
    size_t end,
    const std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>>& anchors,
    const MapperTrajectorySmoothingOptions& options) {
  SegmentFitResult result;
  double objective =
      segmentObjective(spline, trajectory, begin, end, anchors, options);
  result.initial_objective = objective;
  double lambda = 1e-4;

  for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
    SparseHashAccumulator<double> accumulator;
    linearizeSegment(accumulator, spline, trajectory, begin, end, anchors,
                     options);
    accumulator.setup_solver();
    const Eigen::VectorXd diagonal = accumulator.Hdiagonal().cwiseAbs();
    PositionKnots backup_positions;
    OrientationKnots backup_orientations;
    backupKnots(spline, backup_positions, backup_orientations);

    bool accepted = false;
    double accepted_max_increment = 0.0;
    double accepted_objective = objective;
    for (int trial = 0; trial < 8; ++trial) {
      Eigen::VectorXd damping = lambda * diagonal;
      damping.array() += 1e-9;
      const Eigen::VectorXd increment = accumulator.solve(&damping);
      if (!increment.allFinite()) {
        throw std::runtime_error(
            "Trajectory smoothing produced a non-finite increment");
      }
      restoreKnots(spline, backup_positions, backup_orientations);
      applyIncrement(spline, increment);
      const double proposed_objective =
          segmentObjective(spline, trajectory, begin, end, anchors, options);
      if (std::isfinite(proposed_objective) &&
          proposed_objective <= objective) {
        accepted = true;
        accepted_max_increment = increment.lpNorm<Eigen::Infinity>();
        accepted_objective = proposed_objective;
        lambda = std::max(1e-12, lambda / 3.0);
        break;
      }
      lambda = std::min(1e12, lambda * 10.0);
    }
    if (!accepted) {
      restoreKnots(spline, backup_positions, backup_orientations);
      throw std::runtime_error(
          "Trajectory smoothing failed to find a decreasing LM step");
    }

    ++result.iterations;
    const double objective_reduction = objective - accepted_objective;
    objective = accepted_objective;
    if (accepted_max_increment < 1e-5 ||
        objective_reduction <= 1e-7 * (1.0 + objective)) {
      result.converged = true;
      break;
    }
  }
  result.final_objective = objective;
  return result;
}

void validateSmoothingOptions(const MapperTrajectorySmoothingOptions& options) {
  const std::array<double, 10> positive_values = {
      options.position_std_dev_m,
      options.rotation_std_dev_rad,
      options.keyframe_position_std_dev_m,
      options.keyframe_rotation_std_dev_rad,
      options.linear_accel_std_dev_mps2,
      options.angular_accel_std_dev_radps2,
      options.pose_huber_delta,
      options.max_dt_factor,
      options.startup_translation_jump_threshold_m,
      options.startup_rotation_jump_threshold_deg};
  if (options.knot_interval_ns <= 0 || options.max_iterations <= 0 ||
      options.startup_stable_window_ns <= 0 ||
      !std::isfinite(options.accel_huber_delta) ||
      options.accel_huber_delta < 0.0) {
    throw std::invalid_argument(
        "Trajectory smoothing intervals and iteration count must be positive");
  }
  for (double value : positive_values) {
    if (!(value > 0.0) || !std::isfinite(value)) {
      throw std::invalid_argument(
          "Trajectory smoothing scales must be finite and positive");
    }
  }
  if (!(options.max_dt_factor > 1.0)) {
    throw std::invalid_argument(
        "Trajectory smoothing max_dt_factor must be greater than one");
  }
}

size_t stableStartupIndex(const PoseTrajectory& trajectory,
                          const MapperTrajectorySmoothingOptions& options,
                          MapperTrajectoryResamplingDiagnostics& diagnostics) {
  diagnostics.startup_original_start_t_ns = trajectory.front().t_ns;
  diagnostics.startup_kept_start_t_ns = trajectory.front().t_ns;
  if (!options.startup_trimming_enabled) {
    diagnostics.startup_trim_status = "disabled";
    return 0;
  }
  if (trajectory.size() < 4 ||
      trajectory.back().t_ns - trajectory.front().t_ns <
          options.startup_stable_window_ns) {
    diagnostics.startup_trim_status = "insufficient_duration";
    return 0;
  }

  const TrajectorySmoothnessSeries smoothness =
      analyzeTrajectorySmoothness(trajectory, options.max_dt_factor);
  const int64_t max_gap_ns = static_cast<int64_t>(
      std::llround(options.max_dt_factor * smoothness.nominal_dt_s * 1e9));
  std::vector<size_t> issue_prefix(trajectory.size() + 1, 0);
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const bool gap = i + 1 < trajectory.size() &&
                     trajectory[i + 1].t_ns - trajectory[i].t_ns > max_gap_ns;
    const bool jump = smoothness.valid[i] &&
                      (smoothness.translation_residual_m[i] >
                           options.startup_translation_jump_threshold_m ||
                       smoothness.rotation_residual_deg[i] >
                           options.startup_rotation_jump_threshold_deg);
    issue_prefix[i + 1] = issue_prefix[i] + (gap || jump ? 1 : 0);
  }

  for (size_t start = 0; start < trajectory.size(); ++start) {
    if (trajectory[start].t_ns > std::numeric_limits<int64_t>::max() -
                                     options.startup_stable_window_ns) {
      break;
    }
    const int64_t window_end_t_ns =
        trajectory[start].t_ns + options.startup_stable_window_ns;
    const auto window_end = std::lower_bound(
        trajectory.begin() + static_cast<std::ptrdiff_t>(start),
        trajectory.end(), window_end_t_ns,
        [](const TimedPose& pose, int64_t t_ns) { return pose.t_ns < t_ns; });
    if (window_end == trajectory.end()) break;
    const size_t end = static_cast<size_t>(window_end - trajectory.begin());
    if (issue_prefix[end] == issue_prefix[start]) {
      diagnostics.startup_stable_window_found = true;
      diagnostics.startup_trimmed_pose_count = start;
      diagnostics.startup_kept_start_t_ns = trajectory[start].t_ns;
      diagnostics.startup_trim_status =
          start == 0 ? "stable_from_start" : "trimmed";
      return start;
    }
  }

  diagnostics.startup_trim_status = "no_stable_window";
  return 0;
}

double medianTimeStepSeconds(const PoseTrajectory& trajectory) {
  std::vector<double> time_steps;
  time_steps.reserve(trajectory.size() - 1);
  for (size_t i = 1; i < trajectory.size(); ++i) {
    time_steps.push_back(
        static_cast<double>(trajectory[i].t_ns - trajectory[i - 1].t_ns) *
        1e-9);
  }
  std::sort(time_steps.begin(), time_steps.end());
  const size_t middle = time_steps.size() / 2;
  return time_steps.size() % 2 == 0
             ? 0.5 * (time_steps[middle - 1] + time_steps[middle])
             : time_steps[middle];
}

size_t jumpCount(const TrajectorySmoothnessSeries& smoothness) {
  size_t count = 0;
  for (size_t i = 0; i < smoothness.valid.size(); ++i) {
    if (smoothness.valid[i] && (smoothness.translation_residual_m[i] > 0.03 ||
                                smoothness.rotation_residual_deg[i] > 3.0)) {
      ++count;
    }
  }
  return count;
}

size_t validSmoothnessSampleCount(
    const TrajectorySmoothnessSeries& smoothness) {
  return static_cast<size_t>(
      std::count(smoothness.valid.begin(), smoothness.valid.end(), true));
}

void populateDiagnostics(const PoseTrajectory& input,
                         const PoseTrajectory& output,
                         MapperTrajectorySmoothingDiagnostics& diagnostics) {
  double translation_squared_sum = 0.0;
  double rotation_squared_sum = 0.0;
  for (size_t i = 0; i < input.size(); ++i) {
    const double translation_deviation =
        (output[i].T_w_i.translation() - input[i].T_w_i.translation()).norm();
    const double rotation_deviation_deg =
        (input[i].T_w_i.so3().inverse() * output[i].T_w_i.so3()).log().norm() *
        kRadiansToDegrees;
    translation_squared_sum += translation_deviation * translation_deviation;
    rotation_squared_sum += rotation_deviation_deg * rotation_deviation_deg;
    diagnostics.translation_max_deviation_m = std::max(
        diagnostics.translation_max_deviation_m, translation_deviation);
    diagnostics.rotation_max_deviation_deg = std::max(
        diagnostics.rotation_max_deviation_deg, rotation_deviation_deg);
  }
  diagnostics.translation_rms_deviation_m =
      std::sqrt(translation_squared_sum / input.size());
  diagnostics.rotation_rms_deviation_deg =
      std::sqrt(rotation_squared_sum / input.size());

  const TrajectorySmoothnessSeries input_smoothness =
      analyzeTrajectorySmoothness(input);
  const TrajectorySmoothnessSeries output_smoothness =
      analyzeTrajectorySmoothness(output);
  if (validSmoothnessSampleCount(input_smoothness) >= 2) {
    diagnostics.input_translation_p95_m =
        trajectoryMetricStatistics(input_smoothness.translation_residual_m,
                                   input_smoothness.valid)
            .p95;
    diagnostics.input_rotation_p95_deg =
        trajectoryMetricStatistics(input_smoothness.rotation_residual_deg,
                                   input_smoothness.valid)
            .p95;
  }
  if (validSmoothnessSampleCount(output_smoothness) >= 2) {
    diagnostics.output_translation_p95_m =
        trajectoryMetricStatistics(output_smoothness.translation_residual_m,
                                   output_smoothness.valid)
            .p95;
    diagnostics.output_rotation_p95_deg =
        trajectoryMetricStatistics(output_smoothness.rotation_residual_deg,
                                   output_smoothness.valid)
            .p95;
  }
  diagnostics.input_jump_count = jumpCount(input_smoothness);
  diagnostics.output_jump_count = jumpCount(output_smoothness);
}

}  // namespace

MapperTrajectoryProducts buildMapperTrajectories(
    const PoseTrajectory& recovered_trajectory,
    const PoseTrajectory& optimized_keyframes,
    const std::vector<int64_t>& target_timestamps, bool smoothing_enabled,
    const MapperTrajectorySmoothingOptions& options) {
  validateTrajectory(recovered_trajectory, "recovered mapper trajectory");
  validateTrajectory(optimized_keyframes, "optimized keyframe trajectory");
  validateSmoothingOptions(options);
  if (recovered_trajectory.size() < 2) {
    throw std::invalid_argument(
        "Trajectory resampling requires at least two poses");
  }
  for (size_t i = 1; i < target_timestamps.size(); ++i) {
    if (target_timestamps[i - 1] >= target_timestamps[i]) {
      throw std::invalid_argument(
          "Target image timestamps must be strictly increasing");
    }
  }

  struct SegmentModel {
    size_t begin = 0;
    size_t end = 0;
    std::unique_ptr<TrajectorySpline> spline;
  };

  MapperTrajectoryProducts products;
  products.vio_rate = recovered_trajectory;
  products.smoothing.converged = true;
  products.resampling.source_pose_count = recovered_trajectory.size();
  products.resampling.requested_timestamp_count = target_timestamps.size();

  const double nominal_dt_s = medianTimeStepSeconds(recovered_trajectory);
  const int64_t max_gap_ns = static_cast<int64_t>(
      std::llround(options.max_dt_factor * nominal_dt_s * 1e9));
  std::vector<SegmentModel> segments;

  size_t segment_begin = 0;
  while (segment_begin < recovered_trajectory.size()) {
    size_t segment_end = segment_begin + 1;
    while (segment_end < recovered_trajectory.size() &&
           recovered_trajectory[segment_end].t_ns -
                   recovered_trajectory[segment_end - 1].t_ns <=
               max_gap_ns) {
      ++segment_end;
    }

    SegmentModel model;
    model.begin = segment_begin;
    model.end = segment_end;
    ++products.smoothing.segment_count;
    const int64_t duration_ns = recovered_trajectory[segment_end - 1].t_ns -
                                recovered_trajectory[segment_begin].t_ns;
    const bool can_optimize =
        smoothing_enabled &&
        segment_end - segment_begin >= kMinimumSmoothingSegmentPoses &&
        duration_ns >= 2 * options.knot_interval_ns;
    if (!can_optimize) {
      ++products.smoothing.passthrough_segment_count;
    } else {
      model.spline = std::make_unique<TrajectorySpline>(
          initializeSpline(recovered_trajectory, segment_begin, segment_end,
                           options.knot_interval_ns));
      const auto anchors = segmentAnchors(
          optimized_keyframes, recovered_trajectory[segment_begin].t_ns,
          recovered_trajectory[segment_end - 1].t_ns);
      const SegmentFitResult fit =
          fitSegment(*model.spline, recovered_trajectory, segment_begin,
                     segment_end, anchors, options);
      ++products.smoothing.optimized_segment_count;
      products.smoothing.iteration_count += fit.iterations;
      products.smoothing.converged =
          products.smoothing.converged && fit.converged;
      products.smoothing.initial_objective += fit.initial_objective;
      products.smoothing.final_objective += fit.final_objective;

      for (size_t i = segment_begin; i < segment_end; ++i) {
        products.vio_rate[i].T_w_i = Sophus::SE3d(
            model.spline->orientation.evaluate(recovered_trajectory[i].t_ns),
            model.spline->position.evaluate(recovered_trajectory[i].t_ns));
      }
    }
    segments.emplace_back(std::move(model));
    segment_begin = segment_end;
  }

  validateTrajectory(products.vio_rate, "mapper VIO-rate trajectory");
  populateDiagnostics(recovered_trajectory, products.vio_rate,
                      products.smoothing);

  if (target_timestamps.empty()) {
    products.image_rate = products.vio_rate;
    products.resampling.method = "source_rate";
    products.resampling.written_pose_count = products.image_rate.size();
    products.resampling.startup_trim_status = "not_applicable_source_rate";
    products.resampling.startup_original_start_t_ns =
        products.image_rate.front().t_ns;
    products.resampling.startup_kept_start_t_ns =
        products.image_rate.front().t_ns;
    return products;
  }

  size_t segment_index = 0;
  products.image_rate.reserve(target_timestamps.size());
  std::vector<bool> spline_sampled;
  spline_sampled.reserve(target_timestamps.size());
  for (const int64_t t_ns : target_timestamps) {
    if (t_ns < recovered_trajectory.front().t_ns) {
      ++products.resampling.skipped_before_range;
      continue;
    }
    if (t_ns > recovered_trajectory.back().t_ns) {
      ++products.resampling.skipped_after_range;
      continue;
    }
    while (segment_index < segments.size() &&
           t_ns > recovered_trajectory[segments[segment_index].end - 1].t_ns) {
      ++segment_index;
    }
    if (segment_index == segments.size()) {
      ++products.resampling.skipped_after_range;
      continue;
    }

    const SegmentModel& segment = segments[segment_index];
    if (t_ns < recovered_trajectory[segment.begin].t_ns) {
      ++products.resampling.skipped_gap;
      continue;
    }

    TimedPose pose;
    pose.t_ns = t_ns;
    if (segment.spline) {
      pose.T_w_i = Sophus::SE3d(segment.spline->orientation.evaluate(t_ns),
                                segment.spline->position.evaluate(t_ns));
      ++products.resampling.spline_sampled_pose_count;
      spline_sampled.push_back(true);
    } else {
      pose.T_w_i = interpolateTrajectoryPose(products.vio_rate, segment.begin,
                                             segment.end, t_ns);
      ++products.resampling.se3_interpolated_pose_count;
      spline_sampled.push_back(false);
    }
    products.image_rate.emplace_back(std::move(pose));
  }

  if (products.image_rate.empty()) {
    throw std::runtime_error(
        "No target image timestamps fall within supported trajectory "
        "segments");
  }
  validateTrajectory(products.image_rate, "mapper image-rate trajectory");

  const size_t startup_trim_count =
      stableStartupIndex(products.image_rate, options, products.resampling);
  if (startup_trim_count > 0) {
    const size_t trimmed_spline_count = static_cast<size_t>(
        std::count(spline_sampled.begin(),
                   spline_sampled.begin() +
                       static_cast<std::ptrdiff_t>(startup_trim_count),
                   true));
    products.resampling.spline_sampled_pose_count -= trimmed_spline_count;
    products.resampling.se3_interpolated_pose_count -=
        startup_trim_count - trimmed_spline_count;
    products.image_rate.erase(
        products.image_rate.begin(),
        products.image_rate.begin() +
            static_cast<std::ptrdiff_t>(startup_trim_count));
  }
  products.resampling.written_pose_count = products.image_rate.size();
  if (products.resampling.spline_sampled_pose_count > 0 &&
      products.resampling.se3_interpolated_pose_count > 0) {
    products.resampling.method = "continuous_spline_with_se3_fallback";
  } else if (products.resampling.spline_sampled_pose_count > 0) {
    products.resampling.method = "continuous_spline";
  } else {
    products.resampling.method = "se3_interpolation";
  }
  return products;
}

PoseTrajectory smoothMapperTrajectory(
    const PoseTrajectory& recovered_trajectory,
    const PoseTrajectory& optimized_keyframes,
    const MapperTrajectorySmoothingOptions& options,
    MapperTrajectorySmoothingDiagnostics* diagnostics) {
  MapperTrajectoryProducts products = buildMapperTrajectories(
      recovered_trajectory, optimized_keyframes, {}, true, options);
  if (diagnostics) *diagnostics = products.smoothing;
  return products.vio_rate;
}

}  // namespace basalt
