/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <basalt/utils/mapper_trajectory.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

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

}  // namespace basalt
