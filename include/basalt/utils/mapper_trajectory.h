/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include <Eigen/StdVector>
#include <sophus/se3.hpp>

namespace basalt {

struct TimedPose {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int64_t t_ns = 0;
  Sophus::SE3d T_w_i;
};

using PoseTrajectory =
    std::vector<TimedPose, Eigen::aligned_allocator<TimedPose>>;

constexpr int64_t kMapperTrajectoryTimestampToleranceNs = 1000;

struct MapperTrajectorySmoothingOptions {
  int64_t knot_interval_ns = 50000000;
  double position_std_dev_m = 0.01;
  double rotation_std_dev_rad = 0.017453292519943295;
  double keyframe_position_std_dev_m = 0.005;
  double keyframe_rotation_std_dev_rad = 0.008726646259971648;
  double linear_accel_std_dev_mps2 = 15.0;
  double angular_accel_std_dev_radps2 = 25.0;
  double pose_huber_delta = 3.0;
  // Zero keeps acceleration regularization quadratic; positive enables Huber.
  double accel_huber_delta = 0.0;
  double max_dt_factor = 1.5;
  int max_iterations = 30;
  bool startup_trimming_enabled = true;
  int64_t startup_stable_window_ns = 1000000000;
  double startup_translation_jump_threshold_m = 0.03;
  double startup_rotation_jump_threshold_deg = 3.0;
};

struct MapperTrajectorySmoothingDiagnostics {
  size_t segment_count = 0;
  size_t optimized_segment_count = 0;
  size_t passthrough_segment_count = 0;
  size_t iteration_count = 0;
  bool converged = false;
  double initial_objective = 0.0;
  double final_objective = 0.0;
  double translation_rms_deviation_m = 0.0;
  double translation_max_deviation_m = 0.0;
  double rotation_rms_deviation_deg = 0.0;
  double rotation_max_deviation_deg = 0.0;
  double input_translation_p95_m = 0.0;
  double output_translation_p95_m = 0.0;
  double input_rotation_p95_deg = 0.0;
  double output_rotation_p95_deg = 0.0;
  size_t input_jump_count = 0;
  size_t output_jump_count = 0;
};

struct MapperTrajectoryResamplingDiagnostics {
  std::string method = "source_rate";
  size_t source_pose_count = 0;
  size_t requested_timestamp_count = 0;
  size_t written_pose_count = 0;
  size_t skipped_before_range = 0;
  size_t skipped_after_range = 0;
  size_t skipped_gap = 0;
  size_t spline_sampled_pose_count = 0;
  size_t se3_interpolated_pose_count = 0;
  std::string startup_trim_status = "not_evaluated";
  bool startup_stable_window_found = false;
  size_t startup_trimmed_pose_count = 0;
  int64_t startup_original_start_t_ns = 0;
  int64_t startup_kept_start_t_ns = 0;
};

struct MapperTrajectoryProducts {
  PoseTrajectory vio_rate;
  PoseTrajectory image_rate;
  MapperTrajectorySmoothingDiagnostics smoothing;
  MapperTrajectoryResamplingDiagnostics resampling;
};

PoseTrajectory readTumTrajectory(std::istream& is,
                                 const std::string& source_name);
PoseTrajectory loadTumTrajectory(const std::string& path);

std::vector<int64_t> readNanosecondTimestamps(std::istream& is,
                                              const std::string& source_name);
std::vector<int64_t> loadNanosecondTimestamps(const std::string& path);

void writeTumTrajectory(std::ostream& os, const PoseTrajectory& trajectory);
void writeEurocTrajectory(std::ostream& os, const PoseTrajectory& trajectory);
void saveTumTrajectory(const std::string& path,
                       const PoseTrajectory& trajectory);
void saveEurocTrajectory(const std::string& path,
                         const PoseTrajectory& trajectory);

PoseTrajectory recoverFullRateTrajectory(
    const PoseTrajectory& vio_trajectory,
    const PoseTrajectory& optimized_keyframes,
    int64_t timestamp_tolerance_ns = kMapperTrajectoryTimestampToleranceNs,
    size_t* num_anchors_used = nullptr);

PoseTrajectory smoothMapperTrajectory(
    const PoseTrajectory& recovered_trajectory,
    const PoseTrajectory& optimized_keyframes,
    const MapperTrajectorySmoothingOptions& options = {},
    MapperTrajectorySmoothingDiagnostics* diagnostics = nullptr);

MapperTrajectoryProducts buildMapperTrajectories(
    const PoseTrajectory& recovered_trajectory,
    const PoseTrajectory& optimized_keyframes,
    const std::vector<int64_t>& target_timestamps, bool smoothing_enabled,
    const MapperTrajectorySmoothingOptions& options = {});

}  // namespace basalt
