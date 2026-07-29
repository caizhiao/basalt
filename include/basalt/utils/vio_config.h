/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#pragma once

#include <array>
#include <string>
#include <vector>

#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/feature_mask.h>

namespace basalt {

enum class LinearizationType { ABS_QR, ABS_SC, REL_SC };

struct X3VirtualDsCameraConfig {
  int width = 0;
  int height = 0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double xi = 0.0;
  double alpha = 0.0;
};

// Basalt convention: T_imu_cam0 maps points from physical cam0 (back) to IMU.
struct X3McapImuCam0Config {
  bool configured = false;
  double px = 0.0;
  double py = 0.0;
  double pz = 0.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double qw = 1.0;
};

// Source/destination dimensions of the centered crop used by X3 video mode.
struct X3McapCalibrationCropConfig {
  bool configured = false;
  double src_width = 0.0;
  double src_height = 0.0;
  double dst_width = 0.0;
  double dst_height = 0.0;
};

// Continuous-time IMU noise parameters, following the Kalibr convention.
struct X3McapImuNoiseConfig {
  bool configured = false;
  std::array<double, 3> accel_noise_std{};
  std::array<double, 3> gyro_noise_std{};
  std::array<double, 3> accel_bias_std{};
  std::array<double, 3> gyro_bias_std{};
};

struct VioConfig {
  VioConfig();
  void load(const std::string& filename);
  void save(const std::string& filename);
  bool isApriltagIdAllowed(int tag_id) const;

  std::string optical_flow_type;
  std::string optical_flow_rig_mode;
  int optical_flow_detection_grid_size;
  float optical_flow_max_recovered_dist2;
  int optical_flow_pattern;
  int optical_flow_max_iterations;
  int optical_flow_levels;
  float optical_flow_epipolar_error;
  int optical_flow_skip_frames;
  // Seed frame-to-frame tracking with the calibrated gyro rotation supplied
  // by the dataset frontend.
  bool optical_flow_imu_prediction;
  FeatureMaskPolygons feature_exclusion_polygons_normalized;
  FeatureMaskPaths feature_exclusion_mask_paths;
  double feature_exclusion_margin_px;

  LinearizationType vio_linearization_type;
  bool vio_sqrt_marg;

  int vio_max_states;
  int vio_max_kfs;
  int vio_min_frames_after_kf;
  float vio_new_kf_keypoints_thresh;
  bool vio_debug;
  bool vio_extended_logging;

  //  double vio_outlier_threshold;
  //  int vio_filter_iteration;
  int vio_max_iterations;

  double vio_obs_std_dev;
  double vio_obs_huber_thresh;
  double vio_reprojection_outlier_threshold_px;
  // Reject coherent moving-object tracks against the IMU-propagated state
  // before they enter the sliding window.
  bool vio_imu_consistency_enabled;
  double vio_imu_consistency_std_px;
  double vio_imu_consistency_chi2_thresh;
  double vio_track_static_ema;
  double vio_track_min_static_weight;
  int vio_camera_reliability_min_inliers;
  double vio_camera_reliability_min_inlier_ratio;
  double vio_camera_reliability_min_coverage;
  int vio_camera_reliability_enable_frames;
  int vio_camera_reliability_disable_frames;
  double vio_imu_coast_max_s;
  bool vio_visual_update_guard_enabled;
  double vio_visual_update_guard_max_translation_m;
  double vio_visual_update_guard_max_rotation_deg;
  double vio_visual_update_guard_max_gyro_bias_delta;
  double vio_visual_update_guard_max_accel_bias_delta;
  double vio_min_triangulation_dist;
  double vio_init_imu_avg_window_s;
  std::string vio_init_algorithm;
  std::string vio_init_mode;
  double vio_init_min_window_s;
  double vio_init_max_window_s;
  int vio_init_min_frames;
  int vio_init_min_keyframes;
  int vio_init_max_keyframes;
  int vio_init_min_tracks_total;
  int vio_init_min_tracks_per_cam;
  int vio_init_min_track_length;
  double vio_init_min_parallax_px;
  int vio_init_min_imu_samples;
  double vio_init_static_window_s;
  int vio_init_static_min_samples;
  double vio_init_static_gyro_std_thresh;
  double vio_init_static_accel_std_thresh;
  double vio_init_static_accel_norm_tolerance;
  double vio_init_max_bg_norm;
  double vio_init_max_ba_norm;
  int vio_init_visual_min_landmarks;
  double vio_init_visual_min_positive_depth_ratio;
  double vio_init_visual_max_reproj_rmse_px;
  int vio_init_visual_max_iterations;
  bool vio_init_metric_initializer;
  bool vio_init_landmark_injection;
  int vio_init_landmark_injection_max;
  int vio_init_landmark_injection_min_obs;
  double vio_init_landmark_injection_max_inv_dist;
  double vio_init_inertial_min_scale;
  double vio_init_inertial_max_scale;
  double vio_init_inertial_max_gravity_error;
  double vio_init_inertial_max_residual;
  double vio_init_inertial_max_condition;
  double vio_init_orb_min_time_s;
  int vio_init_orb_min_keyframes;
  int vio_init_orb_min_matches;
  double vio_init_orb_min_parallax_deg;
  double vio_init_orb_max_reproj_error_px;
  int vio_init_orb_visual_ba_iterations;
  int vio_init_orb_inertial_iterations;
  int vio_init_orb_full_ba_iterations;
  int vio_init_visual_retry_interval_frames;
  int vio_init_metric_retry_interval_frames;
  std::string vio_init_apriltag_detection_mode;
  std::string vio_init_debug_csv_mode;
  bool vio_init_parallel_pair_estimation;
  std::string vio_init_inertial_jacobian_mode;
  bool vio_init_apriltag_enabled;
  std::string vio_init_apriltag_family;
  double vio_init_apriltag_size_m;
  // Runtime-only per-ID sizes loaded by the executable; not serialized.
  ApriltagSizeMap apriltag_sizes_m;
  // Empty preserves the legacy behavior of accepting every non-negative ID.
  std::vector<int> apriltag_allowed_ids;
  int vio_init_apriltag_min_frames;
  int vio_init_apriltag_min_obs_per_tag;
  double vio_init_apriltag_max_reproj_error_px;
  double vio_init_apriltag_pose_weight;
  double vio_init_apriltag_scale_weight;
  std::string vio_init_apriltag_cache_path;
  std::vector<int> vio_init_apriltag_allowed_cams;
  bool vio_apriltag_localmap_enabled;
  double vio_apriltag_localmap_obs_std_dev;
  double vio_apriltag_localmap_huber_thresh;
  double vio_apriltag_localmap_max_reproj_error_px;
  double vio_apriltag_localmap_max_pnp_rmse_px;
  bool vio_apriltag_localmap_online_registration_enabled;
  int vio_apriltag_localmap_registration_min_frames;
  double vio_apriltag_localmap_registration_window_s;
  double vio_apriltag_localmap_registration_cluster_radius_m;
  double vio_apriltag_localmap_registration_max_rotation_deg;
  // Optional scene-level identity guard. The pipeline resolves the two
  // canonical IDs before VIO starts; VIO fixes their world poses and rejects
  // later same-ID detections whose inferred center is too far away.
  bool apriltag_canonical_enabled;
  std::vector<int> apriltag_canonical_ids;
  int apriltag_canonical_min_frames;
  double apriltag_canonical_cluster_radius_m;
  double apriltag_canonical_second_max_initial_distance_m;
  double apriltag_canonical_lateral_deadband_m;
  double apriltag_canonical_max_position_error_m;
  // Runtime feature extraction used by feature-only marg-data output.
  bool vio_mapper_feature_output_enabled;
  // Export VIO-vetted, host-camera landmark tracks for the lightweight
  // Mapper. The sidecar is deliberately separate from MargData serialization.
  bool vio_mapper_track_export_enabled;
  double vio_mapper_export_min_static_weight;
  bool vio_feature_localmap_enabled;
  // Keep descriptor LocalMap constraints in the online VIO prior, but exclude
  // them from the prior exported to Mapper by default.
  bool vio_feature_localmap_include_in_mapper_marg;
  int vio_feature_localmap_max_points;
  double vio_feature_localmap_active_radius_m;
  double vio_feature_localmap_prune_radius_m;
  int vio_feature_localmap_min_observations;
  int vio_feature_localmap_min_descriptor_observations;
  double vio_feature_localmap_min_parallax_deg;
  double vio_feature_localmap_max_reproj_rmse_px;
  int vio_feature_localmap_max_promotions_per_kf;
  int vio_feature_localmap_descriptor_consistency_hamming;
  double vio_feature_localmap_projection_radius_px;
  int vio_feature_localmap_max_hamming;
  double vio_feature_localmap_second_best_ratio;
  int vio_feature_localmap_pnp_min_inliers;
  double vio_feature_localmap_pnp_reproj_px;
  int vio_feature_localmap_max_matches_per_frame;
  double vio_feature_localmap_obs_std_dev;
  double vio_feature_localmap_huber_thresh;
  double vio_feature_localmap_max_reproj_error_px;
  int vio_no_overlap_reference_cam;
  int vio_no_overlap_secondary_start_frame;
  bool vio_no_overlap_lock_selected_cam_after_init;
  bool vio_no_overlap_reenable_secondary_after_start_frame;

  bool vio_enforce_realtime;

  bool vio_use_lm;
  double vio_lm_lambda_initial;
  double vio_lm_lambda_min;
  double vio_lm_lambda_max;

  bool vio_scale_jacobian;

  double vio_init_pose_weight;
  double vio_init_ba_weight;
  double vio_init_bg_weight;

  bool vio_marg_lost_landmarks;
  double vio_kf_marg_feature_ratio;

  double mapper_obs_std_dev;
  double mapper_obs_huber_thresh;
  int mapper_detection_num_points;
  double mapper_num_frames_to_match;
  double mapper_frames_to_match_threshold;
  double mapper_min_matches;
  double mapper_ransac_threshold;
  double mapper_min_track_length;
  double mapper_max_hamming_distance;
  double mapper_second_best_test_ratio;
  int mapper_bow_num_bits;
  double mapper_min_triangulation_dist;
  bool mapper_no_factor_weights;
  bool mapper_use_factors;

  bool mapper_use_lm;
  double mapper_lm_lambda_min;
  double mapper_lm_lambda_max;

  bool mapper_apriltag_enabled;
  std::string mapper_apriltag_family;
  double mapper_apriltag_size_m;
  int mapper_apriltag_detection_threads;
  int mapper_apriltag_min_frames_per_tag;
  double mapper_apriltag_init_max_reproj_error_px;
  double mapper_apriltag_obs_std_dev;
  double mapper_apriltag_huber_thresh;
  std::vector<int> mapper_apriltag_allowed_cams;
  bool mapper_apriltag_bootstrap_enabled;
  double mapper_apriltag_joint_weight;
  double mapper_apriltag_joint_huber_px;
  double mapper_prior_weight;
  double mapper_prior_huber_thresh;
  std::string mapper_bootstrap_prior_mode;
  double mapper_bootstrap_chain_translation_std_m;
  double mapper_bootstrap_chain_rotation_std_deg;
  int mapper_temporal_match_neighbors;
  double mapper_pose_guided_epipolar_threshold;
  double mapper_loop_rotation_gate_deg;
  double mapper_loop_translation_gate_deg;
  double mapper_loop_min_baseline_m;
  double mapper_visual_seed_weight;
  bool mapper_dynamic_track_filter_enabled;
  int mapper_dynamic_track_min_evidence;
  double mapper_dynamic_track_reject_ratio;
  double mapper_dynamic_track_min_static_weight;
  // legacy_full_ba preserves the original Mapper. vio_pose_graph freezes VIO
  // landmarks and optimizes poses/tags only.
  std::string mapper_backend_mode;
  bool mapper_loop_closure_enabled;
  double mapper_loop_min_time_separation_s;
  int mapper_loop_pnp_min_inliers;
  double mapper_loop_pnp_min_inlier_ratio;
  double mapper_loop_pnp_reproj_threshold_px;
  int mapper_loop_min_confirmed_keyframes;
  double mapper_loop_confirmation_translation_m;
  double mapper_loop_confirmation_rotation_deg;

  std::vector<X3VirtualDsCameraConfig> x3_remap_virtual_cameras;
  X3McapImuCam0Config x3_mcap_T_imu_cam0;
  X3McapCalibrationCropConfig x3_mcap_calib_crop;
  X3McapImuNoiseConfig x3_mcap_imu_noise;
};

}  // namespace basalt
