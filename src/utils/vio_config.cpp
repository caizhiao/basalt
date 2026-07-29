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

#include <basalt/utils/assert.h>
#include <basalt/utils/vio_config.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

#include <cereal/archives/json.hpp>
#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>

namespace basalt {

VioConfig::VioConfig() {
  // optical_flow_type = "patch";
  optical_flow_type = "frame_to_frame";
  optical_flow_rig_mode = "stereo_overlap";
  optical_flow_detection_grid_size = 50;
  optical_flow_max_recovered_dist2 = 0.09f;
  optical_flow_pattern = 51;
  optical_flow_max_iterations = 5;
  optical_flow_levels = 3;
  optical_flow_epipolar_error = 0.005;
  optical_flow_skip_frames = 1;
  optical_flow_imu_prediction = false;
  feature_exclusion_polygons_normalized.clear();
  feature_exclusion_mask_paths.clear();
  feature_exclusion_margin_px = 8.0;

  vio_linearization_type = LinearizationType::ABS_QR;
  vio_sqrt_marg = true;

  vio_max_states = 3;
  vio_max_kfs = 7;
  vio_min_frames_after_kf = 5;
  vio_new_kf_keypoints_thresh = 0.7;

  vio_debug = false;
  vio_extended_logging = false;
  vio_obs_std_dev = 0.5;
  vio_obs_huber_thresh = 1.0;
  vio_reprojection_outlier_threshold_px = 0.0;
  vio_imu_consistency_enabled = false;
  vio_imu_consistency_std_px = 2.0;
  vio_imu_consistency_chi2_thresh = 9.21034;
  vio_track_static_ema = 0.8;
  vio_track_min_static_weight = 0.2;
  vio_camera_reliability_min_inliers = 20;
  vio_camera_reliability_min_inlier_ratio = 0.25;
  vio_camera_reliability_min_coverage = 0.25;
  vio_camera_reliability_enable_frames = 5;
  vio_camera_reliability_disable_frames = 3;
  vio_imu_coast_max_s = 0.3;
  vio_visual_update_guard_enabled = false;
  vio_visual_update_guard_max_translation_m = 0.5;
  vio_visual_update_guard_max_rotation_deg = 10.0;
  vio_visual_update_guard_max_gyro_bias_delta = 0.05;
  vio_visual_update_guard_max_accel_bias_delta = 0.5;
  vio_min_triangulation_dist = 0.05;
  vio_init_imu_avg_window_s = 0.0;
  vio_init_algorithm = "legacy_buffered";
  vio_init_mode = "immediate";
  vio_init_min_window_s = 2.0;
  vio_init_max_window_s = 5.0;
  vio_init_min_frames = 6;
  vio_init_min_keyframes = 6;
  vio_init_max_keyframes = 10;
  vio_init_min_tracks_total = 150;
  vio_init_min_tracks_per_cam = 50;
  vio_init_min_track_length = 4;
  vio_init_min_parallax_px = 15.0;
  vio_init_min_imu_samples = 20;
  vio_init_static_window_s = 1.0;
  vio_init_static_min_samples = 50;
  vio_init_static_gyro_std_thresh = 0.02;
  vio_init_static_accel_std_thresh = 0.2;
  vio_init_static_accel_norm_tolerance = 0.5;
  vio_init_max_bg_norm = 0.5;
  vio_init_max_ba_norm = 2.0;
  vio_init_visual_min_landmarks = 80;
  vio_init_visual_min_positive_depth_ratio = 0.7;
  vio_init_visual_max_reproj_rmse_px = 3.0;
  vio_init_visual_max_iterations = 10;
  vio_init_metric_initializer = false;
  vio_init_landmark_injection = false;
  vio_init_landmark_injection_max = 200;
  vio_init_landmark_injection_min_obs = 4;
  vio_init_landmark_injection_max_inv_dist = 3.0;
  vio_init_inertial_min_scale = 0.001;
  vio_init_inertial_max_scale = 20.0;
  vio_init_inertial_max_gravity_error = 2.0;
  vio_init_inertial_max_residual = 5.0;
  vio_init_inertial_max_condition = 1e8;
  vio_init_orb_min_time_s = 2.0;
  vio_init_orb_min_keyframes = 10;
  vio_init_orb_min_matches = 100;
  vio_init_orb_min_parallax_deg = 1.0;
  vio_init_orb_max_reproj_error_px = 4.0;
  vio_init_orb_visual_ba_iterations = 20;
  vio_init_orb_inertial_iterations = 50;
  vio_init_orb_full_ba_iterations = 20;
  vio_init_visual_retry_interval_frames = 1;
  vio_init_metric_retry_interval_frames = 1;
  vio_init_apriltag_detection_mode = "eager";
  vio_init_debug_csv_mode = "all";
  vio_init_parallel_pair_estimation = false;
  vio_init_inertial_jacobian_mode = "numeric";
  vio_init_apriltag_enabled = false;
  vio_init_apriltag_family = "tag36h11";
  vio_init_apriltag_size_m = 0.16;
  apriltag_sizes_m.clear();
  apriltag_allowed_ids.clear();
  vio_init_apriltag_min_frames = 3;
  vio_init_apriltag_min_obs_per_tag = 3;
  vio_init_apriltag_max_reproj_error_px = 3.0;
  vio_init_apriltag_pose_weight = 10.0;
  vio_init_apriltag_scale_weight = 100.0;
  vio_init_apriltag_cache_path = "";
  vio_init_apriltag_allowed_cams.clear();
  vio_apriltag_localmap_enabled = true;
  vio_apriltag_localmap_obs_std_dev = 0.15;
  vio_apriltag_localmap_huber_thresh = 5.0;
  vio_apriltag_localmap_max_reproj_error_px = 15.0;
  vio_apriltag_localmap_max_pnp_rmse_px = 0.3;
  vio_apriltag_localmap_online_registration_enabled = false;
  vio_apriltag_localmap_registration_min_frames = 5;
  vio_apriltag_localmap_registration_window_s = 1.0;
  vio_apriltag_localmap_registration_cluster_radius_m = 0.15;
  vio_apriltag_localmap_registration_max_rotation_deg = 10.0;
  apriltag_canonical_enabled = false;
  apriltag_canonical_ids.clear();
  apriltag_canonical_min_frames = 3;
  apriltag_canonical_cluster_radius_m = 0.25;
  apriltag_canonical_second_max_initial_distance_m = 2.0;
  apriltag_canonical_lateral_deadband_m = 0.15;
  apriltag_canonical_max_position_error_m = 1.0;
  vio_mapper_feature_output_enabled = false;
  vio_mapper_track_export_enabled = false;
  vio_mapper_export_min_static_weight = 0.5;
  vio_feature_localmap_enabled = false;
  vio_feature_localmap_include_in_mapper_marg = false;
  vio_feature_localmap_max_points = 20000;
  vio_feature_localmap_active_radius_m = 50.0;
  vio_feature_localmap_prune_radius_m = 75.0;
  vio_feature_localmap_min_observations = 5;
  vio_feature_localmap_min_descriptor_observations = 3;
  vio_feature_localmap_min_parallax_deg = 1.5;
  vio_feature_localmap_max_reproj_rmse_px = 1.5;
  vio_feature_localmap_max_promotions_per_kf = 200;
  vio_feature_localmap_descriptor_consistency_hamming = 50;
  vio_feature_localmap_projection_radius_px = 40.0;
  vio_feature_localmap_max_hamming = 60;
  vio_feature_localmap_second_best_ratio = 1.2;
  vio_feature_localmap_pnp_min_inliers = 20;
  vio_feature_localmap_pnp_reproj_px = 3.0;
  vio_feature_localmap_max_matches_per_frame = 150;
  vio_feature_localmap_obs_std_dev = 2.0;
  vio_feature_localmap_huber_thresh = 3.0;
  vio_feature_localmap_max_reproj_error_px = 5.0;
  vio_no_overlap_reference_cam = -1;
  vio_no_overlap_secondary_start_frame = 0;
  vio_no_overlap_lock_selected_cam_after_init = false;
  vio_no_overlap_reenable_secondary_after_start_frame = false;
  //  vio_outlier_threshold = 3.0;
  //  vio_filter_iteration = 4;
  vio_max_iterations = 7;

  vio_enforce_realtime = false;

  vio_use_lm = false;
  vio_lm_lambda_initial = 1e-4;
  vio_lm_lambda_min = 1e-6;
  vio_lm_lambda_max = 1e2;

  vio_scale_jacobian = true;

  vio_init_pose_weight = 1e8;
  vio_init_ba_weight = 1e1;
  vio_init_bg_weight = 1e2;

  vio_marg_lost_landmarks = true;

  vio_kf_marg_feature_ratio = 0.1;

  mapper_obs_std_dev = 0.25;
  mapper_obs_huber_thresh = 1.5;
  mapper_detection_num_points = 800;
  mapper_num_frames_to_match = 30;
  mapper_frames_to_match_threshold = 0.04;
  mapper_min_matches = 20;
  mapper_ransac_threshold = 5e-5;
  mapper_min_track_length = 5;
  mapper_max_hamming_distance = 70;
  mapper_second_best_test_ratio = 1.2;
  mapper_bow_num_bits = 16;
  mapper_min_triangulation_dist = 0.07;
  mapper_no_factor_weights = false;
  mapper_use_factors = true;

  mapper_use_lm = false;
  mapper_lm_lambda_min = 1e-32;
  mapper_lm_lambda_max = 1e2;

  mapper_apriltag_enabled = false;
  mapper_apriltag_family = "tag36h11";
  mapper_apriltag_size_m = 0.16;
  mapper_apriltag_detection_threads = 0;
  mapper_apriltag_min_frames_per_tag = 2;
  mapper_apriltag_init_max_reproj_error_px = 3.0;
  mapper_apriltag_obs_std_dev = 0.5;
  mapper_apriltag_huber_thresh = 3.0;
  mapper_apriltag_allowed_cams.clear();
  mapper_apriltag_bootstrap_enabled = true;
  mapper_apriltag_joint_weight = 4.0;
  mapper_apriltag_joint_huber_px = 6.0;
  mapper_prior_weight = 1.0;
  mapper_prior_huber_thresh = 3.0;
  mapper_bootstrap_prior_mode = "fixed_chain";
  mapper_bootstrap_chain_translation_std_m = 0.05;
  mapper_bootstrap_chain_rotation_std_deg = 2.0;
  mapper_temporal_match_neighbors = 4;
  mapper_pose_guided_epipolar_threshold = 1e-3;
  mapper_loop_rotation_gate_deg = 5.0;
  mapper_loop_translation_gate_deg = 20.0;
  mapper_loop_min_baseline_m = 0.1;
  mapper_visual_seed_weight = 0.25;
  mapper_dynamic_track_filter_enabled = false;
  mapper_dynamic_track_min_evidence = 3;
  mapper_dynamic_track_reject_ratio = 0.25;
  mapper_dynamic_track_min_static_weight = 0.2;
  mapper_backend_mode = "legacy_full_ba";
  mapper_loop_closure_enabled = true;
  mapper_loop_min_time_separation_s = 5.0;
  mapper_loop_pnp_min_inliers = 30;
  mapper_loop_pnp_min_inlier_ratio = 0.35;
  mapper_loop_pnp_reproj_threshold_px = 4.0;
  mapper_loop_min_confirmed_keyframes = 3;
  mapper_loop_confirmation_translation_m = 0.15;
  mapper_loop_confirmation_rotation_deg = 5.0;

  x3_remap_virtual_cameras.clear();
  x3_mcap_T_imu_cam0 = X3McapImuCam0Config();
  x3_mcap_calib_crop = X3McapCalibrationCropConfig();
  x3_mcap_imu_noise = X3McapImuNoiseConfig();
}

bool VioConfig::isApriltagIdAllowed(int tag_id) const {
  return tag_id >= 0 &&
         (apriltag_allowed_ids.empty() ||
          std::find(apriltag_allowed_ids.begin(), apriltag_allowed_ids.end(),
                    tag_id) != apriltag_allowed_ids.end());
}

void VioConfig::save(const std::string& filename) {
  std::ofstream os(filename);

  {
    cereal::JSONOutputArchive archive(os);
    archive(*this);
  }
  os.close();

  std::ifstream input(filename);
  nlohmann::json json = nlohmann::json::parse(input, nullptr, false);
  input.close();
  if (!json.is_discarded()) {
    nlohmann::json& root = json.contains("value0") && json["value0"].is_object()
            ? json["value0"]
            : json;
    root["config.optical_flow_imu_prediction"] = optical_flow_imu_prediction;
    root["config.vio_imu_consistency_enabled"] = vio_imu_consistency_enabled;
    root["config.vio_imu_consistency_std_px"] = vio_imu_consistency_std_px;
    root["config.vio_imu_consistency_chi2_thresh"] =
        vio_imu_consistency_chi2_thresh;
    root["config.vio_track_static_ema"] = vio_track_static_ema;
    root["config.vio_track_min_static_weight"] = vio_track_min_static_weight;
    root["config.vio_camera_reliability_min_inliers"] =
        vio_camera_reliability_min_inliers;
    root["config.vio_camera_reliability_min_inlier_ratio"] =
        vio_camera_reliability_min_inlier_ratio;
    root["config.vio_camera_reliability_min_coverage"] =
        vio_camera_reliability_min_coverage;
    root["config.vio_camera_reliability_enable_frames"] =
        vio_camera_reliability_enable_frames;
    root["config.vio_camera_reliability_disable_frames"] =
        vio_camera_reliability_disable_frames;
    root["config.vio_imu_coast_max_s"] = vio_imu_coast_max_s;
    root["config.vio_visual_update_guard_enabled"] =
        vio_visual_update_guard_enabled;
    root["config.vio_visual_update_guard_max_translation_m"] =
        vio_visual_update_guard_max_translation_m;
    root["config.vio_visual_update_guard_max_rotation_deg"] =
        vio_visual_update_guard_max_rotation_deg;
    root["config.vio_visual_update_guard_max_gyro_bias_delta"] =
        vio_visual_update_guard_max_gyro_bias_delta;
    root["config.vio_visual_update_guard_max_accel_bias_delta"] =
        vio_visual_update_guard_max_accel_bias_delta;
    root["config.apriltag_allowed_ids"] = apriltag_allowed_ids;
    root["config.vio_apriltag_localmap_online_registration_enabled"] =
        vio_apriltag_localmap_online_registration_enabled;
    root["config.vio_apriltag_localmap_registration_min_frames"] =
        vio_apriltag_localmap_registration_min_frames;
    root["config.vio_apriltag_localmap_registration_window_s"] =
        vio_apriltag_localmap_registration_window_s;
    root["config.vio_apriltag_localmap_registration_cluster_radius_m"] =
        vio_apriltag_localmap_registration_cluster_radius_m;
    root["config.vio_apriltag_localmap_registration_max_rotation_deg"] =
        vio_apriltag_localmap_registration_max_rotation_deg;
    root["config.mapper_apriltag_bootstrap_enabled"] =
        mapper_apriltag_bootstrap_enabled;
    root["config.mapper_apriltag_joint_weight"] = mapper_apriltag_joint_weight;
    root["config.mapper_apriltag_joint_huber_px"] =
        mapper_apriltag_joint_huber_px;
    root["config.mapper_prior_weight"] = mapper_prior_weight;
    root["config.mapper_prior_huber_thresh"] = mapper_prior_huber_thresh;
    root["config.mapper_bootstrap_prior_mode"] = mapper_bootstrap_prior_mode;
    root["config.mapper_bootstrap_chain_translation_std_m"] =
        mapper_bootstrap_chain_translation_std_m;
    root["config.mapper_bootstrap_chain_rotation_std_deg"] =
        mapper_bootstrap_chain_rotation_std_deg;
    root["config.mapper_temporal_match_neighbors"] =
        mapper_temporal_match_neighbors;
    root["config.mapper_pose_guided_epipolar_threshold"] =
        mapper_pose_guided_epipolar_threshold;
    root["config.mapper_loop_rotation_gate_deg"] =
        mapper_loop_rotation_gate_deg;
    root["config.mapper_loop_translation_gate_deg"] =
        mapper_loop_translation_gate_deg;
    root["config.mapper_loop_min_baseline_m"] = mapper_loop_min_baseline_m;
    root["config.mapper_visual_seed_weight"] = mapper_visual_seed_weight;
    root["config.mapper_dynamic_track_filter_enabled"] =
        mapper_dynamic_track_filter_enabled;
    root["config.mapper_dynamic_track_min_evidence"] =
        mapper_dynamic_track_min_evidence;
    root["config.mapper_dynamic_track_reject_ratio"] =
        mapper_dynamic_track_reject_ratio;
    root["config.mapper_dynamic_track_min_static_weight"] =
        mapper_dynamic_track_min_static_weight;
    root["config.vio_mapper_track_export_enabled"] =
        vio_mapper_track_export_enabled;
    root["config.vio_feature_localmap_enabled"] =
        vio_feature_localmap_enabled;
    root["config.vio_mapper_export_min_static_weight"] =
        vio_mapper_export_min_static_weight;
    root["config.mapper_backend_mode"] = mapper_backend_mode;
    root["config.mapper_loop_closure_enabled"] = mapper_loop_closure_enabled;
    root["config.mapper_loop_min_time_separation_s"] =
        mapper_loop_min_time_separation_s;
    root["config.mapper_loop_pnp_min_inliers"] = mapper_loop_pnp_min_inliers;
    root["config.mapper_loop_pnp_min_inlier_ratio"] =
        mapper_loop_pnp_min_inlier_ratio;
    root["config.mapper_loop_pnp_reproj_threshold_px"] =
        mapper_loop_pnp_reproj_threshold_px;
    root["config.mapper_loop_min_confirmed_keyframes"] =
        mapper_loop_min_confirmed_keyframes;
    root["config.mapper_loop_confirmation_translation_m"] =
        mapper_loop_confirmation_translation_m;
    root["config.mapper_loop_confirmation_rotation_deg"] =
        mapper_loop_confirmation_rotation_deg;
    std::ofstream output(filename);
    output << json.dump(4);
  }
}

void VioConfig::load(const std::string& filename) {
  std::ifstream is(filename);

  {
    cereal::JSONInputArchive archive(is);
    archive(*this);
  }
  is.close();

  std::ifstream config_file(filename);
  if (config_file.is_open()) {
    std::stringstream buffer;
    buffer << config_file.rdbuf();
    const std::string text = buffer.str();

    auto read_value = [&](const std::string& name) -> std::string {
      const std::string key = "\"" + name + "\"";
      const size_t key_pos = text.find(key);
      if (key_pos == std::string::npos) return {};
      const size_t colon_pos = text.find(':', key_pos + key.size());
      if (colon_pos == std::string::npos) return {};
      size_t value_begin = text.find_first_not_of(" \t\r\n", colon_pos + 1);
      if (value_begin == std::string::npos) return {};

      if (text[value_begin] == '"') {
        const size_t value_end = text.find('"', value_begin + 1);
        if (value_end == std::string::npos) return {};
        return text.substr(value_begin + 1, value_end - value_begin - 1);
      }

      const size_t value_end = text.find_first_of(",}\r\n", value_begin);
      return text.substr(value_begin, value_end - value_begin);
    };

    auto read_string = [&](const std::string& name, std::string& value) {
      const std::string parsed = read_value(name);
      if (!parsed.empty()) value = parsed;
    };
    auto read_double = [&](const std::string& name, double& value) {
      const std::string parsed = read_value(name);
      if (!parsed.empty()) value = std::stod(parsed);
    };
    auto read_int = [&](const std::string& name, int& value) {
      const std::string parsed = read_value(name);
      if (!parsed.empty()) value = std::stoi(parsed);
    };
    auto read_bool = [&](const std::string& name, bool& value) {
      const std::string parsed = read_value(name);
      if (!parsed.empty()) value = (parsed == "true" || parsed == "1");
    };

    read_string("config.optical_flow_rig_mode", optical_flow_rig_mode);
    read_bool("config.optical_flow_imu_prediction",
              optical_flow_imu_prediction);
    read_double("config.feature_exclusion_margin_px",
                feature_exclusion_margin_px);
    read_double("config.vio_reprojection_outlier_threshold_px",
                vio_reprojection_outlier_threshold_px);
    read_bool("config.vio_imu_consistency_enabled",
              vio_imu_consistency_enabled);
    read_double("config.vio_imu_consistency_std_px",
                vio_imu_consistency_std_px);
    read_double("config.vio_imu_consistency_chi2_thresh",
                vio_imu_consistency_chi2_thresh);
    read_double("config.vio_track_static_ema", vio_track_static_ema);
    read_double("config.vio_track_min_static_weight",
                vio_track_min_static_weight);
    read_int("config.vio_camera_reliability_min_inliers",
             vio_camera_reliability_min_inliers);
    read_double("config.vio_camera_reliability_min_inlier_ratio",
                vio_camera_reliability_min_inlier_ratio);
    read_double("config.vio_camera_reliability_min_coverage",
                vio_camera_reliability_min_coverage);
    read_int("config.vio_camera_reliability_enable_frames",
             vio_camera_reliability_enable_frames);
    read_int("config.vio_camera_reliability_disable_frames",
             vio_camera_reliability_disable_frames);
    read_double("config.vio_imu_coast_max_s", vio_imu_coast_max_s);
    read_bool("config.vio_visual_update_guard_enabled",
              vio_visual_update_guard_enabled);
    read_double("config.vio_visual_update_guard_max_translation_m",
                vio_visual_update_guard_max_translation_m);
    read_double("config.vio_visual_update_guard_max_rotation_deg",
                vio_visual_update_guard_max_rotation_deg);
    read_double("config.vio_visual_update_guard_max_gyro_bias_delta",
                vio_visual_update_guard_max_gyro_bias_delta);
    read_double("config.vio_visual_update_guard_max_accel_bias_delta",
                vio_visual_update_guard_max_accel_bias_delta);
    read_double("config.vio_init_imu_avg_window_s", vio_init_imu_avg_window_s);
    read_string("config.vio_init_algorithm", vio_init_algorithm);
    read_string("config.vio_init_mode", vio_init_mode);
    read_double("config.vio_init_min_window_s", vio_init_min_window_s);
    read_double("config.vio_init_max_window_s", vio_init_max_window_s);
    read_int("config.vio_init_min_frames", vio_init_min_frames);
    read_int("config.vio_init_min_keyframes", vio_init_min_keyframes);
    read_int("config.vio_init_max_keyframes", vio_init_max_keyframes);
    read_int("config.vio_init_min_tracks_total", vio_init_min_tracks_total);
    read_int("config.vio_init_min_tracks_per_cam", vio_init_min_tracks_per_cam);
    read_int("config.vio_init_min_track_length", vio_init_min_track_length);
    read_double("config.vio_init_min_parallax_px", vio_init_min_parallax_px);
    read_int("config.vio_init_min_imu_samples", vio_init_min_imu_samples);
    read_double("config.vio_init_static_window_s", vio_init_static_window_s);
    read_int("config.vio_init_static_min_samples", vio_init_static_min_samples);
    read_double("config.vio_init_static_gyro_std_thresh",
                vio_init_static_gyro_std_thresh);
    read_double("config.vio_init_static_accel_std_thresh",
                vio_init_static_accel_std_thresh);
    read_double("config.vio_init_static_accel_norm_tolerance",
                vio_init_static_accel_norm_tolerance);
    read_double("config.vio_init_max_bg_norm", vio_init_max_bg_norm);
    read_double("config.vio_init_max_ba_norm", vio_init_max_ba_norm);
    read_int("config.vio_init_visual_min_landmarks",
             vio_init_visual_min_landmarks);
    read_double("config.vio_init_visual_min_positive_depth_ratio",
                vio_init_visual_min_positive_depth_ratio);
    read_double("config.vio_init_visual_max_reproj_rmse_px",
                vio_init_visual_max_reproj_rmse_px);
    read_int("config.vio_init_visual_max_iterations",
             vio_init_visual_max_iterations);
    read_bool("config.vio_init_metric_initializer",
              vio_init_metric_initializer);
    read_bool("config.vio_init_landmark_injection",
              vio_init_landmark_injection);
    read_int("config.vio_init_landmark_injection_max",
             vio_init_landmark_injection_max);
    read_int("config.vio_init_landmark_injection_min_obs",
             vio_init_landmark_injection_min_obs);
    read_double("config.vio_init_landmark_injection_max_inv_dist",
                vio_init_landmark_injection_max_inv_dist);
    read_double("config.vio_init_inertial_min_scale",
                vio_init_inertial_min_scale);
    read_double("config.vio_init_inertial_max_scale",
                vio_init_inertial_max_scale);
    read_double("config.vio_init_inertial_max_gravity_error",
                vio_init_inertial_max_gravity_error);
    read_double("config.vio_init_inertial_max_residual",
                vio_init_inertial_max_residual);
    read_double("config.vio_init_inertial_max_condition",
                vio_init_inertial_max_condition);
    read_double("config.vio_init_orb_min_time_s", vio_init_orb_min_time_s);
    read_int("config.vio_init_orb_min_keyframes", vio_init_orb_min_keyframes);
    read_int("config.vio_init_orb_min_matches", vio_init_orb_min_matches);
    read_double("config.vio_init_orb_min_parallax_deg",
                vio_init_orb_min_parallax_deg);
    read_double("config.vio_init_orb_max_reproj_error_px",
                vio_init_orb_max_reproj_error_px);
    read_int("config.vio_init_orb_visual_ba_iterations",
             vio_init_orb_visual_ba_iterations);
    read_int("config.vio_init_orb_inertial_iterations",
             vio_init_orb_inertial_iterations);
    read_int("config.vio_init_orb_full_ba_iterations",
             vio_init_orb_full_ba_iterations);
    read_int("config.vio_init_visual_retry_interval_frames",
             vio_init_visual_retry_interval_frames);
    read_int("config.vio_init_metric_retry_interval_frames",
             vio_init_metric_retry_interval_frames);
    read_string("config.vio_init_apriltag_detection_mode",
                vio_init_apriltag_detection_mode);
    read_string("config.vio_init_debug_csv_mode", vio_init_debug_csv_mode);
    read_bool("config.vio_init_parallel_pair_estimation",
              vio_init_parallel_pair_estimation);
    read_string("config.vio_init_inertial_jacobian_mode",
                vio_init_inertial_jacobian_mode);
    read_bool("config.vio_init_apriltag_enabled", vio_init_apriltag_enabled);
    read_string("config.vio_init_apriltag_family", vio_init_apriltag_family);
    read_double("config.vio_init_apriltag_size_m", vio_init_apriltag_size_m);
    read_int("config.vio_init_apriltag_min_frames",
             vio_init_apriltag_min_frames);
    read_int("config.vio_init_apriltag_min_obs_per_tag",
             vio_init_apriltag_min_obs_per_tag);
    read_double("config.vio_init_apriltag_max_reproj_error_px",
                vio_init_apriltag_max_reproj_error_px);
    read_double("config.vio_init_apriltag_pose_weight",
                vio_init_apriltag_pose_weight);
    read_double("config.vio_init_apriltag_scale_weight",
                vio_init_apriltag_scale_weight);
    read_string("config.vio_init_apriltag_cache_path",
                vio_init_apriltag_cache_path);
    read_bool("config.vio_apriltag_localmap_enabled",
              vio_apriltag_localmap_enabled);
    read_double("config.vio_apriltag_localmap_obs_std_dev",
                vio_apriltag_localmap_obs_std_dev);
    read_double("config.vio_apriltag_localmap_huber_thresh",
                vio_apriltag_localmap_huber_thresh);
    read_double("config.vio_apriltag_localmap_max_reproj_error_px",
                vio_apriltag_localmap_max_reproj_error_px);
    read_double("config.vio_apriltag_localmap_max_pnp_rmse_px",
                vio_apriltag_localmap_max_pnp_rmse_px);
    read_bool("config.vio_apriltag_localmap_online_registration_enabled",
              vio_apriltag_localmap_online_registration_enabled);
    read_int("config.vio_apriltag_localmap_registration_min_frames",
             vio_apriltag_localmap_registration_min_frames);
    read_double("config.vio_apriltag_localmap_registration_window_s",
                vio_apriltag_localmap_registration_window_s);
    read_double("config.vio_apriltag_localmap_registration_cluster_radius_m",
                vio_apriltag_localmap_registration_cluster_radius_m);
    read_double("config.vio_apriltag_localmap_registration_max_rotation_deg",
                vio_apriltag_localmap_registration_max_rotation_deg);
    read_bool("config.apriltag_canonical_enabled", apriltag_canonical_enabled);
    read_int("config.apriltag_canonical_min_frames",
             apriltag_canonical_min_frames);
    read_double("config.apriltag_canonical_cluster_radius_m",
                apriltag_canonical_cluster_radius_m);
    read_double("config.apriltag_canonical_second_max_initial_distance_m",
        apriltag_canonical_second_max_initial_distance_m);
    read_double("config.apriltag_canonical_lateral_deadband_m",
                apriltag_canonical_lateral_deadband_m);
    read_double("config.apriltag_canonical_max_position_error_m",
                apriltag_canonical_max_position_error_m);
    read_bool("config.vio_mapper_feature_output_enabled",
              vio_mapper_feature_output_enabled);
    read_bool("config.vio_mapper_track_export_enabled",
              vio_mapper_track_export_enabled);
    read_double("config.vio_mapper_export_min_static_weight",
                vio_mapper_export_min_static_weight);
    read_bool("config.vio_feature_localmap_enabled",
              vio_feature_localmap_enabled);
    read_bool("config.vio_feature_localmap_include_in_mapper_marg",
              vio_feature_localmap_include_in_mapper_marg);
    read_int("config.vio_feature_localmap_max_points",
             vio_feature_localmap_max_points);
    read_double("config.vio_feature_localmap_active_radius_m",
                vio_feature_localmap_active_radius_m);
    read_double("config.vio_feature_localmap_prune_radius_m",
                vio_feature_localmap_prune_radius_m);
    read_int("config.vio_feature_localmap_min_observations",
             vio_feature_localmap_min_observations);
    read_int("config.vio_feature_localmap_min_descriptor_observations",
             vio_feature_localmap_min_descriptor_observations);
    read_double("config.vio_feature_localmap_min_parallax_deg",
                vio_feature_localmap_min_parallax_deg);
    read_double("config.vio_feature_localmap_max_reproj_rmse_px",
                vio_feature_localmap_max_reproj_rmse_px);
    read_int("config.vio_feature_localmap_max_promotions_per_kf",
             vio_feature_localmap_max_promotions_per_kf);
    read_int("config.vio_feature_localmap_descriptor_consistency_hamming",
             vio_feature_localmap_descriptor_consistency_hamming);
    read_double("config.vio_feature_localmap_projection_radius_px",
                vio_feature_localmap_projection_radius_px);
    read_int("config.vio_feature_localmap_max_hamming",
             vio_feature_localmap_max_hamming);
    read_double("config.vio_feature_localmap_second_best_ratio",
                vio_feature_localmap_second_best_ratio);
    read_int("config.vio_feature_localmap_pnp_min_inliers",
             vio_feature_localmap_pnp_min_inliers);
    read_double("config.vio_feature_localmap_pnp_reproj_px",
                vio_feature_localmap_pnp_reproj_px);
    read_int("config.vio_feature_localmap_max_matches_per_frame",
             vio_feature_localmap_max_matches_per_frame);
    read_double("config.vio_feature_localmap_obs_std_dev",
                vio_feature_localmap_obs_std_dev);
    read_double("config.vio_feature_localmap_huber_thresh",
                vio_feature_localmap_huber_thresh);
    read_double("config.vio_feature_localmap_max_reproj_error_px",
                vio_feature_localmap_max_reproj_error_px);
    read_int("config.vio_no_overlap_reference_cam",
             vio_no_overlap_reference_cam);
    read_int("config.vio_no_overlap_secondary_start_frame",
             vio_no_overlap_secondary_start_frame);
    read_bool("config.vio_no_overlap_lock_selected_cam_after_init",
              vio_no_overlap_lock_selected_cam_after_init);
    read_bool("config.vio_no_overlap_reenable_secondary_after_start_frame",
              vio_no_overlap_reenable_secondary_after_start_frame);
    read_bool("config.mapper_apriltag_enabled", mapper_apriltag_enabled);
    read_string("config.mapper_apriltag_family", mapper_apriltag_family);
    read_double("config.mapper_apriltag_size_m", mapper_apriltag_size_m);
    read_int("config.mapper_apriltag_detection_threads",
             mapper_apriltag_detection_threads);
    read_int("config.mapper_apriltag_min_frames_per_tag",
             mapper_apriltag_min_frames_per_tag);
    read_double("config.mapper_apriltag_init_max_reproj_error_px",
                mapper_apriltag_init_max_reproj_error_px);
    read_double("config.mapper_apriltag_obs_std_dev",
                mapper_apriltag_obs_std_dev);
    read_double("config.mapper_apriltag_huber_thresh",
                mapper_apriltag_huber_thresh);
    read_bool("config.mapper_apriltag_bootstrap_enabled",
              mapper_apriltag_bootstrap_enabled);
    read_double("config.mapper_apriltag_joint_weight",
                mapper_apriltag_joint_weight);
    read_double("config.mapper_apriltag_joint_huber_px",
                mapper_apriltag_joint_huber_px);
    read_double("config.mapper_prior_weight", mapper_prior_weight);
    read_double("config.mapper_prior_huber_thresh", mapper_prior_huber_thresh);
    read_string("config.mapper_bootstrap_prior_mode",
                mapper_bootstrap_prior_mode);
    read_double("config.mapper_bootstrap_chain_translation_std_m",
                mapper_bootstrap_chain_translation_std_m);
    read_double("config.mapper_bootstrap_chain_rotation_std_deg",
                mapper_bootstrap_chain_rotation_std_deg);
    read_int("config.mapper_temporal_match_neighbors",
             mapper_temporal_match_neighbors);
    read_double("config.mapper_pose_guided_epipolar_threshold",
                mapper_pose_guided_epipolar_threshold);
    read_double("config.mapper_loop_rotation_gate_deg",
                mapper_loop_rotation_gate_deg);
    read_double("config.mapper_loop_translation_gate_deg",
                mapper_loop_translation_gate_deg);
    read_double("config.mapper_loop_min_baseline_m",
                mapper_loop_min_baseline_m);
    read_double("config.mapper_visual_seed_weight", mapper_visual_seed_weight);
    read_bool("config.mapper_dynamic_track_filter_enabled",
              mapper_dynamic_track_filter_enabled);
    read_int("config.mapper_dynamic_track_min_evidence",
             mapper_dynamic_track_min_evidence);
    read_double("config.mapper_dynamic_track_reject_ratio",
                mapper_dynamic_track_reject_ratio);
    read_double("config.mapper_dynamic_track_min_static_weight",
                mapper_dynamic_track_min_static_weight);
    read_string("config.mapper_backend_mode", mapper_backend_mode);
    read_bool("config.mapper_loop_closure_enabled",
              mapper_loop_closure_enabled);
    read_double("config.mapper_loop_min_time_separation_s",
                mapper_loop_min_time_separation_s);
    read_int("config.mapper_loop_pnp_min_inliers", mapper_loop_pnp_min_inliers);
    read_double("config.mapper_loop_pnp_min_inlier_ratio",
                mapper_loop_pnp_min_inlier_ratio);
    read_double("config.mapper_loop_pnp_reproj_threshold_px",
                mapper_loop_pnp_reproj_threshold_px);
    read_int("config.mapper_loop_min_confirmed_keyframes",
             mapper_loop_min_confirmed_keyframes);
    read_double("config.mapper_loop_confirmation_translation_m",
                mapper_loop_confirmation_translation_m);
    read_double("config.mapper_loop_confirmation_rotation_deg",
                mapper_loop_confirmation_rotation_deg);

    const nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
    if (!json.is_discarded()) {
      const nlohmann::json* root = &json;
      if (json.contains("value0") && json["value0"].is_object()) {
        root = &json["value0"];
      }

      const auto image_masks_it =
          root->find("config.feature_exclusion_mask_paths");
      if (image_masks_it != root->end()) {
        if (!image_masks_it->is_array()) {
          std::cerr << "config.feature_exclusion_mask_paths must be an array "
                       "indexed by camera"
                    << std::endl;
          std::abort();
        }
        feature_exclusion_mask_paths.clear();
        const std::filesystem::path config_dir =
            std::filesystem::absolute(filename).parent_path();
        for (size_t cam = 0; cam < image_masks_it->size(); ++cam) {
          if (!(*image_masks_it)[cam].is_string()) {
            std::cerr << "config.feature_exclusion_mask_paths[" << cam
                      << "] must be a string" << std::endl;
            std::abort();
          }
          std::filesystem::path mask_path =
              (*image_masks_it)[cam].get<std::string>();
          if (mask_path.empty()) {
            feature_exclusion_mask_paths.emplace_back();
            continue;
          }
          if (mask_path.is_relative()) mask_path = config_dir / mask_path;
          mask_path = mask_path.lexically_normal();
          if (!std::filesystem::is_regular_file(mask_path)) {
            std::cerr << "Feature exclusion mask does not exist: " << mask_path
                      << std::endl;
            std::abort();
          }
          feature_exclusion_mask_paths.emplace_back(mask_path.string());
        }
      }

      const auto mask_it =
          root->find("config.feature_exclusion_polygons_normalized");
      if (mask_it != root->end()) {
        if (!mask_it->is_array()) {
          std::cerr << "config.feature_exclusion_polygons_normalized must be "
                       "an array indexed by camera"
                    << std::endl;
          std::abort();
        }
        FeatureMaskPolygons parsed_masks;
        try {
          parsed_masks = mask_it->get<FeatureMaskPolygons>();
          FeatureMask::validate(parsed_masks, feature_exclusion_margin_px,
                                "config.feature_exclusion_polygons_normalized");
        } catch (const std::exception& e) {
          std::cerr << "Invalid feature exclusion mask: " << e.what()
                    << std::endl;
          std::abort();
        }
        feature_exclusion_polygons_normalized = std::move(parsed_masks);
      }

      const auto allowed_cams_it =
          root->find("config.vio_init_apriltag_allowed_cams");
      if (allowed_cams_it != root->end()) {
        if (!allowed_cams_it->is_array()) {
          std::cerr << "config.vio_init_apriltag_allowed_cams must be an array"
                    << std::endl;
          std::abort();
        }

        vio_init_apriltag_allowed_cams.clear();
        for (size_t i = 0; i < allowed_cams_it->size(); ++i) {
          if (!(*allowed_cams_it)[i].is_number_integer()) {
            std::cerr << "config.vio_init_apriltag_allowed_cams[" << i
                      << "] must be an integer" << std::endl;
            std::abort();
          }
          const int cam_id = (*allowed_cams_it)[i].get<int>();
          if (cam_id < 0) {
            std::cerr << "config.vio_init_apriltag_allowed_cams[" << i
                      << "] must be >= 0" << std::endl;
            std::abort();
          }
          vio_init_apriltag_allowed_cams.emplace_back(cam_id);
        }
      }

      const auto allowed_ids_it = root->find("config.apriltag_allowed_ids");
      if (allowed_ids_it != root->end()) {
        if (!allowed_ids_it->is_array()) {
          std::cerr << "config.apriltag_allowed_ids must be an array"
                    << std::endl;
          std::abort();
        }
        apriltag_allowed_ids.clear();
        std::set<int> unique_ids;
        for (size_t i = 0; i < allowed_ids_it->size(); ++i) {
          if (!(*allowed_ids_it)[i].is_number_integer()) {
            std::cerr << "config.apriltag_allowed_ids[" << i
                      << "] must be an integer" << std::endl;
            std::abort();
          }
          const int tag_id = (*allowed_ids_it)[i].get<int>();
          if (tag_id < 0 || !unique_ids.insert(tag_id).second) {
            std::cerr << "config.apriltag_allowed_ids must contain unique "
                         "non-negative IDs"
                      << std::endl;
            std::abort();
          }
          apriltag_allowed_ids.emplace_back(tag_id);
        }
      }

      const auto mapper_allowed_cams_it =
          root->find("config.mapper_apriltag_allowed_cams");
      if (mapper_allowed_cams_it != root->end()) {
        if (!mapper_allowed_cams_it->is_array()) {
          std::cerr << "config.mapper_apriltag_allowed_cams must be an array"
                    << std::endl;
          std::abort();
        }

        mapper_apriltag_allowed_cams.clear();
        for (size_t i = 0; i < mapper_allowed_cams_it->size(); ++i) {
          if (!(*mapper_allowed_cams_it)[i].is_number_integer()) {
            std::cerr << "config.mapper_apriltag_allowed_cams[" << i
                      << "] must be an integer" << std::endl;
            std::abort();
          }
          const int cam_id = (*mapper_allowed_cams_it)[i].get<int>();
          if (cam_id < 0) {
            std::cerr << "config.mapper_apriltag_allowed_cams[" << i
                      << "] must be >= 0" << std::endl;
            std::abort();
          }
          mapper_apriltag_allowed_cams.emplace_back(cam_id);
        }
      }

      const auto canonical_ids_it = root->find("config.apriltag_canonical_ids");
      if (canonical_ids_it != root->end()) {
        if (!canonical_ids_it->is_array()) {
          std::cerr << "config.apriltag_canonical_ids must be an array"
                    << std::endl;
          std::abort();
        }
        apriltag_canonical_ids.clear();
        std::set<int> unique_ids;
        for (size_t i = 0; i < canonical_ids_it->size(); ++i) {
          if (!(*canonical_ids_it)[i].is_number_integer()) {
            std::cerr << "config.apriltag_canonical_ids[" << i
                      << "] must be an integer" << std::endl;
            std::abort();
          }
          const int tag_id = (*canonical_ids_it)[i].get<int>();
          if (tag_id < 0 || !unique_ids.insert(tag_id).second) {
            std::cerr << "config.apriltag_canonical_ids must contain unique "
                         "non-negative IDs"
                      << std::endl;
            std::abort();
          }
          apriltag_canonical_ids.emplace_back(tag_id);
        }
      }

      const auto cams_it = root->find("config.x3_remap_virtual_cameras");
      if (cams_it != root->end()) {
        if (!cams_it->is_array()) {
          std::cerr << "config.x3_remap_virtual_cameras must be an array"
                    << std::endl;
          std::abort();
        }

        x3_remap_virtual_cameras.clear();
        for (size_t i = 0; i < cams_it->size(); ++i) {
          const nlohmann::json& item = (*cams_it)[i];
          if (!item.is_object()) {
            std::cerr << "config.x3_remap_virtual_cameras[" << i
                      << "] must be an object" << std::endl;
            std::abort();
          }

          X3VirtualDsCameraConfig cam;
          try {
            cam.width = item.at("width").get<int>();
            cam.height = item.at("height").get<int>();
            cam.fx = item.at("fx").get<double>();
            cam.fy = item.at("fy").get<double>();
            cam.cx = item.at("cx").get<double>();
            cam.cy = item.at("cy").get<double>();
            cam.xi = item.at("xi").get<double>();
            cam.alpha = item.at("alpha").get<double>();
          } catch (const std::exception& e) {
            std::cerr << "Invalid config.x3_remap_virtual_cameras[" << i
                      << "]: " << e.what() << std::endl;
            std::abort();
          }

          if (cam.width <= 0 || cam.height <= 0 || !(cam.fx > 0.0) ||
              !(cam.fy > 0.0) || !std::isfinite(cam.cx) ||
              !std::isfinite(cam.cy) || !std::isfinite(cam.xi) ||
              !std::isfinite(cam.alpha) || cam.xi < -1.0 || cam.xi > 1.0 ||
              cam.alpha < 0.0 || cam.alpha > 1.0) {
            std::cerr << "Invalid config.x3_remap_virtual_cameras[" << i
                      << "] values" << std::endl;
            std::abort();
          }

          x3_remap_virtual_cameras.emplace_back(cam);
        }
      }

      const auto extrinsic_it = root->find("config.x3_mcap_T_imu_cam0");
      if (extrinsic_it != root->end()) {
        if (!extrinsic_it->is_object()) {
          std::cerr << "config.x3_mcap_T_imu_cam0 must be an object"
                    << std::endl;
          std::abort();
        }

        X3McapImuCam0Config extrinsic;
        try {
          extrinsic.px = extrinsic_it->at("px").get<double>();
          extrinsic.py = extrinsic_it->at("py").get<double>();
          extrinsic.pz = extrinsic_it->at("pz").get<double>();
          extrinsic.qx = extrinsic_it->at("qx").get<double>();
          extrinsic.qy = extrinsic_it->at("qy").get<double>();
          extrinsic.qz = extrinsic_it->at("qz").get<double>();
          extrinsic.qw = extrinsic_it->at("qw").get<double>();
        } catch (const std::exception& e) {
          std::cerr << "Invalid config.x3_mcap_T_imu_cam0: " << e.what()
                    << std::endl;
          std::abort();
        }

        const double quaternion_norm = std::sqrt(
            extrinsic.qx * extrinsic.qx + extrinsic.qy * extrinsic.qy +
            extrinsic.qz * extrinsic.qz + extrinsic.qw * extrinsic.qw);
        if (!std::isfinite(extrinsic.px) || !std::isfinite(extrinsic.py) ||
            !std::isfinite(extrinsic.pz) || !std::isfinite(quaternion_norm) ||
            std::abs(quaternion_norm - 1.0) > 1e-6) {
          std::cerr << "Invalid config.x3_mcap_T_imu_cam0 values; translation "
                       "must be finite and quaternion must have unit norm"
                    << std::endl;
          std::abort();
        }
        extrinsic.configured = true;
        x3_mcap_T_imu_cam0 = extrinsic;
      }

      const auto crop_it = root->find("config.x3_mcap_calib_crop");
      if (crop_it != root->end()) {
        if (!crop_it->is_object()) {
          std::cerr << "config.x3_mcap_calib_crop must be an object"
                    << std::endl;
          std::abort();
        }

        X3McapCalibrationCropConfig crop;
        try {
          crop.src_width = crop_it->at("src_width").get<double>();
          crop.src_height = crop_it->at("src_height").get<double>();
          crop.dst_width = crop_it->at("dst_width").get<double>();
          crop.dst_height = crop_it->at("dst_height").get<double>();
        } catch (const std::exception& e) {
          std::cerr << "Invalid config.x3_mcap_calib_crop: " << e.what()
                    << std::endl;
          std::abort();
        }

        if (!std::isfinite(crop.src_width) || !std::isfinite(crop.src_height) ||
            !std::isfinite(crop.dst_width) || !std::isfinite(crop.dst_height) ||
            !(crop.src_width > 0.0) || !(crop.src_height > 0.0) ||
            !(crop.dst_width > 0.0) || !(crop.dst_height > 0.0) ||
            crop.dst_width > crop.src_width ||
            crop.dst_height > crop.src_height) {
          std::cerr << "Invalid config.x3_mcap_calib_crop values; dimensions "
                       "must be finite and satisfy 0 < dst <= src"
                    << std::endl;
          std::abort();
        }
        crop.configured = true;
        x3_mcap_calib_crop = crop;
      }

      const auto imu_noise_it = root->find("config.x3_mcap_imu_noise");
      if (imu_noise_it != root->end()) {
        if (!imu_noise_it->is_object()) {
          std::cerr << "config.x3_mcap_imu_noise must be an object"
                    << std::endl;
          std::abort();
        }

        auto read_noise_vector = [&](const char* field,
                                     std::array<double, 3>& values) {
          const auto field_it = imu_noise_it->find(field);
          if (field_it == imu_noise_it->end() || !field_it->is_array() ||
              field_it->size() != values.size()) {
            std::cerr << "config.x3_mcap_imu_noise." << field
                      << " must be an array of three positive numbers"
                      << std::endl;
            std::abort();
          }
          for (size_t i = 0; i < values.size(); ++i) {
            if (!(*field_it)[i].is_number()) {
              std::cerr << "config.x3_mcap_imu_noise." << field << "[" << i
                        << "] must be a positive number" << std::endl;
              std::abort();
            }
            values[i] = (*field_it)[i].get<double>();
            if (!std::isfinite(values[i]) || !(values[i] > 0.0)) {
              std::cerr << "config.x3_mcap_imu_noise." << field << "[" << i
                        << "] must be finite and > 0" << std::endl;
              std::abort();
            }
          }
        };

        X3McapImuNoiseConfig imu_noise;
        read_noise_vector("accel_noise_std", imu_noise.accel_noise_std);
        read_noise_vector("gyro_noise_std", imu_noise.gyro_noise_std);
        read_noise_vector("accel_bias_std", imu_noise.accel_bias_std);
        read_noise_vector("gyro_bias_std", imu_noise.gyro_bias_std);
        imu_noise.configured = true;
        x3_mcap_imu_noise = imu_noise;
      }
    }
  }

  if (optical_flow_rig_mode != "stereo_overlap" &&
      optical_flow_rig_mode != "no_overlap_multicam") {
    std::cerr << "Unsupported config.optical_flow_rig_mode "
              << optical_flow_rig_mode << std::endl;
    std::abort();
  }

  try {
    FeatureMask::validate(feature_exclusion_polygons_normalized,
                          feature_exclusion_margin_px,
                          "config.feature_exclusion_polygons_normalized");
  } catch (const std::exception& e) {
    std::cerr << "Invalid feature exclusion mask: " << e.what() << std::endl;
    std::abort();
  }

  if (!std::isfinite(vio_reprojection_outlier_threshold_px) ||
      vio_reprojection_outlier_threshold_px < 0.0) {
    std::cerr << "config.vio_reprojection_outlier_threshold_px must be finite "
                 "and >= 0"
              << std::endl;
    std::abort();
  }

  if (!(vio_imu_consistency_std_px > 0.0) ||
      !(vio_imu_consistency_chi2_thresh > 0.0) || vio_track_static_ema < 0.0 ||
      vio_track_static_ema >= 1.0 || vio_track_min_static_weight < 0.0 ||
      vio_track_min_static_weight > 1.0 ||
      vio_camera_reliability_min_inliers < 1 ||
      vio_camera_reliability_min_inlier_ratio < 0.0 ||
      vio_camera_reliability_min_inlier_ratio > 1.0 ||
      vio_camera_reliability_min_coverage < 0.0 ||
      vio_camera_reliability_min_coverage > 1.0 ||
      vio_camera_reliability_enable_frames < 1 ||
      vio_camera_reliability_disable_frames < 1 || vio_imu_coast_max_s < 0.0 ||
      !(vio_visual_update_guard_max_translation_m > 0.0) ||
      !(vio_visual_update_guard_max_rotation_deg > 0.0) ||
      !(vio_visual_update_guard_max_gyro_bias_delta > 0.0) ||
      !(vio_visual_update_guard_max_accel_bias_delta > 0.0)) {
    std::cerr << "Invalid high-dynamic VIO configuration" << std::endl;
    std::abort();
  }

  if (vio_init_algorithm != "legacy_buffered" &&
      vio_init_algorithm != "orb_style_mono_inertial") {
    std::cerr << "Unsupported config.vio_init_algorithm " << vio_init_algorithm
              << std::endl;
    std::abort();
  }

  if (vio_init_mode != "immediate" && vio_init_mode != "buffered") {
    std::cerr << "Unsupported config.vio_init_mode " << vio_init_mode
              << std::endl;
    std::abort();
  }

  if (vio_init_visual_retry_interval_frames < 1 ||
      vio_init_metric_retry_interval_frames < 1) {
    std::cerr << "VIO init retry intervals must be >= 1" << std::endl;
    std::abort();
  }

  if (vio_init_apriltag_detection_mode != "eager" &&
      vio_init_apriltag_detection_mode != "lazy_keyframes") {
    std::cerr << "Unsupported config.vio_init_apriltag_detection_mode "
              << vio_init_apriltag_detection_mode << std::endl;
    std::abort();
  }

  if (vio_init_debug_csv_mode != "off" &&
      vio_init_debug_csv_mode != "accepted" &&
      vio_init_debug_csv_mode != "all") {
    std::cerr << "Unsupported config.vio_init_debug_csv_mode "
              << vio_init_debug_csv_mode << std::endl;
    std::abort();
  }

  if (vio_init_inertial_jacobian_mode != "numeric" &&
      vio_init_inertial_jacobian_mode != "analytic") {
    std::cerr << "Unsupported config.vio_init_inertial_jacobian_mode "
              << vio_init_inertial_jacobian_mode << std::endl;
    std::abort();
  }

  if (vio_init_apriltag_enabled && vio_init_apriltag_family != "tag36h11") {
    std::cerr << "Unsupported config.vio_init_apriltag_family "
              << vio_init_apriltag_family << std::endl;
    std::abort();
  }

  if (vio_apriltag_localmap_enabled &&
      vio_apriltag_localmap_obs_std_dev <= 0.0) {
    std::cerr << "config.vio_apriltag_localmap_obs_std_dev must be > 0"
              << std::endl;
    std::abort();
  }

  if (vio_apriltag_localmap_enabled &&
      vio_apriltag_localmap_max_reproj_error_px < 0.0) {
    std::cerr << "config.vio_apriltag_localmap_max_reproj_error_px must be >= 0"
              << std::endl;
    std::abort();
  }

  if (vio_apriltag_localmap_enabled &&
      vio_apriltag_localmap_max_pnp_rmse_px < 0.0) {
    std::cerr << "config.vio_apriltag_localmap_max_pnp_rmse_px must be >= 0"
              << std::endl;
    std::abort();
  }
  if (vio_apriltag_localmap_online_registration_enabled &&
      (vio_apriltag_localmap_registration_min_frames < 2 ||
       !(vio_apriltag_localmap_registration_window_s > 0.0) ||
       !(vio_apriltag_localmap_registration_cluster_radius_m > 0.0) ||
       !(vio_apriltag_localmap_registration_max_rotation_deg > 0.0))) {
    std::cerr << "Invalid online AprilTag localmap registration configuration"
              << std::endl;
    std::abort();
  }
  if (apriltag_canonical_enabled &&
      (apriltag_canonical_ids.size() > 2 || apriltag_canonical_min_frames < 1 ||
       !(apriltag_canonical_cluster_radius_m > 0.0) ||
       !(apriltag_canonical_second_max_initial_distance_m > 0.0) ||
       apriltag_canonical_lateral_deadband_m < 0.0 ||
       !(apriltag_canonical_max_position_error_m > 0.0))) {
    std::cerr << "Invalid canonical AprilTag configuration" << std::endl;
    std::abort();
  }
  if (vio_feature_localmap_max_points < 1 ||
      !(vio_feature_localmap_active_radius_m > 0.0) ||
      vio_feature_localmap_prune_radius_m <
          vio_feature_localmap_active_radius_m ||
      vio_feature_localmap_min_observations < 2 ||
      vio_feature_localmap_min_descriptor_observations < 1 ||
      vio_feature_localmap_min_descriptor_observations >
          vio_feature_localmap_min_observations ||
      !(vio_feature_localmap_min_parallax_deg >= 0.0) ||
      !(vio_feature_localmap_max_reproj_rmse_px > 0.0) ||
      vio_feature_localmap_max_promotions_per_kf < 1 ||
      vio_feature_localmap_descriptor_consistency_hamming < 0 ||
      vio_feature_localmap_descriptor_consistency_hamming > 256 ||
      !(vio_feature_localmap_projection_radius_px > 0.0) ||
      vio_feature_localmap_max_hamming < 0 ||
      vio_feature_localmap_max_hamming > 256 ||
      !(vio_feature_localmap_second_best_ratio > 1.0) ||
      vio_feature_localmap_pnp_min_inliers < 4 ||
      !(vio_feature_localmap_pnp_reproj_px > 0.0) ||
      vio_feature_localmap_max_matches_per_frame <
          vio_feature_localmap_pnp_min_inliers ||
      !(vio_feature_localmap_obs_std_dev > 0.0) ||
      vio_feature_localmap_huber_thresh < 0.0 ||
      vio_feature_localmap_max_reproj_error_px < 0.0) {
    std::cerr << "Invalid VIO feature LocalMap configuration" << std::endl;
    std::abort();
  }

  if (mapper_apriltag_enabled && mapper_apriltag_family != "tag36h11") {
    std::cerr << "Unsupported config.mapper_apriltag_family "
              << mapper_apriltag_family << std::endl;
    std::abort();
  }
  if (mapper_apriltag_enabled && !(mapper_apriltag_size_m > 0.0)) {
    std::cerr << "config.mapper_apriltag_size_m must be > 0" << std::endl;
    std::abort();
  }
  if (mapper_apriltag_detection_threads < 0 ||
      mapper_apriltag_min_frames_per_tag < 2 ||
      mapper_apriltag_init_max_reproj_error_px < 0.0 ||
      !(mapper_apriltag_obs_std_dev > 0.0) ||
      mapper_apriltag_huber_thresh < 0.0 ||
      !(mapper_apriltag_joint_weight > 0.0) ||
      mapper_apriltag_joint_huber_px < 0.0 || !(mapper_prior_weight > 0.0) ||
      mapper_prior_huber_thresh < 0.0 ||
      !(mapper_bootstrap_chain_translation_std_m > 0.0) ||
      !(mapper_bootstrap_chain_rotation_std_deg > 0.0) ||
      mapper_temporal_match_neighbors < 1 ||
      !(mapper_pose_guided_epipolar_threshold > 0.0) ||
      mapper_loop_rotation_gate_deg < 0.0 ||
      mapper_loop_translation_gate_deg < 0.0 ||
      mapper_loop_min_baseline_m < 0.0 ||
      !(mapper_visual_seed_weight > 0.0 && mapper_visual_seed_weight <= 1.0) ||
      mapper_dynamic_track_min_evidence < 1 ||
      mapper_dynamic_track_reject_ratio < 0.0 ||
      mapper_dynamic_track_reject_ratio > 1.0 ||
      mapper_dynamic_track_min_static_weight < 0.0 ||
      mapper_dynamic_track_min_static_weight > 1.0 ||
      mapper_dynamic_track_min_static_weight >
          mapper_dynamic_track_reject_ratio ||
      vio_mapper_export_min_static_weight < 0.0 ||
      vio_mapper_export_min_static_weight > 1.0 ||
      mapper_loop_min_time_separation_s < 0.0 ||
      mapper_loop_pnp_min_inliers < 4 ||
      mapper_loop_pnp_min_inlier_ratio <= 0.0 ||
      mapper_loop_pnp_min_inlier_ratio > 1.0 ||
      !(mapper_loop_pnp_reproj_threshold_px > 0.0) ||
      mapper_loop_min_confirmed_keyframes < 1 ||
      !(mapper_loop_confirmation_translation_m > 0.0) ||
      !(mapper_loop_confirmation_rotation_deg > 0.0)) {
    std::cerr << "Invalid mapper AprilTag configuration" << std::endl;
    std::abort();
  }
  if (mapper_bootstrap_prior_mode != "fixed_chain" &&
      mapper_bootstrap_prior_mode != "covariance_chain") {
    std::cerr << "Unsupported config.mapper_bootstrap_prior_mode "
              << mapper_bootstrap_prior_mode << std::endl;
    std::abort();
  }
  if (mapper_backend_mode != "legacy_full_ba" &&
      mapper_backend_mode != "vio_pose_graph") {
    std::cerr << "Unsupported config.mapper_backend_mode "
              << mapper_backend_mode << std::endl;
    std::abort();
  }
  if (vio_mapper_track_export_enabled && !vio_feature_localmap_enabled) {
    std::cerr << "config.vio_mapper_track_export_enabled requires "
                 "config.vio_feature_localmap_enabled"
              << std::endl;
    std::abort();
  }
}
}  // namespace basalt

namespace cereal {

template <class Archive>
std::string save_minimal(const Archive& ar,
                         const basalt::LinearizationType& linearization_type) {
  UNUSED(ar);
  auto name = magic_enum::enum_name(linearization_type);
  return std::string(name);
}

template <class Archive>
void load_minimal(const Archive& ar,
                  basalt::LinearizationType& linearization_type,
                  const std::string& name) {
  UNUSED(ar);

  auto lin_enum = magic_enum::enum_cast<basalt::LinearizationType>(name);

  if (lin_enum.has_value()) {
    linearization_type = lin_enum.value();
  } else {
    std::cerr << "Could not find the LinearizationType for " << name
              << std::endl;
    std::abort();
  }
}

template <class Archive>
void serialize(Archive& ar, basalt::VioConfig& config) {
  ar(CEREAL_NVP(config.optical_flow_type));
  ar(CEREAL_NVP(config.optical_flow_detection_grid_size));
  ar(CEREAL_NVP(config.optical_flow_max_recovered_dist2));
  ar(CEREAL_NVP(config.optical_flow_pattern));
  ar(CEREAL_NVP(config.optical_flow_max_iterations));
  ar(CEREAL_NVP(config.optical_flow_epipolar_error));
  ar(CEREAL_NVP(config.optical_flow_levels));
  ar(CEREAL_NVP(config.optical_flow_skip_frames));

  ar(CEREAL_NVP(config.vio_linearization_type));
  ar(CEREAL_NVP(config.vio_sqrt_marg));
  ar(CEREAL_NVP(config.vio_max_states));
  ar(CEREAL_NVP(config.vio_max_kfs));
  ar(CEREAL_NVP(config.vio_min_frames_after_kf));
  ar(CEREAL_NVP(config.vio_new_kf_keypoints_thresh));
  ar(CEREAL_NVP(config.vio_debug));
  ar(CEREAL_NVP(config.vio_extended_logging));
  ar(CEREAL_NVP(config.vio_max_iterations));
  //  ar(CEREAL_NVP(config.vio_outlier_threshold));
  //  ar(CEREAL_NVP(config.vio_filter_iteration));

  ar(CEREAL_NVP(config.vio_obs_std_dev));
  ar(CEREAL_NVP(config.vio_obs_huber_thresh));
  ar(CEREAL_NVP(config.vio_min_triangulation_dist));

  ar(CEREAL_NVP(config.vio_init_imu_avg_window_s));
  ar(CEREAL_NVP(config.vio_init_algorithm));
  ar(CEREAL_NVP(config.vio_init_mode));
  ar(CEREAL_NVP(config.vio_init_min_window_s));
  ar(CEREAL_NVP(config.vio_init_max_window_s));
  ar(CEREAL_NVP(config.vio_init_min_frames));
  ar(CEREAL_NVP(config.vio_init_min_keyframes));
  ar(CEREAL_NVP(config.vio_init_max_keyframes));
  ar(CEREAL_NVP(config.vio_init_min_tracks_total));
  ar(CEREAL_NVP(config.vio_init_min_tracks_per_cam));
  ar(CEREAL_NVP(config.vio_init_min_track_length));
  ar(CEREAL_NVP(config.vio_init_min_parallax_px));
  ar(CEREAL_NVP(config.vio_init_min_imu_samples));
  ar(CEREAL_NVP(config.vio_init_static_window_s));
  ar(CEREAL_NVP(config.vio_init_static_min_samples));
  ar(CEREAL_NVP(config.vio_init_static_gyro_std_thresh));
  ar(CEREAL_NVP(config.vio_init_static_accel_std_thresh));
  ar(CEREAL_NVP(config.vio_init_static_accel_norm_tolerance));
  ar(CEREAL_NVP(config.vio_init_max_bg_norm));
  ar(CEREAL_NVP(config.vio_init_max_ba_norm));
  ar(CEREAL_NVP(config.vio_init_visual_min_landmarks));
  ar(CEREAL_NVP(config.vio_init_visual_min_positive_depth_ratio));
  ar(CEREAL_NVP(config.vio_init_visual_max_reproj_rmse_px));
  ar(CEREAL_NVP(config.vio_init_visual_max_iterations));

  ar(CEREAL_NVP(config.vio_init_metric_initializer));
  ar(CEREAL_NVP(config.vio_init_landmark_injection));
  ar(CEREAL_NVP(config.vio_init_landmark_injection_max));
  ar(CEREAL_NVP(config.vio_init_landmark_injection_min_obs));
  ar(CEREAL_NVP(config.vio_init_landmark_injection_max_inv_dist));
  ar(CEREAL_NVP(config.vio_init_inertial_min_scale));
  ar(CEREAL_NVP(config.vio_init_inertial_max_scale));
  ar(CEREAL_NVP(config.vio_init_inertial_max_gravity_error));
  ar(CEREAL_NVP(config.vio_init_inertial_max_residual));
  ar(CEREAL_NVP(config.vio_init_inertial_max_condition));
  ar(CEREAL_NVP(config.vio_init_orb_min_time_s));
  ar(CEREAL_NVP(config.vio_init_orb_min_keyframes));
  ar(CEREAL_NVP(config.vio_init_orb_min_matches));
  ar(CEREAL_NVP(config.vio_init_orb_min_parallax_deg));
  ar(CEREAL_NVP(config.vio_init_orb_max_reproj_error_px));
  ar(CEREAL_NVP(config.vio_init_orb_visual_ba_iterations));
  ar(CEREAL_NVP(config.vio_init_orb_inertial_iterations));
  ar(CEREAL_NVP(config.vio_init_orb_full_ba_iterations));
  ar(CEREAL_NVP(config.vio_init_visual_retry_interval_frames));
  ar(CEREAL_NVP(config.vio_init_metric_retry_interval_frames));
  ar(CEREAL_NVP(config.vio_init_apriltag_detection_mode));
  ar(CEREAL_NVP(config.vio_init_debug_csv_mode));
  ar(CEREAL_NVP(config.vio_init_parallel_pair_estimation));
  ar(CEREAL_NVP(config.vio_init_inertial_jacobian_mode));
  ar(CEREAL_NVP(config.vio_init_apriltag_enabled));
  ar(CEREAL_NVP(config.vio_init_apriltag_family));
  ar(CEREAL_NVP(config.vio_init_apriltag_size_m));
  ar(CEREAL_NVP(config.vio_init_apriltag_min_frames));
  ar(CEREAL_NVP(config.vio_init_apriltag_min_obs_per_tag));
  ar(CEREAL_NVP(config.vio_init_apriltag_max_reproj_error_px));
  ar(CEREAL_NVP(config.vio_init_apriltag_pose_weight));
  ar(CEREAL_NVP(config.vio_init_apriltag_scale_weight));
  ar(CEREAL_NVP(config.vio_init_apriltag_cache_path));
  ar(CEREAL_NVP(config.vio_apriltag_localmap_enabled));
  ar(CEREAL_NVP(config.vio_apriltag_localmap_obs_std_dev));
  ar(CEREAL_NVP(config.vio_apriltag_localmap_huber_thresh));
  ar(CEREAL_NVP(config.vio_apriltag_localmap_max_reproj_error_px));
  ar(CEREAL_NVP(config.vio_apriltag_localmap_max_pnp_rmse_px));
  ar(CEREAL_NVP(config.apriltag_canonical_enabled));
  ar(CEREAL_NVP(config.apriltag_canonical_ids));
  ar(CEREAL_NVP(config.apriltag_canonical_min_frames));
  ar(CEREAL_NVP(config.apriltag_canonical_cluster_radius_m));
  ar(CEREAL_NVP(config.apriltag_canonical_second_max_initial_distance_m));
  ar(CEREAL_NVP(config.apriltag_canonical_lateral_deadband_m));
  ar(CEREAL_NVP(config.apriltag_canonical_max_position_error_m));
  ar(CEREAL_NVP(config.vio_no_overlap_reference_cam));
  ar(CEREAL_NVP(config.vio_no_overlap_secondary_start_frame));
  ar(CEREAL_NVP(config.vio_no_overlap_lock_selected_cam_after_init));
  ar(CEREAL_NVP(config.vio_no_overlap_reenable_secondary_after_start_frame));

  ar(CEREAL_NVP(config.vio_enforce_realtime));

  ar(CEREAL_NVP(config.vio_use_lm));
  ar(CEREAL_NVP(config.vio_lm_lambda_initial));
  ar(CEREAL_NVP(config.vio_lm_lambda_min));
  ar(CEREAL_NVP(config.vio_lm_lambda_max));

  ar(CEREAL_NVP(config.vio_scale_jacobian));

  ar(CEREAL_NVP(config.vio_init_pose_weight));
  ar(CEREAL_NVP(config.vio_init_ba_weight));
  ar(CEREAL_NVP(config.vio_init_bg_weight));

  ar(CEREAL_NVP(config.vio_marg_lost_landmarks));
  ar(CEREAL_NVP(config.vio_kf_marg_feature_ratio));

  ar(CEREAL_NVP(config.mapper_obs_std_dev));
  ar(CEREAL_NVP(config.mapper_obs_huber_thresh));
  ar(CEREAL_NVP(config.mapper_detection_num_points));
  ar(CEREAL_NVP(config.mapper_num_frames_to_match));
  ar(CEREAL_NVP(config.mapper_frames_to_match_threshold));
  ar(CEREAL_NVP(config.mapper_min_matches));
  ar(CEREAL_NVP(config.mapper_ransac_threshold));
  ar(CEREAL_NVP(config.mapper_min_track_length));
  ar(CEREAL_NVP(config.mapper_max_hamming_distance));
  ar(CEREAL_NVP(config.mapper_second_best_test_ratio));
  ar(CEREAL_NVP(config.mapper_bow_num_bits));
  ar(CEREAL_NVP(config.mapper_min_triangulation_dist));
  ar(CEREAL_NVP(config.mapper_no_factor_weights));
  ar(CEREAL_NVP(config.mapper_use_factors));

  ar(CEREAL_NVP(config.mapper_use_lm));
  ar(CEREAL_NVP(config.mapper_lm_lambda_min));
  ar(CEREAL_NVP(config.mapper_lm_lambda_max));

  ar(CEREAL_NVP(config.mapper_apriltag_enabled));
  ar(CEREAL_NVP(config.mapper_apriltag_family));
  ar(CEREAL_NVP(config.mapper_apriltag_size_m));
  ar(CEREAL_NVP(config.mapper_apriltag_detection_threads));
  ar(CEREAL_NVP(config.mapper_apriltag_min_frames_per_tag));
  ar(CEREAL_NVP(config.mapper_apriltag_init_max_reproj_error_px));
  ar(CEREAL_NVP(config.mapper_apriltag_obs_std_dev));
  ar(CEREAL_NVP(config.mapper_apriltag_huber_thresh));
  ar(CEREAL_NVP(config.mapper_apriltag_allowed_cams));
}
}  // namespace cereal
