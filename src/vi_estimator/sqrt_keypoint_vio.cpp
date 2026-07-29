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

#include <basalt/vi_estimator/marg_helper.h>
#include <basalt/vi_estimator/sqrt_keypoint_vio.h>

#include <basalt/optimization/accumulator.h>
#include <basalt/utils/apriltag.h>
#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/assert.h>
#include <basalt/utils/ba_utils.h>
#include <basalt/utils/keypoints.h>
#include <basalt/utils/system_utils.h>
#include <basalt/vi_estimator/sc_ba_base.h>
#include <basalt/utils/cast_utils.hpp>
#include <basalt/utils/format.hpp>
#include <basalt/utils/time_utils.hpp>

#include <basalt/linearization/linearization_base.hpp>

#include <fmt/format.h>

#include <opencv2/calib3d.hpp>

#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>
#pragma GCC diagnostic pop

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>

namespace basalt {

namespace {

std::array<cv::Point3d, 4> makeApriltagObjectPoints(double tag_size_m) {
  return {cv::Point3d(0.0, 0.0, 0.0), cv::Point3d(tag_size_m, 0.0, 0.0),
          cv::Point3d(tag_size_m, tag_size_m, 0.0),
          cv::Point3d(0.0, tag_size_m, 0.0)};
}

Eigen::Matrix3d rodriguesToMatrix(const cv::Mat& rvec) {
  cv::Mat R_cv;
  cv::Rodrigues(rvec, R_cv);
  Eigen::Matrix3d R;
  for (int r = 0; r < 3; r++) {
    for (int c = 0; c < 3; c++) R(r, c) = R_cv.at<double>(r, c);
  }
  return R;
}

std::string joinIds(const std::vector<int>& ids) {
  std::ostringstream os;
  for (size_t i = 0; i < ids.size(); i++) {
    if (i > 0) os << '|';
    os << ids[i];
  }
  return os.str();
}

double percentileCopy(std::vector<double> values, double q) {
  if (values.empty()) return 0.0;
  if (q <= 0.0) return *std::min_element(values.begin(), values.end());
  if (q >= 1.0) return *std::max_element(values.begin(), values.end());

  const double pos = q * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = static_cast<size_t>(std::ceil(pos));
  std::nth_element(values.begin(), values.begin() + lo, values.end());
  const double vlo = values[lo];
  if (hi == lo) return vlo;
  std::nth_element(values.begin(), values.begin() + hi, values.end());
  const double vhi = values[hi];
  return vlo + (vhi - vlo) * (pos - static_cast<double>(lo));
}

}  // namespace

template <class Scalar_>
SqrtKeypointVioEstimator<Scalar_>::SqrtKeypointVioEstimator(
    const Eigen::Vector3d& g_, const basalt::Calibration<double>& calib_,
    const VioConfig& config_)
    : take_kf(true),
      frames_after_kf(0),
      g(g_.cast<Scalar>()),
      initialized(false),
      init_state_t_ns(0),
      init_vel_w_i(Vec3::Zero()),
      init_bg(Vec3::Zero()),
      init_ba(Vec3::Zero()),
      config(config_),
      mapper_feature_mask(config_.feature_exclusion_polygons_normalized,
                          config_.feature_exclusion_margin_px,
                          config_.feature_exclusion_mask_paths),
      lambda(config_.vio_lm_lambda_initial),
      min_lambda(config_.vio_lm_lambda_min),
      max_lambda(config_.vio_lm_lambda_max),
      lambda_vee(2) {
  obs_std_dev = Scalar(config.vio_obs_std_dev);
  huber_thresh = Scalar(config.vio_obs_huber_thresh);
  calib = calib_.cast<Scalar>();
  camera_reliable_streak.assign(calib.intrinsics.size(), 0);
  camera_unreliable_streak.assign(calib.intrinsics.size(), 0);
  camera_reliability.assign(calib.intrinsics.size(), 0.0);

  if (!config.vio_init_apriltag_cache_path.empty()) {
    init_apriltag_cache = std::make_shared<ApriltagDetectionCache>();
    init_apriltag_cache->loadCsv(config.vio_init_apriltag_cache_path);
    std::cout << "Loaded AprilTag init cache from "
              << config.vio_init_apriltag_cache_path << ": "
              << init_apriltag_cache->observationCount()
              << " detections across "
              << init_apriltag_cache->frameCameraCount()
              << " frame-camera entries" << std::endl;
  }

  // Setup marginalization
  marg_data.is_sqrt = config.vio_sqrt_marg;
  marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  // Version without prior
  nullspace_marg_data.is_sqrt = marg_data.is_sqrt;
  nullspace_marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  nullspace_marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  if (marg_data.is_sqrt) {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(
        std::sqrt(Scalar(config.vio_init_pose_weight)));
    // prior on yaw
    marg_data.H(5, 5) = std::sqrt(Scalar(config.vio_init_pose_weight));

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() =
        std::sqrt(Scalar(config.vio_init_ba_weight));
    marg_data.H.diagonal().template segment<3>(12).array() =
        std::sqrt(Scalar(config.vio_init_bg_weight));
  } else {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(
        Scalar(config.vio_init_pose_weight));
    // prior on yaw
    marg_data.H(5, 5) = Scalar(config.vio_init_pose_weight);

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() =
        Scalar(config.vio_init_ba_weight);
    marg_data.H.diagonal().template segment<3>(12).array() =
        Scalar(config.vio_init_bg_weight);
  }

  mapper_export_marg_data = marg_data;

  std::cout << "marg_H (sqrt:" << marg_data.is_sqrt << ")\n"
            << marg_data.H << std::endl;

  gyro_bias_sqrt_weight = calib.gyro_bias_std.array().inverse();
  accel_bias_sqrt_weight = calib.accel_bias_std.array().inverse();

  max_states = config.vio_max_states;
  max_kfs = config.vio_max_kfs;

  opt_started = false;
  measure_frame_counter = 0;

  vision_data_queue.set_capacity(10);
  imu_data_queue.set_capacity(300);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::queueFinalizedPose(int64_t t_ns,
                                                           const SE3& T_w_i) {
  if (!out_finalized_pose_queue || t_ns <= last_finalized_pose_t_ns) return;
  finalized_poses_pending[t_ns] = T_w_i;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::publishFinalizedPosesBefore(
    int64_t oldest_active_t_ns) {
  if (!out_finalized_pose_queue) return;

  for (auto it = finalized_poses_pending.begin();
       it != finalized_poses_pending.end() && it->first < oldest_active_t_ns;) {
    if (it->first > last_finalized_pose_t_ns) {
      VioFinalizedPoseData::Ptr data(new VioFinalizedPoseData(
          it->first, it->second.template cast<double>()));
      out_finalized_pose_queue->push(data);
      last_finalized_pose_t_ns = it->first;
    }
    it = finalized_poses_pending.erase(it);
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::publishAllFinalizedPoses() {
  if (!out_finalized_pose_queue) return;

  for (auto it = finalized_poses_pending.begin();
       it != finalized_poses_pending.end();) {
    if (it->first > last_finalized_pose_t_ns) {
      VioFinalizedPoseData::Ptr data(new VioFinalizedPoseData(
          it->first, it->second.template cast<double>()));
      out_finalized_pose_queue->push(data);
      last_finalized_pose_t_ns = it->first;
    }
    it = finalized_poses_pending.erase(it);
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::setDebugOutputDir(
    const std::string& path) {
  debug_output_dir = path;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::useBufferedInit() const {
  return config.vio_init_mode == "buffered";
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::useOrbStyleVioInit() const {
  return OrbStyleVioInitializerOptions::fromConfig(config).enabled;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::appendInitImuSamples(
    const std::vector<typename ImuData<Scalar>::Ptr>& samples) {
  for (const auto& sample : samples) init_imu_buffer.emplace_back(sample);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::appendInitFrame(
    const OpticalFlowResult::Ptr& frame) {
  init_frame_buffer.emplace_back(frame);
  ++init_input_frame_counter;
  if (config.vio_init_apriltag_detection_mode == "eager") {
    detectInitApriltags(frame);
  }
  trimInitBuffers(frame->t_ns);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::trimInitBuffers(int64_t newest_t_ns) {
  if (config.vio_init_max_window_s <= 0.0) return;

  const int64_t max_window_ns =
      static_cast<int64_t>(config.vio_init_max_window_s * 1e9);
  const int64_t min_t_ns = newest_t_ns - max_window_ns;

  while (!init_frame_buffer.empty() && init_frame_buffer.front() &&
         init_frame_buffer.front()->t_ns < min_t_ns) {
    init_frame_buffer.pop_front();
  }
  while (!init_imu_buffer.empty() && init_imu_buffer.front() &&
         init_imu_buffer.front()->t_ns < min_t_ns) {
    init_imu_buffer.pop_front();
  }
  while (!init_apriltag_observations.empty() &&
         init_apriltag_observations.front().t_ns < min_t_ns) {
    init_apriltag_observations.pop_front();
  }
  for (auto it = init_apriltag_processed_frames.begin();
       it != init_apriltag_processed_frames.end();) {
    if (it->first < min_t_ns) {
      it = init_apriltag_processed_frames.erase(it);
    } else {
      ++it;
    }
  }
  std::lock_guard<std::mutex> cache_lock(init_relative_pose_cache_mutex);
  for (auto it = init_relative_pose_cache.begin();
       it != init_relative_pose_cache.end();) {
    if (std::get<1>(it->first) < min_t_ns ||
        std::get<2>(it->first) < min_t_ns) {
      it = init_relative_pose_cache.erase(it);
    } else {
      ++it;
    }
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::ensureInitApriltagsForKeyframes() {
  Timer timer;
  if (config.vio_init_parallel_pair_estimation &&
      init_keyframe_buffer.size() > 1) {
    tbb::parallel_for(
        tbb::blocked_range<size_t>(0, init_keyframe_buffer.size()),
        [&](const tbb::blocked_range<size_t>& range) {
          for (size_t i = range.begin(); i != range.end(); ++i) {
            detectInitApriltags(init_keyframe_buffer[i]);
          }
        });
  } else {
    for (const auto& frame : init_keyframe_buffer) detectInitApriltags(frame);
  }
  stats_sums_.add("vio_init_apriltag_detection_s", timer.elapsed()).format("s");
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::detectInitApriltags(
    const OpticalFlowResult::Ptr& frame) {
  if (!config.vio_init_apriltag_enabled || !frame || !frame->input_images ||
      (config.apriltag_sizes_m.empty() &&
       config.vio_init_apriltag_size_m <= 0.0) ||
      config.vio_init_apriltag_family != "tag36h11") {
    return;
  }

  std::shared_ptr<ApriltagDetector> detector;
  if (!init_apriltag_cache) {
    if (config.vio_init_apriltag_detection_mode == "lazy_keyframes" &&
        config.vio_init_parallel_pair_estimation) {
      detector = std::make_shared<ApriltagDetector>(0);
    } else {
      std::lock_guard<std::mutex> lock(init_apriltag_detection_mutex);
      if (!init_apriltag_detector) {
        init_apriltag_detector = std::make_shared<ApriltagDetector>(0);
      }
      detector = init_apriltag_detector;
    }
  }

  InitApriltagDetectionStats local_stats;
  std::vector<InitApriltagObservation> accepted_observations;

  for (size_t cam_id = 0; cam_id < frame->input_images->img_data.size();
       cam_id++) {
    if (!isApriltagCamAllowed(cam_id)) continue;
    if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(init_apriltag_detection_mutex);
      const auto processed_key = std::make_pair(frame->t_ns, cam_id);
      if (!init_apriltag_processed_frames.insert(processed_key).second) {
        continue;
      }
    }

    const auto& img_data = frame->input_images->img_data[cam_id];
    if (!init_apriltag_cache && !img_data.img) continue;

    std::vector<ApriltagDetection> detections;
    if (init_apriltag_cache) {
      const auto* cached_detections =
          init_apriltag_cache->find(frame->t_ns, static_cast<int>(cam_id));
      if (!cached_detections) continue;
      detections = *cached_detections;
      ++local_stats.cache_hits;
    } else {
      detector->detectTagQuads(*img_data.img, detections);
    }
    local_stats.detections += detections.size();

    for (const ApriltagDetection& detection : detections) {
      if (!config.isApriltagIdAllowed(detection.id)) continue;
      const std::optional<double> tag_size_m =
          basalt::apriltagSizeForId(config.apriltag_sizes_m, detection.id,
          config.vio_init_apriltag_size_m);
      if (!tag_size_m) {
        ++local_stats.unmapped;
        continue;
      }
      std::array<Vec2, 4> corners_px;
      bool unproject_ok = true;
      for (int i = 0; i < 4; ++i) {
        corners_px[i] = detection.corners[i].template cast<Scalar>();
        Vec4 bearing_h;
        if (!calib.intrinsics[cam_id].unproject(corners_px[i], bearing_h) ||
            !bearing_h.template head<3>().array().isFinite().all() ||
            std::abs(static_cast<double>(bearing_h.z())) < 1e-12) {
          unproject_ok = false;
          break;
        }
      }
      if (!unproject_ok) {
        ++local_stats.unproject_failed;
        continue;
      }

      SE3 T_c_tag;
      double rmse = 0.0;
      if (!estimateApriltagT_c_tagFromCorners(cam_id, *tag_size_m, corners_px,
                                              T_c_tag, rmse)) {
        ++local_stats.pnp_failed;
        continue;
      }
      if (rmse > config.vio_init_apriltag_max_reproj_error_px) {
        ++local_stats.rmse_rejected;
        continue;
      }

      InitApriltagObservation obs;
      obs.t_ns = frame->t_ns;
      obs.cam_id = cam_id;
      obs.tag_id = detection.id;
      obs.tag_size_m = *tag_size_m;
      obs.T_c_tag = T_c_tag;
      obs.reprojection_rmse_px = rmse;
      obs.corners_px = corners_px;
      accepted_observations.emplace_back(std::move(obs));
      ++local_stats.accepted;
    }
  }

  std::lock_guard<std::mutex> lock(init_apriltag_detection_mutex);
  auto& stats = init_apriltag_detection_stats;
  stats.cache_hits += local_stats.cache_hits;
  stats.detections += local_stats.detections;
  stats.unmapped += local_stats.unmapped;
  stats.unproject_failed += local_stats.unproject_failed;
  stats.pnp_failed += local_stats.pnp_failed;
  stats.projection_failed += local_stats.projection_failed;
  stats.rmse_rejected += local_stats.rmse_rejected;
  stats.accepted += local_stats.accepted;
  for (auto& obs : accepted_observations) {
    init_apriltag_observations.emplace_back(std::move(obs));
  }
  std::sort(init_apriltag_observations.begin(),
            init_apriltag_observations.end(),
            [](const InitApriltagObservation& lhs,
               const InitApriltagObservation& rhs) {
              return std::tie(lhs.t_ns, lhs.cam_id, lhs.tag_id) <
                     std::tie(rhs.t_ns, rhs.cam_id, rhs.tag_id);
            });

  if (stats.detections > 0 &&
      (stats.last_log_t_ns == 0 ||
       frame->t_ns - stats.last_log_t_ns >= int64_t(1000000000))) {
    std::set<int64_t> active_frames;
    for (const InitApriltagObservation& obs : init_apriltag_observations) {
      active_frames.insert(obs.t_ns);
    }
    std::cout << "AprilTag init diagnostics: t_ns " << frame->t_ns
              << " cache_hits " << stats.cache_hits << " detections "
              << stats.detections << " unmapped " << stats.unmapped
              << " unproject_failed " << stats.unproject_failed
              << " pnp_failed " << stats.pnp_failed << " projection_failed "
              << stats.projection_failed << " rmse_rejected "
              << stats.rmse_rejected << " accepted_total " << stats.accepted
              << " active_observations " << init_apriltag_observations.size()
              << " active_frames " << active_frames.size() << std::endl;
    stats.last_log_t_ns = frame->t_ns;
  }
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::isApriltagCamAllowed(
    size_t cam_id) const {
  return config.vio_init_apriltag_allowed_cams.empty() ||
         std::find(config.vio_init_apriltag_allowed_cams.begin(),
                   config.vio_init_apriltag_allowed_cams.end(),
                   static_cast<int>(cam_id)) !=
             config.vio_init_apriltag_allowed_cams.end();
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::isCanonicalTagId(int tag_id) const {
  if (!config.apriltag_canonical_enabled) return true;
  return std::find(config.apriltag_canonical_ids.begin(),
                   config.apriltag_canonical_ids.end(),
                   tag_id) != config.apriltag_canonical_ids.end();
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::canonicalSecondGeometryValid(
    const SE3& T_w_tag) const {
  if (!apriltag_canonical_reference_cam_valid ||
      apriltag_canonical_primary_id < 0 ||
      apriltag_localmap_tag_poses.count(apriltag_canonical_primary_id) == 0) {
    return false;
  }
  const SE3 T_w_c_init =
      T_w_i_init *
      calib.T_i_c[apriltag_canonical_reference_cam].template cast<Scalar>();
  const Vec3 primary_c =
      T_w_c_init.inverse() *
      apriltag_localmap_tag_poses.at(apriltag_canonical_primary_id)
                             .translation();
  const Vec3 candidate_c = T_w_c_init.inverse() * T_w_tag.translation();
  const Scalar deadband = Scalar(config.apriltag_canonical_lateral_deadband_m);
  return candidate_c.norm() <=
             Scalar(config.apriltag_canonical_second_max_initial_distance_m) &&
         std::abs(primary_c.x()) >= deadband &&
         std::abs(candidate_c.x()) >= deadband &&
         primary_c.x() * candidate_c.x() < Scalar(0);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::addCanonicalTagToLocalMap(
    int tag_id, const SE3& T_w_tag, int64_t registered_t_ns,
    const std::string& source) {
  const std::optional<double> tag_size_m = basalt::apriltagSizeForId(
      config.apriltag_sizes_m, tag_id, config.vio_init_apriltag_size_m);
  if (!tag_size_m) return;
  apriltag_localmap_tag_poses[tag_id] = T_w_tag;
  apriltag_canonical_registered_t_ns[tag_id] = registered_t_ns;
  apriltag_canonical_sources[tag_id] = source;
  const auto object_points = makeApriltagObjectPoints(*tag_size_m);
  for (int corner_idx = 0; corner_idx < 4; ++corner_idx) {
    Vec3 p_tag;
    p_tag << Scalar(object_points[corner_idx].x),
        Scalar(object_points[corner_idx].y),
        Scalar(object_points[corner_idx].z);
    ApriltagLocalMapCorner corner;
    corner.tag_id = tag_id;
    corner.corner_idx = corner_idx;
    corner.p_w = T_w_tag * p_tag;
    apriltag_localmap_corners[{tag_id, corner_idx}] = corner;
  }
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::updatePendingCanonicalTag(
    int tag_id, int64_t t_ns, size_t cam_id, const SE3& T_w_tag) {
  if (!canonicalSecondGeometryValid(T_w_tag)) {
    ++apriltag_canonical_rejected_geometry_count;
    return false;
  }
  auto& samples = apriltag_canonical_pending_samples[tag_id];
  Vec3 center = Vec3::Zero();
  for (const auto& sample : samples) center += sample.T_w_tag.translation();
  if (!samples.empty()) center /= Scalar(samples.size());
  if (!samples.empty() &&
      (T_w_tag.translation() - center).norm() >
          Scalar(config.apriltag_canonical_cluster_radius_m)) {
    samples.clear();
  }
  if (!samples.empty() && samples.back().t_ns == t_ns) return false;
  samples.push_back({t_ns, cam_id, T_w_tag});
  if (samples.size() <
      static_cast<size_t>(config.apriltag_canonical_min_frames)) {
    return false;
  }

  SE3 mean = samples.front().T_w_tag;
  for (int iteration = 0; iteration < 8; ++iteration) {
    Eigen::Matrix<Scalar, 6, 1> increment = Eigen::Matrix<Scalar, 6, 1>::Zero();
    for (const auto& sample : samples) {
      increment += (mean.inverse() * sample.T_w_tag).log();
    }
    increment /= Scalar(samples.size());
    mean *= SE3::exp(increment);
    if (increment.template lpNorm<Eigen::Infinity>() < Scalar(1e-8)) break;
  }
  addCanonicalTagToLocalMap(tag_id, mean, t_ns, "runtime_cluster");
  samples.clear();
  writeApriltagLocalMapDebugCsv();
  writeCanonicalTagRegistry();
  std::cout << "Registered canonical AprilTag " << tag_id << " at t_ns " << t_ns
            << " after " << config.apriltag_canonical_min_frames
            << " consistent frames" << std::endl;
  return true;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::updatePendingApriltagTag(
    int tag_id, int64_t t_ns, size_t cam_id, const SE3& T_w_tag,
    double pnp_rmse_px) {
  auto& samples = apriltag_localmap_pending_samples[tag_id];
  const int64_t window_ns = static_cast<int64_t>(std::llround(
      config.vio_apriltag_localmap_registration_window_s * 1e9));
  while (!samples.empty() && samples.front().t_ns < t_ns - window_ns) {
    samples.erase(samples.begin());
  }

  for (auto& sample : samples) {
    if (sample.t_ns != t_ns) continue;
    if (pnp_rmse_px < sample.pnp_rmse_px) {
      sample.cam_id = cam_id;
      sample.T_w_tag = T_w_tag;
      sample.pnp_rmse_px = pnp_rmse_px;
    }
    return false;
  }

  auto meanPose = [](const Eigen::aligned_vector<CanonicalTagSample>& values) {
    SE3 mean = values.front().T_w_tag;
    for (int iteration = 0; iteration < 8; ++iteration) {
      Eigen::Matrix<Scalar, 6, 1> increment =
          Eigen::Matrix<Scalar, 6, 1>::Zero();
      for (const auto& sample : values) {
        increment += (mean.inverse() * sample.T_w_tag).log();
      }
      increment /= Scalar(values.size());
      mean *= SE3::exp(increment);
      if (increment.template lpNorm<Eigen::Infinity>() < Scalar(1e-8)) break;
    }
    return mean;
  };

  const size_t min_frames = static_cast<size_t>(
      config.vio_apriltag_localmap_registration_min_frames);
  if (samples.size() >= min_frames) {
    const SE3 mean = meanPose(samples);
    apriltag_localmap_registration_frame_counts[tag_id] = samples.size();
    auto& camera_counts = apriltag_localmap_registration_camera_counts[tag_id];
    camera_counts.clear();
    for (const auto& sample : samples) ++camera_counts[sample.cam_id];
    addCanonicalTagToLocalMap(tag_id, mean, samples.back().t_ns,
                              "online_cluster");
    samples.clear();
    writeApriltagLocalMapDebugCsv();
    writeApriltagLocalMapRegistry();
    std::cout << "Registered AprilTag localmap ID " << tag_id << " at t_ns "
              << t_ns << " after " << min_frames << " distinct frames"
              << std::endl;
    return true;
  }

  if (!samples.empty()) {
    const SE3 mean = meanPose(samples);
    const Scalar translation_error =
        (T_w_tag.translation() - mean.translation()).norm();
    const Scalar rotation_error =
        (mean.so3().inverse() * T_w_tag.so3()).log().norm();
    const Scalar max_rotation_rad =
        Scalar(config.vio_apriltag_localmap_registration_max_rotation_deg *
               std::acos(-1.0) / 180.0);
    if (translation_error >
            Scalar(config.vio_apriltag_localmap_registration_cluster_radius_m) ||
        rotation_error > max_rotation_rad) {
      return false;
    }
  }

  samples.push_back({t_ns, cam_id, T_w_tag, pnp_rmse_px});
  return false;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::writeCanonicalTagRegistry() const {
  if (!config.apriltag_canonical_enabled || debug_output_dir.empty()) return;
  std::ofstream os(debug_output_dir + "/apriltag_canonical_tags.json");
  if (!os.is_open()) return;
  os << std::setprecision(17);
  os << "{\n  \"format\": \"basalt_apriltag_canonical_tags_v1\",\n";
  os << "  \"enabled\": true,\n  \"selected_ids\": [";
  for (size_t i = 0; i < config.apriltag_canonical_ids.size(); ++i) {
    if (i) os << ", ";
    os << config.apriltag_canonical_ids[i];
  }
  os << "],\n  \"primary_tag_id\": " << apriltag_canonical_primary_id
     << ",\n  \"reference_camera_id\": " << apriltag_canonical_reference_cam
     << ",\n  \"tags\": [\n";
  size_t written = 0;
  for (const auto& tag : apriltag_localmap_tag_poses) {
    if (written++) os << ",\n";
    const auto matrix = tag.second.matrix();
    os << "    {\"id\": " << tag.first << ", \"registered_t_ns\": "
       << apriltag_canonical_registered_t_ns.at(tag.first) << ", \"source\": \""
       << apriltag_canonical_sources.at(tag.first) << "\", \"T_w_tag\": [";
    for (int row = 0; row < 4; ++row) {
      if (row) os << ", ";
      os << '[';
      for (int col = 0; col < 4; ++col) {
        if (col) os << ", ";
        os << matrix(row, col);
      }
      os << ']';
    }
    os << "]}";
  }
  os << "\n  ],\n  \"rejections\": {\"id\": "
     << apriltag_canonical_rejected_id_count
     << ", \"position\": " << apriltag_canonical_rejected_position_count
     << ", \"geometry\": " << apriltag_canonical_rejected_geometry_count
     << ", \"pnp_failed\": " << apriltag_canonical_pnp_failed_count << "}\n}\n";
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::writeApriltagLocalMapRegistry() const {
  if (debug_output_dir.empty()) return;
  std::ofstream os(debug_output_dir + "/apriltag_localmap_registry.json");
  if (!os.is_open()) return;
  os << std::setprecision(17);
  os << "{\n  \"format\": \"basalt_apriltag_localmap_registry_v1\",\n";
  os << "  \"allowed_ids\": [";
  for (size_t i = 0; i < config.apriltag_allowed_ids.size(); ++i) {
    if (i) os << ", ";
    os << config.apriltag_allowed_ids[i];
  }
  os << "],\n  \"tags\": [\n";
  size_t written = 0;
  for (const auto& tag : apriltag_localmap_tag_poses) {
    if (written++) os << ",\n";
    const auto matrix = tag.second.matrix();
    const auto frames_it =
        apriltag_localmap_registration_frame_counts.find(tag.first);
    os << "    {\"id\": " << tag.first << ", \"registered_t_ns\": "
       << apriltag_canonical_registered_t_ns.at(tag.first)
       << ", \"source\": \"" << apriltag_canonical_sources.at(tag.first)
       << "\", \"confirmation_frames\": "
       << (frames_it == apriltag_localmap_registration_frame_counts.end()
               ? 0
               : frames_it->second)
       << ", \"registration_camera_counts\": {";
    const auto camera_it =
        apriltag_localmap_registration_camera_counts.find(tag.first);
    if (camera_it != apriltag_localmap_registration_camera_counts.end()) {
      size_t camera_written = 0;
      for (const auto& count : camera_it->second) {
        if (camera_written++) os << ", ";
        os << "\"" << count.first << "\": " << count.second;
      }
    }
    os << "}, \"T_w_tag\": [";
    for (int row = 0; row < 4; ++row) {
      if (row) os << ", ";
      os << "[";
      for (int col = 0; col < 4; ++col) {
        if (col) os << ", ";
        os << matrix(row, col);
      }
      os << "]";
    }
    os << "]}";
  }
  os << "\n  ]\n}\n";
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::buildApriltagLocalMap(
    const InitApriltagResult& apriltag_result) {
  apriltag_localmap_corners.clear();
  apriltag_localmap_tag_poses.clear();
  apriltag_localmap_observations.clear();
  apriltag_localmap_pose_last_log_t_ns = 0;
  apriltag_canonical_pending_samples.clear();
  apriltag_localmap_pending_samples.clear();
  apriltag_localmap_registration_frame_counts.clear();
  apriltag_localmap_registration_camera_counts.clear();
  apriltag_canonical_registered_t_ns.clear();
  apriltag_canonical_sources.clear();
  apriltag_canonical_primary_id = -1;
  apriltag_canonical_reference_cam = 0;
  apriltag_canonical_reference_cam_valid = false;
  apriltag_canonical_rejected_id_count = 0;
  apriltag_canonical_rejected_position_count = 0;
  apriltag_canonical_rejected_geometry_count = 0;
  apriltag_canonical_pnp_failed_count = 0;

  if (!config.vio_apriltag_localmap_enabled || !apriltag_result.accepted) {
    return;
  }

  if (config.apriltag_canonical_enabled) {
    if (config.apriltag_canonical_ids.empty()) {
      std::cerr << "Canonical AprilTag guard is enabled but IDs were not "
                   "resolved; AprilTag localmap is disabled"
                << std::endl;
      writeCanonicalTagRegistry();
      return;
    }
    if (init_reference_cam >= 0 &&
        static_cast<size_t>(init_reference_cam) < calib.T_i_c.size()) {
      apriltag_canonical_reference_cam =
          static_cast<size_t>(init_reference_cam);
      apriltag_canonical_reference_cam_valid = true;
    } else if (!config.vio_init_apriltag_allowed_cams.empty() &&
               static_cast<size_t>(config.vio_init_apriltag_allowed_cams[0]) <
                   calib.T_i_c.size()) {
      apriltag_canonical_reference_cam =
          static_cast<size_t>(config.vio_init_apriltag_allowed_cams[0]);
      apriltag_canonical_reference_cam_valid = true;
    } else if (!calib.T_i_c.empty()) {
      apriltag_canonical_reference_cam_valid = true;
    }
    if (isCanonicalTagId(apriltag_result.primary_tag_id) &&
        apriltag_result.T_w_tag_by_id.count(apriltag_result.primary_tag_id)) {
      apriltag_canonical_primary_id = apriltag_result.primary_tag_id;
    } else {
      for (int tag_id : config.apriltag_canonical_ids) {
        if (apriltag_result.T_w_tag_by_id.count(tag_id)) {
          apriltag_canonical_primary_id = tag_id;
          break;
        }
      }
    }
    if (apriltag_canonical_primary_id >= 0) {
      addCanonicalTagToLocalMap(
          apriltag_canonical_primary_id,
          apriltag_result.T_w_tag_by_id.at(apriltag_canonical_primary_id),
          init_state_t_ns, "initialization");
    }
    for (int tag_id : config.apriltag_canonical_ids) {
      const auto pose_it = apriltag_result.T_w_tag_by_id.find(tag_id);
      if (tag_id == apriltag_canonical_primary_id ||
          pose_it == apriltag_result.T_w_tag_by_id.end())
        continue;
      if (canonicalSecondGeometryValid(pose_it->second)) {
        addCanonicalTagToLocalMap(tag_id, pose_it->second, init_state_t_ns,
                                  "initialization");
      } else {
        ++apriltag_canonical_rejected_geometry_count;
      }
    }
  } else {
    for (const auto& kv : apriltag_result.T_w_tag_by_id) {
      if (!config.isApriltagIdAllowed(kv.first)) continue;
      addCanonicalTagToLocalMap(kv.first, kv.second, init_state_t_ns,
                                "initialization");
    }
  }

  stats_sums_
      .add("vio_apriltag_localmap_points",
           static_cast<double>(apriltag_localmap_corners.size()))
      .format("count");

  if (!apriltag_localmap_corners.empty()) {
    std::cout << "Built AprilTag localmap with "
              << apriltag_localmap_corners.size() << " fixed corners from "
              << apriltag_result.T_w_tag_by_id.size() << " tags" << std::endl;
    writeApriltagLocalMapDebugCsv();
  }
  writeCanonicalTagRegistry();
  writeApriltagLocalMapRegistry();
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::writeApriltagLocalMapDebugCsv() const {
  if (debug_output_dir.empty() || apriltag_localmap_corners.empty()) return;

  const std::string path = debug_output_dir + "/apriltag_localmap_corners.csv";
  std::ofstream os(path);
  if (!os.is_open()) return;

  os << "tag_id,tag_size_m,corner_idx,x_w,y_w,z_w\n";
  os << std::setprecision(17);
  for (const auto& kv : apriltag_localmap_corners) {
    const ApriltagLocalMapCorner& corner = kv.second;
    const std::optional<double> tag_size_m =
        basalt::apriltagSizeForId(config.apriltag_sizes_m, corner.tag_id,
        config.vio_init_apriltag_size_m);
    if (!tag_size_m) continue;
    os << corner.tag_id << ',' << *tag_size_m << ',' << corner.corner_idx << ','
       << corner.p_w.x() << ',' << corner.p_w.y() << ',' << corner.p_w.z()
       << "\n";
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::appendApriltagLocalMapObservations(
    const OpticalFlowResult::Ptr& active_opt_flow_meas) {
  if (!config.vio_apriltag_localmap_enabled || !active_opt_flow_meas ||
      !init_apriltag_cache ||
      (apriltag_localmap_corners.empty() &&
       !config.vio_apriltag_localmap_online_registration_enabled)) {
    return;
  }

  auto& frame_observations =
      apriltag_localmap_observations[active_opt_flow_meas->t_ns];
  frame_observations.clear();

  size_t cached_detections = 0;
  size_t pnp_failed = 0;
  size_t pnp_rmse_rejected = 0;
  const size_t rejected_id_before = apriltag_canonical_rejected_id_count;
  const size_t rejected_position_before =
      apriltag_canonical_rejected_position_count;
  const size_t rejected_geometry_before =
      apriltag_canonical_rejected_geometry_count;
  const bool pnp_rmse_gate_enabled =
      config.vio_apriltag_localmap_max_pnp_rmse_px > 0.0;
  const double pnp_rmse_gate_px = config.vio_apriltag_localmap_max_pnp_rmse_px;
  for (size_t cam_id = 0; cam_id < active_opt_flow_meas->observations.size();
       cam_id++) {
    if (!isApriltagCamAllowed(cam_id)) continue;
    if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
      continue;
    }

    const auto* detections = init_apriltag_cache->find(
        active_opt_flow_meas->t_ns, static_cast<int>(cam_id));
    if (!detections) continue;
    cached_detections += detections->size();

    for (const ApriltagDetection& detection : *detections) {
      if (!config.isApriltagIdAllowed(detection.id)) continue;
      if (config.apriltag_canonical_enabled &&
          !isCanonicalTagId(detection.id)) {
        ++apriltag_canonical_rejected_id_count;
        continue;
      }
      bool has_localmap_corner = false;
      std::array<Vec2, 4> corners_px;
      for (int corner_idx = 0; corner_idx < 4; corner_idx++) {
        has_localmap_corner =
            has_localmap_corner ||
            apriltag_localmap_corners.count({detection.id, corner_idx}) > 0;
        corners_px[corner_idx] =
            detection.corners[corner_idx].template cast<Scalar>();
      }
      const std::optional<double> tag_size_m =
          basalt::apriltagSizeForId(config.apriltag_sizes_m, detection.id,
          config.vio_init_apriltag_size_m);
      if (!tag_size_m) continue;

      SE3 T_c_tag_pnp;
      double pnp_rmse_px = 0.0;
      const bool need_pnp =
          pnp_rmse_gate_enabled || config.apriltag_canonical_enabled ||
          config.vio_apriltag_localmap_online_registration_enabled;
      if (need_pnp) {
        if (!estimateApriltagT_c_tagFromCorners(cam_id, *tag_size_m, corners_px,
                                                T_c_tag_pnp, pnp_rmse_px)) {
          pnp_failed++;
          ++apriltag_canonical_pnp_failed_count;
          continue;
        }
        if (pnp_rmse_gate_enabled && pnp_rmse_px >= pnp_rmse_gate_px) {
          pnp_rmse_rejected++;
          continue;
        }
      }

      if (config.apriltag_canonical_enabled) {
        const SE3 T_w_tag_candidate =
            getPoseStateWithLin(active_opt_flow_meas->t_ns).getPose() *
            calib.T_i_c[cam_id] * T_c_tag_pnp;
        if (!has_localmap_corner) {
          if (apriltag_localmap_tag_poses.size() < 2) {
            updatePendingCanonicalTag(detection.id, active_opt_flow_meas->t_ns,
                                      cam_id, T_w_tag_candidate);
            has_localmap_corner =
                apriltag_localmap_tag_poses.count(detection.id) > 0;
          }
          if (!has_localmap_corner) continue;
        }
        const auto canonical_it =
            apriltag_localmap_tag_poses.find(detection.id);
        if (canonical_it == apriltag_localmap_tag_poses.end()) continue;
        if ((T_w_tag_candidate.translation() -
             canonical_it->second.translation())
                .norm() >
            Scalar(config.apriltag_canonical_max_position_error_m)) {
          ++apriltag_canonical_rejected_position_count;
          continue;
        }
      } else if (!has_localmap_corner) {
        if (config.vio_apriltag_localmap_online_registration_enabled) {
          const SE3 T_w_tag_candidate =
              getPoseStateWithLin(active_opt_flow_meas->t_ns).getPose() *
              calib.T_i_c[cam_id] * T_c_tag_pnp;
          updatePendingApriltagTag(detection.id, active_opt_flow_meas->t_ns,
                                   cam_id, T_w_tag_candidate, pnp_rmse_px);
          has_localmap_corner =
              apriltag_localmap_tag_poses.count(detection.id) > 0;
        }
        if (!has_localmap_corner) continue;
      }

      for (int corner_idx = 0; corner_idx < 4; corner_idx++) {
        if (apriltag_localmap_corners.count({detection.id, corner_idx}) == 0) {
          continue;
        }

        ApriltagLocalMapObservation obs;
        obs.t_ns = active_opt_flow_meas->t_ns;
        obs.cam_id = cam_id;
        obs.tag_id = detection.id;
        obs.corner_idx = corner_idx;
        obs.corner_px = corners_px[corner_idx];
        frame_observations.emplace_back(obs);
      }
    }
  }

  const size_t frame_observation_count = frame_observations.size();
  if (frame_observations.empty()) {
    apriltag_localmap_observations.erase(active_opt_flow_meas->t_ns);
  }

  stats_sums_
      .add("vio_apriltag_localmap_cached_detections",
           static_cast<double>(cached_detections))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_frame_observations",
           static_cast<double>(frame_observation_count))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_pnp_failed", static_cast<double>(pnp_failed))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_pnp_rmse_rejected",
           static_cast<double>(pnp_rmse_rejected))
      .format("count");
  stats_sums_
      .add("vio_apriltag_canonical_rejected_id",
           static_cast<double>(apriltag_canonical_rejected_id_count -
                               rejected_id_before))
      .format("count");
  stats_sums_
      .add("vio_apriltag_canonical_rejected_position",
           static_cast<double>(apriltag_canonical_rejected_position_count -
                               rejected_position_before))
      .format("count");
  stats_sums_
      .add("vio_apriltag_canonical_rejected_geometry",
           static_cast<double>(apriltag_canonical_rejected_geometry_count -
                               rejected_geometry_before))
      .format("count");
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::linearizeApriltagLocalMap(
    const AbsOrderMap& aom, bool build_normal_equations, bool build_sqrt_system,
    ApriltagLocalMapLinearization& lin) const {
  lin = ApriltagLocalMapLinearization();
  if (!config.vio_apriltag_localmap_enabled ||
      apriltag_localmap_corners.empty() ||
      apriltag_localmap_observations.empty() || aom.total_size == 0) {
    return;
  }

  if (build_normal_equations) {
    lin.H.setZero(aom.total_size, aom.total_size);
    lin.b.setZero(aom.total_size);
  }

  size_t max_rows = 0;
  for (const auto& kv : apriltag_localmap_observations) {
    if (aom.abs_order_map.count(kv.first) > 0) max_rows += 2 * kv.second.size();
  }
  if (build_sqrt_system) {
    lin.J.setZero(max_rows, aom.total_size);
    lin.r.setZero(max_rows);
  }

  const Scalar obs_std_dev = Scalar(config.vio_apriltag_localmap_obs_std_dev);
  const Scalar huber_thresh = Scalar(config.vio_apriltag_localmap_huber_thresh);
  const Scalar gate = Scalar(config.vio_apriltag_localmap_max_reproj_error_px);
  const Scalar inv_obs_std_dev2 = Scalar(1) / (obs_std_dev * obs_std_dev);
  constexpr Scalar eps = Scalar(1e-6);

  struct DetectionCorners {
    std::array<Vec2, 4> corners;
    std::array<bool, 4> valid{{false, false, false, false}};
  };

  auto project_corner = [&](const SE3& T_w_i, size_t cam_id, const Vec3& p_w,
                            Vec2& proj) -> bool {
    if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
      return false;
    }
    const SE3 T_w_c = T_w_i * calib.T_i_c[cam_id];
    const Vec3 p_c = T_w_c.inverse() * p_w;
    if (!p_c.array().isFinite().all()) return false;

    Vec4 p_c_h;
    p_c_h.template head<3>() = p_c;
    p_c_h[3] = Scalar(1);
    if (!calib.intrinsics[cam_id].project(p_c_h, proj)) return false;
    return proj.array().isFinite().all();
  };

  size_t sqrt_row = 0;
  std::set<int64_t> used_frames;
  for (const auto& frame_kv : apriltag_localmap_observations) {
    const int64_t t_ns = frame_kv.first;
    const auto aom_it = aom.abs_order_map.find(t_ns);
    if (aom_it == aom.abs_order_map.end()) continue;
    lin.observations += frame_kv.second.size();

    const size_t pose_idx = aom_it->second.first;
    const size_t pose_block_size = aom_it->second.second;
    BASALT_ASSERT(pose_block_size == POSE_SIZE ||
                  pose_block_size == POSE_VEL_BIAS_SIZE);

    std::map<std::pair<size_t, int>, DetectionCorners> grouped;
    for (const ApriltagLocalMapObservation& obs : frame_kv.second) {
      if (obs.corner_idx < 0 || obs.corner_idx >= 4) continue;
      auto& item = grouped[{obs.cam_id, obs.tag_id}];
      item.corners[obs.corner_idx] = obs.corner_px;
      item.valid[obs.corner_idx] = true;
    }

    const SE3 T_w_i = getPoseStateWithLin(t_ns).getPose();
    bool frame_used = false;
    for (const auto& group_kv : grouped) {
      const size_t cam_id = group_kv.first.first;
      const int tag_id = group_kv.first.second;
      const DetectionCorners& detection = group_kv.second;
      lin.tag_groups++;

      bool complete = true;
      for (bool valid : detection.valid) complete = complete && valid;
      if (!complete) {
        lin.tag_groups_incomplete++;
        lin.tag_groups_rejected++;
        continue;
      }

      std::array<Vec2, 4> projections;
      std::array<Vec2, 4> residuals;
      std::array<Vec3, 4> corners_w;
      double tag_err2 = 0.0;
      bool project_ok = true;
      for (int corner_idx = 0; corner_idx < 4; corner_idx++) {
        const auto corner_it =
            apriltag_localmap_corners.find({tag_id, corner_idx});
        if (corner_it == apriltag_localmap_corners.end()) {
          project_ok = false;
          break;
        }

        Vec2 proj;
        if (!project_corner(T_w_i, cam_id, corner_it->second.p_w, proj)) {
          project_ok = false;
          break;
        }

        corners_w[corner_idx] = corner_it->second.p_w;
        projections[corner_idx] = proj;
        residuals[corner_idx] = proj - detection.corners[corner_idx];
        tag_err2 += static_cast<double>(residuals[corner_idx].squaredNorm());
      }
      if (!project_ok) {
        lin.project_failed++;
        lin.tag_groups_rejected++;
        continue;
      }

      const double tag_rmse_px = std::sqrt(tag_err2 / 4.0);
      if (gate > Scalar(0) && tag_rmse_px > static_cast<double>(gate)) {
        lin.gated += 4;
        lin.tag_groups_rejected++;
        continue;
      }

      lin.reproj_error_sum_px += tag_rmse_px;
      lin.reproj_error_max_px = std::max(lin.reproj_error_max_px, tag_rmse_px);
      lin.reproj_errors_px.emplace_back(tag_rmse_px);

      std::array<Eigen::Matrix<Scalar, 2, POSE_SIZE>, 4> J_pose;
      bool numerical_ok = true;
      for (int corner_idx = 0; corner_idx < 4 && numerical_ok; corner_idx++) {
        J_pose[corner_idx].setZero();
        for (size_t i = 0; i < POSE_SIZE; i++) {
          Eigen::Matrix<Scalar, POSE_SIZE, 1> inc;
          inc.setZero();
          inc[i] = eps;
          PoseStateWithLin<Scalar> pose_eps(t_ns, T_w_i, false);
          pose_eps.applyInc(inc);

          Vec2 proj_eps;
          if (!project_corner(pose_eps.getPose(), cam_id, corners_w[corner_idx],
                              proj_eps)) {
            numerical_ok = false;
            break;
          }
          J_pose[corner_idx].col(i) =
              (proj_eps - projections[corner_idx]) / eps;
        }
        if (!J_pose[corner_idx].array().isFinite().all()) {
          numerical_ok = false;
        }
      }
      if (!numerical_ok) {
        lin.project_failed++;
        lin.tag_groups_rejected++;
        continue;
      }

      for (int corner_idx = 0; corner_idx < 4; corner_idx++) {
        const Vec2& res = residuals[corner_idx];
        const Scalar res_norm = res.norm();

        Scalar huber_weight = Scalar(1);
        if (huber_thresh > Scalar(0) && res_norm > huber_thresh) {
          huber_weight = huber_thresh / res_norm;
        }
        const Scalar sqrt_weight = std::sqrt(huber_weight) / obs_std_dev;
        const Eigen::Matrix<Scalar, 2, POSE_SIZE> J_weighted =
            sqrt_weight * J_pose[corner_idx];
        const Vec2 r_weighted = sqrt_weight * res;

        lin.error += Scalar(0.5) * (Scalar(2) - huber_weight) * huber_weight *
                     res.squaredNorm() * inv_obs_std_dev2;

        if (build_normal_equations) {
          lin.H.template block<POSE_SIZE, POSE_SIZE>(pose_idx, pose_idx)
              .noalias() += J_weighted.transpose() * J_weighted;
          lin.b.template segment<POSE_SIZE>(pose_idx).noalias() +=
              J_weighted.transpose() * r_weighted;
        }

        if (build_sqrt_system) {
          lin.J.template block<2, POSE_SIZE>(sqrt_row, pose_idx) = J_weighted;
          lin.r.template segment<2>(sqrt_row) = r_weighted;
          sqrt_row += 2;
        }

        lin.used++;
      }
      lin.tag_groups_used++;
      frame_used = true;
    }
    if (frame_used) used_frames.emplace(t_ns);
  }

  lin.frames = used_frames.size();
  if (build_sqrt_system) {
    lin.J.conservativeResize(sqrt_row, Eigen::NoChange);
    lin.r.conservativeResize(sqrt_row);
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::computeApriltagCornerVisualization(
    int64_t t_ns,
    std::vector<Eigen::aligned_vector<ApriltagCornerVisualization>>&
        apriltag_corners) const {
  apriltag_corners.clear();
  apriltag_corners.resize(calib.intrinsics.size());

  if (!config.vio_apriltag_localmap_enabled ||
      apriltag_localmap_corners.empty()) {
    return;
  }
  const auto obs_it = apriltag_localmap_observations.find(t_ns);
  if (obs_it == apriltag_localmap_observations.end()) return;
  if (frame_poses.count(t_ns) == 0 && frame_states.count(t_ns) == 0) return;

  const SE3 T_w_i = getPoseStateWithLin(t_ns).getPose();
  for (const ApriltagLocalMapObservation& obs : obs_it->second) {
    if (obs.cam_id >= calib.intrinsics.size() ||
        obs.cam_id >= calib.T_i_c.size()) {
      continue;
    }
    const auto corner_it =
        apriltag_localmap_corners.find({obs.tag_id, obs.corner_idx});
    if (corner_it == apriltag_localmap_corners.end()) continue;

    ApriltagCornerVisualization item;
    item.tag_id = obs.tag_id;
    item.corner_idx = obs.corner_idx;
    item.detected_px = obs.corner_px.template cast<double>();

    const SE3 T_w_c = T_w_i * calib.T_i_c[obs.cam_id];
    const Vec3 p_c = T_w_c.inverse() * corner_it->second.p_w;
    if (p_c.array().isFinite().all()) {
      Vec4 p_c_h;
      p_c_h.template head<3>() = p_c;
      p_c_h[3] = Scalar(1);
      Vec2 proj;
      if (calib.intrinsics[obs.cam_id].project(p_c_h, proj) &&
          proj.array().isFinite().all()) {
        item.projected_px = proj.template cast<double>();
        item.reproj_error_px = (item.projected_px - item.detected_px).norm();
        item.projected_valid = true;
      }
    }

    apriltag_corners[obs.cam_id].emplace_back(item);
  }
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::Scalar
SqrtKeypointVioEstimator<Scalar_>::computeApriltagLocalMapModelCostChange(
    const ApriltagLocalMapLinearization& lin, const VecX& inc) const {
  if (lin.H.rows() == 0 || lin.b.size() == 0 || lin.used == 0) {
    return Scalar(0);
  }
  return -inc.transpose() * (lin.b + Scalar(0.5) * lin.H * inc);
}

template <class Scalar_>
MapperFeatureFrame::Ptr
SqrtKeypointVioEstimator<Scalar_>::ensureMapperFeatureFrame(
    const OpticalFlowResult::Ptr& frame, bool record_track_descriptors) {
  if (!frame) return nullptr;
  auto it = mapper_feature_frames.find(frame->t_ns);
  if (it == mapper_feature_frames.end()) {
    MapperFeatureFrame::Ptr features = detectMapperFeatures(
        frame->t_ns, frame->input_images, config.mapper_detection_num_points,
        &mapper_feature_mask);
    it = mapper_feature_frames.emplace(frame->t_ns, features).first;
  }
  if (record_track_descriptors) recordFeatureTrackDescriptors(frame);
  return it->second;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::recordFeatureTrackDescriptors(
    const OpticalFlowResult::Ptr& frame) {
  if (!config.vio_feature_localmap_enabled || !frame || !frame->input_images ||
      !feature_descriptor_keyframes.emplace(frame->t_ns).second) {
    return;
  }

  constexpr int kDescriptorMargin = 20;
  const size_t camera_count = std::min(frame->observations.size(),
                                       frame->input_images->img_data.size());
  for (size_t cam_id = 0; cam_id < camera_count; ++cam_id) {
    const auto& image = frame->input_images->img_data[cam_id].img;
    if (!image) continue;
    const Image<const uint16_t> img = image->Reinterpret<const uint16_t>();

    KeypointsData kd;
    std::vector<KeypointId> ids;
    kd.corners.reserve(frame->observations[cam_id].size());
    ids.reserve(frame->observations[cam_id].size());
    for (const auto& observation : frame->observations[cam_id]) {
      const Eigen::Vector2f point = observation.second.translation();
      if (!img.InBounds(point.x(), point.y(), kDescriptorMargin) ||
          mapper_feature_mask.excludes(cam_id, point.x(), point.y(), img.w,
                                       img.h)) {
        continue;
      }
      kd.corners.emplace_back(point.template cast<double>());
      ids.emplace_back(observation.first);
    }
    computeAngles(img, kd, true);
    computeDescriptors(img, kd);
    for (size_t i = 0; i < ids.size(); ++i) {
      TrackDescriptorObservation item;
      item.tcid = TimeCamId(frame->t_ns, cam_id);
      item.descriptor = kd.corner_descriptors[i];
      feature_track_descriptors[ids[i]].emplace_back(std::move(item));
    }
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::pruneFeatureLocalMap(
    const Vec3& current_position_w) {
  if (!config.vio_feature_localmap_enabled) return;
  std::set<size_t> remove_ids;
  const Scalar prune_radius =
      Scalar(config.vio_feature_localmap_prune_radius_m);
  for (const auto& item : feature_localmap_points) {
    if ((item.second.p_w - current_position_w).norm() > prune_radius) {
      remove_ids.emplace(item.first);
    }
  }

  if (feature_localmap_points.size() - remove_ids.size() >
      static_cast<size_t>(config.vio_feature_localmap_max_points)) {
    std::vector<std::pair<double, size_t>> quality;
    for (const auto& item : feature_localmap_points) {
      if (remove_ids.count(item.first)) continue;
      const double score =
          item.second.reprojection_rmse_px +
          0.02 * item.second.descriptor_median_hamming -
          0.01 * static_cast<double>(item.second.observation_count);
      quality.emplace_back(score, item.first);
    }
    std::sort(quality.begin(), quality.end(), std::greater<>());
    const size_t extra =
        feature_localmap_points.size() - remove_ids.size() -
        static_cast<size_t>(config.vio_feature_localmap_max_points);
    for (size_t i = 0; i < extra; ++i) remove_ids.emplace(quality[i].second);
  }

  if (remove_ids.empty()) return;
  for (const size_t id : remove_ids) feature_localmap_points.erase(id);
  for (auto& frame : feature_localmap_observations) {
    auto& observations = frame.second;
    observations.erase(
        std::remove_if(observations.begin(), observations.end(),
                       [&](const FeatureLocalMapObservation& obs) {
                         return remove_ids.count(obs.point_id) > 0;
                       }),
        observations.end());
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::appendFeatureLocalMapObservations(
    const OpticalFlowResult::Ptr& frame,
    const MapperFeatureFrame::Ptr& mapper_features) {
  if (!config.vio_feature_localmap_enabled || !frame || !mapper_features ||
      feature_localmap_points.empty() ||
      (frame_states.count(frame->t_ns) == 0 &&
       frame_poses.count(frame->t_ns) == 0)) {
    return;
  }

  const SE3 T_w_i = getPoseStateWithLin(frame->t_ns).getPose();
  pruneFeatureLocalMap(T_w_i.translation());
  auto& output = feature_localmap_observations[frame->t_ns];
  output.clear();

  struct Candidate {
    size_t point_id = 0;
    size_t feature_id = 0;
    int hamming = 0;
    Vec2 point_px = Vec2::Zero();
  };

  for (size_t cam_id = 0;
       cam_id < mapper_features->cameras.size() &&
       cam_id < calib.intrinsics.size() && cam_id < calib.T_i_c.size();
       ++cam_id) {
    const MapperCameraFeatures& camera = mapper_features->cameras[cam_id];
    if (camera.features.empty()) continue;
    const KeypointsData current = keypointsFromMapperFeatures(camera);
    const SE3 T_w_c = T_w_i * calib.T_i_c[cam_id];
    std::vector<Candidate> candidates;
    const Scalar radius2 =
        Scalar(config.vio_feature_localmap_projection_radius_px *
               config.vio_feature_localmap_projection_radius_px);

    for (const auto& map_item : feature_localmap_points) {
      const FeatureLocalMapPoint& point = map_item.second;
      if ((point.p_w - T_w_i.translation()).norm() >
          Scalar(config.vio_feature_localmap_active_radius_m)) {
        continue;
      }
      const Vec3 p_c = T_w_c.inverse() * point.p_w;
      if (!p_c.array().isFinite().all()) continue;
      Vec4 p_c_h;
      p_c_h.template head<3>() = p_c;
      p_c_h[3] = Scalar(1);
      Vec2 projected;
      if (!calib.intrinsics[cam_id].project(p_c_h, projected) ||
          !projected.array().isFinite().all() || projected.x() < Scalar(0) ||
          projected.y() < Scalar(0) || projected.x() >= Scalar(camera.width) ||
          projected.y() >= Scalar(camera.height)) {
        continue;
      }

      int best = 257;
      int second = 257;
      size_t best_id = 0;
      for (size_t feature_id = 0; feature_id < current.corners.size();
           ++feature_id) {
        const Vec2 pixel = current.corners[feature_id].template cast<Scalar>();
        if ((pixel - projected).squaredNorm() > radius2) continue;
        const int distance = static_cast<int>(
            (point.descriptor ^ current.corner_descriptors[feature_id])
                .count());
        if (distance < best) {
          second = best;
          best = distance;
          best_id = feature_id;
        } else if (distance < second) {
          second = distance;
        }
      }
      if (best > config.vio_feature_localmap_max_hamming ||
          (second < 257 &&
           static_cast<double>(second) <
               static_cast<double>(best) *
                   config.vio_feature_localmap_second_best_ratio)) {
        continue;
      }
      Candidate candidate;
      candidate.point_id = map_item.first;
      candidate.feature_id = best_id;
      candidate.hamming = best;
      candidate.point_px = current.corners[best_id].template cast<Scalar>();
      candidates.emplace_back(candidate);
    }

    std::map<size_t, Candidate> best_for_feature;
    for (const Candidate& candidate : candidates) {
      auto it = best_for_feature.find(candidate.feature_id);
      if (it == best_for_feature.end() ||
          candidate.hamming < it->second.hamming) {
        best_for_feature[candidate.feature_id] = candidate;
      }
    }
    candidates.clear();
    for (const auto& item : best_for_feature)
      candidates.emplace_back(item.second);
    if (candidates.size() <
        static_cast<size_t>(config.vio_feature_localmap_pnp_min_inliers)) {
      continue;
    }

    opengv::bearingVectors_t bearings;
    opengv::points_t points;
    std::vector<size_t> valid_candidate_indices;
    std::vector<double> angular_gates;
    const Scalar pnp_reproj_px =
        Scalar(config.vio_feature_localmap_pnp_reproj_px);
    for (size_t i = 0; i < candidates.size(); ++i) {
      Vec4 bearing_h;
      if (!calib.intrinsics[cam_id].unproject(candidates[i].point_px,
                                              bearing_h)) {
        continue;
      }
      Eigen::Vector3d bearing =
          bearing_h.template head<3>().template cast<double>();
      if (!bearing.array().isFinite().all() || bearing.norm() <= 0.0) continue;
      bearing.normalize();
      bearings.emplace_back(bearing);
      points.emplace_back(feature_localmap_points.at(candidates[i].point_id)
                              .p_w.template cast<double>());
      valid_candidate_indices.emplace_back(i);

      for (size_t axis = 0; axis < 2; ++axis) {
        Vec2 offset_pixel = candidates[i].point_px;
        offset_pixel[axis] += pnp_reproj_px;
        Vec4 offset_h;
        if (!calib.intrinsics[cam_id].unproject(offset_pixel, offset_h)) {
          continue;
        }
        Eigen::Vector3d offset =
            offset_h.template head<3>().template cast<double>();
        if (!offset.array().isFinite().all() || offset.norm() <= 0.0) continue;
        offset.normalize();
        angular_gates.emplace_back(
            std::acos(std::clamp(bearing.dot(offset), -1.0, 1.0)));
      }
    }
    if (bearings.size() <
        static_cast<size_t>(config.vio_feature_localmap_pnp_min_inliers)) {
      continue;
    }

    opengv::absolute_pose::CentralAbsoluteAdapter adapter(bearings, points);
    using SacProblem =
        opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
    opengv::sac::Ransac<SacProblem> ransac;
    ransac.sac_model_ =
        std::make_shared<SacProblem>(adapter, SacProblem::KNEIP);
    double angular_gate = 0.0;
    if (!angular_gates.empty()) {
      const auto middle = angular_gates.begin() + angular_gates.size() / 2;
      std::nth_element(angular_gates.begin(), middle, angular_gates.end());
      angular_gate = *middle;
    } else {
      const double image_scale =
          static_cast<double>(std::max(camera.width, camera.height));
      angular_gate =
          std::atan(config.vio_feature_localmap_pnp_reproj_px / image_scale);
    }
    angular_gate = std::max(angular_gate, 1e-6);
    ransac.threshold_ = 1.0 - std::cos(angular_gate);
    ransac.max_iterations_ = 50;
    if (!ransac.computeModel() ||
        ransac.inliers_.size() <
            static_cast<size_t>(config.vio_feature_localmap_pnp_min_inliers)) {
      continue;
    }

    for (const int inlier : ransac.inliers_) {
      if (inlier < 0 ||
          static_cast<size_t>(inlier) >= valid_candidate_indices.size()) {
        continue;
      }
      const Candidate& candidate =
          candidates[valid_candidate_indices[static_cast<size_t>(inlier)]];
      FeatureLocalMapObservation observation;
      observation.t_ns = frame->t_ns;
      observation.cam_id = cam_id;
      observation.point_id = candidate.point_id;
      observation.point_px = candidate.point_px;
      output.emplace_back(std::move(observation));
    }
  }

  std::sort(output.begin(), output.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.cam_id, lhs.point_id) <
           std::tie(rhs.cam_id, rhs.point_id);
  });
  if (output.size() >
      static_cast<size_t>(config.vio_feature_localmap_max_matches_per_frame)) {
    output.resize(config.vio_feature_localmap_max_matches_per_frame);
  }
  const size_t match_count = output.size();
  if (output.empty()) feature_localmap_observations.erase(frame->t_ns);
  stats_sums_
      .add("vio_feature_localmap_matches", static_cast<double>(match_count))
      .format("count");
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::promoteFeatureLocalMap(
    const std::set<int64_t>& poses_to_marg,
    const std::unordered_set<KeypointId>& lost_landmarks) {
  pending_mapper_track_exports.clear();
  if (!config.vio_feature_localmap_enabled) return;

  struct Promotion {
    KeypointId landmark_id = 0;
    FeatureLocalMapPoint point;
    std::optional<VioMapperTrack> mapper_track;
  };
  std::vector<Promotion> promotions;
  const double min_parallax_rad =
      config.vio_feature_localmap_min_parallax_deg * M_PI / 180.0;

  for (const auto& landmark_item : lmdb.getLandmarks()) {
    const KeypointId landmark_id = landmark_item.first;
    const Keypoint<Scalar>& landmark = landmark_item.second;
    if (poses_to_marg.count(landmark.host_kf_id.frame_id) == 0 &&
        lost_landmarks.count(landmark_id) == 0) {
      continue;
    }
    if (landmark.obs.size() <
            static_cast<size_t>(config.vio_feature_localmap_min_observations) ||
        !(landmark.inv_dist > Scalar(1e-8)) ||
        !std::isfinite(static_cast<double>(landmark.inv_dist))) {
      continue;
    }
    const auto descriptor_it = feature_track_descriptors.find(landmark_id);
    if (descriptor_it == feature_track_descriptors.end() ||
        descriptor_it->second.size() <
            static_cast<size_t>(
                config.vio_feature_localmap_min_descriptor_observations)) {
      continue;
    }
    if (frame_poses.count(landmark.host_kf_id.frame_id) == 0 &&
        frame_states.count(landmark.host_kf_id.frame_id) == 0) {
      continue;
    }

    Vec4 p_host_h = StereographicParam<Scalar>::unproject(landmark.direction);
    p_host_h[3] = landmark.inv_dist;
    const SE3 T_w_host =
        getPoseStateWithLin(landmark.host_kf_id.frame_id).getPose() *
        calib.T_i_c[landmark.host_kf_id.cam_id];
    const Vec4 p_w_h = T_w_host.matrix() * p_host_h;
    if (!p_w_h.array().isFinite().all() || std::abs(p_w_h[3]) <= Scalar(1e-8)) {
      continue;
    }
    const Vec3 p_w = p_w_h.template head<3>() / p_w_h[3];

    double squared_error = 0.0;
    size_t projected_count = 0;
    std::vector<Vec3> viewing_directions;
    for (const auto& observation : landmark.obs) {
      const TimeCamId& tcid = observation.first;
      if ((frame_poses.count(tcid.frame_id) == 0 &&
           frame_states.count(tcid.frame_id) == 0) ||
          tcid.cam_id >= calib.intrinsics.size()) {
        continue;
      }
      const SE3 T_w_c = getPoseStateWithLin(tcid.frame_id).getPose() *
                        calib.T_i_c[tcid.cam_id];
      const Vec3 p_c = T_w_c.inverse() * p_w;
      Vec4 p_c_h;
      p_c_h.template head<3>() = p_c;
      p_c_h[3] = Scalar(1);
      Vec2 projected;
      if (!calib.intrinsics[tcid.cam_id].project(p_c_h, projected) ||
          !projected.array().isFinite().all()) {
        continue;
      }
      squared_error +=
          static_cast<double>((projected - observation.second).squaredNorm());
      ++projected_count;
      const Vec3 direction = p_w - T_w_c.translation();
      if (direction.norm() > Scalar(1e-8)) {
        viewing_directions.emplace_back(direction.normalized());
      }
    }
    if (projected_count <
        static_cast<size_t>(config.vio_feature_localmap_min_observations)) {
      continue;
    }
    const double rmse = std::sqrt(squared_error / projected_count);
    if (rmse > config.vio_feature_localmap_max_reproj_rmse_px) continue;

    double max_parallax = 0.0;
    for (size_t i = 0; i < viewing_directions.size(); ++i) {
      for (size_t j = i + 1; j < viewing_directions.size(); ++j) {
        const double dot =
            std::clamp(static_cast<double>(
                           viewing_directions[i].dot(viewing_directions[j])),
                       -1.0, 1.0);
        max_parallax = std::max(max_parallax, std::acos(dot));
      }
    }
    if (max_parallax < min_parallax_rad) continue;

    const auto& descriptors = descriptor_it->second;
    size_t medoid = 0;
    size_t best_sum = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < descriptors.size(); ++i) {
      size_t sum = 0;
      for (size_t j = 0; j < descriptors.size(); ++j) {
        sum += (descriptors[i].descriptor ^ descriptors[j].descriptor).count();
      }
      if (sum < best_sum) {
        best_sum = sum;
        medoid = i;
      }
    }
    std::vector<size_t> distances;
    for (const auto& descriptor : descriptors) {
      distances.emplace_back(
          (descriptors[medoid].descriptor ^ descriptor.descriptor).count());
    }
    std::sort(distances.begin(), distances.end());
    const double median_hamming = distances[distances.size() / 2];
    if (median_hamming >
        config.vio_feature_localmap_descriptor_consistency_hamming) {
      continue;
    }

    bool duplicate = false;
    for (const auto& existing : feature_localmap_points) {
      if ((existing.second.p_w - p_w).norm() < Scalar(0.2) &&
          (existing.second.descriptor ^ descriptors[medoid].descriptor)
                  .count() < 20) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;

    Promotion promotion;
    promotion.landmark_id = landmark_id;
    promotion.point.id = next_feature_localmap_point_id++;
    promotion.point.p_w = p_w;
    promotion.point.descriptor = descriptors[medoid].descriptor;
    promotion.point.source_t_ns = landmark.host_kf_id.frame_id;
    promotion.point.observation_count = projected_count;
    promotion.point.reprojection_rmse_px = rmse;
    promotion.point.descriptor_median_hamming = median_hamming;

    const double static_weight =
        std::clamp(static_cast<double>(landmark.static_weight), 0.0, 1.0);
    if (config.vio_mapper_track_export_enabled &&
        static_weight >= config.vio_mapper_export_min_static_weight) {
      VioMapperTrack mapper_track;
      mapper_track.vio_track_id = static_cast<int64_t>(landmark_id);
      mapper_track.host_tcid = landmark.host_kf_id;
      mapper_track.p_c_host =
          (p_host_h.template head<3>() / p_host_h[3]).template cast<double>();
      mapper_track.static_weight = static_weight;
      mapper_track.reprojection_rmse_px = rmse;
      mapper_track.max_parallax_deg = max_parallax * 180.0 / M_PI;
      mapper_track.descriptor = descriptors[medoid].descriptor;

      std::map<TimeCamId, std::bitset<256>> observation_descriptors;
      for (const auto& descriptor : descriptors) {
        observation_descriptors.emplace(descriptor.tcid, descriptor.descriptor);
      }
      for (const auto& observation : landmark.obs) {
        const auto descriptor = observation_descriptors.find(observation.first);
        if (descriptor == observation_descriptors.end()) continue;
        VioMapperTrackObservation exported_observation;
        exported_observation.tcid = observation.first;
        exported_observation.point_px =
            observation.second.template cast<double>();
        exported_observation.descriptor = descriptor->second;
        mapper_track.observations.emplace_back(std::move(exported_observation));
      }
      mapper_track.observation_count = mapper_track.observations.size();
      if (mapper_track.observations.size() >=
          static_cast<size_t>(
              config.vio_feature_localmap_min_descriptor_observations)) {
        promotion.mapper_track = std::move(mapper_track);
      }
    }
    promotions.emplace_back(std::move(promotion));
  }

  std::sort(promotions.begin(), promotions.end(),
            [](const Promotion& lhs, const Promotion& rhs) {
              return std::tie(lhs.point.reprojection_rmse_px,
                              lhs.point.descriptor_median_hamming) <
                     std::tie(rhs.point.reprojection_rmse_px,
                              rhs.point.descriptor_median_hamming);
            });
  std::map<int64_t, size_t> per_keyframe;
  size_t promoted = 0;
  for (Promotion& promotion : promotions) {
    size_t& count = per_keyframe[promotion.point.source_t_ns];
    if (count >= static_cast<size_t>(
                     config.vio_feature_localmap_max_promotions_per_kf)) {
      continue;
    }
    feature_localmap_points.emplace(promotion.point.id, promotion.point);
    if (promotion.mapper_track) {
      promotion.mapper_track->export_id = next_vio_mapper_export_id++;
      pending_mapper_track_exports.emplace_back(
          std::move(*promotion.mapper_track));
    }
    ++count;
    ++promoted;
  }
  for (const auto& promotion : promotions) {
    feature_track_descriptors.erase(promotion.landmark_id);
  }
  stats_sums_
      .add("vio_feature_localmap_promoted", static_cast<double>(promoted))
      .format("count");
  stats_sums_
      .add("vio_feature_localmap_points",
           static_cast<double>(feature_localmap_points.size()))
      .format("count");
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::linearizeFeatureLocalMap(
    const AbsOrderMap& aom, bool build_normal_equations, bool build_sqrt_system,
    FeatureLocalMapLinearization& lin) const {
  lin = FeatureLocalMapLinearization();
  if (!config.vio_feature_localmap_enabled || feature_localmap_points.empty() ||
      feature_localmap_observations.empty() || aom.total_size == 0) {
    return;
  }
  if (build_normal_equations) {
    lin.H.setZero(aom.total_size, aom.total_size);
    lin.b.setZero(aom.total_size);
  }
  size_t max_rows = 0;
  for (const auto& frame : feature_localmap_observations) {
    if (aom.abs_order_map.count(frame.first))
      max_rows += 2 * frame.second.size();
  }
  if (build_sqrt_system) {
    lin.J.setZero(max_rows, aom.total_size);
    lin.r.setZero(max_rows);
  }

  const Scalar obs_std_dev = Scalar(config.vio_feature_localmap_obs_std_dev);
  const Scalar huber_thresh = Scalar(config.vio_feature_localmap_huber_thresh);
  const Scalar gate = Scalar(config.vio_feature_localmap_max_reproj_error_px);
  constexpr Scalar eps = Scalar(1e-6);
  size_t sqrt_row = 0;
  std::set<int64_t> used_frames;

  auto project = [&](const SE3& T_w_i, size_t cam_id, const Vec3& p_w,
                     Vec2& pixel) {
    if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
      return false;
    }
    const Vec3 p_c = (T_w_i * calib.T_i_c[cam_id]).inverse() * p_w;
    if (!p_c.array().isFinite().all()) return false;
    Vec4 p_c_h;
    p_c_h.template head<3>() = p_c;
    p_c_h[3] = Scalar(1);
    return calib.intrinsics[cam_id].project(p_c_h, pixel) &&
           pixel.array().isFinite().all();
  };

  for (const auto& frame : feature_localmap_observations) {
    const auto order_it = aom.abs_order_map.find(frame.first);
    if (order_it == aom.abs_order_map.end()) continue;
    const size_t pose_idx = order_it->second.first;
    const SE3 T_w_i = getPoseStateWithLin(frame.first).getPose();
    bool frame_used = false;
    for (const FeatureLocalMapObservation& observation : frame.second) {
      ++lin.observations;
      const auto point_it = feature_localmap_points.find(observation.point_id);
      if (point_it == feature_localmap_points.end()) continue;
      Vec2 projected;
      if (!project(T_w_i, observation.cam_id, point_it->second.p_w,
                   projected)) {
        ++lin.project_failed;
        continue;
      }
      const Vec2 residual = projected - observation.point_px;
      const Scalar residual_norm = residual.norm();
      lin.reproj_errors_px.emplace_back(static_cast<double>(residual_norm));
      if (gate > Scalar(0) && residual_norm > gate) {
        ++lin.gated;
        continue;
      }

      Eigen::Matrix<Scalar, 2, POSE_SIZE> J_pose;
      J_pose.setZero();
      bool jacobian_valid = true;
      for (size_t i = 0; i < POSE_SIZE; ++i) {
        Eigen::Matrix<Scalar, POSE_SIZE, 1> inc;
        inc.setZero();
        inc[i] = eps;
        PoseStateWithLin<Scalar> pose_eps(frame.first, T_w_i, false);
        pose_eps.applyInc(inc);
        Vec2 projected_eps;
        if (!project(pose_eps.getPose(), observation.cam_id,
                     point_it->second.p_w, projected_eps)) {
          jacobian_valid = false;
          break;
        }
        J_pose.col(i) = (projected_eps - projected) / eps;
      }
      if (!jacobian_valid || !J_pose.array().isFinite().all()) {
        ++lin.project_failed;
        continue;
      }

      Scalar huber_weight = Scalar(1);
      if (huber_thresh > Scalar(0) && residual_norm > huber_thresh) {
        huber_weight = huber_thresh / residual_norm;
      }
      const Scalar sqrt_weight = std::sqrt(huber_weight) / obs_std_dev;
      const auto J_weighted = sqrt_weight * J_pose;
      const Vec2 r_weighted = sqrt_weight * residual;
      lin.error += Scalar(0.5) * (Scalar(2) - huber_weight) * huber_weight *
                   residual.squaredNorm() / (obs_std_dev * obs_std_dev);
      if (build_normal_equations) {
        lin.H.template block<POSE_SIZE, POSE_SIZE>(pose_idx, pose_idx)
            .noalias() += J_weighted.transpose() * J_weighted;
        lin.b.template segment<POSE_SIZE>(pose_idx).noalias() +=
            J_weighted.transpose() * r_weighted;
      }
      if (build_sqrt_system) {
        lin.J.template block<2, POSE_SIZE>(sqrt_row, pose_idx) = J_weighted;
        lin.r.template segment<2>(sqrt_row) = r_weighted;
        sqrt_row += 2;
      }
      ++lin.used;
      frame_used = true;
    }
    if (frame_used) used_frames.emplace(frame.first);
  }
  lin.frames = used_frames.size();
  if (build_sqrt_system) {
    lin.J.conservativeResize(sqrt_row, Eigen::NoChange);
    lin.r.conservativeResize(sqrt_row);
  }
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::Scalar
SqrtKeypointVioEstimator<Scalar_>::computeFeatureLocalMapModelCostChange(
    const FeatureLocalMapLinearization& lin, const VecX& inc) const {
  if (lin.H.rows() == 0 || lin.b.size() == 0 || lin.used == 0) {
    return Scalar(0);
  }
  return -inc.transpose() * (lin.b + Scalar(0.5) * lin.H * inc);
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::estimateApriltagT_c_tagFromCorners(
    size_t cam_id, double tag_size_m, const std::array<Vec2, 4>& corners_px,
    SE3& T_c_tag, double& reprojection_rmse_px, double* normalized_rmse,
    int* solution_count, int* best_solution_idx) const {
  if (normalized_rmse) *normalized_rmse = 0.0;
  if (solution_count) *solution_count = 0;
  if (best_solution_idx) *best_solution_idx = -1;
  if (cam_id >= calib.intrinsics.size() || !std::isfinite(tag_size_m) ||
      !(tag_size_m > 0.0)) {
    return false;
  }

  const auto object_points = makeApriltagObjectPoints(tag_size_m);
  std::vector<cv::Point3d> obj;
  std::vector<cv::Point2d> img;
  obj.reserve(4);
  img.reserve(4);

  for (int i = 0; i < 4; i++) {
    obj.emplace_back(object_points[i]);

    Vec4 bearing_h;
    if (!calib.intrinsics[cam_id].unproject(corners_px[i], bearing_h)) {
      return false;
    }
    const Vec3 bearing = bearing_h.template head<3>();
    if (!bearing.array().isFinite().all() ||
        std::abs(static_cast<double>(bearing.z())) < 1e-12) {
      return false;
    }
    img.emplace_back(static_cast<double>(bearing.x() / bearing.z()),
                     static_cast<double>(bearing.y() / bearing.z()));
  }

  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat dist;
  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  bool pnp_ok = false;
  try {
    pnp_ok = cv::solvePnPGeneric(obj, img, K, dist, rvecs, tvecs, false,
                                 cv::SOLVEPNP_IPPE) > 0;
  } catch (const cv::Exception&) {
    pnp_ok = false;
  }
  if (!pnp_ok || rvecs.empty() || rvecs.size() != tvecs.size()) return false;
  if (solution_count) *solution_count = static_cast<int>(rvecs.size());

  bool found = false;
  double best_rmse = std::numeric_limits<double>::infinity();
  double best_norm_rmse = std::numeric_limits<double>::infinity();
  int best_idx = -1;
  SE3 best_T_c_tag;
  for (size_t solution_idx = 0; solution_idx < rvecs.size(); solution_idx++) {
    const Eigen::Matrix3d R_c_tag_d = rodriguesToMatrix(rvecs[solution_idx]);
    Eigen::Vector3d t_c_tag_d(tvecs[solution_idx].at<double>(0),
                              tvecs[solution_idx].at<double>(1),
                              tvecs[solution_idx].at<double>(2));
    SE3 candidate(R_c_tag_d.template cast<Scalar>(),
                  t_c_tag_d.template cast<Scalar>());

    double err2 = 0.0;
    double norm_err2 = 0.0;
    size_t proj_count = 0;
    bool valid = true;
    for (int i = 0; i < 4; i++) {
      Vec4 p_tag;
      p_tag << Scalar(object_points[i].x), Scalar(object_points[i].y),
          Scalar(object_points[i].z), Scalar(1);
      const Vec4 p_cam = candidate.matrix() * p_tag;
      if (!p_cam.array().isFinite().all() || p_cam.z() <= Scalar(1e-6)) {
        valid = false;
        break;
      }

      Vec2 proj;
      if (!calib.intrinsics[cam_id].project(p_cam, proj)) {
        valid = false;
        break;
      }
      const double inv_z = 1.0 / static_cast<double>(p_cam.z());
      const double norm_x = static_cast<double>(p_cam.x()) * inv_z;
      const double norm_y = static_cast<double>(p_cam.y()) * inv_z;
      const double norm_dx = norm_x - img[i].x;
      const double norm_dy = norm_y - img[i].y;
      norm_err2 += norm_dx * norm_dx + norm_dy * norm_dy;
      err2 += static_cast<double>((proj - corners_px[i]).squaredNorm());
      proj_count++;
    }
    if (!valid || proj_count != 4) continue;

    const double rmse = std::sqrt(err2 / static_cast<double>(proj_count));
    const double norm_rmse =
        std::sqrt(norm_err2 / static_cast<double>(proj_count));
    if (std::isfinite(rmse) && std::isfinite(norm_rmse) && rmse < best_rmse) {
      best_rmse = rmse;
      best_norm_rmse = norm_rmse;
      best_idx = static_cast<int>(solution_idx);
      best_T_c_tag = candidate;
      found = true;
    }
  }

  if (!found) return false;
  T_c_tag = best_T_c_tag;
  reprojection_rmse_px = best_rmse;
  if (normalized_rmse) *normalized_rmse = best_norm_rmse;
  if (best_solution_idx) *best_solution_idx = best_idx;
  return true;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::updateApriltagLocalMapPoseDiagnostics(
    int64_t current_t_ns) {
  ApriltagLocalMapPoseDiagnostics diag;
  if (!config.vio_apriltag_localmap_enabled ||
      apriltag_localmap_tag_poses.empty() ||
      apriltag_localmap_observations.empty()) {
    return;
  }

  struct DetectionCorners {
    std::array<Vec2, 4> corners;
    std::array<bool, 4> valid{{false, false, false, false}};
  };
  struct SampleRow {
    int64_t t_ns = 0;
    size_t cam_id = 0;
    int tag_id = -1;
    double trans_error_m = 0.0;
    double rot_error_deg = 0.0;
    double pnp_rmse_px = 0.0;
    double pnp_norm_rmse = 0.0;
    int pnp_solution_count = 0;
    int pnp_best_solution_idx = -1;
    Vec3 vio_t = Vec3::Zero();
    Vec3 pnp_t = Vec3::Zero();
  };

  const bool emit_log = apriltag_localmap_pose_last_log_t_ns == 0 ||
                        current_t_ns - apriltag_localmap_pose_last_log_t_ns >=
                            int64_t(1000000000);
  std::vector<SampleRow> sample_rows;
  std::set<int64_t> frames_with_samples;
  const double pnp_rmse_gate_px =
      config.vio_init_apriltag_max_reproj_error_px > 0.0
          ? config.vio_init_apriltag_max_reproj_error_px
          : std::numeric_limits<double>::infinity();
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

  for (const auto& frame_kv : apriltag_localmap_observations) {
    const int64_t t_ns = frame_kv.first;
    if (frame_poses.count(t_ns) == 0 && frame_states.count(t_ns) == 0) {
      continue;
    }

    std::map<std::pair<size_t, int>, DetectionCorners> grouped;
    for (const ApriltagLocalMapObservation& obs : frame_kv.second) {
      if (obs.corner_idx < 0 || obs.corner_idx >= 4) continue;
      auto& item = grouped[{obs.cam_id, obs.tag_id}];
      item.corners[obs.corner_idx] = obs.corner_px;
      item.valid[obs.corner_idx] = true;
    }

    const SE3 T_w_i_vio = getPoseStateWithLin(t_ns).getPose();
    for (const auto& group_kv : grouped) {
      const size_t cam_id = group_kv.first.first;
      const int tag_id = group_kv.first.second;
      const auto tag_pose_it = apriltag_localmap_tag_poses.find(tag_id);
      if (tag_pose_it == apriltag_localmap_tag_poses.end() ||
          cam_id >= calib.T_i_c.size()) {
        continue;
      }

      const DetectionCorners& item = group_kv.second;
      bool complete = true;
      for (bool v : item.valid) complete = complete && v;
      if (!complete) {
        diag.pnp_failed++;
        continue;
      }

      const std::optional<double> tag_size_m = basalt::apriltagSizeForId(
          config.apriltag_sizes_m, tag_id, config.vio_init_apriltag_size_m);
      if (!tag_size_m) {
        diag.pnp_failed++;
        continue;
      }

      SE3 T_c_tag_pnp;
      double pnp_rmse_px = 0.0;
      double pnp_norm_rmse = 0.0;
      int pnp_solution_count = 0;
      int pnp_best_solution_idx = -1;
      if (!estimateApriltagT_c_tagFromCorners(
              cam_id, *tag_size_m, item.corners, T_c_tag_pnp, pnp_rmse_px,
              &pnp_norm_rmse, &pnp_solution_count, &pnp_best_solution_idx)) {
        diag.pnp_failed++;
        continue;
      }

      if (pnp_rmse_px > pnp_rmse_gate_px) {
        diag.pnp_rmse_rejected++;
        continue;
      }

      const SE3 T_w_i_pnp = tag_pose_it->second * T_c_tag_pnp.inverse() *
                             calib.T_i_c[cam_id].inverse();
      const SE3 T_pnp_vio = T_w_i_pnp.inverse() * T_w_i_vio;
      const double trans_error_m = static_cast<double>(
          (T_w_i_vio.translation() - T_w_i_pnp.translation()).norm());
      const double rot_error_deg =
          static_cast<double>(T_pnp_vio.so3().log().norm()) * kRadToDeg;

      if (!std::isfinite(trans_error_m) || !std::isfinite(rot_error_deg) ||
          !std::isfinite(pnp_rmse_px)) {
        diag.projection_failed++;
        continue;
      }

      diag.samples++;
      diag.trans_error_sum_m += trans_error_m;
      diag.trans_error_max_m = std::max(diag.trans_error_max_m, trans_error_m);
      diag.rot_error_sum_deg += rot_error_deg;
      diag.rot_error_max_deg = std::max(diag.rot_error_max_deg, rot_error_deg);
      diag.pnp_rmse_sum_px += pnp_rmse_px;
      diag.pnp_rmse_max_px = std::max(diag.pnp_rmse_max_px, pnp_rmse_px);
      diag.pnp_norm_rmse_sum += pnp_norm_rmse;
      diag.pnp_norm_rmse_max = std::max(diag.pnp_norm_rmse_max, pnp_norm_rmse);
      frames_with_samples.emplace(t_ns);

      if (emit_log) {
        SampleRow row;
        row.t_ns = t_ns;
        row.cam_id = cam_id;
        row.tag_id = tag_id;
        row.trans_error_m = trans_error_m;
        row.rot_error_deg = rot_error_deg;
        row.pnp_rmse_px = pnp_rmse_px;
        row.pnp_norm_rmse = pnp_norm_rmse;
        row.pnp_solution_count = pnp_solution_count;
        row.pnp_best_solution_idx = pnp_best_solution_idx;
        row.vio_t = T_w_i_vio.translation();
        row.pnp_t = T_w_i_pnp.translation();
        sample_rows.emplace_back(row);
      }
    }
  }

  diag.frames = frames_with_samples.size();
  const double inv_samples = diag.samples > 0 ? 1.0 / diag.samples : 0.0;
  const double trans_mean = diag.trans_error_sum_m * inv_samples;
  const double rot_mean = diag.rot_error_sum_deg * inv_samples;
  const double rmse_mean = diag.pnp_rmse_sum_px * inv_samples;
  const double norm_rmse_mean = diag.pnp_norm_rmse_sum * inv_samples;

  stats_sums_
      .add("vio_apriltag_localmap_pose_frames",
           static_cast<double>(diag.frames))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_pose_samples",
           static_cast<double>(diag.samples))
      .format("count");
  stats_sums_.add("vio_apriltag_localmap_pose_trans_error_mean_m", trans_mean)
      .format("m");
  stats_sums_
      .add("vio_apriltag_localmap_pose_trans_error_max_m",
           diag.trans_error_max_m)
      .format("m");
  stats_sums_.add("vio_apriltag_localmap_pose_rot_error_mean_deg", rot_mean)
      .format("deg");
  stats_sums_
      .add("vio_apriltag_localmap_pose_rot_error_max_deg",
           diag.rot_error_max_deg)
      .format("deg");
  stats_sums_.add("vio_apriltag_localmap_pose_pnp_rmse_mean_px", rmse_mean)
      .format("px");
  stats_sums_
      .add("vio_apriltag_localmap_pose_pnp_rmse_max_px", diag.pnp_rmse_max_px)
      .format("px");
  stats_sums_
      .add("vio_apriltag_localmap_pose_pnp_norm_rmse_mean", norm_rmse_mean)
      .format("none");
  stats_sums_
      .add("vio_apriltag_localmap_pose_pnp_norm_rmse_max",
           diag.pnp_norm_rmse_max)
      .format("none");
  stats_sums_
      .add("vio_apriltag_localmap_pose_pnp_failed",
           static_cast<double>(diag.pnp_failed))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_pose_pnp_rmse_rejected",
           static_cast<double>(diag.pnp_rmse_rejected))
      .format("count");
  stats_sums_
      .add("vio_apriltag_localmap_pose_projection_failed",
           static_cast<double>(diag.projection_failed))
      .format("count");

  if (emit_log && (diag.samples > 0 || diag.pnp_failed > 0 ||
                   diag.pnp_rmse_rejected > 0 || diag.projection_failed > 0)) {
    std::cout << "AprilTag localmap pose diagnostics: t_ns " << current_t_ns
              << " frames " << diag.frames << " samples " << diag.samples
              << " trans_mean_m " << trans_mean << " trans_max_m "
              << diag.trans_error_max_m << " rot_mean_deg " << rot_mean
              << " rot_max_deg " << diag.rot_error_max_deg
              << " pnp_rmse_mean_px " << rmse_mean << " pnp_rmse_max_px "
              << diag.pnp_rmse_max_px << " pnp_norm_rmse_mean "
              << norm_rmse_mean << " pnp_norm_rmse_max "
              << diag.pnp_norm_rmse_max << " pnp_failed " << diag.pnp_failed
              << " pnp_rmse_rejected " << diag.pnp_rmse_rejected
              << " projection_failed " << diag.projection_failed << std::endl;
    apriltag_localmap_pose_last_log_t_ns = current_t_ns;

    if (!debug_output_dir.empty() && !sample_rows.empty()) {
      const std::string path =
          debug_output_dir + "/apriltag_localmap_pose_debug.csv";
      const bool write_header = !std::ifstream(path).good();
      std::ofstream os(path, std::ios::app);
      if (os.is_open()) {
        if (write_header) {
          os << "log_t_ns,t_ns,cam_id,tag_id,trans_error_m,rot_error_deg,"
                "pnp_rmse_px,pnp_norm_rmse,pnp_solution_count,"
                "pnp_best_solution_idx,vio_tx,vio_ty,vio_tz,pnp_tx,pnp_ty,"
                "pnp_tz\n";
        }
        os << std::setprecision(17);
        for (const SampleRow& row : sample_rows) {
          os << current_t_ns << ',' << row.t_ns << ',' << row.cam_id << ','
             << row.tag_id << ',' << row.trans_error_m << ','
             << row.rot_error_deg << ',' << row.pnp_rmse_px << ','
             << row.pnp_norm_rmse << ',' << row.pnp_solution_count << ','
             << row.pnp_best_solution_idx << ',' << row.vio_t.x() << ','
             << row.vio_t.y() << ',' << row.vio_t.z() << ',' << row.pnp_t.x()
             << ',' << row.pnp_t.y() << ',' << row.pnp_t.z() << "\n";
        }
      }
    }
  }
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::InitQualityStats
SqrtKeypointVioEstimator<Scalar_>::computeInitQualityStats() const {
  InitQualityStats stats;
  stats.frame_count = init_frame_buffer.size();
  stats.imu_sample_count = init_imu_buffer.size();

  if (init_frame_buffer.empty()) {
    stats.reject_reason = "no_frames";
    return stats;
  }

  const int64_t first_t_ns = init_frame_buffer.front()->t_ns;
  const int64_t last_t_ns = init_frame_buffer.back()->t_ns;
  stats.window_s = static_cast<double>(last_t_ns - first_t_ns) * 1e-9;

  size_t cam_count = 0;
  for (const auto& frame : init_frame_buffer) {
    cam_count = std::max(cam_count, frame->observations.size());
  }
  stats.tracks_by_cam.assign(cam_count, 0);
  stats.tracks_with_min_length_by_cam.assign(cam_count, 0);
  stats.median_parallax_by_cam.assign(cam_count, Scalar(0));
  stats.median_track_length_by_cam.assign(cam_count, Scalar(0));
  stats.camera_score_by_cam.assign(cam_count, 0.0);
  stats.camera_active_by_cam.assign(cam_count, 0);

  struct TrackInfo {
    size_t count = 0;
    Vec2 first_pos = Vec2::Zero();
    Scalar max_parallax = 0;
    bool has_first = false;
  };

  std::vector<std::unordered_map<KeypointId, TrackInfo>> tracks(cam_count);
  for (const auto& frame : init_frame_buffer) {
    for (size_t cam_id = 0; cam_id < frame->observations.size(); cam_id++) {
      for (const auto& kv_obs : frame->observations[cam_id]) {
        TrackInfo& track = tracks[cam_id][kv_obs.first];
        const Vec2 pos = kv_obs.second.translation().template cast<Scalar>();
        if (!track.has_first) {
          track.first_pos = pos;
          track.has_first = true;
        } else {
          track.max_parallax =
              std::max(track.max_parallax, (pos - track.first_pos).norm());
        }
        track.count++;
      }
    }
  }

  std::vector<Scalar> parallax_all;
  const size_t min_track_length =
      static_cast<size_t>(std::max(1, config.vio_init_min_track_length));
  const size_t min_tracks_per_cam =
      static_cast<size_t>(std::max(0, config.vio_init_min_tracks_per_cam));
  const Scalar min_parallax = Scalar(config.vio_init_min_parallax_px);

  for (size_t cam_id = 0; cam_id < tracks.size(); cam_id++) {
    std::vector<Scalar> parallax_cam;
    std::vector<Scalar> track_length_cam;
    stats.tracks_by_cam[cam_id] = tracks[cam_id].size();
    stats.tracks_total += tracks[cam_id].size();

    for (const auto& kv_track : tracks[cam_id]) {
      const TrackInfo& track = kv_track.second;
      if (track.count >= min_track_length) {
        stats.tracks_with_min_length++;
        stats.tracks_with_min_length_by_cam[cam_id]++;
        parallax_cam.emplace_back(track.max_parallax);
        parallax_all.emplace_back(track.max_parallax);
        track_length_cam.emplace_back(Scalar(track.count));
      }
    }

    if (!parallax_cam.empty()) {
      const size_t mid = parallax_cam.size() / 2;
      std::nth_element(parallax_cam.begin(), parallax_cam.begin() + mid,
                       parallax_cam.end());
      stats.median_parallax_by_cam[cam_id] = parallax_cam[mid];
    }

    if (!track_length_cam.empty()) {
      const size_t mid = track_length_cam.size() / 2;
      std::nth_element(track_length_cam.begin(), track_length_cam.begin() + mid,
                       track_length_cam.end());
      stats.median_track_length_by_cam[cam_id] = track_length_cam[mid];
    }

    const bool enough_tracks =
        min_tracks_per_cam == 0 ||
        stats.tracks_with_min_length_by_cam[cam_id] >= min_tracks_per_cam;
    const bool enough_parallax =
        min_parallax <= Scalar(0) ||
        stats.median_parallax_by_cam[cam_id] >= min_parallax;
    stats.camera_active_by_cam[cam_id] = enough_tracks && enough_parallax;
    if (stats.camera_active_by_cam[cam_id]) stats.active_camera_count++;

    const double track_score =
        min_tracks_per_cam > 0
            ? static_cast<double>(stats.tracks_with_min_length_by_cam[cam_id]) /
                  static_cast<double>(min_tracks_per_cam)
            : static_cast<double>(stats.tracks_with_min_length_by_cam[cam_id]);
    const double parallax_score =
        min_parallax > Scalar(0)
            ? static_cast<double>(stats.median_parallax_by_cam[cam_id] /
                                  min_parallax)
            : static_cast<double>(stats.median_parallax_by_cam[cam_id]);
    const double length_score =
        static_cast<double>(stats.median_track_length_by_cam[cam_id]) /
        static_cast<double>(min_track_length);
    stats.camera_score_by_cam[cam_id] =
        track_score + parallax_score + Scalar(0.25) * length_score;
  }

  if (!parallax_all.empty()) {
    const size_t mid = parallax_all.size() / 2;
    std::nth_element(parallax_all.begin(), parallax_all.begin() + mid,
                     parallax_all.end());
    stats.median_parallax_px = parallax_all[mid];
  }

  const OrbStyleVioInitializerOptions orb_opts =
      OrbStyleVioInitializerOptions::fromConfig(config);
  const size_t min_frames =
      static_cast<size_t>(std::max(1, config.vio_init_min_frames));
  const size_t min_keyframes = static_cast<size_t>(std::max(
      1, orb_opts.enabled
             ? std::max(config.vio_init_min_keyframes, orb_opts.min_keyframes)
                          : config.vio_init_min_keyframes));
  const size_t max_keyframes =
      std::max(min_keyframes,
               static_cast<size_t>(std::max(1, config.vio_init_max_keyframes)));
  const size_t min_imu_samples =
      static_cast<size_t>(std::max(0, config.vio_init_min_imu_samples));
  const size_t min_tracks_total =
      static_cast<size_t>(std::max(0, config.vio_init_min_tracks_total));

  const bool no_overlap_multicam =
      config.optical_flow_rig_mode == "no_overlap_multicam";
  const size_t required_good_cams = no_overlap_multicam ? 1 : cam_count;

  if (config.vio_no_overlap_reference_cam >= 0 &&
      config.vio_no_overlap_reference_cam < static_cast<int>(cam_count) &&
      stats.camera_active_by_cam[config.vio_no_overlap_reference_cam]) {
    stats.reference_cam = config.vio_no_overlap_reference_cam;
  } else {
    double best_score = -1.0;
    for (size_t cam_id = 0; cam_id < cam_count; cam_id++) {
      if (!stats.camera_active_by_cam[cam_id]) continue;
      if (stats.camera_score_by_cam[cam_id] > best_score) {
        best_score = stats.camera_score_by_cam[cam_id];
        stats.reference_cam = static_cast<int>(cam_id);
      }
    }
  }

  auto frame_is_candidate = [&](const OpticalFlowResult::Ptr& frame) {
    if (!frame) return false;
    if (stats.reference_cam >= 0) {
      const size_t ref_cam = static_cast<size_t>(stats.reference_cam);
      return ref_cam < frame->observations.size() &&
             !frame->observations[ref_cam].empty();
    }
    size_t active_obs = 0;
    for (size_t cam_id = 0; cam_id < frame->observations.size(); cam_id++) {
      if (cam_id < stats.camera_active_by_cam.size() &&
          stats.camera_active_by_cam[cam_id]) {
        active_obs += frame->observations[cam_id].size();
      }
    }
    return active_obs > 0;
  };

  std::vector<int64_t> candidate_keyframe_t_ns;
  for (const auto& frame : init_frame_buffer) {
    if (frame_is_candidate(frame))
      candidate_keyframe_t_ns.emplace_back(frame->t_ns);
  }

  if (candidate_keyframe_t_ns.size() <= max_keyframes) {
    stats.selected_keyframe_t_ns = candidate_keyframe_t_ns;
  } else if (max_keyframes == 1) {
    stats.selected_keyframe_t_ns.emplace_back(candidate_keyframe_t_ns.back());
  } else {
    stats.selected_keyframe_t_ns.reserve(max_keyframes);
    for (size_t i = 0; i < max_keyframes; i++) {
      const size_t idx = static_cast<size_t>(
          std::llround(static_cast<double>(i) *
          static_cast<double>(candidate_keyframe_t_ns.size() - 1) /
          static_cast<double>(max_keyframes - 1)));
      stats.selected_keyframe_t_ns.emplace_back(candidate_keyframe_t_ns[idx]);
    }
  }

  const bool keyframe_imu_covered = [&]() {
    if (stats.selected_keyframe_t_ns.size() < 2) return false;
    for (size_t i = 1; i < stats.selected_keyframe_t_ns.size(); i++) {
      const int64_t t0 = stats.selected_keyframe_t_ns[i - 1];
      const int64_t t1 = stats.selected_keyframe_t_ns[i];
      bool has_sample = false;
      for (const auto& sample : init_imu_buffer) {
        if (sample && sample->t_ns > t0 && sample->t_ns <= t1) {
          has_sample = true;
          break;
        }
      }
      if (!has_sample) return false;
    }
    return true;
  }();

  const double min_window_s =
      orb_opts.enabled
          ? std::max(config.vio_init_min_window_s, orb_opts.min_time_s)
                                : config.vio_init_min_window_s;
  if (stats.window_s < min_window_s) {
    stats.reject_reason = "short_window";
  } else if (stats.frame_count < min_frames) {
    stats.reject_reason = "few_frames";
  } else if (stats.imu_sample_count < min_imu_samples) {
    stats.reject_reason = "few_imu";
  } else if (stats.tracks_with_min_length < min_tracks_total) {
    stats.reject_reason = "few_tracks";
  } else if (stats.median_parallax_px < min_parallax) {
    stats.reject_reason = "low_parallax";
  } else if (stats.active_camera_count < required_good_cams) {
    stats.reject_reason = "few_tracks_per_cam";
  } else if (stats.selected_keyframe_t_ns.size() < min_keyframes) {
    stats.reject_reason = "few_keyframes";
  } else if (!keyframe_imu_covered) {
    stats.reject_reason = "keyframe_imu_gap";
  }

  return stats;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::computeInitImuMean(
    double window_s, int64_t t_ns, Vec3& accel_mean, Vec3& gyro_mean,
    size_t& sample_count) const {
  accel_mean.setZero();
  gyro_mean.setZero();
  sample_count = 0;

  const bool use_window = window_s > 0.0;
  const int64_t min_t_ns = use_window
                               ? t_ns - static_cast<int64_t>(window_s * 1e9)
                               : std::numeric_limits<int64_t>::min();

  for (const auto& sample : init_imu_buffer) {
    if (!sample || sample->t_ns < min_t_ns || sample->t_ns > t_ns) continue;
    accel_mean += sample->accel;
    gyro_mean += sample->gyro;
    sample_count++;
  }

  if (sample_count == 0) {
    for (auto it = init_imu_buffer.rbegin(); it != init_imu_buffer.rend();
         ++it) {
      if (*it && (*it)->t_ns <= t_ns) {
        accel_mean = (*it)->accel;
        gyro_mean = (*it)->gyro;
        sample_count = 1;
        break;
      }
    }
  }

  if (sample_count == 0) return false;

  if (sample_count > 1) {
    accel_mean /= Scalar(sample_count);
    gyro_mean /= Scalar(sample_count);
  }

  return accel_mean.array().isFinite().all() &&
         gyro_mean.array().isFinite().all() && accel_mean.norm() > Scalar(1e-6);
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::estimateVisualRelativePose(
    size_t idx0, size_t idx1, int cam_id, SE3& T_i0_i1, size_t& inlier_count,
    InitRelativePoseDebug* debug) const {
  if (cam_id < 0 || idx0 >= init_keyframe_buffer.size() ||
      idx1 >= init_keyframe_buffer.size() || !init_keyframe_buffer[idx0] ||
      !init_keyframe_buffer[idx1]) {
    return estimateVisualRelativePoseUncached(idx0, idx1, cam_id, T_i0_i1,
                                              inlier_count, debug);
  }

  const int64_t t0_ns = init_keyframe_buffer[idx0]->t_ns;
  const int64_t t1_ns = init_keyframe_buffer[idx1]->t_ns;
  const InitRelativePoseCacheKey key(cam_id, t0_ns, t1_ns);
  {
    std::lock_guard<std::mutex> lock(init_relative_pose_cache_mutex);
    const auto it = init_relative_pose_cache.find(key);
    if (it != init_relative_pose_cache.end()) {
      const CachedInitRelativePose& cached = *it->second;
      T_i0_i1 = cached.T_i0_i1;
      inlier_count = cached.inlier_count;
      if (debug) {
        *debug = cached.debug;
        debug->idx0 = idx0;
        debug->idx1 = idx1;
      }
      return cached.accepted;
    }
  }

  InitRelativePoseDebug computed_debug;
  const bool accepted = estimateVisualRelativePoseUncached(
      idx0, idx1, cam_id, T_i0_i1, inlier_count, &computed_debug);
  auto cached = std::make_shared<CachedInitRelativePose>();
  cached->accepted = accepted;
  cached->T_i0_i1 = T_i0_i1;
  cached->inlier_count = inlier_count;
  cached->debug = computed_debug;
  {
    std::lock_guard<std::mutex> lock(init_relative_pose_cache_mutex);
    init_relative_pose_cache.emplace(key, cached);
  }
  if (debug) *debug = computed_debug;
  return accepted;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::estimateVisualRelativePoseUncached(
    size_t idx0, size_t idx1, int cam_id, SE3& T_i0_i1, size_t& inlier_count,
    InitRelativePoseDebug* debug) const {
  inlier_count = 0;
  T_i0_i1 = SE3();

  if (debug) {
    *debug = InitRelativePoseDebug();
    debug->idx0 = idx0;
    debug->idx1 = idx1;
    debug->cam_id = cam_id;
  }

  if (cam_id < 0 || idx0 >= init_keyframe_buffer.size() ||
      idx1 >= init_keyframe_buffer.size()) {
    return false;
  }

  const OpticalFlowResult::Ptr& frame0 = init_keyframe_buffer[idx0];
  const OpticalFlowResult::Ptr& frame1 = init_keyframe_buffer[idx1];
  const size_t cam = static_cast<size_t>(cam_id);
  if (debug) {
    debug->t0_ns = frame0 ? frame0->t_ns : 0;
    debug->t1_ns = frame1 ? frame1->t_ns : 0;
  }

  if (!frame0 || !frame1 || cam >= frame0->observations.size() ||
      cam >= frame1->observations.size() || cam >= calib.intrinsics.size() ||
      cam >= calib.T_i_c.size()) {
    return false;
  }

  KeypointsData kd0;
  KeypointsData kd1;
  MatchData md;
  std::vector<double> parallax_px;
  std::vector<double> parallax_deg;

  for (const auto& kv0 : frame0->observations[cam]) {
    const auto it1 = frame1->observations[cam].find(kv0.first);
    if (it1 == frame1->observations[cam].end()) continue;

    const Eigen::Vector2d p0 = kv0.second.translation().cast<double>();
    const Eigen::Vector2d p1 = it1->second.translation().cast<double>();
    Eigen::Vector4d b0;
    Eigen::Vector4d b1;
    if (!calib.intrinsics[cam].template cast<double>().unproject(p0, b0) ||
        !calib.intrinsics[cam].template cast<double>().unproject(p1, b1)) {
      continue;
    }

    const FeatureId feature_id = static_cast<FeatureId>(kd0.corners.size());
    kd0.corners.emplace_back(p0);
    kd1.corners.emplace_back(p1);
    kd0.corners_3d.emplace_back(b0);
    kd1.corners_3d.emplace_back(b1);
    md.matches.emplace_back(feature_id, feature_id);
    parallax_px.emplace_back((p1 - p0).norm());
    const double cos_angle =
        std::max(-1.0, std::min(1.0, b0.head<3>().normalized().dot(
                                         b1.head<3>().normalized())));
    parallax_deg.emplace_back(std::acos(cos_angle) * 180.0 / M_PI);
  }

  if (debug) {
    debug->matches = md.matches.size();
    debug->parallax_median_px = percentileCopy(parallax_px, 0.5);
    debug->parallax_median_deg = percentileCopy(parallax_deg, 0.5);
  }

  const OrbStyleVioInitializerOptions orb_opts =
      OrbStyleVioInitializerOptions::fromConfig(config);
  const int min_inliers =
      orb_opts.enabled
          ? orb_opts.min_matches
          : std::max(
                16,
                std::min(30,
                         std::max(1, config.vio_init_min_tracks_per_cam / 2)));
  if (md.matches.size() < static_cast<size_t>(min_inliers)) return false;

  findInliersRansac(kd0, kd1, config.mapper_ransac_threshold, min_inliers, md);
  inlier_count = md.inliers.size();
  if (debug) debug->inliers = inlier_count;
  if (inlier_count < static_cast<size_t>(min_inliers)) return false;
  if (orb_opts.enabled &&
      percentileCopy(parallax_deg, 0.5) < orb_opts.min_parallax_deg) {
    return false;
  }

  SE3 T_c0_c1 = md.T_i_j.template cast<Scalar>();

  auto positive_depth_count = [&](const SE3& T_0_1) {
    size_t count = 0;
    for (const auto& inlier : md.inliers) {
      const Vec4 b0 = kd0.corners_3d[inlier.first].template cast<Scalar>();
      const Vec4 b1 = kd1.corners_3d[inlier.second].template cast<Scalar>();
      const Vec4 p0 =
          triangulate(b0.template head<3>(), b1.template head<3>(), T_0_1);
      if (!p0.array().isFinite().all() || p0[3] <= Scalar(0)) continue;

      Vec4 p0_h;
      p0_h.template head<3>() = p0.template head<3>() / p0[3];
      p0_h[3] = Scalar(1);
      const Vec4 p1_h = T_0_1.inverse().matrix() * p0_h;
      if (p0_h.z() > Scalar(1e-6) && p1_h.z() > Scalar(1e-6)) count++;
    }
    return count;
  };

  const size_t cheirality_positive = positive_depth_count(T_c0_c1);
  SE3 T_c0_c1_flipped(T_c0_c1.so3(), -T_c0_c1.translation());
  const size_t cheirality_positive_flipped =
      positive_depth_count(T_c0_c1_flipped);
  if (orb_opts.enabled) {
    const size_t best_positive =
        std::max(cheirality_positive, cheirality_positive_flipped);
    const size_t second_positive =
        std::min(cheirality_positive, cheirality_positive_flipped);
    if (best_positive < static_cast<size_t>(min_inliers) ||
        (second_positive > 0 &&
         static_cast<double>(second_positive) >
             0.75 * static_cast<double>(best_positive))) {
      return false;
    }
  }
  if (cheirality_positive_flipped > cheirality_positive) {
    T_c0_c1 = T_c0_c1_flipped;
  }

  std::vector<double> reproj_errors;
  for (const auto& inlier : md.inliers) {
    const Vec4 b0 = kd0.corners_3d[inlier.first].template cast<Scalar>();
    const Vec4 b1 = kd1.corners_3d[inlier.second].template cast<Scalar>();
    const Vec4 p0 =
        triangulate(b0.template head<3>(), b1.template head<3>(), T_c0_c1);
    if (!p0.array().isFinite().all() || p0[3] <= Scalar(0)) continue;

    Vec4 p0_h;
    p0_h.template head<3>() = p0.template head<3>() / p0[3];
    p0_h[3] = Scalar(1);
    const Vec4 p1_h = T_c0_c1.inverse().matrix() * p0_h;
    if (p0_h.z() <= Scalar(1e-6) || p1_h.z() <= Scalar(1e-6)) continue;

    Vec2 proj0;
    if (calib.intrinsics[cam].project(p0_h, proj0)) {
      reproj_errors.emplace_back(static_cast<double>(
          (proj0 - kd0.corners[inlier.first].cast<Scalar>()).norm()));
    }
    Vec2 proj1;
    if (calib.intrinsics[cam].project(p1_h, proj1)) {
      reproj_errors.emplace_back(static_cast<double>(
          (proj1 - kd1.corners[inlier.second].cast<Scalar>()).norm()));
    }
  }

  if (debug) {
    debug->cheirality_positive = cheirality_positive;
    debug->cheirality_positive_flipped = cheirality_positive_flipped;
    debug->rotation_deg =
        static_cast<double>(T_c0_c1.so3().log().norm()) * 180.0 / M_PI;
    if (!reproj_errors.empty()) {
      const double sum2 =
          std::inner_product(reproj_errors.begin(), reproj_errors.end(),
                             reproj_errors.begin(), 0.0);
      debug->reprojection_rmse_px =
          std::sqrt(sum2 / static_cast<double>(reproj_errors.size()));
      debug->reprojection_p95_px = percentileCopy(reproj_errors, 0.95);
    }
  }

  if (orb_opts.enabled) {
    if (reproj_errors.empty() ||
        percentileCopy(reproj_errors, 0.95) > orb_opts.max_reproj_error_px) {
      return false;
    }
  }

  T_i0_i1 = calib.T_i_c[cam] * T_c0_c1 * calib.T_i_c[cam].inverse();
  const bool valid = T_i0_i1.matrix().array().isFinite().all();
  if (debug) debug->accepted = valid;
  return valid;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::integrateInitImuInterval(
    int64_t start_t_ns, int64_t end_t_ns, const Vec3& bg, const Vec3& ba,
    IntegratedImuMeasurement<Scalar>& meas) const {
  if (end_t_ns <= start_t_ns) return false;

  meas = IntegratedImuMeasurement<Scalar>(start_t_ns, bg, ba);
  const Vec3 accel_cov = calib.dicrete_time_accel_noise_std().array().square();
  const Vec3 gyro_cov = calib.dicrete_time_gyro_noise_std().array().square();

  bool integrated = false;
  typename ImuData<Scalar>::Ptr last_sample;
  typename ImuData<Scalar>::Ptr next_sample;
  for (const auto& sample : init_imu_buffer) {
    if (!sample) continue;
    if (sample->t_ns <= start_t_ns) continue;
    if (sample->t_ns > end_t_ns) {
      next_sample = sample;
      break;
    }
    meas.integrate(*sample, accel_cov, gyro_cov);
    last_sample = sample;
    integrated = true;
  }

  if (integrated && meas.get_start_t_ns() + meas.get_dt_ns() < end_t_ns) {
    typename ImuData<Scalar>::Ptr boundary_sample =
        next_sample ? next_sample : last_sample;
    if (!boundary_sample) return false;
    ImuData<Scalar> end_sample = *boundary_sample;
    end_sample.t_ns = end_t_ns;
    meas.integrate(end_sample, accel_cov, gyro_cov);
  }

  return integrated && meas.get_dt_ns() == end_t_ns - start_t_ns;
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::VisualRigInitResult
SqrtKeypointVioEstimator<Scalar_>::computeVisualRigInit(
    int reference_cam, bool reference_cam_only) const {
  VisualRigInitResult result;
  const OrbStyleVioInitializerOptions orb_opts =
      OrbStyleVioInitializerOptions::fromConfig(config);
  result.pose_count = init_keyframe_buffer.size();
  result.reference_cam = reference_cam;

  const size_t min_visual_keyframes = static_cast<size_t>(std::max(
      1, orb_opts.enabled
             ? std::max(config.vio_init_min_keyframes, orb_opts.min_keyframes)
                          : config.vio_init_min_keyframes));
  if (init_keyframe_buffer.size() < min_visual_keyframes) {
    result.reject_reason = "visual_few_keyframes";
    return result;
  }

  size_t cam_count = 0;
  for (const auto& frame : init_keyframe_buffer) {
    if (frame) cam_count = std::max(cam_count, frame->observations.size());
  }
  result.landmarks_by_cam.assign(cam_count, 0);
  result.reprojection_rmse_by_cam.assign(cam_count, 0.0);
  std::vector<double> reproj_error2_by_cam(cam_count, 0.0);
  std::vector<size_t> reproj_count_by_cam(cam_count, 0);

  if (reference_cam < 0 || reference_cam >= static_cast<int>(cam_count)) {
    result.reject_reason = "visual_bad_reference_cam";
    return result;
  }

  struct VisualTrackObservation {
    size_t keyframe_idx = 0;
    size_t cam_id = 0;
    Vec2 pos = Vec2::Zero();
    Vec4 bearing = Vec4::Zero();
  };

  std::map<std::tuple<size_t, size_t, size_t>, SE3> relative_pose_by_pair;
  struct PairTask {
    size_t i = 0;
    size_t j = 0;
    size_t cam_id = 0;
  };
  struct PairResult {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    SE3 T_i0_i1 = SE3();
    size_t inliers = 0;
    InitRelativePoseDebug debug;
    bool accepted = false;
  };
  std::vector<PairTask> pair_tasks;
  for (size_t cam_id = 0; cam_id < cam_count; cam_id++) {
    if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
      continue;
    }
    if (cam_id < init_active_cams.size() && !init_active_cams[cam_id]) {
      continue;
    }
    if (reference_cam_only && static_cast<int>(cam_id) != reference_cam) {
      continue;
    }
    for (size_t i = 0; i < init_keyframe_buffer.size(); i++) {
      for (size_t j = i + 1; j < init_keyframe_buffer.size(); j++) {
        pair_tasks.push_back(PairTask{i, j, cam_id});
      }
    }
  }

  Eigen::aligned_vector<PairResult> pair_results(pair_tasks.size());
  auto evaluate_pair = [&](size_t task_idx) {
    const PairTask& task = pair_tasks[task_idx];
    PairResult& pair = pair_results[task_idx];
    pair.accepted = estimateVisualRelativePose(
        task.i, task.j, static_cast<int>(task.cam_id), pair.T_i0_i1,
        pair.inliers, &pair.debug);
  };
  if (config.vio_init_parallel_pair_estimation && pair_tasks.size() > 1) {
    tbb::parallel_for(tbb::blocked_range<size_t>(0, pair_tasks.size()),
                      [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t i = range.begin(); i != range.end(); ++i) {
                          evaluate_pair(i);
                        }
                      });
  } else {
    for (size_t i = 0; i < pair_tasks.size(); ++i) evaluate_pair(i);
  }

  for (size_t task_idx = 0; task_idx < pair_tasks.size(); ++task_idx) {
    const PairTask& task = pair_tasks[task_idx];
    const PairResult& pair = pair_results[task_idx];
    if (pair.accepted) {
      relative_pose_by_pair.emplace(
          std::make_tuple(task.i, task.j, task.cam_id), pair.T_i0_i1);
    }
    result.relative_pose_debug.emplace_back(pair.debug);
  }

  Eigen::aligned_map<int64_t, SE3> best_component_poses;
  size_t best_component_inliers = 0;
  std::vector<bool> assigned(init_keyframe_buffer.size(), false);
  for (size_t start_idx = 0; start_idx < init_keyframe_buffer.size();
       start_idx++) {
    if (assigned[start_idx]) continue;

    Eigen::aligned_map<int64_t, SE3> component_poses;
    std::vector<size_t> queue{start_idx};
    size_t queue_head = 0;
    size_t component_inliers = 0;
    assigned[start_idx] = true;
    component_poses[init_keyframe_buffer[start_idx]->t_ns] = SE3();

    while (queue_head < queue.size()) {
      const size_t current_idx = queue[queue_head++];
      const int64_t current_t_ns = init_keyframe_buffer[current_idx]->t_ns;
      const SE3 T_w_i_current = component_poses.at(current_t_ns);
      for (size_t task_idx = 0; task_idx < pair_tasks.size(); task_idx++) {
        const PairTask& task = pair_tasks[task_idx];
        const PairResult& pair = pair_results[task_idx];
        if (!pair.accepted) continue;

        size_t next_idx = init_keyframe_buffer.size();
        SE3 T_i_current_i_next;
        if (task.i == current_idx) {
          next_idx = task.j;
          T_i_current_i_next = pair.T_i0_i1;
        } else if (task.j == current_idx) {
          next_idx = task.i;
          T_i_current_i_next = pair.T_i0_i1.inverse();
        } else {
          continue;
        }
        if (assigned[next_idx]) continue;

        assigned[next_idx] = true;
        queue.emplace_back(next_idx);
        component_poses[init_keyframe_buffer[next_idx]->t_ns] =
            T_w_i_current * T_i_current_i_next;
        component_inliers += pair.inliers;
      }
    }

    if (component_poses.size() > best_component_poses.size()) {
      best_component_poses = std::move(component_poses);
      best_component_inliers = component_inliers;
    }
  }

  result.T_w_i_by_t_ns = std::move(best_component_poses);
  result.pose_count = result.T_w_i_by_t_ns.size();
  result.relative_pose_inliers = best_component_inliers;
  if (result.pose_count < min_visual_keyframes) {
    result.reject_reason = "visual_no_relative_pose";
    return result;
  }

  size_t last_connected_kf_idx = 0;
  for (size_t kf_idx = 0; kf_idx < init_keyframe_buffer.size(); kf_idx++) {
    if (result.T_w_i_by_t_ns.count(init_keyframe_buffer[kf_idx]->t_ns) > 0) {
      last_connected_kf_idx = kf_idx;
    }
  }

  std::unordered_map<KeypointId, std::vector<VisualTrackObservation>> tracks;
  for (size_t kf_idx = 0; kf_idx < init_keyframe_buffer.size(); kf_idx++) {
    const auto& frame = init_keyframe_buffer[kf_idx];
    if (!frame || result.T_w_i_by_t_ns.count(frame->t_ns) == 0) continue;

    for (size_t cam_id = 0; cam_id < frame->observations.size(); cam_id++) {
      if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
        continue;
      }
      if (cam_id < init_active_cams.size() && !init_active_cams[cam_id]) {
        continue;
      }
      if (reference_cam_only && static_cast<int>(cam_id) != reference_cam) {
        continue;
      }

      for (const auto& kv_obs : frame->observations[cam_id]) {
        const Vec2 pos = kv_obs.second.translation().template cast<Scalar>();
        Vec4 bearing;
        if (!calib.intrinsics[cam_id].unproject(pos, bearing)) continue;

        VisualTrackObservation obs;
        obs.keyframe_idx = kf_idx;
        obs.cam_id = cam_id;
        obs.pos = pos;
        obs.bearing = bearing;
        tracks[kv_obs.first].emplace_back(obs);
      }
    }
  }

  double reproj_error2_total = 0.0;
  size_t reproj_count_total = 0;

  for (const auto& kv_track : tracks) {
    const auto& obs = kv_track.second;
    if (obs.size() < 2) continue;

    Scalar best_parallax2 = Scalar(0);
    size_t best_i = 0;
    size_t best_j = 0;
    SE3 best_T_chost_ctarget;
    bool found_pair = false;

    for (size_t i = 0; i < obs.size(); i++) {
      for (size_t j = i + 1; j < obs.size(); j++) {
        if (obs[i].cam_id != obs[j].cam_id) continue;
        const auto key = std::make_tuple(obs[i].keyframe_idx,
                                         obs[j].keyframe_idx, obs[i].cam_id);
        const auto rel_it = relative_pose_by_pair.find(key);
        if (rel_it == relative_pose_by_pair.end()) continue;

        const Scalar parallax2 = (obs[j].pos - obs[i].pos).squaredNorm();
        if (!found_pair || parallax2 > best_parallax2) {
          best_parallax2 = parallax2;
          best_i = i;
          best_j = j;
          best_T_chost_ctarget = calib.T_i_c[obs[i].cam_id].inverse() *
                                 rel_it->second * calib.T_i_c[obs[j].cam_id];
          found_pair = true;
        }
      }
    }

    if (!found_pair ||
        best_parallax2 < Scalar(config.vio_init_min_parallax_px *
                                  config.vio_init_min_parallax_px)) {
      continue;
    }

    const VisualTrackObservation& host = obs[best_i];
    const VisualTrackObservation& target = obs[best_j];
    const Vec4 p_host =
        triangulate(host.bearing.template head<3>(),
                    target.bearing.template head<3>(), best_T_chost_ctarget);
    if (!p_host.array().isFinite().all() || p_host[3] <= Scalar(0)) continue;

    Vec4 p_host_h;
    p_host_h.template head<3>() = p_host.template head<3>() / p_host[3];
    p_host_h[3] = Scalar(1);
    const Vec4 p_target_h = best_T_chost_ctarget.inverse().matrix() * p_host_h;

    const size_t reproj_errors_begin = result.reprojection_errors_px.size();
    const double reproj_error2_total_begin = reproj_error2_total;
    const size_t reproj_count_total_begin = reproj_count_total;
    const std::vector<double> reproj_error2_by_cam_begin = reproj_error2_by_cam;
    const std::vector<size_t> reproj_count_by_cam_begin = reproj_count_by_cam;

    result.depth_test_count += 2;
    if (p_host_h.z() <= Scalar(1e-6) || p_target_h.z() <= Scalar(1e-6)) {
      continue;
    }
    result.positive_depth_count += 2;
    result.landmark_count++;
    if (host.cam_id < result.landmarks_by_cam.size()) {
      result.landmarks_by_cam[host.cam_id]++;
    }

    double accepted_error2 = 0.0;
    size_t accepted_reproj_count = 0;
    double host_error_px = 0.0;
    double target_error_px = 0.0;
    bool host_projected = false;
    bool target_projected = false;

    Vec2 proj_host = Vec2::Zero();
    if (calib.intrinsics[host.cam_id].project(p_host_h, proj_host)) {
      const double err2 =
          static_cast<double>((proj_host - host.pos).squaredNorm());
      host_error_px = std::sqrt(err2);
      host_projected = true;
      result.reprojection_errors_px.emplace_back(host_error_px);
      accepted_error2 += err2;
      accepted_reproj_count++;
      reproj_error2_total += err2;
      reproj_count_total++;
      if (host.cam_id < reproj_error2_by_cam.size()) {
        reproj_error2_by_cam[host.cam_id] += err2;
        reproj_count_by_cam[host.cam_id]++;
      }
    }

    Vec2 proj_target = Vec2::Zero();
    if (calib.intrinsics[target.cam_id].project(p_target_h, proj_target)) {
      const double err2 =
          static_cast<double>((proj_target - target.pos).squaredNorm());
      target_error_px = std::sqrt(err2);
      target_projected = true;
      result.reprojection_errors_px.emplace_back(target_error_px);
      accepted_error2 += err2;
      accepted_reproj_count++;
      reproj_error2_total += err2;
      reproj_count_total++;
      if (target.cam_id < reproj_error2_by_cam.size()) {
        reproj_error2_by_cam[target.cam_id] += err2;
        reproj_count_by_cam[target.cam_id]++;
      }
    }

    if (orb_opts.enabled && (!host_projected || !target_projected ||
         host_error_px > orb_opts.max_reproj_error_px ||
         target_error_px > orb_opts.max_reproj_error_px)) {
      result.depth_test_count -= 2;
      result.positive_depth_count -= 2;
      result.landmark_count--;
      if (host.cam_id < result.landmarks_by_cam.size()) {
        result.landmarks_by_cam[host.cam_id]--;
      }
      result.reprojection_errors_px.resize(reproj_errors_begin);
      reproj_error2_total = reproj_error2_total_begin;
      reproj_count_total = reproj_count_total_begin;
      reproj_error2_by_cam = reproj_error2_by_cam_begin;
      reproj_count_by_cam = reproj_count_by_cam_begin;
      result.visual_ba_outlier_count++;
      continue;
    }

    result.visual_ba_inlier_count++;

    if (host_projected || target_projected) {
      InitReprojectionDebug reproj_debug;
      reproj_debug.lm_id = kv_track.first;
      reproj_debug.cam_id = static_cast<int>(host.cam_id);
      reproj_debug.host_t_ns = init_keyframe_buffer[host.keyframe_idx]->t_ns;
      reproj_debug.target_t_ns =
          init_keyframe_buffer[target.keyframe_idx]->t_ns;
      reproj_debug.host_kf_idx = host.keyframe_idx;
      reproj_debug.target_kf_idx = target.keyframe_idx;
      reproj_debug.host_x = static_cast<double>(host.pos.x());
      reproj_debug.host_y = static_cast<double>(host.pos.y());
      reproj_debug.target_x = static_cast<double>(target.pos.x());
      reproj_debug.target_y = static_cast<double>(target.pos.y());
      reproj_debug.proj_host_x = static_cast<double>(proj_host.x());
      reproj_debug.proj_host_y = static_cast<double>(proj_host.y());
      reproj_debug.proj_target_x = static_cast<double>(proj_target.x());
      reproj_debug.proj_target_y = static_cast<double>(proj_target.y());
      reproj_debug.host_error_px = host_error_px;
      reproj_debug.target_error_px = target_error_px;
      reproj_debug.depth_host = static_cast<double>(p_host_h.z());
      reproj_debug.depth_target = static_cast<double>(p_target_h.z());
      reproj_debug.observation_count = obs.size();
      result.reprojection_debug.emplace_back(reproj_debug);
    }

    for (const VisualTrackObservation& candidate_obs : obs) {
      if (candidate_obs.keyframe_idx != last_connected_kf_idx) continue;
      const int64_t host_t_ns = init_keyframe_buffer[host.keyframe_idx]->t_ns;
      const int64_t cand_t_ns =
          init_keyframe_buffer[candidate_obs.keyframe_idx]->t_ns;
      const SE3 T_w_chost =
          result.T_w_i_by_t_ns.at(host_t_ns) * calib.T_i_c[host.cam_id];
      const SE3 T_w_ccand = result.T_w_i_by_t_ns.at(cand_t_ns) *
          calib.T_i_c[candidate_obs.cam_id];
      const Vec4 p_w = T_w_chost.matrix() * p_host_h;
      const Vec4 p_cand = T_w_ccand.inverse().matrix() * p_w;
      const Scalar dist = p_cand.template head<3>().norm();
      if (!p_cand.array().isFinite().all() || dist <= Scalar(1e-6) ||
          p_cand.z() <= Scalar(1e-6)) {
        continue;
      }

      InitLandmarkCandidate candidate;
      candidate.lm_id = kv_track.first;
      candidate.frame_id = cand_t_ns;
      candidate.cam_id = candidate_obs.cam_id;
      candidate.inv_dist_visual = Scalar(1) / dist;
      candidate.p_w_visual = p_w;
      candidate.observation_count = obs.size();
      candidate.observations.reserve(obs.size());
      for (const VisualTrackObservation& track_obs : obs) {
        candidate.observations.emplace_back(
            init_keyframe_buffer[track_obs.keyframe_idx]->t_ns,
            track_obs.cam_id);
      }
      if (accepted_reproj_count > 0) {
        candidate.reprojection_rmse_px = std::sqrt(
            accepted_error2 / static_cast<double>(accepted_reproj_count));
      }
      result.landmark_candidates.emplace_back(candidate);
      break;
    }
  }

  if (result.depth_test_count > 0) {
    result.positive_depth_ratio =
        static_cast<double>(result.positive_depth_count) /
        static_cast<double>(result.depth_test_count);
  }
  if (reproj_count_total > 0) {
    result.reprojection_rmse_px = std::sqrt(
        reproj_error2_total / static_cast<double>(reproj_count_total));
  }
  result.reprojection_p50_px =
      percentileCopy(result.reprojection_errors_px, 0.50);
  result.reprojection_p95_px =
      percentileCopy(result.reprojection_errors_px, 0.95);
  result.reprojection_p99_px =
      percentileCopy(result.reprojection_errors_px, 0.99);
  for (size_t cam_id = 0; cam_id < reproj_error2_by_cam.size(); cam_id++) {
    if (reproj_count_by_cam[cam_id] > 0) {
      result.reprojection_rmse_by_cam[cam_id] =
          std::sqrt(reproj_error2_by_cam[cam_id] /
          static_cast<double>(reproj_count_by_cam[cam_id]));
    }
  }

  if (result.landmark_count <
      static_cast<size_t>(std::max(1, config.vio_init_visual_min_landmarks))) {
    result.reject_reason = "visual_few_landmarks";
  } else if (result.positive_depth_ratio <
             config.vio_init_visual_min_positive_depth_ratio) {
    result.reject_reason = "visual_bad_depth";
  } else if (orb_opts.enabled &&
             (result.reprojection_p95_px <= 0.0 ||
              result.reprojection_p95_px > orb_opts.max_reproj_error_px)) {
    result.reject_reason = "visual_high_p95";
  } else if (result.reprojection_rmse_px <= 0.0 ||
             result.reprojection_rmse_px >
                 config.vio_init_visual_max_reproj_rmse_px) {
    result.reject_reason = "visual_high_rmse";
  } else {
    result.accepted = true;
  }

  return result;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::recordVisualInitDiagnostics(
    const VisualRigInitResult& result, int cam_id) {
  const std::string prefix = fmt::format("vio_init_visual_cam{}", cam_id);
  stats_sums_
      .add(prefix + "_reproj_error_p50_px",
                  percentileCopy(result.reprojection_errors_px, 0.50))
      .format("px");
  stats_sums_
      .add(prefix + "_reproj_error_p90_px",
                  percentileCopy(result.reprojection_errors_px, 0.90))
      .format("px");
  stats_sums_
      .add(prefix + "_reproj_error_p99_px",
                  percentileCopy(result.reprojection_errors_px, 0.99))
      .format("px");
  stats_sums_
      .add(prefix + "_reproj_error_max_px",
                  percentileCopy(result.reprojection_errors_px, 1.00))
      .format("px");

  size_t accepted_pairs = 0;
  std::vector<double> pair_rmse;
  for (const InitRelativePoseDebug& pair : result.relative_pose_debug) {
    if (!pair.accepted) continue;
    accepted_pairs++;
    if (pair.reprojection_rmse_px > 0.0) {
      pair_rmse.emplace_back(pair.reprojection_rmse_px);
    }
  }
  stats_sums_
      .add(prefix + "_relative_pose_pairs",
                  static_cast<double>(result.relative_pose_debug.size()))
      .format("count");
  stats_sums_
      .add(prefix + "_relative_pose_pairs_accepted",
                  static_cast<double>(accepted_pairs))
      .format("count");
  stats_sums_
      .add(prefix + "_relative_pose_rmse_p90_px",
                  percentileCopy(pair_rmse, 0.90))
      .format("px");
  stats_sums_
      .add(prefix + "_relative_pose_rmse_max_px",
                  percentileCopy(pair_rmse, 1.00))
      .format("px");

  if (config.vio_debug || config.vio_extended_logging) {
    std::cout << "Buffered VIO visual init diagnostics cam " << cam_id
              << " reproj_error_p50_px "
              << percentileCopy(result.reprojection_errors_px, 0.50) << " p90 "
              << percentileCopy(result.reprojection_errors_px, 0.90) << " p99 "
              << percentileCopy(result.reprojection_errors_px, 0.99) << " max "
              << percentileCopy(result.reprojection_errors_px, 1.00)
              << " relative_pose_pairs " << result.relative_pose_debug.size()
              << " accepted_pairs " << accepted_pairs << std::endl;
  }

  writeVisualInitDebugCsv(result, cam_id);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::writeVisualInitDebugCsv(
    const VisualRigInitResult& result, int cam_id) {
  if (!(config.vio_debug || config.vio_extended_logging)) return;
  if (config.vio_init_debug_csv_mode == "off" ||
      (config.vio_init_debug_csv_mode == "accepted" &&
       !init_write_accepted_debug)) {
    return;
  }
  if (debug_output_dir.empty()) return;

  const std::string path =
      useOrbStyleVioInit()
          ? debug_output_dir + "/vio_init_orb_two_view_debug.csv"
          : debug_output_dir + "/vio_init_visual_debug.csv";
  std::ofstream os(path, std::ios::app);
  if (!os.is_open()) return;

  if (!init_visual_debug_header_written) {
    os << "record_type,candidate_cam,cam_id,idx0,idx1,t0_ns,t1_ns,"
          "matches,inliers,accepted,cheirality_positive,"
          "cheirality_positive_flipped,rotation_deg,median_parallax_px,"
          "median_parallax_deg,pair_reproj_rmse_px,pair_reproj_p95_px,"
          "lm_id,host_t_ns,target_t_ns,host_kf_idx,"
          "target_kf_idx,host_x,host_y,target_x,target_y,proj_host_x,"
          "proj_host_y,proj_target_x,proj_target_y,host_error_px,"
          "target_error_px,depth_host,depth_target,observation_count\n";
    init_visual_debug_header_written = true;
  }

  os << std::setprecision(17);
  for (const InitRelativePoseDebug& pair : result.relative_pose_debug) {
    os << "relative_pose," << cam_id << ',' << pair.cam_id << ',' << pair.idx0
       << ',' << pair.idx1 << ',' << pair.t0_ns << ',' << pair.t1_ns << ','
       << pair.matches << ',' << pair.inliers << ',' << (pair.accepted ? 1 : 0)
       << ',' << pair.cheirality_positive << ','
       << pair.cheirality_positive_flipped << ',' << pair.rotation_deg << ','
       << pair.parallax_median_px << ',' << pair.parallax_median_deg << ','
       << pair.reprojection_rmse_px << ',' << pair.reprojection_p95_px
       << ",,,,,,,,,,,,,,,,,,\n";
  }

  for (const InitReprojectionDebug& row : result.reprojection_debug) {
    os << "landmark," << cam_id << ',' << row.cam_id << ",,,,,,,,,,,,,"
       << row.lm_id << ',' << row.host_t_ns << ',' << row.target_t_ns << ','
       << row.host_kf_idx << ',' << row.target_kf_idx << ',' << row.host_x
       << ',' << row.host_y << ',' << row.target_x << ',' << row.target_y << ','
       << row.proj_host_x << ',' << row.proj_host_y << ',' << row.proj_target_x
       << ',' << row.proj_target_y << ',' << row.host_error_px << ','
       << row.target_error_px << ',' << row.depth_host << ','
       << row.depth_target << ',' << row.observation_count << '\n';
  }

  if (useOrbStyleVioInit()) {
    const std::string ba_path =
        debug_output_dir + "/vio_init_orb_visual_ba_debug.csv";
    const bool write_ba_header = !std::ifstream(ba_path).good();
    std::ofstream ba_os(ba_path, std::ios::app);
    if (ba_os.is_open()) {
      if (write_ba_header) {
        ba_os << "candidate_cam,lm_id,cam_id,host_t_ns,target_t_ns,"
                 "host_error_px,target_error_px,depth_host,depth_target,"
                 "observation_count,inlier_count,outlier_count,p50_px,"
                 "p95_px,p99_px\n";
      }
      ba_os << std::setprecision(17);
      for (const InitReprojectionDebug& row : result.reprojection_debug) {
        ba_os << cam_id << ',' << row.lm_id << ',' << row.cam_id << ','
              << row.host_t_ns << ',' << row.target_t_ns << ','
              << row.host_error_px << ',' << row.target_error_px << ','
              << row.depth_host << ',' << row.depth_target << ','
              << row.observation_count << ',' << result.visual_ba_inlier_count
              << ',' << result.visual_ba_outlier_count << ','
              << result.reprojection_p50_px << ',' << result.reprojection_p95_px
              << ',' << result.reprojection_p99_px << '\n';
      }
    }
  }
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::InitApriltagResult
SqrtKeypointVioEstimator<Scalar_>::computeApriltagInit(
    const VisualRigInitResult& visual_result) const {
  InitApriltagResult result;
  if (!config.vio_init_apriltag_enabled) {
    result.accepted = true;
    return result;
  }
  if (!visual_result.accepted) {
    result.reject_reason = "apriltag_visual_not_ready";
    return result;
  }

  std::map<int, std::vector<const InitApriltagObservation*>> obs_by_tag;
  std::set<int64_t> all_frames;
  for (const InitApriltagObservation& obs : init_apriltag_observations) {
    if (obs.tag_id < 0 || obs.cam_id >= calib.T_i_c.size()) continue;
    if (visual_result.T_w_i_by_t_ns.count(obs.t_ns) == 0) continue;
    obs_by_tag[obs.tag_id].emplace_back(&obs);
    all_frames.insert(obs.t_ns);
  }

  result.observation_count = 0;
  result.frame_count = all_frames.size();
  if (all_frames.size() <
      static_cast<size_t>(std::max(1, config.vio_init_apriltag_min_frames))) {
    result.reject_reason = "apriltag_few_frames";
    return result;
  }

  double numerator = 0.0;
  double denominator = 0.0;
  double residual2 = 0.0;
  size_t residual_rows = 0;
  size_t best_tag_obs = 0;

  for (const auto& kv : obs_by_tag) {
    const int tag_id = kv.first;
    const auto& obs_vec = kv.second;
    std::set<int64_t> tag_frames;
    for (const InitApriltagObservation* obs : obs_vec)
      tag_frames.insert(obs->t_ns);
    if (obs_vec.size() < static_cast<size_t>(std::max(
                             2, config.vio_init_apriltag_min_obs_per_tag)) ||
        tag_frames.size() < static_cast<size_t>(std::max(
                                2, config.vio_init_apriltag_min_frames))) {
      continue;
    }

    result.tag_ids.emplace_back(tag_id);
    result.observation_count += obs_vec.size();
    if (obs_vec.size() > best_tag_obs) {
      best_tag_obs = obs_vec.size();
      result.primary_tag_id = tag_id;
    }

    for (size_t i = 0; i < obs_vec.size(); i++) {
      const InitApriltagObservation& oi = *obs_vec[i];
      const SE3 T_i_tag_i = calib.T_i_c[oi.cam_id] * oi.T_c_tag;
      const SE3& T_w_i_i = visual_result.T_w_i_by_t_ns.at(oi.t_ns);
      for (size_t j = i + 1; j < obs_vec.size(); j++) {
        const InitApriltagObservation& oj = *obs_vec[j];
        if (oi.t_ns == oj.t_ns) continue;
        const SE3 T_i_tag_j = calib.T_i_c[oj.cam_id] * oj.T_c_tag;
        const SE3& T_w_i_j = visual_result.T_w_i_by_t_ns.at(oj.t_ns);
        const Vec3 a = T_w_i_i.translation() - T_w_i_j.translation();
        const Vec3 b = T_w_i_j.so3() * T_i_tag_j.translation() -
                       T_w_i_i.so3() * T_i_tag_i.translation();
        numerator += static_cast<double>(a.dot(b));
        denominator += static_cast<double>(a.squaredNorm());
      }
    }
  }

  if (result.tag_ids.empty()) {
    result.reject_reason = "apriltag_no_repeated_id";
    return result;
  }
  std::sort(result.tag_ids.begin(), result.tag_ids.end());
  result.tag_ids.erase(
      std::unique(result.tag_ids.begin(), result.tag_ids.end()),
                       result.tag_ids.end());

  if (!(denominator > 1e-12)) {
    result.reject_reason = "apriltag_bad_scale_condition";
    return result;
  }
  result.scale = numerator / denominator;
  if (!std::isfinite(result.scale) || result.scale <= 0.0 ||
      result.scale < config.vio_init_inertial_min_scale ||
      result.scale > config.vio_init_inertial_max_scale) {
    result.reject_reason = "apriltag_bad_scale";
    return result;
  }

  for (int tag_id : result.tag_ids) {
    const auto tag_it = obs_by_tag.find(tag_id);
    if (tag_it == obs_by_tag.end() || tag_it->second.empty()) continue;
    const InitApriltagObservation& obs = *tag_it->second.front();
    const SE3 T_i_tag = calib.T_i_c[obs.cam_id] * obs.T_c_tag;
    SE3 T_w_i_scaled = visual_result.T_w_i_by_t_ns.at(obs.t_ns);
    T_w_i_scaled.translation() *= Scalar(result.scale);
    result.T_w_tag_by_id[tag_id] = T_w_i_scaled * T_i_tag;
  }

  for (int tag_id : result.tag_ids) {
    const auto tag_pose_it = result.T_w_tag_by_id.find(tag_id);
    const auto obs_it = obs_by_tag.find(tag_id);
    if (tag_pose_it == result.T_w_tag_by_id.end() ||
        obs_it == obs_by_tag.end()) {
      continue;
    }
    for (const InitApriltagObservation* obs_ptr : obs_it->second) {
      const InitApriltagObservation& obs = *obs_ptr;
      SE3 T_w_i_scaled = visual_result.T_w_i_by_t_ns.at(obs.t_ns);
      T_w_i_scaled.translation() *= Scalar(result.scale);
      const SE3 T_c_tag_pred =
          (T_w_i_scaled * calib.T_i_c[obs.cam_id]).inverse() *
          tag_pose_it->second;
      const Eigen::Matrix<Scalar, 6, 1> r =
          (obs.T_c_tag.inverse() * T_c_tag_pred).log();
      residual2 += static_cast<double>(r.squaredNorm());
      residual_rows += 6;
    }
  }
  result.scale_residual =
      residual_rows > 0
          ? std::sqrt(residual2 / static_cast<double>(residual_rows))
                        : 0.0;
  result.accepted = true;
  result.reject_reason = "accepted";
  return result;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::refineMetricInitWithApriltags(
    InitMetricResult& metric_result) const {
  if (!config.vio_init_apriltag_enabled) return true;
  if (!metric_result.accepted || !metric_result.apriltag.accepted ||
      metric_result.T_w_i_by_t_ns.empty()) {
    return false;
  }

  std::vector<const InitApriltagObservation*> observations;
  observations.reserve(init_apriltag_observations.size());
  for (const InitApriltagObservation& obs : init_apriltag_observations) {
    if (metric_result.T_w_i_by_t_ns.count(obs.t_ns) == 0) continue;
    if (std::find(metric_result.apriltag.tag_ids.begin(),
                  metric_result.apriltag.tag_ids.end(),
                  obs.tag_id) == metric_result.apriltag.tag_ids.end()) {
      continue;
    }
    if (obs.cam_id >= calib.T_i_c.size()) continue;
    observations.emplace_back(&obs);
  }
  if (observations.size() <
      static_cast<size_t>(std::max(1, config.vio_init_apriltag_min_frames))) {
    return false;
  }

  std::vector<int64_t> pose_t_ns;
  pose_t_ns.reserve(metric_result.T_w_i_by_t_ns.size());
  for (const auto& kv : metric_result.T_w_i_by_t_ns)
    pose_t_ns.emplace_back(kv.first);
  std::vector<int> tag_ids = metric_result.apriltag.tag_ids;
  std::map<int64_t, size_t> pose_index;
  std::map<int, size_t> tag_index;
  for (size_t i = 0; i < pose_t_ns.size(); i++) pose_index[pose_t_ns[i]] = i;
  for (size_t i = 0; i < tag_ids.size(); i++) tag_index[tag_ids[i]] = i;

  Eigen::aligned_vector<SE3> pose_init;
  pose_init.reserve(pose_t_ns.size());
  for (int64_t t_ns : pose_t_ns)
    pose_init.emplace_back(metric_result.T_w_i_by_t_ns.at(t_ns));

  Eigen::aligned_vector<SE3> tag_init;
  tag_init.resize(tag_ids.size());
  std::vector<char> tag_initialized(tag_ids.size(), 0);
  for (const InitApriltagObservation* obs : observations) {
    const size_t ti = tag_index.at(obs->tag_id);
    if (tag_initialized[ti]) continue;
    tag_init[ti] = metric_result.T_w_i_by_t_ns.at(obs->t_ns) *
                   calib.T_i_c[obs->cam_id] * obs->T_c_tag;
    tag_initialized[ti] = 1;
  }
  for (size_t i = 0; i < tag_initialized.size(); i++) {
    if (!tag_initialized[i]) return false;
  }

  const int pose_dim = static_cast<int>(6 * pose_t_ns.size());
  const int tag_dim = static_cast<int>(6 * tag_ids.size());
  const int dim = pose_dim + tag_dim;
  const int rows =
      static_cast<int>(6 * observations.size() + 6 * pose_t_ns.size());
  const Scalar sqrt_tag_weight =
      std::sqrt(Scalar(std::max(0.0, config.vio_init_apriltag_pose_weight)));
  const Scalar sqrt_pose_prior = Scalar(1.0);

  VecX x(dim);
  x.setZero();

  auto decode_pose = [&](const VecX& x_eval, size_t idx) -> SE3 {
    return pose_init[idx] * Sophus::se3_expd(x_eval.template segment<6>(
                                static_cast<int>(6 * idx)));
  };
  auto decode_tag = [&](const VecX& x_eval, size_t idx) -> SE3 {
    return tag_init[idx] * Sophus::se3_expd(x_eval.template segment<6>(
                               pose_dim + static_cast<int>(6 * idx)));
  };

  auto build_residual = [&](const VecX& x_eval, VecX& r) -> bool {
    r.setZero(rows);
    int row = 0;
    for (const InitApriltagObservation* obs : observations) {
      const auto pi_it = pose_index.find(obs->t_ns);
      const auto ti_it = tag_index.find(obs->tag_id);
      if (pi_it == pose_index.end() || ti_it == tag_index.end()) return false;
      const SE3 T_w_i = decode_pose(x_eval, pi_it->second);
      const SE3 T_w_tag = decode_tag(x_eval, ti_it->second);
      const SE3 T_c_tag_pred =
          (T_w_i * calib.T_i_c[obs->cam_id]).inverse() * T_w_tag;
      r.template segment<6>(row) =
          sqrt_tag_weight * (obs->T_c_tag.inverse() * T_c_tag_pred).log();
      row += 6;
    }
    for (size_t i = 0; i < pose_t_ns.size(); i++) {
      const SE3 T_w_i = decode_pose(x_eval, i);
      r.template segment<6>(row) =
          sqrt_pose_prior * (pose_init[i].inverse() * T_w_i).log();
      row += 6;
    }
    return r.array().isFinite().all();
  };

  VecX r;
  if (!build_residual(x, r)) return false;
  Scalar best_cost = r.squaredNorm();
  Scalar lambda_lm = Scalar(1e-4);

  for (int iter = 0; iter < 10; iter++) {
    MatX J(rows, dim);
    J.setZero();
    for (int c = 0; c < dim; c++) {
      VecX x_eps = x;
      x_eps[c] += Scalar(1e-6);
      VecX r_eps;
      if (!build_residual(x_eps, r_eps)) return false;
      J.col(c) = (r_eps - r) / Scalar(1e-6);
    }

    MatX H = J.transpose() * J;
    VecX b = J.transpose() * r;
    const VecX damping_diag =
        H.diagonal().array().abs().matrix().cwiseMax(Scalar(1e-9));
    H.diagonal() += lambda_lm * damping_diag;
    const VecX step = -H.ldlt().solve(b);
    if (!step.array().isFinite().all()) return false;

    VecX x_candidate = x + step;
    VecX r_candidate;
    if (!build_residual(x_candidate, r_candidate)) return false;
    const Scalar candidate_cost = r_candidate.squaredNorm();
    if (candidate_cost < best_cost) {
      x = x_candidate;
      r = r_candidate;
      best_cost = candidate_cost;
      lambda_lm = std::max(Scalar(1e-8), lambda_lm * Scalar(0.5));
      if (step.template lpNorm<Eigen::Infinity>() < Scalar(1e-6)) break;
    } else {
      lambda_lm = std::min(Scalar(1e6), lambda_lm * Scalar(4.0));
    }
  }

  for (size_t i = 0; i < pose_t_ns.size(); i++) {
    metric_result.T_w_i_by_t_ns[pose_t_ns[i]] = decode_pose(x, i);
  }
  metric_result.apriltag.T_w_tag_by_id.clear();
  for (size_t i = 0; i < tag_ids.size(); i++) {
    metric_result.apriltag.T_w_tag_by_id[tag_ids[i]] = decode_tag(x, i);
  }
  metric_result.T_w_i = metric_result.T_w_i_by_t_ns.at(metric_result.t_ns);
  metric_result.apriltag.pose_residual =
      std::sqrt(static_cast<double>(best_cost) / static_cast<double>(rows));
  return std::isfinite(metric_result.apriltag.pose_residual);
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::refineOrbStyleInertialInit(
    const VisualRigInitResult& visual_result, const std::vector<int64_t>& t_ns,
    const Eigen::aligned_vector<IntegratedImuMeasurement<Scalar>>& intervals,
    double& scale, Vec3& gravity_visual_w,
    Eigen::aligned_map<int64_t, Vec3>& vel_w_i_by_t_ns, Vec3& bg, Vec3& ba,
    const InitApriltagResult* apriltag_result, double& residual,
    double& condition, double& step_norm, size_t& iteration_count) const {
  const OrbStyleVioInitializerOptions orb_opts =
      OrbStyleVioInitializerOptions::fromConfig(config);
  if (!orb_opts.enabled || orb_opts.inertial_iterations <= 0 ||
      t_ns.size() < 2 || intervals.size() + 1 != t_ns.size()) {
    return false;
  }

  const size_t pose_count = t_ns.size();
  const size_t interval_count = intervals.size();
  const int log_scale_idx = 0;
  const int gravity_idx = 1;
  const int velocity_idx = 4;
  const int bg_idx = velocity_idx + static_cast<int>(3 * pose_count);
  const int ba_idx = bg_idx + 3;
  const int dim = ba_idx + 3;
  const bool use_apriltag_scale_prior =
      apriltag_result && apriltag_result->accepted &&
      apriltag_result->scale > 0.0 &&
      config.vio_init_apriltag_scale_weight > 0.0;
  const int rows = static_cast<int>(9 * interval_count + 7 +
                                    (use_apriltag_scale_prior ? 1 : 0));

  VecX x(dim);
  x.setZero();
  x[log_scale_idx] = Scalar(std::log(std::max(scale, 1e-8)));
  x.template segment<3>(gravity_idx) = gravity_visual_w;
  for (size_t i = 0; i < pose_count; i++) {
    const auto vel_it = vel_w_i_by_t_ns.find(t_ns[i]);
    x.template segment<3>(velocity_idx + static_cast<int>(3 * i)) =
        vel_it == vel_w_i_by_t_ns.end() ? Vec3::Zero() : vel_it->second;
  }
  x.template segment<3>(bg_idx) = bg;
  x.template segment<3>(ba_idx) = ba;

  const Vec3 bg_prior = bg;
  const Vec3 ba_prior = ba;
  const Scalar gravity_norm = g.norm();
  const Scalar sqrt_gravity_weight = Scalar(10.0);
  const Scalar sqrt_bg_weight =
      std::sqrt(Scalar(std::max(0.0, config.vio_init_bg_weight)));
  const Scalar sqrt_ba_weight =
      std::sqrt(Scalar(std::max(0.0, config.vio_init_ba_weight)));
  const Scalar sqrt_apriltag_scale_weight =
      std::sqrt(Scalar(std::max(0.0, config.vio_init_apriltag_scale_weight)));

  auto build_residual = [&](const VecX& x_eval, VecX& r) -> bool {
    r.setZero(rows);
    const Scalar eval_scale = std::exp(x_eval[log_scale_idx]);
    const Vec3 eval_gravity = x_eval.template segment<3>(gravity_idx);
    const Vec3 eval_bg = x_eval.template segment<3>(bg_idx);
    const Vec3 eval_ba = x_eval.template segment<3>(ba_idx);
    if (!std::isfinite(static_cast<double>(eval_scale)) ||
        eval_scale <= Scalar(0) || !eval_gravity.array().isFinite().all() ||
        !eval_bg.array().isFinite().all() ||
        !eval_ba.array().isFinite().all()) {
      return false;
    }

    for (size_t i = 0; i < interval_count; i++) {
      PoseVelState<Scalar> state0;
      PoseVelState<Scalar> state1;
      state0.t_ns = t_ns[i];
      state1.t_ns = t_ns[i + 1];
      state0.T_w_i = visual_result.T_w_i_by_t_ns.at(t_ns[i]);
      state1.T_w_i = visual_result.T_w_i_by_t_ns.at(t_ns[i + 1]);
      state0.T_w_i.translation() *= eval_scale;
      state1.T_w_i.translation() *= eval_scale;
      state0.vel_w_i =
          x_eval.template segment<3>(velocity_idx + static_cast<int>(3 * i));
      state1.vel_w_i = x_eval.template segment<3>(
          velocity_idx + static_cast<int>(3 * (i + 1)));

      const VecN imu_r =
          intervals[i].residual(state0, eval_gravity, state1, eval_bg, eval_ba);
      if (!imu_r.array().isFinite().all()) return false;
      r.template segment<N>(static_cast<int>(9 * i)) = imu_r;
    }

    int row = static_cast<int>(9 * interval_count);
    r[row++] = sqrt_gravity_weight * (eval_gravity.norm() - gravity_norm);
    r.template segment<3>(row) = sqrt_bg_weight * (eval_bg - bg_prior);
    row += 3;
    r.template segment<3>(row) = sqrt_ba_weight * (eval_ba - ba_prior);
    row += 3;
    if (use_apriltag_scale_prior) {
      r[row++] = sqrt_apriltag_scale_weight *
                 (eval_scale - Scalar(apriltag_result->scale));
    }
    return r.array().isFinite().all();
  };

  auto build_analytic_jacobian = [&](const VecX& x_eval, VecX& r_eval,
                                     MatX& J) -> bool {
    r_eval.setZero(rows);
    J.setZero(rows, dim);
    const Scalar eval_scale = std::exp(x_eval[log_scale_idx]);
    const Vec3 eval_gravity = x_eval.template segment<3>(gravity_idx);
    const Vec3 eval_bg = x_eval.template segment<3>(bg_idx);
    const Vec3 eval_ba = x_eval.template segment<3>(ba_idx);
    if (!std::isfinite(static_cast<double>(eval_scale)) ||
        eval_scale <= Scalar(0) || !eval_gravity.array().isFinite().all() ||
        !eval_bg.array().isFinite().all() ||
        !eval_ba.array().isFinite().all()) {
      return false;
    }

    for (size_t i = 0; i < interval_count; i++) {
      PoseVelState<Scalar> state0;
      PoseVelState<Scalar> state1;
      state0.t_ns = t_ns[i];
      state1.t_ns = t_ns[i + 1];
      state0.T_w_i = visual_result.T_w_i_by_t_ns.at(t_ns[i]);
      state1.T_w_i = visual_result.T_w_i_by_t_ns.at(t_ns[i + 1]);
      state0.T_w_i.translation() *= eval_scale;
      state1.T_w_i.translation() *= eval_scale;
      state0.vel_w_i =
          x_eval.template segment<3>(velocity_idx + static_cast<int>(3 * i));
      state1.vel_w_i = x_eval.template segment<3>(
          velocity_idx + static_cast<int>(3 * (i + 1)));

      Eigen::Matrix<Scalar, N, N> J_state0;
      Eigen::Matrix<Scalar, N, N> J_state1;
      MatN3 J_bg;
      MatN3 J_ba;
      const VecN imu_r =
          intervals[i].residual(state0, eval_gravity, state1, eval_bg, eval_ba,
                                &J_state0, &J_state1, &J_bg, &J_ba);
      if (!imu_r.array().isFinite().all()) return false;

      const int row = static_cast<int>(N * i);
      r_eval.template segment<N>(row) = imu_r;
      J.template block<N, 1>(row, log_scale_idx) =
          J_state0.template block<N, 3>(0, 0) * state0.T_w_i.translation() +
          J_state1.template block<N, 3>(0, 0) * state1.T_w_i.translation();
      const Scalar dt = Scalar(intervals[i].get_dt_ns()) * Scalar(1e-9);
      const Mat3 R0_inv = state0.T_w_i.so3().inverse().matrix();
      J.template block<3, 3>(row, gravity_idx) =
          Scalar(-0.5) * dt * dt * R0_inv;
      J.template block<3, 3>(row + 6, gravity_idx) = -dt * R0_inv;
      J.template block<N, 3>(row, velocity_idx + static_cast<int>(3 * i)) =
          J_state0.template block<N, 3>(0, 6);
      J.template block<N, 3>(row,
                             velocity_idx + static_cast<int>(3 * (i + 1))) =
          J_state1.template block<N, 3>(0, 6);
      J.template block<N, 3>(row, bg_idx) = J_bg;
      J.template block<N, 3>(row, ba_idx) = J_ba;
    }

    int row = static_cast<int>(N * interval_count);
    const Scalar eval_gravity_norm = eval_gravity.norm();
    r_eval[row] = sqrt_gravity_weight * (eval_gravity_norm - gravity_norm);
    if (eval_gravity_norm > Scalar(1e-12)) {
      J.template block<1, 3>(row, gravity_idx) =
          sqrt_gravity_weight * eval_gravity.transpose() / eval_gravity_norm;
    }
    ++row;
    r_eval.template segment<3>(row) = sqrt_bg_weight * (eval_bg - bg_prior);
    J.template block<3, 3>(row, bg_idx) = sqrt_bg_weight * Mat3::Identity();
    row += 3;
    r_eval.template segment<3>(row) = sqrt_ba_weight * (eval_ba - ba_prior);
    J.template block<3, 3>(row, ba_idx) = sqrt_ba_weight * Mat3::Identity();
    row += 3;
    if (use_apriltag_scale_prior) {
      r_eval[row] = sqrt_apriltag_scale_weight *
                    (eval_scale - Scalar(apriltag_result->scale));
      J(row, log_scale_idx) = sqrt_apriltag_scale_weight * eval_scale;
    }
    return r_eval.array().isFinite().all() && J.array().isFinite().all();
  };

  VecX r;
  if (!build_residual(x, r)) return false;
  Scalar best_cost = r.squaredNorm();
  Scalar lambda_lm = Scalar(1e-4);
  step_norm = 0.0;
  iteration_count = 0;

  bool use_analytic = config.vio_init_inertial_jacobian_mode == "analytic";
  const int iteration_limit = use_analytic
                                  ? std::max(orb_opts.inertial_iterations, 30)
                                  : orb_opts.inertial_iterations;
  for (int iter = 0; iter < iteration_limit; iter++) {
    MatX J(rows, dim);
    bool analytic_ok = use_analytic && build_analytic_jacobian(x, r, J);
    if (!analytic_ok) {
      use_analytic = false;
      J.setZero();
      for (int c = 0; c < dim; c++) {
        VecX x_eps = x;
        const Scalar eps = c == log_scale_idx ? Scalar(1e-4) : Scalar(1e-5);
        x_eps[c] += eps;
        VecX r_eps;
        if (!build_residual(x_eps, r_eps)) return false;
        J.col(c) = (r_eps - r) / eps;
      }
    }

    MatX H = J.transpose() * J;
    VecX b = J.transpose() * r;
    const VecX damping_diag =
        H.diagonal().array().abs().matrix().cwiseMax(Scalar(1e-9));
    H.diagonal() += lambda_lm * damping_diag;
    const VecX step = -H.ldlt().solve(b);
    if (!step.array().isFinite().all()) {
      if (use_analytic) {
        use_analytic = false;
        continue;
      }
      return false;
    }

    VecX x_candidate = x + step;
    VecX r_candidate;
    if (!build_residual(x_candidate, r_candidate)) return false;
    const Scalar candidate_cost = r_candidate.squaredNorm();
    if (candidate_cost < best_cost) {
      x = x_candidate;
      r = r_candidate;
      best_cost = candidate_cost;
      step_norm = static_cast<double>(step.template lpNorm<Eigen::Infinity>());
      iteration_count = static_cast<size_t>(iter + 1);
      lambda_lm = std::max(Scalar(1e-8), lambda_lm * Scalar(0.5));
      if (step_norm < 1e-6) break;
    } else {
      lambda_lm = std::min(Scalar(1e6), lambda_lm * Scalar(4.0));
    }
  }

  MatX J_final(rows, dim);
  if (!(use_analytic && build_analytic_jacobian(x, r, J_final))) {
    J_final.setZero();
    for (int c = 0; c < dim; c++) {
      VecX x_eps = x;
      const Scalar eps = c == log_scale_idx ? Scalar(1e-4) : Scalar(1e-5);
      x_eps[c] += eps;
      VecX r_eps;
      if (!build_residual(x_eps, r_eps)) return false;
      J_final.col(c) = (r_eps - r) / eps;
    }
  }
  Eigen::JacobiSVD<MatX> svd(J_final,
                             Eigen::ComputeThinU | Eigen::ComputeThinV);
  const VecX sv = svd.singularValues();
  Scalar min_sv = std::numeric_limits<Scalar>::max();
  if (sv.size() > 0 && sv[0] > Scalar(0)) {
    for (int i = 0; i < sv.size(); i++) {
      if (sv[i] > Scalar(1e-9)) min_sv = std::min(min_sv, sv[i]);
    }
    if (min_sv != std::numeric_limits<Scalar>::max()) {
      condition = static_cast<double>(sv[0] / min_sv);
    }
  }

  scale = static_cast<double>(std::exp(x[log_scale_idx]));
  gravity_visual_w = x.template segment<3>(gravity_idx);
  for (size_t i = 0; i < pose_count; i++) {
    vel_w_i_by_t_ns[t_ns[i]] =
        x.template segment<3>(velocity_idx + static_cast<int>(3 * i));
  }
  bg = x.template segment<3>(bg_idx);
  ba = x.template segment<3>(ba_idx);
  residual =
      static_cast<double>(std::sqrt(best_cost / Scalar(std::max(1, rows))));
  return std::isfinite(scale) && std::isfinite(residual) &&
         gravity_visual_w.array().isFinite().all() &&
         bg.array().isFinite().all() && ba.array().isFinite().all();
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::writeOrbStyleInertialDebugCsv(
    const InitMetricResult& result, int cam_id) const {
  if (!(config.vio_debug || config.vio_extended_logging)) return;
  if (config.vio_init_debug_csv_mode == "off" ||
      (config.vio_init_debug_csv_mode == "accepted" &&
       !init_write_accepted_debug)) {
    return;
  }
  if (debug_output_dir.empty()) return;

  const std::string path =
      debug_output_dir + "/vio_init_orb_inertial_debug.csv";
  const bool write_header = !std::ifstream(path).good();
  std::ofstream os(path, std::ios::app);
  if (!os.is_open()) return;
  if (write_header) {
    os << "cam_id,accepted,reason,scale,gravity_norm,gravity_error,"
          "linear_residual,nonlinear_residual,condition,iterations,"
          "step_norm,bg_norm,ba_norm,intervals,apriltag_accepted,"
          "apriltag_ids,apriltag_scale,apriltag_scale_residual,"
          "apriltag_pose_residual,apriltag_observations,apriltag_frames\n";
  }
  os << std::setprecision(17) << cam_id << ',' << (result.accepted ? 1 : 0)
     << ',' << result.reject_reason << ',' << result.scale << ','
     << result.gravity_norm << ',' << result.gravity_error << ','
     << result.residual << ',' << result.nonlinear_residual << ','
     << result.condition << ',' << result.nonlinear_iterations << ','
     << result.nonlinear_step_norm << ',' << result.bg.norm() << ','
     << result.ba.norm() << ',' << result.interval_count << ','
     << (result.apriltag.accepted ? 1 : 0) << ','
     << joinIds(result.apriltag.tag_ids) << ',' << result.apriltag.scale << ','
     << result.apriltag.scale_residual << ',' << result.apriltag.pose_residual
     << ',' << result.apriltag.observation_count << ','
     << result.apriltag.frame_count << "\n";
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::runOrbStyleInitialFullBa() {
  const OrbStyleVioInitializerOptions orb_opts =
      OrbStyleVioInitializerOptions::fromConfig(config);
  if (!orb_opts.enabled || orb_opts.full_ba_iterations <= 0 ||
      frame_states.size() < 2 || lmdb.numLandmarks() == 0) {
    return;
  }

  const int saved_iterations = config.vio_max_iterations;
  const bool saved_opt_started = opt_started;
  config.vio_max_iterations = orb_opts.full_ba_iterations;
  opt_started = true;
  const bool ok = optimize();
  config.vio_max_iterations = saved_iterations;
  opt_started = saved_opt_started || opt_started;
  stats_sums_.add("vio_init_orb_full_ba_success", ok ? 1.0 : 0.0)
      .format("bool");
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::InitMetricResult
SqrtKeypointVioEstimator<Scalar_>::computeMetricInit(
    const VisualRigInitResult& visual_result, const Vec3& fallback_bg,
    const Vec3& fallback_ba) const {
  InitMetricResult result;
  result.bg = fallback_bg;
  result.ba = fallback_ba;

  if (!visual_result.accepted) {
    result.reject_reason = "metric_visual_not_ready";
    return result;
  }

  if (config.vio_init_apriltag_enabled) {
    result.apriltag = computeApriltagInit(visual_result);
    if (!result.apriltag.accepted) {
      result.reject_reason = result.apriltag.reject_reason;
      return result;
    }
  }

  std::vector<int64_t> t_ns;
  t_ns.reserve(init_keyframe_buffer.size());
  for (const auto& frame : init_keyframe_buffer) {
    if (!frame) continue;
    if (visual_result.T_w_i_by_t_ns.count(frame->t_ns) == 0) continue;
    t_ns.emplace_back(frame->t_ns);
  }

  if (t_ns.size() < 2) {
    result.reject_reason = "metric_few_keyframes";
    return result;
  }

  auto make_pose_state = [&](int64_t t) {
    PoseVelState<Scalar> state;
    state.t_ns = t;
    state.T_w_i = visual_result.T_w_i_by_t_ns.at(t);
    state.vel_w_i.setZero();
    return state;
  };

  auto integrate_all =
      [&](const Vec3& bg, const Vec3& ba,
                           Eigen::aligned_vector<IntegratedImuMeasurement<Scalar>>& intervals) {
    intervals.clear();
    intervals.reserve(t_ns.size() - 1);
    for (size_t i = 0; i + 1 < t_ns.size(); i++) {
      IntegratedImuMeasurement<Scalar> meas;
      if (!integrateInitImuInterval(t_ns[i], t_ns[i + 1], bg, ba, meas)) {
        return false;
      }
      intervals.emplace_back(meas);
    }
    return true;
  };

  Vec3 bg = fallback_bg;
  Eigen::aligned_vector<IntegratedImuMeasurement<Scalar>> intervals;
  if (!integrate_all(bg, fallback_ba, intervals)) {
    result.reject_reason = "metric_missing_imu";
    return result;
  }

  const Scalar gyro_eps = Scalar(1e-5);
  for (int iter = 0; iter < 5; iter++) {
    if (!integrate_all(bg, fallback_ba, intervals)) {
      result.reject_reason = "metric_missing_imu";
      return result;
    }

    VecX r(3 * intervals.size());
    MatX J(3 * intervals.size(), 3);
    for (size_t i = 0; i < intervals.size(); i++) {
      const PoseVelState<Scalar> state0 = make_pose_state(t_ns[i]);
      const PoseVelState<Scalar> state1 = make_pose_state(t_ns[i + 1]);
      r.template segment<3>(3 * i) =
          intervals[i]
          .residual(state0, Vec3::Zero(), state1, bg, fallback_ba)
          .template segment<3>(3);

      for (int c = 0; c < 3; c++) {
        Vec3 bg_eps = bg;
        bg_eps[c] += gyro_eps;
        IntegratedImuMeasurement<Scalar> meas_eps;
        if (!integrateInitImuInterval(t_ns[i], t_ns[i + 1], bg_eps, fallback_ba,
                                      meas_eps)) {
          result.reject_reason = "metric_missing_imu";
          return result;
        }
        const Vec3 r_eps =
            meas_eps.residual(state0, Vec3::Zero(), state1, bg_eps, fallback_ba)
            .template segment<3>(3);
        J.template block<3, 1>(3 * i, c) =
            (r_eps - r.template segment<3>(3 * i)) / gyro_eps;
      }
    }

    const Vec3 step = -J.colPivHouseholderQr().solve(r);
    if (!step.array().isFinite().all()) {
      result.reject_reason = "metric_bad_gyro_solve";
      return result;
    }
    bg += step;
    if (step.norm() < Scalar(1e-6)) break;
  }

  if (!bg.array().isFinite().all() ||
      bg.norm() > Scalar(config.vio_init_max_bg_norm)) {
    result.reject_reason = "metric_bad_bg";
    return result;
  }
  result.bg = bg;

  if (!integrate_all(bg, fallback_ba, intervals)) {
    result.reject_reason = "metric_missing_imu";
    return result;
  }

  const size_t pose_count = t_ns.size();
  const size_t interval_count = intervals.size();
  const int scale_idx = 0;
  const int gravity_idx = 1;
  const int velocity_idx = 4;
  const int cols = 1 + 3 + static_cast<int>(3 * pose_count);
  const int rows = static_cast<int>(6 * interval_count);
  MatX A(rows, cols);
  VecX b(rows);
  A.setZero();
  b.setZero();

  for (size_t i = 0; i < interval_count; i++) {
    const SE3& T0 = visual_result.T_w_i_by_t_ns.at(t_ns[i]);
    const SE3& T1 = visual_result.T_w_i_by_t_ns.at(t_ns[i + 1]);
    const Mat3 R0_inv = T0.so3().inverse().matrix();
    const Vec3 dp_v = T1.translation() - T0.translation();
    const Scalar dt = Scalar(intervals[i].get_dt_ns()) * Scalar(1e-9);
    const PoseVelState<Scalar>& delta = intervals[i].getDeltaState();

    const int row_p = static_cast<int>(6 * i);
    const int row_v = row_p + 3;
    const int vel_i = velocity_idx + static_cast<int>(3 * i);
    const int vel_j = velocity_idx + static_cast<int>(3 * (i + 1));

    A.template block<3, 1>(row_p, scale_idx) = R0_inv * dp_v;
    A.template block<3, 3>(row_p, gravity_idx) =
        R0_inv * (Scalar(-0.5) * dt * dt * Mat3::Identity());
    A.template block<3, 3>(row_p, vel_i) = R0_inv * (-dt * Mat3::Identity());
    b.template segment<3>(row_p) = delta.T_w_i.translation();

    A.template block<3, 3>(row_v, gravity_idx) =
        R0_inv * (-dt * Mat3::Identity());
    A.template block<3, 3>(row_v, vel_i) = -R0_inv;
    A.template block<3, 3>(row_v, vel_j) = R0_inv;
    b.template segment<3>(row_v) = delta.vel_w_i;
  }

  Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const VecX singular_values = svd.singularValues();
  if (singular_values.size() == 0 || singular_values[0] <= Scalar(0)) {
    result.reject_reason = "metric_bad_condition";
    return result;
  }
  Scalar min_sv = std::numeric_limits<Scalar>::max();
  for (int i = 0; i < singular_values.size(); i++) {
    if (singular_values[i] > Scalar(1e-9))
      min_sv = std::min(min_sv, singular_values[i]);
  }
  if (min_sv == std::numeric_limits<Scalar>::max()) {
    result.reject_reason = "metric_bad_condition";
    return result;
  }
  result.condition = static_cast<double>(singular_values[0] / min_sv);
  if (!std::isfinite(result.condition) ||
      result.condition > config.vio_init_inertial_max_condition) {
    result.reject_reason = "metric_bad_condition";
    return result;
  }

  const VecX x = svd.solve(b);
  if (!x.array().isFinite().all()) {
    result.reject_reason = "metric_bad_alignment_solve";
    return result;
  }

  result.scale = static_cast<double>(x[scale_idx]);
  result.gravity_visual_w = x.template segment<3>(gravity_idx);
  result.gravity_norm = static_cast<double>(result.gravity_visual_w.norm());
  result.gravity_error =
      std::abs(result.gravity_norm - static_cast<double>(g.norm()));
  result.residual = static_cast<double>((A * x - b).norm() /
                                        std::sqrt(static_cast<double>(rows)));
  result.nonlinear_residual = result.residual;
  result.interval_count = interval_count;
  result.ba = fallback_ba;
  for (size_t i = 0; i < pose_count; i++) {
    result.vel_w_i_by_t_ns[t_ns[i]] =
        x.template segment<3>(velocity_idx + static_cast<int>(3 * i));
  }

  double refined_scale = result.scale;
  Vec3 refined_gravity = result.gravity_visual_w;
  Vec3 refined_bg = result.bg;
  Vec3 refined_ba = result.ba;
  double refined_residual = result.residual;
  double refined_condition = result.condition;
  double refined_step_norm = 0.0;
  size_t refined_iterations = 0;
  if (refineOrbStyleInertialInit(
          visual_result, t_ns, intervals, refined_scale, refined_gravity,
          result.vel_w_i_by_t_ns, refined_bg, refined_ba,
          result.apriltag.accepted ? &result.apriltag : nullptr,
          refined_residual, refined_condition, refined_step_norm,
          refined_iterations)) {
    result.scale = refined_scale;
    result.gravity_visual_w = refined_gravity;
    result.bg = refined_bg;
    result.ba = refined_ba;
    result.residual = refined_residual;
    result.nonlinear_residual = refined_residual;
    result.condition = refined_condition;
    result.nonlinear_step_norm = refined_step_norm;
    result.nonlinear_iterations = refined_iterations;
  }
  result.gravity_norm = static_cast<double>(result.gravity_visual_w.norm());
  result.gravity_error =
      std::abs(result.gravity_norm - static_cast<double>(g.norm()));

  if (result.scale < config.vio_init_inertial_min_scale ||
      result.scale > config.vio_init_inertial_max_scale) {
    result.reject_reason = "metric_bad_scale";
    return result;
  }
  if (result.gravity_error > config.vio_init_inertial_max_gravity_error) {
    result.reject_reason = "metric_bad_gravity";
    return result;
  }
  if (result.residual > config.vio_init_inertial_max_residual) {
    result.reject_reason = "metric_high_residual";
    return result;
  }

  const size_t last_idx = pose_count - 1;
  const auto vel_last_it = result.vel_w_i_by_t_ns.find(t_ns[last_idx]);
  if (vel_last_it == result.vel_w_i_by_t_ns.end() ||
      !vel_last_it->second.array().isFinite().all()) {
    result.reject_reason = "metric_bad_velocity";
    return result;
  }

  Eigen::Quaternion<Scalar> q_align =
      Eigen::Quaternion<Scalar>::FromTwoVectors(result.gravity_visual_w, g);
  q_align.normalize();
  const Sophus::SO3<Scalar> R_align(q_align.toRotationMatrix());
  for (size_t i = 0; i < pose_count; i++) {
    const SE3& T_v = visual_result.T_w_i_by_t_ns.at(t_ns[i]);
    SE3 T_metric;
    T_metric.so3() = R_align * T_v.so3();
    T_metric.translation() =
        R_align * (Scalar(result.scale) * T_v.translation());
    result.T_w_i_by_t_ns[t_ns[i]] = T_metric;
    result.vel_w_i_by_t_ns[t_ns[i]] =
        R_align * result.vel_w_i_by_t_ns.at(t_ns[i]);
  }

  const size_t backend_count =
      std::min(t_ns.size(), std::max<size_t>(1, max_kfs));
  result.backend_keyframe_t_ns.assign(t_ns.end() - backend_count, t_ns.end());

  result.T_w_i = result.T_w_i_by_t_ns.at(t_ns.back());
  result.vel_w_i = result.vel_w_i_by_t_ns.at(t_ns.back());
  result.t_ns = t_ns.back();
  result.accepted = true;

  if (config.vio_init_apriltag_enabled &&
      !refineMetricInitWithApriltags(result)) {
    result.accepted = false;
    result.reject_reason = "apriltag_refine_failed";
    writeOrbStyleInertialDebugCsv(result, visual_result.reference_cam);
    return result;
  }

  writeOrbStyleInertialDebugCsv(result, visual_result.reference_cam);
  return result;
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::InitBootstrap
SqrtKeypointVioEstimator<Scalar_>::computeStaticInitBootstrap(
    int64_t t_ns, const Vec3& fallback_bg, const Vec3& fallback_ba) const {
  InitBootstrap result;
  result.t_ns = t_ns;
  result.bg = fallback_bg;
  result.ba = fallback_ba;

  const int64_t static_window_ns =
      static_cast<int64_t>(config.vio_init_static_window_s * 1e9);
  const int64_t min_t_ns = t_ns - static_window_ns;

  std::vector<typename ImuData<Scalar>::Ptr> static_samples;
  for (const auto& sample : init_imu_buffer) {
    if (sample && sample->t_ns >= min_t_ns && sample->t_ns <= t_ns) {
      static_samples.emplace_back(sample);
    }
  }

  result.imu_sample_count = static_samples.size();
  if (static_samples.empty()) {
    for (auto it = init_imu_buffer.rbegin(); it != init_imu_buffer.rend();
         ++it) {
      if (*it) {
        result.accel_mean = (*it)->accel;
        result.gyro_mean = (*it)->gyro;
        result.imu_sample_count = 1;
        break;
      }
    }
    return result;
  }

  for (const auto& sample : static_samples) {
    result.accel_mean += sample->accel;
    result.gyro_mean += sample->gyro;
  }
  result.accel_mean /= Scalar(static_samples.size());
  result.gyro_mean /= Scalar(static_samples.size());

  for (const auto& sample : static_samples) {
    result.accel_std += (sample->accel - result.accel_mean).cwiseAbs2();
    result.gyro_std += (sample->gyro - result.gyro_mean).cwiseAbs2();
  }
  result.accel_std =
      (result.accel_std / Scalar(static_samples.size())).cwiseSqrt();
  result.gyro_std =
      (result.gyro_std / Scalar(static_samples.size())).cwiseSqrt();

  const Scalar accel_norm = result.accel_mean.norm();
  const Scalar gravity_norm = g.norm();
  const bool enough_static_samples =
      static_samples.size() >=
      static_cast<size_t>(std::max(1, config.vio_init_static_min_samples));
  const bool static_gyro = result.gyro_std.maxCoeff() <
                           Scalar(config.vio_init_static_gyro_std_thresh);
  const bool static_accel = result.accel_std.maxCoeff() <
                            Scalar(config.vio_init_static_accel_std_thresh);
  const bool gravity_norm_ok =
      std::abs(accel_norm - gravity_norm) <
      Scalar(config.vio_init_static_accel_norm_tolerance);
  const bool bias_norm_ok =
      result.gyro_mean.norm() < Scalar(config.vio_init_max_bg_norm) &&
      fallback_ba.norm() < Scalar(config.vio_init_max_ba_norm);

  if (config.vio_debug || config.vio_extended_logging) {
    std::cout << "Buffered VIO static check: t_ns " << t_ns << " samples "
              << result.imu_sample_count << " accel_mean "
              << result.accel_mean.transpose() << " accel_std "
              << result.accel_std.transpose() << " accel_norm " << accel_norm
              << " gravity_error " << std::abs(accel_norm - gravity_norm)
              << " gyro_mean " << result.gyro_mean.transpose() << " gyro_std "
              << result.gyro_std.transpose() << " gates samples "
              << enough_static_samples << " gyro " << static_gyro << " accel "
              << static_accel << " gravity_norm " << gravity_norm_ok << " bias "
              << bias_norm_ok << std::endl;
  }

  result.static_bootstrap = enough_static_samples && static_gyro &&
                            static_accel && gravity_norm_ok && bias_norm_ok;
  if (result.static_bootstrap) {
    result.accepted = true;
    result.bg = result.gyro_mean;
    result.T_w_i.setQuaternion(Eigen::Quaternion<Scalar>::FromTwoVectors(
        result.accel_mean, Vec3::UnitZ()));
  }

  return result;
}

template <class Scalar_>
typename SqrtKeypointVioEstimator<Scalar_>::InitBootstrap
SqrtKeypointVioEstimator<Scalar_>::computeInitBootstrap(
    const OpticalFlowResult::Ptr& curr_frame, const Vec3& fallback_bg,
    const Vec3& fallback_ba) {
  InitBootstrap result;
  result.bg = fallback_bg;
  result.ba = fallback_ba;

  const InitQualityStats quality = computeInitQualityStats();
  stats_sums_.add("vio_init_window_s", quality.window_s).format("s");
  stats_sums_.add("vio_init_frames", static_cast<double>(quality.frame_count))
      .format("count");
  stats_sums_
      .add("vio_init_imu_samples",
           static_cast<double>(quality.imu_sample_count))
      .format("count");
  stats_sums_
      .add("vio_init_tracks_total", static_cast<double>(quality.tracks_total))
      .format("count");
  stats_sums_
      .add("vio_init_tracks_min_length",
           static_cast<double>(quality.tracks_with_min_length))
      .format("count");
  stats_sums_
      .add("vio_init_median_parallax_px",
           static_cast<double>(quality.median_parallax_px))
      .format("px");
  for (size_t cam_id = 0; cam_id < quality.tracks_by_cam.size(); cam_id++) {
    stats_sums_
        .add(fmt::format("vio_init_tracks_cam{}", cam_id),
             static_cast<double>(quality.tracks_by_cam[cam_id]))
        .format("count");
    stats_sums_
        .add(fmt::format("vio_init_tracks_min_length_cam{}", cam_id),
             static_cast<double>(quality.tracks_with_min_length_by_cam[cam_id]))
        .format("count");
    stats_sums_
        .add(fmt::format("vio_init_median_parallax_px_cam{}", cam_id),
             static_cast<double>(quality.median_parallax_by_cam[cam_id]))
        .format("px");
    stats_sums_
        .add(fmt::format("vio_init_median_track_length_cam{}", cam_id),
             static_cast<double>(quality.median_track_length_by_cam[cam_id]))
        .format("count");
    stats_sums_
        .add(fmt::format("vio_init_camera_score_cam{}", cam_id),
             quality.camera_score_by_cam[cam_id])
        .format("none");
    stats_sums_
        .add(fmt::format("vio_init_camera_active_cam{}", cam_id),
             quality.camera_active_by_cam[cam_id] ? 1.0 : 0.0)
        .format("bool");
  }
  stats_sums_
      .add("vio_init_keyframes",
           static_cast<double>(quality.selected_keyframe_t_ns.size()))
      .format("count");
  stats_sums_
      .add("vio_init_active_cams",
           static_cast<double>(quality.active_camera_count))
      .format("count");
  stats_sums_.add("vio_init_reference_cam", quality.reference_cam)
      .format("none");

  auto log_init_camera_quality = [&]() {
    std::cout << " per_cam_quality";
    for (size_t cam_id = 0; cam_id < quality.tracks_by_cam.size(); cam_id++) {
      const bool enough_tracks =
          config.vio_init_min_tracks_per_cam <= 0 ||
          quality.tracks_with_min_length_by_cam[cam_id] >=
              static_cast<size_t>(config.vio_init_min_tracks_per_cam);
      const bool enough_parallax = config.vio_init_min_parallax_px <= 0 ||
          quality.median_parallax_by_cam[cam_id] >=
              Scalar(config.vio_init_min_parallax_px);

      std::cout << " cam" << cam_id << "{tracks "
                << quality.tracks_by_cam[cam_id] << " tracks_min_len "
                << quality.tracks_with_min_length_by_cam[cam_id]
                << " median_parallax_px "
                << quality.median_parallax_by_cam[cam_id]
                << " median_track_len "
                << quality.median_track_length_by_cam[cam_id] << " score "
                << quality.camera_score_by_cam[cam_id] << " active "
                << (quality.camera_active_by_cam[cam_id] ? 1 : 0);
      if (!quality.camera_active_by_cam[cam_id]) {
        std::cout << " fail";
        if (!enough_tracks) std::cout << ":tracks";
        if (!enough_parallax) std::cout << ":parallax";
      }
      std::cout << "}";
    }
    std::cout << " thresholds{min_tracks_per_cam "
              << config.vio_init_min_tracks_per_cam << " min_track_length "
              << config.vio_init_min_track_length << " min_parallax_px "
              << config.vio_init_min_parallax_px << "}";
  };

  const bool no_overlap_metric_init =
      config.optical_flow_rig_mode == "no_overlap_multicam" &&
      config.vio_init_metric_initializer;
  const bool static_can_bypass_visual_quality = !no_overlap_metric_init;
  if (quality.window_s >= config.vio_init_min_window_s &&
      (static_can_bypass_visual_quality || quality.reject_reason.empty())) {
    const InitBootstrap static_bootstrap =
        computeStaticInitBootstrap(curr_frame->t_ns, fallback_bg, fallback_ba);
    if (static_bootstrap.accepted) {
      const size_t cam_count = curr_frame ? curr_frame->observations.size() : 0;
      init_active_cams.assign(cam_count, 1);
      init_reference_cam = cam_count > 0 ? 0 : -1;
      if (config.vio_no_overlap_reference_cam >= 0 &&
          config.vio_no_overlap_reference_cam < static_cast<int>(cam_count)) {
        std::fill(init_active_cams.begin(), init_active_cams.end(), 0);
        init_active_cams[config.vio_no_overlap_reference_cam] = 1;
        init_reference_cam = config.vio_no_overlap_reference_cam;
      }
      backend_active_cams = init_active_cams;
      init_visual_result = VisualRigInitResult();
      init_metric_result = InitMetricResult();
      pending_init_landmarks.clear();

      stats_sums_.add("vio_init_selected_cam", init_reference_cam)
          .format("none");
      for (size_t cam_id = 0; cam_id < backend_active_cams.size(); ++cam_id) {
        stats_sums_
            .add(fmt::format("vio_init_backend_active_cam{}", cam_id),
                 backend_active_cams[cam_id] ? 1.0 : 0.0)
            .format("bool");
      }

      if (config.vio_debug || config.vio_extended_logging) {
        std::cout << "Buffered VIO static init accepted: samples "
                  << static_bootstrap.imu_sample_count << " selected_cam "
                  << init_reference_cam << " active_mask";
        for (size_t cam_id = 0; cam_id < backend_active_cams.size(); ++cam_id) {
          std::cout << " cam" << cam_id << "="
                    << (backend_active_cams[cam_id] ? 1 : 0);
        }
        std::cout << " accel_mean " << static_bootstrap.accel_mean.transpose()
                  << " accel_std " << static_bootstrap.accel_std.transpose()
                  << " gyro_mean " << static_bootstrap.gyro_mean.transpose()
                  << " gyro_std " << static_bootstrap.gyro_std.transpose()
                  << std::endl;
      }
      return static_bootstrap;
    }
  }

  if (!quality.reject_reason.empty()) {
    if (config.vio_debug || config.vio_extended_logging) {
      std::cout << "Buffered VIO init waiting: " << quality.reject_reason
                << " frames " << quality.frame_count << " window_s "
                << quality.window_s << " imu " << quality.imu_sample_count
                << " tracks_len " << quality.tracks_with_min_length
                << " parallax_px " << quality.median_parallax_px
                << " keyframes " << quality.selected_keyframe_t_ns.size()
                << " active_cams " << quality.active_camera_count
                << " reference_cam " << quality.reference_cam;
      log_init_camera_quality();
      std::cout << std::endl;
    }
    return result;
  }

  const size_t retry_interval =
      init_last_failure_stage == "metric"
          ? static_cast<size_t>(config.vio_init_metric_retry_interval_frames)
          : static_cast<size_t>(config.vio_init_visual_retry_interval_frames);
  const bool same_signature =
      init_has_attempt &&
      quality.selected_keyframe_t_ns == init_last_keyframe_signature;
  const size_t frames_since_attempt =
      init_has_attempt ? init_input_frame_counter - init_last_attempt_frame
                       : retry_interval;
  if (init_has_attempt &&
      (frames_since_attempt < retry_interval || same_signature)) {
    stats_sums_.add("vio_init_attempt_skipped", 1.0).format("count");
    return result;
  }

  init_has_attempt = true;
  init_last_attempt_frame = init_input_frame_counter;
  init_last_keyframe_signature = quality.selected_keyframe_t_ns;
  stats_sums_.add("vio_init_attempts", 1.0).format("count");
  Timer init_attempt_timer;

  init_keyframe_buffer.clear();
  for (int64_t keyframe_t_ns : quality.selected_keyframe_t_ns) {
    for (const auto& frame : init_frame_buffer) {
      if (frame && frame->t_ns == keyframe_t_ns) {
        init_keyframe_buffer.emplace_back(frame);
        break;
      }
    }
  }
  init_active_cams = quality.camera_active_by_cam;
  init_reference_cam = quality.reference_cam;

  if (config.optical_flow_rig_mode == "no_overlap_multicam") {
    struct InitHypothesis {
      int cam_id = -1;
      VisualRigInitResult visual;
      InitMetricResult metric;
      double score = std::numeric_limits<double>::infinity();
    };

    std::vector<int> candidate_cams;
    if (config.vio_no_overlap_reference_cam >= 0 &&
        config.vio_no_overlap_reference_cam <
            static_cast<int>(init_active_cams.size()) &&
        init_active_cams[config.vio_no_overlap_reference_cam]) {
      candidate_cams.emplace_back(config.vio_no_overlap_reference_cam);
    }
    for (size_t cam_id = 0; cam_id < init_active_cams.size(); cam_id++) {
      if (init_active_cams[cam_id] &&
          static_cast<int>(cam_id) != config.vio_no_overlap_reference_cam) {
        candidate_cams.emplace_back(static_cast<int>(cam_id));
      }
    }

    if (config.vio_debug || config.vio_extended_logging) {
      std::cout << "Buffered VIO no-overlap init candidate selection:"
                << " configured_reference_cam "
                << config.vio_no_overlap_reference_cam << " candidate_cams "
                << candidate_cams.size() << " active_mask";
      for (size_t cam_id = 0; cam_id < init_active_cams.size(); ++cam_id) {
        std::cout << " cam" << cam_id << "="
                  << (init_active_cams[cam_id] ? 1 : 0);
      }
      log_init_camera_quality();
      std::cout << std::endl;
    }

    InitHypothesis best;
    std::string best_wait_reason = "visual_no_candidate_cam";
    for (int cam_id : candidate_cams) {
      InitHypothesis hyp;
      hyp.cam_id = cam_id;
      Timer visual_timer;
      hyp.visual = computeVisualRigInit(cam_id, true);
      stats_sums_
          .add(fmt::format("vio_init_visual_s_cam{}", cam_id),
               visual_timer.elapsed())
          .format("s");
      recordVisualInitDiagnostics(hyp.visual, cam_id);

      stats_sums_
          .add(fmt::format("vio_init_visual_accepted_cam{}", cam_id),
               hyp.visual.accepted ? 1.0 : 0.0)
          .format("bool");
      stats_sums_
          .add(fmt::format("vio_init_visual_landmarks_cam{}", cam_id),
               static_cast<double>(hyp.visual.landmark_count))
          .format("count");
      stats_sums_
          .add(fmt::format("vio_init_visual_reproj_rmse_px_cam{}", cam_id),
               hyp.visual.reprojection_rmse_px)
          .format("px");
      stats_sums_
          .add(
              fmt::format("vio_init_visual_positive_depth_ratio_cam{}", cam_id),
               hyp.visual.positive_depth_ratio)
          .format("ratio");
      stats_sums_
          .add(fmt::format("vio_init_visual_relative_pose_inliers_cam{}",
                           cam_id),
               static_cast<double>(hyp.visual.relative_pose_inliers))
          .format("count");

      if (config.vio_debug || config.vio_extended_logging) {
        std::cout << "Buffered VIO visual init candidate cam " << cam_id
                  << " accepted " << hyp.visual.accepted << " reason "
                  << (hyp.visual.accepted ? "accepted"
                                          : hyp.visual.reject_reason)
                  << " poses " << hyp.visual.pose_count << " landmarks "
                  << hyp.visual.landmark_count << " positive_depth_ratio "
                  << hyp.visual.positive_depth_ratio << " reproj_rmse_px "
                  << hyp.visual.reprojection_rmse_px
                  << " relative_pose_inliers "
                  << hyp.visual.relative_pose_inliers << std::endl;
      }

      if (!hyp.visual.accepted) {
        best_wait_reason = hyp.visual.reject_reason;
        continue;
      }

      if (config.vio_init_metric_initializer) {
        if (config.vio_init_apriltag_detection_mode == "lazy_keyframes") {
          ensureInitApriltagsForKeyframes();
        }
        Timer metric_timer;
        hyp.metric = computeMetricInit(hyp.visual, fallback_bg, fallback_ba);
        stats_sums_
            .add(fmt::format("vio_init_metric_s_cam{}", cam_id),
                 metric_timer.elapsed())
            .format("s");
        stats_sums_
            .add(fmt::format("vio_init_metric_accepted_cam{}", cam_id),
                 hyp.metric.accepted ? 1.0 : 0.0)
            .format("bool");
        stats_sums_
            .add(fmt::format("vio_init_metric_scale_cam{}", cam_id),
                        hyp.metric.scale)
            .format("none");
        stats_sums_
            .add(fmt::format("vio_init_metric_gravity_norm_cam{}", cam_id),
                 hyp.metric.gravity_norm)
            .format("none");
        stats_sums_
            .add(fmt::format("vio_init_metric_residual_cam{}", cam_id),
                 hyp.metric.residual)
            .format("none");
        stats_sums_
            .add(fmt::format("vio_init_metric_condition_cam{}", cam_id),
                 hyp.metric.condition)
            .format("none");
        if (config.vio_init_apriltag_enabled) {
          stats_sums_
              .add(fmt::format("vio_init_apriltag_accepted_cam{}", cam_id),
                   hyp.metric.apriltag.accepted ? 1.0 : 0.0)
              .format("bool");
          stats_sums_
              .add(fmt::format("vio_init_apriltag_observations_cam{}", cam_id),
                   static_cast<double>(hyp.metric.apriltag.observation_count))
              .format("count");
          stats_sums_
              .add(fmt::format("vio_init_apriltag_frames_cam{}", cam_id),
                   static_cast<double>(hyp.metric.apriltag.frame_count))
              .format("count");
          stats_sums_
              .add(fmt::format("vio_init_apriltag_scale_cam{}", cam_id),
                   hyp.metric.apriltag.scale)
              .format("none");
          stats_sums_
              .add(fmt::format("vio_init_apriltag_pose_residual_cam{}", cam_id),
                   hyp.metric.apriltag.pose_residual)
              .format("none");
        }

        if (config.vio_debug || config.vio_extended_logging) {
          std::cout << "Buffered VIO metric init candidate cam " << cam_id
                    << " accepted " << hyp.metric.accepted << " reason "
                    << (hyp.metric.accepted ? "accepted"
                                            : hyp.metric.reject_reason)
                    << " t_ns " << hyp.metric.t_ns << " current_t_ns "
                    << curr_frame->t_ns << " scale " << hyp.metric.scale
                    << " gravity_norm " << hyp.metric.gravity_norm
                    << " gravity_error " << hyp.metric.gravity_error
                    << " residual " << hyp.metric.residual << " condition "
                    << hyp.metric.condition << std::endl;
        }

        if (!hyp.metric.accepted || hyp.metric.t_ns != curr_frame->t_ns) {
          best_wait_reason = hyp.metric.accepted ? "metric_not_current"
                                                 : hyp.metric.reject_reason;
          continue;
        }

        hyp.score = hyp.metric.residual +
                    0.25 * hyp.visual.reprojection_rmse_px +
                    1e-6 * hyp.metric.condition -
                    1e-4 * static_cast<double>(hyp.visual.landmark_count);
      } else {
        hyp.score =
            hyp.visual.reprojection_rmse_px -
                    1e-3 * static_cast<double>(hyp.visual.landmark_count) -
                    1e-5 * static_cast<double>(hyp.visual.relative_pose_inliers);
      }

      stats_sums_
          .add(fmt::format("vio_init_hypothesis_score_cam{}", cam_id),
                      hyp.score)
          .format("none");

      if (!std::isfinite(best.score) || hyp.score < best.score) {
        best = std::move(hyp);
      }
    }

    if (!std::isfinite(best.score)) {
      const bool metric_failure = best_wait_reason.rfind("metric_", 0) == 0 ||
          best_wait_reason.rfind("apriltag_", 0) == 0;
      init_last_failure_stage = metric_failure ? "metric" : "visual";
      stats_sums_.add("vio_init_attempt_total_s", init_attempt_timer.elapsed())
          .format("s");
      if (config.vio_debug || config.vio_extended_logging) {
        std::cout << "Buffered VIO init waiting: " << best_wait_reason
                  << " candidate_cams " << candidate_cams.size()
                  << " active_mask";
        for (size_t cam_id = 0; cam_id < init_active_cams.size(); ++cam_id) {
          std::cout << " cam" << cam_id << "="
                    << (init_active_cams[cam_id] ? 1 : 0);
        }
        std::cout << std::endl;
      }
      return result;
    }

    init_reference_cam = best.cam_id;
    init_visual_result = best.visual;
    init_metric_result = best.metric;
    init_last_failure_stage.clear();
    if (config.vio_init_debug_csv_mode == "accepted") {
      init_write_accepted_debug = true;
      writeVisualInitDebugCsv(init_visual_result, init_reference_cam);
      if (config.vio_init_metric_initializer) {
        writeOrbStyleInertialDebugCsv(init_metric_result, init_reference_cam);
      }
      init_write_accepted_debug = false;
    }
    backend_active_cams = init_active_cams;
    if (config.vio_no_overlap_lock_selected_cam_after_init &&
        init_reference_cam >= 0 &&
        init_reference_cam < static_cast<int>(backend_active_cams.size())) {
      std::fill(backend_active_cams.begin(), backend_active_cams.end(), 0);
      backend_active_cams[init_reference_cam] = 1;
    }

    for (size_t cam_id = 0; cam_id < backend_active_cams.size(); ++cam_id) {
      stats_sums_
          .add(fmt::format("vio_init_backend_active_cam{}", cam_id),
               backend_active_cams[cam_id] ? 1.0 : 0.0)
          .format("bool");
    }

    stats_sums_.add("vio_init_selected_cam", init_reference_cam).format("none");
    stats_sums_.add("vio_init_hypothesis_score", best.score).format("none");
    if (config.vio_debug || config.vio_extended_logging) {
      std::cout << "Buffered VIO init selected_cam " << init_reference_cam
                << " hypothesis_score " << best.score << " backend_mask";
      for (size_t cam_id = 0; cam_id < backend_active_cams.size(); ++cam_id) {
        std::cout << " cam" << cam_id << "="
                  << (backend_active_cams[cam_id] ? 1 : 0);
      }
      std::cout << std::endl;
    }
    stats_sums_
        .add("vio_init_visual_accepted",
             init_visual_result.accepted ? 1.0 : 0.0)
        .format("bool");
    stats_sums_
        .add("vio_init_visual_poses",
             static_cast<double>(init_visual_result.pose_count))
        .format("count");
    stats_sums_
        .add("vio_init_visual_relative_pose_inliers",
             static_cast<double>(init_visual_result.relative_pose_inliers))
        .format("count");
    stats_sums_
        .add("vio_init_visual_landmarks",
             static_cast<double>(init_visual_result.landmark_count))
        .format("count");
    stats_sums_
        .add("vio_init_visual_positive_depth_ratio",
             init_visual_result.positive_depth_ratio)
        .format("ratio");
    stats_sums_
        .add("vio_init_visual_reproj_rmse_px",
             init_visual_result.reprojection_rmse_px)
        .format("px");

    if (config.vio_init_metric_initializer) {
      const InitMetricResult& metric_result = init_metric_result;
      stats_sums_
          .add("vio_init_metric_accepted", metric_result.accepted ? 1.0 : 0.0)
          .format("bool");
      stats_sums_.add("vio_init_metric_scale", metric_result.scale)
          .format("none");
      stats_sums_
          .add("vio_init_metric_gravity_norm", metric_result.gravity_norm)
          .format("none");
      stats_sums_
          .add("vio_init_metric_gravity_error", metric_result.gravity_error)
          .format("none");
      stats_sums_.add("vio_init_metric_residual", metric_result.residual)
          .format("none");
      stats_sums_.add("vio_init_metric_condition", metric_result.condition)
          .format("none");
      stats_sums_
          .add("vio_init_metric_intervals",
               static_cast<double>(metric_result.interval_count))
          .format("count");
      stats_sums_
          .add("vio_init_landmark_candidates",
               static_cast<double>(
                   init_visual_result.landmark_candidates.size()))
          .format("count");
      stats_sums_
          .add("vio_init_landmark_pending",
               static_cast<double>(metric_result.pending_landmarks.size()))
          .format("count");
      if (config.vio_init_apriltag_enabled) {
        stats_sums_
            .add("vio_init_apriltag_accepted",
                 metric_result.apriltag.accepted ? 1.0 : 0.0)
            .format("bool");
        stats_sums_
            .add("vio_init_apriltag_observations",
                 static_cast<double>(metric_result.apriltag.observation_count))
            .format("count");
        stats_sums_
            .add("vio_init_apriltag_frames",
                 static_cast<double>(metric_result.apriltag.frame_count))
            .format("count");
        stats_sums_
            .add("vio_init_apriltag_primary_id",
                        metric_result.apriltag.primary_tag_id)
            .format("none");
        stats_sums_.add("vio_init_apriltag_scale", metric_result.apriltag.scale)
            .format("none");
        stats_sums_
            .add("vio_init_apriltag_scale_residual",
                        metric_result.apriltag.scale_residual)
            .format("none");
        stats_sums_
            .add("vio_init_apriltag_pose_residual",
                        metric_result.apriltag.pose_residual)
            .format("none");
      }

      result.accepted = true;
      result.static_bootstrap = false;
      result.metric_bootstrap = true;
      result.t_ns = metric_result.t_ns;
      result.T_w_i = metric_result.T_w_i;
      result.bg = metric_result.bg;
      result.ba = metric_result.ba;
      result.vel_w_i = metric_result.vel_w_i;
      result.accel_mean = -(metric_result.T_w_i.so3().inverse() * g);
      result.gyro_mean = metric_result.bg;
      result.imu_sample_count = metric_result.interval_count;
      pending_init_landmarks = metric_result.pending_landmarks;

      stats_sums_.add("vio_init_attempt_total_s", init_attempt_timer.elapsed())
          .format("s");
      if (config.vio_debug || config.vio_extended_logging) {
        std::cout << "Buffered VIO metric init accepted: t_ns "
                  << metric_result.t_ns << " selected_cam "
                  << init_reference_cam << " scale " << metric_result.scale
                  << " gravity_norm " << metric_result.gravity_norm
                  << " residual " << metric_result.residual << " condition "
                  << metric_result.condition << " vel_w_i "
                  << metric_result.vel_w_i.transpose() << " bg "
                  << metric_result.bg.transpose() << std::endl;
      }
      return result;
    }
  } else {
    init_visual_result = VisualRigInitResult();
    backend_active_cams = init_active_cams;
  }

  result.accepted = true;

  if (config.vio_debug || config.vio_extended_logging) {
    std::cout << "Buffered VIO init accepted: keyframes "
              << init_keyframe_buffer.size() << " active_cams "
              << quality.active_camera_count << " reference_cam "
              << init_reference_cam << " visual_landmarks "
              << init_visual_result.landmark_count << " visual_rmse_px "
              << init_visual_result.reprojection_rmse_px << std::endl;
  }

  const InitBootstrap static_bootstrap =
      computeStaticInitBootstrap(curr_frame->t_ns, fallback_bg, fallback_ba);
  result.imu_sample_count = static_bootstrap.imu_sample_count;
  result.accel_mean = static_bootstrap.accel_mean;
  result.gyro_mean = static_bootstrap.gyro_mean;
  result.accel_std = static_bootstrap.accel_std;
  result.gyro_std = static_bootstrap.gyro_std;
  result.static_bootstrap = static_bootstrap.static_bootstrap;
  if (result.static_bootstrap) {
    result.bg = static_bootstrap.bg;
    result.T_w_i = static_bootstrap.T_w_i;
  }

  stats_sums_.add("vio_init_attempt_total_s", init_attempt_timer.elapsed())
      .format("s");
  return result;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::setupInitialState(
    int64_t t_ns, const SE3& T_w_i, const Vec3& vel_w_i, const Vec3& bg,
    const Vec3& ba, size_t imu_init_count, const Vec3& accel_init,
    const Vec3& gyro_mean, bool static_bootstrap) {
  T_w_i_init = T_w_i;
  init_state_t_ns = t_ns;
  init_vel_w_i = vel_w_i;
  init_bg = bg;
  init_ba = ba;

  last_state_t_ns = t_ns;
  apriltag_localmap_corners.clear();
  apriltag_localmap_tag_poses.clear();
  apriltag_localmap_observations.clear();
  apriltag_localmap_pose_last_log_t_ns = 0;
  mapper_feature_frames.clear();
  feature_track_descriptors.clear();
  feature_descriptor_keyframes.clear();
  feature_localmap_points.clear();
  feature_localmap_observations.clear();
  next_feature_localmap_point_id = 0;
  pending_mapper_track_exports.clear();
  next_vio_mapper_export_id = 0;

  imu_meas[t_ns] = IntegratedImuMeasurement<Scalar>(t_ns, bg, ba);
  frame_states[t_ns] =
      PoseVelBiasStateWithLin<Scalar>(t_ns, T_w_i_init, vel_w_i, bg, ba, true);

  marg_data.order.abs_order_map[t_ns] = std::make_pair(0, POSE_VEL_BIAS_SIZE);
  marg_data.order.total_size = POSE_VEL_BIAS_SIZE;
  marg_data.order.items = 1;
  mapper_export_marg_data = marg_data;
  nullspace_marg_data.order = marg_data.order;

  std::cout << "Setting up filter: t_ns " << last_state_t_ns << std::endl;
  std::cout << "IMU init samples " << imu_init_count << " accel_init "
            << accel_init.transpose() << " gyro_mean " << gyro_mean.transpose()
            << " static_bootstrap " << static_bootstrap << std::endl;
  std::cout << "T_w_i\n" << T_w_i_init.matrix() << std::endl;
  std::cout << "vel_w_i " << vel_w_i.transpose() << " bg " << bg.transpose()
            << " ba " << ba.transpose() << std::endl;

  stats_sums_.add("vio_init_static_bootstrap", static_bootstrap ? 1.0 : 0.0)
      .format("bool");
  stats_sums_.add("vio_init_bg_norm", static_cast<double>(bg.norm()))
      .format("none");
  stats_sums_.add("vio_init_ba_norm", static_cast<double>(ba.norm()))
      .format("none");
  stats_sums_.add("vio_init_accel_norm", static_cast<double>(accel_init.norm()))
      .format("none");
  stats_sums_.add("vio_init_gyro_norm", static_cast<double>(gyro_mean.norm()))
      .format("none");

  if (config.vio_debug || config.vio_extended_logging) {
    logMargNullspace();
  }

  initialized = true;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::setupInitialWindowState(
    const InitMetricResult& metric_result, size_t imu_init_count,
    const Vec3& accel_init, const Vec3& gyro_mean) {
  if (!metric_result.accepted || metric_result.backend_keyframe_t_ns.empty()) {
    return false;
  }

  T_w_i_init = metric_result.T_w_i;
  init_state_t_ns = metric_result.t_ns;
  init_vel_w_i = metric_result.vel_w_i;
  init_bg = metric_result.bg;
  init_ba = metric_result.ba;

  frame_states.clear();
  frame_poses.clear();
  imu_meas.clear();
  prev_opt_flow_res.clear();
  mapper_feature_frames.clear();
  feature_track_descriptors.clear();
  feature_descriptor_keyframes.clear();
  feature_localmap_points.clear();
  feature_localmap_observations.clear();
  next_feature_localmap_point_id = 0;
  pending_mapper_track_exports.clear();
  next_vio_mapper_export_id = 0;
  kf_ids.clear();
  num_points_kf.clear();
  pending_init_landmarks.clear();
  apriltag_localmap_observations.clear();
  apriltag_localmap_pose_last_log_t_ns = 0;

  for (size_t i = 0; i < metric_result.backend_keyframe_t_ns.size(); i++) {
    const int64_t t_ns = metric_result.backend_keyframe_t_ns[i];
    const auto pose_it = metric_result.T_w_i_by_t_ns.find(t_ns);
    const auto vel_it = metric_result.vel_w_i_by_t_ns.find(t_ns);
    if (pose_it == metric_result.T_w_i_by_t_ns.end() ||
        vel_it == metric_result.vel_w_i_by_t_ns.end()) {
      return false;
    }

    frame_states[t_ns] = PoseVelBiasStateWithLin<Scalar>(
        t_ns, pose_it->second, vel_it->second, metric_result.bg,
        metric_result.ba, i == 0);
    kf_ids.emplace(t_ns);
    num_points_kf[t_ns] = 1;

    for (const auto& frame : init_keyframe_buffer) {
      if (!frame || frame->t_ns != t_ns) continue;
      OpticalFlowResult::Ptr active_frame(new OpticalFlowResult(*frame));
      if (config.optical_flow_rig_mode == "no_overlap_multicam") {
        for (size_t cam_id = 0; cam_id < active_frame->observations.size();
             cam_id++) {
          if (cam_id < backend_active_cams.size() &&
              !backend_active_cams[cam_id]) {
            active_frame->observations[cam_id].clear();
            if (cam_id < active_frame->pyramid_levels.size()) {
              active_frame->pyramid_levels[cam_id].clear();
            }
          }
        }
      }
      prev_opt_flow_res[t_ns] = active_frame;
      break;
    }

    if (i > 0) {
      IntegratedImuMeasurement<Scalar> meas;
      const int64_t start_t_ns = metric_result.backend_keyframe_t_ns[i - 1];
      if (!integrateInitImuInterval(start_t_ns, t_ns, metric_result.bg,
                                    metric_result.ba, meas)) {
        return false;
      }
      imu_meas[start_t_ns] = meas;
    }
  }

  for (int64_t t_ns : metric_result.backend_keyframe_t_ns) {
    if (prev_opt_flow_res.count(t_ns) == 0) return false;
  }

  last_state_t_ns = metric_result.backend_keyframe_t_ns.back();

  buildApriltagLocalMap(metric_result.apriltag);
  for (const auto& kv : prev_opt_flow_res) {
    appendApriltagLocalMapObservations(kv.second);
    if (config.vio_mapper_feature_output_enabled ||
        config.vio_feature_localmap_enabled) {
      ensureMapperFeatureFrame(kv.second, config.vio_feature_localmap_enabled);
    }
  }

  marg_data.order.abs_order_map.clear();
  marg_data.order.total_size = 0;
  marg_data.order.items = 0;
  const int64_t prior_t_ns = metric_result.backend_keyframe_t_ns.front();
  marg_data.order.abs_order_map[prior_t_ns] =
      std::make_pair(0, POSE_VEL_BIAS_SIZE);
  marg_data.order.total_size = POSE_VEL_BIAS_SIZE;
  marg_data.order.items = 1;
  mapper_export_marg_data = marg_data;
  nullspace_marg_data.order = marg_data.order;

  take_kf = false;
  frames_after_kf = 0;

  std::cout << "Setting up metric init window: keyframes "
            << metric_result.backend_keyframe_t_ns.size() << " t_ns "
            << last_state_t_ns << std::endl;
  std::cout << "IMU init intervals " << metric_result.interval_count
            << " imu_init_count " << imu_init_count << " accel_init "
            << accel_init.transpose() << " gyro_mean " << gyro_mean.transpose()
            << std::endl;
  std::cout << "T_w_i\n" << T_w_i_init.matrix() << std::endl;
  std::cout << "vel_w_i " << init_vel_w_i.transpose() << " bg "
            << init_bg.transpose() << " ba " << init_ba.transpose()
            << std::endl;

  stats_sums_
      .add("vio_init_backend_keyframes",
                  static_cast<double>(metric_result.backend_keyframe_t_ns.size()))
      .format("count");
  stats_sums_.add("vio_init_static_bootstrap", 0.0).format("bool");
  stats_sums_.add("vio_init_bg_norm", static_cast<double>(init_bg.norm()))
      .format("none");
  stats_sums_.add("vio_init_ba_norm", static_cast<double>(init_ba.norm()))
      .format("none");
  stats_sums_.add("vio_init_accel_norm", static_cast<double>(accel_init.norm()))
      .format("none");
  stats_sums_.add("vio_init_gyro_norm", static_cast<double>(gyro_mean.norm()))
      .format("none");

  if (config.vio_init_landmark_injection) {
    const size_t injected = injectInitWindowLandmarks(metric_result);
    stats_sums_
        .add("vio_init_landmarks_injected", static_cast<double>(injected))
        .format("count");
  }

  runOrbStyleInitialFullBa();

  initialized = true;
  return true;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::isBackendCompatibleLandmarkHost(
    int64_t host_t_ns) const {
  if (kf_ids.count(host_t_ns) == 0 || prev_opt_flow_res.count(host_t_ns) == 0) {
    return false;
  }

  const auto order_it = marg_data.order.abs_order_map.find(host_t_ns);
  if (order_it == marg_data.order.abs_order_map.end()) return true;

  if (order_it->second.second == POSE_SIZE) {
    const auto pose_it = frame_poses.find(host_t_ns);
    return pose_it != frame_poses.end() && pose_it->second.isLinearized();
  }
  if (order_it->second.second == POSE_VEL_BIAS_SIZE) {
    const auto state_it = frame_states.find(host_t_ns);
    return state_it != frame_states.end() && state_it->second.isLinearized();
  }
  return false;
}

template <class Scalar_>
size_t SqrtKeypointVioEstimator<Scalar_>::injectInitWindowLandmarks(
    const InitMetricResult& metric_result) {
  if (!config.vio_init_landmark_injection || !metric_result.accepted ||
      metric_result.backend_keyframe_t_ns.empty()) {
    return 0;
  }

  std::set<int64_t> backend_kfs(metric_result.backend_keyframe_t_ns.begin(),
                                metric_result.backend_keyframe_t_ns.end());
  std::vector<InitLandmarkCandidate> candidates =
      init_visual_result.landmark_candidates;
  std::sort(candidates.begin(), candidates.end(),
            [](const InitLandmarkCandidate& a, const InitLandmarkCandidate& b) {
              if (a.reprojection_rmse_px == b.reprojection_rmse_px) {
                return a.observation_count > b.observation_count;
              }
              return a.reprojection_rmse_px < b.reprojection_rmse_px;
            });

  const size_t max_landmarks =
      static_cast<size_t>(std::max(0, config.vio_init_landmark_injection_max));
  const size_t min_obs = static_cast<size_t>(
      std::max(2, config.vio_init_landmark_injection_min_obs));

  size_t injected = 0;
  size_t skipped_bad_depth = 0;
  size_t skipped_host = 0;
  size_t skipped_low_obs = 0;

  const Sophus::SO3<Scalar> R_align(Eigen::Quaternion<Scalar>::FromTwoVectors(
                                        metric_result.gravity_visual_w, g)
          .normalized()
          .toRotationMatrix());

  for (const InitLandmarkCandidate& candidate : candidates) {
    if (injected >= max_landmarks) break;
    if (lmdb.landmarkExists(candidate.lm_id)) continue;

    std::vector<TimeCamId> obs_tcid;
    obs_tcid.reserve(candidate.observations.size());
    for (const TimeCamId& tcid : candidate.observations) {
      if (backend_kfs.count(tcid.frame_id) == 0) continue;
      const auto frame_it = prev_opt_flow_res.find(tcid.frame_id);
      if (frame_it == prev_opt_flow_res.end() || !frame_it->second) continue;
      if (tcid.cam_id >= frame_it->second->observations.size()) continue;
      if (frame_it->second->observations[tcid.cam_id].count(candidate.lm_id) ==
          0) {
        continue;
      }
      obs_tcid.emplace_back(tcid);
    }

    if (obs_tcid.size() < min_obs) {
      skipped_low_obs++;
      continue;
    }

    const Vec4 p_w_metric = [&]() {
      Vec4 p;
      p.template head<3>() =
          R_align *
          (Scalar(metric_result.scale) *
           candidate.p_w_visual.template head<3>() / candidate.p_w_visual[3]);
      p[3] = Scalar(1);
      return p;
    }();

    bool found_host = false;
    TimeCamId host_tcid;
    Vec4 host_point = Vec4::Zero();
    for (auto it = obs_tcid.rbegin(); it != obs_tcid.rend(); ++it) {
      if (!isBackendCompatibleLandmarkHost(it->frame_id)) {
        continue;
      }
      if (metric_result.T_w_i_by_t_ns.count(it->frame_id) == 0 ||
          it->cam_id >= calib.T_i_c.size()) {
        continue;
      }
      const SE3 T_w_c = metric_result.T_w_i_by_t_ns.at(it->frame_id) *
                        calib.T_i_c[it->cam_id];
      host_point = T_w_c.inverse().matrix() * p_w_metric;
      const Scalar dist = host_point.template head<3>().norm();
      if (!host_point.array().isFinite().all() ||
          host_point.z() <= Scalar(1e-6) || dist <= Scalar(1e-6)) {
        skipped_bad_depth++;
        continue;
      }
      const Scalar inv_dist = Scalar(1) / dist;
      if (inv_dist <= Scalar(0) ||
          inv_dist > Scalar(config.vio_init_landmark_injection_max_inv_dist)) {
        skipped_bad_depth++;
        continue;
      }
      host_point.template head<3>() /= dist;
      host_point[3] = inv_dist;
      host_tcid = *it;
      found_host = true;
      break;
    }

    if (!found_host) {
      skipped_host++;
      continue;
    }

    Keypoint<Scalar> kpt_pos;
    kpt_pos.host_kf_id = host_tcid;
    kpt_pos.direction = StereographicParam<Scalar>::project(host_point);
    kpt_pos.inv_dist = host_point[3];
    lmdb.addLandmark(candidate.lm_id, kpt_pos);

    size_t added_obs = 0;
    for (const TimeCamId& tcid : obs_tcid) {
      const auto frame_it = prev_opt_flow_res.find(tcid.frame_id);
      if (frame_it == prev_opt_flow_res.end() || !frame_it->second ||
          tcid.cam_id >= frame_it->second->observations.size()) {
        continue;
      }
      const auto obs_it =
          frame_it->second->observations[tcid.cam_id].find(candidate.lm_id);
      if (obs_it == frame_it->second->observations[tcid.cam_id].end()) continue;

      KeypointObservation<Scalar> kobs;
      kobs.kpt_id = candidate.lm_id;
      kobs.pos = obs_it->second.translation().template cast<Scalar>();
      lmdb.addObservation(tcid, kobs);
      added_obs++;
    }

    if (added_obs < min_obs) {
      lmdb.removeLandmark(candidate.lm_id);
      skipped_low_obs++;
      continue;
    }

    num_points_kf[host_tcid.frame_id]++;
    injected++;
  }

  stats_sums_
      .add("vio_init_landmarks_skipped_bad_depth",
                  static_cast<double>(skipped_bad_depth))
      .format("count");
  stats_sums_
      .add("vio_init_landmarks_skipped_host_not_backfilled",
                  static_cast<double>(skipped_host))
      .format("count");
  stats_sums_
      .add("vio_init_landmarks_skipped_low_obs",
                  static_cast<double>(skipped_low_obs))
      .format("count");

  return injected;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::initialize(
    int64_t t_ns, const Sophus::SE3d& T_w_i, const Eigen::Vector3d& vel_w_i,
    const Eigen::Vector3d& bg, const Eigen::Vector3d& ba) {
  setupInitialState(t_ns, T_w_i.cast<Scalar>(), vel_w_i.cast<Scalar>(),
                    bg.cast<Scalar>(), ba.cast<Scalar>(), 0, Vec3::Zero(),
                    Vec3::Zero(), false);

  initialize(bg, ba);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::initialize(const Eigen::Vector3d& bg_,
                                                   const Eigen::Vector3d& ba_) {
  Vec3 bg_init = bg_.cast<Scalar>();
  Vec3 ba_init = ba_.cast<Scalar>();

  auto proc_func = [&, bg = bg_init, ba = ba_init] {
    OpticalFlowResult::Ptr prev_frame, curr_frame;
    typename IntegratedImuMeasurement<Scalar>::Ptr meas;

    const Vec3 accel_cov =
        calib.dicrete_time_accel_noise_std().array().square();
    const Vec3 gyro_cov = calib.dicrete_time_gyro_noise_std().array().square();

    typename ImuData<Scalar>::Ptr data = popFromImuDataQueue();
    BASALT_ASSERT_MSG(data, "first IMU measurment is nullptr");

    data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
    data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);

    while (true) {
      vision_data_queue.pop(curr_frame);

      if (config.vio_enforce_realtime) {
        // drop current frame if another frame is already in the queue.
        while (!vision_data_queue.empty()) vision_data_queue.pop(curr_frame);
      }

      if (!curr_frame.get()) {
        break;
      }

      // Correct camera time offset
      // curr_frame->t_ns += calib.cam_time_offset_ns;

      if (!initialized) {
        std::vector<typename ImuData<Scalar>::Ptr> init_imu_samples;
        while (data && data->t_ns < curr_frame->t_ns) {
          init_imu_samples.emplace_back(data);
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
          // std::cout << "Skipping IMU data.." << std::endl;
        }
        if (!data) break;

        appendInitImuSamples(init_imu_samples);
        appendInitFrame(curr_frame);

        Vec3 vel_w_i_init;
        vel_w_i_init.setZero();

        Vec3 accel_init = data->accel;
        Vec3 gyro_mean = data->gyro;
        Vec3 bg_for_init = bg;
        Vec3 ba_for_init = ba;
        bool static_bootstrap = false;
        bool metric_bootstrap = false;
        int64_t bootstrap_t_ns = curr_frame->t_ns;
        SE3 bootstrap_T_w_i;
        size_t imu_init_count = 1;

        if (useBufferedInit()) {
          const InitBootstrap bootstrap =
              computeInitBootstrap(curr_frame, bg, ba);
          if (!bootstrap.accepted) {
            prev_frame.reset();
            meas.reset();
            continue;
          }

          static_bootstrap = bootstrap.static_bootstrap;
          metric_bootstrap = bootstrap.metric_bootstrap;
          bootstrap_t_ns =
              bootstrap.metric_bootstrap ? bootstrap.t_ns : curr_frame->t_ns;
          bootstrap_T_w_i = bootstrap.T_w_i;
          bg_for_init = bootstrap.bg;
          ba_for_init = bootstrap.ba;
          vel_w_i_init = bootstrap.vel_w_i;

          if (metric_bootstrap) {
            accel_init = bootstrap.accel_mean;
            gyro_mean = bootstrap.gyro_mean;
            imu_init_count = bootstrap.imu_sample_count;
          } else if (static_bootstrap) {
            accel_init = bootstrap.accel_mean;
            gyro_mean = bootstrap.gyro_mean;
            imu_init_count = bootstrap.imu_sample_count;
          } else if (!computeInitImuMean(config.vio_init_imu_avg_window_s,
                                         curr_frame->t_ns, accel_init,
                                         gyro_mean, imu_init_count)) {
            if (config.vio_debug || config.vio_extended_logging) {
              std::cout << "Buffered VIO init waiting: bad_imu_init"
                        << std::endl;
            }
            prev_frame.reset();
            meas.reset();
            continue;
          }
        } else if (config.vio_init_imu_avg_window_s > 0.0 &&
                   !init_imu_samples.empty()) {
          const int64_t window_ns =
              static_cast<int64_t>(config.vio_init_imu_avg_window_s * 1e9);
          const int64_t min_t_ns = curr_frame->t_ns - window_ns;

          accel_init.setZero();
          gyro_mean.setZero();
          imu_init_count = 0;
          for (const auto& sample : init_imu_samples) {
            if (sample->t_ns < min_t_ns) continue;
            accel_init += sample->accel;
            gyro_mean += sample->gyro;
            imu_init_count++;
          }

          if (imu_init_count > 0) {
            accel_init /= Scalar(imu_init_count);
            gyro_mean /= Scalar(imu_init_count);
          } else {
            accel_init = data->accel;
            gyro_mean = data->gyro;
            imu_init_count = 1;
          }
        }

        SE3 T_w_i_init_local;
        if (metric_bootstrap) {
          T_w_i_init_local = bootstrap_T_w_i;
        } else {
          T_w_i_init_local.setQuaternion(
              Eigen::Quaternion<Scalar>::FromTwoVectors(accel_init,
                                                        Vec3::UnitZ()));
        }

        if (metric_bootstrap) {
          if (!setupInitialWindowState(init_metric_result, imu_init_count,
                                       accel_init, gyro_mean)) {
            prev_frame.reset();
            meas.reset();
            continue;
          }
        } else {
          setupInitialState(bootstrap_t_ns, T_w_i_init_local, vel_w_i_init,
                            bg_for_init, ba_for_init, imu_init_count,
                            accel_init, gyro_mean, static_bootstrap);
        }
      }

      if (prev_frame) {
        // preintegrate measurements

        auto last_state = frame_states.at(last_state_t_ns);

        meas.reset(new IntegratedImuMeasurement<Scalar>(
            prev_frame->t_ns, last_state.getState().bias_gyro,
            last_state.getState().bias_accel));

        BASALT_ASSERT_MSG(prev_frame->t_ns < curr_frame->t_ns,
                          "duplicate frame timestamps?! zero time delta leads "
                          "to invalid IMU integration.");

        while (data->t_ns <= prev_frame->t_ns) {
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
        }

        while (data->t_ns <= curr_frame->t_ns) {
          meas->integrate(*data, accel_cov, gyro_cov);
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
        }

        if (meas->get_start_t_ns() + meas->get_dt_ns() < curr_frame->t_ns) {
          if (!data.get()) break;
          int64_t tmp = data->t_ns;
          data->t_ns = curr_frame->t_ns;
          meas->integrate(*data, accel_cov, gyro_cov);
          data->t_ns = tmp;
        }
      }

      measure(curr_frame, meas);
      prev_frame = curr_frame;
    }

    for (const auto& kv : frame_poses) {
      queueFinalizedPose(kv.first, kv.second.getPose());
    }
    for (const auto& kv : frame_states) {
      queueFinalizedPose(kv.first, kv.second.getState().T_w_i);
    }
    publishAllFinalizedPoses();

    if (out_vis_queue) out_vis_queue->push(nullptr);
    if (out_marg_queue) out_marg_queue->push(nullptr);
    if (out_state_queue) out_state_queue->push(nullptr);
    if (out_finalized_pose_queue) out_finalized_pose_queue->push(nullptr);

    finished = true;

    std::cout << "Finished VIOFilter " << std::endl;
  };

  processing_thread.reset(new std::thread(proc_func));
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::addIMUToQueue(
    const ImuData<double>::Ptr& data) {
  imu_data_queue.emplace(data);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::addVisionToQueue(
    const OpticalFlowResult::Ptr& data) {
  vision_data_queue.push(data);
}

template <class Scalar_>
typename ImuData<Scalar_>::Ptr
SqrtKeypointVioEstimator<Scalar_>::popFromImuDataQueue() {
  ImuData<double>::Ptr data;
  imu_data_queue.pop(data);

  if constexpr (std::is_same_v<Scalar, double>) {
    return data;
  } else {
    typename ImuData<Scalar>::Ptr data2;
    if (data) {
      data2.reset(new ImuData<Scalar>);
      *data2 = data->cast<Scalar>();
    }
    return data2;
  }
}

template <class Scalar_>
size_t SqrtKeypointVioEstimator<Scalar_>::injectPendingInitLandmarks(
    const OpticalFlowResult::Ptr& active_opt_flow_meas) {
  if (!active_opt_flow_meas || pending_init_landmarks.empty() ||
      !config.vio_init_landmark_injection) {
    return 0;
  }
  if (active_opt_flow_meas->t_ns < init_state_t_ns) {
    pending_init_landmarks.clear();
    return 0;
  }
  // Do not add host-only landmarks on the initialization frame. Wait until a
  // later frame observes the same track so the landmark starts with a real
  // target residual.
  if (active_opt_flow_meas->t_ns == init_state_t_ns) return 0;

  if (!isBackendCompatibleLandmarkHost(init_state_t_ns)) {
    return 0;
  }

  const auto host_frame_it = prev_opt_flow_res.find(init_state_t_ns);
  if (host_frame_it == prev_opt_flow_res.end() || !host_frame_it->second) {
    return 0;
  }

  size_t injected = 0;
  std::vector<KeypointId> consumed;
  consumed.reserve(pending_init_landmarks.size());

  for (const auto& kv : pending_init_landmarks) {
    const KeypointId lm_id = kv.first;
    const PendingInitLandmark& pending = kv.second;
    if (lmdb.landmarkExists(lm_id)) {
      consumed.emplace_back(lm_id);
      continue;
    }
    if (pending.cam_id >= active_opt_flow_meas->observations.size() ||
        pending.cam_id >= host_frame_it->second->observations.size() ||
        pending.cam_id >= calib.intrinsics.size()) {
      continue;
    }
    if (pending.inv_dist <= Scalar(0) ||
        pending.inv_dist >
            Scalar(config.vio_init_landmark_injection_max_inv_dist)) {
      consumed.emplace_back(lm_id);
      continue;
    }
    if (config.optical_flow_rig_mode == "no_overlap_multicam" &&
        pending.cam_id < backend_active_cams.size() &&
        !backend_active_cams[pending.cam_id]) {
      continue;
    }

    const auto host_obs_it =
        host_frame_it->second->observations[pending.cam_id].find(lm_id);
    const auto target_obs_it =
        active_opt_flow_meas->observations[pending.cam_id].find(lm_id);
    if (host_obs_it ==
            host_frame_it->second->observations[pending.cam_id].end() ||
        target_obs_it ==
            active_opt_flow_meas->observations[pending.cam_id].end()) {
      continue;
    }

    const Vec2 host_pos =
        host_obs_it->second.translation().template cast<Scalar>();
    Vec4 bearing;
    if (!calib.intrinsics[pending.cam_id].unproject(host_pos, bearing))
      continue;
    if (!bearing.template head<3>().array().isFinite().all() ||
        bearing.template head<3>().norm() <= Scalar(1e-6)) {
      continue;
    }

    Vec4 host_point;
    host_point.template head<3>() = bearing.template head<3>().normalized();
    host_point[3] = pending.inv_dist;

    const TimeCamId host_tcid(init_state_t_ns, pending.cam_id);
    Keypoint<Scalar> kpt_pos;
    kpt_pos.host_kf_id = host_tcid;
    kpt_pos.direction = StereographicParam<Scalar>::project(host_point);
    kpt_pos.inv_dist = pending.inv_dist;
    lmdb.addLandmark(lm_id, kpt_pos);

    KeypointObservation<Scalar> host_obs;
    host_obs.kpt_id = lm_id;
    host_obs.pos = host_pos;
    lmdb.addObservation(host_tcid, host_obs);

    injected++;
    consumed.emplace_back(lm_id);
  }

  for (KeypointId lm_id : consumed) pending_init_landmarks.erase(lm_id);
  if (pending_init_landmarks.empty()) pending_init_landmarks.clear();

  return injected;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::measure(
    const OpticalFlowResult::Ptr& opt_flow_meas,
    const typename IntegratedImuMeasurement<Scalar>::Ptr& meas) {
  stats_sums_.add("frame_id", opt_flow_meas->t_ns).format("none");
  Timer t_total;
  visual_guard_reference_valid = false;

  if (meas.get()) {
    BASALT_ASSERT(frame_states[last_state_t_ns].getState().t_ns ==
                  meas->get_start_t_ns());
    BASALT_ASSERT(opt_flow_meas->t_ns ==
                  meas->get_dt_ns() + meas->get_start_t_ns());
    BASALT_ASSERT(meas->get_dt_ns() > 0);

    PoseVelBiasState<Scalar> next_state =
        frame_states.at(last_state_t_ns).getState();

    meas->predictState(frame_states.at(last_state_t_ns).getState(), g,
                       next_state);

    last_state_t_ns = opt_flow_meas->t_ns;
    next_state.t_ns = opt_flow_meas->t_ns;

    frame_states[last_state_t_ns] = PoseVelBiasStateWithLin<Scalar>(next_state);
    visual_guard_reference_state = next_state;
    visual_guard_reference_valid = config.vio_visual_update_guard_enabled;

    imu_meas[meas->get_start_t_ns()] = *meas;
  }

  const bool no_overlap_multicam =
      config.optical_flow_rig_mode == "no_overlap_multicam";
  const size_t current_measure_frame = measure_frame_counter++;
  const int configured_reference_cam =
      config.vio_no_overlap_reference_cam >= 0 &&
              config.vio_no_overlap_reference_cam <
                  static_cast<int>(opt_flow_meas->observations.size())
          ? config.vio_no_overlap_reference_cam
          : 0;
  const int reference_cam =
      useBufferedInit() && init_reference_cam >= 0 &&
              init_reference_cam <
                  static_cast<int>(opt_flow_meas->observations.size())
          ? init_reference_cam
          : configured_reference_cam;
  const bool delay_secondary =
      no_overlap_multicam && config.vio_no_overlap_secondary_start_frame > 0 &&
      current_measure_frame <
          static_cast<size_t>(config.vio_no_overlap_secondary_start_frame);

  OpticalFlowResult::Ptr active_opt_flow_meas(
      new OpticalFlowResult(*opt_flow_meas));

  const size_t init_landmarks_injected =
      injectPendingInitLandmarks(active_opt_flow_meas);
  stats_sums_
      .add("vio_init_landmarks_injected",
           static_cast<double>(init_landmarks_injected))
      .format("count");
  if (init_landmarks_injected > 0) take_kf = true;

  // Make new residual for existing keypoints.
  int connected_for_kf = 0;
  std::map<int64_t, int> num_points_connected;
  std::unordered_set<int> unconnected_obs;
  std::vector<int> raw_by_cam(opt_flow_meas->observations.size(), 0);
  std::vector<int> active_by_cam(opt_flow_meas->observations.size(), 0);
  std::vector<int> backend_active_by_cam(opt_flow_meas->observations.size(), 0);
  std::vector<int> connected_by_cam(opt_flow_meas->observations.size(), 0);
  std::vector<int> unconnected_by_cam(opt_flow_meas->observations.size(), 0);
  std::vector<int> reprojection_checked_by_cam(
      opt_flow_meas->observations.size(), 0);
  std::vector<int> reprojection_rejected_by_cam(
      opt_flow_meas->observations.size(), 0);
  std::vector<std::vector<double>> predicted_reprojection_errors_by_cam(
      opt_flow_meas->observations.size());

  const size_t secondary_reenable_frame =
      config.vio_no_overlap_secondary_start_frame > 0
          ? static_cast<size_t>(config.vio_no_overlap_secondary_start_frame)
          : 0;
  const bool reenable_secondary_after_start =
      no_overlap_multicam && useBufferedInit() &&
      config.vio_no_overlap_reenable_secondary_after_start_frame &&
      current_measure_frame >= secondary_reenable_frame;

  if (backend_active_cams.size() != opt_flow_meas->observations.size()) {
    backend_active_cams = init_active_cams;
    backend_active_cams.resize(opt_flow_meas->observations.size(), 0);
  }
  if (camera_reliable_streak.size() != opt_flow_meas->observations.size()) {
    camera_reliable_streak.assign(opt_flow_meas->observations.size(), 0);
    camera_unreliable_streak.assign(opt_flow_meas->observations.size(), 0);
    camera_reliability.assign(opt_flow_meas->observations.size(), 0.0);
  }

  std::vector<int> consistency_inliers_by_cam(
      opt_flow_meas->observations.size(), 0);
  std::vector<double> coverage_by_cam(opt_flow_meas->observations.size(), 0.0);
  std::vector<char> frame_reliable_by_cam(opt_flow_meas->observations.size(),
                                          0);

  const auto observation_coverage = [&](size_t cam_id,
                                        const auto& observations) {
    if (observations.empty() || cam_id >= calib.resolution.size()) return 0.0;
    constexpr int kGridSize = 4;
    std::set<int> occupied;
    const double width = std::max(1, calib.resolution[cam_id].x());
    const double height = std::max(1, calib.resolution[cam_id].y());
    for (const auto& observation : observations) {
      const auto pixel = observation.second.translation();
      const int x = std::clamp(static_cast<int>(kGridSize * pixel.x() / width),
                               0, kGridSize - 1);
      const int y = std::clamp(static_cast<int>(kGridSize * pixel.y() / height),
                               0, kGridSize - 1);
      occupied.insert(y * kGridSize + x);
    }
    return static_cast<double>(occupied.size()) /
           static_cast<double>(kGridSize * kGridSize);
  };

  for (size_t i = 0; i < active_opt_flow_meas->observations.size(); i++) {
    raw_by_cam[i] = static_cast<int>(opt_flow_meas->observations[i].size());
    const double raw_coverage =
        observation_coverage(i, opt_flow_meas->observations[i]);
    const bool scheduled =
        !delay_secondary || static_cast<int>(i) == reference_cam;

    bool cam_active = scheduled;
    if (no_overlap_multicam && useBufferedInit()) {
      cam_active =
          scheduled && i < backend_active_cams.size() && backend_active_cams[i];
      if (!cam_active && scheduled && reenable_secondary_after_start) {
        const bool frontend_reliable =
            raw_by_cam[i] >= config.vio_camera_reliability_min_inliers &&
            raw_coverage >= config.vio_camera_reliability_min_coverage;
        camera_reliable_streak[i] =
            frontend_reliable ? camera_reliable_streak[i] + 1 : 0;
        if (camera_reliable_streak[i] >=
            config.vio_camera_reliability_enable_frames) {
          backend_active_cams[i] = 1;
          camera_unreliable_streak[i] = 0;
          cam_active = true;
          std::cout << "VIO camera " << i
                    << " entered backend after runtime reliability check"
                    << std::endl;
        }
      }
    }

    backend_active_by_cam[i] = cam_active ? 1 : 0;
    if (!cam_active) {
      active_opt_flow_meas->observations[i].clear();
      if (i < active_opt_flow_meas->pyramid_levels.size()) {
        active_opt_flow_meas->pyramid_levels[i].clear();
      }
      continue;
    }

    const TimeCamId tcid_target(active_opt_flow_meas->t_ns, i);
    std::vector<KeypointId> rejected_observations;
    for (const auto& kv_obs : active_opt_flow_meas->observations[i]) {
      const KeypointId kpt_id = kv_obs.first;
      if (!lmdb.landmarkExists(kpt_id)) continue;

      const TimeCamId& tcid_host = lmdb.getLandmark(kpt_id).host_kf_id;
      if (tcid_host == tcid_target) continue;

      KeypointObservation<Scalar> kobs;
      kobs.kpt_id = kpt_id;
      kobs.pos = kv_obs.second.translation().template cast<Scalar>();
      const Keypoint<Scalar>& landmark = lmdb.getLandmark(kpt_id);
      const PoseStateWithLin host_state =
          getPoseStateWithLin(tcid_host.frame_id);
      const PoseStateWithLin target_state =
          getPoseStateWithLin(tcid_target.frame_id);
      const SE3 T_t_h = computeRelPose<Scalar>(
          host_state.getPose(), calib.T_i_c[tcid_host.cam_id],
          target_state.getPose(), calib.T_i_c[tcid_target.cam_id]);
      Vec2 residual;
      bool projection_valid = false;
      std::visit(
          [&](const auto& camera) {
            projection_valid = linearizePoint(kobs.pos, landmark,
                                              T_t_h.matrix(), camera, residual);
          },
          calib.intrinsics[tcid_target.cam_id].variant);

      ++reprojection_checked_by_cam[i];
      const double error_px = projection_valid
                                  ? static_cast<double>(residual.norm())
                                  : std::numeric_limits<double>::infinity();
      if (projection_valid) {
        predicted_reprojection_errors_by_cam[i].emplace_back(error_px);
      }

      bool consistent = projection_valid;
      double instantaneous_static_probability = 0.0;
      if (projection_valid) {
        const double normalized_squared_error =
            residual.squaredNorm() / (config.vio_imu_consistency_std_px *
             config.vio_imu_consistency_std_px);
        instantaneous_static_probability =
            std::exp(-0.5 * std::min(50.0, normalized_squared_error));
        if (config.vio_imu_consistency_enabled &&
            normalized_squared_error > config.vio_imu_consistency_chi2_thresh) {
          consistent = false;
        }
        if (config.vio_reprojection_outlier_threshold_px > 0.0 &&
            error_px > config.vio_reprojection_outlier_threshold_px) {
          consistent = false;
        }
      }

      auto probability_result =
          track_static_probability.emplace(kpt_id, Scalar(1));
      auto probability_it = probability_result.first;
      if (config.vio_imu_consistency_enabled) {
        probability_it->second =
            Scalar(config.vio_track_static_ema) * probability_it->second +
            Scalar(1.0 - config.vio_track_static_ema) *
                Scalar(instantaneous_static_probability);
        lmdb.getLandmark(kpt_id).static_weight = probability_it->second;
        if (probability_it->second <
            Scalar(config.vio_track_min_static_weight)) {
          consistent = false;
        }
      }

      if (consistent) {
        ++consistency_inliers_by_cam[i];
      } else {
        ++reprojection_rejected_by_cam[i];
        rejected_observations.emplace_back(kpt_id);
      }
    }

    for (const KeypointId kpt_id : rejected_observations) {
      active_opt_flow_meas->observations[i].erase(kpt_id);
      if (i < active_opt_flow_meas->pyramid_levels.size()) {
        active_opt_flow_meas->pyramid_levels[i].erase(kpt_id);
      }
    }

    coverage_by_cam[i] =
        observation_coverage(i, active_opt_flow_meas->observations[i]);
    const int checked = reprojection_checked_by_cam[i];
    const int inliers = consistency_inliers_by_cam[i];
    const double inlier_ratio =
        checked > 0 ? static_cast<double>(inliers) / checked : 1.0;
    const bool enough_backend_evidence =
        checked >= config.vio_camera_reliability_min_inliers;
    const bool reliable =
        enough_backend_evidence
            ? inliers >= config.vio_camera_reliability_min_inliers &&
                  inlier_ratio >=
                      config.vio_camera_reliability_min_inlier_ratio &&
                  coverage_by_cam[i] >=
                      config.vio_camera_reliability_min_coverage
            : raw_by_cam[i] >= config.vio_camera_reliability_min_inliers &&
                  raw_coverage >= config.vio_camera_reliability_min_coverage;
    camera_reliability[i] =
        std::clamp(inlier_ratio * std::sqrt(coverage_by_cam[i]), 0.0, 1.0);
    frame_reliable_by_cam[i] = reliable ? 1 : 0;

    if (reliable) {
      camera_reliable_streak[i]++;
      camera_unreliable_streak[i] = 0;
    } else {
      camera_reliable_streak[i] = 0;
      camera_unreliable_streak[i]++;
      if (config.vio_imu_consistency_enabled &&
          reenable_secondary_after_start && no_overlap_multicam &&
          useBufferedInit() &&
          camera_unreliable_streak[i] >=
              config.vio_camera_reliability_disable_frames) {
        backend_active_cams[i] = 0;
        backend_active_by_cam[i] = 0;
        active_opt_flow_meas->observations[i].clear();
        if (i < active_opt_flow_meas->pyramid_levels.size()) {
          active_opt_flow_meas->pyramid_levels[i].clear();
        }
      }
    }
  }

  const bool any_reliable_camera =
      std::any_of(frame_reliable_by_cam.begin(), frame_reliable_by_cam.end(),
                  [](char value) { return value != 0; });
  if (config.vio_imu_consistency_enabled) {
    if (!any_reliable_camera) {
      if (!visual_coasting) {
        visual_coasting = true;
        visual_coast_start_t_ns = opt_flow_meas->t_ns;
        visual_recovery_frame_count = 0;
      }
      ++visual_coast_frame_count;
    } else if (visual_coasting) {
      ++visual_recovery_frame_count;
      if (visual_recovery_frame_count >=
          static_cast<size_t>(config.vio_camera_reliability_enable_frames)) {
        visual_coasting = false;
        visual_coast_start_t_ns = 0;
        visual_recovery_frame_count = 0;
      }
    }
  }

  const double coast_duration_s =
      visual_coasting && visual_coast_start_t_ns > 0
          ? (opt_flow_meas->t_ns - visual_coast_start_t_ns) * 1e-9
          : 0.0;
  const bool visual_low_trust =
      visual_coasting || (config.vio_imu_coast_max_s > 0.0 &&
       coast_duration_s > config.vio_imu_coast_max_s);
  if (visual_low_trust) {
    take_kf = false;
    for (size_t i = 0; i < active_opt_flow_meas->observations.size(); ++i) {
      active_opt_flow_meas->observations[i].clear();
      if (i < active_opt_flow_meas->pyramid_levels.size()) {
        active_opt_flow_meas->pyramid_levels[i].clear();
      }
    }
  }

  for (size_t i = 0; i < active_opt_flow_meas->observations.size(); ++i) {
    const TimeCamId tcid_target(active_opt_flow_meas->t_ns, i);
    active_by_cam[i] =
        static_cast<int>(active_opt_flow_meas->observations[i].size());
    for (const auto& kv_obs : active_opt_flow_meas->observations[i]) {
      const KeypointId kpt_id = kv_obs.first;
      if (lmdb.landmarkExists(kpt_id)) {
        KeypointObservation<Scalar> kobs;
        kobs.kpt_id = kpt_id;
        kobs.pos = kv_obs.second.translation().template cast<Scalar>();
        Keypoint<Scalar>& landmark = lmdb.getLandmark(kpt_id);
        const Scalar static_probability =
            track_static_probability.count(kpt_id) > 0
                ? track_static_probability.at(kpt_id)
                : Scalar(1);
        landmark.static_weight = std::clamp(
            static_probability * Scalar(std::max(0.25, camera_reliability[i])),
            Scalar(0), Scalar(1));
        lmdb.addObservation(tcid_target, kobs);
        const TimeCamId& tcid_host = landmark.host_kf_id;
        if (num_points_connected.count(tcid_host.frame_id) == 0) {
          num_points_connected[tcid_host.frame_id] = 0;
        }
        num_points_connected[tcid_host.frame_id]++;
        connected_by_cam[i]++;
        if (no_overlap_multicam || i == 0) connected_for_kf++;
      } else {
        track_static_probability.emplace(kpt_id, Scalar(1));
        unconnected_by_cam[i]++;
        if (no_overlap_multicam || i == 0) unconnected_obs.emplace(kpt_id);
      }
    }
  }

  int raw_total = 0;
  int active_total = 0;
  int backend_active_total = 0;
  int connected_total = 0;
  int unconnected_total = 0;
  for (size_t i = 0; i < raw_by_cam.size(); i++) {
    raw_total += raw_by_cam[i];
    active_total += active_by_cam[i];
    backend_active_total += backend_active_by_cam[i];
    connected_total += connected_by_cam[i];
    unconnected_total += unconnected_by_cam[i];

    stats_sums_.add(fmt::format("raw_keypoints_cam{}", i), raw_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("backend_active_cam{}", i), backend_active_by_cam[i])
        .format("bool");
    stats_sums_.add(fmt::format("active_keypoints_cam{}", i), active_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("connected_keypoints_cam{}", i), connected_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("unconnected_keypoints_cam{}", i),
             unconnected_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("vio_reprojection_checked_cam{}", i),
             reprojection_checked_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("vio_reprojection_rejected_cam{}", i),
             reprojection_rejected_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("vio_imu_consistency_inliers_cam{}", i),
             consistency_inliers_by_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("vio_feature_coverage_cam{}", i), coverage_by_cam[i])
        .format("ratio");
    stats_sums_
        .add(fmt::format("vio_camera_reliability_cam{}", i),
             camera_reliability[i])
        .format("ratio");
    if (!predicted_reprojection_errors_by_cam[i].empty()) {
      stats_sums_
          .add(fmt::format("vio_predicted_reprojection_p95_px_cam{}", i),
               percentileCopy(predicted_reprojection_errors_by_cam[i], 0.95))
          .format("px");
    }
  }
  stats_sums_.add("raw_keypoints", raw_total).format("count");
  stats_sums_.add("active_keypoints", active_total).format("count");
  stats_sums_.add("backend_active_cams", backend_active_total).format("count");
  stats_sums_.add("connected_keypoints", connected_total).format("count");
  stats_sums_.add("unconnected_keypoints", unconnected_total).format("count");
  stats_sums_.add("vio_visual_coasting", visual_coasting ? 1.0 : 0.0)
      .format("bool");
  stats_sums_.add("vio_visual_coast_duration_s", coast_duration_s).format("s");
  stats_sums_.add("connected_keypoints_for_kf", connected_for_kf)
      .format("count");
  stats_sums_
      .add("unconnected_keypoints_for_kf",
           static_cast<double>(unconnected_obs.size()))
      .format("count");

  // Save only active observations so future triangulation and marginalization
  // use the same camera set that entered this VIO frame.
  prev_opt_flow_res[active_opt_flow_meas->t_ns] = active_opt_flow_meas;
  appendApriltagLocalMapObservations(active_opt_flow_meas);

  const size_t num_tracks_for_kf = connected_for_kf + unconnected_obs.size();
  if (num_tracks_for_kf > 0 &&
      Scalar(connected_for_kf) / Scalar(num_tracks_for_kf) <
          Scalar(config.vio_new_kf_keypoints_thresh) &&
      frames_after_kf > config.vio_min_frames_after_kf)
    take_kf = true;

  if (config.vio_debug) {
    std::cout << "connected_for_kf " << connected_for_kf
              << " unconnected_for_kf " << unconnected_obs.size();
    for (size_t i = 0; i < connected_by_cam.size(); i++) {
      std::cout << " cam" << i << " raw " << raw_by_cam[i] << " active "
                << active_by_cam[i] << " connected " << connected_by_cam[i]
                << " unconnected " << unconnected_by_cam[i];
    }
    std::cout << std::endl;
  }

  const bool take_kf_now = take_kf;
  int triang_candidates = 0;
  int triang_no_host = 0;
  int triang_too_few_obs = 0;
  int triang_unproject_fail = 0;
  int triang_low_baseline = 0;
  int triang_bad_depth = 0;
  int triang_accepted = 0;

  if (take_kf) {
    // Triangulate new points from their owning camera track, not from a fixed
    // cam0 host. This keeps no-overlap multi-camera tracks LocalMap-ready.
    take_kf = false;
    frames_after_kf = 0;
    kf_ids.emplace(last_state_t_ns);

    int num_points_added = 0;
    for (int lm_id : unconnected_obs) {
      triang_candidates++;
      TimeCamId tcidl(opt_flow_meas->t_ns, 0);
      Vec2 p0;
      bool found_host = false;
      for (size_t cam_id = 0;
           cam_id < active_opt_flow_meas->observations.size(); cam_id++) {
        auto it = active_opt_flow_meas->observations[cam_id].find(lm_id);
        if (it != active_opt_flow_meas->observations[cam_id].end()) {
          tcidl = TimeCamId(opt_flow_meas->t_ns, cam_id);
          p0 = it->second.translation().template cast<Scalar>();
          found_host = true;
          break;
        }
      }
      if (!found_host) {
        triang_no_host++;
        continue;
      }

      // Find all observations.
      std::map<TimeCamId, KeypointObservation<Scalar>> kp_obs;

      for (const auto& kv : prev_opt_flow_res) {
        for (size_t k = 0; k < kv.second->observations.size(); k++) {
          auto it = kv.second->observations[k].find(lm_id);
          if (it != kv.second->observations[k].end()) {
            TimeCamId tcido(kv.first, k);

            KeypointObservation<Scalar> kobs;
            kobs.kpt_id = lm_id;
            kobs.pos = it->second.translation().template cast<Scalar>();

            // obs[tcidl][tcido].push_back(kobs);
            kp_obs[tcido] = kobs;
          }
        }
      }

      if (kp_obs.size() < 2) {
        triang_too_few_obs++;
        continue;
      }

      // Triangulate.
      bool valid_kp = false;
      const Scalar min_triang_distance2 =
          Scalar(config.vio_min_triangulation_dist *
                 config.vio_min_triangulation_dist);
      for (const auto& kv_obs : kp_obs) {
        if (valid_kp) break;
        TimeCamId tcido = kv_obs.first;
        if (tcido == tcidl) continue;

        const Vec2 p1 = prev_opt_flow_res[tcido.frame_id]
                            ->observations[tcido.cam_id]
                            .at(lm_id)
                            .translation()
                            .template cast<Scalar>();

        Vec4 p0_3d, p1_3d;
        bool valid1 = calib.intrinsics[tcidl.cam_id].unproject(p0, p0_3d);
        bool valid2 = calib.intrinsics[tcido.cam_id].unproject(p1, p1_3d);
        if (!valid1 || !valid2) {
          triang_unproject_fail++;
          continue;
        }

        SE3 T_i0_i1 = getPoseStateWithLin(tcidl.frame_id).getPose().inverse() *
                      getPoseStateWithLin(tcido.frame_id).getPose();
        SE3 T_0_1 = calib.T_i_c[tcidl.cam_id].inverse() * T_i0_i1 *
                    calib.T_i_c[tcido.cam_id];

        if (T_0_1.translation().squaredNorm() < min_triang_distance2) {
          triang_low_baseline++;
          continue;
        }

        Vec4 p0_triangulated = triangulate(p0_3d.template head<3>(),
                                           p1_3d.template head<3>(), T_0_1);

        if (p0_triangulated.array().isFinite().all() &&
            p0_triangulated[3] > 0 && p0_triangulated[3] < 3.0) {
          Keypoint<Scalar> kpt_pos;
          kpt_pos.host_kf_id = tcidl;
          kpt_pos.direction =
              StereographicParam<Scalar>::project(p0_triangulated);
          kpt_pos.inv_dist = p0_triangulated[3];
          if (track_static_probability.count(lm_id) > 0) {
            kpt_pos.static_weight = track_static_probability.at(lm_id);
          }
          lmdb.addLandmark(lm_id, kpt_pos);

          num_points_added++;
          triang_accepted++;
          valid_kp = true;
        } else {
          triang_bad_depth++;
        }
      }

      if (valid_kp) {
        for (const auto& kv_obs : kp_obs) {
          lmdb.addObservation(kv_obs.first, kv_obs.second);
        }
      }
    }

    num_points_kf[active_opt_flow_meas->t_ns] = num_points_added;
  } else {
    frames_after_kf++;
  }

  std::unordered_set<KeypointId> lost_landmaks;
  if (config.vio_marg_lost_landmarks && !visual_low_trust) {
    for (const auto& kv : lmdb.getLandmarks()) {
      bool connected = false;
      for (size_t i = 0; i < active_opt_flow_meas->observations.size(); i++) {
        if (active_opt_flow_meas->observations[i].count(kv.first) > 0)
          connected = true;
      }
      if (!connected) {
        lost_landmaks.emplace(kv.first);
      }
    }
  }

  std::vector<int> landmarks_by_host_cam(
      active_opt_flow_meas->observations.size(), 0);
  for (const auto& kv : lmdb.getLandmarks()) {
    const size_t cam_id = kv.second.host_kf_id.cam_id;
    if (cam_id < landmarks_by_host_cam.size()) landmarks_by_host_cam[cam_id]++;
  }

  std::vector<int> observations_by_target_cam(
      active_opt_flow_meas->observations.size(), 0);
  for (const auto& kv_host : lmdb.getObservations()) {
    for (const auto& kv_target : kv_host.second) {
      const size_t cam_id = kv_target.first.cam_id;
      if (cam_id < observations_by_target_cam.size()) {
        observations_by_target_cam[cam_id] +=
            static_cast<int>(kv_target.second.size());
      }
    }
  }

  for (size_t i = 0; i < landmarks_by_host_cam.size(); i++) {
    stats_sums_
        .add(fmt::format("landmarks_host_cam{}", i), landmarks_by_host_cam[i])
        .format("count");
    stats_sums_
        .add(fmt::format("observations_target_cam{}", i),
             observations_by_target_cam[i])
        .format("count");
  }

  stats_sums_.add("triangulation_candidates", triang_candidates)
      .format("count");
  stats_sums_.add("triangulation_no_host", triang_no_host).format("count");
  stats_sums_.add("triangulation_too_few_obs", triang_too_few_obs)
      .format("count");
  stats_sums_.add("triangulation_unproject_fail", triang_unproject_fail)
      .format("count");
  stats_sums_.add("triangulation_low_baseline", triang_low_baseline)
      .format("count");
  stats_sums_.add("triangulation_bad_depth", triang_bad_depth).format("count");
  stats_sums_.add("triangulation_accepted", triang_accepted).format("count");
  stats_sums_.add("lost_landmarks", static_cast<double>(lost_landmaks.size()))
      .format("count");

  const bool log_tracking =
      config.vio_debug ||
      (config.vio_extended_logging &&
       (init_state_t_ns <= 0 ||
        last_state_t_ns - init_state_t_ns <= static_cast<int64_t>(10e9) ||
        take_kf_now));
  if (log_tracking) {
    std::cout << "VIO tracking frame t_ns " << last_state_t_ns
              << " measure_frame " << current_measure_frame << " raw "
              << raw_total << " active " << active_total << " connected "
              << connected_total << " unconnected " << unconnected_total
              << " connected_for_kf " << connected_for_kf
              << " unconnected_for_kf " << unconnected_obs.size() << " take_kf "
              << take_kf_now << " frames_after_kf " << frames_after_kf
              << " num_tracks_for_kf " << num_tracks_for_kf
              << " lmdb_landmarks " << lmdb.numLandmarks()
              << " lmdb_observations " << lmdb.numObservations()
              << " lost_landmarks " << lost_landmaks.size() << " init_injected "
              << init_landmarks_injected << " triang candidates "
              << triang_candidates << " accepted " << triang_accepted
              << " no_host " << triang_no_host << " too_few_obs "
              << triang_too_few_obs << " unproject_fail "
              << triang_unproject_fail << " low_baseline "
              << triang_low_baseline << " bad_depth " << triang_bad_depth
              << " backend_mask";
    for (size_t i = 0; i < backend_active_by_cam.size(); i++) {
      std::cout << " cam" << i << "=" << backend_active_by_cam[i] << " raw"
                << raw_by_cam[i] << " active" << active_by_cam[i]
                << " connected" << connected_by_cam[i] << " unconnected"
                << unconnected_by_cam[i];
    }
    std::cout << std::endl;
  }

  if (take_kf_now && (config.vio_mapper_feature_output_enabled ||
                      config.vio_feature_localmap_enabled)) {
    const MapperFeatureFrame::Ptr mapper_features = ensureMapperFeatureFrame(
        active_opt_flow_meas, config.vio_feature_localmap_enabled);
    appendFeatureLocalMapObservations(active_opt_flow_meas, mapper_features);
  }

  optimize_and_marg(num_points_connected, lost_landmaks);
  if (visual_guard_reference_valid && frame_states.count(last_state_t_ns) > 0) {
    const PoseVelBiasState<Scalar>& state =
        frame_states.at(last_state_t_ns).getState();
    const SE3 innovation =
        visual_guard_reference_state.T_w_i.inverse() * state.T_w_i;
    stats_sums_
        .add("vio_visual_imu_translation_innovation_m",
             static_cast<double>(innovation.translation().norm()))
        .format("m");
    stats_sums_
        .add("vio_visual_imu_rotation_innovation_deg",
             static_cast<double>(innovation.so3().log().norm()) * 180.0 /
                 std::acos(-1.0))
        .format("deg");
    stats_sums_
        .add("vio_visual_imu_gyro_bias_delta",
             static_cast<double>(
                 (state.bias_gyro - visual_guard_reference_state.bias_gyro)
                                     .norm()))
        .format("none");
    stats_sums_
        .add("vio_visual_imu_accel_bias_delta",
             static_cast<double>(
                 (state.bias_accel - visual_guard_reference_state.bias_accel)
                                     .norm()))
        .format("none");
  }
  updateApriltagLocalMapPoseDiagnostics(last_state_t_ns);

  if (init_state_t_ns > 0 && last_state_t_ns >= init_state_t_ns &&
      last_state_t_ns - init_state_t_ns <= static_cast<int64_t>(10e9)) {
    const PoseVelBiasState<Scalar>& state =
        frame_states.at(last_state_t_ns).getState();
    stats_sums_
        .add("vio_early_vel_delta_norm",
             static_cast<double>((state.vel_w_i - init_vel_w_i).norm()))
        .format("none");
    stats_sums_
        .add("vio_early_bg_delta_norm",
             static_cast<double>((state.bias_gyro - init_bg).norm()))
        .format("none");
    stats_sums_
        .add("vio_early_ba_delta_norm",
             static_cast<double>((state.bias_accel - init_ba).norm()))
        .format("none");
  }

  if (out_state_queue) {
    PoseVelBiasStateWithLin p = frame_states.at(last_state_t_ns);

    typename PoseVelBiasState<double>::Ptr data(
        new PoseVelBiasState<double>(p.getState().template cast<double>()));

    out_state_queue->push(data);
  }

  if (out_vis_queue) {
    VioVisualizationData::Ptr data(new VioVisualizationData);

    data->t_ns = last_state_t_ns;

    for (const auto& kv : frame_states) {
      data->states.emplace_back(
          kv.second.getState().T_w_i.template cast<double>());
    }

    for (const auto& kv : frame_poses) {
      data->frames.emplace_back(kv.second.getPose().template cast<double>());
    }

    get_current_points(data->points, data->point_ids);

    data->projections.resize(active_opt_flow_meas->observations.size());
    computeProjections(data->projections, last_state_t_ns);
    computeApriltagCornerVisualization(last_state_t_ns, data->apriltag_corners);

    data->opt_flow_res = prev_opt_flow_res[last_state_t_ns];

    out_vis_queue->push(data);
  }

  last_processed_t_ns = last_state_t_ns;

  stats_sums_.add("measure", t_total.elapsed()).format("ms");

  return true;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::logMargNullspace() {
  nullspace_marg_data.order = marg_data.order;
  if (config.vio_debug) {
    std::cout << "======== Marg nullspace ==========" << std::endl;
    stats_sums_.add("marg_ns", checkMargNullspace());
    std::cout << "=================================" << std::endl;
  } else {
    stats_sums_.add("marg_ns", checkMargNullspace());
  }
  stats_sums_.add("marg_ev", checkMargEigenvalues());
}

template <class Scalar_>
Eigen::VectorXd SqrtKeypointVioEstimator<Scalar_>::checkMargNullspace() const {
  return checkNullspace(nullspace_marg_data, frame_states, frame_poses,
                        config.vio_debug);
}

template <class Scalar_>
Eigen::VectorXd SqrtKeypointVioEstimator<Scalar_>::checkMargEigenvalues()
    const {
  return checkEigenvalues(nullspace_marg_data, false);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::marginalize(
    const std::map<int64_t, int>& num_points_connected,
    const std::unordered_set<KeypointId>& lost_landmaks) {
  if (!opt_started) return;

  Timer t_total;

  if (frame_poses.size() > max_kfs || frame_states.size() >= max_states) {
    // Marginalize

    const int states_to_remove = frame_states.size() - max_states + 1;

    auto it = frame_states.cbegin();
    for (int i = 0; i < states_to_remove; i++) it++;
    int64_t last_state_to_marg = it->first;

    AbsOrderMap aom;

    // remove all frame_poses that are not kfs
    std::set<int64_t> poses_to_marg;
    for (const auto& kv : frame_poses) {
      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);

      if (kf_ids.count(kv.first) == 0) poses_to_marg.emplace(kv.first);

      // Check that we have the same order as marginalization
      BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) ==
                    aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_SIZE;
      aom.items++;
    }

    std::set<int64_t> states_to_marg_vel_bias;
    std::set<int64_t> states_to_marg_all;
    for (const auto& kv : frame_states) {
      if (kv.first > last_state_to_marg) break;

      if (kv.first != last_state_to_marg) {
        if (kf_ids.count(kv.first) > 0) {
          states_to_marg_vel_bias.emplace(kv.first);
        } else {
          states_to_marg_all.emplace(kv.first);
        }
      }

      aom.abs_order_map[kv.first] =
          std::make_pair(aom.total_size, POSE_VEL_BIAS_SIZE);

      // Check that we have the same order as marginalization
      if (aom.items < marg_data.order.abs_order_map.size())
        BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) ==
                      aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_VEL_BIAS_SIZE;
      aom.items++;
    }

    auto kf_ids_all = kf_ids;
    std::set<int64_t> kfs_to_marg;
    while (kf_ids.size() > max_kfs && !states_to_marg_vel_bias.empty()) {
      int64_t id_to_marg = -1;

      // starting from the oldest kf (and skipping the newest 2 kfs), try to
      // find a kf that has less than a small percentage of it's landmarks
      // tracked by the current frame
      if (kf_ids.size() > 2) {
        // Note: size > 2 check is to ensure prev(kf_ids.end(), 2) is valid
        auto end_minus_2 = std::prev(kf_ids.end(), 2);

        for (auto it = kf_ids.begin(); it != end_minus_2; ++it) {
          if (num_points_connected.count(*it) == 0 ||
              (num_points_connected.at(*it) /
                   static_cast<float>(num_points_kf.at(*it)) <
               config.vio_kf_marg_feature_ratio)) {
            id_to_marg = *it;
            break;
          }
        }
      }

      // Note: This score function is taken from DSO, but it seems to mostly
      // marginalize the oldest keyframe. This may be due to the fact that
      // we don't have as long-lived landmarks, which may change if we ever
      // implement "rediscovering" of lost feature tracks by projecting
      // untracked landmarks into the localized frame.
      if (kf_ids.size() > 2 && id_to_marg < 0) {
        // Note: size > 2 check is to ensure prev(kf_ids.end(), 2) is valid
        auto end_minus_2 = std::prev(kf_ids.end(), 2);

        int64_t last_kf = *kf_ids.crbegin();
        Scalar min_score = std::numeric_limits<Scalar>::max();
        int64_t min_score_id = -1;

        for (auto it1 = kf_ids.begin(); it1 != end_minus_2; ++it1) {
          // small distance to other keyframes --> higher score
          Scalar denom = 0;
          for (auto it2 = kf_ids.begin(); it2 != end_minus_2; ++it2) {
            denom += 1 / ((frame_poses.at(*it1).getPose().translation() -
                           frame_poses.at(*it2).getPose().translation())
                              .norm() +
                          Scalar(1e-5));
          }

          // small distance to latest kf --> lower score
          Scalar score =
              std::sqrt(
                  (frame_poses.at(*it1).getPose().translation() -
                   frame_states.at(last_kf).getState().T_w_i.translation())
                      .norm()) *
              denom;

          if (score < min_score) {
            min_score_id = *it1;
            min_score = score;
          }
        }

        id_to_marg = min_score_id;
      }

      // if no frame was selected, the logic above is faulty
      BASALT_ASSERT(id_to_marg >= 0);

      kfs_to_marg.emplace(id_to_marg);
      poses_to_marg.emplace(id_to_marg);

      kf_ids.erase(id_to_marg);
    }

    //    std::cout << "marg order" << std::endl;
    //    aom.print_order();

    //    std::cout << "marg prior order" << std::endl;
    //    marg_order.print_order();

    if (config.vio_debug) {
      std::cout << "states_to_remove " << states_to_remove << std::endl;
      std::cout << "poses_to_marg.size() " << poses_to_marg.size() << std::endl;
      std::cout << "states_to_marg.size() " << states_to_marg_all.size()
                << std::endl;
      std::cout << "state_to_marg_vel_bias.size() "
                << states_to_marg_vel_bias.size() << std::endl;
      std::cout << "kfs_to_marg.size() " << kfs_to_marg.size() << std::endl;
    }

    promoteFeatureLocalMap(poses_to_marg, lost_landmaks);

    Timer t_actual_marg;

    size_t asize = aom.total_size;

    bool is_lin_sqrt = isLinearizationSqrt(config.vio_linearization_type);

    MatX Q2Jp_or_H;
    VecX Q2r_or_b;
    MatX mapper_Q2Jp_or_H;
    VecX mapper_Q2r_or_b;
    size_t feature_localmap_used_online = 0;
    const bool use_clean_mapper_export_prior =
        out_marg_queue && config.vio_feature_localmap_enabled &&
        !config.vio_feature_localmap_include_in_mapper_marg;

    {
      Timer t_linearize;

      typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
      lqr_options.lb_options.huber_parameter = huber_thresh;
      lqr_options.lb_options.obs_std_dev = obs_std_dev;
      lqr_options.linearization_type = config.vio_linearization_type;

      ImuLinData<Scalar> ild = {
          g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};

      for (const auto& kv : imu_meas) {
        int64_t start_t = kv.second.get_start_t_ns();
        int64_t end_t = kv.second.get_start_t_ns() + kv.second.get_dt_ns();

        if (aom.abs_order_map.count(start_t) == 0 ||
            aom.abs_order_map.count(end_t) == 0)
          continue;

        ild.imu_meas[kv.first] = &kv.second;
      }

      auto lqr = LinearizationBase<Scalar, POSE_SIZE>::create(
          this, aom, lqr_options, &marg_data, &ild, &kfs_to_marg,
          &lost_landmaks, last_state_to_marg);

      lqr->linearizeProblem();
      lqr->performQR();

      if (is_lin_sqrt && marg_data.is_sqrt) {
        lqr->get_dense_Q2Jp_Q2r(Q2Jp_or_H, Q2r_or_b);
      } else {
        lqr->get_dense_H_b(Q2Jp_or_H, Q2r_or_b);
      }

      ApriltagLocalMapLinearization apriltag_marg_lin;
      linearizeApriltagLocalMap(aom, !(is_lin_sqrt && marg_data.is_sqrt),
                                is_lin_sqrt && marg_data.is_sqrt,
                                apriltag_marg_lin);
      if (apriltag_marg_lin.used > 0) {
        if (is_lin_sqrt && marg_data.is_sqrt) {
          const Eigen::Index old_rows = Q2Jp_or_H.rows();
          const Eigen::Index add_rows = apriltag_marg_lin.J.rows();
          Q2Jp_or_H.conservativeResize(old_rows + add_rows, Eigen::NoChange);
          Q2r_or_b.conservativeResize(old_rows + add_rows);
          Q2Jp_or_H.bottomRows(add_rows) = apriltag_marg_lin.J;
          Q2r_or_b.tail(add_rows) = apriltag_marg_lin.r;
        } else {
          Q2Jp_or_H += apriltag_marg_lin.H;
          Q2r_or_b += apriltag_marg_lin.b;
        }
      }
      stats_sums_
          .add("marg_apriltag_localmap_used",
               static_cast<double>(apriltag_marg_lin.used))
          .format("count");

      FeatureLocalMapLinearization feature_marg_lin;
      linearizeFeatureLocalMap(aom, !(is_lin_sqrt && marg_data.is_sqrt),
                               is_lin_sqrt && marg_data.is_sqrt,
                               feature_marg_lin);
      if (feature_marg_lin.used > 0) {
        if (is_lin_sqrt && marg_data.is_sqrt) {
          const Eigen::Index old_rows = Q2Jp_or_H.rows();
          const Eigen::Index add_rows = feature_marg_lin.J.rows();
          Q2Jp_or_H.conservativeResize(old_rows + add_rows, Eigen::NoChange);
          Q2r_or_b.conservativeResize(old_rows + add_rows);
          Q2Jp_or_H.bottomRows(add_rows) = feature_marg_lin.J;
          Q2r_or_b.tail(add_rows) = feature_marg_lin.r;
        } else {
          Q2Jp_or_H += feature_marg_lin.H;
          Q2r_or_b += feature_marg_lin.b;
        }
      }
      stats_sums_
          .add("marg_feature_localmap_used",
               static_cast<double>(feature_marg_lin.used))
          .format("count");
      feature_localmap_used_online = feature_marg_lin.used;
      stats_sums_
          .add("marg_feature_localmap_used_online",
               static_cast<double>(feature_marg_lin.used))
          .format("count");

      stats_sums_.add("marg_linearize", t_linearize.elapsed()).format("ms");
    }

    if (use_clean_mapper_export_prior) {
      Timer t_mapper_export_linearize;

      typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
      lqr_options.lb_options.huber_parameter = huber_thresh;
      lqr_options.lb_options.obs_std_dev = obs_std_dev;
      lqr_options.linearization_type = config.vio_linearization_type;

      BASALT_ASSERT(mapper_export_marg_data.order.abs_order_map ==
                    marg_data.order.abs_order_map);
      BASALT_ASSERT(mapper_export_marg_data.order.total_size ==
                    marg_data.order.total_size);

      ImuLinData<Scalar> ild = {
          g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};
      for (const auto& kv : imu_meas) {
        const int64_t start_t = kv.second.get_start_t_ns();
        const int64_t end_t = start_t + kv.second.get_dt_ns();
        if (aom.abs_order_map.count(start_t) == 0 ||
            aom.abs_order_map.count(end_t) == 0) {
          continue;
        }
        ild.imu_meas[kv.first] = &kv.second;
      }

      auto mapper_lqr = LinearizationBase<Scalar, POSE_SIZE>::create(
          this, aom, lqr_options, &mapper_export_marg_data, &ild, &kfs_to_marg,
          &lost_landmaks, last_state_to_marg);
      mapper_lqr->linearizeProblem();
      mapper_lqr->performQR();

      if (is_lin_sqrt && mapper_export_marg_data.is_sqrt) {
        mapper_lqr->get_dense_Q2Jp_Q2r(mapper_Q2Jp_or_H, mapper_Q2r_or_b);
      } else {
        mapper_lqr->get_dense_H_b(mapper_Q2Jp_or_H, mapper_Q2r_or_b);
      }

      ApriltagLocalMapLinearization apriltag_mapper_export_lin;
      linearizeApriltagLocalMap(
          aom, !(is_lin_sqrt && mapper_export_marg_data.is_sqrt),
          is_lin_sqrt && mapper_export_marg_data.is_sqrt,
          apriltag_mapper_export_lin);
      if (apriltag_mapper_export_lin.used > 0) {
        if (is_lin_sqrt && mapper_export_marg_data.is_sqrt) {
          const Eigen::Index old_rows = mapper_Q2Jp_or_H.rows();
          const Eigen::Index add_rows = apriltag_mapper_export_lin.J.rows();
          mapper_Q2Jp_or_H.conservativeResize(old_rows + add_rows,
                                               Eigen::NoChange);
          mapper_Q2r_or_b.conservativeResize(old_rows + add_rows);
          mapper_Q2Jp_or_H.bottomRows(add_rows) = apriltag_mapper_export_lin.J;
          mapper_Q2r_or_b.tail(add_rows) = apriltag_mapper_export_lin.r;
        } else {
          mapper_Q2Jp_or_H += apriltag_mapper_export_lin.H;
          mapper_Q2r_or_b += apriltag_mapper_export_lin.b;
        }
      }

      stats_sums_.add("mapper_export_feature_localmap_used", 0.0)
          .format("count");
      stats_sums_
          .add("mapper_export_apriltag_localmap_used",
               static_cast<double>(apriltag_mapper_export_lin.used))
          .format("count");
      stats_sums_
          .add("mapper_export_linearize", t_mapper_export_linearize.elapsed())
          .format("ms");
    } else if (out_marg_queue) {
      stats_sums_
          .add("mapper_export_feature_localmap_used",
               static_cast<double>(feature_localmap_used_online))
          .format("count");
    }

    //    KeypointVioEstimator::linearizeAbsIMU(
    //        aom, accum.getH(), accum.getB(), imu_error, bg_error, ba_error,
    //        frame_states, imu_meas, gyro_bias_weight, accel_bias_weight, g);
    //    linearizeMargPrior(marg_order, marg_sqrt_H, marg_sqrt_b, aom,
    //    accum.getH(),
    //                       accum.getB(), marg_prior_error);

    // Save marginalization prior
    if (out_marg_queue && !kfs_to_marg.empty()) {
      // int64_t kf_id = *kfs_to_marg.begin();

      {
        MargData::Ptr m(new MargData);
        m->aom = aom;

        const MatX& export_Q2Jp_or_H =
            use_clean_mapper_export_prior ? mapper_Q2Jp_or_H : Q2Jp_or_H;
        const VecX& export_Q2r_or_b =
            use_clean_mapper_export_prior ? mapper_Q2r_or_b : Q2r_or_b;

        if (is_lin_sqrt && marg_data.is_sqrt) {
          m->abs_H = (export_Q2Jp_or_H.transpose() * export_Q2Jp_or_H)
                  .template cast<double>();
          m->abs_b = (export_Q2Jp_or_H.transpose() * export_Q2r_or_b)
                  .template cast<double>();
        } else {
          m->abs_H = export_Q2Jp_or_H.template cast<double>();

          m->abs_b = export_Q2r_or_b.template cast<double>();
        }

        assign_cast_map_values(m->frame_poses, frame_poses);
        assign_cast_map_values(m->frame_states, frame_states);
        m->kfs_all = kf_ids_all;
        m->kfs_to_marg = kfs_to_marg;
        m->use_imu = true;
        if (config.vio_mapper_track_export_enabled) {
          m->mapper_track_packet = std::make_shared<VioMapperTrackPacket>();
          m->mapper_track_packet->marginalization_t_ns = *kfs_to_marg.begin();
          m->mapper_track_packet->tracks = pending_mapper_track_exports;
        }

        for (int64_t t : m->kfs_all) {
          const auto& flow = prev_opt_flow_res.at(t);
          m->opt_flow_res.emplace_back(flow);
          if (config.vio_mapper_feature_output_enabled) {
            auto feature_it = mapper_feature_frames.find(t);
            if (feature_it == mapper_feature_frames.end()) {
              ensureMapperFeatureFrame(flow,
                                       config.vio_feature_localmap_enabled);
              feature_it = mapper_feature_frames.find(t);
            }
            m->mapper_feature_res.emplace_back(feature_it->second);
        }
        }

        out_marg_queue->push(m);
      }
    }

    std::set<int> idx_to_keep, idx_to_marg;
    for (const auto& kv : aom.abs_order_map) {
      if (kv.second.second == POSE_SIZE) {
        int start_idx = kv.second.first;
        if (poses_to_marg.count(kv.first) == 0) {
          for (size_t i = 0; i < POSE_SIZE; i++)
            idx_to_keep.emplace(start_idx + i);
        } else {
          for (size_t i = 0; i < POSE_SIZE; i++)
            idx_to_marg.emplace(start_idx + i);
        }
      } else {
        BASALT_ASSERT(kv.second.second == POSE_VEL_BIAS_SIZE);
        // state
        int start_idx = kv.second.first;
        if (states_to_marg_all.count(kv.first) > 0) {
          for (size_t i = 0; i < POSE_VEL_BIAS_SIZE; i++)
            idx_to_marg.emplace(start_idx + i);
        } else if (states_to_marg_vel_bias.count(kv.first) > 0) {
          for (size_t i = 0; i < POSE_SIZE; i++)
            idx_to_keep.emplace(start_idx + i);
          for (size_t i = POSE_SIZE; i < POSE_VEL_BIAS_SIZE; i++)
            idx_to_marg.emplace(start_idx + i);
        } else {
          BASALT_ASSERT(kv.first == last_state_to_marg);
          for (size_t i = 0; i < POSE_VEL_BIAS_SIZE; i++)
            idx_to_keep.emplace(start_idx + i);
        }
      }
    }

    if (config.vio_debug) {
      std::cout << "keeping " << idx_to_keep.size() << " marg "
                << idx_to_marg.size() << " total " << asize << std::endl;
      std::cout << "last_state_to_marg " << last_state_to_marg
                << " frame_poses " << frame_poses.size() << " frame_states "
                << frame_states.size() << std::endl;
    }

    if (config.vio_debug || config.vio_extended_logging) {
      MatX Q2Jp_or_H_nullspace;
      VecX Q2r_or_b_nullspace;

      typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
      lqr_options.lb_options.huber_parameter = huber_thresh;
      lqr_options.lb_options.obs_std_dev = obs_std_dev;
      lqr_options.linearization_type = config.vio_linearization_type;

      nullspace_marg_data.order = marg_data.order;

      ImuLinData<Scalar> ild = {
          g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};

      for (const auto& kv : imu_meas) {
        int64_t start_t = kv.second.get_start_t_ns();
        int64_t end_t = kv.second.get_start_t_ns() + kv.second.get_dt_ns();

        if (aom.abs_order_map.count(start_t) == 0 ||
            aom.abs_order_map.count(end_t) == 0)
          continue;

        ild.imu_meas[kv.first] = &kv.second;
      }

      auto lqr = LinearizationBase<Scalar, POSE_SIZE>::create(
          this, aom, lqr_options, &nullspace_marg_data, &ild, &kfs_to_marg,
          &lost_landmaks, last_state_to_marg);

      lqr->linearizeProblem();
      lqr->performQR();

      if (is_lin_sqrt && marg_data.is_sqrt) {
        lqr->get_dense_Q2Jp_Q2r(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace);
      } else {
        lqr->get_dense_H_b(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace);
      }

      ApriltagLocalMapLinearization apriltag_nullspace_lin;
      linearizeApriltagLocalMap(aom, !(is_lin_sqrt && marg_data.is_sqrt),
                                is_lin_sqrt && marg_data.is_sqrt,
                                apriltag_nullspace_lin);
      if (apriltag_nullspace_lin.used > 0) {
        if (is_lin_sqrt && marg_data.is_sqrt) {
          const Eigen::Index old_rows = Q2Jp_or_H_nullspace.rows();
          const Eigen::Index add_rows = apriltag_nullspace_lin.J.rows();
          Q2Jp_or_H_nullspace.conservativeResize(old_rows + add_rows,
                                                 Eigen::NoChange);
          Q2r_or_b_nullspace.conservativeResize(old_rows + add_rows);
          Q2Jp_or_H_nullspace.bottomRows(add_rows) = apriltag_nullspace_lin.J;
          Q2r_or_b_nullspace.tail(add_rows) = apriltag_nullspace_lin.r;
        } else {
          Q2Jp_or_H_nullspace += apriltag_nullspace_lin.H;
          Q2r_or_b_nullspace += apriltag_nullspace_lin.b;
        }
      }

      FeatureLocalMapLinearization feature_nullspace_lin;
      linearizeFeatureLocalMap(aom, !(is_lin_sqrt && marg_data.is_sqrt),
                               is_lin_sqrt && marg_data.is_sqrt,
                               feature_nullspace_lin);
      if (feature_nullspace_lin.used > 0) {
        if (is_lin_sqrt && marg_data.is_sqrt) {
          const Eigen::Index old_rows = Q2Jp_or_H_nullspace.rows();
          const Eigen::Index add_rows = feature_nullspace_lin.J.rows();
          Q2Jp_or_H_nullspace.conservativeResize(old_rows + add_rows,
                                                 Eigen::NoChange);
          Q2r_or_b_nullspace.conservativeResize(old_rows + add_rows);
          Q2Jp_or_H_nullspace.bottomRows(add_rows) = feature_nullspace_lin.J;
          Q2r_or_b_nullspace.tail(add_rows) = feature_nullspace_lin.r;
        } else {
          Q2Jp_or_H_nullspace += feature_nullspace_lin.H;
          Q2r_or_b_nullspace += feature_nullspace_lin.b;
        }
      }

      MatX nullspace_sqrt_H_new;
      VecX nullspace_sqrt_b_new;

      if (is_lin_sqrt && marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqrtToSqrt(
            Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep, idx_to_marg,
            nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      } else if (marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqToSqrt(
            Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep, idx_to_marg,
            nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      } else {
        MargHelper<Scalar>::marginalizeHelperSqToSq(
            Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep, idx_to_marg,
            nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      }

      nullspace_marg_data.H = nullspace_sqrt_H_new;
      nullspace_marg_data.b = nullspace_sqrt_b_new;
    }

    MatX marg_H_new;
    VecX marg_b_new;
    MatX mapper_export_H_new;
    VecX mapper_export_b_new;

    {
      Timer t;
      if (is_lin_sqrt && marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqrtToSqrt(
            Q2Jp_or_H, Q2r_or_b, idx_to_keep, idx_to_marg, marg_H_new,
            marg_b_new);
      } else if (marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqToSqrt(Q2Jp_or_H, Q2r_or_b,
                                                      idx_to_keep, idx_to_marg,
                                                      marg_H_new, marg_b_new);
      } else {
        MargHelper<Scalar>::marginalizeHelperSqToSq(Q2Jp_or_H, Q2r_or_b,
                                                    idx_to_keep, idx_to_marg,
                                                    marg_H_new, marg_b_new);
      }

      stats_sums_.add("marg_helper", t.elapsed()).format("ms");
    }

    if (use_clean_mapper_export_prior) {
      Timer t;
      if (is_lin_sqrt && mapper_export_marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqrtToSqrt(
            mapper_Q2Jp_or_H, mapper_Q2r_or_b, idx_to_keep, idx_to_marg,
            mapper_export_H_new, mapper_export_b_new);
      } else if (mapper_export_marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqToSqrt(
            mapper_Q2Jp_or_H, mapper_Q2r_or_b, idx_to_keep, idx_to_marg,
            mapper_export_H_new, mapper_export_b_new);
      } else {
        MargHelper<Scalar>::marginalizeHelperSqToSq(
            mapper_Q2Jp_or_H, mapper_Q2r_or_b, idx_to_keep, idx_to_marg,
            mapper_export_H_new, mapper_export_b_new);
      }
      stats_sums_.add("mapper_export_marg_helper", t.elapsed()).format("ms");
    }

    {
      BASALT_ASSERT(frame_states.at(last_state_to_marg).isLinearized() ==
                    false);
      frame_states.at(last_state_to_marg).setLinTrue();
    }

    for (const int64_t id : states_to_marg_all) {
      queueFinalizedPose(id, frame_states.at(id).getState().T_w_i);
      frame_states.erase(id);
      imu_meas.erase(id);
      prev_opt_flow_res.erase(id);
      mapper_feature_frames.erase(id);
      feature_localmap_observations.erase(id);
      feature_descriptor_keyframes.erase(id);
      apriltag_localmap_observations.erase(id);
    }

    for (const int64_t id : states_to_marg_vel_bias) {
      const PoseVelBiasStateWithLin<Scalar>& state = frame_states.at(id);
      PoseStateWithLin<Scalar> pose(state);
      if (!pose.isLinearized()) pose.setLinTrue();

      frame_poses[id] = pose;
      frame_states.erase(id);
      imu_meas.erase(id);
    }

    for (const int64_t id : poses_to_marg) {
      auto pose_it = frame_poses.find(id);
      if (pose_it != frame_poses.end()) {
        queueFinalizedPose(id, pose_it->second.getPose());
        frame_poses.erase(pose_it);
      }
      prev_opt_flow_res.erase(id);
      mapper_feature_frames.erase(id);
      feature_localmap_observations.erase(id);
      feature_descriptor_keyframes.erase(id);
      apriltag_localmap_observations.erase(id);
    }

    int64_t oldest_active_t_ns = std::numeric_limits<int64_t>::max();
    if (!frame_poses.empty()) {
      oldest_active_t_ns =
          std::min(oldest_active_t_ns, frame_poses.begin()->first);
    }
    if (!frame_states.empty()) {
      oldest_active_t_ns =
          std::min(oldest_active_t_ns, frame_states.begin()->first);
    }
    if (oldest_active_t_ns == std::numeric_limits<int64_t>::max()) {
      publishAllFinalizedPoses();
    } else {
      publishFinalizedPosesBefore(oldest_active_t_ns);
    }

    lmdb.removeKeyframes(kfs_to_marg, poses_to_marg, states_to_marg_all);

    if (config.vio_marg_lost_landmarks) {
      for (const auto& lm_id : lost_landmaks) lmdb.removeLandmark(lm_id);
    }
    for (auto it_desc = feature_track_descriptors.begin();
         it_desc != feature_track_descriptors.end();) {
      if (!lmdb.landmarkExists(it_desc->first)) {
        it_desc = feature_track_descriptors.erase(it_desc);
      } else {
        ++it_desc;
      }
    }

    AbsOrderMap marg_order_new;

    for (const auto& kv : frame_poses) {
      marg_order_new.abs_order_map[kv.first] =
          std::make_pair(marg_order_new.total_size, POSE_SIZE);

      marg_order_new.total_size += POSE_SIZE;
      marg_order_new.items++;
    }

    {
      marg_order_new.abs_order_map[last_state_to_marg] =
          std::make_pair(marg_order_new.total_size, POSE_VEL_BIAS_SIZE);
      marg_order_new.total_size += POSE_VEL_BIAS_SIZE;
      marg_order_new.items++;
    }

    marg_data.H = marg_H_new;
    marg_data.b = marg_b_new;
    marg_data.order = marg_order_new;

    BASALT_ASSERT(size_t(marg_data.H.cols()) == marg_data.order.total_size);

    // Quadratic prior and "delta" of the current state to the original
    // linearization point give cost function
    //
    //    P(x) = 0.5 || J*(delta+x) + r ||^2.
    //
    // For marginalization this has been linearized at x=0 to give
    // linearization
    //
    //    P(x) = 0.5 || J*x + (J*delta + r) ||^2,
    //
    // with Jacobian J and residual J*delta + r.
    //
    // After marginalization, we recover the original form of the
    // prior. We are left with linearization (in sqrt form)
    //
    //    Pnew(x) = 0.5 || Jnew*x + res ||^2.
    //
    // To recover the original form with delta-independent r, we set
    //
    //    Pnew(x) = 0.5 || Jnew*(delta+x) + (res - Jnew*delta) ||^2,
    //
    // and thus rnew = (res - Jnew*delta).

    VecX delta;
    computeDelta(marg_data.order, delta);
    marg_data.b -= marg_data.H * delta;

    if (use_clean_mapper_export_prior) {
      mapper_export_marg_data.H = mapper_export_H_new;
      mapper_export_marg_data.b = mapper_export_b_new;
      mapper_export_marg_data.order = marg_order_new;
      BASALT_ASSERT(size_t(mapper_export_marg_data.H.cols()) ==
                    mapper_export_marg_data.order.total_size);
      mapper_export_marg_data.b -= mapper_export_marg_data.H * delta;
    } else {
      mapper_export_marg_data = marg_data;
    }

    if (config.vio_debug || config.vio_extended_logging) {
      VecX delta;
      computeDelta(marg_data.order, delta);
      nullspace_marg_data.b -= nullspace_marg_data.H * delta;
    }

    stats_sums_.add("marg", t_actual_marg.elapsed()).format("ms");

    if (config.vio_debug) {
      std::cout << "marginalizaon done!!" << std::endl;
    }

    if (config.vio_debug || config.vio_extended_logging) {
      Timer t;
      logMargNullspace();
      stats_sums_.add("marg_log", t.elapsed()).format("ms");
    }

    //    std::cout << "new marg prior order" << std::endl;
    //    marg_order.print_order();
  }

  stats_sums_.add("marginalize", t_total.elapsed()).format("ms");
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::visualUpdateWithinGuard() const {
  if (!config.vio_visual_update_guard_enabled ||
      !visual_guard_reference_valid ||
      frame_states.count(last_state_t_ns) == 0) {
    return true;
  }

  const PoseVelBiasState<Scalar>& state =
      frame_states.at(last_state_t_ns).getState();
  const SE3 delta = visual_guard_reference_state.T_w_i.inverse() * state.T_w_i;
  const double translation_m = static_cast<double>(delta.translation().norm());
  const double rotation_deg =
      static_cast<double>(delta.so3().log().norm()) * 180.0 / std::acos(-1.0);
  const double gyro_bias_delta = static_cast<double>(
      (state.bias_gyro - visual_guard_reference_state.bias_gyro).norm());
  const double accel_bias_delta = static_cast<double>(
      (state.bias_accel - visual_guard_reference_state.bias_accel).norm());

  return translation_m <= config.vio_visual_update_guard_max_translation_m &&
         rotation_deg <= config.vio_visual_update_guard_max_rotation_deg &&
         gyro_bias_delta <=
             config.vio_visual_update_guard_max_gyro_bias_delta &&
         accel_bias_delta <=
             config.vio_visual_update_guard_max_accel_bias_delta;
}

template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::optimize() {
  if (config.vio_debug) {
    std::cout << "=================================" << std::endl;
  }

  if (opt_started || frame_states.size() > 4) {
    opt_started = true;

    // harcoded configs
    // bool scale_Jp = config.vio_scale_jacobian && is_qr_solver();
    // bool scale_Jl = config.vio_scale_jacobian && is_qr_solver();

    // timing
    ExecutionStats stats;
    Timer timer_total;
    Timer timer_iteration;
    const size_t visual_guard_rejections_before =
        visual_update_guard_rejection_count;

    // construct order of states in linear system --> sort by ascending
    // timestamp
    AbsOrderMap aom;

    for (const auto& kv : frame_poses) {
      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);

      // Check that we have the same order as marginalization
      BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) ==
                    aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_SIZE;
      aom.items++;
    }

    for (const auto& kv : frame_states) {
      aom.abs_order_map[kv.first] =
          std::make_pair(aom.total_size, POSE_VEL_BIAS_SIZE);

      // Check that we have the same order as marginalization
      if (aom.items < marg_data.order.abs_order_map.size())
        BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) ==
                      aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_VEL_BIAS_SIZE;
      aom.items++;
    }

    // TODO: Check why we get better accuracy with old SC loop. Possible
    // culprits:
    // - different initial lambda (based on previous iteration)
    // - no landmark damping
    // - outlier removal after 4 iterations?
    lambda = Scalar(config.vio_lm_lambda_initial);

    // record stats
    stats.add("num_cams", this->frame_poses.size()).format("count");
    stats.add("num_lms", this->lmdb.numLandmarks()).format("count");
    stats.add("num_obs", this->lmdb.numObservations()).format("count");

    // setup landmark blocks
    typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
    lqr_options.lb_options.huber_parameter = huber_thresh;
    lqr_options.lb_options.obs_std_dev = obs_std_dev;
    lqr_options.linearization_type = config.vio_linearization_type;

    std::unique_ptr<LinearizationBase<Scalar, POSE_SIZE>> lqr;

    ImuLinData<Scalar> ild = {
        g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};
    for (const auto& kv : imu_meas) {
      ild.imu_meas[kv.first] = &kv.second;
    }

    {
      Timer t;
      lqr = LinearizationBase<Scalar, POSE_SIZE>::create(this, aom, lqr_options,
                                                         &marg_data, &ild);
      stats.add("allocateLMB", t.reset()).format("ms");
      lqr->log_problem_stats(stats);
    }

    bool terminated = false;
    bool converged = false;
    std::string message;

    int it = 0;
    int it_rejected = 0;
    for (; it <= config.vio_max_iterations && !terminated;) {
      if (it > 0) {
        timer_iteration.reset();
      }

      Scalar error_total = 0;
      VecX Jp_column_norm2;
      ApriltagLocalMapLinearization apriltag_lin;
      FeatureLocalMapLinearization feature_localmap_lin;

      {
        // TODO: execution could be done staged

        Timer t;

        // linearize residuals
        bool numerically_valid;
        error_total = lqr->linearizeProblem(&numerically_valid);
        stats.add("linearizeProblem", t.reset()).format("ms");

        linearizeApriltagLocalMap(aom, true, false, apriltag_lin);
        error_total += apriltag_lin.error;
        stats.add("linearizeApriltagLocalMap", t.reset()).format("ms");
        stats
            .add("vio_apriltag_localmap_points",
                  static_cast<double>(apriltag_localmap_corners.size()))
            .format("count");
        stats
            .add("vio_apriltag_localmap_frames",
                  static_cast<double>(apriltag_lin.frames))
            .format("count");
        stats
            .add("vio_apriltag_localmap_observations",
                  static_cast<double>(apriltag_lin.observations))
            .format("count");
        stats
            .add("vio_apriltag_localmap_used",
                  static_cast<double>(apriltag_lin.used))
            .format("count");
        stats
            .add("vio_apriltag_localmap_gated",
                  static_cast<double>(apriltag_lin.gated))
            .format("count");
        stats
            .add("vio_apriltag_localmap_project_failed",
                  static_cast<double>(apriltag_lin.project_failed))
            .format("count");
        stats
            .add("vio_apriltag_localmap_tag_groups",
                  static_cast<double>(apriltag_lin.tag_groups))
            .format("count");
        stats
            .add("vio_apriltag_localmap_tag_groups_used",
                  static_cast<double>(apriltag_lin.tag_groups_used))
            .format("count");
        stats
            .add("vio_apriltag_localmap_tag_groups_rejected",
                  static_cast<double>(apriltag_lin.tag_groups_rejected))
            .format("count");
        stats
            .add("vio_apriltag_localmap_tag_groups_incomplete",
                  static_cast<double>(apriltag_lin.tag_groups_incomplete))
            .format("count");
        double apriltag_reproj_mean_px = 0.0;
        double apriltag_reproj_p90_px = 0.0;
        if (!apriltag_lin.reproj_errors_px.empty()) {
          apriltag_reproj_mean_px =
              apriltag_lin.reproj_error_sum_px /
              static_cast<double>(apriltag_lin.reproj_errors_px.size());
          std::vector<double> sorted_reproj = apriltag_lin.reproj_errors_px;
          std::sort(sorted_reproj.begin(), sorted_reproj.end());
          const size_t p90_idx =
              std::min(sorted_reproj.size() - 1,
                       static_cast<size_t>(
                           0.9 * static_cast<double>(sorted_reproj.size())));
          apriltag_reproj_p90_px = sorted_reproj[p90_idx];
        }
        stats
            .add("vio_apriltag_localmap_reproj_mean_px",
                  apriltag_reproj_mean_px)
            .format("px");
        stats.add("vio_apriltag_localmap_reproj_p90_px", apriltag_reproj_p90_px)
            .format("px");
        stats
            .add("vio_apriltag_localmap_reproj_max_px",
                  apriltag_lin.reproj_error_max_px)
            .format("px");
        stats
            .add("vio_apriltag_localmap_error",
                  static_cast<double>(apriltag_lin.error))
            .format("none");

        linearizeFeatureLocalMap(aom, true, false, feature_localmap_lin);
        error_total += feature_localmap_lin.error;
        stats.add("linearizeFeatureLocalMap", t.reset()).format("ms");
        stats
            .add("vio_feature_localmap_points",
                 static_cast<double>(feature_localmap_points.size()))
            .format("count");
        stats
            .add("vio_feature_localmap_used",
                 static_cast<double>(feature_localmap_lin.used))
            .format("count");
        stats
            .add("vio_feature_localmap_gated",
                 static_cast<double>(feature_localmap_lin.gated))
            .format("count");

        if (!numerically_valid) {
          std::unordered_set<KeypointId> failed_landmarks;
          const size_t num_failed =
              lqr->getNumericalFailureLandmarks(failed_landmarks);
          stats_sums_
              .add("vio_numerical_failure_landmarks",
                   static_cast<double>(num_failed))
              .format("count");

          if (!failed_landmarks.empty()) {
            std::cerr << "Numerical failure during VIO linearization; removing "
                      << failed_landmarks.size() << " landmarks and skipping "
                      << "optimization for frame " << last_state_t_ns
                      << std::endl;
            for (const KeypointId lm_id : failed_landmarks) {
              if (lmdb.landmarkExists(lm_id)) lmdb.removeLandmark(lm_id);
            }
          } else {
            std::cerr << "Numerical failure during VIO linearization without "
                         "identifiable landmark; skipping optimization for "
                         "frame "
                      << last_state_t_ns << std::endl;
          }

          stats.add("optimize", timer_total.elapsed()).format("ms");
          stats_all_.merge_all(stats);
          stats_sums_.merge_sums(stats);
          return false;
        }

        //        // compute pose jacobian norm squared for Jacobian scaling
        //        if (scale_Jp) {
        //          Jp_column_norm2 = lqr->getJp_diag2();
        //          stats.add("getJp_diag2", t.reset()).format("ms");
        //        }

        //        // scale landmark jacobians
        //        if (scale_Jl) {
        //          lqr->scaleJl_cols();
        //          stats.add("scaleJl_cols", t.reset()).format("ms");
        //        }

        // marginalize points in place
        lqr->performQR();
        stats.add("performQR", t.reset()).format("ms");
      }

      if (config.vio_debug) {
        // TODO: num_points debug output missing
        std::cout << "[LINEARIZE] Error: " << error_total << " num points "
                  << std::endl;
        std::cout << "Iteration " << it << " " << error_total << std::endl;
      }

      // compute pose jacobian scaling
      //      VecX jacobian_scaling;
      //      if (scale_Jp) {
      //        // TODO: what about jacobian scaling for SC solver?

      //        // ceres uses 1.0 / (1.0 + sqrt(SquaredColumnNorm))
      //        // we use 1.0 / (eps + sqrt(SquaredColumnNorm))
      //        jacobian_scaling = (lqr_options.lb_options.jacobi_scaling_eps +
      //                            Jp_column_norm2.array().sqrt())
      //                               .inverse();
      //      }
      // if (config.vio_debug) {
      //   std::cout << "\t[INFO] Stage 1" << std::endl;
      //}

      // inner loop for backtracking in LM (still count as main iteration
      // though)
      for (int j = 0; it <= config.vio_max_iterations && !terminated; j++) {
        if (j > 0) {
          timer_iteration.reset();
          if (config.vio_debug) {
            std::cout << "Iteration " << it << ", backtracking" << std::endl;
          }
        }

        {
          // Timer t;

          // TODO: execution could be done staged

          //          // set (updated) damping for poses
          //          if (config.vio_lm_pose_damping_variant == 0) {
          //            lqr->setPoseDamping(lambda);
          //            stats.add("setPoseDamping", t.reset()).format("ms");
          //          }

          //          // scale landmark Jacobians only on the first inner
          //          iteration. if (scale_Jp && j == 0) {
          //            lqr->scaleJp_cols(jacobian_scaling);
          //            stats.add("scaleJp_cols", t.reset()).format("ms");
          //          }

          //          // set (updated) damping for landmarks
          //          if (config.vio_lm_landmark_damping_variant == 0) {
          //            lqr->setLandmarkDamping(lambda);
          //            stats.add("setLandmarkDamping", t.reset()).format("ms");
          //          }
        }

        // if (config.vio_debug) {
        //   std::cout << "\t[INFO] Stage 2 " << std::endl;
        // }

        VecX inc;
        {
          Timer t;

          // get dense reduced camera system
          MatX H;
          VecX b;

          lqr->get_dense_H_b(H, b);
          if (apriltag_lin.used > 0) {
            H += apriltag_lin.H;
            b += apriltag_lin.b;
          }
          if (feature_localmap_lin.used > 0) {
            H += feature_localmap_lin.H;
            b += feature_localmap_lin.b;
          }

          stats.add("get_dense_H_b", t.reset()).format("ms");

          int iter = 0;
          bool inc_valid = false;
          constexpr int max_num_iter = 3;

          while (iter < max_num_iter && !inc_valid) {
            VecX Hdiag_lambda = (H.diagonal() * lambda).cwiseMax(min_lambda);
            MatX H_copy = H;
            H_copy.diagonal() += Hdiag_lambda;

            Eigen::LDLT<Eigen::Ref<MatX>> ldlt(H_copy);
            inc = ldlt.solve(b);
            stats.add("solve", t.reset()).format("ms");

            if (!inc.array().isFinite().all()) {
              lambda = lambda_vee * lambda;
              lambda_vee *= vee_factor;
            } else {
              inc_valid = true;
            }
            iter++;
          }

          if (!inc_valid) {
            std::cerr << "Still invalid inc after " << max_num_iter
                      << " iterations." << std::endl;
          }
        }

        // backup state (then apply increment and check cost decrease)
        backup();

        // backsubstitute (with scaled pose increment)
        Scalar l_diff = 0;
        {
          // negate pose increment before point update
          inc = -inc;

          Timer t;
          l_diff = lqr->backSubstitute(inc);
          l_diff += computeApriltagLocalMapModelCostChange(apriltag_lin, inc);
          l_diff +=
              computeFeatureLocalMapModelCostChange(feature_localmap_lin, inc);
          stats.add("backSubstitute", t.reset()).format("ms");
        }

        // undo jacobian scaling before applying increment to poses
        //        if (scale_Jp) {
        //          inc.array() *= jacobian_scaling.array();
        //        }

        // apply increment to poses
        for (auto& [frame_id, state] : frame_poses) {
          int idx = aom.abs_order_map.at(frame_id).first;
          state.applyInc(inc.template segment<POSE_SIZE>(idx));
        }

        for (auto& [frame_id, state] : frame_states) {
          int idx = aom.abs_order_map.at(frame_id).first;
          state.applyInc(inc.template segment<POSE_VEL_BIAS_SIZE>(idx));
        }

        const bool visual_update_within_guard = visualUpdateWithinGuard();
        if (!visual_update_within_guard) {
          ++visual_update_guard_rejection_count;
        }

        // compute stepsize
        Scalar step_norminf = inc.array().abs().maxCoeff();

        // compute error update applying increment
        Scalar after_update_marg_prior_error = 0;
        Scalar after_update_vision_and_inertial_error = 0;

        {
          Timer t;
          if (!visual_update_within_guard) {
            after_update_vision_and_inertial_error =
                std::numeric_limits<Scalar>::infinity();
          } else {
            computeError(after_update_vision_and_inertial_error);
            computeMargPriorError(marg_data, after_update_marg_prior_error);

          Scalar after_update_imu_error = 0, after_bg_error = 0,
                 after_ba_error = 0;
          ScBundleAdjustmentBase<Scalar>::computeImuError(
              aom, after_update_imu_error, after_bg_error, after_ba_error,
              frame_states, imu_meas, gyro_bias_sqrt_weight.array().square(),
              accel_bias_sqrt_weight.array().square(), g);

          after_update_vision_and_inertial_error +=
              after_update_imu_error + after_bg_error + after_ba_error;

          ApriltagLocalMapLinearization apriltag_after_update;
          linearizeApriltagLocalMap(aom, false, false, apriltag_after_update);
          after_update_vision_and_inertial_error +=
              apriltag_after_update.error;
          FeatureLocalMapLinearization feature_after_update;
          linearizeFeatureLocalMap(aom, false, false, feature_after_update);
            after_update_vision_and_inertial_error +=
                feature_after_update.error;
          }

          stats.add("computerError2", t.reset()).format("ms");
        }

        Scalar after_error_total = after_update_vision_and_inertial_error +
                                   after_update_marg_prior_error;

        // check cost decrease compared to quadratic model cost
        Scalar f_diff;
        bool step_is_valid = false;
        bool step_is_successful = false;
        Scalar relative_decrease = 0;
        {
          // compute actual cost decrease
          f_diff = error_total - after_error_total;

          relative_decrease = f_diff / l_diff;

          if (config.vio_debug) {
            std::cout << "\t[EVAL] error: {:.4e}, f_diff {:.4e} l_diff {:.4e} "
                         "step_quality {:.2e} step_size {:.2e}\n"_format(
                             after_error_total, f_diff, l_diff,
                             relative_decrease, step_norminf);
          }

          // TODO: consider to remove assert. For now we want to test if we
          // even run into the l_diff <= 0 case ever in practice
          // BASALT_ASSERT_STREAM(l_diff > 0, "l_diff " << l_diff);

          // l_diff <= 0 is a theoretical possibility if the model cost change
          // is tiny and becomes numerically negative (non-positive). It might
          // not occur since our linear systems are not that big (compared to
          // large scale BA for example) and we also abort optimization quite
          // early and usually don't have large damping (== tiny step size).
          step_is_valid = l_diff > 0;
          step_is_successful = step_is_valid && relative_decrease > 0 &&
                               visual_update_within_guard;
        }

        double iteration_time = timer_iteration.elapsed();
        double cumulative_time = timer_total.elapsed();

        stats.add("iteration", iteration_time).format("ms");
        {
          basalt::MemoryInfo mi;
          if (get_memory_info(mi)) {
            stats.add("resident_memory", mi.resident_memory);
            stats.add("resident_memory_peak", mi.resident_memory_peak);
          }
        }

        if (step_is_successful) {
          BASALT_ASSERT(step_is_valid);

          if (config.vio_debug) {
            //          std::cout << "\t[ACCEPTED] lambda:" << lambda
            //                    << " Error: " << after_error_total <<
            //                    std::endl;

            std::cout << "\t[ACCEPTED] error: {:.4e}, lambda: {:.1e}, it_time: "
                         "{:.3f}s, total_time: {:.3f}s\n"
                         ""_format(after_error_total, lambda, iteration_time,
                                   cumulative_time);
          }

          lambda *= std::max<Scalar>(
              Scalar(1.0) / 3,
              1 - std::pow<Scalar>(2 * relative_decrease - 1, 3));
          lambda = std::max(min_lambda, lambda);

          lambda_vee = initial_vee;

          it++;

          // check function and parameter tolerance
          if ((f_diff > 0 && f_diff < Scalar(1e-6)) ||
              step_norminf < Scalar(1e-4)) {
            converged = true;
            terminated = true;
          }

          // stop inner lm loop
          break;
        } else {
          std::string reason = step_is_valid ? "REJECTED" : "INVALID";

          if (config.vio_debug) {
            //          std::cout << "\t[REJECTED] lambda:" << lambda
            //                    << " Error: " << after_error_total <<
            //                    std::endl;

            std::cout << "\t[{}] error: {}, lambda: {:.1e}, it_time:"
                         "{:.3f}s, total_time: {:.3f}s\n"
                         ""_format(reason, after_error_total, lambda,
                                   iteration_time, cumulative_time);
          }

          lambda = lambda_vee * lambda;
          lambda_vee *= vee_factor;

          //        lambda = std::max(min_lambda, lambda);
          //        lambda = std::min(max_lambda, lambda);

          restore();
          it++;
          it_rejected++;

          if (lambda > max_lambda) {
            terminated = true;
            message =
                "Solver did not converge and reached maximum damping lambda";
          }
        }
      }
    }

    stats.add("optimize", timer_total.elapsed()).format("ms");
    stats.add("num_it", it).format("count");
    stats.add("num_it_rejected", it_rejected).format("count");
    stats
        .add("vio_visual_update_guard_rejections",
              static_cast<double>(visual_update_guard_rejection_count -
                                  visual_guard_rejections_before))
        .format("count");

    // TODO: call filterOutliers at least once (also for CG version)

    stats_all_.merge_all(stats);
    stats_sums_.merge_sums(stats);

    if (config.vio_debug) {
      if (!converged) {
        if (terminated) {
          std::cout << "Solver terminated early after {} iterations: {}"_format(
              it, message);
        } else {
          std::cout
              << "Solver did not converge after maximum number of {} iterations"_format(
                     it);
        }
      }

      stats.print();

      std::cout << "=================================" << std::endl;
    }
  }

  return true;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::optimize_and_marg(
    const std::map<int64_t, int>& num_points_connected,
    const std::unordered_set<KeypointId>& lost_landmaks) {
  if (optimize()) {
    marginalize(num_points_connected, lost_landmaks);
  }
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::debug_finalize() {
  std::cout << "=== stats all ===\n";
  stats_all_.print();
  std::cout << "=== stats sums ===\n";
  stats_sums_.print();
  writeCanonicalTagRegistry();

  // save files
  stats_all_.save_json("stats_all.json");
  stats_sums_.save_json("stats_sums.json");
}

// //////////////////////////////////////////////////////////////////
// instatiate templates

#ifdef BASALT_INSTANTIATIONS_DOUBLE
template class SqrtKeypointVioEstimator<double>;
#endif

#ifdef BASALT_INSTANTIATIONS_FLOAT
template class SqrtKeypointVioEstimator<float>;
#endif

}  // namespace basalt
