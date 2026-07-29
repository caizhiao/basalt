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
#include <bitset>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <basalt/imu/preintegration.h>
#include <basalt/utils/time_utils.hpp>

#include <basalt/vi_estimator/orb_style_vio_initializer.h>
#include <basalt/vi_estimator/sqrt_ba_base.h>
#include <basalt/vi_estimator/vio_estimator.h>

#include <basalt/imu/preintegration.h>

namespace basalt {

class ApriltagDetectionCache;
class ApriltagDetector;

template <class Scalar_>
class SqrtKeypointVioEstimator : public VioEstimatorBase,
                                 public SqrtBundleAdjustmentBase<Scalar_> {
 public:
  using Scalar = Scalar_;

  typedef std::shared_ptr<SqrtKeypointVioEstimator> Ptr;

  static const int N = 9;
  using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
  using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
  using Vec4 = Eigen::Matrix<Scalar, 4, 1>;
  using VecN = Eigen::Matrix<Scalar, N, 1>;
  using VecX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
  using MatN3 = Eigen::Matrix<Scalar, N, 3>;
  using MatX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using SE3 = Sophus::SE3<Scalar>;

  using typename SqrtBundleAdjustmentBase<Scalar>::RelLinData;
  using typename SqrtBundleAdjustmentBase<Scalar>::AbsLinData;

  using BundleAdjustmentBase<Scalar>::computeError;
  using BundleAdjustmentBase<Scalar>::get_current_points;
  using BundleAdjustmentBase<Scalar>::computeDelta;
  using BundleAdjustmentBase<Scalar>::computeProjections;
  using BundleAdjustmentBase<Scalar>::triangulate;
  using BundleAdjustmentBase<Scalar>::backup;
  using BundleAdjustmentBase<Scalar>::restore;
  using BundleAdjustmentBase<Scalar>::getPoseStateWithLin;
  using BundleAdjustmentBase<Scalar>::computeModelCostChange;

  using SqrtBundleAdjustmentBase<Scalar>::linearizeHelper;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeAbsHelper;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeRel;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeAbs;
  using SqrtBundleAdjustmentBase<Scalar>::updatePoints;
  using SqrtBundleAdjustmentBase<Scalar>::updatePointsAbs;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeMargPrior;
  using SqrtBundleAdjustmentBase<Scalar>::computeMargPriorError;
  using SqrtBundleAdjustmentBase<Scalar>::computeMargPriorModelCostChange;
  using SqrtBundleAdjustmentBase<Scalar>::checkNullspace;
  using SqrtBundleAdjustmentBase<Scalar>::checkEigenvalues;

  SqrtKeypointVioEstimator(const Eigen::Vector3d& g,
                           const basalt::Calibration<double>& calib,
                           const VioConfig& config);

  void initialize(int64_t t_ns, const Sophus::SE3d& T_w_i,
                  const Eigen::Vector3d& vel_w_i, const Eigen::Vector3d& bg,
                  const Eigen::Vector3d& ba) override;

  void initialize(const Eigen::Vector3d& bg,
                  const Eigen::Vector3d& ba) override;

  virtual ~SqrtKeypointVioEstimator() { maybe_join(); }

  inline void maybe_join() override {
    if (processing_thread) {
      processing_thread->join();
      processing_thread.reset();
    }
  }

  void addIMUToQueue(const ImuData<double>::Ptr& data) override;
  void addVisionToQueue(const OpticalFlowResult::Ptr& data) override;

  typename ImuData<Scalar>::Ptr popFromImuDataQueue();

  bool measure(const OpticalFlowResult::Ptr& opt_flow_meas,
               const typename IntegratedImuMeasurement<Scalar>::Ptr& meas);

  // int64_t propagate();
  // void addNewState(int64_t data_t_ns);

  void optimize_and_marg(const std::map<int64_t, int>& num_points_connected,
                         const std::unordered_set<KeypointId>& lost_landmaks);

  void marginalize(const std::map<int64_t, int>& num_points_connected,
                   const std::unordered_set<KeypointId>& lost_landmaks);
  bool optimize();

  void queueFinalizedPose(int64_t t_ns, const SE3& T_w_i);
  void publishFinalizedPosesBefore(int64_t oldest_active_t_ns);
  void publishAllFinalizedPoses();

  void debug_finalize() override;
  void setDebugOutputDir(const std::string& path) override;

  void logMargNullspace();
  Eigen::VectorXd checkMargNullspace() const;
  Eigen::VectorXd checkMargEigenvalues() const;

  int64_t get_t_ns() const {
    return frame_states.at(last_state_t_ns).getState().t_ns;
  }
  const SE3& get_T_w_i() const {
    return frame_states.at(last_state_t_ns).getState().T_w_i;
  }
  const Vec3& get_vel_w_i() const {
    return frame_states.at(last_state_t_ns).getState().vel_w_i;
  }

  const PoseVelBiasState<Scalar>& get_state() const {
    return frame_states.at(last_state_t_ns).getState();
  }
  PoseVelBiasState<Scalar> get_state(int64_t t_ns) const {
    PoseVelBiasState<Scalar> state;

    auto it = frame_states.find(t_ns);

    if (it != frame_states.end()) {
      return it->second.getState();
    }

    auto it2 = frame_poses.find(t_ns);
    if (it2 != frame_poses.end()) {
      state.T_w_i = it2->second.getPose();
    }

    return state;
  }

  void setMaxStates(size_t val) override { max_states = val; }
  void setMaxKfs(size_t val) override { max_kfs = val; }

  Eigen::aligned_vector<SE3> getFrameStates() const {
    Eigen::aligned_vector<SE3> res;

    for (const auto& kv : frame_states) {
      res.push_back(kv.second.getState().T_w_i);
    }

    return res;
  }

  Eigen::aligned_vector<SE3> getFramePoses() const {
    Eigen::aligned_vector<SE3> res;

    for (const auto& kv : frame_poses) {
      res.push_back(kv.second.getPose());
    }

    return res;
  }

  Eigen::aligned_map<int64_t, SE3> getAllPosesMap() const {
    Eigen::aligned_map<int64_t, SE3> res;

    for (const auto& kv : frame_poses) {
      res[kv.first] = kv.second.getPose();
    }

    for (const auto& kv : frame_states) {
      res[kv.first] = kv.second.getState().T_w_i;
    }

    return res;
  }

  Sophus::SE3d getT_w_i_init() override {
    return T_w_i_init.template cast<double>();
  }

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

 private:
  using BundleAdjustmentBase<Scalar>::frame_poses;
  using BundleAdjustmentBase<Scalar>::frame_states;
  using BundleAdjustmentBase<Scalar>::lmdb;
  using BundleAdjustmentBase<Scalar>::obs_std_dev;
  using BundleAdjustmentBase<Scalar>::huber_thresh;
  using BundleAdjustmentBase<Scalar>::calib;

  struct InitQualityStats {
    size_t frame_count = 0;
    size_t imu_sample_count = 0;
    double window_s = 0.0;
    size_t tracks_total = 0;
    size_t tracks_with_min_length = 0;
    Scalar median_parallax_px = 0;
    std::vector<size_t> tracks_by_cam;
    std::vector<size_t> tracks_with_min_length_by_cam;
    std::vector<Scalar> median_parallax_by_cam;
    std::vector<Scalar> median_track_length_by_cam;
    std::vector<double> camera_score_by_cam;
    std::vector<char> camera_active_by_cam;
    size_t active_camera_count = 0;
    int reference_cam = -1;
    std::vector<int64_t> selected_keyframe_t_ns;
    std::string reject_reason;
  };

  struct InitBootstrap {
    bool accepted = false;
    bool static_bootstrap = false;
    bool metric_bootstrap = false;
    int64_t t_ns = 0;
    SE3 T_w_i = SE3();
    size_t imu_sample_count = 0;
    Vec3 accel_mean = Vec3::Zero();
    Vec3 gyro_mean = Vec3::Zero();
    Vec3 accel_std = Vec3::Zero();
    Vec3 gyro_std = Vec3::Zero();
    Vec3 vel_w_i = Vec3::Zero();
    Vec3 bg = Vec3::Zero();
    Vec3 ba = Vec3::Zero();
  };

  struct InitLandmarkCandidate {
    KeypointId lm_id = 0;
    int64_t frame_id = 0;
    size_t cam_id = 0;
    Scalar inv_dist_visual = 0;
    Vec4 p_w_visual = Vec4::Zero();
    std::vector<TimeCamId> observations;
    size_t observation_count = 0;
    double reprojection_rmse_px = 0.0;
  };

  struct PendingInitLandmark {
    size_t cam_id = 0;
    Scalar inv_dist = 0;
    size_t observation_count = 0;
    double reprojection_rmse_px = 0.0;
  };

  struct InitRelativePoseDebug {
    size_t idx0 = 0;
    size_t idx1 = 0;
    int64_t t0_ns = 0;
    int64_t t1_ns = 0;
    int cam_id = -1;
    size_t matches = 0;
    size_t inliers = 0;
    size_t cheirality_positive = 0;
    size_t cheirality_positive_flipped = 0;
    double rotation_deg = 0.0;
    double parallax_median_px = 0.0;
    double parallax_median_deg = 0.0;
    double reprojection_rmse_px = 0.0;
    double reprojection_p95_px = 0.0;
    bool accepted = false;
  };

  struct CachedInitRelativePose {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool accepted = false;
    SE3 T_i0_i1 = SE3();
    size_t inlier_count = 0;
    InitRelativePoseDebug debug;
  };

  struct InitReprojectionDebug {
    KeypointId lm_id = 0;
    int cam_id = -1;
    int64_t host_t_ns = 0;
    int64_t target_t_ns = 0;
    size_t host_kf_idx = 0;
    size_t target_kf_idx = 0;
    double host_x = 0.0;
    double host_y = 0.0;
    double target_x = 0.0;
    double target_y = 0.0;
    double proj_host_x = 0.0;
    double proj_host_y = 0.0;
    double proj_target_x = 0.0;
    double proj_target_y = 0.0;
    double host_error_px = 0.0;
    double target_error_px = 0.0;
    double depth_host = 0.0;
    double depth_target = 0.0;
    size_t observation_count = 0;
  };

  struct VisualRigInitResult {
    bool accepted = false;
    std::string reject_reason;
    size_t pose_count = 0;
    size_t relative_pose_inliers = 0;
    size_t landmark_count = 0;
    size_t positive_depth_count = 0;
    size_t depth_test_count = 0;
    double positive_depth_ratio = 0.0;
    double reprojection_rmse_px = 0.0;
    double reprojection_p50_px = 0.0;
    double reprojection_p95_px = 0.0;
    double reprojection_p99_px = 0.0;
    size_t visual_ba_inlier_count = 0;
    size_t visual_ba_outlier_count = 0;
    std::vector<size_t> landmarks_by_cam;
    std::vector<double> reprojection_rmse_by_cam;
    std::vector<double> reprojection_errors_px;
    std::vector<InitRelativePoseDebug> relative_pose_debug;
    std::vector<InitReprojectionDebug> reprojection_debug;
    std::vector<InitLandmarkCandidate> landmark_candidates;
    Eigen::aligned_map<int64_t, SE3> T_w_i_by_t_ns;
    int reference_cam = -1;
    double score = std::numeric_limits<double>::infinity();
  };

  struct InitApriltagObservation {
    int64_t t_ns = 0;
    size_t cam_id = 0;
    int tag_id = -1;
    double tag_size_m = 0.0;
    std::array<Vec2, 4> corners_px;
    SE3 T_c_tag = SE3();
    double reprojection_rmse_px = 0.0;
  };

  struct InitApriltagResult {
    bool accepted = false;
    std::string reject_reason;
    double scale = 0.0;
    double scale_residual = 0.0;
    double pose_residual = 0.0;
    size_t observation_count = 0;
    size_t frame_count = 0;
    int primary_tag_id = -1;
    std::vector<int> tag_ids;
    Eigen::aligned_map<int, SE3> T_w_tag_by_id;
  };

  struct InitApriltagDetectionStats {
    size_t cache_hits = 0;
    size_t detections = 0;
    size_t unmapped = 0;
    size_t unproject_failed = 0;
    size_t pnp_failed = 0;
    size_t projection_failed = 0;
    size_t rmse_rejected = 0;
    size_t accepted = 0;
    int64_t last_log_t_ns = 0;
  };

  struct ApriltagLocalMapCorner {
    int tag_id = -1;
    int corner_idx = -1;
    Vec3 p_w = Vec3::Zero();
  };

  struct ApriltagLocalMapObservation {
    int64_t t_ns = 0;
    size_t cam_id = 0;
    int tag_id = -1;
    int corner_idx = -1;
    Vec2 corner_px = Vec2::Zero();
  };

  struct CanonicalTagSample {
    int64_t t_ns = 0;
    size_t cam_id = 0;
    SE3 T_w_tag;
    double pnp_rmse_px = std::numeric_limits<double>::infinity();

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  struct ApriltagLocalMapLinearization {
    MatX H;
    VecX b;
    MatX J;
    VecX r;
    Scalar error = 0;
    size_t frames = 0;
    size_t observations = 0;
    size_t used = 0;
    size_t gated = 0;
    size_t project_failed = 0;
    size_t tag_groups = 0;
    size_t tag_groups_used = 0;
    size_t tag_groups_rejected = 0;
    size_t tag_groups_incomplete = 0;
    double reproj_error_sum_px = 0.0;
    double reproj_error_max_px = 0.0;
    std::vector<double> reproj_errors_px;
  };

  struct TrackDescriptorObservation {
    TimeCamId tcid;
    std::bitset<256> descriptor;
  };

  struct FeatureLocalMapPoint {
    size_t id = 0;
    Vec3 p_w = Vec3::Zero();
    std::bitset<256> descriptor;
    int64_t source_t_ns = 0;
    size_t observation_count = 0;
    double reprojection_rmse_px = 0.0;
    double descriptor_median_hamming = 0.0;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  struct FeatureLocalMapObservation {
    int64_t t_ns = 0;
    size_t cam_id = 0;
    size_t point_id = 0;
    Vec2 point_px = Vec2::Zero();
  };

  struct FeatureLocalMapLinearization {
    MatX H;
    VecX b;
    MatX J;
    VecX r;
    Scalar error = 0;
    size_t frames = 0;
    size_t observations = 0;
    size_t used = 0;
    size_t gated = 0;
    size_t project_failed = 0;
    std::vector<double> reproj_errors_px;
  };

  struct ApriltagLocalMapPoseDiagnostics {
    size_t frames = 0;
    size_t samples = 0;
    size_t pnp_failed = 0;
    size_t pnp_rmse_rejected = 0;
    size_t projection_failed = 0;
    double trans_error_sum_m = 0.0;
    double trans_error_max_m = 0.0;
    double rot_error_sum_deg = 0.0;
    double rot_error_max_deg = 0.0;
    double pnp_rmse_sum_px = 0.0;
    double pnp_rmse_max_px = 0.0;
    double pnp_norm_rmse_sum = 0.0;
    double pnp_norm_rmse_max = 0.0;
  };

  struct InitMetricResult {
    bool accepted = false;
    std::string reject_reason;
    int64_t t_ns = 0;
    SE3 T_w_i = SE3();
    Vec3 vel_w_i = Vec3::Zero();
    Vec3 bg = Vec3::Zero();
    Vec3 ba = Vec3::Zero();
    Vec3 gravity_visual_w = Vec3::Zero();
    double scale = 0.0;
    double gravity_norm = 0.0;
    double gravity_error = 0.0;
    double residual = 0.0;
    double condition = 0.0;
    double nonlinear_residual = 0.0;
    double nonlinear_step_norm = 0.0;
    size_t nonlinear_iterations = 0;
    size_t interval_count = 0;
    InitApriltagResult apriltag;
    std::unordered_map<KeypointId, PendingInitLandmark> pending_landmarks;
    Eigen::aligned_map<int64_t, SE3> T_w_i_by_t_ns;
    Eigen::aligned_map<int64_t, Vec3> vel_w_i_by_t_ns;
    std::vector<int64_t> backend_keyframe_t_ns;
  };

  bool useBufferedInit() const;
  bool useOrbStyleVioInit() const;
  void appendInitImuSamples(
      const std::vector<typename ImuData<Scalar>::Ptr>& samples);
  void appendInitFrame(const OpticalFlowResult::Ptr& frame);
  void trimInitBuffers(int64_t newest_t_ns);
  void ensureInitApriltagsForKeyframes();
  void detectInitApriltags(const OpticalFlowResult::Ptr& frame);
  bool isApriltagCamAllowed(size_t cam_id) const;
  void buildApriltagLocalMap(const InitApriltagResult& apriltag_result);
  bool isCanonicalTagId(int tag_id) const;
  bool canonicalSecondGeometryValid(const SE3& T_w_tag) const;
  void addCanonicalTagToLocalMap(int tag_id, const SE3& T_w_tag,
                                 int64_t registered_t_ns,
                                 const std::string& source);
  bool updatePendingCanonicalTag(int tag_id, int64_t t_ns, size_t cam_id,
                                 const SE3& T_w_tag);
  bool updatePendingApriltagTag(int tag_id, int64_t t_ns, size_t cam_id,
                                 const SE3& T_w_tag, double pnp_rmse_px);
  void writeCanonicalTagRegistry() const;
  void writeApriltagLocalMapRegistry() const;
  void writeApriltagLocalMapDebugCsv() const;
  void appendApriltagLocalMapObservations(
      const OpticalFlowResult::Ptr& active_opt_flow_meas);
  void linearizeApriltagLocalMap(const AbsOrderMap& aom,
                                 bool build_normal_equations,
                                 bool build_sqrt_system,
                                 ApriltagLocalMapLinearization& lin) const;
  Scalar computeApriltagLocalMapModelCostChange(
      const ApriltagLocalMapLinearization& lin, const VecX& inc) const;
  bool estimateApriltagT_c_tagFromCorners(
      size_t cam_id, double tag_size_m, const std::array<Vec2, 4>& corners_px,
      SE3& T_c_tag, double& reprojection_rmse_px,
      double* normalized_rmse = nullptr, int* solution_count = nullptr,
      int* best_solution_idx = nullptr) const;
  void computeApriltagCornerVisualization(
      int64_t t_ns,
      std::vector<Eigen::aligned_vector<ApriltagCornerVisualization>>&
          apriltag_corners) const;
  void updateApriltagLocalMapPoseDiagnostics(int64_t current_t_ns);
  MapperFeatureFrame::Ptr ensureMapperFeatureFrame(
      const OpticalFlowResult::Ptr& frame, bool record_track_descriptors);
  void recordFeatureTrackDescriptors(const OpticalFlowResult::Ptr& frame);
  void appendFeatureLocalMapObservations(
      const OpticalFlowResult::Ptr& frame,
      const MapperFeatureFrame::Ptr& mapper_features);
  void promoteFeatureLocalMap(
      const std::set<int64_t>& poses_to_marg,
      const std::unordered_set<KeypointId>& lost_landmarks);
  void pruneFeatureLocalMap(const Vec3& current_position_w);
  void linearizeFeatureLocalMap(const AbsOrderMap& aom,
                                bool build_normal_equations,
                                bool build_sqrt_system,
                                FeatureLocalMapLinearization& lin) const;
  Scalar computeFeatureLocalMapModelCostChange(
      const FeatureLocalMapLinearization& lin, const VecX& inc) const;
  InitQualityStats computeInitQualityStats() const;
  bool computeInitImuMean(double window_s, int64_t t_ns, Vec3& accel_mean,
                          Vec3& gyro_mean, size_t& sample_count) const;
  InitBootstrap computeStaticInitBootstrap(int64_t t_ns,
                                           const Vec3& fallback_bg,
                                           const Vec3& fallback_ba) const;
  InitBootstrap computeInitBootstrap(const OpticalFlowResult::Ptr& curr_frame,
                                     const Vec3& fallback_bg,
                                     const Vec3& fallback_ba);
  bool estimateVisualRelativePose(size_t idx0, size_t idx1, int cam_id,
                                  SE3& T_i0_i1, size_t& inlier_count,
                                  InitRelativePoseDebug* debug = nullptr) const;
  bool estimateVisualRelativePoseUncached(size_t idx0, size_t idx1, int cam_id,
                                          SE3& T_i0_i1, size_t& inlier_count,
                                          InitRelativePoseDebug* debug) const;
  bool integrateInitImuInterval(int64_t start_t_ns, int64_t end_t_ns,
                                const Vec3& bg, const Vec3& ba,
                                IntegratedImuMeasurement<Scalar>& meas) const;
  VisualRigInitResult computeVisualRigInit(int reference_cam,
                                            bool reference_cam_only) const;
  InitMetricResult computeMetricInit(const VisualRigInitResult& visual_result,
                                     const Vec3& fallback_bg,
                                     const Vec3& fallback_ba) const;
  InitApriltagResult computeApriltagInit(
      const VisualRigInitResult& visual_result) const;
  bool refineMetricInitWithApriltags(InitMetricResult& metric_result) const;
  bool refineOrbStyleInertialInit(
      const VisualRigInitResult& visual_result,
      const std::vector<int64_t>& t_ns,
      const Eigen::aligned_vector<IntegratedImuMeasurement<Scalar>>& intervals,
      double& scale, Vec3& gravity_visual_w,
      Eigen::aligned_map<int64_t, Vec3>& vel_w_i_by_t_ns, Vec3& bg, Vec3& ba,
      const InitApriltagResult* apriltag_result, double& residual,
      double& condition, double& step_norm, size_t& iteration_count) const;
  void writeOrbStyleInertialDebugCsv(const InitMetricResult& result,
                                     int cam_id) const;
  void runOrbStyleInitialFullBa();
  void recordVisualInitDiagnostics(const VisualRigInitResult& result,
                                   int cam_id);
  void writeVisualInitDebugCsv(const VisualRigInitResult& result, int cam_id);
  bool setupInitialWindowState(const InitMetricResult& metric_result,
                               size_t imu_init_count, const Vec3& accel_init,
                               const Vec3& gyro_mean);
  bool isBackendCompatibleLandmarkHost(int64_t host_t_ns) const;
  size_t injectInitWindowLandmarks(const InitMetricResult& metric_result);
  size_t injectPendingInitLandmarks(
      const OpticalFlowResult::Ptr& active_opt_flow_meas);
  void setupInitialState(int64_t t_ns, const SE3& T_w_i, const Vec3& vel_w_i,
                         const Vec3& bg, const Vec3& ba, size_t imu_init_count,
                         const Vec3& accel_init, const Vec3& gyro_mean,
                         bool static_bootstrap);
  bool visualUpdateWithinGuard() const;

 private:
  bool take_kf;
  int frames_after_kf;
  std::set<int64_t> kf_ids;

  int64_t last_state_t_ns;
  Eigen::aligned_map<int64_t, IntegratedImuMeasurement<Scalar>> imu_meas;

  const Vec3 g;

  // Input

  Eigen::aligned_map<int64_t, OpticalFlowResult::Ptr> prev_opt_flow_res;
  std::map<int64_t, MapperFeatureFrame::Ptr> mapper_feature_frames;
  Eigen::aligned_map<int64_t, SE3> finalized_poses_pending;
  int64_t last_finalized_pose_t_ns = std::numeric_limits<int64_t>::min();

  std::map<int64_t, int> num_points_kf;

  // Marginalization
  MargLinData<Scalar> marg_data;

  // Recursive prior used only for marg-data exported to Mapper. When
  // configured, this follows the same visual/IMU/AprilTag marginalization as
  // marg_data but intentionally omits descriptor LocalMap constraints.
  MargLinData<Scalar> mapper_export_marg_data;

  // Used only for debug and log purporses.
  MargLinData<Scalar> nullspace_marg_data;

  Vec3 gyro_bias_sqrt_weight, accel_bias_sqrt_weight;

  size_t max_states;
  size_t max_kfs;

  SE3 T_w_i_init;

  bool initialized;
  bool opt_started;
  size_t measure_frame_counter;
  int64_t init_state_t_ns;
  Vec3 init_vel_w_i;
  Vec3 init_bg;
  Vec3 init_ba;

  std::deque<OpticalFlowResult::Ptr> init_frame_buffer;
  std::deque<OpticalFlowResult::Ptr> init_keyframe_buffer;
  std::deque<typename ImuData<Scalar>::Ptr> init_imu_buffer;
  std::deque<InitApriltagObservation> init_apriltag_observations;
  InitApriltagDetectionStats init_apriltag_detection_stats;
  std::set<std::pair<int64_t, size_t>> init_apriltag_processed_frames;
  std::shared_ptr<ApriltagDetectionCache> init_apriltag_cache;
  std::shared_ptr<ApriltagDetector> init_apriltag_detector;
  size_t init_input_frame_counter = 0;
  size_t init_last_attempt_frame = 0;
  bool init_has_attempt = false;
  std::string init_last_failure_stage;
  std::vector<int64_t> init_last_keyframe_signature;
  bool init_write_accepted_debug = false;
  using InitRelativePoseCacheKey = std::tuple<int, int64_t, int64_t>;
  mutable std::map<InitRelativePoseCacheKey,
                   std::shared_ptr<CachedInitRelativePose>>
      init_relative_pose_cache;
  mutable std::mutex init_relative_pose_cache_mutex;
  mutable std::mutex init_apriltag_detection_mutex;
  std::unordered_map<KeypointId, std::vector<TrackDescriptorObservation>>
      feature_track_descriptors;
  std::set<int64_t> feature_descriptor_keyframes;
  Eigen::aligned_map<size_t, FeatureLocalMapPoint> feature_localmap_points;
  std::map<int64_t, std::vector<FeatureLocalMapObservation>>
      feature_localmap_observations;
  size_t next_feature_localmap_point_id = 0;
  Eigen::aligned_vector<VioMapperTrack> pending_mapper_track_exports;
  int64_t next_vio_mapper_export_id = 0;
  std::map<std::pair<int, int>, ApriltagLocalMapCorner>
      apriltag_localmap_corners;
  Eigen::aligned_map<int, SE3> apriltag_localmap_tag_poses;
  std::map<int, Eigen::aligned_vector<CanonicalTagSample>>
      apriltag_canonical_pending_samples;
  std::map<int, Eigen::aligned_vector<CanonicalTagSample>>
      apriltag_localmap_pending_samples;
  std::map<int, size_t> apriltag_localmap_registration_frame_counts;
  std::map<int, std::map<size_t, size_t>>
      apriltag_localmap_registration_camera_counts;
  std::map<int, int64_t> apriltag_canonical_registered_t_ns;
  std::map<int, std::string> apriltag_canonical_sources;
  int apriltag_canonical_primary_id = -1;
  size_t apriltag_canonical_reference_cam = 0;
  bool apriltag_canonical_reference_cam_valid = false;
  size_t apriltag_canonical_rejected_id_count = 0;
  size_t apriltag_canonical_rejected_position_count = 0;
  size_t apriltag_canonical_rejected_geometry_count = 0;
  size_t apriltag_canonical_pnp_failed_count = 0;
  std::map<int64_t, std::vector<ApriltagLocalMapObservation>>
      apriltag_localmap_observations;
  int64_t apriltag_localmap_pose_last_log_t_ns = 0;
  std::vector<char> init_active_cams;
  std::vector<char> backend_active_cams;
  std::vector<int> camera_reliable_streak;
  std::vector<int> camera_unreliable_streak;
  std::vector<double> camera_reliability;
  std::unordered_map<KeypointId, Scalar> track_static_probability;
  bool visual_coasting = false;
  int64_t visual_coast_start_t_ns = 0;
  size_t visual_coast_frame_count = 0;
  size_t visual_recovery_frame_count = 0;
  PoseVelBiasState<Scalar> visual_guard_reference_state;
  bool visual_guard_reference_valid = false;
  size_t visual_update_guard_rejection_count = 0;
  int init_reference_cam = -1;
  VisualRigInitResult init_visual_result;
  InitMetricResult init_metric_result;
  std::unordered_map<KeypointId, PendingInitLandmark> pending_init_landmarks;
  std::string debug_output_dir;
  bool init_visual_debug_header_written = false;

  VioConfig config;
  FeatureMask mapper_feature_mask;

  constexpr static Scalar vee_factor = Scalar(2.0);
  constexpr static Scalar initial_vee = Scalar(2.0);
  Scalar lambda, min_lambda, max_lambda, lambda_vee;

  std::shared_ptr<std::thread> processing_thread;

  // timing and stats
  ExecutionStats stats_all_;
  ExecutionStats stats_sums_;
};
}  // namespace basalt
