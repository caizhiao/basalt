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
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/utils/common_types.h>
#include <basalt/utils/nfr.h>
#include <basalt/vi_estimator/sc_ba_base.h>
#include <basalt/vi_estimator/vio_estimator.h>

#include <tbb/concurrent_unordered_map.h>
#include <tbb/concurrent_vector.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

namespace basalt {

struct ApriltagDetection;

template <size_t N>
class HashBow;

struct MapperApriltagObservation {
  int64_t t_ns = 0;
  size_t cam_id = 0;
  int tag_id = -1;
  double tag_size_m = 0.0;
  std::array<Eigen::Vector2d, 4> corners_px;
  Sophus::SE3d T_c_tag;
  double init_reproj_rmse_px = 0.0;
  double observed_perimeter_px = 0.0;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

struct MapperApriltagState {
  double size_m = 0.0;
  Sophus::SE3d T_w_tag;
  Sophus::SE3d backup_T_w_tag;
  size_t observation_count = 0;
  size_t frame_count = 0;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

struct MapperOptimizationOptions {
  double visual_weight = 1.0;
  bool use_visual = true;
  bool anchor_first_pose = false;
  double apriltag_weight = 1.0;
  double apriltag_huber_thresh_px = -1.0;
  double prior_weight = 1.0;
  double prior_huber_thresh = 0.0;
  int fixed_apriltag_id = -1;
};

struct VioPoseGraphStats {
  size_t packet_count = 0;
  size_t track_count = 0;
  size_t observation_count = 0;
  size_t indexed_frames = 0;
  size_t candidate_pairs = 0;
  size_t pnp_attempts = 0;
  size_t pnp_accepted = 0;
  size_t unconfirmed_proposals = 0;
  size_t loop_factor_count = 0;
};

struct MapperMatchStats {
  size_t candidate_pairs = 0;
  size_t descriptor_matches = 0;
  size_t accepted_pairs = 0;
  size_t inlier_matches = 0;
  size_t pose_gate_rejected_pairs = 0;
};

struct MapperPriorChainStats {
  size_t original_factor_count = 0;
  size_t chain_factor_count = 0;
  size_t covariance_factor_count = 0;
  size_t reversed_factor_count = 0;
  size_t fallback_factor_count = 0;
};

struct MapperTrackStaticScore {
  size_t evidence_count = 0;
  size_t consistent_count = 0;
  double static_weight = 1.0;
  bool sufficient_evidence = false;
  bool rejected = false;
};

struct MapperDynamicTrackStats {
  size_t evaluated = 0;
  size_t insufficient = 0;
  size_t rejected = 0;
  size_t weighted = 0;
  size_t static_tracks = 0;
};

class NfrMapper : public ScBundleAdjustmentBase<double> {
 public:
  using Scalar = double;

  using Ptr = std::shared_ptr<NfrMapper>;

  template <class AccumT>
  struct MapperLinearizeAbsReduce
      : public ScBundleAdjustmentBase<Scalar>::LinearizeAbsReduce<AccumT> {
    using RollPitchFactorConstIter =
        Eigen::aligned_vector<RollPitchFactor>::const_iterator;
    using RelPoseFactorConstIter =
        Eigen::aligned_vector<RelPoseFactor>::const_iterator;
    using RelLinDataConstIter =
        Eigen::aligned_vector<RelLinData>::const_iterator;

    MapperLinearizeAbsReduce(
        AbsOrderMap& aom,
        const Eigen::aligned_map<int64_t, PoseStateWithLin<Scalar>>*
            frame_poses,
        double prior_weight, double prior_huber_thresh)
        : ScBundleAdjustmentBase<Scalar>::LinearizeAbsReduce<AccumT>(aom),
          prior_weight(prior_weight),
          prior_huber_thresh(prior_huber_thresh),
          frame_poses(frame_poses) {
      this->accum.reset(aom.total_size);
      roll_pitch_error = 0;
      rel_error = 0;
    }

    MapperLinearizeAbsReduce(const MapperLinearizeAbsReduce& other, tbb::split)
        : ScBundleAdjustmentBase<Scalar>::LinearizeAbsReduce<AccumT>(other.aom),
          prior_weight(other.prior_weight),
          prior_huber_thresh(other.prior_huber_thresh),
          frame_poses(other.frame_poses) {
      this->accum.reset(this->aom.total_size);
      roll_pitch_error = 0;
      rel_error = 0;
    }

    void join(MapperLinearizeAbsReduce& rhs) {
      this->accum.join(rhs.accum);
      roll_pitch_error += rhs.roll_pitch_error;
      rel_error += rhs.rel_error;
    }

    void operator()(const tbb::blocked_range<RelLinDataConstIter>& range) {
      for (const RelLinData& rld : range) {
        Eigen::MatrixXd rel_H;
        Eigen::VectorXd rel_b;
        linearizeRel(rld, rel_H, rel_b);

        linearizeAbs(rel_H, rel_b, rld, this->aom, this->accum);
      }
    }

    void operator()(const tbb::blocked_range<RollPitchFactorConstIter>& range) {
      for (const RollPitchFactor& rpf : range) {
        const Sophus::SE3d& pose = frame_poses->at(rpf.t_ns).getPose();

        int idx = this->aom.abs_order_map.at(rpf.t_ns).first;

        Eigen::Matrix<double, 2, POSE_SIZE> J;
        Sophus::Vector2d res = basalt::rollPitchError(pose, rpf.R_w_i_meas, &J);

        const double squared_error = res.transpose() * rpf.cov_inv * res;
        const double robust_weight = priorRobustWeight(squared_error);
        const Eigen::Matrix2d weighted_information =
            prior_weight * robust_weight * rpf.cov_inv;
        this->accum.template addH<POSE_SIZE, POSE_SIZE>(
            idx, idx, J.transpose() * weighted_information * J);
        this->accum.template addB<POSE_SIZE>(
            idx, J.transpose() * weighted_information * res);

        roll_pitch_error += priorRobustCost(squared_error);
      }
    }

    void operator()(const tbb::blocked_range<RelPoseFactorConstIter>& range) {
      for (const RelPoseFactor& rpf : range) {
        const Sophus::SE3d& pose_i = frame_poses->at(rpf.t_i_ns).getPose();
        const Sophus::SE3d& pose_j = frame_poses->at(rpf.t_j_ns).getPose();

        int idx_i = this->aom.abs_order_map.at(rpf.t_i_ns).first;
        int idx_j = this->aom.abs_order_map.at(rpf.t_j_ns).first;

        Sophus::Matrix6d Ji, Jj;
        Sophus::Vector6d res =
            basalt::relPoseError(rpf.T_i_j, pose_i, pose_j, &Ji, &Jj);

        const double squared_error = res.transpose() * rpf.cov_inv * res;
        const double robust_weight = priorRobustWeight(squared_error);
        const Sophus::Matrix6d weighted_information =
            prior_weight * robust_weight * rpf.cov_inv;
        this->accum.template addH<POSE_SIZE, POSE_SIZE>(
            idx_i, idx_i, Ji.transpose() * weighted_information * Ji);
        this->accum.template addH<POSE_SIZE, POSE_SIZE>(
            idx_i, idx_j, Ji.transpose() * weighted_information * Jj);
        this->accum.template addH<POSE_SIZE, POSE_SIZE>(
            idx_j, idx_i, Jj.transpose() * weighted_information * Ji);
        this->accum.template addH<POSE_SIZE, POSE_SIZE>(
            idx_j, idx_j, Jj.transpose() * weighted_information * Jj);

        this->accum.template addB<POSE_SIZE>(
            idx_i, Ji.transpose() * weighted_information * res);
        this->accum.template addB<POSE_SIZE>(
            idx_j, Jj.transpose() * weighted_information * res);

        rel_error += priorRobustCost(squared_error);
      }
    }

    double priorRobustWeight(double squared_error) const {
      if (!(prior_huber_thresh > 0.0) || squared_error <= 0.0) return 1.0;
      const double norm = std::sqrt(squared_error);
      return norm > prior_huber_thresh ? prior_huber_thresh / norm : 1.0;
    }

    double priorRobustCost(double squared_error) const {
      if (!(prior_huber_thresh > 0.0) || squared_error <= 0.0)
        return prior_weight * squared_error;
      const double norm = std::sqrt(squared_error);
      const double cost = norm > prior_huber_thresh
                              ? 2.0 * prior_huber_thresh * norm -
                                    prior_huber_thresh * prior_huber_thresh
                              : squared_error;
      return prior_weight * cost;
    }

    double roll_pitch_error;
    double rel_error;
    double prior_weight;
    double prior_huber_thresh;

    const Eigen::aligned_map<int64_t, PoseStateWithLin<Scalar>>* frame_poses;
  };

  NfrMapper(const basalt::Calibration<double>& calib, const VioConfig& config);

  void addMargData(basalt::MargData::Ptr& data);

  void processMargData(basalt::MargData& m);

  bool extractNonlinearFactors(basalt::MargData& m);

  void printFactorCovarianceStats() const;

  void captureMotionPriorPoses();

  MapperPriorChainStats replaceWithTemporalChainFactors();

  void addVioMapperTrackPacket(const VioMapperTrackPacket& packet);

  // Builds the descriptor index and a MapperMap-compatible frozen landmark
  // database. Landmark coordinates remain in their VIO host camera frame.
  void installFrozenVioMap();

  VioPoseGraphStats buildVioLoopClosureFactors();

  MapperTrackStaticScore evaluateTrackStaticConsistency(
      const FeatureTrack& observations) const;

  void optimize(int num_iterations = 10,
      const std::function<void(int)>& accepted_step_callback = {});

  void optimize(int num_iterations, const MapperOptimizationOptions& options,
      const std::function<void(int)>& accepted_step_callback = {});

  Eigen::aligned_map<int64_t, PoseStateWithLin<Scalar>>& getFramePoses();
  const Eigen::aligned_map<int64_t, PoseStateWithLin<Scalar>>& getFramePoses()
      const;

  void computeRelPose(double& rel_error, double weight = 1.0,
                      double huber_thresh = 0.0);

  void computeRollPitch(double& roll_pitch_error, double weight = 1.0,
                        double huber_thresh = 0.0);

  void detect_keypoints();

  void detect_keypoints_for_image(int64_t t_ns,
                                  const OpticalFlowInput::Ptr& input);

  void add_precomputed_keypoints(const MapperFeatureFrame& frame);

  void detect_apriltags();

  void reset_apriltag_detection();

  void detect_apriltags_for_image(int64_t t_ns,
                                  const OpticalFlowInput::Ptr& input);

  void add_apriltag_detections(
      int64_t t_ns, size_t cam_id,
      const std::vector<ApriltagDetection>& detections);
  void setApriltagCanonicalPoses(
      const Eigen::aligned_map<int, Sophus::SE3d>& poses);
  bool acceptCanonicalApriltagObservation(
      const MapperApriltagObservation& observation);

  void finalize_apriltag_detection();

  double computeApriltagError(size_t* used_observations = nullptr,
                              double weight = 1.0,
      double huber_thresh_px = -1.0) const;

  // Feature matching and inlier filtering for stereo pairs with known pose
  void match_stereo();

  void match_all();

  MapperMatchStats match_temporal_pose_guided(int temporal_neighbors);

  MapperMatchStats match_all_pose_guided();

  void reset_tracks_and_landmarks();

  void build_tracks();

  void setup_opt();

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::aligned_vector<RollPitchFactor> roll_pitch_factors;
  Eigen::aligned_vector<RelPoseFactor> rel_pose_factors;
  Eigen::aligned_vector<RelPoseFactor> original_rel_pose_factors;
  Eigen::aligned_map<int64_t, PoseStateWithLin<Scalar>> motion_prior_poses;
  std::unordered_map<int64_t, size_t> motion_prior_frame_rank;
  bool original_rel_pose_factors_captured = false;
  MapperPriorChainStats prior_chain_stats;
  MapperDynamicTrackStats dynamic_track_stats;
  VioPoseGraphStats vio_pose_graph_stats;
  size_t marg_factor_priors_seen = 0;
  size_t marg_factor_rank_rejected = 0;
  size_t roll_pitch_covariance_fallbacks = 0;
  size_t rel_pose_covariance_fallbacks = 0;
  std::vector<double> factor_information_max_eigenvalues;

  std::unordered_map<int64_t, OpticalFlowInput::Ptr> img_data;

  Corners feature_corners;

  Matches feature_matches;

  FeatureTracks feature_tracks;
  std::map<TimeCamId, std::vector<TrackId>> vio_feature_track_ids;
  Eigen::aligned_map<int64_t, VioMapperTrack> vio_mapper_tracks;

  bool retain_raw_matches = true;

  Eigen::aligned_vector<MapperApriltagObservation> apriltag_observations;
  size_t apriltag_unmapped_detection_count = 0;
  size_t apriltag_filtered_id_count = 0;
  Eigen::aligned_map<int, MapperApriltagState> apriltag_states;
  Eigen::aligned_map<int, Sophus::SE3d> apriltag_canonical_poses;
  size_t apriltag_canonical_rejected_id_count = 0;
  size_t apriltag_canonical_rejected_missing_pose_count = 0;
  size_t apriltag_canonical_rejected_position_count = 0;

  std::shared_ptr<HashBow<256>> hash_bow_database;

  VioConfig config;
  FeatureMask feature_mask;

  double lambda, min_lambda, max_lambda, lambda_vee;
};
}  // namespace basalt
