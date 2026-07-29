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

#include <basalt/optimization/accumulator.h>
#include <basalt/utils/apriltag.h>
#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/keypoints.h>
#include <basalt/utils/nfr.h>
#include <basalt/utils/system_utils.h>
#include <basalt/utils/tracks.h>
#include <basalt/vi_estimator/marg_helper.h>
#include <basalt/vi_estimator/nfr_mapper.h>

#include <basalt/hash_bow/hash_bow.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <tuple>

#include <opencv2/calib3d.hpp>

#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>

#include <tbb/enumerable_thread_specific.h>
#include <tbb/task_arena.h>

namespace basalt {

namespace {

using ApriltagCorners3d = std::array<Eigen::Vector3d, 4>;

void logMapperMemory(const char* stage) {
  MemoryInfo info;
  if (!get_memory_info(info)) return;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::cout << "[MEMORY] " << stage << " rss " << info.resident_memory / kGiB
            << " GiB peak " << info.resident_memory_peak / kGiB << " GiB"
            << std::endl;
}

ApriltagCorners3d makeApriltagCorners(double size_m) {
  return {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(size_m, 0.0, 0.0),
          Eigen::Vector3d(size_m, size_m, 0.0),
          Eigen::Vector3d(0.0, size_m, 0.0)};
}

Eigen::Matrix3d rodriguesToEigen(const cv::Mat& rvec) {
  cv::Mat R_cv;
  cv::Rodrigues(rvec, R_cv);
  Eigen::Matrix3d R;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) R(r, c) = R_cv.at<double>(r, c);
  }
  return R;
}

bool projectApriltagCorner(
    const Calibration<double>& calib, const Sophus::SE3d& T_w_i,
    const Sophus::SE3d& T_w_tag, size_t cam_id, const Eigen::Vector3d& p_tag,
    Eigen::Vector2d& projection,
    Eigen::Matrix<double, 2, POSE_SIZE>* J_pose = nullptr,
    Eigen::Matrix<double, 2, POSE_SIZE>* J_tag = nullptr) {
  if (cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
    return false;
  }

  const Sophus::SE3d& T_i_c = calib.T_i_c[cam_id];
  const Eigen::Vector3d p_tag_rotated = T_w_tag.so3() * p_tag;
  const Eigen::Vector3d p_w = p_tag_rotated + T_w_tag.translation();
  const Eigen::Matrix3d A =
      T_i_c.so3().inverse().matrix() * T_w_i.so3().inverse().matrix();
  const Eigen::Vector3d p_c =
      T_i_c.so3().inverse() *
      (T_w_i.so3().inverse() * (p_w - T_w_i.translation()) -
       T_i_c.translation());
  if (!p_c.allFinite()) return false;

  Eigen::Vector4d p_c_h;
  p_c_h << p_c, 1.0;
  Eigen::Matrix<double, 2, 4> J_project;
  const bool valid =
      (J_pose || J_tag)
          ? calib.intrinsics[cam_id].project(p_c_h, projection, &J_project)
          : calib.intrinsics[cam_id].project(p_c_h, projection);
  if (!valid || !projection.allFinite()) return false;

  if (J_pose) {
    Eigen::Matrix<double, 3, POSE_SIZE> J_p_c_pose;
    J_p_c_pose.leftCols<3>() = -A;
    J_p_c_pose.rightCols<3>() = T_i_c.so3().inverse().matrix() *
                                T_w_i.so3().inverse().matrix() *
                                Sophus::SO3d::hat(p_w - T_w_i.translation());
    *J_pose = J_project.leftCols<3>() * J_p_c_pose;
  }
  if (J_tag) {
    Eigen::Matrix<double, 3, POSE_SIZE> J_p_c_tag;
    J_p_c_tag.leftCols<3>() = A;
    J_p_c_tag.rightCols<3>() = -A * Sophus::SO3d::hat(p_tag_rotated);
    *J_tag = J_project.leftCols<3>() * J_p_c_tag;
  }
  return true;
}

bool estimateApriltagPose(const Calibration<double>& calib, size_t cam_id,
                          double size_m,
                          const std::array<Eigen::Vector2d, 4>& corners_px,
                          Sophus::SE3d& T_c_tag, double& reprojection_rmse_px) {
  if (cam_id >= calib.intrinsics.size() || !(size_m > 0.0)) return false;

  const ApriltagCorners3d corners_tag = makeApriltagCorners(size_m);
  std::vector<cv::Point3d> object_points;
  std::vector<cv::Point2d> image_points;
  object_points.reserve(4);
  image_points.reserve(4);
  for (int i = 0; i < 4; ++i) {
    object_points.emplace_back(corners_tag[i].x(), corners_tag[i].y(),
                               corners_tag[i].z());
    Eigen::Vector4d bearing_h;
    if (!calib.intrinsics[cam_id].unproject(corners_px[i], bearing_h) ||
        !bearing_h.head<3>().allFinite() || bearing_h.z() <= 1e-12) {
      return false;
    }
    image_points.emplace_back(bearing_h.x() / bearing_h.z(),
                              bearing_h.y() / bearing_h.z());
  }

  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat distortion;
  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  try {
    if (cv::solvePnPGeneric(object_points, image_points, K, distortion, rvecs,
                            tvecs, false, cv::SOLVEPNP_IPPE) <= 0) {
      return false;
    }
  } catch (const cv::Exception&) {
    return false;
  }

  bool found = false;
  double best_error = std::numeric_limits<double>::infinity();
  Sophus::SE3d best_pose;
  for (size_t candidate_idx = 0; candidate_idx < rvecs.size();
       ++candidate_idx) {
    const Eigen::Vector3d translation(tvecs[candidate_idx].at<double>(0),
                                      tvecs[candidate_idx].at<double>(1),
                                      tvecs[candidate_idx].at<double>(2));
    const Sophus::SE3d candidate(rodriguesToEigen(rvecs[candidate_idx]),
                                 translation);

    double error2 = 0.0;
    bool candidate_valid = true;
    for (int i = 0; i < 4; ++i) {
      const Eigen::Vector3d p_c = candidate * corners_tag[i];
      if (p_c.z() <= 1e-9) {
        candidate_valid = false;
        break;
      }
      Eigen::Vector4d p_c_h;
      p_c_h << p_c, 1.0;
      Eigen::Vector2d projected;
      if (!calib.intrinsics[cam_id].project(p_c_h, projected) ||
          !projected.allFinite()) {
        candidate_valid = false;
        break;
      }
      error2 += (projected - corners_px[i]).squaredNorm();
    }
    if (!candidate_valid) continue;

    const double rmse = std::sqrt(error2 / 4.0);
    if (rmse < best_error) {
      best_error = rmse;
      best_pose = candidate;
      found = true;
    }
  }

  if (!found) return false;
  T_c_tag = best_pose;
  reprojection_rmse_px = best_error;
  return true;
}

double robustApriltagError(const Eigen::Vector2d& residual, double std_dev,
                           double huber_thresh, double* sqrt_weight = nullptr) {
  const double norm = residual.norm();
  const double huber_weight =
      huber_thresh > 0.0 && norm > huber_thresh ? huber_thresh / norm : 1.0;
  if (sqrt_weight) *sqrt_weight = std::sqrt(huber_weight) / std_dev;
  return 0.5 * (2.0 - huber_weight) * huber_weight * residual.squaredNorm() /
         (std_dev * std_dev);
}

Sophus::SE3d robustApriltagWorldPose(
    const std::vector<const MapperApriltagObservation*>& observations,
    const Eigen::aligned_map<int64_t, PoseStateWithLin<double>>& frame_poses,
    const Calibration<double>& calib) {
  BASALT_ASSERT(!observations.empty());
  const auto quality = [](const MapperApriltagObservation* observation) {
    return observation->observed_perimeter_px /
           std::max(0.25, observation->init_reproj_rmse_px);
  };
  const auto* seed = *std::max_element(observations.begin(), observations.end(),
      [&](const auto* lhs, const auto* rhs) {
        return quality(lhs) < quality(rhs);
      });
  Sophus::SE3d estimate = frame_poses.at(seed->t_ns).getPose() *
                          calib.T_i_c.at(seed->cam_id) * seed->T_c_tag;

  constexpr double kTranslationHuberM = 0.5;
  constexpr double kRotationHuberRad = 10.0 * M_PI / 180.0;
  for (int iteration = 0; iteration < 10; ++iteration) {
    Sophus::Vector6d mean = Sophus::Vector6d::Zero();
    double weight_sum = 0.0;
    for (const auto* observation : observations) {
      const Sophus::SE3d candidate =
          frame_poses.at(observation->t_ns).getPose() *
          calib.T_i_c.at(observation->cam_id) * observation->T_c_tag;
      const Sophus::Vector6d delta = (estimate.inverse() * candidate).log();
      const double normalized =
          std::hypot(delta.head<3>().norm() / kTranslationHuberM,
          delta.tail<3>().norm() / kRotationHuberRad);
      const double robust_weight = normalized > 1.0 ? 1.0 / normalized : 1.0;
      const double observation_weight = quality(observation) * robust_weight;
      mean += observation_weight * delta;
      weight_sum += observation_weight;
    }
    if (!(weight_sum > 0.0)) break;
    mean /= weight_sum;
    estimate = estimate * Sophus::SE3d::exp(mean);
    if (mean.lpNorm<Eigen::Infinity>() < 1e-9) break;
  }
  return estimate;
}

template <int N>
bool covarianceToInformation(const Eigen::Matrix<double, N, N>& covariance,
    Eigen::Matrix<double, N, N>& information,
    double& max_information_eigenvalue) {
  information.setIdentity();
  max_information_eigenvalue = 1.0;

  const Eigen::Matrix<double, N, N> symmetric_covariance =
      0.5 * (covariance + covariance.transpose());
  if (!symmetric_covariance.allFinite()) return false;

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> solver(
      symmetric_covariance);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) {
    return false;
  }

  const double min_eigenvalue = solver.eigenvalues().minCoeff();
  const double max_eigenvalue = solver.eigenvalues().maxCoeff();
  constexpr double kMaxConditionNumber = 1e12;
  if (!(min_eigenvalue > 0.0) || !(max_eigenvalue > 0.0) ||
      min_eigenvalue * kMaxConditionNumber < max_eigenvalue) {
    return false;
  }

  information = solver.eigenvectors() *
                solver.eigenvalues().cwiseInverse().asDiagonal() *
      solver.eigenvectors().transpose();
  information = 0.5 * (information + information.transpose());
  if (!information.allFinite()) {
    information.setIdentity();
    return false;
  }

  max_information_eigenvalue = 1.0 / min_eigenvalue;
  return true;
}

double percentile(const std::vector<double>& sorted_values, double fraction) {
  if (sorted_values.empty()) return 0.0;
  const double position =
      fraction * static_cast<double>(sorted_values.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  const double alpha = position - static_cast<double>(lower);
  return sorted_values[lower] * (1.0 - alpha) + sorted_values[upper] * alpha;
}

bool validInformationMatrix(const Sophus::Matrix6d& information,
                            double* log_determinant = nullptr) {
  const Sophus::Matrix6d symmetric =
      0.5 * (information + information.transpose());
  if (!symmetric.allFinite()) return false;
  Eigen::SelfAdjointEigenSolver<Sophus::Matrix6d> solver(symmetric);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
      !(solver.eigenvalues().minCoeff() > 0.0)) {
    return false;
  }
  if (log_determinant) {
    *log_determinant = solver.eigenvalues().array().log().sum();
  }
  return true;
}

bool reverseRelPoseFactor(const RelPoseFactor& input, RelPoseFactor& output) {
  if (!validInformationMatrix(input.cov_inv)) return false;

  Eigen::LDLT<Sophus::Matrix6d> covariance_solver(input.cov_inv);
  if (covariance_solver.info() != Eigen::Success) return false;
  const Sophus::Matrix6d covariance =
      covariance_solver.solve(Sophus::Matrix6d::Identity());
  if (!covariance.allFinite()) return false;

  // relPoseError uses the decoupled SE(3) logarithm. Compute the local
  // inversion Jacobian in that exact convention instead of assuming the
  // standard coupled SE(3) adjoint convention.
  constexpr double kEpsilon = 1e-7;
  Sophus::Matrix6d inversion_jacobian;
  const Sophus::SE3d inverse_measurement = input.T_i_j.inverse();
  for (size_t column = 0; column < POSE_SIZE; ++column) {
    Sophus::Vector6d delta = Sophus::Vector6d::Zero();
    delta[column] = kEpsilon;
    const Sophus::SE3d estimate_plus = Sophus::se3_expd(-delta) * input.T_i_j;
    const Sophus::SE3d estimate_minus = Sophus::se3_expd(delta) * input.T_i_j;
    const Sophus::Vector6d residual_plus =
        Sophus::se3_logd(inverse_measurement * estimate_plus);
    const Sophus::Vector6d residual_minus =
        Sophus::se3_logd(inverse_measurement * estimate_minus);
    inversion_jacobian.col(column) =
        (residual_plus - residual_minus) / (2.0 * kEpsilon);
  }

  Sophus::Matrix6d reversed_covariance =
      inversion_jacobian * covariance * inversion_jacobian.transpose();
  reversed_covariance =
      0.5 * (reversed_covariance + reversed_covariance.transpose());
  if (!reversed_covariance.allFinite()) return false;
  Eigen::LDLT<Sophus::Matrix6d> information_solver(reversed_covariance);
  if (information_solver.info() != Eigen::Success) return false;

  output.t_i_ns = input.t_j_ns;
  output.t_j_ns = input.t_i_ns;
  output.T_i_j = inverse_measurement;
  output.cov_inv = information_solver.solve(Sophus::Matrix6d::Identity());
  output.cov_inv = 0.5 * (output.cov_inv + output.cov_inv.transpose());
  return validInformationMatrix(output.cov_inv);
}

}  // namespace

NfrMapper::NfrMapper(const Calibration<double>& calib, const VioConfig& config)
    : config(config),
      feature_mask(config.feature_exclusion_polygons_normalized,
                   config.feature_exclusion_margin_px,
                   config.feature_exclusion_mask_paths),
      lambda(std::clamp(1e-4, config.mapper_lm_lambda_min,
                        config.mapper_lm_lambda_max)),
      min_lambda(config.mapper_lm_lambda_min),
      max_lambda(config.mapper_lm_lambda_max),
      lambda_vee(2) {
  this->calib = calib;
  this->obs_std_dev = config.mapper_obs_std_dev;
  this->huber_thresh = config.mapper_obs_huber_thresh;

  hash_bow_database.reset(new HashBow<256>(config.mapper_bow_num_bits));
}

void NfrMapper::addMargData(MargData::Ptr& data) {
  processMargData(*data);
  bool valid = extractNonlinearFactors(*data);

  if (valid) {
    for (const auto& kv : data->frame_poses) {
      PoseStateWithLin<double> p(kv.second.getT_ns(), kv.second.getPose());

      frame_poses[kv.first] = p;
    }

    for (const auto& kv : data->frame_states) {
      if (data->kfs_all.count(kv.first) > 0) {
        auto state = kv.second;
        PoseStateWithLin<double> p(state.getState().t_ns,
                                   state.getState().T_w_i);
        frame_poses[kv.first] = p;
      }
    }
  }
}

void NfrMapper::processMargData(MargData& m) {
  BASALT_ASSERT(m.aom.total_size == size_t(m.abs_H.cols()));

  //    std::cout << "rank " << m.abs_H.fullPivLu().rank() << " size "
  //              << m.abs_H.cols() << std::endl;

  AbsOrderMap aom_new;
  std::set<int> idx_to_keep;
  std::set<int> idx_to_marg;

  for (const auto& kv : m.aom.abs_order_map) {
    if (kv.second.second == POSE_SIZE) {
      for (size_t i = 0; i < POSE_SIZE; i++)
        idx_to_keep.emplace(kv.second.first + i);
      aom_new.abs_order_map.emplace(kv);
      aom_new.total_size += POSE_SIZE;
    } else if (kv.second.second == POSE_VEL_BIAS_SIZE) {
      if (m.kfs_all.count(kv.first) > 0) {
        for (size_t i = 0; i < POSE_SIZE; i++)
          idx_to_keep.emplace(kv.second.first + i);
        for (size_t i = POSE_SIZE; i < POSE_VEL_BIAS_SIZE; i++)
          idx_to_marg.emplace(kv.second.first + i);

        aom_new.abs_order_map[kv.first] =
            std::make_pair(aom_new.total_size, POSE_SIZE);
        aom_new.total_size += POSE_SIZE;

        PoseStateWithLin<double> p(m.frame_states.at(kv.first));
        m.frame_poses[kv.first] = p;
        m.frame_states.erase(kv.first);
      } else {
        for (size_t i = 0; i < POSE_VEL_BIAS_SIZE; i++)
          idx_to_marg.emplace(kv.second.first + i);
        m.frame_states.erase(kv.first);
      }
    } else {
      std::cerr << "Unknown size" << std::endl;
      std::abort();
    }

    //      std::cout << kv.first << " " << kv.second.first << " " <<
    //      kv.second.second
    //                << std::endl;
  }

  if (!idx_to_marg.empty()) {
    Eigen::MatrixXd marg_H_new;
    Eigen::VectorXd marg_b_new;
    MargHelper<Scalar>::marginalizeHelperSqToSq(
        m.abs_H, m.abs_b, idx_to_keep, idx_to_marg, marg_H_new, marg_b_new);

    //    std::cout << "new rank " << marg_H_new.fullPivLu().rank() << " size "
    //              << marg_H_new.cols() << std::endl;

    m.abs_H = marg_H_new;
    m.abs_b = marg_b_new;
    m.aom = aom_new;
  }

  BASALT_ASSERT(m.aom.total_size == size_t(m.abs_H.cols()));

  // save image data
  {
    for (const auto& v : m.opt_flow_res) {
      img_data[v->t_ns] = v->input_images;
    }
  }
}

bool NfrMapper::extractNonlinearFactors(MargData& m) {
  ++marg_factor_priors_seen;
  size_t asize = m.aom.total_size;
  // std::cout << "asize " << asize << std::endl;

  Eigen::FullPivHouseholderQR<Eigen::MatrixXd> qr(m.abs_H);
  if (qr.rank() != m.abs_H.cols()) {
    ++marg_factor_rank_rejected;
    return false;
  }

  Eigen::MatrixXd cov_old = qr.solve(Eigen::MatrixXd::Identity(asize, asize));
  if (!cov_old.allFinite()) {
    ++marg_factor_rank_rejected;
    return false;
  }
  cov_old = 0.5 * (cov_old + cov_old.transpose());

  int64_t kf_id = *m.kfs_to_marg.cbegin();
  int kf_start_idx = m.aom.abs_order_map.at(kf_id).first;

  auto state_kf = m.frame_poses.at(kf_id);

  Sophus::SE3d T_w_i_kf = state_kf.getPose();

  Eigen::Vector3d pos = T_w_i_kf.translation();
  Eigen::Vector3d yaw_dir_body =
      T_w_i_kf.so3().inverse() * Eigen::Vector3d::UnitX();

  Sophus::Matrix<double, 3, POSE_SIZE> d_pos_d_T_w_i;
  Sophus::Matrix<double, 1, POSE_SIZE> d_yaw_d_T_w_i;
  Sophus::Matrix<double, 2, POSE_SIZE> d_rp_d_T_w_i;

  absPositionError(T_w_i_kf, pos, &d_pos_d_T_w_i);
  yawError(T_w_i_kf, yaw_dir_body, &d_yaw_d_T_w_i);
  rollPitchError(T_w_i_kf, T_w_i_kf.so3(), &d_rp_d_T_w_i);

  {
    Eigen::MatrixXd J;
    J.setZero(POSE_SIZE, asize);
    J.block<3, POSE_SIZE>(0, kf_start_idx) = d_pos_d_T_w_i;
    J.block<1, POSE_SIZE>(3, kf_start_idx) = d_yaw_d_T_w_i;
    J.block<2, POSE_SIZE>(4, kf_start_idx) = d_rp_d_T_w_i;

    Sophus::Matrix6d cov_new = J * cov_old * J.transpose();

    // std::cout << "cov_new\n" << cov_new << std::endl;

    RollPitchFactor rpf;
    rpf.t_ns = kf_id;
    rpf.R_w_i_meas = T_w_i_kf.so3();

    double max_information_eigenvalue = 1.0;
    bool covariance_valid = true;
    rpf.cov_inv.setIdentity();
    if (!config.mapper_no_factor_weights) {
      covariance_valid = covarianceToInformation<2>(
          cov_new.block<2, 2>(4, 4), rpf.cov_inv, max_information_eigenvalue);
    }

    if (m.use_imu) {
      if (!covariance_valid) ++roll_pitch_covariance_fallbacks;
      factor_information_max_eigenvalues.push_back(max_information_eigenvalue);
      roll_pitch_factors.emplace_back(rpf);
    }
  }

  for (int64_t other_id : m.kfs_all) {
    if (m.frame_poses.count(other_id) == 0 || other_id == kf_id) {
      continue;
    }

    auto state_o = m.frame_poses.at(other_id);

    Sophus::SE3d T_w_i_o = state_o.getPose();
    Sophus::SE3d T_kf_o = T_w_i_kf.inverse() * T_w_i_o;

    int o_start_idx = m.aom.abs_order_map.at(other_id).first;

    Sophus::Matrix6d d_res_d_T_w_i, d_res_d_T_w_j;
    relPoseError(T_kf_o, T_w_i_kf, T_w_i_o, &d_res_d_T_w_i, &d_res_d_T_w_j);

    Eigen::MatrixXd J;
    J.setZero(POSE_SIZE, asize);
    J.block<POSE_SIZE, POSE_SIZE>(0, kf_start_idx) = d_res_d_T_w_i;
    J.block<POSE_SIZE, POSE_SIZE>(0, o_start_idx) = d_res_d_T_w_j;

    Sophus::Matrix6d cov_new = J * cov_old * J.transpose();
    RelPoseFactor rpf;
    rpf.t_i_ns = kf_id;
    rpf.t_j_ns = other_id;
    rpf.T_i_j = T_kf_o;
    rpf.cov_inv.setIdentity();

    double max_information_eigenvalue = 1.0;
    bool covariance_valid = true;
    if (!config.mapper_no_factor_weights) {
      covariance_valid = covarianceToInformation<POSE_SIZE>(
          cov_new, rpf.cov_inv, max_information_eigenvalue);
    }
    if (!covariance_valid) ++rel_pose_covariance_fallbacks;
    factor_information_max_eigenvalues.push_back(max_information_eigenvalue);

    // std::cout << "rpf.cov_inv\n" << rpf.cov_inv << std::endl;

    rel_pose_factors.emplace_back(rpf);
  }

  return true;
}

void NfrMapper::printFactorCovarianceStats() const {
  std::vector<double> sorted_eigenvalues = factor_information_max_eigenvalues;
  std::sort(sorted_eigenvalues.begin(), sorted_eigenvalues.end());

  std::cout << "Mapper factor covariance stats: priors "
            << marg_factor_priors_seen << " rank_rejected "
            << marg_factor_rank_rejected << " rel_pose "
            << rel_pose_factors.size() << " roll_pitch "
            << roll_pitch_factors.size() << " rel_fallback "
            << rel_pose_covariance_fallbacks << " roll_pitch_fallback "
            << roll_pitch_covariance_fallbacks
            << " information_max_eigenvalue_p50 "
            << percentile(sorted_eigenvalues, 0.50) << " p95 "
            << percentile(sorted_eigenvalues, 0.95) << " max "
            << (sorted_eigenvalues.empty() ? 0.0 : sorted_eigenvalues.back())
            << std::endl;
}

void NfrMapper::captureMotionPriorPoses() {
  motion_prior_poses = frame_poses;
  motion_prior_frame_rank.clear();
  motion_prior_frame_rank.reserve(motion_prior_poses.size());
  size_t rank = 0;
  for (const auto& [t_ns, unused_pose] : motion_prior_poses) {
    (void)unused_pose;
    motion_prior_frame_rank.emplace(t_ns, rank++);
  }
}

MapperPriorChainStats NfrMapper::replaceWithTemporalChainFactors() {
  MapperPriorChainStats stats;
  if (!original_rel_pose_factors_captured) {
    original_rel_pose_factors = rel_pose_factors;
    original_rel_pose_factors_captured = true;
  }
  stats.original_factor_count = original_rel_pose_factors.size();
  if (frame_poses.size() < 2) {
    prior_chain_stats = stats;
    return stats;
  }

  Eigen::aligned_vector<RelPoseFactor> chain;
  chain.reserve(frame_poses.size() - 1);
  const double translation_information =
      1.0 / (config.mapper_bootstrap_chain_translation_std_m *
             config.mapper_bootstrap_chain_translation_std_m);
  const double rotation_std_rad =
      config.mapper_bootstrap_chain_rotation_std_deg * M_PI / 180.0;
  const double rotation_information =
      1.0 / (rotation_std_rad * rotation_std_rad);

  auto previous = frame_poses.begin();
  for (auto current = std::next(previous); current != frame_poses.end();
       ++current, ++previous) {
    std::optional<RelPoseFactor> selected;
    double selected_score = -std::numeric_limits<double>::infinity();
    bool selected_reversed = false;

    if (config.mapper_bootstrap_prior_mode == "covariance_chain") {
      for (const RelPoseFactor& candidate : original_rel_pose_factors) {
        RelPoseFactor oriented;
        bool reversed = false;
        if (candidate.t_i_ns == previous->first &&
            candidate.t_j_ns == current->first) {
          oriented = candidate;
        } else if (candidate.t_i_ns == current->first &&
                   candidate.t_j_ns == previous->first) {
          if (!reverseRelPoseFactor(candidate, oriented)) continue;
          reversed = true;
        } else {
          continue;
        }

        double score = 0.0;
        if (!validInformationMatrix(oriented.cov_inv, &score)) continue;
        if (!selected || score > selected_score) {
          selected = std::move(oriented);
          selected_score = score;
          selected_reversed = reversed;
        }
      }
    }

    if (selected) {
      chain.emplace_back(std::move(*selected));
      ++stats.covariance_factor_count;
      if (selected_reversed) ++stats.reversed_factor_count;
    } else {
      RelPoseFactor factor;
      factor.t_i_ns = previous->first;
      factor.t_j_ns = current->first;
      factor.T_i_j =
          previous->second.getPose().inverse() * current->second.getPose();
      factor.cov_inv.setZero();
      factor.cov_inv.diagonal().head<3>().setConstant(translation_information);
      factor.cov_inv.diagonal().tail<3>().setConstant(rotation_information);
      chain.emplace_back(std::move(factor));
      ++stats.fallback_factor_count;
    }
  }

  rel_pose_factors = std::move(chain);
  stats.chain_factor_count = rel_pose_factors.size();
  prior_chain_stats = stats;
  std::cout << "Mapper prior graph: mode " << config.mapper_bootstrap_prior_mode
            << " original " << stats.original_factor_count << " chain "
            << stats.chain_factor_count << " covariance "
            << stats.covariance_factor_count << " reversed "
            << stats.reversed_factor_count << " fallback "
            << stats.fallback_factor_count << std::endl;
  return stats;
}

void NfrMapper::addVioMapperTrackPacket(const VioMapperTrackPacket& packet) {
  if (packet.version != kVioMapperTracksFormatVersion) {
    throw std::runtime_error("unsupported VIO mapper track packet version");
  }
  ++vio_pose_graph_stats.packet_count;
  for (const VioMapperTrack& track : packet.tracks) {
    if (track.export_id < 0 || !track.p_c_host.allFinite() ||
        track.observations.empty()) {
      throw std::runtime_error("invalid VIO mapper track packet content");
    }
    if (!vio_mapper_tracks.emplace(track.export_id, track).second) {
      throw std::runtime_error("duplicate VIO mapper track id " +
                               std::to_string(track.export_id));
    }
    ++vio_pose_graph_stats.track_count;
    vio_pose_graph_stats.observation_count += track.observations.size();
  }
}

void NfrMapper::installFrozenVioMap() {
  feature_corners.clear();
  feature_matches.clear();
  feature_tracks.clear();
  vio_feature_track_ids.clear();
  lmdb = LandmarkDatabase<Scalar>();
  hash_bow_database.reset(new HashBow<256>(config.mapper_bow_num_bits));

  size_t skipped_tracks = 0;
  size_t installed_observations = 0;
  for (const auto& [track_id, track] : vio_mapper_tracks) {
    const auto host_pose = frame_poses.find(track.host_tcid.frame_id);
    if (host_pose == frame_poses.end() ||
        track.host_tcid.cam_id >= calib.T_i_c.size() ||
        track_id > std::numeric_limits<int>::max()) {
      ++skipped_tracks;
      continue;
    }

    FeatureTrack feature_track;
    for (const VioMapperTrackObservation& observation : track.observations) {
      if (frame_poses.count(observation.tcid.frame_id) == 0 ||
          observation.tcid.cam_id >= calib.intrinsics.size() ||
          !observation.point_px.allFinite()) {
        continue;
      }
      KeypointsData& keypoints = feature_corners[observation.tcid];
      const FeatureId feature_id =
          static_cast<FeatureId>(keypoints.corners.size());
      keypoints.corners.emplace_back(observation.point_px);
      keypoints.corner_angles.emplace_back(0.0);
      keypoints.corner_descriptors.emplace_back(observation.descriptor);
      vio_feature_track_ids[observation.tcid].emplace_back(track_id);
      feature_track.emplace(observation.tcid, feature_id);
    }
    if (feature_track.size() < 2) {
      ++skipped_tracks;
      continue;
    }

    Eigen::Vector4d p_c_host_h;
    p_c_host_h << track.p_c_host, 1.0;
    Keypoint<Scalar> landmark;
    landmark.host_kf_id = track.host_tcid;
    landmark.direction = StereographicParam<double>::project(p_c_host_h);
    landmark.inv_dist = 1.0 / track.p_c_host.norm();
    landmark.static_weight = track.static_weight;
    lmdb.addLandmark(track_id, landmark);
    feature_tracks.emplace(track_id, feature_track);
    for (const auto& [tcid, feature_id] : feature_track) {
      KeypointObservation<Scalar> observation;
      observation.kpt_id = static_cast<int>(track_id);
      observation.pos = feature_corners.at(tcid).corners.at(feature_id);
      lmdb.addObservation(tcid, observation);
      ++installed_observations;
    }
  }

  for (auto& [tcid, keypoints] : feature_corners) {
    std::vector<bool> success;
    calib.intrinsics.at(tcid.cam_id)
        .unproject(keypoints.corners, keypoints.corners_3d, success);
    hash_bow_database->compute_bow(keypoints.corner_descriptors,
                                   keypoints.hashes, keypoints.bow_vector);
    hash_bow_database->add_to_database(tcid, keypoints.bow_vector);
  }
  vio_pose_graph_stats.indexed_frames = feature_corners.size();
  std::cout << "VIO frozen map: tracks " << lmdb.numLandmarks()
            << " observations " << installed_observations << " frames "
            << feature_corners.size() << " skipped_tracks " << skipped_tracks
            << std::endl;
}

VioPoseGraphStats NfrMapper::buildVioLoopClosureFactors() {
  struct Proposal {
    TimeCamId source;
    TimeCamId target;
    Sophus::SE3d T_source_target;
    Sophus::SE3d world_correction;
    size_t inliers = 0;
    double inlier_ratio = 0.0;
    double mean_static_weight = 1.0;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  std::vector<TimeCamId> keys;
  keys.reserve(feature_corners.size());
  for (const auto& [tcid, unused] : feature_corners) {
    (void)unused;
    keys.emplace_back(tcid);
  }
  std::sort(keys.begin(), keys.end());

  std::set<std::pair<TimeCamId, TimeCamId>> candidates;
  if (config.mapper_loop_closure_enabled) {
    for (const TimeCamId& tcid : keys) {
      std::vector<std::pair<TimeCamId, double>> results;
      hash_bow_database->querry_database(feature_corners.at(tcid).bow_vector,
                                         config.mapper_num_frames_to_match,
                                         results, &tcid.frame_id);
      for (const auto& [other, score] : results) {
        if (other.frame_id == tcid.frame_id ||
            score <= config.mapper_frames_to_match_threshold ||
            std::abs(other.frame_id - tcid.frame_id) <
                config.mapper_loop_min_time_separation_s * 1e9) {
          continue;
        }
        candidates.emplace(std::min(tcid, other), std::max(tcid, other));
      }
    }
  }
  vio_pose_graph_stats.candidate_pairs = candidates.size();

  Eigen::aligned_vector<Proposal> proposals;
  for (const auto& [source, target] : candidates) {
    const KeypointsData& source_features = feature_corners.at(source);
    const KeypointsData& target_features = feature_corners.at(target);
    MatchData matches;
    matchDescriptors(source_features.corner_descriptors,
                     target_features.corner_descriptors, matches.matches,
                     config.mapper_max_hamming_distance,
                     config.mapper_second_best_test_ratio);
    if (matches.matches.size() <
        static_cast<size_t>(config.mapper_loop_pnp_min_inliers)) {
      continue;
    }
    ++vio_pose_graph_stats.pnp_attempts;

    opengv::bearingVectors_t bearings;
    opengv::points_t points;
    std::vector<double> angular_gates;
    std::vector<double> static_weights;
    for (const auto& [source_feature_id, target_feature_id] : matches.matches) {
      const auto source_ids = vio_feature_track_ids.find(source);
      if (source_ids == vio_feature_track_ids.end() || source_feature_id < 0 ||
          target_feature_id < 0 ||
          static_cast<size_t>(source_feature_id) >= source_ids->second.size() ||
          static_cast<size_t>(target_feature_id) >=
              target_features.corners_3d.size()) {
        continue;
      }
      const TrackId track_id = source_ids->second[source_feature_id];
      const auto track_it = vio_mapper_tracks.find(track_id);
      if (track_it == vio_mapper_tracks.end()) continue;
      const VioMapperTrack& track = track_it->second;
      const auto host_pose = frame_poses.find(track.host_tcid.frame_id);
      if (host_pose == frame_poses.end() ||
          track.host_tcid.cam_id >= calib.T_i_c.size()) {
        continue;
      }

      // T_world_imu(host) * T_imu_camera(host) * p_camera(host).
      const Eigen::Vector3d p_w = host_pose->second.getPose() *
                                  calib.T_i_c[track.host_tcid.cam_id] *
                                  track.p_c_host;
      const Eigen::Vector3d p_source =
          frame_poses.at(source.frame_id).getPose().inverse() * p_w;
      Eigen::Vector3d bearing =
          target_features.corners_3d[target_feature_id].head<3>();
      if (!p_source.allFinite() || !bearing.allFinite() ||
          bearing.norm() <= 1e-12) {
        continue;
      }
      bearing.normalize();
      points.emplace_back(p_source);
      bearings.emplace_back(bearing);
      static_weights.emplace_back(track.static_weight);

      for (size_t axis = 0; axis < 2; ++axis) {
        Eigen::Vector2d offset = target_features.corners[target_feature_id];
        offset[axis] += config.mapper_loop_pnp_reproj_threshold_px;
        Eigen::Vector4d offset_h;
        if (!calib.intrinsics[target.cam_id].unproject(offset, offset_h))
          continue;
        Eigen::Vector3d offset_bearing = offset_h.head<3>();
        if (!offset_bearing.allFinite() || offset_bearing.norm() <= 1e-12)
          continue;
        offset_bearing.normalize();
        angular_gates.emplace_back(
            std::acos(std::clamp(bearing.dot(offset_bearing), -1.0, 1.0)));
      }
    }
    if (bearings.size() <
        static_cast<size_t>(config.mapper_loop_pnp_min_inliers)) {
      continue;
    }

    opengv::absolute_pose::CentralAbsoluteAdapter adapter(bearings, points);
    using SacProblem =
        opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
    opengv::sac::Ransac<SacProblem> ransac;
    ransac.sac_model_ =
        std::make_shared<SacProblem>(adapter, SacProblem::KNEIP);
    double angular_gate = 1e-4;
    if (!angular_gates.empty()) {
      const auto middle = angular_gates.begin() + angular_gates.size() / 2;
      std::nth_element(angular_gates.begin(), middle, angular_gates.end());
      angular_gate = std::max(*middle, 1e-6);
    }
    ransac.threshold_ = 1.0 - std::cos(angular_gate);
    ransac.max_iterations_ = 100;
    if (!ransac.computeModel()) continue;
    const double inlier_ratio = static_cast<double>(ransac.inliers_.size()) /
                                static_cast<double>(bearings.size());
    if (ransac.inliers_.size() <
            static_cast<size_t>(config.mapper_loop_pnp_min_inliers) ||
        inlier_ratio < config.mapper_loop_pnp_min_inlier_ratio ||
        !ransac.model_coefficients_.allFinite()) {
      continue;
    }

    // opengv returns T_target_camera. Here the PnP target coordinate system is
    // the source IMU frame, hence T_source_target_imu =
    // T_source_target_camera * inverse(T_target_imu_target_camera).
    const Sophus::SE3d T_source_target_camera(
        ransac.model_coefficients_.topLeftCorner<3, 3>(),
        ransac.model_coefficients_.topRightCorner<3, 1>());
    Proposal proposal;
    proposal.source = source;
    proposal.target = target;
    proposal.T_source_target =
        T_source_target_camera * calib.T_i_c[target.cam_id].inverse();
    proposal.world_correction =
        frame_poses.at(source.frame_id).getPose() * proposal.T_source_target *
        frame_poses.at(target.frame_id).getPose().inverse();
    proposal.inliers = ransac.inliers_.size();
    proposal.inlier_ratio = inlier_ratio;
    double static_sum = 0.0;
    for (const int inlier : ransac.inliers_) {
      if (inlier >= 0 && static_cast<size_t>(inlier) < static_weights.size())
        static_sum += static_weights[inlier];
    }
    proposal.mean_static_weight =
        static_sum / std::max<size_t>(1, proposal.inliers);
    proposals.emplace_back(std::move(proposal));
    ++vio_pose_graph_stats.pnp_accepted;
  }

  std::map<std::pair<int64_t, int64_t>, Proposal> best_by_frame_pair;
  for (const Proposal& proposal : proposals) {
    const auto key =
        std::make_pair(proposal.source.frame_id, proposal.target.frame_id);
    const auto existing = best_by_frame_pair.find(key);
    if (existing == best_by_frame_pair.end() ||
        std::tie(proposal.inliers, proposal.inlier_ratio) >
            std::tie(existing->second.inliers, existing->second.inlier_ratio)) {
      best_by_frame_pair.insert_or_assign(key, proposal);
    }
  }

  Eigen::aligned_vector<Proposal> unique_proposals;
  for (const auto& [unused, proposal] : best_by_frame_pair) {
    (void)unused;
    unique_proposals.emplace_back(proposal);
  }
  std::map<int64_t, size_t> frame_rank;
  size_t rank = 0;
  for (const auto& [t_ns, unused] : frame_poses) {
    (void)unused;
    frame_rank.emplace(t_ns, rank++);
  }
  const size_t confirmation_window =
      static_cast<size_t>(std::max(config.mapper_temporal_match_neighbors,
                                   config.mapper_loop_min_confirmed_keyframes));
  const double confirmation_rotation_rad =
      config.mapper_loop_confirmation_rotation_deg * M_PI / 180.0;
  std::vector<bool> confirmed(unique_proposals.size(), false);
  for (size_t i = 0; i < unique_proposals.size(); ++i) {
    std::set<int64_t> source_frames;
    std::set<int64_t> target_frames;
    for (size_t j = 0; j < unique_proposals.size(); ++j) {
      const size_t source_delta = static_cast<size_t>(
          std::abs(static_cast<int64_t>(
                       frame_rank.at(unique_proposals[i].source.frame_id)) -
                   static_cast<int64_t>(
                       frame_rank.at(unique_proposals[j].source.frame_id))));
      const size_t target_delta = static_cast<size_t>(
          std::abs(static_cast<int64_t>(
                       frame_rank.at(unique_proposals[i].target.frame_id)) -
                   static_cast<int64_t>(
                       frame_rank.at(unique_proposals[j].target.frame_id))));
      if (source_delta > confirmation_window ||
          target_delta > confirmation_window)
        continue;
      const Sophus::SE3d delta =
          unique_proposals[i].world_correction.inverse() *
          unique_proposals[j].world_correction;
      if (delta.translation().norm() >
              config.mapper_loop_confirmation_translation_m ||
          delta.so3().log().norm() > confirmation_rotation_rad)
        continue;
      source_frames.emplace(unique_proposals[j].source.frame_id);
      target_frames.emplace(unique_proposals[j].target.frame_id);
    }
    confirmed[i] =
        source_frames.size() >=
            static_cast<size_t>(config.mapper_loop_min_confirmed_keyframes) &&
        target_frames.size() >=
            static_cast<size_t>(config.mapper_loop_min_confirmed_keyframes);
  }

  const double translation_std =
      std::max(config.mapper_bootstrap_chain_translation_std_m,
               0.5 * config.mapper_loop_confirmation_translation_m);
  const double rotation_std =
      std::max(config.mapper_bootstrap_chain_rotation_std_deg * M_PI / 180.0,
               0.5 * confirmation_rotation_rad);
  for (size_t i = 0; i < unique_proposals.size(); ++i) {
    if (!confirmed[i]) {
      ++vio_pose_graph_stats.unconfirmed_proposals;
      continue;
    }
    const Proposal& proposal = unique_proposals[i];
    RelPoseFactor factor;
    factor.t_i_ns = proposal.source.frame_id;
    factor.t_j_ns = proposal.target.frame_id;
    factor.T_i_j = proposal.T_source_target;
    factor.cov_inv.setZero();
    const double static_scale =
        std::clamp(proposal.mean_static_weight, 0.25, 1.0);
    factor.cov_inv.diagonal().head<3>().setConstant(
        static_scale / (translation_std * translation_std));
    factor.cov_inv.diagonal().tail<3>().setConstant(
        static_scale / (rotation_std * rotation_std));
    rel_pose_factors.emplace_back(std::move(factor));
    ++vio_pose_graph_stats.loop_factor_count;
  }

  std::cout << "VIO pose graph loops: candidates "
            << vio_pose_graph_stats.candidate_pairs << " pnp_attempts "
            << vio_pose_graph_stats.pnp_attempts << " pnp_accepted "
            << vio_pose_graph_stats.pnp_accepted << " unconfirmed "
            << vio_pose_graph_stats.unconfirmed_proposals << " factors "
            << vio_pose_graph_stats.loop_factor_count << std::endl;
  return vio_pose_graph_stats;
}

MapperTrackStaticScore NfrMapper::evaluateTrackStaticConsistency(
    const FeatureTrack& observations) const {
  MapperTrackStaticScore score;
  if (!config.mapper_dynamic_track_filter_enabled ||
      motion_prior_poses.empty()) {
    return score;
  }

  std::map<size_t, std::vector<FeatureTrack::const_iterator>> by_camera;
  for (auto it = observations.begin(); it != observations.end(); ++it) {
    if (motion_prior_poses.count(it->first.frame_id) == 0 ||
        feature_corners.count(it->first) == 0) {
      continue;
    }
    by_camera[it->first.cam_id].push_back(it);
  }

  const double minimum_baseline = 0.25 * config.mapper_min_triangulation_dist;
  for (const auto& [cam_id, camera_observations] : by_camera) {
    if (cam_id >= calib.T_i_c.size()) continue;
    for (size_t first_index = 0; first_index < camera_observations.size();
         ++first_index) {
      const auto first = camera_observations[first_index];
      const auto first_rank =
          motion_prior_frame_rank.find(first->first.frame_id);
      if (first_rank == motion_prior_frame_rank.end()) continue;
      for (size_t second_index = first_index + 1;
           second_index < camera_observations.size(); ++second_index) {
        const auto second = camera_observations[second_index];
        const auto second_rank =
            motion_prior_frame_rank.find(second->first.frame_id);
        if (second_rank == motion_prior_frame_rank.end()) continue;
        if (second_rank->second - first_rank->second >
            static_cast<size_t>(config.mapper_temporal_match_neighbors)) {
          break;
        }

        const KeypointsData& first_keypoints = feature_corners.at(first->first);
        const KeypointsData& second_keypoints =
            feature_corners.at(second->first);
        if (first->second < 0 || second->second < 0 ||
            static_cast<size_t>(first->second) >=
                first_keypoints.corners_3d.size() ||
            static_cast<size_t>(second->second) >=
                second_keypoints.corners_3d.size()) {
          continue;
        }
        const Eigen::Vector4d& bearing_first =
            first_keypoints.corners_3d[first->second];
        const Eigen::Vector4d& bearing_second =
            second_keypoints.corners_3d[second->second];
        if (!bearing_first.allFinite() || !bearing_second.allFinite()) {
          continue;
        }

        const Sophus::SE3d T_w_c1 =
            motion_prior_poses.at(first->first.frame_id).getPose() *
            calib.T_i_c[cam_id];
        const Sophus::SE3d T_w_c2 =
            motion_prior_poses.at(second->first.frame_id).getPose() *
            calib.T_i_c[cam_id];
        const Sophus::SE3d T_c1_c2 = T_w_c1.inverse() * T_w_c2;
        if (T_c1_c2.translation().norm() < minimum_baseline) continue;

        Eigen::Matrix4d essential;
        computeEssential(T_c1_c2, essential);
        const double residual =
            std::abs(bearing_first.transpose() * essential * bearing_second);
        ++score.evidence_count;
        if (residual <= config.mapper_pose_guided_epipolar_threshold) {
          ++score.consistent_count;
        }
      }
    }
  }

  score.sufficient_evidence =
      score.evidence_count >=
      static_cast<size_t>(config.mapper_dynamic_track_min_evidence);
  if (!score.sufficient_evidence) return score;

  const double ratio = static_cast<double>(score.consistent_count) /
                       static_cast<double>(score.evidence_count);
  score.rejected = ratio < config.mapper_dynamic_track_reject_ratio;
  score.static_weight =
      score.rejected
          ? 0.0
          : std::clamp(ratio, config.mapper_dynamic_track_min_static_weight,
                       1.0);
  return score;
}

void NfrMapper::optimize(
    int num_iterations,
    const std::function<void(int)>& accepted_step_callback) {
  optimize(num_iterations, MapperOptimizationOptions{}, accepted_step_callback);
}

void NfrMapper::optimize(
    int num_iterations, const MapperOptimizationOptions& options,
    const std::function<void(int)>& accepted_step_callback) {
  const double original_obs_std_dev = this->obs_std_dev;
  if (options.use_visual) {
    this->obs_std_dev = original_obs_std_dev /
                        std::sqrt(std::max(1e-12, options.visual_weight));
  }
  AbsOrderMap aom;

  for (const auto& kv : frame_poses) {
    aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);
    aom.total_size += POSE_SIZE;
  }

  std::map<int, size_t> apriltag_order;
  for (const auto& kv : apriltag_states) {
    if (kv.first == options.fixed_apriltag_id) continue;
    apriltag_order[kv.first] = aom.total_size;
    aom.total_size += POSE_SIZE;
  }

  for (int iter = 0; iter < num_iterations; iter++) {
    auto t1 = std::chrono::high_resolution_clock::now();

    double rld_error = 0.0;
    Eigen::aligned_vector<RelLinData> rld_vec;
    if (options.use_visual) {
    linearizeHelper(rld_vec, lmdb.getObservations(), rld_error);
    logMapperMemory("after visual linearization");
    }

    //      SparseHashAccumulator<double> accum;
    //      accum.reset(aom.total_size);

    //      for (auto& rld : rld_vec) {
    //        rld.invert_keypoint_hessians();

    //        Eigen::MatrixXd rel_H;
    //        Eigen::VectorXd rel_b;
    //        linearizeRel(rld, rel_H, rel_b);

    //        linearizeAbs(rel_H, rel_b, rld, aom, accum);
    //      }

    MapperLinearizeAbsReduce<SparseHashAccumulator<double>> lopt(
        aom, &frame_poses, options.prior_weight, options.prior_huber_thresh);
    tbb::blocked_range<Eigen::aligned_vector<RelLinData>::const_iterator> range(
        rld_vec.begin(), rld_vec.end());
    tbb::blocked_range<Eigen::aligned_vector<RollPitchFactor>::const_iterator>
        range1(roll_pitch_factors.begin(), roll_pitch_factors.end());
    tbb::blocked_range<Eigen::aligned_vector<RelPoseFactor>::const_iterator>
        range2(rel_pose_factors.begin(), rel_pose_factors.end());

    const int linearization_threads =
        std::min(4, tbb::this_task_arena::max_concurrency());
    tbb::task_arena linearization_arena(linearization_threads);
    if (options.use_visual) {
    linearization_arena.execute([&]() { tbb::parallel_reduce(range, lopt); });
    }

    if (config.mapper_use_factors) {
      linearization_arena.execute(
          [&]() { tbb::parallel_reduce(range1, lopt); });
      linearization_arena.execute(
          [&]() { tbb::parallel_reduce(range2, lopt); });
    }

    if (options.anchor_first_pose && !frame_poses.empty()) {
      const int anchor_idx =
          aom.abs_order_map.at(frame_poses.begin()->first).first;
      lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
          anchor_idx, anchor_idx, 1e12 * Sophus::Matrix6d::Identity());
    }

    double apriltag_error = 0.0;
    size_t apriltag_used = 0;
    if (config.mapper_apriltag_enabled) {
      for (const auto& observation : apriltag_observations) {
        const auto tag_it = apriltag_states.find(observation.tag_id);
        const auto pose_it = frame_poses.find(observation.t_ns);
        if (tag_it == apriltag_states.end() || pose_it == frame_poses.end())
          continue;
        const auto tag_corners = makeApriltagCorners(tag_it->second.size_m);
        const int pose_idx = aom.abs_order_map.at(observation.t_ns).first;
        const auto tag_order_it = apriltag_order.find(observation.tag_id);
        const bool tag_variable = tag_order_it != apriltag_order.end();
        const int tag_idx =
            tag_variable ? static_cast<int>(tag_order_it->second) : -1;

        std::array<Eigen::Vector2d, 4> residuals;
        std::array<Eigen::Matrix<double, 2, POSE_SIZE>, 4> J_poses;
        std::array<Eigen::Matrix<double, 2, POSE_SIZE>, 4> J_tags;
        bool detection_valid = true;
        for (int corner = 0; corner < 4; ++corner) {
          Eigen::Vector2d projection;
          if (!projectApriltagCorner(calib, pose_it->second.getPose(),
                                     tag_it->second.T_w_tag, observation.cam_id,
                                     tag_corners[corner], projection,
                                     &J_poses[corner], &J_tags[corner])) {
            detection_valid = false;
            break;
          }
          residuals[corner] = projection - observation.corners_px[corner];
        }
        if (!detection_valid) continue;

        for (int corner = 0; corner < 4; ++corner) {
          double sqrt_weight = 1.0;
          const double tag_huber_thresh =
              options.apriltag_huber_thresh_px >= 0.0
                  ? options.apriltag_huber_thresh_px
                  : config.mapper_apriltag_huber_thresh;
          apriltag_error +=
              options.apriltag_weight *
              robustApriltagError(residuals[corner],
                                  config.mapper_apriltag_obs_std_dev,
                  tag_huber_thresh, &sqrt_weight);
          const double group_sqrt_weight = std::sqrt(options.apriltag_weight);
          const auto J_pose = group_sqrt_weight * sqrt_weight * J_poses[corner];
          const auto J_tag = group_sqrt_weight * sqrt_weight * J_tags[corner];
          const Eigen::Vector2d residual =
              group_sqrt_weight * sqrt_weight * residuals[corner];
          lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
              pose_idx, pose_idx, J_pose.transpose() * J_pose);
          lopt.accum.template addB<POSE_SIZE>(pose_idx,
                                              J_pose.transpose() * residual);
          if (tag_variable) {
            lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
                pose_idx, tag_idx, J_pose.transpose() * J_tag);
            lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
                tag_idx, pose_idx, J_tag.transpose() * J_pose);
            lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
                tag_idx, tag_idx, J_tag.transpose() * J_tag);
            lopt.accum.template addB<POSE_SIZE>(tag_idx,
                                                J_tag.transpose() * residual);
          }
          ++apriltag_used;
        }
      }
    }

    double error_total =
        rld_error + apriltag_error + lopt.rel_error + lopt.roll_pitch_error;

    std::cout << "[LINEARIZE] iter " << iter
              << " before_update_error: vision: " << rld_error
              << " apriltag_error: " << apriltag_error
              << " apriltag_corners: " << apriltag_used
              << " rel_error: " << lopt.rel_error
              << " roll_pitch_error: " << lopt.roll_pitch_error
              << " total: " << error_total << std::endl;

    lopt.accum.iterative_solver = true;
    lopt.accum.print_info = true;

    lopt.accum.setup_solver();
    const Eigen::VectorXd Hdiag = lopt.accum.Hdiagonal();

    bool converged = false;

    if (config.mapper_use_lm) {  // Use Levenberg–Marquardt
      bool step = false;
      int max_iter = 10;

      while (!step && max_iter > 0 && !converged) {
        Eigen::VectorXd Hdiag_lambda = Hdiag * lambda;
        for (int i = 0; i < Hdiag_lambda.size(); i++)
          Hdiag_lambda[i] = std::max(Hdiag_lambda[i], min_lambda);

        const Eigen::VectorXd inc = lopt.accum.solve(&Hdiag_lambda);
        double max_inc = inc.array().abs().maxCoeff();
        if (max_inc < 1e-5) converged = true;

        backup();
        for (auto& tag_kv : apriltag_states)
          tag_kv.second.backup_T_w_tag = tag_kv.second.T_w_tag;

        // apply increment to poses
        for (auto& kv : frame_poses) {
          int idx = aom.abs_order_map.at(kv.first).first;
          BASALT_ASSERT(!kv.second.isLinearized());
          kv.second.applyInc(-inc.segment<POSE_SIZE>(idx));
        }
        for (auto& tag_kv : apriltag_states) {
          const auto order_it = apriltag_order.find(tag_kv.first);
          if (order_it == apriltag_order.end()) continue;
          const int idx = static_cast<int>(order_it->second);
          PoseState<double>::incPose(-inc.segment<POSE_SIZE>(idx),
                                     tag_kv.second.T_w_tag);
        }

        if (options.use_visual) {
        tbb::blocked_range<size_t> keys_range(0, rld_vec.size());
        auto update_points_func = [&](const tbb::blocked_range<size_t>& r) {
          for (size_t i = r.begin(); i != r.end(); ++i) {
            const auto& rld = rld_vec[i];
            updatePoints(aom, rld, inc, lmdb);
          }
        };
        tbb::parallel_for(keys_range, update_points_func);
        }

        double after_update_vision_error = 0;
        double after_apriltag_error = 0;
        double after_rel_error = 0;
        double after_roll_pitch_error = 0;

        if (options.use_visual) computeError(after_update_vision_error);
        after_apriltag_error = computeApriltagError(
            nullptr, options.apriltag_weight, options.apriltag_huber_thresh_px);
        if (config.mapper_use_factors) {
          computeRelPose(after_rel_error, options.prior_weight,
                         options.prior_huber_thresh);
          computeRollPitch(after_roll_pitch_error, options.prior_weight,
                           options.prior_huber_thresh);
        }

        double after_error_total = after_update_vision_error +
                                   after_apriltag_error + after_rel_error +
                                   after_roll_pitch_error;

        double f_diff = (error_total - after_error_total);

        if (f_diff < 0) {
          std::cout << "\t[REJECTED] lambda:" << lambda << " f_diff: " << f_diff
                    << " max_inc: " << max_inc
                    << " vision_error: " << after_update_vision_error
                    << " apriltag_error: " << after_apriltag_error
                    << " rel_error: " << after_rel_error
                    << " roll_pitch_error: " << after_roll_pitch_error
                    << " total: " << after_error_total << std::endl;
          lambda = std::min(max_lambda, lambda_vee * lambda);
          lambda_vee *= 2;

          restore();
          for (auto& tag_kv : apriltag_states)
            tag_kv.second.T_w_tag = tag_kv.second.backup_T_w_tag;
        } else {
          std::cout << "\t[ACCEPTED] lambda:" << lambda << " f_diff: " << f_diff
                    << " max_inc: " << max_inc
                    << " vision_error: " << after_update_vision_error
                    << " apriltag_error: " << after_apriltag_error
                    << " rel_error: " << after_rel_error
                    << " roll_pitch_error: " << after_roll_pitch_error
                    << " total: " << after_error_total << std::endl;

          lambda = std::max(min_lambda, lambda / 3);
          lambda_vee = 2;

          step = true;
          if (accepted_step_callback) accepted_step_callback(iter);
        }

        max_iter--;

        if (after_error_total > error_total) {
          std::cout << "increased error after update!!!" << std::endl;
        }
      }
    } else {  // Use Gauss-Newton
      Eigen::VectorXd Hdiag_lambda = Hdiag * min_lambda;
      for (int i = 0; i < Hdiag_lambda.size(); i++)
        Hdiag_lambda[i] = std::max(Hdiag_lambda[i], min_lambda);

      const Eigen::VectorXd inc = lopt.accum.solve(&Hdiag_lambda);
      double max_inc = inc.array().abs().maxCoeff();
      if (max_inc < 1e-5) converged = true;

      // apply increment to poses
      for (auto& kv : frame_poses) {
        int idx = aom.abs_order_map.at(kv.first).first;
        BASALT_ASSERT(!kv.second.isLinearized());
        kv.second.applyInc(-inc.segment<POSE_SIZE>(idx));
      }
      for (auto& tag_kv : apriltag_states) {
        const auto order_it = apriltag_order.find(tag_kv.first);
        if (order_it == apriltag_order.end()) continue;
        const int idx = static_cast<int>(order_it->second);
        PoseState<double>::incPose(-inc.segment<POSE_SIZE>(idx),
                                   tag_kv.second.T_w_tag);
      }

      if (options.use_visual) {
      tbb::blocked_range<size_t> keys_range(0, rld_vec.size());
      auto update_points_func = [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
          const auto& rld = rld_vec[i];
          updatePoints(aom, rld, inc, lmdb);
        }
      };
      tbb::parallel_for(keys_range, update_points_func);
      }
      if (accepted_step_callback) accepted_step_callback(iter);
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);

    logMapperMemory("iteration complete");
    std::cout << "iter " << iter << " time : " << elapsed.count()
              << "(us),  num_states " << frame_states.size() << " num_poses "
              << frame_poses.size() << std::endl;

    if (converged) break;

    // std::cerr << "LT\n" << LT << std::endl;
    // std::cerr << "z_p\n" << z_p.transpose() << std::endl;
    // std::cerr << "inc\n" << inc.transpose() << std::endl;
  }
  this->obs_std_dev = original_obs_std_dev;
}

Eigen::aligned_map<int64_t, PoseStateWithLin<double>>&
NfrMapper::getFramePoses() {
  return frame_poses;
}

const Eigen::aligned_map<int64_t, PoseStateWithLin<double>>&
NfrMapper::getFramePoses() const {
  return frame_poses;
}

void NfrMapper::computeRelPose(double& rel_error, double weight,
                               double huber_thresh) {
  rel_error = 0;

  for (const RelPoseFactor& rpf : rel_pose_factors) {
    const Sophus::SE3d& pose_i = frame_poses.at(rpf.t_i_ns).getPose();
    const Sophus::SE3d& pose_j = frame_poses.at(rpf.t_j_ns).getPose();

    const Sophus::Vector6d res = relPoseError(rpf.T_i_j, pose_i, pose_j);
    const double squared_error = res.transpose() * rpf.cov_inv * res;
    const double norm = std::sqrt(std::max(0.0, squared_error));
    rel_error +=
        weight * (huber_thresh > 0.0 && norm > huber_thresh
                      ? 2.0 * huber_thresh * norm - huber_thresh * huber_thresh
                      : squared_error);
  }
}

void NfrMapper::computeRollPitch(double& roll_pitch_error, double weight,
                                 double huber_thresh) {
  roll_pitch_error = 0;

  for (const RollPitchFactor& rpf : roll_pitch_factors) {
    const Sophus::SE3d& pose = frame_poses.at(rpf.t_ns).getPose();

    const Sophus::Vector2d res = rollPitchError(pose, rpf.R_w_i_meas);
    const double squared_error = res.transpose() * rpf.cov_inv * res;
    const double norm = std::sqrt(std::max(0.0, squared_error));
    roll_pitch_error +=
        weight * (huber_thresh > 0.0 && norm > huber_thresh
                      ? 2.0 * huber_thresh * norm - huber_thresh * huber_thresh
                      : squared_error);
  }
}

void NfrMapper::setApriltagCanonicalPoses(
    const Eigen::aligned_map<int, Sophus::SE3d>& poses) {
  apriltag_canonical_poses = poses;
  std::cout << "Mapper loaded " << apriltag_canonical_poses.size()
            << " canonical AprilTag poses" << std::endl;
}

bool NfrMapper::acceptCanonicalApriltagObservation(
    const MapperApriltagObservation& observation) {
  if (!config.apriltag_canonical_enabled) return true;
  if (std::find(config.apriltag_canonical_ids.begin(),
                config.apriltag_canonical_ids.end(),
                observation.tag_id) == config.apriltag_canonical_ids.end()) {
    ++apriltag_canonical_rejected_id_count;
    return false;
  }
  const auto canonical_it = apriltag_canonical_poses.find(observation.tag_id);
  const auto frame_it = frame_poses.find(observation.t_ns);
  if (canonical_it == apriltag_canonical_poses.end() ||
      frame_it == frame_poses.end() ||
      observation.cam_id >= calib.T_i_c.size()) {
    ++apriltag_canonical_rejected_missing_pose_count;
    return false;
  }
  const Sophus::SE3d T_w_tag_candidate = frame_it->second.getPose() *
                                         calib.T_i_c[observation.cam_id] *
      observation.T_c_tag;
  if ((T_w_tag_candidate.translation() - canonical_it->second.translation())
          .norm() > config.apriltag_canonical_max_position_error_m) {
    ++apriltag_canonical_rejected_position_count;
    return false;
  }
  return true;
}

void NfrMapper::reset_apriltag_detection() {
  apriltag_observations.clear();
  apriltag_states.clear();
  apriltag_unmapped_detection_count = 0;
  apriltag_filtered_id_count = 0;
  apriltag_canonical_rejected_id_count = 0;
  apriltag_canonical_rejected_missing_pose_count = 0;
  apriltag_canonical_rejected_position_count = 0;
}

void NfrMapper::add_apriltag_detections(
    int64_t t_ns, size_t cam_id,
    const std::vector<ApriltagDetection>& detections) {
  if (!config.mapper_apriltag_enabled || frame_poses.count(t_ns) == 0 ||
      cam_id >= calib.intrinsics.size() || cam_id >= calib.T_i_c.size()) {
    return;
  }
  if (!config.mapper_apriltag_allowed_cams.empty() &&
        std::find(config.mapper_apriltag_allowed_cams.begin(),
                  config.mapper_apriltag_allowed_cams.end(),
                  static_cast<int>(cam_id)) ==
            config.mapper_apriltag_allowed_cams.end()) {
    return;
    }

  for (const auto& detection : detections) {
      if (!config.isApriltagIdAllowed(detection.id)) {
        ++apriltag_filtered_id_count;
        continue;
      }
      const std::optional<double> tag_size_m = apriltagSizeForId(
        config.apriltag_sizes_m, detection.id, config.mapper_apriltag_size_m);
      if (!tag_size_m) {
        ++apriltag_unmapped_detection_count;
        continue;
      }
      MapperApriltagObservation observation;
      observation.t_ns = t_ns;
      observation.cam_id = cam_id;
      observation.tag_id = detection.id;
      observation.tag_size_m = *tag_size_m;
      observation.corners_px = detection.corners;
      observation.observed_perimeter_px = detection.observed_perimeter;
      if (!estimateApriltagPose(calib, cam_id, observation.tag_size_m,
                                observation.corners_px, observation.T_c_tag,
                                observation.init_reproj_rmse_px) ||
          (config.mapper_apriltag_init_max_reproj_error_px > 0.0 &&
           observation.init_reproj_rmse_px >
               config.mapper_apriltag_init_max_reproj_error_px)) {
        continue;
      }
      if (!acceptCanonicalApriltagObservation(observation)) {
        continue;
      }
      apriltag_observations.emplace_back(std::move(observation));
    }
  }

void NfrMapper::detect_apriltags_for_image(int64_t t_ns,
                                           const OpticalFlowInput::Ptr& input) {
  if (!config.mapper_apriltag_enabled || !input ||
      frame_poses.count(t_ns) == 0) {
    return;
  }

  ApriltagDetector detector(0);
  for (size_t cam_id = 0;
       cam_id < input->img_data.size() && cam_id < calib.intrinsics.size();
       ++cam_id) {
    const auto& image = input->img_data[cam_id].img;
    if (!image) continue;
    std::vector<ApriltagDetection> detections;
    detector.detectTagQuads(*image, detections);
    add_apriltag_detections(t_ns, cam_id, detections);
  }
}

void NfrMapper::finalize_apriltag_detection() {
  apriltag_states.clear();
  if (!config.mapper_apriltag_enabled) return;

  std::sort(apriltag_observations.begin(), apriltag_observations.end(),
            [](const auto& lhs, const auto& rhs) {
              return std::tie(lhs.tag_id, lhs.t_ns, lhs.cam_id) <
                     std::tie(rhs.tag_id, rhs.t_ns, rhs.cam_id);
            });

  std::map<int, std::vector<const MapperApriltagObservation*>> by_tag;
  for (const auto& observation : apriltag_observations) {
    by_tag[observation.tag_id].push_back(&observation);
  }

  for (const auto& [tag_id, observations] : by_tag) {
    std::set<int64_t> frames;
    for (const auto* observation : observations) {
      frames.insert(observation->t_ns);
    }
    if (frames.size() <
        static_cast<size_t>(config.mapper_apriltag_min_frames_per_tag)) {
      continue;
    }

    MapperApriltagState state;
    state.size_m = observations.front()->tag_size_m;
    const auto canonical_it = apriltag_canonical_poses.find(tag_id);
    state.T_w_tag =
        config.apriltag_canonical_enabled &&
                canonical_it != apriltag_canonical_poses.end()
            ? canonical_it->second
            : robustApriltagWorldPose(observations, frame_poses, calib);
    state.observation_count = observations.size();
    state.frame_count = frames.size();
    apriltag_states.emplace(tag_id, std::move(state));
  }

  std::cout << "AprilTag mapper streaming detection: accepted "
            << apriltag_observations.size() << " unmapped "
            << apriltag_unmapped_detection_count << " filtered "
            << apriltag_filtered_id_count << " active_tags "
            << apriltag_states.size() << " canonical_rejected_id "
            << apriltag_canonical_rejected_id_count
            << " canonical_rejected_missing_pose "
            << apriltag_canonical_rejected_missing_pose_count
            << " canonical_rejected_position "
            << apriltag_canonical_rejected_position_count << std::endl;
}

void NfrMapper::detect_apriltags() {
  reset_apriltag_detection();
  if (!config.mapper_apriltag_enabled) return;
  struct Job {
    int64_t t_ns;
    size_t cam_id;
  };
  struct Result {
    std::vector<MapperApriltagObservation> observations;
    size_t raw = 0;
    size_t unmapped = 0;
    size_t filtered = 0;
    size_t rejected = 0;
  };
  std::vector<Job> jobs;
  for (const auto& pose_kv : frame_poses) {
    const auto image_it = img_data.find(pose_kv.first);
    if (image_it == img_data.end() || !image_it->second) continue;
    for (size_t cam = 0;
         cam < image_it->second->img_data.size() &&
         cam < calib.intrinsics.size() && cam < calib.T_i_c.size();
         ++cam) {
      if (!config.mapper_apriltag_allowed_cams.empty() &&
          std::find(config.mapper_apriltag_allowed_cams.begin(),
                    config.mapper_apriltag_allowed_cams.end(),
                    static_cast<int>(cam)) ==
              config.mapper_apriltag_allowed_cams.end()) {
        continue;
      }
      if (image_it->second->img_data[cam].img)
        jobs.push_back({pose_kv.first, cam});
    }
  }
  std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) {
    return std::tie(a.t_ns, a.cam_id) < std::tie(b.t_ns, b.cam_id);
  });
  std::vector<Result> results(jobs.size());
  const auto& image_map = img_data;
  tbb::enumerable_thread_specific<std::unique_ptr<ApriltagDetector>> detectors(
      []() { return std::make_unique<ApriltagDetector>(0); });
  auto work = [&]() {
    tbb::parallel_for(
        tbb::blocked_range<size_t>(0, jobs.size()),
        [&](const tbb::blocked_range<size_t>& range) {
          ApriltagDetector& detector = *detectors.local();
          for (size_t i = range.begin(); i != range.end(); ++i) {
            const auto& job = jobs[i];
            const auto& image =
                image_map.at(job.t_ns)->img_data[job.cam_id].img;
            if (!image) continue;
            std::vector<ApriltagDetection> detections;
            detector.detectTagQuads(*image, detections);
            results[i].raw = detections.size();
            for (const auto& detection : detections) {
              if (!config.isApriltagIdAllowed(detection.id)) {
                ++results[i].filtered;
                continue;
              }
              const std::optional<double> tag_size_m =
                  apriltagSizeForId(config.apriltag_sizes_m, detection.id,
                  config.mapper_apriltag_size_m);
              if (!tag_size_m) {
                ++results[i].unmapped;
                continue;
              }
              MapperApriltagObservation obs;
              obs.t_ns = job.t_ns;
              obs.cam_id = job.cam_id;
              obs.tag_id = detection.id;
              obs.tag_size_m = *tag_size_m;
              obs.corners_px = detection.corners;
              obs.observed_perimeter_px = detection.observed_perimeter;
              if (!estimateApriltagPose(calib, job.cam_id, obs.tag_size_m,
                                        obs.corners_px, obs.T_c_tag,
                                        obs.init_reproj_rmse_px) ||
                  (config.mapper_apriltag_init_max_reproj_error_px > 0.0 &&
                   obs.init_reproj_rmse_px >
                       config.mapper_apriltag_init_max_reproj_error_px)) {
                ++results[i].rejected;
                continue;
              }
              results[i].observations.emplace_back(std::move(obs));
            }
          }
        });
  };
  const auto start = std::chrono::high_resolution_clock::now();
  if (config.mapper_apriltag_detection_threads > 0) {
    tbb::task_arena arena(config.mapper_apriltag_detection_threads);
    arena.execute(work);
  } else {
    work();
  }
  size_t raw = 0, unmapped = 0, filtered = 0, rejected = 0;
  apriltag_unmapped_detection_count = 0;
  std::vector<size_t> per_camera(calib.intrinsics.size(), 0);
  for (auto& result : results) {
    raw += result.raw;
    unmapped += result.unmapped;
    filtered += result.filtered;
    rejected += result.rejected;
    for (auto& obs : result.observations) {
      if (!acceptCanonicalApriltagObservation(obs)) {
        ++rejected;
        continue;
      }
      ++per_camera[obs.cam_id];
      apriltag_observations.emplace_back(std::move(obs));
    }
  }
  std::sort(apriltag_observations.begin(), apriltag_observations.end(),
            [](const auto& a, const auto& b) {
              return std::tie(a.tag_id, a.t_ns, a.cam_id) <
                     std::tie(b.tag_id, b.t_ns, b.cam_id);
            });
  std::map<int, std::vector<const MapperApriltagObservation*>> by_tag;
  for (const auto& obs : apriltag_observations)
    by_tag[obs.tag_id].push_back(&obs);
  for (const auto& tag_kv : by_tag) {
    std::set<int64_t> frames;
    for (const auto* obs : tag_kv.second) frames.insert(obs->t_ns);
    if (frames.size() <
        static_cast<size_t>(config.mapper_apriltag_min_frames_per_tag))
      continue;
    MapperApriltagState state;
    state.size_m = tag_kv.second.front()->tag_size_m;
    const auto canonical_it = apriltag_canonical_poses.find(tag_kv.first);
    state.T_w_tag =
        config.apriltag_canonical_enabled &&
                canonical_it != apriltag_canonical_poses.end()
            ? canonical_it->second
            : robustApriltagWorldPose(tag_kv.second, frame_poses, calib);
    state.observation_count = tag_kv.second.size();
    state.frame_count = frames.size();

    const auto tag_corners = makeApriltagCorners(state.size_m);
    for (int iteration = 0; iteration < 5; ++iteration) {
      Sophus::Matrix6d H = Sophus::Matrix6d::Zero();
      Sophus::Vector6d b = Sophus::Vector6d::Zero();
      size_t used = 0;
      for (const auto* obs : tag_kv.second) {
        const Sophus::SE3d& T_w_i = frame_poses.at(obs->t_ns).getPose();
        for (int corner = 0; corner < 4; ++corner) {
          Eigen::Vector2d projection;
          Eigen::Matrix<double, 2, POSE_SIZE> J_tag;
          if (!projectApriltagCorner(calib, T_w_i, state.T_w_tag, obs->cam_id,
                                     tag_corners[corner], projection, nullptr,
                                     &J_tag))
            continue;
          const Eigen::Vector2d residual = projection - obs->corners_px[corner];
          double sqrt_weight = 1.0;
          robustApriltagError(residual, config.mapper_apriltag_obs_std_dev,
                              config.mapper_apriltag_huber_thresh,
                              &sqrt_weight);
          const auto J = sqrt_weight * J_tag;
          const Eigen::Vector2d r = sqrt_weight * residual;
          H.noalias() += J.transpose() * J;
          b.noalias() += J.transpose() * r;
          ++used;
        }
      }
      if (used < 4) break;
      H.diagonal().array() += 1e-6 * H.diagonal().array().abs().max(1.0);
      const Sophus::Vector6d increment = -H.ldlt().solve(b);
      if (!increment.allFinite()) break;
      PoseState<double>::incPose(increment, state.T_w_tag);
      if (increment.lpNorm<Eigen::Infinity>() < 1e-8) break;
    }
    apriltag_states.emplace(tag_kv.first, std::move(state));
  }
  apriltag_unmapped_detection_count = unmapped;
  apriltag_filtered_id_count = filtered;
  const double elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::high_resolution_clock::now() - start)
                             .count() *
                         1e-6;
  std::cout << "AprilTag mapper detection: jobs " << jobs.size() << " raw "
            << raw << " accepted " << apriltag_observations.size()
            << " unmapped " << unmapped << " filtered " << filtered
            << " rejected " << rejected
            << " active_tags " << apriltag_states.size() << " time " << elapsed
            << "s";
  for (size_t cam = 0; cam < per_camera.size(); ++cam)
    std::cout << " cam" << cam << "=" << per_camera[cam];
  std::cout << std::endl;
}

double NfrMapper::computeApriltagError(size_t* used_observations, double weight,
                                        double huber_thresh_px) const {
  if (used_observations) *used_observations = 0;
  if (!config.mapper_apriltag_enabled || apriltag_states.empty()) return 0.0;
  double error = 0.0;
  for (const auto& obs : apriltag_observations) {
    const auto tag_it = apriltag_states.find(obs.tag_id);
    const auto pose_it = frame_poses.find(obs.t_ns);
    if (tag_it == apriltag_states.end() || pose_it == frame_poses.end())
      continue;
    const auto corners_tag = makeApriltagCorners(tag_it->second.size_m);
    std::array<Eigen::Vector2d, 4> residuals;
    bool valid = true;
    for (int corner = 0; corner < 4; ++corner) {
      Eigen::Vector2d projection;
      if (!projectApriltagCorner(calib, pose_it->second.getPose(),
                                 tag_it->second.T_w_tag, obs.cam_id,
                                 corners_tag[corner], projection)) {
        valid = false;
        break;
      }
      residuals[corner] = projection - obs.corners_px[corner];
    }
    if (!valid) continue;
    for (const auto& residual : residuals) {
      const double tag_huber_thresh = huber_thresh_px >= 0.0
                                          ? huber_thresh_px
                                 : config.mapper_apriltag_huber_thresh;
      error += weight * robustApriltagError(residual,
                                            config.mapper_apriltag_obs_std_dev,
                            tag_huber_thresh);
      if (used_observations) ++*used_observations;
    }
  }
  return error;
}

void NfrMapper::add_precomputed_keypoints(const MapperFeatureFrame& frame) {
  if (frame_poses.count(frame.t_ns) == 0) return;
  if (frame.cameras.size() != calib.intrinsics.size()) {
    throw std::runtime_error("mapper feature camera count mismatch at " +
                             std::to_string(frame.t_ns));
  }

  for (size_t cam_id = 0; cam_id < frame.cameras.size(); ++cam_id) {
    const MapperCameraFeatures& camera = frame.cameras[cam_id];
    const TimeCamId tcid(frame.t_ns, cam_id);
    KeypointsData kd = keypointsFromMapperFeatures(camera);
    std::vector<bool> success;
    calib.intrinsics[cam_id].unproject(kd.corners, kd.corners_3d, success);
    hash_bow_database->compute_bow(kd.corner_descriptors, kd.hashes,
                                   kd.bow_vector);
    hash_bow_database->add_to_database(tcid, kd.bow_vector);
    feature_corners[tcid] = std::move(kd);
  }
}

void NfrMapper::detect_keypoints_for_image(int64_t t_ns,
                                           const OpticalFlowInput::Ptr& input) {
  if (!input || frame_poses.count(t_ns) == 0) return;

  for (size_t cam_id = 0; cam_id < input->img_data.size(); ++cam_id) {
    if (!input->img_data[cam_id].img) continue;

    const TimeCamId tcid(t_ns, cam_id);
    KeypointsData& kd = feature_corners[tcid];
    const Image<const uint16_t> img =
        input->img_data[cam_id].img->Reinterpret<const uint16_t>();

    detectKeypointsMapping(img, kd, config.mapper_detection_num_points,
                           &feature_mask, cam_id);
    computeAngles(img, kd, true);
    computeDescriptors(img, kd);

    std::vector<bool> success;
    calib.intrinsics[cam_id].unproject(kd.corners, kd.corners_3d, success);
    hash_bow_database->compute_bow(kd.corner_descriptors, kd.hashes,
                                   kd.bow_vector);
    hash_bow_database->add_to_database(tcid, kd.bow_vector);
  }
}

void NfrMapper::detect_keypoints() {
  std::vector<int64_t> keys;
  for (const auto& kv : img_data) {
    if (frame_poses.count(kv.first) > 0) {
      keys.emplace_back(kv.first);
    }
  }

  auto t1 = std::chrono::high_resolution_clock::now();

  tbb::parallel_for(
      tbb::blocked_range<size_t>(0, keys.size()),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t j = r.begin(); j != r.end(); ++j) {
          auto kv = img_data.find(keys[j]);
          if (kv->second.get()) {
            for (size_t i = 0; i < kv->second->img_data.size(); i++) {
              TimeCamId tcid(kv->first, i);
              KeypointsData& kd = feature_corners[tcid];

              if (!kv->second->img_data[i].img.get()) continue;

              const Image<const uint16_t> img =
                  kv->second->img_data[i].img->Reinterpret<const uint16_t>();

              detectKeypointsMapping(img, kd,
                                     config.mapper_detection_num_points,
                                     &feature_mask, tcid.cam_id);
              computeAngles(img, kd, true);
              computeDescriptors(img, kd);

              std::vector<bool> success;
              calib.intrinsics[tcid.cam_id].unproject(kd.corners, kd.corners_3d,
                                                      success);

              hash_bow_database->compute_bow(kd.corner_descriptors, kd.hashes,
                                             kd.bow_vector);

              hash_bow_database->add_to_database(tcid, kd.bow_vector);

              // std::cout << "bow " << kd.bow_vector.size() << " desc "
              //          << kd.corner_descriptors.size() << std::endl;
            }
          }
        }
      });

  auto t2 = std::chrono::high_resolution_clock::now();

  auto elapsed1 =
      std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);

  std::cout << "Processed " << feature_corners.size() << " frames."
            << std::endl;

  std::cout << "Detection time: " << elapsed1.count() * 1e-6 << "s."
            << std::endl;
}

void NfrMapper::match_stereo() {
  // Pose of camera 1 (right) w.r.t camera 0 (left)
  const Sophus::SE3d T_0_1 = calib.T_i_c[0].inverse() * calib.T_i_c[1];

  // Essential matrix
  Eigen::Matrix4d E;
  computeEssential(T_0_1, E);

  std::vector<int64_t> stereo_timestamps;
  stereo_timestamps.reserve(frame_poses.size());
  for (const auto& [t_ns, unused_pose] : frame_poses) {
    (void)unused_pose;
    if (feature_corners.count(TimeCamId(t_ns, 0)) != 0 &&
        feature_corners.count(TimeCamId(t_ns, 1)) != 0) {
      stereo_timestamps.push_back(t_ns);
    }
  }
  std::cout << "Matching " << stereo_timestamps.size() << " stereo pairs..."
            << std::endl;

  int num_matches = 0;
  int num_inliers = 0;

  for (int64_t t_ns : stereo_timestamps) {
    const TimeCamId tcid1(t_ns, 0), tcid2(t_ns, 1);

    MatchData md;
    md.T_i_j = T_0_1;

    const KeypointsData& kd1 = feature_corners.at(tcid1);
    const KeypointsData& kd2 = feature_corners.at(tcid2);

    matchDescriptors(kd1.corner_descriptors, kd2.corner_descriptors, md.matches,
                     config.mapper_max_hamming_distance,
                     config.mapper_second_best_test_ratio);

    num_matches += md.matches.size();

    findInliersEssential(kd1, kd2, E, 1e-3, md);

    if (md.inliers.size() > 16) {
      num_inliers += md.inliers.size();
      if (!retain_raw_matches) {
        md.matches.clear();
        md.matches.shrink_to_fit();
      }
      feature_matches.insert_or_assign(std::make_pair(tcid1, tcid2),
                                       std::move(md));
    }
  }

  std::cout << "Matched " << stereo_timestamps.size() << " stereo pairs with "
            << num_inliers << " inlier matches (" << num_matches << " total)."
            << std::endl;
}

void NfrMapper::match_all() {
  std::vector<TimeCamId> keys;
  std::unordered_map<TimeCamId, size_t> id_to_key_idx;

  for (const auto& kv : feature_corners) {
    id_to_key_idx[kv.first] = keys.size();
    keys.push_back(kv.first);
  }

  auto t1 = std::chrono::high_resolution_clock::now();

  struct match_pair {
    size_t i;
    size_t j;
    double score;
  };

  tbb::concurrent_vector<match_pair> ids_to_match;

  tbb::blocked_range<size_t> keys_range(0, keys.size());
  auto compute_pairs = [&](const tbb::blocked_range<size_t>& r) {
    for (size_t i = r.begin(); i != r.end(); ++i) {
      const TimeCamId& tcid = keys[i];
      const KeypointsData& kd = feature_corners.at(tcid);

      std::vector<std::pair<TimeCamId, double>> results;

      hash_bow_database->querry_database(kd.bow_vector,
                                         config.mapper_num_frames_to_match,
                                         results, &tcid.frame_id);

      // std::cout << "Closest frames for " << tcid << ": ";
      for (const auto& otcid_score : results) {
        // std::cout << otcid_score.first << "(" << otcid_score.second << ")
        // ";
        if (otcid_score.first.frame_id != tcid.frame_id &&
            otcid_score.second > config.mapper_frames_to_match_threshold) {
          match_pair m;
          m.i = i;
          m.j = id_to_key_idx.at(otcid_score.first);
          m.score = otcid_score.second;

          ids_to_match.emplace_back(m);
        }
      }
      // std::cout << std::endl;
    }
  };

  tbb::parallel_for(keys_range, compute_pairs);
  // compute_pairs(keys_range);

  auto t2 = std::chrono::high_resolution_clock::now();

  std::cout << "Matching " << ids_to_match.size() << " image pairs..."
            << std::endl;

  std::atomic<int> total_matched = 0;
  std::atomic<int64_t> total_descriptor_matches = 0;
  std::mutex feature_matches_mutex;

  tbb::blocked_range<size_t> range(0, ids_to_match.size());
  auto match_func = [&](const tbb::blocked_range<size_t>& r) {
    int matched = 0;

    for (size_t j = r.begin(); j != r.end(); ++j) {
      const TimeCamId& id1 = keys[ids_to_match[j].i];
      const TimeCamId& id2 = keys[ids_to_match[j].j];

      const KeypointsData& f1 = feature_corners.at(id1);
      const KeypointsData& f2 = feature_corners.at(id2);

      MatchData md;

      matchDescriptors(f1.corner_descriptors, f2.corner_descriptors, md.matches,
                       config.mapper_max_hamming_distance,
                       config.mapper_second_best_test_ratio);
      total_descriptor_matches += md.matches.size();

      if (int(md.matches.size()) > config.mapper_min_matches) {
        matched++;

        findInliersRansac(f1, f2, config.mapper_ransac_threshold,
                          config.mapper_min_matches, md);
      }

      if (!md.inliers.empty()) {
        if (!retain_raw_matches) {
          md.matches.clear();
          md.matches.shrink_to_fit();
        }
        std::lock_guard<std::mutex> lock(feature_matches_mutex);
        feature_matches.insert_or_assign(std::make_pair(id1, id2),
                                         std::move(md));
      }
    }
    total_matched += matched;
  };

  tbb::parallel_for(range, match_func);
  // match_func(range);

  auto t3 = std::chrono::high_resolution_clock::now();

  auto elapsed1 =
      std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
  auto elapsed2 =
      std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2);

  //
  const int64_t num_matches = total_descriptor_matches.load();
  int64_t num_inliers = 0;

  for (const auto& kv : feature_matches) {
    num_inliers += kv.second.inliers.size();
  }

  std::cout << "Matched " << ids_to_match.size() << " image pairs with "
            << num_inliers << " inlier matches (" << num_matches << " total)."
            << std::endl;

  std::cout << "DB query " << elapsed1.count() * 1e-6 << "s. matching "
            << elapsed2.count() * 1e-6
            << "s. Geometric verification attemts: " << total_matched << "."
            << std::endl;
}

MapperMatchStats NfrMapper::match_temporal_pose_guided(int temporal_neighbors) {
  MapperMatchStats stats;
  std::map<size_t, std::vector<TimeCamId>> frames_by_camera;
  for (const auto& [tcid, unused_keypoints] : feature_corners) {
    (void)unused_keypoints;
    frames_by_camera[tcid.cam_id].push_back(tcid);
  }

  for (auto& [unused_cam_id, frames] : frames_by_camera) {
    (void)unused_cam_id;
    std::sort(frames.begin(), frames.end());
    for (size_t i = 0; i < frames.size(); ++i) {
      const size_t end = std::min(
          frames.size(), i + 1 + static_cast<size_t>(temporal_neighbors));
      for (size_t j = i + 1; j < end; ++j) {
        const auto pair = std::make_pair(frames[i], frames[j]);
        if (feature_matches.count(pair) != 0) continue;
        ++stats.candidate_pairs;

        const Sophus::SE3d T_w_c1 =
            frame_poses.at(frames[i].frame_id).getPose() *
            calib.T_i_c.at(frames[i].cam_id);
        const Sophus::SE3d T_w_c2 =
            frame_poses.at(frames[j].frame_id).getPose() *
            calib.T_i_c.at(frames[j].cam_id);
        const Sophus::SE3d T_c1_c2 = T_w_c1.inverse() * T_w_c2;
        if (T_c1_c2.translation().norm() < 1e-6) continue;

        MatchData md;
        md.T_i_j = T_c1_c2;
        const KeypointsData& f1 = feature_corners.at(frames[i]);
        const KeypointsData& f2 = feature_corners.at(frames[j]);
        matchDescriptors(f1.corner_descriptors, f2.corner_descriptors,
                         md.matches, config.mapper_max_hamming_distance,
                         config.mapper_second_best_test_ratio);
        stats.descriptor_matches += md.matches.size();
        if (static_cast<int>(md.matches.size()) <= config.mapper_min_matches)
          continue;

        Eigen::Matrix4d essential;
        computeEssential(T_c1_c2, essential);
        findInliersEssential(f1, f2, essential,
                             config.mapper_pose_guided_epipolar_threshold, md);
        if (static_cast<int>(md.inliers.size()) < config.mapper_min_matches) {
          ++stats.pose_gate_rejected_pairs;
          continue;
        }
        stats.inlier_matches += md.inliers.size();
        ++stats.accepted_pairs;
        if (!retain_raw_matches) {
          md.matches.clear();
          md.matches.shrink_to_fit();
        }
        feature_matches.insert_or_assign(pair, std::move(md));
      }
    }
  }

  std::cout << "Pose-guided temporal matching: candidates "
            << stats.candidate_pairs << " accepted " << stats.accepted_pairs
            << " descriptor_matches " << stats.descriptor_matches << " inliers "
            << stats.inlier_matches << " pose_rejected "
            << stats.pose_gate_rejected_pairs << std::endl;
  return stats;
}

MapperMatchStats NfrMapper::match_all_pose_guided() {
  std::vector<TimeCamId> keys;
  std::unordered_map<TimeCamId, size_t> id_to_key_idx;
  for (const auto& [tcid, unused_keypoints] : feature_corners) {
    (void)unused_keypoints;
    id_to_key_idx[tcid] = keys.size();
    keys.push_back(tcid);
  }

  struct MatchPair {
    size_t i;
    size_t j;
  };
  tbb::concurrent_vector<MatchPair> candidates;
  tbb::parallel_for(tbb::blocked_range<size_t>(0, keys.size()),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t i = range.begin(); i != range.end(); ++i) {
          std::vector<std::pair<TimeCamId, double>> results;
          hash_bow_database->querry_database(
              feature_corners.at(keys[i]).bow_vector,
              config.mapper_num_frames_to_match, results,
              &keys[i].frame_id);
          for (const auto& [other, score] : results) {
            const auto other_it = id_to_key_idx.find(other);
            if (other_it == id_to_key_idx.end() ||
                other.frame_id == keys[i].frame_id ||
                score <= config.mapper_frames_to_match_threshold)
              continue;
            size_t first = i;
            size_t second = other_it->second;
                          if (keys[second] < keys[first])
                            std::swap(first, second);
                          if (feature_matches.count(std::make_pair(
                                  keys[first], keys[second])) != 0)
              continue;
            candidates.push_back({first, second});
          }
        }
      });

  std::vector<MatchPair> unique_candidates(candidates.begin(),
                                            candidates.end());
  std::sort(unique_candidates.begin(), unique_candidates.end(),
            [&](const auto& lhs, const auto& rhs) {
              return std::tie(keys[lhs.i], keys[lhs.j]) <
                     std::tie(keys[rhs.i], keys[rhs.j]);
            });
  unique_candidates.erase(
      std::unique(unique_candidates.begin(), unique_candidates.end(),
                  [](const auto& lhs, const auto& rhs) {
                    return lhs.i == rhs.i && lhs.j == rhs.j;
                  }),
      unique_candidates.end());

  std::atomic<size_t> descriptor_matches{0};
  std::atomic<size_t> accepted_pairs{0};
  std::atomic<size_t> inlier_matches{0};
  std::atomic<size_t> pose_rejected{0};
  std::mutex matches_mutex;
  const double rotation_gate_rad =
      config.mapper_loop_rotation_gate_deg * M_PI / 180.0;
  const double translation_gate_rad =
      config.mapper_loop_translation_gate_deg * M_PI / 180.0;

  tbb::parallel_for(
      tbb::blocked_range<size_t>(0, unique_candidates.size()),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t index = range.begin(); index != range.end(); ++index) {
          const TimeCamId id1 = keys[unique_candidates[index].i];
          const TimeCamId id2 = keys[unique_candidates[index].j];
          const KeypointsData& f1 = feature_corners.at(id1);
          const KeypointsData& f2 = feature_corners.at(id2);
          MatchData md;
          matchDescriptors(f1.corner_descriptors, f2.corner_descriptors,
                           md.matches, config.mapper_max_hamming_distance,
                           config.mapper_second_best_test_ratio);
          descriptor_matches += md.matches.size();
          if (static_cast<int>(md.matches.size()) <= config.mapper_min_matches)
            continue;
          findInliersRansac(f1, f2, config.mapper_ransac_threshold,
                            config.mapper_min_matches, md);
          if (md.inliers.empty()) continue;

          const Sophus::SE3d T_w_c1 = frame_poses.at(id1.frame_id).getPose() *
              calib.T_i_c.at(id1.cam_id);
          const Sophus::SE3d T_w_c2 = frame_poses.at(id2.frame_id).getPose() *
              calib.T_i_c.at(id2.cam_id);
          const Sophus::SE3d predicted = T_w_c1.inverse() * T_w_c2;
          const double rotation_error =
              (predicted.so3().inverse() * md.T_i_j.so3()).log().norm();
          bool pose_consistent = rotation_error <= rotation_gate_rad;

          const double baseline = predicted.translation().norm();
          if (pose_consistent &&
              baseline >= config.mapper_loop_min_baseline_m &&
              md.T_i_j.translation().norm() > 1e-9) {
            const double cosine =
                std::clamp(std::abs(predicted.translation().normalized().dot(
                    md.T_i_j.translation().normalized())),
                0.0, 1.0);
            pose_consistent = std::acos(cosine) <= translation_gate_rad;
          }
          if (!pose_consistent) {
            ++pose_rejected;
            continue;
          }

          if (baseline >= config.mapper_loop_min_baseline_m) {
            MatchData pose_filtered;
            pose_filtered.T_i_j = predicted;
            pose_filtered.matches = md.inliers;
            Eigen::Matrix4d essential;
            computeEssential(predicted, essential);
            findInliersEssential(f1, f2, essential,
                                 config.mapper_pose_guided_epipolar_threshold,
                                 pose_filtered);
            md.inliers = std::move(pose_filtered.inliers);
          }
          if (static_cast<int>(md.inliers.size()) < config.mapper_min_matches) {
            ++pose_rejected;
            continue;
          }

          inlier_matches += md.inliers.size();
          ++accepted_pairs;
          if (!retain_raw_matches) {
            md.matches.clear();
            md.matches.shrink_to_fit();
          }
          std::lock_guard<std::mutex> lock(matches_mutex);
          feature_matches.insert_or_assign(std::make_pair(id1, id2),
                                           std::move(md));
        }
      });

  MapperMatchStats stats;
  stats.candidate_pairs = unique_candidates.size();
  stats.descriptor_matches = descriptor_matches.load();
  stats.accepted_pairs = accepted_pairs.load();
  stats.inlier_matches = inlier_matches.load();
  stats.pose_gate_rejected_pairs = pose_rejected.load();
  std::cout << "Pose-guided BoW matching: candidates " << stats.candidate_pairs
            << " accepted " << stats.accepted_pairs << " descriptor_matches "
            << stats.descriptor_matches << " inliers " << stats.inlier_matches
            << " pose_rejected " << stats.pose_gate_rejected_pairs << std::endl;
  return stats;
}

void NfrMapper::reset_tracks_and_landmarks() {
  feature_tracks.clear();
  lmdb = LandmarkDatabase<Scalar>();
  dynamic_track_stats = {};
}

void NfrMapper::build_tracks() {
  TrackBuilder trackBuilder;
  // Build: Efficient fusion of correspondences
  trackBuilder.Build(feature_matches);
  // Filter: Remove tracks that have conflict
  trackBuilder.Filter(config.mapper_min_track_length);
  // Export tree to usable data structure
  trackBuilder.Export(feature_tracks);

  // info
  size_t inlier_match_count = 0;
  for (const auto& it : feature_matches) {
    inlier_match_count += it.second.inliers.size();
  }

  size_t total_track_obs_count = 0;
  for (const auto& it : feature_tracks) {
    total_track_obs_count += it.second.size();
  }

  std::cout << "Built " << feature_tracks.size() << " feature tracks from "
            << inlier_match_count << " matches. Average track length is "
            << total_track_obs_count / (double)feature_tracks.size() << "."
            << std::endl;
}

void NfrMapper::setup_opt() {
  const double min_triang_distance2 = config.mapper_min_triangulation_dist *
                                      config.mapper_min_triangulation_dist;
  size_t rejected_geometry = 0;
  size_t rejected_reprojection = 0;
  dynamic_track_stats = {};

  for (const auto& [track_id, observations] : feature_tracks) {
    if (observations.size() < 2) continue;

    const MapperTrackStaticScore static_score =
        evaluateTrackStaticConsistency(observations);
    if (config.mapper_dynamic_track_filter_enabled) {
      ++dynamic_track_stats.evaluated;
      if (!static_score.sufficient_evidence) {
        ++dynamic_track_stats.insufficient;
      } else if (static_score.rejected) {
        ++dynamic_track_stats.rejected;
        continue;
      } else if (static_score.static_weight < 1.0) {
        ++dynamic_track_stats.weighted;
      } else {
        ++dynamic_track_stats.static_tracks;
      }
    }

    auto best_host = observations.end();
    auto best_other = observations.end();
    double best_baseline2 = 0.0;
    for (auto first = observations.begin(); first != observations.end();
         ++first) {
      const Sophus::SE3d T_w_first =
          frame_poses.at(first->first.frame_id).getPose() *
          calib.T_i_c.at(first->first.cam_id);
      for (auto second = std::next(first); second != observations.end();
           ++second) {
        const Sophus::SE3d T_w_second =
            frame_poses.at(second->first.frame_id).getPose() *
            calib.T_i_c.at(second->first.cam_id);
        const double baseline2 =
            (T_w_second.translation() - T_w_first.translation()).squaredNorm();
        if (baseline2 > best_baseline2) {
          best_baseline2 = baseline2;
          best_host = first;
          best_other = second;
        }
      }
    }
    if (best_host == observations.end() ||
        best_baseline2 < min_triang_distance2) {
      ++rejected_geometry;
      continue;
    }

    const TimeCamId tcid_h = best_host->first;
    const TimeCamId tcid_o = best_other->first;
    const Eigen::Vector2d pos_2d_h =
        feature_corners.at(tcid_h).corners[best_host->second];
    const Eigen::Vector2d pos_2d_o =
        feature_corners.at(tcid_o).corners[best_other->second];
    Eigen::Vector4d bearing_h;
    Eigen::Vector4d bearing_o;
    if (!calib.intrinsics[tcid_h.cam_id].unproject(pos_2d_h, bearing_h) ||
        !calib.intrinsics[tcid_o.cam_id].unproject(pos_2d_o, bearing_o)) {
      ++rejected_geometry;
      continue;
    }

    const Sophus::SE3d T_w_h = frame_poses.at(tcid_h.frame_id).getPose() *
        calib.T_i_c.at(tcid_h.cam_id);
    const Sophus::SE3d T_w_o = frame_poses.at(tcid_o.frame_id).getPose() *
        calib.T_i_c.at(tcid_o.cam_id);
    const Eigen::Vector4d triangulated = triangulate(
        bearing_h.head<3>(), bearing_o.head<3>(), T_w_h.inverse() * T_w_o);
    if (!triangulated.array().isFinite().all() || triangulated[3] <= 0.0 ||
        triangulated[3] > 2.0) {
      ++rejected_geometry;
      continue;
    }

    const Eigen::Vector3d p_h = triangulated.head<3>() / triangulated[3];
    const Eigen::Vector3d p_w = T_w_h * p_h;
    std::vector<double> reprojection_errors;
    reprojection_errors.reserve(observations.size());
    for (const auto& [tcid, feature_id] : observations) {
      const Sophus::SE3d T_w_c =
          frame_poses.at(tcid.frame_id).getPose() * calib.T_i_c.at(tcid.cam_id);
      const Eigen::Vector3d p_c = T_w_c.inverse() * p_w;
      Eigen::Vector4d p_c_h;
      p_c_h << p_c, 1.0;
      Eigen::Vector2d projection;
      if (!calib.intrinsics[tcid.cam_id].project(p_c_h, projection) ||
          !projection.allFinite())
        continue;
      reprojection_errors.push_back(
          (projection - feature_corners.at(tcid).corners[feature_id]).norm());
    }
    if (reprojection_errors.size() < 2) {
      ++rejected_geometry;
      continue;
    }
    const size_t median_index = reprojection_errors.size() / 2;
    std::nth_element(reprojection_errors.begin(),
                     reprojection_errors.begin() + median_index,
                     reprojection_errors.end());
    if (reprojection_errors[median_index] > 3.0) {
      ++rejected_reprojection;
      continue;
    }

    Keypoint<Scalar> landmark;
    landmark.host_kf_id = tcid_h;
    landmark.direction = StereographicParam<double>::project(triangulated);
    landmark.inv_dist = triangulated[3];
    landmark.static_weight = static_score.static_weight;
    lmdb.addLandmark(track_id, landmark);
    for (const auto& [tcid, feature_id] : observations) {
      KeypointObservation<Scalar> observation;
      observation.kpt_id = track_id;
      observation.pos = feature_corners.at(tcid).corners[feature_id];
      lmdb.addObservation(tcid, observation);
    }
  }

  std::cout << "Mapper triangulation: landmarks " << lmdb.numLandmarks()
            << " rejected_geometry " << rejected_geometry
            << " rejected_reprojection " << rejected_reprojection << std::endl;
  if (config.mapper_dynamic_track_filter_enabled) {
    std::cout << "Mapper dynamic track filter: evaluated "
              << dynamic_track_stats.evaluated << " insufficient "
              << dynamic_track_stats.insufficient << " rejected "
              << dynamic_track_stats.rejected << " weighted "
              << dynamic_track_stats.weighted << " static "
              << dynamic_track_stats.static_tracks << std::endl;
  }
}

}  // namespace basalt
