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

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <tuple>

#include <opencv2/calib3d.hpp>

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
  size_t asize = m.aom.total_size;
  // std::cout << "asize " << asize << std::endl;

  Eigen::FullPivHouseholderQR<Eigen::MatrixXd> qr(m.abs_H);
  if (qr.rank() != m.abs_H.cols()) return false;

  Eigen::MatrixXd cov_old = qr.solve(Eigen::MatrixXd::Identity(asize, asize));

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

    if (!config.mapper_no_factor_weights) {
      rpf.cov_inv = cov_new.block<2, 2>(4, 4).inverse();
    } else {
      rpf.cov_inv.setIdentity();
    }

    if (m.use_imu) {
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

    if (!config.mapper_no_factor_weights) {
      cov_new.ldlt().solveInPlace(rpf.cov_inv);
    }

    // std::cout << "rpf.cov_inv\n" << rpf.cov_inv << std::endl;

    rel_pose_factors.emplace_back(rpf);
  }

  return true;
}

void NfrMapper::optimize(int num_iterations) {
  AbsOrderMap aom;

  for (const auto& kv : frame_poses) {
    aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);
    aom.total_size += POSE_SIZE;
  }

  std::map<int, size_t> apriltag_order;
  for (const auto& kv : apriltag_states) {
    apriltag_order[kv.first] = aom.total_size;
    aom.total_size += POSE_SIZE;
  }

  for (int iter = 0; iter < num_iterations; iter++) {
    auto t1 = std::chrono::high_resolution_clock::now();

    double rld_error;
    Eigen::aligned_vector<RelLinData> rld_vec;
    linearizeHelper(rld_vec, lmdb.getObservations(), rld_error);
    logMapperMemory("after visual linearization");

    //      SparseHashAccumulator<double> accum;
    //      accum.reset(aom.total_size);

    //      for (auto& rld : rld_vec) {
    //        rld.invert_keypoint_hessians();

    //        Eigen::MatrixXd rel_H;
    //        Eigen::VectorXd rel_b;
    //        linearizeRel(rld, rel_H, rel_b);

    //        linearizeAbs(rel_H, rel_b, rld, aom, accum);
    //      }

    MapperLinearizeAbsReduce<SparseHashAccumulator<double>> lopt(aom,
                                                                 &frame_poses);
    tbb::blocked_range<Eigen::aligned_vector<RelLinData>::const_iterator> range(
        rld_vec.begin(), rld_vec.end());
    tbb::blocked_range<Eigen::aligned_vector<RollPitchFactor>::const_iterator>
        range1(roll_pitch_factors.begin(), roll_pitch_factors.end());
    tbb::blocked_range<Eigen::aligned_vector<RelPoseFactor>::const_iterator>
        range2(rel_pose_factors.begin(), rel_pose_factors.end());

    const int linearization_threads =
        std::min(4, tbb::this_task_arena::max_concurrency());
    tbb::task_arena linearization_arena(linearization_threads);
    linearization_arena.execute([&]() { tbb::parallel_reduce(range, lopt); });

    if (config.mapper_use_factors) {
      linearization_arena.execute(
          [&]() { tbb::parallel_reduce(range1, lopt); });
      linearization_arena.execute(
          [&]() { tbb::parallel_reduce(range2, lopt); });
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
        const int tag_idx =
            static_cast<int>(apriltag_order.at(observation.tag_id));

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
          apriltag_error += robustApriltagError(
              residuals[corner], config.mapper_apriltag_obs_std_dev,
              config.mapper_apriltag_huber_thresh, &sqrt_weight);
          const auto J_pose = sqrt_weight * J_poses[corner];
          const auto J_tag = sqrt_weight * J_tags[corner];
          const Eigen::Vector2d residual = sqrt_weight * residuals[corner];
          lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
              pose_idx, pose_idx, J_pose.transpose() * J_pose);
          lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
              pose_idx, tag_idx, J_pose.transpose() * J_tag);
          lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
              tag_idx, pose_idx, J_tag.transpose() * J_pose);
          lopt.accum.template addH<POSE_SIZE, POSE_SIZE>(
              tag_idx, tag_idx, J_tag.transpose() * J_tag);
          lopt.accum.template addB<POSE_SIZE>(pose_idx,
                                              J_pose.transpose() * residual);
          lopt.accum.template addB<POSE_SIZE>(tag_idx,
                                              J_tag.transpose() * residual);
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
          const int idx = static_cast<int>(apriltag_order.at(tag_kv.first));
          PoseState<double>::incPose(-inc.segment<POSE_SIZE>(idx),
                                     tag_kv.second.T_w_tag);
        }

        // Update points
        tbb::blocked_range<size_t> keys_range(0, rld_vec.size());
        auto update_points_func = [&](const tbb::blocked_range<size_t>& r) {
          for (size_t i = r.begin(); i != r.end(); ++i) {
            const auto& rld = rld_vec[i];
            updatePoints(aom, rld, inc, lmdb);
          }
        };
        tbb::parallel_for(keys_range, update_points_func);

        double after_update_vision_error = 0;
        double after_apriltag_error = 0;
        double after_rel_error = 0;
        double after_roll_pitch_error = 0;

        computeError(after_update_vision_error);
        after_apriltag_error = computeApriltagError();
        if (config.mapper_use_factors) {
          computeRelPose(after_rel_error);
          computeRollPitch(after_roll_pitch_error);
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
        const int idx = static_cast<int>(apriltag_order.at(tag_kv.first));
        PoseState<double>::incPose(-inc.segment<POSE_SIZE>(idx),
                                   tag_kv.second.T_w_tag);
      }

      // Update points
      tbb::blocked_range<size_t> keys_range(0, rld_vec.size());
      auto update_points_func = [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
          const auto& rld = rld_vec[i];
          updatePoints(aom, rld, inc, lmdb);
        }
      };
      tbb::parallel_for(keys_range, update_points_func);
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
}

Eigen::aligned_map<int64_t, PoseStateWithLin<double>>&
NfrMapper::getFramePoses() {
  return frame_poses;
}

void NfrMapper::computeRelPose(double& rel_error) {
  rel_error = 0;

  for (const RelPoseFactor& rpf : rel_pose_factors) {
    const Sophus::SE3d& pose_i = frame_poses.at(rpf.t_i_ns).getPose();
    const Sophus::SE3d& pose_j = frame_poses.at(rpf.t_j_ns).getPose();

    Sophus::Vector6d res = relPoseError(rpf.T_i_j, pose_i, pose_j);

    rel_error += res.transpose() * rpf.cov_inv * res;
  }
}

void NfrMapper::computeRollPitch(double& roll_pitch_error) {
  roll_pitch_error = 0;

  for (const RollPitchFactor& rpf : roll_pitch_factors) {
    const Sophus::SE3d& pose = frame_poses.at(rpf.t_ns).getPose();

    Sophus::Vector2d res = rollPitchError(pose, rpf.R_w_i_meas);

    roll_pitch_error += res.transpose() * rpf.cov_inv * res;
  }
}

void NfrMapper::reset_apriltag_detection() {
  apriltag_observations.clear();
  apriltag_states.clear();
  apriltag_unmapped_detection_count = 0;
}

void NfrMapper::detect_apriltags_for_image(int64_t t_ns,
                                           const OpticalFlowInput::Ptr& input) {
  if (!config.mapper_apriltag_enabled || !input ||
      frame_poses.count(t_ns) == 0) {
    return;
  }

  ApriltagDetector detector(0);
  for (size_t cam_id = 0;
       cam_id < input->img_data.size() && cam_id < calib.intrinsics.size() &&
       cam_id < calib.T_i_c.size();
       ++cam_id) {
    if (!config.mapper_apriltag_allowed_cams.empty() &&
        std::find(config.mapper_apriltag_allowed_cams.begin(),
                  config.mapper_apriltag_allowed_cams.end(),
                  static_cast<int>(cam_id)) ==
            config.mapper_apriltag_allowed_cams.end()) {
      continue;
    }
    const auto& image = input->img_data[cam_id].img;
    if (!image) continue;

    std::vector<ApriltagDetection> detections;
    detector.detectTagQuads(*image, detections);
    for (const auto& detection : detections) {
      const std::optional<double> tag_size_m = apriltagSizeForId(
          config.apriltag_sizes_m, detection.id,
          config.mapper_apriltag_size_m);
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
      apriltag_observations.emplace_back(std::move(observation));
    }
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

    const auto* best = *std::min_element(
        observations.begin(), observations.end(),
        [](const auto* lhs, const auto* rhs) {
          if (lhs->init_reproj_rmse_px != rhs->init_reproj_rmse_px) {
            return lhs->init_reproj_rmse_px < rhs->init_reproj_rmse_px;
          }
          return lhs->observed_perimeter_px > rhs->observed_perimeter_px;
        });

    MapperApriltagState state;
    state.size_m = best->tag_size_m;
    state.T_w_tag = frame_poses.at(best->t_ns).getPose() *
                    calib.T_i_c[best->cam_id] * best->T_c_tag;
    state.observation_count = observations.size();
    state.frame_count = frames.size();
    apriltag_states.emplace(tag_id, std::move(state));
  }

  std::cout << "AprilTag mapper streaming detection: accepted "
            << apriltag_observations.size() << " unmapped "
            << apriltag_unmapped_detection_count << " active_tags "
            << apriltag_states.size() << std::endl;
}

void NfrMapper::detect_apriltags() {
  apriltag_observations.clear();
  apriltag_states.clear();
  apriltag_unmapped_detection_count = 0;
  if (!config.mapper_apriltag_enabled) return;
  struct Job {
    int64_t t_ns;
    size_t cam_id;
  };
  struct Result {
    std::vector<MapperApriltagObservation> observations;
    size_t raw = 0;
    size_t unmapped = 0;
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
              const std::optional<double> tag_size_m = apriltagSizeForId(
                  config.apriltag_sizes_m, detection.id,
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
              if (!estimateApriltagPose(
                      calib, job.cam_id, obs.tag_size_m,
                      obs.corners_px, obs.T_c_tag, obs.init_reproj_rmse_px) ||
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
  size_t raw = 0, unmapped = 0, rejected = 0;
  apriltag_unmapped_detection_count = 0;
  std::vector<size_t> per_camera(calib.intrinsics.size(), 0);
  for (auto& result : results) {
    raw += result.raw;
    unmapped += result.unmapped;
    rejected += result.rejected;
    for (auto& obs : result.observations) {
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
    const auto* best = *std::min_element(
        tag_kv.second.begin(), tag_kv.second.end(),
        [](const auto* a, const auto* b) {
          if (a->init_reproj_rmse_px != b->init_reproj_rmse_px)
            return a->init_reproj_rmse_px < b->init_reproj_rmse_px;
          return a->observed_perimeter_px > b->observed_perimeter_px;
        });
    MapperApriltagState state;
    state.size_m = best->tag_size_m;
    state.T_w_tag = frame_poses.at(best->t_ns).getPose() *
                    calib.T_i_c[best->cam_id] * best->T_c_tag;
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
  const double elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::high_resolution_clock::now() - start)
                             .count() *
                         1e-6;
  std::cout << "AprilTag mapper detection: jobs " << jobs.size() << " raw "
            << raw << " accepted " << apriltag_observations.size()
            << " unmapped " << unmapped << " rejected " << rejected << " active_tags "
            << apriltag_states.size() << " time " << elapsed << "s";
  for (size_t cam = 0; cam < per_camera.size(); ++cam)
    std::cout << " cam" << cam << "=" << per_camera[cam];
  std::cout << std::endl;
}

double NfrMapper::computeApriltagError(size_t* used_observations) const {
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
      error += robustApriltagError(residual, config.mapper_apriltag_obs_std_dev,
                                   config.mapper_apriltag_huber_thresh);
      if (used_observations) ++*used_observations;
    }
  }
  return error;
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
                       70, 1.2);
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

  for (const auto& kv : feature_tracks) {
    if (kv.second.size() < 2) continue;

    // Take first observation as host
    auto it = kv.second.begin();
    TimeCamId tcid_h = it->first;

    FeatureId feat_id_h = it->second;
    Eigen::Vector2d pos_2d_h = feature_corners.at(tcid_h).corners[feat_id_h];
    Eigen::Vector4d pos_3d_h;
    calib.intrinsics[tcid_h.cam_id].unproject(pos_2d_h, pos_3d_h);

    it++;

    for (; it != kv.second.end(); it++) {
      TimeCamId tcid_o = it->first;

      FeatureId feat_id_o = it->second;
      Eigen::Vector2d pos_2d_o = feature_corners.at(tcid_o).corners[feat_id_o];
      Eigen::Vector4d pos_3d_o;
      calib.intrinsics[tcid_o.cam_id].unproject(pos_2d_o, pos_3d_o);

      Sophus::SE3d T_w_h = frame_poses.at(tcid_h.frame_id).getPose() *
                           calib.T_i_c[tcid_h.cam_id];
      Sophus::SE3d T_w_o = frame_poses.at(tcid_o.frame_id).getPose() *
                           calib.T_i_c[tcid_o.cam_id];

      Sophus::SE3d T_h_o = T_w_h.inverse() * T_w_o;

      if (T_h_o.translation().squaredNorm() < min_triang_distance2) continue;

      Eigen::Vector4d pos_3d =
          triangulate(pos_3d_h.head<3>(), pos_3d_o.head<3>(), T_h_o);

      if (!pos_3d.array().isFinite().all() || pos_3d[3] <= 0 || pos_3d[3] > 2.0)
        continue;

      Keypoint<Scalar> pos;
      pos.host_kf_id = tcid_h;
      pos.direction = StereographicParam<double>::project(pos_3d);
      pos.inv_dist = pos_3d[3];

      lmdb.addLandmark(kv.first, pos);

      for (const auto& obs_kv : kv.second) {
        KeypointObservation<Scalar> ko;
        ko.kpt_id = kv.first;
        ko.pos = feature_corners.at(obs_kv.first).corners[obs_kv.second];

        lmdb.addObservation(obs_kv.first, ko);
        // obs[tcid_h][obs_kv.first].emplace_back(ko);
      }
      break;
    }
  }
}

}  // namespace basalt
