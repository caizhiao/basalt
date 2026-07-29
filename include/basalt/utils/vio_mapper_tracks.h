#pragma once

#include <bitset>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include <cereal/types/bitset.hpp>
#include <cereal/types/memory.hpp>
#include <cereal/types/vector.hpp>

#include <basalt/utils/common_types.h>

namespace basalt {

constexpr uint32_t kVioMapperTracksFormatVersion = 1;

struct VioMapperTrackObservation {
  TimeCamId tcid;
  Eigen::Vector2d point_px = Eigen::Vector2d::Zero();
  std::bitset<256> descriptor;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  template <class Archive>
  void serialize(Archive& archive) {
    archive(tcid, point_px, descriptor);
  }
};

struct VioMapperTrack {
  int64_t export_id = -1;
  int64_t vio_track_id = -1;
  TimeCamId host_tcid;
  Eigen::Vector3d p_c_host = Eigen::Vector3d::Zero();
  double static_weight = 1.0;
  double reprojection_rmse_px = 0.0;
  double max_parallax_deg = 0.0;
  uint32_t observation_count = 0;
  std::bitset<256> descriptor;
  Eigen::aligned_vector<VioMapperTrackObservation> observations;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  template <class Archive>
  void serialize(Archive& archive) {
    archive(export_id, vio_track_id, host_tcid, p_c_host, static_weight,
            reprojection_rmse_px, max_parallax_deg, observation_count,
            descriptor, observations);
  }
};

struct VioMapperTrackPacket {
  using Ptr = std::shared_ptr<VioMapperTrackPacket>;

  uint32_t version = kVioMapperTracksFormatVersion;
  int64_t marginalization_t_ns = 0;
  Eigen::aligned_vector<VioMapperTrack> tracks;

  template <class Archive>
  void serialize(Archive& archive) {
    archive(version, marginalization_t_ns, tracks);
  }
};

}  // namespace basalt
