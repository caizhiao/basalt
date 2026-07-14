#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <basalt/utils/common_types.h>
#include <basalt/calibration/calibration.hpp>

#include <cereal/types/array.hpp>
#include <cereal/types/bitset.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/vector.hpp>

namespace basalt {

class NfrMapper;

constexpr uint32_t kMapperMapFormatVersion = 3;
constexpr int64_t kInvalidMapperLandmarkId = -1;

struct MapperMapKeyframe {
  int64_t t_ns = 0;
  Sophus::SE3d T_w_i;
};

struct MapperMapImage {
  TimeCamId tcid;
  KeypointsData keypoints;
  std::vector<int64_t> landmark_ids;
};

struct MapperMapLandmark {
  int64_t id = kInvalidMapperLandmarkId;
  Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
  uint32_t observation_count = 0;
};

struct MapperMapApriltag {
  int id = -1;
  double size_m = 0.0;
  Sophus::SE3d T_w_tag;
  uint32_t observation_count = 0;
  uint32_t frame_count = 0;
};

struct MapperMapApriltagObservation {
  int tag_id = -1;
  TimeCamId tcid;
  std::array<Eigen::Vector2d, 4> corners_px;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

struct MapperMap {
  uint32_t version = kMapperMapFormatVersion;
  std::string session_name;
  Calibration<double> calibration;
  std::vector<MapperMapKeyframe> keyframes;
  std::vector<MapperMapImage> images;
  std::vector<MapperMapLandmark> landmarks;
  std::vector<MapperMapApriltag> apriltags;
  Eigen::aligned_vector<MapperMapApriltagObservation> apriltag_observations;
};

MapperMap createMapperMap(const std::string& session_name, NfrMapper& mapper);
void validateMapperMap(const MapperMap& map, const std::string& source_name);
void saveMapperMap(const std::string& path, const MapperMap& map);
MapperMap loadMapperMap(const std::string& path);

}  // namespace basalt

namespace cereal {

template <class Archive>
void serialize(Archive& ar, basalt::MapperMapKeyframe& value) {
  ar(value.t_ns, value.T_w_i);
}

template <class Archive>
void serialize(Archive& ar, basalt::MapperMapImage& value) {
  ar(value.tcid, value.keypoints, value.landmark_ids);
}

template <class Archive>
void serialize(Archive& ar, basalt::MapperMapLandmark& value) {
  ar(value.id, value.p_w, value.observation_count);
}

template <class Archive>
void serialize(Archive& ar, basalt::MapperMapApriltag& value) {
  ar(value.id, value.size_m, value.T_w_tag, value.observation_count,
     value.frame_count);
}

template <class Archive>
void serialize(Archive& ar, basalt::MapperMapApriltagObservation& value) {
  ar(value.tag_id, value.tcid, value.corners_px);
}

template <class Archive>
void serialize(Archive& ar, basalt::MapperMap& value) {
  ar(value.version, value.session_name, value.calibration, value.keyframes,
     value.images, value.landmarks);
  if (value.version >= 2) ar(value.apriltags);
  if (value.version >= 3) ar(value.apriltag_observations);
}

}  // namespace cereal
