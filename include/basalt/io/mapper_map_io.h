#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <basalt/utils/common_types.h>
#include <basalt/calibration/calibration.hpp>

#include <cereal/types/bitset.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/vector.hpp>

namespace basalt {

class NfrMapper;

constexpr uint32_t kMapperMapFormatVersion = 1;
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

struct MapperMap {
  uint32_t version = kMapperMapFormatVersion;
  std::string session_name;
  Calibration<double> calibration;
  std::vector<MapperMapKeyframe> keyframes;
  std::vector<MapperMapImage> images;
  std::vector<MapperMapLandmark> landmarks;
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
void serialize(Archive& ar, basalt::MapperMap& value) {
  ar(value.version, value.session_name, value.calibration, value.keyframes,
     value.images, value.landmarks);
}

}  // namespace cereal
