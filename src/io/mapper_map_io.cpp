#include <basalt/io/mapper_map_io.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include <basalt/serialization/headers_serialization.h>
#include <basalt/vi_estimator/nfr_mapper.h>

#include <cereal/archives/binary.hpp>

namespace basalt {
namespace {

Eigen::Vector3d landmarkWorldPosition(NfrMapper& mapper,
                                      const Keypoint<double>& landmark) {
  const TimeCamId host = landmark.host_kf_id;
  const auto pose_it = mapper.getFramePoses().find(host.frame_id);
  if (pose_it == mapper.getFramePoses().end()) {
    throw std::runtime_error("landmark host keyframe is missing");
  }
  if (host.cam_id >= mapper.calib.T_i_c.size()) {
    throw std::runtime_error("landmark host camera is outside calibration");
  }

  Eigen::Vector4d p_c =
      StereographicParam<double>::unproject(landmark.direction);
  p_c[3] = landmark.inv_dist;
  const Eigen::Vector4d p_w =
      (pose_it->second.getPose() * mapper.calib.T_i_c[host.cam_id]).matrix() *
      p_c;
  if (!p_w.allFinite() || std::abs(p_w[3]) < 1e-12) {
    throw std::runtime_error("landmark has invalid homogeneous coordinates");
  }
  return p_w.head<3>() / p_w[3];
}

}  // namespace

MapperMap createMapperMap(const std::string& session_name, NfrMapper& mapper) {
  MapperMap result;
  result.session_name = session_name;
  result.calibration = mapper.calib;

  result.keyframes.reserve(mapper.getFramePoses().size());
  for (const auto& [t_ns, state] : mapper.getFramePoses()) {
    result.keyframes.push_back({t_ns, state.getPose()});
  }

  std::unordered_map<TimeCamId, size_t> image_indices;
  result.images.reserve(mapper.feature_corners.size());
  for (const auto& [tcid, keypoints] : mapper.feature_corners) {
    MapperMapImage image;
    image.tcid = tcid;
    image.keypoints = keypoints;
    image.landmark_ids.assign(keypoints.corners.size(),
                              kInvalidMapperLandmarkId);
    image_indices.emplace(tcid, result.images.size());
    result.images.emplace_back(std::move(image));
  }

  const auto& landmarks = mapper.lmdb.getLandmarks();
  result.landmarks.reserve(landmarks.size());
  for (const auto& [id, landmark] : landmarks) {
    MapperMapLandmark output_landmark;
    output_landmark.id = id;
    try {
      output_landmark.p_w = landmarkWorldPosition(mapper, landmark);
    } catch (const std::runtime_error&) {
      continue;
    }
    output_landmark.observation_count =
        static_cast<uint32_t>(landmark.obs.size());
    result.landmarks.emplace_back(output_landmark);

    const auto track_it = mapper.feature_tracks.find(id);
    if (track_it == mapper.feature_tracks.end()) continue;
    for (const auto& [tcid, unused_position] : landmark.obs) {
      (void)unused_position;
      const auto image_it = image_indices.find(tcid);
      const auto feature_it = track_it->second.find(tcid);
      if (image_it == image_indices.end() ||
          feature_it == track_it->second.end())
        continue;
      MapperMapImage& image = result.images[image_it->second];
      if (feature_it->second >= 0 &&
          static_cast<size_t>(feature_it->second) < image.landmark_ids.size()) {
        image.landmark_ids[static_cast<size_t>(feature_it->second)] = id;
      }
    }
  }

  result.apriltags.reserve(mapper.apriltag_states.size());
  for (const auto& [tag_id, state] : mapper.apriltag_states) {
    MapperMapApriltag tag;
    tag.id = tag_id;
    tag.size_m = mapper.config.mapper_apriltag_size_m;
    tag.T_w_tag = state.T_w_tag;
    tag.observation_count = static_cast<uint32_t>(state.observation_count);
    tag.frame_count = static_cast<uint32_t>(state.frame_count);
    result.apriltags.emplace_back(std::move(tag));
  }

  std::sort(result.images.begin(), result.images.end(),
            [](const MapperMapImage& lhs, const MapperMapImage& rhs) {
              return lhs.tcid < rhs.tcid;
            });
  std::sort(result.landmarks.begin(), result.landmarks.end(),
            [](const MapperMapLandmark& lhs, const MapperMapLandmark& rhs) {
              return lhs.id < rhs.id;
            });
  std::sort(result.apriltags.begin(), result.apriltags.end(),
            [](const MapperMapApriltag& lhs, const MapperMapApriltag& rhs) {
              return lhs.id < rhs.id;
            });
  std::set<int> active_tag_ids;
  for (const auto& tag : result.apriltags) active_tag_ids.insert(tag.id);
  result.apriltag_observations.reserve(mapper.apriltag_observations.size());
  for (const auto& observation : mapper.apriltag_observations) {
    if (active_tag_ids.count(observation.tag_id) == 0) continue;
    MapperMapApriltagObservation output;
    output.tag_id = observation.tag_id;
    output.tcid = {observation.t_ns, observation.cam_id};
    output.corners_px = observation.corners_px;
    result.apriltag_observations.emplace_back(std::move(output));
  }
  std::sort(
      result.apriltag_observations.begin(), result.apriltag_observations.end(),
      [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.tag_id, lhs.tcid) < std::tie(rhs.tag_id, rhs.tcid);
      });
  validateMapperMap(result, session_name);
  return result;
}

void validateMapperMap(const MapperMap& map, const std::string& source_name) {
  if (map.version < 1 || map.version > kMapperMapFormatVersion) {
    throw std::runtime_error(source_name + ": unsupported mapper map version " +
                             std::to_string(map.version));
  }
  if (map.calibration.intrinsics.empty() ||
      map.calibration.T_i_c.size() != map.calibration.intrinsics.size()) {
    throw std::runtime_error(source_name + ": invalid camera calibration");
  }
  if (map.keyframes.empty() || map.images.empty() || map.landmarks.empty()) {
    throw std::runtime_error(source_name + ": mapper map is incomplete");
  }
  for (const auto& keyframe : map.keyframes) {
    if (!keyframe.T_w_i.matrix().allFinite()) {
      throw std::runtime_error(source_name + ": non-finite keyframe pose");
    }
  }
  for (const auto& image : map.images) {
    if (image.tcid.cam_id >= map.calibration.intrinsics.size()) {
      throw std::runtime_error(source_name + ": invalid image camera id");
    }
    const size_t count = image.keypoints.corners.size();
    if (image.keypoints.corner_angles.size() != count ||
        image.keypoints.corner_descriptors.size() != count ||
        image.landmark_ids.size() != count) {
      throw std::runtime_error(source_name +
                               ": inconsistent image feature arrays");
    }
  }
  for (const auto& landmark : map.landmarks) {
    if (landmark.id == kInvalidMapperLandmarkId || !landmark.p_w.allFinite()) {
      throw std::runtime_error(source_name + ": invalid landmark");
    }
  }
  std::set<int> apriltag_ids;
  for (const auto& tag : map.apriltags) {
    if (tag.id < 0 || !(tag.size_m > 0.0) ||
        !tag.T_w_tag.matrix().allFinite() ||
        !apriltag_ids.emplace(tag.id).second) {
      throw std::runtime_error(source_name + ": invalid AprilTag");
    }
  }
  std::set<int64_t> keyframe_ids;
  for (const auto& keyframe : map.keyframes) keyframe_ids.insert(keyframe.t_ns);
  std::set<std::pair<int, TimeCamId>> observation_ids;
  std::unordered_map<int, uint32_t> observation_counts;
  for (const auto& observation : map.apriltag_observations) {
    bool finite = true;
    for (const auto& corner : observation.corners_px)
      finite = finite && corner.allFinite();
    if (apriltag_ids.count(observation.tag_id) == 0 ||
        observation.tcid.cam_id >= map.calibration.intrinsics.size() ||
        keyframe_ids.count(observation.tcid.frame_id) == 0 || !finite ||
        !observation_ids.emplace(observation.tag_id, observation.tcid).second) {
      throw std::runtime_error(source_name + ": invalid AprilTag observation");
    }
    ++observation_counts[observation.tag_id];
  }
  if (map.version >= 3) {
    for (const auto& tag : map.apriltags) {
      if (observation_counts[tag.id] != tag.observation_count) {
        throw std::runtime_error(source_name +
                                 ": inconsistent AprilTag observation count");
      }
    }
  }
}

void saveMapperMap(const std::string& path, const MapperMap& map) {
  validateMapperMap(map, path);
  const std::string temporary_path = path + ".tmp";
  std::ofstream os(temporary_path, std::ios::binary | std::ios::trunc);
  if (!os.is_open())
    throw std::runtime_error("unable to write mapper map: " + path);
  {
    cereal::BinaryOutputArchive archive(os);
    archive(map);
  }
  os.close();
  if (!os) {
    std::remove(temporary_path.c_str());
    throw std::runtime_error("failed to write mapper map: " + path);
  }
  try {
    (void)loadMapperMap(temporary_path);
  } catch (...) {
    std::remove(temporary_path.c_str());
    throw;
  }
  if (std::rename(temporary_path.c_str(), path.c_str()) != 0) {
    std::remove(temporary_path.c_str());
    throw std::runtime_error("unable to replace mapper map: " + path);
  }
}

MapperMap loadMapperMap(const std::string& path) {
  std::ifstream is(path, std::ios::binary);
  if (!is.is_open())
    throw std::runtime_error("unable to open mapper map: " + path);
  MapperMap map;
  cereal::BinaryInputArchive archive(is);
  archive(map);
  validateMapperMap(map, path);
  return map;
}

}  // namespace basalt
