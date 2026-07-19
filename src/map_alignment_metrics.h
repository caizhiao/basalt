#pragma once

#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

#include <basalt/io/mapper_map_io.h>
#include <basalt/utils/map_alignment.h>
#include <basalt/utils/mapper_trajectory.h>
#include <basalt/utils/time_sync.h>

namespace basalt {

struct MapAlignmentEvaluationOptions {
  double smoothness_max_dt_factor = 1.5;
  int64_t observation_pose_tolerance_ns = kMapperTrajectoryTimestampToleranceNs;
};

struct MapAlignmentEvaluationOutput {
  nlohmann::json report;
  std::string markdown;
};

MapAlignmentEvaluationOutput evaluateMapAlignmentMetrics(
    const MapperMap& reference, const MapperMap& target,
    const PoseTrajectory& reference_trajectory,
    const PoseTrajectory& target_trajectory,
    const PoseTrajectory& aligned_target_trajectory,
    const MapAlignmentResult& alignment, const TimeSyncModel& sync,
    const MapAlignmentEvaluationOptions& options = {});

}  // namespace basalt
