#pragma once

#include <cstdint>
#include <string>

#include <nlohmann/json_fwd.hpp>

namespace basalt {

struct TimeSyncModel {
  bool enabled = false;
  std::string type = "none";
  double scale = 1.0;
  int64_t offset_ns = 0;
  int64_t target_anchor_ns = 0;
  int64_t reference_anchor_ns = 0;
};

TimeSyncModel parseTimeSyncModel(const nlohmann::json& model, bool enabled);

TimeSyncModel loadTimeSyncModel(const std::string& path);

int64_t mapTargetToReference(int64_t target_t_ns, const TimeSyncModel& model);

bool equivalentTimeSyncModels(const TimeSyncModel& lhs,
                              const TimeSyncModel& rhs);

nlohmann::json timeSyncModelJson(const TimeSyncModel& model);

std::string timeSyncModelDescription(const TimeSyncModel& model);

}  // namespace basalt
