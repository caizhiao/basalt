#include <basalt/utils/time_sync.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace basalt {

TimeSyncModel parseTimeSyncModel(const nlohmann::json& model, bool enabled) {
  TimeSyncModel result;
  if (!enabled) return result;

  result.enabled = true;
  result.type = model.at("type").get<std::string>();
  result.scale = model.at("scale").get<double>();
  result.offset_ns = model.at("offset_ns").get<int64_t>();
  result.target_anchor_ns = model.at("target_anchor_ns").get<int64_t>();
  result.reference_anchor_ns = model.at("reference_anchor_ns").get<int64_t>();
  if ((result.type != "offset" && result.type != "affine") ||
      !(result.scale > 0.0) || !std::isfinite(result.scale)) {
    throw std::runtime_error("invalid time sync model");
  }
  return result;
}

TimeSyncModel loadTimeSyncModel(const std::string& path) {
  if (path.empty()) return {};
  std::ifstream stream(path);
  if (!stream.is_open()) {
    throw std::runtime_error("unable to open sync JSON: " + path);
  }
  const nlohmann::json root = nlohmann::json::parse(stream);
  return parseTimeSyncModel(root.at("model"), true);
}

int64_t mapTargetToReference(int64_t target_t_ns, const TimeSyncModel& model) {
  if (!model.enabled) return target_t_ns;

  long double mapped = 0.0;
  if (model.type == "affine") {
    mapped = static_cast<long double>(model.reference_anchor_ns) +
             static_cast<long double>(model.scale) *
                 (static_cast<long double>(target_t_ns) -
                  static_cast<long double>(model.target_anchor_ns));
  } else {
    mapped = static_cast<long double>(target_t_ns) + model.offset_ns;
  }
  if (mapped < std::numeric_limits<int64_t>::min() ||
      mapped > std::numeric_limits<int64_t>::max()) {
    throw std::runtime_error("synchronized timestamp is outside int64 range");
  }
  return static_cast<int64_t>(std::llround(mapped));
}

bool equivalentTimeSyncModels(const TimeSyncModel& lhs,
                              const TimeSyncModel& rhs) {
  if (lhs.enabled != rhs.enabled) return false;
  if (!lhs.enabled) return true;
  if (lhs.type != rhs.type) return false;
  if (lhs.type == "offset") return lhs.offset_ns == rhs.offset_ns;
  return lhs.scale == rhs.scale &&
         lhs.target_anchor_ns == rhs.target_anchor_ns &&
         lhs.reference_anchor_ns == rhs.reference_anchor_ns;
}

nlohmann::json timeSyncModelJson(const TimeSyncModel& model) {
  return {{"enabled", model.enabled},
          {"type", model.type},
          {"scale", model.scale},
          {"offset_ns", model.offset_ns},
          {"target_anchor_ns", model.target_anchor_ns},
          {"reference_anchor_ns", model.reference_anchor_ns}};
}

std::string timeSyncModelDescription(const TimeSyncModel& model) {
  if (!model.enabled) return "identity";
  std::ostringstream stream;
  stream << model.type
         << " target/right -> reference/left, scale=" << model.scale
         << ", offset_ns=" << model.offset_ns
         << ", target_anchor_ns=" << model.target_anchor_ns
         << ", reference_anchor_ns=" << model.reference_anchor_ns;
  return stream.str();
}

}  // namespace basalt
