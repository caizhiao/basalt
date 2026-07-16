#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt {

using NormalizedMaskPoint = std::array<double, 2>;
using NormalizedMaskPolygon = std::vector<NormalizedMaskPoint>;
using CameraMaskPolygons = std::vector<NormalizedMaskPolygon>;
using FeatureMaskPolygons = std::vector<CameraMaskPolygons>;
using FeatureMaskPaths = std::vector<std::string>;

std::optional<FeatureMaskPaths> discoverX3FeatureMaskPaths(
    const std::string& config_path, const std::string& sensor_group,
    const std::vector<std::string>& camera_order);

class FeatureMask {
 public:
  FeatureMask() = default;
  FeatureMask(FeatureMaskPolygons polygons, double margin_px,
              FeatureMaskPaths image_paths = {});

  bool excludes(size_t cam_id, double x_px, double y_px, size_t width,
                size_t height) const;
  bool empty() const;
  double excludedFraction(size_t cam_id, size_t width, size_t height,
                          size_t sample_step = 4) const;

  const FeatureMaskPolygons& polygons() const { return polygons_; }
  double marginPx() const { return margin_px_; }

  static void validate(const FeatureMaskPolygons& polygons, double margin_px,
                       const std::string& context = "feature mask");

 private:
  struct RasterMask {
    size_t width = 0;
    size_t height = 0;
    std::vector<uint8_t> excluded;
  };

  FeatureMaskPolygons polygons_;
  std::vector<RasterMask> raster_masks_;
  double margin_px_ = 0.0;
};

}  // namespace basalt
