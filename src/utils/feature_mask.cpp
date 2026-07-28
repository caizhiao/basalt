#include <basalt/utils/feature_mask.h>

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace basalt {
namespace {

double pointSegmentDistanceSquared(double px, double py, double ax, double ay,
                                   double bx, double by) {
  const double dx = bx - ax;
  const double dy = by - ay;
  const double length2 = dx * dx + dy * dy;
  if (length2 <= 1e-18) {
    const double ex = px - ax;
    const double ey = py - ay;
    return ex * ex + ey * ey;
  }
  const double t =
      std::clamp(((px - ax) * dx + (py - ay) * dy) / length2, 0.0, 1.0);
  const double ex = px - (ax + t * dx);
  const double ey = py - (ay + t * dy);
  return ex * ex + ey * ey;
}

bool polygonExcludes(const NormalizedMaskPolygon& polygon, double x_px,
                     double y_px, size_t width, size_t height,
                     double margin_px) {
  bool inside = false;
  double min_distance2 = std::numeric_limits<double>::infinity();
  const double x_scale = width > 1 ? static_cast<double>(width - 1) : 1.0;
  const double y_scale = height > 1 ? static_cast<double>(height - 1) : 1.0;

  for (size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
    const double xi = polygon[i][0] * x_scale;
    const double yi = polygon[i][1] * y_scale;
    const double xj = polygon[j][0] * x_scale;
    const double yj = polygon[j][1] * y_scale;
    min_distance2 = std::min(
        min_distance2, pointSegmentDistanceSquared(x_px, y_px, xi, yi, xj, yj));
    const bool crosses = ((yi > y_px) != (yj > y_px)) &&
                         (x_px < (xj - xi) * (y_px - yi) / (yj - yi) + xi);
    if (crosses) inside = !inside;
  }
  return inside || min_distance2 <= margin_px * margin_px;
}

}  // namespace

std::optional<FeatureMaskPaths> discoverX3FeatureMaskPaths(
    const std::string& config_path, const std::string& sensor_group,
    const std::vector<std::string>& camera_order) {
  if (config_path.empty()) {
    throw std::invalid_argument(
        "X3 feature mask discovery requires --config-path");
  }
  if (sensor_group != "left" && sensor_group != "head" &&
      sensor_group != "right") {
    throw std::invalid_argument(
        "X3 feature mask sensor group must be left, head, or right");
  }
  if (camera_order.size() != 2 || camera_order[0] == camera_order[1] ||
      (camera_order[0] != "front" && camera_order[0] != "back") ||
      (camera_order[1] != "front" && camera_order[1] != "back")) {
    throw std::invalid_argument(
        "X3 feature mask camera order must be front,back or back,front");
  }

  const std::filesystem::path config_dir =
      std::filesystem::absolute(config_path).parent_path();
  FeatureMaskPaths paths;
  paths.reserve(camera_order.size());
  size_t existing_count = 0;
  for (const std::string& camera : camera_order) {
    const std::filesystem::path path =
        config_dir /
        ("feature_mask_" + sensor_group + "_" + camera + ".png");
    paths.emplace_back(path.lexically_normal().string());
    if (std::filesystem::is_regular_file(path)) ++existing_count;
  }

  if (existing_count == 0) return std::nullopt;
  if (existing_count != paths.size()) {
    std::ostringstream message;
    message << "incomplete X3 feature masks next to config; expected both:";
    for (const std::string& path : paths) {
      message << "; " << path
              << (std::filesystem::is_regular_file(path) ? " [found]"
                                                         : " [missing]");
    }
    throw std::invalid_argument(message.str());
  }
  return paths;
}

FeatureMask::FeatureMask(FeatureMaskPolygons polygons, double margin_px,
                         FeatureMaskPaths image_paths)
    : polygons_(std::move(polygons)), margin_px_(margin_px) {
  validate(polygons_, margin_px_);
  raster_masks_.resize(image_paths.size());
  for (size_t cam = 0; cam < image_paths.size(); ++cam) {
    if (image_paths[cam].empty()) continue;
    const cv::Mat image = cv::imread(image_paths[cam], cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
      throw std::invalid_argument("cannot load feature mask image: " +
                                  image_paths[cam]);
    }
    RasterMask& mask = raster_masks_[cam];
    mask.width = static_cast<size_t>(image.cols);
    mask.height = static_cast<size_t>(image.rows);
    mask.excluded.resize(mask.width * mask.height);
    for (size_t y = 0; y < mask.height; ++y) {
      const uint8_t* row = image.ptr<uint8_t>(static_cast<int>(y));
      for (size_t x = 0; x < mask.width; ++x) {
        mask.excluded[y * mask.width + x] = row[x] != 0 ? 1 : 0;
      }
    }
  }
}

bool FeatureMask::excludes(size_t cam_id, double x_px, double y_px,
                           size_t width, size_t height) const {
  if (width == 0 || height == 0 || !std::isfinite(x_px) ||
      !std::isfinite(y_px)) {
    return false;
  }
  if (cam_id < raster_masks_.size()) {
    const RasterMask& mask = raster_masks_[cam_id];
    if (mask.width > 0 && mask.height > 0 && x_px >= 0.0 && y_px >= 0.0 &&
        x_px <= static_cast<double>(width - 1) &&
        y_px <= static_cast<double>(height - 1)) {
      const double nx = width > 1 ? x_px / static_cast<double>(width - 1) : 0.0;
      const double ny =
          height > 1 ? y_px / static_cast<double>(height - 1) : 0.0;
      const size_t mx = static_cast<size_t>(
          std::llround(nx * static_cast<double>(mask.width - 1)));
      const size_t my = static_cast<size_t>(
          std::llround(ny * static_cast<double>(mask.height - 1)));
      if (mask.excluded[my * mask.width + mx] != 0) return true;
    }
  }
  if (cam_id >= polygons_.size()) return false;
  for (const auto& polygon : polygons_[cam_id]) {
    if (polygonExcludes(polygon, x_px, y_px, width, height, margin_px_)) {
      return true;
    }
  }
  return false;
}

bool FeatureMask::empty() const {
  for (const auto& mask : raster_masks_) {
    if (std::any_of(mask.excluded.begin(), mask.excluded.end(),
                    [](uint8_t value) { return value != 0; })) {
      return false;
    }
  }
  for (const auto& camera : polygons_) {
    if (!camera.empty()) return false;
  }
  return true;
}

double FeatureMask::excludedFraction(size_t cam_id, size_t width, size_t height,
                                     size_t sample_step) const {
  if (width == 0 || height == 0 || sample_step == 0) return 0.0;
  size_t excluded = 0;
  size_t total = 0;
  for (size_t y = 0; y < height; y += sample_step) {
    for (size_t x = 0; x < width; x += sample_step) {
      excluded += excludes(cam_id, x, y, width, height) ? 1 : 0;
      ++total;
    }
  }
  return total > 0 ? static_cast<double>(excluded) / total : 0.0;
}

void FeatureMask::validate(const FeatureMaskPolygons& polygons,
                           double margin_px, const std::string& context) {
  if (!std::isfinite(margin_px) || margin_px < 0.0) {
    throw std::invalid_argument(context + ": margin must be finite and >= 0");
  }
  for (size_t cam = 0; cam < polygons.size(); ++cam) {
    for (size_t poly = 0; poly < polygons[cam].size(); ++poly) {
      if (polygons[cam][poly].size() < 3) {
        throw std::invalid_argument(context +
                                    ": polygon must have >= 3 vertices");
      }
      for (const auto& point : polygons[cam][poly]) {
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]) ||
            point[0] < 0.0 || point[0] > 1.0 || point[1] < 0.0 ||
            point[1] > 1.0) {
          throw std::invalid_argument(
              context + ": normalized vertices must be finite and in [0, 1]");
        }
      }
    }
  }
}

}  // namespace basalt
