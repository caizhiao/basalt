#include <basalt/io/x3_offset_remap.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace basalt {

namespace {

double clamp(double v, double lo, double hi) {
  return std::max(lo, std::min(hi, v));
}

bool isInsideRawImage(const Eigen::Vector2d& uv, int width, int height,
                      int margin) {
  return uv.x() >= margin && uv.y() >= margin &&
         uv.x() < static_cast<double>(width - margin) &&
         uv.y() < static_cast<double>(height - margin);
}

std::vector<Eigen::Vector2d> makeValidationSamples(
    int width, int height, int boundary_samples_per_edge, int grid_samples_x,
    int grid_samples_y) {
  std::vector<Eigen::Vector2d> samples;
  boundary_samples_per_edge = std::max(2, boundary_samples_per_edge);
  grid_samples_x = std::max(1, grid_samples_x);
  grid_samples_y = std::max(1, grid_samples_y);

  samples.reserve(static_cast<size_t>(4 * boundary_samples_per_edge +
                                      grid_samples_x * grid_samples_y));

  for (int i = 0; i < boundary_samples_per_edge; ++i) {
    const double t = static_cast<double>(i) /
                     static_cast<double>(boundary_samples_per_edge - 1);
    const double x = t * static_cast<double>(width - 1);
    const double y = t * static_cast<double>(height - 1);
    samples.emplace_back(x, 0.0);
    samples.emplace_back(x, static_cast<double>(height - 1));
    samples.emplace_back(0.0, y);
    samples.emplace_back(static_cast<double>(width - 1), y);
  }

  for (int y = 0; y < grid_samples_y; ++y) {
    const double v = (static_cast<double>(y) + 0.5) *
                     static_cast<double>(height) /
                     static_cast<double>(grid_samples_y);
    for (int x = 0; x < grid_samples_x; ++x) {
      const double u = (static_cast<double>(x) + 0.5) *
                       static_cast<double>(width) /
                       static_cast<double>(grid_samples_x);
      samples.emplace_back(u, v);
    }
  }
  return samples;
}

double validFractionForFocal(const X3DoubleSphere& ds,
                             const X3V3Lens& raw_lens,
                             const Eigen::Matrix3d& R_raw_virtual,
                             const X3FocalSearchOptions& options) {
  const std::vector<Eigen::Vector2d> samples = makeValidationSamples(
      ds.width, ds.height, options.boundary_samples_per_edge,
      options.grid_samples_x, options.grid_samples_y);
  if (samples.empty()) return 0.0;

  int valid_count = 0;
  for (const auto& uv_v : samples) {
    Eigen::Vector3d ray_v;
    if (!unprojectDoubleSphere(ds, uv_v, &ray_v)) continue;

    Eigen::Vector2d uv_raw;
    if (!projectX3OffsetV3(raw_lens, R_raw_virtual * ray_v, &uv_raw)) continue;
    if (!isInsideRawImage(uv_raw, raw_lens.width, raw_lens.height,
                          options.valid_margin_px)) {
      continue;
    }
    ++valid_count;
  }

  return static_cast<double>(valid_count) / static_cast<double>(samples.size());
}

}  // namespace

std::vector<X3V3Lens> parseX3V3Offset(const std::string& offset,
                                      std::string* flag) {
  std::vector<std::string> parts;
  std::stringstream ss(offset);
  std::string item;
  while (std::getline(ss, item, '_')) {
    if (!item.empty()) parts.emplace_back(item);
  }
  if (parts.empty()) throw std::runtime_error("Empty X3 V3 offset string");

  const int num_lenses = static_cast<int>(std::llround(std::stod(parts[0])));
  constexpr size_t kValuesPerLens = 19;
  const size_t min_count = 1 + static_cast<size_t>(num_lenses) * kValuesPerLens + 1;
  if (num_lenses <= 0 || parts.size() < min_count) {
    throw std::runtime_error("Malformed X3 V3 offset string: expected at least " +
                             std::to_string(min_count) + " fields, got " +
                             std::to_string(parts.size()));
  }

  std::vector<X3V3Lens> lenses;
  lenses.reserve(num_lenses);
  size_t idx = 1;
  for (int i = 0; i < num_lenses; ++i) {
    std::array<double, kValuesPerLens> v{};
    for (size_t j = 0; j < kValuesPerLens; ++j) v[j] = std::stod(parts[idx++]);

    X3V3Lens lens;
    lens.xi = v[0];
    lens.fx = v[1];
    lens.fy = v[2];
    lens.cx = v[3];
    lens.cy = v[4];
    lens.yaw = v[5];
    lens.pitch = v[6];
    lens.roll = v[7];
    lens.tx = v[8];
    lens.ty = v[9];
    lens.tz = v[10];
    lens.k1 = v[11];
    lens.k2 = v[12];
    lens.k3 = v[13];
    lens.p1 = v[14];
    lens.p2 = v[15];
    lens.width = static_cast<int>(std::llround(v[16]));
    lens.height = static_cast<int>(std::llround(v[17]));
    lens.lens_type = static_cast<int>(std::llround(v[18]));
    lenses.emplace_back(lens);
  }

  if (flag) *flag = parts.back();
  return lenses;
}

X3V3Lens scaleX3LensToImage(const X3V3Lens& lens, int image_width,
                            int image_height) {
  if (image_width <= 0 || image_height <= 0 || lens.height <= 0) {
    throw std::runtime_error("Invalid X3 lens/image size for offset scaling");
  }

  X3V3Lens scaled = lens;
  const double crop_size = static_cast<double>(lens.height);
  const double crop_x = lens.cx - 0.5 * crop_size;
  const double crop_y = lens.cy - 0.5 * crop_size;
  const double sx = static_cast<double>(image_width) / crop_size;
  const double sy = static_cast<double>(image_height) / crop_size;

  scaled.fx = lens.fx * sx;
  scaled.fy = lens.fy * sy;
  scaled.cx = (lens.cx - crop_x) * sx;
  scaled.cy = (lens.cy - crop_y) * sy;
  scaled.width = image_width;
  scaled.height = image_height;
  return scaled;
}

std::vector<int> resolveX3StitchedCamOrderByCx(
    const std::vector<X3V3Lens>& lenses) {
  if (lenses.size() != 2) {
    throw std::runtime_error(
        "X3 stitched camera order auto-detection expects exactly two lenses");
  }
  if (!std::isfinite(lenses[0].cx) || !std::isfinite(lenses[1].cx) ||
      lenses[0].cx == lenses[1].cx) {
    throw std::runtime_error(
        "Cannot auto-detect X3 stitched camera order from invalid lens cx values");
  }
  if (lenses[0].cx < lenses[1].cx) return {0, 1};
  return {1, 0};
}

bool projectX3OffsetV3(const X3V3Lens& lens, const Eigen::Vector3d& ray,
                       Eigen::Vector2d* uv) {
  if (!uv || !ray.allFinite()) return false;

  const double rho = ray.norm();
  if (!(rho > 0.0)) return false;

  const double denom = ray.z() + lens.xi * rho;
  if (!(std::abs(denom) > 1e-12) || !std::isfinite(denom)) return false;

  const double xp = ray.x() / denom;
  const double yp = ray.y() / denom;
  const double r2 = xp * xp + yp * yp;
  const double r4 = r2 * r2;
  const double r6 = r4 * r2;
  const double radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6;
  const double xd = xp * radial + 2.0 * lens.p1 * xp * yp +
                    lens.p2 * (r2 + 2.0 * xp * xp);
  const double yd = yp * radial + 2.0 * lens.p2 * xp * yp +
                    lens.p1 * (r2 + 2.0 * yp * yp);

  *uv = Eigen::Vector2d(lens.fx * xd + lens.cx, lens.fy * yd + lens.cy);
  return uv->allFinite();
}

bool unprojectDoubleSphere(const X3DoubleSphere& ds, const Eigen::Vector2d& uv,
                           Eigen::Vector3d* ray) {
  if (!ray || !(ds.fx > 0.0) || !(ds.fy > 0.0)) return false;

  const double mx = (uv.x() - ds.cx) / ds.fx;
  const double my = (uv.y() - ds.cy) / ds.fy;
  const double r2 = mx * mx + my * my;

  if (ds.alpha > 0.5) {
    const double max_r2 = 1.0 / (2.0 * ds.alpha - 1.0);
    if (r2 >= max_r2) return false;
  }

  const double sqrt_arg = 1.0 - (2.0 * ds.alpha - 1.0) * r2;
  if (!(sqrt_arg > 0.0)) return false;

  const double denom = ds.alpha * std::sqrt(sqrt_arg) + 1.0 - ds.alpha;
  if (!(std::abs(denom) > 1e-12)) return false;

  const double mz = (1.0 - ds.alpha * ds.alpha * r2) / denom;
  const double mz2 = mz * mz;
  const double sqrt_arg2 = mz2 + (1.0 - ds.xi * ds.xi) * r2;
  if (!(sqrt_arg2 > 0.0)) return false;

  const double norm1 = mz2 + r2;
  if (!(norm1 > 0.0)) return false;

  const double k = (mz * ds.xi + std::sqrt(sqrt_arg2)) / norm1;
  Eigen::Vector3d out(k * mx, k * my, k * mz - ds.xi);
  const double n = out.norm();
  if (!(n > 0.0) || !std::isfinite(n)) return false;

  *ray = out / n;
  return ray->allFinite();
}

X3DoubleSphere makeDefaultX3DoubleSphere(const X3V3Lens& raw_lens,
                                         int width, int height,
                                         const std::string& mode,
                                         double manual_xi,
                                         double manual_alpha) {
  X3DoubleSphere ds;
  ds.width = width;
  ds.height = height;
  ds.cx = (static_cast<double>(width) - 1.0) * 0.5;
  ds.cy = (static_cast<double>(height) - 1.0) * 0.5;

  if (mode == "manual") {
    ds.xi = manual_xi;
    ds.alpha = manual_alpha;
  } else if (mode == "safe_default") {
    ds.xi = 0.0;
    ds.alpha = 0.5;
  } else if (mode == "ucm_like") {
    ds.xi = clamp(raw_lens.xi, -0.95, 0.95);
    ds.alpha = manual_alpha;
  } else {
    throw std::runtime_error("Unsupported X3 DS mode: " + mode);
  }

  return ds;
}

X3DoubleSphere chooseX3DoubleSphereFocal(
    X3DoubleSphere ds, const X3V3Lens& raw_lens,
    const Eigen::Matrix3d& R_raw_virtual,
    const X3FocalSearchOptions& options) {
  if (ds.width <= 0 || ds.height <= 0) {
    throw std::runtime_error("Invalid X3 DS resolution");
  }
  if (!(options.min_f > 0.0) || !(options.max_f > options.min_f)) {
    throw std::runtime_error("Invalid X3 DS focal search range");
  }

  double lo = options.min_f;
  double hi = options.max_f;

  ds.fx = hi;
  ds.fy = hi;
  if (validFractionForFocal(ds, raw_lens, R_raw_virtual, options) <
      options.min_valid_fraction) {
    throw std::runtime_error(
        "X3 DS focal search max_f is still invalid; increase --x3-ds-max-f");
  }

  for (int iter = 0; iter < 40; ++iter) {
    const double mid = 0.5 * (lo + hi);
    ds.fx = mid;
    ds.fy = mid;
    const double frac = validFractionForFocal(ds, raw_lens, R_raw_virtual,
                                              options);
    if (frac >= options.min_valid_fraction) {
      hi = mid;
    } else {
      lo = mid;
    }
  }

  ds.fx = hi * options.safety_scale;
  ds.fy = ds.fx;
  return ds;
}

X3RemapMaps buildX3OffsetToDsRemap(const X3V3Lens& raw_lens,
                                   const X3DoubleSphere& ds,
                                   const Eigen::Matrix3d& R_raw_virtual,
                                   int valid_margin_px) {
  X3RemapMaps maps;
  maps.map_x = cv::Mat(ds.height, ds.width, CV_32FC1, cv::Scalar(-1));
  maps.map_y = cv::Mat(ds.height, ds.width, CV_32FC1, cv::Scalar(-1));
  maps.valid_mask = cv::Mat(ds.height, ds.width, CV_8UC1, cv::Scalar(0));

  int valid_count = 0;
  for (int y = 0; y < ds.height; ++y) {
    for (int x = 0; x < ds.width; ++x) {
      Eigen::Vector3d ray_v;
      if (!unprojectDoubleSphere(ds, Eigen::Vector2d(x, y), &ray_v)) continue;

      Eigen::Vector2d uv_raw;
      if (!projectX3OffsetV3(raw_lens, R_raw_virtual * ray_v, &uv_raw)) continue;
      if (!isInsideRawImage(uv_raw, raw_lens.width, raw_lens.height,
                            valid_margin_px)) {
        continue;
      }

      maps.map_x.at<float>(y, x) = static_cast<float>(uv_raw.x());
      maps.map_y.at<float>(y, x) = static_cast<float>(uv_raw.y());
      maps.valid_mask.at<uint8_t>(y, x) = 255;
      ++valid_count;
    }
  }

  const int total = std::max(1, ds.width * ds.height);
  maps.valid_fraction = static_cast<double>(valid_count) / static_cast<double>(total);
  return maps;
}

X3RemapMaps buildCalibrationToDsRemap(
    const GenericCamera<double>& source_camera,
    const Eigen::Vector2i& source_resolution, const X3DoubleSphere& target_ds) {
  if (source_resolution.x() <= 0 || source_resolution.y() <= 0 ||
      target_ds.width <= 0 || target_ds.height <= 0) {
    throw std::runtime_error("Invalid source or target camera resolution");
  }

  Eigen::Matrix<double, 6, 1> params;
  params << target_ds.fx, target_ds.fy, target_ds.cx, target_ds.cy,
      target_ds.xi, target_ds.alpha;
  GenericCamera<double> target_camera = GenericCamera<double>::fromString("ds");
  target_camera.variant = DoubleSphereCamera<double>(params);

  X3RemapMaps maps;
  maps.map_x = cv::Mat(target_ds.height, target_ds.width, CV_32FC1,
                       cv::Scalar(-1));
  maps.map_y = cv::Mat(target_ds.height, target_ds.width, CV_32FC1,
                       cv::Scalar(-1));
  maps.valid_mask = cv::Mat(target_ds.height, target_ds.width, CV_8UC1,
                            cv::Scalar(0));

  int valid_count = 0;
  for (int y = 0; y < target_ds.height; ++y) {
    for (int x = 0; x < target_ds.width; ++x) {
      Eigen::Vector4d ray_target;
      if (!target_camera.unproject(Eigen::Vector2d(x, y), ray_target)) {
        continue;
      }

      Eigen::Vector2d uv_source;
      if (!source_camera.project(ray_target, uv_source)) continue;

      constexpr double kEps = 1e-6;
      if (uv_source.x() < -kEps || uv_source.y() < -kEps ||
          uv_source.x() > static_cast<double>(source_resolution.x() - 1) + kEps ||
          uv_source.y() > static_cast<double>(source_resolution.y() - 1) + kEps) {
        continue;
      }
      uv_source.x() = clamp(uv_source.x(), 0.0,
                            static_cast<double>(source_resolution.x() - 1));
      uv_source.y() = clamp(uv_source.y(), 0.0,
                            static_cast<double>(source_resolution.y() - 1));

      maps.map_x.at<float>(y, x) = static_cast<float>(uv_source.x());
      maps.map_y.at<float>(y, x) = static_cast<float>(uv_source.y());
      maps.valid_mask.at<uint8_t>(y, x) = 255;
      ++valid_count;
    }
  }

  const int total = std::max(1, target_ds.width * target_ds.height);
  maps.valid_fraction =
      static_cast<double>(valid_count) / static_cast<double>(total);
  return maps;
}

}  // namespace basalt
