#pragma once

#include <Eigen/Dense>

#include <basalt/camera/generic_camera.hpp>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace basalt {

struct X3V3Lens {
  double xi = 0.0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double yaw = 0.0;
  double pitch = 0.0;
  double roll = 0.0;
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double k3 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  int width = 0;
  int height = 0;
  int lens_type = 0;
};

struct X3DoubleSphere {
  int width = 1280;
  int height = 1280;
  double fx = 0.0;
  double fy = 0.0;
  double cx = -1.0;
  double cy = -1.0;
  double xi = 0.0;
  double alpha = 0.001;
};

struct X3FocalSearchOptions {
  double min_f = 120.0;
  double max_f = 1800.0;
  int valid_margin_px = 12;
  double safety_scale = 1.02;
  int boundary_samples_per_edge = 160;
  int grid_samples_x = 80;
  int grid_samples_y = 80;
  double min_valid_fraction = 0.999;
};

struct X3RemapMaps {
  cv::Mat map_x;
  cv::Mat map_y;
  cv::Mat valid_mask;
  double valid_fraction = 0.0;
};

std::vector<X3V3Lens> parseX3V3Offset(const std::string& offset,
                                      std::string* flag);

X3V3Lens scaleX3LensToImage(const X3V3Lens& lens, int image_width,
                            int image_height);

std::vector<int> resolveX3StitchedCamOrderByCx(
    const std::vector<X3V3Lens>& lenses);

bool projectX3OffsetV3(const X3V3Lens& lens, const Eigen::Vector3d& ray,
                       Eigen::Vector2d* uv);

bool unprojectDoubleSphere(const X3DoubleSphere& ds, const Eigen::Vector2d& uv,
                           Eigen::Vector3d* ray);

X3DoubleSphere makeDefaultX3DoubleSphere(const X3V3Lens& raw_lens,
                                         int width, int height,
                                         const std::string& mode,
                                         double manual_xi,
                                         double manual_alpha);

X3DoubleSphere chooseX3DoubleSphereFocal(
    X3DoubleSphere ds, const X3V3Lens& raw_lens,
    const Eigen::Matrix3d& R_raw_virtual,
    const X3FocalSearchOptions& options);

X3RemapMaps buildX3OffsetToDsRemap(const X3V3Lens& raw_lens,
                                   const X3DoubleSphere& ds,
                                   const Eigen::Matrix3d& R_raw_virtual,
                                   int valid_margin_px);

X3RemapMaps buildCalibrationToDsRemap(
    const GenericCamera<double>& source_camera,
    const Eigen::Vector2i& source_resolution, const X3DoubleSphere& target_ds);

}  // namespace basalt
