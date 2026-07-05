/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
#pragma once

#include <basalt/io/dataset_io.h>
#include <basalt/io/x3_offset_remap.h>
#include <basalt/utils/filesystem.h>

#include <mutex>
#include <unordered_map>
#include <vector>

namespace basalt {

struct X3VideoCapture;

class X3VioDataset : public VioDataset {
 public:
  struct Options {
    int cam_index = 0;
    double resize_ratio = 0.25;
    std::string time_reference = "exposure_center";
    int64_t cam_time_offset_ns = 0;
    std::string remap_model = "none";
    int ds_width = 1280;
    int ds_height = 1280;
    std::string ds_mode = "ucm_like";
    double ds_xi = 0.0;
    double ds_alpha = 0.001;
    X3FocalSearchOptions ds_focal_search;
    std::vector<X3DoubleSphere> calibration_ds_cameras;
  };

  explicit X3VioDataset(const Options& options);
  ~X3VioDataset() override;

  size_t get_num_cams() const override { return 1; }

  std::vector<int64_t>& get_image_timestamps() override {
    return image_timestamps;
  }

  const Eigen::aligned_vector<AccelData>& get_accel_data() const override {
    return accel_data;
  }

  const Eigen::aligned_vector<GyroData>& get_gyro_data() const override {
    return gyro_data;
  }

  const std::vector<int64_t>& get_gt_timestamps() const override {
    return gt_timestamps;
  }

  const Eigen::aligned_vector<Sophus::SE3d>& get_gt_pose_data()
      const override {
    return gt_pose_data;
  }

  int64_t get_mocap_to_imu_offset_ns() const override { return 0; }

  std::vector<ImageData> get_image_data(int64_t t_ns) override;

 private:
  friend class X3IO;

  Options options;
  fs::path video_path;
  double fps = 0.0;
  int64_t first_frame_t_ns = 0;
  int src_width = 0;
  int src_height = 0;
  int dst_width = 0;
  int dst_height = 0;
  X3DoubleSphere ds_camera;
  X3RemapMaps remap_maps;

  std::vector<int64_t> image_timestamps;
  std::unordered_map<int64_t, size_t> timestamp_to_frame;
  std::unordered_map<int64_t, double> exposure_s;

  Eigen::aligned_vector<AccelData> accel_data;
  Eigen::aligned_vector<GyroData> gyro_data;

  std::vector<int64_t> gt_timestamps;
  Eigen::aligned_vector<Sophus::SE3d> gt_pose_data;

  mutable std::mutex capture_mutex;
  std::unique_ptr<X3VideoCapture> capture;
};

class X3JpegVioDataset : public VioDataset {
 public:
  struct Options {
    std::vector<int> cam_indices;
    std::string remap_model = "none";
    int ds_width = 1280;
    int ds_height = 1280;
    std::string ds_mode = "ucm_like";
    double ds_xi = 0.0;
    double ds_alpha = 0.001;
    X3FocalSearchOptions ds_focal_search;
    std::vector<X3DoubleSphere> calibration_ds_cameras;
  };

  explicit X3JpegVioDataset(const Options& options);
  ~X3JpegVioDataset() override;

  size_t get_num_cams() const override { return cam_dirs.size(); }

  std::vector<int64_t>& get_image_timestamps() override {
    return image_timestamps;
  }

  const Eigen::aligned_vector<AccelData>& get_accel_data() const override {
    return accel_data;
  }

  const Eigen::aligned_vector<GyroData>& get_gyro_data() const override {
    return gyro_data;
  }

  const std::vector<int64_t>& get_gt_timestamps() const override {
    return gt_timestamps;
  }

  const Eigen::aligned_vector<Sophus::SE3d>& get_gt_pose_data()
      const override {
    return gt_pose_data;
  }

  int64_t get_mocap_to_imu_offset_ns() const override { return 0; }

  std::vector<ImageData> get_image_data(int64_t t_ns) override;

 private:
  friend class X3JpegIO;

  Options options;
  fs::path dataset_path;
  std::vector<fs::path> cam_dirs;
  std::vector<int> physical_cam_indices;
  std::vector<int64_t> image_timestamps;
  std::vector<std::unordered_map<int64_t, std::string>> image_paths;
  std::vector<std::unordered_map<int64_t, double>> exposure_s;
  std::vector<X3DoubleSphere> ds_cameras;
  std::vector<X3RemapMaps> remap_maps;

  Eigen::aligned_vector<AccelData> accel_data;
  Eigen::aligned_vector<GyroData> gyro_data;

  std::vector<int64_t> gt_timestamps;
  Eigen::aligned_vector<Sophus::SE3d> gt_pose_data;
};

class X3JpegIO : public DatasetIoInterface {
 public:
  using Options = X3JpegVioDataset::Options;

  static void setOptions(const Options& options);
  static Options getOptions();

  void read(const std::string& path) override;
  void reset() override { data.reset(); }
  VioDatasetPtr get_data() override { return data; }

 private:
  std::shared_ptr<X3JpegVioDataset> data;
};

class X3IO : public DatasetIoInterface {
 public:
  using Options = X3VioDataset::Options;

  static void setOptions(const Options& options);
  static Options getOptions();

  void read(const std::string& path) override;
  void reset() override { data.reset(); }
  VioDatasetPtr get_data() override { return data; }

 private:
  std::shared_ptr<X3VioDataset> data;
};

}  // namespace basalt
