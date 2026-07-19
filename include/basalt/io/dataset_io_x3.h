/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
#pragma once

#include <basalt/io/dataset_io.h>
#include <basalt/io/x3_offset_remap.h>
#include <basalt/utils/filesystem.h>
#include <basalt/calibration/calibration.hpp>
#include <basalt/camera/generic_camera.hpp>

#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace basalt {

struct X3VideoCapture;
struct X3McapCameraDecoder;

class X3VioDataset : public VioDataset {
 public:
  struct Options {
    int cam_index = 0;
    double resize_ratio = 0.25;
    int downsample = 2;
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
    int downsample = 2;
    bool remap = false;
    Eigen::aligned_vector<GenericCamera<double>> source_intrinsics;
    Eigen::aligned_vector<Eigen::Vector2i> source_resolutions;
    std::vector<X3DoubleSphere> virtual_ds_cameras;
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


class X3McapVioDataset : public VioDataset {
 public:
  struct Options {
    std::string sensor_group;
    std::vector<std::string> camera_order;
    double resize_ratio = 0.375;
    std::string cache_dir;
    Eigen::aligned_vector<Eigen::Vector2i> expected_resolutions;
    bool auto_calibration = false;
    // Physical cam0 is the back camera. T_imu_cam0 maps cam0 points to IMU.
    Sophus::SE3d T_imu_cam0;
    bool has_T_imu_cam0 = false;
    double calib_crop_src_width = 0.0;
    double calib_crop_src_height = 0.0;
    double calib_crop_dst_width = 0.0;
    double calib_crop_dst_height = 0.0;
    bool has_calib_crop = false;
    size_t start_frame_index = 0;
    int64_t start_timestamp_ns = std::numeric_limits<int64_t>::min();
    int downsample = 2;
  };

  explicit X3McapVioDataset(const Options& options);
  ~X3McapVioDataset() override;

  size_t get_num_cams() const override { return camera_topics.size(); }

  std::vector<int64_t>& get_image_timestamps() override {
    return image_timestamps;
  }

  const std::vector<int64_t>* get_full_rate_image_timestamps()
      const override {
    return &full_rate_image_timestamps;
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

  const Eigen::aligned_vector<Sophus::SE3d>& get_gt_pose_data() const override {
    return gt_pose_data;
  }

  int64_t get_mocap_to_imu_offset_ns() const override { return 0; }

  std::vector<ImageData> get_image_data(int64_t t_ns) override;

 private:
  friend class X3McapIO;

  Options options;
  fs::path mcap_path;
  fs::path cache_dir;
  bool owns_cache_dir = false;
  bool dual_fisheye_stream = false;
  std::vector<std::string> camera_topics;
  std::vector<fs::path> stream_paths;
  std::vector<std::vector<int64_t>> camera_timestamps;
  std::vector<std::vector<size_t>> common_raw_frame_indices;
  std::vector<int64_t> full_rate_image_timestamps;
  std::vector<int64_t> image_timestamps;
  std::unordered_map<int64_t, size_t> timestamp_to_frame;

  Eigen::aligned_vector<AccelData> accel_data;
  Eigen::aligned_vector<GyroData> gyro_data;

  std::vector<int64_t> gt_timestamps;
  Eigen::aligned_vector<Sophus::SE3d> gt_pose_data;

  mutable std::mutex decode_mutex;
  mutable std::vector<std::unique_ptr<X3McapCameraDecoder>> decoders;
  mutable size_t next_common_decode_index = 0;
  mutable std::vector<size_t> next_raw_decode_indices;
  mutable std::vector<size_t> cached_common_indices;
  mutable std::vector<ManagedImage<uint16_t>::Ptr> cached_images;
};

struct X3McapCameraExtrinsics {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  // T_imu_camera maps points from the named camera frame into the IMU frame.
  Sophus::SE3d T_imu_back;
  Sophus::SE3d T_imu_front;
};

class X3McapIO : public DatasetIoInterface {
 public:
  using Options = X3McapVioDataset::Options;

  static void setOptions(const Options& options);
  static Options getOptions();

  static X3McapCameraExtrinsics buildMcapCameraExtrinsics(
      const Sophus::SE3d& legacy_T_imu_back,
      const Sophus::SE3d& legacy_T_imu_front);

  static Calibration<double> buildCalibration(
      const X3V3Lens& back_lens, const X3V3Lens& front_lens,
      const Sophus::SE3d& legacy_T_imu_back,
      const Sophus::SE3d& legacy_T_imu_front,
      const Sophus::SE3d& configured_T_imu_cam0,
      const std::vector<std::string>& camera_order);
  static Calibration<double> buildCalibration(
      const X3V3Lens& back_lens, const X3V3Lens& front_lens,
      const Sophus::SE3d& legacy_T_imu_back,
      const Sophus::SE3d& legacy_T_imu_front,
      const std::vector<std::string>& camera_order);

  const Calibration<double>& get_generated_calibration() const;
  bool has_generated_calibration() const { return has_generated_calibration_; }

  void read(const std::string& path) override;
  void reset() override {
    data.reset();
    has_generated_calibration_ = false;
  }
  VioDatasetPtr get_data() override { return data; }

 private:
  std::shared_ptr<X3McapVioDataset> data;
  Calibration<double> generated_calibration_;
  bool has_generated_calibration_ = false;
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
