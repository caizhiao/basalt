/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <CLI/CLI.hpp>

#include <basalt/calibration/calibration.hpp>
#include <basalt/io/dataset_io.h>
#include <basalt/io/dataset_io_x3.h>
#include <basalt/utils/apriltag.h>
#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/apriltag_size_manifest.h>
#include <basalt/utils/filesystem.h>
#include <basalt/utils/time_utils.hpp>
#include <basalt/utils/vio_config.h>
#include <basalt/serialization/headers_serialization.h>

#include <cereal/archives/json.hpp>

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <memory>
#include <map>
#include <mutex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

struct FrameDetectionWork {
  size_t sequence = 0;
  int64_t t_ns = 0;
  std::vector<basalt::ImageData> images;
};

struct FrameDetectionResult {
  size_t sequence = 0;
  int64_t t_ns = 0;
  std::vector<std::vector<basalt::ApriltagDetection>> detections_by_cam;
  std::exception_ptr error;
};

std::vector<std::string> parseCameraOrder(const std::string& value) {
  std::vector<std::string> result;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, ',')) {
    item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char c) {
                 return std::isspace(c) != 0;
               }),
               item.end());
    std::transform(item.begin(), item.end(), item.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (!item.empty()) result.emplace_back(item);
  }
  if (result.size() != 2 || result[0] == result[1] ||
      std::find(result.begin(), result.end(), "front") == result.end() ||
      std::find(result.begin(), result.end(), "back") == result.end()) {
    throw std::runtime_error(
        "--x3-mcap-camera-order must be front,back or back,front");
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_path;
  std::string dataset_type = "x3_jpeg";
  std::string output_path;
  std::string tag_size_manifest_path;
  std::vector<std::string> tag_size_specs;
  std::string config_path;
  std::string cam_calib_path;
  std::string x3_mcap_sensor_group;
  std::string x3_mcap_camera_order = "front,back";
  double x3_mcap_resize_ratio = 0.375;
  std::string x3_mcap_cache_dir;
  int x3_downsample = 1;
  int x3_cam_index = -1;
  size_t start_frame = 0;
  size_t max_frames = 0;
  double max_duration_s = 0.0;
  size_t stride = 1;
  bool overwrite = false;
  int apriltag_threads = 1;
  int frame_workers = 0;
  size_t frame_buffer = 0;
  size_t write_interval = 100;

  CLI::App app{"Precompute AprilTag detections for Basalt VIO initialization."};
  app.add_option("--dataset-path", dataset_path, "Path to dataset.")
      ->required();
  app.add_option("--dataset-type", dataset_type, "Dataset type.")
      ->default_val(dataset_type);
  app.add_option("--output-path", output_path,
                 "Output CSV path. Defaults to a dataset-derived path.");
  app.add_option("--tag-size", tag_size_specs,
                 "Repeatable AprilTag physical size mapping ID:METERS.");
  app.add_option("--tag-size-manifest", tag_size_manifest_path,
                 "Output tag-size JSON; defaults beside the detection CSV.");
  app.add_option("--config-path", config_path,
                 "VIO config used for X3 MCAP automatic calibration.");
  app.add_option("--cam-calib", cam_calib_path,
                 "Optional external two-camera calibration for x3_mcap.");
  app.add_option("--x3-mcap-sensor-group", x3_mcap_sensor_group,
                 "Required for x3_mcap: left, head, or right.");
  app.add_option("--x3-mcap-camera-order", x3_mcap_camera_order,
                 "Camera order for x3_mcap: front,back or back,front.")
      ->default_val(x3_mcap_camera_order);
  app.add_option("--x3-mcap-resize-ratio", x3_mcap_resize_ratio,
                 "Image resize ratio for x3_mcap.")
      ->default_val(x3_mcap_resize_ratio);
  app.add_option("--x3-mcap-cache-dir", x3_mcap_cache_dir,
                 "Optional temporary H264 cache directory for x3_mcap.");
  app.add_option("--x3-downsample", x3_downsample,
                 "Keep every Nth X3 MCAP image frame.")
      ->default_val(x3_downsample);
  app.add_option("--x3-cam-index", x3_cam_index,
                 "X3 physical lens index for dataset-type x3_jpeg (0 or 1; -1 means all cameras).")
      ->default_val(x3_cam_index);
  app.add_option("--start-frame", start_frame,
                 "First dataset image frame index to process.")
      ->default_val(start_frame);
  app.add_option("--max-frames", max_frames,
                 "Limit number of frames to process after --start-frame (0 means unlimited).")
      ->default_val(max_frames);
  app.add_option("--max-duration-s", max_duration_s,
                 "Limit processing time from --start-frame using image "
                 "timestamps in seconds (0 means unlimited).")
      ->default_val(max_duration_s);
  app.add_option("--stride", stride, "Process every Nth image frame.")
      ->default_val(stride);
  app.add_flag("--overwrite", overwrite, "Overwrite an existing output CSV.");
  app.add_option("--apriltag-threads", apriltag_threads,
                 "OpenCV thread count used while AprilTag detection runs; bundled ETHZ detector has no internal thread-count API.")
      ->default_val(apriltag_threads);
  app.add_option("--frame-workers", frame_workers,
                 "Number of parallel frame detection workers; 0 chooses a bounded hardware default.")
      ->default_val(frame_workers);
  app.add_option("--frame-buffer", frame_buffer,
                 "Maximum in-flight frames before ordered flushing waits; 0 uses 2 * frame-workers.")
      ->default_val(frame_buffer);
  app.add_option("--write-interval", write_interval,
                 "Write the accumulated CSV every N ordered processed frames; 0 writes only at the end.")
      ->default_val(write_interval);

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  }

  basalt::ApriltagSizeMap tag_sizes_m;
  try {
    tag_sizes_m = basalt::parseApriltagSizeSpecs(tag_size_specs);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  if (tag_sizes_m.empty() && !tag_size_manifest_path.empty()) {
    std::cerr << "--tag-size-manifest requires at least one --tag-size"
              << std::endl;
    return 1;
  }

  if (stride == 0) {
    std::cerr << "--stride must be >= 1" << std::endl;
    return 1;
  }
  if (!std::isfinite(max_duration_s) || max_duration_s < 0.0) {
    std::cerr << "--max-duration-s must be finite and non-negative"
              << std::endl;
    return 1;
  }
  if (max_duration_s > 0.0 && dataset_type != "x3_mcap") {
    std::cerr << "--max-duration-s currently supports only x3_mcap"
              << std::endl;
    return 1;
  }
  std::vector<std::string> x3_mcap_camera_order_parsed;
  if (dataset_type == "x3_mcap") {
    try {
      x3_mcap_camera_order_parsed = parseCameraOrder(x3_mcap_camera_order);
    } catch (const std::exception& e) {
      std::cerr << e.what() << std::endl;
      return 1;
    }
    if (x3_mcap_sensor_group != "left" &&
        x3_mcap_sensor_group != "head" &&
        x3_mcap_sensor_group != "right") {
      std::cerr << "--x3-mcap-sensor-group must be left, head, or right" << std::endl;
      return 1;
    }
    if (!(x3_mcap_resize_ratio > 0.0 && x3_mcap_resize_ratio <= 1.0)) {
      std::cerr << "--x3-mcap-resize-ratio must be in (0, 1]" << std::endl;
      return 1;
    }
    if (x3_downsample < 1) {
      std::cerr << "--x3-downsample must be >= 1" << std::endl;
      return 1;
    }
    if (config_path.empty() && cam_calib_path.empty()) {
      std::cerr << "--config-path or --cam-calib is required for x3_mcap"
                << std::endl;
      return 1;
    }
  }
  if (apriltag_threads < 1) {
    std::cerr << "--apriltag-threads must be >= 1" << std::endl;
    return 1;
  }
  if (frame_workers < 0) {
    std::cerr << "--frame-workers must be >= 0" << std::endl;
    return 1;
  }
  if (frame_workers == 0) {
    const unsigned int hw = std::thread::hardware_concurrency();
    frame_workers = static_cast<int>(std::min<unsigned int>(hw > 0 ? hw : 4, 8));
  }
  if (frame_workers < 1) frame_workers = 1;
  if (frame_buffer == 0) frame_buffer = static_cast<size_t>(frame_workers) * 2;
  if (frame_buffer < 1) {
    std::cerr << "--frame-buffer must be >= 1" << std::endl;
    return 1;
  }
  cv::setNumThreads(apriltag_threads);
  std::cout << "AprilTag cache: frame_workers=" << frame_workers
            << " frame_buffer=" << frame_buffer
            << " OpenCV threads=" << apriltag_threads
            << ", bundled ETHZ TagDetector has no internal thread-count API"
            << std::endl;

  basalt::ApriltagCacheDatasetOptions cache_options;
  cache_options.dataset_type = dataset_type;
  cache_options.dataset_path = dataset_path;
  cache_options.x3_mcap_sensor_group = x3_mcap_sensor_group;
  cache_options.x3_mcap_camera_order = x3_mcap_camera_order_parsed;
  cache_options.x3_mcap_resize_ratio = x3_mcap_resize_ratio;
  cache_options.x3_downsample = x3_downsample;
  if (output_path.empty()) {
    try {
      output_path = basalt::defaultApriltagCachePath(cache_options);
    } catch (const std::exception& e) {
      std::cerr << "Unable to derive AprilTag cache path: " << e.what()
                << std::endl;
      return 1;
    }
  }
  if (!tag_sizes_m.empty() && tag_size_manifest_path.empty()) {
    tag_size_manifest_path =
        basalt::defaultApriltagSizeManifestPath(output_path);
  }
  const bool output_exists = basalt::fs::exists(output_path);
  if (output_exists && overwrite) {
    std::cout << "Output exists and --overwrite is set; starting a new cache: "
              << output_path << std::endl;
  } else if (output_exists) {
    std::cout << "Output exists and --overwrite is not set; resuming from: "
              << output_path << std::endl;
  }

  basalt::ApriltagDetectionCache cache;
  if (output_exists && !overwrite) {
    try {
      cache.loadCsv(output_path);
    } catch (const std::exception& e) {
      std::cerr << "Unable to resume AprilTag cache: " << e.what() << std::endl;
      return 1;
    }
    const auto expected_metadata = basalt::apriltagCacheMetadata(cache_options);
    if (!cache.metadata().empty() && cache.metadata() != expected_metadata) {
      std::cerr << "Existing AprilTag cache metadata does not match the "
                   "requested dataset layout: "
                << output_path << std::endl;
      return 1;
    }
    if (cache.metadata().empty() && dataset_type == "x3_mcap") {
      std::cerr << "Warning: resuming legacy MCAP cache without layout metadata: "
                << output_path << std::endl;
      cache.setMetadata(expected_metadata);
    }
    std::cout << "Loaded existing AprilTag cache: "
              << cache.observationCount() << " detections across "
              << cache.frameCameraCount() << " frame-camera entries"
              << std::endl;
  } else {
    cache.setMetadata(basalt::apriltagCacheMetadata(cache_options));
  }

  try {
    if (dataset_type == "x3_jpeg") {
      basalt::X3JpegIO::Options options;
      if (x3_cam_index >= 0) options.cam_indices.emplace_back(x3_cam_index);
      options.downsample = x3_downsample;
      basalt::X3JpegIO::setOptions(options);
    } else if (dataset_type == "x3_mcap") {
      basalt::X3McapIO::Options options;
      options.sensor_group = x3_mcap_sensor_group;
      options.camera_order = x3_mcap_camera_order_parsed;
      options.resize_ratio = x3_mcap_resize_ratio;
      options.downsample = x3_downsample;
      options.cache_dir = x3_mcap_cache_dir;
      options.start_frame_index = start_frame;
      if (!overwrite) {
        if (cache.hasProcessedTimestampNs()) {
          options.start_timestamp_ns = cache.processedTimestampNs();
        } else {
          int64_t last_detection_t_ns = 0;
          if (cache.maxDetectionTimestampNs(last_detection_t_ns)) {
            options.start_timestamp_ns = last_detection_t_ns;
          }
        }
      }

      if (!cam_calib_path.empty()) {
        basalt::Calibration<double> calibration;
        std::ifstream input(cam_calib_path, std::ios::binary);
        if (!input.is_open()) {
          throw std::runtime_error("Unable to open camera calibration: " +
                                   cam_calib_path);
        }
        cereal::JSONInputArchive archive(input);
        archive(calibration);
        if (calibration.resolution.size() != 2) {
          throw std::runtime_error(
              "--cam-calib for x3_mcap must contain two camera resolutions");
        }
        options.expected_resolutions = calibration.resolution;
        options.auto_calibration = false;
      } else {
        basalt::VioConfig vio_config;
        vio_config.load(config_path);
        const basalt::X3McapCalibrationCropConfig& crop =
            vio_config.x3_mcap_calib_crop;
        if (!crop.configured) {
          throw std::runtime_error(
              "x3_mcap cache generation requires "
              "config.x3_mcap_calib_crop");
        }
        options.auto_calibration = true;
        options.calib_crop_src_width = crop.src_width;
        options.calib_crop_src_height = crop.src_height;
        options.calib_crop_dst_width = crop.dst_width;
        options.calib_crop_dst_height = crop.dst_height;
        options.has_calib_crop = true;
        const basalt::X3McapImuCam0Config& extrinsic =
            vio_config.x3_mcap_T_imu_cam0;
        if (extrinsic.configured) {
          options.T_imu_cam0 = Sophus::SE3d(
              Eigen::Quaterniond(extrinsic.qw, extrinsic.qx, extrinsic.qy,
                                 extrinsic.qz),
              Eigen::Vector3d(extrinsic.px, extrinsic.py, extrinsic.pz));
          options.has_T_imu_cam0 = true;
        }
      }
      basalt::X3McapIO::setOptions(options);
    }

    basalt::DatasetIoInterfacePtr dataset_io =
        basalt::DatasetIoFactory::getDatasetIo(dataset_type);
    dataset_io->read(dataset_path);
    basalt::VioDatasetPtr dataset = dataset_io->get_data();
    std::vector<int64_t>& timestamps = dataset->get_image_timestamps();

    const basalt::TimestampRange processing_range =
        basalt::selectTimestampRange(timestamps, start_frame, max_frames,
                                     max_duration_s);
    const size_t end_frame = processing_range.end_index;
    std::cout << "AprilTag processing range: frames [" << start_frame << ", "
              << end_frame << ") t_ns=[" << processing_range.start_t_ns
              << ", " << processing_range.last_t_ns << "]";
    if (processing_range.duration_limited) {
      std::cout << " deadline_t_ns=" << processing_range.deadline_t_ns;
    }
    std::cout << std::endl;

    size_t effective_start_frame = start_frame;
    if (output_exists && !overwrite) {
      bool has_resume_t_ns = false;
      int64_t resume_t_ns = 0;
      if (cache.hasProcessedTimestampNs()) {
        has_resume_t_ns = true;
        resume_t_ns = cache.processedTimestampNs();
        std::cout << "Resume metadata processed_t_ns=" << resume_t_ns
                  << std::endl;
      } else if (cache.maxDetectionTimestampNs(resume_t_ns)) {
        has_resume_t_ns = true;
        std::cout << "Existing cache has no processed_t_ns metadata; "
                  << "resuming after last detection timestamp " << resume_t_ns
                  << ". Zero-detection tail frames may be reprocessed."
                  << std::endl;
      }

      if (has_resume_t_ns) {
        const auto begin_it = timestamps.begin() + static_cast<std::ptrdiff_t>(start_frame);
        const auto end_it = timestamps.begin() + static_cast<std::ptrdiff_t>(end_frame);
        const auto resume_it = std::upper_bound(begin_it, end_it, resume_t_ns);
        effective_start_frame = static_cast<size_t>(
            std::distance(timestamps.begin(), resume_it));
      }
      std::cout << "Starting detection at frame index " << effective_start_frame;
      if (effective_start_frame < timestamps.size()) {
        std::cout << " t_ns=" << timestamps[effective_start_frame];
      }
      std::cout << std::endl;
    }

    size_t processed_frames = 0;
    size_t submitted_sequence = 0;
    size_t next_flush_sequence = 0;

    std::deque<FrameDetectionWork> work_queue;
    std::map<size_t, FrameDetectionResult> ready_results;
    std::mutex worker_mutex;
    std::condition_variable work_cv;
    std::condition_variable result_cv;
    bool stop_workers = false;
    std::exception_ptr worker_error;

    auto add_result_to_cache = [&](FrameDetectionResult&& result) {
      if (result.error) std::rethrow_exception(result.error);
      for (size_t cam_id = 0; cam_id < result.detections_by_cam.size();
           cam_id++) {
        for (const basalt::ApriltagDetection& detection :
             result.detections_by_cam[cam_id]) {
          cache.add(result.t_ns, static_cast<int>(cam_id), detection);
        }
      }
      cache.setProcessedTimestampNs(result.t_ns);
      processed_frames++;
      if (processed_frames == 1 || processed_frames % 100 == 0) {
        std::cout << "Processed " << processed_frames << " frames, "
                  << cache.observationCount() << " detections" << std::endl;
      }
      if (write_interval > 0 && processed_frames % write_interval == 0) {
        cache.writeCsv(output_path);
        std::cout << "Checkpoint wrote " << cache.observationCount()
                  << " AprilTag detections after " << processed_frames
                  << " frames to " << output_path << std::endl;
      }
    };

    auto flush_next_blocking = [&]() {
      FrameDetectionResult result;
      {
        std::unique_lock<std::mutex> lock(worker_mutex);
        result_cv.wait(lock, [&]() {
          return worker_error ||
                 ready_results.count(next_flush_sequence) > 0;
        });
        if (worker_error) std::rethrow_exception(worker_error);
        auto it = ready_results.find(next_flush_sequence);
        result = std::move(it->second);
        ready_results.erase(it);
      }
      add_result_to_cache(std::move(result));
      next_flush_sequence++;
    };

    auto flush_ready_nonblocking = [&]() {
      while (true) {
        FrameDetectionResult result;
        {
          std::lock_guard<std::mutex> lock(worker_mutex);
          auto it = ready_results.find(next_flush_sequence);
          if (it == ready_results.end()) break;
          result = std::move(it->second);
          ready_results.erase(it);
        }
        add_result_to_cache(std::move(result));
        next_flush_sequence++;
      }
    };

    auto worker_fn = [&]() {
      try {
        std::vector<std::unique_ptr<basalt::ApriltagDetector>> detectors;
        while (true) {
          FrameDetectionWork work;
          {
            std::unique_lock<std::mutex> lock(worker_mutex);
            work_cv.wait(lock, [&]() {
              return stop_workers || !work_queue.empty();
            });
            if (stop_workers && work_queue.empty()) return;
            work = std::move(work_queue.front());
            work_queue.pop_front();
            work_cv.notify_all();
          }

          FrameDetectionResult result;
          result.sequence = work.sequence;
          result.t_ns = work.t_ns;
          try {
            result.detections_by_cam.resize(work.images.size());
            if (detectors.size() < work.images.size()) {
              const size_t old_size = detectors.size();
              detectors.reserve(work.images.size());
              for (size_t cam_id = old_size; cam_id < work.images.size();
                   cam_id++) {
                detectors.emplace_back(new basalt::ApriltagDetector(0));
              }
            }
            for (size_t cam_id = 0; cam_id < work.images.size(); cam_id++) {
              if (!work.images[cam_id].img) continue;
              detectors[cam_id]->detectTagQuads(
                  *work.images[cam_id].img, result.detections_by_cam[cam_id]);
            }
          } catch (...) {
            result.error = std::current_exception();
          }

          {
            std::lock_guard<std::mutex> lock(worker_mutex);
            ready_results.emplace(result.sequence, std::move(result));
          }
          result_cv.notify_all();
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lock(worker_mutex);
          if (!worker_error) worker_error = std::current_exception();
          stop_workers = true;
        }
        work_cv.notify_all();
        result_cv.notify_all();
      }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(frame_workers));
    for (int i = 0; i < frame_workers; i++) workers.emplace_back(worker_fn);

    try {
      for (size_t frame_idx = effective_start_frame; frame_idx < end_frame;
           frame_idx++) {
        const bool selected =
            (frame_idx - effective_start_frame) % stride == 0;
        if (!selected && dataset_type != "x3_mcap") continue;
        const int64_t t_ns = timestamps[frame_idx];
        std::vector<basalt::ImageData> images = dataset->get_image_data(t_ns);
        if (!selected) continue;

        while (submitted_sequence - next_flush_sequence >= frame_buffer) {
          flush_next_blocking();
        }

        FrameDetectionWork work;
        work.sequence = submitted_sequence;
        work.t_ns = t_ns;
        work.images = std::move(images);
        {
          std::unique_lock<std::mutex> lock(worker_mutex);
          work_cv.wait(lock, [&]() {
            return worker_error || work_queue.size() < frame_buffer;
          });
          if (worker_error) std::rethrow_exception(worker_error);
          work_queue.emplace_back(std::move(work));
          submitted_sequence++;
        }
        work_cv.notify_one();
        flush_ready_nonblocking();
      }

      while (next_flush_sequence < submitted_sequence) {
        flush_next_blocking();
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(worker_mutex);
        stop_workers = true;
      }
      work_cv.notify_all();
      result_cv.notify_all();
      for (std::thread& worker : workers) {
        if (worker.joinable()) worker.join();
      }
      throw;
    }

    {
      std::lock_guard<std::mutex> lock(worker_mutex);
      stop_workers = true;
    }
    work_cv.notify_all();
    for (std::thread& worker : workers) {
      if (worker.joinable()) worker.join();
    }

    cache.writeCsv(output_path);
    std::cout << "Wrote " << cache.observationCount()
              << " AprilTag detections across " << cache.frameCameraCount()
              << " frame-camera entries to " << output_path << std::endl;
    if (!tag_sizes_m.empty()) {
      const basalt::ApriltagSizeManifest manifest =
          basalt::buildApriltagSizeManifest(cache, tag_sizes_m, output_path);
      basalt::writeApriltagSizeManifest(tag_size_manifest_path, manifest);
      for (const auto& validation : manifest.pair_validations) {
        std::cout << "AprilTag size validation: IDs "
                  << validation.small_tag_id << "/"
                  << validation.large_tag_id << " shared="
                  << validation.shared_observation_count << " expected="
                  << validation.expected_perimeter_ratio << " observed="
                  << validation.median_perimeter_ratio << " status="
                  << validation.status << std::endl;
      }
      for (const auto& [id, count] :
           manifest.unmapped_observation_counts) {
        std::cout << "AprilTag size manifest: unmapped ID " << id
                  << " detections=" << count << std::endl;
      }
      std::cout << "Wrote AprilTag size manifest to "
                << tag_size_manifest_path << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "Failed to build AprilTag cache: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
