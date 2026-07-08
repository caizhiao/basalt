/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/

#include <CLI/CLI.hpp>

#include <basalt/io/dataset_io.h>
#include <basalt/io/dataset_io_x3.h>
#include <basalt/utils/apriltag.h>
#include <basalt/utils/apriltag_cache.h>
#include <basalt/utils/filesystem.h>

#include <opencv2/core/utility.hpp>

#include <algorithm>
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
};

struct FrameDetectionResult {
  size_t sequence = 0;
  int64_t t_ns = 0;
  std::vector<std::vector<basalt::ApriltagDetection>> detections_by_cam;
  std::exception_ptr error;
};

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_path;
  std::string dataset_type = "x3_jpeg";
  std::string output_path;
  int x3_cam_index = -1;
  size_t start_frame = 0;
  size_t max_frames = 0;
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
                 "Output CSV path. Defaults to <dataset-path>/apriltag_detections.csv.");
  app.add_option("--x3-cam-index", x3_cam_index,
                 "X3 physical lens index for dataset-type x3_jpeg (0 or 1; -1 means all cameras).")
      ->default_val(x3_cam_index);
  app.add_option("--start-frame", start_frame,
                 "First dataset image frame index to process.")
      ->default_val(start_frame);
  app.add_option("--max-frames", max_frames,
                 "Limit number of frames to process after --start-frame (0 means unlimited).")
      ->default_val(max_frames);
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

  if (stride == 0) {
    std::cerr << "--stride must be >= 1" << std::endl;
    return 1;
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

  if (output_path.empty()) {
    output_path =
        (basalt::fs::path(dataset_path) / "apriltag_detections.csv").string();
  }
  const bool output_exists = basalt::fs::exists(output_path);
  if (output_exists && overwrite) {
    std::cout << "Output exists and --overwrite is set; starting a new cache: "
              << output_path << std::endl;
  } else if (output_exists) {
    std::cout << "Output exists and --overwrite is not set; resuming from: "
              << output_path << std::endl;
  }

  try {
    if (dataset_type == "x3_jpeg") {
      basalt::X3JpegIO::Options options;
      if (x3_cam_index >= 0) options.cam_indices.emplace_back(x3_cam_index);
      basalt::X3JpegIO::setOptions(options);
    }

    basalt::DatasetIoInterfacePtr dataset_io =
        basalt::DatasetIoFactory::getDatasetIo(dataset_type);
    dataset_io->read(dataset_path);
    basalt::VioDatasetPtr dataset = dataset_io->get_data();
    std::vector<int64_t>& timestamps = dataset->get_image_timestamps();

    if (start_frame >= timestamps.size()) {
      std::cerr << "--start-frame " << start_frame
                << " is outside dataset frame count " << timestamps.size()
                << std::endl;
      return 1;
    }

    const size_t end_frame =
        max_frames == 0 ? timestamps.size()
                        : std::min(timestamps.size(), start_frame + max_frames);

    basalt::ApriltagDetectionCache cache;
    size_t effective_start_frame = start_frame;
    if (output_exists && !overwrite) {
      cache.loadCsv(output_path);
      std::cout << "Loaded existing AprilTag cache: "
                << cache.observationCount() << " detections across "
                << cache.frameCameraCount() << " frame-camera entries"
                << std::endl;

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
            std::vector<basalt::ImageData> images = dataset->get_image_data(work.t_ns);
            result.detections_by_cam.resize(images.size());
            if (detectors.size() < images.size()) {
              const size_t old_size = detectors.size();
              detectors.reserve(images.size());
              for (size_t cam_id = old_size; cam_id < images.size();
                   cam_id++) {
                detectors.emplace_back(new basalt::ApriltagDetector(0));
              }
            }
            for (size_t cam_id = 0; cam_id < images.size(); cam_id++) {
              if (!images[cam_id].img) continue;
              detectors[cam_id]->detectTagQuads(*images[cam_id].img,
                                                result.detections_by_cam[cam_id]);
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
           frame_idx += stride) {
        while (submitted_sequence - next_flush_sequence >= frame_buffer) {
          flush_next_blocking();
        }

        const int64_t t_ns = timestamps[frame_idx];
        FrameDetectionWork work;
        work.sequence = submitted_sequence;
        work.t_ns = t_ns;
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
  } catch (const std::exception& e) {
    std::cerr << "Failed to build AprilTag cache: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
