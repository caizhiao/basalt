/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <basalt/io/marg_data_io.h>

#include <array>
#include <limits>
#include <stdexcept>

#include <basalt/serialization/headers_serialization.h>
#include <basalt/utils/filesystem.h>

#include <opencv2/imgcodecs.hpp>

namespace basalt {

namespace {

constexpr std::array<char, 8> kJpegRecordMagic = {'B', 'A', 'S', 'A',
                                                  'L', 'T', 'J', '1'};

struct JpegImageRecord {
  size_t width = 0;
  size_t height = 0;
  std::vector<uint8_t> bytes;

  template <class Archive>
  void serialize(Archive& archive) {
    archive(width, height, bytes);
  }
};

struct JpegOpticalFlowRecord {
  OpticalFlowResult::Ptr metadata;
  std::vector<JpegImageRecord> images;

  template <class Archive>
  void serialize(Archive& archive) {
    archive(metadata, images);
  }
};

JpegOpticalFlowRecord encodeJpegRecord(const OpticalFlowResult::Ptr& data,
                                       int jpeg_quality) {
  if (!data) throw std::runtime_error("cannot encode null optical flow data");

  JpegOpticalFlowRecord record;
  record.metadata = std::make_shared<OpticalFlowResult>(*data);
  if (!data->input_images) return record;

  record.metadata->input_images =
      std::make_shared<OpticalFlowInput>(*data->input_images);
  record.images.resize(data->input_images->img_data.size());

  const std::vector<int> parameters = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality};
  for (size_t cam_id = 0; cam_id < data->input_images->img_data.size();
       ++cam_id) {
    const auto& input_image = data->input_images->img_data[cam_id].img;
    record.metadata->input_images->img_data[cam_id].img.reset();
    if (!input_image) continue;
    if (input_image->w > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        input_image->h > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "marg-data image dimensions exceed OpenCV limits");
    }

    JpegImageRecord& encoded = record.images[cam_id];
    encoded.width = input_image->w;
    encoded.height = input_image->h;
    cv::Mat image(static_cast<int>(encoded.height),
                  static_cast<int>(encoded.width), CV_8UC1);
    for (size_t i = 0; i < encoded.width * encoded.height; ++i) {
      image.data[i] = static_cast<uint8_t>(input_image->ptr[i] >> 8);
    }
    if (!cv::imencode(".jpg", image, encoded.bytes, parameters)) {
      throw std::runtime_error("OpenCV failed to encode marg-data JPEG");
    }
  }
  return record;
}

OpticalFlowResult::Ptr decodeJpegRecord(JpegOpticalFlowRecord& record) {
  if (!record.metadata) {
    throw std::runtime_error("JPEG marg-data record has no metadata");
  }
  if (!record.metadata->input_images) {
    if (!record.images.empty()) {
      throw std::runtime_error(
          "JPEG marg-data record has images but no optical flow input");
    }
    return record.metadata;
  }
  if (record.images.size() != record.metadata->input_images->img_data.size()) {
    throw std::runtime_error("JPEG marg-data camera count mismatch");
  }

  for (size_t cam_id = 0; cam_id < record.images.size(); ++cam_id) {
    const JpegImageRecord& encoded = record.images[cam_id];
    if (encoded.bytes.empty()) {
      if (encoded.width != 0 || encoded.height != 0) {
        throw std::runtime_error("empty JPEG marg-data image has dimensions");
      }
      continue;
    }
    if (encoded.width == 0 || encoded.height == 0 ||
        encoded.width > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        encoded.height > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("invalid JPEG marg-data image dimensions");
    }

    const cv::Mat image = cv::imdecode(encoded.bytes, cv::IMREAD_GRAYSCALE);
    if (image.empty() || image.type() != CV_8UC1 ||
        image.cols != static_cast<int>(encoded.width) ||
        image.rows != static_cast<int>(encoded.height)) {
      throw std::runtime_error("failed to decode JPEG marg-data image");
    }

    auto decoded =
        std::make_shared<ManagedImage<uint16_t>>(encoded.width, encoded.height);
    for (size_t i = 0; i < encoded.width * encoded.height; ++i) {
      decoded->ptr[i] = static_cast<uint16_t>(image.data[i]) << 8;
    }
    record.metadata->input_images->img_data[cam_id].img = std::move(decoded);
  }
  return record.metadata;
}

void saveOpticalFlowResult(const std::string& path,
                           const OpticalFlowResult::Ptr& data,
                           const MargDataSaverOptions& options) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream.is_open()) {
    throw std::runtime_error("failed to open marg-data image output " + path);
  }
  if (options.image_encoding == MargDataImageEncoding::Jpeg) {
    stream.write(kJpegRecordMagic.data(), kJpegRecordMagic.size());
    JpegOpticalFlowRecord record = encodeJpegRecord(data, options.jpeg_quality);
    cereal::BinaryOutputArchive archive(stream);
    archive(record);
  } else {
    cereal::BinaryOutputArchive archive(stream);
    archive(data);
  }
}

}  // namespace

MargDataSaver::MargDataSaver(const std::string& path)
    : MargDataSaver(path, MargDataSaverOptions()) {}

MargDataSaver::MargDataSaver(const std::string& path,
                             const MargDataSaverOptions& options) {
  if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
    throw std::invalid_argument("marg-data JPEG quality must be in [1, 100]");
  }
  fs::remove_all(path);
  fs::create_directory(path);

  save_image_queue.set_capacity(300);

  std::string img_path = path + "/images/";
  fs::create_directory(img_path);

  in_marg_queue.set_capacity(1000);

  auto save_func = [&, path]() {
    basalt::MargData::Ptr data;

    std::unordered_set<int64_t> processed_opt_flow;

    while (true) {
      in_marg_queue.pop(data);

      if (data.get()) {
        int64_t kf_id = *data->kfs_to_marg.begin();

        std::string p = path + "/" + std::to_string(kf_id) + ".cereal";
        std::ofstream os(p, std::ios::binary);

        {
          cereal::BinaryOutputArchive archive(os);
          archive(*data);
        }
        os.close();

        for (const auto& d : data->opt_flow_res) {
          if (processed_opt_flow.count(d->t_ns) == 0) {
            save_image_queue.push(d);
            processed_opt_flow.emplace(d->t_ns);
          }
        }

      } else {
        save_image_queue.push(nullptr);
        break;
      }
    }

    std::cout << "Finished MargDataSaver" << std::endl;
  };

  auto save_image_func = [&, img_path, options]() {
    basalt::OpticalFlowResult::Ptr data;

    while (true) {
      save_image_queue.pop(data);

      if (data.get()) {
        const std::string p =
            img_path + "/" + std::to_string(data->t_ns) + ".cereal";
        saveOpticalFlowResult(p, data, options);
      } else {
        break;
      }
    }

    std::cout << "Finished image MargDataSaver" << std::endl;
  };

  saving_thread.reset(new std::thread(save_func));
  saving_img_thread.reset(new std::thread(save_image_func));
}  // namespace basalt

OpticalFlowResult::Ptr loadOpticalFlowResult(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream.is_open()) return nullptr;

  try {
    std::array<char, kJpegRecordMagic.size()> magic{};
    stream.read(magic.data(), magic.size());
    if (stream.gcount() == static_cast<std::streamsize>(magic.size()) &&
        magic == kJpegRecordMagic) {
      JpegOpticalFlowRecord record;
      cereal::BinaryInputArchive archive(stream);
      archive(record);
      return decodeJpegRecord(record);
    }

    stream.clear();
    stream.seekg(0);
    OpticalFlowResult::Ptr data;
    cereal::BinaryInputArchive archive(stream);
    archive(data);
    return data;
  } catch (const std::exception& error) {
    throw std::runtime_error("failed to load marg-data image " + path + ": " +
                             error.what());
  }
}

MargDataLoader::MargDataLoader() : out_marg_queue(nullptr) {}

void MargDataLoader::start(const std::string& path, bool attach_images) {
  if (!fs::exists(path))
    std::cerr << "No marg. data found in " << path << std::endl;

  auto func = [&, path, attach_images]() {
    std::string img_path = path + "/images/";

    std::map<int64_t, OpticalFlowResult::Ptr> opt_flow_res;

    if (attach_images) {
      for (const auto& entry : fs::directory_iterator(img_path)) {
        OpticalFlowResult::Ptr data =
            loadOpticalFlowResult(entry.path().string());
        if (!data) {
          throw std::runtime_error("failed to open marg-data image " +
                                   entry.path().string());
        }
        opt_flow_res[data->t_ns] = data;
      }
    }

    std::map<int64_t, std::string> filenames;

    for (auto& p : fs::directory_iterator(path)) {
      std::string filename = p.path().filename();
      if (!std::isdigit(filename[0])) continue;

      size_t lastindex = filename.find_last_of(".");
      std::string rawname = filename.substr(0, lastindex);

      int64_t t_ns = std::stol(rawname);

      filenames.emplace(t_ns, filename);
    }

    for (const auto& kv : filenames) {
      basalt::MargData::Ptr data(new basalt::MargData);

      std::string p = path + "/" + kv.second;
      std::ifstream is(p, std::ios::binary);

      {
        cereal::BinaryInputArchive archive(is);
        archive(*data);
      }
      is.close();

      if (attach_images) {
        for (const auto& d : data->kfs_all) {
          data->opt_flow_res.emplace_back(opt_flow_res.at(d));
        }
      }

      out_marg_queue->push(data);
    }

    out_marg_queue->push(nullptr);

    std::cout << "Finished MargDataLoader" << std::endl;
  };

  processing_thread.reset(new std::thread(func));
}
}  // namespace basalt

namespace cereal {

template <class Archive, class T>
void save(Archive& ar, const basalt::ManagedImage<T>& m) {
  ar(m.w);
  ar(m.h);
  ar(cereal::binary_data(m.ptr, sizeof(T) * m.w * m.h));
}

template <class Archive, class T>
void load(Archive& ar, basalt::ManagedImage<T>& m) {
  size_t w;
  size_t h;
  ar(w);
  ar(h);
  m.Reinitialise(w, h);
  ar(cereal::binary_data(m.ptr, sizeof(T) * m.w * m.h));
}

template <class Archive>
void serialize(Archive& ar, basalt::OpticalFlowResult& m) {
  ar(m.t_ns);
  ar(m.observations);
  ar(m.input_images);
}

template <class Archive>
void serialize(Archive& ar, basalt::OpticalFlowInput& m) {
  ar(m.t_ns);
  ar(m.img_data);
}

template <class Archive>
void serialize(Archive& ar, basalt::ImageData& m) {
  ar(m.exposure);
  ar(m.img);
}

template <class Archive>
static void serialize(Archive& ar, Eigen::AffineCompact2f& m) {
  ar(m.matrix());
}
}  // namespace cereal
