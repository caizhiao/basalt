/**
BSD 3-Clause License

This file is part of Basalt.
*/
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cereal/types/array.hpp>
#include <cereal/types/vector.hpp>

namespace basalt {

constexpr size_t kMapperDescriptorBytes = 32;

struct MapperFeature {
  float x = 0.0f;
  float y = 0.0f;
  float angle = 0.0f;
  std::array<uint8_t, kMapperDescriptorBytes> descriptor{};

  template <class Archive>
  void serialize(Archive& archive) {
    archive(x, y, angle, descriptor);
  }
};

struct MapperCameraFeatures {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<MapperFeature> features;

  template <class Archive>
  void serialize(Archive& archive) {
    archive(width, height, features);
  }
};

struct MapperFeatureFrame {
  using Ptr = std::shared_ptr<MapperFeatureFrame>;

  int64_t t_ns = 0;
  std::vector<MapperCameraFeatures> cameras;

  template <class Archive>
  void serialize(Archive& archive) {
    archive(t_ns, cameras);
  }
};

}  // namespace basalt
