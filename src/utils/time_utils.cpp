#include <basalt/utils/assert.h>
#include <basalt/utils/format.hpp>
#include <basalt/utils/time_utils.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

namespace basalt {

TimestampRange selectTimestampRange(const std::vector<int64_t>& timestamps,
                                    size_t start_frame, size_t max_frames,
                                    double max_duration_s) {
  if (timestamps.empty()) {
    throw std::invalid_argument("Timestamp range requires at least one frame");
  }
  if (start_frame >= timestamps.size()) {
    throw std::out_of_range("Start frame is outside the timestamp range");
  }
  if (!std::isfinite(max_duration_s) || max_duration_s < 0.0) {
    throw std::invalid_argument(
        "Maximum duration must be finite and non-negative");
  }
  if (std::adjacent_find(timestamps.begin(), timestamps.end(),
                         [](int64_t lhs, int64_t rhs) { return lhs >= rhs; }) !=
      timestamps.end()) {
    throw std::invalid_argument("Timestamps must be strictly increasing");
  }

  TimestampRange result;
  result.begin_index = start_frame;
  result.end_index = timestamps.size();
  result.start_t_ns = timestamps[start_frame];

  if (max_frames > 0) {
    result.end_index =
        start_frame + std::min(max_frames, timestamps.size() - start_frame);
  }

  if (max_duration_s > 0.0) {
    constexpr long double kNanosecondsPerSecond = 1000000000.0L;
    const long double duration_ns_exact =
        static_cast<long double>(max_duration_s) * kNanosecondsPerSecond;
    if (duration_ns_exact >
        static_cast<long double>(std::numeric_limits<int64_t>::max())) {
      throw std::overflow_error(
          "Maximum duration is outside the int64 nanosecond range");
    }
    const int64_t duration_ns =
        static_cast<int64_t>(std::llround(duration_ns_exact));
    if (duration_ns <= 0 ||
        result.start_t_ns > std::numeric_limits<int64_t>::max() - duration_ns) {
      throw std::overflow_error(
          "Maximum duration produces an invalid nanosecond deadline");
    }

    result.duration_limited = true;
    result.deadline_t_ns = result.start_t_ns + duration_ns;
    const auto duration_end = std::lower_bound(
        timestamps.begin() + static_cast<std::ptrdiff_t>(start_frame),
        timestamps.end(), result.deadline_t_ns);
    result.end_index = std::min(
        result.end_index,
        static_cast<size_t>(std::distance(timestamps.begin(), duration_end)));
  }

  if (result.end_index <= result.begin_index) {
    throw std::runtime_error("Timestamp range selected no image frames");
  }
  result.last_t_ns = timestamps[result.end_index - 1];
  return result;
}

// compute the median of an eigen vector
// Note: Changes the order of elements in the vector!
// Note: For even sized vectors we don't return the mean of the middle two, but
// simply the second one as is.
template <class Scalar, int Rows>
Scalar median_non_const(Eigen::Matrix<Scalar, Rows, 1>& vec) {
  static_assert(Rows != 0);
  if constexpr (Rows < 0) {
    BASALT_ASSERT(vec.size() >= 1);
  }
  int n = vec.size() / 2;
  std::nth_element(vec.begin(), vec.begin() + n, vec.end());
  return vec(n);
}

template <class Scalar, int N>
Scalar variance(const Eigen::Matrix<Scalar, N, 1>& vec) {
  static_assert(N != 0);
  const Eigen::Matrix<Scalar, N, 1> centered = vec.array() - vec.mean();
  return centered.squaredNorm() / Scalar(vec.size());
}

ExecutionStats::Meta& ExecutionStats::add(const std::string& name,
                                          double value) {
  auto [it, new_item] = stats_.try_emplace(name);
  if (new_item) {
    order_.push_back(name);
    it->second.data_ = std::vector<double>();
  }
  std::get<std::vector<double>>(it->second.data_).push_back(value);
  return it->second;
}

ExecutionStats::Meta& ExecutionStats::add(const std::string& name,
                                          const Eigen::VectorXd& value) {
  auto [it, new_item] = stats_.try_emplace(name);
  if (new_item) {
    order_.push_back(name);
    it->second.data_ = std::vector<Eigen::VectorXd>();
  }
  std::get<std::vector<Eigen::VectorXd>>(it->second.data_).push_back(value);
  return it->second;
}

ExecutionStats::Meta& ExecutionStats::add(const std::string& name,
                                          const Eigen::VectorXf& value) {
  Eigen::VectorXd x = value.cast<double>();
  return add(name, x);
}

void ExecutionStats::merge_all(const ExecutionStats& other) {
  for (const auto& name : other.order_) {
    const auto& meta = other.stats_.at(name);
    std::visit(
        [&](auto& data) {
          for (auto v : data) {
            add(name, v);
          }
        },
        meta.data_);
    stats_.at(name).set_meta(meta);
  }
}

namespace {  // helper
// ////////////////////////////////////////////////////////////////////////////
// overloads for generic lambdas
// See also: https://stackoverflow.com/q/55087826/1813258
template <class... Ts>
struct overload : Ts... {
  using Ts::operator()...;
};
template <class... Ts>
overload(Ts...) -> overload<Ts...>;
}  // namespace

void ExecutionStats::merge_sums(const ExecutionStats& other) {
  for (const auto& name : other.order_) {
    const auto& meta = other.stats_.at(name);
    std::visit(overload{[&](const std::vector<double>& data) {
                          Eigen::Map<const Eigen::VectorXd> map(data.data(),
                                                                data.size());
                          add(name, map.sum());
                        },
                        [&](const std::vector<Eigen::VectorXd>& data) {
                          UNUSED(data);
                          // TODO: for now no-op
                        }},
               meta.data_);
    stats_.at(name).set_meta(meta);
  }
}

void ExecutionStats::print() const {
  for (const auto& name : order_) {
    const auto& meta = stats_.at(name);

    std::visit(
        overload{
            [&](const std::vector<double>& data) {
              Eigen::Map<const Eigen::VectorXd> map(data.data(), data.size());

              // create a copy for median computation
              Eigen::VectorXd vec = map;

              if (meta.format_ == "ms") {
                // convert seconds to milliseconds
                vec *= 1000;
              }

              int count = vec.size();
              // double sum = vec.sum();
              double mean = vec.mean();
              double stddev = std::sqrt(variance(vec));
              double max = vec.maxCoeff();
              double min = vec.minCoeff();

              // double median = median_non_const(vec);

              if (meta.format_ == "count") {
                std::cout << "{:20} ({:>4}):{: 8.1f}+-{:.1f} [{}, {}]\n"_format(
                    name, count, mean, stddev, min, max);
              } else if (meta.format_ != "none") {
                std::cout
                    << "{:20} ({:>4}):{: 8.2f}+-{:.2f} [{:.2f}, {:.2f}]\n"_format(
                           name, count, mean, stddev, min, max);
              }
            },
            [&](const std::vector<Eigen::VectorXd>& data) {
              int count = data.size();
              std::cout << "{:20} ({:>4})\n"_format(name, count);
            }},
        meta.data_);
  }
}

bool ExecutionStats::save_json(const std::string& path) const {
  using json = nlohmann::json;
  json result;

  for (const auto& name : order_) {
    const auto& meta = stats_.at(name);

    std::visit(
        overload{[&](const std::vector<double>& data) { result[name] = data; },
                 [&](const std::vector<Eigen::VectorXd>& data) {
                   std::vector<int> indices;
                   std::vector<double> values;
                   for (const auto& v : data) {
                     indices.push_back(int(values.size()));
                     values.insert(values.end(), v.begin(), v.end());
                   }
                   std::string name_values = std::string(name) + "__values";
                   std::string name_indices = std::string(name) + "__index";
                   result[name_indices] = indices;
                   result[name_values] = values;
                 }},
        meta.data_);
  }

  constexpr bool save_as_json = true;
  constexpr bool save_as_ubjson = true;

  // save json
  if (save_as_json) {
    std::ofstream ofs(path);

    if (!ofs.is_open()) {
      std::cerr << "Could not save ExecutionStats to {}.\n"_format(path);
      return false;
    }

    ofs << std::setw(4) << result;  //!< pretty printing
    // ofs << result;  //!< no pretty printing

    std::cout << "Saved ExecutionStats to {}.\n"_format(path);
  }

  // save ubjson
  if (save_as_ubjson) {
    std::string ubjson_path =
        path.substr(0, path.find_last_of('.')) + ".ubjson";
    std::ofstream ofs(ubjson_path, std::ios_base::binary);

    if (!ofs.is_open()) {
      std::cerr << "Could not save ExecutionStats to {}.\n"_format(ubjson_path);
      return false;
    }

    json::to_ubjson(result, ofs);

    std::cout << "Saved ExecutionStats to {}.\n"_format(ubjson_path);
  }

  return true;
}

}  // namespace basalt
