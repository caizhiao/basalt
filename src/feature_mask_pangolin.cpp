#include <basalt/io/marg_data_io.h>
#include <basalt/utils/feature_mask.h>
#include <basalt/utils/vio_config.h>

#include <pangolin/display/default_font.h>
#include <pangolin/display/image_view.h>
#include <pangolin/gl/glfont.h>
#include <pangolin/pangolin.h>
#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct EditorState {
  basalt::FeatureMaskPolygons polygons;
  basalt::NormalizedMaskPolygon current;
  size_t camera = 0;
  size_t frame = 0;
  size_t camera_count = 0;
  std::vector<size_t> camera_widths;
  std::vector<size_t> camera_heights;
  size_t width = 0;
  size_t height = 0;
  double margin_px = 8.0;
};

class MaskImageView : public pangolin::ImageView {
 public:
  explicit MaskImageView(EditorState& state) : state_(state) {}

  void Mouse(pangolin::View& view, pangolin::MouseButton button, int x, int y,
             bool pressed, int button_state) override {
    const bool annotation_button = button == pangolin::MouseButtonLeft ||
                                   button == pangolin::MouseButtonRight;
    if (!annotation_button) {
      pangolin::ImageView::Mouse(view, button, x, y, pressed, button_state);
      return;
    }

    // Consume both press and release so the Pangolin selection handler never
    // sees an incomplete annotation-button event sequence.
    if (!pressed || state_.width <= 1 || state_.height <= 1) return;

    float xi = 0, yi = 0;
    ScreenToImage(view.v, x, y, xi, yi);
    if (xi < 0 || yi < 0 || xi >= state_.width || yi >= state_.height) {
      std::cout << "Ignored click outside image: screen=(" << x << ", " << y
                << ") image=(" << xi << ", " << yi << ")" << std::endl;
      return;
    }
    if (button == pangolin::MouseButtonLeft) {
      const double nx = xi / static_cast<double>(state_.width - 1);
      const double ny = yi / static_cast<double>(state_.height - 1);
      state_.current.push_back({nx, ny});
      std::cout << "Added vertex: screen=(" << x << ", " << y << ") image=("
                << xi << ", " << yi << ") normalized=(" << nx << ", " << ny
                << ")" << std::endl;
    } else {
      if (state_.current.size() < 3) {
        std::cout << "Need at least 3 vertices to close a polygon."
                  << std::endl;
        return;
      }
      if (state_.polygons.size() <= state_.camera)
        state_.polygons.resize(state_.camera + 1);
      state_.polygons[state_.camera].push_back(state_.current);
      state_.current.clear();
    }
  }

  void MouseMotion(pangolin::View&, int, int, int) override {
    // Annotation does not use drag gestures. Do not forward them to
    // ImageViewHandler, which would update its selection rectangle.
  }

 private:
  EditorState& state_;
};

std::vector<std::filesystem::path> sampleImages(const std::string& marg_data,
                                                size_t count) {
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(
           std::filesystem::path(marg_data) / "images")) {
    if (entry.is_regular_file()) files.emplace_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error("no marg-data images found");
  if (count == 0 || count >= files.size()) return files;
  if (count == 1) return {files[files.size() / 2]};
  std::vector<std::filesystem::path> sampled;
  for (size_t i = 0; i < count; ++i)
    sampled.emplace_back(files[i * (files.size() - 1) / (count - 1)]);
  return sampled;
}

std::vector<std::string> split(const std::string& value) {
  std::vector<std::string> result;
  size_t begin = 0;
  while (begin <= value.size()) {
    const size_t end = value.find(',', begin);
    result.emplace_back(value.substr(begin, end - begin));
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return result;
}

void drawPolygon(const basalt::NormalizedMaskPolygon& polygon, size_t width,
                 size_t height, bool closed) {
  if (polygon.empty()) return;
  glBegin(closed ? GL_LINE_LOOP : GL_LINE_STRIP);
  for (const auto& p : polygon)
    glVertex2d(p[0] * (width - 1), p[1] * (height - 1));
  glEnd();
  glPointSize(5);
  glBegin(GL_POINTS);
  for (const auto& p : polygon)
    glVertex2d(p[0] * (width - 1), p[1] * (height - 1));
  glEnd();
}

void drawOverlay(pangolin::View&, EditorState& state,
                 const std::vector<std::string>& camera_names,
                 size_t frame_count) {
  glLineWidth(2);
  glColor3f(1, 0, 0);
  if (state.camera < state.polygons.size())
    for (const auto& polygon : state.polygons[state.camera])
      drawPolygon(polygon, state.width, state.height, true);
  glColor3f(1, 1, 0);
  drawPolygon(state.current, state.width, state.height, false);
  const basalt::FeatureMask mask(state.polygons, state.margin_px);
  const double coverage =
      100 * mask.excludedFraction(state.camera, state.width, state.height);
  const std::string name = state.camera < camera_names.size()
                               ? camera_names[state.camera]
                               : std::to_string(state.camera);
  glColor3f(0, 1, 0);
  pangolin::default_font()
      .Text("frame %zu/%zu cam %zu (%s), excluded %.1f%%", state.frame + 1,
            frame_count, state.camera, name.c_str(), coverage)
      .Draw(8, 24);
}

cv::Mat rasterizeMask(const basalt::CameraMaskPolygons& polygons, size_t width,
                      size_t height, double margin_px) {
  cv::Mat mask(static_cast<int>(height), static_cast<int>(width), CV_8UC1,
               cv::Scalar(0));
  for (const auto& polygon : polygons) {
    std::vector<cv::Point> points;
    points.reserve(polygon.size());
    for (const auto& point : polygon) {
      points.emplace_back(
          static_cast<int>(std::llround(point[0] * (width - 1))),
          static_cast<int>(std::llround(point[1] * (height - 1))));
    }
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points},
                 cv::Scalar(255));
  }
  const int radius = static_cast<int>(std::ceil(margin_px));
  if (radius > 0 && !polygons.empty()) {
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(2 * radius + 1, 2 * radius + 1));
    cv::dilate(mask, mask, kernel);
  }
  return mask;
}

void saveMasksAndConfig(const std::string& input_path,
                        const std::string& output_path,
                        const EditorState& state,
                        const std::vector<std::string>& camera_names) {
  if (state.camera_count != 2 || camera_names.size() != state.camera_count) {
    throw std::runtime_error(
        "feature mask output requires exactly two camera names");
  }
  if (state.camera_widths.size() != state.camera_count ||
      state.camera_heights.size() != state.camera_count) {
    throw std::runtime_error("camera image dimensions are unavailable");
  }
  const std::filesystem::path config_path =
      std::filesystem::absolute(output_path).lexically_normal();
  const std::filesystem::path output_dir = config_path.parent_path();
  std::filesystem::create_directories(output_dir);

  std::vector<std::string> mask_paths;
  for (size_t cam = 0; cam < state.camera_count; ++cam) {
    if (state.camera_widths[cam] == 0 || state.camera_heights[cam] == 0) {
      throw std::runtime_error("camera image dimensions are unavailable for " +
                               camera_names[cam]);
    }
    const basalt::CameraMaskPolygons empty;
    const auto& polygons =
        cam < state.polygons.size() ? state.polygons[cam] : empty;
    const cv::Mat mask =
        rasterizeMask(polygons, state.camera_widths[cam],
                      state.camera_heights[cam], state.margin_px);
    const std::string filename = "feature_mask_" + camera_names[cam] + ".png";
    const std::filesystem::path mask_path = output_dir / filename;
    if (!cv::imwrite(mask_path.string(), mask)) {
      throw std::runtime_error("cannot write feature mask image: " +
                               mask_path.string());
    }
    mask_paths.emplace_back(filename);
    std::cout << "Saved " << mask_path << std::endl;
  }

  std::ifstream input(input_path);
  if (!input) throw std::runtime_error("cannot open base config");
  nlohmann::json document;
  input >> document;
  nlohmann::json* root = &document;
  if (document.contains("value0") && document["value0"].is_object())
    root = &document["value0"];
  root->erase("config.feature_exclusion_polygons_normalized");
  root->erase("config.feature_exclusion_margin_px");
  (*root)["config.feature_exclusion_mask_paths"] = mask_paths;
  std::ofstream output(config_path);
  if (!output) throw std::runtime_error("cannot open output config");
  output << document.dump(4) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string marg_data, base_config, output_config;
  std::string camera_order = "back,front";
  size_t sample_count = 12;
  double margin_px = 8;
  CLI::App app{"Annotate per-camera feature exclusion mask images."};
  app.add_option("--marg-data", marg_data)->required();
  app.add_option("--base-config", base_config)->required();
  app.add_option("--output-config", output_config)->required();
  app.add_option("--camera-order", camera_order);
  app.add_option("--sample-count", sample_count);
  app.add_option("--margin-px", margin_px);
  CLI11_PARSE(app, argc, argv);

  try {
    if (!std::filesystem::is_regular_file(base_config)) {
      throw std::runtime_error(
          "base config does not exist or is not a regular "
          "file: " +
          base_config);
    }
    basalt::VioConfig config;
    config.load(base_config);
    EditorState state;
    state.polygons = config.feature_exclusion_polygons_normalized;
    state.margin_px = margin_px;
    const auto files = sampleImages(marg_data, sample_count);
    const auto camera_names = split(camera_order);
    pangolin::CreateWindowAndBind("Basalt feature mask", 900, 900);
    pangolin::View& image_display = pangolin::CreateDisplay()
                                        .SetBounds(0, 1, 0, 1)
                                        .SetLayout(pangolin::LayoutEqual);
    MaskImageView view(state);
    image_display.AddDisplay(view);
    view.extern_draw_function = [&](pangolin::View& v) {
      drawOverlay(v, state, camera_names, files.size());
    };
    basalt::OpticalFlowResult::Ptr current;
    bool refresh = true;
    bool running = true;
    auto load = [&]() {
      current = basalt::loadOpticalFlowResult(files[state.frame].string());
      if (!current || !current->input_images)
        throw std::runtime_error("bad image record");
      state.camera_count = current->input_images->img_data.size();
      if (state.camera_count == 0)
        throw std::runtime_error("no cameras in image record");
      state.camera_widths.assign(state.camera_count, 0);
      state.camera_heights.assign(state.camera_count, 0);
      for (size_t cam = 0; cam < state.camera_count; ++cam) {
        const auto& camera_data = current->input_images->img_data[cam];
        if (camera_data.img) {
          state.camera_widths[cam] = camera_data.img->w;
          state.camera_heights[cam] = camera_data.img->h;
        }
      }
      state.camera %= state.camera_count;
      const auto& data = current->input_images->img_data[state.camera];
      if (!data.img) throw std::runtime_error("selected camera image is empty");
      state.width = data.img->w;
      state.height = data.img->h;
      pangolin::GlPixFormat format;
      format.glformat = GL_LUMINANCE;
      format.gltype = GL_UNSIGNED_SHORT;
      format.scalable_internal_format = GL_LUMINANCE16;
      view.SetDimensions(data.img->w, data.img->h);
      view.ResetView();
      view.SetImage(data.img->ptr, data.img->w, data.img->h, data.img->pitch,
                    format);
      const std::string name = state.camera < camera_names.size()
                                   ? camera_names[state.camera]
                                   : std::to_string(state.camera);
      std::cout << "Loaded frame " << state.frame + 1 << "/" << files.size()
                << " camera " << state.camera << " (" << name << ") "
                << state.width << "x" << state.height << " from "
                << files[state.frame] << std::endl;
    };
    pangolin::RegisterKeyPressCallback('n', [&] {
      state.frame = (state.frame + 1) % files.size();
      refresh = true;
    });
    pangolin::RegisterKeyPressCallback('p', [&] {
      state.frame = (state.frame + files.size() - 1) % files.size();
      refresh = true;
    });
    pangolin::RegisterKeyPressCallback('c', [&] {
      if (state.camera_count)
        state.camera = (state.camera + 1) % state.camera_count;
      refresh = true;
    });
    pangolin::RegisterKeyPressCallback('u', [&] {
      if (!state.current.empty()) state.current.pop_back();
    });
    pangolin::RegisterKeyPressCallback('x', [&] {
      if (state.camera < state.polygons.size() &&
          !state.polygons[state.camera].empty())
        state.polygons[state.camera].pop_back();
    });
    pangolin::RegisterKeyPressCallback('s', [&] {
      if (!state.current.empty()) {
        std::cerr << "Close or undo current polygon before saving.\n";
        return;
      }
      basalt::FeatureMask::validate(state.polygons, state.margin_px);
      saveMasksAndConfig(base_config, output_config, state, camera_names);
      std::cout << "Saved " << output_config << std::endl;
    });
    pangolin::RegisterKeyPressCallback('q', [&] { running = false; });
    std::cout << "left:add, right:close, n/p:frame, c:camera, u:undo, "
                 "x:delete polygon, s:save, q:quit; camera order "
              << camera_order << std::endl;
    while (running && !pangolin::ShouldQuit()) {
      if (refresh) {
        load();
        refresh = false;
      }
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      image_display.Activate();
      pangolin::FinishFrame();
    }
  } catch (const std::exception& e) {
    std::cerr << "basalt_feature_mask: " << e.what() << std::endl;
    return 2;
  }
  return 0;
}
