# Insta360 X3 Offset → Basalt DoubleSphere Remap 实施方案（Codex 执行版）

> 目标：把 Insta360 X3 原始单镜头鱼眼图像通过 `cv::remap` 转换成 Basalt 原生支持的 `ds` / DoubleSphere 虚拟相机图像，然后用 remap 后的图像和虚拟 DS 内参直接跑 Basalt VIO。第一版**不修改 Basalt 的核心相机模型**，只新增离线/在线预处理工具、remap map 生成工具、Basalt calibration 生成工具和测试。

---

## 0. Codex 执行总指令

请在 Basalt fork 中新增一个 `tools/insta360_x3_remap/` 工具模块，实现：

1. 解析 Insta360 X3 v3 offset 参数，或从 YAML 显式读取两路镜头的 offset 参数。
2. 按录制模式把 offset 标定分辨率下的 `fx/fy/cx/cy` 转换到实际单镜头 raw 图像分辨率。
3. 为每个 raw 鱼眼镜头构造一个虚拟 Basalt DoubleSphere 相机。
4. 对每个虚拟像素执行：`virtual ds pixel -> virtual ray -> raw ray -> X3 offset v3 projection -> raw pixel`，生成 OpenCV `map_x/map_y`。
5. 用 `cv::remap` 把原始鱼眼帧变成无大黑边的虚拟 DS 图像。
6. 输出 Basalt calibration JSON，`camera_type` 为 `ds`，intrinsics 为 `[fx, fy, cx, cy, xi, alpha]`。
7. 提供 round-trip、map validity、端到端 remap 可视化测试。

第一版以**稳定验证 VIO 初始化**为优先级，不做在线 intrinsics 优化，不实现 X3 原生 camera model，不把 offset 拟合成 DS，而是直接选择一个虚拟 DS 模型并用原始 offset forward projection 生成 inverse remap。

---

## 1. 背景与约束

### 1.1 X3 offset 模型

X3 属于 X6 之前机型，按 v3 offset 解析。每个镜头的 v3 offset 字段为：

```text
d_fx_fy_cx_cy_yaw_pitch_roll_tx_ty_tz_k1_k2_k3_p1_p2_width_height_lensType
```

其中：

```text
d       = ξ, unified camera / Mei 模型中的 distance 参数
fx, fy  = 像素焦距
cx, cy  = 鱼眼成像圆心
k1,k2,k3 = radial distortion
p1,p2     = tangential distortion
yaw,pitch,roll, tx,ty,tz = 镜头外参相关字段
width,height = offset 标定图像分辨率
```

### 1.2 X3 v3 forward projection

输入 raw lens camera frame 下的 3D ray / point：

\[
P = (x,y,z)^T, \quad \rho = \sqrt{x^2+y^2+z^2}
\]

球面归一化：

\[
x_s = x/\rho, \quad y_s = y/\rho, \quad z_s = z/\rho
\]

UCM / Mei 投影：

\[
x_p = \frac{x_s}{z_s + \xi}, \quad y_p = \frac{y_s}{z_s + \xi}
\]

等价写法：

\[
x_p = \frac{x}{z + \xi\rho}, \quad y_p = \frac{y}{z + \xi\rho}
\]

v3 radial-tangential distortion：

\[
r^2 = x_p^2 + y_p^2
\]

\[
x_d = x_p(1 + k_1r^2 + k_2r^4 + k_3r^6) + 2p_1x_py_p + p_2(r^2 + 2x_p^2)
\]

\[
y_d = y_p(1 + k_1r^2 + k_2r^4 + k_3r^6) + p_1(r^2 + 2y_p^2) + 2p_2x_py_p
\]

像素坐标：

\[
u = f_x x_d + c_x, \quad v = f_y y_d + c_y
\]

### 1.3 Basalt DS 虚拟相机

Basalt 原生支持 `ds` / DoubleSphere 模型。Basalt calibration 中 camera block 应使用：

```json
{
  "camera_type": "ds",
  "intrinsics": {
    "fx": 640.0,
    "fy": 640.0,
    "cx": 639.5,
    "cy": 639.5,
    "xi": 0.0,
    "alpha": 0.5
  }
}
```

本方案中 DS 图像是**虚拟相机图像**，不是 X3 原始相机图像。Basalt 只看到虚拟图像与虚拟 DS 内参，不再看到 offset 原始模型。

---

## 2. 整体流程

```text
X3 offset string / per-lens YAML params
        │
        ▼
parse OffsetV3LensParams for cam0/cam1
        │
        ▼
convert offset intrinsics to actual raw single-lens resolution
        │
        ▼
choose virtual DS target params: Wv,Hv, fx,fy,cx,cy, xi,alpha
        │
        ▼
for each virtual pixel:
    unproject DS pixel to ray_v
    transform ray_v to raw lens frame by R_raw_virtual
    project ray_raw by X3 offset v3 forward projection
    write map_x/map_y + valid mask
        │
        ▼
cv::remap(raw_cam_i, virtual_ds_cam_i, map_x_i, map_y_i)
        │
        ▼
write remapped images / videos + Basalt DS calibration JSON
        │
        ▼
run Basalt VIO with two no-overlap virtual DS cameras + IMU
```

关键原则：

```text
remap map 方向必须是 inverse map:
virtual pixel -> raw pixel
```

不要做 raw image forward warp，否则会产生 holes、aliasing 和边缘不连续。

---

## 3. 新增文件结构

建议新增：

```text
tools/insta360_x3_remap/
  CMakeLists.txt
  README.md

  include/insta360_x3_remap/offset_v3.hpp
  include/insta360_x3_remap/double_sphere.hpp
  include/insta360_x3_remap/remap_builder.hpp
  include/insta360_x3_remap/config.hpp
  include/insta360_x3_remap/basalt_calib_writer.hpp

  src/offset_v3.cpp
  src/double_sphere.cpp
  src/remap_builder.cpp
  src/config.cpp
  src/basalt_calib_writer.cpp

  apps/build_x3_ds_remap.cpp
  apps/remap_x3_sequence.cpp
  apps/inspect_x3_remap.cpp

  configs/x3_ds_remap_template.yaml

  tests/test_offset_v3_projection.cpp
  tests/test_ds_projection.cpp
  tests/test_remap_map_validity.cpp
```

如果暂时不想改 Basalt CMake 主工程，可以先用独立 CMake 工程构建：

```bash
cd tools/insta360_x3_remap
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

后续再接入 Basalt 顶层 `CMakeLists.txt`。

---

## 4. 配置文件格式

新增 `tools/insta360_x3_remap/configs/x3_ds_remap_template.yaml`：

```yaml
# 输入可以二选一：offset_string 或 explicit_lenses。
offset_string: ""

explicit_lenses:
  cam0:
    xi: 0.0
    fx: 0.0
    fy: 0.0
    cx: 0.0
    cy: 0.0
    yaw: 0.0
    pitch: 0.0
    roll: 0.0
    tx: 0.0
    ty: 0.0
    tz: 0.0
    k1: 0.0
    k2: 0.0
    k3: 0.0
    p1: 0.0
    p2: 0.0
    width: 0
    height: 0
    lensType: 0
  cam1:
    xi: 0.0
    fx: 0.0
    fy: 0.0
    cx: 0.0
    cy: 0.0
    yaw: 0.0
    pitch: 0.0
    roll: 0.0
    tx: 0.0
    ty: 0.0
    tz: 0.0
    k1: 0.0
    k2: 0.0
    k3: 0.0
    p1: 0.0
    p2: 0.0
    width: 0
    height: 0
    lensType: 0

# 必须确认和实际数据一致。
# 如果 raw 单镜头图像已经是 offset 对应分辨率，设置 identity crop/scale。
recording_geometry:
  # offset 总图尺寸。双鱼眼一般 total_width = 2 * lens_width。
  offset_total_width: 16000
  offset_total_height: 6000

  # offset 下单镜头尺寸。X4 例子是 8000x6000；X3 请根据实际 offset 字段/SDK 输出填写。
  offset_lens_width: 8000
  offset_lens_height: 6000

  # 从 offset 单镜头缩放到 src，再中心裁剪到 dst，再缩放到 actual_raw。
  src_width: 8000
  src_height: 6000
  dst_width: 5760
  dst_height: 5760
  actual_raw_width: 2880
  actual_raw_height: 2880

raw_images:
  cam0_pattern: "/data/x3/raw/cam0/%06d.png"
  cam1_pattern: "/data/x3/raw/cam1/%06d.png"
  first_index: 0
  last_index: -1
  color_mode: "gray" # gray | bgr

virtual_ds:
  width: 1280
  height: 1280

  # mode:
  #   ucm_like     : xi = clamp(raw_offset_xi, -0.95, 0.95), alpha = alpha_epsilon
  #   safe_default : xi = 0, alpha = 0.5
  #   manual       : use manual xi/alpha below
  mode: "ucm_like"

  manual_xi: 0.0
  manual_alpha: 0.5
  alpha_epsilon: 0.001

  # principal point 默认用图像中心。
  cx: -1.0
  cy: -1.0

  # f 通过二分搜索选择。f 越大，FOV 越小，越不容易出现黑边。
  focal_search:
    enabled: true
    min_f: 120.0
    max_f: 1800.0
    valid_margin_px: 12
    safety_scale: 1.02
    boundary_samples_per_edge: 160
    grid_samples_x: 80
    grid_samples_y: 80
    min_valid_fraction: 0.999

  # 可选：虚拟相机相对 raw lens frame 的旋转。
  # 第一版建议全部 identity。
  R_raw_virtual:
    cam0_rpy_deg: [0.0, 0.0, 0.0]
    cam1_rpy_deg: [0.0, 0.0, 0.0]

valid_mask:
  # 从首帧或若干帧估计 raw 有效区域，避免把黑边 remap 进虚拟图像。
  enabled: true
  threshold: 5
  erode_px: 8
  keep_largest_component: true

remap:
  interpolation: "linear" # nearest | linear | cubic
  border_value: 0
  output_dir: "/data/x3/remapped_ds"
  write_maps: true
  maps_dir: "/data/x3/remap_maps"

basalt_calibration:
  template_json: "/data/x3/basalt_template.json"
  output_json: "/data/x3/x3_ds_calib.json"
  cam_time_offset_ns: 0
  # T_imu_cam 应来自 camera-IMU calibration。remap 为共光心纯旋转时，只更新旋转，不更新平移。
  T_imu_cam0:
    px: 0.0
    py: 0.0
    pz: 0.0
    qx: 0.0
    qy: 0.0
    qz: 0.0
    qw: 1.0
  T_imu_cam1:
    px: 0.0
    py: 0.0
    pz: 0.0
    qx: 0.0
    qy: 0.0
    qz: 0.0
    qw: 1.0
```

---

## 5. 核心数据结构

### 5.1 OffsetV3LensParams

```cpp
struct OffsetV3LensParams {
  double xi = 0.0;  // offset d / ξ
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
```

### 5.2 RecordingGeometry

```cpp
struct RecordingGeometry {
  int offset_total_width = 0;
  int offset_total_height = 0;
  int offset_lens_width = 0;
  int offset_lens_height = 0;

  int src_width = 0;
  int src_height = 0;
  int dst_width = 0;
  int dst_height = 0;
  int actual_raw_width = 0;
  int actual_raw_height = 0;
};
```

### 5.3 DoubleSphereParams

```cpp
struct DoubleSphereParams {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double xi = 0.0;
  double alpha = 0.5;
  int width = 0;
  int height = 0;
};
```

---

## 6. offset intrinsics 分辨率转换

实现函数：

```cpp
OffsetV3LensParams convertToActualRawGeometry(
    const OffsetV3LensParams& in,
    const RecordingGeometry& g) {
  OffsetV3LensParams out = in;

  const double sx0 = static_cast<double>(g.src_width) / g.offset_lens_width;
  const double sy0 = static_cast<double>(g.src_height) / g.offset_lens_height;

  out.fx *= sx0;
  out.fy *= sy0;
  out.cx *= sx0;
  out.cy *= sy0;

  const double crop_x = 0.5 * static_cast<double>(g.src_width - g.dst_width);
  const double crop_y = 0.5 * static_cast<double>(g.src_height - g.dst_height);

  out.cx -= crop_x;
  out.cy -= crop_y;

  const double sx1 = static_cast<double>(g.actual_raw_width) / g.dst_width;
  const double sy1 = static_cast<double>(g.actual_raw_height) / g.dst_height;

  out.fx *= sx1;
  out.fy *= sy1;
  out.cx *= sx1;
  out.cy *= sy1;

  out.width = g.actual_raw_width;
  out.height = g.actual_raw_height;

  // xi/k/p/yaw/pitch/roll/tx/ty/tz 不随像素缩放变化。
  return out;
}
```

注意：

```text
1. 这一步必须和实际 raw 单镜头图像一致。
2. 如果已经从 SDK 得到 actual raw 分辨率下的 offset，则设置 identity geometry：
   offset_lens_width = src_width = dst_width = actual_raw_width
   offset_lens_height = src_height = dst_height = actual_raw_height
3. xi/k1/k2/k3/p1/p2 不做缩放。
4. 只缩放/crop fx/fy/cx/cy/width/height。
```

---

## 7. X3 v3 forward projection 实现

文件：`src/offset_v3.cpp`

接口：

```cpp
bool projectOffsetV3(
    const OffsetV3LensParams& p,
    const Eigen::Vector3d& ray_raw,
    Eigen::Vector2d* uv_raw) {
  if (!uv_raw) return false;

  const double x = ray_raw.x();
  const double y = ray_raw.y();
  const double z = ray_raw.z();
  const double rho = std::sqrt(x*x + y*y + z*z);
  if (!(rho > 0.0) || !std::isfinite(rho)) return false;

  const double denom = z + p.xi * rho;
  if (std::abs(denom) < 1e-12) return false;

  const double xp = x / denom;
  const double yp = y / denom;

  const double r2 = xp*xp + yp*yp;
  const double r4 = r2*r2;
  const double r6 = r4*r2;
  const double radial = 1.0 + p.k1*r2 + p.k2*r4 + p.k3*r6;

  const double xd = xp * radial + 2.0*p.p1*xp*yp + p.p2*(r2 + 2.0*xp*xp);
  const double yd = yp * radial + p.p1*(r2 + 2.0*yp*yp) + 2.0*p.p2*xp*yp;

  const double u = p.fx * xd + p.cx;
  const double v = p.fy * yd + p.cy;

  if (!std::isfinite(u) || !std::isfinite(v)) return false;
  *uv_raw = Eigen::Vector2d(u, v);
  return true;
}
```

有效性判断：

```cpp
bool isInsideRawImage(const Eigen::Vector2d& uv, int w, int h, int margin) {
  return uv.x() >= margin && uv.y() >= margin &&
         uv.x() < static_cast<double>(w - 1 - margin) &&
         uv.y() < static_cast<double>(h - 1 - margin);
}
```

---

## 8. DoubleSphere unprojection 实现

文件：`src/double_sphere.cpp`

接口：

```cpp
bool unprojectDoubleSphere(
    const DoubleSphereParams& p,
    const Eigen::Vector2d& uv,
    Eigen::Vector3d* ray) {
  if (!ray) return false;

  const double mx = (uv.x() - p.cx) / p.fx;
  const double my = (uv.y() - p.cy) / p.fy;
  const double r2 = mx*mx + my*my;

  const double alpha = p.alpha;
  const double xi = p.xi;

  if (alpha > 0.5) {
    const double max_r2 = 1.0 / (2.0*alpha - 1.0);
    if (r2 > max_r2) return false;
  }

  const double sqrt_arg = 1.0 - (2.0*alpha - 1.0) * r2;
  if (sqrt_arg <= 0.0) return false;

  const double mz = (1.0 - alpha*alpha*r2) /
                    (alpha * std::sqrt(sqrt_arg) + 1.0 - alpha);

  const double mz2 = mz*mz;
  const double sqrt_arg2 = mz2 + (1.0 - xi*xi)*r2;
  if (sqrt_arg2 <= 0.0) return false;

  const double scale = (mz*xi + std::sqrt(sqrt_arg2)) / (mz2 + r2);

  Eigen::Vector3d out(scale * mx, scale * my, scale * mz - xi);
  const double n = out.norm();
  if (!(n > 0.0) || !std::isfinite(n)) return false;

  *ray = out / n;
  return ray->allFinite();
}
```

---

## 9. 虚拟 DS 参数选择

### 9.1 推荐默认值

首版建议：

```text
resolution: 1280 x 1280
cx = (W - 1) / 2
cy = (H - 1) / 2
mode = ucm_like
xi = clamp(raw_offset_xi, -0.95, 0.95)
alpha = 0.001
fx = fy = binary_search_focal_without_black_border()
```

如果 raw offset `xi` 不稳定或超出 Basalt DS 推荐范围，使用 safe default：

```text
xi = 0.0
alpha = 0.5
fx = fy = binary_search_focal_without_black_border()
```

### 9.2 二分搜索 focal

实现：

```cpp
bool isVirtualCameraValid(
    const DoubleSphereParams& ds,
    const OffsetV3LensParams& raw,
    const Eigen::Matrix3d& R_raw_virtual,
    const cv::Mat& raw_valid_mask,
    const FocalSearchConfig& cfg) {
  std::vector<Eigen::Vector2d> samples = makeBoundaryAndGridSamples(
      ds.width, ds.height,
      cfg.boundary_samples_per_edge,
      cfg.grid_samples_x,
      cfg.grid_samples_y);

  int valid_count = 0;
  for (const auto& uv_v : samples) {
    Eigen::Vector3d ray_v;
    if (!unprojectDoubleSphere(ds, uv_v, &ray_v)) continue;

    const Eigen::Vector3d ray_raw = R_raw_virtual * ray_v;

    Eigen::Vector2d uv_raw;
    if (!projectOffsetV3(raw, ray_raw, &uv_raw)) continue;

    if (!isInsideRawImage(uv_raw, raw.width, raw.height, cfg.valid_margin_px)) continue;

    if (!raw_valid_mask.empty()) {
      const int x = static_cast<int>(std::round(uv_raw.x()));
      const int y = static_cast<int>(std::round(uv_raw.y()));
      if (raw_valid_mask.at<uint8_t>(y, x) == 0) continue;
    }

    valid_count++;
  }

  const double frac = static_cast<double>(valid_count) / samples.size();
  return frac >= cfg.min_valid_fraction;
}
```

搜索逻辑：

```cpp
DoubleSphereParams chooseDsFocal(
    DoubleSphereParams ds,
    const OffsetV3LensParams& raw,
    const Eigen::Matrix3d& R_raw_virtual,
    const cv::Mat& raw_valid_mask,
    const FocalSearchConfig& cfg) {
  double lo = cfg.min_f;
  double hi = cfg.max_f;

  // f 越大，FOV 越小，越容易全有效。
  for (int iter = 0; iter < 40; ++iter) {
    const double mid = 0.5 * (lo + hi);
    ds.fx = mid;
    ds.fy = mid;
    if (isVirtualCameraValid(ds, raw, R_raw_virtual, raw_valid_mask, cfg)) {
      hi = mid;
    } else {
      lo = mid;
    }
  }

  ds.fx = hi * cfg.safety_scale;
  ds.fy = hi * cfg.safety_scale;
  return ds;
}
```

验收要求：

```text
1. map 内部 invalid pixel fraction < 0.1%。
2. remapped image 四边和四角不出现大面积黑边。
3. cam0/cam1 分别独立搜索 focal；不要强行共用 focal，除非两路 offset 完全对称且实测一致。
```

---

## 10. remap map 生成

文件：`src/remap_builder.cpp`

```cpp
struct RemapMaps {
  cv::Mat map_x;      // CV_32FC1, size = virtual H x W
  cv::Mat map_y;      // CV_32FC1, size = virtual H x W
  cv::Mat valid_mask; // CV_8UC1, 255 valid, 0 invalid
};

RemapMaps buildOffsetToDsRemap(
    const OffsetV3LensParams& raw,
    const DoubleSphereParams& ds,
    const Eigen::Matrix3d& R_raw_virtual,
    const cv::Mat& raw_valid_mask,
    int valid_margin_px) {
  RemapMaps maps;
  maps.map_x = cv::Mat(ds.height, ds.width, CV_32FC1, cv::Scalar(-1));
  maps.map_y = cv::Mat(ds.height, ds.width, CV_32FC1, cv::Scalar(-1));
  maps.valid_mask = cv::Mat(ds.height, ds.width, CV_8UC1, cv::Scalar(0));

  for (int y = 0; y < ds.height; ++y) {
    for (int x = 0; x < ds.width; ++x) {
      const Eigen::Vector2d uv_v(static_cast<double>(x), static_cast<double>(y));

      Eigen::Vector3d ray_v;
      if (!unprojectDoubleSphere(ds, uv_v, &ray_v)) continue;

      const Eigen::Vector3d ray_raw = R_raw_virtual * ray_v;

      Eigen::Vector2d uv_raw;
      if (!projectOffsetV3(raw, ray_raw, &uv_raw)) continue;

      if (!isInsideRawImage(uv_raw, raw.width, raw.height, valid_margin_px)) continue;

      if (!raw_valid_mask.empty()) {
        const int xr = static_cast<int>(std::round(uv_raw.x()));
        const int yr = static_cast<int>(std::round(uv_raw.y()));
        if (raw_valid_mask.at<uint8_t>(yr, xr) == 0) continue;
      }

      maps.map_x.at<float>(y, x) = static_cast<float>(uv_raw.x());
      maps.map_y.at<float>(y, x) = static_cast<float>(uv_raw.y());
      maps.valid_mask.at<uint8_t>(y, x) = 255;
    }
  }

  return maps;
}
```

写 map：

```cpp
void writeRemapMaps(const std::string& path, const RemapMaps& maps) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  fs << "map_x" << maps.map_x;
  fs << "map_y" << maps.map_y;
  fs << "valid_mask" << maps.valid_mask;
}
```

读 map：

```cpp
RemapMaps readRemapMaps(const std::string& path) {
  RemapMaps maps;
  cv::FileStorage fs(path, cv::FileStorage::READ);
  fs["map_x"] >> maps.map_x;
  fs["map_y"] >> maps.map_y;
  fs["valid_mask"] >> maps.valid_mask;
  return maps;
}
```

---

## 11. raw valid mask 生成

为了规避原图周边黑边，不只依赖几何投影，还要从图像估计 raw valid mask。

实现：

```cpp
cv::Mat buildRawValidMaskFromImage(
    const cv::Mat& raw,
    int threshold_value,
    int erode_px,
    bool keep_largest_component) {
  cv::Mat gray;
  if (raw.channels() == 3) {
    cv::cvtColor(raw, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = raw;
  }

  cv::Mat mask;
  cv::threshold(gray, mask, threshold_value, 255, cv::THRESH_BINARY);

  if (keep_largest_component) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat largest = cv::Mat::zeros(mask.size(), CV_8UC1);
    if (!contours.empty()) {
      auto it = std::max_element(contours.begin(), contours.end(),
          [](const auto& a, const auto& b) {
            return cv::contourArea(a) < cv::contourArea(b);
          });
      cv::drawContours(largest, std::vector<std::vector<cv::Point>>{*it}, 0, 255, cv::FILLED);
    }
    mask = largest;
  }

  if (erode_px > 0) {
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(2*erode_px + 1, 2*erode_px + 1));
    cv::erode(mask, mask, kernel);
  }

  return mask;
}
```

建议：

```text
threshold = 5
ereode_px = 8 或 12
keep_largest_component = true
```

对于低照度场景，单帧 threshold 可能误杀真实暗区域；可以从多帧取 union / median mask，或直接使用几何鱼眼圆 mask。

---

## 12. remap 应用

文件：`apps/remap_x3_sequence.cpp`

```cpp
cv::Mat remapFrame(
    const cv::Mat& raw,
    const RemapMaps& maps,
    int interpolation,
    double border_value) {
  cv::Mat out;
  cv::remap(
      raw,
      out,
      maps.map_x,
      maps.map_y,
      interpolation,
      cv::BORDER_CONSTANT,
      cv::Scalar(border_value));

  // 强制 invalid 像素为 0，避免插值边界污染。
  out.setTo(cv::Scalar(border_value), maps.valid_mask == 0);
  return out;
}
```

命令行：

```bash
./remap_x3_sequence \
  --config tools/insta360_x3_remap/configs/x3_ds_remap.yaml \
  --cam0 /data/x3/raw/cam0 \
  --cam1 /data/x3/raw/cam1 \
  --out /data/x3/remapped_ds
```

输出结构：

```text
/data/x3/remapped_ds/
  cam0/000000.png
  cam0/000001.png
  ...
  cam1/000000.png
  cam1/000001.png
  ...
  x3_ds_calib.json
  remap_maps/
    cam0_ds_map.yml.gz
    cam1_ds_map.yml.gz
    cam0_raw_valid_mask.png
    cam1_raw_valid_mask.png
    cam0_virtual_valid_mask.png
    cam1_virtual_valid_mask.png
  debug/
    cam0_remap_preview.png
    cam1_remap_preview.png
    cam0_map_visualization.png
    cam1_map_visualization.png
```

---

## 13. Basalt calibration 生成

Basalt 示例 calibration JSON 使用如下结构：

```json
{
  "value0": {
    "T_imu_cam": [
      {"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
      {"px": 0, "py": 0, "pz": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1}
    ],
    "intrinsics": [
      {
        "camera_type": "ds",
        "intrinsics": {
          "fx": 640.0,
          "fy": 640.0,
          "cx": 639.5,
          "cy": 639.5,
          "xi": 0.0,
          "alpha": 0.5
        }
      },
      {
        "camera_type": "ds",
        "intrinsics": {
          "fx": 640.0,
          "fy": 640.0,
          "cx": 639.5,
          "cy": 639.5,
          "xi": 0.0,
          "alpha": 0.5
        }
      }
    ],
    "resolution": [[1280, 1280], [1280, 1280]],
    "cam_time_offset_ns": 0
  }
}
```

实现 `basalt_calib_writer.cpp`：

```cpp
void writeBasaltDsCalibration(
    const std::string& template_json,
    const std::string& output_json,
    const DoubleSphereParams& ds0,
    const DoubleSphereParams& ds1,
    const PoseJson& T_imu_cam0,
    const PoseJson& T_imu_cam1,
    int64_t cam_time_offset_ns) {
  // 1. 读取 template_json，如果为空则创建最小 JSON。
  // 2. 替换 value0.intrinsics[0/1].camera_type = "ds"。
  // 3. 写入 ds0/ds1 intrinsics。
  // 4. 写入 resolution。
  // 5. 写入 T_imu_cam。
  // 6. 写入 cam_time_offset_ns。
}
```

外参处理：

```text
1. remap 是共光心重投影，不改变相机中心。
2. 如果 R_raw_virtual = I：
   T_imu_cam_virtual = T_imu_cam_raw
3. 如果 R_raw_virtual 非 identity：
   R_imu_cam_virtual = R_imu_cam_raw * R_raw_virtual
   t_imu_cam_virtual = t_imu_cam_raw
4. 不要因为 remap 引入虚拟平移。
```

---

## 14. 时间戳与数据格式

remap 不改变帧时间戳。处理 X3 数据时：

```text
1. 保留原始图像曝光中点时间戳。
2. 如果使用 X3 内部 IMU，与图像帧共享相机系统时间，cam_time_offset_ns 初始设 0。
3. 如果使用外部 IMU，再单独估计 camera-IMU time offset。
4. remap 后图像文件名/metadata 应继续使用原始帧 timestamp。
```

建议输出一个 Basalt-friendly association file：

```text
timestamp_ns cam0_path cam1_path
123456789000 /data/x3/remapped_ds/cam0/000000.png /data/x3/remapped_ds/cam1/000000.png
123456822333 /data/x3/remapped_ds/cam0/000001.png /data/x3/remapped_ds/cam1/000001.png
```

---

## 15. 测试与验收标准

### 15.1 单元测试：offset projection 基本合法性

文件：`tests/test_offset_v3_projection.cpp`

测试：

```text
1. 中心 ray roughly projects near cx/cy。
2. 多个前向 ray project 后坐标 finite。
3. 对边缘 ray project 不 crash。
4. denominator 接近 0 时返回 false。
```

### 15.2 单元测试：DS unprojection

文件：`tests/test_ds_projection.cpp`

测试：

```text
1. 中心像素 unproject 得到接近 z 正方向 ray。
2. 四角像素 unproject finite。
3. alpha > 0.5 且超出有效半径时返回 false。
```

### 15.3 remap validity 测试

文件：`tests/test_remap_map_validity.cpp`

验收：

```text
valid_fraction >= 0.999
map_x/map_y finite on valid pixels
valid pixels all inside raw bounds with margin
invalid holes inside image < 0.1%
```

### 15.4 视觉 debug 输出

`inspect_x3_remap` 输出：

```text
1. raw image with projected virtual image boundary overlay
2. virtual remapped image
3. virtual valid mask
4. heatmap of raw sampling coordinate density
5. text report:
   - raw intrinsics after crop/scale
   - ds intrinsics
   - virtual diagonal/horizontal/vertical FOV
   - valid_fraction
   - chosen focal
```

报告示例：

```text
cam0:
  raw_size: 2880x2880
  raw_fx_fy_cx_cy: ...
  raw_xi: ...
  virtual_ds: fx=..., fy=..., cx=639.5, cy=639.5, xi=..., alpha=0.001
  virtual_fov_h_deg: ...
  virtual_fov_v_deg: ...
  virtual_fov_diag_deg: ...
  valid_fraction: 0.9998

cam1:
  ...
```

---

## 16. 推荐命令流

### 16.1 生成 remap map 与 calibration

```bash
./build_x3_ds_remap \
  --config /data/x3/x3_ds_remap.yaml \
  --raw-cam0-preview /data/x3/raw/cam0/000000.png \
  --raw-cam1-preview /data/x3/raw/cam1/000000.png \
  --output-dir /data/x3/remapped_ds
```

预期输出：

```text
/data/x3/remapped_ds/remap_maps/cam0_ds_map.yml.gz
/data/x3/remapped_ds/remap_maps/cam1_ds_map.yml.gz
/data/x3/remapped_ds/x3_ds_calib.json
/data/x3/remapped_ds/debug/*.png
```

### 16.2 remap 全序列

```bash
./remap_x3_sequence \
  --config /data/x3/x3_ds_remap.yaml \
  --maps-dir /data/x3/remapped_ds/remap_maps \
  --cam0-pattern '/data/x3/raw/cam0/%06d.png' \
  --cam1-pattern '/data/x3/raw/cam1/%06d.png' \
  --first-index 0 \
  --last-index 9999 \
  --out-dir /data/x3/remapped_ds
```

### 16.3 跑 Basalt

保持 Basalt 原命令，只替换：

```text
1. image path -> remapped_ds/cam0, remapped_ds/cam1
2. calibration -> x3_ds_calib.json
3. timestamp -> 原始 X3 图像曝光中点 timestamp
```

---

## 17. Basalt 侧改动最小化方案

第一版不需要改：

```text
include/basalt/camera/generic_camera.hpp
include/basalt/camera/double_sphere_camera.hpp
VIO residual
tracking frontend
```

只需要：

```text
1. 确保 calibration JSON 写成 camera_type = "ds"。
2. 确保 dataset loader 读取 remapped images。
3. 确保 resolution 写成 virtual DS resolution。
4. 确保 T_imu_cam 与虚拟相机坐标一致。
```

如果 Basalt 的 dataset loader 对图像尺寸或路径有硬编码，新增一个 dataset converter，而不是改 VIO 核心。

---

## 18. 风险与注意事项

### 18.1 remap 会改变图像噪声模型

`cv::remap` 的双线性插值会引入空间相关噪声和轻微模糊。对 VIO frontend 通常可接受。建议：

```text
1. Remap 输出分辨率不要太低；首版 1280x1280 或 1536x1536。
2. 不要过度裁剪 FOV。
3. 不要把 pinhole 作为正式目标模型。
```

### 18.2 不要把虚拟 DS 内参在线优化

第一版建议固定 Basalt intrinsics。原因：

```text
remap 后的图像已经严格对应你选择的虚拟模型；
在线优化 intrinsics 会把 IMU scale、外参误差和图像插值误差耦合在一起，反而影响初始化排查。
```

### 18.3 黑边检测不要误杀暗场景

如果第一帧很暗，threshold mask 会把有效区域误判为黑边。可改为：

```text
1. 从多帧做 OR mask；
2. 使用几何圆形 mask；
3. 暂时关闭 raw_valid_mask，仅用 raw bounds + focal search。
```

### 18.4 双鱼眼无 overlap 不受 remap 改变

remap 不会制造 overlap。Basalt 仍应把 cam0/cam1 当成无 overlap 多相机系统，共享 IMU 约束。初始化 scale 的本质仍依赖 IMU excitation、视觉跟踪质量、bias 初始化、外参精度。

---

## 19. Done Definition

Codex 完成后，必须满足：

```text
[ ] 可以从 YAML 显式读取 cam0/cam1 OffsetV3LensParams。
[ ] 可以解析标准 v3 offset string；解析失败时给出清晰错误，并提示使用 explicit_lenses。
[ ] 可以按 recording_geometry 转换 fx/fy/cx/cy。
[ ] 可以为 cam0/cam1 自动选择 virtual DS focal。
[ ] 可以生成 cam0/cam1 map_x/map_y/valid_mask。
[ ] 可以 remap 单帧和整段图像序列。
[ ] 可以输出 Basalt DS calibration JSON。
[ ] 提供 debug preview images。
[ ] 单元测试全部通过。
[ ] 用 remapped 数据跑 Basalt 时，Basalt 读取到的 camera_type 是 ds，resolution 是 virtual size。
```

---

## 20. 建议的首版参数

```yaml
virtual_ds:
  width: 1280
  height: 1280
  mode: "ucm_like"
  alpha_epsilon: 0.001
  focal_search:
    enabled: true
    min_f: 120.0
    max_f: 1800.0
    valid_margin_px: 12
    safety_scale: 1.02
    boundary_samples_per_edge: 160
    grid_samples_x: 80
    grid_samples_y: 80
    min_valid_fraction: 0.999

valid_mask:
  enabled: true
  threshold: 5
  erode_px: 8
  keep_largest_component: true

remap:
  interpolation: "linear"
  border_value: 0
```

如果 VIO 仍有初始化不稳，下一步排查顺序：

```text
1. 检查 remap debug：边缘是否有黑边/拉伸过度/大面积 invalid。
2. 检查 virtual DS FOV：是否因为 focal 太大导致 FOV 被裁得太窄。
3. 检查 X3 offset 分辨率转换：fx/fy/cx/cy 是否和实际单镜头 raw 图像一致。
4. 检查 T_imu_cam：remap 是否引入了 R_raw_virtual，外参是否同步更新。
5. 检查 timestamp：remap 后是否保留曝光中点时间戳。
6. 检查 IMU noise/bias 参数和初始运动激励。
```
