# Insta360 X3 Basalt 开发 Skill

## 适用场景

当后续开发、调试或运行命令涉及 Insta360 X3、`.insv`、`x3_jpeg`、`x3`、X3 offset、KB4 拟合、DoubleSphere/DS remap、双目 VIO 时，优先参考本 skill。

目标是让开发者先识别当前工程支持哪些 X3 输入组合，以及目前最核心、最常用的组合是什么，避免混用图像格式、相机模型和 VIO 参数。

## 当前工程中的 X3 入口

- 原始 `.insv` 在线读取：全功能构建中的 `--dataset-type x3`，默认 X3-only 构建已禁用。
- 已解码 JPEG 数据集读取：`--dataset-type x3_jpeg`，默认 X3-only 构建保留。
- `.insv` 到 JPEG 数据集导出工具：system-first 构建下的 `./system-relwithdebinfo/basalt_x3_export`。
- VIO 主程序：system-first 构建下的 `./system-relwithdebinfo/basalt_vio`。
- X3 JPEG 数据集会包含：
  - `cam0/data/*.jpg`, `cam0/data.csv`, `cam0/exposure.csv`
  - `cam1/data/*.jpg`, `cam1/data.csv`, `cam1/exposure.csv`
  - `imu0/data.csv`
  - `calibration.json`
  - `dataset.json`
  - `x3_v3_offset.txt`
  - `x3_v3_offset.json`

## 两种数据形式

### 1. `.insv` 原始文件

使用 `--dataset-type x3`。VIO 运行时直接从 `.insv` 读取视频帧和 metadata/IMU。默认 X3-only 构建不再编译这个路径；只有关闭 `BASALT_X3_ONLY` 的全功能构建保留它。

特点：

- 输入目录是原始 X3 `.insv` 文件目录。
- `--x3-cam-index` 只能选单个物理镜头 `0` 或 `1`。
- `--x3-resize-ratio` 在读取端生效，默认 `0.25`。
- 可选 `--x3-remap-model ds_remap` 进行在线 DS remap。
- 适合快速验证原始数据读取，但当前主工作流不是它。

### 2. 解码后的 JPEG 数据集

使用 `--dataset-type x3_jpeg`。这是当前最主要使用的数据形式。

特点：

- 先用 `basalt_x3_export` 从 `.insv` 生成 JPEG、IMU、曝光时间、offset 文件和 Basalt calibration。
- VIO 读取已经落盘的 JPEG 文件，稳定性和可复现性更好。
- `--x3-cam-index -1` 表示读取所有 `cam*/data.csv` 中存在的相机，当前双目 VIO 主流程使用这个选项。
- `--x3-cam-index 0` 或 `1` 表示只读取单个物理相机，并同步裁剪 calibration 为单目。

## 两种相机模型组合

### 组合 A：X3 offset 拟合成 Basalt KB4

这是当前核心组合。

数据流：

```text
.insv
  -> basalt_x3_export 解码并 resize 原始单镜头鱼眼图
  -> 用 X3 v3 offset 对 resize 后图像拟合 Basalt KB4 intrinsics
  -> 输出 resized raw fisheye JPEG + kb4 calibration.json
  -> basalt_vio --dataset-type x3_jpeg
```

关键点：

- `basalt_x3_export` 默认 `--x3-camera-model kb4`，不需要显式传入。
- 图像仍是 resize 后的原始鱼眼图，不是 DS remap 后的虚拟图。
- `calibration.json` 中 `camera_type` 为 `kb4`。
- VIO 命令不要加 `--x3-remap-model ds_remap`。
- 图像分辨率、KB4 内参、`calibration.json` 中 `resolution` 必须对应同一个 resize ratio。

当前主导出命令：

```bash
./system-relwithdebinfo/basalt_x3_export \
  --dataset-path /media/nio/HDD/Project/insta/data/raw/VID_20260704_16 \
  --output-path /media/nio/HDD/Project/insta/data/jpeg/VID_20260704_16_resize0_25 \
  --x3-cam-index all \
  --x3-resize-ratio 0.25 \
  --x3-time-reference exposure_center \
  --overwrite
```

当前主双目 VIO 命令：

```bash
./system-relwithdebinfo/basalt_vio \
  --show-gui true \
  --dataset-path /media/nio/HDD/Project/insta/data/jpeg/VID_20260704_16_resize0_25/ \
  --dataset-type x3_jpeg \
  --cam-calib /media/nio/HDD/Project/insta/data/jpeg/VID_20260704_16_resize0_25/calibration.json \
  --config-path ../data/x3_dual_no_overlap_vio_config.json \
  --x3-cam-index -1 \
  --save-trajectory tum
```

### 组合 B：X3 offset remap 成 Basalt DS

这是 DS 虚拟相机组合，用于把 X3 原始鱼眼通过 offset inverse remap 成 Basalt 原生 `ds` / DoubleSphere 模型。

数据流：

```text
.insv
  -> basalt_x3_export 解码并 resize 原始单镜头鱼眼图
  -> 输出 ds calibration.json + x3_v3_offset.txt
  -> basalt_vio --dataset-type x3_jpeg --x3-remap-model ds_remap
  -> 读取端按 calibration.json 的 DS intrinsics 在线 remap 图像
```

关键点：

- 导出时需要显式使用 `--x3-camera-model ds_remap`。
- `calibration.json` 中 `camera_type` 为 `ds`，intrinsics 为 `fx, fy, cx, cy, xi, alpha`。
- 如果 JPEG 仍是 export 写出的 resized raw fisheye 图，VIO 端必须加 `--x3-remap-model ds_remap`。
- `x3_jpeg` 的 DS remap 会读取 `x3_v3_offset.txt`，根据首帧图像尺寸把 offset 缩放到实际 JPEG 分辨率，再构建 `virtual DS pixel -> raw fisheye pixel` 的 inverse remap map。
- DS calibration 的相机数量必须和 VIO 选择的相机数量一致。双目用 `--x3-cam-index -1`，单目用 `0` 或 `1`。

示例命令骨架：

```bash
./system-relwithdebinfo/basalt_x3_export \
  --dataset-path <raw_insv_dir> \
  --output-path <jpeg_ds_dir> \
  --x3-cam-index all \
  --x3-resize-ratio 0.25 \
  --x3-time-reference exposure_center \
  --x3-camera-model ds_remap \
  --overwrite

./system-relwithdebinfo/basalt_vio \
  --show-gui true \
  --dataset-path <jpeg_ds_dir>/ \
  --dataset-type x3_jpeg \
  --cam-calib <jpeg_ds_dir>/calibration.json \
  --config-path ../data/x3_dual_no_overlap_vio_config.json \
  --x3-cam-index -1 \
  --x3-remap-model ds_remap \
  --save-trajectory tum
```

## 当前最核心组合

默认优先使用：

```text
x3_jpeg + 双目 cam0/cam1 + resized raw fisheye JPEG + kb4 calibration.json
```

也就是：

- 数据集由 `basalt_x3_export` 从 `.insv` 离线生成；默认构建只支持这个离线 JPEG 工作流。
- `--x3-resize-ratio 0.25`。
- `--x3-time-reference exposure_center`。
- `basalt_x3_export` 使用默认 `--x3-camera-model kb4`。
- `basalt_vio` 使用 `--dataset-type x3_jpeg`。
- 双目使用 `--x3-cam-index -1`。
- config 使用 `../data/x3_dual_no_overlap_vio_config.json`。
- 轨迹保存使用 `--save-trajectory tum`。

## VIO / GT 时间对齐与轨迹精度评测

VIO 轨迹评测分成两个阶段，避免每次调评测参数都重新搜索 time offset。

### 1. 角速度对齐时间戳

使用 `scripts/align_vio_gt_angular_velocity.py`。这个脚本只负责用 VIO 和 GT pose 的角速度幅值相关性估计时间偏移，并输出对齐结果，不再执行轨迹精度评测。

示例：

```bash
python3 scripts/align_vio_gt_angular_velocity.py \
  --trajectory <basalt_result>/trajectory.txt \
  --gt <dataset>/gt \
  --output-dir <basalt_result>/angular_velocity_alignment
```

关键输出：

- `alignment_summary.json`：后续轨迹评测必须读取这个文件。
- `absolute_offset_s`：真实映射使用 `t_gt_epoch_s = t_vio_s + absolute_offset_s`。
- `offset_s`：相对首帧时间对齐后的 offset，便于人工理解，通常是几十秒量级。
- `aligned_angular_velocity.csv`、`angular_velocity_alignment.svg`：检查角速度对齐效果。
- `correlation_vs_offset.csv`、`correlation_vs_offset.svg`：检查 offset 周期性和峰值是否唯一。

注意：如果角速度有明显周期性，不能只看最大 correlation；需要结合 overlap 时间范围、轨迹结束时间差、以及后续轨迹评测 sanity check 判断是否错一个周期。

### 2. 读取对齐结果做轨迹评测

使用 `scripts/evaluate_aligned_vio_gt_trajectory.py`。这个脚本读取 `alignment_summary.json` 中的 `absolute_offset_s`、`trajectory_path`、GT mcap path 和 topic，直接做轨迹评测，不重新搜索 time offset。

示例：

```bash
python3 scripts/evaluate_aligned_vio_gt_trajectory.py \
  --alignment-summary <basalt_result>/angular_velocity_alignment/alignment_summary.json
```

默认输出到 `alignment_summary.json` 所在目录，并把 `trajectory_evaluation` 和 `outputs.trajectory_eval_summary` 写回 summary。需要临时实验不同评测参数时，可以传 `--output-dir /tmp/<name>`，避免覆盖正式结果。

评测流程参考 `compare_standard_pose.cpp` 和 evo：

- 按 `absolute_offset_s` 将 VIO pose 时间映射到 GT epoch 时间。
- 对 GT pose 按 VIO 时间插值配对。
- 按 VIO 累计距离跳过 `--eval-skip-distance-m`，默认 `0.0m`。
- 用跳过后的前 `--align-distance-m` 米轨迹做 SE3 Umeyama 世界系对齐，默认 `5.0m`。
- 默认开启 `--align-attitude`，估计右侧 body frame 固定旋转差。
- 默认开启 hand-eye，相对位姿方式估计右侧平移，不用绝对位置残差吸收漂移。
- 输出 SE3 主指标、Sim3 尺度诊断、hand-eye 对齐指标和 TUM 文件。

常用评测参数：

- `--no-estimate-hand-eye`：关闭 hand-eye，查看纯 SE3 + attitude 对齐结果。
- `--eval-skip-distance-m <m>`：跳过 VIO 开头初始化不准的距离段。
- `--align-distance-m <m>`：用多少初始轨迹距离做世界系 SE3 对齐。
- `--rpe-distance-segments-m 0.1,1,5,10,20,50`：按距离段输出 RPE，默认如此。
- `--hand-eye-motion-step-s 1.0`：构造相对位姿 hand-eye pair 的时间间隔。
- `--hand-eye-min-rotation-deg 1.0`：过滤旋转激励过小的 hand-eye pair。
- `--hand-eye-max-translation-m 0.20`：超过该平移量则 hand-eye 标记 invalid。

hand-eye 默认开启，并在 `trajectory_eval_summary.json` 的 `hand_eye_alignment.quality` 中输出快速诊断：

- `status`: `ok` / `warning` / `invalid`。
- `warnings` 和 `invalid_reasons`：快速定位是否退化、超阈值或指标变差。
- `quick_checks`: 平移 norm、rank、condition number、translation residual、rotation residual、used/candidate pair count。
- `ate_translation_rmse_delta_m`、`rpe_time_translation_rmse_delta_m`、`rpe_distance_translation_rmse_delta_m`：hand-eye 前后指标变化。

判断 hand-eye 是否正常时，重点看：

- `hand_eye_alignment.valid == true` 且 `quality.status == ok`。
- `translation_norm_m` 在夹具/相机相对安装尺寸的合理范围内。
- `linear_rank == 3`，`linear_condition_number` 不大，used pair ratio 足够高。
- hand-eye 后 1m/5m RPE translation RMSE 应下降；如果 1m 和 5m RPE 原本都在类似量级，hand-eye 后同步下降，通常说明原误差主要是固定杆臂/坐标系系统误差。
- 如果 hand-eye 后 ATE/RPE 变差，或者 quality 有 warning/invalid，应优先检查时间 offset、frame 约定、`--align-attitude`、motion excitation 和 GT pose frame。

常见输出文件：

- `trajectory_eval_summary.json`：轨迹评测主结果。
- `trajectory_eval_samples.csv`：逐帧 GT/VIO/SE3/Sim3/hand-eye 对齐样本和误差。
- `aligned_gt.tum`、`aligned_vio.tum`、`hand_eye_aligned_vio.tum`：可用 evo 复核。
- `trajectory_ate.svg`、`trajectory_ate_rotation.svg`、`trajectory_xy.svg`：可视化检查。

## X3 双目 no-overlap VIO 初始化

当前 `../data/x3_dual_no_overlap_vio_config.json` 使用 buffered init：

- `config.vio_init_mode` 为 `buffered`，VIO 后端会先缓存 2-5 秒 optical-flow/IMU 数据，再通过质量门控启动。
- no-overlap 双相机不再默认固定 cam0：`config.vio_no_overlap_reference_cam=-1` 表示自动评估 active cameras。
- X3 双目配置默认开启 `config.vio_no_overlap_lock_selected_cam_after_init=true`：初始化阶段分别评估每路相机的 visual+metric hypothesis，选择 score 更好的主相机进入后端；未选中的 secondary camera 暂不参与后端约束，避免 no-overlap 双相机在没有共享 landmarks 时拉坏 metric scale。默认同时保持 `config.vio_no_overlap_reenable_secondary_after_start_frame=false`；需要验证 secondary camera 是否重新压缩 scale 时，才临时打开该实验开关，并配合 `config.vio_no_overlap_secondary_start_frame` 指定重新启用帧号。
- Milestone B 后，X3 配置启动前会形成 6-15 个初始化 keyframe，并记录每路相机的 long tracks、median parallax、median track length、quality score 和 active 状态。
- Milestone C/D 当前实现是 per-camera visual chain + 线性 inertial alignment：每个候选相机独立生成 arbitrary-scale body pose chain 和 init landmark candidates，再用 IMU preintegration 求 metric scale、gravity、velocities 和 gyro bias；当前仍不是 full visual-only BA 或 inertial-only MAP。
- Revised Milestone D 后，metric initializer 成功会回填最近 `vio_max_kfs` 个初始化 keyframes 为后端 full states，并用最早回填 state 作为 marginalization prior anchor。
- Milestone E 当前已实现 init-window landmark injection 路径：candidate 只允许选择已回填且 host/order 兼容的 keyframe，注入前会做 metric depth、观测数和 host guard。X3 no-overlap 配置默认 `config.vio_init_landmark_injection=true`；完整 X3 数据验证中可注入初始化 landmarks，且不再触发 host keyframe / marginalization order 断言。
- 重点查看的初始化 stats/log 包括 `vio_init_window_s`、`vio_init_keyframes`、`vio_init_active_cams`、`vio_init_reference_cam`、`vio_init_camera_score_cam0/1`、`vio_init_camera_active_cam0/1`、`vio_init_median_parallax_px_cam0/1`、`vio_init_median_track_length_cam0/1`、`vio_init_visual_landmarks`、`vio_init_visual_positive_depth_ratio`、`vio_init_visual_reproj_rmse_px`、`vio_init_selected_cam`、`vio_init_metric_scale_cam0/1`、`vio_init_hypothesis_score_cam0/1`、`vio_init_metric_scale`、`vio_init_metric_gravity_norm`、`vio_init_metric_residual`、`vio_init_metric_condition`、`vio_init_backend_active_cam0/1`、`backend_active_cam0/1`、`backend_active_cams`、`vio_init_backend_keyframes`、`vio_init_landmark_candidates`、`vio_init_landmarks_skipped_bad_depth`、`vio_init_landmarks_skipped_host_not_backfilled`、`vio_init_landmarks_skipped_low_obs`、`vio_init_landmarks_injected`。


## 开发注意事项

- 不要把 KB4 calibration 和 DS-remapped 图像混用。
- 不要把 DS calibration 直接用于未开启 `--x3-remap-model ds_remap` 的 resized raw fisheye JPEG。
- 修改时间戳逻辑时，明确使用 `exposure_center` 还是 `frame_pts`；当前主流程使用 `exposure_center`。
- 修改 resize 或 remap 逻辑时，必须同步检查 `calibration.json` 的 `resolution`、图像实际尺寸、offset 缩放后的 `fx/fy/cx/cy`。
- 修改双目外参时，保留 X3 v3 offset 到 Basalt `T_imu_cam` 的方向约定：Basalt 中 `T_imu_cam` 表示 camera coordinates 到 IMU frame；`x3_export` 和 `basalt_vio` 会打印 `R_imu_body`、每路 `T_imu_cam`、`T_cam0_cam1`、`T_cam1_cam0` 与 `cam0_anchor_as_imu_origin`，用于区分 cam-cam 外参错误、cam-IMU lever arm 缺失和 secondary 约束导致的 scale 压缩。
- `x3_jpeg` 双目会只保留所有选中相机共同存在的 image timestamps。
- X3 内部 IMU 时间戳来自 metadata/JPEG 导出结果；VIO 会根据数据集 IMU timestamp 估计并覆盖 calibration 中的 `imu_update_rate`。
- 编译开发默认使用 system-first X3-only preset：`cmake --preset relwithdebinfo && cmake --build --preset relwithdebinfo -j9`。当前 Docker 镜像已把 OpenCV 4.12.0、TBB、Pangolin、Eigen、fmt、CLI11、magic-enum、nlohmann-json、opengv、GTest、basalt-headers 等依赖安装到系统前缀，不需要 vcpkg toolchain。
- 默认构建关闭非核心工具、其他数据集适配、RealSense、全量测试和 double 模板实例化；只有需要兼容旧功能或复现 vcpkg 依赖环境时，再使用 `vcpkg-x3-relwithdebinfo` / `vcpkg-full-relwithdebinfo` 或显式关闭 `BASALT_X3_ONLY`。
- 不要沿用默认 `-j4`；本工程核心优化模板编译仍然较重，`-j4` 会明显拖慢迭代。

## 相关源码位置

- `src/x3_export.cpp`：`.insv` 到 `x3_jpeg` 数据集导出、KB4 拟合、DS calibration 生成、IMU/曝光/manifest 写出。
- `src/io/dataset_io_x3.cpp`：`x3` 和 `x3_jpeg` dataset reader，JPEG timestamp 对齐、IMU 读取、在线 DS remap。
- `include/basalt/io/dataset_io_x3.h`：X3 dataset options。
- `include/basalt/io/x3_offset_remap.h` 和 `src/io/x3_offset_remap.cpp`：X3 v3 offset 解析、projection、DS unprojection、remap map 构建。
- `src/vio.cpp`：`basalt_vio` 中 X3 CLI 参数解析和 dataset options 转发。
- `scripts/fit_x3_v3_to_kb4.py`：独立 KB4 拟合脚本，可作为标定/拟合逻辑参考。
- `test/src/test_x3_offset_remap.cpp`：X3 offset 与 DS remap 相关单元测试。
- `x3_offset_to_basalt_ds_remap_codex_plan.md`：早期 DS remap 设计方案和数学背景。
