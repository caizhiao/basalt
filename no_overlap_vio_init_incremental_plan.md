# Basalt No-Overlap Stereo VIO 初始化渐进式改造方案

本文档只规划 `sota_no_overlap_stereo_vio_initialization_flow.md` 中的初始化算法如何逐步落到当前 Basalt 工程。  
不覆盖 remap、内外参、时间同步等已由当前工程解决的问题。

## 1. 当前 Basalt 初始化与 SOTA 方案的差异

### 当前 Basalt 流程

当前真实数据运行路径中，`src/vio.cpp` 创建 VIO 后直接调用：

```cpp
vio->initialize(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
```

随后 `SqrtKeypointVioEstimator::initialize(bg, ba)` 在第一次收到视觉帧时：

1. 从首帧前 IMU 数据中取当前样本，或使用 `vio_init_imu_avg_window_s` 指定的短窗口均值。
2. 用 `Eigen::Quaternion::FromTwoVectors(accel_init, Vec3::UnitZ())` 初始化姿态。
3. 将初始速度设为零。
4. 使用传入的 `bg/ba`，真实数据路径通常是零。
5. 立即 `initialized = true`，开始正常滑窗 VIO。

当前 no-overlap 已有的工程适配：

- `FrameToFrameOpticalFlow` 在 `optical_flow_rig_mode == "no_overlap_multicam"` 时，每个相机独立加点和跟踪，不做传统 stereo epipolar 过滤。
- `SqrtKeypointVioEstimator::measure()` 中，landmark host 已经从所属相机 track 选择，不再固定 cam0。
- `data/x3_dual_no_overlap_vio_config.json` 使用 `frame_to_frame` + `no_overlap_multicam`，并通过 `vio_no_overlap_secondary_start_frame` 延迟启用第二相机。

这些改动让前端更接近 no-overlap multi-camera rig，但初始化本身仍是“首帧 IMU 姿态 + 立即滑窗优化”，没有独立初始化器。

### SOTA 文档建议流程

`sota_no_overlap_stereo_vio_initialization_flow.md` 建议的主线是：

```text
多相机 visual-only rig SfM / BA
  -> gyro bias 初始化
  -> IMU preintegration 重算
  -> scale / gravity / velocity / acc bias 线性对齐
  -> gravity tangent refinement
  -> MAP inertial-only refinement
  -> apply scale + full visual-inertial BA
  -> 进入 Basalt 滑窗 VIO
  -> 前 5-10 秒持续 scale/gravity consistency monitor
```

核心区别：

- 当前 Basalt 没有初始化前的 visual-only SfM/BA。
- 当前 Basalt 没有先估 gyro bias。
- 当前 Basalt 没有显式求解 monocular/no-overlap 场景下的 scale。
- 当前 Basalt 没有初始化质量门控，低激励或视觉退化时仍会启动。
- 当前 Basalt 没有 inertial-only MAP refinement。
- 当前 Basalt 没有初始化后的 early scale/gravity consistency monitor。

## 2. 对 SOTA 方案合理性的判断

该方案对 X3 双鱼眼 no-overlap 是合理的。

原因：

- no-overlap 双目没有同步视差，不能像 overlap stereo 那样在单帧内得到可靠 metric depth。
- X3 两个鱼眼虽然有固定 rig baseline，但没有同一 landmark 的同步双目观测，且 baseline 小、手腕运动强动态，因此 baseline 只能作为弱约束或一致性检查，不应作为主 scale 来源。
- 初始化精度的关键是 visual trajectory 质量、IMU excitation、gyro bias、gravity、accelerometer bias 和 scale 的耦合处理。
- 当前 Basalt 滑窗后端适合实时优化，但需要更可靠的初始 `T_w_i / v_w_i / bg / ba / gravity / scaled landmarks`。

最值得优先引入当前 Basalt 的部分：

1. 初始化缓冲和质量门控。
2. static/dynamic 双路径 bootstrap。
3. gyro bias 先估。
4. scale/gravity/velocity 线性 inertial alignment。
5. 初始化失败时继续收集数据，而不是硬启动。
6. 启动后前 5-10 秒监控 scale、gravity、bias 一致性。

第一版不建议做：

- 在线估计 intrinsics。
- 初始化阶段大自由度优化 camera-camera 或 camera-IMU extrinsic。
- 初始化阶段估计 time offset。
- 依赖 learned depth prior。
- 依赖跨相机重识别。
- 把 no-overlap rig baseline 当成主 scale 来源。

## 3. 总体改造策略

采用渐进式改造，而不是一次性重写初始化系统。

目标顺序：

1. 先让系统“不要在明显不可靠时初始化”。
2. 再让系统“静止启动时有更好的 gravity/bias 初值”。
3. 再让系统“动态启动时能通过 visual trajectory + IMU alignment 求 scale/gravity/velocity”。
4. 最后再接近文档中的完整 SOTA initializer。

保持以下工程边界：

- 不改变 dataset、calibration、topic、图像 remap、相机模型格式。
- 默认配置保持当前行为，避免影响 Euroc/TUMVI/已有流程。
- X3 no-overlap 配置逐步启用新 initializer。
- 尽量复用现有 `VioEstimatorBase::initialize(t, T_w_i, vel_w_i, bg, ba)` 接口启动滑窗。
- 新初始化逻辑先作为前置模块，不直接大改 `SqrtKeypointVioEstimator` 主优化循环。

## 4. 阶段 0：固化现状和诊断指标

目的：在动算法前先让现状可观测，避免后续无法判断改动收益。

### 主要工作

- 梳理当前初始化路径和 no-overlap 配置。
- 给 X3 no-overlap 运行增加初始化相关日志和统计：
  - 首帧 IMU 初始化窗口样本数。
  - `accel_init`、`gyro_mean`、初始 `T_w_i`。
  - per-camera raw / active / connected / unconnected tracks。
  - per-camera landmark host 数量。
  - keyframe 创建频率。
  - landmark triangulation 成功数。
  - 前 5-10 秒 `bg/ba/vel` 变化量。
- 保留当前 `immediate` 初始化模式作为 baseline。

### 代码位置

- `src/vi_estimator/sqrt_keypoint_vio.cpp`
- `include/basalt/utils/vio_config.h`
- `src/utils/vio_config.cpp`
- `data/x3_dual_no_overlap_vio_config.json`

### 验收标准

- 默认行为不变。
- X3 no-overlap 日志能判断是视觉 track 不足、三角化不足、IMU 激励不足，还是 bias/gravity 初始化问题。
- `test_vio` 和当前 VIO 构建通过。

## 5. 阶段 1：初始化缓冲与质量门控

目的：先解决“低质量也强行启动”的问题。

### 新增概念

新增初始化状态机，第一版可以嵌在 `SqrtKeypointVioEstimator` 内部，后续再拆到独立 `vio_init/` 模块。

```text
UninitializedCollecting
  -> InitAttempt
  -> BootstrapAccepted
  -> NormalVio
  -> CollectingMore / FailedRetry
```

### 主要工作

- 新增配置：
  - `vio_init_mode`: `immediate | buffered`
  - `vio_init_min_window_s`
  - `vio_init_max_window_s`
  - `vio_init_min_frames`
  - `vio_init_min_tracks_total`
  - `vio_init_min_tracks_per_cam`
  - `vio_init_min_track_length`
  - `vio_init_min_parallax_px`
  - `vio_init_min_imu_samples`
- 当 `vio_init_mode == immediate` 时保持当前逻辑。
- 当 `vio_init_mode == buffered` 时：
  - VIO 后端先不正式初始化。
  - optical flow 正常运行。
  - 缓存一段 `OpticalFlowResult` 和 IMU。
  - 统计每个相机 track 数、track length、粗 parallax。
  - 质量不足时继续收集，不创建 VIO state。
- no-overlap 下允许单路相机临时退化：
  - 如果 cam0 好、cam1 差，可先用 cam0 参与初始化，cam1 暂时低权重或延迟启用。
  - 如果 cam1 好、cam0 差，同理。
  - 如果两路都差，继续收集。

### 不做的事

- 不做 visual SfM。
- 不求 scale。
- 不改 BA 后端。

### 验收标准

- 在低 feature、低 parallax、IMU 样本不足时不会进入正式 VIO。
- 在正常 X3 片段中能够延迟 2-5 秒后启动。
- 现有 `immediate` 模式完全兼容。

## 6. 阶段 2：Static IMU Bootstrap

目的：当启动阶段存在静止段时，可靠初始化 gravity、gyro bias 和粗 accel bias。

### 新增配置

- `vio_init_static_window_s`
- `vio_init_static_min_samples`
- `vio_init_static_gyro_std_thresh`
- `vio_init_static_accel_std_thresh`
- `vio_init_static_accel_norm_tolerance`
- `vio_init_max_bg_norm`
- `vio_init_max_ba_norm`

### 主要工作

- 在初始化缓冲中检测静止窗口：
  - gyro 均值和方差。
  - accel 均值和方差。
  - accel norm 是否接近 9.81。
- 静止置信度高时：
  - `bg = mean(gyro)`。
  - 用 `mean(accel)` 初始化 gravity direction。
  - `ba` 只做粗估，或给较弱先验，避免误把动态加速度当 bias。
  - `vel_w_i = 0`。
- 静止置信度不高时，不走 static bootstrap，进入 dynamic bootstrap 或继续收集。

### 与当前代码的关系

当前 `vio_init_imu_avg_window_s` 只是均值窗口，没有静止判定。阶段 2 将其升级为“高置信静止才使用均值初始化 bias/gravity”。

### 验收标准

- 静止启动数据中，`bg` 明显优于零 bias。
- 运动启动数据不会误判为静止。
- 静止初始化失败时不会污染后端，而是回退到继续收集或 dynamic bootstrap。

## 7. 阶段 3：Dynamic Bootstrap 的视觉质量筛选

目的：为后续 visual SfM 和 inertial alignment 准备高质量 keyframe/track buffer。

### 主要工作

- 从缓冲的 `OpticalFlowResult` 中形成初始化 keyframe 候选。
- keyframe 触发条件从当前滑窗 keyframe 策略中独立出来：
  - 足够 track 数。
  - 足够 track length。
  - 足够 median parallax。
  - 旋转不要过大导致 tracking 崩溃。
  - IMU 时间覆盖完整。
- 统计 no-overlap multi-camera 特有指标：
  - cam0/cam1 active tracks。
  - cam0/cam1 median track length。
  - cam0/cam1 parallax。
  - full rig residual 是否被单个 camera 主导。
- 用质量评分替代固定 `vio_no_overlap_secondary_start_frame`。

### 不做的事

- 仍不求 scale。
- 不做 MAP refinement。

### 验收标准

- 可以输出一段 6-10 个 keyframe 的初始化窗口。
- 单路相机退化时能明确记录，并选择降权或暂不参与。
- 不再依赖固定 600 帧后才启用第二相机的经验参数。

## 8. 阶段 4：Multi-Camera Shared-Body Visual SfM / BA

目的：生成 up-to-scale body trajectory 和 visual landmarks。

### 状态定义

```text
T_w_i[k]    keyframe-level shared body/IMU pose, up-to-scale translation
landmarks  每个 landmark 属于其实际观测相机流
T_i_c[c]   固定外参
```

### 主要工作

- 使用初始化窗口内的 tracks 构造 visual-only BA。
- 每个 residual 使用：

```text
T_w_c = T_w_i * T_i_c[cam_id]
```

- cam0/cam1 不要求共享 landmark。
- 不做传统 stereo 同帧 triangulation。
- 输出：
  - up-to-scale `T_w_i[k]`
  - visual relative rotations
  - visual relative translations
  - triangulated landmarks
  - reprojection RMSE
  - positive depth ratio
  - per-camera residual 分布

### 第一版实现选择

优先复用现有 `BundleAdjustmentBase` / landmark 投影和 `computeRelPose` 相关工具。  
如果直接复用滑窗 BA 代价过高，可先实现 initializer 专用的小规模 BA，只覆盖初始化窗口。

### 验收标准

- 在 no-overlap 双相机数据中能得到连续 shared-body visual trajectory。
- 不依赖 cam0/cam1 同帧匹配。
- reprojection RMSE、positive depth ratio、track 数满足质量门控。
- 输出仍是 arbitrary visual scale，不假装 metric。

## 9. 阶段 5：Gyro Bias 初始化

目的：在 scale/gravity 对齐前先校准视觉旋转和 IMU 旋转的一致性。

### 主要工作

- 从 visual BA 得到相邻 keyframe body rotation：

```text
R_v_Bk_Bk1
```

- 对每个 keyframe interval 积分 gyro。
- 求解 `delta_bg`，最小化：

```text
log( R_v_Bk_Bk1^T * DeltaR_imu(bg + delta_bg) )
```

- 更新 `bg` 后重算初始化窗口内 IMU preintegration。
- 只使用视觉旋转质量高、时间覆盖完整的 intervals。

### 实现注意

- 如果当前依赖中的 `IntegratedImuMeasurement` 暴露 bias Jacobian，优先复用。
- 如果不暴露，先做 initializer 专用 gyro preintegration 和数值 Jacobian，小窗口内计算量可接受。

### 验收标准

- 合成数据中可恢复已知 gyro bias。
- X3 数据中 `bg` 不再长期从零开始被滑窗慢慢拉。
- gyro bias 超出 sensor prior 时初始化失败或继续收集。

## 10. 阶段 6：Linear Inertial Alignment

目的：恢复 metric scale、gravity、keyframe velocities，并给 accel bias 一个保守初值。

### 求解变量

```text
s
g_w
v_w_i[k]
optional delta_ba
```

### 主要工作

- 使用 visual BA 的 up-to-scale positions `p_v[k]`。
- 建立 IMU preintegration position/velocity 约束。
- 分轮求解：
  1. 固定 `ba`，求 `s, g, velocities`。
  2. 在第一轮结果基础上估计小的 `delta_ba`。
  3. 在 gravity tangent space 上 refine，强制 `||g|| = 9.81`。
- 加质量门控：
  - `s > 0`
  - scale condition number / covariance 合理
  - `||g||` 接近 9.81
  - velocity 不发散
  - IMU residual 合理
  - 子窗口 scale 一致

### 验收标准

- 合成 monocular/no-overlap 数据中 scale 误差可控。
- 低激励数据会拒绝初始化，而不是输出错误 scale。
- X3 数据前几秒速度和 bias 不再出现明显不合理跳变。

## 11. 阶段 7：MAP Inertial-Only Refinement

目的：用 IMU covariance、bias prior 和 gravity magnitude 约束 refinement，过滤线性解中的伪解。

### 优化变量

```text
s
gravity direction / R_wg
v_w_i[k]
bg
ba
```

### 固定或弱约束变量

```text
visual relative poses
visual landmarks
intrinsics
T_i_c
time offset
```

### 主要工作

- 在 visual trajectory 基础上做 inertial-only MAP。
- 使用 IMU residual covariance，而不是无权普通 least squares。
- bias 使用 calibration 中的 random walk / prior。
- multi-camera rigid scale 仅作为 optional weak prior 或 consistency check。
- 优化失败、residual 大、scale 不稳定时继续收集数据。

### 验收标准

- linear alignment 之后 residual 进一步下降。
- bad init 被 gate 拒绝。
- good init 能稳定输出 `T_w_i / v_w_i / bg / ba / scale / gravity`。

## 12. 阶段 8：Apply Scale + Full Visual-Inertial BA

目的：在进入正常滑窗前，对初始化窗口做一次完整 VI refinement。

### 主要工作

- 将 visual map 应用 scale：

```text
p_w_i[k] = s * p_v[k]
landmark_position = s * landmark_position_v
```

- 初始化 keyframe states：
  - `T_w_i[k]`
  - `v_w_i[k]`
  - `bg`
  - `ba`
- 使用 visual residual + IMU residual 做短窗口 full VI-BA。
- 固定 intrinsics 和 `T_i_c`。
- 成功后选择最新 keyframe 或窗口末端 state 调用现有：

```cpp
initialize(t_ns, T_w_i, vel_w_i, bg, ba)
```

- 将初始化窗口内可用 landmarks 注入或重建到当前滑窗 landmark database。

### 第一版简化

第一版可以只把最后一个初始化 state 交给当前滑窗，不回填全部 landmarks。  
后续再做 scaled landmarks 注入，以减少第一版改动范围。

### 验收标准

- 进入正常滑窗时初始 state 已经 metric。
- 初始 velocity 和 bias 明显优于当前零速度/零 bias。
- 前几秒 BA residual 和轨迹 scale 更稳定。

## 13. 阶段 9：Early Monitor 和 Soft Reinitialization

目的：初始化成功后继续防止早期 scale/gravity 错误污染整段轨迹。

### 主要工作

- 正常 VIO 启动后前 5-10 秒监控：
  - IMU residual chi-square。
  - bias drift rate。
  - gravity direction 变化。
  - visual/IMU motion scale consistency。
  - landmark reprojection RMSE。
- 发现轻微 scale 偏差：
  - 做局部 inertial-only correction。
  - 必要时应用 Sim(3) correction。
- 发现严重错误：
  - soft reset，保留 buffer，重新初始化。

### 验收标准

- 明显错误初始化能被早期发现。
- 不因单个异常帧频繁 reset。
- reset 后能继续使用后续 buffer 尝试初始化。

## 14. 推荐落地顺序

### Milestone A：低风险稳定性提升

包含阶段 0-2。

输出：

- 当前行为可观测。
- 支持 buffered init。
- 支持高置信 static bootstrap。
- 低质量初始化会被拒绝。

适合最先开发和合入。

### Milestone B：No-overlap 初始化窗口管理

包含阶段 3。

输出：

- no-overlap multi-camera 初始化窗口和 keyframe buffer。
- per-camera 质量评分。
- 用质量策略替代固定帧数延迟启用第二相机。

### Milestone C：Visual-only Rig SfM

包含阶段 4。

输出：

- shared-body visual trajectory。
- no-overlap 下每路相机独立 tracks，统一 body pose BA。
- visual quality gates。

当前实现状态：

- 已完成 buffered keyframe 选择后的 visual quality gate。
- 已完成 reference camera 的 arbitrary-scale shared-body pose chain。
- 已完成 active cameras 上基于 direct two-view pair 的 triangulation、positive-depth 和 reprojection RMSE gate。
- 尚未完成所有初始化 keyframes/landmarks 的联合 visual-only BA；当前 visual trajectory 只能作为几何验收和 IMU alignment 的临时输入，不应视为最终 SfM/BA 输出。

### Milestone D：IMU Alignment

包含阶段 5-6。

输出：

- gyro bias 初始化。
- scale/gravity/velocity 线性对齐。
- low-excitation 拒绝机制。

这是最关键的精度提升阶段。

### Revised Milestone D：Visual-IMU Metric Initializer v1

由于当前 Milestone C 尚未完成 full visual-only BA，下一步不应只实现孤立的 scale alignment。第一版 Revised D 采用较小闭环：

1. 复用 Milestone C 的 accepted arbitrary-scale visual rig trajectory。
2. 使用 keyframe 间 IMU preintegration 和 visual rotations 估计 gyro bias。
3. 用 fixed visual trajectory 建立 linear inertial alignment，求解 metric scale、gravity 和所有初始化 keyframe velocities。
4. 通过 scale/gravity/bias/residual/condition gates 后，输出整段 metric keyframe poses/velocities。
5. 回填最近 `vio_max_kfs` 个初始化 keyframes 为 Basalt 后端 full states，并用最早回填 state 作为 marginalization prior anchor；IMU preintegration 会补齐到 keyframe timestamp，避免 IMU block 查询不存在的 end state。
6. 暂不做 full VI-BA；scaled landmark injection 由 Milestone E 控制。

核心数学约定：

```text
T_WI^v[k] = visual-only/up-to-scale body pose
p_WI[k] = s * p_WI^v[k]
T_WC[k,c] = T_WI[k] * T_IC[c]
```

IMU residual 使用 Basalt `IntegratedImuMeasurement` 的 convention：

```text
r_p = R_i^T (p_j - p_i - v_i dt - 0.5 g dt^2) - Delta p_ij(bg, ba)
r_R = Log(Delta R_ij(bg)^T * R_i^T * R_j)
r_v = R_i^T (v_j - v_i - g dt) - Delta v_ij(bg, ba)
```

第一版 linear alignment 固定 `ba`，先求：

```text
x = [s, g_w, v_0, ..., v_N]
```

质量门控：

- `s > 0` 且位于配置范围。
- `||g_w||` 接近 9.81。
- linear system condition number 不过大。
- whitened/non-whitened IMU residual 合理。
- gyro/accel bias 不超过 sensor prior。

### Milestone E：SOTA Refinement

包含阶段 7-8。

输出：

- inertial-only MAP refinement。
- optional full VI-BA。
- metric state 后再进入 Basalt 滑窗。
- scaled landmarks 注入或重建到 `lmdb`。

当前实现状态：

- 已实现 per-camera no-overlap initialization hypothesis：cam0/cam1 分别生成 visual pose chain 和 metric inertial alignment，记录 `vio_init_metric_scale_cam*`、`vio_init_hypothesis_score_cam*`，选择 score 最优的 `vio_init_selected_cam`。
- X3 双目配置改为 `config.vio_no_overlap_reference_cam=-1` 自动选择，并默认 `config.vio_no_overlap_lock_selected_cam_after_init=true`；初始化后只让 selected camera 进入后端，secondary camera 暂不参与约束，避免 no-overlap 无共享 landmark 时把后端 scale 拉小。新增 `config.vio_no_overlap_reenable_secondary_after_start_frame=false` 作为实验开关：临时打开后，会在 `config.vio_no_overlap_secondary_start_frame` 之后恢复使用初始化质量门控得到的 active camera mask，用于验证 secondary camera 约束是否再次压缩 scale。
- 已实现 init-window state/pose 回填：metric initializer 成功后，最近 `vio_max_kfs` 个初始化 keyframes 会作为 full `frame_states` 进入后端，保留对应 active `prev_opt_flow_res`、`kf_ids`、`num_points_kf` 和相邻 keyframe IMU factors。
- 已修复回填窗口和 Basalt marginalization 的兼容性：init IMU preintegration 补齐到目标 keyframe timestamp；state 转 pose-only keyframe 后会保证进入 prior order 的 pose 已 linearized。
- 已实现 init-window landmark injection：candidate 保存 visual world point 和窗口观测，只允许使用已回填且 host/order 兼容的 keyframe 作为 host，并记录 bad-depth、host-not-backfilled、low-obs skip stats。
- X3 no-overlap 完整跑通 `VID_20260704_16`：selected cam 为 1，new stereo path length 约 18.34m，接近单 cam1 的 19.10m，不再出现旧 stereo 约 3.74m 的显著 scale 压缩。
- 已加入外参和门控诊断：`x3_export` 打印 `R_imu_body`、raw `T_0_n`、最终 `T_imu_cam` 和双向 cam-cam translation；`basalt_vio` 启动时打印每路 `T_imu_cam`、`cam0_anchor_as_imu_origin`、`T_cam0_cam1`、`T_cam1_cam0`；运行 stats 记录 `vio_init_backend_active_cam*`、`backend_active_cam*`、`backend_active_cams`。
- 尚未完成 inertial-only MAP refinement、gravity tangent refinement、secondary camera reactivation consistency check 或 full VI-BA；当前 E 是稳定 selected-camera metric 初始化 + 后端兼容 landmark 注入 v1。

### Milestone F：长期鲁棒性

包含阶段 9。

输出：

- early monitor。
- soft reinitialization。
- 后台重新初始化和可选轨迹回填。

## 15. 配置建议

默认配置保持兼容：

```json
"config.vio_init_mode": "immediate"
```

X3 no-overlap 初期建议：

```json
"config.vio_init_mode": "buffered",
"config.vio_init_min_window_s": 2.0,
"config.vio_init_max_window_s": 5.0,
"config.vio_init_min_keyframes": 6,
"config.vio_init_min_tracks_total": 150,
"config.vio_init_min_tracks_per_cam": 50,
"config.vio_init_min_track_length": 4,
"config.vio_init_min_parallax_px": 15.0,
"config.vio_init_static_window_s": 1.0
```

阶段 5-8 完成后建议：

```json
"config.vio_init_mode": "visual_inertial",
"config.vio_init_enable_gyro_bias_alignment": true,
"config.vio_init_enable_linear_alignment": true,
"config.vio_init_enable_inertial_map_refinement": true,
"config.vio_init_enable_full_vi_ba": true
```

## 16. 测试和验证计划

### 单元测试

- Static detector:
  - 静止 IMU 应判定为静止。
  - 匀速旋转或线加速度变化明显时不得判定为静止。
- Quality gates:
  - track 数不足应拒绝。
  - parallax 不足应拒绝。
  - IMU 样本不足应拒绝。
- Gyro bias:
  - 合成已知 bias，估计误差在阈值内。
- Linear alignment:
  - 合成已知 scale/gravity/velocity，恢复误差在阈值内。
  - 低激励场景 condition number 大时拒绝。

### 集成测试

- 默认 `immediate` 模式下，现有 `test_vio` 和已有数据流程不变。
- X3 no-overlap buffered 模式：
  - 检查是否延迟启动。
  - 检查低质量片段是否拒绝。
  - 检查启动后前 10 秒 bias/velocity 是否稳定。
- no-overlap synthetic rig:
  - cam0/cam1 没有共享 landmark。
  - shared body pose 仍可初始化。

### 运行指标

- 初始化成功率。
- 初始化耗时。
- 初始化窗口长度。
- reprojection RMSE。
- positive depth ratio。
- scale 子窗口一致性。
- `bg/ba` 初值和前 10 秒漂移。
- ATE/RPE 或与可用参考轨迹的对齐误差。

## 17. 风险和注意事项

- 如果 visual-only BA 质量差，后续 IMU alignment 会被污染；必须先 gate visual quality。
- 如果 gyro bias 不先估，scale/gravity 可能吸收旋转误差。
- 如果 low excitation 时强行求 scale，会得到看似合理但后续漂移严重的结果。
- accel bias 与 gravity 强耦合，短窗口里不要过度相信 `ba`。
- no-overlap rig baseline 可用于 sanity check，但不能作为主 scale 来源。
- 初始化阶段不要同时优化 intrinsics、extrinsics、time offset，否则 scale 错误容易被其他变量吸收。

## 18. 后续开发建议

建议后续每次只做一个 milestone，并在每个 milestone 后用同一批 X3 数据记录指标。  
不要在 Milestone A/B 还没有可观测指标时直接开发完整 visual-inertial initializer，否则调试困难且容易把问题归因到错误模块。

