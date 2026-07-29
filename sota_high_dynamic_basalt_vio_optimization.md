# Basalt VIO 高速运动与动态场景鲁棒性优化方案

**分析对象**：Insta360 X3 双鱼眼、no-overlap 多相机、IMU、腕戴快速运动数据。  
**目标数据**：`insta360_dual_PHF3S_HMESN_20260718_184310_00_008_RAW.mcap`。  
**代码基线**：`localmap`，提交 `d828648`；对照分支：`try_high_dynamtic`，提交 `74d8a34`。  
**分析日期**：2026-07-22。  
**约束**：在线 `basalt_vio` pose 是主输出；CPU-first；第一阶段运行时间相对当前基线最多增加 20%；主线不新增第三方依赖；Mapper 仅作诊断与离线增强。

## 实施状态（2026-07-29）

按当前数据假设，本文 P0 的标定、time offset 和多相机生命周期不在本轮修改范围；实现集中在 VIO 与 Mapper 的高动态耦合。当前 X3 默认链路已改为：

1. VIO 在 marginalization 时导出通过几何质量、描述子一致性和轨迹级静态权重筛选的冻结轨迹；sidecar 使用独立版本和 manifest，缺失、错版或时间不对应会直接报错。
2. Mapper 的 `vio_pose_graph` 后端不再独立建点或优化 map point。它以 VIO covariance chain 作为时序/IMU 主干，只把冻结 VIO 点用于回环 PnP 验证，并保留 AprilTag 绝对约束。
3. 回环修正必须跨连续 keyframe 一致后才进入 pose graph；X3 高动态配置采用 4 点 PnP 最小集和 4 帧确认。`legacy_full_ba` 仍作为显式兼容后端。
4. pose graph 优化后按优化后的 host pose 重新安装冻结地图，再进行连续时间轨迹恢复和平滑；不会通过移动 map point 吸收动态物体误差。

目标数据 `20260729-070857` 的三路全程验证结果如下。这里的 jump 和 P95 是连续性代理指标，不是独立 GT 精度：

| 路径 | VIO 冻结轨迹 | 确认回环因子 | jump（输入→输出） | 平移 P95（输入→输出） | AprilTag RMSE（VIO→pose graph） |
|---|---:|---:|---:|---:|---:|
| left | 3,677 | 34 | 639 → 85 | 0.0406 → 0.0129 m | 26.36 → 0.261 px |
| head | 10,093 | 276 | 139 → 5 | 0.0164 → 0.00654 m | 18.87 → 0.296 px |
| right | 4,074 | 30 | 526 → 95 | 0.0347 → 0.0140 m | 41.71 → 0.267 px |

相对旧结果 `20260729-035341`，输出 jump 分别由 left/head/right 的 163/20/99 降为 85/5/95；输出平移 P95 由 0.0165/0.00683/0.0151 m 降为 0.0129/0.00654/0.0140 m。收益在 left/head 明显、right 较小，符合 right 在长区间低纹理且单相机有效跟踪点很少的观测。Mapper 峰值内存约 0.15 GiB。


---

## 0. 结论先行

`try_high_dynamtic` 没有取得稳定收益的主要原因，不是“IMU 预测无效”，而是以下问题同时存在：

1. **时间与空间标定仍存在系统误差，且实验改变了多个变量。** 第三组实验用 `frame_pts + 2.5 ms`，Mapper 又在左右两路分别估出约 `6.80 ms / 6.92 ms` 的总偏移；同时当前日志明确提示 `T_imu_cam0` 平移为零，真实 IMU lever arm 未表示。高速转动时，这两类误差会直接变成像素预测误差和虚假平移。
2. **分支主要提升了“跟上特征”的能力，却没有真正解决“哪些特征属于静态世界”。** IMU seed 使第二组实验的 connected tracks 增加约 7%–11%，但当前后端仍主要依靠固定 5 px gate 与逐观测 Huber；动态物体占据大面积或形成一致运动时，它们仍可能成为错误的主共识。
3. **固定四层金字塔不是高动态鲁棒性的充分条件。** 它增加计算和大位移捕获范围，但不会区分相机运动、物体运动、曝光模糊及错误时间偏移；第三组结果也没有形成整体精度收益。
4. **离线轨迹修补掩盖了在线问题。** Mapper 平滑后的连续性三组接近，但输入轨迹有 1359–1575 个 jump，且优化未收敛；第三组还对 AprilTag 脉冲做了最高 0.495 m 的插值修补。这不能作为在线 VIO 已变好的证据。

因此不建议整体合并 `try_high_dynamtic`。推荐按以下顺序实现并逐项消融：

```text
P0 统一时间语义 + 恢复真实 camera-to-IMU 外参/lever arm
    ↓
P1 IMU 引导跟踪 + 每相机几何静态共识 + 延迟三角化
    ↓
P2 轨迹级静态权重 + 截断鲁棒核 + bias 一致性保护
    ↓
P3 模糊/纯旋转退化处理 + 有界 IMU-only fallback
    ↓
P4 可选异步语义 mask（只做先验，不成为必需依赖）
```

其中最优先、最可能带来稳定收益的是 **P0 + P1**。DynaVINS/DynaVINS++ 风格的后端权重应在前端能够提供可信静态候选后再加入，否则会让阈值和状态相互污染。

---

## 1. 分析边界与指标限制

结果目录中没有独立的光学动捕、GNSS/INS 或人工测量 6-DoF ground truth。现有 AprilTag map、self/cross reprojection、Mapper 平滑轨迹都由同一批图像或同一优化链路派生，因此：

- 重投影误差可用于比较数据关联、局部几何一致性和异常尾部；
- raw pose 的跳变、完整率和短时运动残差可用于评价在线稳定性；
- Mapper 输出可用于定位问题，但不能替代在线 pose 指标；
- **不能仅凭这些指标声称绝对位姿精度达到某个厘米/角度水平。**

本文给出的数值门槛是当前数据上的 proxy go/no-go 条件。最终应补一组独立 GT 或至少在 VIODE 等带 GT 的动态数据集上交叉验证。

### 1.1 坐标与时间约定

实现和测试必须固定以下命名：

- `T_i_c`：camera frame 到 IMU frame，即 `p_i = T_i_c * p_c`；
- `T_w_i`：IMU frame 到 world frame；
- `t_imu = t_image + time_offset_ns`；
- `t_image` 必须表示曝光中心，而不是容器 frame PTS 或曝光起点；
- 时间单位统一用 ns 存储、s 参与积分；旋转阈值用 rad，日志可额外输出 deg；平移用 m。

gyro seed 的旋转方向必须通过合成测试验证，不能只根据实测“看起来跟踪更多”判断。

---

## 2. 当前三组结果

### 2.1 实验变量并不单一

| 结果目录 | 时间基准 | 显式 offset | 金字塔 | IMU 跟踪预测 | 在线初始标定 | Mapper 标定 |
|---|---:|---:|---:|---:|---:|---:|
| `20260721-140009` | `exposure_center` | 无 | 3 | 关 | 关 | 关 |
| `20260721-183256` | `exposure_center` | 无 | 3 | 开 | 开 | 关 |
| `20260722-162825` | `frame_pts` | 2.5 ms | 4 | 开 | 关 | 开 |

第二、三组分别同时改变了多个因素，所以不能从这三次运行中独立归因 `IMU prediction`、金字塔层数或时间 offset 的真实收益。后续必须使用单变量 ablation。

### 2.2 AprilTag self/cross 重投影代理指标

| 运行 | combined obs | combined RMSE / p95 / max (px) | left self RMSE / p95 (px) | right self RMSE / p95 (px) |
|---|---:|---:|---:|---:|
| `140009` | 537 | **9.290 / 19.896 / 66.648** | 6.501 / 13.018 | 12.680 / 27.335 |
| `183256` | 549 | 9.928 / 20.552 / 43.008 | 7.169 / 14.490 | **10.268 / 21.500** |
| `162825` | 544 | 9.965 / **16.713** / 122.479 | **4.678 / 8.676** | 12.903 / 26.023 |

方向性 cross 指标揭示了 combined 指标会隐藏左右不对称：

| 运行 | left-map → right RMSE / p95 (px) | right-map → left RMSE / p95 (px) |
|---|---:|---:|
| `140009` | 11.492 / 26.760 | 6.380 / 12.736 |
| `183256` | 9.626 / 21.994 | 10.201 / 19.625 |
| `162825` | 12.538 / 25.249 | 6.434 / 11.814 |

结论：

- 基线的 combined RMSE 最好；
- 第二组改善 right self，却恶化 left self 和另一方向 cross；
- 第三组改善 left self 与 combined p95，却恶化 right self、combined RMSE，并产生 122 px 极端异常；
- 三组都没有形成“左右一致、均值与尾部同时改善”的整体收益。

### 2.3 前端 tracking 变化

第二组相对基线：

- left cam0 connected：93.5 → 100.4；cam1：129.8 → 142.0；
- right cam0 connected：86.4 → 95.3；cam1：120.8 → 134.7；
- 固定重投影 gate 平均仅拒绝约 0.3–1.1 个观测/帧。

这表明 IMU seed 对快速运动下的大位移跟踪是有价值的，但当前 gate 没有足够能力抑制动态主导区域。第三组启用 4 层后，connected 基本回落到基线，说明额外一层不是稳定收益来源。

### 2.4 Mapper 与轨迹修补不能证明在线精度

| 运行 | left raw jumps / trans p95 | right raw jumps / trans p95 | Mapper 状态 |
|---|---:|---:|---|
| `140009` | 1420 / 0.0686 m | 1575 / 0.0816 m | 未收敛 |
| `183256` | 1476 / 0.0810 m | 1410 / 0.0775 m | 未收敛 |
| `162825` | 1438 / 0.0690 m | 1359 / 0.0745 m | 未收敛 |

三组 Mapper 输出的相邻帧 translation residual RMS 都约 0.003 m，主要说明 smoother 能产生平滑轨迹，而不是输入 VIO 已稳定。第三组修补 AprilTag pulse 时，left/right 最大插值平移残差分别达到 0.495 m / 0.200 m，应作为失败告警保留，不能混入主精度输出。

### 2.5 运行时间

单路约 147–149 s 数据需要约 363–382 s，只有约 0.39–0.41× realtime。第三组相对基线没有显著精度收益，却仍略增耗时。第一阶段新增机制必须：

- 在相同硬件、相同输入、release build 下统计 wall time 和各模块耗时；
- 相对 `140009` 行为的中位耗时增幅不超过 20%；
- 优先减少进入后端的错误观测，而不是无条件增大 pyramid、窗口或迭代次数。

---

## 3. `try_high_dynamtic` 分支审计

该分支相对 `localmap` 修改 17 个文件，约 `+3026/-88`。变化混合了在线 VIO、离线 Mapper、评估脚本和数据管线，不适合整体 cherry-pick。

### 3.1 值得保留并重做验证的部分

1. **gyro rotation seed 到 KLT**：方向正确，是高角速度下最便宜的收益点，但必须绑定曝光中心、正确外参和旋转方向单测。
2. **更完整的 per-camera 诊断**：raw、connected、rejected、predicted reprojection p95 对消融很有价值。
3. **时间 offset CLI 与离线估计工具**：适合标定和诊断；不应在每次 VIO 运行里任意切换时间语义。
4. **评估脚本**：可保留为 proxy 指标，但输出必须显式标注 `no independent GT`。

### 3.2 不应直接作为主线策略的部分

1. **固定 4 层 pyramid**：应改成由预测像素位移和模糊程度驱动的自适应层数。
2. **在线同时估时间、旋转、平移外参**：在动态物体多、轨迹本身不准时容易把视觉误差吸收到标定量；第一阶段应离线固定标定。
3. **Mapper 后验校准作为 VIO 修正依据**：它与 VIO/AprilTag 误差耦合，只能形成标定假设，不能视为真值。
4. **`trajectory_consistent` / keyframe pulse 插值修补作为最终输出**：应拆成 raw 和 repaired 两份，只允许 repaired 用于可视化或诊断。
5. **只增加 feature 数或 tracking range**：会同时增加静态和动态观测，若没有静态共识，可能让错误运动更强势。

### 3.3 当前代码的根本缺口

- `no_overlap_multicam` 下 `filterPoints()` 不做跨相机 epipolar filtering；无 overlap 时跳过跨相机匹配是合理的，但目前也缺少每相机的 **IMU 引导时序运动共识**。
- `sqrt_keypoint_vio.cpp` 主要用当前预测状态和固定 `vio_reprojection_outlier_threshold_px=5.0` 筛已有 landmark。
- BA 使用逐观测 Huber 和后续 hard outlier filtering，缺少 track/landmark 级静态概率、时间迟滞和动态多数保护。
- 两个 no-overlap camera 虽共享 body state，但没有显式的 camera reliability、空间覆盖评分和单相机降级策略。

---

## 4. SOTA 研究与可迁移结论

| 工作 | 关键机制 | 对 Basalt 的价值 | 直接复用判断 |
|---|---|---|---|
| [DynaVINS, RA-L 2022](https://arxiv.org/abs/2208.11500) / [代码](https://github.com/url-kaist/dynaVINS) | 利用 IMU preintegration pose prior，在 BA 中交替优化状态和 feature weight；低权重 feature 不进入 marginalization | 最接近 Basalt 后端需要的动态鲁棒机制 | 代码基于 VINS-Fusion、GPL-3.0；只 clean-room 实现论文思想，不复制代码 |
| [DynaVINS++, RA-L 2024](https://arxiv.org/abs/2410.15373) | Adaptive Truncated Least Squares、bias consistency check、失败时 stable-state recovery/re-optimization | 解决“突然运动物体把误差传播进 IMU bias”这一高风险故障 | 论文机制可借鉴；先做轻量 bias guard，再评估完整 rollback |
| [RISE-VIO, Sensors 2026](https://www.mdpi.com/1424-8220/26/8/2305) | 只在初始化与逐帧 pose 两个薄弱点使用 GNC；IMU-prior-guided GNC-EPnP；初始化 observability gate | 支持“先在前端 2D-3D 对应上做轻量鲁棒化，不立即重写整个后端” | 截至分析日未确认成熟开源实现；可作为 P1 的另一种 estimator 候选 |
| [Self-Dynamics-Aware VIO, 2026](https://doi.org/10.1049/cit2.70145) | IMU 引导 optical-flow 初值，考虑 patch affine deformation/illumination，并用 SE₂(3) preintegration 表达运动相关性 | 最新文献再次支持 IMU seed 和 photometric quality 联合设计 | 未确认公开代码；SE₂(3) 后端替换不属于当前最小改动范围 |
| [Robust-VIO, 2026](https://doi.org/10.1177/09544070261447389) | SuperPoint + sparse flow，基于 scene flow 和 IMU preintegration 给动态 feature 加权，再与 pose 联合优化 | 支持“前端运动判断 + 后端轨迹权重”的总体方向 | 深度特征增加算力和依赖；无已验证开源实现，不作为 CPU 主线 |
| [Enhanced VIO, Robotics 2025](https://doi.org/10.3390/robotics14060071) | IMU motion prediction、多相机支持、自适应 feature selection | 与本项目的快速运动/no-overlap 多相机问题高度对应；强调 feature budget 应自适应 | 可参考工程策略；不能单凭论文结果替代本数据消融 |
| [RD-VIO, TVCG 2024](https://arxiv.org/abs/2310.15072) / [XRSLAM](https://github.com/openxrlab/xrslam) | 两阶段 IMU-PARSAC；先用 IMU+已有 3D landmark 匹配并统计，再约束 2D-2D；纯旋转检测与延迟三角化 | 最适合现有 KLT + landmark 投影架构，CPU 友好 | XRSLAM 为另一套系统；参考算法和测试，不移植整体框架 |
| [Robust Multi-Stereo VIO, IROS 2020](https://www.cs.cmu.edu/~kaess/pub/Jaekel20iros.pdf) | fixed-lag smoother、多相机联合 1-point RANSAC、外参不确定性；强调 no-overlap 相机在 aggressive motion 下的冗余 | 支持“每相机共识 + rig 级选择”，避免一侧失效拖垮整体 | 论文级 clean-room 实现 |
| [MCVIO, IROS 2022](https://github.com/shockwaveHe/MCVIO) | 任意多相机、可无 overlap、共享紧耦合 BA | 用于核对多相机状态组织和 camera failure isolation | ROS/Ceres/GPU/VPI 路线，不适合直接并入当前 CPU 主线 |
| [VIODE, 2021](https://arxiv.org/abs/2102.05965) / [数据](https://github.com/kminoda/VIODE) | 同一路径逐级增加动态物体，提供 stereo、IMU、GT 和 instance mask | 将相机快速运动与场景动态程度解耦，验证机制是否真能抗动态 | 推荐作为外部回归集；不替代本数据验收 |
| [RP-VIO, 2021](https://arxiv.org/abs/2103.10400) | 利用静态平面结构，不只依赖语义类别 | 表明几何静态结构比固定动态类别更可泛化 | 腕戴鱼眼未必持续看到可靠平面，不列入 P0–P2 |
| [MBA-VO, 2021](https://arxiv.org/abs/2103.13684) | 曝光期间轨迹建模、motion-blur-aware 光度优化 | 支持“用曝光角位移评价视觉可信度”的方向 | 依赖 direct VO/去模糊网络，主线不移植 |
| [VINS-Fisheye](https://github.com/HKUST-Aerial-Robotics/VINS-Fisheye) | fisheye、多相机前端和 GPU tracking | 可比较鱼眼边缘处理和 feature budget | VisionWorks/GPU/ROS/Ceres，不符合第一阶段约束 |
| [OpenVINS](https://github.com/rpng/open_vins) | 成熟的 VIO 诊断、标定与一致性处理 | 用于交叉核对时间、外参、初始化与 feature tracking 实现 | GPL-3.0，且 filter 架构不同；仅参考设计与测试 |

综合这些工作，适合当前 Basalt 的共同原则是：

1. **IMU 不只是给 KLT 初值，还要作为静态世界运动的弱先验。**
2. **动态判断必须是 track-level、跨时间并带迟滞，不能只看单次大残差。**
3. **大动态比例下不能选“最大视觉共识”就认为是背景；共识评分还要考虑 IMU 一致性、空间分布和 track longevity。**
4. **错误观测一旦进入 marginal prior，后续再删已经太晚；必须在 marginalization 前冻结并过滤。**
5. **语义只能提供先验。** 未知类别、推车上的物品、突然运动的人体局部仍需几何判断；CPU 主线不能依赖神经网络按时返回。

---

## 5. 推荐系统设计

```mermaid
flowchart LR
    A[Images + IMU] --> B[统一曝光中心和离线标定]
    B --> C[IMU propagation]
    C --> D[每相机 motion prior]
    D --> E[KLT: projected/gyro seed]
    E --> F[FB + photometric quality]
    F --> G[IMU-PARSAC 静态共识]
    G --> H[track static score + grid coverage]
    H --> I{视觉是否可信}
    I -- yes --> J[weighted square-root VIO]
    I -- no --> K[有界 IMU coast / recovery]
    J --> L[bias consistency guard]
    L --> M[冻结权重后 marginalize]
    K --> E
    N[可选异步 semantic mask] -. weak prior .-> H
```

### 5.1 P0：先消除标定和时间基准歧义

#### P0.1 统一图像时间语义

- 解析 MCAP/container metadata，明确 PTS 是 frame start、exposure start 还是 exposure center。
- 主线只接受 exposure-center timestamp；若输入是 frame PTS，在数据适配层一次性转换，禁止 VIO 内再次补半曝光。
- 记录 `exposure_time_ns`、可能的 rolling-shutter readout 和实际帧间隔。没有 metadata 时标记 unknown，不默认 global/rolling shutter。
- 将左右两路的 camera clock 到同一 IMU clock 的映射独立验证；同一物理 rig 上约 6.80/6.92 ms 的估计接近，可作为“当前 2.5 ms 假设不充分”的证据，但不能直接当最终标定值。

#### P0.2 恢复真实 `T_i_c`

当前 `T_imu_cam0 translation = 0` 相当于把 cam0 光心当成 IMU 原点。快速转动时，lever arm 产生：

```math
a_{cam} = a_{imu} + \dot{\omega} \times r + \omega \times (\omega \times r)
```

即使 `r` 只有数厘米，在高 `|ω|` 下也会形成不可忽略的表观平移。建议：

- 用包含多轴旋转与线加速度激励的独立标定序列，离线估 `T_i_c0`、`T_i_c1` 和 time offset；
- 优先使用已有 Basalt calibration 工具链/连续时间标定，不在目标动态序列上边跑 VIO 边放开所有标定自由度；
- 检查 `T_i_c1 * inverse(T_i_c0)` 是否与 CameraInfo/`tf_static` 的相机间外参一致；
- 第一轮在线 VIO 固定外参与时间偏移，只统计残差，不在线更新；确认收益后再考虑带强先验的小范围在线修正。

#### P0.3 验收

- 两种时间方向的合成测试可明确识别 offset 符号；
- 左右相机独立估计的 offset 差值满足硬件同步预期；
- 标定序列上 gyro rotation 与视觉 rotation residual 无随角速度增大的系统趋势；
- 用固定标定重跑基线，作为后续所有消融的新 B0。

### 5.2 P1：CPU-first 高动态前端

#### P1.1 分层 motion prior

对每个相机分别生成 prior：

1. 已有可靠 3D landmark：由 VIO propagated `T_w_i` 和固定 `T_i_c` 投影到当前帧，得到完整 SE(3) seed；
2. 尚无可靠深度的 2D track：用 IMU gyro 积分提供 rotation-only seed；
3. IMU 缺失或时间间隔非法：回退常速度/上一位置，并降低 prior 置信度。

不建议仅在 optical flow 内部复制一份不透明 IMU 积分。motion prior 应带：

```text
camera_id, t_prev, t_cur,
R_cprev_ccur, optional T_cprev_ccur,
rotation_covariance, translation_covariance,
imu_sample_count, valid
```

`R_cprev_ccur` 的主动/被动旋转方向必须在接口注释中写清，并用 unit bearing 投影测试锁定。

#### P1.2 自适应金字塔与质量门控

- 根据 prior 在图像网格中心和边缘预测的最大像素位移选择 pyramid level，不再全程固定 4 层；
- 保留 forward-backward error，并增加 patch photometric residual/NCC、边界有效像素比例和最小梯度；
- 对 fisheye 边缘用 unit bearing/angular residual 做几何判断，避免同一像素阈值在中心和边缘对应不同角误差；
- 先用 3 层默认，仅当预测位移超过当前层搜索能力时启用第 4 层；记录触发率和耗时。

#### P1.3 每相机两阶段 IMU-PARSAC

借鉴 RD-VIO，但按 Basalt 数据结构 clean-room 实现：

**Stage A：可信 3D→2D track**

- 从成熟 landmark 中采样最小假设；
- 计算视觉 pose 假设与 IMU propagated pose 的一致性；
- score 不只统计 inlier 数，还包含：网格覆盖、track age、每格上限、残差分位数；
- 选“IMU 一致、空间分散、寿命长”的静态候选，不让占据大片区域的同向运动人群成为主背景。

**Stage B：新 2D→2D track**

- 用 Stage A 的可信 residual 分布自适应设置 angular epipolar threshold；
- 新 track 必须连续多帧通过静态共识才允许 triangulate；
- Stage A 样本不足时使用较保守阈值和 IMU-only motion model，不从不可信视觉残差放宽 gate。

对于 no-overlap rig，先独立形成每相机静态集合，再在共享 body pose 层联合评分；不做没有物理意义的同步左右 epipolar matching。

#### P1.4 camera reliability 与视觉降级

每帧每相机维护：

```text
static_inlier_ratio
occupied_grid_ratio
trusted_track_count
median/p95 angular residual
photometric_quality
blur_score
```

- 单侧相机被人/衣物遮挡或动态占满时，降低该相机视觉权重，不影响另一侧与 IMU；
- 只有至少一侧达到最小可信 track 数和空间覆盖时才创建 keyframe/landmark；
- 两侧都不可靠时，进入有界 IMU-only coast，不产生新 landmark、不把本帧视觉写入 marginal prior；
- coast 超时后触发受控 reinitialize/relocalize，不能静默输出高置信 pose。

### 5.3 P2：轨迹级鲁棒后端

#### P2.1 静态权重状态

为每个 `KeypointId`/landmark 维护独立于公共观测文件格式的 metadata：

```text
static_weight in [0, 1]
age
consecutive_static / consecutive_dynamic
last_frontend_score
last_backend_residual
camera_id / grid_cell
eligible_for_triangulation
eligible_for_marginalization
```

初值来自 P1，而不是一律为 1。使用时间迟滞：进入动态状态要连续失败，恢复静态也要连续成功，避免 weight 在阈值附近抖动。

#### P2.2 DynaVINS/DynaVINS++ 风格目标

在保持 Basalt square-root 架构的前提下，视觉项使用 track weight：

```math
\min_{x,w}\; E_{imu}(x)
+ \sum_l \sum_{k \in obs(l)} \rho_{TLS}\left(w_l \|r_{kl}(x)\|^2\right)
+ \lambda \sum_l \Phi(w_l)
+ \mu \sum_l (w_l-w_l^{prev})^2
```

实现约束：

- 在线性化时用 `sqrt(w_l)` 同时缩放 residual 和 Jacobian；`w=1` 必须逐位等价于原算法；
- 一轮线性化/QR 中权重固定，状态更新后再有限次更新权重，避免破坏求解一致性；
- 采用 adaptive truncated loss，使大异常梯度真正归零；阈值由可信静态 residual 和 IMU covariance 决定，不直接用全体最大残差；
- 低权重 landmark 不更新深度、不生成新地图点，也不进入 marginalization；
- marginalize 前冻结权重及 inlier 集合，禁止错误动态信息写入先验后再删除；
- 所有新机制默认关闭，`w=1` 时保持现有结果可复现。

#### P2.3 bias consistency guard

突然运动物体最危险的后果是错误视觉约束把 gyro/acc bias 拉偏，之后即使物体离开也会继续发散。每次优化后检查：

- bias update 的 Mahalanobis distance；
- 与 random-walk 模型相比的突变量；
- IMU-only predicted state 与优化 state 的 pose/velocity 差；
- static inlier ratio 是否在同一时刻崩溃。

若同时触发，应拒绝该次视觉/bias update，恢复优化前稳定状态，并用更窄 truncation range 重优化一次。第一版只 rollback 当前窗口更新，不实现复杂跨窗口恢复。

### 5.4 P3：运动模糊、纯旋转与恢复

#### P3.1 曝光运动评分

从曝光期间 IMU 计算：

```math
\theta_{exp} = \left\| \int_{t_{start}}^{t_{end}} \omega(t) dt \right\|
```

再结合图像梯度/拉普拉斯或 patch residual 得到 blur score。用途不是恢复清晰图，而是：

- 提高 KLT 搜索层级，但降低该帧 photometric 置信度；
- 严重模糊时跳过新点检测和三角化；
- 下一清晰帧优先 redetect，避免坏 track 长期传播。

不建议第一阶段引入去模糊网络或 MBA-VO 式曝光轨迹光度 BA，它们会显著增加依赖与算力。

#### P3.2 纯旋转/低视差

- 用 IMU translation prior、bearing parallax 与 triangulation condition number 检测纯旋转/低视差；
- 该帧可保留旋转约束和 track history，但延迟 landmark triangulation；
- 不允许用接近无穷深或负深度点支撑后端；
- 恢复足够视差后再批量三角化通过多帧静态验证的 track。

### 5.5 P4：可选语义 mask

只定义轻量接口，不把模型放进 VIO 主线程：

```text
DynamicMaskInput { timestamp_ns, camera_id, mask, confidence, source }
```

- 支持离线预计算或异步 GPU 结果；缺帧、超时、尺寸错误时 fail-open，纯几何主线继续运行；
- mask 仅降低 feature 的静态先验，不直接永久删除；
- 对 mask 边界保守膨胀，对长期静止的人/车仍由几何检查决定；
- 不在 P0–P2 引入 TensorRT、ONNX Runtime 或大型分割模型依赖。

---

## 6. Basalt 落点与接口建议

### 6.1 建议改动位置

| 模块 | 现有位置 | 最小改动方向 |
|---|---|---|
| 配置 | `include/basalt/utils/vio_config.h`、`src/utils/vio_config.cpp` | 新增 feature flags、严格范围校验、默认关闭 |
| motion prior 输入 | `include/basalt/optical_flow/optical_flow.h` | 增加 per-camera prior；或用并行内部结构保持公共数据格式兼容 |
| KLT | `include/basalt/optical_flow/frame_to_frame_optical_flow.h` | projected/gyro seed、自适应 pyramid、质量 metadata |
| 前端共识 | optical flow 与 estimator 之间的新小模块 | unit-bearing IMU-PARSAC、grid score、camera reliability |
| VIO gate | `src/vi_estimator/sqrt_keypoint_vio.cpp` | 从固定 5 px gate 迁移到 covariance/angular-aware gate；管理 track metadata |
| weighted linearization | `src/vi_estimator/sqrt_keypoint_vio.cpp` 及 BA linearization | `sqrt(weight)` 缩放、TLS、权重冻结和 marginalization exclusion |
| 诊断 | 现有 logging/evaluation scripts | per-frame/per-camera JSON/CSV；raw 与 repaired 输出分离 |

### 6.2 推荐配置分组

不要一次加入大量难以调参的 magic number。建议按模块提供少量配置，并在日志打印最终 effective config：

```json
{
  "config.optical_flow_motion_prior": "gyro_or_landmark_projection",
  "config.optical_flow_adaptive_pyramid": true,
  "config.vio_dynamic_frontend": true,
  "config.vio_track_static_weight": false,
  "config.vio_bias_consistency_guard": false,
  "config.vio_bounded_imu_coast": false
}
```

数值阈值应尽量由角度、covariance、MAD/quantile 和图像尺寸归一化得到。必须设置的硬阈值集中在同一 config block，给出单位、默认值、合法范围和禁用语义。

### 6.3 必须新增的诊断量

每帧、每相机至少输出：

- detected / tracked / FB-rejected / photometric-rejected；
- Stage A trusted 3D inliers、Stage B 2D inliers、dynamic rejected；
- static inlier ratio、grid coverage、track age quantiles；
- predicted angular/pixel motion、`theta_exp`、blur score；
- backend weight p10/p50/p90、TLS truncated count；
- visual update / degraded single-camera / IMU coast / recovery mode；
- bias update norm 与 consistency gate 结果；
- 每模块耗时 p50/p95/max。

这些诊断必须与 pose timestamp 对齐，不能只输出全局平均值，否则无法定位 122 px 极端异常对应的图像和运动状态。

---

## 7. 实施顺序

### Phase 0：冻结可复现基线（1–2 天）

- 固定 `localmap@d828648`、输入起始帧 800、downsample=1、双路配置和硬件线程设置；
- 输出 effective config、git commit、数据 hash/size、时间基准；
- 每个配置运行 3 次，确认算法输出确定性与 wall time 波动；
- Mapper raw、smoothed、repaired 轨迹严格分文件。

### Phase 1：标定与 IMU seed（3–5 天）

- 完成 P0 时间/extrinsic 标定和合成测试；
- 从分支 clean-room 重做 gyro seed，只启用 3 层 pyramid；
- 增加预测位移、KLT quality 和 timing diagnostics；
- 先证明 tracking 收益来自正确 motion prior，而不是阈值放宽。

### Phase 2：动态前端（5–8 天）

- 实现 unit-bearing Stage A / Stage B IMU-PARSAC；
- 增加 grid/track-age score、延迟三角化和 camera reliability；
- 实现单相机降级，但暂不改变 BA robust loss；
- 这是第一阶段正式精度验收点，运行时间必须 ≤基线 1.2×。

### Phase 3：鲁棒后端（5–8 天）

- 引入 track static weight，先验证 `w=1` 等价；
- 加入 limited alternating weight update 与 TLS；
- 在 marginalization 前冻结/排除低权重点；
- 最后加入 bias consistency guard 和一次 rollback/re-optimization。

### Phase 4：退化恢复与可选语义（按需）

- blur/pure-rotation gate、有界 IMU coast、受控 reinit；
- 几何方案仍被动态物体主导时，再评估异步 semantic prior；
- semantic 方案必须单独报告 GPU、延迟、mask 缺失率和 fail-open 行为。

---

## 8. 消融实验与验收门槛

### 8.1 严格单变量矩阵

| ID | 相对前项唯一新增项 |
|---|---|
| A | 当前 `140009` 行为复现 |
| B | A + 固定的正确 exposure-center/time offset/真实 `T_i_c` |
| C | B + gyro/landmark projection seed |
| D | C + adaptive pyramid + photometric quality |
| E | D + 两阶段 IMU-PARSAC + camera reliability |
| F | E + delayed triangulation / pure-rotation gate |
| G | F + track static weight / TLS |
| H | G + bias consistency guard |
| I | H + 可选 semantic prior |

每项左右两路都跑，相同输入、相同编译类型、相同线程亲和设置，各 3 次；报告中位数和范围。任何一步失败，都不得用下一步多个机制一起“救回”后宣称该步有效。

### 8.2 主指标：raw online VIO

1. 完整跑完 149 s，无崩溃、无隐式 reset、pose timestamp 单调且数量符合输入；
2. raw pose jump count、constant-velocity translation/rotation residual 的 p95/p99/max；
3. 两相机各自 static inlier ratio、grid coverage、可信 track 数与动态拒绝数；
4. 未经 pulse repair 的 AprilTag 可用次数；
5. gyro/acc bias 时间序列和每窗口更新量；
6. wall time、CPU time、峰值内存及模块耗时。

### 8.3 辅指标

- AprilTag combined、两个 cross 方向、left/right self 的 RMSE、median、p95、p99、max；
- Mapper 是否收敛、优化前后差、passthrough segment 数；
- repaired trajectory 只报告“修补量”，不参与主精度排名。

### 8.4 当前数据上的第一阶段门槛

相对 `140009`：

- full sequence 成功，不能减少 pose 或依赖人工修补；
- combined cross RMSE 至少下降 20%：`≤ 7.43 px`；
- combined cross p95 至少下降 20%：`≤ 15.92 px`；
- left self RMSE 不恶化超过 5%：`≤ 6.83 px`；
- right self RMSE 不恶化超过 5%：`≤ 13.31 px`；
- raw jump count 至少下降 30%：left `≤ 994`，right `≤ 1103`；
- 单次运行 wall time 相对同机 baseline 中位数增加不超过 20%；
- 三次运行中位数通过，且不能靠牺牲某一相机/某一 cross 方向换取 combined 改善。

若 P0 重标定使基线显著变化，应保留旧 A 作为历史参考，同时以固定标定后的 B 作为算法消融基线，不能反复更新基线掩盖回退。

### 8.5 外部验证

推荐增加 VIODE 的 none/low/mid/high 动态等级：

- 同一路径下看动态程度上升时 ATE/RPE 的退化斜率；
- 分别关闭 P1/P2，确认收益来自前端还是后端；
- 若可能，再加入高速/模糊数据，避免只对“相机慢、物体动”的场景过拟合。

外部数据不替代本目标序列验收，但能避免 self/cross proxy 的循环论证。

---

## 9. 测试清单

### 9.1 单元测试

- SO(3) 常角速度：验证 `R_cprev_ccur` 方向、左/右乘和 `T_i_c` 组合；
- 时间 offset：验证 `t_imu=t_image+offset` 正负号、边界采样和插值；
- 零运动、纯旋转、纯平移、带 lever arm 的旋转；
- fisheye 中心与边缘 bearing residual；
- `w=1` 与原 linearization 数值等价，`w=0` 完全不贡献；
- 权重冻结后 marginalization 的确定性和有限性；
- timestamp 乱序、IMU 缺样、图像丢帧、有界 coast 超时。

### 9.2 合成动态场景

- 10% 动态 minority；
- 60% coherent dynamic majority；
- 动态物体突然开始运动；
- 单相机完全遮挡、另一相机正常；
- 两相机都被动态物体占满；
- 静态背景只分布在少数网格，验证 grid score 不会误判为充分约束。

### 9.3 性能测试

- KLT seed、PARSAC、weight update 分别 micro-benchmark；
- 固定随机种子，限制最大 hypotheses 与最大 alternating iterations；
- 检查 hot path 无逐点 heap allocation、无无界队列、无同步磁盘写日志。

---

## 10. 风险与停止条件

1. **标定不可观**：若目标数据本身缺少足够多轴激励，不在该序列上强行联合估计外参和 offset，应另采标定数据。
2. **动态背景比例极高**：几何方法仍可能没有足够静态约束，此时正确行为是降级/标记低置信，而不是输出看似平滑的错误 pose。
3. **rolling shutter 未建模**：如果 X3 图像存在显著 readout，单一曝光中心不能解释行间时差；应先验证 metadata/实验，再决定是否引入 row-time model。
4. **鲁棒核污染先验**：权重更新与 marginalization 顺序错误会产生不可恢复偏差；P2 不通过数值等价和合成测试不得进入实测。
5. **proxy 过拟合**：AprilTag self/cross 的改善可能来自同一 map 的重优化。最终发布前必须补独立 GT 或外部动态数据结论。
6. **实时预算**：若 E 阶段超过 1.2×，先限制 hypotheses、复用投影和网格统计；不要通过降低 IMU 频率或删除一致性检查换时间。

停止合并条件：任何方案若只改善 Mapper 平滑输出、需要 pulse repair、使一侧相机显著恶化、让 bias 突变，或无法在 3 次重复中稳定复现，都不能进入默认配置。

---

## 11. 最终建议

最小可落地版本不是“合并高动态分支”，而是一个四步闭环：

1. **先固定可信的曝光中心、time offset 和真实 `T_i_c`；**
2. **用正确 IMU prior 提升 KLT，同时用 IMU-PARSAC、空间覆盖和 track history 排除动态主共识；**
3. **只把稳定静态 track 送入 square-root VIO，并在 marginalization 前以轨迹级权重/TLS 截断异常；**
4. **用 raw online 指标做单变量消融，Mapper 与修补轨迹只作诊断。**

这一方案保留 Basalt 的 square-root fixed-lag 主干，不引入新的强制依赖，也针对当前结果中已经观测到的三个具体问题：时间/lever-arm 系统误差、快速运动 tracking 与动态筛选脱节、后验平滑掩盖在线跳变。P0–P2 全部通过后，再讨论语义模型或更重的 motion-blur BA，收益和风险会更可控。
