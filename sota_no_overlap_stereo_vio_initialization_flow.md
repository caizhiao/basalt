# SOTA 双目 No-Overlap VIO 初始化流程

**面向设备**：Insta360 X3 双鱼眼（背靠背、无 FOV overlap）+ IMU，腕戴 UMI 数据采集。  
**目标**：给 Codex 和工程实现讨论使用，重点说明算法原则、初始化流程、失败检测和系统策略，不展开具体代码实现。  
**建议基线**：X3 原始 offset 图像先 remap 到 Basalt 支持的 `ds` 虚拟相机模型；初始化按“多相机 monocular-rig VIO”处理，而不是按传统 overlap stereo 处理。

---

## 0. 结论先行

对 **双目 no-overlap** 的 X3，最稳的初始化路线不是“把它当作普通双目 VIO”，而是：

> **多相机 visual-only rig SfM / BA 生成 up-to-scale body trajectory → IMU alignment 恢复 gyro bias、scale、gravity、velocity、acc bias → MAP inertial-only refinement → full visual-inertial BA → 进入 Basalt 滑窗 VIO。**

核心判断：

1. **无 overlap 双鱼眼没有传统 stereo 的即时深度。**
   - 每一帧不能通过左右视差直接给 landmarks metric depth。
   - 初始化的主要 scale 信息仍然应来自 IMU 动力学。

2. **rig baseline 在理论上能给纯视觉 scale 约束，但对 X3 只能当弱约束。**
   - 多相机 rigid constraint 可以在某些 arbitrarily arranged multi-camera SLAM 中恢复 metric scale。
   - 但 X3 两个鱼眼光心间距很小，手腕运动强动态，且 no-overlap 下没有同一 landmark 的同步双目观测；因此该 scale 对外参误差和视觉退化很敏感。
   - 工程上应把 multi-camera rigid scale 作为 **consistency check / weak prior**，不要作为主 scale 初始化来源。

3. **scale 初始化不稳定的本质通常不是“少了双目 overlap”一个因素，而是以下因素叠加：**
   - visual SfM 的 up-to-scale trajectory 质量不足；
   - IMU excitation 不足，尤其是线加速度变化不足；
   - gravity、accelerometer bias、scale 耦合；
   - gyro bias 没有先估好，导致视觉旋转和 IMU 旋转不一致；
   - camera-IMU 外参 / 时间戳误差被 scale 吸收；
   - 鱼眼边缘畸变、黑边、remap mask 处理不一致。

4. **推荐使用 ORB-SLAM3 风格的 MAP inertial-only initializer 作为主框架**，吸收 OpenVINS 的 static/dynamic 双路径和失败检测，再结合 multi-camera rig SfM。

---

## 1. 参考系统和论文的关键启发

| 来源 | 对本项目的启发 |
|---|---|
| ORB-SLAM3 / Inertial-only Optimization | 初始化阶段也采用 MAP，把 IMU covariance 放进目标函数；先 visual map，再 inertial-only 优化 scale、gravity、velocity、bias，之后 VI-BA。 |
| VINS-Mono / VINS-Fusion | 经典 cascaded initializer：visual SfM → gyro bias → scale/gravity/velocity → gravity refinement → nonlinear VI optimization。 |
| OpenVINS | static initializer + dynamic initializer 双路径；动态初始化包含 preintegration、线性系统、MLE/covariance recovery；失败时异步继续收集 feature/IMU buffer。 |
| EDI | 对 disjoint initializer 做增强：用 ESKF 改善 gyro bias 和视觉旋转，解决 gravity / acc bias coupling；适合 fast motion 或视觉旋转不稳定的情况。 |
| DM-VIO | 初始化后继续在主系统中优化 scale 和 gravity direction，不要把初始 scale 当作瞬间完全可信。 |
| Multi-camera VIO / MCVO / Sphere-VIO | 多相机的价值主要是扩大 FOV、提高 redundancy、跨相机 feature budget 管理；对于 no-overlap，统一 spherical / rig representation 有利于前端和三角化管理。 |
| Learned depth priors for VI init | AR/VR 低激励场景下，单靠 classical feature SfM + IMU 容易 ill-conditioned；mono-depth/scene prior 可以作为可选增强，不建议第一版主线依赖。 |
| Basalt | 适合作为实时优化 VIO 主干；需要在初始化前提供合理的 body pose、velocity、bias、gravity 和已缩放地图。 |

---

## 2. No-Overlap 双鱼眼初始化的问题建模

### 2.1 与 overlap stereo 的区别

传统 overlap stereo 初始化：

```text
同一时刻 cam0/cam1 看到同一 landmark
      ↓
已知 stereo baseline + disparity
      ↓
直接 metric triangulation
      ↓
视觉即可给 metric map / metric pose
```

X3 no-overlap 双鱼眼：

```text
cam0 和 cam1 同一时刻看到不同场景区域
      ↓
无同步双目 disparity
      ↓
每个 camera stream 更接近 monocular temporal SfM
      ↓
metric scale 主要由 IMU alignment 恢复
```

### 2.2 正确抽象：multi-camera rig monocular-VIO

状态中使用一个共享 body/IMU pose：

```math
T_{WB_k}
```

每个相机通过已知外参连接到 body/IMU：

```math
T_{WC_{k,c}} = T_{WB_k} T_{BC_c}
```

每个视觉观测为：

```math
z_{k,c,l} = \pi_c\left(T_{C_cB} T_{B_kW} X_l\right) + n
```

其中：

- `k`：keyframe index；
- `c`：camera id，X3 中为 0/1；
- `l`：landmark id；
- `π_c`：remap 后的 virtual `ds` camera projection；
- `T_BC_c`：固定或强先验 camera-to-body extrinsic。

No-overlap 的特点是：

- 大多数 landmark 只在单个 camera stream 内 temporal tracking；
- 两个 camera stream 通过共享 body pose 和 IMU 约束耦合；
- 可以允许跨相机重识别，但不依赖它；
- 不要求同一帧跨相机 triangulation。

---

## 3. 推荐初始化总流程

```mermaid
flowchart TD
    A[Image/IMU Ring Buffer] --> B[Static or Dynamic Check]
    B --> C[Multi-Cam Feature Tracking]
    C --> D[Keyframe Selection]
    D --> E[Multi-Cam Visual Rig SfM / BA]
    E --> F{Visual Quality OK?}
    F -- No --> A
    F -- Yes --> G[Gyro Bias Initialization]
    G --> H[IMU Preintegration Recompute]
    H --> I[Linear Inertial Alignment: scale/gravity/velocity/acc bias]
    I --> J{Scale & Gravity Observable?}
    J -- No --> A
    J -- Yes --> K[Gravity Tangent Refinement]
    K --> L[MAP Inertial-Only Optimization]
    L --> M{Init Quality Gate}
    M -- Fail --> A
    M -- Pass --> N[Apply Scale to Visual Map]
    N --> O[Full Visual-Inertial BA]
    O --> P[Start Basalt Sliding-Window VIO]
    P --> Q[Background Scale/Gravity Consistency Monitor]
```

推荐窗口：

```text
第一版实时初始化窗口：2–5 s
低激励/失败重试窗口：5–10 s
UMI 离线采集可选：允许 10–20 s buffer 后 batch 初始化并回填轨迹
```

---

## 4. 详细算法流程

### Step 0：数据缓冲和时间基准

输入：

```text
cam0_remap_ds_image[t]
cam1_remap_ds_image[t]
imu_samples[t_i]
calib: intrinsics, T_i_c0, T_i_c1, IMU noise, bias random walk
```

原则：

- 用 X3 曝光中点时间戳作为图像时间；
- 若使用 X3 内置 IMU / gyro metadata，图像和陀螺仪应先放在同一 camera system time 轴；
- 初始化阶段不要同时估计时间偏移，除非已经确认 camera-IMU offset 明显存在；
- 若接外部 IMU，再单独做 temporal calibration 或在初始化目标中给 time offset 强先验。

### Step 1：Static / Dynamic 双路径选择

#### Static bootstrap

适用：设备启动时短暂停止，或者用户可以在采集前保持 0.5–2 s 静止。

估计：

```text
gravity direction
initial gyro bias
initial accelerometer bias approximately: mean(acc) - R^T g
```

优点：

- gravity 和 gyro bias 起点好；
- 后续 scale alignment 更稳。

缺点：

- 腕戴设备不一定有可控静止段；
- 如果启动时手腕已在动，static 检测误判会污染 bias。

#### Dynamic bootstrap

适用：采集开始时设备已经运动。

策略：

```text
不强行等待静止
先做 visual rig SfM
再用 IMU alignment 恢复 gravity/scale/bias
```

工程建议：

- static initializer 只在置信度高时使用；
- 否则直接走 dynamic initializer；
- dynamic initializer 要更严格地检查 observability。

### Step 2：多相机 feature tracking 与 keyframe selection

前端目标：为初始化提供 **高质量、均匀、长 track、足够 parallax** 的 feature tracks。

原则：

1. cam0 / cam1 分开 tracking，但共享 feature budget 管理。
2. 不依赖跨相机 matching；若有跨相机重识别，仅作为增强。
3. mask 掉 remap 无效区域、黑边、强模糊区域。
4. 每个 camera 保持空间均匀 feature 分布，避免腕戴近物/手臂区域主导。
5. keyframe 按 body motion 和 visual parallax 触发。

推荐 keyframe 条件：

```text
min feature tracks per active camera: 80–150
median track length: >= 4 frames
median parallax: >= 15–30 px after remap
rotation between keyframes: 3–15 deg preferred
translation excitation: not directly known,由 visual parallax + IMU accel 判断
```

### Step 3：Multi-Cam Visual Rig SfM / BA

目标：构造 up-to-scale 的 body trajectory 和 landmarks。

状态：

```math
\mathcal{X}_v = \{T^v_{WB_k}, X^v_l\}
```

视觉 BA 目标：

```math
\min_{T^v_{WB_k}, X^v_l}
\sum_{k,c,l}\rho\left(\left\|z_{k,c,l} - \pi_c(T_{C_cB}T^v_{B_kW}X^v_l)\right\|^2_{\Sigma_z}\right)
```

其中 `T^v` 与 `X^v` 仍然是 arbitrary visual scale。

关键点：

- 不要先分别跑两个 monocular initializer 再简单融合轨迹；第一版可以为了 debug 做 per-camera init，但最终应做 **shared body pose BA**。
- 外参 `T_i_c0/T_i_c1` 初始化阶段固定，最多给非常紧的 prior。
- 若使用 remap 到 `ds` 的图像，则 BA 中只使用 virtual `ds` intrinsics，不再使用 X3 offset 原始模型。

可选增强：multi-camera rigid scale consistency。

```text
cam0 和 cam1 分别做 visual SfM → 得到各自 up-to-scale body trajectory
利用已知 T_BC0/T_BC1 对齐 body trajectory → 估计 s0/s1 consistency
```

这个结果不要直接覆盖 IMU scale，而应作为：

```text
1. visual init quality score
2. extrinsic sanity check
3. IMU scale 的 weak prior / post-check
```

### Step 4：Gyro bias 初始化

视觉 BA 给出相邻 keyframe 的 body rotation：

```math
R^v_{B_kB_{k+1}}
```

IMU preintegration 给出：

```math
\Delta R_{k,k+1}(b_g)
```

估计 gyro bias：

```math
\min_{\delta b_g}
\sum_k
\left\|\log\left( (R^v_{B_kB_{k+1}})^T \Delta R_{k,k+1}(b_g^0 + \delta b_g) \right)\right\|^2_{\Sigma_R}
```

原则：

- gyro bias 一定要在 scale/gravity 之前先估；
- gyro bias 错误会污染 visual-IMU rotation alignment，后续 scale 会被迫吸收错误；
- 若视觉旋转来自单个相机很不稳定，可采用 ESKF-style rotation smoothing 或只用高置信 keyframe interval。

### Step 5：线性 inertial alignment

设 visual trajectory 位置为 `p^v_k`，真实 metric 位置为：

```math
p_k = s p^v_k
```

IMU preintegration translational residual：

```math
s(p^v_{k+1}-p^v_k)
= v_k\Delta t_k + \frac{1}{2}g\Delta t_k^2
+ R_k\left(\alpha_{k,k+1} + J_{\alpha b_a}\delta b_a + J_{\alpha b_g}\delta b_g\right)
```

velocity residual：

```math
v_{k+1}-v_k
= g\Delta t_k
+ R_k\left(\beta_{k,k+1} + J_{\beta b_a}\delta b_a + J_{\beta b_g}\delta b_g\right)
```

求解变量：

```math
\mathcal{Y} = \{s, g, v_0, ..., v_N, \delta b_a\}
```

实践上可分两轮：

```text
Round 1: solve s, g, velocities，暂时固定 acc bias
Round 2: 在 Round 1 基础上加入 acc bias correction
Round 3: gravity magnitude tangent refinement，强制 ||g|| = 9.81
```

重要原则：

- `s > 0` 必须硬约束或强 gate；
- `||g||` 必须约束到当地重力大小；
- acc bias 与 gravity 强耦合，初始化窗口太短时不要过度信任 `b_a`；
- low excitation 时 scale 的 condition number 会很差，应拒绝而不是给出看似合理的 scale。

### Step 6：MAP inertial-only refinement

在 visual map / visual poses 已有的情况下，做 ORB-SLAM3 风格的 inertial-only MAP：

变量：

```math
\mathcal{Y}_{MAP}=\{s, R_{WG}, v_k, b_g, b_a\}
```

目标：

```math
\min_{\mathcal{Y}_{MAP}}
\sum_k \|r^{imu}_{k,k+1}\|^2_{\Sigma_{imu}}
+ \|b_g-b_g^0\|^2_{\Sigma_{bg}}
+ \|b_a-b_a^0\|^2_{\Sigma_{ba}}
+ \|\|g\|-9.81\|^2_{\sigma_g}
+ \|s-s_0\|^2_{\sigma_s} \quad \text{optional weak prior}
```

其中：

- visual trajectory 暂时固定或带弱 pose prior；
- IMU covariance 要进入权重，不要用无权重普通 LS；
- scale prior 只在 multi-camera rigid scale 足够可信时使用。

推荐策略：

```text
1. Linear inertial alignment 得到初值
2. MAP inertial-only 优化 5–15 iterations
3. 检查 residual / scale / gravity / bias
4. 失败则继续收集数据，不进入 VIO
```

### Step 7：Apply scale + Full Visual-Inertial BA

通过初始化后：

```math
p_k = s p^v_k,
X_l = s X^v_l
```

然后做 full VI-BA：

```math
\min_{T_{WB_k}, v_k, b_g, b_a, X_l}
\sum r_{visual}^T\Sigma_z^{-1}r_{visual}
+ \sum r_{imu}^T\Sigma_{imu}^{-1}r_{imu}
+ priors
```

第一版建议：

```text
固定 intrinsics
固定 T_i_c 或强先验
优化 pose / velocity / gyro bias / acc bias / landmarks
```

不要在初始化早期同时优化：

```text
intrinsics
camera-camera extrinsic
camera-IMU time offset
rolling shutter
large photometric params
```

否则 scale 错误很容易被其它变量吸收，表现为“初始化成功但后续漂”。

### Step 8：进入 Basalt 滑窗 VIO 后继续监控

初始化不是一次性结束。进入实时 VIO 后，前 5–10 秒仍建议：

```text
继续监控 scale consistency
继续优化 gravity direction
限制 acc bias 快速漂移
若发现 init scale 明显错误，触发 soft reset 或 map similarity correction
```

DM-VIO 的经验是：初始 scale 可能在最初阶段不可完全观测，因此继续在主系统中优化 scale / gravity direction 是合理的系统设计。

---

## 5. No-Overlap 特有的质量门限

### 5.1 Visual quality gates

| 指标 | 建议门限 | 含义 |
|---|---:|---|
| keyframes | ≥ 6–10 | 太少则 scale/gravity 不稳 |
| 初始化窗口 | 2–5 s 起步 | 低激励可扩到 10 s |
| active tracks | 每帧 ≥ 150 total | 两个 camera 合计 |
| per-camera active tracks | ≥ 50–80 | 若某一路退化，可临时降权 |
| median track length | ≥ 4 frames | 低于此值 SfM 不稳 |
| median parallax | ≥ 15–30 px | remap 后像素 |
| triangulated positive depth ratio | ≥ 80–90% | 否则 visual SfM 不可信 |
| reprojection RMSE | < 1–2 px | 取决于 feature noise / remap quality |

### 5.2 Inertial observability gates

| 指标 | 建议处理 |
|---|---|
| `s <= 0` | 直接失败 |
| scale covariance / condition number 太大 | 失败或继续收集数据 |
| `||g||` 偏离 9.81 太多 | 失败或 gravity refinement |
| gyro bias 超出 sensor prior | 失败 |
| acc bias 超出 sensor prior | 降权或失败 |
| IMU residual chi-square 过大 | 检查时间戳、噪声参数、外参、bias |
| scale across sub-windows 不一致 | 失败或继续收集数据 |

### 5.3 No-overlap multi-camera consistency gates

建议额外检查：

```text
1. cam0-only init scale vs cam1-only init scale 是否差异过大
2. cam0/cam1 visual body rotation 是否一致
3. full rig BA residual 是否由某个 camera 主导
4. 单路相机退化时，是否允许使用另一相机先初始化
5. camera-camera extrinsic residual 是否表现为系统性方向误差
```

具体策略：

```text
if cam0 good and cam1 bad:
    用 cam0 + IMU 初始化，cam1 暂不参与或低权重参与
elif cam1 good and cam0 bad:
    用 cam1 + IMU 初始化，cam0 暂不参与或低权重参与
elif both good:
    用 shared-body multi-camera BA 初始化
else:
    继续收集数据 / 请求更强运动激励
```

---

## 6. 失败恢复和重新初始化策略

### 6.1 实时模式

```mermaid
stateDiagram-v2
    [*] --> Collecting
    Collecting --> VisualInit: enough tracks/parallax
    VisualInit --> InertialAlign: visual OK
    VisualInit --> Collecting: visual failed
    InertialAlign --> VIBA: scale/gravity OK
    InertialAlign --> Collecting: inertial failed
    VIBA --> Tracking: VI BA OK
    VIBA --> Collecting: VI BA failed
    Tracking --> SoftReinit: early scale inconsistent
    SoftReinit --> Tracking: correction accepted
    SoftReinit --> Collecting: correction rejected
```

### 6.2 UMI 数据采集的离线友好策略

UMI 数据通常更关注整段 trajectory 和数据质量，不一定要求严格实时。因此可以采用：

```text
1. 在线先输出 tentative trajectory
2. 后台保留前 10–20 秒 raw image + IMU buffer
3. 找到最优初始化窗口后重新初始化
4. 对前段轨迹做 batch repropagation / backfill
5. 标记初始化置信度和 scale covariance
```

这比“必须第 2 秒初始化成功”更适合腕戴采集。

### 6.3 Soft reinitialization

当 VIO 已运行，但发现：

```text
scale 与 IMU 预测持续冲突
acc bias 突然漂移
gravity direction 大幅变化
local BA residual 爆炸
```

可触发 soft reinit：

```text
1. 保留当前 visual map / local features
2. 固定或弱固定最近若干 visual poses
3. 重新求解 inertial-only scale/gravity/bias
4. 若新旧 scale 差异在可接受范围内，应用 Sim(3) correction
5. 否则新建 map，等待 ORB-SLAM3-style map merge / relocalization
```

---

## 7. 与 Basalt 的高层集成建议

### 7.1 推荐模块边界

```text
vio_init/
  InitManager
  InitBuffer
  StaticImuBootstrap
  MultiCamFeatureTrackSelector
  MultiCamVisualRigSfm
  GyroBiasInitializer
  LinearInertialAlignment
  MapInertialOnlyOptimizer
  InitQualityChecker
  VioBootstrapExporter
```

### 7.2 输入输出

输入：

```text
remapped ds images from cam0/cam1
feature tracks / optical flow tracks
IMU samples
Basalt calibration: intrinsics, resolution, T_i_c, IMU noise
```

输出给 Basalt：

```text
initial T_w_i
initial v_w_i
initial gyro bias b_g
initial accel bias b_a
gravity/world alignment
scaled landmarks / inverse depths
initialized marginalization prior, if needed
```

### 7.3 与 Basalt 主链路的关系

```text
Before initialized:
    Basalt optical flow can run
    keyframe/track buffer can run
    backend 不做正式 VIO 或只做 visual-only tentative BA

After initialized:
    scale visual map
    seed VIO states
    start normal Basalt sliding-window optimization
```

### 7.4 与 ORB-SLAM3 LocalMap 管理的关系

ORB-SLAM3 的 Atlas / multi-map 思路适合放在初始化之后：

```text
init failed / tracking lost → start new local map
revisit same scene → place recognition / local map merge
merge 后做 local BA / pose graph correction
```

但 **local map 管理不能替代 VIO 初始化**：

```text
local map 可以减少长期漂移
但 scale/gravity/bias 初值错误会直接污染后端和地图
```

---

## 8. 推荐默认初始化策略

### 第一版主线

```text
1. 使用 remap 后的 Basalt ds virtual cameras
2. 固定 intrinsics 和 T_i_c
3. 使用 multi-camera shared-body visual SfM
4. gyro bias 先估计
5. scale/gravity/velocity 使用 linear inertial alignment
6. 使用 MAP inertial-only refinement
7. full VI-BA 后再进入 Basalt VIO
8. 前 5–10 秒持续 scale/gravity consistency monitor
```

### 第一版不要做

```text
不要在初始化时在线估 intrinsics
不要在初始化时大自由度估 camera-camera extrinsic
不要把 no-overlap rig baseline 当成主 scale 来源
不要仅凭单次 linear solve 就接受 scale
不要低激励场景硬初始化
不要把黑边/无效 remap 区域的 feature 放入 SfM
```

### 可选增强

```text
1. per-camera visual init as diagnostic
2. multi-camera rigid scale as weak prior
3. learned mono-depth prior for low-excitation AR/VR-like startup
4. background batch initializer for UMI offline data
5. ESKF-style gyro bias smoothing for fast wrist motion
```

---

## 9. Codex 讨论清单

和 Codex 看实际代码时，建议按以下问题推进：

1. Basalt 当前初始化入口在哪里？是否已有 visual-only / inertial alignment 阶段？
2. 当前状态里是否显式有 `scale`，还是假定视觉已经 metric？
3. 初始化前是否能获得一段 keyframe-level visual pose graph？
4. multi-camera observations 是否已经以 shared body pose 表达？
5. Basalt calibration 中 `T_i_c` 的方向是否与 initializer 公式一致？
6. IMU preintegration 是否能在 gyro bias 更新后重算？
7. 是否已有 gravity tangent refinement 工具？
8. marginalization prior 在初始化前后如何 reset？
9. remap 后 invalid mask 是否能传给 feature tracker？
10. 初始化失败后 buffer 是否保留，还是直接 reset？
11. 前 10 秒是否允许 background reinitialization / trajectory backfill？
12. ORB-SLAM3 local map 管理接入点是在初始化后，还是用于初始化前的 visual SfM？

---

## 10. 参考资料

1. Carlos Campos et al., **ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM**, arXiv:2007.11898.  
   https://arxiv.org/abs/2007.11898

2. Carlos Campos et al., **Inertial-Only Optimization for Visual-Inertial Initialization**, ICRA 2020 / arXiv:2003.05766.  
   https://arxiv.org/abs/2003.05766

3. Carlos Campos et al., **Fast and Robust Initialization for Visual-Inertial SLAM**, ICRA 2019 / arXiv:1908.10653.  
   https://arxiv.org/abs/1908.10653

4. Tong Qin, Peiliang Li, Shaojie Shen, **VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator**, arXiv:1708.03852.  
   https://arxiv.org/abs/1708.03852

5. OpenVINS Documentation, **InertialInitializer / DynamicInitializer / StaticInitializer**.  
   https://docs.openvins.com/classov__init_1_1InertialInitializer.html  
   https://docs.openvins.com/classov__init_1_1DynamicInitializer.html  
   https://docs.openvins.com/classov__init_1_1StaticInitializer.html

6. Weihan Wang et al., **EDI: ESKF-based Disjoint Initialization for Visual-Inertial SLAM Systems**, arXiv:2308.02670.  
   https://arxiv.org/abs/2308.02670

7. Changshi Mu et al., **A Robust and Efficient Visual-Inertial Initialization with Probabilistic Normal Epipolar Constraint**, arXiv:2410.19473.  
   https://arxiv.org/abs/2410.19473

8. Lukas von Stumberg and Daniel Cremers, **DM-VIO: Delayed Marginalization Visual-Inertial Odometry**, arXiv:2201.04114.  
   https://arxiv.org/abs/2201.04114

9. Lintong Zhang et al., **Balancing the Budget: Feature Selection and Tracking for Multi-Camera Visual-Inertial Odometry**, arXiv:2109.05975.  
   https://arxiv.org/abs/2109.05975

10. Huai Yu et al., **MCVO: A Generic Visual Odometry for Arbitrarily Arranged Multi-Cameras**, arXiv:2412.03146.  
    https://arxiv.org/abs/2412.03146

11. Yueteng Yang et al., **Sphere-VIO: Fast and Robust Visual-Inertial Odometry via Unified Spherical Representation for Heterogeneous Multi-Camera Systems**, arXiv:2606.29910.  
    https://arxiv.org/abs/2606.29910

12. Ze Wang et al., **LF-VIO: A Visual-Inertial-Odometry Framework for Large Field-of-View Cameras with Negative Plane**, arXiv:2202.12613.  
    https://arxiv.org/abs/2202.12613

13. Yunwen Zhou et al., **Learned Monocular Depth Priors in Visual-Inertial Initialization**, arXiv:2204.09171.  
    https://arxiv.org/abs/2204.09171

14. Vladyslav Usenko et al., **Visual-Inertial Mapping with Non-Linear Factor Recovery / Basalt**, arXiv:1904.06504.  
    https://arxiv.org/abs/1904.06504

15. Basalt headers documentation, **DoubleSphereCamera / Calibration**.  
    https://vladyslavusenko.gitlab.io/basalt-headers/classbasalt_1_1DoubleSphereCamera.html  
    https://vladyslavusenko.gitlab.io/basalt-headers/structbasalt_1_1Calibration.html

16. Insta360 X3 NDA 参数文档：timestamp、offset、投影模型、分辨率转换。  
    本项目本地文件：`Insta360全景相机参数说明（需签订 NDA）.pdf`
