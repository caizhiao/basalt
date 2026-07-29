[![pipeline status](https://gitlab.com/VladyslavUsenko/basalt/badges/master/pipeline.svg)](https://gitlab.com/VladyslavUsenko/basalt/commits/master)

## Basalt
For more information see https://vision.in.tum.de/research/vslam/basalt

![teaser](doc/img/teaser.png)

This project contains tools for:
* Camera, IMU and motion capture calibration.
* Visual-inertial odometry and mapping.
* Simulated environment to test different components of the system.

Some reusable components of the system are available as a separate [header-only library](https://gitlab.com/VladyslavUsenko/basalt-headers) ([Documentation](https://vladyslavusenko.gitlab.io/basalt-headers/)).

There is also a [Github mirror](https://github.com/VladyslavUsenko/basalt-mirror) of this project to enable easy forking.

## Related Publications
Visual-Inertial Odometry and Mapping:
* **Visual-Inertial Mapping with Non-Linear Factor Recovery**, V. Usenko, N. Demmel, D. Schubert, J. Stückler, D. Cremers, In IEEE Robotics and Automation Letters (RA-L) [[DOI:10.1109/LRA.2019.2961227]](https://doi.org/10.1109/LRA.2019.2961227) [[arXiv:1904.06504]](https://arxiv.org/abs/1904.06504).

Calibration (explains implemented camera models):
* **The Double Sphere Camera Model**, V. Usenko and N. Demmel and D. Cremers, In 2018 International Conference on 3D Vision (3DV), [[DOI:10.1109/3DV.2018.00069]](https://doi.org/10.1109/3DV.2018.00069), [[arXiv:1807.08957]](https://arxiv.org/abs/1807.08957).

Calibration (demonstrates how these tools can be used for dataset calibration):
* **The TUM VI Benchmark for Evaluating Visual-Inertial Odometry**, D. Schubert, T. Goll,  N. Demmel, V. Usenko, J. Stückler, D. Cremers, In 2018 International Conference on Intelligent Robots and Systems (IROS), [[DOI:10.1109/IROS.2018.8593419]](https://doi.org/10.1109/IROS.2018.8593419), [[arXiv:1804.06120]](https://arxiv.org/abs/1804.06120).

Calibration (describes B-spline trajectory representation used in camera-IMU calibration):
* **Efficient Derivative Computation for Cumulative B-Splines on Lie Groups**, C. Sommer, V. Usenko, D. Schubert, N. Demmel, D. Cremers, In 2020 Conference on Computer Vision and Pattern Recognition (CVPR), [[DOI:10.1109/CVPR42600.2020.01116]](https://doi.org/10.1109/CVPR42600.2020.01116), [[arXiv:1911.08860]](https://arxiv.org/abs/1911.08860).

Optimization (describes square-root optimization and marginalization used in VIO/VO):
* **Square Root Marginalization for Sliding-Window Bundle Adjustment**, N. Demmel, D. Schubert, C. Sommer, D. Cremers, V. Usenko, In 2021 International Conference on Computer Vision (ICCV), [[arXiv:2109.02182]](https://arxiv.org/abs/2109.02182)


## Installation
### Binary installation from GitLab releases (Ubuntu 22.04+ amd64, MacOS 26+ arm64)
Install the latest published release into `~/.local`:
```
curl -LsSf https://gitlab.com/VladyslavUsenko/basalt/-/raw/master/scripts/install.sh | sh
```
The installer places binaries in `~/.local/bin`, libraries in `~/.local/lib`, and data files in `~/.local/etc/basalt`.

### Source installation (X3-first presets)
The default presets are system-first and build the trimmed X3 workflow: `basalt_x3_export`, `basalt_vio`, and the X3 offset/remap tests. The project Dockerfile installs these dependencies into the system prefix and builds a minimal OpenCV 4.12.0 from source for the X3 workflow. For a manual system-first environment, install CMake (>= 3.24), Ninja, a C++ compiler, and compatible system development packages for OpenCV, TBB, Pangolin, Eigen, fmt, spdlog, CLI11, magic-enum, nlohmann-json, opengv, GTest, basalt-headers, and InstaMetadataSDK.
```
git clone --recursive https://gitlab.com/VladyslavUsenko/basalt.git
cd basalt

cmake --preset relwithdebinfo
cmake --build --preset relwithdebinfo -j8
ctest --preset relwithdebinfo
```

If system packages are not available in the current container, use the vcpkg fallback preset. The fallback keeps the same X3-only target set but lets vcpkg provide dependencies.
```
# If you cloned without --recursive, fetch the vcpkg submodule:
# git submodule update --init thirdparty/vcpkg
# ./thirdparty/vcpkg/bootstrap-vcpkg.sh -disableMetrics

cmake --preset vcpkg-x3-relwithdebinfo
cmake --build --preset vcpkg-x3-relwithdebinfo -j8
ctest --preset vcpkg-x3-relwithdebinfo
```

Full upstream-style tools, datasets, tests, RealSense support, and double template instantiations are disabled by default. For compatibility work, configure `vcpkg-full-relwithdebinfo` or turn off `BASALT_X3_ONLY` explicitly.

On macOS, build the release preset and then package the release artifact:
```
cmake --preset release
cmake --build --preset release -j8
./scripts/package_macos_release.sh <tag>
```

## Usage
* [Camera, IMU and Mocap calibration. (TUM-VI, Euroc, UZH-FPV and Kalibr datasets)](doc/Calibration.md)
* [Visual-inertial odometry and mapping. (TUM-VI and Euroc datasets)](doc/VioMapping.md)
* [Visual odometry (no IMU). (KITTI dataset)](doc/Vo.md)
* [Simulation tools to test different components of the system.](doc/Simulation.md)
* [Batch evaluation tutorial (ICCV'21 experiments)](doc/BatchEvaluation.md)

### X3 MCAP AprilTag detection cache

When `config.vio_apriltag_localmap_enabled` is enabled, precompute a cache with the same MCAP image-layout arguments used by `basalt_vio`:

```bash
basalt_apriltag_cache \
  --dataset-type x3_mcap \
  --dataset-path /path/to/recording.mcap \
  --config-path /path/to/vio_config.json \
  --x3-mcap-sensor-group right \
  --x3-mcap-camera-order back,front \
  --x3-mcap-resize-ratio 0.375 \
  --x3-downsample 1
```

The cache is written next to the MCAP with a parameterized filename. `basalt_vio` derives and validates the same path automatically. Use `--output-path` in the cache tool and `--apriltag-cache-path` in VIO only when an explicit override is needed.

For recordings containing different physical tag sizes, declare every usable tag ID explicitly:

```bash
basalt_apriltag_cache \
  --dataset-type x3_mcap \
  --dataset-path /path/to/recording.mcap \
  --config-path /path/to/vio_config.json \
  --x3-mcap-sensor-group left \
  --tag-size 100:0.25 \
  --tag-size 102:0.45
```

This creates `<cache>.tag_sizes.json`. The cache stage compares same-frame corner-perimeter ratios with the configured physical-size ratio and fails on a well-observed mismatch. VIO and Mapper load that manifest and use the matching side length for each ID. Once a manifest is active, detected IDs absent from it are ignored; the legacy single `vio_init_apriltag_size_m` value is used only when no manifest is supplied.

### X3 MCAP / single-INSV mapping pipeline

Run AprilTag detection, VIO, mapper, and final multi-camera map alignment as one
fail-fast serial pipeline. MCAP sensor groups are discovered from their IMU,
CameraInfo, and H.264 topics; when `head`, `left`, and `right` are present, all
three are processed and aligned into the Head map frame:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.mcap \
  --apriltag-tag-size 100:0.25 \
  --apriltag-tag-size 102:0.45
```

MCAP can also select one group with `--sensor-group head`, `left`, or `right`,
or explicitly select `both`/`all`. Limit a diagnostic run by actual MCAP image
timestamps with `--max-duration-s`; the interval starts at the effective
`--start-frame` after `--x3-downsample` and excludes a frame exactly on the end
boundary:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.mcap \
  --sensor-group left \
  --start-frame 800 \
  --max-duration-s 30
```

The default `--max-duration-s 0` processes all remaining data. A nonzero
duration is currently supported only for MCAP. A single INSV requires the wrist
side:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.insv \
  --sensor-group left
```

The X3 pipeline defaults to feature-only marginalization data and enables a
VIO-driven lightweight Mapper backend. At marginalization time VIO exports a
versioned sidecar containing only tracks that passed its observation, parallax,
reprojection, descriptor-consistency, and track-level static-weight gates. Each
record keeps the host camera frame, frozen camera-frame 3D point, medoid
BRIEF-256 descriptor, static weight, and all accepted observations. Mapper must
load one valid sidecar packet for every marginalization record in
`vio_pose_graph` mode; missing or incompatible packets fail explicitly instead
of silently falling back to independently detected features.

Mapper keeps these VIO landmarks frozen and optimizes poses only. The temporal
backbone comes from the VIO marginalization covariance chain, so short low-light
or dynamic intervals stay tied to the inertial estimate. Long-range descriptor
candidates are verified by generalized-camera PnP-RANSAC and must produce a
consistent correction for several consecutive keyframes before becoming robust
loop factors. AprilTags remain optional absolute pose anchors. Map-point visual
BA is intentionally skipped in this mode, preventing dynamic points from
pulling both landmark positions and poses away from VIO. The legacy joint
visual BA backend remains available with
`config.mapper_backend_mode=legacy_full_ba`.

The default `data/x3_dual_no_overlap_vio_config.json` is the 25.6 cm
room profile used by the packaged pipeline. It accepts every valid Tag ID from
both cameras; there is no ID allowlist. A newly encountered Tag enters the fixed
VIO local map only after five geometrically consistent, distinct timestamps
within one second. Simultaneous cam0/cam1 detections count as one registration
frame, while both observations remain active after registration. The resulting
`apriltag_localmap_registry.json` records the registration source, timestamp,
per-camera confirmation counts, and `T_w_tag`
(`T_w_tag = T_w_i * T_i_c * T_c_tag`). Canonical-tag selection remains disabled.
`data/x3_room_0256_vio_config.json` mirrors this behavior as a development
reference but is not required by the release package.

The main controls are `config.vio_mapper_track_export_enabled`,
`config.vio_mapper_export_min_static_weight`,
`config.mapper_backend_mode`, and `config.mapper_loop_*`. The X3 high-dynamic
profile uses a four-point PnP minimum because this data contains only about nine
usable frozen VIO points per camera frame on average; it compensates with four
consecutive correction confirmations. Use `--disable-vio-feature-localmap` to
disable both the online descriptor LocalMap and the dependent VIO track export,
which also selects the legacy Mapper backend. Use
`--marg-image-format jpeg --marg-jpeg-quality 1..100` when later image display is
required, or `--marg-image-format raw` for the legacy pixel-exact
representation. Direct `basalt_vio` invocations still default to `raw`; pass
`--marg-image-format features` explicitly for the lightweight backend.


For INSV, the exporter uses the same centered calibration crop, KB4 fitting
parameters, physical camera order (`cam0=back`, `cam1=front`), IMU noise, and
`T_imu_cam` camera-to-IMU convention as the MCAP path. INSV runs disable
feature masks and override both VIO initialization and mapper AprilTag side
lengths to 0.5 m; use `--insv-tag-size-m` only for a different recording setup. Decoded 720x720 JPEGs
are kept in a fingerprinted `.basalt_x3_cache` entry next to the INSV and are
reused on later runs. Use `--x3-export-cache-root` to relocate it or
`--rebuild-export-cache` to regenerate it. Each completed group writes
`<run>/<group>/session.json`; map alignment runs whenever at least two MCAP
groups are selected.

Visualize a completed single session (mapper landmarks, trajectory, and the two
synchronized JPEG cameras) with:

```bash
basalt_map_alignment_gui \
  --session /path/to/result/YYYYMMDD-HHMMSS/left/session.json
```

The defaults match the dual no-overlap setup: configuration
`data/x3_dual_no_overlap_vio_config.json`, camera order `back,front`, resize
ratio `0.375`, downsample `1` (full frame rate), and VIO start frame `800`. The executables are
loaded from `build/system-relwithdebinfo`; use `--binary-dir` to select another
build directory.

The parameterized per-group AprilTag caches are stored next to the MCAP and
reused across pipeline invocations. The cache tool validates an existing
cache and resumes an incomplete one; the pipeline does not pass `--overwrite`.

For `x3_mcap`, the VIO config can override the continuous-time IMU noise
parameters from either an external or automatically generated calibration:

```json
"config.x3_mcap_imu_noise": {
  "accel_noise_std": [0.1, 0.1, 0.1],
  "gyro_noise_std": [0.01, 0.01, 0.01],
  "accel_bias_std": [0.005, 0.005, 0.005],
  "gyro_bias_std": [0.0002, 0.0002, 0.0002]
}
```

All four three-axis arrays are required when the object is present and every
value must be finite and positive. The values follow the Kalibr continuous-time
noise convention. The IMU update rate is still estimated from the MCAP
timestamps at runtime. If the object is omitted, the calibration values are
used unchanged.

Each invocation creates `<dataset directory>/result/YYYYMMDD-HHMMSS/` with the
selected group run directories, mapper maps, full-rate trajectories, session
manifests, per-stage logs, and `pipeline_summary.json`. A multi-group MCAP run
also contains the final `map_alignment` outputs. The summary records detected
groups, the alignment reference, and cache paths. Use
`--output-root` to change the parent directory while retaining the timestamped
run directory.

Map alignment uses common AprilTags and 3D-to-3D landmark matches for
initialization. For a three-group run, Head is the fixed reference and the
solver estimates `T_world_head_from_world_left` and
`T_world_head_from_world_right`; the Head trajectory is therefore unchanged.
Each pair uses the existing robust 3D and bidirectional 2D-to-3D refinement,
with a 12-pixel initial feature reprojection gate and Huber losses.
`alignment.json` records each transform and its pairwise quality metrics, while
the aligned trajectories and merged point cloud share the Head world frame.

`basalt_map_align` also writes `evaluation_metrics.json` and
`evaluation_metrics.md`. The versioned JSON and English Markdown report contain
each pair's full-rate trajectory continuity from an SE(3) constant-velocity
model, per-group AprilTag self-reprojection consistency, and bidirectional
cross-map AprilTag reprojection. Self-reprojection uses each final native
trajectory with a 1 microsecond observation timestamp tolerance
and is a drift proxy, not independent trajectory ground truth. Reprojection
summaries are provided overall, per camera, and per tag with percentiles and
fixed pixel histograms. Missing metrics are reported as unavailable without
changing map alignment success. Use `--smoothness-max-dt-factor` to change the
default 1.5 time-gap rejection factor.

For `x3_mcap`, `basalt_vio` writes `image_timestamps_ns.txt` into the run
directory during its initial MCAP traversal. The file contains the strictly
increasing nanosecond timestamps shared exactly by both selected cameras across
the whole MCAP, before VIO downsampling and independently of `--start-frame`.

Mapper keeps VIO and keyframe BA at their existing rate (typically 30 Hz). After
keyframe BA it fits the robust split translation/orientation B-spline to the
mapper-corrected VIO-rate trajectory, then evaluates that same continuous motion
model at the timestamps from `image_timestamps_ns.txt`. Target timestamps are
not optimization variables and do not increase VIO or BA computation. Map poses
and landmarks are not changed. Short trajectory segments, or
`--disable-trajectory-smoothing`, use linear translation plus SO(3) geodesic
interpolation. Samples outside trajectory support or across a source gap larger
than `--trajectory-smoothing-max-dt-factor` are omitted and counted. The
image-rate output also drops an unstable startup prefix by finding the first
one-second continuous window without a constant-velocity residual above 3 cm or
3 degrees. Use `--disable-trajectory-startup-trimming` to retain the prefix,
or the `--trajectory-startup-*` options to adjust the window and thresholds.
Short trajectories and trajectories without a qualifying window are retained
and reported explicitly instead of being emptied.

`mapper_vio_rate_trajectory.txt` contains the smoothed mapper-corrected
source-rate trajectory. `mapper_full_trajectory.txt` contains the image-rate trajectory and
remains the input to multi-session map alignment. Mapper auto-discovers the
timestamp file beside `--marg-data`; `--image-timestamps` selects one explicitly.
If auto-discovery finds no file, mapper preserves backward compatibility by
writing both trajectories at the VIO rate. `mapper_trajectory_smoothing.json`
uses format v2 and records smoothing convergence and residual metrics together
with the resampling method, requested/written counts, and skipped boundary/gap
counts. The `--trajectory-smoothing-*` options expose knot interval, pose and
keyframe observation scales, acceleration scales, robust thresholds, iteration
count, and gap factor. The continuous spline is authoritative for both VIO-rate and image-rate
outputs. Optimized mapper keyframes remain quadratic soft observations rather
than hard sample replacements, so isolated keyframe corrections cannot create
output trajectory spikes. Acceleration regularization is quadratic by default;
set `--trajectory-smoothing-accel-huber-delta` above zero only when robust
acceleration tails are explicitly desired. This intentionally permits a small
AprilTag reprojection compromise in exchange for lower constant-velocity
residuals and does not claim raw-IMU residual consistency.

`mapper_apriltag_reprojection_diagnostics.json` and `.csv` report the same raw
pixel reprojection statistics at the VIO baseline, accepted Mapper iterations,
final BA stages, and recovered/smoothed trajectories. Statistics are not gated
or robustified and include overall, per-camera, per-tag, and VIO-common-tag
views. `--vio-apriltag-corners` overrides the automatically discovered
`apriltag_localmap_corners.csv`; a missing baseline is reported without
disabling Mapper diagnostics.

### Dynamic foreground feature masks

For wrist-mounted X3 recordings, annotate gripper, arm, and operator regions on the remapped images before rerunning VIO and Mapper:

```bash
basalt_feature_mask \
  --marg-data /path/to/basalt_vio-run/marg-data \
  --base-config data/x3_dual_no_overlap_vio_config.json \
  --output-config /path/to/vio_masked.json \
  --camera-order back,front
```

Left click adds vertices; right click closes a polygon. Use `n`/`p` for sampled frames, `c` for camera, `u` to undo a vertex, `x` to delete the latest polygon, and `s` to save. Saving writes `feature_mask_back.png` and `feature_mask_front.png` next to the output config. White pixels are excluded and black pixels are retained; the configured margin is baked into the PNG files. The output config stores only the two relative mask image paths, which apply to both optical-flow tracks and Mapper features. `config.vio_reprojection_outlier_threshold_px` optionally adds a pre-optimization IMU-predicted reprojection gate; `0` disables it, and `5` then `3` pixels are the recommended A/B candidates. AprilTag observations are not masked.

For `x3_mcap`, `basalt_vio` discovers masks next to the file passed with
`--config-path` using `feature_mask_<group>_back.png` and
`feature_mask_<group>_front.png`, where `<group>` is `left`, `head`, or `right`.
It selects the sensor group and orders the paths according to
`--x3-mcap-sensor-group` and `--x3-mcap-camera-order`. A complete pair overrides
the config; no pair leaves it unchanged, and a partial pair is an error. Loaded
masks are shown as a translucent orange overlay. Pass the same group and camera
order to `basalt_mapper`; the multi-sensor pipeline does this automatically.


### Multi-map alignment

Map alignment requires at least two geometrically consistent common AprilTags.
It initializes every mapper world frame from the shared tags, projects frozen
3D VIO landmarks into the other maps, and matches BRIEF descriptors only inside
the resulting image-space search windows. A single global optimization keeps
the reference group fixed while jointly refining the other group SE3 transforms
and one shared pose per tag using robust 3D-to-2D and tag-corner reprojection
errors. There is no BoW, unrestricted cross-image matching, 3D-to-3D RANSAC, or
tag-less fallback in this path. Multi-map output uses
`basalt_multi_map_alignment_v3` and reports per-direction projective inliers.

### Map alignment GUI video export

Inspect an aligned left/right map with synchronized X3 images:

```bash
basalt_map_alignment_gui \
  --alignment-dir /path/to/map_alignment \
  --mcap /path/to/recording.mcap
```

The initial 3D camera is framed from the two AprilTags toward the left/right
wrist trajectories. If an alignment contains more than two tags, select the
framing pair with `--view-tag-ids ID1 ID2`. Adjust the camera with the mouse and
`ui.fov_deg`, or restore the computed view with `ui.reset_auto_view`.

`ui.follow_head` uses a top-down, head-centered view. It maps the optical
camera axes (+X right, +Y down, +Z forward) to origin axes (+X forward, +Y
left, +Z up), then retains only world-Z yaw, so head roll and pitch do not tilt
the view. Enabling it preserves the current camera distance as the top-down
height. `ui.follow_left` and `ui.follow_right` retain their camera-frame behavior.

Map feature points are hidden by default (`ui.show_points=false`) and therefore
are not included in video exports unless explicitly enabled. Set
`ui.video_path` and click `ui.export_mp4` to render the complete GUI from the
current frame to the end of the common timeline. Export is offline and does not
drop frames when rendering is slower than playback. The default output is
`<alignment-dir>/map_alignment.mp4`; existing output or sidecar files are never
overwritten. A successful export also writes `<video>.json` with the camera
matrices, FOV, display settings, timing, codec, and source paths. Use
`ui.cancel_export` to discard an in-progress temporary output.

### VIO trajectory smoothness GUI

Inspect one VIO trajectory together with the synchronized front/back images from one X3 sensor group:

```bash
basalt_vio_trajectory_gui \
  --trajectory /path/to/trajectory.txt \
  --mcap /path/to/recording.mcap \
  --sensor-group left
```

The GUI colors translation jumps red, rotation jumps magenta, and simultaneous jumps yellow. It also shows translation and rotation prediction-residual plots and provides previous/next jump navigation. The default thresholds are 0.03 m and 3 degrees; change them with `--translation-jump-threshold-m`, `--rotation-jump-threshold-deg`, or the live GUI controls. Use `--cache-dir` to reuse the indexed H264 streams and `--validate-only` to check trajectory/image synchronization without opening a window.

### VIO smoothness parameter sweep

Use the masked trajectory as the baseline and run single-variable VIO experiments:

```bash
python3 scripts/run_vio_smoothness_sweep.py \
  --dataset /path/to/recording.mcap \
  --baseline-run /path/to/basalt_vio-baseline \
  --base-config data/x3_dual_no_overlap_vio_config.json \
  --output-root /path/to/vio_smoothness_sweep \
  --sensor-group left \
  --camera-order back,front
```

The default sweep tests AprilTag local-map removal and robust weighting, a five-state
window, 8/5/3 pixel predicted-reprojection gates, visual observation standard
deviation 0.7, and camera timestamp offsets of -10/-5/+5/+10 ms. The dataset start frame is inherited from the baseline run.
Every generated config and complete VIO command is saved with the run. Results are checkpointed after every experiment. A failed experiment is recorded with its exit code and log path, then the sweep continues; failed experiments are excluded from candidate selection. Reusing the same output root resumes completed experiments and reruns incomplete ones. Candidate selection requires
a 20% reduction in translation P99 or 3 cm/3 degree jump clusters while limiting
rotation P99 degradation to 5%, connected-keypoint loss to 20%, runtime to 2x, and
reprojection-gate rejection rate to 10%.

After the coarse timestamp sweep, rerun only the offsets within 2 ms of the best
coarse result at 1 ms spacing. Existing completed experiment directories are reused:

```bash
python3 scripts/run_vio_smoothness_sweep.py \
  --dataset /path/to/recording.mcap \
  --baseline-run /path/to/basalt_vio-baseline \
  --output-root /path/to/vio_time_offset_fine \
  --variants '' \
  --time-offsets-ms=-7,-6,-5,-4,-3
```

The output `sweep_summary.json` contains every acceptance check, while
`sweep_summary.csv` contains the main smoothness, tracking-quality, rejection-rate,
and runtime ratios. The legacy JSON keys `config.vio_outlier_threshold` and
`config.vio_filter_iteration` are intentionally not used by this VIO backend;
use `config.vio_reprojection_outlier_threshold_px` for the active pre-optimization
gate.

## Device support
* [Tutorial on Camera-IMU and Motion capture calibration with Realsense T265.](doc/Realsense.md)

## Licence
The code is provided under a BSD 3-clause license. See the LICENSE file for details.
Note also the different licenses of thirdparty code.

Some improvements are ported back from the fork
[granite](https://github.com/DLR-RM/granite) (MIT license).

### Linux X3 pipeline package

From the Basalt Ubuntu 22.04 Docker environment, configure, build, verify, and
archive the X3 dual-sensor runtime with one command:

```bash
./scripts/package_linux_x3_pipeline.sh
```

The default package is `RelWithDebInfo`. Use `--build-type Release` for a
Release build, and optionally pass `--version VERSION`. Archives and their
SHA256 files are written under `build/packages/`. The archive contains the five
required executables (including `basalt_map_alignment_gui`), `libbasalt.so`,
the Insta360 metadata runtime, the dual-pipeline script, its room-ready default
config, and the four X3 feature masks. Packaging fails if the installed default
config does not enable the expected 25.6 cm, dual-camera, no-allowlist online
Tag registration profile. Other shared libraries are loaded from the same
Docker image in which the package was built.

After extracting the archive, run the pipeline directly from its root:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.mcap
```

The packaged executables use relative runtime library paths and do not require
`LD_LIBRARY_PATH`. Launch the alignment GUI separately after the pipeline has
completed:

```bash
bin/basalt_map_alignment_gui \
  --alignment-dir /path/to/result/YYYYMMDD-HHMMSS/map_alignment \
  --mcap /path/to/recording.mcap
```

The GUI requires the Docker container to have access to a display and OpenGL
context. `--validate-only` checks the alignment and MCAP inputs without opening
a window.
