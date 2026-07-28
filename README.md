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
  --x3-downsample 2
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

Run AprilTag detection, VIO, mapper, and final left/right map alignment as one
fail-fast serial pipeline:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.mcap \
  --apriltag-tag-size 100:0.25 \
  --apriltag-tag-size 102:0.45
```

MCAP can also run only one side with `--sensor-group left` or
`--sensor-group right`. A single INSV requires the side explicitly:

```bash
python3 scripts/run_x3_mcap_dual_pipeline.py \
  --dataset-path /path/to/recording.insv \
  --sensor-group left
```

The X3 pipeline defaults to feature-only marg-data. At every VIO keyframe it
runs the same Mapper detector and oriented BRIEF-256 descriptor extractor, then
stores only float32 2D coordinates/orientations and 32-byte descriptors in the versioned
`marg-data/features/*.cereal` records. Mapper consumes these records directly,
so the image detection stage is not repeated. Feature-only Mapper runs are
headless and reuse the pipeline AprilTag cache because no source pixels remain.

The X3 effective config also enables a bounded descriptor LocalMap in VIO. After
sliding-window optimization, only landmarks passing observation, parallax,
reprojection, and descriptor-consistency checks become fixed local points.
Projected descriptor matches are PnP-RANSAC filtered and added as robust pose
factors. These factors remain active in online VIO, while the recursive prior
exported to Mapper excludes them by default so Mapper does not count the same
image evidence through both descriptor LocalMap and its own feature tracks.
Set `config.vio_feature_localmap_include_in_mapper_marg` to `true` only for
legacy A/B comparison, or use `--disable-vio-feature-localmap` to disable the
online LocalMap entirely. Mapper runs a Tag-first bootstrap when
`config.mapper_apriltag_bootstrap_enabled` is true: it fixes the most-observed
tag to remove the global gauge, replaces correlated marginalized relative-pose
factors with an adjacent-keyframe chain, and optimizes poses and tags before
visual matching. It then builds a low-weight temporal visual seed, applies
pose-guided BoW loop matching, and runs robust joint visual/AprilTag/prior BA.
The `mapper_apriltag_joint_*`, `mapper_prior_huber_thresh`,
`mapper_bootstrap_chain_*`, `mapper_temporal_match_neighbors`,
`mapper_pose_guided_epipolar_threshold`, `mapper_loop_*`, and
`mapper_visual_seed_weight` config keys expose the corresponding weights and
gates. Use
`--marg-image-format jpeg --marg-jpeg-quality 1..100` when later image display or
mask annotation is required, or `--marg-image-format raw` for the legacy pixel
exact representation. Direct `basalt_vio` invocations still default to `raw`;
pass `--marg-image-format features` explicitly to omit images.

For INSV, the exporter uses the same centered calibration crop, KB4 fitting
parameters, physical camera order (`cam0=back`, `cam1=front`), IMU noise, and
`T_imu_cam` camera-to-IMU convention as the MCAP path. INSV runs disable
feature masks and override both VIO initialization and mapper AprilTag side
lengths to 0.5 m; use `--insv-tag-size-m` only for a different recording setup. Decoded 720x720 JPEGs
are kept in a fingerprinted `.basalt_x3_cache` entry next to the INSV and are
reused on later runs. Use `--x3-export-cache-root` to relocate it or
`--rebuild-export-cache` to regenerate it. Each completed side writes
`<run>/<side>/session.json`; map alignment runs only when both MCAP sides are
selected.

Visualize a completed single session (mapper landmarks, trajectory, and the two
synchronized JPEG cameras) with:

```bash
basalt_map_alignment_gui \
  --session /path/to/result/YYYYMMDD-HHMMSS/left/session.json
```

The defaults match the dual no-overlap setup: configuration
`data/x3_dual_no_overlap_vio_config.json`, camera order `back,front`, resize
ratio `0.375`, downsample `2`, and VIO start frame `100`. The executables are
loaded from `build/system-relwithdebinfo`; use `--binary-dir` to select another
build directory.

The parameterized left/right AprilTag caches are stored next to the MCAP and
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
selected side run directories, mapper maps, full-rate trajectories, session
manifests, per-stage logs, and `pipeline_summary.json`. A dual MCAP run also
contains the final `map_alignment` outputs. The summary records cache paths. Use
`--output-root` to change the parent directory while retaining the timestamped
run directory.

Map alignment uses common AprilTags and 3D-to-3D landmark matches for
initialization. When common tags are available it also builds symmetric
left-2D/right-3D and right-2D/left-3D constraints, rejects them with a
12-pixel initial reprojection gate, and jointly refines
`T_world_left_from_world_right`. The total AprilTag reprojection group has 20
times the weight of the normalized ordinary-feature group by default; both use
Huber losses. Use `--apriltag-weight`, `--feature-reprojection-gate-px`,
`--feature-huber-px`, and `--feature-inlier-px` to override these defaults.
Without common tags, alignment retains the existing 3D-to-3D RANSAC path.
`alignment.json` reports the two 2D-to-3D directions separately and records the
effective weights and thresholds.

`basalt_map_align` also writes `evaluation_metrics.json` and
`evaluation_metrics.md`. The versioned JSON and English Markdown report contain
left/right full-rate trajectory continuity from an SE(3) constant-velocity
model, per-side AprilTag self-reprojection consistency, and bidirectional
cross-map AprilTag reprojection. Self-reprojection uses the final native
trajectory for each side with a 1 microsecond observation timestamp tolerance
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
remains the input to dual-session map alignment. Mapper auto-discovers the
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

For `x3_mcap`, `basalt_vio` discovers masks next to the file passed with `--config-path` using the names `feature_mask_left_back.png`, `feature_mask_left_front.png`, `feature_mask_right_back.png`, and `feature_mask_right_front.png`. It selects the sensor group and orders the two paths according to `--x3-mcap-sensor-group` and `--x3-mcap-camera-order`. When both selected files exist they override mask paths from the config; when neither exists the config is unchanged, while a partial pair is treated as an error. Loaded masks are shown in the VIO image views as a subtle translucent orange overlay. Pass the same sensor group and camera order to `basalt_mapper`; the dual-sensor pipeline does this automatically. `basalt_map_align` needs no mask input because it consumes the already-filtered mapper maps and does not detect new image features.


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
the Insta360 metadata runtime, the dual-pipeline script, its default config,
and the four X3 feature masks. Other shared libraries are loaded from the same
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
