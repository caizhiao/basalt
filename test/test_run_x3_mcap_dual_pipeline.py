import json
import stat
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_x3_mcap_dual_pipeline as pipeline  # noqa: E402


class X3McapDualPipelineTest(unittest.TestCase):
    def make_options(self, root: Path) -> pipeline.PipelineOptions:
        dataset = root / "recording.mcap"
        config = root / "config.json"
        binary_dir = root / "bin"
        dataset.touch()
        config.write_text("{}\n", encoding="utf-8")
        binary_dir.mkdir()
        for name in (
            "basalt_apriltag_cache",
            "basalt_vio",
            "basalt_mapper",
            "basalt_map_align",
        ):
            binary = binary_dir / name
            binary.touch()
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        return pipeline.PipelineOptions(
            dataset_path=dataset.resolve(),
            config_path=config.resolve(),
            binary_dir=binary_dir.resolve(),
            output_root=(root / "result").resolve(),
            repo_root=root.resolve(),
            camera_order="back,front",
            resize_ratio=0.375,
            downsample=2,
            start_frame=100,
        )

    def make_insv_options(self, root: Path) -> pipeline.PipelineOptions:
        dataset = root / "recording.insv"
        config = root / "config.json"
        binary_dir = root / "bin"
        dataset.touch()
        config.write_text("{}\n", encoding="utf-8")
        binary_dir.mkdir()
        for name in (
            "basalt_x3_export",
            "basalt_apriltag_cache",
            "basalt_vio",
            "basalt_mapper",
        ):
            binary = binary_dir / name
            binary.touch()
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        return pipeline.PipelineOptions(
            dataset_path=dataset.resolve(),
            config_path=config.resolve(),
            binary_dir=binary_dir.resolve(),
            output_root=(root / "result").resolve(),
            repo_root=root.resolve(),
            camera_order="back,front",
            resize_ratio=0.375,
            downsample=2,
            start_frame=100,
            sensor_group="left",
            export_cache_root=(root / "cache").resolve(),
        )

    def test_default_binary_dir_prefers_complete_packaged_bin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packaged_bin = root / "bin"
            packaged_bin.mkdir()
            for name in pipeline.PIPELINE_BINARY_NAMES:
                (packaged_bin / name).touch()

            self.assertEqual(pipeline.default_binary_dir(root), packaged_bin)

    def test_default_binary_dir_falls_back_for_source_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            (root / "bin" / "basalt_vio").touch()

            self.assertEqual(
                pipeline.default_binary_dir(root),
                root / "build/system-relwithdebinfo",
            )

    def test_create_run_directory_adds_collision_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = pipeline.create_run_directory(root, "20260716-123456")
            second = pipeline.create_run_directory(root, "20260716-123456")

            self.assertEqual(first.name, "20260716-123456")
            self.assertEqual(second.name, "20260716-123456-01")

    def test_commands_keep_sensor_groups_and_cache_paths_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            options = self.make_options(Path(directory))
            left_cache = pipeline.default_apriltag_cache_path(options, "left")
            right_cache = pipeline.default_apriltag_cache_path(options, "right")

            self.assertEqual(
                left_cache.name,
                "recording.apriltag_detections.x3_mcap.left."
                "back-front.r0p375.d2.csv",
            )
            self.assertEqual(
                right_cache.name,
                "recording.apriltag_detections.x3_mcap.right."
                "back-front.r0p375.d2.csv",
            )
            self.assertEqual(left_cache.parent, options.dataset_path.parent)
            self.assertEqual(right_cache.parent, options.dataset_path.parent)

            apriltag = pipeline.build_apriltag_command(
                options, "left", left_cache
            )
            self.assertNotIn("--overwrite", apriltag)
            self.assertNotIn("--max-duration-s", apriltag)
            self.assertNotIn("--start-frame", apriltag)
            output_arg = apriltag.index("--output-path")
            self.assertEqual(apriltag[output_arg + 1], str(left_cache))

            left = pipeline.build_vio_command(
                options, "left", left_cache, options.output_root / "left" / "vio"
            )
            right = pipeline.build_vio_command(
                options,
                "right",
                right_cache,
                options.output_root / "right" / "vio",
            )

            left_group = left.index("--x3-mcap-sensor-group")
            right_group = right.index("--x3-mcap-sensor-group")
            left_cache_arg = left.index("--apriltag-cache-path")
            right_cache_arg = right.index("--apriltag-cache-path")
            self.assertEqual(left[left_group + 1], "left")
            self.assertEqual(right[right_group + 1], "right")
            self.assertEqual(left[left_cache_arg + 1], str(left_cache))
            self.assertEqual(right[right_cache_arg + 1], str(right_cache))
            self.assertIn("100", left)
            marg_format = left.index("--marg-image-format")
            marg_quality = left.index("--marg-jpeg-quality")
            self.assertEqual(left[marg_format + 1], "features")
            self.assertEqual(left[marg_quality + 1], "95")

            left_mapper = pipeline.build_mapper_command(
                options, "left", options.output_root / "left" / "vio",
                apriltag_cache=left_cache,
            )
            right_mapper = pipeline.build_mapper_command(
                options, "right", options.output_root / "right" / "vio",
                apriltag_cache=right_cache,
            )
            left_mapper_group = left_mapper.index("--x3-mcap-sensor-group")
            right_mapper_group = right_mapper.index("--x3-mcap-sensor-group")
            left_mapper_order = left_mapper.index("--x3-mcap-camera-order")
            left_mapper_timestamps = left_mapper.index("--image-timestamps")
            left_mapper_cache = left_mapper.index("--apriltag-cache-path")
            self.assertEqual(left_mapper[left_mapper_group + 1], "left")
            self.assertEqual(right_mapper[right_mapper_group + 1], "right")
            self.assertEqual(
                left_mapper[left_mapper_order + 1], options.camera_order
            )
            self.assertEqual(
                left_mapper[left_mapper_timestamps + 1],
                str(options.output_root / "left" / "vio" / "image_timestamps_ns.txt"),
            )
            self.assertEqual(
                left_mapper[left_mapper_cache + 1], str(left_cache)
            )

    def test_duration_limit_is_forwarded_and_uses_range_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            options = replace(
                self.make_options(Path(directory)), max_duration_s=12.5
            )
            cache = pipeline.default_apriltag_cache_path(options, "left")
            self.assertEqual(
                cache.name,
                "recording.apriltag_detections.x3_mcap.left."
                "back-front.r0p375.d2.start100.duration12p5s.csv",
            )

            apriltag = pipeline.build_apriltag_command(
                options, "left", cache
            )
            vio = pipeline.build_vio_command(
                options, "left", cache, options.output_root / "left" / "vio"
            )
            for command in (apriltag, vio):
                duration = command.index("--max-duration-s")
                start = command.index("--start-frame")
                self.assertEqual(command[duration + 1], "12.5")
                self.assertEqual(command[start + 1], "100")

            run_dir = pipeline.create_run_directory(
                options.output_root, "20260729-120000"
            )
            recorder = pipeline.PipelineRecorder(run_dir, options)
            self.assertEqual(
                recorder.document["parameters"]["max_duration_s"], 12.5
            )

    def test_resolves_two_earliest_stable_tag_ids_across_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write_cache(path, rows):
                path.write_text(
                    "# basalt_apriltag_cache_v1\n"
                    "# t_ns,cam_id,tag_id,corners...\n" +
                    "".join(f"{t_ns},0,{tag_id}\n" for t_ns, tag_id in rows),
                    encoding="utf-8",
                )

            caches = {}
            for group, offset in (("left", 0), ("head", 10), ("right", 20)):
                path = root / f"{group}.csv"
                rows = []
                for tag_id, start in ((100, 100), (101, 200),
                                      (102, 10000), (103, 20000)):
                    rows.extend(
                        (start + offset + frame, tag_id) for frame in range(5)
                    )
                write_cache(path, rows)
                caches[group] = path

            selected, report = pipeline.resolve_canonical_tag_ids(caches, 3)

            self.assertEqual(selected, [100, 101])
            self.assertEqual(report["required_sensor_groups"], 2)
            self.assertEqual(report["groups"]["left"][100]["frame_count"], 5)

    def test_canonical_selection_is_written_to_effective_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for group in ("left", "right"):
                path = root / f"{group}.json"
                path.write_text(
                    json.dumps({"value0": {
                        "config.apriltag_canonical_enabled": True
                    }}),
                    encoding="utf-8",
                )
                paths.append(path)

            self.assertTrue(pipeline.canonical_tag_guard_enabled(paths))
            pipeline.configure_canonical_tag_ids(paths, [100, 101])

            for path in paths:
                document = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    document["value0"]["config.apriltag_canonical_ids"],
                    [100, 101],
                )

    def test_mapper_command_accepts_canonical_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            options = self.make_options(Path(directory))
            vio_run = options.output_root / "left" / "vio"
            registry = vio_run / "apriltag_canonical_tags.json"
            command = pipeline.build_mapper_command(
                options, "left", vio_run, canonical_tags=registry
            )
            flag = command.index("--apriltag-canonical-tags")
            self.assertEqual(command[flag + 1], str(registry))

    def test_mixed_tag_sizes_are_shared_by_all_apriltag_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            options = replace(
                self.make_options(Path(directory)),
                apriltag_tag_sizes=("100:0.25", "102:0.45"),
            )
            cache = pipeline.default_apriltag_cache_path(options, "left")
            manifest = pipeline.default_apriltag_size_manifest_path(cache)

            cache_command = pipeline.build_apriltag_command(
                options, "left", cache
            )
            vio_command = pipeline.build_vio_command(
                options, "left", cache, options.output_root / "left" / "vio"
            )
            mapper_command = pipeline.build_mapper_command(
                options,
                "left",
                options.output_root / "left" / "vio",
                apriltag_size_manifest=manifest,
            )

            self.assertEqual(cache_command.count("--tag-size"), 2)
            self.assertIn("100:0.25", cache_command)
            self.assertIn("102:0.45", cache_command)
            self.assertEqual(cache_command.count("--tag-size-manifest"), 1)
            cache_flag = cache_command.index("--tag-size-manifest")
            self.assertEqual(cache_command[cache_flag + 1], str(manifest))
            for command in (vio_command, mapper_command):
                flag = command.index("--apriltag-size-manifest")
                self.assertEqual(command[flag + 1], str(manifest))

    def test_effective_config_enables_feature_localmap_with_ab_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.make_options(root)
            run_dir = root / "run"
            effective = pipeline.write_effective_config(options, "left", run_dir)
            document = json.loads(effective.read_text(encoding="utf-8"))
            self.assertTrue(document["config.vio_feature_localmap_enabled"])
            self.assertFalse(
                document[
                    "config.vio_feature_localmap_include_in_mapper_marg"
                ]
            )
            self.assertTrue(
                document["config.vio_mapper_track_export_enabled"]
            )
            self.assertEqual(
                document["config.mapper_backend_mode"], "vio_pose_graph"
            )

            disabled = replace(options, vio_feature_localmap=False)
            effective = pipeline.write_effective_config(
                disabled, "right", run_dir
            )
            document = json.loads(effective.read_text(encoding="utf-8"))
            self.assertFalse(document["config.vio_feature_localmap_enabled"])
            self.assertFalse(
                document["config.vio_mapper_track_export_enabled"]
            )
            self.assertEqual(
                document["config.mapper_backend_mode"], "legacy_full_ba"
            )

    def test_default_release_profile_is_room_ready_without_id_allowlist(self):
        data_dir = Path(pipeline.__file__).resolve().parent.parent / "data"
        for filename in (
            "x3_dual_no_overlap_vio_config.json",
            "x3_room_0256_vio_config.json",
        ):
            root = json.loads(
                (data_dir / filename).read_text(encoding="utf-8")
            )["value0"]
            self.assertEqual(root["config.apriltag_allowed_ids"], [])
            self.assertEqual(root["config.vio_init_apriltag_size_m"], 0.256)
            self.assertEqual(root["config.mapper_apriltag_size_m"], 0.256)
            self.assertEqual(
                root["config.vio_init_apriltag_allowed_cams"], [0, 1]
            )
            self.assertEqual(
                root["config.mapper_apriltag_allowed_cams"], [0, 1]
            )
            self.assertTrue(
                root[
                    "config.vio_apriltag_localmap_online_registration_enabled"
                ]
            )
            self.assertEqual(
                root["config.vio_apriltag_localmap_registration_min_frames"], 5
            )
            self.assertEqual(
                root["config.vio_apriltag_localmap_registration_window_s"], 1.0
            )
            self.assertEqual(
                root[
                    "config.vio_apriltag_localmap_registration_cluster_radius_m"
                ],
                0.15,
            )
            self.assertEqual(
                root[
                    "config.vio_apriltag_localmap_registration_max_rotation_deg"
                ],
                10.0,
            )
            self.assertFalse(root["config.apriltag_canonical_enabled"])
            self.assertEqual(root["config.mapper_backend_mode"], "vio_pose_graph")
            self.assertEqual(root["config.mapper_loop_pnp_min_inliers"], 4)
            self.assertEqual(
                root["config.mapper_loop_min_confirmed_keyframes"], 4
            )

        args = pipeline.build_arg_parser().parse_args(
            ["--dataset-path", "recording.mcap"]
        )
        self.assertEqual(
            args.config_path.name, "x3_dual_no_overlap_vio_config.json"
        )

    def test_validation_rejects_duplicate_tag_size_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            options = replace(
                self.make_options(Path(directory)),
                apriltag_tag_sizes=("100:0.25", "100:0.45"),
            )
            with self.assertRaisesRegex(pipeline.PipelineError, "duplicate IDs"):
                pipeline.validate_options(options)

    def test_validation_rejects_invalid_or_insv_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            base_options = self.make_options(Path(directory))
            for value in (-1.0, float("nan"), float("inf")):
                options = replace(base_options, max_duration_s=value)
                with self.assertRaisesRegex(
                    pipeline.PipelineError, "finite and non-negative"
                ):
                    pipeline.validate_options(options)

        with tempfile.TemporaryDirectory() as directory:
            options = replace(
                self.make_insv_options(Path(directory)), max_duration_s=5.0
            )
            with self.assertRaisesRegex(
                pipeline.PipelineError, "only MCAP"
            ):
                pipeline.validate_options(options)

    def test_validation_rejects_invalid_marg_jpeg_quality(self):
        with tempfile.TemporaryDirectory() as directory:
            options = replace(
                self.make_options(Path(directory)), marg_jpeg_quality=101
            )
            with self.assertRaisesRegex(pipeline.PipelineError, "quality"):
                pipeline.validate_options(options)

    def test_mapper_output_check_requires_all_trajectory_stages(self):
        filenames = (
            "mapper_map.cereal",
            "mapper_full_trajectory.txt",
            "mapper_vio_rate_trajectory.txt",
            "mapper_keyframe_trajectory.txt",
            "mapper_recovered_unsmoothed_vio_rate_trajectory.txt",
            "mapper_trajectory_smoothing.json",
            "mapper_apriltag_reprojection_diagnostics.json",
            "mapper_apriltag_reprojection_diagnostics.csv",
        )
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for filename in filenames:
                (run_dir / filename).touch()
            pipeline.check_mapper_outputs(run_dir)
            (run_dir / "mapper_vio_rate_trajectory.txt").unlink()
            with self.assertRaisesRegex(
                pipeline.PipelineError, "mapper_vio_rate_trajectory"
            ):
                pipeline.check_mapper_outputs(run_dir)

    def test_alignment_uses_left_as_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            options = self.make_options(Path(directory))
            left = Path(directory) / "left_run"
            right = Path(directory) / "right_run"
            command = pipeline.build_alignment_command(
                options, left, right, Path(directory) / "alignment"
            )

            reference_map = command.index("--reference-map")
            target_map = command.index("--target-map")
            self.assertEqual(
                command[reference_map + 1], str(left / "mapper_map.cereal")
            )
            self.assertEqual(
                command[target_map + 1], str(right / "mapper_map.cereal")
            )

    def test_validation_rejects_a_missing_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            options = self.make_options(Path(directory))
            options.dataset_path.unlink()

            with self.assertRaisesRegex(pipeline.PipelineError, "X3 dataset"):
                pipeline.validate_options(options)

    def test_missing_stage_artifact_marks_stage_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.make_options(root)
            run_dir = pipeline.create_run_directory(
                options.output_root, "20260716-123456"
            )
            recorder = pipeline.PipelineRecorder(run_dir, options)
            missing_output = run_dir / "missing.csv"

            with self.assertRaisesRegex(pipeline.PipelineError, "missing output"):
                pipeline.run_stage(
                    recorder,
                    "artifact_check",
                    [sys.executable, "-c", "pass"],
                    run_dir / "artifact_check.log",
                    root,
                    postcheck=lambda: pipeline.require_file(
                        missing_output, "output"
                    ),
                )

            summary = json.loads(
                (run_dir / "pipeline_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["stages"][0]["status"], "failed")

    def test_pipeline_runs_stages_in_strict_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.make_options(root)
            stage_names = []

            def fake_runner(recorder, name, command, log_path, cwd, postcheck=None):
                del recorder, command, log_path, cwd, postcheck
                stage_names.append(name)
                if name.startswith("vio_"):
                    return root / f"{name}_run"
                return None

            run_dir = pipeline.run_pipeline(
                options, timestamp="20260716-123456", stage_runner=fake_runner
            )

            self.assertEqual(
                stage_names,
                [
                    "apriltag_left",
                    "apriltag_right",
                    "vio_left",
                    "vio_right",
                    "mapper_left",
                    "mapper_right",
                    "map_alignment",
                ],
            )
            summary = json.loads(
                (run_dir / "pipeline_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "succeeded")
            self.assertEqual(summary["parameters"]["marg_image_format"], "features")
            self.assertEqual(summary["parameters"]["marg_jpeg_quality"], 95)
            self.assertIn(
                "mapper_apriltag_diagnostics_json_left", summary["outputs"]
            )
            self.assertIn(
                "mapper_apriltag_diagnostics_csv_right", summary["outputs"]
            )

    def test_detects_three_complete_sensor_groups(self):
        topics = ["/tf_static"]
        for group in pipeline.SENSOR_GROUPS:
            namespace = pipeline.sensor_namespace(group)
            topics.extend(
                [
                    f"/{namespace}/imu_data",
                    f"/{namespace}/camera/dual_fisheye/h264",
                    f"/{namespace}/camera_back/camera_info",
                    f"/{namespace}/camera_front/camera_info",
                ]
            )
        with mock.patch.object(
            pipeline, "_read_mcap_channels", return_value=topics
        ):
            self.assertEqual(
                pipeline.detect_mcap_sensor_groups(Path("recording.mcap")),
                ["left", "head", "right"],
            )

    def test_three_group_pipeline_uses_head_multi_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = replace(
                self.make_options(root),
                sensor_group="auto",
                alignment_reference="head",
            )
            stage_names = []
            alignment_command = []

            def fake_runner(recorder, name, command, log_path, cwd, postcheck=None):
                del recorder, log_path, cwd, postcheck
                stage_names.append(name)
                if name.startswith("vio_"):
                    return root / f"{name}_run"
                if name == "map_alignment":
                    alignment_command.extend(command)
                return None

            with mock.patch.object(
                pipeline,
                "detect_mcap_sensor_groups",
                return_value=["left", "head", "right"],
            ):
                run_dir = pipeline.run_pipeline(
                    options,
                    timestamp="20260728-160944",
                    stage_runner=fake_runner,
                )

            self.assertEqual(
                stage_names,
                [
                    "apriltag_left", "apriltag_head", "apriltag_right",
                    "vio_left", "vio_head", "vio_right",
                    "mapper_left", "mapper_head", "mapper_right",
                    "map_alignment",
                ],
            )
            self.assertIn("--multi-session-manifest", alignment_command)
            manifest = json.loads(
                (run_dir / "map_alignment" / "input_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["reference_group"], "head")
            self.assertEqual(manifest["timebase"], "shared_mcap_global_ns")
            self.assertEqual(
                [session["group"] for session in manifest["sessions"]],
                ["left", "head", "right"],
            )

    def test_cli_defaults_x3_downsample_and_duration(self):
        args = pipeline.build_arg_parser().parse_args(
            ["--dataset-path", "recording.mcap"]
        )
        self.assertEqual(args.x3_downsample, 1)
        self.assertEqual(args.max_duration_s, 0.0)

        limited = pipeline.build_arg_parser().parse_args(
            [
                "--dataset-path", "recording.mcap",
                "--max-duration-s", "2.75",
            ]
        )
        self.assertEqual(limited.max_duration_s, 2.75)

    def test_insv_requires_explicit_single_side(self):
        with tempfile.TemporaryDirectory() as directory:
            options = self.make_insv_options(Path(directory))
            object.__setattr__(options, "sensor_group", "both")
            with self.assertRaisesRegex(pipeline.PipelineError, "exactly one"):
                pipeline.validate_options(options)

    def test_insv_single_side_writes_session_and_reuses_export_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.make_insv_options(root)
            stage_names = []

            def fake_runner(recorder, name, command, log_path, cwd, postcheck=None):
                del recorder, log_path, cwd, postcheck
                stage_names.append(name)
                if name == "x3_export":
                    output = Path(command[command.index("--output-path") + 1])
                    for relative in (
                        "cam0/data.csv",
                        "cam1/data.csv",
                        "imu0/data.csv",
                        "calibration.json",
                        "x3_v3_offset.txt",
                    ):
                        path = output / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                    (output / "dataset.json").write_text(
                        json.dumps(
                            {
                                "dataset_type": "x3_jpeg",
                                "calibration_profile": "x3_mcap_compatible",
                                "camera_order": ["back", "front"],
                            }
                        ),
                        encoding="utf-8",
                    )
                if name == "vio_left":
                    return root / "vio_left_run"
                return None

            first = pipeline.run_pipeline(
                options, timestamp="20260719-010101", stage_runner=fake_runner
            )
            self.assertEqual(
                stage_names,
                ["x3_export", "apriltag_left", "vio_left", "mapper_left"],
            )
            session = json.loads(
                (first / "left" / "session.json").read_text(encoding="utf-8")
            )
            self.assertEqual(session["sensor_group"], "left")
            self.assertEqual(session["source"]["dataset_type"], "x3_jpeg")
            self.assertEqual(session["camera_order"], ["back", "front"])
            self.assertEqual(session["apriltag_size_m"], 0.5)
            effective = json.loads(
                (first / "left" / "effective_config.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(effective["config.feature_exclusion_mask_paths"], [])
            self.assertEqual(effective["config.vio_init_apriltag_size_m"], 0.5)
            self.assertEqual(effective["config.mapper_apriltag_size_m"], 0.5)

            stage_names.clear()
            pipeline.run_pipeline(
                options, timestamp="20260719-010102", stage_runner=fake_runner
            )
            self.assertEqual(
                stage_names, ["apriltag_left", "vio_left", "mapper_left"]
            )

    def test_alignment_output_check_requires_evaluation_reports(self):
        filenames = (
            "alignment.json",
            "evaluation_metrics.json",
            "evaluation_metrics.md",
            "left_aligned_trajectory.txt",
            "right_aligned_trajectory.txt",
            "merged_map.ply",
        )
        for missing in ("evaluation_metrics.json", "evaluation_metrics.md"):
            with self.subTest(missing=missing):
                with tempfile.TemporaryDirectory() as directory:
                    output_dir = Path(directory)
                    for filename in filenames:
                        (output_dir / filename).touch()
                    pipeline.check_alignment_outputs(output_dir)
                    (output_dir / missing).unlink()
                    with self.assertRaisesRegex(pipeline.PipelineError, missing):
                        pipeline.check_alignment_outputs(output_dir)

    def test_pipeline_stops_at_first_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.make_options(root)
            stage_names = []

            def fake_runner(recorder, name, command, log_path, cwd, postcheck=None):
                del recorder, command, log_path, cwd, postcheck
                stage_names.append(name)
                if name == "vio_left":
                    raise pipeline.PipelineError("simulated failure")
                return None

            with self.assertRaisesRegex(pipeline.PipelineError, "simulated failure"):
                pipeline.run_pipeline(
                    options,
                    timestamp="20260716-123456",
                    stage_runner=fake_runner,
                )

            self.assertEqual(
                stage_names, ["apriltag_left", "apriltag_right", "vio_left"]
            )
            summary = json.loads(
                (
                    options.output_root
                    / "20260716-123456"
                    / "pipeline_summary.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "failed")


if __name__ == "__main__":
    unittest.main()
