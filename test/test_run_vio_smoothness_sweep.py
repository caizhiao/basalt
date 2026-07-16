import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_vio_smoothness_sweep as sweep  # noqa: E402


class VioSmoothnessSweepTest(unittest.TestCase):
    def test_variant_config_only_changes_declared_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.json"
            values = {
                key: 0 for key in sweep.VARIANT_OVERRIDES["combined"]
            }
            base.write_text(json.dumps({"value0": values}), encoding="utf-8")
            output = root / "combined.json"

            overrides = sweep.write_variant_config(base, output, "combined")
            saved = json.loads(output.read_text())["value0"]

            self.assertEqual(overrides, sweep.VARIANT_OVERRIDES["combined"])
            for key, value in overrides.items():
                self.assertEqual(saved[key], value)

    def test_planned_variant_values_are_conservative(self):
        self.assertEqual(
            sweep.VARIANT_OVERRIDES["window"]["config.vio_max_states"], 5
        )
        self.assertEqual(
            sweep.VARIANT_OVERRIDES["window"]["config.vio_max_kfs"], 7
        )
        self.assertEqual(
            sweep.VARIANT_OVERRIDES["robust_tag"][
                "config.vio_apriltag_localmap_obs_std_dev"
            ],
            1.0,
        )
        self.assertEqual(
            sweep.VARIANT_OVERRIDES["visual_std_0p7"]["config.vio_obs_huber_thresh"],
            1.0,
        )

    def test_time_offset_parser_and_command(self):
        self.assertEqual(sweep.parse_time_offsets_ms("-5, 1.5"), [-5.0, 1.5])
        self.assertEqual(sweep.time_offset_variant_name(-1.5), "time_offset_m1p5ms")

        args = type(
            "Args",
            (),
            {
                "vio_bin": Path("/tmp/basalt_vio"),
                "dataset": Path("/tmp/input.mcap"),
                "sensor_group": "left",
                "camera_order": "back,front",
                "x3_downsample": 2,
            },
        )()
        command = sweep.create_vio_command(
            args, Path("/tmp/config.json"), Path("/tmp/output"), -5_000_000
        )
        offset_index = command.index("--x3-cam-time-offset-ns")
        self.assertEqual(command[offset_index + 1], "-5000000")

    def test_nearest_timestamp_mask_uses_tolerance(self):
        timestamps = np.array([1001, 1999, 4000], dtype=np.int64)
        events = np.array([1000, 2000, 3000], dtype=np.int64)
        self.assertEqual(
            sweep.nearest_timestamp_mask(timestamps, events, 2).tolist(),
            [True, True, False],
        )

    def test_keyframe_statistics_read_candidate_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "basalt_vio.log"
            log.write_text(
                "VIO tracking frame t_ns 1000000 take_kf 1\n"
                "VIO tracking frame t_ns 3000000 take_kf 1\n",
                encoding="utf-8",
            )
            samples = root / "samples.csv"
            with samples.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "timestamp_ns",
                        "valid_for_statistics",
                        "mapper_translation_prediction_residual_m",
                    ],
                )
                writer.writeheader()
                for timestamp, residual in ((1000001, 0.1), (2000000, 9.0), (2999999, 0.3)):
                    writer.writerow(
                        {
                            "timestamp_ns": timestamp,
                            "valid_for_statistics": 1,
                            "mapper_translation_prediction_residual_m": residual,
                        }
                    )

            stats = sweep.keyframe_translation_statistics(samples, log)

            self.assertEqual(stats["count"], 2)
            self.assertAlmostEqual(stats["median"], 0.2)
            self.assertLess(stats["p95"], 0.3)

    def test_log_metric_parser_reads_mean_before_standard_deviation(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "basalt_vio.log"
            log.write_text(
                "[info] connected_keypoints (5202):   257.9+-79.5 [32, 487]\n",
                encoding="utf-8",
            )
            self.assertAlmostEqual(
                sweep._log_metric_mean(log, "connected_keypoints"), 257.9
            )

    def test_assessment_applies_local_targets(self):
        baseline_metric = {
            "p95": 1.0,
            "p99": 1.0,
            "max": 1.0,
        }
        candidate_translation = {
            "p95": 0.8,
            "p99": 0.65,
            "max": 0.70,
        }
        candidate_rotation = {
            "p95": 1.02,
            "p99": 1.03,
            "max": 1.1,
        }
        summary = {
            "metrics": {
                "vio": {
                    "translation_prediction_residual_m": baseline_metric,
                    "rotation_prediction_residual_deg": baseline_metric,
                },
                "mapper": {
                    "translation_prediction_residual_m": candidate_translation,
                    "rotation_prediction_residual_deg": candidate_rotation,
                },
            },
            "keyframe_translation_residual_m": {"p95": 0.6},
            "jump_statistics": {
                "vio": {"union": {"cluster_count": 10}},
                "mapper": {"union": {"cluster_count": 4}},
            },
        }
        baseline_quality = {
            "pose_count": 100,
            "exec_time_s": 10.0,
            "connected_keypoints_mean": 200.0,
        }
        candidate_quality = {
            "pose_count": 100,
            "exec_time_s": 18.0,
            "connected_keypoints_mean": 180.0,
            "reprojection_rejection_rate": 0.08,
        }

        assessment = sweep.assess_candidate(
            summary, {"p95": 1.0}, baseline_quality, candidate_quality
        )

        self.assertTrue(assessment["local_target_met"])
        self.assertTrue(all(assessment["checks"].values()))


    def test_main_continues_after_one_experiment_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "input.mcap"
            vio_bin = root / "basalt_vio"
            dataset.touch()
            vio_bin.touch()
            baseline = root / "baseline"
            baseline.mkdir()
            for name in ("trajectory.txt", "basalt_vio.log", "stats_vio.json"):
                (baseline / name).touch()
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {"value0": {"config.vio_apriltag_localmap_enabled": True}}
                ),
                encoding="utf-8",
            )
            output = root / "output"
            candidate = root / "candidate"
            candidate.mkdir()

            quality = {
                "pose_count": 10,
                "exec_time_s": 1.0,
                "start_frame": 100,
                "connected_keypoints_mean": 20.0,
                "reprojection_rejection_rate": 0.0,
            }
            assessment = {
                "score": 0.9,
                "local_target_met": False,
                "checks": {
                    "rotation_p99_within_5pct": True,
                    "trajectory_complete": True,
                    "connected_keypoints_within_20pct": True,
                    "runtime_within_2x": True,
                    "reprojection_rejection_rate_within_10pct": True,
                },
                "ratios": {
                    "translation_p99": 0.9,
                    "translation_max": 0.9,
                    "keyframe_translation_p95": 0.9,
                    "rotation_p95": 1.0,
                    "rotation_p99": 1.0,
                    "jump_cluster_count": 0.9,
                    "pose_count": 1.0,
                    "connected_keypoints": 1.0,
                    "exec_time": 1.0,
                },
                "quality": quality,
            }

            def run_variant(_args, variant, _config, variant_dir, _offset):
                if variant == "mask":
                    raise sweep.CommandError(-6, variant_dir / "vio_console.log")
                return candidate

            argv = [
                "run_vio_smoothness_sweep.py",
                "--dataset",
                str(dataset),
                "--baseline-run",
                str(baseline),
                "--base-config",
                str(config),
                "--output-root",
                str(output),
                "--variants",
                "mask,tag_off",
                "--time-offsets-ms=",
                "--vio-bin",
                str(vio_bin),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                sweep, "baseline_keyframe_statistics", return_value={"p95": 1.0}
            ), mock.patch.object(
                sweep, "run_quality", return_value=quality
            ), mock.patch.object(
                sweep, "run_vio_variant", side_effect=run_variant
            ), mock.patch.object(
                sweep, "compare_candidate", return_value={}
            ), mock.patch.object(
                sweep, "assess_candidate", return_value=assessment
            ):
                result = sweep.main()

            self.assertEqual(result, 0)
            report = json.loads((output / "sweep_summary.json").read_text())
            self.assertEqual(report["experiments"]["mask"]["status"], "failed")
            self.assertEqual(
                report["experiments"]["tag_off"]["status"], "completed"
            )

    def test_failed_experiment_is_reported_and_ignored(self):
        checks = {
            "rotation_p99_within_5pct": True,
            "trajectory_complete": True,
            "connected_keypoints_within_20pct": True,
            "runtime_within_2x": True,
            "reprojection_rejection_rate_within_10pct": True,
        }
        ratios = {
            "translation_p99": 0.9,
            "translation_max": 0.9,
            "keyframe_translation_p95": 0.9,
            "rotation_p95": 1.0,
            "rotation_p99": 1.0,
            "jump_cluster_count": 0.9,
            "pose_count": 1.0,
            "connected_keypoints": 1.0,
            "exec_time": 1.0,
        }
        report = {
            "experiments": {
                "failed_window": {
                    "status": "failed",
                    "camera_time_offset_ns": 0,
                    "error": "abort",
                    "exit_code": -6,
                    "log_path": "/tmp/window.log",
                },
                "good": {
                    "status": "completed",
                    "camera_time_offset_ns": 0,
                    "run_dir": "/tmp/good",
                    "assessment": {
                        "score": 0.9,
                        "local_target_met": False,
                        "checks": checks,
                        "ratios": ratios,
                        "quality": {"reprojection_rejection_rate": 0.01},
                    },
                },
            }
        }

        sweep.refresh_report_selection(report)

        self.assertEqual(report["best_variant"], "good")
        self.assertEqual(report["recommended_variant"], "baseline")
        self.assertEqual(report["failed_experiments"], ["failed_window"])
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "summary.csv"
            sweep.write_sweep_csv(csv_path, report["experiments"])
            with csv_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["exit_code"], "-6")
        self.assertEqual(rows[0]["score"], "")
        self.assertEqual(rows[1]["status"], "completed")
        self.assertEqual(rows[1]["score"], "0.9")

    def test_command_error_preserves_return_code_and_log(self):
        error = sweep.CommandError(-6, Path("/tmp/vio.log"))
        self.assertEqual(error.returncode, -6)
        self.assertEqual(error.log_path, Path("/tmp/vio.log"))
        self.assertIn("exit code -6", str(error))


if __name__ == "__main__":
    unittest.main()
