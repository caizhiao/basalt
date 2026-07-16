import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_trajectory_smoothness as smoothness  # noqa: E402


def make_trajectory(times, position_jitter=None, angle_jitter=None):
    times = np.asarray(times, dtype=np.float64)
    position_jitter = np.zeros_like(times) if position_jitter is None else position_jitter
    angle_jitter = np.zeros_like(times) if angle_jitter is None else angle_jitter
    positions = np.column_stack(
        (0.7 * times, position_jitter, np.zeros_like(times))
    )
    angle = 0.4 * times + angle_jitter
    quaternions = np.column_stack(
        (
            np.zeros_like(times),
            np.zeros_like(times),
            np.sin(0.5 * angle),
            np.cos(0.5 * angle),
        )
    )
    return smoothness.Trajectory(
        Path("synthetic.txt"),
        np.rint(times * 1e9).astype(np.int64),
        positions,
        quaternions,
    )


class TrajectorySmoothnessTest(unittest.TestCase):
    def test_constant_motion_has_zero_prediction_error(self):
        trajectory = make_trajectory(np.arange(30) * 0.1)
        result = smoothness.compute_motion_series(trajectory, 1.5)

        self.assertLess(np.max(result.translation_prediction_residual_m), 1e-12)
        self.assertLess(np.max(result.rotation_prediction_residual_deg), 1e-10)
        self.assertLess(np.max(result.linear_acceleration_mps2), 1e-11)
        self.assertLess(np.max(result.angular_acceleration_radps2), 1e-10)

    def test_alternating_mapper_jitter_is_degraded(self):
        times = np.arange(50) * 0.1
        vio = make_trajectory(times)
        alternating = np.where(np.arange(len(times)) % 2 == 0, -1.0, 1.0)
        mapper = make_trajectory(times, 0.01 * alternating, 0.02 * alternating)

        summary, _, _, _ = smoothness.analyze_trajectories(vio, mapper)

        self.assertTrue(summary["verdict"]["translation_degraded"])
        self.assertTrue(summary["verdict"]["rotation_degraded"])
        self.assertEqual(summary["verdict"]["overall"], "degraded")

    def test_metrics_are_invariant_to_global_se3_transform(self):
        times = np.arange(40) * 0.1
        jitter = 0.002 * np.sin(np.arange(len(times)) * 0.7)
        trajectory = make_trajectory(times, jitter, 0.5 * jitter)
        original = smoothness.compute_motion_series(trajectory, 1.5)

        angle = 0.8
        global_q = np.array([0.0, np.sin(angle / 2), 0.0, np.cos(angle / 2)])
        repeated_q = np.broadcast_to(global_q, trajectory.quaternions.shape)
        transformed = smoothness.Trajectory(
            Path("transformed.txt"),
            trajectory.t_ns.copy(),
            smoothness.quat_rotate(repeated_q, trajectory.positions)
            + np.array([2.0, -3.0, 0.5]),
            smoothness.quat_multiply(repeated_q, trajectory.quaternions),
        )
        changed = smoothness.compute_motion_series(transformed, 1.5)

        for key in smoothness.METRIC_KEYS:
            self.assertTrue(
                np.allclose(getattr(original, key), getattr(changed, key), atol=1e-10),
                key,
            )

    def test_large_timestamp_gap_is_excluded(self):
        trajectory = make_trajectory([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
        result = smoothness.compute_motion_series(trajectory, 1.5)

        self.assertEqual(np.count_nonzero(~result.interval_valid), 1)
        self.assertEqual(np.count_nonzero(result.pair_valid), 2)

    def test_rejects_unsynchronized_trajectories(self):
        vio = make_trajectory(np.arange(10) * 0.1)
        mapper = make_trajectory(np.arange(10) * 0.1)
        mapper.t_ns[5] += 2000

        with self.assertRaisesRegex(ValueError, "not synchronized"):
            smoothness.analyze_trajectories(vio, mapper)

    def test_allows_only_constant_timestamp_offset_when_requested(self):
        vio = make_trajectory(np.arange(10) * 0.1)
        mapper = make_trajectory(np.arange(10) * 0.1)
        mapper.t_ns += 5_000_000

        summary, _, _, _ = smoothness.analyze_trajectories(
            vio, mapper, allow_constant_timestamp_offset=True
        )
        self.assertEqual(
            summary["data_quality"]["constant_timestamp_offset_ns"], 5_000_000
        )

        mapper.t_ns[5] += 2000
        with self.assertRaisesRegex(ValueError, "not synchronized"):
            smoothness.analyze_trajectories(
                vio, mapper, allow_constant_timestamp_offset=True
            )

    def test_jump_statistics_count_samples_and_clusters(self):
        stats = smoothness.jump_statistics(
            np.array([0.0, 0.04, 0.05, 0.0, 0.04]),
            np.array([0.0, 0.0, 4.0, 0.0, 0.0]),
            np.ones(5, dtype=bool),
            0.03,
            3.0,
        )

        self.assertEqual(stats["translation"]["sample_count"], 3)
        self.assertEqual(stats["translation"]["cluster_count"], 2)
        self.assertEqual(stats["union"]["max_cluster_length"], 2)

    def test_partial_overlap_aligns_extra_initial_samples(self):
        vio = make_trajectory(np.arange(2, 12) * 0.1)
        mapper = make_trajectory(np.arange(12) * 0.1)

        summary, _, _, _ = smoothness.analyze_trajectories(
            vio, mapper, allow_partial_overlap=True
        )

        self.assertEqual(summary["data_quality"]["input_vio_sample_count"], 10)
        self.assertEqual(summary["data_quality"]["input_mapper_sample_count"], 12)
        self.assertEqual(summary["data_quality"]["overlap_sample_count"], 10)

    def test_tum_loader_validates_timestamp_and_quaternion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.txt"
            path.write_text(
                "0.0 0 0 0 0 0 0 1\n"
                "0.1 0 0 0 0 0 0 1\n"
                "0.1 0 0 0 0 0 0 1\n"
                "0.3 0 0 0 0 0 0 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                smoothness.load_tum_trajectory(path)

            path.write_text(
                "0.0 0 0 0 0 0 0 1\n"
                "0.1 0 0 0 0 0 0 1\n"
                "0.2 0 0 0 0 0 0 0\n"
                "0.3 0 0 0 0 0 0 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "zero-length quaternion"):
                smoothness.load_tum_trajectory(path)

    def test_writes_json_csv_and_svg_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            vio_path = directory_path / "vio.txt"
            mapper_path = directory_path / "mapper.txt"
            times = np.arange(12) * 0.1
            for path in (vio_path, mapper_path):
                with path.open("w", encoding="utf-8") as stream:
                    stream.write("# timestamp tx ty tz qx qy qz qw\n")
                    for time in times:
                        angle = 0.4 * time
                        stream.write(
                            f"{time:.9f} {0.7*time:.12f} 0 0 0 0 "
                            f"{np.sin(angle/2):.12f} {np.cos(angle/2):.12f}\n"
                        )
            output_dir = directory_path / "output"
            summary = smoothness.run(
                Namespace(
                    vio=vio_path,
                    mapper=mapper_path,
                    output_dir=output_dir,
                    degradation_threshold=0.05,
                    max_dt_factor=1.5,
                    timestamp_tolerance_ns=1000,
                )
            )

            self.assertEqual(summary["verdict"]["overall"], "unchanged_or_better")
            self.assertTrue((output_dir / "smoothness_samples.csv").is_file())
            self.assertTrue((output_dir / "smoothness_comparison.svg").is_file())
            saved = json.loads((output_dir / "smoothness_summary.json").read_text())
            self.assertEqual(saved["verdict"]["overall"], "unchanged_or_better")


if __name__ == "__main__":
    unittest.main()
