import math
import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import align_vio_gt_angular_velocity as align  # noqa: E402


def axis_angle(axis, angle_deg):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
    )
    angle = math.radians(angle_deg)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * (skew @ skew)
    )


def make_pose(rotation, translation):
    return align.make_transform(
        np.asarray(rotation, dtype=np.float64),
        np.asarray(translation, dtype=np.float64),
    )


class HandEyeRotationRefinementTest(unittest.TestCase):
    def setUp(self):
        self.body_rotation = (
            axis_angle([1.0, 2.0, -1.0], 17.0)
            @ axis_angle([0.0, 1.0, 0.0], -8.0)
        )
        self.vio_motions = []
        self.gt_motions = []
        motion_specs = [
            ([1.0, 0.0, 0.0], 8.0),
            ([0.0, 1.0, 0.0], -12.0),
            ([0.0, 0.0, 1.0], 15.0),
            ([1.0, 1.0, 0.0], 19.0),
            ([0.0, 1.0, 1.0], -11.0),
            ([1.0, 0.0, 1.0], 13.0),
        ]
        for index, (axis, angle_deg) in enumerate(motion_specs):
            r_a = axis_angle(axis, angle_deg)
            t_a = np.array(
                [0.03 * index, -0.01 * (index + 1), 0.02 * (index % 3)],
                dtype=np.float64,
            )
            vio_motion = make_pose(r_a, t_a)
            gt_motion = np.eye(4, dtype=np.float64)
            gt_motion[:3, :3] = self.body_rotation.T @ r_a @ self.body_rotation
            self.vio_motions.append(vio_motion)
            self.gt_motions.append(gt_motion)

    def test_rotation_solver_recovers_known_transform(self):
        initial_rotation = axis_angle([1.0, -1.0, 0.5], 2.0) @ self.body_rotation
        estimated_rotation, diagnostics = (
            align.estimate_hand_eye_rotation_from_relative_motions(
                self.vio_motions,
                self.gt_motions,
                initial_rotation,
            )
        )

        rotation_error_deg = math.degrees(
            align.rot_angle_rad(self.body_rotation.T @ estimated_rotation)
        )
        self.assertLess(rotation_error_deg, 1e-6)
        self.assertGreater(diagnostics["observability_ratio"], 1e-4)
        initial_rmse = diagnostics["initial_motion_rotation_residual_deg"]["rmse"]
        refined_rmse = diagnostics["refined_motion_rotation_residual_deg"]["rmse"]
        self.assertLess(refined_rmse, initial_rmse)
        self.assertLess(refined_rmse, 1e-6)

    def test_refined_transforms_follow_explicit_frame_chain(self):
        body_translation = np.array([0.08, -0.04, 0.025], dtype=np.float64)
        body_transform = make_pose(self.body_rotation, body_translation)
        world_transform = make_pose(
            axis_angle([0.5, -0.2, 1.0], 31.0),
            [1.2, -0.7, 0.35],
        )
        raw_poses = []
        pose_specs = [
            ([1.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], 10.0, [0.3, 0.0, 0.1]),
            ([0.0, 1.0, 0.0], -13.0, [0.7, 0.2, 0.0]),
            ([0.0, 0.0, 1.0], 18.0, [1.1, 0.4, 0.2]),
            ([1.0, 1.0, 0.0], 23.0, [1.4, 0.8, 0.3]),
            ([0.0, 1.0, 1.0], -17.0, [1.8, 1.1, 0.5]),
            ([1.0, 0.0, 1.0], 14.0, [2.1, 1.5, 0.4]),
        ]
        for axis, angle_deg, translation in pose_specs:
            raw_poses.append(make_pose(axis_angle(axis, angle_deg), translation))
        raw_poses = np.stack(raw_poses)
        gt_poses = align.apply_transform_to_poses(
            world_transform, raw_poses @ body_transform
        )
        times = np.arange(len(raw_poses), dtype=np.float64)
        vio_motions, gt_motions, _ = align.relative_motion_pairs(
            times, raw_poses, gt_poses, 1.0, 0.0
        )

        estimated_world, estimated_body, diagnostics = (
            align.refine_hand_eye_transforms(
                raw_poses,
                gt_poses,
                vio_motions,
                gt_motions,
                0,
                len(raw_poses) - 1,
                np.eye(3, dtype=np.float64),
            )
        )
        estimated_gt_poses = align.apply_transform_to_poses(
            estimated_world, raw_poses @ estimated_body
        )

        self.assertTrue(np.allclose(estimated_body, body_transform, atol=1e-9))
        self.assertTrue(np.allclose(estimated_world, world_transform, atol=1e-9))
        self.assertTrue(np.allclose(estimated_gt_poses, gt_poses, atol=1e-9))
        self.assertEqual(
            diagnostics["world_alignment"]["rotation_source"],
            "absolute_attitude_average",
        )

    def test_single_axis_rotation_is_rejected_as_unobservable(self):
        vio_motions = []
        gt_motions = []
        for angle_deg in (5.0, 10.0, 15.0, 20.0):
            motion = make_pose(axis_angle([0.0, 0.0, 1.0], angle_deg), [0.0, 0.0, 0.0])
            vio_motions.append(motion)
            gt_motions.append(motion.copy())

        with self.assertRaisesRegex(RuntimeError, "unobservable"):
            align.estimate_hand_eye_rotation_from_relative_motions(
                vio_motions, gt_motions
            )

    def test_mismatched_motion_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "counts differ"):
            align.estimate_hand_eye_rotation_from_relative_motions(
                self.vio_motions, self.gt_motions[:-1]
            )


if __name__ == "__main__":
    unittest.main()
