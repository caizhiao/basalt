#!/usr/bin/env python3

"""Compare the local motion smoothness of two synchronized TUM trajectories."""

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


NS_PER_SECOND = Decimal(1_000_000_000)
METRIC_KEYS = (
    "translation_prediction_residual_m",
    "rotation_prediction_residual_deg",
    "linear_acceleration_mps2",
    "angular_acceleration_radps2",
)


@dataclass
class Trajectory:
    path: Path
    t_ns: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


@dataclass
class MotionSeries:
    dt_s: np.ndarray
    interval_valid: np.ndarray
    pair_valid: np.ndarray
    speed_mps: np.ndarray
    angular_speed_radps: np.ndarray
    linear_acceleration_mps2: np.ndarray
    angular_acceleration_radps2: np.ndarray
    translation_prediction_residual_m: np.ndarray
    rotation_prediction_residual_deg: np.ndarray
    nominal_dt_s: float


def load_tum_trajectory(path: Path) -> Trajectory:
    timestamps = []
    positions = []
    quaternions = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) != 8:
                raise ValueError(f"{path}:{line_number}: expected 8 TUM columns")
            try:
                timestamp_ns = int(
                    (Decimal(fields[0]) * NS_PER_SECOND).to_integral_value(
                        rounding=ROUND_HALF_UP
                    )
                )
                values = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid numeric value") from exc
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{path}:{line_number}: non-finite pose value")
            quaternion_norm = float(np.linalg.norm(values[3:]))
            if quaternion_norm < 1e-12:
                raise ValueError(f"{path}:{line_number}: zero-length quaternion")
            timestamps.append(timestamp_ns)
            positions.append(values[:3])
            quaternions.append(values[3:] / quaternion_norm)

    if len(timestamps) < 4:
        raise ValueError(f"{path}: at least 4 poses are required")
    t_ns = np.asarray(timestamps, dtype=np.int64)
    if np.any(np.diff(t_ns) <= 0):
        raise ValueError(f"{path}: timestamps must be strictly increasing")
    q = np.vstack(quaternions)
    for index in range(1, len(q)):
        if float(np.dot(q[index - 1], q[index])) < 0.0:
            q[index] *= -1.0
    return Trajectory(path.resolve(), t_ns, np.vstack(positions), q)


def quat_inverse(q: np.ndarray) -> np.ndarray:
    return np.concatenate((-q[..., :3], q[..., 3:4]), axis=-1)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    av, aw = a[..., :3], a[..., 3:4]
    bv, bw = b[..., :3], b[..., 3:4]
    return np.concatenate(
        (
            aw * bv + bw * av + np.cross(av, bv),
            aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
        ),
        axis=-1,
    )


def quat_rotate(q: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    qv = q[..., :3]
    return vectors + 2.0 * np.cross(
        qv, np.cross(qv, vectors) + q[..., 3:4] * vectors
    )


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.array(q, dtype=np.float64, copy=True)
    q *= np.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    vector_norm = np.linalg.norm(q[..., :3], axis=-1)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(q[..., 3], -1.0, 1.0))
    scale = np.divide(
        angle,
        vector_norm,
        out=np.full_like(angle, 2.0),
        where=vector_norm > 1e-15,
    )
    return q[..., :3] * scale[..., None]


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rotvec, axis=-1)
    half_angle = 0.5 * angle
    scale = np.divide(
        np.sin(half_angle),
        angle,
        out=np.full_like(angle, 0.5),
        where=angle > 1e-15,
    )
    return np.concatenate(
        (rotvec * scale[..., None], np.cos(half_angle)[..., None]), axis=-1
    )


def compute_motion_series(trajectory: Trajectory, max_dt_factor: float) -> MotionSeries:
    dt_s = np.diff(trajectory.t_ns).astype(np.float64) * 1e-9
    nominal_dt_s = float(np.median(dt_s))
    interval_valid = dt_s <= max_dt_factor * nominal_dt_s

    delta_position = np.diff(trajectory.positions, axis=0)
    velocity_world = delta_position / dt_s[:, None]
    delta_quaternion = quat_multiply(
        quat_inverse(trajectory.quaternions[:-1]), trajectory.quaternions[1:]
    )
    rotation_vector_body = quat_to_rotvec(delta_quaternion)
    angular_velocity_body = rotation_vector_body / dt_s[:, None]
    angular_velocity_world = quat_rotate(
        trajectory.quaternions[:-1], angular_velocity_body
    )

    midpoint_dt_s = 0.5 * (dt_s[:-1] + dt_s[1:])
    linear_acceleration = np.linalg.norm(
        np.diff(velocity_world, axis=0), axis=1
    ) / midpoint_dt_s
    angular_acceleration = np.linalg.norm(
        np.diff(angular_velocity_world, axis=0), axis=1
    ) / midpoint_dt_s

    predicted_delta_position = velocity_world[:-1] * dt_s[1:, None]
    translation_residual = np.linalg.norm(
        delta_position[1:] - predicted_delta_position, axis=1
    )

    previous_omega_in_current_body = quat_rotate(
        quat_inverse(trajectory.quaternions[1:-1]), angular_velocity_world[:-1]
    )
    predicted_delta_quaternion = rotvec_to_quat(
        previous_omega_in_current_body * dt_s[1:, None]
    )
    rotation_error = quat_multiply(
        quat_inverse(predicted_delta_quaternion), delta_quaternion[1:]
    )
    rotation_residual_deg = np.degrees(
        np.linalg.norm(quat_to_rotvec(rotation_error), axis=1)
    )

    return MotionSeries(
        dt_s=dt_s,
        interval_valid=interval_valid,
        pair_valid=interval_valid[:-1] & interval_valid[1:],
        speed_mps=np.linalg.norm(velocity_world, axis=1),
        angular_speed_radps=np.linalg.norm(angular_velocity_world, axis=1),
        linear_acceleration_mps2=linear_acceleration,
        angular_acceleration_radps2=angular_acceleration,
        translation_prediction_residual_m=translation_residual,
        rotation_prediction_residual_deg=rotation_residual_deg,
        nominal_dt_s=nominal_dt_s,
    )


def metric_statistics(values: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    selected = values[valid & np.isfinite(values)]
    if selected.size < 2:
        raise ValueError("fewer than two valid samples remain after gap filtering")
    return {
        "count": int(selected.size),
        "min": float(np.min(selected)),
        "mean": float(np.mean(selected)),
        "median": float(np.median(selected)),
        "p90": float(np.percentile(selected, 90)),
        "p95": float(np.percentile(selected, 95)),
        "p99": float(np.percentile(selected, 99)),
        "rms": float(np.sqrt(np.mean(np.square(selected)))),
        "max": float(np.max(selected)),
    }


def jump_statistics(
    translation_residual_m: np.ndarray,
    rotation_residual_deg: np.ndarray,
    valid: np.ndarray,
    translation_threshold_m: float,
    rotation_threshold_deg: float,
) -> Dict[str, object]:
    if translation_threshold_m <= 0.0 or rotation_threshold_deg <= 0.0:
        raise ValueError("jump thresholds must be positive")

    finite = (
        valid
        & np.isfinite(translation_residual_m)
        & np.isfinite(rotation_residual_deg)
    )
    translation = finite & (translation_residual_m > translation_threshold_m)
    rotation = finite & (rotation_residual_deg > rotation_threshold_deg)

    def summarize(mask: np.ndarray) -> Dict[str, int]:
        cluster_count = int(
            np.count_nonzero(mask & np.concatenate(([True], ~mask[:-1])))
        )
        max_cluster_length = 0
        current_length = 0
        for selected in mask:
            current_length = current_length + 1 if selected else 0
            max_cluster_length = max(max_cluster_length, current_length)
        return {
            "sample_count": int(np.count_nonzero(mask)),
            "cluster_count": cluster_count,
            "max_cluster_length": max_cluster_length,
        }

    return {
        "translation": summarize(translation),
        "rotation": summarize(rotation),
        "union": summarize(translation | rotation),
    }


def _ratio(mapper_value: float, vio_value: float) -> Optional[float]:
    if abs(vio_value) <= 1e-12:
        return 1.0 if abs(mapper_value) <= 1e-12 else None
    return mapper_value / vio_value


def _is_degraded(mapper_value: float, vio_value: float, threshold: float) -> bool:
    if abs(vio_value) <= 1e-12:
        return mapper_value > 1e-12
    return mapper_value > (1.0 + threshold) * vio_value


def align_timestamp_overlap(
    vio: Trajectory,
    mapper: Trajectory,
    timestamp_tolerance_ns: int,
    allow_constant_timestamp_offset: bool,
) -> Tuple[Trajectory, Trajectory, int]:
    if allow_constant_timestamp_offset:
        if len(vio.t_ns) == len(mapper.t_ns):
            offset_ns = int(np.rint(np.median(mapper.t_ns - vio.t_ns)))
        else:
            offset_ns = int(mapper.t_ns[-1] - vio.t_ns[-1])
    else:
        offset_ns = 0

    adjusted_mapper_t_ns = mapper.t_ns - offset_ns
    vio_indices: list[int] = []
    mapper_indices: list[int] = []
    mapper_index = 0
    for vio_index, timestamp_ns in enumerate(vio.t_ns):
        while (
            mapper_index < len(adjusted_mapper_t_ns)
            and adjusted_mapper_t_ns[mapper_index]
            < timestamp_ns - timestamp_tolerance_ns
        ):
            mapper_index += 1
        if mapper_index >= len(adjusted_mapper_t_ns):
            break
        if (
            abs(int(adjusted_mapper_t_ns[mapper_index] - timestamp_ns))
            <= timestamp_tolerance_ns
        ):
            vio_indices.append(vio_index)
            mapper_indices.append(mapper_index)
            mapper_index += 1

    if len(vio_indices) < 4:
        raise ValueError("fewer than four overlapping trajectory timestamps")
    vio_selection = np.asarray(vio_indices, dtype=np.int64)
    mapper_selection = np.asarray(mapper_indices, dtype=np.int64)
    return (
        Trajectory(
            vio.path,
            vio.t_ns[vio_selection],
            vio.positions[vio_selection],
            vio.quaternions[vio_selection],
        ),
        Trajectory(
            mapper.path,
            mapper.t_ns[mapper_selection],
            mapper.positions[mapper_selection],
            mapper.quaternions[mapper_selection],
        ),
        offset_ns,
    )


def analyze_trajectories(
    vio: Trajectory,
    mapper: Trajectory,
    degradation_threshold: float = 0.05,
    max_dt_factor: float = 1.5,
    timestamp_tolerance_ns: int = 1000,
    allow_constant_timestamp_offset: bool = False,
    translation_jump_threshold_m: float = 0.03,
    rotation_jump_threshold_deg: float = 3.0,
    allow_partial_overlap: bool = False,
) -> Tuple[Dict[str, object], MotionSeries, MotionSeries, np.ndarray]:
    if degradation_threshold < 0.0:
        raise ValueError("degradation threshold must be nonnegative")
    if max_dt_factor <= 1.0:
        raise ValueError("max dt factor must be greater than 1")
    if timestamp_tolerance_ns < 0:
        raise ValueError("timestamp tolerance must be nonnegative")
    input_vio_sample_count = len(vio.t_ns)
    input_mapper_sample_count = len(mapper.t_ns)
    overlap_offset_ns = 0
    if len(vio.t_ns) != len(mapper.t_ns):
        if not allow_partial_overlap:
            raise ValueError("VIO and mapper trajectories have different sample counts")
        vio, mapper, overlap_offset_ns = align_timestamp_overlap(
            vio,
            mapper,
            timestamp_tolerance_ns,
            allow_constant_timestamp_offset,
        )
    signed_timestamp_delta_ns = mapper.t_ns - vio.t_ns
    constant_timestamp_offset_ns = (
        int(np.rint(np.median(signed_timestamp_delta_ns)))
        if allow_constant_timestamp_offset
        else overlap_offset_ns
    )
    timestamp_delta_ns = np.abs(
        signed_timestamp_delta_ns - constant_timestamp_offset_ns
    )
    if np.any(timestamp_delta_ns > timestamp_tolerance_ns):
        index = int(np.argmax(timestamp_delta_ns))
        raise ValueError(
            "VIO and mapper timestamps are not synchronized: "
            f"index {index} differs by {int(timestamp_delta_ns[index])} ns"
        )

    vio_motion = compute_motion_series(vio, max_dt_factor)
    mapper_motion = compute_motion_series(mapper, max_dt_factor)
    pair_valid = vio_motion.pair_valid & mapper_motion.pair_valid

    vio_metrics = {
        key: metric_statistics(getattr(vio_motion, key), pair_valid)
        for key in METRIC_KEYS
    }
    mapper_metrics = {
        key: metric_statistics(getattr(mapper_motion, key), pair_valid)
        for key in METRIC_KEYS
    }

    jump_summary = {
        "thresholds": {
            "translation_m": translation_jump_threshold_m,
            "rotation_deg": rotation_jump_threshold_deg,
        },
        "vio": jump_statistics(
            vio_motion.translation_prediction_residual_m,
            vio_motion.rotation_prediction_residual_deg,
            pair_valid,
            translation_jump_threshold_m,
            rotation_jump_threshold_deg,
        ),
        "mapper": jump_statistics(
            mapper_motion.translation_prediction_residual_m,
            mapper_motion.rotation_prediction_residual_deg,
            pair_valid,
            translation_jump_threshold_m,
            rotation_jump_threshold_deg,
        ),
    }

    comparison = {}
    signal_degraded = {}
    for key in METRIC_KEYS:
        vio_p95 = vio_metrics[key]["p95"]
        mapper_p95 = mapper_metrics[key]["p95"]
        comparison[key] = {
            "p95_ratio_mapper_over_vio": _ratio(mapper_p95, vio_p95),
            "rms_ratio_mapper_over_vio": _ratio(
                mapper_metrics[key]["rms"], vio_metrics[key]["rms"]
            ),
            "p95_degraded": _is_degraded(
                mapper_p95, vio_p95, degradation_threshold
            ),
        }
        signal_degraded[key] = comparison[key]["p95_degraded"]

    translation_degraded = bool(
        signal_degraded["translation_prediction_residual_m"]
        and signal_degraded["linear_acceleration_mps2"]
    )
    rotation_degraded = bool(
        signal_degraded["rotation_prediction_residual_deg"]
        and signal_degraded["angular_acceleration_radps2"]
    )
    overall_degraded = translation_degraded or rotation_degraded

    summary: Dict[str, object] = {
        "inputs": {"vio": str(vio.path), "mapper": str(mapper.path)},
        "configuration": {
            "degradation_threshold": degradation_threshold,
            "max_dt_factor": max_dt_factor,
            "timestamp_tolerance_ns": timestamp_tolerance_ns,
            "allow_constant_timestamp_offset": allow_constant_timestamp_offset,
            "translation_jump_threshold_m": translation_jump_threshold_m,
            "rotation_jump_threshold_deg": rotation_jump_threshold_deg,
            "allow_partial_overlap": allow_partial_overlap,
            "verdict_rule": "same-domain prediction residual and acceleration P95",
        },
        "data_quality": {
            "sample_count": int(len(vio.t_ns)),
            "input_vio_sample_count": input_vio_sample_count,
            "input_mapper_sample_count": input_mapper_sample_count,
            "overlap_sample_count": int(len(vio.t_ns)),
            "duration_s": float((vio.t_ns[-1] - vio.t_ns[0]) * 1e-9),
            "max_timestamp_difference_ns": int(np.max(timestamp_delta_ns)),
            "constant_timestamp_offset_ns": constant_timestamp_offset_ns,
            "vio_nominal_dt_s": vio_motion.nominal_dt_s,
            "mapper_nominal_dt_s": mapper_motion.nominal_dt_s,
            "vio_gap_interval_count": int(np.count_nonzero(~vio_motion.interval_valid)),
            "mapper_gap_interval_count": int(
                np.count_nonzero(~mapper_motion.interval_valid)
            ),
            "valid_pair_count": int(np.count_nonzero(pair_valid)),
            "excluded_pair_count": int(np.count_nonzero(~pair_valid)),
        },
        "metrics": {"vio": vio_metrics, "mapper": mapper_metrics},
        "jump_statistics": jump_summary,
        "comparison": comparison,
        "verdict": {
            "translation_degraded": translation_degraded,
            "rotation_degraded": rotation_degraded,
            "overall": "degraded" if overall_degraded else "unchanged_or_better",
        },
    }
    return summary, vio_motion, mapper_motion, pair_valid


def write_samples_csv(
    path: Path,
    vio: Trajectory,
    vio_motion: MotionSeries,
    mapper_motion: MotionSeries,
    pair_valid: np.ndarray,
) -> None:
    fields = [
        "pose_index",
        "timestamp_ns",
        "elapsed_s",
        "previous_dt_s",
        "current_dt_s",
        "valid_for_statistics",
        "vio_speed_mps",
        "mapper_speed_mps",
        "vio_angular_speed_radps",
        "mapper_angular_speed_radps",
        "vio_linear_acceleration_mps2",
        "mapper_linear_acceleration_mps2",
        "vio_angular_acceleration_radps2",
        "mapper_angular_acceleration_radps2",
        "vio_translation_prediction_residual_m",
        "mapper_translation_prediction_residual_m",
        "vio_rotation_prediction_residual_deg",
        "mapper_rotation_prediction_residual_deg",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pair_index in range(len(pair_valid)):
            pose_index = pair_index + 1
            writer.writerow(
                {
                    "pose_index": pose_index,
                    "timestamp_ns": int(vio.t_ns[pose_index]),
                    "elapsed_s": f"{(vio.t_ns[pose_index] - vio.t_ns[0]) * 1e-9:.9f}",
                    "previous_dt_s": f"{vio_motion.dt_s[pair_index]:.9f}",
                    "current_dt_s": f"{vio_motion.dt_s[pair_index + 1]:.9f}",
                    "valid_for_statistics": int(pair_valid[pair_index]),
                    "vio_speed_mps": vio_motion.speed_mps[pair_index + 1],
                    "mapper_speed_mps": mapper_motion.speed_mps[pair_index + 1],
                    "vio_angular_speed_radps": vio_motion.angular_speed_radps[pair_index + 1],
                    "mapper_angular_speed_radps": mapper_motion.angular_speed_radps[pair_index + 1],
                    "vio_linear_acceleration_mps2": vio_motion.linear_acceleration_mps2[pair_index],
                    "mapper_linear_acceleration_mps2": mapper_motion.linear_acceleration_mps2[pair_index],
                    "vio_angular_acceleration_radps2": vio_motion.angular_acceleration_radps2[pair_index],
                    "mapper_angular_acceleration_radps2": mapper_motion.angular_acceleration_radps2[pair_index],
                    "vio_translation_prediction_residual_m": vio_motion.translation_prediction_residual_m[pair_index],
                    "mapper_translation_prediction_residual_m": mapper_motion.translation_prediction_residual_m[pair_index],
                    "vio_rotation_prediction_residual_deg": vio_motion.rotation_prediction_residual_deg[pair_index],
                    "mapper_rotation_prediction_residual_deg": mapper_motion.rotation_prediction_residual_deg[pair_index],
                }
            )


def write_comparison_plot(
    path: Path,
    vio: Trajectory,
    vio_motion: MotionSeries,
    mapper_motion: MotionSeries,
    pair_valid: np.ndarray,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to generate the comparison plot") from exc

    interval_time = (vio.t_ns[:-1] - vio.t_ns[0]).astype(np.float64) * 1e-9
    pair_time = (vio.t_ns[1:-1] - vio.t_ns[0]).astype(np.float64) * 1e-9
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    plots = (
        (axes[0, 0], interval_time, vio_motion.speed_mps, mapper_motion.speed_mps, "Linear speed", "m/s", None),
        (axes[0, 1], interval_time, vio_motion.angular_speed_radps, mapper_motion.angular_speed_radps, "Angular speed", "rad/s", None),
        (axes[1, 0], pair_time, vio_motion.linear_acceleration_mps2, mapper_motion.linear_acceleration_mps2, "Linear acceleration", "m/s²", pair_valid),
        (axes[1, 1], pair_time, vio_motion.angular_acceleration_radps2, mapper_motion.angular_acceleration_radps2, "Angular acceleration", "rad/s²", pair_valid),
        (axes[2, 0], pair_time, vio_motion.translation_prediction_residual_m, mapper_motion.translation_prediction_residual_m, "Constant-velocity displacement residual", "m", pair_valid),
        (axes[2, 1], pair_time, vio_motion.rotation_prediction_residual_deg, mapper_motion.rotation_prediction_residual_deg, "Constant-angular-velocity rotation residual", "deg", pair_valid),
    )
    for axis, time, vio_values, mapper_values, title, unit, valid in plots:
        if valid is not None:
            time = time[valid]
            vio_values = vio_values[valid]
            mapper_values = mapper_values[valid]
        axis.plot(time, vio_values, linewidth=0.8, label="VIO")
        axis.plot(time, mapper_values, linewidth=0.8, alpha=0.8, label="Mapper")
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.grid(True, alpha=0.25)
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[2, 0].set_xlabel("Elapsed time (s)")
    axes[2, 1].set_xlabel("Elapsed time (s)")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def print_summary(summary: Dict[str, object]) -> None:
    metrics = summary["metrics"]
    comparison = summary["comparison"]
    print("metric                                      VIO P95      Mapper P95    ratio")
    for key in METRIC_KEYS:
        ratio = comparison[key]["p95_ratio_mapper_over_vio"]
        ratio_text = "inf" if ratio is None else f"{ratio:.6f}"
        print(
            f"{key:42s} {metrics['vio'][key]['p95']:12.6g} "
            f"{metrics['mapper'][key]['p95']:12.6g} {ratio_text:>10s}"
        )
    quality = summary["data_quality"]
    print(
        f"samples: {quality['sample_count']}, valid pairs: {quality['valid_pair_count']}, "
        f"excluded pairs: {quality['excluded_pair_count']}"
    )
    print(f"verdict: {summary['verdict']['overall']}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare VIO and mapper trajectory smoothness using local motion prediction."
    )
    parser.add_argument("--vio", type=Path, required=True, help="VIO TUM trajectory")
    parser.add_argument("--mapper", type=Path, required=True, help="Mapper TUM trajectory")
    parser.add_argument("--output-dir", type=Path, help="Output directory")
    parser.add_argument("--degradation-threshold", type=float, default=0.05)
    parser.add_argument("--max-dt-factor", type=float, default=1.5)
    parser.add_argument("--timestamp-tolerance-ns", type=int, default=1000)
    parser.add_argument(
        "--allow-constant-timestamp-offset",
        action="store_true",
        help="Remove one constant candidate-to-reference timestamp offset before synchronization checks",
    )
    parser.add_argument("--translation-jump-threshold-m", type=float, default=0.03)
    parser.add_argument("--rotation-jump-threshold-deg", type=float, default=3.0)
    parser.add_argument(
        "--allow-partial-overlap",
        action="store_true",
        help="Compare the overlapping timestamp range when initialization produces different trajectory lengths",
    )
    return parser


def run(args: argparse.Namespace) -> Dict[str, object]:
    vio = load_tum_trajectory(args.vio)
    mapper = load_tum_trajectory(args.mapper)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else mapper.path.parent / "trajectory_smoothness_comparison"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, vio_motion, mapper_motion, pair_valid = analyze_trajectories(
        vio,
        mapper,
        args.degradation_threshold,
        args.max_dt_factor,
        args.timestamp_tolerance_ns,
        getattr(args, "allow_constant_timestamp_offset", False),
        getattr(args, "translation_jump_threshold_m", 0.03),
        getattr(args, "rotation_jump_threshold_deg", 3.0),
        getattr(args, "allow_partial_overlap", False),
    )
    csv_path = output_dir / "smoothness_samples.csv"
    plot_path = output_dir / "smoothness_comparison.svg"
    json_path = output_dir / "smoothness_summary.json"
    write_samples_csv(csv_path, vio, vio_motion, mapper_motion, pair_valid)
    write_comparison_plot(plot_path, vio, vio_motion, mapper_motion, pair_valid)
    summary["outputs"] = {
        "summary_json": str(json_path),
        "samples_csv": str(csv_path),
        "comparison_plot": str(plot_path),
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_summary(summary)
    print(f"summary: {json_path}")
    print(f"samples: {csv_path}")
    print(f"plot: {plot_path}")
    return summary


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
