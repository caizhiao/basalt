#!/usr/bin/env python3

"""Run reproducible Basalt VIO smoothness tuning experiments."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

import compare_trajectory_smoothness as smoothness


class CommandError(RuntimeError):
    """A subprocess failure with enough context for sweep reporting."""

    def __init__(self, returncode: int, log_path: Path):
        self.returncode = returncode
        self.log_path = log_path
        super().__init__(
            f"command failed with exit code {returncode}; see {log_path}"
        )


VARIANT_OVERRIDES: Dict[str, Dict[str, object]] = {
    "mask": {},
    "tag_off": {
        "config.vio_apriltag_localmap_enabled": False,
    },
    "robust_tag": {
        "config.vio_apriltag_localmap_obs_std_dev": 1.0,
        "config.vio_apriltag_localmap_huber_thresh": 1.5,
        "config.vio_apriltag_localmap_max_reproj_error_px": 5.0,
    },
    "window": {
        "config.vio_max_states": 5,
        "config.vio_max_kfs": 7,
    },
    "mask_gate_8px": {
        "config.vio_reprojection_outlier_threshold_px": 8.0,
    },
    "mask_gate_5px": {
        "config.vio_reprojection_outlier_threshold_px": 5.0,
    },
    "mask_gate_3px": {
        "config.vio_reprojection_outlier_threshold_px": 3.0,
    },
    "visual_std_0p7": {
        "config.vio_obs_std_dev": 0.7,
        "config.vio_obs_huber_thresh": 1.0,
    },
    "combined": {
        "config.vio_max_states": 5,
        "config.vio_max_kfs": 7,
        "config.vio_reprojection_outlier_threshold_px": 5.0,
        "config.vio_apriltag_localmap_obs_std_dev": 1.0,
        "config.vio_apriltag_localmap_huber_thresh": 1.5,
        "config.vio_apriltag_localmap_max_reproj_error_px": 5.0,
    },
    "combined_visual_std_0p7": {
        "config.vio_max_states": 5,
        "config.vio_max_kfs": 7,
        "config.vio_reprojection_outlier_threshold_px": 5.0,
        "config.vio_apriltag_localmap_obs_std_dev": 1.0,
        "config.vio_apriltag_localmap_huber_thresh": 1.5,
        "config.vio_apriltag_localmap_max_reproj_error_px": 5.0,
        "config.vio_obs_std_dev": 0.7,
        "config.vio_obs_huber_thresh": 1.0,
    },
}

PRIMARY_VARIANTS = (
    "tag_off",
    "robust_tag",
    "window",
    "mask_gate_8px",
    "mask_gate_5px",
    "mask_gate_3px",
    "visual_std_0p7",
)
KEYFRAME_PATTERN = re.compile(r"t_ns (\d+).* take_kf 1")


def load_config(path: Path) -> Tuple[dict, dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    values = document.get("value0", document)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a JSON object or value0 object")
    return document, values


def write_config_overrides(
    base_path: Path, output_path: Path, overrides: Dict[str, object], label: str
) -> Dict[str, object]:
    document, values = load_config(base_path)
    missing = [key for key in overrides if key not in values]
    if missing:
        raise ValueError(f"base config is missing keys required by {label}: {missing}")
    values.update(overrides)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, indent=4) + "\n", encoding="utf-8")
    return dict(overrides)


def write_variant_config(
    base_path: Path, output_path: Path, variant: str
) -> Dict[str, object]:
    if variant not in VARIANT_OVERRIDES:
        raise ValueError(f"unknown variant: {variant}")
    return write_config_overrides(
        base_path, output_path, VARIANT_OVERRIDES[variant], variant
    )


def run_command(command: Sequence[str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("command: " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            list(command), cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode != 0:
        raise CommandError(result.returncode, log_path)


def trajectory_pose_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                count += 1
    return count


def find_single_run_dir(output_base: Path) -> Path:
    candidates = sorted(
        path
        for path in output_base.glob("basalt_vio-*")
        if path.is_dir()
        and (path / "trajectory.txt").is_file()
        and (path / "stats_vio.json").is_file()
        and trajectory_pose_count(path / "trajectory.txt") >= 4
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one completed basalt_vio-* directory under {output_base}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def keyframe_timestamps(log_path: Path) -> np.ndarray:
    timestamps: List[int] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = KEYFRAME_PATTERN.search(line)
        if match:
            timestamps.append(int(match.group(1)))
    if not timestamps:
        raise ValueError(f"no take_kf=1 timestamps found in {log_path}")
    return np.asarray(timestamps, dtype=np.int64)


def nearest_timestamp_mask(
    timestamps: np.ndarray, events: np.ndarray, tolerance_ns: int = 1000
) -> np.ndarray:
    indices = np.searchsorted(events, timestamps)
    distances = np.full(len(timestamps), np.iinfo(np.int64).max, dtype=np.int64)
    right_valid = indices < len(events)
    distances[right_valid] = np.abs(events[indices[right_valid]] - timestamps[right_valid])
    left_valid = indices > 0
    left_indices = indices[left_valid] - 1
    distances[left_valid] = np.minimum(
        distances[left_valid], np.abs(events[left_indices] - timestamps[left_valid])
    )
    return distances <= tolerance_ns


def keyframe_translation_statistics(samples_csv: Path, vio_log: Path) -> dict:
    timestamps = []
    residuals = []
    valid = []
    with samples_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamps.append(int(row["timestamp_ns"]))
            residuals.append(float(row["mapper_translation_prediction_residual_m"]))
            valid.append(row["valid_for_statistics"] == "1")
    timestamps_array = np.asarray(timestamps, dtype=np.int64)
    residual_array = np.asarray(residuals, dtype=np.float64)
    valid_array = np.asarray(valid, dtype=bool)
    event_mask = nearest_timestamp_mask(timestamps_array, keyframe_timestamps(vio_log))
    selected = residual_array[valid_array & event_mask]
    if selected.size < 2:
        raise ValueError("fewer than two valid keyframe residual samples")
    return {
        "count": int(selected.size),
        "median": float(np.median(selected)),
        "p95": float(np.percentile(selected, 95)),
        "p99": float(np.percentile(selected, 99)),
        "max": float(np.max(selected)),
    }


def compare_candidate(
    baseline_run: Path, candidate_run: Path, output_dir: Path
) -> dict:
    args = argparse.Namespace(
        vio=baseline_run / "trajectory.txt",
        mapper=candidate_run / "trajectory.txt",
        output_dir=output_dir,
        degradation_threshold=0.05,
        max_dt_factor=1.5,
        timestamp_tolerance_ns=1000,
        allow_constant_timestamp_offset=True,
        translation_jump_threshold_m=0.03,
        rotation_jump_threshold_deg=3.0,
        allow_partial_overlap=True,
    )
    summary = smoothness.run(args)
    summary["keyframe_translation_residual_m"] = keyframe_translation_statistics(
        output_dir / "smoothness_samples.csv", candidate_run / "basalt_vio.log"
    )
    summary_path = output_dir / "smoothness_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def baseline_keyframe_statistics(baseline_run: Path) -> dict:
    output_dir = baseline_run / "trajectory_smoothness_self"
    if not (output_dir / "smoothness_samples.csv").is_file():
        args = argparse.Namespace(
            vio=baseline_run / "trajectory.txt",
            mapper=baseline_run / "trajectory.txt",
            output_dir=output_dir,
            degradation_threshold=0.05,
            max_dt_factor=1.5,
            timestamp_tolerance_ns=1000,
            allow_constant_timestamp_offset=True,
            translation_jump_threshold_m=0.03,
            rotation_jump_threshold_deg=3.0,
            allow_partial_overlap=True,
        )
        smoothness.run(args)
    return keyframe_translation_statistics(
        output_dir / "smoothness_samples.csv", baseline_run / "basalt_vio.log"
    )


def _finite_ratio(candidate: float, baseline: float) -> float:
    if abs(baseline) <= 1e-12:
        return 1.0 if abs(candidate) <= 1e-12 else float("inf")
    return candidate / baseline


def _log_metric_mean(log_path: Path, metric: str) -> float:
    float_pattern = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    pattern = re.compile(
        rf"\b{re.escape(metric)}\s+\(\s*\d+\):\s+"
        rf"({float_pattern})"
    )
    matches = pattern.findall(
        log_path.read_text(encoding="utf-8", errors="replace")
    )
    if not matches:
        raise ValueError(f"metric {metric} not found in {log_path}")
    return float(matches[-1])


def _stats_scalar(stats: dict, key: str) -> float:
    value = stats.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"stats_vio.json is missing {key}")
    return float(value[-1])


def run_quality(run_dir: Path) -> dict:
    stats_path = run_dir / "stats_vio.json"
    log_path = run_dir / "basalt_vio.log"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    checked = sum(
        _log_metric_mean(log_path, f"vio_reprojection_checked_cam{cam}")
        for cam in (0, 1)
    )
    rejected = sum(
        _log_metric_mean(log_path, f"vio_reprojection_rejected_cam{cam}")
        for cam in (0, 1)
    )
    return {
        "pose_count": trajectory_pose_count(run_dir / "trajectory.txt"),
        "exec_time_s": _stats_scalar(stats, "exec_time_s"),
        "start_frame": int(_stats_scalar(stats, "start_frame")),
        "connected_keypoints_mean": _log_metric_mean(
            log_path, "connected_keypoints"
        ),
        "reprojection_checked_mean": checked,
        "reprojection_rejected_mean": rejected,
        "reprojection_rejection_rate": rejected / checked if checked > 0.0 else 0.0,
    }


def assess_candidate(
    summary: dict, baseline_kf: dict, baseline_quality: dict, candidate_quality: dict
) -> dict:
    baseline = summary["metrics"]["vio"]
    candidate = summary["metrics"]["mapper"]
    trans_key = "translation_prediction_residual_m"
    rot_key = "rotation_prediction_residual_deg"
    baseline_jumps = summary["jump_statistics"]["vio"]["union"]["cluster_count"]
    candidate_jumps = summary["jump_statistics"]["mapper"]["union"]["cluster_count"]
    ratios = {
        "translation_p99": _finite_ratio(
            candidate[trans_key]["p99"], baseline[trans_key]["p99"]
        ),
        "translation_max": _finite_ratio(
            candidate[trans_key]["max"], baseline[trans_key]["max"]
        ),
        "keyframe_translation_p95": _finite_ratio(
            summary["keyframe_translation_residual_m"]["p95"], baseline_kf["p95"]
        ),
        "rotation_p95": _finite_ratio(
            candidate[rot_key]["p95"], baseline[rot_key]["p95"]
        ),
        "rotation_p99": _finite_ratio(
            candidate[rot_key]["p99"], baseline[rot_key]["p99"]
        ),
        "jump_cluster_count": _finite_ratio(candidate_jumps, baseline_jumps),
        "pose_count": _finite_ratio(
            candidate_quality["pose_count"], baseline_quality["pose_count"]
        ),
        "connected_keypoints": _finite_ratio(
            candidate_quality["connected_keypoints_mean"],
            baseline_quality["connected_keypoints_mean"],
        ),
        "exec_time": _finite_ratio(
            candidate_quality["exec_time_s"], baseline_quality["exec_time_s"]
        ),
    }
    checks = {
        "translation_or_jumps_improved_20pct": (
            ratios["translation_p99"] <= 0.80
            or ratios["jump_cluster_count"] <= 0.80
        ),
        "rotation_p99_within_5pct": ratios["rotation_p99"] <= 1.05,
        "trajectory_complete": ratios["pose_count"] >= 1.0,
        "connected_keypoints_within_20pct": ratios["connected_keypoints"] >= 0.80,
        "runtime_within_2x": ratios["exec_time"] <= 2.0,
        "reprojection_rejection_rate_within_10pct": (
            candidate_quality["reprojection_rejection_rate"] <= 0.10
        ),
    }
    local_target_met = all(checks.values())
    score_terms = [
        ratios["translation_p99"],
        ratios["keyframe_translation_p95"],
        ratios["jump_cluster_count"],
    ]
    score = float(np.mean([min(value, 10.0) for value in score_terms]))
    return {
        "ratios": ratios,
        "checks": checks,
        "local_target_met": local_target_met,
        "score": score,
        "quality": candidate_quality,
    }


def create_vio_command(
    args: argparse.Namespace,
    config: Path,
    output: Path,
    camera_time_offset_ns: int = 0,
) -> List[str]:
    return [
        str(args.vio_bin.resolve()),
        "--show-gui",
        "0",
        "--dataset-path",
        str(args.dataset.resolve()),
        "--dataset-type",
        "x3_mcap",
        "--config-path",
        str(config.resolve()),
        "--output-path",
        str(output.resolve()),
        "--marg-data",
        "marg-data",
        "--save-trajectory",
        "tum",
        "--x3-mcap-sensor-group",
        args.sensor_group,
        "--x3-mcap-camera-order",
        args.camera_order,
        "--x3-downsample",
        str(args.x3_downsample),
        "--x3-cam-time-offset-ns",
        str(camera_time_offset_ns),
        "--start-frame",
        str(getattr(args, "start_frame", None) or 0),
    ]


def run_vio_variant(
    args: argparse.Namespace,
    variant: str,
    config_path: Path,
    variant_dir: Path,
    camera_time_offset_ns: int = 0,
) -> Path:
    output_base = variant_dir / "vio"
    command = create_vio_command(
        args, config_path, output_base, camera_time_offset_ns
    )
    command_path = variant_dir / "vio_command.json"
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if output_base.is_dir():
        try:
            completed_run = find_single_run_dir(output_base)
            if not command_path.is_file():
                raise RuntimeError(
                    f"completed experiment has no command manifest: {variant_dir}"
                )
            saved_manifest = json.loads(
                command_path.read_text(encoding="utf-8")
            )
            if (
                saved_manifest.get("command") != command
                or saved_manifest.get("config_sha256") != config_sha256
            ):
                raise RuntimeError(
                    f"completed experiment command or config differs from the "
                    f"request: {variant_dir}; use a new output root or remove "
                    f"that experiment"
                )
            return completed_run
        except RuntimeError as exc:
            if "expected one completed" not in str(exc):
                raise
    output_base.mkdir(parents=True, exist_ok=True)
    command_path.write_text(
        json.dumps(
            {"command": command, "config_sha256": config_sha256}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    run_command(command, variant_dir / "vio_console.log", variant_dir)
    return find_single_run_dir(output_base)


def run_mapper(
    args: argparse.Namespace, candidate_run: Path, config_path: Path, variant_dir: Path
) -> None:
    if (
        (candidate_run / "mapper_map.cereal").is_file()
        and (candidate_run / "mapper_full_trajectory.txt").is_file()
        and (candidate_run / "mapper_vio_rate_trajectory.txt").is_file()
    ):
        return
    command = [
        str(args.mapper_bin.resolve()),
        "--show-gui",
        "0",
        "--cam-calib",
        str((candidate_run / "calibration.json").resolve()),
        "--marg-data",
        str((candidate_run / "marg-data").resolve()),
        "--config-path",
        str(config_path.resolve()),
        "--map-output",
        str((candidate_run / "mapper_map.cereal").resolve()),
    ]
    run_command(command, variant_dir / "mapper_console.log", args.repo_root)


def run_map_alignment(
    args: argparse.Namespace, candidate_run: Path, variant_dir: Path
) -> dict:
    output_dir = variant_dir / "map_alignment"
    report_path = output_dir / "alignment.json"
    if not report_path.is_file():
        command = [
            str(args.map_align_bin.resolve()),
            "--reference-map",
            str((candidate_run / "mapper_map.cereal").resolve()),
            "--target-map",
            str((args.right_run / "mapper_map.cereal").resolve()),
            "--reference-trajectory",
            str((candidate_run / "mapper_full_trajectory.txt").resolve()),
            "--target-trajectory",
            str((args.right_run / "mapper_full_trajectory.txt").resolve()),
            "--sync-json",
            str(args.sync_json.resolve()),
            "--output-dir",
            str(output_dir.resolve()),
        ]
        run_command(command, variant_dir / "map_align_console.log", args.repo_root)
    return json.loads(report_path.read_text(encoding="utf-8"))


def alignment_assessment(candidate: dict, baseline_path: Path) -> dict:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["quality"]
    quality = candidate["quality"]
    baseline_reprojection = baseline["apriltag_reprojection"]["combined"]["rmse_px"]
    candidate_reprojection = quality["apriltag_reprojection"]["combined"]["rmse_px"]
    checks = {
        "rmse_m": quality["rmse_m"] <= 1.05 * baseline["rmse_m"],
        "inliers": quality["inliers"] >= math.ceil(0.95 * baseline["inliers"]),
        "apriltag_reprojection_rmse_px": candidate_reprojection
        <= 1.05 * baseline_reprojection,
    }
    return {"checks": checks, "passed": all(checks.values()), "quality": quality}


def parse_variants(text: str) -> List[str]:
    result = [item.strip() for item in text.split(",") if item.strip()]
    unknown = sorted(set(result) - set(VARIANT_OVERRIDES))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    return result


def parse_time_offsets_ms(text: str) -> List[float]:
    if not text.strip():
        return []
    offsets: List[float] = []
    for item in text.split(","):
        value = float(item.strip())
        if not math.isfinite(value):
            raise ValueError("time offsets must be finite")
        offsets.append(value)
    return offsets


def time_offset_variant_name(offset_ms: float) -> str:
    sign = "p" if offset_ms >= 0.0 else "m"
    magnitude = f"{abs(offset_ms):g}".replace(".", "p")
    return f"time_offset_{sign}{magnitude}ms"


def refresh_report_selection(report: dict) -> None:
    guard_check_names = (
        "rotation_p99_within_5pct",
        "trajectory_complete",
        "connected_keypoints_within_20pct",
        "runtime_within_2x",
        "reprojection_rejection_rate_within_10pct",
    )
    completed = {
        name: item
        for name, item in report["experiments"].items()
        if item.get("status") == "completed"
    }
    eligible = [
        (item["assessment"]["score"], name)
        for name, item in completed.items()
        if all(
            item["assessment"]["checks"][check]
            for check in guard_check_names
        )
    ]
    if eligible:
        _, best_variant = min(eligible)
        best_local_target_met = completed[best_variant]["assessment"][
            "local_target_met"
        ]
    else:
        best_variant = "baseline"
        best_local_target_met = False

    report["completed_experiments"] = sorted(completed)
    report["failed_experiments"] = sorted(
        name
        for name, item in report["experiments"].items()
        if item.get("status") == "failed"
    )
    report["best_variant"] = best_variant
    report["best_local_target_met"] = best_local_target_met
    report["recommended_variant"] = (
        best_variant if best_local_target_met else "baseline"
    )


def write_sweep_csv(path: Path, experiments: dict) -> None:
    fields = [
        "variant",
        "status",
        "error",
        "exit_code",
        "log_path",
        "local_target_met",
        "score",
        "translation_p99_ratio",
        "translation_max_ratio",
        "keyframe_translation_p95_ratio",
        "rotation_p95_ratio",
        "rotation_p99_ratio",
        "jump_cluster_count_ratio",
        "pose_count_ratio",
        "connected_keypoints_ratio",
        "exec_time_ratio",
        "reprojection_rejection_rate",
        "camera_time_offset_ns",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for variant, experiment in experiments.items():
            row = {
                "variant": variant,
                "status": experiment.get("status", "completed"),
                "error": experiment.get("error", ""),
                "exit_code": experiment.get("exit_code", ""),
                "log_path": experiment.get("log_path", ""),
                "camera_time_offset_ns": experiment["camera_time_offset_ns"],
                "run_dir": experiment.get("run_dir", ""),
            }
            if experiment.get("status") == "completed":
                assessment = experiment["assessment"]
                ratios = assessment["ratios"]
                row.update(
                    {
                        "local_target_met": assessment["local_target_met"],
                        "score": assessment["score"],
                        "translation_p99_ratio": ratios["translation_p99"],
                        "translation_max_ratio": ratios["translation_max"],
                        "keyframe_translation_p95_ratio": ratios[
                            "keyframe_translation_p95"
                        ],
                        "rotation_p95_ratio": ratios["rotation_p95"],
                        "rotation_p99_ratio": ratios["rotation_p99"],
                        "jump_cluster_count_ratio": ratios[
                            "jump_cluster_count"
                        ],
                        "pose_count_ratio": ratios["pose_count"],
                        "connected_keypoints_ratio": ratios[
                            "connected_keypoints"
                        ],
                        "exec_time_ratio": ratios["exec_time"],
                        "reprojection_rejection_rate": assessment["quality"][
                            "reprojection_rejection_rate"
                        ],
                    }
                )
            writer.writerow(row)


def write_sweep_reports(output_root: Path, report: dict) -> Tuple[Path, Path]:
    refresh_report_selection(report)
    summary_path = output_root / "sweep_summary.json"
    csv_path = output_root / "sweep_summary.csv"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_sweep_csv(csv_path, report["experiments"])
    return summary_path, csv_path


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Input MCAP file")
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=repo_root / "data/x3_dual_no_overlap_vio_config.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--variants", default=",".join(PRIMARY_VARIANTS))
    parser.add_argument("--sensor-group", default="left")
    parser.add_argument("--camera-order", default="back,front")
    parser.add_argument("--x3-downsample", type=int, default=1)
    parser.add_argument(
        "--start-frame",
        type=int,
        help="Dataset start frame; defaults to the baseline run start_frame",
    )
    parser.add_argument(
        "--time-offsets-ms",
        default="-10,-5,5,10",
        help="Comma-separated camera timestamp offsets to test in addition to config variants; use an empty string to disable",
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument(
        "--vio-bin", type=Path, default=repo_root / "build/system-relwithdebinfo/basalt_vio"
    )
    parser.add_argument(
        "--mapper-bin",
        type=Path,
        default=repo_root / "build/system-relwithdebinfo/basalt_mapper",
    )
    parser.add_argument(
        "--map-align-bin",
        type=Path,
        default=repo_root / "build/system-relwithdebinfo/basalt_map_align",
    )
    parser.add_argument("--run-best-mapper", action="store_true")
    parser.add_argument("--right-run", type=Path)
    parser.add_argument("--sync-json", type=Path)
    parser.add_argument("--baseline-alignment", type=Path)
    return parser


def validate_args(args: argparse.Namespace, variants: Iterable[str]) -> None:
    required_files = [args.dataset, args.base_config, args.vio_bin]
    for path in required_files:
        if not path.is_file():
            raise ValueError(f"required file does not exist: {path}")
    for name in ("trajectory.txt", "basalt_vio.log", "stats_vio.json"):
        if not (args.baseline_run / name).is_file():
            raise ValueError(f"baseline run is missing {name}: {args.baseline_run}")
    if args.run_best_mapper:
        for value, name in (
            (args.right_run, "--right-run"),
            (args.sync_json, "--sync-json"),
            (args.baseline_alignment, "--baseline-alignment"),
        ):
            if value is None:
                raise ValueError(f"{name} is required with --run-best-mapper")
        for path in (args.mapper_bin, args.map_align_bin, args.sync_json, args.baseline_alignment):
            if not path.is_file():
                raise ValueError(f"required file does not exist: {path}")
        for name in ("mapper_map.cereal", "mapper_full_trajectory.txt"):
            if not (args.right_run / name).is_file():
                raise ValueError(f"right run is missing {name}: {args.right_run}")


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        variants = parse_variants(args.variants)
        time_offsets_ms = parse_time_offsets_ms(args.time_offsets_ms)
        validate_args(args, variants)
        args.output_root.mkdir(parents=True, exist_ok=True)
        baseline_run = args.baseline_run.resolve()
        baseline_kf = baseline_keyframe_statistics(baseline_run)
        baseline_run_quality = run_quality(baseline_run)
        if args.start_frame is None:
            args.start_frame = baseline_run_quality["start_frame"]
        report = {
            "baseline_run": str(baseline_run),
            "base_config": str(args.base_config.resolve()),
            "baseline_keyframe_translation_residual_m": baseline_kf,
            "baseline_quality": baseline_run_quality,
            "acceptance": {
                "translation_p99_or_jump_clusters_improvement": 0.20,
                "maximum_rotation_p99_degradation": 0.05,
                "minimum_pose_count_ratio": 1.0,
                "minimum_connected_keypoints_ratio": 0.80,
                "maximum_runtime_ratio": 2.0,
                "maximum_reprojection_rejection_rate": 0.10,
            },
            "experiments": {},
        }
        experiment_specs = [
            (variant, VARIANT_OVERRIDES[variant], 0) for variant in variants
        ]
        for offset_ms in time_offsets_ms:
            name = time_offset_variant_name(offset_ms)
            experiment_specs.append((name, {}, int(round(offset_ms * 1e6))))

        names = [item[0] for item in experiment_specs]
        if len(names) != len(set(names)):
            raise ValueError("duplicate experiment names after expanding time offsets")

        run_paths: Dict[str, Path] = {}
        config_paths: Dict[str, Path] = {}
        experiment_errors = (
            OSError,
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
        )
        for variant, requested_overrides, camera_time_offset_ns in experiment_specs:
            print(f"\n=== {variant} ===", flush=True)
            variant_dir = args.output_root / variant
            config_path = args.output_root / "configs" / f"{variant}.json"
            overrides: Dict[str, object] = {}
            try:
                overrides = write_config_overrides(
                    args.base_config, config_path, requested_overrides, variant
                )
                candidate_run = run_vio_variant(
                    args,
                    variant,
                    config_path,
                    variant_dir,
                    camera_time_offset_ns,
                )
                comparison_dir = variant_dir / "smoothness_vs_baseline"
                summary = compare_candidate(
                    baseline_run, candidate_run, comparison_dir
                )
                candidate_quality = run_quality(candidate_run)
                assessment = assess_candidate(
                    summary, baseline_kf, baseline_run_quality, candidate_quality
                )
                report["experiments"][variant] = {
                    "status": "completed",
                    "overrides": overrides,
                    "camera_time_offset_ns": camera_time_offset_ns,
                    "run_dir": str(candidate_run),
                    "assessment": assessment,
                    "smoothness_summary": str(
                        comparison_dir / "smoothness_summary.json"
                    ),
                }
                run_paths[variant] = candidate_run
                config_paths[variant] = config_path
                print(json.dumps(assessment, indent=2), flush=True)
            except experiment_errors as exc:
                log_path = getattr(exc, "log_path", None)
                if log_path is None:
                    for candidate_log in (
                        variant_dir / "vio_console.log",
                        variant_dir / "mapper_console.log",
                        variant_dir / "map_align_console.log",
                    ):
                        if candidate_log.is_file():
                            log_path = candidate_log
                            break
                report["experiments"][variant] = {
                    "status": "failed",
                    "overrides": overrides,
                    "camera_time_offset_ns": camera_time_offset_ns,
                    "error": str(exc),
                    "exit_code": getattr(exc, "returncode", None),
                    "log_path": str(log_path) if log_path is not None else "",
                }
                print(f"failed: {exc}", file=sys.stderr, flush=True)

            write_sweep_reports(args.output_root, report)

        refresh_report_selection(report)
        best_variant = report["best_variant"]
        if args.run_best_mapper:
            if report["best_local_target_met"] and best_variant != "baseline":
                best_dir = args.output_root / best_variant
                best_run = run_paths[best_variant]
                run_mapper(args, best_run, config_paths[best_variant], best_dir)
                alignment = run_map_alignment(args, best_run, best_dir)
                report["map_alignment"] = alignment_assessment(
                    alignment, args.baseline_alignment
                )
            else:
                report["map_alignment"] = {
                    "skipped": True,
                    "reason": "no VIO candidate met the local smoothness target",
                }

        summary_path, csv_path = write_sweep_reports(args.output_root, report)
        print(f"\nbest tested variant: {best_variant}")
        print("recommended variant: " + report["recommended_variant"])
        if report["failed_experiments"]:
            print(
                "failed experiments: " + ", ".join(report["failed_experiments"])
            )
        print(f"summary: {summary_path}")
        print(f"table: {csv_path}")
        if not report["completed_experiments"]:
            print("error: all experiments failed", file=sys.stderr)
            return 2
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
