#!/usr/bin/env python3

"""Run the left/right X3 MCAP AprilTag, VIO, mapper, and alignment pipeline."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, TypeVar


T = TypeVar("T")
PIPELINE_BINARY_NAMES = (
    "basalt_apriltag_cache",
    "basalt_vio",
    "basalt_mapper",
    "basalt_map_align",
)


class PipelineError(RuntimeError):
    """An error that prevents the pipeline from continuing safely."""


@dataclass(frozen=True)
class PipelineOptions:
    dataset_path: Path
    config_path: Path
    binary_dir: Path
    output_root: Path
    repo_root: Path
    camera_order: str
    resize_ratio: float
    downsample: int
    start_frame: int

    def binary(self, name: str) -> Path:
        return self.binary_dir / name


class PipelineRecorder:
    """Persist enough state to diagnose a failed or interrupted pipeline."""

    def __init__(self, run_dir: Path, options: PipelineOptions):
        self.path = run_dir / "pipeline_summary.json"
        self.document: Dict[str, object] = {
            "format": "basalt_x3_mcap_dual_pipeline_v1",
            "status": "running",
            "started_at": local_timestamp_iso(),
            "finished_at": None,
            "run_dir": str(run_dir),
            "parameters": {
                "dataset_path": str(options.dataset_path),
                "config_path": str(options.config_path),
                "binary_dir": str(options.binary_dir),
                "output_root": str(options.output_root),
                "x3_mcap_camera_order": options.camera_order,
                "x3_mcap_resize_ratio": options.resize_ratio,
                "x3_downsample": options.downsample,
                "start_frame": options.start_frame,
            },
            "stages": [],
            "outputs": {},
        }
        self.write()

    def write(self) -> None:
        temporary_path = self.path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(self.document, indent=2) + "\n", encoding="utf-8"
        )
        temporary_path.replace(self.path)

    def start_stage(
        self, name: str, command: Sequence[str], log_path: Path
    ) -> Dict[str, object]:
        stage: Dict[str, object] = {
            "name": name,
            "status": "running",
            "started_at": local_timestamp_iso(),
            "finished_at": None,
            "duration_s": None,
            "command": list(command),
            "log_path": str(log_path),
        }
        stages = self.document["stages"]
        assert isinstance(stages, list)
        stages.append(stage)
        self.write()
        return stage

    def finish_stage(
        self,
        stage: Dict[str, object],
        status: str,
        duration_s: float,
        error: Optional[str] = None,
    ) -> None:
        stage["status"] = status
        stage["finished_at"] = local_timestamp_iso()
        stage["duration_s"] = duration_s
        if error is not None:
            stage["error"] = error
        self.write()

    def set_output(self, name: str, path: Path) -> None:
        outputs = self.document["outputs"]
        assert isinstance(outputs, dict)
        outputs[name] = str(path)
        self.write()

    def finish(self, status: str, error: Optional[str] = None) -> None:
        self.document["status"] = status
        self.document["finished_at"] = local_timestamp_iso()
        if error is not None:
            self.document["error"] = error
        self.write()


def local_timestamp_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_camera_order(value: str) -> str:
    cameras = [item.strip().lower() for item in value.split(",")]
    if cameras not in (["front", "back"], ["back", "front"]):
        raise argparse.ArgumentTypeError(
            "camera order must be front,back or back,front"
        )
    return ",".join(cameras)


def create_run_directory(output_root: Path, timestamp: Optional[str] = None) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    base_name = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    for suffix in range(1000):
        name = base_name if suffix == 0 else f"{base_name}-{suffix:02d}"
        candidate = output_root / name
        try:
            candidate.mkdir()
            return candidate.resolve()
        except FileExistsError:
            continue
    raise PipelineError(f"unable to create a unique run directory in {output_root}")


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise PipelineError(f"missing {description}: {path}")
    return path


def require_directory(path: Path, description: str) -> Path:
    if not path.is_dir():
        raise PipelineError(f"missing {description}: {path}")
    return path


def default_binary_dir(repo_root: Path) -> Path:
    """Prefer a packaged bin directory while preserving source-tree defaults."""
    packaged_bin = repo_root / "bin"
    if all((packaged_bin / name).is_file() for name in PIPELINE_BINARY_NAMES):
        return packaged_bin
    return repo_root / "build/system-relwithdebinfo"


def validate_options(options: PipelineOptions) -> None:
    require_file(options.dataset_path, "MCAP dataset")
    if options.dataset_path.suffix.lower() != ".mcap":
        raise PipelineError(f"dataset must be an .mcap file: {options.dataset_path}")
    require_file(options.config_path, "VIO config")
    for name in PIPELINE_BINARY_NAMES:
        binary = require_file(options.binary(name), name)
        if not os.access(binary, os.X_OK):
            raise PipelineError(f"binary is not executable: {binary}")
    if not 0.0 < options.resize_ratio <= 1.0:
        raise PipelineError("--x3-mcap-resize-ratio must be in (0, 1]")
    if options.downsample < 1:
        raise PipelineError("--x3-downsample must be at least 1")
    if options.start_frame < 0:
        raise PipelineError("--start-frame must be non-negative")


def run_stage(
    recorder: PipelineRecorder,
    name: str,
    command: Sequence[str],
    log_path: Path,
    cwd: Path,
    postcheck: Optional[Callable[[], T]] = None,
) -> Optional[T]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command_list = [str(item) for item in command]
    stage = recorder.start_stage(name, command_list, log_path)
    start_time = time.monotonic()
    print(f"\n[{name}] {shlex.join(command_list)}", flush=True)

    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("command: " + shlex.join(command_list) + "\n")
            log.flush()
            process = subprocess.Popen(
                command_list,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            with process.stdout:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            return_code = process.wait()
        if return_code != 0:
            raise PipelineError(
                f"stage {name} failed with exit code {return_code}; "
                f"see {log_path}"
            )
        result = postcheck() if postcheck is not None else None
    except BaseException as error:
        recorder.finish_stage(
            stage, "failed", time.monotonic() - start_time, str(error)
        )
        raise

    recorder.finish_stage(stage, "succeeded", time.monotonic() - start_time)
    return result


def find_vio_run(output_base: Path) -> Path:
    candidates = sorted(
        path for path in output_base.glob("basalt_vio-*") if path.is_dir()
    )
    if len(candidates) != 1:
        raise PipelineError(
            f"expected exactly one basalt_vio-* directory under {output_base}, "
            f"found {len(candidates)}"
        )
    run_dir = candidates[0].resolve()
    require_file(run_dir / "calibration.json", "generated VIO calibration")
    require_file(run_dir / "trajectory.txt", "VIO TUM trajectory")
    require_file(
        run_dir / "image_timestamps_ns.txt", "full-rate image timestamps"
    )
    require_directory(run_dir / "marg-data", "VIO marginalization data")
    return run_dir


def normalized_cache_ratio(value: float) -> str:
    return format(value, ".12g").replace(".", "p").replace("-", "m")


def default_apriltag_cache_path(
    options: PipelineOptions, sensor_group: str
) -> Path:
    camera_order = options.camera_order.replace(",", "-")
    filename = (
        f"{options.dataset_path.stem}.apriltag_detections.x3_mcap."
        f"{sensor_group}.{camera_order}."
        f"r{normalized_cache_ratio(options.resize_ratio)}."
        f"d{options.downsample}.csv"
    )
    return (options.dataset_path.parent / filename).resolve()


def build_apriltag_command(
    options: PipelineOptions, sensor_group: str, output_path: Path
) -> List[str]:
    return [
        str(options.binary("basalt_apriltag_cache")),
        "--dataset-type",
        "x3_mcap",
        "--dataset-path",
        str(options.dataset_path),
        "--config-path",
        str(options.config_path),
        "--output-path",
        str(output_path),
        "--x3-mcap-sensor-group",
        sensor_group,
        "--x3-mcap-camera-order",
        options.camera_order,
        "--x3-mcap-resize-ratio",
        str(options.resize_ratio),
        "--x3-downsample",
        str(options.downsample),
    ]


def build_vio_command(
    options: PipelineOptions,
    sensor_group: str,
    apriltag_cache: Path,
    output_base: Path,
) -> List[str]:
    return [
        str(options.binary("basalt_vio")),
        "--dataset-type",
        "x3_mcap",
        "--dataset-path",
        str(options.dataset_path),
        "--config-path",
        str(options.config_path),
        "--output-path",
        str(output_base),
        "--apriltag-cache-path",
        str(apriltag_cache),
        "--show-gui",
        "false",
        "--use-imu",
        "true",
        "--x3-mcap-sensor-group",
        sensor_group,
        "--x3-mcap-camera-order",
        options.camera_order,
        "--x3-mcap-resize-ratio",
        str(options.resize_ratio),
        "--x3-downsample",
        str(options.downsample),
        "--marg-data",
        "marg-data",
        "--save-trajectory",
        "tum",
        "--start-frame",
        str(options.start_frame),
    ]


def build_mapper_command(
    options: PipelineOptions, sensor_group: str, vio_run: Path
) -> List[str]:
    return [
        str(options.binary("basalt_mapper")),
        "--show-gui",
        "false",
        "--cam-calib",
        str(vio_run / "calibration.json"),
        "--marg-data",
        str(vio_run / "marg-data"),
        "--image-timestamps",
        str(vio_run / "image_timestamps_ns.txt"),
        "--config-path",
        str(options.config_path),
        "--x3-mcap-sensor-group",
        sensor_group,
        "--x3-mcap-camera-order",
        options.camera_order,
        "--map-output",
        str(vio_run / "mapper_map.cereal"),
    ]


def build_alignment_command(
    options: PipelineOptions, left_run: Path, right_run: Path, output_dir: Path
) -> List[str]:
    return [
        str(options.binary("basalt_map_align")),
        "--reference-map",
        str(left_run / "mapper_map.cereal"),
        "--target-map",
        str(right_run / "mapper_map.cereal"),
        "--reference-trajectory",
        str(left_run / "mapper_full_trajectory.txt"),
        "--target-trajectory",
        str(right_run / "mapper_full_trajectory.txt"),
        "--output-dir",
        str(output_dir),
    ]


def check_mapper_outputs(vio_run: Path) -> None:
    require_file(vio_run / "mapper_map.cereal", "mapper map")
    require_file(
        vio_run / "mapper_full_trajectory.txt", "full-rate mapper trajectory"
    )
    require_file(
        vio_run / "mapper_vio_rate_trajectory.txt",
        "VIO-rate mapper trajectory",
    )
    require_file(
        vio_run / "mapper_trajectory_smoothing.json", "mapper smoothing report"
    )


def check_alignment_outputs(output_dir: Path) -> None:
    for filename in (
        "alignment.json",
        "evaluation_metrics.json",
        "evaluation_metrics.md",
        "left_aligned_trajectory.txt",
        "right_aligned_trajectory.txt",
        "merged_map.ply",
    ):
        require_file(output_dir / filename, f"map alignment output {filename}")


StageRunner = Callable[..., object]


def run_pipeline(
    options: PipelineOptions,
    timestamp: Optional[str] = None,
    stage_runner: Optional[StageRunner] = None,
) -> Path:
    validate_options(options)
    run_dir = create_run_directory(options.output_root, timestamp)
    recorder = PipelineRecorder(run_dir, options)
    runner = stage_runner or run_stage

    logs_dir = run_dir / "logs"
    logs_dir.mkdir()
    cache_paths = {
        group: default_apriltag_cache_path(options, group)
        for group in ("left", "right")
    }
    vio_runs: Dict[str, Path] = {}

    try:
        for index, group in enumerate(("left", "right"), start=1):
            cache_path = cache_paths[group]
            runner(
                recorder,
                f"apriltag_{group}",
                build_apriltag_command(options, group, cache_path),
                logs_dir / f"{index:02d}_apriltag_{group}.log",
                options.repo_root,
                postcheck=lambda path=cache_path: require_file(
                    path, f"{group} AprilTag cache"
                ),
            )
            recorder.set_output(f"apriltag_{group}", cache_path)

        for index, group in enumerate(("left", "right"), start=3):
            output_base = (run_dir / group / "vio").resolve()
            vio_run = runner(
                recorder,
                f"vio_{group}",
                build_vio_command(
                    options, group, cache_paths[group], output_base
                ),
                logs_dir / f"{index:02d}_vio_{group}.log",
                options.repo_root,
                postcheck=lambda path=output_base: find_vio_run(path),
            )
            if not isinstance(vio_run, Path):
                raise PipelineError(f"stage vio_{group} did not return its run directory")
            vio_runs[group] = vio_run
            recorder.set_output(f"vio_{group}", vio_run)

        for index, group in enumerate(("left", "right"), start=5):
            vio_run = vio_runs[group]
            runner(
                recorder,
                f"mapper_{group}",
                build_mapper_command(options, group, vio_run),
                logs_dir / f"{index:02d}_mapper_{group}.log",
                options.repo_root,
                postcheck=lambda path=vio_run: check_mapper_outputs(path),
            )
            recorder.set_output(f"mapper_map_{group}", vio_run / "mapper_map.cereal")
            recorder.set_output(
                f"mapper_trajectory_{group}",
                vio_run / "mapper_full_trajectory.txt",
            )

        alignment_dir = (run_dir / "map_alignment").resolve()
        runner(
            recorder,
            "map_alignment",
            build_alignment_command(
                options, vio_runs["left"], vio_runs["right"], alignment_dir
            ),
            logs_dir / "07_map_alignment.log",
            options.repo_root,
            postcheck=lambda: check_alignment_outputs(alignment_dir),
        )
        recorder.set_output("map_alignment", alignment_dir)
    except KeyboardInterrupt:
        recorder.finish("interrupted", "interrupted by user")
        raise
    except BaseException as error:
        recorder.finish("failed", str(error))
        raise

    recorder.finish("succeeded")
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path", type=Path, required=True, help="Input X3 MCAP file"
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=repo_root / "data/x3_dual_no_overlap_vio_config.json",
        help="VIO/mapper configuration JSON",
    )
    parser.add_argument(
        "--binary-dir",
        type=Path,
        default=default_binary_dir(repo_root),
        help="Directory containing the four Basalt executables",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Parent of the timestamped run directory; defaults to <MCAP directory>/result",
    )
    parser.add_argument(
        "--x3-mcap-camera-order",
        type=parse_camera_order,
        default="back,front",
    )
    parser.add_argument("--x3-mcap-resize-ratio", type=float, default=0.375)
    parser.add_argument("--x3-downsample", type=int, default=2)
    parser.add_argument("--start-frame", type=int, default=100)
    return parser


def options_from_args(args: argparse.Namespace) -> PipelineOptions:
    dataset_path = args.dataset_path.expanduser().resolve()
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else (dataset_path.parent / "result").resolve()
    )
    return PipelineOptions(
        dataset_path=dataset_path,
        config_path=args.config_path.expanduser().resolve(),
        binary_dir=args.binary_dir.expanduser().resolve(),
        output_root=output_root,
        repo_root=Path(__file__).resolve().parents[1],
        camera_order=args.x3_mcap_camera_order,
        resize_ratio=args.x3_mcap_resize_ratio,
        downsample=args.x3_downsample,
        start_frame=args.start_frame,
    )


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        run_dir = run_pipeline(options_from_args(args))
    except KeyboardInterrupt:
        print("\nPipeline interrupted.", file=sys.stderr)
        return 130
    except (OSError, PipelineError) as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1

    print(f"\nPipeline completed successfully: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
