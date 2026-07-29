#!/usr/bin/env python3

"""Run an X3 MCAP or INSV dataset through AprilTag, VIO, and mapping."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar


T = TypeVar("T")
PIPELINE_BINARY_NAMES = (
    "basalt_x3_export",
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
    max_duration_s: float = 0.0
    sensor_group: str = "both"
    alignment_reference: str = "auto"
    export_cache_root: Optional[Path] = None
    rebuild_export_cache: bool = False
    time_reference: str = "exposure_center"
    insv_tag_size_m: float = 0.5
    apriltag_tag_sizes: Tuple[str, ...] = ()
    marg_image_format: str = "features"
    vio_feature_localmap: bool = True
    marg_jpeg_quality: int = 95

    def binary(self, name: str) -> Path:
        return self.binary_dir / name


class PipelineRecorder:
    """Persist enough state to diagnose a failed or interrupted pipeline."""

    def __init__(self, run_dir: Path, options: PipelineOptions):
        self.path = run_dir / "pipeline_summary.json"
        self.document: Dict[str, object] = {
            "format": "basalt_x3_pipeline_v3",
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
                "max_duration_s": options.max_duration_s,
                "sensor_group": options.sensor_group,
                "alignment_reference": options.alignment_reference,
                "dataset_type": dataset_type(options),
                "time_reference": options.time_reference,
                "insv_tag_size_m": options.insv_tag_size_m,
                "apriltag_tag_sizes": list(options.apriltag_tag_sizes),
                "marg_image_format": options.marg_image_format,
                "marg_jpeg_quality": options.marg_jpeg_quality,
                "vio_feature_localmap": options.vio_feature_localmap,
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


def parse_apriltag_tag_size(value: str) -> str:
    parts = value.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("tag size must use ID:METERS")
    try:
        tag_id = int(parts[0])
        size_m = float(parts[1])
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "tag size must use numeric ID:METERS"
        ) from error
    if tag_id < 0 or not math.isfinite(size_m) or size_m <= 0.0:
        raise argparse.ArgumentTypeError(
            "tag ID must be non-negative and METERS must be finite and positive"
        )
    return f"{tag_id}:{size_m:.12g}"


def dataset_type(options: PipelineOptions) -> str:
    suffix = options.dataset_path.suffix.lower()
    if suffix == ".mcap":
        return "x3_mcap"
    if suffix == ".insv":
        return "x3_jpeg"
    raise PipelineError(f"unsupported dataset extension: {options.dataset_path}")


SENSOR_GROUPS = ("left", "head", "right")
MCAP_MAGIC = b"\x89MCAP0\r\n"


def sensor_namespace(group: str) -> str:
    if group == "head":
        return "head"
    if group in ("left", "right"):
        return f"{group}_glove"
    raise PipelineError(f"unsupported X3 sensor group: {group}")


def _parse_mcap_string(data: bytes, offset: int) -> Tuple[str, int]:
    if offset + 4 > len(data):
        raise PipelineError("truncated MCAP string length")
    length = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    if offset + length > len(data):
        raise PipelineError("truncated MCAP string")
    return data[offset:offset + length].decode("utf-8"), offset + length


def _read_mcap_channels(path: Path) -> List[str]:
    topics = set()
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        file_size = stream.tell()
        if file_size < 45:
            raise PipelineError(f"MCAP is too small: {path}")
        stream.seek(0)
        if stream.read(8) != MCAP_MAGIC:
            raise PipelineError(f"invalid MCAP magic: {path}")

        stream.seek(-37, os.SEEK_END)
        footer = stream.read(37)
        summary_start = 0
        if (
            len(footer) == 37
            and footer[0] == 0x02
            and struct.unpack_from("<Q", footer, 1)[0] == 20
            and footer[-8:] == MCAP_MAGIC
        ):
            summary_start = struct.unpack_from("<Q", footer, 9)[0]

        start = summary_start if 8 <= summary_start < file_size - 37 else 8
        end = file_size - 37 if summary_start else file_size - 8
        stream.seek(start)
        while stream.tell() < end:
            header = stream.read(9)
            if len(header) != 9:
                break
            opcode = header[0]
            length = struct.unpack_from("<Q", header, 1)[0]
            if length > file_size or stream.tell() + length > file_size:
                raise PipelineError(f"invalid MCAP record length in {path}")
            if opcode == 0x04:
                data = stream.read(length)
                if len(data) < 4:
                    raise PipelineError("truncated MCAP Channel record")
                topic, _ = _parse_mcap_string(data, 4)
                topics.add(topic)
            else:
                stream.seek(length, os.SEEK_CUR)
    if not topics:
        raise PipelineError(f"MCAP contains no Channel records: {path}")
    return sorted(topics)


def detect_mcap_sensor_groups(path: Path) -> List[str]:
    topics = set(_read_mcap_channels(path))
    detected: List[str] = []
    for group in SENSOR_GROUPS:
        namespace = sensor_namespace(group)
        base = f"/{namespace}"
        imu = f"{base}/imu_data"
        camera_info = {
            f"{base}/camera_back/camera_info",
            f"{base}/camera_front/camera_info",
        }
        dual = f"{base}/camera/dual_fisheye/h264"
        separate = {
            f"{base}/camera_back/h264",
            f"{base}/camera_front/h264",
        }
        required = {imu, *camera_info}
        present = {
            topic for topic in topics
            if topic == base or topic.startswith(base + "/")
        }
        complete = required.issubset(topics) and (
            dual in topics or separate.issubset(topics)
        )
        if complete:
            detected.append(group)
        elif present:
            missing = sorted(required - topics)
            if dual not in topics and not separate.issubset(topics):
                missing.append(f"{dual} or both separate camera H264 topics")
            raise PipelineError(
                f"incomplete {group} sensor group in MCAP; missing: {missing}"
            )
    if not detected:
        raise PipelineError("MCAP contains no supported X3 sensor groups")
    if "/tf_static" not in topics:
        raise PipelineError("MCAP is missing /tf_static required for calibration")
    return detected


def selected_groups(options: PipelineOptions) -> List[str]:
    if options.sensor_group in ("auto", "all"):
        if dataset_type(options) != "x3_mcap":
            raise PipelineError("auto/all sensor selection requires MCAP input")
        groups = detect_mcap_sensor_groups(options.dataset_path)
        if options.sensor_group == "all" and groups != list(SENSOR_GROUPS):
            raise PipelineError(
                "--sensor-group all requires left, head, and right"
            )
        return groups
    if options.sensor_group == "both":
        return ["left", "right"]
    return [options.sensor_group]


def resolve_alignment_reference(
    options: PipelineOptions, groups: Sequence[str]
) -> str:
    if options.alignment_reference != "auto":
        if options.alignment_reference not in groups:
            raise PipelineError(
                f"alignment reference {options.alignment_reference} is not selected"
            )
        return options.alignment_reference
    if "head" in groups:
        return "head"
    if "left" in groups:
        return "left"
    return groups[0]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_cache_fingerprint(options: PipelineOptions) -> str:
    stat = options.dataset_path.stat()
    document = {
        "source": str(options.dataset_path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "config_sha256": _file_sha256(options.config_path),
        "resize_ratio": options.resize_ratio,
        "time_reference": options.time_reference,
        "camera_model": "kb4",
        "camera_order": ["back", "front"],
    }
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def default_export_cache_path(options: PipelineOptions) -> Path:
    root = options.export_cache_root
    if root is None:
        root = options.dataset_path.parent / ".basalt_x3_cache"
    return (
        root / options.dataset_path.stem / export_cache_fingerprint(options)
    ).resolve()


def validate_x3_jpeg_dataset(path: Path) -> Path:
    for filename in (
        "dataset.json",
        "calibration.json",
        "cam0/data.csv",
        "cam1/data.csv",
        "imu0/data.csv",
        "x3_v3_offset.txt",
    ):
        require_file(path / filename, f"x3_jpeg output {filename}")
    manifest_path = path / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_type") != "x3_jpeg":
        raise PipelineError(f"invalid x3_jpeg manifest: {manifest_path}")
    if manifest.get("calibration_profile") != "x3_mcap_compatible":
        raise PipelineError(f"x3_jpeg cache is not MCAP-compatible: {path}")
    if manifest.get("camera_order") != ["back", "front"]:
        raise PipelineError(f"x3_jpeg camera order is not back,front: {path}")
    return path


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


def check_apriltag_outputs(
    cache_path: Path, size_manifest_path: Optional[Path], sensor_group: str
) -> Path:
    require_file(cache_path, f"{sensor_group} AprilTag cache")
    if size_manifest_path is not None:
        require_file(
            size_manifest_path, f"{sensor_group} AprilTag size manifest"
        )
    return cache_path


def _config_root(document: Dict[str, object]) -> Dict[str, object]:
    root = document.get("value0", document)
    if not isinstance(root, dict):
        raise PipelineError("invalid VIO config root")
    return root


def canonical_tag_guard_enabled(config_paths: Sequence[Path]) -> bool:
    enabled = []
    for path in config_paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        enabled.append(
            bool(_config_root(document).get(
                "config.apriltag_canonical_enabled", False
            ))
        )
    if any(enabled) and not all(enabled):
        raise PipelineError(
            "canonical AprilTag guard must be enabled consistently for all groups"
        )
    return bool(enabled) and all(enabled)


def apriltag_confirmation_evidence(
    cache_path: Path, min_frames: int
) -> Dict[int, Dict[str, int]]:
    """Return per-ID distinct-frame count and min_frames confirmation time."""
    frames_by_id: Dict[int, set[int]] = {}
    try:
        with cache_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split(",")
                if len(fields) < 3:
                    raise PipelineError(
                        f"invalid AprilTag cache row {cache_path}:{line_number}"
                    )
                try:
                    t_ns = int(fields[0])
                    tag_id = int(fields[2])
                except ValueError as exc:
                    raise PipelineError(
                        f"invalid AprilTag cache row {cache_path}:{line_number}"
                    ) from exc
                frames_by_id.setdefault(tag_id, set()).add(t_ns)
    except OSError as exc:
        raise PipelineError(f"unable to read AprilTag cache {cache_path}: {exc}") \
            from exc

    evidence: Dict[int, Dict[str, int]] = {}
    for tag_id, frames in frames_by_id.items():
        ordered = sorted(frames)
        if len(ordered) >= min_frames:
            evidence[tag_id] = {
                "frame_count": len(ordered),
                "confirmation_t_ns": ordered[min_frames - 1],
                "first_t_ns": ordered[0],
                "last_t_ns": ordered[-1],
            }
    return evidence


def resolve_canonical_tag_ids(
    cache_paths: Dict[str, Path], min_frames: int = 3
) -> Tuple[List[int], Dict[str, object]]:
    if min_frames < 1:
        raise PipelineError("canonical AprilTag min_frames must be >= 1")
    by_group = {
        group: apriltag_confirmation_evidence(path, min_frames)
        for group, path in cache_paths.items()
    }
    required_groups = 1 if len(by_group) == 1 else 2
    candidates = []
    all_ids = sorted({tag_id for values in by_group.values() for tag_id in values})
    for tag_id in all_ids:
        confirmations = sorted(
            (values[tag_id]["confirmation_t_ns"], group)
            for group, values in by_group.items() if tag_id in values
        )
        if len(confirmations) < required_groups:
            continue
        score_t_ns = confirmations[required_groups - 1][0]
        candidates.append((score_t_ns, tag_id, confirmations))
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected_ids = [item[1] for item in candidates[:2]]
    if len(selected_ids) != 2:
        raise PipelineError(
            "canonical AprilTag guard requires two IDs stable in "
            f"at least {required_groups} sensor group(s)"
        )
    report: Dict[str, object] = {
        "format": "basalt_apriltag_canonical_selection_v1",
        "selection_rule": "earliest_min_frames_confirmation",
        "min_frames": min_frames,
        "required_sensor_groups": required_groups,
        "selected_ids": selected_ids,
        "groups": by_group,
        "candidate_scores": [
            {"tag_id": item[1], "score_t_ns": item[0]} for item in candidates
        ],
    }
    return selected_ids, report


def configure_canonical_tag_ids(
    config_paths: Sequence[Path], selected_ids: Sequence[int]
) -> None:
    for path in config_paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        root = _config_root(document)
        root["config.apriltag_canonical_ids"] = list(selected_ids)
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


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
    require_file(options.dataset_path, "X3 dataset")
    input_type = dataset_type(options)
    require_file(options.config_path, "VIO config")
    allowed_groups = ("left", "head", "right", "both", "all", "auto")
    if options.sensor_group not in allowed_groups:
        if input_type == "x3_jpeg":
            raise PipelineError(
                "INSV input requires explicit --sensor-group left or right"
            )
        raise PipelineError(f"--sensor-group must be one of {allowed_groups}")
    if input_type == "x3_jpeg" and options.sensor_group not in ("left", "right"):
        raise PipelineError(
            "INSV input requires exactly one --sensor-group: left or right"
        )
    if options.alignment_reference not in ("auto", *SENSOR_GROUPS):
        raise PipelineError(
            "--alignment-reference must be auto, left, head, or right"
        )

    groups = selected_groups(options)
    resolve_alignment_reference(options, groups)

    binary_names = ["basalt_apriltag_cache", "basalt_vio", "basalt_mapper"]
    if input_type == "x3_jpeg":
        binary_names.append("basalt_x3_export")
    if len(groups) > 1:
        binary_names.append("basalt_map_align")
    for name in binary_names:
        binary = require_file(options.binary(name), name)
        if not os.access(binary, os.X_OK):
            raise PipelineError(f"binary is not executable: {binary}")
    if not 0.0 < options.resize_ratio <= 1.0:
        raise PipelineError("--x3-resize-ratio must be in (0, 1]")
    if options.downsample < 1:
        raise PipelineError("--x3-downsample must be at least 1")
    if options.start_frame < 0:
        raise PipelineError("--start-frame must be non-negative")
    if not math.isfinite(options.max_duration_s) or options.max_duration_s < 0.0:
        raise PipelineError(
            "--max-duration-s must be finite and non-negative"
        )
    if options.max_duration_s > 0.0 and input_type != "x3_mcap":
        raise PipelineError("--max-duration-s currently supports only MCAP input")
    if options.marg_image_format not in ("raw", "jpeg", "features"):
        raise PipelineError(
            "--marg-image-format must be raw, jpeg, or features"
        )
    if not 1 <= options.marg_jpeg_quality <= 100:
        raise PipelineError("--marg-jpeg-quality must be in [1, 100]")
    if options.time_reference not in ("exposure_center", "frame_pts"):
        raise PipelineError("--x3-time-reference must be exposure_center or frame_pts")
    if input_type == "x3_jpeg" and options.insv_tag_size_m <= 0.0:
        raise PipelineError("--insv-tag-size-m must be positive")
    tag_ids = []
    for spec in options.apriltag_tag_sizes:
        try:
            normalized = parse_apriltag_tag_size(spec)
        except argparse.ArgumentTypeError as error:
            raise PipelineError(str(error)) from error
        tag_ids.append(int(normalized.split(":", 1)[0]))
    if len(tag_ids) != len(set(tag_ids)):
        raise PipelineError("--apriltag-tag-size contains duplicate IDs")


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


def write_effective_config(options: PipelineOptions, group: str, run_dir: Path) -> Path:
    document = json.loads(options.config_path.read_text(encoding="utf-8"))
    root = document.get("value0", document)
    if not isinstance(root, dict):
        raise PipelineError(f"invalid VIO config root: {options.config_path}")
    if dataset_type(options) == "x3_jpeg":
        # INSV sessions use the full fisheye images and 50 cm square tags.
        root["config.feature_exclusion_mask_paths"] = []
        root["config.vio_init_apriltag_size_m"] = options.insv_tag_size_m
        root["config.mapper_apriltag_size_m"] = options.insv_tag_size_m
    else:
        camera_order = options.camera_order.split(",")
        mask_paths = [
            options.config_path.parent / f"feature_mask_{group}_{camera}.png"
            for camera in camera_order
        ]
        existing = [path.is_file() for path in mask_paths]
        if any(existing) and not all(existing):
            missing = [
                str(path)
                for path, exists in zip(mask_paths, existing)
                if not exists
            ]
            raise PipelineError(f"incomplete {group} feature masks: {missing}")
        if all(existing):
            root["config.feature_exclusion_mask_paths"] = [
                str(path.resolve()) for path in mask_paths
            ]
    root["config.vio_feature_localmap_enabled"] = (
        options.vio_feature_localmap
    )
    if options.vio_feature_localmap:
        root.setdefault("config.vio_mapper_track_export_enabled", True)
        root.setdefault("config.mapper_backend_mode", "vio_pose_graph")
    else:
        root["config.vio_mapper_track_export_enabled"] = False
        root["config.mapper_backend_mode"] = "legacy_full_ba"
    root.setdefault(
        "config.vio_feature_localmap_include_in_mapper_marg", False
    )
    group_dir = run_dir / group
    group_dir.mkdir(parents=True, exist_ok=True)
    output_path = group_dir / "effective_config.json"
    output_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return output_path.resolve()


def build_export_command(options: PipelineOptions, output_path: Path) -> List[str]:
    return [
        str(options.binary("basalt_x3_export")),
        "--dataset-path", str(options.dataset_path),
        "--output-path", str(output_path),
        "--config-path", str(options.config_path),
        "--x3-cam-index", "all",
        "--x3-resize-ratio", str(options.resize_ratio),
        "--x3-time-reference", options.time_reference,
        "--x3-camera-model", "kb4",
    ]


def normalized_cache_ratio(value: float) -> str:
    return format(value, ".12g").replace(".", "p").replace("-", "m")


def default_apriltag_cache_path(
    options: PipelineOptions, sensor_group: str, dataset_path: Optional[Path] = None
) -> Path:
    if dataset_type(options) == "x3_jpeg":
        if dataset_path is None:
            raise PipelineError("x3_jpeg AprilTag cache requires the export path")
        return (
            dataset_path / f"apriltag_detections.d{options.downsample}.csv"
        ).resolve()
    camera_order = options.camera_order.replace(",", "-")
    range_suffix = ""
    if options.max_duration_s > 0.0:
        range_suffix = (
            f".start{options.start_frame}."
            f"duration{normalized_cache_ratio(options.max_duration_s)}s"
        )
    filename = (
        f"{options.dataset_path.stem}.apriltag_detections.x3_mcap."
        f"{sensor_group}.{camera_order}."
        f"r{normalized_cache_ratio(options.resize_ratio)}."
        f"d{options.downsample}{range_suffix}.csv"
    )
    return (options.dataset_path.parent / filename).resolve()


def default_apriltag_size_manifest_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".tag_sizes.json").resolve()


def build_apriltag_command(
    options: PipelineOptions, sensor_group: str, output_path: Path,
    dataset_path: Optional[Path] = None, config_path: Optional[Path] = None,
) -> List[str]:
    input_type = dataset_type(options)
    command = [
        str(options.binary("basalt_apriltag_cache")),
        "--dataset-type", input_type,
        "--dataset-path", str(dataset_path or options.dataset_path),
        "--config-path", str(config_path or options.config_path),
        "--output-path", str(output_path),
    ]
    if input_type == "x3_mcap":
        command += [
            "--x3-mcap-sensor-group", sensor_group,
            "--x3-mcap-camera-order", options.camera_order,
            "--x3-mcap-resize-ratio", str(options.resize_ratio),
        ]
    else:
        command += ["--x3-cam-index", "-1"]
    command += ["--x3-downsample", str(options.downsample)]
    if input_type == "x3_mcap" and options.max_duration_s > 0.0:
        command += [
            "--start-frame", str(options.start_frame),
            "--max-duration-s", str(options.max_duration_s),
        ]
    if options.apriltag_tag_sizes:
        manifest_path = default_apriltag_size_manifest_path(output_path)
        for spec in options.apriltag_tag_sizes:
            command += ["--tag-size", spec]
        command += ["--tag-size-manifest", str(manifest_path)]
    return command


def build_vio_command(
    options: PipelineOptions, sensor_group: str, apriltag_cache: Path,
    output_base: Path, dataset_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    apriltag_size_manifest: Optional[Path] = None,
) -> List[str]:
    input_type = dataset_type(options)
    data_path = dataset_path or options.dataset_path
    command = [
        str(options.binary("basalt_vio")),
        "--dataset-type", input_type,
        "--dataset-path", str(data_path),
        "--config-path", str(config_path or options.config_path),
        "--output-path", str(output_base),
        "--apriltag-cache-path", str(apriltag_cache),
        "--show-gui", "false",
        "--use-imu", "true",
    ]
    if input_type == "x3_mcap":
        command += [
            "--x3-mcap-sensor-group", sensor_group,
            "--x3-mcap-camera-order", options.camera_order,
            "--x3-mcap-resize-ratio", str(options.resize_ratio),
        ]
    else:
        command += [
            "--cam-calib", str(data_path / "calibration.json"),
            "--x3-cam-index", "-1",
        ]
    command += [
        "--x3-downsample", str(options.downsample),
        "--marg-data", "marg-data",
        "--marg-image-format", options.marg_image_format,
        "--marg-jpeg-quality", str(options.marg_jpeg_quality),
        "--save-trajectory", "tum",
        "--start-frame", str(options.start_frame),
    ]
    if input_type == "x3_mcap" and options.max_duration_s > 0.0:
        command += ["--max-duration-s", str(options.max_duration_s)]
    if apriltag_size_manifest is None and options.apriltag_tag_sizes:
        apriltag_size_manifest = default_apriltag_size_manifest_path(
            apriltag_cache
        )
    if apriltag_size_manifest is not None:
        command += [
            "--apriltag-size-manifest", str(apriltag_size_manifest)
        ]
    return command


def build_mapper_command(
    options: PipelineOptions, sensor_group: str, vio_run: Path,
    config_path: Optional[Path] = None,
    apriltag_size_manifest: Optional[Path] = None,
    apriltag_cache: Optional[Path] = None,
    canonical_tags: Optional[Path] = None,
) -> List[str]:
    command = [
        str(options.binary("basalt_mapper")),
        "--show-gui", "false",
        "--cam-calib", str(vio_run / "calibration.json"),
        "--marg-data", str(vio_run / "marg-data"),
        "--image-timestamps", str(vio_run / "image_timestamps_ns.txt"),
        "--config-path", str(config_path or options.config_path),
    ]
    if dataset_type(options) == "x3_mcap":
        command += [
            "--x3-mcap-sensor-group", sensor_group,
            "--x3-mcap-camera-order", options.camera_order,
        ]
    command += ["--map-output", str(vio_run / "mapper_map.cereal")]
    if apriltag_cache is not None:
        command += ["--apriltag-cache-path", str(apriltag_cache)]
    if canonical_tags is not None:
        command += ["--apriltag-canonical-tags", str(canonical_tags)]
    if apriltag_size_manifest is not None:
        command += [
            "--apriltag-size-manifest", str(apriltag_size_manifest)
        ]
    return command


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


def write_multi_alignment_manifest(
    vio_runs: Dict[str, Path], reference_group: str, output_dir: Path
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "format": "basalt_multi_map_alignment_input_v1",
        "reference_group": reference_group,
        "timebase": "shared_mcap_global_ns",
        "sessions": [
            {
                "group": group,
                "map": str(vio_runs[group] / "mapper_map.cereal"),
                "trajectory": str(
                    vio_runs[group] / "mapper_full_trajectory.txt"
                ),
            }
            for group in vio_runs
        ],
    }
    path = output_dir / "input_manifest.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path.resolve()


def build_multi_alignment_command(
    options: PipelineOptions, manifest_path: Path, output_dir: Path
) -> List[str]:
    return [
        str(options.binary("basalt_map_align")),
        "--multi-session-manifest",
        str(manifest_path),
        "--output-dir",
        str(output_dir),
    ]


def check_multi_alignment_outputs(
    output_dir: Path, groups: Sequence[str]
) -> None:
    for filename in (
        "alignment.json",
        "evaluation_metrics.json",
        "evaluation_metrics.md",
        "merged_map.ply",
    ):
        require_file(output_dir / filename, f"map alignment output {filename}")
    for group in groups:
        filename = f"{group}_aligned_trajectory.txt"
        require_file(output_dir / filename, f"map alignment output {filename}")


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
        vio_run / "mapper_keyframe_trajectory.txt",
        "mapper keyframe trajectory",
    )
    require_file(
        vio_run / "mapper_recovered_unsmoothed_vio_rate_trajectory.txt",
        "unsmoothed recovered mapper trajectory",
    )
    require_file(
        vio_run / "mapper_trajectory_smoothing.json", "mapper smoothing report"
    )
    require_file(
        vio_run / "mapper_apriltag_reprojection_diagnostics.json",
        "mapper AprilTag reprojection diagnostics JSON",
    )
    require_file(
        vio_run / "mapper_apriltag_reprojection_diagnostics.csv",
        "mapper AprilTag reprojection diagnostics CSV",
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


def write_session_manifest(
    options: PipelineOptions, group: str, run_dir: Path, vio_run: Path,
    image_dataset_path: Path, apriltag_cache: Path, effective_config: Path,
    apriltag_size_manifest: Optional[Path] = None,
    canonical_tags: Optional[Path] = None,
) -> Path:
    camera_order = (
        ["back", "front"]
        if dataset_type(options) == "x3_jpeg"
        else options.camera_order.split(",")
    )
    document = {
        "format": "basalt_x3_mapper_session_v1",
        "sensor_group": group,
        "source": {
            "dataset_type": dataset_type(options),
            "raw_path": str(options.dataset_path),
            "image_dataset_path": str(image_dataset_path),
        },
        "camera_order": camera_order,
        "T_imu_cam_direction": "camera_to_imu",
        "apriltag_size_m": (
            options.insv_tag_size_m if dataset_type(options) == "x3_jpeg" else None
        ),
        "paths": {
            "calibration": str(vio_run / "calibration.json"),
            "mapper_map": str(vio_run / "mapper_map.cereal"),
            "trajectory": str(vio_run / "mapper_full_trajectory.txt"),
            "image_timestamps": str(vio_run / "image_timestamps_ns.txt"),
            "apriltag_cache": str(apriltag_cache),
            "apriltag_size_manifest": (
                str(apriltag_size_manifest)
                if apriltag_size_manifest is not None else None
            ),
            "effective_config": str(effective_config),
            "apriltag_canonical_tags": (
                str(canonical_tags) if canonical_tags is not None else None
            ),
            "apriltag_localmap_registry": (
                str(vio_run / "apriltag_localmap_registry.json")
                if (vio_run / "apriltag_localmap_registry.json").is_file()
                else None
            ),
        },
    }
    output_path = run_dir / group / "session.json"
    output_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return output_path.resolve()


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
    stage_index = 1

    try:
        image_dataset_path = options.dataset_path
        if dataset_type(options) == "x3_jpeg":
            cache_path = default_export_cache_path(options)
            if cache_path.exists() and not options.rebuild_export_cache:
                validate_x3_jpeg_dataset(cache_path)
                print(f"[x3_export] reusing cache: {cache_path}", flush=True)
            else:
                if cache_path.exists():
                    shutil.rmtree(cache_path)
                temporary = cache_path.parent / (
                    cache_path.name + f".tmp-{os.getpid()}"
                )
                if temporary.exists():
                    shutil.rmtree(temporary)
                temporary.parent.mkdir(parents=True, exist_ok=True)
                runner(
                    recorder, "x3_export", build_export_command(options, temporary),
                    logs_dir / f"{stage_index:02d}_x3_export.log", options.repo_root,
                    postcheck=lambda path=temporary: validate_x3_jpeg_dataset(path),
                )
                validate_x3_jpeg_dataset(temporary)
                temporary.replace(cache_path)
                stage_index += 1
            image_dataset_path = cache_path
            recorder.set_output("x3_export_cache", cache_path)

        groups = selected_groups(options)
        alignment_reference = resolve_alignment_reference(options, groups)
        parameters = recorder.document["parameters"]
        assert isinstance(parameters, dict)
        parameters["detected_sensor_groups"] = groups
        parameters["resolved_alignment_reference"] = alignment_reference
        recorder.write()
        effective_configs = {
            group: write_effective_config(options, group, run_dir) for group in groups
        }
        cache_paths = {
            group: default_apriltag_cache_path(options, group, image_dataset_path)
            for group in groups
        }
        size_manifest_paths: Dict[str, Optional[Path]] = {
            group: (
                default_apriltag_size_manifest_path(cache_paths[group])
                if options.apriltag_tag_sizes else None
            )
            for group in groups
        }
        vio_runs: Dict[str, Path] = {}

        for group in groups:
            cache_path = cache_paths[group]
            runner(
                recorder, f"apriltag_{group}",
                build_apriltag_command(
                    options, group, cache_path, image_dataset_path,
                    effective_configs[group],
                ),
                logs_dir / f"{stage_index:02d}_apriltag_{group}.log",
                options.repo_root,
                postcheck=lambda path=cache_path, manifest=size_manifest_paths[group], side=group: check_apriltag_outputs(
                    path, manifest, side
                ),
            )
            stage_index += 1
            recorder.set_output(f"apriltag_{group}", cache_path)
            if size_manifest_paths[group] is not None:
                recorder.set_output(
                    f"apriltag_size_manifest_{group}",
                    size_manifest_paths[group],
                )

        canonical_guard = canonical_tag_guard_enabled(
            list(effective_configs.values())
        )
        canonical_selection_path: Optional[Path] = None
        if canonical_guard:
            first_config = json.loads(
                next(iter(effective_configs.values())).read_text(encoding="utf-8")
            )
            min_frames = int(_config_root(first_config).get(
                "config.apriltag_canonical_min_frames", 3
            ))
            selected_ids, selection_report = resolve_canonical_tag_ids(
                cache_paths, min_frames
            )
            configure_canonical_tag_ids(
                list(effective_configs.values()), selected_ids
            )
            canonical_selection_path = run_dir / "apriltag_canonical_selection.json"
            canonical_selection_path.write_text(
                json.dumps(selection_report, indent=2) + "\n", encoding="utf-8"
            )
            parameters["apriltag_canonical_ids"] = selected_ids
            recorder.set_output("apriltag_canonical_selection", canonical_selection_path)

        for group in groups:
            output_base = (run_dir / group / "vio").resolve()
            vio_run = runner(
                recorder, f"vio_{group}",
                build_vio_command(
                    options, group, cache_paths[group], output_base,
                    image_dataset_path, effective_configs[group],
                    size_manifest_paths[group],
                ),
                logs_dir / f"{stage_index:02d}_vio_{group}.log",
                options.repo_root,
                postcheck=lambda path=output_base: find_vio_run(path),
            )
            stage_index += 1
            if not isinstance(vio_run, Path):
                raise PipelineError(
                    f"stage vio_{group} did not return its run directory"
                )
            vio_runs[group] = vio_run
            recorder.set_output(f"vio_{group}", vio_run)
            localmap_registry = vio_run / "apriltag_localmap_registry.json"
            if localmap_registry.is_file():
                recorder.set_output(
                    f"vio_apriltag_localmap_registry_{group}", localmap_registry
                )

        for group in groups:
            vio_run = vio_runs[group]
            prepared_cache = vio_run / "apriltag_detections_vio.csv"
            mapper_cache = (
                prepared_cache if prepared_cache.is_file()
                else cache_paths[group]
            )
            canonical_tags = (
                require_file(
                    vio_run / "apriltag_canonical_tags.json",
                    f"{group} VIO canonical AprilTag registry",
                ) if canonical_guard else None
            )
            runner(
                recorder, f"mapper_{group}",
                build_mapper_command(
                    options, group, vio_run, effective_configs[group],
                    size_manifest_paths[group], mapper_cache, canonical_tags,
                ),
                logs_dir / f"{stage_index:02d}_mapper_{group}.log",
                options.repo_root,
                postcheck=lambda path=vio_run: check_mapper_outputs(path),
            )
            stage_index += 1
            session_path = write_session_manifest(
                options, group, run_dir, vio_run, image_dataset_path,
                cache_paths[group], effective_configs[group],
                size_manifest_paths[group], canonical_tags,
            )
            recorder.set_output(f"mapper_map_{group}", vio_run / "mapper_map.cereal")
            recorder.set_output(
                f"mapper_trajectory_{group}",
                vio_run / "mapper_full_trajectory.txt",
            )
            recorder.set_output(
                f"mapper_keyframe_trajectory_{group}",
                vio_run / "mapper_keyframe_trajectory.txt",
            )
            recorder.set_output(
                f"mapper_unsmoothed_trajectory_{group}",
                vio_run / "mapper_recovered_unsmoothed_vio_rate_trajectory.txt",
            )
            recorder.set_output(
                f"mapper_apriltag_diagnostics_json_{group}",
                vio_run / "mapper_apriltag_reprojection_diagnostics.json",
            )
            recorder.set_output(
                f"mapper_apriltag_diagnostics_csv_{group}",
                vio_run / "mapper_apriltag_reprojection_diagnostics.csv",
            )
            recorder.set_output(f"session_{group}", session_path)

        if len(groups) > 1:
            alignment_dir = (run_dir / "map_alignment").resolve()
            if groups == ["left", "right"] and alignment_reference == "left":
                alignment_command = build_alignment_command(
                    options, vio_runs["left"], vio_runs["right"], alignment_dir
                )
                alignment_postcheck = lambda: check_alignment_outputs(
                    alignment_dir
                )
            else:
                manifest_path = write_multi_alignment_manifest(
                    vio_runs, alignment_reference, alignment_dir
                )
                recorder.set_output("map_alignment_input", manifest_path)
                alignment_command = build_multi_alignment_command(
                    options, manifest_path, alignment_dir
                )
                alignment_postcheck = lambda: check_multi_alignment_outputs(
                    alignment_dir, groups
                )
            runner(
                recorder, "map_alignment",
                alignment_command,
                logs_dir / f"{stage_index:02d}_map_alignment.log",
                options.repo_root,
                postcheck=alignment_postcheck,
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
        "--dataset-path", type=Path, required=True, help="Input X3 .mcap or .insv file"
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
        help="Directory containing the Basalt pipeline executables",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=(
            "Parent of the timestamped run directory; defaults to "
            "<dataset directory>/result"
        ),
    )
    parser.add_argument(
        "--x3-mcap-camera-order",
        type=parse_camera_order,
        default="back,front",
    )
    parser.add_argument(
        "--sensor-group",
        choices=("auto", "left", "head", "right", "both", "all"),
        help=("Sensor groups to process; MCAP default auto-discovers all "
              "complete groups, while INSV requires left or right"),
    )
    parser.add_argument(
        "--alignment-reference",
        choices=("auto", "left", "head", "right"), default="auto",
        help="Common map frame; auto prefers head, then left",
    )
    parser.add_argument(
        "--x3-resize-ratio", "--x3-mcap-resize-ratio",
        dest="x3_resize_ratio", type=float, default=0.375,
    )
    parser.add_argument("--x3-downsample", type=int, default=1)
    parser.add_argument(
        "--marg-image-format", choices=("raw", "jpeg", "features"),
        default="features",
        help="Marg-data visual payload (default: precomputed features)",
    )
    parser.add_argument(
        "--marg-jpeg-quality", type=int, default=95,
        help="JPEG quality for compressed marg-data images (default: 95)",
    )
    parser.add_argument(
        "--disable-vio-feature-localmap", action="store_false",
        dest="vio_feature_localmap", default=True,
        help="Disable the fixed descriptor LocalMap for A/B comparison",
    )
    parser.add_argument(
        "--x3-export-cache-root", type=Path,
        help="Persistent INSV JPEG export cache root",
    )
    parser.add_argument(
        "--rebuild-export-cache", action="store_true",
        help="Rebuild the selected INSV export cache entry",
    )
    parser.add_argument(
        "--x3-time-reference", choices=("exposure_center", "frame_pts"),
        default="exposure_center",
    )
    parser.add_argument(
        "--insv-tag-size-m", type=float, default=0.5,
        help="INSV AprilTag square side length in meters (default: 0.5)",
    )
    parser.add_argument(
        "--apriltag-tag-size", action="append", default=[],
        type=parse_apriltag_tag_size, metavar="ID:METERS",
        help=(
            "Repeatable per-ID AprilTag side length; enables a shared "
            "size manifest for cache, VIO, and Mapper"
        ),
    )
    parser.add_argument("--start-frame", type=int, default=800)
    parser.add_argument(
        "--max-duration-s", type=float, default=0.0, metavar="SECONDS",
        help=(
            "Maximum MCAP processing duration from --start-frame in seconds; "
            "0 processes all remaining data"
        ),
    )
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
        resize_ratio=args.x3_resize_ratio,
        downsample=args.x3_downsample,
        start_frame=args.start_frame,
        max_duration_s=args.max_duration_s,
        sensor_group=(
            args.sensor_group
            if args.sensor_group is not None
            else ("auto" if dataset_path.suffix.lower() == ".mcap" else "")
        ),
        alignment_reference=args.alignment_reference,
        export_cache_root=(
            args.x3_export_cache_root.expanduser().resolve()
            if args.x3_export_cache_root is not None else None
        ),
        rebuild_export_cache=args.rebuild_export_cache,
        time_reference=args.x3_time_reference,
        insv_tag_size_m=args.insv_tag_size_m,
        apriltag_tag_sizes=tuple(args.apriltag_tag_size),
        marg_image_format=args.marg_image_format,
        marg_jpeg_quality=args.marg_jpeg_quality,
        vio_feature_localmap=args.vio_feature_localmap,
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
