#!/usr/bin/env python3
#
# BSD 3-Clause License
#
# This file is part of the Basalt project.
# https://gitlab.com/VladyslavUsenko/basalt.git
#

import argparse
import csv
import json
import math
import os
import struct
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


MCAP_MAGIC = b"\x89MCAP0\r\n"
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06

DEFAULT_TOPIC = "/rokae_feed_back/rokae_pose"


class McapError(RuntimeError):
    pass


def read_string(buf: bytes, off: int) -> Tuple[str, int]:
    if off + 4 > len(buf):
        raise McapError("truncated MCAP string length")
    n = struct.unpack_from("<I", buf, off)[0]
    off += 4
    if off + n > len(buf):
        raise McapError("truncated MCAP string payload")
    return buf[off : off + n].decode("utf-8", errors="replace"), off + n


def read_bytes64(buf: bytes, off: int) -> Tuple[bytes, int]:
    if off + 8 > len(buf):
        raise McapError("truncated MCAP bytes length")
    n = struct.unpack_from("<Q", buf, off)[0]
    off += 8
    if off + n > len(buf):
        raise McapError("truncated MCAP bytes payload")
    return buf[off : off + n], off + n


def read_bytes32(buf: bytes, off: int) -> Tuple[bytes, int]:
    if off + 4 > len(buf):
        raise McapError("truncated MCAP bytes length")
    n = struct.unpack_from("<I", buf, off)[0]
    off += 4
    if off + n > len(buf):
        raise McapError("truncated MCAP bytes payload")
    return buf[off : off + n], off + n


def read_string_map(buf: bytes, off: int) -> Tuple[Dict[str, str], int]:
    if off + 4 > len(buf):
        raise McapError("truncated MCAP map length")
    byte_len = struct.unpack_from("<I", buf, off)[0]
    off += 4
    end = off + byte_len
    if end > len(buf):
        raise McapError("truncated MCAP map payload")
    result: Dict[str, str] = {}
    while off < end:
        key, off = read_string(buf, off)
        value, off = read_string(buf, off)
        result[key] = value
    if off != end:
        raise McapError("misaligned MCAP map payload")
    return result, off


def iter_records(buf: bytes) -> Iterator[Tuple[int, bytes]]:
    off = 0
    while off < len(buf):
        if off + 9 > len(buf):
            raise McapError("truncated MCAP record header")
        opcode = buf[off]
        length = struct.unpack_from("<Q", buf, off + 1)[0]
        off += 9
        end = off + length
        if end > len(buf):
            raise McapError("truncated MCAP record payload")
        yield opcode, buf[off:end]
        off = end


def parse_channel(payload: bytes) -> Tuple[int, int, str, str, Dict[str, str]]:
    if len(payload) < 4:
        raise McapError("truncated MCAP channel record")
    channel_id, schema_id = struct.unpack_from("<HH", payload, 0)
    off = 4
    topic, off = read_string(payload, off)
    message_encoding, off = read_string(payload, off)
    metadata, off = read_string_map(payload, off)
    return channel_id, schema_id, topic, message_encoding, metadata


def parse_schema(payload: bytes) -> Tuple[int, str, str]:
    if len(payload) < 2:
        raise McapError("truncated MCAP schema record")
    schema_id = struct.unpack_from("<H", payload, 0)[0]
    off = 2
    name, off = read_string(payload, off)
    encoding, off = read_string(payload, off)
    _data, off = read_bytes32(payload, off)
    return schema_id, name, encoding


def iter_chunk_records(payload: bytes) -> Iterator[Tuple[int, bytes]]:
    if len(payload) < 28:
        raise McapError("truncated MCAP chunk header")
    off = 28
    compression, off = read_string(payload, off)
    records, off = read_bytes64(payload, off)
    if compression:
        raise McapError(
            f"compressed MCAP chunks are not supported by this script: {compression}"
        )
    yield from iter_records(records)


def iter_mcap_records(path: Path) -> Iterator[Tuple[int, bytes]]:
    with path.open("rb") as f:
        magic = f.read(len(MCAP_MAGIC))
        if magic != MCAP_MAGIC:
            raise McapError(f"{path} is not an MCAP file")
        size = path.stat().st_size
        while f.tell() < size - len(MCAP_MAGIC):
            header = f.read(9)
            if not header:
                break
            if len(header) != 9:
                raise McapError("truncated MCAP top-level record header")
            opcode = header[0]
            length = struct.unpack_from("<Q", header, 1)[0]
            payload = f.read(length)
            if len(payload) != length:
                raise McapError("truncated MCAP top-level record payload")
            if opcode == OP_CHUNK:
                yield from iter_chunk_records(payload)
            else:
                yield opcode, payload


def decode_pose_stamped_cdr(data: bytes) -> Tuple[int, np.ndarray, np.ndarray]:
    if len(data) < 4:
        raise McapError("truncated CDR encapsulation")

    # Fast-CDR payload is little-endian in this rosbag. Alignment starts after
    # the 4-byte encapsulation header.
    endian = "<"
    base = 4
    off = base

    if off + 12 > len(data):
        raise McapError("truncated PoseStamped header")
    sec, nsec = struct.unpack_from(endian + "iI", data, off)
    off += 8
    frame_len = struct.unpack_from(endian + "I", data, off)[0]
    off += 4 + frame_len

    off = base + ((off - base + 7) // 8) * 8
    if off + 56 > len(data):
        raise McapError("truncated PoseStamped pose")

    x, y, z, qx, qy, qz, qw = struct.unpack_from(endian + "ddddddd", data, off)
    t_ns = int(sec) * 1_000_000_000 + int(nsec)
    return t_ns, np.array([x, y, z], dtype=np.float64), np.array(
        [qx, qy, qz, qw], dtype=np.float64
    )


def find_mcap_file(gt_path: Path) -> Path:
    if gt_path.is_file():
        return gt_path
    candidates = sorted(gt_path.rglob("*.mcap"))
    if not candidates:
        raise FileNotFoundError(f"no .mcap file found under {gt_path}")
    if len(candidates) > 1:
        print(f"Warning: multiple MCAP files found; using {candidates[0]}")
    return candidates[0]


def load_gt_mcap(
    path: Path, topic: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    channels: Dict[int, str] = {}
    schemas: Dict[int, str] = {}
    t_ns: List[int] = []
    positions: List[np.ndarray] = []
    quats: List[np.ndarray] = []
    log_header_deltas_ns: List[int] = []
    decoded_messages = 0

    for opcode, payload in iter_mcap_records(path):
        if opcode == OP_SCHEMA:
            schema_id, name, _encoding = parse_schema(payload)
            schemas[schema_id] = name
        elif opcode == OP_CHANNEL:
            channel_id, schema_id, channel_topic, _encoding, _metadata = parse_channel(
                payload
            )
            if schemas.get(schema_id) == "geometry_msgs/msg/PoseStamped":
                channels[channel_id] = channel_topic
        elif opcode == OP_MESSAGE:
            if len(payload) < 22:
                raise McapError("truncated MCAP message record")
            channel_id, _sequence, log_time, _publish_time = struct.unpack_from(
                "<HIQQ", payload, 0
            )
            if channels.get(channel_id) != topic:
                continue
            header_t_ns, pos, quat = decode_pose_stamped_cdr(payload[22:])
            t_ns.append(header_t_ns)
            positions.append(pos)
            quats.append(quat)
            log_header_deltas_ns.append(int(log_time) - int(header_t_ns))
            decoded_messages += 1

    if decoded_messages == 0:
        available = sorted(set(channels.values()))
        raise McapError(
            f"no PoseStamped messages decoded for topic {topic}; "
            f"available PoseStamped topics: {available}"
        )

    order = np.argsort(np.array(t_ns, dtype=np.int64))
    times = np.array(t_ns, dtype=np.float64)[order] * 1e-9
    pos_arr = np.vstack(positions)[order]
    quat_arr = np.vstack(quats)[order]
    deltas = np.array(log_header_deltas_ns, dtype=np.int64)
    meta = {
        "topic": topic,
        "mcap_path": str(path),
        "message_count": int(decoded_messages),
        "log_minus_header_ns_mean": float(np.mean(deltas)),
        "log_minus_header_ns_max_abs": int(np.max(np.abs(deltas))),
    }
    return times, pos_arr, quat_arr, meta


def load_tum_trajectory(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    times: List[float] = []
    positions: List[List[float]] = []
    quats: List[List[float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) != 8:
                raise ValueError(f"{path}:{line_no}: expected 8 TUM columns")
            values = [float(v) for v in parts]
            times.append(values[0])
            positions.append(values[1:4])
            quats.append(values[4:8])

    if len(times) < 3:
        raise ValueError(f"{path} does not contain enough trajectory poses")

    return (
        np.array(times, dtype=np.float64),
        np.array(positions, dtype=np.float64),
        np.array(quats, dtype=np.float64),
    )


def normalize_quaternions(q: np.ndarray) -> np.ndarray:
    q = np.array(q, dtype=np.float64, copy=True)
    norms = np.linalg.norm(q, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("zero-length quaternion encountered")
    q /= norms[:, None]
    for i in range(1, len(q)):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] *= -1.0
    return q


def quat_inverse(q: np.ndarray) -> np.ndarray:
    return np.column_stack((-q[:, 0], -q[:, 1], -q[:, 2], q[:, 3]))


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.column_stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


def angular_speed_from_quaternions(
    times: np.ndarray, quats: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    quats = normalize_quaternions(quats)
    dt = np.diff(times)
    valid = dt > 1e-9
    if np.count_nonzero(valid) < 2:
        raise ValueError("not enough strictly increasing timestamps")

    dq = quat_multiply(quat_inverse(quats[:-1]), quats[1:])
    dq = normalize_quaternions(dq)
    angles = 2.0 * np.arctan2(np.linalg.norm(dq[:, :3], axis=1), np.abs(dq[:, 3]))
    mid_times = 0.5 * (times[:-1] + times[1:])
    return mid_times[valid], angles[valid] / dt[valid]


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    denom = float(np.std(a) * np.std(b))
    if denom <= 1e-12:
        return float("nan")
    return float(np.mean((a / (np.std(a) + 1e-12)) * (b / (np.std(b) + 1e-12))))


def score_offset(
    offset_s: float,
    vio_t: np.ndarray,
    vio_w: np.ndarray,
    gt_t: np.ndarray,
    gt_w: np.ndarray,
    min_overlap_samples: int,
) -> Tuple[float, int]:
    mapped_t = vio_t + offset_s
    mask = (mapped_t >= gt_t[0]) & (mapped_t <= gt_t[-1])
    if int(np.count_nonzero(mask)) < min_overlap_samples:
        return float("nan"), int(np.count_nonzero(mask))
    gt_interp = np.interp(mapped_t[mask], gt_t, gt_w)
    return normalized_correlation(vio_w[mask], gt_interp), int(np.count_nonzero(mask))


def search_offset(
    vio_t: np.ndarray,
    vio_w: np.ndarray,
    gt_t: np.ndarray,
    gt_w: np.ndarray,
    initial_offset_s: float,
    search_half_width_s: float,
    search_step_s: float,
    refine_half_width_s: float,
    refine_step_s: float,
    min_overlap_samples: int,
) -> Tuple[float, float, int, List[Tuple[float, float, int]]]:
    coarse_offsets = np.arange(
        initial_offset_s - search_half_width_s,
        initial_offset_s + search_half_width_s + 0.5 * search_step_s,
        search_step_s,
    )
    scores: List[Tuple[float, float, int]] = []
    best_score = -float("inf")
    best_offset = initial_offset_s
    best_overlap = 0

    for offset in coarse_offsets:
        score, overlap = score_offset(
            float(offset), vio_t, vio_w, gt_t, gt_w, min_overlap_samples
        )
        scores.append((float(offset), score, overlap))
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_offset = float(offset)
            best_overlap = overlap

    fine_offsets = np.arange(
        best_offset - refine_half_width_s,
        best_offset + refine_half_width_s + 0.5 * refine_step_s,
        refine_step_s,
    )
    for offset in fine_offsets:
        score, overlap = score_offset(
            float(offset), vio_t, vio_w, gt_t, gt_w, min_overlap_samples
        )
        scores.append((float(offset), score, overlap))
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_offset = float(offset)
            best_overlap = overlap

    if not math.isfinite(best_score):
        raise RuntimeError("failed to find a finite angular velocity correlation score")

    return best_offset, best_score, best_overlap, scores


def write_correlation_csv(
    path: Path,
    scores: Sequence[Tuple[float, float, int]],
    initial_offset_s: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["offset_s", "absolute_offset_s", "correlation", "overlap_samples"]
        )
        for offset, score, overlap in scores:
            writer.writerow(
                [
                    f"{offset - initial_offset_s:.9f}",
                    f"{offset:.9f}",
                    f"{score:.12g}",
                    overlap,
                ]
            )


def write_aligned_csv(
    path: Path,
    offset_s: float,
    vio_t: np.ndarray,
    vio_w: np.ndarray,
    gt_t: np.ndarray,
    gt_w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mapped_t = vio_t + offset_s
    mask = (mapped_t >= gt_t[0]) & (mapped_t <= gt_t[-1])
    gt_interp = np.interp(mapped_t[mask], gt_t, gt_w)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_vio_s", "t_gt_epoch_s", "omega_vio", "omega_gt_interp"])
        for t_vio, t_gt, w_vio, w_gt in zip(
            vio_t[mask], mapped_t[mask], vio_w[mask], gt_interp
        ):
            writer.writerow(
                [f"{t_vio:.9f}", f"{t_gt:.9f}", f"{w_vio:.12g}", f"{w_gt:.12g}"]
            )
    return vio_t[mask], vio_w[mask], gt_interp


def polyline(points: Sequence[Tuple[float, float]], color: str, width: float = 1.3) -> str:
    if not points:
        return ""
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" />'
    )


def downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 3000) -> Tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_points:
        return x, y
    idx = np.linspace(0, len(x) - 1, max_points).astype(np.int64)
    return x[idx], y[idx]


def downsample_indices(count: int, max_points: int) -> np.ndarray:
    if count <= max_points:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, max_points).astype(np.int64))


def set_equal_3d_axes(ax: object, positions: np.ndarray) -> None:
    mins = np.min(positions, axis=0)
    maxs = np.max(positions, axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * float(np.max(maxs - mins))
    if radius <= 0.0:
        radius = 1.0
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def write_trajectory_3d_svg(
    path: Path,
    vio_positions: np.ndarray,
    gt_positions: np.ndarray,
    vio_ate_translation: np.ndarray,
    max_points: int = 6000,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to write the 3D trajectory visualization"
        ) from exc

    vio_mask = np.all(np.isfinite(vio_positions), axis=1) & np.isfinite(vio_ate_translation)
    gt_mask = np.all(np.isfinite(gt_positions), axis=1)
    if not np.any(vio_mask):
        raise ValueError(f"no finite VIO points to plot for {path}")
    if not np.any(gt_mask):
        raise ValueError(f"no finite GT points to plot for {path}")

    vio_plot = vio_positions[vio_mask]
    vio_error_plot = vio_ate_translation[vio_mask]
    gt_plot = gt_positions[gt_mask]
    vio_idx = downsample_indices(len(vio_plot), max_points)
    gt_idx = downsample_indices(len(gt_plot), max_points)
    vio_plot = vio_plot[vio_idx]
    vio_error_plot = vio_error_plot[vio_idx]
    gt_plot = gt_plot[gt_idx]

    finite_errors = vio_error_plot[np.isfinite(vio_error_plot)]
    err_min = float(np.min(finite_errors))
    err_max = float(np.max(finite_errors))
    if err_min == err_max:
        pad = max(1e-6, abs(err_min) * 0.05)
        err_min -= pad
        err_max += pad
    norm = Normalize(vmin=err_min, vmax=err_max)

    fig = plt.figure(figsize=(14.0, 6.4))
    ax_vio = fig.add_subplot(1, 2, 1, projection="3d")
    ax_gt = fig.add_subplot(1, 2, 2, projection="3d")

    if len(vio_plot) >= 2:
        segments = np.stack([vio_plot[:-1], vio_plot[1:]], axis=1)
        segment_errors = 0.5 * (vio_error_plot[:-1] + vio_error_plot[1:])
        collection = Line3DCollection(
            segments,
            cmap="viridis",
            norm=norm,
            linewidth=1.4,
        )
        collection.set_array(segment_errors)
        ax_vio.add_collection3d(collection)
        color_mappable = collection
    else:
        color_mappable = ax_vio.scatter(
            vio_plot[:, 0],
            vio_plot[:, 1],
            vio_plot[:, 2],
            c=vio_error_plot,
            cmap="viridis",
            norm=norm,
            s=8,
        )

    ax_gt.plot(gt_plot[:, 0], gt_plot[:, 1], gt_plot[:, 2], color="#222222", linewidth=1.4)
    ax_vio.scatter(vio_plot[0, 0], vio_plot[0, 1], vio_plot[0, 2], color="#2ca02c", s=18)
    ax_vio.scatter(vio_plot[-1, 0], vio_plot[-1, 1], vio_plot[-1, 2], color="#d62728", s=18)
    ax_gt.scatter(gt_plot[0, 0], gt_plot[0, 1], gt_plot[0, 2], color="#2ca02c", s=18)
    ax_gt.scatter(gt_plot[-1, 0], gt_plot[-1, 1], gt_plot[-1, 2], color="#d62728", s=18)

    all_positions = np.vstack([vio_plot, gt_plot])
    for ax in (ax_vio, ax_gt):
        set_equal_3d_axes(ax, all_positions)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.view_init(elev=28.0, azim=-62.0)

    ax_vio.set_title("Hand-eye aligned VIO, colored by ATE")
    ax_gt.set_title("GT trajectory")
    cbar = fig.colorbar(color_mappable, ax=ax_vio, fraction=0.046, pad=0.08)
    cbar.set_label("ATE translation [m]")
    fig.suptitle("3D Trajectory Evaluation")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def write_xy_svg(
    path: Path,
    title: str,
    series: Sequence[Tuple[str, np.ndarray, np.ndarray, str]],
    x_label: str,
    y_label: str,
    width: int = 1200,
    height: int = 620,
) -> None:
    margin_left = 82
    margin_right = 28
    margin_top = 48
    margin_bottom = 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    finite_x: List[np.ndarray] = []
    finite_y: List[np.ndarray] = []
    for _name, x, y, _color in series:
        mask = np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            finite_x.append(x[mask])
            finite_y.append(y[mask])
    if not finite_x:
        raise ValueError(f"no finite points to plot for {path}")

    x_min = min(float(np.min(v)) for v in finite_x)
    x_max = max(float(np.max(v)) for v in finite_x)
    y_min = min(float(np.min(v)) for v in finite_y)
    y_max = max(float(np.max(v)) for v in finite_y)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    y_pad = 0.05 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    def sx(v: float) -> float:
        return margin_left + (v - x_min) / (x_max - x_min) * plot_w

    def sy(v: float) -> float:
        return margin_top + (y_max - v) / (y_max - y_min) * plot_h

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#cccccc"/>',
    ]

    for i in range(6):
        gx = margin_left + i * plot_w / 5.0
        gy = margin_top + i * plot_h / 5.0
        xv = x_min + i * (x_max - x_min) / 5.0
        yv = y_max - i * (y_max - y_min) / 5.0
        lines.append(f'<line x1="{gx:.2f}" y1="{margin_top}" x2="{gx:.2f}" y2="{margin_top + plot_h}" stroke="#eeeeee"/>')
        lines.append(f'<line x1="{margin_left}" y1="{gy:.2f}" x2="{margin_left + plot_w}" y2="{gy:.2f}" stroke="#eeeeee"/>')
        lines.append(f'<text x="{gx:.2f}" y="{height - 42}" text-anchor="middle" font-family="monospace" font-size="11">{xv:.2f}</text>')
        lines.append(f'<text x="{margin_left - 10}" y="{gy + 4:.2f}" text-anchor="end" font-family="monospace" font-size="11">{yv:.2f}</text>')

    for name, x, y, color in series:
        mask = np.isfinite(x) & np.isfinite(y)
        xs, ys = downsample_xy(x[mask], y[mask])
        pts = [(sx(float(a)), sy(float(b))) for a, b in zip(xs, ys)]
        lines.append(polyline(pts, color))

    lines.append(f'<text x="{width / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="13">{x_label}</text>')
    lines.append(f'<text x="18" y="{height / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {height / 2:.1f})" font-family="sans-serif" font-size="13">{y_label}</text>')

    legend_x = margin_left + 10
    legend_y = margin_top + 20
    for i, (name, _x, _y, color) in enumerate(series):
        y = legend_y + i * 20
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 28}" y2="{y}" stroke="{color}" stroke-width="2"/>')
        lines.append(f'<text x="{legend_x + 36}" y="{y + 4}" font-family="sans-serif" font-size="12">{name}</text>')

    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def finite_score_arrays(
    scores: Sequence[Tuple[float, float, int]]
) -> Tuple[np.ndarray, np.ndarray]:
    offsets = np.array([v[0] for v in scores], dtype=np.float64)
    corr = np.array([v[1] for v in scores], dtype=np.float64)
    mask = np.isfinite(corr)
    return offsets[mask], corr[mask]


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        raise ValueError("zero-length quaternion encountered")
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def project_to_so3(matrix: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(matrix)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def rot_angle_rad(r: np.ndarray) -> float:
    c = 0.5 * (float(np.trace(r)) - 1.0)
    c = max(-1.0, min(1.0, c))
    return float(math.acos(c))


def make_poses(positions: np.ndarray, quats: np.ndarray) -> np.ndarray:
    quats = normalize_quaternions(quats)
    poses = np.tile(np.eye(4, dtype=np.float64), (len(positions), 1, 1))
    poses[:, :3, 3] = positions
    for i, q in enumerate(quats):
        poses[i, :3, :3] = quat_to_rot(q)
    return poses


def invert_pose(t: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    r = t[:3, :3]
    p = t[:3, 3]
    inv[:3, :3] = r.T
    inv[:3, 3] = -r.T @ p
    return inv


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta0 = math.acos(dot)
    theta = theta0 * alpha
    sin_theta = math.sin(theta)
    sin_theta0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    return s0 * q0 + s1 * q1


def interpolate_poses(
    query_times: np.ndarray,
    ref_times: np.ndarray,
    ref_positions: np.ndarray,
    ref_quats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    quats = normalize_quaternions(ref_quats)
    valid = (query_times >= ref_times[0]) & (query_times <= ref_times[-1])
    q_times = query_times[valid]
    positions: List[np.ndarray] = []
    out_quats: List[np.ndarray] = []
    for t in q_times:
        j = int(np.searchsorted(ref_times, t, side="right"))
        if j <= 0:
            positions.append(ref_positions[0])
            out_quats.append(quats[0])
            continue
        if j >= len(ref_times):
            positions.append(ref_positions[-1])
            out_quats.append(quats[-1])
            continue
        t0 = float(ref_times[j - 1])
        t1 = float(ref_times[j])
        alpha = 0.0 if t1 == t0 else (float(t) - t0) / (t1 - t0)
        positions.append((1.0 - alpha) * ref_positions[j - 1] + alpha * ref_positions[j])
        out_quats.append(slerp(quats[j - 1], quats[j], alpha))
    return valid, np.vstack(positions), np.vstack(out_quats)


def umeyama_se3(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, _svals, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0.0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    t = dst_mean - r @ src_mean
    return r, t


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, svals, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0.0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    scale = float(np.sum(svals * d) / var_src) if var_src > 0.0 else 1.0
    t = dst_mean - scale * r @ src_mean
    return scale, r, t


def value_stats(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"count": 0}
    return {
        "count": int(len(values)),
        "rmse": float(math.sqrt(np.mean(values * values))),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p95": float(np.percentile(values, 95.0)),
    }


def path_length(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))


def cumulative_distance(positions: np.ndarray) -> np.ndarray:
    distances = np.zeros(len(positions), dtype=np.float64)
    if len(positions) < 2:
        return distances
    distances[1:] = np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    return distances


def make_transform(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform


def apply_transform_to_poses(transform: np.ndarray, poses: np.ndarray) -> np.ndarray:
    return transform[None, :, :] @ poses


def rot_to_quat(r: np.ndarray) -> np.ndarray:
    r = project_to_so3(r)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    else:
        diag = np.diag(r)
        i = int(np.argmax(diag))
        if i == 0:
            s = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
            qw = (r[2, 1] - r[1, 2]) / s
            qx = 0.25 * s
            qy = (r[0, 1] + r[1, 0]) / s
            qz = (r[0, 2] + r[2, 0]) / s
        elif i == 1:
            s = math.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
            qw = (r[0, 2] - r[2, 0]) / s
            qx = (r[0, 1] + r[1, 0]) / s
            qy = 0.25 * s
            qz = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
            qw = (r[1, 0] - r[0, 1]) / s
            qx = (r[0, 2] + r[2, 0]) / s
            qy = (r[1, 2] + r[2, 1]) / s
            qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        raise ValueError("failed to convert rotation matrix to quaternion")
    return q / n


def pose_error_arrays(
    gt_poses: np.ndarray, pred_poses: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    trans_errors: List[float] = []
    rot_errors_deg: List[float] = []
    for gt_pose, pred_pose in zip(gt_poses, pred_poses):
        err = invert_pose(gt_pose) @ pred_pose
        trans_errors.append(float(np.linalg.norm(err[:3, 3])))
        rot_errors_deg.append(float(math.degrees(rot_angle_rad(err[:3, :3]))))
    return (
        np.array(trans_errors, dtype=np.float64),
        np.array(rot_errors_deg, dtype=np.float64),
    )


def average_rotations(rotations: Sequence[np.ndarray]) -> np.ndarray:
    if not rotations:
        raise ValueError("cannot average an empty rotation list")
    accum = np.zeros((4, 4), dtype=np.float64)
    for rotation in rotations:
        q = rot_to_quat(rotation)
        accum += np.outer(q, q)
    evals, evecs = np.linalg.eigh(accum)
    q_avg = evecs[:, int(np.argmax(evals))]
    if q_avg[3] < 0.0:
        q_avg *= -1.0
    return quat_to_rot(q_avg)


def apply_right_rotation_to_pose_orientations(
    poses: np.ndarray, right_rotation: np.ndarray
) -> np.ndarray:
    result = np.array(poses, dtype=np.float64, copy=True)
    result[:, :3, :3] = result[:, :3, :3] @ right_rotation
    return result


def select_start_index(distances: np.ndarray, skip_distance_m: float) -> int:
    if skip_distance_m < 0.0:
        raise ValueError("--eval-skip-distance-m must be non-negative")
    start_idx = int(np.searchsorted(distances, skip_distance_m, side="left"))
    if start_idx >= len(distances):
        raise RuntimeError(
            f"eval skip distance {skip_distance_m:.3f} m exceeds overlap "
            f"trajectory length {float(distances[-1]):.3f} m"
        )
    return start_idx


def select_alignment_indices(
    distances: np.ndarray, start_idx: int, align_distance_m: float, min_samples: int
) -> Tuple[int, int]:
    if align_distance_m <= 0.0:
        raise ValueError("--align-distance-m must be positive")
    start_distance = float(distances[start_idx])
    target_distance = start_distance + align_distance_m
    end_idx = int(np.searchsorted(distances, target_distance, side="left"))
    if end_idx >= len(distances):
        raise RuntimeError(
            "not enough trajectory length for alignment window: "
            f"start={start_distance:.3f} m, requested={align_distance_m:.3f} m, "
            f"available={float(distances[-1] - start_distance):.3f} m"
        )
    sample_count = end_idx - start_idx + 1
    if sample_count < min_samples:
        raise RuntimeError(
            "not enough samples in alignment window: "
            f"count={sample_count}, required={min_samples}, "
            f"align_distance_m={align_distance_m:.3f}"
        )
    return start_idx, end_idx


def write_tum_trajectory(path: Path, times: np.ndarray, poses: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        for t, pose in zip(times, poses):
            quat = rot_to_quat(pose[:3, :3])
            pos = pose[:3, 3]
            f.write(
                f"{t:.9f} {pos[0]:.12g} {pos[1]:.12g} {pos[2]:.12g} "
                f"{quat[0]:.12g} {quat[1]:.12g} {quat[2]:.12g} {quat[3]:.12g}\n"
            )


def rpe_metrics(
    times: np.ndarray, gt_poses: np.ndarray, pred_poses: np.ndarray, deltas_s: Sequence[float]
) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for delta in deltas_s:
        trans_errors: List[float] = []
        rot_errors_deg: List[float] = []
        for i, t in enumerate(times):
            j = int(np.searchsorted(times, t + delta, side="left"))
            if j >= len(times):
                break
            gt_rel = invert_pose(gt_poses[i]) @ gt_poses[j]
            pred_rel = invert_pose(pred_poses[i]) @ pred_poses[j]
            err = invert_pose(gt_rel) @ pred_rel
            trans_errors.append(float(np.linalg.norm(err[:3, 3])))
            rot_errors_deg.append(float(math.degrees(rot_angle_rad(err[:3, :3]))))
        key = f"{delta:g}s"
        result[key] = {
            "translation_m": value_stats(np.array(trans_errors, dtype=np.float64)),
            "rotation_deg": value_stats(np.array(rot_errors_deg, dtype=np.float64)),
        }
    return result


def rpe_distance_metrics(
    reference_distances: np.ndarray,
    gt_poses: np.ndarray,
    pred_poses: np.ndarray,
    segments_m: Sequence[float],
) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for segment in segments_m:
        if segment <= 0.0:
            raise ValueError("distance RPE segments must be positive")
        trans_errors: List[float] = []
        rot_errors_deg: List[float] = []
        trans_percent: List[float] = []
        prev_start_distance = -float("inf")
        for i, distance in enumerate(reference_distances):
            if distance - prev_start_distance < 0.05:
                continue
            j = int(np.searchsorted(reference_distances, distance + segment, side="left"))
            if j >= len(reference_distances):
                break
            actual_segment = float(reference_distances[j] - distance)
            if actual_segment <= 0.0:
                continue
            gt_rel = invert_pose(gt_poses[i]) @ gt_poses[j]
            pred_rel = invert_pose(pred_poses[i]) @ pred_poses[j]
            err = invert_pose(gt_rel) @ pred_rel
            trans_error = float(np.linalg.norm(err[:3, 3]))
            rot_error_deg = float(math.degrees(rot_angle_rad(err[:3, :3])))
            trans_errors.append(trans_error)
            rot_errors_deg.append(rot_error_deg)
            trans_percent.append(trans_error / actual_segment)
            prev_start_distance = float(distance)
        key = f"{segment:g}m"
        result[key] = {
            "translation_m": value_stats(np.array(trans_errors, dtype=np.float64)),
            "translation_percent": value_stats(np.array(trans_percent, dtype=np.float64)),
            "rotation_deg": value_stats(np.array(rot_errors_deg, dtype=np.float64)),
        }
    return result


def relative_motion_pairs(
    times: np.ndarray,
    vio_poses: np.ndarray,
    gt_poses: np.ndarray,
    step_s: float,
    min_rotation_deg: float,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, object]]:
    if step_s <= 0.0:
        raise ValueError("--hand-eye-motion-step-s must be positive")
    if min_rotation_deg < 0.0:
        raise ValueError("--hand-eye-min-rotation-deg must be non-negative")
    vio_motions: List[np.ndarray] = []
    gt_motions: List[np.ndarray] = []
    rejected_small_rotation = 0
    total_pairs = 0
    min_rotation_rad = math.radians(min_rotation_deg)
    for i, t in enumerate(times):
        j = int(np.searchsorted(times, t + step_s, side="left"))
        if j >= len(times):
            break
        total_pairs += 1
        vio_rel = invert_pose(vio_poses[i]) @ vio_poses[j]
        gt_rel = invert_pose(gt_poses[i]) @ gt_poses[j]
        vio_angle = rot_angle_rad(vio_rel[:3, :3])
        gt_angle = rot_angle_rad(gt_rel[:3, :3])
        if max(vio_angle, gt_angle) < min_rotation_rad:
            rejected_small_rotation += 1
            continue
        vio_motions.append(vio_rel)
        gt_motions.append(gt_rel)
    diagnostics = {
        "motion_step_s": step_s,
        "min_rotation_deg": min_rotation_deg,
        "candidate_pair_count": int(total_pairs),
        "used_pair_count": int(len(vio_motions)),
        "rejected_small_rotation_count": int(rejected_small_rotation),
    }
    return vio_motions, gt_motions, diagnostics


def estimate_hand_eye_translation_from_relative_motions(
    vio_motions: Sequence[np.ndarray],
    gt_motions: Sequence[np.ndarray],
    r_vio_body_to_gt_body: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object]]:
    if len(vio_motions) != len(gt_motions):
        raise ValueError("VIO and GT motion pair counts differ")
    if len(vio_motions) < 3:
        raise RuntimeError("not enough relative motion pairs to estimate hand-eye translation")
    lhs_blocks: List[np.ndarray] = []
    rhs_blocks: List[np.ndarray] = []
    rotation_residual_deg: List[float] = []
    for vio_rel, gt_rel in zip(vio_motions, gt_motions):
        r_a = vio_rel[:3, :3]
        t_a = vio_rel[:3, 3]
        r_b = gt_rel[:3, :3]
        t_b = gt_rel[:3, 3]
        lhs_blocks.append(r_a - np.eye(3, dtype=np.float64))
        rhs_blocks.append(r_vio_body_to_gt_body @ t_b - t_a)
        r_err = (r_a @ r_vio_body_to_gt_body).T @ (r_vio_body_to_gt_body @ r_b)
        rotation_residual_deg.append(float(math.degrees(rot_angle_rad(r_err))))
    lhs = np.vstack(lhs_blocks)
    rhs = np.concatenate(rhs_blocks)
    t_x, residuals, rank, singular_values = np.linalg.lstsq(lhs, rhs, rcond=None)
    residual_vec = lhs @ t_x - rhs
    diagnostics = {
        "linear_rank": int(rank),
        "linear_singular_values": [float(v) for v in singular_values],
        "linear_condition_number": float(singular_values[0] / singular_values[-1])
        if len(singular_values) > 0 and singular_values[-1] > 1e-12
        else None,
        "translation_residual_m": value_stats(residual_vec.reshape(-1)),
        "motion_rotation_residual_deg": value_stats(
            np.array(rotation_residual_deg, dtype=np.float64)
        ),
        "lstsq_residual_sum": float(residuals[0]) if len(residuals) else 0.0,
    }
    return t_x, diagnostics


def quaternion_left_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    x, y, z, w = q
    return np.array(
        [
            [w, -z, y, x],
            [z, w, -x, y],
            [-y, x, w, z],
            [-x, -y, -z, w],
        ],
        dtype=np.float64,
    )


def quaternion_right_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    x, y, z, w = q
    return np.array(
        [
            [w, z, -y, x],
            [-z, w, x, y],
            [y, -x, w, z],
            [-x, -y, -z, w],
        ],
        dtype=np.float64,
    )


def hand_eye_rotation_residuals_deg(
    vio_motions: Sequence[np.ndarray],
    gt_motions: Sequence[np.ndarray],
    r_vio_body_to_gt_body: np.ndarray,
) -> np.ndarray:
    if len(vio_motions) != len(gt_motions):
        raise ValueError("VIO and GT motion pair counts differ")
    residuals: List[float] = []
    for vio_rel, gt_rel in zip(vio_motions, gt_motions):
        r_a = vio_rel[:3, :3]
        r_b = gt_rel[:3, :3]
        r_err = (r_a @ r_vio_body_to_gt_body).T @ (
            r_vio_body_to_gt_body @ r_b
        )
        residuals.append(float(math.degrees(rot_angle_rad(r_err))))
    return np.array(residuals, dtype=np.float64)


def estimate_hand_eye_rotation_from_relative_motions(
    vio_motions: Sequence[np.ndarray],
    gt_motions: Sequence[np.ndarray],
    initial_rotation: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    if len(vio_motions) != len(gt_motions):
        raise ValueError("VIO and GT motion pair counts differ")
    if len(vio_motions) < 3:
        raise RuntimeError("not enough relative motion pairs to estimate hand-eye rotation")

    normal_matrix = np.zeros((4, 4), dtype=np.float64)
    for vio_rel, gt_rel in zip(vio_motions, gt_motions):
        q_a = rot_to_quat(vio_rel[:3, :3])
        q_b = rot_to_quat(gt_rel[:3, :3])
        if q_a[3] < 0.0:
            q_a *= -1.0
        if q_b[3] < 0.0:
            q_b *= -1.0
        constraint = quaternion_left_matrix(q_a) - quaternion_right_matrix(q_b)
        normal_matrix += constraint.T @ constraint

    if not np.all(np.isfinite(normal_matrix)):
        raise RuntimeError("non-finite hand-eye rotation normal matrix")
    eigenvalues, eigenvectors = np.linalg.eigh(normal_matrix)
    if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
        raise RuntimeError("non-finite hand-eye rotation eigensystem")
    largest_eigenvalue = max(float(eigenvalues[-1]), np.finfo(np.float64).eps)
    observability_ratio = float(eigenvalues[1] / largest_eigenvalue)
    if observability_ratio <= 1e-8:
        raise RuntimeError(
            "hand-eye rotation is unobservable: "
            f"second-smallest-to-largest eigenvalue ratio={observability_ratio:.3g}"
        )

    q_x = np.array(eigenvectors[:, 0], dtype=np.float64, copy=True)
    q_norm = float(np.linalg.norm(q_x))
    if q_norm <= np.finfo(np.float64).eps:
        raise RuntimeError("zero-length hand-eye rotation quaternion")
    q_x /= q_norm
    if q_x[3] < 0.0:
        q_x *= -1.0
    refined_rotation = quat_to_rot(q_x)
    refined_residuals = hand_eye_rotation_residuals_deg(
        vio_motions, gt_motions, refined_rotation
    )
    diagnostics: Dict[str, object] = {
        "solver": "quaternion_left_right_eigen",
        "normal_matrix_eigenvalues": [float(v) for v in eigenvalues],
        "observability_ratio": observability_ratio,
        "weak_observability_threshold": 1e-4,
        "unobservable_threshold": 1e-8,
        "weakly_observable": observability_ratio <= 1e-4,
        "refined_motion_rotation_residual_deg": value_stats(refined_residuals),
    }
    if initial_rotation is not None:
        initial_residuals = hand_eye_rotation_residuals_deg(
            vio_motions, gt_motions, initial_rotation
        )
        diagnostics["initial_motion_rotation_residual_deg"] = value_stats(
            initial_residuals
        )
        diagnostics["rotation_change_deg"] = float(
            math.degrees(rot_angle_rad(initial_rotation.T @ refined_rotation))
        )
    return refined_rotation, diagnostics


def refine_hand_eye_transforms(
    vio_poses: np.ndarray,
    gt_poses: np.ndarray,
    vio_motions: Sequence[np.ndarray],
    gt_motions: Sequence[np.ndarray],
    align_start_idx: int,
    align_end_idx: int,
    initial_rotation: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    if align_start_idx < 0 or align_end_idx < align_start_idx:
        raise ValueError("invalid refined hand-eye alignment window")
    if align_end_idx >= len(vio_poses) or align_end_idx >= len(gt_poses):
        raise ValueError("refined hand-eye alignment window exceeds pose range")

    refined_rotation, rotation_diagnostics = (
        estimate_hand_eye_rotation_from_relative_motions(
            vio_motions, gt_motions, initial_rotation
        )
    )
    refined_translation, translation_diagnostics = (
        estimate_hand_eye_translation_from_relative_motions(
            vio_motions, gt_motions, refined_rotation
        )
    )
    body_transform = make_hand_eye_transform(refined_rotation, refined_translation)
    local_poses = vio_poses @ body_transform
    alignment_indices = range(align_start_idx, align_end_idx + 1)
    world_rotation = average_rotations(
        [
            gt_poses[i, :3, :3] @ local_poses[i, :3, :3].T
            for i in alignment_indices
        ]
    )
    local_positions = local_poses[align_start_idx : align_end_idx + 1, :3, 3]
    gt_positions = gt_poses[align_start_idx : align_end_idx + 1, :3, 3]
    world_translation = np.mean(
        gt_positions - (world_rotation @ local_positions.T).T, axis=0
    )
    world_transform = make_transform(world_rotation, world_translation)
    diagnostics = {
        "rotation_solver": rotation_diagnostics,
        "translation_solver": translation_diagnostics,
        "world_alignment": {
            "rotation_source": "absolute_attitude_average",
            "translation_source": "mean_position_residual",
            "start_index": int(align_start_idx),
            "end_index": int(align_end_idx),
            "sample_count": int(align_end_idx - align_start_idx + 1),
        },
    }
    return world_transform, body_transform, diagnostics


def make_hand_eye_transform(
    r_vio_body_to_gt_body: np.ndarray, t_vio_body_to_gt_body: np.ndarray
) -> np.ndarray:
    return make_transform(r_vio_body_to_gt_body, t_vio_body_to_gt_body)


def safe_rmse(metric: Dict[str, object]) -> Optional[float]:
    value = metric.get("rmse")
    return float(value) if isinstance(value, (int, float)) else None


def rmse_delta(before: Dict[str, object], after: Dict[str, object]) -> Dict[str, Optional[float]]:
    before_rmse = safe_rmse(before)
    after_rmse = safe_rmse(after)
    if before_rmse is None or after_rmse is None:
        return {"before": before_rmse, "after": after_rmse, "delta": None, "ratio": None}
    return {
        "before": before_rmse,
        "after": after_rmse,
        "delta": after_rmse - before_rmse,
        "ratio": after_rmse / before_rmse if before_rmse > 1e-12 else None,
    }


def metric_rmse(metric: object) -> Optional[float]:
    if not isinstance(metric, dict):
        return None
    value = metric.get("rmse")
    return float(value) if isinstance(value, (int, float)) else None


def hand_eye_core_metric_rows(hand_eye_summary: Dict[str, object]) -> List[Dict[str, object]]:
    if not hand_eye_summary.get("enabled"):
        return []

    def make_row(label: str, translation_metric: object, rotation_metric: object) -> Dict[str, object]:
        trans_rmse_m = metric_rmse(translation_metric)
        rot_rmse_deg = metric_rmse(rotation_metric)
        return {
            "metric": label,
            "position_error_rmse_cm": trans_rmse_m * 100.0 if trans_rmse_m is not None else None,
            "rotation_error_rmse_deg": rot_rmse_deg,
        }

    rows = [
        make_row(
            "ATE",
            hand_eye_summary.get("ate_translation_m"),
            hand_eye_summary.get("ate_rotation_deg"),
        )
    ]
    rpe_distance = hand_eye_summary.get("rpe_distance", {})
    if not isinstance(rpe_distance, dict):
        rpe_distance = {}
    for distance in ("1m", "5m", "10m"):
        metrics = rpe_distance.get(distance, {})
        if not isinstance(metrics, dict):
            metrics = {}
        rows.append(
            make_row(
                f"{distance} RTE",
                metrics.get("translation_m"),
                metrics.get("rotation_deg"),
            )
        )
    return rows


def format_core_metrics_table(rows: Sequence[Dict[str, object]]) -> str:
    def format_value(value: object) -> str:
        return f"{float(value):.4f}" if isinstance(value, (int, float)) else "-"

    lines = [
        "| metric | position error rmse (cm) | rotation error rmse (deg) |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {metric} | {position} | {rotation} |".format(
                metric=row.get("metric", "-"),
                position=format_value(row.get("position_error_rmse_cm")),
                rotation=format_value(row.get("rotation_error_rmse_deg")),
            )
        )
    return "\n".join(lines)


def write_core_metrics_table(
    output_dir: Path,
    rows: Sequence[Dict[str, object]],
    stem: str = "hand_eye",
) -> Dict[str, str]:
    csv_path = output_dir / f"{stem}_core_metrics.csv"
    md_path = output_dir / f"{stem}_core_metrics.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["metric", "position error rmse(cm)", "rotation error rmse(deg)"]
        )
        for row in rows:
            writer.writerow(
                [
                    row.get("metric", ""),
                    "" if row.get("position_error_rmse_cm") is None else f"{float(row['position_error_rmse_cm']):.6f}",
                    "" if row.get("rotation_error_rmse_deg") is None else f"{float(row['rotation_error_rmse_deg']):.6f}",
                ]
            )
    md_path.write_text(format_core_metrics_table(rows) + "\n", encoding="utf-8")
    return {"core_metrics_csv": str(csv_path), "core_metrics_md": str(md_path)}


def parse_float_list(text: str) -> List[float]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError("expected at least one numeric value")
    return values


def matrix_to_list(matrix: np.ndarray) -> List[List[float]]:
    return [[float(v) for v in row] for row in matrix]


def evaluate_trajectory(
    output_dir: Path,
    absolute_offset_s: float,
    vio_pose_t: np.ndarray,
    vio_positions: np.ndarray,
    vio_quats: np.ndarray,
    gt_pose_t: np.ndarray,
    gt_positions: np.ndarray,
    gt_quats: np.ndarray,
    rpe_deltas_s: Sequence[float],
    rpe_distance_segments_m: Sequence[float],
    align_distance_m: float,
    eval_skip_distance_m: float,
    min_eval_samples: int,
    align_scale: bool,
    keep_raw_rotation_diagnostic: bool,
    align_attitude: bool,
    estimate_hand_eye: bool,
    hand_eye_use_full_trajectory: bool,
    hand_eye_motion_step_s: float,
    hand_eye_min_rotation_deg: float,
    hand_eye_max_translation_m: float,
) -> Dict[str, object]:
    mapped_vio_t = vio_pose_t + absolute_offset_s
    valid, paired_gt_positions_all, paired_gt_quats_all = interpolate_poses(
        mapped_vio_t, gt_pose_t, gt_positions, gt_quats
    )
    paired_gt_t_all = mapped_vio_t[valid]
    paired_vio_t_all = vio_pose_t[valid]
    paired_vio_positions_all = vio_positions[valid]
    paired_vio_quats_all = vio_quats[valid]
    if len(paired_gt_t_all) < min_eval_samples:
        raise RuntimeError(
            f"not enough overlapping poses for trajectory evaluation: {len(paired_gt_t_all)}"
        )

    raw_paired_vio_positions_all = np.array(
        paired_vio_positions_all, dtype=np.float64, copy=True
    )
    gt_overlap_len = path_length(paired_gt_positions_all)
    raw_vio_overlap_len = path_length(raw_paired_vio_positions_all)
    scale_alignment_scale = (
        float(gt_overlap_len / raw_vio_overlap_len) if raw_vio_overlap_len > 0.0 else None
    )
    if align_scale:
        if scale_alignment_scale is None:
            raise RuntimeError(
                "cannot align scale from trajectory length because raw VIO overlap "
                "path length is zero"
            )
        paired_vio_positions_all = raw_paired_vio_positions_all * scale_alignment_scale

    paired_vio_distance_all = cumulative_distance(paired_vio_positions_all)
    eval_start_idx = select_start_index(paired_vio_distance_all, eval_skip_distance_m)
    align_start_idx, align_end_idx = select_alignment_indices(
        paired_vio_distance_all, eval_start_idx, align_distance_m, min_eval_samples
    )

    se3_r, se3_t = umeyama_se3(
        paired_vio_positions_all[align_start_idx : align_end_idx + 1],
        paired_gt_positions_all[align_start_idx : align_end_idx + 1],
    )
    t_gt_vio_se3 = make_transform(se3_r, se3_t)

    eval_slice = slice(eval_start_idx, None)
    eval_gt_t = paired_gt_t_all[eval_slice]
    eval_vio_t = paired_vio_t_all[eval_slice]
    eval_gt_positions = paired_gt_positions_all[eval_slice]
    eval_gt_quats = paired_gt_quats_all[eval_slice]
    eval_vio_positions = paired_vio_positions_all[eval_slice]
    eval_raw_vio_positions = raw_paired_vio_positions_all[eval_slice]
    eval_vio_quats = paired_vio_quats_all[eval_slice]
    if len(eval_gt_t) < min_eval_samples:
        raise RuntimeError(
            f"not enough poses after eval skip: {len(eval_gt_t)}, required {min_eval_samples}"
        )

    gt_poses = make_poses(eval_gt_positions, eval_gt_quats)
    vio_poses = make_poses(eval_vio_positions, eval_vio_quats)
    se3_position_aligned_vio_poses = apply_transform_to_poses(t_gt_vio_se3, vio_poses)
    attitude_alignment_rotation = np.eye(3, dtype=np.float64)
    if align_attitude:
        align_start_local = align_start_idx - eval_start_idx
        align_end_local = align_end_idx - eval_start_idx
        attitude_alignment_rotation = average_rotations(
            [
                se3_position_aligned_vio_poses[i, :3, :3].T @ gt_poses[i, :3, :3]
                for i in range(align_start_local, align_end_local + 1)
            ]
        )
    aligned_vio_poses = apply_right_rotation_to_pose_orientations(
        se3_position_aligned_vio_poses, attitude_alignment_rotation
    )
    aligned_vio_positions = aligned_vio_poses[:, :3, 3]

    ate_translation, ate_rotation_deg = pose_error_arrays(gt_poses, aligned_vio_poses)

    sim3_scale, sim3_r, sim3_t = umeyama_sim3(eval_vio_positions, eval_gt_positions)
    sim3_positions = (sim3_scale * (sim3_r @ eval_vio_positions.T)).T + sim3_t
    sim3_ate = np.linalg.norm(sim3_positions - eval_gt_positions, axis=1)

    gt_distance = cumulative_distance(eval_gt_positions)
    raw_vio_distance = cumulative_distance(eval_raw_vio_positions)
    vio_distance = cumulative_distance(eval_vio_positions)
    aligned_vio_distance = cumulative_distance(aligned_vio_positions)
    sim3_distance = cumulative_distance(sim3_positions)
    gt_len = float(gt_distance[-1]) if len(gt_distance) else 0.0
    raw_vio_len = float(raw_vio_distance[-1]) if len(raw_vio_distance) else 0.0
    vio_len = float(vio_distance[-1]) if len(vio_distance) else 0.0
    aligned_vio_len = float(aligned_vio_distance[-1]) if len(aligned_vio_distance) else 0.0
    sim3_len = float(sim3_distance[-1]) if len(sim3_distance) else 0.0
    rpe_time = rpe_metrics(eval_gt_t, gt_poses, aligned_vio_poses, rpe_deltas_s)
    rpe_distance = rpe_distance_metrics(
        gt_distance, gt_poses, aligned_vio_poses, rpe_distance_segments_m
    )

    raw_unaligned_rotation_rpe_deg = None
    if keep_raw_rotation_diagnostic:
        raw_rpe = rpe_metrics(eval_gt_t, gt_poses, vio_poses, rpe_deltas_s)
        raw_unaligned_rotation_rpe_deg = {
            key: value["rotation_deg"] for key, value in raw_rpe.items()
        }

    hand_eye_summary = {"enabled": False}
    refined_hand_eye_summary = {"enabled": False}
    hand_eye_positions: Optional[np.ndarray] = None
    hand_eye_ate_translation: Optional[np.ndarray] = None
    if estimate_hand_eye:
        if not align_attitude:
            raise RuntimeError("--estimate-hand-eye requires --align-attitude")
        align_start_local = align_start_idx - eval_start_idx
        align_end_local = align_end_idx - eval_start_idx
        hand_eye_slice = slice(None)
        hand_eye_scope = "eval"
        if not hand_eye_use_full_trajectory:
            hand_eye_slice = slice(align_start_local, align_end_local + 1)
            hand_eye_scope = "align_window"
        he_vio_motions, he_gt_motions, he_pair_diag = relative_motion_pairs(
            eval_gt_t[hand_eye_slice],
            vio_poses[hand_eye_slice],
            gt_poses[hand_eye_slice],
            hand_eye_motion_step_s,
            hand_eye_min_rotation_deg,
        )

        hand_eye_valid = True
        invalid_reasons: List[str] = []
        hand_eye_translation = np.zeros(3, dtype=np.float64)
        hand_eye_estimation_diag: Dict[str, object] = {}
        hand_eye_world_transform = np.array(t_gt_vio_se3, dtype=np.float64, copy=True)
        hand_eye_attitude_rotation = np.array(
            attitude_alignment_rotation, dtype=np.float64, copy=True
        )
        hand_eye_iteration_count = 3
        try:
            for _iteration in range(hand_eye_iteration_count):
                world_aligned_vio_poses = apply_transform_to_poses(
                    hand_eye_world_transform, vio_poses
                )
                hand_eye_attitude_rotation = average_rotations(
                    [
                        world_aligned_vio_poses[i, :3, :3].T @ gt_poses[i, :3, :3]
                        for i in range(align_start_local, align_end_local + 1)
                    ]
                )
                hand_eye_translation, hand_eye_estimation_diag = (
                    estimate_hand_eye_translation_from_relative_motions(
                        he_vio_motions, he_gt_motions, hand_eye_attitude_rotation
                    )
                )
                t_vio_body_to_gt_body = make_hand_eye_transform(
                    hand_eye_attitude_rotation, hand_eye_translation
                )
                hand_eye_local_poses = vio_poses @ t_vio_body_to_gt_body
                hand_eye_world_r, hand_eye_world_t = umeyama_se3(
                    hand_eye_local_poses[
                        align_start_local : align_end_local + 1, :3, 3
                    ],
                    eval_gt_positions[align_start_local : align_end_local + 1],
                )
                hand_eye_world_transform = make_transform(
                    hand_eye_world_r, hand_eye_world_t
                )
        except RuntimeError as exc:
            hand_eye_valid = False
            invalid_reasons.append(str(exc))
            t_vio_body_to_gt_body = make_hand_eye_transform(
                hand_eye_attitude_rotation, hand_eye_translation
            )
            hand_eye_local_poses = vio_poses @ t_vio_body_to_gt_body

        translation_norm = float(np.linalg.norm(hand_eye_translation))
        if translation_norm > hand_eye_max_translation_m:
            hand_eye_valid = False
            invalid_reasons.append(
                f"estimated translation norm {translation_norm:.6f} m exceeds "
                f"--hand-eye-max-translation-m {hand_eye_max_translation_m:.6f} m"
            )
        t_vio_body_to_gt_body = make_hand_eye_transform(
            hand_eye_attitude_rotation, hand_eye_translation
        )
        hand_eye_local_poses = vio_poses @ t_vio_body_to_gt_body
        hand_eye_vio_poses = apply_transform_to_poses(
            hand_eye_world_transform, hand_eye_local_poses
        )
        hand_eye_positions = hand_eye_vio_poses[:, :3, 3]
        hand_eye_ate_translation, hand_eye_ate_rotation_deg = pose_error_arrays(
            gt_poses, hand_eye_vio_poses
        )
        hand_eye_final_error = float(
            np.linalg.norm(hand_eye_positions[-1] - eval_gt_positions[-1])
        )
        hand_eye_tum_path = output_dir / "hand_eye_aligned_vio.tum"
        write_tum_trajectory(hand_eye_tum_path, eval_gt_t, hand_eye_vio_poses)
        hand_eye_rpe_time = rpe_metrics(eval_gt_t, gt_poses, hand_eye_vio_poses, rpe_deltas_s)
        hand_eye_rpe_distance = rpe_distance_metrics(
            gt_distance, gt_poses, hand_eye_vio_poses, rpe_distance_segments_m
        )
        hand_eye_ate_translation_stats = value_stats(hand_eye_ate_translation)
        hand_eye_ate_rotation_stats = value_stats(hand_eye_ate_rotation_deg)

        quality_warnings: List[str] = []
        candidate_pairs = int(he_pair_diag.get("candidate_pair_count", 0))
        used_pairs = int(he_pair_diag.get("used_pair_count", 0))
        used_pair_ratio = float(used_pairs / candidate_pairs) if candidate_pairs > 0 else 0.0
        linear_rank = hand_eye_estimation_diag.get("linear_rank")
        condition_number = hand_eye_estimation_diag.get("linear_condition_number")
        rotation_residual = hand_eye_estimation_diag.get("motion_rotation_residual_deg", {})
        rotation_residual_rmse = safe_rmse(rotation_residual) if isinstance(rotation_residual, dict) else None
        translation_residual = hand_eye_estimation_diag.get("translation_residual_m", {})
        translation_residual_rmse = safe_rmse(translation_residual) if isinstance(translation_residual, dict) else None

        if used_pairs < 30:
            hand_eye_valid = False
            invalid_reasons.append(f"only {used_pairs} usable hand-eye motion pairs")
        if linear_rank is not None and int(linear_rank) < 3:
            hand_eye_valid = False
            invalid_reasons.append(f"hand-eye translation system rank is {linear_rank}, expected 3")
        if used_pair_ratio < 0.2:
            quality_warnings.append(
                f"low usable motion-pair ratio {used_pair_ratio:.3f}; check motion excitation or min rotation threshold"
            )
        if condition_number is not None and float(condition_number) > 100.0:
            quality_warnings.append(
                f"ill-conditioned hand-eye translation system: condition_number={condition_number:.3g}"
            )
        if rotation_residual_rmse is not None and rotation_residual_rmse > 5.0:
            quality_warnings.append(
                f"large hand-eye rotation motion residual rmse {rotation_residual_rmse:.3f} deg"
            )
        if translation_residual_rmse is not None and translation_residual_rmse > 0.05:
            quality_warnings.append(
                f"large hand-eye translation residual rmse {translation_residual_rmse:.3f} m"
            )
        if translation_norm > 0.8 * hand_eye_max_translation_m:
            quality_warnings.append(
                f"hand-eye translation norm {translation_norm:.3f} m is close to max threshold {hand_eye_max_translation_m:.3f} m"
            )

        ate_translation_delta = rmse_delta(
            value_stats(ate_translation), hand_eye_ate_translation_stats
        )
        ate_rotation_delta = rmse_delta(
            value_stats(ate_rotation_deg), hand_eye_ate_rotation_stats
        )
        rpe_time_translation_delta: Dict[str, object] = {}
        for key in sorted(set(rpe_time.keys()) & set(hand_eye_rpe_time.keys())):
            rpe_time_translation_delta[key] = rmse_delta(
                rpe_time[key]["translation_m"],
                hand_eye_rpe_time[key]["translation_m"],
            )
        rpe_distance_translation_delta: Dict[str, object] = {}
        for key in sorted(set(rpe_distance.keys()) & set(hand_eye_rpe_distance.keys())):
            rpe_distance_translation_delta[key] = rmse_delta(
                rpe_distance[key]["translation_m"],
                hand_eye_rpe_distance[key]["translation_m"],
            )
        if ate_translation_delta["ratio"] is not None and ate_translation_delta["ratio"] > 1.05:
            quality_warnings.append(
                f"hand-eye worsened ATE translation rmse by {ate_translation_delta['delta']:.4f} m"
            )
        one_meter_delta = rpe_distance_translation_delta.get("1m")
        if isinstance(one_meter_delta, dict) and one_meter_delta.get("ratio") is not None:
            if one_meter_delta["ratio"] > 1.05:
                quality_warnings.append(
                    f"hand-eye worsened 1m RPE translation rmse by {one_meter_delta['delta']:.4f} m"
                )
        quality_status = "invalid" if not hand_eye_valid else ("warning" if quality_warnings else "ok")

        hand_eye_summary = {
            "enabled": True,
            "valid": hand_eye_valid,
            "invalid_reasons": invalid_reasons,
            "quality": {
                "status": quality_status,
                "warnings": quality_warnings,
                "used_pair_ratio": used_pair_ratio,
                "ate_translation_rmse_delta_m": ate_translation_delta,
                "ate_rotation_rmse_delta_deg": ate_rotation_delta,
                "rpe_time_translation_rmse_delta_m": rpe_time_translation_delta,
                "rpe_distance_translation_rmse_delta_m": rpe_distance_translation_delta,
                "quick_checks": {
                    "translation_norm_m": translation_norm,
                    "max_translation_m": hand_eye_max_translation_m,
                    "linear_rank": linear_rank,
                    "linear_condition_number": condition_number,
                    "translation_residual_rmse_m": translation_residual_rmse,
                    "rotation_residual_rmse_deg": rotation_residual_rmse,
                    "used_pair_count": used_pairs,
                    "candidate_pair_count": candidate_pairs,
                },
            },
            "scope": hand_eye_scope,
            "iteration_count": hand_eye_iteration_count,
            "T_gt_vio_hand_eye_se3": matrix_to_list(hand_eye_world_transform),
            "T_vio_body_to_gt_body": matrix_to_list(t_vio_body_to_gt_body),
            "translation_m": [float(v) for v in hand_eye_translation],
            "translation_norm_m": translation_norm,
            "max_translation_m": hand_eye_max_translation_m,
            "motion_pair_diagnostics": he_pair_diag,
            "estimation_diagnostics": hand_eye_estimation_diag,
            "ate_translation_m": hand_eye_ate_translation_stats,
            "ate_rotation_deg": hand_eye_ate_rotation_stats,
            "rpe_time": hand_eye_rpe_time,
            "rpe_distance": hand_eye_rpe_distance,
            "final_drift": {
                "translation_error_m": hand_eye_final_error,
                "percentage_of_gt_path": float(100.0 * hand_eye_final_error / gt_len)
                if gt_len > 0.0
                else None,
            },
            "outputs": {"aligned_vio_tum": str(hand_eye_tum_path)},
        }
        core_metric_rows = hand_eye_core_metric_rows(hand_eye_summary)
        if core_metric_rows:
            hand_eye_summary["core_metrics"] = core_metric_rows
            hand_eye_summary["outputs"].update(
                write_core_metrics_table(output_dir, core_metric_rows)
            )

        refined_invalid_reasons: List[str] = []
        refined_quality_warnings: List[str] = []
        refined_diagnostics: Dict[str, object] = {}
        try:
            refined_world_transform, refined_body_transform, refined_diagnostics = (
                refine_hand_eye_transforms(
                    vio_poses,
                    gt_poses,
                    he_vio_motions,
                    he_gt_motions,
                    align_start_local,
                    align_end_local,
                    hand_eye_attitude_rotation,
                )
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            refined_hand_eye_summary = {
                "enabled": True,
                "valid": False,
                "invalid_reasons": [str(exc)],
                "quality": {
                    "status": "invalid",
                    "warnings": [],
                    "used_pair_ratio": used_pair_ratio,
                    "quick_checks": {
                        "used_pair_count": used_pairs,
                        "candidate_pair_count": candidate_pairs,
                    },
                },
                "scope": hand_eye_scope,
                "motion_pair_diagnostics": he_pair_diag,
                "estimation_diagnostics": refined_diagnostics,
                "outputs": {},
            }
        else:
            refined_body_translation = refined_body_transform[:3, 3]
            refined_translation_norm = float(np.linalg.norm(refined_body_translation))
            refined_local_poses = vio_poses @ refined_body_transform
            refined_vio_poses = apply_transform_to_poses(
                refined_world_transform, refined_local_poses
            )
            refined_positions = refined_vio_poses[:, :3, 3]
            refined_ate_translation, refined_ate_rotation_deg = pose_error_arrays(
                gt_poses, refined_vio_poses
            )
            refined_ate_translation_stats = value_stats(refined_ate_translation)
            refined_ate_rotation_stats = value_stats(refined_ate_rotation_deg)
            refined_rpe_time = rpe_metrics(
                eval_gt_t, gt_poses, refined_vio_poses, rpe_deltas_s
            )
            refined_rpe_distance = rpe_distance_metrics(
                gt_distance,
                gt_poses,
                refined_vio_poses,
                rpe_distance_segments_m,
            )
            refined_final_error = float(
                np.linalg.norm(refined_positions[-1] - eval_gt_positions[-1])
            )
            refined_tum_path = output_dir / "refined_hand_eye_aligned_vio.tum"
            write_tum_trajectory(refined_tum_path, eval_gt_t, refined_vio_poses)

            rotation_solver_diag = refined_diagnostics.get("rotation_solver", {})
            translation_solver_diag = refined_diagnostics.get(
                "translation_solver", {}
            )
            observability_ratio = rotation_solver_diag.get("observability_ratio")
            refined_rotation_residual = rotation_solver_diag.get(
                "refined_motion_rotation_residual_deg", {}
            )
            initial_rotation_residual = rotation_solver_diag.get(
                "initial_motion_rotation_residual_deg", {}
            )
            refined_rotation_residual_rmse = (
                safe_rmse(refined_rotation_residual)
                if isinstance(refined_rotation_residual, dict)
                else None
            )
            initial_rotation_residual_rmse = (
                safe_rmse(initial_rotation_residual)
                if isinstance(initial_rotation_residual, dict)
                else None
            )
            refined_linear_rank = translation_solver_diag.get("linear_rank")
            refined_condition_number = translation_solver_diag.get(
                "linear_condition_number"
            )
            refined_translation_residual = translation_solver_diag.get(
                "translation_residual_m", {}
            )
            refined_translation_residual_rmse = (
                safe_rmse(refined_translation_residual)
                if isinstance(refined_translation_residual, dict)
                else None
            )

            refined_valid = True
            if used_pairs < 30:
                refined_valid = False
                refined_invalid_reasons.append(
                    f"only {used_pairs} usable hand-eye motion pairs"
                )
            if refined_linear_rank is not None and int(refined_linear_rank) < 3:
                refined_valid = False
                refined_invalid_reasons.append(
                    "refined hand-eye translation system rank is "
                    f"{refined_linear_rank}, expected 3"
                )
            if refined_translation_norm > hand_eye_max_translation_m:
                refined_valid = False
                refined_invalid_reasons.append(
                    f"estimated translation norm {refined_translation_norm:.6f} m exceeds "
                    f"--hand-eye-max-translation-m {hand_eye_max_translation_m:.6f} m"
                )
            if used_pair_ratio < 0.2:
                refined_quality_warnings.append(
                    f"low usable motion-pair ratio {used_pair_ratio:.3f}; "
                    "check motion excitation or min rotation threshold"
                )
            if rotation_solver_diag.get("weakly_observable"):
                refined_quality_warnings.append(
                    "weakly observable hand-eye rotation system: "
                    f"observability_ratio={float(observability_ratio):.3g}"
                )
            if (
                refined_condition_number is not None
                and float(refined_condition_number) > 100.0
            ):
                refined_quality_warnings.append(
                    "ill-conditioned refined hand-eye translation system: "
                    f"condition_number={float(refined_condition_number):.3g}"
                )
            if (
                refined_rotation_residual_rmse is not None
                and refined_rotation_residual_rmse > 5.0
            ):
                refined_quality_warnings.append(
                    "large refined hand-eye rotation motion residual rmse "
                    f"{refined_rotation_residual_rmse:.3f} deg"
                )
            if (
                refined_translation_residual_rmse is not None
                and refined_translation_residual_rmse > 0.05
            ):
                refined_quality_warnings.append(
                    "large refined hand-eye translation residual rmse "
                    f"{refined_translation_residual_rmse:.3f} m"
                )
            if refined_translation_norm > 0.8 * hand_eye_max_translation_m:
                refined_quality_warnings.append(
                    f"refined hand-eye translation norm {refined_translation_norm:.3f} m "
                    f"is close to max threshold {hand_eye_max_translation_m:.3f} m"
                )

            refined_rpe_time_delta: Dict[str, object] = {}
            for key in sorted(set(hand_eye_rpe_time) & set(refined_rpe_time)):
                refined_rpe_time_delta[key] = {
                    "translation_m": rmse_delta(
                        hand_eye_rpe_time[key]["translation_m"],
                        refined_rpe_time[key]["translation_m"],
                    ),
                    "rotation_deg": rmse_delta(
                        hand_eye_rpe_time[key]["rotation_deg"],
                        refined_rpe_time[key]["rotation_deg"],
                    ),
                }
            refined_rpe_distance_delta: Dict[str, object] = {}
            for key in sorted(set(hand_eye_rpe_distance) & set(refined_rpe_distance)):
                refined_rpe_distance_delta[key] = {
                    "translation_m": rmse_delta(
                        hand_eye_rpe_distance[key]["translation_m"],
                        refined_rpe_distance[key]["translation_m"],
                    ),
                    "rotation_deg": rmse_delta(
                        hand_eye_rpe_distance[key]["rotation_deg"],
                        refined_rpe_distance[key]["rotation_deg"],
                    ),
                }
            refined_quality_status = (
                "invalid"
                if not refined_valid
                else ("warning" if refined_quality_warnings else "ok")
            )
            refined_hand_eye_summary = {
                "enabled": True,
                "valid": refined_valid,
                "invalid_reasons": refined_invalid_reasons,
                "quality": {
                    "status": refined_quality_status,
                    "warnings": refined_quality_warnings,
                    "used_pair_ratio": used_pair_ratio,
                    "baseline_comparison": {
                        "ate_translation_rmse_delta_m": rmse_delta(
                            hand_eye_ate_translation_stats,
                            refined_ate_translation_stats,
                        ),
                        "ate_rotation_rmse_delta_deg": rmse_delta(
                            hand_eye_ate_rotation_stats, refined_ate_rotation_stats
                        ),
                        "rpe_time_rmse_delta": refined_rpe_time_delta,
                        "rpe_distance_rmse_delta": refined_rpe_distance_delta,
                    },
                    "quick_checks": {
                        "translation_norm_m": refined_translation_norm,
                        "max_translation_m": hand_eye_max_translation_m,
                        "linear_rank": refined_linear_rank,
                        "linear_condition_number": refined_condition_number,
                        "observability_ratio": observability_ratio,
                        "initial_rotation_residual_rmse_deg": initial_rotation_residual_rmse,
                        "refined_rotation_residual_rmse_deg": refined_rotation_residual_rmse,
                        "translation_residual_rmse_m": refined_translation_residual_rmse,
                        "used_pair_count": used_pairs,
                        "candidate_pair_count": candidate_pairs,
                    },
                },
                "scope": hand_eye_scope,
                "world_alignment_scope": "align_window",
                "transform_convention": (
                    "T_gt_world_from_gt_body = T_gt_vio_hand_eye_se3 @ "
                    "T_vio_world_from_vio_body @ T_vio_body_to_gt_body"
                ),
                "T_gt_vio_hand_eye_se3": matrix_to_list(refined_world_transform),
                "T_vio_body_to_gt_body": matrix_to_list(refined_body_transform),
                "translation_m": [float(v) for v in refined_body_translation],
                "translation_norm_m": refined_translation_norm,
                "max_translation_m": hand_eye_max_translation_m,
                "motion_pair_diagnostics": he_pair_diag,
                "estimation_diagnostics": refined_diagnostics,
                "ate_translation_m": refined_ate_translation_stats,
                "ate_rotation_deg": refined_ate_rotation_stats,
                "rpe_time": refined_rpe_time,
                "rpe_distance": refined_rpe_distance,
                "final_drift": {
                    "translation_error_m": refined_final_error,
                    "percentage_of_gt_path": float(
                        100.0 * refined_final_error / gt_len
                    )
                    if gt_len > 0.0
                    else None,
                },
                "outputs": {"aligned_vio_tum": str(refined_tum_path)},
            }
            refined_core_metric_rows = hand_eye_core_metric_rows(
                refined_hand_eye_summary
            )
            if refined_core_metric_rows:
                refined_hand_eye_summary["core_metrics"] = refined_core_metric_rows
                refined_hand_eye_summary["outputs"].update(
                    write_core_metrics_table(
                        output_dir,
                        refined_core_metric_rows,
                        stem="refined_hand_eye",
                    )
                )

    se3_final_error = float(np.linalg.norm(aligned_vio_positions[-1] - eval_gt_positions[-1]))
    sim3_final_error = float(np.linalg.norm(sim3_positions[-1] - eval_gt_positions[-1]))
    samples_path = output_dir / "trajectory_eval_samples.csv"
    with samples_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t_vio_s",
                "t_gt_epoch_s",
                "vio_distance_m",
                "vio_raw_distance_m",
                "gt_distance_m",
                "vio_raw_x",
                "vio_raw_y",
                "vio_raw_z",
                "vio_scale_aligned_x",
                "vio_scale_aligned_y",
                "vio_scale_aligned_z",
                "vio_se3_x",
                "vio_se3_y",
                "vio_se3_z",
                "vio_sim3_x",
                "vio_sim3_y",
                "vio_sim3_z",
                "gt_x",
                "gt_y",
                "gt_z",
                "se3_ate_translation_m",
                "se3_ate_rotation_deg",
                "sim3_ate_translation_m",
            ]
        )
        for row in zip(
            eval_vio_t,
            eval_gt_t,
            vio_distance,
            raw_vio_distance,
            gt_distance,
            eval_raw_vio_positions,
            eval_vio_positions,
            aligned_vio_positions,
            sim3_positions,
            eval_gt_positions,
            ate_translation,
            ate_rotation_deg,
            sim3_ate,
        ):
            (
                t_vio,
                t_gt,
                vio_dist,
                raw_vio_dist,
                gt_dist,
                raw,
                scale_aligned,
                se3,
                sim3,
                gt,
                trans_e,
                rot_e,
                sim3_e,
            ) = row
            writer.writerow(
                [
                    f"{t_vio:.9f}",
                    f"{t_gt:.9f}",
                    f"{vio_dist:.12g}",
                    f"{raw_vio_dist:.12g}",
                    f"{gt_dist:.12g}",
                    f"{raw[0]:.12g}",
                    f"{raw[1]:.12g}",
                    f"{raw[2]:.12g}",
                    f"{scale_aligned[0]:.12g}",
                    f"{scale_aligned[1]:.12g}",
                    f"{scale_aligned[2]:.12g}",
                    f"{se3[0]:.12g}",
                    f"{se3[1]:.12g}",
                    f"{se3[2]:.12g}",
                    f"{sim3[0]:.12g}",
                    f"{sim3[1]:.12g}",
                    f"{sim3[2]:.12g}",
                    f"{gt[0]:.12g}",
                    f"{gt[1]:.12g}",
                    f"{gt[2]:.12g}",
                    f"{trans_e:.12g}",
                    f"{rot_e:.12g}",
                    f"{sim3_e:.12g}",
                ]
            )

    aligned_gt_tum_path = output_dir / "aligned_gt.tum"
    aligned_vio_tum_path = output_dir / "aligned_vio.tum"
    write_tum_trajectory(aligned_gt_tum_path, eval_gt_t, gt_poses)
    write_tum_trajectory(aligned_vio_tum_path, eval_gt_t, aligned_vio_poses)

    rel_t = eval_vio_t - eval_vio_t[0]
    write_xy_svg(
        output_dir / "trajectory_ate.svg",
        "Trajectory ATE Translation",
        (
            ("SE3 aligned ATE", rel_t, ate_translation, "#1f77b4"),
            ("Sim3 diagnostic ATE", rel_t, sim3_ate, "#d62728"),
        ),
        "VIO time from eval start [s]",
        "translation error [m]",
    )
    write_xy_svg(
        output_dir / "trajectory_ate_rotation.svg",
        "Trajectory ATE Rotation",
        (("SE3 aligned rotation", rel_t, ate_rotation_deg, "#9467bd"),),
        "VIO time from eval start [s]",
        "rotation error [deg]",
    )
    write_xy_svg(
        output_dir / "trajectory_xy.svg",
        "Trajectory XY",
        (
            ("GT", eval_gt_positions[:, 0], eval_gt_positions[:, 1], "#d62728"),
            ("VIO SE3", aligned_vio_positions[:, 0], aligned_vio_positions[:, 1], "#1f77b4"),
            ("VIO Sim3", sim3_positions[:, 0], sim3_positions[:, 1], "#2ca02c"),
        ),
        "x [m]",
        "y [m]",
    )
    trajectory_3d_svg_path: Optional[Path] = None
    if hand_eye_positions is not None and hand_eye_ate_translation is not None:
        trajectory_3d_svg_path = output_dir / "trajectory_3d.svg"
        write_trajectory_3d_svg(
            trajectory_3d_svg_path,
            hand_eye_positions,
            eval_gt_positions,
            hand_eye_ate_translation,
        )

    summary = {
        "sample_count": int(len(eval_gt_t)),
        "paired_overlap_sample_count": int(len(paired_gt_t_all)),
        "time_range_gt_epoch_s": [float(eval_gt_t[0]), float(eval_gt_t[-1])],
        "time_range_vio_s": [float(eval_vio_t[0]), float(eval_vio_t[-1])],
        "evaluation_model": (
            "after angular-velocity time offset, GT poses are interpolated at VIO pose times; "
            "when enabled, VIO positions are scale-aligned to GT from overlapping path lengths before distance-window selection; "
            "VIO poses are aligned to GT with an SE3 Umeyama transform estimated from an initial distance window; "
            "ATE/RPE are evaluated after this SE3 alignment and optional right-side attitude-frame alignment, "
            "without camera-robot hand-eye translation estimation; parallel hand-eye diagnostics include the "
            "existing alternating alignment and a relative-motion rotation refinement followed by world-frame "
            "attitude and translation alignment on the initial distance window"
        ),
        "scale_alignment": {
            "enabled": align_scale,
            "scale": scale_alignment_scale if align_scale else 1.0,
            "candidate_scale_gt_over_raw_vio": scale_alignment_scale,
            "gt_overlap_length_m": gt_overlap_len,
            "raw_vio_overlap_length_m": raw_vio_overlap_len,
            "scaled_vio_overlap_length_m": float(path_length(paired_vio_positions_all)),
        },
        "alignment_window": {
            "distance_source": (
                "paired scale-aligned VIO trajectory"
                if align_scale
                else "paired raw VIO trajectory"
            ),
            "eval_skip_distance_m": eval_skip_distance_m,
            "align_distance_m": align_distance_m,
            "start_index_in_overlap": int(align_start_idx),
            "end_index_in_overlap": int(align_end_idx),
            "sample_count": int(align_end_idx - align_start_idx + 1),
            "start_vio_distance_m": float(paired_vio_distance_all[align_start_idx]),
            "end_vio_distance_m": float(paired_vio_distance_all[align_end_idx]),
            "actual_distance_m": float(
                paired_vio_distance_all[align_end_idx]
                - paired_vio_distance_all[align_start_idx]
            ),
            "align_attitude": align_attitude,
            "R_vio_body_to_gt_body": matrix_to_list(attitude_alignment_rotation),
        },
        "se3_alignment": {
            "T_gt_vio_se3": matrix_to_list(t_gt_vio_se3),
            "ate_translation_m": value_stats(ate_translation),
            "ate_rotation_deg": value_stats(ate_rotation_deg),
            "rpe_time": rpe_time,
            "rpe_distance": rpe_distance,
            "rpe_distance_source": "aligned GT cumulative distance, compare_standard_pose style",
            "final_drift": {
                "translation_error_m": se3_final_error,
                "percentage_of_gt_path": float(100.0 * se3_final_error / gt_len)
                if gt_len > 0.0
                else None,
            },
        },
        "hand_eye_alignment": hand_eye_summary,
        "refined_hand_eye_alignment": refined_hand_eye_summary,
        "sim3_diagnostic": {
            "scale": sim3_scale,
            "R_gt_vio_sim3": matrix_to_list(sim3_r),
            "t_gt_vio_sim3": [float(v) for v in sim3_t],
            "ate_translation_m": value_stats(sim3_ate),
            "final_drift": {
                "translation_error_m": sim3_final_error,
                "percentage_of_gt_path": float(100.0 * sim3_final_error / gt_len)
                if gt_len > 0.0
                else None,
            },
        },
        "path_length_m": {
            "gt": gt_len,
            "raw_vio": raw_vio_len,
            "scale_aligned_vio": vio_len,
            "se3_aligned_vio": aligned_vio_len,
            "sim3_aligned_vio": sim3_len,
        },
        "scale_diagnostic": {
            "sim3_scale": sim3_scale,
            "path_length_ratio_gt_over_raw_vio": float(gt_len / raw_vio_len)
            if raw_vio_len > 0.0
            else None,
            "path_length_ratio_raw_vio_over_gt": float(raw_vio_len / gt_len)
            if gt_len > 0.0
            else None,
        },
        "outputs": {
            "samples_csv": str(samples_path),
            "aligned_gt_tum": str(aligned_gt_tum_path),
            "aligned_vio_tum": str(aligned_vio_tum_path),
            "ate_svg": str(output_dir / "trajectory_ate.svg"),
            "ate_rotation_svg": str(output_dir / "trajectory_ate_rotation.svg"),
            "xy_svg": str(output_dir / "trajectory_xy.svg"),
        },
    }
    if trajectory_3d_svg_path is not None:
        summary["outputs"]["trajectory_3d_svg"] = str(trajectory_3d_svg_path)
    if raw_unaligned_rotation_rpe_deg is not None:
        summary["raw_unaligned_rotation_rpe_deg"] = raw_unaligned_rotation_rpe_deg

    summary_path = output_dir / "trajectory_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Align Basalt VIO and GT timestamps by angular speed correlation."
    )
    parser.add_argument("--trajectory", type=Path, required=True, help="Basalt TUM trajectory.txt")
    parser.add_argument("--gt", type=Path, required=True, help="GT directory or direct .mcap file")
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help="GT PoseStamped topic")
    parser.add_argument("--output-dir", type=Path, help="Directory for CSV/JSON/SVG outputs")
    parser.add_argument("--search-half-width-s", type=float, default=80.0)
    parser.add_argument("--search-step-s", type=float, default=0.02)
    parser.add_argument("--refine-half-width-s", type=float, default=0.05)
    parser.add_argument("--refine-step-s", type=float, default=0.001)
    parser.add_argument("--vio-smooth-window", type=int, default=7)
    parser.add_argument("--gt-smooth-window", type=int, default=21)
    parser.add_argument("--min-overlap-samples", type=int, default=100)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    trajectory_path = args.trajectory.resolve()
    gt_path = find_mcap_file(args.gt.resolve())
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = trajectory_path.parent / "angular_velocity_alignment"
    output_dir.mkdir(parents=True, exist_ok=True)

    vio_pose_t, vio_positions, vio_quats = load_tum_trajectory(trajectory_path)
    gt_pose_t, gt_positions, gt_quats, gt_meta = load_gt_mcap(gt_path, args.topic)

    vio_t, vio_w = angular_speed_from_quaternions(vio_pose_t, vio_quats)
    gt_t, gt_w = angular_speed_from_quaternions(gt_pose_t, gt_quats)
    vio_w = moving_average(vio_w, args.vio_smooth_window)
    gt_w = moving_average(gt_w, args.gt_smooth_window)

    initial_offset_s = float(gt_pose_t[0] - vio_pose_t[0])
    absolute_offset_s, correlation, overlap_samples, scores = search_offset(
        vio_t,
        vio_w,
        gt_t,
        gt_w,
        initial_offset_s=initial_offset_s,
        search_half_width_s=args.search_half_width_s,
        search_step_s=args.search_step_s,
        refine_half_width_s=args.refine_half_width_s,
        refine_step_s=args.refine_step_s,
        min_overlap_samples=args.min_overlap_samples,
    )

    aligned_t, aligned_vio_w, aligned_gt_w = write_aligned_csv(
        output_dir / "aligned_angular_velocity.csv",
        absolute_offset_s,
        vio_t,
        vio_w,
        gt_t,
        gt_w,
    )
    relative_offset_s = absolute_offset_s - initial_offset_s
    write_correlation_csv(
        output_dir / "correlation_vs_offset.csv", scores, initial_offset_s
    )

    rel_t = aligned_t - aligned_t[0]
    write_xy_svg(
        output_dir / "angular_velocity_alignment.svg",
        "Angular Speed Alignment",
        (
            ("VIO angular speed", rel_t, aligned_vio_w, "#1f77b4"),
            ("GT angular speed", rel_t, aligned_gt_w, "#d62728"),
        ),
        "VIO time from overlap start [s]",
        "angular speed [rad/s]",
    )

    corr_x, corr_y = finite_score_arrays(scores)
    write_xy_svg(
        output_dir / "correlation_vs_offset.svg",
        "Angular Speed Correlation vs Offset",
        (("correlation", corr_x - initial_offset_s, corr_y, "#2ca02c"),),
        "offset after first-frame alignment [s]",
        "normalized correlation",
    )

    mapped_start = float(vio_pose_t[0] + absolute_offset_s)
    mapped_end = float(vio_pose_t[-1] + absolute_offset_s)
    summary = {
        "offset_s": relative_offset_s,
        "offset_ns": int(round(relative_offset_s * 1e9)),
        "convention": (
            "offset_s is relative to first-frame alignment; "
            "absolute_offset_s = initial_offset_s + offset_s; "
            "t_gt_epoch_s = t_vio_s + absolute_offset_s"
        ),
        "absolute_offset_s": absolute_offset_s,
        "absolute_offset_ns": int(round(absolute_offset_s * 1e9)),
        "correlation": correlation,
        "overlap_samples": int(overlap_samples),
        "initial_offset_s": initial_offset_s,
        "trajectory_path": str(trajectory_path),
        "gt": gt_meta,
        "vio_pose_time_range_s": [float(vio_pose_t[0]), float(vio_pose_t[-1])],
        "gt_pose_time_range_s": [float(gt_pose_t[0]), float(gt_pose_t[-1])],
        "mapped_vio_pose_time_range_gt_epoch_s": [mapped_start, mapped_end],
        "parameters": {
            "search_half_width_s": args.search_half_width_s,
            "search_step_s": args.search_step_s,
            "refine_half_width_s": args.refine_half_width_s,
            "refine_step_s": args.refine_step_s,
            "vio_smooth_window": args.vio_smooth_window,
            "gt_smooth_window": args.gt_smooth_window,
            "min_overlap_samples": args.min_overlap_samples,
        },
        "outputs": {
            "aligned_csv": str(output_dir / "aligned_angular_velocity.csv"),
            "correlation_csv": str(output_dir / "correlation_vs_offset.csv"),
            "alignment_svg": str(output_dir / "angular_velocity_alignment.svg"),
            "correlation_svg": str(output_dir / "correlation_vs_offset.svg"),
        },
    }

    summary_path = output_dir / "alignment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"offset_s: {relative_offset_s:.9f}")
    print(f"offset_ns: {int(round(relative_offset_s * 1e9))}")
    print(f"absolute_offset_s: {absolute_offset_s:.9f}")
    print(f"absolute_offset_ns: {int(round(absolute_offset_s * 1e9))}")
    print(f"correlation: {correlation:.6f}")
    print(f"overlap_samples: {overlap_samples}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
