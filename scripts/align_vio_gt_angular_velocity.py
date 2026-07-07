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
    keep_raw_rotation_diagnostic: bool,
    align_attitude: bool,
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
    raw_vio_distance = cumulative_distance(eval_vio_positions)
    aligned_vio_distance = cumulative_distance(aligned_vio_positions)
    sim3_distance = cumulative_distance(sim3_positions)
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

    se3_final_error = float(np.linalg.norm(aligned_vio_positions[-1] - eval_gt_positions[-1]))
    sim3_final_error = float(np.linalg.norm(sim3_positions[-1] - eval_gt_positions[-1]))
    gt_len = float(gt_distance[-1]) if len(gt_distance) else 0.0
    raw_vio_len = float(raw_vio_distance[-1]) if len(raw_vio_distance) else 0.0
    aligned_vio_len = float(aligned_vio_distance[-1]) if len(aligned_vio_distance) else 0.0
    sim3_len = float(sim3_distance[-1]) if len(sim3_distance) else 0.0

    samples_path = output_dir / "trajectory_eval_samples.csv"
    with samples_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t_vio_s",
                "t_gt_epoch_s",
                "vio_distance_m",
                "gt_distance_m",
                "vio_raw_x",
                "vio_raw_y",
                "vio_raw_z",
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
            raw_vio_distance,
            gt_distance,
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
                gt_dist,
                raw,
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
                    f"{gt_dist:.12g}",
                    f"{raw[0]:.12g}",
                    f"{raw[1]:.12g}",
                    f"{raw[2]:.12g}",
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

    summary = {
        "sample_count": int(len(eval_gt_t)),
        "paired_overlap_sample_count": int(len(paired_gt_t_all)),
        "time_range_gt_epoch_s": [float(eval_gt_t[0]), float(eval_gt_t[-1])],
        "time_range_vio_s": [float(eval_vio_t[0]), float(eval_vio_t[-1])],
        "evaluation_model": (
            "after angular-velocity time offset, GT poses are interpolated at VIO pose times; "
            "VIO poses are aligned to GT with an SE3 Umeyama transform estimated from an initial distance window; "
            "ATE/RPE are evaluated after this SE3 alignment and optional right-side attitude-frame alignment, "
            "without camera-robot hand-eye translation estimation"
        ),
        "alignment_window": {
            "distance_source": "paired raw VIO trajectory",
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
    parser.add_argument("--eval-trajectory", dest="eval_trajectory", action="store_true", default=True)
    parser.add_argument("--no-eval-trajectory", dest="eval_trajectory", action="store_false")
    parser.add_argument("--rpe-deltas-s", default="1,5,10")
    parser.add_argument("--rpe-distance-segments-m", default="0.1,1,5,10,20,50")
    parser.add_argument("--align-distance-m", type=float, default=5.0)
    parser.add_argument("--eval-skip-distance-m", type=float, default=0.0)
    parser.add_argument("--min-eval-samples", type=int, default=20)
    parser.add_argument(
        "--keep-raw-rotation-diagnostic",
        dest="keep_raw_rotation_diagnostic",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-raw-rotation-diagnostic",
        dest="keep_raw_rotation_diagnostic",
        action="store_false",
    )
    parser.add_argument("--align-attitude", dest="align_attitude", action="store_true", default=True)
    parser.add_argument("--no-align-attitude", dest="align_attitude", action="store_false")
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

    trajectory_eval_summary = None
    if args.eval_trajectory:
        trajectory_eval_summary = evaluate_trajectory(
            output_dir,
            absolute_offset_s,
            vio_pose_t,
            vio_positions,
            vio_quats,
            gt_pose_t,
            gt_positions,
            gt_quats,
            parse_float_list(args.rpe_deltas_s),
            parse_float_list(args.rpe_distance_segments_m),
            args.align_distance_m,
            args.eval_skip_distance_m,
            args.min_eval_samples,
            args.keep_raw_rotation_diagnostic,
            args.align_attitude,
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
            "eval_trajectory": args.eval_trajectory,
            "rpe_deltas_s": parse_float_list(args.rpe_deltas_s),
            "rpe_distance_segments_m": parse_float_list(args.rpe_distance_segments_m),
            "align_distance_m": args.align_distance_m,
            "eval_skip_distance_m": args.eval_skip_distance_m,
            "min_eval_samples": args.min_eval_samples,
            "keep_raw_rotation_diagnostic": args.keep_raw_rotation_diagnostic,
            "align_attitude": args.align_attitude,
        },
        "trajectory_evaluation": trajectory_eval_summary,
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
    if trajectory_eval_summary is not None:
        se3_ate_trans_rmse = trajectory_eval_summary["se3_alignment"]["ate_translation_m"]["rmse"]
        se3_ate_rot_rmse = trajectory_eval_summary["se3_alignment"]["ate_rotation_deg"]["rmse"]
        sim3_ate_rmse = trajectory_eval_summary["sim3_diagnostic"]["ate_translation_m"]["rmse"]
        sim3_scale = trajectory_eval_summary["sim3_diagnostic"]["scale"]
        print(f"se3_ate_translation_rmse_m: {se3_ate_trans_rmse:.6f}")
        print(f"se3_ate_rotation_rmse_deg: {se3_ate_rot_rmse:.6f}")
        print(f"sim3_diagnostic_ate_translation_rmse_m: {sim3_ate_rmse:.6f}")
        print(f"sim3_scale: {sim3_scale:.9f}")
        print(f"trajectory_eval_summary: {trajectory_eval_summary['summary_json']}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
