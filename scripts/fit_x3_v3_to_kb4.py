#!/usr/bin/env python3
#
# BSD 3-Clause License
#
# This file is part of the Basalt project.
# https://gitlab.com/VladyslavUsenko/basalt.git
#
"""Fit Basalt/OpenCV KB4 intrinsics to an Insta360 X3 V3 offset lens model."""

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class X3V3Lens:
    xi: float
    fx: float
    fy: float
    cx: float
    cy: float
    yaw: float
    pitch: float
    roll: float
    tx: float
    ty: float
    tz: float
    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    width: int
    height: int
    lens_type: int


@dataclass
class FitSample:
    bearing: Tuple[float, float, float]
    pixel: Tuple[float, float]


@dataclass
class TargetMapping:
    crop_x: float
    crop_y: float
    crop_width: float
    crop_height: float
    target_width: int
    target_height: int

    @property
    def scale_x(self) -> float:
        return self.target_width / self.crop_width

    @property
    def scale_y(self) -> float:
        return self.target_height / self.crop_height


def parse_v3_offset(offset: str) -> Tuple[List[X3V3Lens], str]:
    parts = [p for p in offset.strip().split("_") if p != ""]
    if not parts:
        raise ValueError("empty V3 offset string")

    num_lenses = int(float(parts[0]))
    values_per_lens = 19
    min_count = 1 + num_lenses * values_per_lens + 1
    if len(parts) < min_count:
        raise ValueError(
            f"V3 offset has {len(parts)} fields, expected at least {min_count} "
            f"for {num_lenses} lenses"
        )

    lenses: List[X3V3Lens] = []
    idx = 1
    for _ in range(num_lenses):
        vals = [float(v) for v in parts[idx : idx + values_per_lens]]
        idx += values_per_lens
        lenses.append(
            X3V3Lens(
                xi=vals[0],
                fx=vals[1],
                fy=vals[2],
                cx=vals[3],
                cy=vals[4],
                yaw=vals[5],
                pitch=vals[6],
                roll=vals[7],
                tx=vals[8],
                ty=vals[9],
                tz=vals[10],
                k1=vals[11],
                k2=vals[12],
                k3=vals[13],
                p1=vals[14],
                p2=vals[15],
                width=int(round(vals[16])),
                height=int(round(vals[17])),
                lens_type=int(round(vals[18])),
            )
        )

    flag = parts[idx] if idx < len(parts) else ""
    return lenses, flag


def load_v3_offset(args: argparse.Namespace) -> str:
    if args.v3_offset and args.v3_offset_file:
        raise ValueError("use only one of --v3-offset and --v3-offset-file")
    if args.v3_offset_file:
        text = Path(args.v3_offset_file).read_text(encoding="utf-8")
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lines.append(stripped)
        if not lines:
            raise ValueError(f"empty V3 offset file: {args.v3_offset_file}")
        return "".join(lines)
    if args.v3_offset:
        return args.v3_offset.strip()
    raise ValueError("one of --v3-offset or --v3-offset-file is required")


def parse_lens_indices(selection: str, num_lenses: int) -> List[int]:
    if selection.lower() == "all":
        return list(range(num_lenses))

    indices: List[int] = []
    for item in selection.split(","):
        item = item.strip()
        if not item:
            continue
        idx = int(item)
        if idx < 0 or idx >= num_lenses:
            raise ValueError(f"--lens-index {idx} out of range for {num_lenses} lenses")
        indices.append(idx)

    if not indices:
        raise ValueError("--lens-index did not contain any lens index")
    if len(set(indices)) != len(indices):
        raise ValueError(f"--lens-index contains duplicates: {selection}")
    return indices


def x3_distort(lens: X3V3Lens, xp: float, yp: float) -> Tuple[float, float]:
    r2 = xp * xp + yp * yp
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6
    xd = xp * radial + 2.0 * lens.p1 * xp * yp + lens.p2 * (r2 + 2.0 * xp * xp)
    yd = yp * radial + 2.0 * lens.p2 * xp * yp + lens.p1 * (r2 + 2.0 * yp * yp)
    return xd, yd


def x3_project_to_target(
    lens: X3V3Lens, mapping: TargetMapping, bearing: Sequence[float]
) -> Optional[Tuple[float, float]]:
    x, y, z = bearing
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 0.0:
        return None
    xs, ys, zs = x / norm, y / norm, z / norm
    denom = zs + lens.xi
    if abs(denom) < 1e-12:
        return None

    xp = xs / denom
    yp = ys / denom
    xd, yd = x3_distort(lens, xp, yp)
    u_src = lens.fx * xd + lens.cx
    v_src = lens.fy * yd + lens.cy
    u = (u_src - mapping.crop_x) * mapping.scale_x
    v = (v_src - mapping.crop_y) * mapping.scale_y
    return u, v


def invert_x3_distortion(
    lens: X3V3Lens, xd_target: float, yd_target: float
) -> Optional[Tuple[float, float]]:
    xp = xd_target
    yp = yd_target
    eps = 1e-6

    for _ in range(30):
        xd, yd = x3_distort(lens, xp, yp)
        rx = xd - xd_target
        ry = yd - yd_target
        if rx * rx + ry * ry < 1e-24:
            return xp, yp

        xd_x, yd_x = x3_distort(lens, xp + eps, yp)
        xd_y, yd_y = x3_distort(lens, xp, yp + eps)
        j00 = (xd_x - xd) / eps
        j10 = (yd_x - yd) / eps
        j01 = (xd_y - xd) / eps
        j11 = (yd_y - yd) / eps
        det = j00 * j11 - j01 * j10
        if abs(det) < 1e-14:
            return None

        dx = (-rx * j11 + j01 * ry) / det
        dy = (j10 * rx - j00 * ry) / det
        step_norm = math.hypot(dx, dy)
        if step_norm > 0.5:
            scale = 0.5 / step_norm
            dx *= scale
            dy *= scale

        xp += dx
        yp += dy
        if dx * dx + dy * dy < 1e-24:
            return xp, yp

    xd, yd = x3_distort(lens, xp, yp)
    if (xd - xd_target) ** 2 + (yd - yd_target) ** 2 < 1e-16:
        return xp, yp
    return None


def x3_unproject_target_pixel(
    lens: X3V3Lens, mapping: TargetMapping, u: float, v: float
) -> Optional[Tuple[float, float, float]]:
    u_src = mapping.crop_x + u / mapping.scale_x
    v_src = mapping.crop_y + v / mapping.scale_y
    xd = (u_src - lens.cx) / lens.fx
    yd = (v_src - lens.cy) / lens.fy

    undist = invert_x3_distortion(lens, xd, yd)
    if undist is None:
        return None
    xp, yp = undist

    rho2 = xp * xp + yp * yp
    a = rho2 + 1.0
    b = 2.0 * rho2 * lens.xi
    c = rho2 * lens.xi * lens.xi - 1.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None

    zs = (-b + math.sqrt(disc)) / (2.0 * a)
    scale = zs + lens.xi
    xs = xp * scale
    ys = yp * scale
    n = math.sqrt(xs * xs + ys * ys + zs * zs)
    if n <= 0.0:
        return None
    return xs / n, ys / n, zs / n


def kb4_project(params: Sequence[float], bearing: Sequence[float]) -> Tuple[float, float]:
    fx, fy, cx, cy, k1, k2, k3, k4 = params
    x, y, z = bearing
    r = math.hypot(x, y)
    if r < 1e-12:
        return cx, cy

    theta = math.atan2(r, z)
    theta2 = theta * theta
    d = (((k4 * theta2 + k3) * theta2 + k2) * theta2 + k1) * theta2 + 1.0
    d *= theta
    mx = x * d / r
    my = y * d / r
    return fx * mx + cx, fy * my + cy


def gaussian_solve(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    n = len(b)
    aug = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-20:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        inv_pivot = 1.0 / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def robust_weight(norm: float, huber_px: float) -> float:
    if huber_px <= 0.0 or norm <= huber_px:
        return 1.0
    return huber_px / norm


def evaluate_cost(params: Sequence[float], samples: Sequence[FitSample], huber_px: float) -> float:
    cost = 0.0
    for sample in samples:
        u, v = kb4_project(params, sample.bearing)
        dx = u - sample.pixel[0]
        dy = v - sample.pixel[1]
        n = math.hypot(dx, dy)
        if huber_px > 0.0 and n > huber_px:
            cost += huber_px * (n - 0.5 * huber_px)
        else:
            cost += 0.5 * (dx * dx + dy * dy)
    return cost


def fit_kb4(
    initial: Sequence[float],
    samples: Sequence[FitSample],
    huber_px: float,
    max_iters: int,
) -> Tuple[List[float], Dict[str, float]]:
    params = list(initial)
    damping = 1e-3
    eps = [1e-3, 1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6]
    current_cost = evaluate_cost(params, samples, huber_px)

    accepted = 0
    for _ in range(max_iters):
        residuals: List[Tuple[float, float, float]] = []
        projections: List[Tuple[float, float]] = []
        for sample in samples:
            u, v = kb4_project(params, sample.bearing)
            dx = u - sample.pixel[0]
            dy = v - sample.pixel[1]
            w = robust_weight(math.hypot(dx, dy), huber_px)
            residuals.append((dx, dy, w))
            projections.append((u, v))

        jacobians: List[List[Tuple[float, float]]] = []
        for j in range(8):
            p2 = params[:]
            p2[j] += eps[j]
            col = []
            for sample, base in zip(samples, projections):
                u2, v2 = kb4_project(p2, sample.bearing)
                col.append(((u2 - base[0]) / eps[j], (v2 - base[1]) / eps[j]))
            jacobians.append(col)

        h = [[0.0 for _ in range(8)] for _ in range(8)]
        g = [0.0 for _ in range(8)]
        for i, (rx, ry, w) in enumerate(residuals):
            for a_idx in range(8):
                jax, jay = jacobians[a_idx][i]
                g[a_idx] += w * (jax * rx + jay * ry)
                for b_idx in range(a_idx, 8):
                    jbx, jby = jacobians[b_idx][i]
                    h[a_idx][b_idx] += w * (jax * jbx + jay * jby)

        for a_idx in range(8):
            for b_idx in range(a_idx):
                h[a_idx][b_idx] = h[b_idx][a_idx]
            h[a_idx][a_idx] += damping * max(1.0, h[a_idx][a_idx])

        delta = gaussian_solve(h, [-x for x in g])
        if delta is None:
            damping *= 10.0
            continue

        candidate = [p + d for p, d in zip(params, delta)]
        candidate_cost = evaluate_cost(candidate, samples, huber_px)
        if math.isfinite(candidate_cost) and candidate_cost < current_cost:
            params = candidate
            current_cost = candidate_cost
            damping = max(damping * 0.3, 1e-12)
            accepted += 1
            if math.sqrt(sum(d * d for d in delta)) < 1e-9:
                break
        else:
            damping *= 10.0

    return params, {"cost": current_cost, "accepted_iterations": float(accepted)}


def make_mapping(lens: X3V3Lens, args: argparse.Namespace) -> TargetMapping:
    crop_size = args.crop_size if args.crop_size is not None else float(lens.height)
    crop_width = args.crop_width if args.crop_width is not None else crop_size
    crop_height = args.crop_height if args.crop_height is not None else crop_size
    crop_x = args.crop_x
    crop_y = args.crop_y
    if crop_x is None:
        crop_x = lens.cx - 0.5 * crop_width
    if crop_y is None:
        crop_y = lens.cy - 0.5 * crop_height
    return TargetMapping(
        crop_x=float(crop_x),
        crop_y=float(crop_y),
        crop_width=float(crop_width),
        crop_height=float(crop_height),
        target_width=args.target_width,
        target_height=args.target_height,
    )


def build_samples(
    lens: X3V3Lens,
    mapping: TargetMapping,
    sample_step: int,
    valid_radius_ratio: float,
    max_theta_deg: float,
) -> Tuple[List[FitSample], Dict[str, int]]:
    cx_t = (lens.cx - mapping.crop_x) * mapping.scale_x
    cy_t = (lens.cy - mapping.crop_y) * mapping.scale_y
    radius = 0.5 * min(mapping.target_width, mapping.target_height) * valid_radius_ratio
    max_theta = math.radians(max_theta_deg)

    samples: List[FitSample] = []
    rejected_circle = 0
    rejected_unproject = 0
    rejected_theta = 0

    half = 0.5 * sample_step
    y = half
    while y < mapping.target_height:
        x = half
        while x < mapping.target_width:
            if (x - cx_t) * (x - cx_t) + (y - cy_t) * (y - cy_t) > radius * radius:
                rejected_circle += 1
                x += sample_step
                continue
            bearing = x3_unproject_target_pixel(lens, mapping, x, y)
            if bearing is None:
                rejected_unproject += 1
                x += sample_step
                continue
            theta = math.atan2(math.hypot(bearing[0], bearing[1]), bearing[2])
            if theta > max_theta:
                rejected_theta += 1
                x += sample_step
                continue
            samples.append(FitSample(bearing=bearing, pixel=(x, y)))
            x += sample_step
        y += sample_step

    return samples, {
        "rejected_circle": rejected_circle,
        "rejected_unproject": rejected_unproject,
        "rejected_theta": rejected_theta,
    }


def residual_stats(params: Sequence[float], samples: Sequence[FitSample]) -> Dict[str, float]:
    errs = []
    for sample in samples:
        u, v = kb4_project(params, sample.bearing)
        errs.append(math.hypot(u - sample.pixel[0], v - sample.pixel[1]))
    if not errs:
        return {"rms": math.nan, "median": math.nan, "p95": math.nan, "max": math.nan}
    errs_sorted = sorted(errs)
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    median = errs_sorted[len(errs_sorted) // 2]
    p95 = errs_sorted[min(len(errs_sorted) - 1, int(0.95 * (len(errs_sorted) - 1)))]
    return {"rms": rms, "median": median, "p95": p95, "max": errs_sorted[-1]}


def kb4_intrinsics_dict(params: Sequence[float]) -> Dict[str, float]:
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]
    return {name: float(value) for name, value in zip(names, params)}


def matmul3(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec3(a: Sequence[Sequence[float]], b: Sequence[float]) -> List[float]:
    return [sum(a[i][k] * b[k] for k in range(3)) for i in range(3)]


def transpose3(a: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def rotation_from_v3_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> List[List[float]]:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)

    rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    return matmul3(matmul3(rz, ry), rx)


def quat_xyzw_from_rotation(r: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2][1] - r[1][2]) / s
        qy = (r[0][2] - r[2][0]) / s
        qz = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        qw = (r[2][1] - r[1][2]) / s
        qx = 0.25 * s
        qy = (r[0][1] + r[1][0]) / s
        qz = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        qw = (r[0][2] - r[2][0]) / s
        qx = (r[0][1] + r[1][0]) / s
        qy = 0.25 * s
        qz = (r[1][2] + r[2][1]) / s
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        qw = (r[1][0] - r[0][1]) / s
        qx = (r[0][2] + r[2][0]) / s
        qy = (r[1][2] + r[2][1]) / s
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0:
        raise ValueError("invalid rotation matrix produced zero quaternion")
    return qx / norm, qy / norm, qz / norm, qw / norm


def transform_to_basalt_dict(r: Sequence[Sequence[float]], t: Sequence[float]) -> Dict[str, float]:
    qx, qy, qz, qw = quat_xyzw_from_rotation(r)
    return {
        "px": float(t[0]),
        "py": float(t[1]),
        "pz": float(t[2]),
        "qx": float(qx),
        "qy": float(qy),
        "qz": float(qz),
        "qw": float(qw),
    }


def v3_lens_to_t_imu_cam(lens: X3V3Lens, args: argparse.Namespace) -> Dict[str, float]:
    r = rotation_from_v3_ypr(lens.yaw, lens.pitch, lens.roll)
    t = [
        lens.tx * args.v3_translation_scale,
        lens.ty * args.v3_translation_scale,
        lens.tz * args.v3_translation_scale,
    ]

    if args.v3_extrinsics_direction == "cam-to-imu":
        r_inv = transpose3(r)
        t_inv = [-x for x in matvec3(r_inv, t)]
        r, t = r_inv, t_inv

    return transform_to_basalt_dict(r, t)


def identity_transform_dict() -> Dict[str, float]:
    return {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}


def minimal_calib(params: Sequence[float], width: int, height: int) -> Dict:
    return {
        "value0": {
            "T_imu_cam": [
                {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
            ],
            "intrinsics": [
                {"camera_type": "kb4", "intrinsics": kb4_intrinsics_dict(params)}
            ],
            "resolution": [[width, height]],
            "calib_accel_bias": [0.0] * 9,
            "calib_gyro_bias": [0.0] * 12,
            "imu_update_rate": 0.0,
            "accel_noise_std": [0.0, 0.0, 0.0],
            "gyro_noise_std": [0.0, 0.0, 0.0],
            "accel_bias_std": [0.0, 0.0, 0.0],
            "gyro_bias_std": [0.0, 0.0, 0.0],
            "cam_time_offset_ns": 0,
            "vignette": [],
        }
    }


def write_calib_json(
    fitted_params: Dict[int, Sequence[float]],
    lenses: Sequence[X3V3Lens],
    args: argparse.Namespace,
) -> None:
    if args.output_json is None:
        return

    output_path = Path(args.output_json)
    template_path = Path(args.calib_template) if args.calib_template else None
    max_lens_index = max(fitted_params)
    if template_path is not None:
        with template_path.open("r", encoding="utf-8") as f:
            calib = json.load(f)
    elif output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            calib = json.load(f)
    else:
        first_params = fitted_params[min(fitted_params)]
        calib = minimal_calib(first_params, args.target_width, args.target_height)

    value0 = calib.setdefault("value0", {})
    intrinsics = value0.setdefault("intrinsics", [])
    while len(intrinsics) <= max_lens_index:
        intrinsics.append({"camera_type": "kb4", "intrinsics": {}})
    for lens_index, params in sorted(fitted_params.items()):
        intrinsics[lens_index] = {"camera_type": "kb4", "intrinsics": kb4_intrinsics_dict(params)}

    resolution = value0.setdefault("resolution", [])
    while len(resolution) <= max_lens_index:
        resolution.append([args.target_width, args.target_height])
    for lens_index in sorted(fitted_params):
        resolution[lens_index] = [args.target_width, args.target_height]

    t_imu_cam = value0.setdefault("T_imu_cam", [])
    while len(t_imu_cam) <= max_lens_index:
        t_imu_cam.append(identity_transform_dict())
    for lens_index in sorted(fitted_params):
        if args.extrinsics_source == "v3":
            t_imu_cam[lens_index] = v3_lens_to_t_imu_cam(lenses[lens_index], args)
        elif args.extrinsics_source == "identity":
            t_imu_cam[lens_index] = identity_transform_dict()
        elif args.extrinsics_source != "template":
            raise ValueError(f"unknown extrinsics source: {args.extrinsics_source}")

    vignette = value0.get("vignette")
    if isinstance(vignette, list) and vignette:
        while len(vignette) <= max_lens_index:
            vignette.append(copy.deepcopy(vignette[0]))

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(calib, f, indent=4)
        f.write("\n")


def fit_one_lens(
    lens: X3V3Lens,
    lens_index: int,
    args: argparse.Namespace,
) -> Tuple[List[float], Dict[str, float], Dict[str, int], int, TargetMapping, Dict[str, float]]:
    mapping = make_mapping(lens, args)
    samples, reject_counts = build_samples(
        lens,
        mapping,
        args.sample_step,
        args.valid_radius_ratio,
        args.max_theta_deg,
    )
    if len(samples) < 16:
        raise RuntimeError(f"lens {lens_index}: not enough valid samples: {len(samples)}")

    initial = [
        lens.fx * mapping.scale_x,
        lens.fy * mapping.scale_y,
        (lens.cx - mapping.crop_x) * mapping.scale_x,
        (lens.cy - mapping.crop_y) * mapping.scale_y,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    params, fit_info = fit_kb4(initial, samples, args.robust_huber_px, args.max_iters)
    stats = residual_stats(params, samples)
    return params, stats, reject_counts, len(samples), mapping, fit_info


def print_fit_result(
    lens: X3V3Lens,
    lens_index: int,
    params: Sequence[float],
    stats: Dict[str, float],
    reject_counts: Dict[str, int],
    num_samples: int,
    mapping: TargetMapping,
    fit_info: Dict[str, float],
    t_imu_cam: Dict[str, float],
) -> None:
    print(f"Lens {lens_index}: xi={lens.xi:.9g} source={lens.width}x{lens.height} lens_type={lens.lens_type}")
    print(
        "Target crop: "
        f"x={mapping.crop_x:.6g} y={mapping.crop_y:.6g} "
        f"w={mapping.crop_width:.6g} h={mapping.crop_height:.6g} "
        f"target={mapping.target_width}x{mapping.target_height}"
    )
    print(
        f"Samples: valid={num_samples} rejected_circle={reject_counts['rejected_circle']} "
        f"rejected_unproject={reject_counts['rejected_unproject']} "
        f"rejected_theta={reject_counts['rejected_theta']}"
    )
    print(f"Accepted LM iterations: {int(fit_info['accepted_iterations'])}")
    print(
        "Residual px: "
        f"rms={stats['rms']:.6f} median={stats['median']:.6f} "
        f"p95={stats['p95']:.6f} max={stats['max']:.6f}"
    )
    print("KB4 intrinsics:")
    for key, value in kb4_intrinsics_dict(params).items():
        print(f"  {key}: {value:.12g}")
    print("Basalt intrinsics JSON block:")
    print(json.dumps({"camera_type": "kb4", "intrinsics": kb4_intrinsics_dict(params)}, indent=4))
    print("Basalt T_imu_cam JSON block:")
    print(json.dumps(t_imu_cam, indent=4))

def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit Basalt KB4 intrinsics to an Insta360 X3 V3 offset lens model."
    )
    parser.add_argument("--v3-offset", help="V3 offset string from SDK GetV3Offset().")
    parser.add_argument("--v3-offset-file", help="Text file containing the V3 offset string.")
    parser.add_argument("--lens-index", default="0", help='Lens index to fit, comma-separated indices, or "all".')
    parser.add_argument("--target-width", type=int, default=720)
    parser.add_argument("--target-height", type=int, default=720)
    parser.add_argument("--sample-step", type=int, default=24)
    parser.add_argument("--valid-radius-ratio", type=float, default=0.98)
    parser.add_argument("--max-theta-deg", type=float, default=175.0)
    parser.add_argument("--robust-huber-px", type=float, default=2.0)
    parser.add_argument("--max-iters", type=int, default=60)
    parser.add_argument("--crop-x", type=float)
    parser.add_argument("--crop-y", type=float)
    parser.add_argument("--crop-size", type=float)
    parser.add_argument("--crop-width", type=float)
    parser.add_argument("--crop-height", type=float)
    parser.add_argument("--calib-template", help="Optional Basalt calibration JSON template to update.")
    parser.add_argument("--output-json", help="Optional Basalt calibration JSON output path.")
    parser.add_argument(
        "--extrinsics-source",
        choices=("v3", "template", "identity"),
        default="v3",
        help="Where T_imu_cam should come from in the output JSON.",
    )
    parser.add_argument(
        "--v3-extrinsics-direction",
        choices=("imu-to-cam", "cam-to-imu"),
        default="imu-to-cam",
        help="Direction represented by V3 yaw/pitch/roll/tx/ty/tz before conversion to Basalt T_imu_cam.",
    )
    parser.add_argument(
        "--v3-translation-scale",
        type=float,
        default=1.0,
        help="Scale applied to V3 tx/ty/tz before writing meters; use 0.001 if the source is millimeters.",
    )
    return parser


def main() -> int:
    args = create_parser().parse_args()
    if args.sample_step <= 0:
        raise ValueError("--sample-step must be positive")

    v3_offset = load_v3_offset(args)
    lenses, flag = parse_v3_offset(v3_offset)
    lens_indices = parse_lens_indices(args.lens_index, len(lenses))

    print(f"Parsed {len(lenses)} V3 lenses, flag={flag}")
    fitted_params: Dict[int, List[float]] = {}
    for lens_index in lens_indices:
        lens = lenses[lens_index]
        params, stats, reject_counts, num_samples, mapping, fit_info = fit_one_lens(
            lens, lens_index, args
        )
        fitted_params[lens_index] = params
        if args.extrinsics_source == "v3":
            t_imu_cam = v3_lens_to_t_imu_cam(lens, args)
        elif args.extrinsics_source == "identity":
            t_imu_cam = identity_transform_dict()
        else:
            t_imu_cam = {"source": "template"}
        if len(lens_indices) > 1:
            print("")
        print_fit_result(
            lens,
            lens_index,
            params,
            stats,
            reject_counts,
            num_samples,
            mapping,
            fit_info,
            t_imu_cam,
        )

    write_calib_json(fitted_params, lenses, args)
    if args.output_json:
        print(f"Wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
