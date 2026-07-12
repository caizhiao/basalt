#!/usr/bin/env python3
#
# BSD 3-Clause License
#
# This file is part of the Basalt project.
# https://gitlab.com/VladyslavUsenko/basalt.git
#
"""Fit Basalt KB4 or DoubleSphere intrinsics to Insta360 X3 V3 offset JSON."""

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    from scipy.optimize import minimize
except ImportError as exc:  # pragma: no cover - exercised only on missing deps.
    print(
        "error: this script requires numpy and scipy; install them or use an "
        "environment that provides scipy.optimize.least_squares",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


@dataclass
class X3V3Lens:
    cam_index: int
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


@dataclass
class FitResult:
    model: str
    params: List[float]
    initial_params: List[float]
    stats: Dict[str, float]
    initial_stats: Dict[str, float]
    reject_counts: Dict[str, object]
    num_samples: int
    mapping: TargetMapping
    cost: float
    initial_cost: float
    optimality: float
    nfev: int
    success: bool
    message: str
    candidate_summaries: List[Dict[str, object]] = field(default_factory=list)


def load_x3_v3_json(path: Path) -> Tuple[List[X3V3Lens], str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("lenses"), list):
        raise ValueError(f"{path} is not an X3 V3 offset JSON with a lenses array")

    lenses: List[X3V3Lens] = []
    for fallback_index, item in enumerate(data["lenses"]):
        if not isinstance(item, dict):
            raise ValueError(f"lenses[{fallback_index}] must be an object")
        try:
            lenses.append(
                X3V3Lens(
                    cam_index=int(item.get("cam_index", fallback_index)),
                    xi=float(item["xi"]),
                    fx=float(item["fx"]),
                    fy=float(item["fy"]),
                    cx=float(item["cx"]),
                    cy=float(item["cy"]),
                    yaw=float(item["yaw"]),
                    pitch=float(item["pitch"]),
                    roll=float(item["roll"]),
                    tx=float(item["tx"]),
                    ty=float(item["ty"]),
                    tz=float(item["tz"]),
                    k1=float(item["k1"]),
                    k2=float(item["k2"]),
                    k3=float(item["k3"]),
                    p1=float(item["p1"]),
                    p2=float(item["p2"]),
                    width=int(round(float(item["width"]))),
                    height=int(round(float(item["height"]))),
                    lens_type=int(round(float(item["lens_type"]))),
                )
            )
        except KeyError as exc:
            raise ValueError(f"lenses[{fallback_index}] missing key {exc}") from exc

    if not lenses:
        raise ValueError(f"{path} does not contain any lenses")
    return lenses, str(data.get("v3_flag", ""))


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


def make_mapping(lens: X3V3Lens, args: argparse.Namespace) -> TargetMapping:
    mode_crop_width, mode_crop_height = resolve_mode_crop(lens, args)
    crop_size = args.crop_size if args.crop_size is not None else None
    if crop_size is None and mode_crop_width is None and mode_crop_height is None:
        crop_size = float(lens.height)
    crop_width = args.crop_width if args.crop_width is not None else crop_size
    crop_height = args.crop_height if args.crop_height is not None else crop_size
    if crop_width is None:
        crop_width = mode_crop_width
    if crop_height is None:
        crop_height = mode_crop_height
    if crop_width is None or crop_height is None:
        raise ValueError("could not resolve crop width/height")
    crop_x = args.crop_x
    crop_y = args.crop_y
    if crop_x is None:
        crop_x = lens.cx - 0.5 * crop_width
    if crop_y is None:
        crop_y = lens.cy - 0.5 * crop_height

    target_width = args.target_width if args.target_width is not None else lens.width
    target_height = args.target_height if args.target_height is not None else lens.height
    return TargetMapping(
        crop_x=float(crop_x),
        crop_y=float(crop_y),
        crop_width=float(crop_width),
        crop_height=float(crop_height),
        target_width=int(target_width),
        target_height=int(target_height),
    )


def resolve_mode_crop(
    lens: X3V3Lens, args: argparse.Namespace
) -> Tuple[Optional[float], Optional[float]]:
    dst_width = args.crop_dst_width if args.crop_dst_width is not None else args.crop_dst_size
    dst_height = args.crop_dst_height if args.crop_dst_height is not None else args.crop_dst_size
    src_width = args.crop_src_width if args.crop_src_width is not None else args.crop_src_size
    src_height = args.crop_src_height if args.crop_src_height is not None else args.crop_src_size

    crop_width = None
    crop_height = None
    if dst_width is not None:
        src = float(src_width) if src_width is not None else float(lens.width)
        crop_width = float(lens.width) * float(dst_width) / src
    if dst_height is not None:
        src = float(src_height) if src_height is not None else float(lens.height)
        crop_height = float(lens.height) * float(dst_height) / src
    return crop_width, crop_height


def x3_distort(
    lens: X3V3Lens, xp: np.ndarray, yp: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    r2 = xp * xp + yp * yp
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6
    xd = xp * radial + 2.0 * lens.p1 * xp * yp + lens.p2 * (r2 + 2.0 * xp * xp)
    yd = yp * radial + 2.0 * lens.p2 * xp * yp + lens.p1 * (r2 + 2.0 * yp * yp)
    return xd, yd


def invert_x3_distortion(
    lens: X3V3Lens, xd_target: np.ndarray, yd_target: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xp = xd_target.copy()
    yp = yd_target.copy()
    ok = np.ones_like(xp, dtype=bool)
    eps = 1e-6

    for _ in range(30):
        xd, yd = x3_distort(lens, xp, yp)
        rx = xd - xd_target
        ry = yd - yd_target

        xd_x, yd_x = x3_distort(lens, xp + eps, yp)
        xd_y, yd_y = x3_distort(lens, xp, yp + eps)
        j00 = (xd_x - xd) / eps
        j10 = (yd_x - yd) / eps
        j01 = (xd_y - xd) / eps
        j11 = (yd_y - yd) / eps
        det = j00 * j11 - j01 * j10
        good = np.abs(det) > 1e-14
        ok &= good

        step_x = np.zeros_like(xp)
        step_y = np.zeros_like(yp)
        step_x[good] = (-rx[good] * j11[good] + j01[good] * ry[good]) / det[good]
        step_y[good] = (j10[good] * rx[good] - j00[good] * ry[good]) / det[good]

        step_norm = np.hypot(step_x, step_y)
        large = step_norm > 0.5
        step_x[large] *= 0.5 / step_norm[large]
        step_y[large] *= 0.5 / step_norm[large]

        xp += step_x
        yp += step_y
        if bool(np.all((rx * rx + ry * ry < 1e-24) | ~ok)):
            break

    xd, yd = x3_distort(lens, xp, yp)
    ok &= (xd - xd_target) * (xd - xd_target) + (yd - yd_target) * (
        yd - yd_target
    ) < 1e-16
    ok &= np.isfinite(xp) & np.isfinite(yp)
    return xp, yp, ok


def x3_unproject_target_pixels(
    lens: X3V3Lens, mapping: TargetMapping, pixels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    u_src = mapping.crop_x + pixels[:, 0] / mapping.scale_x
    v_src = mapping.crop_y + pixels[:, 1] / mapping.scale_y
    xd = (u_src - lens.cx) / lens.fx
    yd = (v_src - lens.cy) / lens.fy

    xp, yp, ok = invert_x3_distortion(lens, xd, yd)
    rho2 = xp * xp + yp * yp
    a = rho2 + 1.0
    b = 2.0 * rho2 * lens.xi
    c = rho2 * lens.xi * lens.xi - 1.0
    disc = b * b - 4.0 * a * c
    ok &= disc >= 0.0

    zs = (-b + np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a)
    scale = zs + lens.xi
    x = xp * scale
    y = yp * scale
    z = zs
    norm = np.sqrt(x * x + y * y + z * z)
    ok &= norm > 0.0

    rays = np.column_stack((x / norm, y / norm, z / norm))
    ok &= np.isfinite(rays).all(axis=1)
    return rays, ok


def make_target_pixels(mapping: TargetMapping, sample_step: int) -> np.ndarray:
    half = 0.5 * sample_step
    xs = np.arange(half, mapping.target_width, sample_step, dtype=np.float64)
    ys = np.arange(half, mapping.target_height, sample_step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack((grid_x.ravel(), grid_y.ravel()))


def build_samples(
    lens: X3V3Lens, mapping: TargetMapping, args: argparse.Namespace
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    pixels = make_target_pixels(mapping, args.sample_step)
    rays, unproject_ok = x3_unproject_target_pixels(lens, mapping, pixels)

    cx_t = (lens.cx - mapping.crop_x) * mapping.scale_x
    cy_t = (lens.cy - mapping.crop_y) * mapping.scale_y
    valid_radius_px = 0.5 * min(mapping.target_width, mapping.target_height) * args.valid_radius_ratio
    radius_ok = (
        (pixels[:, 0] - cx_t) * (pixels[:, 0] - cx_t)
        + (pixels[:, 1] - cy_t) * (pixels[:, 1] - cy_t)
        <= valid_radius_px * valid_radius_px
    )

    theta = np.arctan2(np.hypot(rays[:, 0], rays[:, 1]), rays[:, 2])
    theta_ok = theta <= math.radians(args.max_theta_deg)

    horizontal_half_fov = math.radians(args.max_horizontal_fov_deg * 0.5)
    vertical_half_fov = math.radians(args.max_vertical_fov_deg * 0.5)
    horizontal_ok = np.abs(np.arctan2(rays[:, 0], rays[:, 2])) <= horizontal_half_fov
    vertical_ok = np.abs(np.arctan2(rays[:, 1], rays[:, 2])) <= vertical_half_fov

    ok = unproject_ok & radius_ok & theta_ok & horizontal_ok & vertical_ok
    reject_counts: Dict[str, object] = {
        "rejected_unproject": int(np.count_nonzero(~unproject_ok)),
        "rejected_radius": int(np.count_nonzero(unproject_ok & ~radius_ok)),
        "rejected_theta": int(np.count_nonzero(unproject_ok & radius_ok & ~theta_ok)),
        "rejected_horizontal_fov": int(
            np.count_nonzero(unproject_ok & radius_ok & theta_ok & ~horizontal_ok)
        ),
        "rejected_vertical_fov": int(
            np.count_nonzero(unproject_ok & radius_ok & theta_ok & horizontal_ok & ~vertical_ok)
        ),
    }
    return rays[ok], pixels[ok], reject_counts


def robust_cost_from_errors(errors: np.ndarray, huber_px: float) -> float:
    if huber_px <= 0.0:
        return float(0.5 * np.sum(errors * errors))
    small = errors <= huber_px
    cost = 0.5 * np.sum(errors[small] * errors[small])
    cost += np.sum(huber_px * (errors[~small] - 0.5 * huber_px))
    return float(cost)


def robust_weight(norm: np.ndarray, huber_px: float) -> np.ndarray:
    if huber_px <= 0.0:
        return np.ones_like(norm)
    return np.where(norm <= huber_px, 1.0, huber_px / np.maximum(norm, 1e-300))


def l2_cost_from_residuals(residuals: np.ndarray) -> float:
    return float(0.5 * np.sum(residuals * residuals))


def generic_stats(errors: np.ndarray) -> Dict[str, float]:
    finite = errors[np.isfinite(errors)]
    if finite.size == 0:
        return {"rms": math.nan, "median": math.nan, "p95": math.nan, "max": math.nan}
    return {
        "rms": float(np.sqrt(np.mean(finite * finite))),
        "median": float(np.median(finite)),
        "p95": float(np.quantile(finite, 0.95)),
        "max": float(np.max(finite)),
    }


def kb4_project(params: Sequence[float], rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, k1, k2, k3, k4 = [float(v) for v in params]
    x = rays[:, 0]
    y = rays[:, 1]
    z = rays[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    theta2 = theta * theta
    d = (((k4 * theta2 + k3) * theta2 + k2) * theta2 + k1) * theta2 + 1.0
    d *= theta
    inv_r = np.divide(1.0, r, out=np.zeros_like(r), where=r >= 1e-12)
    mx = x * d * inv_r
    my = y * d * inv_r
    uv = np.column_stack((fx * mx + cx, fy * my + cy))
    center = r < 1e-12
    if np.any(center):
        uv[center, 0] = cx
        uv[center, 1] = cy
    return uv, np.isfinite(uv).all(axis=1)


def ds_project(params: Sequence[float], rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, xi, alpha = [float(v) for v in params]
    x = rays[:, 0]
    y = rays[:, 1]
    z = rays[:, 2]
    r2 = x * x + y * y
    d1 = np.sqrt(r2 + z * z)
    k = xi * d1 + z
    d2 = np.sqrt(r2 + k * k)
    norm = alpha * d2 + (1.0 - alpha) * k

    uv = np.column_stack((fx * x / norm + cx, fy * y / norm + cy))

    if not (0.0 < alpha < 1.0 and -1.0 < xi < 1.0):
        return uv, np.zeros(rays.shape[0], dtype=bool)

    w1 = (1.0 - alpha) / alpha if alpha > 0.5 else alpha / (1.0 - alpha)
    w2_denom = math.sqrt(max(2.0 * w1 * xi + xi * xi + 1.0, 0.0))
    w2 = (w1 + xi) / w2_denom if w2_denom > 0.0 else float("nan")
    valid = (z > -w2 * d1) & (np.abs(norm) > 1e-12) & np.isfinite(uv).all(axis=1)
    return uv, valid


def project_model(model: str, params: Sequence[float], rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if model == "kb4":
        return kb4_project(params, rays)
    if model == "ds":
        return ds_project(params, rays)
    raise ValueError(f"unsupported model: {model}")


def model_intrinsics_dict(model: str, params: Sequence[float]) -> Dict[str, float]:
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"] if model == "kb4" else ["fx", "fy", "cx", "cy", "xi", "alpha"]
    return {name: float(value) for name, value in zip(names, params)}


def model_errors(model: str, params: Sequence[float], rays: np.ndarray, pixels: np.ndarray) -> Tuple[np.ndarray, float]:
    uv, valid = project_model(model, params, rays)
    errors = np.linalg.norm(uv - pixels, axis=1)
    errors = errors[valid & np.isfinite(errors)]
    if model == "kb4":
        cost = l2_cost_from_residuals(errors)
    else:
        cost = robust_cost_from_errors(errors, 2.0)
    return errors, cost


def residual_stats(model: str, params: Sequence[float], rays: np.ndarray, pixels: np.ndarray) -> Dict[str, float]:
    errors, _ = model_errors(model, params, rays, pixels)
    return generic_stats(errors)


def evaluate_cost(model: str, params: Sequence[float], rays: np.ndarray, pixels: np.ndarray, huber_px: float) -> float:
    uv, valid = project_model(model, params, rays)
    errors = np.linalg.norm(uv - pixels, axis=1)
    errors = errors[valid & np.isfinite(errors)]
    return robust_cost_from_errors(errors, huber_px)


def boundary_flags(params: Sequence[float], lower: Sequence[float], upper: Sequence[float], model: str) -> List[str]:
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"] if model == "kb4" else ["fx", "fy", "cx", "cy", "xi", "alpha"]
    flags: List[str] = []
    for name, value, lo, hi in zip(names, params, lower, upper):
        if math.isfinite(lo):
            scale = max(1.0, abs(value), abs(lo))
            if abs(value - lo) <= 1e-8 * scale:
                flags.append(f"{name}=lower")
                continue
        if math.isfinite(hi):
            scale = max(1.0, abs(value), abs(hi))
            if abs(value - hi) <= 1e-8 * scale:
                flags.append(f"{name}=upper")
    return flags


def fit_kb4_lm(initial: np.ndarray, rays: np.ndarray, pixels: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, Dict[str, object]]:
    params = initial.astype(np.float64).copy()
    eps = np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6], dtype=np.float64)
    damping = 1e-3
    projections, _ = kb4_project(params, rays)
    current_cost = l2_cost_from_residuals(projections - pixels)
    initial_cost = current_cost
    accepted = 0
    iterations = 0

    for iteration in range(args.max_iters):
        iterations = iteration + 1
        projections, _ = kb4_project(params, rays)
        residual = projections - pixels
        jacobians = []
        for j in range(8):
            p2 = params.copy()
            p2[j] += eps[j]
            proj2, _ = kb4_project(p2, rays)
            jacobians.append((proj2 - projections) / eps[j])

        h = np.zeros((8, 8), dtype=np.float64)
        g = np.zeros(8, dtype=np.float64)
        for a in range(8):
            ja = jacobians[a]
            g[a] = np.sum(np.einsum("ij,ij->i", ja, residual))
            for b in range(a, 8):
                jb = jacobians[b]
                h[a, b] = np.sum(np.einsum("ij,ij->i", ja, jb))
        h = h + np.triu(h, 1).T
        diag = np.diag_indices_from(h)
        h[diag] += damping * np.maximum(1.0, h[diag])

        try:
            delta = np.linalg.solve(h, -g)
        except np.linalg.LinAlgError:
            damping *= 10.0
            continue

        candidate = params + delta
        candidate_projection, _ = kb4_project(candidate, rays)
        candidate_cost = l2_cost_from_residuals(candidate_projection - pixels)
        if math.isfinite(candidate_cost) and candidate_cost < current_cost:
            params = candidate
            current_cost = candidate_cost
            damping = max(damping * 0.3, 1e-12)
            accepted += 1
            if float(np.linalg.norm(delta)) < 1e-9:
                break
        else:
            damping *= 10.0

    return params, {
        "initial_cost": initial_cost,
        "final_cost": current_cost,
        "iterations": iterations,
        "accepted_iterations": accepted,
    }


def load_calibration_intrinsics(path: Path, model: str) -> Dict[int, List[float]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    intrinsics = data.get("value0", {}).get("intrinsics", [])
    result: Dict[int, List[float]] = {}
    for i, item in enumerate(intrinsics):
        if item.get("camera_type") != model:
            continue
        p = item.get("intrinsics", {})
        if model == "kb4":
            keys = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]
        else:
            keys = ["fx", "fy", "cx", "cy", "xi", "alpha"]
        result[i] = [float(p[k]) for k in keys]
    return result


def ds_profile_mxy(rays: np.ndarray, xi: float, alpha: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not (-1.0 < xi < 1.0 and 0.0 < alpha < 1.0):
        return None
    x = rays[:, 0]
    y = rays[:, 1]
    z = rays[:, 2]
    r2 = x * x + y * y
    d1 = np.sqrt(r2 + z * z)
    k = xi * d1 + z
    d2 = np.sqrt(r2 + k * k)
    norm = alpha * d2 + (1.0 - alpha) * k
    if not np.all(np.isfinite(norm)) or np.any(np.abs(norm) <= 1e-12):
        return None

    w1 = (1.0 - alpha) / alpha if alpha > 0.5 else alpha / (1.0 - alpha)
    w2_denom2 = 2.0 * w1 * xi + xi * xi + 1.0
    if not (w2_denom2 > 0.0):
        return None
    w2 = (w1 + xi) / math.sqrt(w2_denom2)
    if not bool(np.all(z > -w2 * d1)):
        return None

    mx = x / norm
    my = y / norm
    if not (np.isfinite(mx).all() and np.isfinite(my).all()):
        return None
    return mx, my


def weighted_line_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    sqrt_w = np.sqrt(np.maximum(weights, 0.0))
    a = np.column_stack((x, np.ones_like(x))) * sqrt_w[:, None]
    b = y * sqrt_w
    slope, intercept = np.linalg.lstsq(a, b, rcond=None)[0]
    return float(slope), float(intercept)


def solve_profiled_ds(
    rays: np.ndarray, pixels: np.ndarray, xi: float, alpha: float, args: argparse.Namespace
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    mxy = ds_profile_mxy(rays, xi, alpha)
    if mxy is None:
        return None
    mx, my = mxy
    weights = np.ones(rays.shape[0], dtype=np.float64)
    params = None
    errors = None
    for _ in range(max(1, args.ds_irls_iters)):
        fx, cx = weighted_line_fit(mx, pixels[:, 0], weights)
        fy, cy = weighted_line_fit(my, pixels[:, 1], weights)
        params = np.array([fx, fy, cx, cy, xi, alpha], dtype=np.float64)
        uv = np.column_stack((fx * mx + cx, fy * my + cy))
        errors = np.linalg.norm(uv - pixels, axis=1)
        weights = robust_weight(errors, args.robust_huber_px)
    assert params is not None and errors is not None
    if params[0] <= args.min_focal or params[1] <= args.min_focal:
        return None
    if params[0] >= args.max_focal or params[1] >= args.max_focal:
        return None
    cost = robust_cost_from_errors(errors, args.robust_huber_px)
    return params, errors, cost


def ds_profile_objective(v: Sequence[float], rays: np.ndarray, pixels: np.ndarray, args: argparse.Namespace) -> float:
    xi = float(v[0])
    alpha = float(v[1])
    if xi < args.ds_xi_min or xi > args.ds_xi_max:
        return 1e30
    if alpha < args.ds_alpha_min or alpha > args.ds_alpha_max:
        return 1e30
    solved = solve_profiled_ds(rays, pixels, xi, alpha, args)
    if solved is None:
        return 1e30
    _, _, cost = solved
    return cost


def profiled_ds_candidates(
    rays: np.ndarray, pixels: np.ndarray, args: argparse.Namespace, initial_overrides: List[List[float]]
) -> List[Tuple[float, float, float, str]]:
    candidates: List[Tuple[float, float, float, str]] = []
    grid_x = max(2, args.ds_grid_xi)
    grid_a = max(2, args.ds_grid_alpha)
    for xi in np.linspace(args.ds_xi_min, args.ds_xi_max, grid_x):
        for alpha in np.linspace(args.ds_alpha_min, args.ds_alpha_max, grid_a):
            cost = ds_profile_objective((xi, alpha), rays, pixels, args)
            if math.isfinite(cost) and cost < 1e29:
                candidates.append((cost, float(xi), float(alpha), "grid"))
    for params in initial_overrides:
        xi = float(params[4])
        alpha = float(params[5])
        cost = ds_profile_objective((xi, alpha), rays, pixels, args)
        if math.isfinite(cost) and cost < 1e29:
            candidates.append((cost, xi, alpha, "initial-json"))
    cost = ds_profile_objective((args.initial_xi, args.initial_alpha), rays, pixels, args)
    if math.isfinite(cost) and cost < 1e29:
        candidates.append((cost, float(args.initial_xi), float(args.initial_alpha), "initial-cli"))
    candidates.sort(key=lambda item: item[0])
    return candidates


def fit_ds_profiled(
    rays: np.ndarray, pixels: np.ndarray, args: argparse.Namespace, initial_overrides: List[List[float]]
) -> Tuple[np.ndarray, Dict[str, object], List[Dict[str, object]]]:
    seeds = profiled_ds_candidates(rays, pixels, args, initial_overrides)
    if not seeds:
        raise RuntimeError("no valid DS xi/alpha candidates found")

    local_inputs = seeds[: max(1, args.ds_local_top_k)]
    summaries: List[Dict[str, object]] = []
    best = None
    bounds = [(args.ds_xi_min, args.ds_xi_max), (args.ds_alpha_min, args.ds_alpha_max)]
    for seed_cost, seed_xi, seed_alpha, source in local_inputs:
        result = minimize(
            lambda v: ds_profile_objective(v, rays, pixels, args),
            np.array([seed_xi, seed_alpha], dtype=np.float64),
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": args.max_nfev, "xatol": 1e-12, "fatol": 1e-9},
        )
        xi = float(result.x[0])
        alpha = float(result.x[1])
        solved = solve_profiled_ds(rays, pixels, xi, alpha, args)
        if solved is None:
            continue
        params, errors, cost = solved
        flags = boundary_flags(
            params,
            [args.min_focal, args.min_focal, -math.inf, -math.inf, args.ds_xi_min, args.ds_alpha_min],
            [args.max_focal, args.max_focal, math.inf, math.inf, args.ds_xi_max, args.ds_alpha_max],
            "ds",
        )
        summary: Dict[str, object] = {
            "source": source,
            "seed": [seed_xi, seed_alpha],
            "seed_cost": seed_cost,
            "params": [float(v) for v in params],
            "cost": cost,
            "rms": generic_stats(errors)["rms"],
            "nfev": int(result.nfev),
            "flags": flags,
            "success": bool(result.success),
        }
        summaries.append(summary)
        score = cost + (1e9 if flags else 0.0)
        if best is None or score < best[0]:
            best = (score, params, errors, cost, result)

    if best is None:
        raise RuntimeError("DS profiled local optimization failed for all candidates")
    _, params, errors, cost, result = best
    return params, {
        "cost": cost,
        "stats": generic_stats(errors),
        "nfev": int(result.nfev),
        "success": bool(result.success),
        "message": str(result.message),
        "optimality": math.nan,
    }, sorted(summaries, key=lambda item: float(item["cost"]))


def fit_model(lens: X3V3Lens, lens_index: int, args: argparse.Namespace, initial_overrides: Dict[int, List[float]]) -> FitResult:
    mapping = make_mapping(lens, args)
    if mapping.target_width <= 0 or mapping.target_height <= 0:
        raise ValueError("target image dimensions must be positive")
    if mapping.crop_width <= 0.0 or mapping.crop_height <= 0.0:
        raise ValueError("crop dimensions must be positive")

    rays, pixels, reject_counts = build_samples(lens, mapping, args)
    if rays.shape[0] < 16:
        raise RuntimeError(f"lens {lens_index}: not enough valid samples: {rays.shape[0]}")

    if args.model == "kb4":
        initial = np.array([
            lens.fx * mapping.scale_x,
            lens.fy * mapping.scale_y,
            (lens.cx - mapping.crop_x) * mapping.scale_x,
            (lens.cy - mapping.crop_y) * mapping.scale_y,
            0.0,
            0.0,
            0.0,
            0.0,
        ], dtype=np.float64)
        params, info = fit_kb4_lm(initial, rays, pixels, args)
        return FitResult(
            model="kb4",
            params=[float(v) for v in params],
            initial_params=[float(v) for v in initial],
            stats=residual_stats("kb4", params, rays, pixels),
            initial_stats=residual_stats("kb4", initial, rays, pixels),
            reject_counts=reject_counts,
            num_samples=int(rays.shape[0]),
            mapping=mapping,
            cost=float(info["final_cost"]),
            initial_cost=float(info["initial_cost"]),
            optimality=math.nan,
            nfev=int(info["iterations"]),
            success=True,
            message=f"LM accepted {info['accepted_iterations']} iterations",
        )

    override_list = [initial_overrides[lens_index]] if lens_index in initial_overrides else []
    initial_solved = solve_profiled_ds(rays, pixels, args.initial_xi, args.initial_alpha, args)
    if initial_solved is None:
        raise RuntimeError("initial DS xi/alpha does not produce a valid profiled solution")
    initial_params, initial_errors, initial_cost = initial_solved
    params, info, candidates = fit_ds_profiled(rays, pixels, args, override_list)
    flags = boundary_flags(
        params,
        [args.min_focal, args.min_focal, -math.inf, -math.inf, args.ds_xi_min, args.ds_alpha_min],
        [args.max_focal, args.max_focal, math.inf, math.inf, args.ds_xi_max, args.ds_alpha_max],
        "ds",
    )
    reject_counts["boundary_flags"] = len(flags)
    if flags:
        reject_counts["boundary_flag_text"] = ",".join(flags)

    return FitResult(
        model="ds",
        params=[float(v) for v in params],
        initial_params=[float(v) for v in initial_params],
        stats=info["stats"],
        initial_stats=generic_stats(initial_errors),
        reject_counts=reject_counts,
        num_samples=int(rays.shape[0]),
        mapping=mapping,
        cost=float(info["cost"]),
        initial_cost=float(initial_cost),
        optimality=float(info["optimality"]),
        nfev=int(info["nfev"]),
        success=bool(info["success"]),
        message=str(info["message"]),
        candidate_summaries=candidates,
    )


def identity_transform_dict() -> Dict[str, float]:
    return {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}


def rot_x(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def legacy_r_imu_body() -> np.ndarray:
    return np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)


def deg_to_rad(deg: float) -> float:
    return deg * math.pi / 180.0


def legacy_v3_body_to_camera_rotation(lens: X3V3Lens) -> np.ndarray:
    return rot_z(deg_to_rad(lens.yaw)) @ rot_y(deg_to_rad(lens.pitch)) @ rot_x(deg_to_rad(lens.roll))


def v3_body_to_camera_rotation(lens: X3V3Lens, physical_cam_id: int, num_lenses: int) -> np.ndarray:
    r_body_to_cam = (
        rot_y(deg_to_rad(lens.pitch + 90.0))
        @ rot_z(deg_to_rad(lens.yaw))
        @ rot_x(deg_to_rad(lens.roll))
    )
    if num_lenses == 2 and physical_cam_id == 0:
        r_body_to_cam = r_body_to_cam @ rot_z(math.pi)
    return r_body_to_cam


def adjusted_r_imu_body(lenses: Sequence[X3V3Lens]) -> np.ndarray:
    if not lenses:
        raise ValueError("cannot compute X3 IMU/body rotation without lenses")
    reference_cam_id = 1 if len(lenses) > 1 else 0
    reference_lens = lenses[reference_cam_id]
    r_legacy_body_to_cam = legacy_v3_body_to_camera_rotation(reference_lens)
    r_doc_body_to_cam = v3_body_to_camera_rotation(reference_lens, reference_cam_id, len(lenses))
    return legacy_r_imu_body() @ r_legacy_body_to_cam.T @ r_doc_body_to_cam


def quaternion_xyzw_from_rotation(r: np.ndarray) -> np.ndarray:
    trace = float(np.trace(r))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (r[2, 1] - r[1, 2]) / scale
        qy = (r[0, 2] - r[2, 0]) / scale
        qz = (r[1, 0] - r[0, 1]) / scale
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        scale = math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 0.0)) * 2.0
        qw = (r[2, 1] - r[1, 2]) / scale
        qx = 0.25 * scale
        qy = (r[0, 1] + r[1, 0]) / scale
        qz = (r[0, 2] + r[2, 0]) / scale
    elif r[1, 1] > r[2, 2]:
        scale = math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 0.0)) * 2.0
        qw = (r[0, 2] - r[2, 0]) / scale
        qx = (r[0, 1] + r[1, 0]) / scale
        qy = 0.25 * scale
        qz = (r[1, 2] + r[2, 1]) / scale
    else:
        scale = math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 0.0)) * 2.0
        qw = (r[1, 0] - r[0, 1]) / scale
        qx = (r[0, 2] + r[2, 0]) / scale
        qy = (r[1, 2] + r[2, 1]) / scale
        qz = 0.25 * scale
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("invalid rotation matrix for quaternion conversion")
    q /= norm
    if q[3] < 0.0:
        q = -q
    return q


def v3_lens_to_basalt_t_imu_cam(
    lens: X3V3Lens, physical_cam_id: int, num_lenses: int, r_imu_body: np.ndarray
) -> Dict[str, float]:
    r_body_to_cam = v3_body_to_camera_rotation(lens, physical_cam_id, num_lenses)
    r_i_c = r_imu_body @ r_body_to_cam.T
    if physical_cam_id == 0:
        t_i_c = np.zeros(3, dtype=np.float64)
    else:
        t_0_n = np.array([lens.tx, lens.ty, lens.tz], dtype=np.float64)
        t_i_c = -r_i_c @ t_0_n
    q = quaternion_xyzw_from_rotation(r_i_c)
    return {
        "px": float(t_i_c[0]),
        "py": float(t_i_c[1]),
        "pz": float(t_i_c[2]),
        "qx": float(q[0]),
        "qy": float(q[1]),
        "qz": float(q[2]),
        "qw": float(q[3]),
    }


def x3_extrinsics_for_results(lenses: Sequence[X3V3Lens], results: Dict[int, FitResult]) -> List[Dict[str, float]]:
    max_lens_index = max(results)
    r_imu_body = adjusted_r_imu_body(lenses)
    t_imu_cam: List[Dict[str, float]] = []
    for idx in range(max_lens_index + 1):
        if idx in results:
            t_imu_cam.append(v3_lens_to_basalt_t_imu_cam(lenses[idx], idx, len(lenses), r_imu_body))
        else:
            t_imu_cam.append(identity_transform_dict())
    return t_imu_cam


def minimal_calib(results: Dict[int, FitResult], model: str, lenses: Sequence[X3V3Lens]) -> Dict:
    max_lens_index = max(results)
    intrinsics = []
    resolution = []
    for idx in range(max_lens_index + 1):
        result = results.get(idx)
        if result is None:
            intrinsics.append({"camera_type": model, "intrinsics": {}})
            resolution.append([0, 0])
        else:
            intrinsics.append({"camera_type": model, "intrinsics": model_intrinsics_dict(model, result.params)})
            resolution.append([result.mapping.target_width, result.mapping.target_height])

    t_imu_cam = x3_extrinsics_for_results(lenses, results)

    return {
        "value0": {
            "T_imu_cam": t_imu_cam,
            "intrinsics": intrinsics,
            "resolution": resolution,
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


def write_calib_json(results: Dict[int, FitResult], lenses: Sequence[X3V3Lens], args: argparse.Namespace) -> None:
    if args.output_json is None:
        return

    output_path = Path(args.output_json)
    if args.calib_template:
        with Path(args.calib_template).open("r", encoding="utf-8") as f:
            calib = json.load(f)
    elif output_path.exists() and args.update_existing:
        with output_path.open("r", encoding="utf-8") as f:
            calib = json.load(f)
    else:
        calib = minimal_calib(results, args.model, lenses)

    value0 = calib.setdefault("value0", {})
    max_lens_index = max(results)

    intrinsics = value0.setdefault("intrinsics", [])
    while len(intrinsics) <= max_lens_index:
        intrinsics.append({"camera_type": args.model, "intrinsics": {}})
    for lens_index, result in sorted(results.items()):
        intrinsics[lens_index] = {"camera_type": args.model, "intrinsics": model_intrinsics_dict(args.model, result.params)}

    resolution = value0.setdefault("resolution", [])
    while len(resolution) <= max_lens_index:
        resolution.append([0, 0])
    for lens_index, result in sorted(results.items()):
        resolution[lens_index] = [result.mapping.target_width, result.mapping.target_height]

    t_imu_cam = value0.setdefault("T_imu_cam", [])
    while len(t_imu_cam) <= max_lens_index:
        t_imu_cam.append(identity_transform_dict())

    vignette = value0.get("vignette")
    if isinstance(vignette, list) and vignette:
        while len(vignette) <= max_lens_index:
            vignette.append(copy.deepcopy(vignette[0]))

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(calib, f, indent=4)
        f.write("\n")


def print_compare(result: FitResult, compare_params: Optional[List[float]]) -> None:
    if compare_params is None:
        return
    print("Compare calibration parameters:")
    for name, fit_value, ref_value in zip(model_intrinsics_dict(result.model, result.params), result.params, compare_params):
        print(f"  {name}: fit={fit_value:.12g} ref={ref_value:.12g} diff={fit_value - ref_value:+.6g}")


def print_fit_result(lens: X3V3Lens, lens_index: int, result: FitResult, compare_params: Optional[List[float]]) -> None:
    mapping = result.mapping
    print(
        f"Lens {lens_index}: model={result.model} cam_index={lens.cam_index} "
        f"x3_xi={lens.xi:.9g} source={lens.width}x{lens.height} lens_type={lens.lens_type}"
    )
    print(
        "Target crop: "
        f"x={mapping.crop_x:.6g} y={mapping.crop_y:.6g} "
        f"w={mapping.crop_width:.6g} h={mapping.crop_height:.6g} "
        f"target={mapping.target_width}x{mapping.target_height}"
    )
    print(
        f"Samples: valid={result.num_samples} "
        f"rejected_radius={result.reject_counts['rejected_radius']} "
        f"rejected_unproject={result.reject_counts['rejected_unproject']} "
        f"rejected_theta={result.reject_counts['rejected_theta']} "
        f"rejected_horizontal_fov={result.reject_counts['rejected_horizontal_fov']} "
        f"rejected_vertical_fov={result.reject_counts['rejected_vertical_fov']}"
    )
    print(
        "Initial residual px: "
        f"rms={result.initial_stats['rms']:.6f} median={result.initial_stats['median']:.6f} "
        f"p95={result.initial_stats['p95']:.6f} max={result.initial_stats['max']:.6f}"
    )
    print(
        "Final residual px: "
        f"rms={result.stats['rms']:.6f} median={result.stats['median']:.6f} "
        f"p95={result.stats['p95']:.6f} max={result.stats['max']:.6f}"
    )
    print(
        f"Optimizer: success={result.success} nfev={result.nfev} "
        f"cost={result.initial_cost:.6g}->{result.cost:.6g} optimality={result.optimality:.6g}"
    )
    print(f"Message: {result.message}")
    boundary_text = result.reject_counts.get("boundary_flag_text")
    if boundary_text:
        print(f"Boundary warning: {boundary_text}")
    print(f"{result.model.upper()} intrinsics:")
    for key, value in model_intrinsics_dict(result.model, result.params).items():
        print(f"  {key}: {value:.12g}")
    print_compare(result, compare_params)
    if result.model == "ds" and boundary_text:
        print("DS candidate summary (best robust costs first):")
        for item in result.candidate_summaries[:12]:
            params = item["params"]
            assert isinstance(params, list)
            print(
                f"  cost={float(item['cost']):.6g} rms={float(item['rms']):.6f} "
                f"nfev={int(item['nfev'])} source={item.get('source')} flags={item['flags']} "
                f"fx={params[0]:.6g} fy={params[1]:.6g} xi={params[4]:.6g} alpha={params[5]:.6g}"
            )
    print("Basalt intrinsics JSON block:")
    print(json.dumps({"camera_type": result.model, "intrinsics": model_intrinsics_dict(result.model, result.params)}, indent=4))


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit Basalt KB4 or DoubleSphere intrinsics to an Insta360 X3 V3 offset JSON."
    )
    parser.add_argument("--input-json", required=True, help="X3 V3 offset JSON file.")
    parser.add_argument("--model", choices=("ds", "kb4"), default="ds")
    parser.add_argument("--lens-index", default="all", help='Lens index to fit, comma-separated indices, or "all".')
    parser.add_argument("--target-width", type=int, help="Target image width.")
    parser.add_argument("--target-height", type=int, help="Target image height.")
    parser.add_argument("--sample-step", type=int, default=12)
    parser.add_argument("--valid-radius-ratio", type=float, default=0.98)
    parser.add_argument("--max-theta-deg", type=float, default=175.0)
    parser.add_argument("--max-horizontal-fov-deg", type=float, default=360.0)
    parser.add_argument("--max-vertical-fov-deg", type=float, default=360.0)
    parser.add_argument(
        "--robust-huber-px", type=float, default=2.0,
        help="Huber threshold for DoubleSphere fitting; KB4 always uses pure L2.",
    )
    parser.add_argument("--max-iters", type=int, default=60, help="Maximum LM iterations for KB4.")
    parser.add_argument("--max-nfev", type=int, default=200, help="Maximum local optimizer iterations per DS xi/alpha seed.")
    parser.add_argument("--initial-xi", type=float, default=0.0)
    parser.add_argument("--initial-alpha", type=float, default=0.59)
    parser.add_argument("--initial-ds-json", help="Optional Basalt DS calibration JSON used as xi/alpha seed.")
    parser.add_argument("--ds-xi-min", type=float, default=-0.3)
    parser.add_argument("--ds-xi-max", type=float, default=0.3)
    parser.add_argument("--ds-alpha-min", type=float, default=0.35)
    parser.add_argument("--ds-alpha-max", type=float, default=0.8)
    parser.add_argument("--ds-grid-xi", type=int, default=41)
    parser.add_argument("--ds-grid-alpha", type=int, default=41)
    parser.add_argument("--ds-local-top-k", type=int, default=8)
    parser.add_argument("--ds-irls-iters", type=int, default=5)
    parser.add_argument("--min-focal", type=float, default=1.0)
    parser.add_argument("--max-focal", type=float, default=5000.0)
    parser.add_argument("--invalid-residual-px", type=float, default=1000.0)
    parser.add_argument("--crop-x", type=float)
    parser.add_argument("--crop-y", type=float)
    parser.add_argument("--crop-size", type=float)
    parser.add_argument("--crop-width", type=float)
    parser.add_argument("--crop-height", type=float)
    parser.add_argument(
        "--crop-src-size",
        type=float,
        help="Mode source square size before center crop, in the coordinate system used by the original offset.",
    )
    parser.add_argument("--crop-src-width", type=float, help="Mode source width before center crop.")
    parser.add_argument("--crop-src-height", type=float, help="Mode source height before center crop.")
    parser.add_argument(
        "--crop-dst-size",
        type=float,
        help="Mode center-cropped square size before scaling to the target image.",
    )
    parser.add_argument("--crop-dst-width", type=float, help="Mode center-cropped width before scaling to target.")
    parser.add_argument("--crop-dst-height", type=float, help="Mode center-cropped height before scaling to target.")
    parser.add_argument("--calib-template", help="Optional Basalt calibration JSON template.")
    parser.add_argument("--compare-calib-json", help="Optional Basalt calibration JSON to compare against.")
    parser.add_argument("--output-json", help="Optional Basalt calibration JSON output path.")
    parser.add_argument(
        "--update-existing",
        action="store_true",
        help="Read --output-json first if it already exists and no template is provided.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print SciPy iteration logs.")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.sample_step <= 0:
        raise ValueError("--sample-step must be positive")
    if args.target_width is not None and args.target_width <= 0:
        raise ValueError("--target-width must be positive")
    if args.target_height is not None and args.target_height <= 0:
        raise ValueError("--target-height must be positive")
    if not (0.0 < args.valid_radius_ratio <= 2.0):
        raise ValueError("--valid-radius-ratio must be in (0, 2]")
    if args.max_theta_deg <= 0.0 or args.max_theta_deg > 180.0:
        raise ValueError("--max-theta-deg must be in (0, 180]")
    if args.max_horizontal_fov_deg <= 0.0 or args.max_horizontal_fov_deg > 360.0:
        raise ValueError("--max-horizontal-fov-deg must be in (0, 360]")
    if args.max_vertical_fov_deg <= 0.0 or args.max_vertical_fov_deg > 360.0:
        raise ValueError("--max-vertical-fov-deg must be in (0, 360]")
    if args.model == "ds" and args.robust_huber_px <= 0.0:
        raise ValueError("--robust-huber-px must be positive")
    if args.max_iters <= 0 or args.max_nfev <= 0:
        raise ValueError("--max-iters and --max-nfev must be positive")
    if not (-0.999 <= args.initial_xi <= 0.999):
        raise ValueError("--initial-xi must be in [-0.999, 0.999]")
    if not (1e-6 <= args.initial_alpha <= 0.999999):
        raise ValueError("--initial-alpha must be in [1e-6, 0.999999]")
    if args.min_focal <= 0.0 or args.max_focal <= args.min_focal:
        raise ValueError("--max-focal must be greater than positive --min-focal")
    for name in (
        "crop_size",
        "crop_width",
        "crop_height",
        "crop_src_size",
        "crop_src_width",
        "crop_src_height",
        "crop_dst_size",
        "crop_dst_width",
        "crop_dst_height",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.crop_dst_size is not None and args.crop_src_size is not None and args.crop_dst_size > args.crop_src_size:
        raise ValueError("--crop-dst-size must be no larger than --crop-src-size")
    if args.crop_dst_width is not None and args.crop_src_width is not None and args.crop_dst_width > args.crop_src_width:
        raise ValueError("--crop-dst-width must be no larger than --crop-src-width")
    if args.crop_dst_height is not None and args.crop_src_height is not None and args.crop_dst_height > args.crop_src_height:
        raise ValueError("--crop-dst-height must be no larger than --crop-src-height")
    if args.ds_xi_min <= -1.0 or args.ds_xi_max >= 1.0 or args.ds_xi_max <= args.ds_xi_min:
        raise ValueError("--ds-xi-min/max must define a range inside (-1, 1)")
    if args.ds_alpha_min <= 0.0 or args.ds_alpha_max >= 1.0 or args.ds_alpha_max <= args.ds_alpha_min:
        raise ValueError("--ds-alpha-min/max must define a range inside (0, 1)")
    if args.ds_grid_xi < 2 or args.ds_grid_alpha < 2:
        raise ValueError("--ds-grid-xi and --ds-grid-alpha must be at least 2")
    if args.ds_local_top_k <= 0 or args.ds_irls_iters <= 0:
        raise ValueError("--ds-local-top-k and --ds-irls-iters must be positive")
    if args.initial_ds_json and args.model != "ds":
        raise ValueError("--initial-ds-json is only valid with --model ds")


def main() -> int:
    args = create_parser().parse_args()
    validate_args(args)

    lenses, flag = load_x3_v3_json(Path(args.input_json))
    lens_indices = parse_lens_indices(args.lens_index, len(lenses))
    initial_overrides = load_calibration_intrinsics(Path(args.initial_ds_json), "ds") if args.initial_ds_json else {}
    compare = load_calibration_intrinsics(Path(args.compare_calib_json), args.model) if args.compare_calib_json else {}
    print(f"Parsed {len(lenses)} V3 lenses, flag={flag}")

    results: Dict[int, FitResult] = {}
    for lens_index in lens_indices:
        lens = lenses[lens_index]
        result = fit_model(lens, lens_index, args, initial_overrides)
        results[lens_index] = result
        if len(lens_indices) > 1:
            print("")
        print_fit_result(lens, lens_index, result, compare.get(lens_index))

    write_calib_json(results, lenses, args)
    if args.output_json:
        print(f"Wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
