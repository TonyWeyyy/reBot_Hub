"""In-process 6-DoF grasp estimators (OBB, GraspNet-baseline, AnyGrasp) + exact ReBot TCP transforms."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import uuid
from argparse import Namespace
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from rebot_contracts import CameraFrameMeta, DetectedObject, GraspCandidate

_ROT_X_PI = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


class AlgorithmUnavailableError(RuntimeError):
    """Raised when the requested grasp estimation engine or its required RGB-D input is unavailable."""


def _nearest_rotation_matrix(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError(f"Invalid rotation matrix shape/values: {R.shape}")
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    return R_ortho.astype(np.float64)


def rotation_matrix_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    R = _nearest_rotation_matrix(R)
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        rx = math.atan2(R[2, 1], R[2, 2])
        ry = math.atan2(-R[2, 0], sy)
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        ry = math.atan2(-R[2, 0], sy)
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float64)


def canonicalize_parallel_gripper_tcp_rotation(R: np.ndarray) -> np.ndarray:
    """Choose the symmetric Rx(pi) branch with smaller |roll| for a parallel-jaw TCP."""
    R = _nearest_rotation_matrix(R)
    alt = R @ _ROT_X_PI
    roll = float(rotation_matrix_to_euler_zyx(R)[0])
    alt_roll = float(rotation_matrix_to_euler_zyx(alt)[0])
    return alt if abs(alt_roll) < abs(roll) else R


def symmetric_gripper_quat_wxyz(quat_wxyz: Sequence[float]) -> tuple[float, float, float, float]:
    """Return the 180-deg tool-X symmetric twin quaternion R @ Rx(pi) in (w, x, y, z) form."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    # q * (0, 1, 0, 0) = (-x, w, z, -y)
    nw, nx, ny, nz = -x, w, z, -y
    n = max(1e-12, math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz))
    return (round(nw / n, 5), round(nx / n, 5), round(ny / n, 5), round(nz / n, 5))


def _capture_vis_snapshot(
    *,
    algorithm: str,
    target_label: str,
    pts_cam: np.ndarray,
    us: np.ndarray,
    vs: np.ndarray,
    color_rgb: np.ndarray | None,
    gg: Any,
    T_cam2base: np.ndarray,
    cand_id_to_gg_idx: dict[str, int],
) -> dict[str, Any]:
    n_pts = len(pts_cam)
    if n_pts > 32000:
        step = max(1, n_pts // 32000)
        pts_sub = np.ascontiguousarray(pts_cam[::step], dtype=np.float32)
        us_sub = us[::step]
        vs_sub = vs[::step]
    else:
        pts_sub = np.ascontiguousarray(pts_cam, dtype=np.float32)
        us_sub = us
        vs_sub = vs

    colors_rgb: np.ndarray
    if (
        color_rgb is not None
        and color_rgb.ndim == 3
        and len(pts_sub) > 0
        and color_rgb.shape[0] > int(vs_sub.max())
        and color_rgb.shape[1] > int(us_sub.max())
    ):
        colors_rgb = np.clip(
            color_rgb[vs_sub, us_sub, :3].astype(np.float32) / 255.0,
            0.0,
            1.0,
        )
    elif len(pts_sub) > 0:
        z_norm = np.clip((pts_sub[:, 2] - 0.15) / 0.55, 0.0, 1.0)
        colors_rgb = np.stack(
            [0.25 + 0.55 * (1.0 - z_norm), 0.50 + 0.30 * (1.0 - z_norm), 0.72 + 0.22 * z_norm],
            axis=-1,
        ).astype(np.float32)
    else:
        colors_rgb = np.empty((0, 3), dtype=np.float32)

    if gg is not None and len(gg) > 0 and hasattr(gg, "grasp_group_array"):
        grasp_array = np.asarray(gg[:16].grasp_group_array, dtype=np.float64).copy()
    else:
        grasp_array = np.empty((0, 17), dtype=np.float64)

    return {
        "algorithm": str(algorithm).lower(),
        "target_label": str(target_label),
        "points_xyz": pts_sub,
        "colors_rgb": colors_rgb,
        "grasp_array": grasp_array,
        "t_cam2base": np.asarray(T_cam2base, dtype=np.float64).copy(),
        "cand_id_to_gg_idx": dict(cand_id_to_gg_idx),
        "selected_grasp_idx": 0 if len(grasp_array) > 0 else -1,
        "timestamp": time.time(),
    }


def grasp_axes_to_rebot_tcp_rotation(
    grip_axis: np.ndarray,
    open_axis: np.ndarray,
    approach_axis: np.ndarray,
) -> np.ndarray:
    """Convert [grip, open, approach] camera axes to ReBot TCP frame (X=forward, Y=open, Z=cross)."""
    grip = np.asarray(grip_axis, dtype=np.float64)
    open_vec = np.asarray(open_axis, dtype=np.float64)
    approach = np.asarray(approach_axis, dtype=np.float64)
    grip /= max(float(np.linalg.norm(grip)), 1e-8)
    open_vec /= max(float(np.linalg.norm(open_vec)), 1e-8)
    approach /= max(float(np.linalg.norm(approach)), 1e-8)

    tcp_x = -approach
    tcp_y = open_vec - float(np.dot(open_vec, tcp_x)) * tcp_x
    tcp_y /= max(float(np.linalg.norm(tcp_y)), 1e-8)
    tcp_z = np.cross(tcp_x, tcp_y)
    tcp_z /= max(float(np.linalg.norm(tcp_z)), 1e-8)
    if float(np.dot(tcp_z, grip)) < 0.0:
        tcp_y = -tcp_y
        tcp_z = -tcp_z
    R = np.column_stack([tcp_x, tcp_y, tcp_z]).astype(np.float64)
    if np.linalg.det(R) < 0.0:
        R[:, 2] *= -1.0
    return _nearest_rotation_matrix(R)


def graspnet_rotation_to_rebot_tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
    """Convert a GraspNet/AnyGrasp rotation matrix (col0=approach, col1=open) to ReBot TCP rotation."""
    R = np.asarray(grasp_rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"grasp_rotation must be (3, 3), got {R.shape}")
    return _nearest_rotation_matrix(np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0], R[:, 1])]))


def rotation_matrix_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 SO(3) matrix to normalized Hamilton quaternion (w, x, y, z)."""
    R = _nearest_rotation_matrix(R)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = max(1e-12, math.sqrt(w * w + x * x + y * y + z * z))
    return (round(w / n, 5), round(x / n, 5), round(y / n, 5), round(z / n, 5))


def _camera_to_base_grasp_triplet(
    pos_cam: np.ndarray,
    tcp_rot_cam: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    pregrasp_offset_m: float = 0.08,
    insertion_depth_m: float = 0.015,
    retreat_dz_m: float = 0.11,
    min_grasp_z: float = 0.02,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], np.ndarray]:
    T_tcp_cam = np.eye(4, dtype=np.float64)
    T_tcp_cam[:3, :3] = _nearest_rotation_matrix(tcp_rot_cam)
    T_tcp_cam[:3, 3] = np.asarray(pos_cam, dtype=np.float64)

    T_base = np.asarray(T_cam2base, dtype=np.float64) @ T_tcp_cam
    R_base = canonicalize_parallel_gripper_tcp_rotation(T_base[:3, :3])
    tcp_x = R_base[:, 0]

    grasp_p = T_base[:3, 3] + tcp_x * float(insertion_depth_m)
    grasp_p[2] = max(float(min_grasp_z), float(grasp_p[2]))
    pre_p = grasp_p - tcp_x * float(pregrasp_offset_m)
    pre_p[2] = min(0.46, max(float(min_grasp_z) + 0.02, float(pre_p[2])))
    ret_p = np.array([grasp_p[0], grasp_p[1], min(0.46, float(grasp_p[2]) + float(retreat_dz_m))], dtype=np.float64)

    quat = rotation_matrix_to_quat_wxyz(R_base)
    return (
        (round(float(pre_p[0]), 4), round(float(pre_p[1]), 4), round(float(pre_p[2]), 4)),
        (round(float(grasp_p[0]), 4), round(float(grasp_p[1]), 4), round(float(grasp_p[2]), 4)),
        (round(float(ret_p[0]), 4), round(float(ret_p[1]), 4), round(float(ret_p[2]), 4)),
        quat,
        R_base,
    )


def _passes_base_safety(
    pre: tuple[float, float, float],
    grasp: tuple[float, float, float],
    R_base: np.ndarray,
    width_m: float,
    *,
    min_grasp_z: float,
    retreat: tuple[float, float, float] | None = None,
    tip: tuple[float, float, float] | None = None,
    max_width_m: float = 0.088,
    max_tilt_deg: float = 55.0,
) -> bool:
    if not (0.0 < width_m <= max_width_m):
        return False
    if grasp[2] < min_grasp_z or pre[2] < max(0.01, min_grasp_z):
        return False
    if retreat is not None and (retreat[2] < min_grasp_z or retreat[2] > 0.52):
        return False
    if tip is not None and tip[2] < max(0.005, min_grasp_z - 0.01):
        return False
    for p in (pre, grasp, *([retreat] if retreat is not None else [])):
        if not (0.08 <= p[0] <= 0.64 and -0.40 <= p[1] <= 0.40 and p[2] <= 0.52):
            return False
    r_xy = math.hypot(grasp[0], grasp[1])
    if r_xy < 0.06 or r_xy > 0.64:
        return False
    approach = R_base[:, 0] / max(float(np.linalg.norm(R_base[:, 0])), 1e-8)
    downward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    tilt_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(approach, downward)), -1.0, 1.0))))
    return tilt_deg <= max_tilt_deg


def _build_camera_pointcloud(
    depth_m: np.ndarray,
    meta: CameraFrameMeta,
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 1.00,
    max_points: int = 80000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (points_xyz_cam (N,3), u_idx (N,), v_idx (N,)) in meters."""
    h, w = depth_m.shape[:2]
    valid = np.isfinite(depth_m) & (depth_m > min_depth_m) & (depth_m < max_depth_m)
    vs, us = np.nonzero(valid)
    if us.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    if us.size > max_points:
        step = max(1, us.size // max_points)
        us = us[::step]
        vs = vs[::step]
    z = depth_m[vs, us].astype(np.float32)
    x = (us.astype(np.float32) - float(meta.cx)) * z / max(float(meta.fx), 1.0)
    y = (vs.astype(np.float32) - float(meta.cy)) * z / max(float(meta.fy), 1.0)
    pts = np.stack([x, y, z], axis=-1).astype(np.float32)
    return pts, us.astype(np.int32), vs.astype(np.int32)


def _target_pixel_mask(
    obj: DetectedObject,
    seg_mask: np.ndarray | None,
    image_shape: tuple[int, int],
    *,
    dilate_px: int = 10,
) -> np.ndarray:
    h, w = image_shape
    if seg_mask is not None and seg_mask.shape[:2] == (h, w) and int(np.count_nonzero(seg_mask)) >= 20:
        m = (seg_mask > 0).astype(np.uint8) * 255
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            m = cv2.dilate(m, k)
        return m > 0
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox_xyxy]
    x1 = max(0, x1 - dilate_px)
    y1 = max(0, y1 - dilate_px)
    x2 = min(w, x2 + dilate_px)
    y2 = min(h, y2 + dilate_px)
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = True
    return m


def _expanded_bbox_uv(
    bbox_xyxy: tuple[float, float, float, float],
    image_shape: tuple[int, int],
    *,
    expand_ratio: float = 1.35,
    margin_px: int = 12,
) -> tuple[int, int, int, int]:
    h, w = image_shape
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    er = max(1.0, float(expand_ratio))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    hw = 0.5 * max(1.0, x2 - x1) * er
    hh = 0.5 * max(1.0, y2 - y1) * er
    bx1 = int(np.clip(round(cx - hw) - int(margin_px), 0, max(0, w - 1)))
    by1 = int(np.clip(round(cy - hh) - int(margin_px), 0, max(0, h - 1)))
    bx2 = int(np.clip(round(cx + hw) + int(margin_px), 0, max(0, w - 1)))
    by2 = int(np.clip(round(cy + hh) + int(margin_px), 0, max(0, h - 1)))
    return bx1, by1, bx2, by2


def _refine_grasp_line_from_mask(
    mask_u8: np.ndarray,
    center: np.ndarray,
    short_dir_uv: np.ndarray,
    long_len_px: float,
) -> tuple[np.ndarray, float] | None:
    """Ported from rebot_grasp/utils/ordinary_grasp.py: central cross-section refinement."""
    ys, xs = np.nonzero(mask_u8 > 0)
    if len(xs) < 32:
        return None
    points = np.column_stack([xs, ys]).astype(np.float64)
    grip_dir_uv = np.array([-short_dir_uv[1], short_dir_uv[0]], dtype=np.float64)
    rel = points - center.reshape(1, 2)
    grip_coord = rel @ grip_dir_uv
    open_coord = rel @ short_dir_uv

    grip_center = float(np.median(grip_coord))
    band_half_w = float(np.clip(long_len_px * 0.04, 2.0, 12.0))
    band_mask = np.abs(grip_coord - grip_center) <= band_half_w
    if int(np.count_nonzero(band_mask)) < 24:
        band_half_w = float(np.clip(long_len_px * 0.08, 4.0, 18.0))
        band_mask = np.abs(grip_coord - grip_center) <= band_half_w
    if int(np.count_nonzero(band_mask)) < 24:
        return None

    band_open = open_coord[band_mask]
    open_min = float(np.percentile(band_open, 5.0))
    open_max = float(np.percentile(band_open, 95.0))
    grasp_span_px = open_max - open_min
    if grasp_span_px < 2.0:
        return None
    open_center = 0.5 * (open_min + open_max)
    refined_center = center + grip_center * grip_dir_uv + open_center * short_dir_uv
    return refined_center.astype(np.float64), float(grasp_span_px)


# ── Engine 1: OBB Geometric Grasp Estimator ─────────────────────────────────

def estimate_obb_grasps(
    obj: DetectedObject,
    *,
    depth_m: np.ndarray | None = None,
    seg_mask: np.ndarray | None = None,
    meta: CameraFrameMeta | None = None,
    min_grasp_z: float = 0.02,
    obstacle_clear_fn: Any = None,
    allow_synthetic_fallback: bool = False,
    depth_quantile: float = 0.50,
    approach_mode: str = "camera_z",
    diag_out: dict[str, Any] | None = None,
    v13_pad_offset_m: float = 0.0,
) -> list[GraspCandidate]:
    """Estimate OBB short-axis parallel-jaw grasps using segmentation mask + metric depth (rebot_grasp parity)."""
    candidates: list[GraspCandidate] = []
    clear_bonus = float(obstacle_clear_fn(obj.position_base_m)) if callable(obstacle_clear_fn) else 0.5
    reject_reasons: list[str] = []
    if diag_out is not None:
        diag_out.clear()
        diag_out["reject_reasons"] = reject_reasons

    # Real depth + mask/bbox OBB refinement (mirroring rebot_grasp/utils/ordinary_grasp.py)
    if depth_m is not None and meta is not None and float(meta.fx) > 1.0:
        h, w = depth_m.shape[:2]
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        if seg_mask is not None and seg_mask.shape[:2] == (h, w) and int(np.count_nonzero(seg_mask)) >= 24:
            mask_u8[seg_mask > 0] = 255
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                mask_u8[y1:y2, x1:x2] = 255

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            reject_reasons.append("empty_mask_contour")
        else:
            cnt = max(contours, key=cv2.contourArea)
            if len(cnt) < 3:
                reject_reasons.append("degenerate_contour")
            else:
                rect = cv2.minAreaRect(cnt.astype(np.float32))
                box_pts = cv2.boxPoints(rect).astype(np.float64)
                edges = [float(np.linalg.norm(box_pts[(i + 1) % 4] - box_pts[i])) for i in range(4)]
                short_i = int(np.argmin(edges))
                short_vec_uv = box_pts[(short_i + 1) % 4] - box_pts[short_i]
                short_len_px = max(4.0, edges[short_i])
                long_len_px = max(edges)
                short_norm = max(1e-6, float(np.linalg.norm(short_vec_uv)))
                short_dir_uv = short_vec_uv / short_norm
                ctr = box_pts.mean(axis=0)
                grasp_span_px = short_len_px

                refined = _refine_grasp_line_from_mask(mask_u8, ctr, short_dir_uv, long_len_px)
                if refined is not None:
                    ctr, grasp_span_px = refined

                eroded = cv2.erode(mask_u8, np.ones((3, 3), np.uint8), iterations=1)
                sample_m = eroded > 0 if int(np.count_nonzero(eroded)) >= 12 else (mask_u8 > 0)
                d_vals = depth_m[
                    sample_m
                    & np.isfinite(depth_m)
                    & (depth_m > meta.depth_valid_min_m)
                    & (depth_m < meta.depth_valid_max_m)
                ]
                if d_vals.size == 0:
                    d_vals = depth_m[
                        (mask_u8 > 0)
                        & np.isfinite(depth_m)
                        & (depth_m > meta.depth_valid_min_m)
                        & (depth_m < meta.depth_valid_max_m)
                    ]
                # Hollow cups/rims can have invalid depth inside the mask; sample a 3 px rim ring.
                used_rim_dilate = False
                if d_vals.size == 0:
                    dilated = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8), iterations=1)
                    ring_m = (dilated > 0) & (eroded == 0)
                    d_ring = depth_m[
                        ring_m
                        & np.isfinite(depth_m)
                        & (depth_m > meta.depth_valid_min_m)
                        & (depth_m < meta.depth_valid_max_m)
                    ]
                    if d_ring.size >= 5:
                        d_vals = d_ring
                        used_rim_dilate = True
                if diag_out is not None:
                    diag_out["d_valid_count"] = int(d_vals.size)
                    diag_out["used_rim_dilate"] = used_rim_dilate
                if d_vals.size == 0:
                    reject_reasons.append("no_valid_depth_in_mask")
                else:
                    dq = float(np.clip(depth_quantile, 0.0, 1.0))
                    z_cam = float(np.quantile(d_vals, dq))
                    pos_cam = np.array(
                        [
                            (float(ctr[0]) - float(meta.cx)) * z_cam / max(float(meta.fx), 1.0),
                            (float(ctr[1]) - float(meta.cy)) * z_cam / max(float(meta.fy), 1.0),
                            z_cam,
                        ],
                        dtype=np.float64,
                    )
                    T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
                    pos_base_est = (T_cam2base[:3, :3] @ pos_cam + T_cam2base[:3, 3]).astype(np.float64)
                    r_xy_est = math.hypot(float(pos_base_est[0]), float(pos_base_est[1]))
                    open_3d = np.array(
                        [
                            float(short_dir_uv[0]) * z_cam / max(float(meta.fx), 1.0),
                            float(short_dir_uv[1]) * z_cam / max(float(meta.fy), 1.0),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    jaw_width_m = float(np.clip(np.linalg.norm(open_3d * grasp_span_px), 0.015, 0.088))
                    if diag_out is not None:
                        diag_out["pos_base_m"] = [round(float(v), 4) for v in pos_base_est]
                        diag_out["r_xy_m"] = round(r_xy_est, 4)
                        diag_out["jaw_width_m"] = round(jaw_width_m, 4)
                    if str(approach_mode).lower() == "ray":
                        nrm = float(np.linalg.norm(pos_cam))
                        base_approach = (-pos_cam / nrm) if nrm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    else:
                        base_approach = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                    open_axis = open_3d - float(np.dot(open_3d, base_approach)) * base_approach
                    if float(np.linalg.norm(open_axis)) <= 1e-6:
                        reject_reasons.append("degenerate_open_axis")
                    else:
                        open_axis /= float(np.linalg.norm(open_axis))
                        if open_axis[0] < 0.0:
                            open_axis = -open_axis
                        grip_axis = np.cross(open_axis, base_approach)
                        gn = float(np.linalg.norm(grip_axis))
                        if gn <= 1e-6:
                            reject_reasons.append("degenerate_grip_axis")
                        else:
                            grip_axis /= gn
                            open_axis = np.cross(base_approach, grip_axis)
                            open_axis /= max(float(np.linalg.norm(open_axis)), 1e-8)
                            tcp_rot_cam = grasp_axes_to_rebot_tcp_rotation(grip_axis, open_axis, base_approach)
                            cam_tilt_seen = False
                            for tilt_deg, ins_m, bonus in ((0.0, 0.020, 0.08), (12.0, 0.015, 0.03), (-12.0, 0.015, 0.02)):
                                eff_ins_m = max(0.002, float(ins_m) - max(0.0, float(v13_pad_offset_m)))
                                c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
                                R_tilt = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
                                pre, grp, ret, quat, R_base = _camera_to_base_grasp_triplet(
                                    pos_cam,
                                    tcp_rot_cam @ R_tilt,
                                    T_cam2base,
                                    pregrasp_offset_m=0.080,
                                    insertion_depth_m=eff_ins_m,
                                    retreat_dz_m=0.100,
                                    min_grasp_z=min_grasp_z,
                                )
                                approach_b = R_base[:, 0] / max(float(np.linalg.norm(R_base[:, 0])), 1e-8)
                                tilt_from_vert = float(
                                    np.degrees(np.arccos(np.clip(float(np.dot(approach_b, [0.0, 0.0, -1.0])), -1.0, 1.0)))
                                )
                                if tilt_deg == 0.0 and diag_out is not None:
                                    diag_out["camera_tilt_deg"] = round(tilt_from_vert, 1)
                                if _passes_base_safety(
                                    pre, grp, R_base, jaw_width_m, min_grasp_z=min_grasp_z, retreat=ret, max_tilt_deg=55.0
                                ):
                                    score = round(0.76 + bonus + 0.14 * clear_bonus, 4)
                                    candidates.append(
                                        GraspCandidate(
                                            grasp_id=f"obb_{uuid.uuid4().hex[:6]}",
                                            pregrasp_pos_m=pre,
                                            grasp_pos_m=grp,
                                            retreat_pos_m=ret,
                                            quat_wxyz=quat,
                                            width_m=round(jaw_width_m, 4),
                                            score=score,
                                            recommended_force_tier=obj.fragility_hint,
                                            planner_layer="obb",
                                        )
                                    )
                                elif tilt_from_vert > 55.0:
                                    cam_tilt_seen = True
                                    if "camera_tilt_exceeded" not in reject_reasons:
                                        reject_reasons.append(f"camera_tilt_exceeded({tilt_from_vert:.1f}deg)")
                                else:
                                    ws_tag = f"workspace_bounds(p={grp},r_xy={r_xy_est:.3f}m)"
                                    if ws_tag not in reject_reasons:
                                        reject_reasons.append(ws_tag)

                            # Oblique wrist camera fallback: if depth-grounded position is inside workspace
                            # and rejected only by approach tilt > 55 deg, synthesize world-vertical top-down
                            # grasps on the measured base position & projected mask open axis.
                            if (
                                not candidates
                                and not allow_synthetic_fallback
                                and cam_tilt_seen
                                and 0.08 <= float(pos_base_est[0]) <= 0.64
                                and -0.40 <= float(pos_base_est[1]) <= 0.40
                                and 0.06 <= r_xy_est <= 0.64
                                and float(pos_base_est[2]) <= 0.46
                            ):
                                open_base = T_cam2base[:3, :3] @ open_3d
                                open_xy = np.array([float(open_base[0]), float(open_base[1]), 0.0], dtype=np.float64)
                                if float(np.linalg.norm(open_xy)) < 1e-6:
                                    open_xy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                                open_xy /= float(np.linalg.norm(open_xy))
                                if open_xy[1] < 0.0:
                                    open_xy = -open_xy
                                tcp_x_vert = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                                tcp_z_vert = np.cross(tcp_x_vert, open_xy)
                                tcp_z_vert /= max(float(np.linalg.norm(tcp_z_vert)), 1e-8)
                                open_xy = np.cross(tcp_z_vert, tcp_x_vert)
                                R_vert_base = canonicalize_parallel_gripper_tcp_rotation(
                                    np.column_stack([tcp_x_vert, open_xy, tcp_z_vert])
                                )
                                for tilt_deg, ins_m, bonus in ((0.0, 0.015, 0.04), (15.0, 0.012, 0.01), (-15.0, 0.012, 0.0)):
                                    eff_ins_m = max(0.002, float(ins_m) - max(0.0, float(v13_pad_offset_m)))
                                    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
                                    R_tilt = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
                                    R_cand = canonicalize_parallel_gripper_tcp_rotation(R_vert_base @ R_tilt)
                                    tcp_x = R_cand[:, 0]
                                    grp_p = pos_base_est + tcp_x * eff_ins_m
                                    grp_p[2] = max(float(min_grasp_z), float(grp_p[2]))
                                    pre_p = grp_p - tcp_x * 0.080
                                    pre_p[2] = min(0.46, max(float(min_grasp_z) + 0.02, float(pre_p[2])))
                                    ret_p = np.array([grp_p[0], grp_p[1], min(0.46, float(grp_p[2]) + 0.100)], dtype=np.float64)
                                    pre = (round(float(pre_p[0]), 4), round(float(pre_p[1]), 4), round(float(pre_p[2]), 4))
                                    grp = (round(float(grp_p[0]), 4), round(float(grp_p[1]), 4), round(float(grp_p[2]), 4))
                                    ret = (round(float(ret_p[0]), 4), round(float(ret_p[1]), 4), round(float(ret_p[2]), 4))
                                    if _passes_base_safety(
                                        pre, grp, R_cand, jaw_width_m, min_grasp_z=min_grasp_z, retreat=ret, max_tilt_deg=55.0
                                    ):
                                        candidates.append(
                                            GraspCandidate(
                                                grasp_id=f"obb_{uuid.uuid4().hex[:6]}",
                                                pregrasp_pos_m=pre,
                                                grasp_pos_m=grp,
                                                retreat_pos_m=ret,
                                                quat_wxyz=rotation_matrix_to_quat_wxyz(R_cand),
                                                width_m=round(jaw_width_m, 4),
                                                score=round(0.72 + bonus + 0.14 * clear_bonus, 4),
                                                recommended_force_tier=obj.fragility_hint,
                                                planner_layer="obb",
                                            )
                                        )
                                if candidates and diag_out is not None:
                                    diag_out["used_oblique_topdown_fallback"] = True
    elif depth_m is None or meta is None:
        reject_reasons.append("missing_depth_or_meta")

    # Synthetic geometric synthesis ONLY when running mock sensors (never fabricate fake grasps on real HW!)
    if not candidates and allow_synthetic_fallback:
        cx, cy, cz = obj.position_base_m
        sx, sy, _sz = obj.size_3d_m
        yaw = math.atan2(cy, cx)
        for idx, pitch in enumerate((1.25, 1.45, 1.05)):
            cy_a, sy_a = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
            cp_a, sp_a = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
            quat = (round(cy_a * cp_a, 5), round(-sy_a * sp_a, 5), round(cy_a * sp_a, 5), round(sy_a * cp_a, 5))
            pre = (round(cx, 4), round(cy, 4), round(min(0.45, cz + 0.09), 4))
            grp = (round(cx, 4), round(cy, 4), round(max(min_grasp_z, cz), 4))
            ret = (round(cx, 4), round(cy, 4), round(min(0.48, cz + 0.11), 4))
            score = round(0.66 - 0.02 * idx + 0.18 * clear_bonus, 4)
            candidates.append(
                GraspCandidate(
                    grasp_id=f"obb_{uuid.uuid4().hex[:6]}",
                    pregrasp_pos_m=pre,
                    grasp_pos_m=grp,
                    retreat_pos_m=ret,
                    quat_wxyz=quat,
                    width_m=round(min(0.085, max(0.03, min(sx, sy))), 4),
                    score=score,
                    recommended_force_tier=obj.fragility_hint,
                    planner_layer="obb",
                )
            )
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


# ── Engine 1b: SideCup Oblique Hollow-Cylinder Point-Cloud Planner ───────────

def _pitch_quat_wxyz(pitch_rad: float, yaw_rad: float = 0.0) -> tuple[float, float, float, float]:
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
    return (round(cy * cp, 5), round(-sy * sp, 5), round(cy * sp, 5), round(sy * cp, 5))


def estimate_sidecup_grasps(
    obj: DetectedObject,
    *,
    depth_m: np.ndarray | None = None,
    seg_mask: np.ndarray | None = None,
    meta: CameraFrameMeta | None = None,
    min_grasp_z: float = 0.02,
    obstacle_clear_fn: Any = None,
    allow_synthetic_fallback: bool = False,
    sensor_pad_offset_m: float = 0.0171,
    radial_bias_m: float = -0.010,
    diag_out: dict[str, Any] | None = None,
) -> list[GraspCandidate]:
    """Full point-cloud oblique side-body grasp planner for upright hollow cups (ported from cup_grasp_utils)."""
    candidates: list[GraspCandidate] = []
    clear_bonus = float(obstacle_clear_fn(obj.position_base_m)) if callable(obstacle_clear_fn) else 0.5
    if diag_out is not None:
        diag_out.clear()

    if depth_m is not None and meta is not None and float(meta.fx) > 1.0:
        h, w = depth_m.shape[:2]
        tgt_px = _target_pixel_mask(obj, seg_mask, (h, w), dilate_px=0)
        if seg_mask is not None and int(np.count_nonzero(tgt_px)) >= 100:
            try:
                import cv2  # noqa: PLC0415

                kernel = np.ones((3, 3), dtype=np.uint8)
                eroded = cv2.erode(tgt_px.astype(np.uint8), kernel, iterations=2) > 0
                if int(np.count_nonzero(eroded)) >= 80:
                    tgt_px = eroded
                else:
                    eroded1 = cv2.erode(tgt_px.astype(np.uint8), kernel, iterations=1) > 0
                    if int(np.count_nonzero(eroded1)) >= 80:
                        tgt_px = eroded1
            except Exception:
                eroded = tgt_px.copy()
                if h >= 3 and w >= 3:
                    eroded[1:-1, 1:-1] = (
                        tgt_px[1:-1, 1:-1]
                        & tgt_px[:-2, 1:-1]
                        & tgt_px[2:, 1:-1]
                        & tgt_px[1:-1, :-2]
                        & tgt_px[1:-1, 2:]
                    )
                    eroded[0, :] = False
                    eroded[-1, :] = False
                    eroded[:, 0] = False
                    eroded[:, -1] = False
                if int(np.count_nonzero(eroded)) >= 80:
                    tgt_px = eroded
        pts_cam, us, vs = _build_camera_pointcloud(
            depth_m,
            meta,
            min_depth_m=float(meta.depth_valid_min_m),
            max_depth_m=float(meta.depth_valid_max_m),
            max_points=100000,
        )
        if len(pts_cam) < 40:
            if diag_out is not None:
                diag_out.update({"reason": "too_few_scene_pts", "scene_pts": int(len(pts_cam))})
            return []
        sel = tgt_px[vs, us]
        if int(np.count_nonzero(sel)) < 40:
            if diag_out is not None:
                diag_out.update({"reason": "too_few_mask_pts", "mask_pts": int(np.count_nonzero(sel))})
            return []

        T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
        pts_base = (T_cam2base[:3, :3] @ pts_cam[sel].astype(np.float64).T).T + T_cam2base[:3, 3]
        finite = np.isfinite(pts_base).all(axis=1)
        pts_base = pts_base[finite]
        pts_base = pts_base[pts_base[:, 2] >= -0.01]
        if len(pts_base) < 30:
            if diag_out is not None:
                diag_out.update({"reason": "too_few_above_table_pts", "pts": int(len(pts_base))})
            return []

        # 3D MAD outlier rejection in initial radial/lateral frame to suppress silhouette flying pixels
        init_med_xy = np.median(pts_base[:, :2], axis=0)
        init_norm = float(np.hypot(init_med_xy[0], init_med_xy[1]))
        if init_norm >= 1e-4:
            u_rad0 = init_med_xy / init_norm
            u_lat0 = np.array([-u_rad0[1], u_rad0[0]], dtype=np.float64)
            rad_all = pts_base[:, :2] @ u_rad0
            lat_all = pts_base[:, :2] @ u_lat0
            rad_med = float(np.median(rad_all))
            lat_med = float(np.median(lat_all))
            mad_rad = float(np.median(np.abs(rad_all - rad_med)))
            mad_lat = float(np.median(np.abs(lat_all - lat_med)))
            rad_tol = max(0.055, 3.0 * 1.4826 * mad_rad)
            lat_tol = max(0.055, 3.0 * 1.4826 * mad_lat)
            inliers = (np.abs(rad_all - rad_med) <= rad_tol) & (np.abs(lat_all - lat_med) <= lat_tol)
            if int(np.count_nonzero(inliers)) >= 30:
                pts_base = pts_base[inliers]

        z_vals = pts_base[:, 2]
        z_lo = max(0.0, float(np.percentile(z_vals, 5)))
        z_hi = float(np.percentile(z_vals, 95))
        cup_height = z_hi - z_lo
        if cup_height < 0.055:
            if diag_out is not None:
                diag_out.update({"reason": "cup_too_short", "cup_height_m": round(cup_height, 4)})
            # Flat or lying on its side -> let primary OBB / GraspNet / AnyGrasp handle it
            return []

        mid_pts = pts_base[(pts_base[:, 2] >= z_lo + 0.25 * cup_height) & (pts_base[:, 2] <= z_lo + 0.78 * cup_height)]
        if len(mid_pts) < 20:
            mid_pts = pts_base

        med_xy = np.median(mid_pts[:, :2], axis=0)
        med_norm = float(np.hypot(med_xy[0], med_xy[1]))
        if med_norm < 1e-4:
            if diag_out is not None:
                diag_out.update({"reason": "degenerate_radial_dir"})
            return []
        u_rad = med_xy / med_norm
        u_lat = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)
        rad_proj = mid_pts[:, :2] @ u_rad
        lat_proj = mid_pts[:, :2] @ u_lat
        lat_lo = float(np.percentile(lat_proj, 5))
        lat_hi = float(np.percentile(lat_proj, 95))
        mid_width = lat_hi - lat_lo
        if mid_width > 0.092:
            if diag_out is not None:
                diag_out.update({"reason": "cup_too_wide", "mid_width_m": round(mid_width, 4)})
            return []

        est_radius = float(np.clip(0.5 * mid_width, 0.022, 0.044))
        lat_center = 0.5 * (lat_lo + lat_hi)
        center_strip = rad_proj[np.abs(lat_proj - lat_center) <= max(0.012, 0.40 * est_radius)]
        if len(center_strip) >= 12:
            r_front = float(np.percentile(center_strip, 15))
        else:
            r_front = float(np.percentile(rad_proj, 10))
        r_center = r_front + est_radius + float(radial_bias_m)
        center_xy = r_center * u_rad + lat_center * u_lat
        cx, cy = float(center_xy[0]), float(center_xy[1])
        cz = max(max(0.042, min_grasp_z), z_lo + 0.52 * cup_height)
        yaw = math.atan2(cy, cx)
        pre_off = 0.090
        ret_off = 0.100

        canonical_pitch = 0.50  # 28.6 deg unified preferred pitch across table positions
        for pitch in (canonical_pitch, 0.44, 0.56, 0.38, 0.64, 0.76):
            ax = math.cos(yaw) * math.cos(pitch)
            ay = math.sin(yaw) * math.cos(pitch)
            az = -math.sin(pitch)
            tx = cx - float(sensor_pad_offset_m) * ax
            ty = cy - float(sensor_pad_offset_m) * ay
            tz = cz - float(sensor_pad_offset_m) * az
            pre = (round(tx - pre_off * ax, 4), round(ty - pre_off * ay, 4), round(tz - pre_off * az, 4))
            grp = (round(tx, 4), round(ty, 4), round(tz, 4))
            ret = (round(tx, 4), round(ty, 4), round(min(0.50, tz + ret_off), 4))
            if not all(
                0.08 <= p[0] <= 0.65 and -0.42 <= p[1] <= 0.42 and min_grasp_z <= p[2] <= 0.52
                for p in (pre, grp, ret)
            ):
                continue
            if math.hypot(grp[0], grp[1]) > 0.62:
                continue
            quat = _pitch_quat_wxyz(pitch, yaw)
            score = round(0.98 - 0.14 * abs(pitch - canonical_pitch) + 0.05 * clear_bonus, 4)
            candidates.append(
                GraspCandidate(
                    grasp_id=f"sidecup_{uuid.uuid4().hex[:6]}",
                    pregrasp_pos_m=pre,
                    grasp_pos_m=grp,
                    retreat_pos_m=ret,
                    quat_wxyz=quat,
                    width_m=round(float(np.clip(mid_width, 0.025, 0.087)), 4),
                    score=score,
                    recommended_force_tier=obj.fragility_hint,
                    planner_layer="sidecup",
                )
            )
        if not candidates and diag_out is not None:
            diag_out.update({
                "reason": "workspace_bounds",
                "center_xy": [round(cx, 4), round(cy, 4)],
                "r_xy_m": round(math.hypot(cx, cy), 4),
                "mid_width_m": round(mid_width, 4),
                "cup_height_m": round(cup_height, 4),
            })
        return candidates

    if allow_synthetic_fallback:
        cx, cy, cz = obj.position_base_m
        sx, sy, sz = obj.size_3d_m
        if sz < 0.70 * min(sx, sy):
            return []
        r_xy = max(1e-4, math.hypot(cx, cy))
        ux, uy = cx / r_xy, cy / r_xy
        cup_center = (cx + 0.012 * ux, cy + 0.012 * uy, max(min_grasp_z + 0.015, cz + 0.01))
        yaw = math.atan2(uy, ux)
        canonical_pitch = 0.50
        for pitch in (canonical_pitch, 0.44, 0.56, 0.68):
            quat = _pitch_quat_wxyz(pitch, yaw)
            pre = (
                round(cup_center[0] - 0.08 * math.cos(pitch) * ux, 4),
                round(cup_center[1] - 0.08 * math.cos(pitch) * uy, 4),
                round(cup_center[2] + 0.08 * math.sin(pitch), 4),
            )
            grp = (round(cup_center[0], 4), round(cup_center[1], 4), round(cup_center[2], 4))
            ret = (round(cup_center[0], 4), round(cup_center[1], 4), round(min(0.45, cup_center[2] + 0.11), 4))
            score = round(0.94 - 0.14 * abs(pitch - canonical_pitch) + 0.05 * clear_bonus, 4)
            candidates.append(
                GraspCandidate(
                    grasp_id=f"sidecup_{uuid.uuid4().hex[:6]}",
                    pregrasp_pos_m=pre,
                    grasp_pos_m=grp,
                    retreat_pos_m=ret,
                    quat_wxyz=quat,
                    width_m=round(min(0.085, max(0.045, min(sx, sy) * 0.95)), 4),
                    score=score,
                    recommended_force_tier=obj.fragility_hint,
                    planner_layer="sidecup",
                )
            )
    return candidates


# ── Engine 2: GraspNet-baseline CUDA 6-DoF Estimator ──────────────────────────

_GRASPNET_LOCK = threading.RLock()
_GRASPNET_NET: Any = None
_GRASPNET_LAST_USED: float = 0.0


def _resolve_graspnet_paths() -> tuple[Path, Path]:
    sdk_root = Path(
        os.environ.get("REBOT_GRASPNET_ROOT", "/home/tony/wey/rebot_developer/rebot_grasp/sdk/graspnet-baseline")
    ).expanduser()
    ckpt = Path(
        os.environ.get(
            "REBOT_GRASPNET_CKPT",
            "/home/tony/wey/rebot_developer/rebot_grasp/sdk/graspnet-baseline/checkpoints/checkpoint-rs.tar",
        )
    ).expanduser()
    return sdk_root, ckpt


def _ensure_graspnet_loaded() -> Any:
    global _GRASPNET_NET
    with _GRASPNET_LOCK:
        if _GRASPNET_NET is not None:
            return _GRASPNET_NET
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise AlgorithmUnavailableError("GraspNet 需要 CUDA GPU（当前 torch.cuda.is_available()=False）")
        sdk_root, ckpt = _resolve_graspnet_paths()
        if not sdk_root.exists():
            raise AlgorithmUnavailableError(f"缺少 GraspNet SDK 目录: {sdk_root}")
        if not ckpt.is_file():
            raise AlgorithmUnavailableError(f"缺少 GraspNet 权重文件: {ckpt}")

        for sub in ("models", "dataset", "utils", "pointnet2", "graspnetAPI"):
            p = str(sdk_root / sub)
            if p not in sys.path:
                sys.path.insert(0, p)
        if str(sdk_root) not in sys.path:
            sys.path.insert(0, str(sdk_root))

        try:
            from graspnet import GraspNet  # noqa: PLC0415
        except Exception as exc:
            raise AlgorithmUnavailableError(f"GraspNet 模块加载失败: {exc}") from exc

        net = GraspNet(
            input_feature_dim=0,
            num_view=300,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        device = torch.device("cuda:0")
        net.to(device)
        checkpoint = torch.load(str(ckpt), map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()
        _GRASPNET_NET = net
        global _GRASPNET_LAST_USED
        _GRASPNET_LAST_USED = time.monotonic()
        return _GRASPNET_NET


def estimate_graspnet_grasps(
    obj: DetectedObject,
    *,
    depth_m: np.ndarray | None,
    seg_mask: np.ndarray | None,
    meta: CameraFrameMeta | None,
    min_grasp_z: float = 0.02,
    color_rgb: np.ndarray | None = None,
    vis_out: dict[str, Any] | None = None,
    v13_pad_offset_m: float = 0.0,
) -> list[GraspCandidate]:
    """Estimate 6-DoF collision-checked parallel-jaw grasps via GraspNet-baseline."""
    global _GRASPNET_LAST_USED
    _GRASPNET_LAST_USED = time.monotonic()
    if depth_m is None or meta is None:
        raise AlgorithmUnavailableError("GraspNet 需要真实深度图与相机内参（请确认 wrist_rgbd 在线且非 mock 模式）")
    net = _ensure_graspnet_loaded()

    import torch  # noqa: PLC0415
    from collision_detector import ModelFreeCollisionDetector  # noqa: PLC0415
    from graspnet import pred_decode  # noqa: PLC0415
    from graspnetAPI import GraspGroup  # noqa: PLC0415

    pts, us, vs = _build_camera_pointcloud(depth_m, meta, min_depth_m=0.05, max_depth_m=1.0, max_points=60000)
    if len(pts) < 128:
        raise AlgorithmUnavailableError("GraspNet 有效深度点云过少（<128 点），请检查相机与桌面光照")

    num_point = 20000
    if len(pts) >= num_point:
        idxs = np.random.default_rng(0).choice(len(pts), num_point, replace=False)
    else:
        rng = np.random.default_rng(0)
        extra = rng.choice(len(pts), num_point - len(pts), replace=True)
        idxs = np.concatenate([np.arange(len(pts)), extra], axis=0)

    sampled = pts[idxs].astype(np.float32)
    with _GRASPNET_LOCK:
        end_points = {"point_clouds": torch.from_numpy(sampled[np.newaxis]).cuda(non_blocking=True)}
        with torch.no_grad():
            end_points = net(end_points)
            grasp_preds = pred_decode(end_points)
        gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())

    if len(gg) > 0:
        col_det = ModelFreeCollisionDetector(pts, voxel_size=0.01)
        col_mask = col_det.detect(gg, approach_dist=0.05, collision_thresh=0.01)
        gg = gg[~col_mask]

    if len(gg) == 0:
        return []

    # Filter ALL collision-free candidates by target bbox + jaw width BEFORE NMS/truncation (rebot_grasp parity)
    h, w = depth_m.shape[:2]
    bx1, by1, bx2, by2 = _expanded_bbox_uv(obj.bbox_xyxy, (h, w), expand_ratio=1.35, margin_px=12)
    trans_all = np.asarray(gg.translations, dtype=np.float64)
    z_all = trans_all[:, 2]
    valid_proj = z_all > 0.03
    u_all = np.where(valid_proj, trans_all[:, 0] * float(meta.fx) / np.maximum(z_all, 1e-6) + float(meta.cx), -1.0)
    v_all = np.where(valid_proj, trans_all[:, 1] * float(meta.fy) / np.maximum(z_all, 1e-6) + float(meta.cy), -1.0)
    widths_all = np.asarray(gg.widths, dtype=np.float64)
    bbox_keep = valid_proj & (u_all >= bx1) & (u_all <= bx2) & (v_all >= by1) & (v_all <= by2) & (widths_all > 0.005) & (widths_all <= 0.09)
    if seg_mask is not None and seg_mask.shape[:2] == (h, w) and int(np.count_nonzero(seg_mask)) >= 20:
        tgt_mask = _target_pixel_mask(obj, seg_mask, (h, w), dilate_px=12)
        ui = np.clip(np.rint(u_all).astype(np.int32), 0, max(0, w - 1))
        vi = np.clip(np.rint(v_all).astype(np.int32), 0, max(0, h - 1))
        mask_keep = bbox_keep & tgt_mask[vi, ui]
        if int(np.count_nonzero(mask_keep)) >= 3:
            bbox_keep = mask_keep
    gg = gg[bbox_keep]
    if len(gg) == 0:
        return []

    try:
        gg = gg.nms()
    except Exception:
        pass
    sorted_gg = gg.sort_by_score()
    if sorted_gg is not None:
        gg = sorted_gg

    T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)

    candidates: list[GraspCandidate] = []
    cand_id_to_gg_idx: dict[str, int] = {}
    for gg_idx, g in enumerate(gg[:40]):
        trans = np.asarray(g.translation, dtype=np.float64)
        width_m = float(g.width)
        g_rot = np.asarray(g.rotation_matrix, dtype=np.float64)
        tcp_rot_cam = graspnet_rotation_to_rebot_tcp_rotation(g_rot)
        tip_cam = trans + float(getattr(g, "depth", 0.02)) * g_rot[:, 0]
        tip_base = (T_cam2base[:3, :3] @ tip_cam + T_cam2base[:3, 3]).tolist()
        pre, grp, ret, quat, R_base = _camera_to_base_grasp_triplet(
            trans,
            tcp_rot_cam,
            T_cam2base,
            pregrasp_offset_m=0.080,
            insertion_depth_m=max(0.004, float(getattr(g, "depth", 0.020)) - max(0.0, float(v13_pad_offset_m))),
            retreat_dz_m=0.100,
            min_grasp_z=min_grasp_z,
        )
        if not _passes_base_safety(
            pre,
            grp,
            R_base,
            width_m,
            min_grasp_z=min_grasp_z,
            retreat=ret,
            tip=(float(tip_base[0]), float(tip_base[1]), float(tip_base[2])),
            max_width_m=0.09,
            max_tilt_deg=52.0,
        ):
            continue
        gid = f"gnet_{uuid.uuid4().hex[:6]}"
        if gg_idx < 16:
            cand_id_to_gg_idx[gid] = gg_idx
        candidates.append(
            GraspCandidate(
                grasp_id=gid,
                pregrasp_pos_m=pre,
                grasp_pos_m=grp,
                retreat_pos_m=ret,
                quat_wxyz=quat,
                width_m=round(width_m, 4),
                score=round(float(g.score), 4),
                recommended_force_tier=obj.fragility_hint,
                planner_layer="graspnet",
            )
        )
        if len(candidates) >= 24:
            break

    if vis_out is not None:
        vis_out.clear()
        vis_out.update(
            _capture_vis_snapshot(
                algorithm="graspnet",
                target_label=obj.label,
                pts_cam=pts,
                us=us,
                vs=vs,
                color_rgb=color_rgb,
                gg=gg,
                T_cam2base=T_cam2base,
                cand_id_to_gg_idx=cand_id_to_gg_idx,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


# ── Engine 3: AnyGrasp SDK 6-DoF Estimator ───────────────────────────────────

_ANYGRASP_LOCK = threading.RLock()
_ANYGRASP_DET: Any = None
_ANYGRASP_LAST_USED: float = 0.0


def _resolve_anygrasp_paths() -> tuple[Path, Path]:
    assets_root = Path(os.environ.get("REBOT_ASSETS_ROOT", "/home/tony/wey/rebot_assets")).expanduser()
    sdk_root = assets_root / "models" / "vision" / "anygrasp_sdk"
    if not sdk_root.exists():
        sdk_root = Path("/home/tony/wey/rebot_developer/rebot_grasp/sdk/anygrasp_sdk")
    det_dir = sdk_root if sdk_root.name == "grasp_detection" else sdk_root / "grasp_detection"
    ckpt = det_dir / "log" / "checkpoint_detection.tar"
    return det_dir.resolve(), ckpt.resolve()


def _parse_license_passed(lic_result: Any) -> bool:
    if isinstance(lic_result, bool):
        return lic_result
    if isinstance(lic_result, (tuple, list)) and len(lic_result) > 0:
        return bool(lic_result[0])
    if lic_result is not None and hasattr(lic_result, "__bool__"):
        return bool(lic_result)
    return True


def _safe_get_feature_id(gsnet_mod: Any) -> str:
    getter = getattr(gsnet_mod, "get_feature_id", None)
    if not callable(getter):
        return "unknown"
    try:
        return str(getter()).strip() or "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def _ensure_anygrasp_loaded() -> Any:
    global _ANYGRASP_DET
    with _ANYGRASP_LOCK:
        if _ANYGRASP_DET is not None:
            return _ANYGRASP_DET
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise AlgorithmUnavailableError("AnyGrasp 需要 CUDA GPU（当前 torch.cuda.is_available()=False）")
        det_dir, ckpt = _resolve_anygrasp_paths()
        if not (det_dir / "gsnet.so").is_file():
            raise AlgorithmUnavailableError(f"缺少 AnyGrasp gsnet.so: {det_dir / 'gsnet.so'}")
        if not ckpt.is_file():
            raise AlgorithmUnavailableError(f"缺少 AnyGrasp 权重: {ckpt}")
        if not (det_dir / "license").exists():
            raise AlgorithmUnavailableError(f"缺少 AnyGrasp License 目录: {det_dir / 'license'}")

        # Avoid MinkowskiEngine OpenMP thread oversubscription warning alongside 200 Hz RT daemon
        os.environ.setdefault("OMP_NUM_THREADS", "8")
        try:
            import MinkowskiEngine  # noqa: F401, PLC0415
        except Exception as exc:
            raise AlgorithmUnavailableError(
                f"AnyGrasp 初始化失败 (MinkowskiEngine 加载异常): {exc}；"
                "若提示 CXXABI_1.3.15，请运行 `.envs/hub/bin/python scripts/repair_anygrasp_abi.py`"
            ) from exc

        det_str = str(det_dir)
        if det_str in sys.path:
            sys.path.remove(det_str)
        sys.path.insert(0, det_str)
        try:
            import gsnet  # noqa: PLC0415
        except Exception as exc:
            raise AlgorithmUnavailableError(f"AnyGrasp gsnet 模块加载失败: {exc}") from exc

        lic_checker = getattr(gsnet, "check_license", None)
        if callable(lic_checker):
            try:
                lic_ok = _parse_license_passed(lic_checker(str(det_dir / "license")))
            except Exception as exc:
                fid = _safe_get_feature_id(gsnet)
                raise AlgorithmUnavailableError(
                    f"AnyGrasp License 校验异常 (Feature ID={fid}): {exc}"
                ) from exc
            if not lic_ok:
                fid = _safe_get_feature_id(gsnet)
                raise AlgorithmUnavailableError(
                    f"AnyGrasp License 校验未通过 (Feature ID={fid})，请检查本机 Docker 网卡 MAC (docker0/br-9e1b3ed78e20) 或 {det_dir / 'license'}"
                )

        det_cfg = Namespace(
            checkpoint_path=str(ckpt),
            max_gripper_width=0.09,
            gripper_height=0.03,
        )
        create_detector = getattr(gsnet, "create_detector")
        det: Any = None
        create_exc: Exception | None = None
        try:
            det = create_detector(det_cfg)
        except Exception as exc:
            create_exc = exc

        if det is None:
            prev_cwd = os.getcwd()
            try:
                # Fallback: ensure relative license/licenseCfg.json lookup finds anygrasp_sdk/grasp_detection/license
                os.chdir(det_str)
                det = create_detector(det_cfg)
                create_exc = None
            except Exception as exc:
                create_exc = exc
            finally:
                try:
                    os.chdir(prev_cwd)
                except Exception:
                    pass

        if create_exc is not None and det is None:
            raise AlgorithmUnavailableError(f"AnyGrasp 初始化失败: {create_exc}") from create_exc

        if det is None:
            fid = _safe_get_feature_id(gsnet)
            raise AlgorithmUnavailableError(
                f"AnyGrasp create_detector() 返回 None (Feature ID={fid})，请检查本机 License、Docker 网卡 MAC 与权重 {ckpt}"
            )
        _ANYGRASP_DET = det
        global _ANYGRASP_LAST_USED
        _ANYGRASP_LAST_USED = time.monotonic()
        return _ANYGRASP_DET


def unload_deep_grasp_models(*, targets: tuple[str, ...] = ("graspnet", "anygrasp")) -> dict[str, bool]:
    """Unload cached GraspNet / AnyGrasp GPU models and release CUDA cache."""
    import gc  # noqa: PLC0415

    global _GRASPNET_NET, _GRASPNET_LAST_USED, _ANYGRASP_DET, _ANYGRASP_LAST_USED
    want = {str(t).strip().lower() for t in targets}
    unloaded = {"graspnet": False, "anygrasp": False}
    if "graspnet" in want:
        with _GRASPNET_LOCK:
            if _GRASPNET_NET is not None:
                _GRASPNET_NET = None
                _GRASPNET_LAST_USED = 0.0
                unloaded["graspnet"] = True
    if "anygrasp" in want:
        with _ANYGRASP_LOCK:
            if _ANYGRASP_DET is not None:
                _ANYGRASP_DET = None
                _ANYGRASP_LAST_USED = 0.0
                unloaded["anygrasp"] = True
    if any(unloaded.values()):
        gc.collect()
        if "torch" in sys.modules:
            try:
                tmod = sys.modules["torch"]
                if hasattr(tmod, "cuda") and tmod.cuda.is_available():
                    tmod.cuda.empty_cache()
            except Exception:
                pass
    return unloaded


def deep_grasp_models_status() -> dict[str, Any]:
    now_m = time.monotonic()
    with _GRASPNET_LOCK:
        gn_loaded = _GRASPNET_NET is not None
        gn_idle = round(max(0.0, now_m - _GRASPNET_LAST_USED), 1) if (gn_loaded and _GRASPNET_LAST_USED > 0.0) else (0.0 if gn_loaded else None)
    with _ANYGRASP_LOCK:
        ag_loaded = _ANYGRASP_DET is not None
        ag_idle = round(max(0.0, now_m - _ANYGRASP_LAST_USED), 1) if (ag_loaded and _ANYGRASP_LAST_USED > 0.0) else (0.0 if ag_loaded else None)
    return {
        "graspnet": {"loaded": gn_loaded, "idle_s": gn_idle},
        "anygrasp": {"loaded": ag_loaded, "idle_s": ag_idle},
    }


def estimate_anygrasp_grasps(
    obj: DetectedObject,
    *,
    depth_m: np.ndarray | None,
    seg_mask: np.ndarray | None,
    meta: CameraFrameMeta | None,
    min_grasp_z: float = 0.02,
    color_rgb: np.ndarray | None = None,
    vis_out: dict[str, Any] | None = None,
    v13_pad_offset_m: float = 0.0,
) -> list[GraspCandidate]:
    """Estimate collision-free 6-DoF grasps using AnyGrasp SDK + segmentation region steering."""
    global _ANYGRASP_LAST_USED
    _ANYGRASP_LAST_USED = time.monotonic()
    if depth_m is None or meta is None:
        raise AlgorithmUnavailableError("AnyGrasp 需要真实深度图与相机内参（请确认 wrist_rgbd 在线且非 mock 模式）")
    det = _ensure_anygrasp_loaded()

    pts, us, vs = _build_camera_pointcloud(depth_m, meta, min_depth_m=0.05, max_depth_m=1.0, max_points=100000)
    if len(pts) < 300:
        raise AlgorithmUnavailableError("AnyGrasp 有效深度点云过少（<300 点），请调整相机视野")

    ws_mask = (
        (pts[:, 0] >= -0.32)
        & (pts[:, 0] <= 0.32)
        & (pts[:, 1] >= -0.32)
        & (pts[:, 1] <= 0.32)
        & (pts[:, 2] >= 0.05)
        & (pts[:, 2] <= 1.00)
    )
    h, w = depth_m.shape[:2]
    tgt_px = _target_pixel_mask(obj, seg_mask, (h, w), dilate_px=10)
    region = ws_mask & tgt_px[vs, us]
    if int(np.count_nonzero(region)) < 150:
        bx1, by1, bx2, by2 = _expanded_bbox_uv(obj.bbox_xyxy, (h, w), expand_ratio=1.35, margin_px=12)
        bbox_px = (us >= bx1) & (us <= bx2) & (vs >= by1) & (vs <= by2)
        region = ws_mask & bbox_px
    used_full_ws_fallback = False
    if int(np.count_nonzero(region)) < 120:
        region = ws_mask
        used_full_ws_fallback = True
    if int(np.count_nonzero(region)) < 120:
        raise AlgorithmUnavailableError("目标区域点云稀疏（<120 点），无法执行 AnyGrasp 区域引导")

    T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
    # Transform world vertical downward [0,0,-1] into camera frame for slanted wrist-camera steering
    approach_cam = (T_cam2base[:3, :3].T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
    an = float(np.linalg.norm(approach_cam))
    approach = (approach_cam / an) if an > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    with _ANYGRASP_LOCK:
        gg = det.get_grasp(
            pts.astype(np.float32),
            {
                "dense_grasp": False,
                "collision_detection": True,
                "region_steering": np.asarray(region, dtype=bool),
                "approach_steering": approach,
                "approach_thresh": float(np.deg2rad(45.0)),
            },
        )

    if gg is None or len(gg) == 0:
        return []
    if used_full_ws_fallback:
        bx1, by1, bx2, by2 = _expanded_bbox_uv(obj.bbox_xyxy, (h, w), expand_ratio=1.35, margin_px=12)
        trans_all = np.asarray(gg.translations, dtype=np.float64)
        z_all = trans_all[:, 2]
        valid_proj = z_all > 0.03
        u_all = np.where(valid_proj, trans_all[:, 0] * float(meta.fx) / np.maximum(z_all, 1e-6) + float(meta.cx), -1.0)
        v_all = np.where(valid_proj, trans_all[:, 1] * float(meta.fy) / np.maximum(z_all, 1e-6) + float(meta.cy), -1.0)
        bbox_keep = valid_proj & (u_all >= bx1) & (u_all <= bx2) & (v_all >= by1) & (v_all <= by2)
        if not np.any(bbox_keep):
            return []
        gg = gg[bbox_keep]
    try:
        gg = gg.nms()
    except Exception:
        pass
    sorted_gg = gg.sort_by_score()
    if sorted_gg is not None:
        gg = sorted_gg

    candidates: list[GraspCandidate] = []
    cand_id_to_gg_idx: dict[str, int] = {}
    for gg_idx, g in enumerate(gg[:40]):
        score_val = float(g.score)
        if score_val <= 0.0:
            continue
        width_m = float(g.width)
        if not (0.005 < width_m <= 0.087):
            continue
        trans = np.asarray(g.translation, dtype=np.float64)
        g_rot = np.asarray(g.rotation_matrix, dtype=np.float64)
        tcp_rot_cam = graspnet_rotation_to_rebot_tcp_rotation(g_rot)
        tip_cam = trans + float(getattr(g, "depth", 0.02)) * g_rot[:, 0]
        tip_base = (T_cam2base[:3, :3] @ tip_cam + T_cam2base[:3, 3]).tolist()
        pre, grp, ret, quat, R_base = _camera_to_base_grasp_triplet(
            trans,
            tcp_rot_cam,
            T_cam2base,
            pregrasp_offset_m=0.080,
            insertion_depth_m=max(0.004, float(getattr(g, "depth", 0.020)) - max(0.0, float(v13_pad_offset_m))),
            retreat_dz_m=0.100,
            min_grasp_z=min_grasp_z,
        )
        if not _passes_base_safety(
            pre,
            grp,
            R_base,
            width_m,
            min_grasp_z=min_grasp_z,
            retreat=ret,
            tip=(float(tip_base[0]), float(tip_base[1]), float(tip_base[2])),
            max_width_m=0.087,
            max_tilt_deg=55.0,
        ):
            continue
        gid = f"ag_{uuid.uuid4().hex[:6]}"
        if gg_idx < 16:
            cand_id_to_gg_idx[gid] = gg_idx
        candidates.append(
            GraspCandidate(
                grasp_id=gid,
                pregrasp_pos_m=pre,
                grasp_pos_m=grp,
                retreat_pos_m=ret,
                quat_wxyz=quat,
                width_m=round(width_m, 4),
                score=round(float(g.score), 4),
                recommended_force_tier=obj.fragility_hint,
                planner_layer="anygrasp",
            )
        )
        if len(candidates) >= 30:
            break

    if vis_out is not None:
        vis_out.clear()
        vis_out.update(
            _capture_vis_snapshot(
                algorithm="anygrasp",
                target_label=obj.label,
                pts_cam=pts,
                us=us,
                vs=vs,
                color_rgb=color_rgb,
                gg=gg,
                T_cam2base=T_cam2base,
                cand_id_to_gg_idx=cand_id_to_gg_idx,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates
