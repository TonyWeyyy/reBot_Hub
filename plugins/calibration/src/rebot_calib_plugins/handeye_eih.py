"""Eye-in-Hand (EIH) and Eye-to-Hand (ETH) AX=XB hand-eye solvers, 6-dim quality evaluation, overlay & shared storage."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from rebot_contracts import CameraFrameMeta, get_assets_root

HandEyeMode = Literal["eye_in_hand", "eye_to_hand"]
HandEyeGrade = Literal["EXCELLENT", "GOOD", "ACCEPTABLE", "FAIL"]

_GRADE_LABELS: dict[str, str] = {
    "EXCELLENT": "优秀 (可用于精密抓取与视觉伺服)",
    "GOOD": "良好 (可用于常规抓取与手掌追踪)",
    "ACCEPTABLE": "合格 (可用于粗定位，建议补充非共面视角或剔除离群样本)",
    "FAIL": "不合格 (误差过大或采样异常，已保护原有共享标定不被覆盖)",
}


def get_shared_handeye_dir(save_dir: str | Path | None = None) -> Path:
    """Return the canonical shared hand-eye calibration root directory."""
    if save_dir is not None:
        return Path(save_dir)
    return get_assets_root() / "calibrations" / "handeye"


def _rot_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _quat_wxyz_to_rot(q: tuple[float, float, float, float] | list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q[:4]]
    n = float(np.sqrt(w * w + x * x + y * y + z * z))
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    return R_ortho


def _rot_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    rel = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    cos_theta = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def _make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _project_so3(R)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def _invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def _average_rotations_svd(rot_list: list[np.ndarray]) -> np.ndarray:
    if not rot_list:
        return np.eye(3, dtype=np.float64)
    acc = np.zeros((3, 3), dtype=np.float64)
    for R in rot_list:
        acc += np.asarray(R, dtype=np.float64).reshape(3, 3)
    return _project_so3(acc)


def detect_aruco_marker_pose(
    rgb: np.ndarray,
    depth_m: np.ndarray | None,
    meta: CameraFrameMeta,
    *,
    marker_size_m: float = 0.05,
    dict_name: str = "DICT_4X4_50",
    intrinsics: dict | None = None,
    marker_id: int | None = None,
) -> dict[str, Any] | None:
    """Detect the most prominent ArUco calibration marker in RGB (+ optional metric depth refinement)."""
    if not hasattr(cv2, "aruco"):
        return None
    aruco = cv2.aruco
    dict_id = getattr(aruco, dict_name, getattr(aruco, "DICT_4X4_50", 0))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    aruco_dict = aruco.getPredefinedDictionary(dict_id)
    if hasattr(aruco, "ArucoDetector") and hasattr(aruco, "DetectorParameters"):
        detector = aruco.ArucoDetector(aruco_dict, aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
    else:  # pragma: no cover - legacy OpenCV fallback
        params = aruco.DetectorParameters_create()
        corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None or len(ids) == 0:
        return None

    # Pick largest detected marker by image polygon area
    best_i = 0
    best_area = -1.0
    for i, c in enumerate(corners):
        if marker_id is not None and int(ids[i][0]) != marker_id:
            continue
        area = float(cv2.contourArea(c.reshape(4, 2).astype(np.float32)))
        if area > best_area:
            best_area = area
            best_i = i

    if best_area <= 0:
        return None
    img_pts = corners[best_i].reshape(4, 2).astype(np.float64)
    marker_id = int(ids[best_i][0])
    half = float(marker_size_m) * 0.5
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    K = np.array(
        [
            [float(meta.fx), 0.0, float(meta.cx)],
            [0.0, float(meta.fy), float(meta.cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    if intrinsics:
        K = np.array(intrinsics["camera_matrix"], dtype=np.float64)
        dist = np.array(intrinsics["dist_coeffs"], dtype=np.float64)
    pnp_flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=pnp_flag)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3).astype(np.float64)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t)) and t[2] > 0.02):
        return None

    # Reprojection pixel error
    reproj_err_px = 0.0
    try:
        proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        reproj_err_px = float(np.sqrt(np.mean(np.sum((proj_pts.reshape(4, 2) - img_pts) ** 2, axis=1))))
    except Exception:
        reproj_err_px = 0.0

    # ROI sharpness (Laplacian variance) & image area coverage
    h, w = gray.shape[:2]
    x_min = max(0, int(math.floor(float(np.min(img_pts[:, 0])))) - 6)
    x_max = min(w, int(math.ceil(float(np.max(img_pts[:, 0])))) + 6)
    y_min = max(0, int(math.floor(float(np.min(img_pts[:, 1])))) - 6)
    y_max = min(h, int(math.ceil(float(np.max(img_pts[:, 1])))) + 6)
    roi = gray[y_min:y_max, x_min:x_max]
    sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size >= 16 else 0.0
    area_ratio = float(best_area / max(1.0, float(w * h)))

    depth_refined = False
    if depth_m is not None and depth_m.shape[:2] == gray.shape[:2]:
        cu = int(round(float(np.mean(img_pts[:, 0]))))
        cv_y = int(round(float(np.mean(img_pts[:, 1]))))
        patch = depth_m[max(0, cv_y - 3) : min(h, cv_y + 4), max(0, cu - 3) : min(w, cu + 4)]
        valid = patch[
            np.isfinite(patch)
            & (patch >= float(meta.depth_valid_min_m))
            & (patch <= float(meta.depth_valid_max_m))
        ]
        if valid.size >= 3:
            z_med = float(np.median(valid))
            if z_med > 0.04 and t[2] > 1e-4:
                scale = z_med / float(t[2])
                if 0.4 <= scale <= 2.5:
                    t = t * scale
                    depth_refined = True

    quat_wxyz = _rot_to_quat_wxyz(R)
    return {
        "detected": True,
        "marker_id": marker_id,
        "marker_size_m": float(marker_size_m),
        "dict_name": dict_name,
        "marker_cam_xyz": [round(float(v), 5) for v in t.tolist()],
        "marker_cam_quat_wxyz": [round(float(v), 5) for v in quat_wxyz],
        "corner_px": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in img_pts.tolist()],
        "depth_refined": depth_refined,
        "sharpness": round(sharpness, 1),
        "area_ratio": round(area_ratio, 5),
        "reproj_err_px": round(reproj_err_px, 2),
        "intrinsics": intrinsics,
        "rvec": [float(v) for v in rvec.reshape(3).tolist()],
        "tvec": [float(v) for v in t.reshape(3).tolist()],
    }


def draw_aruco_calibration_overlay(
    bgr: np.ndarray,
    det: dict[str, Any] | None,
    meta: CameraFrameMeta | None,
    *,
    mode: str = "eye_in_hand",
    cam_id: str = "wrist_rgbd",
    sample_count: int = 0,
    valid_count: int = 0,
    workflow_mode: str = "manual",
    auto_progress: dict[str, Any] | None = None,
    marker_size_m: float = 0.05,
    dict_name: str = "DICT_4X4_50",
) -> np.ndarray:
    """Draw real-time ArUco border, corners, 3D XYZ axes, distance/sharpness tag & HUD on a BGR frame."""
    out = np.ascontiguousarray(bgr.copy())
    h, w = out.shape[:2]

    # Subtle framing guide brackets in center region
    guide_col = (56, 232, 110) if (det and det.get("detected")) else (110, 130, 165)
    gx0, gy0, gx1, gy1 = int(w * 0.16), int(h * 0.14), int(w * 0.84), int(h * 0.86)
    blen = 18
    for (px, py, dx, dy) in (
        (gx0, gy0, 1, 1),
        (gx1, gy0, -1, 1),
        (gx0, gy1, 1, -1),
        (gx1, gy1, -1, -1),
    ):
        cv2.line(out, (px, py), (px + dx * blen, py), guide_col, 1, cv2.LINE_AA)
        cv2.line(out, (px, py), (px, py + dy * blen), guide_col, 1, cv2.LINE_AA)

    if det and det.get("detected"):
        corners = np.asarray(det.get("corner_px") or [], dtype=np.float32)
        if corners.shape == (4, 2):
            pts_i = np.round(corners).astype(np.int32)
            # Soft green fill + crisp border
            fill_layer = out.copy()
            cv2.fillPoly(fill_layer, [pts_i], (48, 220, 96))
            cv2.addWeighted(fill_layer, 0.12, out, 0.88, 0, out)
            cv2.polylines(out, [pts_i], True, (56, 255, 112), 2, cv2.LINE_AA)
            for idx, (cx_p, cy_p) in enumerate(pts_i):
                cv2.circle(out, (int(cx_p), int(cy_p)), 4, (0, 215, 255) if idx == 0 else (70, 255, 130), -1, cv2.LINE_AA)

        # Draw 3D coordinate axes (X=red, Y=green, Z=blue in BGR)
        if meta is not None and det.get("rvec") is not None and det.get("tvec") is not None:
            K = np.array(
                [
                    [float(meta.fx), 0.0, float(meta.cx)],
                    [0.0, float(meta.fy), float(meta.cy)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            dist = np.zeros((4, 1), dtype=np.float64)
            if det.get("intrinsics"):
                K = np.asarray(det["intrinsics"]["camera_matrix"])
                dist = np.asarray(det["intrinsics"]["dist_coeffs"])
            rvec = np.asarray(det["rvec"], dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(det["tvec"], dtype=np.float64).reshape(3, 1)
            axis_len = max(0.025, float(det.get("marker_size_m") or marker_size_m) * 0.85)
            try:
                cv2.drawFrameAxes(out, K, dist, rvec, tvec, axis_len, 2)
            except Exception:
                pass

        # Marker telemetry pill beside marker
        xyz = det.get("marker_cam_xyz") or [0.0, 0.0, 0.0]
        mid = det.get("marker_id", 0)
        z_m = float(xyz[2]) if len(xyz) >= 3 else 0.0
        sharp = float(det.get("sharpness", 0.0))
        d_tag = " [D]" if det.get("depth_refined") else ""
        m_label = f"ID={mid} Z={z_m:.3f}m{d_tag} S={sharp:.0f}"
        if corners.shape == (4, 2):
            tx = max(8, min(w - 235, int(np.min(corners[:, 0]))))
            ty = max(56, int(np.min(corners[:, 1])) - 10)
        else:
            tx, ty = 14, h - 22
        cv2.putText(out, m_label, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (8, 16, 10), 2, cv2.LINE_AA)
        cv2.putText(out, m_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 255, 145), 1, cv2.LINE_AA)
    else:
        warn_txt = f"NO ARUCO ({dict_name} {marker_size_m*1000:.0f}mm) - ADJUST POSE / LIGHT"
        cv2.putText(out, warn_txt, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (18, 22, 28), 3, cv2.LINE_AA)
        cv2.putText(out, warn_txt, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (75, 175, 255), 1, cv2.LINE_AA)

    # Top translucent calibration HUD pill
    mode_tag = "ETH" if mode == "eye_to_hand" else "EIH"
    wf_tag = "AUTO" if workflow_mode == "auto" else "MANUAL"
    prog_str = ""
    if auto_progress and int(auto_progress.get("total") or 0) > 0:
        prog_str = f" | {int(auto_progress.get('current', 0))}/{int(auto_progress.get('total', 0))}"
    det_str = "LOCKED" if (det and det.get("detected")) else "SEARCHING"
    hud = f"HANDEYE [{mode_tag} {wf_tag}] {cam_id} | {det_str} | SAMP {valid_count}/{sample_count}{prog_str}"
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    bx1 = min(w - 8, 14 + tw + 14)
    pill_bg = out.copy()
    cv2.rectangle(pill_bg, (8, 8), (bx1, 14 + th + 10), (14, 18, 24), -1)
    cv2.addWeighted(pill_bg, 0.68, out, 0.32, 0, out)
    border_col = (56, 232, 110) if (det and det.get("detected")) else (75, 175, 255)
    cv2.rectangle(out, (8, 8), (bx1, 14 + th + 10), border_col, 1)
    cv2.putText(out, hud, (14, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 248, 240), 1, cv2.LINE_AA)
    return out


def _should_update_latest(latest_path: Path, data_source: str) -> bool:
    """Never overwrite an existing real calibration with a synthetic simulation solve."""
    if data_source != "sim_synthetic" or not latest_path.is_file():
        return True
    try:
        existing = yaml.safe_load(latest_path.read_text(encoding="utf-8")) or {}
        existing_sim = bool(existing.get("is_simulated")) or str(existing.get("data_source", "")) == "sim_synthetic"
        return existing_sim
    except Exception:
        return True


def _has_existing_real_calib(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        is_sim = bool(existing.get("is_simulated")) or str(existing.get("data_source", "")) == "sim_synthetic"
        return bool(existing.get("calibrated", False)) and not is_sim
    except Exception:
        return False


@dataclass
class HandEyeEvaluation:
    grade: HandEyeGrade
    verdict_label: str
    passed: bool
    pos_rmse_mm: float
    max_pos_err_mm: float
    rot_rmse_deg: float
    max_rot_err_deg: float
    rot_span_deg: float
    trans_span_mm: float
    sample_count: int
    physical_sanity_ok: bool
    physical_sanity_note: str
    worst_sample_idx: int | None = None
    outlier_indices: list[int] = field(default_factory=list)
    per_sample_errors: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_handeye_result(
    *,
    mode: HandEyeMode,
    transform_4x4: np.ndarray,
    per_sample_pos_err_m: list[float],
    per_sample_rot_err_deg: list[float],
    sample_indices: list[int] | None = None,
    tcp_positions_m: list[np.ndarray] | None = None,
    tcp_rotations: list[np.ndarray] | None = None,
    data_source: str = "real_aruco_3d",
) -> HandEyeEvaluation:
    """Evaluate hand-eye calibration across 6 dimensions with 4-tier grading and outlier detection."""
    n = len(per_sample_pos_err_m)
    pos_mm = np.asarray(per_sample_pos_err_m, dtype=np.float64) * 1000.0
    rot_deg = np.asarray(per_sample_rot_err_deg, dtype=np.float64) if len(per_sample_rot_err_deg) == n else np.zeros(n)

    pos_rmse_mm = float(np.sqrt(np.mean(pos_mm ** 2))) if n > 0 else 999.0
    max_pos_err_mm = float(np.max(pos_mm)) if n > 0 else 999.0
    rot_rmse_deg = float(np.sqrt(np.mean(rot_deg ** 2))) if n > 0 else 0.0
    max_rot_err_deg = float(np.max(rot_deg)) if n > 0 else 0.0

    # Pose diversity: maximum pairwise rotation & translation span
    rot_span_deg = 0.0
    if tcp_rotations and len(tcp_rotations) >= 2:
        for i in range(len(tcp_rotations)):
            for j in range(i + 1, len(tcp_rotations)):
                ang = _rot_angle_deg(tcp_rotations[i], tcp_rotations[j])
                if ang > rot_span_deg:
                    rot_span_deg = ang
    elif n >= 4:
        rot_span_deg = 30.0  # Legacy point-only caller without TCP rotations

    trans_span_mm = 0.0
    if tcp_positions_m and len(tcp_positions_m) >= 2:
        pts = np.asarray(tcp_positions_m, dtype=np.float64).reshape(-1, 3)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        trans_span_mm = float(np.max(dists) * 1000.0)

    # Physical installation sanity check
    T = np.asarray(transform_4x4, dtype=np.float64).reshape(4, 4)
    det_r = float(np.linalg.det(T[:3, :3]))
    t_norm_m = float(np.linalg.norm(T[:3, 3]))
    physical_sanity_ok = True
    physical_sanity_note = "外参几何尺度与正交性正常"
    if not np.all(np.isfinite(T)) or abs(det_r - 1.0) > 0.05:
        physical_sanity_ok = False
        physical_sanity_note = f"旋转矩阵正交性异常 (det={det_r:.4f})"
    elif mode == "eye_in_hand":
        if not (0.01 <= t_norm_m <= 0.45):
            physical_sanity_ok = False
            physical_sanity_note = f"腕部外参平移范数 {t_norm_m*100:.1f} cm 超出合理范围 (1~45 cm)"
    else:
        if not (0.10 <= t_norm_m <= 3.50):
            physical_sanity_ok = False
            physical_sanity_note = f"外置相机距机械臂基座 {t_norm_m:.2f} m 超出合理范围 (0.1~3.5 m)"

    # Per-sample error breakdown & outlier identification
    idxs = sample_indices if (sample_indices and len(sample_indices) == n) else list(range(1, n + 1))
    med_pos = float(np.median(pos_mm)) if n > 0 else 0.0
    outlier_thresh = max(12.0, med_pos * 2.2)
    per_sample_errors: list[dict[str, Any]] = []
    outlier_indices: list[int] = []
    worst_sample_idx: int | None = None
    worst_score = -1.0
    for i in range(n):
        s_idx = int(idxs[i])
        p_e = float(pos_mm[i])
        r_e = float(rot_deg[i])
        is_out = (n >= 5) and (p_e > outlier_thresh or r_e > max(8.0, float(np.median(rot_deg)) * 2.5 if len(rot_deg) else 8.0))
        if is_out:
            outlier_indices.append(s_idx)
        score = p_e + r_e * 2.0
        if score > worst_score:
            worst_score = score
            worst_sample_idx = s_idx
        per_sample_errors.append(
            {
                "sample_idx": s_idx,
                "pos_err_mm": round(p_e, 2),
                "rot_err_deg": round(r_e, 2),
                "is_outlier": bool(is_out),
            }
        )

    # 4-tier grading
    has_rot = len(per_sample_rot_err_deg) == n and bool(np.any(rot_deg > 1e-6))
    rot_ok_exc = (rot_rmse_deg <= 1.5) if has_rot else True
    rot_ok_good = (rot_rmse_deg <= 3.0) if has_rot else True
    rot_ok_acc = (rot_rmse_deg <= 5.0) if has_rot else True

    if (
        physical_sanity_ok
        and n >= 6
        and pos_rmse_mm <= 3.0
        and rot_ok_exc
        and rot_span_deg >= 25.0
    ):
        grade: HandEyeGrade = "EXCELLENT"
    elif physical_sanity_ok and n >= 5 and pos_rmse_mm <= 8.0 and rot_ok_good:
        grade = "GOOD"
    elif physical_sanity_ok and n >= 4 and pos_rmse_mm <= 15.0 and rot_ok_acc:
        grade = "ACCEPTABLE"
    else:
        grade = "FAIL"

    passed = grade != "FAIL"
    verdict_label = _GRADE_LABELS[grade]

    recs: list[str] = []
    if not physical_sanity_ok:
        recs.append(f"物理合理性异常：{physical_sanity_note}，请检查相机安装、标定板边长 (mm) 与 EIH/ETH 模式是否选对。")
    if rot_span_deg < 25.0 and tcp_rotations:
        recs.append(f"当前视角旋转跨度仅 {rot_span_deg:.1f}°（建议 ≥25°），请增加大幅度俯仰/偏航/滚转角度变化。")
    if n < 6:
        recs.append(f"当前仅使用 {n} 组样本（推荐 ≥6~8 组），补充不同高度和角度的样本可进一步提升精度。")
    if outlier_indices:
        recs.append(
            f"检测到异常离群样本 #{', #'.join(str(x) for x in outlier_indices)}，建议在右侧监控区一键剔除后重算。"
        )
    elif grade in ("ACCEPTABLE", "FAIL") and worst_sample_idx is not None and n > 4:
        recs.append(f"样本 #{worst_sample_idx} 残差最大，可尝试剔除该样本并重新解算。")
    if not recs:
        recs.append("各项指标优良，可直接用于视觉伺服、手掌追踪与 3D 抓取。")

    summary = (
        f"评判等级：{grade}（{verdict_label}）· 位置 RMSE {pos_rmse_mm:.2f} mm · "
        f"旋转 RMSE {rot_rmse_deg:.2f}° · 视角跨度 {rot_span_deg:.1f}° · 样本 {n} 组"
    )
    return HandEyeEvaluation(
        grade=grade,
        verdict_label=verdict_label,
        passed=passed,
        pos_rmse_mm=round(pos_rmse_mm, 3),
        max_pos_err_mm=round(max_pos_err_mm, 3),
        rot_rmse_deg=round(rot_rmse_deg, 3),
        max_rot_err_deg=round(max_rot_err_deg, 3),
        rot_span_deg=round(rot_span_deg, 2),
        trans_span_mm=round(trans_span_mm, 1),
        sample_count=n,
        physical_sanity_ok=physical_sanity_ok,
        physical_sanity_note=physical_sanity_note,
        worst_sample_idx=worst_sample_idx,
        outlier_indices=outlier_indices,
        per_sample_errors=per_sample_errors,
        recommendations=recs,
        summary=summary,
    )


@dataclass(frozen=True)
class HandEyeResult:
    t_cam2tcp_4x4: np.ndarray
    residual_pos_rmse_m: float
    calibrated: bool
    compensation_m: tuple[float, float, float]
    snapshot_path: Path | None = None
    mode: HandEyeMode = "eye_in_hand"
    cam_id: str = "wrist_rgbd"
    t_cam2base_4x4: np.ndarray | None = None
    t_cam2link6_4x4: np.ndarray | None = None
    t_board2tcp_4x4: np.ndarray | None = None
    residual_rot_rmse_deg: float = 0.0
    evaluation: dict[str, Any] | None = None
    grade: str = "GOOD"
    saved_to_shared: bool = True
    protected_existing: bool = False
    shared_file_path: Path | None = None
    registry_path: Path | None = None

    @property
    def transform_name(self) -> str:
        return "T_cam2base" if self.mode == "eye_to_hand" else "T_cam2tcp"

    @property
    def transform_4x4(self) -> np.ndarray:
        if self.mode == "eye_to_hand" and self.t_cam2base_4x4 is not None:
            return self.t_cam2base_4x4
        return self.t_cam2tcp_4x4


def _kabsch_se3(pts_src: np.ndarray, pts_dst: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve rigid SE(3) transform mapping pts_src -> pts_dst via Kabsch SVD and return (T_4x4, rmse_m, per_pt_err_m)."""
    P = np.asarray(pts_src, dtype=np.float64)
    Q = np.asarray(pts_dst, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or len(P) < 4:
        raise ValueError("Requires at least 4 paired 3D points of shape (N, 3)")

    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t

    pred = (R @ P.T).T + t
    per_pt = np.linalg.norm(pred - Q, axis=1)
    rmse = float(np.sqrt(np.mean(per_pt ** 2)))
    return T, rmse, per_pt


def _update_shared_registry(
    handeye_root: Path,
    payload: dict[str, Any],
    latest_yaml_path: Path,
    latest_json_path: Path,
) -> Path:
    reg_yaml = handeye_root / "registry.yaml"
    reg_json = handeye_root / "registry.json"
    reg: dict[str, Any] = {}
    if reg_yaml.is_file():
        try:
            reg = yaml.safe_load(reg_yaml.read_text(encoding="utf-8")) or {}
        except Exception:
            reg = {}
    if not isinstance(reg, dict):
        reg = {}

    by_mode = reg.get("by_mode") if isinstance(reg.get("by_mode"), dict) else {}
    by_mode.setdefault("eye_in_hand", {})
    by_mode.setdefault("eye_to_hand", {})
    by_serial = reg.get("by_serial") if isinstance(reg.get("by_serial"), dict) else {}

    mode = str(payload["mode"])
    cam_id = str(payload["cam_id"])
    serial = str(payload.get("camera_serial") or "").strip()

    entry = {
        **payload,
        "shared_yaml_path": str(latest_yaml_path),
        "shared_json_path": str(latest_json_path),
    }
    by_mode.setdefault(mode, {})[cam_id] = entry
    if serial:
        by_serial[f"{mode}:{serial}"] = entry
        by_serial[serial] = entry

    full_reg = {
        "schema_version": 2,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        "shared_root": str(handeye_root),
        "by_mode": by_mode,
        "by_serial": by_serial,
    }
    reg_yaml.write_text(yaml.safe_dump(full_reg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    reg_json.write_text(json.dumps(full_reg, ensure_ascii=False, indent=2), encoding="utf-8")
    return reg_json


def _persist_handeye_result(
    *,
    payload: dict[str, Any],
    mode: HandEyeMode,
    cam_id: str,
    save_dir: str | Path | None,
    data_source: str,
    grade: HandEyeGrade,
    force_save: bool,
) -> tuple[Path, bool, bool, Path | None, Path | None]:
    """Persist hand-eye result to layered shared storage (+ legacy cameras/ compatibility) with FAIL protection."""
    ts = str(payload["timestamp_utc"])
    tag = "eth" if mode == "eye_to_hand" else "eih"
    dumped_yaml = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    dumped_json = json.dumps(payload, ensure_ascii=False, indent=2)

    if save_dir is not None:
        # Explicit save_dir (used by isolated unit tests): preserve flat latest + layered subdirs inside save_dir
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        snap = root / f"{cam_id}_handeye_{tag}_{ts}.yaml"
        snap.write_text(dumped_yaml, encoding="utf-8")
        flat_latest = root / f"{cam_id}_latest.yaml"
        mode_dir = root / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        mode_latest_yaml = mode_dir / f"{cam_id}_latest.yaml"
        mode_latest_json = mode_dir / f"{cam_id}_latest.json"

        allow_save = (grade != "FAIL" or force_save) and _should_update_latest(flat_latest, data_source)
        protected = (grade == "FAIL" and not force_save) and _has_existing_real_calib(flat_latest)
        reg_path: Path | None = None
        if allow_save:
            flat_latest.write_text(dumped_yaml, encoding="utf-8")
            mode_latest_yaml.write_text(dumped_yaml, encoding="utf-8")
            mode_latest_json.write_text(dumped_json, encoding="utf-8")
            reg_path = _update_shared_registry(root, payload, mode_latest_yaml, mode_latest_json)
        return snap, bool(allow_save), bool(protected), (mode_latest_json if allow_save else None), reg_path

    # Canonical shared location: ${REBOT_ASSETS_ROOT}/calibrations/handeye/{eye_in_hand|eye_to_hand}/
    handeye_root = get_shared_handeye_dir()
    mode_dir = handeye_root / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    snap = mode_dir / f"{cam_id}_handeye_{tag}_{ts}.yaml"
    snap.write_text(dumped_yaml, encoding="utf-8")

    mode_latest_yaml = mode_dir / f"{cam_id}_latest.yaml"
    mode_latest_json = mode_dir / f"{cam_id}_latest.json"
    legacy_dir = get_assets_root() / "calibrations" / "cameras"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_latest = legacy_dir / f"{cam_id}_latest.yaml"

    existing_real = _has_existing_real_calib(mode_latest_yaml) or _has_existing_real_calib(legacy_latest)
    allow_save = (grade != "FAIL" or force_save) and _should_update_latest(mode_latest_yaml, data_source) and _should_update_latest(legacy_latest, data_source)
    protected = (grade == "FAIL" and not force_save) and existing_real

    reg_path: Path | None = None
    if allow_save:
        mode_latest_yaml.write_text(dumped_yaml, encoding="utf-8")
        mode_latest_json.write_text(dumped_json, encoding="utf-8")
        reg_path = _update_shared_registry(handeye_root, payload, mode_latest_yaml, mode_latest_json)
        if _should_update_latest(legacy_latest, data_source):
            legacy_latest.write_text(dumped_yaml, encoding="utf-8")

    return snap, bool(allow_save), bool(protected), (mode_latest_json if allow_save else None), reg_path


def _build_base_payload(
    *,
    cam_id: str,
    mode: HandEyeMode,
    solver: str,
    data_source: str,
    calibrated: bool,
    residual_pos_rmse_m: float,
    residual_rot_rmse_deg: float,
    compensation_m: tuple[float, float, float],
    evaluation: HandEyeEvaluation,
    T_4x4: np.ndarray,
    T_cam2link6_4x4: np.ndarray | None = None,
    T_board2tcp_4x4: np.ndarray | None = None,
    camera_model: str = "",
    camera_serial: str = "",
    marker_size_m: float = 0.05,
    aruco_dict: str = "DICT_4X4_50",
    intrinsics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    transform_key = "t_cam2base_4x4" if mode == "eye_to_hand" else "t_cam2tcp_4x4"
    T_clean = np.asarray(T_4x4, dtype=np.float64).reshape(4, 4)
    payload: dict[str, Any] = {
        "schema_version": 2,
        "cam_id": cam_id,
        "camera_model": camera_model,
        "camera_serial": camera_serial,
        "mode": mode,
        "transform_name": "T_cam2base" if mode == "eye_to_hand" else "T_cam2tcp",
        "solver": solver,
        "data_source": data_source,
        "is_simulated": (data_source == "sim_synthetic"),
        "timestamp_utc": ts,
        "calibrated": bool(calibrated),
        "grade": evaluation.grade,
        "verdict_label": evaluation.verdict_label,
        "residual_pos_rmse_m": round(float(residual_pos_rmse_m), 6),
        "residual_rot_rmse_deg": round(float(residual_rot_rmse_deg), 4),
        "marker_size_m": float(marker_size_m),
        "aruco_dict": aruco_dict,
        transform_key: T_clean.tolist(),
        "t_inv_4x4": _invert_se3(T_clean).tolist(),
        "hand_eye_compensation_m": [float(c) for c in compensation_m],
        "evaluation": evaluation.to_dict(),
    }
    if mode == "eye_in_hand":
        # Legacy alias consumed by external projects (e.g. rebot_CV_control / rebot_grasp)
        link6_mat = T_cam2link6_4x4 if T_cam2link6_4x4 is not None else T_clean
        payload["t_cam2link6_4x4"] = np.asarray(link6_mat, dtype=np.float64).tolist()
        payload["T_tcp_camera"] = np.asarray(link6_mat, dtype=np.float64).tolist()
    elif T_board2tcp_4x4 is not None:
        payload["t_board2tcp_4x4"] = np.asarray(T_board2tcp_4x4, dtype=np.float64).tolist()
    if intrinsics:
        payload["intrinsics"] = intrinsics
    return payload


def solve_handeye_rigid(
    pts_cam: np.ndarray,
    pts_target: np.ndarray,
    *,
    cam_id: str = "wrist_rgbd",
    mode: HandEyeMode = "eye_in_hand",
    compensation_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    save_dir: str | Path | None = None,
    data_source: str = "real_aruco_3d",
    force_save: bool = False,
    camera_model: str = "",
    camera_serial: str = "",
    marker_size_m: float = 0.05,
    aruco_dict: str = "DICT_4X4_50",
    sample_indices: list[int] | None = None,
    intrinsics: dict[str, Any] | None = None,
) -> HandEyeResult:
    """Solve rigid SE(3) hand-eye transform via Kabsch SVD for Eye-in-Hand or Eye-to-Hand."""
    if mode not in ("eye_in_hand", "eye_to_hand"):
        raise ValueError(f"Unsupported hand-eye mode: {mode}")

    T, rmse, per_pt_err = _kabsch_se3(pts_cam, pts_target)
    T_eval = apply_handeye_compensation(T, compensation_m)
    evaluation = evaluate_handeye_result(
        mode=mode,
        transform_4x4=T_eval,
        per_sample_pos_err_m=per_pt_err.tolist(),
        per_sample_rot_err_deg=[],
        sample_indices=sample_indices,
        tcp_positions_m=[np.asarray(p, dtype=np.float64) for p in np.asarray(pts_target, dtype=np.float64)],
        tcp_rotations=None,
        data_source=data_source,
    )
    ok = bool(evaluation.passed and rmse < 0.020)

    payload = _build_base_payload(
        cam_id=cam_id,
        mode=mode,
        solver="kabsch_se3",
        data_source=data_source,
        calibrated=ok,
        residual_pos_rmse_m=rmse,
        residual_rot_rmse_deg=0.0,
        compensation_m=compensation_m,
        evaluation=evaluation,
        T_4x4=T,
        camera_model=camera_model,
        camera_serial=camera_serial,
        marker_size_m=marker_size_m,
        aruco_dict=aruco_dict,
        intrinsics=intrinsics,
    )
    snap, saved_to_shared, protected, shared_path, reg_path = _persist_handeye_result(
        payload=payload,
        mode=mode,
        cam_id=cam_id,
        save_dir=save_dir,
        data_source=data_source,
        grade=evaluation.grade,
        force_save=force_save,
    )

    if mode == "eye_to_hand":
        return HandEyeResult(
            t_cam2tcp_4x4=np.eye(4, dtype=np.float64),
            residual_pos_rmse_m=rmse,
            calibrated=ok,
            compensation_m=compensation_m,
            snapshot_path=snap,
            mode="eye_to_hand",
            cam_id=cam_id,
            t_cam2base_4x4=T,
            residual_rot_rmse_deg=0.0,
            evaluation=evaluation.to_dict(),
            grade=evaluation.grade,
            saved_to_shared=saved_to_shared,
            protected_existing=protected,
            shared_file_path=shared_path,
            registry_path=reg_path,
        )
    return HandEyeResult(
        t_cam2tcp_4x4=T,
        residual_pos_rmse_m=rmse,
        calibrated=ok,
        compensation_m=compensation_m,
        snapshot_path=snap,
        mode="eye_in_hand",
        cam_id=cam_id,
        t_cam2base_4x4=None,
        t_cam2link6_4x4=T,
        residual_rot_rmse_deg=0.0,
        evaluation=evaluation.to_dict(),
        grade=evaluation.grade,
        saved_to_shared=saved_to_shared,
        protected_existing=protected,
        shared_file_path=shared_path,
        registry_path=reg_path,
    )


def _axxb_candidates() -> list[tuple[str, int]]:
    return [
        ("PARK", getattr(cv2, "CALIB_HAND_EYE_PARK", 1)),
        ("TSAI", getattr(cv2, "CALIB_HAND_EYE_TSAI", 0)),
        ("HORAUD", getattr(cv2, "CALIB_HAND_EYE_HORAUD", 2)),
        ("ANDREFF", getattr(cv2, "CALIB_HAND_EYE_ANDREFF", 3)),
        ("DANIILIDIS", getattr(cv2, "CALIB_HAND_EYE_DANIILIDIS", 4)),
    ]


def solve_handeye_eih_axxb(
    samples: list[dict[str, Any]],
    *,
    cam_id: str = "wrist_rgbd",
    compensation_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    save_dir: str | Path | None = None,
    data_source: str = "real_aruco_3d",
    force_save: bool = False,
    t_link6_to_tcp_4x4: np.ndarray | None = None,
    camera_model: str = "",
    camera_serial: str = "",
    marker_size_m: float = 0.05,
    aruco_dict: str = "DICT_4X4_50",
    intrinsics: dict[str, Any] | None = None,
) -> HandEyeResult:
    """Solve true Eye-in-Hand AX=XB (T_cam2tcp) via cv2.calibrateHandEye across multiple solvers."""
    if len(samples) < 4:
        raise ValueError("AX=XB Eye-in-Hand calibration requires at least 4 samples with marker poses")

    R_g2b_list: list[np.ndarray] = []
    t_g2b_list: list[np.ndarray] = []
    R_t2c_list: list[np.ndarray] = []
    t_t2c_list: list[np.ndarray] = []
    T_g2b_list: list[np.ndarray] = []
    T_t2c_list: list[np.ndarray] = []
    sample_indices: list[int] = []
    for i, s in enumerate(samples, start=1):
        R_g2b = _quat_wxyz_to_rot(s["tcp_quat_wxyz"])
        t_g2b = np.asarray(s["tcp_pos_m"][:3], dtype=np.float64).reshape(3, 1)
        R_t2c = _quat_wxyz_to_rot(s["marker_cam_quat_wxyz"])
        t_t2c = np.asarray(s["marker_cam_xyz"][:3], dtype=np.float64).reshape(3, 1)
        R_g2b_list.append(R_g2b)
        t_g2b_list.append(t_g2b)
        R_t2c_list.append(R_t2c)
        t_t2c_list.append(t_t2c)
        T_g2b_list.append(_make_se3(R_g2b, t_g2b))
        T_t2c_list.append(_make_se3(R_t2c, t_t2c))
        sample_indices.append(int(s.get("sample_idx") or s.get("pose_idx") or i))

    best: tuple[float, str, np.ndarray, list[float], list[float]] | None = None
    for m_name, method in _axxb_candidates():
        try:
            Rc, tc = cv2.calibrateHandEye(R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list, method=method)
            if not (np.all(np.isfinite(Rc)) and np.all(np.isfinite(tc))):
                continue
            T_c2g = _make_se3(Rc, tc)
            # Evaluate stationary board consistency in robot base frame: T_b2base_i = T_g2b_i @ T_c2g @ T_t2c_i
            board_Ts = [T_g2b @ T_c2g @ T_t2c for T_g2b, T_t2c in zip(T_g2b_list, T_t2c_list)]
            pts_arr = np.asarray([T_b[:3, 3] for T_b in board_Ts], dtype=np.float64)
            mean_pt = pts_arr.mean(axis=0)
            mean_R = _average_rotations_svd([T_b[:3, :3] for T_b in board_Ts])
            pos_errs = [float(np.linalg.norm(p - mean_pt)) for p in pts_arr]
            rot_errs = [_rot_angle_deg(T_b[:3, :3], mean_R) for T_b in board_Ts]
            rmse_m = float(np.sqrt(np.mean(np.square(pos_errs))))
            rot_rmse = float(np.sqrt(np.mean(np.square(rot_errs))))
            score = rmse_m + rot_rmse * 0.002
            if best is None or score < best[0]:
                best = (score, m_name, T_c2g, pos_errs, rot_errs)
        except Exception:
            continue

    if best is None:
        raise ValueError("cv2.calibrateHandEye failed — ensure robot poses span non-collinear rotations")

    _, best_method, T_c2g, pos_errs_m, rot_errs_deg = best
    rmse = float(np.sqrt(np.mean(np.square(pos_errs_m))))
    rot_rmse_deg = float(np.sqrt(np.mean(np.square(rot_errs_deg))))

    T_c2link6 = (
        np.asarray(t_link6_to_tcp_4x4, dtype=np.float64).reshape(4, 4) @ T_c2g
        if t_link6_to_tcp_4x4 is not None
        else T_c2g
    )
    T_eval = apply_handeye_compensation(T_c2g, compensation_m)
    evaluation = evaluate_handeye_result(
        mode="eye_in_hand",
        transform_4x4=T_eval,
        per_sample_pos_err_m=pos_errs_m,
        per_sample_rot_err_deg=rot_errs_deg,
        sample_indices=sample_indices,
        tcp_positions_m=[t.reshape(3) for t in t_g2b_list],
        tcp_rotations=R_g2b_list,
        data_source=data_source,
    )
    ok = bool(evaluation.passed and rmse < 0.020)

    payload = _build_base_payload(
        cam_id=cam_id,
        mode="eye_in_hand",
        solver=f"cv2_calibrateHandEye_axxb_{best_method.lower()}",
        data_source=data_source,
        calibrated=ok,
        residual_pos_rmse_m=rmse,
        residual_rot_rmse_deg=rot_rmse_deg,
        compensation_m=compensation_m,
        evaluation=evaluation,
        T_4x4=T_c2g,
        T_cam2link6_4x4=T_c2link6,
        camera_model=camera_model,
        camera_serial=camera_serial,
        marker_size_m=marker_size_m,
        aruco_dict=aruco_dict,
        intrinsics=intrinsics,
    )
    snap, saved_to_shared, protected, shared_path, reg_path = _persist_handeye_result(
        payload=payload,
        mode="eye_in_hand",
        cam_id=cam_id,
        save_dir=save_dir,
        data_source=data_source,
        grade=evaluation.grade,
        force_save=force_save,
    )

    return HandEyeResult(
        t_cam2tcp_4x4=T_c2g,
        residual_pos_rmse_m=rmse,
        calibrated=ok,
        compensation_m=compensation_m,
        snapshot_path=snap,
        mode="eye_in_hand",
        cam_id=cam_id,
        t_cam2base_4x4=None,
        t_cam2link6_4x4=T_c2link6,
        residual_rot_rmse_deg=rot_rmse_deg,
        evaluation=evaluation.to_dict(),
        grade=evaluation.grade,
        saved_to_shared=saved_to_shared,
        protected_existing=protected,
        shared_file_path=shared_path,
        registry_path=reg_path,
    )


def solve_handeye_eth_axxb(
    samples: list[dict[str, Any]],
    *,
    cam_id: str = "front_rgb",
    compensation_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    save_dir: str | Path | None = None,
    data_source: str = "real_aruco_3d",
    force_save: bool = False,
    camera_model: str = "",
    camera_serial: str = "",
    marker_size_m: float = 0.05,
    aruco_dict: str = "DICT_4X4_50",
    intrinsics: dict[str, Any] | None = None,
) -> HandEyeResult:
    """Solve true Eye-to-Hand AX=XB (static T_cam2base) via cv2.calibrateHandEye using T_base2tcp & T_board2cam.

    Because the board is rigidly mounted anywhere on the gripper/end-effector (not necessarily at TCP origin),
    we invert T_tcp2base -> T_base2tcp so OpenCV returns T_cam2base directly, then measure consistency of the
    implied board-in-TCP transforms T_board2tcp_i = T_base2tcp_i @ T_cam2base @ T_board2cam_i.
    """
    if len(samples) < 4:
        raise ValueError("AX=XB Eye-to-Hand calibration requires at least 4 samples with marker poses")

    R_b2g_list: list[np.ndarray] = []
    t_b2g_list: list[np.ndarray] = []
    R_t2c_list: list[np.ndarray] = []
    t_t2c_list: list[np.ndarray] = []
    T_b2g_list: list[np.ndarray] = []
    T_t2c_list: list[np.ndarray] = []
    R_g2b_list: list[np.ndarray] = []
    t_g2b_list: list[np.ndarray] = []
    sample_indices: list[int] = []

    for i, s in enumerate(samples, start=1):
        R_g2b = _quat_wxyz_to_rot(s["tcp_quat_wxyz"])
        t_g2b = np.asarray(s["tcp_pos_m"][:3], dtype=np.float64).reshape(3)
        R_b2g = R_g2b.T
        t_b2g = (-R_b2g @ t_g2b).reshape(3, 1)

        R_t2c = _quat_wxyz_to_rot(s["marker_cam_quat_wxyz"])
        t_t2c = np.asarray(s["marker_cam_xyz"][:3], dtype=np.float64).reshape(3, 1)

        R_b2g_list.append(R_b2g)
        t_b2g_list.append(t_b2g)
        R_t2c_list.append(R_t2c)
        t_t2c_list.append(t_t2c)
        T_b2g_list.append(_make_se3(R_b2g, t_b2g))
        T_t2c_list.append(_make_se3(R_t2c, t_t2c))
        R_g2b_list.append(R_g2b)
        t_g2b_list.append(t_g2b)
        sample_indices.append(int(s.get("sample_idx") or s.get("pose_idx") or i))

    best: tuple[float, str, np.ndarray, np.ndarray, list[float], list[float]] | None = None
    for m_name, method in _axxb_candidates():
        try:
            Rc2b, tc2b = cv2.calibrateHandEye(R_b2g_list, t_b2g_list, R_t2c_list, t_t2c_list, method=method)
            if not (np.all(np.isfinite(Rc2b)) and np.all(np.isfinite(tc2b))):
                continue
            T_c2b = _make_se3(Rc2b, tc2b)
            # Implied rigid board pose in TCP frame: T_board2tcp_i = T_base2tcp_i @ T_cam2base @ T_board2cam_i
            board_tcp_Ts = [T_b2g @ T_c2b @ T_t2c for T_b2g, T_t2c in zip(T_b2g_list, T_t2c_list)]
            pts_arr = np.asarray([Tb[:3, 3] for Tb in board_tcp_Ts], dtype=np.float64)
            mean_pt = pts_arr.mean(axis=0)
            mean_R = _average_rotations_svd([Tb[:3, :3] for Tb in board_tcp_Ts])
            T_board2tcp = _make_se3(mean_R, mean_pt)
            pos_errs = [float(np.linalg.norm(p - mean_pt)) for p in pts_arr]
            rot_errs = [_rot_angle_deg(Tb[:3, :3], mean_R) for Tb in board_tcp_Ts]
            rmse_m = float(np.sqrt(np.mean(np.square(pos_errs))))
            rot_rmse = float(np.sqrt(np.mean(np.square(rot_errs))))
            score = rmse_m + rot_rmse * 0.002
            if best is None or score < best[0]:
                best = (score, m_name, T_c2b, T_board2tcp, pos_errs, rot_errs)
        except Exception:
            continue

    if best is None:
        raise ValueError("ETH AX=XB cv2.calibrateHandEye failed — ensure robot poses span non-collinear rotations")

    _, best_method, T_c2b, T_board2tcp, pos_errs_m, rot_errs_deg = best
    rmse = float(np.sqrt(np.mean(np.square(pos_errs_m))))
    rot_rmse_deg = float(np.sqrt(np.mean(np.square(rot_errs_deg))))

    T_eval = apply_handeye_compensation(T_c2b, compensation_m)
    evaluation = evaluate_handeye_result(
        mode="eye_to_hand",
        transform_4x4=T_eval,
        per_sample_pos_err_m=pos_errs_m,
        per_sample_rot_err_deg=rot_errs_deg,
        sample_indices=sample_indices,
        tcp_positions_m=t_g2b_list,
        tcp_rotations=R_g2b_list,
        data_source=data_source,
    )
    ok = bool(evaluation.passed and rmse < 0.020)
    validation = None
    rejection = ""
    if intrinsics and data_source == "real_aruco_3d":
        if len(samples) < 6:
            raise ValueError("眼在手外至少需要 6 组有效样本，其中最后一组用于独立验证")
        # Keep the validation estimator independent of method ranking on the full data.
        r, t = cv2.calibrateHandEye(R_b2g_list[:-1], t_b2g_list[:-1], R_t2c_list[:-1], t_t2c_list[:-1],
                                    method=cv2.CALIB_HAND_EYE_PARK)
        fit = _make_se3(r, t)
        poses = [a @ fit @ b for a, b in zip(T_b2g_list, T_t2c_list)]
        val_mm = 1000 * float(np.linalg.norm(poses[-1][:3,3] - np.mean([p[:3,3] for p in poses[:-1]], 0)))
        val_deg = _rot_angle_deg(poses[-1][:3,:3], _average_rotations_svd([p[:3,:3] for p in poses[:-1]]))
        validation = dict(position_mm=val_mm, rotation_deg=val_deg)
        axes = [cv2.Rodrigues(r0 @ R_g2b_list[0].T)[0].flatten() for r0 in R_g2b_list]
        if (not np.isfinite(fit).all() or np.linalg.svd(axes, compute_uv=False)[1] < .15
                or not (val_mm <= 15 and val_deg <= 5) or evaluation.grade not in ("GOOD", "EXCELLENT")):
            rejection = f"独立验证 {val_mm:.1f} mm / {val_deg:.2f}°，全组 {rmse*1000:.1f} mm / {rot_rmse_deg:.2f}°。请检查板是否松动、实测边长和内参，补采多轴倾斜视角。"
            ok = False

    payload = _build_base_payload(
        cam_id=cam_id,
        mode="eye_to_hand",
        solver=f"cv2_calibrateHandEye_eth_axxb_{best_method.lower()}",
        data_source=data_source,
        calibrated=ok,
        residual_pos_rmse_m=rmse,
        residual_rot_rmse_deg=rot_rmse_deg,
        compensation_m=compensation_m,
        evaluation=evaluation,
        T_4x4=T_c2b,
        T_board2tcp_4x4=T_board2tcp,
        camera_model=camera_model,
        camera_serial=camera_serial,
        marker_size_m=marker_size_m,
        aruco_dict=aruco_dict,
        intrinsics=intrinsics,
    )
    if validation:
        payload["validation"] = validation
    if rejection:
        payload.update(grade="FAIL",rejection=rejection,calibrated=False)
        payload["evaluation"].update(grade="FAIL",passed=False)
    snap, saved_to_shared, protected, shared_path, reg_path = _persist_handeye_result(
        payload=payload,
        mode="eye_to_hand",
        cam_id=cam_id,
        save_dir=save_dir,
        data_source=data_source,
        grade="FAIL" if rejection else evaluation.grade,
        force_save=force_save and data_source!="real_aruco_3d",
    )
    if rejection:
        raise ValueError(f"{rejection} 已保存失败快照 {snap.name}")

    return HandEyeResult(
        t_cam2tcp_4x4=np.eye(4, dtype=np.float64),
        residual_pos_rmse_m=rmse,
        calibrated=ok,
        compensation_m=compensation_m,
        snapshot_path=snap,
        mode="eye_to_hand",
        cam_id=cam_id,
        t_cam2base_4x4=T_c2b,
        t_board2tcp_4x4=T_board2tcp,
        residual_rot_rmse_deg=rot_rmse_deg,
        evaluation=evaluation.to_dict(),
        grade=evaluation.grade,
        saved_to_shared=saved_to_shared,
        protected_existing=protected,
        shared_file_path=shared_path,
        registry_path=reg_path,
    )


def solve_handeye_eye_to_hand(
    pts_cam: np.ndarray,
    pts_base: np.ndarray,
    *,
    cam_id: str = "front_rgb",
    compensation_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    save_dir: str | Path | None = None,
    data_source: str = "real_aruco_3d",
    force_save: bool = False,
    camera_model: str = "",
    camera_serial: str = "",
    marker_size_m: float = 0.05,
    aruco_dict: str = "DICT_4X4_50",
) -> HandEyeResult:
    """Solve static Eye-to-Hand rigid transform ``T_cam2base`` mapping external camera points -> robot base."""
    return solve_handeye_rigid(
        pts_cam,
        pts_base,
        cam_id=cam_id,
        mode="eye_to_hand",
        compensation_m=compensation_m,
        save_dir=save_dir,
        data_source=data_source,
        force_save=force_save,
        camera_model=camera_model,
        camera_serial=camera_serial,
        marker_size_m=marker_size_m,
        aruco_dict=aruco_dict,
    )


def load_handeye_registry(handeye_dir: str | Path | None = None) -> dict[str, Any]:
    """Load the cross-project shared hand-eye calibration registry (auto-discovering legacy entries if absent)."""
    root = get_shared_handeye_dir(handeye_dir)
    reg_yaml = root / "registry.yaml"
    if reg_yaml.is_file():
        try:
            raw = yaml.safe_load(reg_yaml.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass

    # Fallback synthesis from layered files or legacy cameras/ dir
    by_mode: dict[str, dict[str, Any]] = {"eye_in_hand": {}, "eye_to_hand": {}}
    by_serial: dict[str, Any] = {}
    for mode_name in ("eye_in_hand", "eye_to_hand"):
        mdir = root / mode_name
        if mdir.is_dir():
            for p in sorted(mdir.glob("*_latest.yaml")):
                try:
                    item = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    cid = str(item.get("cam_id") or p.name.replace("_latest.yaml", ""))
                    item.setdefault("shared_yaml_path", str(p))
                    by_mode[mode_name][cid] = item
                    ser = str(item.get("camera_serial") or "").strip()
                    if ser:
                        by_serial[f"{mode_name}:{ser}"] = item
                        by_serial[ser] = item
                except Exception:
                    continue
    if handeye_dir is None:
        leg_dir = get_assets_root() / "calibrations" / "cameras"
        if leg_dir.is_dir():
            for p in sorted(leg_dir.glob("*_latest.yaml")):
                try:
                    item = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    cid = str(item.get("cam_id") or p.name.replace("_latest.yaml", ""))
                    m = str(item.get("mode") or ("eye_to_hand" if "t_cam2base_4x4" in item else "eye_in_hand"))
                    if cid not in by_mode.get(m, {}):
                        item.setdefault("shared_yaml_path", str(p))
                        by_mode.setdefault(m, {})[cid] = item
                except Exception:
                    continue
    return {
        "schema_version": 2,
        "shared_root": str(root),
        "by_mode": by_mode,
        "by_serial": by_serial,
    }


def load_shared_handeye(
    *,
    mode: HandEyeMode | None = None,
    cam_id: str | None = None,
    serial: str | None = None,
    handeye_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Lookup a calibrated hand-eye record from shared storage by (mode, cam_id) or serial."""
    reg = load_handeye_registry(handeye_dir)
    by_mode = reg.get("by_mode") if isinstance(reg.get("by_mode"), dict) else {}
    by_serial = reg.get("by_serial") if isinstance(reg.get("by_serial"), dict) else {}

    if serial:
        if mode and f"{mode}:{serial}" in by_serial:
            return by_serial[f"{mode}:{serial}"]
        if serial in by_serial:
            return by_serial[serial]

    if mode and cam_id:
        m_dict = by_mode.get(mode) or {}
        if cam_id in m_dict:
            return m_dict[cam_id]
    if cam_id:
        for m_name in ("eye_in_hand", "eye_to_hand"):
            m_dict = by_mode.get(m_name) or {}
            if cam_id in m_dict:
                return m_dict[cam_id]
    return None


def _summarize_entry(raw: dict[str, Any], cid: str, mode: str, path: Path) -> dict[str, Any]:
    rmse_m = float(raw.get("residual_pos_rmse_m", 0.0))
    grade = str(raw.get("grade") or "")
    if not grade:
        grade = "GOOD" if (raw.get("calibrated") and rmse_m < 0.015) else ("FAIL" if not raw.get("calibrated") else "ACCEPTABLE")
    return {
        "cam_id": cid,
        "mode": mode,
        "transform_name": str(raw.get("transform_name") or ("T_cam2base" if mode == "eye_to_hand" else "T_cam2tcp")),
        "calibrated": bool(raw.get("calibrated", False)),
        "residual_pos_rmse_m": rmse_m,
        "residual_rot_rmse_deg": float(raw.get("residual_rot_rmse_deg", 0.0)),
        "grade": grade,
        "verdict_label": str(raw.get("verdict_label") or _GRADE_LABELS.get(grade, "")),
        "timestamp_utc": str(raw.get("timestamp_utc", "")),
        "data_source": str(raw.get("data_source", "unknown")),
        "is_simulated": bool(raw.get("is_simulated", False)),
        "camera_model": str(raw.get("camera_model", "")),
        "camera_serial": str(raw.get("camera_serial", "")),
        "shared_path": str(raw.get("shared_json_path") or raw.get("shared_yaml_path") or path),
    }


def load_saved_handeye_summary(save_dir: str | Path | None = None) -> dict[str, dict[str, object]]:
    """Read latest saved hand-eye calibration records across all calibrated cameras and modes."""
    if save_dir is not None:
        d = Path(save_dir)
        if not d.is_dir():
            return {}
        out: dict[str, dict[str, object]] = {}
        for p in sorted(d.glob("*_latest.yaml")):
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                cid = str(raw.get("cam_id") or p.name.replace("_latest.yaml", ""))
                mode = str(raw.get("mode") or ("eye_to_hand" if "t_cam2base_4x4" in raw else "eye_in_hand"))
                out[cid] = _summarize_entry(raw, cid, mode, p)
            except Exception:
                continue
        for mode_dir_name in ("eye_in_hand", "eye_to_hand"):
            mdir = d / mode_dir_name
            if not mdir.is_dir():
                continue
            for p in sorted(mdir.glob("*_latest.yaml")):
                try:
                    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    cid = str(raw.get("cam_id") or p.name.replace("_latest.yaml", ""))
                    if cid not in out:
                        out[cid] = _summarize_entry(raw, cid, mode_dir_name, p)
                except Exception:
                    continue
        return out

    # Default shared lookup: merge layered handeye/ files with legacy cameras/ (one entry per (mode, cam_id))
    out_default: dict[str, dict[str, object]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    handeye_root = get_shared_handeye_dir()
    for mode_dir_name in ("eye_in_hand", "eye_to_hand"):
        mdir = handeye_root / mode_dir_name
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*_latest.yaml")):
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                cid = str(raw.get("cam_id") or p.name.replace("_latest.yaml", ""))
                if (mode_dir_name, cid) in seen_pairs:
                    continue
                seen_pairs.add((mode_dir_name, cid))
                key = cid if cid not in out_default else f"{mode_dir_name}:{cid}"
                out_default[key] = _summarize_entry(raw, cid, mode_dir_name, p)
            except Exception:
                continue

    legacy_dir = get_assets_root() / "calibrations" / "cameras"
    if legacy_dir.is_dir():
        for p in sorted(legacy_dir.glob("*_latest.yaml")):
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                cid = str(raw.get("cam_id") or p.name.replace("_latest.yaml", ""))
                mode = str(raw.get("mode") or ("eye_to_hand" if "t_cam2base_4x4" in raw else "eye_in_hand"))
                if (mode, cid) in seen_pairs:
                    continue
                seen_pairs.add((mode, cid))
                key = cid if cid not in out_default else f"{mode}:{cid}"
                out_default[key] = _summarize_entry(raw, cid, mode, p)
            except Exception:
                continue
    return out_default


def apply_handeye_compensation(
    t_cam2base_4x4: np.ndarray, compensation_m: tuple[float, float, float]
) -> np.ndarray:
    """Apply fine base-frame XYZ translation compensation on top of calibrated T_cam2base."""
    out = np.asarray(t_cam2base_4x4, dtype=np.float64).copy()
    out[:3, 3] += np.asarray(compensation_m, dtype=np.float64)
    return out
