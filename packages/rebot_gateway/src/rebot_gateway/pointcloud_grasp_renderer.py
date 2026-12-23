"""Pure-CPU Z-buffered 3D RGB-D point cloud + GraspGroup 3D parallel-jaw mesh renderer."""

from __future__ import annotations

import math
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from rebot_core import BeliefStore, HubRuntimeBridge

DISPLAY_FLIP_X = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
_DARK_STUDIO_BGR = (27, 20, 17)  # #11141B Antigravity Dark Studio
_LIGHT_DIR = np.array([0.35, 0.45, 0.82], dtype=np.float64)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)


def _quat_wxyz_to_rot(q: tuple[float, float, float, float] | list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = max(1e-12, math.sqrt(w * w + x * x + y * y + z * z))
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _is_valid_transform(T: np.ndarray | None) -> bool:
    if T is None or T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    if np.allclose(T, np.eye(4), atol=1e-6):
        return False
    return float(abs(np.linalg.det(T[:3, :3]) - 1.0)) < 0.08


def _candidates_to_base_grasp_array(candidates: list[Any], *, max_k: int = 12) -> np.ndarray:
    rows: list[list[float]] = []
    for c in candidates[:max_k]:
        R = _quat_wxyz_to_rot(c.quat_wxyz)
        pos = [float(v) for v in c.grasp_pos_m]
        w = float(np.clip(getattr(c, "width_m", 0.05), 0.012, 0.095))
        rows.append(
            [
                float(getattr(c, "score", 0.8)),
                w,
                0.02,
                0.02,
                float(R[0, 0]),
                float(R[0, 1]),
                float(R[0, 2]),
                float(R[1, 0]),
                float(R[1, 1]),
                float(R[1, 2]),
                float(R[2, 0]),
                float(R[2, 1]),
                float(R[2, 2]),
                pos[0],
                pos[1],
                pos[2],
                -1.0,
            ]
        )
    return np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 17), dtype=np.float64)


class _PerspectiveCamera:
    """Fast pinhole perspective camera with OpenCV-style screen coordinates (x right, y down, z forward)."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        center: np.ndarray,
        eye: np.ndarray,
        up_hint: np.ndarray,
        fov_deg: float = 48.0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.eye = np.asarray(eye, dtype=np.float64)
        forward = np.asarray(center, dtype=np.float64) - self.eye
        fn = max(1e-9, float(np.linalg.norm(forward)))
        forward /= fn

        right = np.cross(forward, np.asarray(up_hint, dtype=np.float64))
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(forward[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            right = np.cross(forward, fallback_up)
            rn = max(1e-9, float(np.linalg.norm(right)))
        right /= rn
        up_true = np.cross(right, forward)
        up_true /= max(1e-9, float(np.linalg.norm(up_true)))

        # Camera matrix maps world offset to (+right, -up_true (screen down), +forward)
        self.R_cam_world = np.vstack([right, -up_true, forward])
        self.f = 0.5 * float(self.height) / math.tan(math.radians(float(fov_deg)) * 0.5)
        self.cx = float(self.width) * 0.5
        self.cy = float(self.height) * 0.5

    def project_points(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rel = np.asarray(pts_world, dtype=np.float64) - self.eye.reshape(1, 3)
        cam = rel @ self.R_cam_world.T
        z = cam[:, 2]
        valid = np.isfinite(z) & (z > 0.03)
        z_safe = np.where(valid, z, 1.0)
        u = cam[:, 0] * self.f / z_safe + self.cx
        v = cam[:, 1] * self.f / z_safe + self.cy
        return u, v, z, valid

    def project_point(self, pt_world: np.ndarray) -> tuple[int, int] | None:
        rel = np.asarray(pt_world, dtype=np.float64) - self.eye
        cam = self.R_cam_world @ rel
        if not np.isfinite(cam).all() or cam[2] <= 0.03:
            return None
        u = int(round(cam[0] * self.f / cam[2] + self.cx))
        v = int(round(cam[1] * self.f / cam[2] + self.cy))
        return u, v


def _box_mesh_verts_tris(center_min: np.ndarray, size_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = [float(v) for v in center_min]
    sx, sy, sz = [float(v) for v in size_xyz]
    verts = np.array(
        [
            [x0, y0, z0],
            [x0 + sx, y0, z0],
            [x0 + sx, y0 + sy, z0],
            [x0, y0 + sy, z0],
            [x0, y0, z0 + sz],
            [x0 + sx, y0, z0 + sz],
            [x0 + sx, y0 + sy, z0 + sz],
            [x0, y0 + sy, z0 + sz],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _build_numpy_gripper_verts_tris(R: np.ndarray, t: np.ndarray, width_m: float, depth_m: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """Construct parallel-jaw gripper 3D box mesh (palm bar + 2 finger tips + wrist stem) without Open3D/graspnetAPI."""
    hw = max(0.008, min(0.05, 0.5 * float(width_m)))
    t_thick = 0.006
    h_thick = 0.010
    d_finger = max(0.024, float(depth_m) + 0.012)
    palm_x = -0.022
    stem_len = 0.040

    # Local frame: X=approach, Y=open, Z=height
    boxes = [
        # Left finger
        (np.array([palm_x, -hw - t_thick, -h_thick * 0.5]), np.array([d_finger, t_thick, h_thick])),
        # Right finger
        (np.array([palm_x, hw, -h_thick * 0.5]), np.array([d_finger, t_thick, h_thick])),
        # Palm cross-bar
        (np.array([palm_x - 0.008, -hw - t_thick, -h_thick * 0.5]), np.array([0.009, 2.0 * (hw + t_thick), h_thick])),
        # Approach wrist tail
        (np.array([palm_x - 0.008 - stem_len, -0.004, -0.004]), np.array([stem_len, 0.008, 0.008])),
    ]
    all_v: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    v_off = 0
    for vmin, sz in boxes:
        v_loc, t_loc = _box_mesh_verts_tris(vmin, sz)
        v_world = (R @ v_loc.T).T + t.reshape(1, 3)
        all_v.append(v_world)
        all_t.append(t_loc + v_off)
        v_off += len(v_loc)
    return np.vstack(all_v), np.vstack(all_t)


class PointCloudGraspRenderer:
    """Thread-safe CPU Z-buffered renderer for 3D RGB-D point clouds & AnyGrasp/GraspNet/OBB 6-DoF grippers."""

    def __init__(self, width: int = 800, height: int = 450) -> None:
        self.width = int(width)
        self.height = int(height)
        self._lock = threading.RLock()
        self._last_render_key: tuple[Any, ...] | None = None
        self._last_render_ts = 0.0
        self._cached_bgr: np.ndarray | None = None

    def close(self) -> None:
        with self._lock:
            self._cached_bgr = None

    def _build_scene_inputs(
        self,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        meta_vg: dict[str, Any],
    ) -> dict[str, Any]:
        alg_cfg = str(meta_vg.get("grasp_algorithm") or "obb").strip().lower()
        vis_snap = belief.get_grasp_vis_snapshot()
        cands = list(belief.grasp_candidates)
        objs = list(belief.detected_objects)
        use_snap = bool(
            vis_snap is not None
            and alg_cfg in ("anygrasp", "graspnet")
            and str(vis_snap.get("algorithm") or "").lower() == alg_cfg
            and isinstance(vis_snap.get("points_xyz"), np.ndarray)
            and len(vis_snap["points_xyz"]) > 0
        )

        pts_out = np.empty((0, 3), dtype=np.float32)
        cols_out = np.empty((0, 3), dtype=np.float32)
        grasp_array = np.empty((0, 17), dtype=np.float64)
        selected_idx = 0
        source_mode = "idle_live"
        in_base_frame = True
        T_cam2base: np.ndarray | None = None

        if use_snap and vis_snap is not None:
            pts_cam = np.asarray(vis_snap["points_xyz"], dtype=np.float64)
            cols_out = np.asarray(vis_snap.get("colors_rgb"), dtype=np.float32)
            T_raw = vis_snap.get("t_cam2base")
            T_cam2base = np.asarray(T_raw, dtype=np.float64).reshape(4, 4) if T_raw is not None else None
            g_arr_raw = vis_snap.get("grasp_array")
            selected_idx = int(vis_snap.get("selected_grasp_idx", 0))
            if _is_valid_transform(T_cam2base):
                assert T_cam2base is not None
                pts_base = (T_cam2base[:3, :3] @ pts_cam.T).T + T_cam2base[:3, 3]
                ws = (
                    np.isfinite(pts_base).all(axis=1)
                    & (pts_base[:, 0] >= -0.05)
                    & (pts_base[:, 0] <= 0.85)
                    & (pts_base[:, 1] >= -0.50)
                    & (pts_base[:, 1] <= 0.50)
                    & (pts_base[:, 2] >= -0.10)
                    & (pts_base[:, 2] <= 0.55)
                )
                if int(np.count_nonzero(ws)) >= 100:
                    pts_base = pts_base[ws]
                    if len(cols_out) == len(ws):
                        cols_out = cols_out[ws]
                pts_out = pts_base.astype(np.float32)
                in_base_frame = True
            else:
                pts_out = (DISPLAY_FLIP_X[:3, :3] @ pts_cam.T).T.astype(np.float32)
                in_base_frame = False
            if isinstance(g_arr_raw, np.ndarray) and g_arr_raw.ndim == 2 and len(g_arr_raw) > 0:
                grasp_array = g_arr_raw.copy()
            source_mode = f"{alg_cfg}_snapshot"
        else:
            max_age = None if getattr(bridge, "mock_sensors", True) else 2.0
            frm = bridge.read_camera("wrist_rgbd", max_age_s=max_age)
            if frm is not None:
                rgb, depth_m, cam_meta = frm
                h, w = depth_m.shape[:2]
                dmin = float(getattr(cam_meta, "depth_valid_min_m", 0.06) or 0.06)
                dmax = float(getattr(cam_meta, "depth_valid_max_m", 1.15) or 1.15)
                valid = np.isfinite(depth_m) & (depth_m > max(0.05, dmin)) & (depth_m < min(1.25, dmax))
                vs, us = np.nonzero(valid)
                if us.size >= 150:
                    max_pts = 26000
                    if us.size > max_pts:
                        step = max(1, us.size // max_pts)
                        us = us[::step]
                        vs = vs[::step]
                    z = depth_m[vs, us].astype(np.float64)
                    fx = max(float(getattr(cam_meta, "fx", 420.0) or 420.0), 1.0)
                    fy = max(float(getattr(cam_meta, "fy", 420.0) or 420.0), 1.0)
                    cx = float(getattr(cam_meta, "cx", w * 0.5))
                    cy = float(getattr(cam_meta, "cy", h * 0.5))
                    x = (us.astype(np.float64) - cx) * z / fx
                    y = (vs.astype(np.float64) - cy) * z / fy
                    pts_cam = np.stack([x, y, z], axis=-1)
                    if rgb is not None and rgb.shape[:2] == (h, w):
                        cols_out = np.clip(rgb[vs, us, :3].astype(np.float32) / 255.0, 0.0, 1.0)
                    else:
                        cols_out = np.full((len(pts_cam), 3), 0.72, dtype=np.float32)

                    flat16 = getattr(cam_meta, "t_cam2base_flat16", None)
                    T_meta = np.asarray(flat16, dtype=np.float64).reshape(4, 4) if flat16 and len(flat16) == 16 else None
                    if _is_valid_transform(T_meta):
                        assert T_meta is not None
                        pts_base = (T_meta[:3, :3] @ pts_cam.T).T + T_meta[:3, 3]
                        ws = (
                            np.isfinite(pts_base).all(axis=1)
                            & (pts_base[:, 0] >= -0.05)
                            & (pts_base[:, 0] <= 0.85)
                            & (pts_base[:, 1] >= -0.50)
                            & (pts_base[:, 1] <= 0.50)
                            & (pts_base[:, 2] >= -0.10)
                            & (pts_base[:, 2] <= 0.55)
                        )
                        if int(np.count_nonzero(ws)) >= 120:
                            pts_base = pts_base[ws]
                            cols_out = cols_out[ws]
                        pts_out = pts_base.astype(np.float32)
                        in_base_frame = True
                    else:
                        pts_out = (DISPLAY_FLIP_X[:3, :3] @ pts_cam.T).T.astype(np.float32)
                        in_base_frame = False

            if cands and in_base_frame:
                grasp_array = _candidates_to_base_grasp_array(cands, max_k=12)
                selected_idx = 0
                source_mode = f"{alg_cfg}_live" if len(pts_out) > 0 else "mock_studio"
            elif len(pts_out) > 0:
                source_mode = "live_rgbd"
            else:
                source_mode = "mock_studio"

        return {
            "alg_cfg": alg_cfg,
            "use_sidecup": bool(meta_vg.get("use_sidecup", False)),
            "pts": pts_out,
            "cols": cols_out,
            "grasp_array": grasp_array,
            "selected_idx": selected_idx,
            "in_base_frame": in_base_frame,
            "t_cam2base": T_cam2base,
            "use_snap": use_snap,
            "source_mode": source_mode,
            "objects": objs,
            "cands": cands,
            "tcp_pos": tuple(float(v) for v in belief.joint_state.tcp_pos_m),
            "target_label": str(
                vis_snap.get("target_label") if use_snap and vis_snap else (meta_vg.get("selected_target") or "")
            ),
        }

    def _build_camera(self, scene_in: dict[str, Any], yaw_deg: float, pitch_deg: float) -> _PerspectiveCamera:
        pts = scene_in["pts"]
        objs = scene_in["objects"]
        in_base = bool(scene_in["in_base_frame"])

        if len(pts) >= 40:
            if objs and in_base:
                focus_pts = np.asarray([o.position_base_m for o in objs[:6]], dtype=np.float64)
                center = np.median(focus_pts, axis=0)
                center[2] = max(0.04, float(center[2]))
            else:
                center = np.median(pts.astype(np.float64), axis=0)
            lo = np.percentile(pts.astype(np.float64), 8, axis=0)
            hi = np.percentile(pts.astype(np.float64), 92, axis=0)
            span = float(np.clip(np.linalg.norm(hi - lo), 0.28, 0.92))
        elif objs:
            focus_pts = np.asarray([o.position_base_m for o in objs], dtype=np.float64)
            center = focus_pts.mean(axis=0)
            center[2] = max(0.05, float(center[2]))
            span = 0.48
        else:
            center = (
                np.array([0.36, 0.0, 0.06], dtype=np.float64)
                if in_base
                else np.array([0.0, 0.0, -0.45], dtype=np.float64)
            )
            span = 0.48

        yaw = math.radians(float(yaw_deg))
        pitch = math.radians(float(np.clip(pitch_deg, 5.0, 88.0)))
        dist = max(0.38, min(0.95, span * 0.95))
        if in_base:
            eye = center + dist * np.array(
                [
                    -math.cos(pitch) * math.cos(yaw),
                    -math.cos(pitch) * math.sin(yaw),
                    math.sin(pitch),
                ],
                dtype=np.float64,
            )
            up = np.array(
                [
                    math.sin(pitch) * math.cos(yaw),
                    math.sin(pitch) * math.sin(yaw),
                    math.cos(pitch),
                ],
                dtype=np.float64,
            )
        else:
            eye = center + dist * np.array(
                [
                    math.sin(yaw) * math.cos(pitch),
                    math.sin(pitch),
                    math.cos(yaw) * math.cos(pitch),
                ],
                dtype=np.float64,
            )
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return _PerspectiveCamera(width=self.width, height=self.height, center=center, eye=eye, up_hint=up, fov_deg=48.0)

    def _collect_mesh_triangles(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        base_bgr: tuple[float, float, float],
        cam: _PerspectiveCamera,
        out_polys: list[tuple[float, np.ndarray, tuple[int, int, int]]],
    ) -> None:
        if len(verts) == 0 or len(tris) == 0:
            return
        u, v, z, valid_v = cam.project_points(verts)
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        ok = valid_v[i0] & valid_v[i1] & valid_v[i2]
        if not np.any(ok):
            return
        i0, i1, i2 = i0[ok], i1[ok], i2[ok]
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1)
        nz = norms > 1e-12
        shade = np.full(len(i0), 0.72, dtype=np.float64)
        if np.any(nz):
            unit_n = normals[nz] / norms[nz, None]
            shade[nz] = 0.42 + 0.58 * np.abs(unit_n @ _LIGHT_DIR)

        z_tri = (z[i0] + z[i1] + z[i2]) / 3.0
        u0, u1, u2 = np.rint(u[i0]).astype(np.int32), np.rint(u[i1]).astype(np.int32), np.rint(u[i2]).astype(np.int32)
        v0i, v1i, v2i = np.rint(v[i0]).astype(np.int32), np.rint(v[i1]).astype(np.int32), np.rint(v[i2]).astype(np.int32)
        w, h = self.width, self.height
        on_screen = (
            (np.maximum(np.maximum(u0, u1), u2) >= 0)
            & (np.minimum(np.minimum(u0, u1), u2) < w)
            & (np.maximum(np.maximum(v0i, v1i), v2i) >= 0)
            & (np.minimum(np.minimum(v0i, v1i), v2i) < h)
        )
        for k in np.flatnonzero(on_screen):
            s = float(shade[k])
            col = (
                int(np.clip(base_bgr[0] * s, 0, 255)),
                int(np.clip(base_bgr[1] * s, 0, 255)),
                int(np.clip(base_bgr[2] * s, 0, 255)),
            )
            poly = np.array([[u0[k], v0i[k]], [u1[k], v1i[k]], [u2[k], v2i[k]]], dtype=np.int32)
            out_polys.append((float(z_tri[k]), poly, col))

    def _extract_grasp_meshes(
        self,
        scene_in: dict[str, Any],
    ) -> list[tuple[np.ndarray, np.ndarray, bool, int]]:
        grasp_arr = scene_in["grasp_array"]
        if not isinstance(grasp_arr, np.ndarray) or len(grasp_arr) == 0:
            return []
        selected_idx = int(scene_in["selected_idx"])
        in_base = bool(scene_in["in_base_frame"])
        meshes_out: list[tuple[np.ndarray, np.ndarray, bool, int]] = []
        if "graspnetAPI" in sys.modules:
            try:
                from graspnetAPI import GraspGroup  # noqa: PLC0415

                gg = GraspGroup(grasp_arr)
                if scene_in["use_snap"]:
                    T_c2b = scene_in["t_cam2base"]
                    if in_base and _is_valid_transform(T_c2b):
                        gg.transform(T_c2b)
                    else:
                        gg.transform(DISPLAY_FLIP_X)
                o3d_meshes = gg[:12].to_open3d_geometry_list()
                for gi, gm in enumerate(o3d_meshes):
                    verts = np.asarray(gm.vertices, dtype=np.float64)
                    tris = np.asarray(gm.triangles, dtype=np.int32)
                    is_best = gi == selected_idx or (selected_idx < 0 and gi == 0)
                    meshes_out.append((verts, tris, is_best, gi))
                return meshes_out
            except Exception:
                pass

        # Fast pure-NumPy 3D gripper path when graspnetAPI is not already imported
        # (avoids >230ms cold import lock / GIL stalls during RT motion streaming).
        T_c2b = scene_in["t_cam2base"]
        T_use = (
            T_c2b
            if (scene_in["use_snap"] and in_base and _is_valid_transform(T_c2b))
            else (DISPLAY_FLIP_X if scene_in["use_snap"] else np.eye(4, dtype=np.float64))
        )
        for gi, row in enumerate(grasp_arr[:12]):
            R_g = row[4:13].reshape(3, 3)
            t_g = row[13:16]
            R_w = T_use[:3, :3] @ R_g
            t_w = T_use[:3, :3] @ t_g + T_use[:3, 3]
            verts, tris = _build_numpy_gripper_verts_tris(R_w, t_w, float(row[1]), float(row[3]))
            is_best = gi == selected_idx or (selected_idx < 0 and gi == 0)
            meshes_out.append((verts, tris, is_best, gi))
        return meshes_out

    def _render_cpu_3d(self, scene_in: dict[str, Any], yaw_deg: float, pitch_deg: float) -> np.ndarray:
        w, h = self.width, self.height
        canvas = np.full((h, w, 3), _DARK_STUDIO_BGR, dtype=np.uint8)
        cam = self._build_camera(scene_in, yaw_deg=yaw_deg, pitch_deg=pitch_deg)
        in_base = bool(scene_in["in_base_frame"])

        # 1. Architectural 5cm dark-studio floor grid & coordinate triad
        if in_base:
            for gx in np.linspace(0.05, 0.60, 12):
                p0 = cam.project_point(np.array([gx, -0.30, 0.0]))
                p1 = cam.project_point(np.array([gx, 0.30, 0.0]))
                if p0 and p1:
                    col = (68, 58, 50) if abs(gx - 0.35) < 0.03 else (44, 38, 33)
                    cv2.line(canvas, p0, p1, col, 1, cv2.LINE_AA)
            for gy in np.linspace(-0.30, 0.30, 13):
                p0 = cam.project_point(np.array([0.05, gy, 0.0]))
                p1 = cam.project_point(np.array([0.60, gy, 0.0]))
                if p0 and p1:
                    col = (68, 58, 50) if abs(gy) < 1e-4 else (44, 38, 33)
                    cv2.line(canvas, p0, p1, col, 1, cv2.LINE_AA)

            o_pt = cam.project_point(np.array([0.05, -0.25, 0.002]))
            if o_pt:
                for vec, bgr in (
                    (np.array([0.11, -0.25, 0.002]), (80, 95, 240)),
                    (np.array([0.05, -0.19, 0.002]), (120, 215, 95)),
                    (np.array([0.05, -0.25, 0.062]), (245, 165, 75)),
                ):
                    tip = cam.project_point(vec)
                    if tip:
                        cv2.line(canvas, o_pt, tip, bgr, 2, cv2.LINE_AA)

        # 2. Vectorized Z-buffered 2x2 splatted 3D RGB-D point cloud
        pts = scene_in["pts"]
        cols = scene_in["cols"]
        if len(pts) > 0:
            u, v, z, valid = cam.project_points(pts)
            ui = np.rint(u).astype(np.int32)
            vi = np.rint(v).astype(np.int32)
            keep = valid & (ui >= 0) & (ui < w - 1) & (vi >= 0) & (vi < h - 1)
            if np.any(keep):
                ui, vi, zk = ui[keep], vi[keep], z[keep]
                order = np.argsort(zk)[::-1]  # back-to-front painter order
                ui = ui[order]
                vi = vi[order]
                if len(cols) == len(pts):
                    bgr_pts = np.clip(cols[keep][order][:, ::-1] * 255.0, 0, 255).astype(np.uint8)
                else:
                    bgr_pts = np.full((len(ui), 3), (212, 190, 172), dtype=np.uint8)
                canvas[vi, ui] = bgr_pts
                canvas[vi, ui + 1] = bgr_pts
                canvas[vi + 1, ui] = bgr_pts
                canvas[vi + 1, ui + 1] = bgr_pts

        # 3. Collect shaded 3D object blocks (when depth is empty) & real GraspGroup 3D parallel-jaw meshes
        polys: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
        objs = scene_in["objects"]
        if len(pts) == 0 and in_base and objs:
            col_map_bgr = {
                "blue": (245, 143, 56),
                "red": (86, 86, 235),
                "green": (138, 198, 42),
                "yellow": (56, 184, 242),
            }
            for o in objs[:10]:
                sx, sy, sz = [max(0.03, float(val)) for val in o.size_3d_m]
                ox, oy, oz = [float(val) for val in o.position_base_m]
                verts_b, tris_b = _box_mesh_verts_tris(
                    np.array([ox - 0.5 * sx, oy - 0.5 * sy, max(0.0, oz - 0.5 * sz)]),
                    np.array([sx, sy, sz]),
                )
                self._collect_mesh_triangles(verts_b, tris_b, col_map_bgr.get(o.color_tag, (188, 158, 140)), cam, polys)

        grasp_meshes = self._extract_grasp_meshes(scene_in)
        n_m = len(grasp_meshes)
        for verts, tris, is_best, gi in grasp_meshes:
            if is_best:
                bgr_base = (140, 235, 22)  # Vivid emerald winner
            else:
                t_rank = gi / max(1, n_m - 1)
                # Cyan (245, 188, 56) -> Warm Amber (56, 170, 235)
                bgr_base = (
                    245.0 - 189.0 * t_rank,
                    188.0 - 18.0 * t_rank,
                    56.0 + 179.0 * t_rank,
                )
            self._collect_mesh_triangles(verts, tris, bgr_base, cam, polys)

        # Sort all shaded 3D polygons back-to-front & rasterize with anti-aliasing
        polys.sort(key=lambda item: item[0], reverse=True)
        for _z_tri, poly, col in polys:
            cv2.fillConvexPoly(canvas, poly, col, cv2.LINE_AA)

        # Annotate detected objects with crisp minimal #id badges
        if in_base and objs:
            for o in objs[:8]:
                pt_lbl = cam.project_point(
                    np.array([float(o.position_base_m[0]), float(o.position_base_m[1]), float(o.position_base_m[2]) + 0.045])
                )
                if pt_lbl and 8 <= pt_lbl[0] < w - 50 and 18 <= pt_lbl[1] < h - 14:
                    cv2.circle(canvas, pt_lbl, 3, (250, 245, 235), -1, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        f"#{o.obj_id} {o.label}",
                        (pt_lbl[0] + 6, pt_lbl[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (236, 240, 248),
                        1,
                        cv2.LINE_AA,
                    )
        return canvas

    def _render_numpy_fallback(self, scene_in: dict[str, Any], yaw_deg: float, pitch_deg: float) -> np.ndarray:
        """Direct CPU perspective renderer alias kept for explicit diagnostic/test invocation."""
        return self._render_cpu_3d(scene_in, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

    def _draw_hud(self, bgr: np.ndarray, scene_in: dict[str, Any]) -> np.ndarray:
        out = bgr
        h, w = out.shape[:2]
        alg = str(scene_in["alg_cfg"]).upper()
        if scene_in["use_sidecup"] and alg != "SIDECUP":
            alg_lbl = f"{alg}+SIDECUP"
        else:
            alg_lbl = alg

        cands = scene_in["cands"]
        n_cands = len(scene_in["grasp_array"]) if scene_in["use_snap"] else len(cands)
        top_score = (
            cands[0].score
            if cands
            else (float(scene_in["grasp_array"][0, 0]) if len(scene_in["grasp_array"]) > 0 else None)
        )
        mode_tag = (
            "3D CLOUD+GRASPS"
            if scene_in["use_snap"]
            else ("LIVE RGB-D 3D" if len(scene_in["pts"]) > 0 else "3D STUDIO")
        )
        tgt_txt = f" · {scene_in['target_label']}" if scene_in["target_label"] else ""
        score_txt = f" · top {top_score:.2f}" if top_score is not None else ""
        hud_txt = f"{mode_tag} | {alg_lbl}{tgt_txt} | {n_cands} grasps{score_txt}"

        (tw, th), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        bx1 = min(w - 12, 16 + tw + 16)
        overlay = out.copy()
        cv2.rectangle(overlay, (12, 12), (bx1, 18 + th + 8), (22, 26, 36), -1)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
        cv2.rectangle(out, (12, 12), (bx1, 18 + th + 8), (58, 68, 88), 1)
        cv2.putText(out, hud_txt, (20, 18 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 242, 250), 1, cv2.LINE_AA)

        # Bottom-left minimal legend pill
        leg_overlay = out.copy()
        cv2.rectangle(leg_overlay, (12, h - 34), (222, h - 12), (22, 26, 36), -1)
        cv2.addWeighted(leg_overlay, 0.72, out, 0.28, 0, out)
        cv2.circle(out, (24, h - 23), 4, (140, 235, 22), -1, cv2.LINE_AA)
        cv2.putText(out, "Best IK", (33, h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 224, 238), 1, cv2.LINE_AA)
        cv2.circle(out, (98, h - 23), 4, (245, 190, 56), -1, cv2.LINE_AA)
        cv2.putText(out, "Top-K", (107, h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 224, 238), 1, cv2.LINE_AA)
        cv2.putText(out, "3D MESH", (162, h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (130, 145, 170), 1, cv2.LINE_AA)
        return out

    def render(
        self,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        *,
        yaw_deg: float,
        pitch_deg: float,
        meta_vg: dict[str, Any] | None = None,
        force: bool = False,
    ) -> np.ndarray:
        meta = meta_vg or {}
        with self._lock:
            snap = belief.get_grasp_vis_snapshot()
            snap_ts = round(float(snap.get("timestamp", 0.0)), 3) if snap else 0.0
            top_gid = belief.grasp_candidates[0].grasp_id if belief.grasp_candidates else ""
            key = (
                round(float(yaw_deg), 1),
                round(float(pitch_deg), 1),
                str(meta.get("grasp_algorithm") or "obb"),
                bool(meta.get("use_sidecup", False)),
                snap_ts,
                len(belief.grasp_candidates),
                top_gid,
                len(belief.detected_objects),
            )
            now = time.monotonic()
            min_live_period = 0.24
            if (
                not force
                and self._cached_bgr is not None
                and key == self._last_render_key
                and (now - self._last_render_ts) < min_live_period
            ):
                return self._cached_bgr

            scene_in = self._build_scene_inputs(bridge, belief, meta)
            frame = self._render_cpu_3d(scene_in, yaw_deg=yaw_deg, pitch_deg=pitch_deg)
            frame = self._draw_hud(frame, scene_in)
            self._last_render_key = key
            self._last_render_ts = now
            self._cached_bgr = frame
            return frame
