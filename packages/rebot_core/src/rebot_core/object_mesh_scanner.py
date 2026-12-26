"""RGB-D Object Mesh Scanner for FoundationPose 6D tracking.

Supports two metric reconstruction modes saving OBB-centered, vertex-colored
triangle meshes (.obj + .ply) into `workers/foundationpose/assets/meshes/`:
  1. `multiview`: Fuse 3-6 captured RGB-D + FK×hand-eye viewpoints using
     foreground mask extraction, table-plane removal, Open3D multi-scale ICP
     alignment, voxel downsampling, and Poisson surface reconstruction (with
     density trimming & closed bottom cap).
  2. `single_fast`: Reconstruct a quick watertight metric mesh from the single
     current RGB-D frame + mask using back-projection mirroring / table extrusion.
"""

from __future__ import annotations

import base64
import json
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_contracts.env_guard import get_hub_root

DEFAULT_MESH_OUTPUT_DIR = get_hub_root() / "workers" / "foundationpose" / "assets" / "meshes"


def _sanitize_mesh_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", str(raw or "").strip()).strip("_")
    if not cleaned:
        cleaned = f"scanned_obj_{int(time.time()) % 100000}"
    # Keep ASCII-safe filename for FoundationPose CLI / HTTP headers while preserving user label
    ascii_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", cleaned).strip("_")
    return ascii_name or f"scanned_obj_{int(time.time()) % 100000}"


def _compute_K_T(meta: Any) -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[meta.fx, 0.0, meta.cx], [0.0, meta.fy, meta.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(K).all() or min(float(meta.fx), float(meta.fy)) <= 0.0:
        raise ValueError("相机内参无效，无法执行 3D 扫描建模")
    if not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-3):
        raise ValueError("相机外参无效，请确认已完成手眼标定")
    return K, T


def _segment_foreground_mask(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    *,
    target_label: str = "",
    target_uv: tuple[float, float] | None = None,
    conf: float = 0.25,
) -> tuple[np.ndarray, str]:
    """Return foreground uint8 mask (0/255) and label via YOLOE or depth-center fallback."""
    h, w = depth_m.shape[:2]
    # 1. Try YOLOE-26l-seg when available
    try:
        from rebot_perception_plugins.yoloe_detector import get_yoloe_detector

        labels = (
            [target_label.strip().lower()]
            if target_label.strip()
            else ["bottle", "cup", "mug", "can", "box", "block", "toy", "ball", "apple", "orange", "object"]
        )
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        dets = get_yoloe_detector().predict(bgr, labels, float(conf), input_is_rgb=False)
        if dets:
            chosen = dets[0]
            if target_uv is not None:
                px, py = float(target_uv[0]) * w, float(target_uv[1]) * h
                best_d = float("inf")
                for d in dets:
                    m = d["mask"].astype(bool)
                    ys, xs = np.nonzero(m)
                    if ys.size == 0:
                        continue
                    dist = float(np.hypot(xs.mean() - px, ys.mean() - py))
                    if dist < best_d:
                        best_d = dist
                        chosen = d
            else:
                chosen = max(dets, key=lambda d: float(d.get("confidence", 0.0)))
            return (chosen["mask"].astype(np.uint8) * 255), str(chosen.get("label") or target_label or "object")
    except Exception:
        pass

    # 2. Geometric fallback: local depth ROI around clicked UV (or center)
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(np.clip((target_uv[0] if target_uv else 0.5) * w, 0, w - 1))
    cy = int(np.clip((target_uv[1] if target_uv else 0.5) * h, 0, h - 1))
    r = max(24, min(h, w) // 5)
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r), min(w, cx + r)
    patch = depth_m[y0:y1, x0:x1]
    valid = np.isfinite(patch) & (patch > 0.08) & (patch < 1.2)
    if np.count_nonzero(valid) >= 40:
        z_med = float(np.median(patch[valid]))
        fg = valid & (np.abs(patch - z_med) <= 0.14)
        mask[y0:y1, x0:x1] = fg.astype(np.uint8) * 255
    return mask, (target_label.strip() or "object")


def _extract_object_cloud_base(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    mask_u8: np.ndarray,
    *,
    table_z_m: float = 0.0,
    strip_table_band_m: float = 0.012,
    max_depth_m: float = 1.2,
    min_depth_m: float = 0.08,
    max_mask_area_frac: float = 0.45,
    anchor_center_base: np.ndarray | None = None,
    cluster_max_dist_m: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project masked depth pixels into metric base-frame points (N,3) and RGB colors (N,3) in [0,1].

    Hardened against tabletop-merging blobs:
      - Rejects masks covering >45% of the frame (background/desk mis-segmentation).
      - Strips tabletop Z band (`table_z_m + 0.012 m`) + RANSAC dominant horizontal plane.
      - Runs Open3D DBSCAN dominant-cluster isolation anchored near the clicked ray / median center.
    """
    h, w = depth_m.shape[:2]
    mask_bool = mask_u8 > 127
    area_frac = float(np.count_nonzero(mask_bool)) / float(max(1, h * w))
    if area_frac > max_mask_area_frac:
        raise ValueError(
            f"分割掩码面积过大（占比 {area_frac * 100:.1f}% > {max_mask_area_frac * 100:.0f}%），疑似把桌面误当成目标，请重新点选物体中心或输入更具体的类别"
        )
    valid = mask_bool & np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    vs, us = np.nonzero(valid)
    if vs.size < 30:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    z = depth_m[vs, us].astype(np.float64)
    x = (us.astype(np.float64) - K[0, 2]) * z / K[0, 0]
    y = (vs.astype(np.float64) - K[1, 2]) * z / K[1, 1]
    pts_cam = np.stack((x, y, z), axis=1)
    pts_base = (pts_cam @ T_cam2base[:3, :3].T) + T_cam2base[:3, 3]
    cols = rgb_u8[vs, us].astype(np.float64) / 255.0

    # 1. Remove known table-plane height residuals
    if float(np.percentile(pts_base[:, 2], 95)) > table_z_m + strip_table_band_m + 0.012:
        keep = pts_base[:, 2] >= (table_z_m + strip_table_band_m)
        if np.count_nonzero(keep) >= 30:
            pts_base = pts_base[keep]
            cols = cols[keep]

    # 2. Optional RANSAC horizontal plane stripping (catches tilted/slightly miscalibrated tabletop)
    if len(pts_base) >= 180:
        try:
            import open3d as o3d

            z_span = float(np.percentile(pts_base[:, 2], 95) - np.percentile(pts_base[:, 2], 5))
            if z_span > 0.025:
                pcd_tmp = o3d.geometry.PointCloud()
                pcd_tmp.points = o3d.utility.Vector3dVector(pts_base.astype(np.float64))
                plane_model, inliers = pcd_tmp.segment_plane(
                    distance_threshold=0.008, ransac_n=3, num_iterations=60
                )
                n_vec = np.asarray(plane_model[:3], dtype=np.float64)
                inlier_frac = len(inliers) / float(max(1, len(pts_base)))
                # Strip only if it is a horizontal plane sitting near the bottom of the cloud
                if abs(float(n_vec[2])) > 0.85 and 0.25 <= inlier_frac <= 0.85:
                    inl_arr = np.zeros(len(pts_base), dtype=bool)
                    inl_arr[inliers] = True
                    plane_z_med = float(np.median(pts_base[inl_arr, 2]))
                    cloud_z_p20 = float(np.percentile(pts_base[:, 2], 20))
                    if plane_z_med <= cloud_z_p20 + 0.015 and np.count_nonzero(~inl_arr) >= 40:
                        pts_base = pts_base[~inl_arr]
                        cols = cols[~inl_arr]
        except Exception:
            pass

    # 3. DBSCAN dominant cluster isolation anchored to clicked UV ray / median center
    if len(pts_base) >= 60:
        try:
            import open3d as o3d

            pcd_c = o3d.geometry.PointCloud()
            pcd_c.points = o3d.utility.Vector3dVector(pts_base.astype(np.float64))
            labels = np.asarray(pcd_c.cluster_dbscan(eps=0.022, min_points=8, print_progress=False))
            uniq, counts = np.unique(labels[labels >= 0], return_counts=True)
            if uniq.size > 0:
                ref_c = (
                    np.asarray(anchor_center_base, dtype=np.float64).reshape(3)
                    if anchor_center_base is not None
                    else np.median(pts_base, axis=0)
                )
                best_lbl = int(uniq[int(np.argmax(counts))])
                if uniq.size > 1:
                    best_score = -1e9
                    for lbl, cnt in zip(uniq, counts):
                        c_pts = pts_base[labels == lbl]
                        c_med = np.median(c_pts, axis=0)
                        dist = float(np.linalg.norm(c_med - ref_c))
                        if dist > cluster_max_dist_m:
                            continue
                        score = float(cnt) - 400.0 * dist
                        if score > best_score:
                            best_score = score
                            best_lbl = int(lbl)
                keep_c = labels == best_lbl
                if np.count_nonzero(keep_c) >= 30:
                    pts_base = pts_base[keep_c]
                    cols = cols[keep_c]
        except Exception:
            pass

    # 4. Reject residual depth outliers via median radial distance
    if len(pts_base) >= 40:
        med = np.median(pts_base, axis=0)
        dists = np.linalg.norm(pts_base - med, axis=1)
        thr = max(0.06, min(cluster_max_dist_m * 1.15, float(np.percentile(dists, 90)) * 1.45))
        keep = dists <= thr
        if np.count_nonzero(keep) >= 30:
            pts_base = pts_base[keep]
            cols = cols[keep]
    return pts_base, cols


def _project_base_to_uv(
    point_base: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    img_hw: tuple[int, int],
) -> tuple[float, float] | None:
    """Project a metric base-frame 3D point into normalized image UV coordinates [0, 1]."""
    p_b = np.asarray(point_base, dtype=np.float64).reshape(3)
    p_cam = T_cam2base[:3, :3].T @ (p_b - T_cam2base[:3, 3])
    if not np.isfinite(p_cam).all() or float(p_cam[2]) <= 0.05:
        return None
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    h, w = int(img_hw[0]), int(img_hw[1])
    if w <= 0 or h <= 0:
        return None
    un, vn = u / float(w), v / float(h)
    if not (-0.05 <= un <= 1.05 and -0.05 <= vn <= 1.05):
        return None
    return (float(np.clip(un, 0.0, 1.0)), float(np.clip(vn, 0.0, 1.0)))


def _transfer_vertex_colors(mesh: Any, pcd: Any) -> None:
    """Fast vectorized nearest-neighbor vertex color transfer (scipy cKDTree with O3D fallback)."""
    import open3d as o3d

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.size == 0:
        return
    src_pts = np.asarray(pcd.points, dtype=np.float64)
    src_cols = np.asarray(pcd.colors, dtype=np.float64)
    if src_pts.size == 0 or src_cols.size == 0:
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.full_like(verts, 0.72))
        return
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(src_pts)
        _, idx = tree.query(verts, k=1)
        vcols = src_cols[np.asarray(idx, dtype=np.int64)]
    except Exception:
        o3d_tree = o3d.geometry.KDTreeFlann(pcd)
        vcols = np.zeros_like(verts)
        for i in range(len(verts)):
            _, idx, _ = o3d_tree.search_knn_vector_3d(verts[i], 1)
            vcols[i] = src_cols[idx[0]]
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vcols, 0.0, 1.0))


def _render_mesh_preview_b64(mesh: Any, extents_m: np.ndarray | None = None) -> str:
    """Render a headless 2-panel (front-iso + top-iso) 480x240 JPEG preview via NumPy + OpenCV."""
    try:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        if verts.size == 0:
            return ""
        # Subsample vertices for fast rendering
        max_pts = 3500
        if len(verts) > max_pts:
            step = max(1, len(verts) // max_pts)
            idx_s = np.arange(0, len(verts), step, dtype=np.int64)[:max_pts]
        else:
            idx_s = np.arange(len(verts), dtype=np.int64)
        pts = verts[idx_s]
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts):
            cols_rgb = np.clip(np.asarray(mesh.vertex_colors, dtype=np.float64)[idx_s], 0.0, 1.0)
        else:
            cols_rgb = np.full((len(pts), 3), 0.74, dtype=np.float64)
        cols_bgr = (cols_rgb[:, ::-1] * 255.0).astype(np.uint8)

        center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        pts_c = pts - center
        if extents_m is None:
            extents_m = pts.max(axis=0) - pts.min(axis=0)
        ext = np.asarray(extents_m, dtype=np.float64).reshape(3)
        span = max(float(np.max(ext)), 1e-4)

        canvas = np.full((240, 480, 3), (26, 30, 36), dtype=np.uint8)

        def _rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
            y = np.deg2rad(yaw_deg)
            p = np.deg2rad(pitch_deg)
            cy, sy = np.cos(y), np.sin(y)
            cp, sp = np.cos(p), np.sin(p)
            rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
            return rx @ rz

        panels = [
            (120, 128, "Front-Iso", _rot(35.0, -65.0)),
            (360, 128, "Top-Iso", _rot(15.0, -18.0)),
        ]
        tris = np.asarray(mesh.triangles, dtype=np.int64)
        scale_px = 140.0 / span
        for cx_p, cy_p, title, R in panels:
            p_rot = pts_c @ R.T
            order = np.argsort(p_rot[:, 2])  # painter order back-to-front
            u = np.rint(cx_p + p_rot[:, 0] * scale_px).astype(np.int32)
            v = np.rint(cy_p - p_rot[:, 1] * scale_px).astype(np.int32)
            # Subtle wireframe edges on coarse meshes
            if 0 < len(tris) <= 600 and len(verts) == len(pts):
                for tri in tris[:: max(1, len(tris) // 250)]:
                    a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                    cv2.line(canvas, (u[a], v[a]), (u[b], v[b]), (75, 92, 108), 1, cv2.LINE_AA)
                    cv2.line(canvas, (u[b], v[b]), (u[c], v[c]), (75, 92, 108), 1, cv2.LINE_AA)
            for i in order:
                ui, vi = int(u[i]), int(v[i])
                if 0 <= ui < 480 and 0 <= vi < 240:
                    if (cx_p < 240 and ui < 240) or (cx_p >= 240 and ui >= 240):
                        bgr = tuple(int(c) for c in cols_bgr[i])
                        cv2.circle(canvas, (ui, vi), 2, bgr, -1)
            cv2.putText(canvas, title, (cx_p - 108, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (195, 208, 222), 1, cv2.LINE_AA)

        cv2.line(canvas, (240, 0), (240, 240), (54, 62, 74), 1)
        dim_txt = f"{ext[0]*100:.1f} x {ext[1]*100:.1f} x {ext[2]*100:.1f} cm  ({len(tris)} tris)"
        cv2.rectangle(canvas, (0, 214), (480, 240), (18, 22, 27), -1)
        cv2.putText(canvas, dim_txt, (12, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 230, 180), 1, cv2.LINE_AA)
        ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""
    except Exception:
        return ""


def _render_mask_thumb_b64(
    rgb_u8: np.ndarray,
    mask_u8: np.ndarray,
    *,
    width: int = 160,
    label: str = "",
) -> str:
    """Render a compact mask-overlay thumbnail JPEG (base64) for per-view scan inspection."""
    try:
        vis = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        m_bool = mask_u8 > 127
        if np.any(m_bool):
            green = np.zeros_like(vis)
            green[:, :] = (80, 220, 60)
            vis[m_bool] = cv2.addWeighted(vis[m_bool], 0.45, green[m_bool], 0.55, 0)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (60, 255, 90), 2)
        if vis.shape[1] > width:
            th = max(1, int(round(vis.shape[0] * width / float(vis.shape[1]))))
            vis = cv2.resize(vis, (width, th), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(vis, label[:16], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 255, 235), 1, cv2.LINE_AA)
        ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""
    except Exception:
        return ""


def _build_mesh_from_cloud(
    pts_base: np.ndarray,
    cols: np.ndarray,
    *,
    mode: str = "multiview",
    table_z_m: float = 0.0,
    anchor_center_base: np.ndarray | None = None,
) -> tuple[Any, np.ndarray]:
    """Reconstruct a metric OBB-centered colored Open3D TriangleMesh and return (mesh, extents_m)."""
    import open3d as o3d

    if len(pts_base) < 40:
        raise ValueError(f"有效目标点云过少（{len(pts_base)} 点 < 40），请靠近目标或确认分割掩码")

    # Pre-Poisson radial guard: drop stray single-frame background points > 18 cm from center
    ref_c = (
        np.asarray(anchor_center_base, dtype=np.float64).reshape(3)
        if anchor_center_base is not None
        else np.median(pts_base, axis=0)
    )
    dists_rad = np.linalg.norm(pts_base - ref_c, axis=1)
    keep_rad = dists_rad <= 0.18
    if np.count_nonzero(keep_rad) >= 40:
        pts_base = pts_base[keep_rad]
        cols = cols[keep_rad]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_base.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0).astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=0.0025)
    if len(pcd.points) >= 40:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=1.8)
    pts = np.asarray(pcd.points, dtype=np.float64)
    clrs = np.asarray(pcd.colors, dtype=np.float64)
    if len(pts) < 30:
        raise ValueError("去噪后有效目标点云不足，请补充视角或调整检测框")

    if mode == "single_fast":
        # Complete back surface & bottom face assuming tabletop symmetry for single-view quick models
        p05_z = float(np.percentile(pts[:, 2], 5))
        z_span = float(np.percentile(pts[:, 2], 95) - p05_z)
        if 0.0 <= (p05_z - table_z_m) <= 0.12:
            z_floor = float(table_z_m)
        else:
            z_floor = float(p05_z - max(0.025, min(0.08, z_span * 0.5 + 0.03)))
        center_xy = np.median(pts[:, :2], axis=0)
        mirrored_pts = pts.copy()
        mirrored_pts[:, :2] = 2.0 * center_xy - pts[:, :2]
        bottom_pts = pts.copy()
        bottom_pts[:, 2] = z_floor + 0.001
        pts_aug = np.vstack([pts, mirrored_pts, bottom_pts])
        clrs_aug = np.vstack([clrs, clrs, clrs * 0.85])
        pcd_aug = o3d.geometry.PointCloud()
        pcd_aug.points = o3d.utility.Vector3dVector(pts_aug)
        pcd_aug.colors = o3d.utility.Vector3dVector(np.clip(clrs_aug, 0.0, 1.0))
        pcd = pcd_aug.voxel_down_sample(voxel_size=0.003)

    # Center cloud at metric OBB origin so FoundationPose tracks around the geometric center
    pts_c = np.asarray(pcd.points, dtype=np.float64)
    center = np.mean(pts_c, axis=0)
    pcd.translate(-center)

    # Estimate oriented normals pointing outward from the cloud centroid
    bbox_span = float(np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound()))
    normal_r = max(0.008, min(0.035, bbox_span * 0.12))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_r, max_nn=30)
    )
    normals = np.asarray(pcd.normals, dtype=np.float64)
    vecs = np.asarray(pcd.points, dtype=np.float64)
    flip = np.sum(normals * vecs, axis=1) < 0.0
    normals[flip] *= -1.0
    pcd.normals = o3d.utility.Vector3dVector(normals)

    # Try Poisson reconstruction first; fall back to convex hull on sparse/planar clouds
    mesh: Any = None
    try:
        # The Open3D Poisson default spawns one worker per logical CPU
        # even for a small tabletop scan. Bound work without reducing depth.
        mesh_p, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=7 if mode == "multiview" else 6, scale=1.08, n_threads=2
        )
        dens = np.asarray(densities, dtype=np.float64)
        if dens.size > 0 and len(mesh_p.triangles) >= 24:
            cutoff = float(np.quantile(dens, 0.06))
            mesh_p.remove_vertices_by_mask(dens < cutoff)
            # Decimate BEFORE color transfer for <1s mesh build instead of 13-15s
            if len(mesh_p.triangles) > 6000:
                mesh_p = mesh_p.simplify_quadric_decimation(target_number_of_triangles=4500)
            _transfer_vertex_colors(mesh_p, pcd)
            if len(mesh_p.triangles) >= 24:
                mesh = mesh_p
    except Exception:
        mesh = None

    if mesh is None or len(mesh.triangles) < 24:
        hull, _ = pcd.compute_convex_hull()
        hull.compute_vertex_normals()
        _transfer_vertex_colors(hull, pcd)
        mesh = hull

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    # Simplify overly dense meshes for crisp 30 Hz FoundationPose CUDA rasterization
    if len(mesh.triangles) > 8000:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=6000)
    mesh.compute_vertex_normals()

    extents = np.asarray(mesh.get_max_bound() - mesh.get_min_bound(), dtype=np.float64)
    return mesh, extents


@dataclass
class ScannedView:
    rgb_u8: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_cam2base: np.ndarray
    mask_u8: np.ndarray
    label: str
    points_base: np.ndarray
    colors: np.ndarray
    timestamp: float
    view_id: int = 0
    centroid_base: np.ndarray | None = None
    extents_cm: list[float] | None = None
    thumb_jpeg_b64: str = ""


class ObjectMeshScanner:
    """Session manager for multi-view and single-view RGB-D object CAD mesh scanning."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = Path(output_dir or DEFAULT_MESH_OUTPUT_DIR)
        self._lock = threading.RLock()
        self._views: list[ScannedView] = []
        self._next_view_id = 1
        self._last_build: dict[str, Any] | None = None

    def preview_mask(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        meta: Any,
        *,
        target_label: str = "",
        target_uv: tuple[float, float] | None = None,
        conf: float = 0.25,
        table_z_m: float = 0.0,
    ) -> dict[str, Any]:
        """Preview foreground segmentation overlay + metric extent check before scanning."""
        K, T = _compute_K_T(meta)
        h, w = depth_m.shape[:2]
        mask_u8, det_label = _segment_foreground_mask(
            rgb_u8, depth_m, target_label=target_label, target_uv=target_uv, conf=conf
        )
        area_pct = round(100.0 * float(np.count_nonzero(mask_u8 > 127)) / float(max(1, h * w)), 2)

        # Render green translucent overlay on top of BGR image for quick UI check
        vis = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        m_bool = mask_u8 > 127
        if np.any(m_bool):
            green = np.zeros_like(vis)
            green[:, :] = (80, 220, 60)
            vis[m_bool] = cv2.addWeighted(vis[m_bool], 0.45, green[m_bool], 0.55, 0)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (60, 255, 90), 2)
        if target_uv is not None:
            px = int(np.clip(float(target_uv[0]) * w, 0, w - 1))
            py = int(np.clip(float(target_uv[1]) * h, 0, h - 1))
            cv2.drawMarker(vis, (px, py), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)

        extents_cm: list[float] = []
        valid_points = 0
        size_ok = False
        reason = ""
        try:
            pts, _ = _extract_object_cloud_base(
                rgb_u8, depth_m, K, T, mask_u8, table_z_m=table_z_m
            )
            valid_points = int(len(pts))
            if valid_points >= 30:
                p_min = np.percentile(pts, 2, axis=0)
                p_max = np.percentile(pts, 98, axis=0)
                ext = np.maximum(0.0, p_max - p_min)
                extents_cm = [round(float(v) * 100.0, 2) for v in ext.tolist()]
                max_cm = max(extents_cm)
                if max_cm < 1.5:
                    reason = f"目标过小（最大边 {max_cm:.1f} cm < 1.5 cm），请靠近或确认深度"
                elif max_cm > 30.0:
                    reason = f"目标尺寸异常偏大（最大边 {max_cm:.1f} cm > 30 cm），疑似混入桌面背景"
                else:
                    size_ok = True
            else:
                reason = f"有效目标点云不足（{valid_points} 点 < 30），请重新点选"
        except Exception as exc:
            reason = str(exc)

        thumb_w = 480
        if vis.shape[1] > thumb_w:
            th = max(1, int(round(vis.shape[0] * thumb_w / float(vis.shape[1]))))
            vis = cv2.resize(vis, (thumb_w, th), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""
        return {
            "ok": True,
            "label": det_label,
            "mask_area_pct": area_pct,
            "valid_points": valid_points,
            "extents_cm": extents_cm,
            "size_ok": size_ok,
            "reason": reason,
            "overlay_jpeg_b64": b64,
        }

    def capture_frame(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        meta: Any,
        *,
        target_label: str = "",
        target_uv: tuple[float, float] | None = None,
        mask_u8: np.ndarray | None = None,
        table_z_m: float = 0.0,
        conf: float = 0.25,
        force_uv: bool = False,
    ) -> dict[str, Any]:
        K, T = _compute_K_T(meta)
        with self._lock:
            existing_centroids = [
                v.centroid_base if v.centroid_base is not None else np.median(v.points_base, axis=0)
                for v in self._views
            ]
            has_existing = bool(existing_centroids)
            anchor_center_base = (
                np.median(np.vstack(existing_centroids), axis=0) if has_existing else None
            )

        # For View 2..N, reproject the anchored 3D object center into the current camera via FK*handeye
        # instead of blindly reusing a stale View 1 pixel coordinate!
        eff_uv = target_uv
        if has_existing and anchor_center_base is not None and not force_uv:
            proj_uv = _project_base_to_uv(anchor_center_base, K, T, depth_m.shape[:2])
            if proj_uv is not None:
                eff_uv = proj_uv
            else:
                eff_uv = None

        if mask_u8 is None:
            mask_u8, det_label = _segment_foreground_mask(
                rgb_u8, depth_m, target_label=target_label, target_uv=eff_uv, conf=conf
            )
        else:
            det_label = target_label.strip() or "object"
        pts, cols = _extract_object_cloud_base(
            rgb_u8,
            depth_m,
            K,
            T,
            mask_u8,
            table_z_m=table_z_m,
            anchor_center_base=anchor_center_base,
        )
        if len(pts) < 30:
            raise ValueError(
                f"当前视角未提取到足够目标点云（仅 {len(pts)} 点），请将目标置于画面中央并确保深度有效"
            )
        p_min = np.percentile(pts, 2, axis=0)
        p_max = np.percentile(pts, 98, axis=0)
        ext_cm = [round(float(v) * 100.0, 2) for v in np.maximum(0.0, p_max - p_min).tolist()]
        max_cm = max(ext_cm)
        if max_cm < 1.5:
            raise ValueError(
                f"当前视角目标过小（{'×'.join(f'{x:.1f}' for x in ext_cm)} cm，最大边 < 1.5 cm），请靠近物体或重新预览掩码"
            )
        if max_cm > 30.0:
            raise ValueError(
                f"当前视角尺寸异常偏大（{'×'.join(f'{x:.1f}' for x in ext_cm)} cm，最大边 > 30 cm），疑似框入桌面背景，本帧已拒收"
            )
        view_centroid = np.median(pts, axis=0)
        if has_existing and anchor_center_base is not None:
            dist_m = float(np.linalg.norm(view_centroid - anchor_center_base))
            if dist_m > 0.10:
                raise ValueError(
                    f"新视角目标中心偏离首帧 {dist_m * 100.0:.1f} cm（上限 10 cm），疑似框到了桌面或其他物体，请对准原物体重新采集"
                )
        with self._lock:
            vid = self._next_view_id
            self._next_view_id += 1
        thumb_b64 = _render_mask_thumb_b64(rgb_u8, mask_u8, width=160, label=f"#{vid} {det_label}")
        view = ScannedView(
            rgb_u8=rgb_u8.copy(),
            depth_m=depth_m.copy(),
            K=K.copy(),
            T_cam2base=T.copy(),
            mask_u8=mask_u8.copy(),
            label=det_label,
            points_base=pts,
            colors=cols,
            timestamp=time.time(),
            view_id=vid,
            centroid_base=view_centroid,
            extents_cm=ext_cm,
            thumb_jpeg_b64=thumb_b64,
        )
        with self._lock:
            self._views.append(view)
            count = len(self._views)
            total_pts = sum(len(v.points_base) for v in self._views)
        return {
            "ok": True,
            "view_id": vid,
            "captured_views": count,
            "view_points": int(len(pts)),
            "total_points": int(total_pts),
            "extents_cm": ext_cm,
            "thumb_jpeg_b64": thumb_b64,
            "label": det_label,
            "status": self.status_dict(),
        }

    def delete_view(self, view_id: int) -> dict[str, Any]:
        """Remove a single captured view by its view_id."""
        with self._lock:
            before = len(self._views)
            self._views = [v for v in self._views if int(v.view_id) != int(view_id)]
            removed = before - len(self._views)
        return {"ok": True, "removed": removed, "status": self.status_dict()}

    def clear(self) -> dict[str, Any]:
        with self._lock:
            self._views.clear()
        return {"ok": True, "status": self.status_dict()}

    def _fuse_multiview_clouds(self, views: list[ScannedView]) -> tuple[np.ndarray, np.ndarray]:
        import open3d as o3d

        ref_pts = views[0].points_base
        ref_cols = views[0].colors
        ref_pcd = o3d.geometry.PointCloud()
        ref_pcd.points = o3d.utility.Vector3dVector(ref_pts)
        ref_pcd.colors = o3d.utility.Vector3dVector(ref_cols)
        ref_pcd = ref_pcd.voxel_down_sample(0.003)

        all_pts = [np.asarray(ref_pcd.points, dtype=np.float64)]
        all_cols = [np.asarray(ref_pcd.colors, dtype=np.float64)]

        for v in views[1:]:
            src = o3d.geometry.PointCloud()
            src.points = o3d.utility.Vector3dVector(v.points_base)
            src.colors = o3d.utility.Vector3dVector(v.colors)
            src = src.voxel_down_sample(0.003)
            if len(src.points) >= 40 and len(ref_pcd.points) >= 40:
                try:
                    reg = o3d.pipelines.registration.registration_icp(
                        src,
                        ref_pcd,
                        max_correspondence_distance=0.025,
                        init=np.eye(4, dtype=np.float64),
                        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
                    )
                    # Only apply small refinement corrections (<3.5 cm) so noisy frames can't diverge
                    if (
                        reg.fitness >= 0.25
                        and float(np.linalg.norm(reg.transformation[:3, 3])) <= 0.035
                    ):
                        src.transform(reg.transformation)
                except Exception:
                    pass
            all_pts.append(np.asarray(src.points, dtype=np.float64))
            all_cols.append(np.asarray(src.colors, dtype=np.float64))
            ref_pcd += src
            ref_pcd = ref_pcd.voxel_down_sample(0.003)

        return np.vstack(all_pts), np.vstack(all_cols)

    def build_mesh(
        self,
        name: str,
        *,
        mode: str = "multiview",
        table_z_m: float = 0.0,
        single_frame: tuple[np.ndarray, np.ndarray, Any] | None = None,
        target_label: str = "",
        target_uv: tuple[float, float] | None = None,
        conf: float = 0.25,
    ) -> dict[str, Any]:
        import open3d as o3d

        mode_norm = "single_fast" if str(mode).strip().lower() == "single_fast" else "multiview"
        mesh_stem = _sanitize_mesh_name(name)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        anchor_center_base: np.ndarray | None = None
        if mode_norm == "single_fast":
            if single_frame is None:
                with self._lock:
                    if not self._views:
                        raise ValueError("未提供当前相机帧且无已采集视角")
                    v = self._views[-1]
                    pts, cols, label_used = v.points_base, v.colors, v.label
                    anchor_center_base = (
                        v.centroid_base if v.centroid_base is not None else np.median(pts, axis=0)
                    )
            else:
                rgb_u8, depth_m, meta = single_frame
                K, T = _compute_K_T(meta)
                mask_u8, label_used = _segment_foreground_mask(
                    rgb_u8, depth_m, target_label=target_label, target_uv=target_uv, conf=conf
                )
                pts, cols = _extract_object_cloud_base(
                    rgb_u8, depth_m, K, T, mask_u8, table_z_m=table_z_m
                )
                if len(pts) >= 30:
                    anchor_center_base = np.median(pts, axis=0)
            views_used = 1
        else:
            with self._lock:
                views = list(self._views)
            if not views:
                raise ValueError("请先拖动或切换角度至少采集 1 帧视角（推荐 3~6 帧）")
            cents = [
                v.centroid_base if v.centroid_base is not None else np.median(v.points_base, axis=0)
                for v in views
            ]
            anchor_center_base = np.median(np.vstack(cents), axis=0)
            if len(views) == 1:
                pts, cols = views[0].points_base, views[0].colors
                mode_norm = "single_fast"
            else:
                pts, cols = self._fuse_multiview_clouds(views)
            label_used = views[0].label
            views_used = len(views)

        mesh, extents = _build_mesh_from_cloud(
            pts, cols, mode=mode_norm, table_z_m=table_z_m, anchor_center_base=anchor_center_base
        )
        max_extent_m = float(np.max(extents))
        ext_cm_str = "×".join(f"{float(x) * 100.0:.1f}" for x in extents.tolist())
        if max_extent_m < 0.015:
            raise ValueError(
                f"重建网格过小（{ext_cm_str} cm，最大边 < 1.5 cm），请靠近物体并先点击「预览分割掩码」确认"
            )
        if max_extent_m > 0.30:
            raise ValueError(
                f"重建网格异常偏大（{ext_cm_str} cm，最大边 > 30 cm），疑似混入桌面背景！请先点击「预览分割掩码」确认只框住了目标物体"
            )
        obj_path = self.output_dir / f"{mesh_stem}.obj"
        ply_path = self.output_dir / f"{mesh_stem}.ply"
        meta_path = self.output_dir / f"{mesh_stem}.scan.json"

        o3d.io.write_triangle_mesh(str(obj_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        o3d.io.write_triangle_mesh(str(ply_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        preview_b64 = _render_mesh_preview_b64(mesh, extents)
        result = {
            "ok": True,
            "name": mesh_stem,
            "label": label_used,
            "mode": mode_norm,
            "views_used": views_used,
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.triangles)),
            "extents_m": [round(float(x), 4) for x in extents.tolist()],
            "extents_cm": [round(float(x) * 100.0, 2) for x in extents.tolist()],
            "obj_path": str(obj_path.resolve()),
            "ply_path": str(ply_path.resolve()),
            "preview_jpeg_b64": preview_b64,
            "created_at": time.time(),
        }
        try:
            meta_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        with self._lock:
            self._last_build = result
        return {**result, "status": self.status_dict()}

    def import_mesh(
        self,
        name: str,
        filename: str,
        *,
        file_bytes: bytes | None = None,
        source_path: str | None = None,
        unit: str = "auto",
    ) -> dict[str, Any]:
        """Import an external .obj/.ply/.stl/.glb mesh with auto mm/cm/m scaling and centering."""
        import open3d as o3d

        suffix = Path(filename or source_path or "mesh.obj").suffix.lower()
        if suffix not in (".obj", ".ply", ".stl", ".glb"):
            raise ValueError(f"不支持的网格格式 {suffix!r}（仅支持 .obj / .ply / .stl / .glb）")
        mesh_stem = _sanitize_mesh_name(name or Path(filename or source_path or "imported").stem)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        tmp_file: Path | None = None
        try:
            if file_bytes is not None:
                if not file_bytes:
                    raise ValueError("上传的网格文件为空")
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(file_bytes)
                    tmp_file = Path(tf.name)
                load_path = tmp_file
            elif source_path:
                load_path = Path(source_path).expanduser().resolve()
                if not load_path.is_file():
                    raise ValueError(f"未找到网格文件: {load_path}")
            else:
                raise ValueError("未提供上传文件内容或文件路径")

            mesh = o3d.io.read_triangle_mesh(str(load_path))
            if mesh.is_empty() or len(mesh.triangles) < 4:
                # Fallback via trimesh (e.g., .glb or multi-part scenes)
                import trimesh

                tm = trimesh.load(str(load_path), force="mesh")
                if tm is None or len(getattr(tm, "faces", ())) < 4:
                    raise ValueError("网格文件为空或不包含有效三角面片")
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(np.asarray(tm.vertices, dtype=np.float64))
                mesh.triangles = o3d.utility.Vector3iVector(np.asarray(tm.faces, dtype=np.int32))
                vis_cols = getattr(getattr(tm, "visual", None), "vertex_colors", None)
                if vis_cols is not None and len(vis_cols) == len(tm.vertices):
                    mesh.vertex_colors = o3d.utility.Vector3dVector(
                        np.asarray(vis_cols[:, :3], dtype=np.float64) / 255.0
                    )
        finally:
            if tmp_file is not None:
                try:
                    tmp_file.unlink(missing_ok=True)
                except OSError:
                    pass

        if len(mesh.triangles) < 4:
            raise ValueError("网格文件不包含足够三角面片（至少需 4 个）")

        raw_extents = np.asarray(mesh.get_max_bound() - mesh.get_min_bound(), dtype=np.float64)
        raw_max = float(np.max(raw_extents))
        unit_norm = str(unit or "auto").strip().lower()
        if unit_norm == "mm":
            scale, detected_unit = 0.001, "mm"
        elif unit_norm == "cm":
            scale, detected_unit = 0.01, "cm"
        elif unit_norm == "m":
            scale, detected_unit = 1.0, "m"
        else:
            if raw_max > 1.5:
                scale, detected_unit = 0.001, "mm"
            elif raw_max > 0.35:
                scale, detected_unit = 0.01, "cm"
            else:
                scale, detected_unit = 1.0, "m"

        if scale != 1.0:
            mesh.scale(scale, center=(0.0, 0.0, 0.0))

        # Center mesh at bounding-box midpoint
        bbox_center = 0.5 * (
            np.asarray(mesh.get_min_bound(), dtype=np.float64)
            + np.asarray(mesh.get_max_bound(), dtype=np.float64)
        )
        mesh.translate(-bbox_center)

        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        if len(mesh.triangles) > 8000:
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=6000)
        if not mesh.has_vertex_colors():
            n_v = len(mesh.vertices)
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                np.tile(np.array([[0.72, 0.74, 0.78]], dtype=np.float64), (n_v, 1))
            )
        mesh.compute_vertex_normals()

        extents = np.asarray(mesh.get_max_bound() - mesh.get_min_bound(), dtype=np.float64)
        max_extent_m = float(np.max(extents))
        ext_cm_str = "×".join(f"{float(x) * 100.0:.1f}" for x in extents.tolist())
        if max_extent_m < 0.01 or max_extent_m > 0.35:
            raise ValueError(
                f"导入后网格尺寸 ({ext_cm_str} cm, 单位={detected_unit}) 超出合法范围 [1, 35] cm，请手动选择正确的源文件单位"
            )

        obj_path = self.output_dir / f"{mesh_stem}.obj"
        ply_path = self.output_dir / f"{mesh_stem}.ply"
        meta_path = self.output_dir / f"{mesh_stem}.scan.json"
        o3d.io.write_triangle_mesh(str(obj_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        o3d.io.write_triangle_mesh(str(ply_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        preview_b64 = _render_mesh_preview_b64(mesh, extents)
        result = {
            "ok": True,
            "name": mesh_stem,
            "label": mesh_stem,
            "mode": "imported",
            "detected_unit": detected_unit,
            "source_filename": Path(filename or source_path or "").name,
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.triangles)),
            "extents_m": [round(float(x), 4) for x in extents.tolist()],
            "extents_cm": [round(float(x) * 100.0, 2) for x in extents.tolist()],
            "obj_path": str(obj_path.resolve()),
            "ply_path": str(ply_path.resolve()),
            "preview_jpeg_b64": preview_b64,
            "created_at": time.time(),
        }
        try:
            meta_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        with self._lock:
            self._last_build = result
        return {**result, "status": self.status_dict()}

    def build_primitive(
        self,
        name: str,
        shape: str = "box",
        *,
        length_cm: float = 6.0,
        width_cm: float = 6.0,
        height_cm: float = 8.0,
        diameter_cm: float = 6.5,
        color_rgb: tuple[float, float, float] = (0.75, 0.75, 0.78),
    ) -> dict[str, Any]:
        """Generate a centered metric parametric primitive (.obj/.ply) for instant FoundationPose tracking."""
        import open3d as o3d

        shape_norm = str(shape or "box").strip().lower()
        if shape_norm not in ("box", "cylinder", "sphere"):
            raise ValueError(f"不支持的几何体形状 {shape!r}（仅支持 box / cylinder / sphere）")
        mesh_stem = _sanitize_mesh_name(name or f"prim_{shape_norm}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        l_m = float(np.clip(float(length_cm), 1.0, 30.0)) * 0.01
        w_m = float(np.clip(float(width_cm), 1.0, 30.0)) * 0.01
        h_m = float(np.clip(float(height_cm), 1.0, 30.0)) * 0.01
        d_m = float(np.clip(float(diameter_cm), 1.0, 30.0)) * 0.01

        if shape_norm == "box":
            mesh = o3d.geometry.TriangleMesh.create_box(width=l_m, height=w_m, depth=h_m)
        elif shape_norm == "cylinder":
            mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=0.5 * d_m, height=h_m, resolution=32, split=4)
        else:
            mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.5 * d_m, resolution=24)

        bbox_center = 0.5 * (
            np.asarray(mesh.get_min_bound(), dtype=np.float64)
            + np.asarray(mesh.get_max_bound(), dtype=np.float64)
        )
        mesh.translate(-bbox_center)
        col = [float(np.clip(c, 0.0, 1.0)) for c in color_rgb[:3]]
        mesh.paint_uniform_color(col)
        mesh.compute_vertex_normals()

        extents = np.asarray(mesh.get_max_bound() - mesh.get_min_bound(), dtype=np.float64)
        obj_path = self.output_dir / f"{mesh_stem}.obj"
        ply_path = self.output_dir / f"{mesh_stem}.ply"
        meta_path = self.output_dir / f"{mesh_stem}.scan.json"
        o3d.io.write_triangle_mesh(str(obj_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        o3d.io.write_triangle_mesh(str(ply_path), mesh, write_vertex_normals=True, write_vertex_colors=True)
        preview_b64 = _render_mesh_preview_b64(mesh, extents)
        result = {
            "ok": True,
            "name": mesh_stem,
            "label": mesh_stem,
            "mode": f"primitive_{shape_norm}",
            "shape": shape_norm,
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.triangles)),
            "extents_m": [round(float(x), 4) for x in extents.tolist()],
            "extents_cm": [round(float(x) * 100.0, 2) for x in extents.tolist()],
            "obj_path": str(obj_path.resolve()),
            "ply_path": str(ply_path.resolve()),
            "preview_jpeg_b64": preview_b64,
            "created_at": time.time(),
        }
        try:
            meta_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        with self._lock:
            self._last_build = result
        return {**result, "status": self.status_dict()}

    def status_dict(self) -> dict[str, Any]:
        from .foundationpose_client import list_foundationpose_meshes

        with self._lock:
            return {
                "captured_views": len(self._views),
                "total_points": int(sum(len(v.points_base) for v in self._views)),
                "last_label": self._views[-1].label if self._views else "",
                "views": [
                    {
                        "view_id": int(v.view_id),
                        "points": int(len(v.points_base)),
                        "label": v.label,
                        "extents_cm": list(v.extents_cm or []),
                        "thumb_jpeg_b64": v.thumb_jpeg_b64,
                        "timestamp": v.timestamp,
                    }
                    for v in self._views
                ],
                "output_dir": str(self.output_dir),
                "last_build": dict(self._last_build) if self._last_build else None,
                "meshes": list_foundationpose_meshes(),
            }
