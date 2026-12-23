"""Persistent 3D-associated 12-DoF SE(3) ESKF tracker & dual-backend 6D pose session.

v2.0 upgrades:
- Replaces 3D alpha-beta filter with true 12-DoF SE(3) ESKF (`se3_eskf.SE3ESKF`) tracking
  position, linear velocity, SO(3) quaternion, angular velocity, and lead prediction.
- Supports dual backend `auto | pca_icp | foundationpose` (queries local FoundationPose :5055
  when online & mesh selected, smoothly falling back to YOLOE + Open3D PCA/ICP 6D pose).
- Emits both `position_m` and `position_base_m` aliases plus `quat_wxyz`, `rpy_deg`,
  `lead_position_m`, `lead_quat_wxyz`, `angular_vel_rps`, and `overlay_snapshot` for the
  6D HUD renderer in `video_renderer.py`.
- Accepts both `target_label` and `target_query`; defaults `preplan_grasp=False`.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any

import numpy as np
from rebot_contracts import ControlMode, DetectedObject, ExecutionMode, ObjectTrack6D

from .foundationpose_client import FoundationPoseClient
from .se3_eskf import SE3ESKF, quat_to_rotmat, quat_to_rpy_deg, rotmat_to_quat


def _estimate_pca_pose_quat(obj: DetectedObject, default_quat: np.ndarray | None = None) -> np.ndarray:
    """Derive a stable orientation quaternion from an object's 3D bounding box / OBB axes."""
    ext = getattr(obj, "extents_m", None)
    yaw_rad = getattr(obj, "yaw_rad", None)
    if yaw_rad is not None and math.isfinite(float(yaw_rad)):
        half = 0.5 * float(yaw_rad)
        return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)
    q_attr = getattr(obj, "quat_wxyz", None)
    if q_attr is not None and len(q_attr) == 4:
        q = np.asarray(q_attr, dtype=np.float64)
        n = float(np.linalg.norm(q))
        if math.isfinite(n) and n > 1e-6:
            return q / n
    if ext is not None and len(ext) == 3 and float(ext[0]) > float(ext[1]) * 1.15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if default_quat is not None:
        return np.asarray(default_quat, dtype=np.float64).copy()
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


class EskfCoreTracker:
    """Multi-object 12-DoF SE(3) ESKF tracker with 3D nearest-neighbor + label association."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_track_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1

    def update(
        self,
        objects: list[DetectedObject],
        *,
        now_ns: int | None = None,
        alpha: float = 0.65,
        beta: float = 0.18,
        lead_s: float = 0.25,
        max_assoc_dist_m: float = 0.14,
        coast_ttl_s: float = 1.0,
        pose_overrides: dict[int, tuple[np.ndarray, np.ndarray, str]] | None = None,
    ) -> tuple[list[ObjectTrack6D], list[dict[str, Any]]]:
        t_ns = int(now_ns if now_ns is not None else time.monotonic_ns())
        a = float(np.clip(alpha, 0.10, 0.98))
        b = float(np.clip(beta, 0.0, 0.80))
        lead = float(np.clip(lead_s, 0.0, 1.0))
        # Map intuitive alpha/beta knobs to SE(3) ESKF measurement noise stds
        meas_pos_std = float(np.clip(0.025 * (1.0 - 0.72 * a), 0.003, 0.030))
        meas_rot_std = float(np.clip(0.18 * (1.0 - 0.60 * b), 0.04, 0.25))
        overrides = pose_overrides or {}

        with self._lock:
            # 1. Predict all existing ESKF filters forward to t_ns
            preds: dict[int, tuple[np.ndarray, float]] = {}
            for tid, tr in self._tracks.items():
                dt = max(0.005, min(1.0, (t_ns - int(tr["last_ns"])) * 1e-9))
                eskf: SE3ESKF = tr["eskf"]
                eskf.predict(dt)
                preds[tid] = (eskf.p.copy(), dt)

            # 2. Greedy minimum-cost 3D + label association
            pairs: list[tuple[float, int, int]] = []
            for oi, obj in enumerate(objects):
                ov = overrides.get(int(obj.obj_id))
                op = ov[0] if ov is not None else np.asarray(obj.position_base_m, dtype=np.float64)
                lbl_o = obj.label.strip().lower()
                for tid, tr in self._tracks.items():
                    p_pred, _ = preds[tid]
                    dist = float(np.linalg.norm(op - p_pred))
                    if dist > max_assoc_dist_m:
                        continue
                    lbl_t = str(tr["label"]).strip().lower()
                    bonus = 0.0 if (lbl_o == lbl_t or lbl_o in lbl_t or lbl_t in lbl_o) else 0.045
                    if dist + bonus <= max_assoc_dist_m + 0.02:
                        pairs.append((dist + bonus, oi, tid))
            pairs.sort(key=lambda x: x[0])

            matched_obj: set[int] = set()
            matched_trk: set[int] = set()
            for _, oi, tid in pairs:
                if oi in matched_obj or tid in matched_trk:
                    continue
                matched_obj.add(oi)
                matched_trk.add(tid)
                obj = objects[oi]
                ov = overrides.get(int(obj.obj_id))
                tr = self._tracks[tid]
                eskf = tr["eskf"]
                if ov is not None:
                    op, oq, src = ov
                else:
                    op = np.asarray(obj.position_base_m, dtype=np.float64)
                    oq = _estimate_pca_pose_quat(obj, default_quat=eskf.q)
                    src = "pca_icp"
                accepted = eskf.update(op, oq, meas_pos_std=meas_pos_std, meas_rot_std=meas_rot_std, gate=True)
                if not accepted:
                    eskf.update(op, oq, meas_pos_std=meas_pos_std * 1.5, meas_rot_std=meas_rot_std * 1.5, gate=False)
                tr["label"] = obj.label
                tr["color_tag"] = obj.color_tag
                tr["bbox_xyxy"] = tuple(float(v) for v in obj.bbox_xyxy)
                ext = getattr(obj, "extents_m", None)
                if ext is not None and len(ext) == 3:
                    tr["extents_m"] = [float(x) for x in ext]
                tr["conf"] = round(min(1.0, 0.55 * float(tr["conf"]) + 0.45 * float(obj.confidence)), 3)
                tr["last_ns"] = t_ns
                tr["last_seen_ns"] = t_ns
                tr["hits"] = int(tr["hits"]) + 1
                tr["coasting"] = False
                tr["obj_id"] = int(obj.obj_id)
                tr["pose_source"] = src

            # 3. Create new tracks for unmatched detections
            for oi, obj in enumerate(objects):
                if oi in matched_obj:
                    continue
                ov = overrides.get(int(obj.obj_id))
                if ov is not None:
                    op, oq, src = ov
                else:
                    op = np.asarray(obj.position_base_m, dtype=np.float64)
                    oq = _estimate_pca_pose_quat(obj)
                    src = "pca_icp"
                tid = self._next_track_id
                self._next_track_id += 1
                eskf = SE3ESKF(pos_m=op, quat_wxyz=oq, meas_pos_std=meas_pos_std, meas_rot_std=meas_rot_std)
                ext = getattr(obj, "extents_m", None)
                ext_list = [float(x) for x in ext] if (ext is not None and len(ext) == 3) else [0.06, 0.06, 0.08]
                self._tracks[tid] = {
                    "track_id": tid,
                    "obj_id": int(obj.obj_id),
                    "label": obj.label,
                    "color_tag": obj.color_tag,
                    "bbox_xyxy": tuple(float(v) for v in obj.bbox_xyxy),
                    "extents_m": ext_list,
                    "eskf": eskf,
                    "conf": round(float(obj.confidence), 3),
                    "last_ns": t_ns,
                    "last_seen_ns": t_ns,
                    "hits": 1,
                    "coasting": False,
                    "pose_source": src,
                }

            # 4. Coast unmatched existing tracks briefly before expiring
            expired: list[int] = []
            for tid, tr in self._tracks.items():
                if tid in matched_trk or tr["last_seen_ns"] == t_ns:
                    continue
                miss_s = (t_ns - int(tr["last_seen_ns"])) * 1e-9
                if miss_s > coast_ttl_s:
                    expired.append(tid)
                else:
                    tr["last_ns"] = t_ns
                    tr["coasting"] = True
                    tr["conf"] = round(max(0.15, float(tr["conf"]) * 0.92), 3)
            for tid in expired:
                self._tracks.pop(tid, None)

            # 5. Serialize outputs (emitting both position_m & position_base_m aliases!)
            model_tracks: list[ObjectTrack6D] = []
            rich_tracks: list[dict[str, Any]] = []
            for tid, tr in sorted(self._tracks.items()):
                eskf = tr["eskf"]
                p = eskf.p
                v = eskf.v
                q = eskf.q
                w = eskf.w
                p_lead, q_lead = eskf.predict_lead(lead)
                rpy_deg = quat_to_rpy_deg(q)
                speed = float(np.linalg.norm(v))
                pos_list = [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)]
                vel_list = [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
                quat_list = [round(float(q[0]), 5), round(float(q[1]), 5), round(float(q[2]), 5), round(float(q[3]), 5)]
                lead_pos_list = [round(float(p_lead[0]), 4), round(float(p_lead[1]), 4), round(float(p_lead[2]), 4)]
                lead_quat_list = [round(float(q_lead[0]), 5), round(float(q_lead[1]), 5), round(float(q_lead[2]), 5), round(float(q_lead[3]), 5)]
                model_tracks.append(
                    ObjectTrack6D(
                        obj_id=tid,
                        label=str(tr["label"]),
                        position_m=tuple(pos_list),
                        quat_wxyz=tuple(quat_list),
                        linear_vel_m_s=tuple(vel_list),
                        angular_vel_rad_s=(round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4)),
                        confidence=float(tr["conf"]),
                        monotonic_ns=t_ns,
                    )
                )
                rich_tracks.append(
                    {
                        "track_id": tid,
                        "obj_id": int(tr["obj_id"]),
                        "label": str(tr["label"]),
                        "color_tag": str(tr["color_tag"]),
                        "position_m": pos_list,
                        "position_base_m": pos_list,
                        "quat_wxyz": quat_list,
                        "rpy_deg": [round(float(x), 1) for x in rpy_deg],
                        "linear_vel_m_s": vel_list,
                        "velocity_base_m_s": vel_list,
                        "angular_vel_rps": [round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4)],
                        "predicted_pos_m": lead_pos_list,
                        "lead_position_m": lead_pos_list,
                        "lead_quat_wxyz": lead_quat_list,
                        "extents_m": list(tr["extents_m"]),
                        "speed_m_s": round(speed, 4),
                        "bbox_xyxy": [round(float(x), 1) for x in tr["bbox_xyxy"]],
                        "confidence": float(tr["conf"]),
                        "hits": int(tr["hits"]),
                        "coasting": bool(tr["coasting"]),
                        "pose_source": str(tr.get("pose_source") or "pca_icp"),
                        "mahalanobis": round(float(eskf.last_mahalanobis), 2),
                    }
                )
            return model_tracks, rich_tracks


def _project_points_cam(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> list[tuple[int, int] | None]:
    out: list[tuple[int, int] | None] = []
    for p in pts_cam:
        z = float(p[2])
        if not math.isfinite(z) or z <= 0.02:
            out.append(None)
            continue
        u = int(round(fx * float(p[0]) / z + cx))
        v = int(round(fy * float(p[1]) / z + cy))
        out.append((u, v))
    return out


class EskfTrackerSession:
    """Continuous background 12-DoF SE(3) ESKF tracking session (dual backend + 6D HUD overlay)."""

    def __init__(
        self,
        *,
        registry: Any,
        bridge: Any,
        belief: Any,
        profile: Any,
        vram: Any,
        vision_config_store: Any = None,
        should_yield_fn: Any = None,
        foundationpose_client: FoundationPoseClient | None = None,
    ) -> None:
        self.registry = registry
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self.vram = vram
        self.vision_config_store = vision_config_store
        self._should_yield_fn = should_yield_fn
        self.fp_client = foundationpose_client or FoundationPoseClient()
        self.tracker = EskfCoreTracker()

        self._lock = threading.RLock()
        self._active = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._cam_id = "wrist_rgbd"
        self._target_query = ""
        self._backend = "auto"  # auto | pca_icp | foundationpose
        self._mesh_path = ""
        self._alpha = 0.65
        self._beta = 0.18
        self._lead_s = 0.25
        self._hz = 6.0
        self._preplan_grasp = False  # v2.0 fix: prevent 3 Hz obb:camera_tilt_exceeded log spam
        self._tick_count = 0
        self._fps_est = 0.0
        self._last_tick_mono = 0.0
        self._last_error = ""
        self._active_pose_source = "pca_icp"
        self._rich_tracks: list[dict[str, Any]] = []
        self._locked_track_id: int | None = None
        self._overlay_snapshot: dict[str, Any] | None = None
        self._aim_drag_active = False
        self._aim_locked = False
        self._aim_pose_q: list[float] | None = None

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "cam_id" in patch and patch["cam_id"]:
                self._cam_id = str(patch["cam_id"])
            # Accept both target_label (UI/API) and target_query (legacy)
            if "target_label" in patch and patch["target_label"] is not None:
                self._target_query = str(patch["target_label"]).strip()
            elif "target_query" in patch and patch["target_query"] is not None:
                self._target_query = str(patch["target_query"]).strip()
            if "backend" in patch and str(patch["backend"]) in ("auto", "pca_icp", "foundationpose"):
                self._backend = str(patch["backend"])
            if "mesh_path" in patch and patch["mesh_path"] is not None:
                self._mesh_path = str(patch["mesh_path"]).strip()
            if "alpha" in patch and patch["alpha"] is not None:
                self._alpha = float(np.clip(float(patch["alpha"]), 0.10, 0.98))
            if "beta" in patch and patch["beta"] is not None:
                self._beta = float(np.clip(float(patch["beta"]), 0.0, 0.80))
            if "lead_s" in patch and patch["lead_s"] is not None:
                self._lead_s = float(np.clip(float(patch["lead_s"]), 0.0, 1.0))
            if "hz" in patch and patch["hz"] is not None:
                self._hz = float(np.clip(float(patch["hz"]), 1.0, 15.0))
            if "preplan_grasp" in patch and patch["preplan_grasp"] is not None:
                self._preplan_grasp = bool(patch["preplan_grasp"])
        return self.status_dict()

    def set_aim_state(self, *, drag_active: bool | None = None, locked: bool | None = None, q_rad: list[float] | None = None) -> None:
        with self._lock:
            if drag_active is not None:
                self._aim_drag_active = bool(drag_active)
            if locked is not None:
                self._aim_locked = bool(locked)
            if q_rad is not None:
                self._aim_pose_q = [round(float(x), 5) for x in q_rad[:6]]

    def get_overlay_snapshot(self, cam_id: str = "wrist_rgbd") -> dict[str, Any] | None:
        with self._lock:
            if not self._active or self._cam_id != cam_id:
                return None
            if self._overlay_snapshot is None:
                return None
            if time.monotonic() - float(self._overlay_snapshot.get("ts_mono", 0.0)) > 2.5:
                return None
            return copy.deepcopy(self._overlay_snapshot)

    def start(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if config:
            self.configure(config)
        with self._lock:
            if self._active and self._thread is not None and self._thread.is_alive():
                return self.status_dict()
            self._active = True
            self._last_error = ""
            self._stop_evt.clear()
            self.tracker.reset()
            self._last_tick_mono = time.monotonic()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-eskf-tracker")
            self._thread.start()
        return self.status_dict()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        with self._lock:
            self._active = False
            self._overlay_snapshot = None
            t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.2)
        with self._lock:
            self._thread = None
        return self.status_dict()

    def _build_overlay(
        self,
        *,
        cam_id: str,
        meta: Any,
        rich_tracks: list[dict[str, Any]],
        locked_id: int | None,
        depth_m: np.ndarray | None,
        pose_source: str,
        fps: float,
    ) -> dict[str, Any]:
        fx = float(getattr(meta, "fx", 610.0) or 610.0)
        fy = float(getattr(meta, "fy", 610.0) or 610.0)
        cx = float(getattr(meta, "cx", 320.0) or 320.0)
        cy = float(getattr(meta, "cy", 240.0) or 240.0)
        T_cam2base = getattr(meta, "T_cam2base_4x4", None)
        T_base2cam = None
        if T_cam2base is not None:
            try:
                Tb = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4)
                T_base2cam = np.linalg.inv(Tb)
            except Exception:
                T_base2cam = None

        boxes_2d: list[dict[str, Any]] = []
        obbs_3d: list[dict[str, Any]] = []
        axes_6d: list[dict[str, Any]] = []
        lead_arrows: list[dict[str, Any]] = []
        obstacles_3d: list[dict[str, Any]] = []

        for tr in rich_tracks:
            is_locked = locked_id is not None and tr["track_id"] == locked_id
            boxes_2d.append(
                {
                    "track_id": tr["track_id"],
                    "label": tr["label"],
                    "bbox_xyxy": tr["bbox_xyxy"],
                    "locked": is_locked,
                    "speed_m_s": tr["speed_m_s"],
                    "coasting": tr["coasting"],
                }
            )
            if T_base2cam is not None:
                p_b = np.asarray(tr["position_m"], dtype=np.float64)
                q_b = np.asarray(tr["quat_wxyz"], dtype=np.float64)
                R_b = quat_to_rotmat(q_b)
                ext = np.asarray(tr.get("extents_m") or [0.06, 0.06, 0.08], dtype=np.float64) * 0.5
                signs = np.array(
                    [
                        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                    ],
                    dtype=np.float64,
                )
                corners_b = (signs * ext) @ R_b.T + p_b
                corners_c = (corners_b @ T_base2cam[:3, :3].T) + T_base2cam[:3, 3]
                corners_uv = _project_points_cam(corners_c, fx, fy, cx, cy)
                if all(pt is not None for pt in corners_uv):
                    obbs_3d.append({"corners_uv": corners_uv, "locked": is_locked})

                axis_len = 0.055  # 5.5 cm RGB XYZ axes matching original hud.py
                pts_b = np.vstack([p_b, p_b + R_b[:, 0] * axis_len, p_b + R_b[:, 1] * axis_len, p_b + R_b[:, 2] * axis_len])
                pts_c = (pts_b @ T_base2cam[:3, :3].T) + T_base2cam[:3, 3]
                uv_axes = _project_points_cam(pts_c, fx, fy, cx, cy)
                if all(pt is not None for pt in uv_axes):
                    axes_6d.append({"origin": uv_axes[0], "x": uv_axes[1], "y": uv_axes[2], "z": uv_axes[3], "locked": is_locked})

                p_lead_b = np.asarray(tr["lead_position_m"], dtype=np.float64)
                pl_c = (np.vstack([p_b, p_lead_b]) @ T_base2cam[:3, :3].T) + T_base2cam[:3, 3]
                uv_lead = _project_points_cam(pl_c, fx, fy, cx, cy)
                if uv_lead[0] is not None and uv_lead[1] is not None:
                    lead_arrows.append({"start": uv_lead[0], "end": uv_lead[1], "locked": is_locked})

        # Project obstacle wireframes if available
        obs_field = getattr(self.belief, "obstacles", None)
        if T_base2cam is not None and obs_field is not None:
            for ob in list(getattr(obs_field, "boxes", []) or [])[:8]:
                try:
                    c_b = np.asarray(ob.center_m, dtype=np.float64)
                    e_h = np.asarray(ob.size_m, dtype=np.float64) * 0.5
                    signs = np.array(
                        [
                            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                        ],
                        dtype=np.float64,
                    )
                    cb = signs * e_h + c_b
                    cc = (cb @ T_base2cam[:3, :3].T) + T_base2cam[:3, 3]
                    uv = _project_points_cam(cc, fx, fy, cx, cy)
                    if all(pt is not None for pt in uv):
                        obstacles_3d.append({"corners_uv": uv})
                except Exception:
                    continue

        locked = next((t for t in rich_tracks if t["track_id"] == locked_id), None)
        if locked is not None:
            p = locked["position_m"]
            r = locked["rpy_deg"]
            line1 = f"ESKF 6D [{pose_source.upper()}]  #{locked['track_id']} {locked['label']}  {fps:.1f} Hz  tracks={len(rich_tracks)}"
            line2 = (
                f"XYZ=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})m  "
                f"RPY=({r[0]:+.1f},{r[1]:+.1f},{r[2]:+.1f})deg  "
                f"v={locked['speed_m_s']*100:.1f}cm/s"
            )
        else:
            line1 = f"ESKF 6D [{pose_source.upper()}]  SEARCHING  {fps:.1f} Hz  tracks={len(rich_tracks)}"
            line2 = f"Target filter: {self._target_query or '(all)'}  |  Lead={self._lead_s:.2f}s"

        depth_pip = None
        if depth_m is not None:
            try:
                import cv2

                dm = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
                norm = np.clip((dm - 0.12) / 0.88, 0.0, 1.0)
                u8 = (norm * 255.0).astype(np.uint8)
                pip = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
                pip[dm <= 0.02] = (18, 18, 22)
                depth_pip = cv2.resize(pip, (224, 126), interpolation=cv2.INTER_AREA)
            except Exception:
                depth_pip = None

        return {
            "ts_mono": time.monotonic(),
            "cam_id": cam_id,
            "boxes_2d": boxes_2d,
            "obbs_3d": obbs_3d,
            "axes_6d": axes_6d,
            "lead_arrows": lead_arrows,
            "obstacles_3d": obstacles_3d,
            "depth_pip_bgr": depth_pip,
            "hud_line1": line1,
            "hud_line2": line2,
            "pose_source": pose_source,
        }

    def step_once(self) -> dict[str, Any]:
        from .plugin_registry import PluginExecutionContext

        with self._lock:
            cam_id = self._cam_id
            query = self._target_query
            alpha = self._alpha
            beta = self._beta
            lead_s = self._lead_s
            preplan = self._preplan_grasp
            backend_pref = self._backend
            mesh_path = self._mesh_path

        pctx = PluginExecutionContext(
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            execution_mode=ExecutionMode.SIM_RUN,
            vision_config_store=self.vision_config_store,
        )
        try:
            det_params: dict[str, Any] = {"cam_id": cam_id}
            if query:
                det_params["query"] = query
            det_res = self.registry.execute_plugin("perception.detect_scene", pctx, det_params)
            if not det_res.ok:
                with self._lock:
                    self._last_error = det_res.summary or det_res.error
                return self.status_dict()

            objs = list(self.belief.detected_objects)
            pose_overrides: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
            pose_source = "pca_icp"

            # Optional FoundationPose 6D pose upgrade when online & mesh configured
            frm = None
            try:
                frm = self.bridge.read_camera(cam_id, max_age_s=None if self.bridge.mock_sensors else 1.5)
            except Exception:
                frm = None

            use_fp = backend_pref == "foundationpose" or (backend_pref == "auto" and bool(mesh_path))
            if use_fp and frm is not None and objs and frm[1] is not None:
                rgb_u8, depth_m, meta = frm
                T_cam2base = getattr(meta, "T_cam2base_4x4", None)
                if T_cam2base is not None:
                    K = np.array(
                        [
                            [float(meta.fx), 0.0, float(meta.cx)],
                            [0.0, float(meta.fy), float(meta.cy)],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    T_obj2cam = self.fp_client.register_or_track(
                        rgb_u8=rgb_u8, depth_m=depth_m, K=K, mesh_path=mesh_path, mode="track"
                    )
                    if T_obj2cam is not None:
                        Tb = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4)
                        T_obj2base = Tb @ T_obj2cam
                        pose_overrides[int(objs[0].obj_id)] = (
                            T_obj2base[:3, 3].copy(),
                            rotmat_to_quat(T_obj2base[:3, :3]),
                            "foundationpose",
                        )
                        pose_source = "foundationpose"

            model_tracks, rich_tracks = self.tracker.update(
                objs, alpha=alpha, beta=beta, lead_s=lead_s, pose_overrides=pose_overrides
            )
            self.belief.update_tracks(model_tracks)

            locked_id: int | None = None
            if rich_tracks:
                if query:
                    q_low = query.lower()
                    hit = next(
                        (
                            t
                            for t in rich_tracks
                            if q_low in str(t["label"]).lower()
                            or q_low == f"#{t['track_id']}"
                            or q_low == f"#{t['obj_id']}"
                            or q_low == str(t["color_tag"]).lower()
                        ),
                        None,
                    )
                    locked_id = int(hit["track_id"]) if hit is not None else int(rich_tracks[0]["track_id"])
                else:
                    locked_id = int(rich_tracks[0]["track_id"])

            if preplan and locked_id is not None:
                locked = next((t for t in rich_tracks if t["track_id"] == locked_id), None)
                if locked is not None and not locked.get("coasting"):
                    self.registry.execute_plugin(
                        "grasp.plan_candidates",
                        pctx,
                        {"target": f"#{locked['obj_id']}", "algorithm": "obb"},
                    )

            now_m = time.monotonic()
            dt_loop = max(1e-3, now_m - self._last_tick_mono) if self._last_tick_mono > 0 else 0.16
            self._last_tick_mono = now_m
            inst_fps = 1.0 / dt_loop
            fps_est = inst_fps if self._fps_est <= 0 else 0.75 * self._fps_est + 0.25 * inst_fps

            meta = frm[2] if frm is not None else None
            depth_m = frm[1] if frm is not None else None
            ov = self._build_overlay(
                cam_id=cam_id,
                meta=meta,
                rich_tracks=rich_tracks,
                locked_id=locked_id,
                depth_m=depth_m,
                pose_source=pose_source,
                fps=fps_est,
            )

            with self._lock:
                self._rich_tracks = rich_tracks
                self._locked_track_id = locked_id
                self._active_pose_source = pose_source
                self._fps_est = fps_est
                self._overlay_snapshot = ov
                self._tick_count += 1
                self._last_error = ""
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        return self.status_dict()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                active = self._active
                hz = self._hz
            if not active:
                break
            yielding = False
            if callable(self._should_yield_fn):
                try:
                    yielding = bool(self._should_yield_fn())
                except Exception:
                    yielding = False
            if not yielding:
                st = self.bridge.read_joint_state() or self.belief.joint_state
                if st is not None and int(st.active_mode) in (
                    int(ControlMode.FREE_TEACH),
                    int(ControlMode.SAFE_HOMING),
                ):
                    yielding = True
            if not yielding:
                self.step_once()
            period = 1.0 / max(1.0, hz)
            rem = period - (time.monotonic() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            locked = next(
                (t for t in self._rich_tracks if t["track_id"] == self._locked_track_id),
                None,
            )
            return {
                "active": bool(self._active),
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "cam_id": self._cam_id,
                "target_query": self._target_query,
                "target_label": self._target_query,
                "backend": self._backend,
                "active_pose_source": self._active_pose_source,
                "mesh_path": self._mesh_path,
                "alpha": round(self._alpha, 2),
                "beta": round(self._beta, 2),
                "lead_s": round(self._lead_s, 2),
                "hz": round(self._hz, 1),
                "fps": round(self._fps_est, 1),
                "preplan_grasp": self._preplan_grasp,
                "tick_count": self._tick_count,
                "aim_drag_active": self._aim_drag_active,
                "aim_locked": self._aim_locked,
                "aim_pose_q": self._aim_pose_q,
                "locked_track_id": self._locked_track_id,
                "locked_track": copy.deepcopy(locked),
                "tracks": copy.deepcopy(self._rich_tracks),
                "last_error": self._last_error,
            }
