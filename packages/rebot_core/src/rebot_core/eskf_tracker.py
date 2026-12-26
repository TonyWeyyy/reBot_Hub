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
        self._tracking_mode = "model_free"  # model_free | foundationpose
        self._backend = "auto"  # auto | pca_icp | foundationpose | aruco | icp | yoloe_icp
        self._mesh_path = ""
        self._alpha = 0.65
        self._beta = 0.18
        self._lead_s = 0.25
        self._hz = 30.0
        self._scene = None
        self._scene_key = None
        self._settings = {}
        self._generation = 0
        self._pending = threading.Event()
        self._reset_display()

        self._dynamic = False
        self._motion_stop = threading.Event()
        self._motion_cancel = None
        self._executing = False
        self._phase = "IDLE"
        self._last_frame = None
        self._frame_lock = threading.Lock()
        self._control_stats = {}
        self._preplan_grasp = False  # v2.0 fix: prevent 3 Hz obb:camera_tilt_exceeded log spam
        self._tick_count = 0
        self._fps_est = 0.0
        self._last_tick_mono = 0.0
        self._last_error = ""
        self._fp_registered = False
        self._fp_confidence = 0.0
        self._active_pose_source = "pca_icp"
        self._rich_tracks: list[dict[str, Any]] = []
        self._locked_track_id: int | None = None
        self._overlay_snapshot: dict[str, Any] | None = None
        self._aim_drag_active = False
        self._aim_locked = False
        self._aim_pose_q: list[float] | None = None

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._executing:
                raise ValueError("执行期间不可修改追踪配置")
            from .dynamic_scene import DynamicSettings

            if patch.get("dynamic", self._dynamic) != self._dynamic:
                self._settings.clear()
                self._mesh_path = self._target_query = ""
                self._backend = "auto"
            self._settings.update({k: v for k, v in patch.items() if k in DynamicSettings.model_fields})
            if (
                "target_uv" not in patch
                and patch.get("target_query", patch.get("target_label", self._target_query))
                != self._target_query
            ):
                self._settings.pop("target_uv", None)
            self._dynamic = bool(patch.get("dynamic", self._dynamic))
            self._settings.setdefault("display_mode", "full" if self._dynamic else "simple")
            if "layers" not in patch and ("display_mode" in patch or "layers" not in self._settings):
                self._settings["layers"] = (
                    ["pose", "masks"]
                    if self._settings["display_mode"] == "simple"
                    else DynamicSettings().layers
                )
            self._generation += 1
            self._reset_display()
            self._overlay_snapshot = None
            if self._active:
                self.belief.update_tracks([])
            self._rich_tracks = []
            self._locked_track_id = None
            if "tracking_mode" in patch and str(patch["tracking_mode"]) in ("model_free", "foundationpose"):
                new_tm = str(patch["tracking_mode"])
                if new_tm != self._tracking_mode:
                    self._tracking_mode = new_tm
                    if new_tm == "model_free" and self._backend == "foundationpose":
                        self._backend = "yoloe_icp"
                    elif new_tm == "foundationpose":
                        self._backend = "foundationpose"
                self._settings["tracking_mode"] = new_tm
            if "cam_id" in patch and patch["cam_id"]:
                self._cam_id = str(patch["cam_id"])
            # Accept both target_label (UI/API) and target_query (legacy)
            if "target_label" in patch and patch["target_label"] is not None:
                self._target_query = str(patch["target_label"]).strip()
            elif "target_query" in patch and patch["target_query"] is not None:
                self._target_query = str(patch["target_query"]).strip()
            if "backend" in patch and str(patch["backend"]) in (
                "auto",
                "pca_icp",
                "foundationpose",
                "aruco",
                "icp",
                "yoloe_icp",
            ):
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
                self._hz = float(np.clip(float(patch["hz"]), 1.0, 30.0))
            if "preplan_grasp" in patch and patch["preplan_grasp"] is not None:
                self._preplan_grasp = bool(patch["preplan_grasp"])
        return self.status_dict()

    def configure_display(self, mode, layers):
        """Switch HUD overlays without restarting the model or releasing the lock."""
        with self._lock:
            self._settings.update(display_mode=mode, layers=list(layers))
        return self.status_dict()

    def _reset_display(self):
        self._packet = self._visual_sample = self._inference_start = None
        self._metrics = {
            "camera_fps": 0.0,
            "output_fps": 0.0,
            "inference_ms": 0.0,
            "render_ms": 0.0,
            "latency_ms": 0.0,
            "consecutive_misses": 0,
            "frame_drops": 0,
        }
        self._blocked = self._last_error = ""
        self._fp_registered = False
        self._fp_confidence = 0.0
        self._feedback_gap = None
        self._measurements = self._attempts = 0
        self._fps_est = 0.0
        self._rate_window = None
        self._pending.clear()

    def set_aim_state(
        self, *, drag_active: bool | None = None, locked: bool | None = None, q_rad: list[float] | None = None
    ) -> None:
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
            if time.monotonic() - float(self._overlay_snapshot.get("ts_mono", 0.0)) > 0.45:
                return None
            return dict(self._overlay_snapshot)

    def start(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if config:
            self.configure(config)
        with self._lock:
            if self._active and self._thread is not None and self._thread.is_alive():
                return self.status_dict()
            if hasattr(self.bridge, "camera_unavailable_reason"):
                issue = self.bridge.camera_unavailable_reason(self._cam_id)
                if issue:
                    raise ValueError(issue)
            if self._thread and self._thread.is_alive():
                raise RuntimeError("上次追踪尚在退出，请稍后重试")
            self._generation += 1
            self._active = True
            self._settings.setdefault("display_mode", "full" if self._dynamic else "simple")
            if not self._dynamic:
                self._settings.setdefault("layers", ["pose", "masks"])
            self._reset_display()
            self._last_error = ""
            self._stop_evt.clear()
            self.tracker.reset()
            self._last_tick_mono = time.monotonic()
            self._active_pose_source = self._backend
            self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-eskf-tracker")
            self._thread.start()
        return self.status_dict()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._motion_stop.set()
            if self._executing:
                if self._motion_cancel is not None:
                    self._motion_cancel.set()
                return self.status_dict()
            self._stop_evt.set()
            self._active = False
            self._generation += 1
            self._dynamic = False
            self._locked_track_id = None
            self._rich_tracks = []
            self._settings = {}
            self._reset_display()
            self._pending.set()
            self._fps_est = 0.0
            self.belief.update_tracks([])
            self._overlay_snapshot = None
            t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.2)
        with self._lock:
            if not t or not t.is_alive():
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
        T_cam2base = getattr(meta, "t_cam2base_flat16", None)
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

    def force_reregister(self) -> dict[str, Any]:
        """Force active FoundationPose scene to re-register cleanly on next frame."""
        with self._frame_lock:
            if self._scene is not None and hasattr(self._scene, "force_reregister"):
                self._scene.force_reregister()
        with self._lock:
            self._fp_registered = False
            self._fp_confidence = 0.0
            self._rich_tracks = []
            self._locked_track_id = None
            self.belief.update_tracks([])
        return self.status_dict()

    def step_once(self, packet=None):
        from .dynamic_scene import DynamicSettings, DynamicScene

        with self._lock:
            gen, cam, dynamic = self._generation, self._cam_id, self._dynamic
            if packet is not None and (packet[0] != gen or not self._active):
                return
            options = dict(
                self._settings,
                tracking_mode=self._tracking_mode,
                backend=self._backend,
                target=self._target_query,
                mesh_path=self._mesh_path if self._tracking_mode == "foundationpose" else "",
                lead_s=self._lead_s,
            )
            started = self._inference_start = time.monotonic()
        try:
            with self._frame_lock:
                frm = packet[1] if packet is not None else self.bridge.read_camera(cam, max_age_s=0.25)
                if frm is None:
                    raise ValueError("等待新鲜 RGB-D 帧")
                meta = frm[2]
                key = (gen, meta.seq, meta.monotonic_ns)
                if key == self._last_frame:
                    return self.status_dict()
                self._last_frame = key
                st = packet[2] if packet is not None else self.bridge.read_joint_state()
                real = self.bridge.backend_name == "real"
                if st is None or (
                    real
                    and (
                        abs(st.monotonic_ns - meta.monotonic_ns) > 100_000_000
                        or self.profile.primary_robot().calibration_status.handeye_stale
                        or self.bridge.mock_sensors
                        or st.m6_fault_latched
                    )
                ):
                    raise ValueError("缺少有效手眼标定或同步关节反馈，仅显示二维画面")
                if self._scene_key != gen:
                    if real:
                        from rebot_contracts.camera_binding import bound_handeye

                        camera = next((v for v in self.profile.cameras if v.cam_id == self._cam_id), None)
                        if camera is None or not bound_handeye(self.profile, camera):
                            raise ValueError("缺少当前装配绑定的手眼标定，仅显示二维画面")
                    if self._scene:
                        self._scene.close()
                    self._scene = None
                    self._scene = DynamicScene(
                        self.profile, DynamicSettings(**options), meta, self.fp_client.base_url, dynamic
                    )
                    self._scene_key = gen
                if not dynamic:
                    self._scene.settings.layers = options.get("layers", ["pose", "masks"])
                result = self._scene.update(
                    frm,
                    st,
                    None if packet is not None else self.bridge.read_tactile(),
                    self._fps_est,
                    defer_hud=packet is not None,
                )
                tracks, rich, ov = result
                now = time.monotonic()
                was_reg = bool(ov.get("was_register")) if isinstance(ov, dict) else False
                fp_reg_now = bool(ov.get("fp_registered", False)) if isinstance(ov, dict) else False
                # Exempt FoundationPose first-frame global /register (0.6-2.5s) from the 0.45s stale drop!
                max_frame_age_s = (
                    6.5
                    if (self._tracking_mode == "foundationpose" and (was_reg or not self._fp_registered))
                    else 0.45
                )
                if (real or packet is not None) and not 0 <= now - meta.monotonic_ns * 1e-9 <= max_frame_age_s:
                    raise ValueError("帧处理超时，已丢弃过期结果")
                with self._lock:
                    if gen != self._generation or self._feedback_gap is not None:
                        return self.status_dict()
                    self._fp_registered = fp_reg_now
                    if isinstance(ov, dict) and isinstance(ov.get("conf"), (int, float)) and ov.get("measured"):
                        self._fp_confidence = round(float(ov["conf"]), 3)
                    if self._rate_window is None:
                        self._rate_window = (now, self._tick_count)
                    else:
                        elapsed = now - self._rate_window[0]
                        if elapsed >= 0.8:
                            self._fps_est = (self._tick_count - self._rate_window[1]) / elapsed
                            self._rate_window = (now, self._tick_count)
                    self._last_tick_mono = now
                    self._rich_tracks = rich
                    self._active_pose_source = self._scene.last["source"] or self._scene.kind
                    self._locked_track_id = rich[0]["track_id"] if rich else None
                    if packet is None:
                        self._overlay_snapshot = ov
                    else:
                        self._visual_sample = ov
                        self._metrics["consecutive_misses"] = (
                            0 if ov["measured"] else self._metrics["consecutive_misses"] + 1
                        )
                        self._metrics.update(measurement_seq=meta.seq, tracker_ms=ov.get("tracker_ms"),
                                             pose_backend_ms=ov.get("pose_backend_ms"),
                                             exposure_to_inference_ms=round((started-meta.monotonic_ns*1e-9)*1000, 1))
                    self._attempts += 1
                    self._measurements += int(self._scene.last["measured"])
                    self._metrics["inference_ms"] = round(1000 * (now - started), 1)
                    self._tick_count += 1
                    self._last_error = ""
                    self.belief.update_tracks(tracks)
        except Exception as exc:
            with self._lock:
                if gen == self._generation:
                    self._last_error = str(exc) or type(exc).__name__
                    self._attempts += 1
                    self._metrics["inference_ms"] = round((time.monotonic() - started) * 1000, 1)
                    if packet is None:
                        self._overlay_snapshot = None
                    else:
                        self._metrics["consecutive_misses"] += 1
                    self._rich_tracks = []
                    self._locked_track_id = None
                    self.belief.update_tracks([])
        finally:
            with self._lock:
                if gen == self._generation:
                    self._inference_start = None
        if packet is None:
            return self.status_dict()

    def _loop(self):
        display = threading.Thread(target=self._display_loop, daemon=True, name="rebot-eskf-hud")
        display.start()
        try:
            while not self._stop_evt.is_set():
                if not self._pending.wait(0.1):
                    continue
                with self._lock:
                    self._pending.clear()
                    pkt, self._packet = self._packet, None
                    hz = self._hz
                if pkt is None:
                    continue
                start = time.monotonic()
                self.step_once(pkt)
                self._stop_evt.wait(max(0.0, 1 / hz - (time.monotonic() - start)))
        finally:
            self._stop_evt.set()
            display.join()
            with self._frame_lock:
                if self._scene:
                    self._scene.close()
                self._scene = self._scene_key = None
                self.belief.update_tracks([])

    def _block_reason(self, st, meta, dynamic):
        if not dynamic and callable(self._should_yield_fn) and self._should_yield_fn():
            return "观测暂停，等待相机和运动任务释放"
        if self.bridge.backend_name == "real" and (
                self.profile.primary_robot().calibration_status.handeye_stale or self.bridge.mock_sensors):
            return "手眼标定失效或相机非实测"
        if st is None:
            return "关节反馈缺失"
        if getattr(st, "estop_latched", False) or st.m6_fault_latched:
            return "安全保护锁存，停止追踪"
        if int(st.active_mode) in (int(ControlMode.FREE_TEACH), int(ControlMode.SAFE_HOMING)):
            return "观测暂停，等待拖动或归位完成"
        if self.bridge.backend_name == "real":
            dq_vals = getattr(st, "dq_act_rad_s", None) or ()
            dq_norm = max((abs(float(x)) for x in dq_vals), default=0.0)
            # Stationary read-only observation tolerates minor clock/poll drift without tearing down tracking.
            skew_limit_ns = 800_000_000 if (not dynamic and dq_norm < 0.03) else 150_000_000
            if abs(st.monotonic_ns - meta.monotonic_ns) > skew_limit_ns:
                return "关节反馈异常或与画面不同步"
        return ""

    def _display_loop(self):
        from .tracking_hud import TrackingHud
        from .dynamic_scene import DynamicSettings

        gen = None
        while not self._stop_evt.is_set():
            frm = None
            try:
                with self._lock:
                    if gen != self._generation:
                        gen, cam, dynamic = self._generation, self._cam_id, self._dynamic
                        settings = DynamicSettings(
                            **{
                                k: v
                                for k, v in self._settings.items()
                                if k in ("backend", "display_mode", "layers")
                            },
                            target=self._target_query,
                            lead_s=min(self._lead_s, 0.6),
                        )
                        hud = TrackingHud(settings)
                        previous = window = None
                        deadline = count = drops = 0
                if previous:
                    wait = getattr(self.bridge, "wait_for_camera_frame", None)
                    if wait:
                        wait(cam, previous[0], timeout_s=0.018)
                    else:
                        self._stop_evt.wait(max(0.0, deadline - time.monotonic() - 0.004))
                frm = self.bridge.read_camera(cam, max_age_s=0.25)
                if frm is None and previous and 0 <= time.monotonic_ns()-previous[1] < 150_000_000:
                    # A seqlock retry can overlap a write. Read once more with the
                    # same freshness bound before invalidating the display session.
                    frm = self.bridge.read_camera(cam,max_age_s=0.15)
                if frm is None:
                    raise ValueError("相机断流，等待新鲜 RGB-D 帧")
                meta = frm[2]
                key = (meta.seq, meta.monotonic_ns)
                if not 0 <= time.monotonic_ns() - meta.monotonic_ns <= 250_000_000:
                    raise ValueError("相机帧过期")
                if (
                    previous
                    and key != previous
                    and (meta.seq < previous[0] or meta.monotonic_ns <= previous[1])
                ):
                    raise ValueError("相机帧序或时间戳回退，重新同步")
                if previous == key:
                    self._stop_evt.wait(0.003)
                    continue
                start = time.monotonic()
                if start < deadline - 0.004:
                    self._stop_evt.wait(min(0.006, deadline - start))
                    continue
                deadline = max(deadline + 1 / 30, start) if deadline else start + 1 / 30
                st = self.bridge.read_joint_state()
                sd = getattr(self.bridge, "sensor_daemon", None)
                if not dynamic and getattr(sd, "background_cameras", False):
                    st = sd.joint_at_exposure(meta.monotonic_ns, st)
                blocked = self._block_reason(st, meta, dynamic)
                # Display-only coasting, never deliver missing feedback to the planner.
                if not dynamic and blocked == "关节反馈缺失":
                    self._feedback_gap = self._feedback_gap or start
                else:
                    self._feedback_gap = None
                coast = self._feedback_gap is not None and start-self._feedback_gap < .1
                with self._lock:
                    if gen != self._generation or not self._active:
                        continue
                    if coast:
                        self._packet = None
                        self._pending.clear()
                        self._rich_tracks = []
                        self._locked_track_id = None
                        self.belief.update_tracks([])
                    elif blocked:
                        self._invalidate_frame(blocked)
                    else:
                        self._blocked = ""
                        self._packet = (gen, frm, st)
                        self._pending.set()
                    sample, error, fps = self._visual_sample, self._last_error, self._fps_est
                    if self._inference_start:
                        inf_elapsed = start - self._inference_start
                        if (
                            self._tracking_mode == "foundationpose"
                            and not self._fp_registered
                            and inf_elapsed > 0.45
                            and inf_elapsed <= 6.5
                        ):
                            error = "正在执行 FoundationPose 首帧全局配准…"
                        elif inf_elapsed > (6.5 if (self._tracking_mode == "foundationpose" and not self._fp_registered) else 0.45):
                            error = "推理超时" if sample else "正在加载模型或等待首帧推理"
                    settings.display_mode = self._settings.get("display_mode", settings.display_mode)
                    settings.layers = self._settings.get("layers", settings.layers)
                    metrics = dict(self._metrics)
                if previous:
                    drops += max(0, meta.seq - previous[0] - 1)
                previous = key
                try:
                    tactile = self.bridge.read_tactile() if "tactile" in settings.layers else None
                except Exception as exc:
                    tactile = None
                    error = error or f"触觉图层不可用 {exc}"
                if coast:
                    sample, error, blocked = None, blocked, ""
                ov = hud.render(frm, sample, tactile, fps, error=error, blocked=blocked, metrics=metrics)
                end = time.monotonic()
                if not window:
                    window = (end, meta.seq, ov["ts_mono"])
                else:
                    count += 1
                with self._lock:
                    if gen != self._generation or not self._active:
                        continue
                    if end - window[0] >= 0.8:
                        source = (meta.seq - window[1]) / max(0.001, ov["ts_mono"] - window[2])
                        self._metrics.update(
                            camera_fps=round(max(0, source), 1),
                            output_fps=round(count / (end - window[0]), 1),
                        )
                        window = (end, meta.seq, ov["ts_mono"])
                        count = 0
                    self._metrics.update(
                        render_ms=round(1000 * (end - start), 1),
                        latency_ms=round(max(0, 1000 * (end - ov["ts_mono"])), 1),
                        frame_drops=drops,
                    )
                    self._overlay_snapshot = ov
                    if (
                        sample
                        and end - sample["ts"] > (0.3 if dynamic else 0.50)
                        and self._visual_sample is sample
                        and self._rich_tracks
                    ):
                        self._rich_tracks = []
                        self._locked_track_id = None
                        self.belief.update_tracks([])
            except Exception as exc:
                import cv2

                image = (
                    np.zeros((480, 848, 3), np.uint8)
                    if frm is None
                    else cv2.cvtColor(frm[0], cv2.COLOR_RGB2BGR)
                )
                cv2.putText(
                    image,
                    "6D | CAMERA OFFLINE" if frm is None else "6D | CHECK TRACKING",
                    (12, 28),
                    0,
                    0.65,
                    (0, 200, 255),
                    2,
                )
                with self._lock:
                    if gen != self._generation or not self._active:
                        continue
                    self._invalidate_frame(str(exc))
                    self._metrics.update(camera_fps=0.0, output_fps=0.0)
                    self._overlay_snapshot = dict(
                        rendered_bgr=image,
                        seq=None,
                        ts_mono=time.monotonic(),
                        cam_id=cam,
                        tracking_state="lost",
                        loss_reason=str(exc),
                    )
                self._stop_evt.wait(0.12 if frm is None else 0.025)

    def _invalidate_frame(self, reason):
        # Never bump _generation or clear _overlay_snapshot on transient frame/sync glitches:
        # doing so destroyed DynamicScene (resetting EKF/FoundationPose) and flashed raw MJPEG frames.
        self._blocked = reason
        self._rate_window = None
        self._fps_est = 0.0
        self._packet = self._visual_sample = self._inference_start = None
        self._rich_tracks = []
        self._locked_track_id = None
        self.belief.update_tracks([])

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            ov = self._overlay_snapshot or {}
            locked = next(
                (t for t in self._rich_tracks if t["track_id"] == self._locked_track_id),
                None,
            )
            return {
                **self._metrics,
                "tracking_state": ov.get("tracking_state", "searching" if self._active else "idle"),
                "last_measured_ts": ov.get("last_measured_ts"),
                "display_target": ov.get("display_target"),
                "box_visibility_pct": ov.get("box_visibility_pct"),
                "locked_pct": ov.get("locked_pct"),
                "loss_ms": ov.get("loss_ms"),
                "measurement_pct": round(self._measurements*100/max(1,self._attempts), 2),
                "pose_jump_mm": ov.get("pose_jump_mm"),
                "relock_count": ov.get("relock_count",0),
                "candidate_count": ov.get("candidate_count",0),
                "loss_reason": self._blocked or ov.get("loss_reason", ""),
                "display_mode": self._settings.get("display_mode", "simple"),
                "layers": self._settings.get("layers", ["pose", "masks"]),
                "tracking_fps": round(self._fps_est, 1)
                if time.monotonic() - self._last_tick_mono < 0.5
                else 0.0,
                "phase": self._phase,
                "control": self._control_stats if self._executing else {},
                "grasp_status": self._scene.grasp.status_text if self._scene and self._dynamic else "",
                "dynamic": self._dynamic,
                "frame_seq": (self._overlay_snapshot or {}).get("seq"),
                "active": bool(self._active),
                "running": bool(self._active and self._thread is not None and self._thread.is_alive()),
                "stopping": bool(not self._active and self._thread and self._thread.is_alive()),
                "cam_id": self._cam_id,
                "tracking_mode": self._tracking_mode,
                "target_query": self._target_query,
                "target_label": self._target_query,
                "backend": self._backend,
                "active_pose_source": self._active_pose_source,
                "mesh_path": self._mesh_path,
                "fp_registered": bool(self._fp_registered),
                "fp_confidence": round(float(self._fp_confidence), 3),
                "candidates": list((ov.get("candidates") if isinstance(ov, dict) else None) or []),
                "alpha": round(self._alpha, 2),
                "beta": round(self._beta, 2),
                "lead_s": round(self._lead_s, 2),
                "hz": round(self._hz, 1),
                "fps": round(self._fps_est, 1) if time.monotonic() - self._last_tick_mono < 0.5 else 0.0,
                "preplan_grasp": self._preplan_grasp,
                "tick_count": self._tick_count,
                "aim_drag_active": self._aim_drag_active,
                "aim_locked": self._aim_locked,
                "aim_pose_q": self._aim_pose_q,
                "locked_track_id": self._locked_track_id,
                "locked_track": copy.deepcopy(locked),
                "tracks": copy.deepcopy(self._rich_tracks),
                "last_error": self._blocked or self._last_error,
            }
