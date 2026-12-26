"""Headless 4-stream MJPEG renderer: RGB Set-of-Mark, Depth Turbo, Dual 4x8 Tactile Heatmap, and 3D Pointcloud+Grasps."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np
from rebot_core import BeliefStore, HubRuntimeBridge

from .pointcloud_grasp_renderer import PointCloudGraspRenderer

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _build_obsidian_depth_lut() -> np.ndarray:
    """256x3 BGR perceptual studio depth LUT: architectural deep slate -> sapphire -> cobalt -> glacier ice."""
    stops = [
        (0.00, (36, 26, 20)),     # deep slate #141a24 (far)
        (0.28, (96, 56, 36)),     # architectural navy-slate #243860
        (0.54, (192, 118, 56)),   # obsidian prism cobalt #3876c0
        (0.78, (238, 188, 92)),   # glacier sky #5cbcee
        (1.00, (254, 245, 224)),  # porcelain ice #e0f5fe (near)
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                a = (t - t0) / max(1e-6, t1 - t0)
                lut[i] = [int(round(c0[c] * (1.0 - a) + c1[c] * a)) for c in range(3)]
                break
    return lut


_DEPTH_STUDIO_LUT = _build_obsidian_depth_lut()


class MultiStreamVideoRenderer:
    """Produces low-latency JPEG frames for /stream/{rgb,depth,tactile,pointcloud} directly from L1 SHM."""

    def __init__(
        self,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        *,
        fps: float = 12.0,
        palm_overlay_getter: Callable[[str], dict[str, Any] | None] | None = None,
        handeye_overlay_getter: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.belief = belief
        self.fps = max(2.0, float(fps))
        self._palm_overlay_getter = palm_overlay_getter
        self._palm_dedicated_getter: Callable[[], bool] | None = None
        self._palm_placeholder_jpeg: bytes | None = None
        self._handeye_overlay_getter = handeye_overlay_getter
        self._vision_grasp_meta_getter: Callable[[], dict[str, Any]] | None = None
        self._handeye_det_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._jpegs: dict[str, bytes] = {}
        self._tracking_encode_lock = threading.Lock()
        self._tracking_cache = None
        self._tracking_times = deque(maxlen=31)
        self._tracking_stats = (0., {})
        self._palm_encode_lock = threading.Lock()
        self._palm_jpeg_key = None
        self._cam_jpegs: dict[str, bytes] = {}
        # One overlay + JPEG encode per (camera, overlay, exposure), shared by every client.
        self._frame_encode_lock = threading.Lock()
        self._frame_cache: dict[tuple[str, bool], tuple[tuple[Any, ...], bytes]] = {}
        self._force_history: deque[float] = deque(maxlen=90)
        self._pc_yaw_deg: float = -35.0
        self._pc_pitch_deg: float = 28.0
        self._live_anygrasp: bool = True
        self._eskf_overlay_getter: Callable[[str], dict[str, Any] | None] | None = None
        self._pc_renderer = PointCloudGraspRenderer(width=800, height=450)
        self._stream_access: dict[str, float] = {}
        self._stream_render_ts: dict[str, float] = {}
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def set_pointcloud_view(
        self,
        *,
        yaw_delta_deg: float | None = None,
        pitch_delta_deg: float | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        live_anygrasp: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if yaw_deg is not None:
                self._pc_yaw_deg = float(yaw_deg)
            elif yaw_delta_deg is not None:
                self._pc_yaw_deg = (self._pc_yaw_deg + float(yaw_delta_deg)) % 360.0
            if pitch_deg is not None:
                self._pc_pitch_deg = float(np.clip(pitch_deg, 5.0, 88.0))
            elif pitch_delta_deg is not None:
                self._pc_pitch_deg = float(np.clip(self._pc_pitch_deg + float(pitch_delta_deg), 5.0, 88.0))
            if live_anygrasp is not None:
                self._live_anygrasp = bool(live_anygrasp)
            self._stream_access["pointcloud"] = time.monotonic()
            return self.pointcloud_meta()

    def pointcloud_meta(self) -> dict[str, Any]:
        with self._lock:
            return {
                "yaw_deg": round(self._pc_yaw_deg, 1),
                "pitch_deg": round(self._pc_pitch_deg, 1),
                "live_anygrasp": self._live_anygrasp,
                "candidate_count": len(self.belief.grasp_candidates),
            }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self.render_once()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-video-renderer")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._pc_renderer.close()

    def tracking_stats(self, cam_id: str):
        last, stats = self._tracking_stats
        if time.monotonic() - last > 0.5 or stats.get("camera") != cam_id:
            return {"jpeg_fps": 0.0, "encode_ms": None, "jpeg_latency_ms": None}
        return {k: v for k, v in stats.items() if k != "camera"}

    def tracking_jpeg(self, cam_id: str):
        """One encode per source exposure across monitor, snapshots and skill cards."""
        if self._eskf_overlay_getter is None or self.is_palm_overlay_active(cam_id):
            return None
        with self._tracking_encode_lock:
            ov = self._eskf_overlay_getter(cam_id)
            if ov is None or ov.get("rendered_bgr") is None:
                return None
            key = (cam_id, ov["seq"], ov["ts_mono"])
            if self._tracking_cache is None or self._tracking_cache[0] != key:
                start = time.monotonic()
                jpg = self._encode_jpeg(ov["rendered_bgr"], quality=86)
                end = time.monotonic()
                if not jpg:
                    return None
                stamps = self._tracking_times
                if (
                    not self._tracking_cache
                    or self._tracking_cache[0][0] != cam_id
                    or (stamps and end - stamps[-1] > 0.5)
                    or ov["seq"] is None
                ):
                    stamps.clear()
                if ov["seq"] is not None:
                    stamps.append(end)
                rate = (
                    (len(stamps) - 1) / (end - stamps[0])
                    if len(stamps) > 1 and end - stamps[0] >= 0.5
                    else 0.0
                )
                self._tracking_stats = (
                    end,
                    dict(
                        camera=cam_id,
                        jpeg_fps=round(rate, 1),
                        encode_ms=round((end - start) * 1000, 1),
                        jpeg_latency_ms=round(max(0.0, end - ov["ts_mono"]) * 1000, 1) if stamps else None,
                    ),
                )
                self._tracking_cache = (key, jpg)
            return self._tracking_cache

    def get_jpeg(self, name: str) -> bytes | None:
        now_m = time.monotonic()
        self._stream_access[name] = now_m
        if name == "rgb":
            shared = self.tracking_jpeg("wrist_rgbd")
            if shared:
                return shared[1]
        with self._lock:
            data = self._jpegs.get(name)
            age = now_m - self._stream_render_ts.get(name, 0.0)
        if data is None or (name in ("depth", "pointcloud") and age > 0.25):
            if name == "pointcloud":
                with self._render_lock:
                    pc_bgr = self._render_pointcloud_and_grasps()
                    jpg = self._encode_jpeg(pc_bgr)
                    with self._lock:
                        self._jpegs["pointcloud"] = jpg
                        self._stream_render_ts["pointcloud"] = time.monotonic()
                        data = jpg
            elif name == "depth":
                with self._render_lock:
                    _, depth_bgr = self._render_rgb_and_depth()
                    jpg = self._encode_jpeg(depth_bgr)
                    with self._lock:
                        self._jpegs["depth"] = jpg
                        self._stream_render_ts["depth"] = time.monotonic()
                        data = jpg
            else:
                self.render_once()
                with self._lock:
                    data = self._jpegs.get(name)
        return data

    def _encode_jpeg(self, bgr: np.ndarray, quality: int = 92) -> bytes:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def _render_offline_banner(self, title: str, subtitle: str) -> np.ndarray:
        canvas = np.full((360, 640, 3), (246, 246, 248), dtype=np.uint8)
        cv2.rectangle(canvas, (20, 20), (620, 340), (222, 224, 228), 1)
        cv2.circle(canvas, (320, 142), 24, (232, 234, 238), -1, cv2.LINE_AA)
        cv2.line(canvas, (306, 128), (334, 156), (110, 118, 130), 2, cv2.LINE_AA)
        cv2.line(canvas, (334, 128), (306, 156), (110, 118, 130), 2, cv2.LINE_AA)
        cv2.putText(canvas, title, (168, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (45, 50, 58), 2, cv2.LINE_AA)
        cv2.putText(canvas, subtitle, (148, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 116, 126), 1, cv2.LINE_AA)
        return canvas

    def set_palm_overlay_getter(self, getter: Callable[[str], dict[str, Any] | None] | None) -> None:
        self._palm_overlay_getter = getter

    def set_eskf_overlay_getter(self, getter: Callable[[str], dict[str, Any] | None] | None) -> None:
        self._eskf_overlay_getter = getter

    @staticmethod
    def _draw_eskf_6d_overlay(bgr: np.ndarray, ov: dict[str, Any]) -> np.ndarray:
        """Render 6D ESKF tracking overlay matching original 04_dynamic_6d_cbf_grasping hud.py."""
        if "rendered_bgr" in ov:
            # Render against the precise frame used for detection, never a newer frame.
            return ov["rendered_bgr"].copy()
        out = bgr.copy()
        h, w = out.shape[:2]
        _EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))

        # 1. Obstacle 3D OBB wireframes (amber dashed-feel thin lines)
        for ob in ov.get("obstacles_3d") or []:
            pts = ob.get("corners_uv") or []
            if len(pts) == 8:
                for i, j in _EDGES:
                    cv2.line(out, tuple(pts[i]), tuple(pts[j]), (0, 165, 255), 1, cv2.LINE_AA)

        # 2. YOLOE 2D detection boxes + subtle translucent tint for locked target
        for b in ov.get("boxes_2d") or []:
            bb = b.get("bbox_xyxy") or []
            if len(bb) != 4:
                continue
            x1, y1, x2, y2 = [int(round(float(v))) for v in bb]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            locked = bool(b.get("locked"))
            col = (120, 230, 80) if locked else (180, 210, 180)
            if locked and x2 > x1 and y2 > y1:
                roi = out[y1:y2, x1:x2]
                tint = np.full_like(roi, (70, 180, 50))
                cv2.addWeighted(tint, 0.14, roi, 0.86, 0, roi)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 if locked else 1, cv2.LINE_AA)
            tag = f"#{b.get('track_id', '')} {b.get('label', '')} {float(b.get('speed_m_s', 0.0))*100:.1f}cm/s"
            if b.get("coasting"):
                tag += " [COAST]"
            cv2.putText(out, tag, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        # 3. 3D cyan OBB wireframe
        for obb in ov.get("obbs_3d") or []:
            pts = obb.get("corners_uv") or []
            if len(pts) == 8:
                col = (255, 240, 40) if obb.get("locked") else (180, 180, 60)
                th = 2 if obb.get("locked") else 1
                for i, j in _EDGES:
                    cv2.line(out, tuple(pts[i]), tuple(pts[j]), col, th, cv2.LINE_AA)

        # 4. 5.5 cm RGB XYZ 6D axes (BGR order: X=Red, Y=Green, Z=Blue)
        for ax in ov.get("axes_6d") or []:
            o = tuple(ax["origin"])
            cv2.line(out, o, tuple(ax["x"]), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(out, o, tuple(ax["y"]), (0, 255, 0), 2, cv2.LINE_AA)
            cv2.line(out, o, tuple(ax["z"]), (255, 110, 0), 2, cv2.LINE_AA)
            cv2.circle(out, o, 3, (255, 255, 255), -1, cv2.LINE_AA)

        # 5. Magenta ESKF lead prediction arrow + crosshair
        for arr in ov.get("lead_arrows") or []:
            p0 = tuple(arr["start"])
            p1 = tuple(arr["end"])
            cv2.arrowedLine(out, p0, p1, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
            cv2.drawMarker(out, p1, (255, 0, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

        # 6. Bottom-right 224x126 Turbo depth PiP
        pip = ov.get("depth_pip_bgr")
        if pip is not None and isinstance(pip, np.ndarray) and pip.ndim == 3:
            ph, pw = min(pip.shape[0], max(1, h - 16)), min(pip.shape[1], max(1, w - 16))
            if ph > 20 and pw > 20:
                pip_r = cv2.resize(pip, (pw, ph)) if (pip.shape[0] != ph or pip.shape[1] != pw) else pip
                x0, y0 = w - pw - 10, h - ph - 10
                out[y0:y0 + ph, x0:x0 + pw] = pip_r
                cv2.rectangle(out, (x0, y0), (x0 + pw, y0 + ph), (220, 220, 220), 1)
                cv2.putText(out, "DEPTH TURBO", (x0 + 6, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

        # 7. Top 2-line translucent status HUD
        band_h = min(46, h)
        if band_h > 0:
            band = out[:band_h, :]
            dark = np.zeros_like(band)
            cv2.addWeighted(dark, 0.56, band, 0.44, 0, band)
            cv2.putText(out, str(ov.get("hud_line1") or "ESKF 6D"), (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 245, 165), 1, cv2.LINE_AA)
            cv2.putText(out, str(ov.get("hud_line2") or ""), (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
        return out

    def set_palm_dedicated_getter(self, getter: Callable[[], bool] | None) -> None:
        self._palm_dedicated_getter = getter

    def is_palm_dedicated_active(self) -> bool:
        if self._palm_dedicated_getter is None:
            return False
        try:
            return bool(self._palm_dedicated_getter())
        except Exception:
            return False

    def get_palm_dedicated_placeholder_jpeg(self) -> bytes:
        with self._lock:
            cached = self._palm_placeholder_jpeg
        if cached is not None:
            return cached
        canvas = np.full((360, 640, 3), (20, 26, 36), dtype=np.uint8)
        cv2.rectangle(canvas, (18, 18), (622, 342), (48, 86, 124), 1)
        cv2.circle(canvas, (320, 132), 24, (36, 72, 62), -1, cv2.LINE_AA)
        cv2.circle(canvas, (320, 132), 24, (80, 220, 140), 2, cv2.LINE_AA)
        cv2.putText(canvas, "PALM V14 DEDICATED HUB WINDOW", (128, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 240, 165), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Camera owned exclusively by Palm Tracking Popup Window", (96, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (175, 190, 210), 1, cv2.LINE_AA)
        cv2.putText(canvas, "[Space / G] Toggle Follow    [Close / Esc] Hold & Return Camera", (102, 264), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 165, 190), 1, cv2.LINE_AA)
        jpg = self._encode_jpeg(canvas, quality=80)
        with self._lock:
            self._palm_placeholder_jpeg = jpg
        return jpg

    def set_handeye_overlay_getter(self, getter: Callable[[str], dict[str, Any] | None] | None) -> None:
        self._handeye_overlay_getter = getter

    def set_vision_grasp_meta_getter(self, getter: Callable[[], dict[str, Any]] | None) -> None:
        self._vision_grasp_meta_getter = getter

    def is_handeye_overlay_active(self, cam_id: str = "wrist_rgbd") -> bool:
        if self._handeye_overlay_getter is None:
            return False
        try:
            cfg = self._handeye_overlay_getter(cam_id)
            return bool(cfg and cfg.get("active", True))
        except Exception:
            return False

    def _apply_handeye_overlay(
        self,
        cam_id: str,
        rgb: np.ndarray,
        depth_m: np.ndarray | None,
        meta: Any,
        bgr: np.ndarray,
        *,
        force_overlay: bool = False,
    ) -> np.ndarray:
        cfg = None
        if self._handeye_overlay_getter is not None:
            try:
                cfg = self._handeye_overlay_getter(cam_id)
            except Exception:
                cfg = None
        if cfg is None and not force_overlay:
            return bgr

        cfg = cfg or {}
        if not force_overlay and not cfg.get("active", True):
            return bgr

        from rebot_calib_plugins.handeye_eih import detect_aruco_marker_pose, draw_aruco_calibration_overlay

        marker_size_m = float(cfg.get("marker_size_m") or 0.05)
        aruco_dict = str(cfg.get("aruco_dict") or "DICT_4X4_50")
        now = time.monotonic()
        with self._lock:
            cached = self._handeye_det_cache.get(cam_id)
        if cached is not None and (now - cached[0]) < 0.08:
            det = cached[1]
        else:
            try:
                det = detect_aruco_marker_pose(
                    rgb,
                    depth_m,
                    meta,
                    marker_size_m=marker_size_m,
                    dict_name=aruco_dict,
                    intrinsics=cfg.get("intrinsics"),
                )
            except Exception:
                det = None
            with self._lock:
                self._handeye_det_cache[cam_id] = (now, det)
            cb = cfg.get("on_detection")
            if callable(cb):
                try:
                    cb(cam_id, det)
                except Exception:
                    pass

        return draw_aruco_calibration_overlay(
            bgr,
            det,
            meta,
            mode=str(cfg.get("mode") or ("eye_to_hand" if cam_id != "wrist_rgbd" else "eye_in_hand")),
            cam_id=cam_id,
            sample_count=int(cfg.get("sample_count") or 0),
            valid_count=int(cfg.get("valid_count") or 0),
            workflow_mode=str(cfg.get("workflow_mode") or "manual"),
            auto_progress=cfg.get("auto_progress"),
            marker_size_m=marker_size_m,
            dict_name=aruco_dict,
        )

    def is_palm_overlay_active(self, cam_id: str = "wrist_rgbd") -> bool:
        if self._palm_overlay_getter is None:
            return False
        try:
            return self._palm_overlay_getter(cam_id) is not None
        except Exception:
            return False

    @staticmethod
    def _draw_palm_mediapipe_overlay(bgr: np.ndarray, overlay: dict[str, Any], *, inplace: bool = False) -> np.ndarray:
        """Render MediaPipe green 21-point hand skeleton, palm target crosshair, pinch vector & HUD on BGR."""
        out = bgr if (inplace and bgr.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(bgr.copy())
        h, w = out.shape[:2]
        src_w = max(1, int(overlay.get("img_w") or w))
        src_h = max(1, int(overlay.get("img_h") or h))
        sx = w / float(src_w)
        sy = h / float(src_h)

        # 1. Optical desired center crosshair (green)
        des = overlay.get("desired_uv")
        du = int(round((des[0] if des else src_w * 0.5) * sx))
        dv = int(round((des[1] if des else src_h * 0.5) * sy))
        du = max(0, min(w - 1, du))
        dv = max(0, min(h - 1, dv))
        cv2.circle(out, (du, dv), 6, (48, 240, 100), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (du, dv), (48, 240, 100), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

        # 2. MediaPipe 21-point bright green hand skeleton & nodes
        lm_norm = overlay.get("landmarks_norm")
        if isinstance(lm_norm, (list, tuple)) and len(lm_norm) >= 21:
            pts: list[tuple[int, int]] = []
            for item in lm_norm[:21]:
                lx = float(item[0])
                ly = float(item[1])
                px = max(0, min(w - 1, int(round(lx * w))))
                py = max(0, min(h - 1, int(round(ly * h))))
                pts.append((px, py))
            for a, b in HAND_CONNECTIONS:
                cv2.line(out, pts[a], pts[b], (12, 42, 18), 4, cv2.LINE_AA)
                cv2.line(out, pts[a], pts[b], (60, 255, 110), 2, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                r_outer = 5 if idx == 9 else 4
                cv2.circle(out, pt, r_outer, (40, 245, 95), -1, cv2.LINE_AA)
                cv2.circle(out, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)

        # 3. Thumb-index pinch vector line + pixel gap label
        pinch_pts = overlay.get("pinch_pts")
        if isinstance(pinch_pts, (list, tuple)) and len(pinch_pts) == 2:
            p1 = (
                max(0, min(w - 1, int(round(float(pinch_pts[0][0]) * sx)))),
                max(0, min(h - 1, int(round(float(pinch_pts[0][1]) * sy)))),
            )
            p2 = (
                max(0, min(w - 1, int(round(float(pinch_pts[1][0]) * sx)))),
                max(0, min(h - 1, int(round(float(pinch_pts[1][1]) * sy)))),
            )
            pinch_col = (40, 190, 255) if overlay.get("pinch_frozen") else (140, 255, 190)
            cv2.line(out, p1, p2, pinch_col, 2, cv2.LINE_AA)
            cv2.circle(out, p1, 4, pinch_col, -1, cv2.LINE_AA)
            cv2.circle(out, p2, 4, pinch_col, -1, cv2.LINE_AA)
            pinch_px = overlay.get("pinch_px")
            pinch_ratio = overlay.get("pinch_ratio")
            if isinstance(pinch_ratio, (int, float)) and isinstance(pinch_px, (int, float)):
                mx = max(4, min(w - 110, (p1[0] + p2[0]) // 2 + 6))
                my = max(18, min(h - 8, (p1[1] + p2[1]) // 2 - 4))
                cv2.putText(out, f"{float(pinch_ratio):.2f} ({float(pinch_px):.0f}px)", (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pinch_col, 1, cv2.LINE_AA)
            elif isinstance(pinch_px, (int, float)):
                mx = max(4, min(w - 64, (p1[0] + p2[0]) // 2 + 6))
                my = max(18, min(h - 8, (p1[1] + p2[1]) // 2 - 4))
                cv2.putText(out, f"{float(pinch_px):.0f}px", (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pinch_col, 1, cv2.LINE_AA)

        # 4. Smoothed palm center marker + 3D readout (original draw_palm style)
        palm_uv = overlay.get("palm_uv")
        palm_lost = int(overlay.get("palm_lost", 999))
        if palm_uv is not None and palm_lost <= 8:
            pu = max(0, min(w - 1, int(round(float(palm_uv[0]) * sx))))
            pv = max(0, min(h - 1, int(round(float(palm_uv[1]) * sy))))
            pcol = (40, 255, 95) if palm_lost == 0 else (0, 165, 255)
            cv2.circle(out, (pu, pv), 6, pcol, -1, cv2.LINE_AA)
            cv2.circle(out, (pu, pv), 22, pcol, 2, cv2.LINE_AA)
            xyz = overlay.get("xyz_cam")
            if isinstance(xyz, (list, tuple)) and len(xyz) == 3 and float(xyz[2]) > 0.0:
                txt = f"X:{float(xyz[0]):+.3f} Y:{float(xyz[1]):+.3f} Z:{float(xyz[2]):.3f}m"
                tx = max(8, min(w - 220, pu + 26))
                ty = max(24, min(h - 10, pv - 8))
                cv2.putText(out, txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 16, 12), 2, cv2.LINE_AA)
                cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 190), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "Palm: LOST", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 70, 255), 2, cv2.LINE_AA)

        # 5. Top-left translucent HUD pill
        fsm = str(overlay.get("fsm_mode") or "IDLE")
        state_lbl = "TRACK" if overlay.get("following") else "WAIT(Space)"
        err_cm = float(overlay.get("error_norm_m") or 0.0) * 100.0
        hud = f"v14 [{fsm}] {state_lbl} err={err_cm:.1f}cm"
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        box_x1 = min(w - 6, 12 + tw + 14)
        box_y1 = min(h - 2, 14 + th + 10)
        if box_x1 > 8 and box_y1 > 8:
            roi = out[8:box_y1, 8:box_x1]
            dark = np.empty_like(roi)
            dark[:] = (10, 18, 14)
            cv2.addWeighted(dark, 0.64, roi, 0.36, 0, roi)
        cv2.rectangle(out, (8, 8), (box_x1, box_y1), (48, 210, 96), 1)
        cv2.putText(out, hud, (14, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (70, 255, 120), 1, cv2.LINE_AA)
        return out

    def palm_jpeg(self, cam_id):
        # Share a single encode across PiP and RGB subscribers. Skip superseded frames.
        with self._palm_encode_lock:
            try:
                frame = self.bridge.read_camera(cam_id, max_age_s=.15, include_depth=False)
            except TypeError:
                frame = self.bridge.read_camera(cam_id, max_age_s=.15)
            if frame is None:
                return None
            rgb, _, meta = frame
            key = (cam_id, meta.monotonic_ns, meta.seq)
            if self._palm_jpeg_key != key:
                if rgb.shape[1] > 640:
                    rgb = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                overlay = self._palm_overlay_getter(cam_id) if self._palm_overlay_getter else None
                if overlay is not None:
                    bgr = self._draw_palm_mediapipe_overlay(bgr, overlay, inplace=True)
                self._palm_jpeg = self._encode_jpeg(bgr, quality=72)
                self._palm_jpeg_key = key
            return key, self._palm_jpeg

    def get_camera_jpeg(self, cam_id: str, *, force_handeye_overlay: bool = False) -> bytes:
        if not force_handeye_overlay:
            shared = self.tracking_jpeg(cam_id)
            if shared:
                return shared[1]
        return self.camera_frame_jpeg(cam_id, force_handeye_overlay=force_handeye_overlay)[1]

    def camera_frame_jpeg(
        self, cam_id: str, *, force_handeye_overlay: bool = False
    ) -> tuple[tuple[Any, ...], bytes]:
        """Return ``(key, jpeg)`` for the newest exposure, encoding it at most once.

        ``key`` carries the source sequence and timestamp so streams forward each
        exposure once and never resend or reorder a stale frame. Offline banners
        use a coarse time bucket so clients refresh them at about 2 Hz.
        """
        force = bool(force_handeye_overlay)
        slot = (cam_id, force)
        max_age = None if self.bridge.mock_sensors else 2.0
        meta_fn = getattr(self.bridge, "read_camera_meta", None)
        meta = None
        if callable(meta_fn):
            try:
                meta = meta_fn(cam_id, max_age_s=max_age)
            except Exception:
                meta = None
        if meta is not None:
            key = (cam_id, force, int(meta.seq), int(meta.monotonic_ns))
            with self._lock:
                cached = self._frame_cache.get(slot)
            if cached is not None and cached[0] == key:
                return cached
        with self._frame_encode_lock:
            # Another client may have encoded this exposure while we waited.
            with self._lock:
                cached = self._frame_cache.get(slot)
            if meta is not None and cached is not None and cached[0] == key:
                return cached
            frm = self.bridge.read_camera(cam_id, max_age_s=max_age)
            if frm is not None and frm[2] is None:
                # Legacy RGB-only sources have no exposure ID, so never reuse a frame.
                return (cam_id, force, 0, time.monotonic_ns()), self._render_camera_jpeg(cam_id, frm, force)
            if frm is not None:
                key = (cam_id, force, int(frm[2].seq), int(frm[2].monotonic_ns))
            else:
                key = (cam_id, force, None, int(time.monotonic() * 2))
            if cached is not None and cached[0] == key:
                return cached
            jpg = self._render_camera_jpeg(cam_id, frm, force)
            entry = (key, jpg)
            with self._lock:
                self._frame_cache[slot] = entry
            return entry

    def _render_camera_jpeg(self, cam_id: str, frm: Any, force_handeye_overlay: bool) -> bytes:
        if frm is not None:
            rgb, depth_m, meta = frm
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ov = self._palm_overlay_getter(cam_id) if self._palm_overlay_getter is not None else None
            if ov is not None:
                bgr = self._draw_palm_mediapipe_overlay(bgr, ov)
            else:
                bgr = self._apply_handeye_overlay(
                    cam_id, rgb, depth_m, meta, bgr, force_overlay=force_handeye_overlay
                )
        else:
            bgr = self._render_offline_banner(
                f"CAMERA OFFLINE: {cam_id}",
                "No live frames in SHM — check USB cable or camera assignment",
            )
        active_overlay = (
            self.is_palm_overlay_active(cam_id)
            or force_handeye_overlay
            or self.is_handeye_overlay_active(cam_id)
        )
        jpg = self._encode_jpeg(bgr, quality=86 if active_overlay else 92)
        valid_cams = {c.cam_id for c in getattr(getattr(self.bridge, "profile", None), "cameras", ())}
        if cam_id in valid_cams:
            with self._lock:
                self._cam_jpegs[cam_id] = jpg
        return jpg

    def _render_rgb_and_depth(self) -> tuple[np.ndarray, np.ndarray]:
        max_age = None if self.bridge.mock_sensors else 2.0
        frm = self.bridge.read_camera("wrist_rgbd", max_age_s=max_age)
        if frm is not None:
            rgb, depth_m, meta = frm
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ov = self._palm_overlay_getter("wrist_rgbd") if self._palm_overlay_getter is not None else None
            if ov is not None:
                bgr = self._draw_palm_mediapipe_overlay(bgr, ov)
            else:
                bgr = self._apply_handeye_overlay("wrist_rgbd", rgb, depth_m, meta, bgr, force_overlay=False)
        else:
            bgr = self._render_offline_banner(
                "CAMERA OFFLINE / NO SIGNAL",
                "wrist_rgbd stream unavailable — verify Orbbec / USB binding",
            )
            depth_m = None
            meta = None

        # Keep RGB cinema-clean: interactive Set-of-Mark corner brackets & frosted badges are
        # rendered at native Retina sharpness in the frontend HUD overlay.
        if depth_m is not None:
            dmin = float(meta.depth_valid_min_m if meta else 0.07)
            dmax = float(meta.depth_valid_max_m if meta else 1.20)
            valid = np.isfinite(depth_m) & (depth_m >= dmin) & (depth_m <= dmax)
            norm = np.zeros_like(depth_m, dtype=np.uint8)
            if np.any(valid):
                # Focus perceptual contrast on the tabletop manipulation range (0.14m .. 0.72m)
                lo = max(dmin, 0.14)
                hi = min(dmax, 0.72)
                clipped = np.clip((depth_m - lo) / max(1e-3, hi - lo), 0.0, 1.0)
                norm[valid] = (255.0 * (1.0 - clipped[valid])).astype(np.uint8)
            depth_bgr = _DEPTH_STUDIO_LUT[norm]
            depth_bgr[~valid] = (28, 22, 16)

            # Delicate 4cm elevation contour isolines for architectural topographic feel
            contour_band = np.abs(((depth_m * 25.0) % 1.0) - 0.5) > 0.465
            iso = valid & contour_band
            if np.any(iso):
                depth_bgr[iso] = np.clip(depth_bgr[iso].astype(np.int16) + 18, 0, 255).astype(np.uint8)

            center_d = float(depth_m[depth_m.shape[0] // 2, depth_m.shape[1] // 2])
        else:
            depth_bgr = np.full((360, 640, 3), (32, 24, 18), dtype=np.uint8)
            cv2.putText(
                depth_bgr,
                "NO DEPTH SIGNAL",
                (224, 184),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (198, 204, 212),
                1,
                cv2.LINE_AA,
            )
            center_d = 0.0

        # Minimalist broken hairline reticle at optical center
        dh, dw = depth_bgr.shape[:2]
        cx, cy = dw // 2, dh // 2
        ret_col = (252, 248, 242)
        cv2.line(depth_bgr, (cx - 14, cy), (cx - 4, cy), ret_col, 1, cv2.LINE_AA)
        cv2.line(depth_bgr, (cx + 4, cy), (cx + 14, cy), ret_col, 1, cv2.LINE_AA)
        cv2.line(depth_bgr, (cx, cy - 14), (cx, cy - 4), ret_col, 1, cv2.LINE_AA)
        cv2.line(depth_bgr, (cx, cy + 4), (cx, cy + 14), ret_col, 1, cv2.LINE_AA)
        cv2.circle(depth_bgr, (cx, cy), 1, ret_col, -1, cv2.LINE_AA)

        # Compact translucent depth readout pill beside reticle
        label_txt = f"{center_d:.3f} m" if (depth_m is not None and center_d > 0.0) else "N/A"
        tx, ty = cx + 14, cy - 8
        overlay = depth_bgr.copy()
        cv2.rectangle(overlay, (tx - 6, ty - 14), (tx + 68, ty + 5), (24, 19, 15), -1)
        cv2.addWeighted(overlay, 0.52, depth_bgr, 0.48, 0, depth_bgr)
        cv2.putText(depth_bgr, label_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (248, 244, 238), 1, cv2.LINE_AA)

        # Ultra-slim vertical depth LUT legend bar on right margin
        bar_x0, bar_x1 = dw - 14, dw - 9
        bar_y0, bar_y1 = int(dh * 0.16), int(dh * 0.84)
        bar_h = max(2, bar_y1 - bar_y0)
        grad_idx = np.linspace(255, 0, bar_h).astype(np.uint8)
        depth_bgr[bar_y0:bar_y1, bar_x0:bar_x1] = _DEPTH_STUDIO_LUT[grad_idx][:, None, :]
        return bgr, depth_bgr

    def _render_tactile(self) -> np.ndarray:
        tf = self.belief.tactile
        self._force_history.append(float(tf.total_force_adc))
        canvas = np.full((360, 640, 3), 18, dtype=np.uint8)

        def draw_pad(mat: list[list[float]], ox: int, oy: int, title: str, cop: tuple[float, float]) -> None:
            arr = np.asarray(mat, dtype=np.float32)
            cell_w, cell_h = 32, 36
            cv2.putText(canvas, title, (ox, oy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 225, 255), 1, cv2.LINE_AA)
            for r in range(4):
                for c in range(8):
                    v = float(arr[r, c]) if r < arr.shape[0] and c < arr.shape[1] else 0.0
                    u = int(np.clip(v / 600.0 * 255.0, 0, 255))
                    color = tuple(int(x) for x in cv2.applyColorMap(np.array([[u]], dtype=np.uint8), cv2.COLORMAP_INFERNO)[0, 0])
                    x0, y0 = ox + c * cell_w, oy + r * cell_h
                    cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 2, y0 + cell_h - 2), color, -1)
                    cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 2, y0 + cell_h - 2), (55, 65, 80), 1)
            # Draw Center of Pressure marker
            cx = int(ox + (cop[1] + 0.5) * cell_w)
            cy = int(oy + (cop[0] + 0.5) * cell_h)
            cv2.drawMarker(canvas, (cx, cy), (90, 255, 190), cv2.MARKER_CROSS, 12, 2)

        draw_pad(tf.left_4x8, 28, 52, f"LEFT 4x8 ({tf.left_force_adc:.0f} ADC)", tf.cop_left_rc)
        draw_pad(tf.right_4x8, 344, 52, f"RIGHT 4x8 ({tf.right_force_adc:.0f} ADC)", tf.cop_right_rc)

        # Draw force sparkline
        gx, gy, gw, gh = 28, 224, 584, 96
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (28, 36, 48), -1)
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (65, 82, 105), 1)
        hist = list(self._force_history)
        if len(hist) >= 2:
            max_f = max(500.0, max(hist) * 1.15)
            pts = []
            for idx, val in enumerate(hist):
                px = int(gx + (idx / max(1, len(hist) - 1)) * (gw - 8) + 4)
                py = int(gy + gh - 6 - (val / max_f) * (gh - 14))
                pts.append((px, py))
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (75, 220, 255), 2, cv2.LINE_AA)

        if not getattr(tf, "sensor_ok", True):
            slip_txt = "SENSOR OFFLINE"
            slip_col = (70, 130, 255)
        else:
            slip_txt = "SLIP ALERT!" if tf.slip_detected else "STABLE"
            slip_col = (70, 90, 255) if tf.slip_detected else (90, 235, 160)
        cv2.putText(
            canvas,
            f"TOTAL: {tf.total_force_adc:.0f} ADC | PEAK: {tf.peak_cell_adc:.0f} | TIER: {tf.force_tier} | {slip_txt}",
            (28, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            slip_col,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_pointcloud_and_grasps(self) -> np.ndarray:
        """Render real Open3D 3D colored point cloud + AnyGrasp/GraspNet/OBB 6-DoF parallel-jaw grippers."""
        with self._lock:
            yaw_deg = float(self._pc_yaw_deg)
            pitch_deg = float(self._pc_pitch_deg)
        meta_vg = self._vision_grasp_meta_getter() if self._vision_grasp_meta_getter is not None else {}
        return self._pc_renderer.render(
            self.bridge,
            self.belief,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            meta_vg=meta_vg,
        )

    def _is_calibration_running(self) -> bool:
        ag = getattr(self.belief, "active_graph", None)
        if not isinstance(ag, dict) or str(ag.get("status") or "") != "running":
            return False
        tokens = ("calib", "gravity", "sysid")
        if any(t in str(ag.get("graph_id") or "").lower() for t in tokens):
            return True
        if any(t in str(ag.get("current_node") or "").lower() for t in tokens):
            return True
        for node in ag.get("nodes") or ():
            if isinstance(node, dict):
                nid = str(node.get("node_id") or "").lower()
                pid = str(node.get("plugin_id") or "").lower()
                if any(t in nid or t in pid for t in tokens):
                    return True
        return False

    def _is_dynamic_sysid_running(self) -> bool:
        ag = getattr(self.belief, "active_graph", None)
        if not isinstance(ag, dict) or str(ag.get("status") or "") != "running":
            return False
        tokens = ("dynamic_sdp", "dyn_sdp")
        if any(t in str(ag.get("graph_id") or "").lower() for t in tokens):
            return True
        if any(t in str(ag.get("current_node") or "").lower() for t in tokens):
            return True
        for node in ag.get("nodes") or ():
            if isinstance(node, dict):
                nid = str(node.get("node_id") or "").lower()
                pid = str(node.get("plugin_id") or "").lower()
                if any(t in nid or t in pid for t in tokens):
                    return True
        return False

    def render_once(self) -> None:
        palm_active = self.is_palm_overlay_active("wrist_rgbd") or self.is_palm_dedicated_active()
        rgb_q = 86 if palm_active else 92
        with self._render_lock:
            if palm_active:
                tac_bgr = self._render_tactile()
                with self._lock:
                    self._jpegs["tactile"] = self._encode_jpeg(tac_bgr)
                return
            if self._is_dynamic_sysid_running():
                with self._lock:
                    if "rgb" in self._jpegs:
                        return
            if self._is_calibration_running():
                rgb_bgr, depth_bgr = self._render_rgb_and_depth()
                tac_bgr = self._render_tactile()
                with self._lock:
                    need_pc = "pointcloud" not in self._jpegs
                pc_bgr = self._render_pointcloud_and_grasps() if need_pc else None
                with self._lock:
                    self._jpegs["rgb"] = self._encode_jpeg(rgb_bgr, quality=rgb_q)
                    self._jpegs["depth"] = self._encode_jpeg(depth_bgr)
                    self._jpegs["tactile"] = self._encode_jpeg(tac_bgr)
                    if pc_bgr is not None:
                        self._jpegs["pointcloud"] = self._encode_jpeg(pc_bgr)
                return
            now_m = time.monotonic()
            tracking = self._eskf_overlay_getter and self._eskf_overlay_getter("wrist_rgbd") is not None
            with self._lock:
                need_depth = "depth" not in self._jpegs or (now_m - self._stream_access.get("depth", 0.0)) <= 3.0
                need_pc = "pointcloud" not in self._jpegs or (now_m - self._stream_access.get("pointcloud", 0.0)) <= 3.0
            depth_bgr = self._render_rgb_and_depth()[1] if need_depth else None
            tac_bgr = self._render_tactile()
            pc_bgr = self._render_pointcloud_and_grasps() if need_pc else None
            # RGB reuses the per-exposure encode served to live streams.
            rgb_jpg = None if tracking else self.camera_frame_jpeg("wrist_rgbd")[1]
            done_m = time.monotonic()
            with self._lock:
                if tracking:
                    self._jpegs.pop("rgb", None)
                else:
                    self._jpegs["rgb"] = rgb_jpg
                    self._stream_render_ts["rgb"] = done_m
                if depth_bgr is not None:
                    self._jpegs["depth"] = self._encode_jpeg(depth_bgr)
                    self._stream_render_ts["depth"] = done_m
                self._jpegs["tactile"] = self._encode_jpeg(tac_bgr)
                self._stream_render_ts["tactile"] = done_m
                if pc_bgr is not None:
                    self._jpegs["pointcloud"] = self._encode_jpeg(pc_bgr)
                    self._stream_render_ts["pointcloud"] = done_m

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            # Palm MJPEG is demand-driven (or disabled in dedicated window). Throttle background renders during palm/calibration to keep GPU/GIL free.
            period = (
                0.5
                if (
                    self.is_palm_overlay_active("wrist_rgbd")
                    or self.is_palm_dedicated_active()
                    or self._is_calibration_running()
                )
                else (1.0 / self.fps)
            )
            try:
                self.render_once()
            except Exception:
                pass
            rem = period - (time.perf_counter() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)
