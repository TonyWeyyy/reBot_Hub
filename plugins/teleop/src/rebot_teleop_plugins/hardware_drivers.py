"""Live physical teleop hardware reader threads (Xbox/JoyCon evdev HID, ARM102 Serial, Palm Vision v15).

All physical modalities feed strictly through MultiDeviceTeleopManager's v15 5-line safety armor
(<=8 deg pre-arm alignment, J2/J3 <= 1.2 rad/s clamp, 600 ms L2 + 200 ms L0 watchdogs, E-Stop latch).
"""

from __future__ import annotations

import glob
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from rebot_contracts import ControlMode, DetectedObject, RTCommandPacket, get_assets_root, log_hub_event

from .multi_device import MultiDeviceTeleopManager, TeleopDeviceType

# Verified B601-RS gripper_end -> wrist optical frame rotation (within ~0.8 deg of physical hand-eye calib):
#   cam +X (image right) -> gripper -Y
#   cam +Y (image down)  -> gripper -Z
#   cam +Z (optical fwd) -> gripper +X
_DEFAULT_R_TCP_CAM = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass
class _PalmDetection:
    u_px: float
    v_px: float
    bbox_xyxy: tuple[float, float, float, float]
    pinch_ratio: float | None
    confidence: float
    backend: str


def _find_hand_landmarker_model() -> Path | None:
    candidates = [
        get_assets_root() / "models" / "vision" / "hand_landmarker.task",
        Path("/home/tony/wey/rebot_assets/models/vision/hand_landmarker.task"),
        Path("/home/tony/wey/rebot_developer/rebot_CV_control/rebot_B601_rs_palm_follow_grasp/config/hand_landmarker.task"),
    ]
    for p in candidates:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


class _PalmDetectorEngine:
    """21-landmark MediaPipe HandLandmarker (VIDEO mode) with YCrCb fallback."""

    def __init__(self) -> None:
        self._mp: Any = None
        self._landmarker: Any = None
        self._last_ts_ms: int = 0
        self.backend_name: str = "ycrcb_fallback"

        model_path = _find_hand_landmarker_model()
        if model_path is not None:
            try:
                import mediapipe as mp  # type: ignore

                base_opts = mp.tasks.BaseOptions(model_asset_path=str(model_path))
                opts = mp.tasks.vision.HandLandmarkerOptions(
                    base_options=base_opts,
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
                self._mp = mp
                self.backend_name = "mediapipe"
            except Exception as exc:
                log_hub_event(
                    "teleop",
                    "mediapipe_init_fallback",
                    level="WARNING",
                    summary=f"MediaPipe HandLandmarker unavailable ({exc}); falling back to YCrCb detector",
                )
                self._landmarker = None
                self._mp = None
                self.backend_name = "ycrcb_fallback"

    def detect(self, rgb: np.ndarray | None) -> _PalmDetection | None:
        if rgb is None or rgb.size == 0 or rgb.ndim != 3:
            return None
        h, w = rgb.shape[:2]
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)

        if self._landmarker is not None and self._mp is not None:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_u8)
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = ts_ms
            res = self._landmarker.detect_for_video(mp_image, ts_ms)
            if not res.hand_landmarks:
                return None
            lm = res.hand_landmarks[0]
            # Landmark #9 = Middle Finger MCP (canonical palm center)
            u_px = float(np.clip(lm[9].x * w, 0.0, max(0.0, w - 1.0)))
            v_px = float(np.clip(lm[9].y * h, 0.0, max(0.0, h - 1.0)))
            xs = [float(np.clip(pt.x * w, 0.0, float(w))) for pt in lm]
            ys = [float(np.clip(pt.y * h, 0.0, float(h))) for pt in lm]
            bbox = (min(xs), min(ys), max(xs), max(ys))
            # Scale-invariant pinch ratio = dist(thumb #4, index #8) / dist(wrist #0, middle_mcp #9)
            pinch_dist = math.hypot(float(lm[4].x - lm[8].x), float(lm[4].y - lm[8].y))
            palm_scale = max(math.hypot(float(lm[0].x - lm[9].x), float(lm[0].y - lm[9].y)), 1e-4)
            pinch_ratio = float(pinch_dist / palm_scale)
            conf = 0.85
            try:
                if getattr(res, "handedness", None) and res.handedness[0]:
                    conf = float(res.handedness[0][0].score)
            except Exception:
                pass
            return _PalmDetection(
                u_px=u_px,
                v_px=v_px,
                bbox_xyxy=bbox,
                pinch_ratio=pinch_ratio,
                confidence=round(conf, 3),
                backend="mediapipe",
            )

        return self._detect_ycrcb(rgb_u8)

    @staticmethod
    def _detect_ycrcb(rgb_u8: np.ndarray) -> _PalmDetection | None:
        h, w = rgb_u8.shape[:2]
        ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        mask = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).astype(np.uint8) * 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < 1200.0:
            return None
        x, y, bw, bh = cv2.boundingRect(largest)
        moments = cv2.moments(largest)
        if moments["m00"] > 1e-3:
            u_px = float(moments["m10"] / moments["m00"])
            v_px = float(moments["m01"] / moments["m00"])
        else:
            u_px = float(x + 0.5 * bw)
            v_px = float(y + 0.5 * bh)
        conf = min(0.82, 0.45 + area / max(1.0, w * h * 0.35))
        return _PalmDetection(
            u_px=u_px,
            v_px=v_px,
            bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
            pinch_ratio=None,
            confidence=round(conf, 3),
            backend="ycrcb_fallback",
        )

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


def _sample_median_depth_m(depth_m: np.ndarray | None, cx: float, cy: float) -> float | None:
    """Sample robust foreground-quartile metric depth around palm center `(cx, cy)`."""
    if depth_m is None or depth_m.size == 0 or depth_m.ndim != 2:
        return None
    h, w = depth_m.shape[:2]
    ix = int(round(cx))
    iy = int(round(cy))
    for rad in (4, 9, 16):
        x0 = max(0, ix - rad)
        x1 = min(w, ix + rad + 1)
        y0 = max(0, iy - rad)
        y1 = min(h, iy + rad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = depth_m[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch >= 0.14) & (patch <= 1.15)]
        if valid.size >= 5:
            return float(np.percentile(valid, 35))
    return None


def _rot_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 3-vector axis * angle (rad)."""
    trace = float(np.trace(R))
    cos_a = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cos_a)
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float64)
    if abs(angle - math.pi) < 1e-4:
        diag = np.maximum(0.0, (np.diag(R) + 1.0) * 0.5)
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0.0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0.0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0.0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        return (axis / n) * angle if n > 1e-9 else np.zeros(3, dtype=np.float64)
    axis = np.array(
        [
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


def _load_wrist_rot_tcp_cam(cam_id: str) -> np.ndarray:
    """Load real EIH rotation T_cam2tcp[:3,:3] when non-simulated calibration exists; else B601-RS physical mount."""
    shared_file = get_assets_root() / "calibrations" / "handeye" / "eye_in_hand" / f"{cam_id}_latest.yaml"
    calib_file = shared_file if shared_file.is_file() else (get_assets_root() / "calibrations" / "cameras" / f"{cam_id}_latest.yaml")
    if calib_file.is_file():
        try:
            raw = yaml.safe_load(calib_file.read_text(encoding="utf-8")) or {}
            is_sim = bool(raw.get("is_simulated")) or str(raw.get("data_source", "")) == "sim_synthetic"
            if not is_sim and "t_cam2tcp_4x4" in raw:
                arr = np.asarray(raw.get("t_cam2tcp_4x4"), dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr[:3, :3])):
                    return arr[:3, :3].copy()
        except Exception:
            pass
    return _DEFAULT_R_TCP_CAM.copy()


class TeleopHardwareRunner:
    """Manages optional background hardware reader threads for physical teleop devices."""

    def __init__(self, manager: MultiDeviceTeleopManager, bridge: Any) -> None:
        self.manager = manager
        self.bridge = bridge
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._active_device: TeleopDeviceType | None = None
        self._active_cam_id: str = ""
        self._thread: threading.Thread | None = None
        self._active_lease_id: str | None = None
        self._q_target: np.ndarray | None = None
        self._gripper_target_deg: float | None = None
        self._handshake_sent = False
        self._palm_detected = False
        self._detector_backend = "none"
        self._frames_dispatched = 0
        self._last_error = ""
        self._hardware_probe: dict[str, Any] = {}

    @property
    def is_streaming(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive() and self._active_device is not None

    def probe_hardware(self) -> dict[str, Any]:
        """Non-destructively probe available Linux HID gamepads, serial leader ports, and RGB-D camera."""
        gamepads: list[str] = []
        try:
            import evdev  # type: ignore

            for path in evdev.list_devices():
                try:
                    dev = evdev.InputDevice(path)
                    name_low = (dev.name or "").lower()
                    if any(k in name_low for k in ("xbox", "joy-con", "nintendo", "dualsense", "gamepad", "controller")):
                        gamepads.append(f"{dev.name} ({path})")
                except Exception:
                    continue
        except Exception:
            pass

        serial_ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
        cam_ready = self.bridge.read_camera("wrist_rgbd") is not None
        self._hardware_probe = {
            "gamepads_detected": gamepads,
            "serial_ports_detected": serial_ports,
            "palm_camera_ready": cam_ready,
            "streaming": self.is_streaming,
            "active_stream_device": self._active_device.value if self._active_device else None,
            "cam_id": self._active_cam_id,
            "palm_detected": self._palm_detected,
            "detector_backend": self._detector_backend,
            "frames_dispatched": self._frames_dispatched,
            "last_error": self._last_error,
        }
        return dict(self._hardware_probe)

    def _resolve_palm_camera(self, preferred_cam: str) -> str | None:
        candidates: list[str] = []
        for cid in (preferred_cam.strip(), "wrist_rgbd", "front_rgb", "side_rgb"):
            if cid and cid not in candidates:
                candidates.append(cid)
        deadline = time.monotonic() + 0.40
        while True:
            for cid in candidates:
                if self.bridge.read_camera(cid) is not None:
                    return cid
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        return None

    def _clear_palm_overlay(self) -> None:
        try:
            belief = getattr(self.bridge, "belief", None)
            if belief is None:
                return
            remaining = [o for o in belief.detected_objects if o.label != "human_palm"]
            if len(remaining) != len(belief.detected_objects):
                belief.update_detections(remaining)
        except Exception:
            pass

    def start_stream(
        self,
        device_id: str | TeleopDeviceType,
        *,
        serial_port: str = "",
        cam_id: str = "",
    ) -> dict[str, Any]:
        dev = device_id if isinstance(device_id, TeleopDeviceType) else TeleopDeviceType(str(device_id))
        self.stop_stream()

        chosen_cam_id = ""
        if dev == TeleopDeviceType.PALM_VISION_V15:
            resolved = self._resolve_palm_camera(cam_id)
            if resolved is None:
                err = "no_camera_available"
                summary = "无法启动手掌追踪：未检测到可用相机画面（请检查 wrist_rgbd / USB 相机连接）"
                self._last_error = err
                log_hub_event("teleop", "stream_start_failed", level="WARNING", summary=summary, data={"device_id": dev.value})
                return {"ok": False, "streaming": False, "device_id": dev.value, "error": err, "summary": summary}
            chosen_cam_id = resolved
        elif dev == TeleopDeviceType.ARM102_LEADER and not serial_port.strip():
            err = "arm102_serial_port_not_configured"
            summary = "请先配置 ARM102 主从臂串口路径"
            self._last_error = err
            log_hub_event("teleop", "stream_start_failed", level="WARNING", summary=summary, data={"device_id": dev.value})
            return {"ok": False, "streaming": False, "device_id": dev.value, "error": err, "summary": summary}

        # Auto-arm non-leader modalities if start_stream() is called directly via REST
        devs_map = {d["device_id"]: d for d in self.manager.list_devices()}
        if not devs_map.get(dev.value, {}).get("armed"):
            if dev == TeleopDeviceType.ARM102_LEADER:
                return {
                    "ok": False,
                    "streaming": False,
                    "device_id": dev.value,
                    "error": "leader_q_required",
                    "summary": "请先通过 teleop/arm 完成 ARM102 主从角差 <= 8° 对齐检验",
                }
            st = self.bridge.read_joint_state()
            fq = list(st.q_act_rad) if st is not None else [0.0] * 6
            arm_res = self.manager.arm_device(dev, follower_q_rad=fq, arm=True)
            if not arm_res.get("ok"):
                return {**arm_res, "streaming": False}

        with self._lock:
            self._stop_evt.clear()
            self._active_device = dev
            self._active_cam_id = chosen_cam_id
            self._last_error = ""
            self._q_target = None
            self._gripper_target_deg = None
            self._handshake_sent = False
            self._palm_detected = False
            self._frames_dispatched = 0
            target_fn = {
                TeleopDeviceType.XBOX_GAMEPAD: self._evdev_gamepad_loop,
                TeleopDeviceType.JOYCON: self._evdev_gamepad_loop,
                TeleopDeviceType.ARM102_LEADER: self._arm102_serial_loop,
                TeleopDeviceType.PALM_VISION_V15: self._palm_vision_loop,
            }.get(dev)
            if target_fn is None:
                # Mobile 6D Pose is push-driven via /api/mobile/teleop_6d
                return {"ok": True, "streaming": True, "mode": "push_http", "device_id": dev.value}
            self._thread = threading.Thread(
                target=target_fn,
                args=(dev, serial_port, chosen_cam_id),
                daemon=True,
                name=f"rebot-teleop-{dev.value}",
            )
            self._thread.start()

        log_hub_event(
            "teleop",
            "stream_started",
            level="INFO",
            summary=f"Started teleop stream {dev.value} (cam={chosen_cam_id or '-'})",
            data={"device_id": dev.value, "cam_id": chosen_cam_id},
        )
        return {"ok": True, "streaming": True, "device_id": dev.value, "cam_id": chosen_cam_id}

    def _release_persistent_lease(self) -> None:
        with self._lock:
            lid = self._active_lease_id
            self._active_lease_id = None
            self._handshake_sent = False
        if lid:
            try:
                self.bridge.release_motion_lease(lid)
            except Exception:
                pass

    def stop_stream(self) -> None:
        with self._lock:
            prev_dev = self._active_device.value if self._active_device else ""
            t = self._thread
            self._stop_evt.set()
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=1.2)
        self._release_persistent_lease()
        self._clear_palm_overlay()
        with self._lock:
            self._thread = None
            self._active_device = None
            self._active_cam_id = ""
            self._q_target = None
            self._gripper_target_deg = None
            self._handshake_sent = False
            self._palm_detected = False
        if prev_dev:
            log_hub_event(
                "teleop",
                "stream_stopped",
                level="INFO",
                summary=f"Stopped teleop stream {prev_dev} (frames_dispatched={self._frames_dispatched})",
                data={"device_id": prev_dev, "frames_dispatched": self._frames_dispatched},
            )

    def _ensure_lease_and_send(
        self,
        dev: TeleopDeviceType,
        dq_step: np.ndarray | list[float],
        *,
        dt_s: float = 0.05,
        gripper_deg: float | None = None,
        max_speed_rad_s: float = 0.45,
    ) -> bool:
        """Sanitize/heartbeat L2 manager, renew lease cleanly, and send 20 Hz L0 TELEOP_STREAM keepalive."""
        try:
            sf = self.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                self._last_error = "estop_or_m6_latched"
                self._release_persistent_lease()
                return False
            if getattr(self.bridge, "backend_name", "") == "real" and not sf.motors_enabled:
                self._last_error = "real_motors_disabled"
                self._release_persistent_lease()
                return False

            st = self.bridge.read_joint_state()
            if st is None:
                return True

            q_cur = np.asarray(st.q_act_rad, dtype=np.float64)
            dq_arr = np.asarray(dq_step, dtype=np.float64).reshape(6)
            if float(np.max(np.abs(dq_arr))) >= 1e-5:
                ok, safe_dq, err = self.manager.sanitize_step(dev, dq_arr.tolist(), dt_s=dt_s)
                if not ok:
                    self._last_error = err
                    self._release_persistent_lease()
                    return False
            else:
                if not self.manager.heartbeat(dev):
                    self._last_error = "device_not_armed"
                    self._release_persistent_lease()
                    return False
                safe_dq = np.zeros(6, dtype=np.float64)

            with self._lock:
                lid = self._active_lease_id

            if lid is not None and hasattr(self.bridge, "leases"):
                try:
                    self.bridge.leases.heartbeat(lid)
                except RuntimeError:
                    with self._lock:
                        self._active_lease_id = None
                    lid = None

            if lid is None:
                lease = self.bridge.acquire_motion_lease(f"teleop_{dev.value}", ControlMode.TELEOP_STREAM)
                lid = lease.lease_id
                with self._lock:
                    self._active_lease_id = lid
                    self._q_target = q_cur.copy()
                    self._gripper_target_deg = float(st.gripper_deg)
                # Clear L0 SafeTeleopController local disarm latch cleanly if prior E-Stop latched it
                self.bridge.send_rt_command(
                    RTCommandPacket(
                        robot_id=self.bridge.robot_id,
                        lease_id=lid,
                        mode=ControlMode.TELEOP_STREAM,
                        q_des_rad=q_cur.tolist(),
                        gripper_deg=float(st.gripper_deg),
                        max_speed_rad_s=float(max_speed_rad_s),
                        armed=False,
                    )
                )
                self._handshake_sent = True
                time.sleep(0.015)

            if self._q_target is None or float(np.max(np.abs(self._q_target - q_cur))) > 0.14:
                self._q_target = q_cur.copy()
            self._q_target = self._q_target + safe_dq

            g_raw = float(
                gripper_deg
                if gripper_deg is not None
                else (self._gripper_target_deg if self._gripper_target_deg is not None else st.gripper_deg)
            )
            ee_cfg = self.bridge.profile.primary_robot().end_effector
            grip_lo = min(float(ee_cfg.closed_deg), float(ee_cfg.open_deg))
            grip_hi = max(float(ee_cfg.closed_deg), float(ee_cfg.open_deg))
            g_cmd = float(np.clip(g_raw, grip_lo, grip_hi))
            prev_g = float(self._gripper_target_deg if self._gripper_target_deg is not None else st.gripper_deg)
            is_closing = g_cmd < prev_g - 0.5
            self._gripper_target_deg = g_cmd

            self.bridge.send_rt_command(
                RTCommandPacket(
                    robot_id=self.bridge.robot_id,
                    lease_id=lid,
                    mode=ControlMode.TELEOP_STREAM,
                    q_des_rad=self._q_target.tolist(),
                    gripper_deg=g_cmd,
                    max_speed_rad_s=float(max_speed_rad_s),
                    tactile_guard_enabled=bool(is_closing and ee_cfg.tactile_sensor),
                    armed=True,
                )
            )
            self._frames_dispatched += 1
            return True
        except Exception as exc:
            self._last_error = str(exc)
            log_hub_event(
                "teleop",
                "dispatch_error",
                level="WARNING",
                summary=f"Teleop dispatch error ({dev.value}): {exc}",
                exc=exc,
            )
            self._release_persistent_lease()
            return False

    def _evdev_gamepad_loop(self, dev: TeleopDeviceType, _port: str, _cam_id: str = "") -> None:
        """Read Linux evdev HID joystick axes (Xbox / DualSense / Joy-Con) and map safely to delta_q."""
        try:
            import evdev  # type: ignore
        except Exception as exc:
            self._last_error = f"evdev_unavailable: {exc}"
            return

        target_dev = None
        for path in evdev.list_devices():
            try:
                cand = evdev.InputDevice(path)
                low = (cand.name or "").lower()
                if dev == TeleopDeviceType.JOYCON and ("joy-con" in low or "nintendo" in low):
                    target_dev = cand
                    break
                if dev == TeleopDeviceType.XBOX_GAMEPAD and any(k in low for k in ("xbox", "dualsense", "gamepad", "controller")):
                    target_dev = cand
                    break
            except Exception:
                continue

        if target_dev is None:
            self._last_error = f"no_physical_{dev.value}_detected_standby"
            return

        # Ensure non-blocking reads so stop_stream() never stalls waiting on HID fd
        try:
            os.set_blocking(target_dev.fd, False)
        except Exception:
            pass

        axis_ranges: dict[int, tuple[float, float]] = {}
        for code in (0, 1, 3, 4):
            try:
                ai = target_dev.absinfo(code)
                axis_ranges[code] = (float(ai.min), float(ai.max))
            except Exception:
                axis_ranges[code] = (-32768.0, 32767.0)

        axes = {0: 0.0, 1: 0.0, 3: 0.0, 4: 0.0}
        try:
            while not self._stop_evt.is_set():
                try:
                    r_events = list(target_dev.read()) if hasattr(target_dev, "read") else []
                except BlockingIOError:
                    r_events = []
                for ev in r_events:
                    if ev.type == evdev.ecodes.EV_ABS and ev.code in axes:
                        lo, hi = axis_ranges.get(ev.code, (-32768.0, 32767.0))
                        mid = 0.5 * (lo + hi)
                        span = max(1.0, 0.5 * (hi - lo))
                        norm = float(np.clip((float(ev.value) - mid) / span, -1.0, 1.0))
                        axes[ev.code] = norm if abs(norm) > 0.14 else 0.0
                dq = [axes[0] * 0.04, -axes[1] * 0.03, axes[4] * 0.03, axes[3] * 0.03, 0.0, 0.0]
                if not self._ensure_lease_and_send(dev, dq, dt_s=0.05, max_speed_rad_s=0.6):
                    break
                self._stop_evt.wait(timeout=0.05)
        except Exception as exc:
            self._last_error = str(exc)
        finally:
            self._release_persistent_lease()
            try:
                target_dev.close()
            except Exception:
                pass

    def _arm102_serial_loop(self, dev: TeleopDeviceType, serial_port: str, _cam_id: str = "") -> None:
        """Read 6-DoF joint angles (CSV radians) from ARM102 leader serial bus at 20 Hz."""
        port = serial_port.strip()
        if not port:
            self._last_error = "arm102_serial_port_not_configured"
            return
        try:
            import serial  # type: ignore

            ser = serial.Serial(port, 115200, timeout=0.05)
        except Exception as exc:
            self._last_error = f"arm102_open_failed: {exc}"
            return
        try:
            while not self._stop_evt.is_set():
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    if not self._ensure_lease_and_send(dev, [0.0] * 6, dt_s=0.05, max_speed_rad_s=0.6):
                        break
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    try:
                        leader_q = np.asarray([float(parts[i]) for i in range(6)], dtype=np.float64)
                        st = self.bridge.read_joint_state()
                        if st is not None:
                            ref_q = (
                                self._q_target
                                if self._q_target is not None
                                else np.asarray(st.q_act_rad, dtype=np.float64)
                            )
                            delta_q = (leader_q - ref_q).tolist()
                            grip = float(parts[6]) if len(parts) >= 7 else None
                            if not self._ensure_lease_and_send(dev, delta_q, dt_s=0.05, gripper_deg=grip, max_speed_rad_s=0.6):
                                break
                    except ValueError:
                        continue
        finally:
            ser.close()
            self._release_persistent_lease()

    def _palm_vision_loop(self, dev: TeleopDeviceType, _port: str, cam_id: str = "wrist_rgbd") -> None:
        """v15 Palm Vision tracker: 20 Hz MediaPipe HandLandmarker + Pinocchio Jacobian PBVS + keepalive."""
        dt_nom = 0.05
        standoff_m = 0.38
        deadzone_m = 0.025
        max_v_m_s = 0.14
        max_joint_rad_s = 0.45

        detector = _PalmDetectorEngine()
        self._detector_backend = detector.backend_name

        dyn: Any = None
        try:
            from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

            robot = self.bridge.profile.primary_robot()
            if robot.assets.urdf:
                dyn = PinocchioDynamicsModel(
                    robot.assets.urdf,
                    tcp_frame=robot.assets.tcp_frame,
                    joint_offset_rad=robot.joint_offset_rad,
                )
        except Exception as exc:
            log_hub_event(
                "teleop",
                "palm_pinocchio_fallback",
                level="WARNING",
                summary=f"Pinocchio model unavailable in palm tracker ({exc}); using bounded joint-space fallback",
            )
            dyn = None

        is_eih = cam_id == "wrist_rgbd"
        try:
            for c_cfg in self.bridge.profile.cameras:
                if c_cfg.cam_id == cam_id:
                    is_eih = c_cfg.role == "eye_in_hand"
                    break
        except Exception:
            pass

        R_tcp_cam = _load_wrist_rot_tcp_cam(cam_id)
        R_tcp_init: np.ndarray | None = None
        v_smooth = np.zeros(3, dtype=np.float64)
        last_seen_ts = 0.0
        last_overlay_ts = 0.0
        overlay_cleared = True

        # Cold-loading MediaPipe + Pinocchio can take 200-400 ms; refresh L2 heartbeat before entering 20 Hz loop
        self.manager.heartbeat(dev)

        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                frm = self.bridge.read_camera(cam_id)
                st = self.bridge.read_joint_state()
                if st is None:
                    self._stop_evt.wait(timeout=dt_nom)
                    continue

                q_eval = (
                    self._q_target.copy()
                    if self._q_target is not None
                    else np.asarray(st.q_act_rad, dtype=np.float64)
                )
                grip_cmd = self._gripper_target_deg
                dq_step = np.zeros(6, dtype=np.float64)

                det = detector.detect(frm[0]) if frm is not None else None
                now = time.monotonic()
                if det is not None and frm is not None:
                    _, depth_m, meta = frm
                    self._palm_detected = True
                    last_seen_ts = now
                    overlay_cleared = False

                    z_cam = _sample_median_depth_m(depth_m, det.u_px, det.v_px)
                    has_depth = z_cam is not None and is_eih
                    z_use = float(z_cam) if z_cam is not None else standoff_m

                    x_cam = (det.u_px - float(meta.cx)) * z_use / max(float(meta.fx), 1.0)
                    y_cam = (det.v_px - float(meta.cy)) * z_use / max(float(meta.fy), 1.0)
                    z_err = (z_use - standoff_m) if has_depth else 0.0
                    e_cam = np.array([x_cam, y_cam, z_err], dtype=np.float64)

                    # 2.5 cm radial deadzone to eliminate jitter while stationary
                    e_norm = float(np.linalg.norm(e_cam))
                    if e_norm <= deadzone_m:
                        e_eff = np.zeros(3, dtype=np.float64)
                    else:
                        e_eff = e_cam * ((e_norm - deadzone_m) / e_norm)

                    # Hysteresis pinch -> gripper control using profile calibrated limits
                    if det.pinch_ratio is not None:
                        _ee_p = self.bridge.profile.primary_robot().end_effector
                        if det.pinch_ratio < 0.28:
                            grip_cmd = float(_ee_p.closed_deg)
                        elif det.pinch_ratio > 0.55:
                            grip_cmd = float(_ee_p.open_deg)

                    p_palm_base = np.zeros(3, dtype=np.float64)
                    if dyn is not None:
                        tcp_pos, tcp_rot, J6 = dyn.fk_and_jacobian(q_eval)
                        if R_tcp_init is None:
                            R_tcp_init = tcp_rot.copy()
                        if is_eih:
                            R_cam_world = tcp_rot @ R_tcp_cam
                        else:
                            R_cam_world = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)[:3, :3]

                        p_palm_base = tcp_pos + R_cam_world @ np.array([x_cam, y_cam, z_use], dtype=np.float64)

                        if float(np.linalg.norm(e_eff)) > 1e-6:
                            v_raw = R_cam_world @ (np.array([1.15, 1.15, 0.90], dtype=np.float64) * e_eff)
                            spd = float(np.linalg.norm(v_raw))
                            if spd > max_v_m_s:
                                v_raw = v_raw * (max_v_m_s / spd)
                            v_smooth = 0.35 * v_raw + 0.65 * v_smooth

                            e_ori = _rot_to_axis_angle(R_tcp_init @ tcp_rot.T)
                            w_world = np.clip(1.5 * e_ori, -0.45, 0.45)

                            W = np.diag([1.0, 1.0, 1.0, 0.35, 0.35, 0.35])
                            Jw = W @ J6
                            twist_w = W @ np.concatenate([v_smooth, w_world])
                            lam2 = 0.06 * 0.06
                            dq_vel = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam2 * np.eye(6), twist_w)
                            dq_vel = np.clip(dq_vel, -max_joint_rad_s, max_joint_rad_s)
                            dq_step = dq_vel * dt_nom

                            # Joint soft limits without cradle-zero step jump
                            q_lo_eff = np.minimum(dyn.q_min + 0.02, q_eval)
                            q_hi_eff = np.maximum(dyn.q_max - 0.02, q_eval)
                            q_cand = np.clip(q_eval + dq_step, q_lo_eff, q_hi_eff)
                            dq_step = q_cand - q_eval

                            # Workspace pre-guard (including Y bounds from profile) so L0 SafeTeleopController stays safe
                            _ws_sh = self.bridge.profile.primary_robot().safety_shield
                            tcp_next = tcp_pos + (J6[:3, :] @ dq_step)
                            r_cur = math.hypot(float(tcp_pos[0]), float(tcp_pos[1]))
                            r_next = math.hypot(float(tcp_next[0]), float(tcp_next[1]))
                            y_lo = float(_ws_sh.workspace_min_m[1])
                            y_hi = float(_ws_sh.workspace_max_m[1])
                            if (
                                (r_next > 0.39 and r_next > r_cur)
                                or (float(tcp_next[2]) < 0.085 and float(tcp_next[2]) < float(tcp_pos[2]))
                                or (float(tcp_next[2]) > 0.56 and float(tcp_next[2]) > float(tcp_pos[2]))
                                or (float(tcp_next[0]) < 0.10 and float(tcp_next[0]) < float(tcp_pos[0]))
                                or (float(tcp_next[1]) < y_lo and float(tcp_next[1]) < float(tcp_pos[1]))
                                or (float(tcp_next[1]) > y_hi and float(tcp_next[1]) > float(tcp_pos[1]))
                            ):
                                dq_step[:] = 0.0
                        else:
                            v_smooth *= 0.5
                    else:
                        # Fallback joint-space servoing if Pinocchio URDF isn't available
                        if float(np.linalg.norm(e_eff)) > 1e-6:
                            dq_step[0] = float(np.clip(-e_eff[0] * 0.15, -0.015, 0.015))
                            dq_step[1] = float(np.clip(e_eff[2] * 0.12, -0.015, 0.015))
                            dq_step[2] = float(np.clip(-e_eff[1] * 0.12, -0.015, 0.015))
                        p_palm_base = np.array([0.35, -x_cam, max(0.10, 0.25 - y_cam)], dtype=np.float64)

                    if now - last_overlay_ts >= 0.10:
                        last_overlay_ts = now
                        belief = getattr(self.bridge, "belief", None)
                        if belief is not None:
                            others = [o for o in belief.detected_objects if o.label != "human_palm"]
                            palm_obj = DetectedObject(
                                obj_id=99,
                                label="human_palm",
                                color_tag="palm",
                                confidence=det.confidence,
                                bbox_xyxy=det.bbox_xyxy,
                                position_base_m=(
                                    round(float(p_palm_base[0]), 4),
                                    round(float(p_palm_base[1]), 4),
                                    round(float(p_palm_base[2]), 4),
                                ),
                                size_3d_m=(0.09, 0.09, 0.04),
                                fragility_hint="L1_ultra_fragile",
                                freshness_s=0.0,
                            )
                            belief.update_detections(others + [palm_obj])
                else:
                    self._palm_detected = False
                    v_smooth *= 0.5
                    if not overlay_cleared and last_seen_ts > 0.0 and (now - last_seen_ts) > 0.5:
                        self._clear_palm_overlay()
                        overlay_cleared = True

                if not self._ensure_lease_and_send(
                    dev,
                    dq_step,
                    dt_s=dt_nom,
                    gripper_deg=grip_cmd,
                    max_speed_rad_s=max_joint_rad_s,
                ):
                    break

                remain = dt_nom - (time.monotonic() - t0)
                if remain > 0:
                    self._stop_evt.wait(timeout=remain)
        except Exception as exc:
            self._last_error = str(exc)
            log_hub_event(
                "teleop",
                "palm_vision_loop_crashed",
                level="ERROR",
                summary=f"Palm vision tracking loop crashed: {exc}",
                exc=exc,
            )
        finally:
            detector.close()
            self._clear_palm_overlay()
            self._release_persistent_lease()
