"""L1 ReBotSensorDaemon: multi-camera (1-3 streams) + SEN0705 tactile -> POSIX SHM bus."""

from __future__ import annotations

from collections import deque
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rebot_contracts import (
    CameraConfig,
    CameraFrameMeta,
    HardwareProfile,
    ShmCameraRingBuffer,
    ShmStateChannel,
    ShmTactileChannel,
    log_hub_event,
    sanitize_ros_env,
)

from rebot_contracts.camera_binding import bound_handeye
from .cameras import BaseCameraDriver, create_camera_driver
from .tactile import BaseTactileDriver, MockTactileDriver, SEN0705TactileDriver, compute_tactile_features


def _quat_pos_to_mat4(pos: tuple[float, float, float], quat_wxyz: tuple[float, float, float, float]) -> list[float]:
    w, x, y, z = quat_wxyz
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), pos[0]],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), pos[1]],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return R.flatten().tolist()


def _default_wrist_cam2tcp_rot(pitch_down_deg: float = 15.0) -> np.ndarray:
    """Right-handed optical-to-gripper_end rotation: cam +Z -> gripper +X, cam +X -> -Y, cam +Y -> -Z."""
    R_base = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    th = np.deg2rad(float(pitch_down_deg))
    c, s = float(np.cos(th)), float(np.sin(th))
    # Pitch optical axis gently downward toward the gripper fingers (around cam +X)
    R_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )
    return R_base @ R_pitch


def _look_at_cam2base(eye_m: tuple[float, float, float], target_m: tuple[float, float, float]) -> np.ndarray:
    """Build a right-handed optical-frame T_cam2base (+Z toward target, +X right, +Y down)."""
    eye = np.asarray(eye_m, dtype=np.float64)
    tgt = np.asarray(target_m, dtype=np.float64)
    z_axis = tgt - eye
    zn = float(np.linalg.norm(z_axis))
    z_axis = z_axis / zn if zn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    xn = float(np.linalg.norm(x_axis))
    if xn < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_axis = x_axis / xn
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = eye
    return mat


def _nominal_wrist_pose(profile: HardwareProfile) -> np.ndarray:
    """Optical to TCP transform for uncalibrated previews only, from the installed URDF."""
    root = ET.parse(profile.primary_robot().assets.urdf)
    def fixed(name):
        origin = root.find(f"joint[@name='{name}'][@type='fixed']/origin")
        if origin is None:
            raise ValueError(f"Missing fixed joint {name}")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        return transform

    camera = fixed("j_attach_" + profile.assembly.wrist_mount) @ fixed("j_cam_color_optical")
    return np.linalg.solve(fixed("j_gripper_end"), camera)


class CaptureWindow:
    """One entry per newly published color frame, with independent depth freshness."""
    def __init__(self):
        self.frames = deque()
        self.start = None
        self.depth = 0

    def add(self, now, fresh_depth):
        if self.start is None:
            self.start = now
        self.frames.append((now, fresh_depth))
        self.depth += int(fresh_depth)
        while self.frames and self.frames[0][0] <= now - 60:
            self.depth -= int(self.frames.popleft()[1])

    def stats(self, now):
        if self.start is None or now - self.start < 60:
            return {}
        return {"color_60s_fps": round(len(self.frames) / 60, 2),
                "depth_60s_fps": round(self.depth / 60, 2),
                "capture_60s_passed": min(len(self.frames), self.depth) >= 3300}


class ReBotSensorDaemon:
    """Owns 1-3 cameras (Gemini 305 / Gemini 2 / UVC) and SEN0705 tactile array, writing to POSIX SHM."""

    def __init__(
        self,
        profile: HardwareProfile,
        *,
        force_mock: bool = False,
        shm_prefix: str = "rebot_shm",
        tactile_driver: BaseTactileDriver | None = None,
    ) -> None:
        sanitize_ros_env()
        self.profile = profile
        self.robot_cfg = profile.primary_robot()
        self.robot_id = self.robot_cfg.robot_id
        self.force_mock = bool(force_mock)
        self._shm_prefix = shm_prefix

        self._stop_evt = threading.Event()
        self._cam_stop_evt = threading.Event()
        self._cam_lock = threading.RLock()
        self._cam_threads: list[threading.Thread] = []
        self._tactile_thread: threading.Thread | None = None
        self._palm_sessions: dict[str, threading.Event] = {}
        self.capture_stats: dict[str, dict] = {}
        self.camera_warming: set[str] = set()
        self._cam_drivers: dict[str, BaseCameraDriver] = {}
        self.cam_rings: dict[str, ShmCameraRingBuffer] = {}
        self.active_cameras: list[str] = []
        self.skipped_optional_cameras: list[str] = []
        self.pending_manual_cameras: list[str] = []
        self.camera_errors: dict[str, str] = {}
        self.camera_hardware_info: dict[str, dict[str, Any]] = {}

        self.tactile_driver: BaseTactileDriver | None = tactile_driver
        self._tactile_opened: bool = False
        self._calibration_lock = threading.Lock()
        self._tare_lock = threading.Lock()
        self._rebind_tactile = threading.Event()
        self._tare_requested = threading.Event()
        self._tare_done = threading.Event()
        self._tare_error = ""
        self._verified_pair = False
        self._pair_epoch = 0
        self._pair_stage = "tare"
        self.shm_tactile: ShmTactileChannel | None = None
        self._shm_state_reader: ShmStateChannel | None = None
        self._last_state_attach_ts: float = 0.0
        self._tactile_owns_shm = False
        self._handeye_lock = threading.RLock()
        self._t_cam2tcp_cache: dict[str, np.ndarray] = {}
        self._t_cam2base_cache: dict[str, np.ndarray] = {}
        self._t_comp_cache: dict[str, np.ndarray] = {}

    def _load_t_cam2tcp(self, cam_cfg: CameraConfig) -> np.ndarray:
        """Load calibrated 4x4 T_cam2tcp from disk (or URDF wrist-mount default)."""
        with self._handeye_lock:
            cached = self._t_cam2tcp_cache.get(cam_cfg.cam_id)
            if cached is not None:
                return cached

        mat = np.eye(4, dtype=np.float64)
        comp_vec = np.zeros(3, dtype=np.float64)
        if self.force_mock:
            # The synthetic tabletop has one fixed virtual camera, independent of the host's hardware.
            mat[:3, :3] = _default_wrist_cam2tcp_rot(-17.0)
            mat[:3, 3] = [-0.063, 0.017, 0.049]
        raw = None if self.force_mock else bound_handeye(self.profile, cam_cfg)
        if raw:
            mat = np.asarray(raw["t_cam2tcp_4x4"], dtype=np.float64)
            comp = np.asarray(raw.get("hand_eye_compensation_m", []), dtype=np.float64)
            if comp.shape == (3,) and np.isfinite(comp).all():
                comp_vec = comp
        elif cam_cfg.mount_slot == "wrist" and not self.force_mock:
            self.robot_cfg.calibration_status.handeye_stale = True
            try:
                mat = _nominal_wrist_pose(self.profile)
            except (OSError, ValueError, ET.ParseError, np.linalg.LinAlgError):
                # Legacy URDFs can lack the optical frame. Keep the stream available for calibration.
                mat[:3, :3] = _default_wrist_cam2tcp_rot()

        with self._handeye_lock:
            self._t_cam2tcp_cache[cam_cfg.cam_id] = mat
            self._t_comp_cache[cam_cfg.cam_id] = comp_vec
        return mat

    def _load_t_cam2base_static(self, cam_cfg: CameraConfig) -> np.ndarray:
        """Load calibrated static 4x4 T_cam2base for Eye-to-Hand (front / side / overhead) cameras."""
        with self._handeye_lock:
            cached = self._t_cam2base_cache.get(cam_cfg.cam_id)
            if cached is not None:
                return cached

        if cam_cfg.mount_slot == "front" or "front" in cam_cfg.cam_id:
            mat = _look_at_cam2base((0.82, 0.0, 0.52), (0.25, 0.0, 0.05))
        elif cam_cfg.mount_slot == "side" or "side" in cam_cfg.cam_id:
            mat = _look_at_cam2base((0.28, -0.76, 0.46), (0.25, 0.0, 0.05))
        else:
            mat = _look_at_cam2base((0.25, 0.0, 0.85), (0.25, 0.0, 0.05))
        comp_vec = np.zeros(3, dtype=np.float64)

        raw = None if self.force_mock else bound_handeye(self.profile, cam_cfg)
        if raw:
            mat = np.asarray(raw["t_cam2base_4x4"], dtype=np.float64)
            comp = np.asarray(raw.get("hand_eye_compensation_m", []), dtype=np.float64)
            if comp.shape == (3,) and np.isfinite(comp).all():
                comp_vec = comp
        elif cam_cfg.mount_slot == "wrist" and not self.force_mock:
            self.robot_cfg.calibration_status.handeye_stale = True

        with self._handeye_lock:
            self._t_cam2base_cache[cam_cfg.cam_id] = mat
            self._t_comp_cache[cam_cfg.cam_id] = comp_vec
        return mat

    def reload_handeye(self, cam_id: str | None = None) -> None:
        """Invalidate cached EIH/ETH hand-eye transforms so newly solved calibrations take effect immediately."""
        with self._handeye_lock:
            if cam_id:
                self._t_cam2tcp_cache.pop(cam_id, None)
                self._t_cam2base_cache.pop(cam_id, None)
                self._t_comp_cache.pop(cam_id, None)
            else:
                self._t_cam2tcp_cache.clear()
                self._t_cam2base_cache.clear()
                self._t_comp_cache.clear()

    def _ensure_state_reader(self) -> ShmStateChannel | None:
        if self._shm_state_reader is not None:
            return self._shm_state_reader
        now = time.monotonic()
        if (now - self._last_state_attach_ts) < 1.0:
            return None
        self._last_state_attach_ts = now
        try:
            self._shm_state_reader = ShmStateChannel(
                self.robot_id, create=False, prefix=f"{self._shm_prefix}_state"
            )
        except FileNotFoundError:
            self._shm_state_reader = None
        return self._shm_state_reader

    def _read_live_t_cam2base(self, cam_cfg: CameraConfig) -> list[float]:
        if cam_cfg.role == "eye_in_hand":
            T_cam2tcp = self._load_t_cam2tcp(cam_cfg)
            comp = self._t_comp_cache.get(cam_cfg.cam_id)
            reader = self._ensure_state_reader()
            if reader is not None:
                st = reader.read()
                if st is not None:
                    T_tcp2base = np.asarray(_quat_pos_to_mat4(st.tcp_pos_m, st.tcp_quat_wxyz), dtype=np.float64).reshape(4, 4)
                    T_cam2base = (T_tcp2base @ T_cam2tcp).copy()
                    if comp is not None:
                        T_cam2base[:3, 3] += comp
                    return T_cam2base.flatten().tolist()
            T_out = T_cam2tcp.copy()
            if comp is not None:
                T_out[:3, 3] += comp
            return T_out.flatten().tolist()
        if cam_cfg.role == "eye_to_hand":
            T_cam2base = self._load_t_cam2base_static(cam_cfg).copy()
            comp = self._t_comp_cache.get(cam_cfg.cam_id)
            if comp is not None:
                T_cam2base[:3, 3] += comp
            return T_cam2base.flatten().tolist()
        return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def use_palm_camera(self, cam_id, session_stop):
        # Only the owning capture thread touches the SDK. A stopped session automatically
        # restores its previous mode, including after an emergency stop or servo exception.
        self._palm_sessions[cam_id] = session_stop

    def camera_switching(self, cam_id):
        drv = self._cam_drivers.get(cam_id)
        if not hasattr(drv, "set_palm_mode"):
            return False
        event = self._palm_sessions.get(cam_id)
        live = event is not None and not event.is_set()
        active_evt = getattr(drv, "_palm_session_evt", None)
        return (
            live != bool(getattr(drv, "palm_session_active", False))
            or (live and active_evt is not event)
            or bool(getattr(drv, "_restoring", False))
        )

    def _camera_loop(
        self,
        cam_cfg: CameraConfig,
        driver: BaseCameraDriver,
        ring: ShmCameraRingBuffer,
        stop_evt: threading.Event,
    ) -> None:
        period = 1.0 / max(1.0, float(cam_cfg.fps))
        seq = 0
        history = CaptureWindow()
        color_count = depth_count = 0
        window = time.monotonic()
        err_streak = 0
        settle_grace_until = 0.0
        while not self._stop_evt.is_set() and not stop_evt.is_set():
            t0 = time.perf_counter()
            frame = None
            try:
                if self.camera_switching(cam_cfg.cam_id):
                    event = self._palm_sessions.get(cam_cfg.cam_id)
                    live = event is not None and not event.is_set()
                    with self._cam_lock:
                        self.camera_warming.add(cam_cfg.cam_id)
                    driver.set_palm_mode(live)
                    hw = driver.hardware_info()
                    with self._cam_lock:
                        self.camera_hardware_info[cam_cfg.cam_id] = hw
                    log_hub_event("sensor_daemon", "palm_camera_mode", level="INFO",
                        summary=f"{cam_cfg.cam_id} palm={live} color={hw.get('color_profile')} depth={hw.get('depth_profile')}",
                        data={"fast": driver.palm_fast, "fallback": driver.fallback_reason})
                    window = time.monotonic()
                    color_count = depth_count = 0
                    history = CaptureWindow()
                    self.capture_stats.pop(cam_cfg.cam_id, None)
                    driver.palm_session_active = live
                    driver._palm_session_evt = event if live else None
                    err_streak = 0
                    settle_grace_until = time.monotonic() + 1.5
                frame = driver.read_frame()
                if frame is None or (getattr(driver, "palm_fast", False) and frame.depth_m is None):
                    if time.monotonic() >= settle_grace_until:
                        err_streak += 1
                    else:
                        stop_evt.wait(timeout=0.01)
                else:
                    err_streak = 0
            except Exception as exc:
                err_streak += 1
                self.camera_errors[cam_cfg.cam_id] = str(exc)
                frame = None

            if err_streak >= 15 and not self.force_mock:
                history = CaptureWindow()
                self.capture_stats.pop(cam_cfg.cam_id, None)
                window = time.monotonic()
                color_count = depth_count = 0
                with self._cam_lock:
                    self.camera_warming.add(cam_cfg.cam_id)
                if getattr(driver, "palm_fast", False):
                    try:
                        driver.set_palm_mode(False)
                        driver.fallback_reason = "高速流连续丢帧，已恢复原配置"
                        with self._cam_lock:
                            self.camera_hardware_info[cam_cfg.cam_id] = driver.hardware_info()
                        err_streak = 0
                        settle_grace_until = time.monotonic() + 1.5
                        continue
                    except Exception as exc:
                        self.camera_errors[cam_cfg.cam_id] = str(exc)
                # Attempt clean driver reopen after consecutive USB hiccups
                err_streak = 0
                try:
                    driver.close()
                    if hasattr(driver, "palm_session_active"):
                        driver.palm_session_active = False
                except Exception:
                    pass
                stop_evt.wait(timeout=0.5)
                if self._stop_evt.is_set() or stop_evt.is_set():
                    break
                try:
                    driver.open()
                    self.camera_errors.pop(cam_cfg.cam_id, None)
                    log_hub_event(
                        "sensor_daemon",
                        "camera_reopened",
                        level="INFO",
                        summary=f"Camera {cam_cfg.cam_id} recovered after USB hiccup",
                        data={"cam_id": cam_cfg.cam_id, "driver": cam_cfg.driver},
                    )
                except Exception as exc:
                    self.camera_errors[cam_cfg.cam_id] = f"reopen_failed: {exc}"
                    log_hub_event(
                        "sensor_daemon",
                        "camera_reopen_failed",
                        level="WARNING",
                        summary=f"Camera {cam_cfg.cam_id} reopen failed: {exc}",
                        data={"cam_id": cam_cfg.cam_id, "driver": cam_cfg.driver},
                    )
                    stop_evt.wait(timeout=1.5)
                    continue

            if frame is not None:
                seq += 1
                meta = CameraFrameMeta(
                    cam_id=cam_cfg.cam_id,
                    role=cam_cfg.role,
                    frame_id=f"{cam_cfg.cam_id}_optical",
                    width=cam_cfg.width,
                    height=cam_cfg.height,
                    fx=frame.fx,
                    fy=frame.fy,
                    cx=frame.cx,
                    cy=frame.cy,
                    has_depth=(frame.depth_m is not None),
                    depth_valid_min_m=float(cam_cfg.depth_valid_range_m[0]),
                    depth_valid_max_m=float(cam_cfg.depth_valid_range_m[1]),
                    t_cam2base_flat16=self._read_live_t_cam2base(cam_cfg),
                    seq=seq,
                    monotonic_ns=frame.monotonic_ns,
                )
                try:
                    ring.write(frame.rgb, frame.depth_m, meta)
                    with self._cam_lock:
                        self.camera_warming.discard(cam_cfg.cam_id)
                    fresh_depth = frame.depth_m is not None and getattr(driver, "depth_new", True)
                    now = time.monotonic()
                    history.add(now, fresh_depth)
                    color_count += 1
                    depth_count += int(fresh_depth)
                    elapsed = now - window
                    if elapsed >= 1.0:
                        self.capture_stats[cam_cfg.cam_id] = {
                            "sample_time": now, "color_fps": round(color_count / elapsed, 1),
                            "depth_fps": round(depth_count / elapsed, 1),
                            "palm_fast": getattr(driver, "palm_fast", False),
                            "camera_fallback": getattr(driver, "fallback_reason", ""),
                            **history.stats(now),
                        }
                        window = now
                        color_count = depth_count = 0
                except Exception as exc:
                    self.camera_errors[cam_cfg.cam_id] = str(exc)
            rem = period - (time.perf_counter() - t0)
            if rem > 0.0 and not getattr(driver, "palm_fast", False):
                stop_evt.wait(timeout=rem)

    def request_tare(self):
        """Serial reads and tare must have one owner: the sensor thread."""
        with self._tare_lock:
            self._verified_pair = False
            self._pair_stage = "tare"
            self._pair_epoch += 1
            self._tare_error = ""
            req_id = getattr(self, "_tare_req_id", 0) + 1
            self._tare_req_id = req_id
            self._tare_done.clear()
            self._tare_requested.set()
            if not self._tare_done.wait(4.0):
                self._tare_requested.clear()
                raise RuntimeError("触觉归零超时")
            if getattr(self, "_tare_done_id", req_id) != req_id:
                raise RuntimeError("触觉归零请求已过期")
            if self._tare_error:
                raise RuntimeError(self._tare_error)

    def _tactile_loop(self, driver: BaseTactileDriver, channel: ShmTactileChannel) -> None:
        period = 1.0 / max(5.0, float(self.robot_cfg.tactile_hz))
        seq = 0
        from rebot_contracts import v13
        strict = v13.installed(self.profile) and not self.force_mock
        monitor = v13.SlipMonitor()
        prev_cop_l = None
        prev_cop_r = None
        prev_total = 0.0
        retry_interval_s = max(0.01, float(getattr(self, "_tactile_retry_interval_s", 5.0)))
        last_retry_ts = time.monotonic() if not self._tactile_opened else 0.0
        reconnect_fail_logged = False
        zeros = np.zeros((4, 8), dtype=np.float32)

        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            if self._rebind_tactile.is_set():
                self._rebind_tactile.clear()
                strict = v13.installed(self.profile) and not self.force_mock
                self._verified_pair = False
                self._pair_stage = "tare"
                self._pair_epoch += 1
                monitor = v13.SlipMonitor()
                if isinstance(driver, SEN0705TactileDriver):
                    driver.close()
                    ee = self.robot_cfg.end_effector
                    driver.left_port, driver.right_port = ee.tactile_left_port, ee.tactile_right_port
                    driver.left_gain, driver.right_gain = v13.GAINS if strict else (ee.tactile_left_gain, ee.tactile_right_gain)
                    for field in ("left_flip_length","right_flip_length","left_flip_width","right_flip_width"):
                        setattr(driver, field, getattr(ee, "tactile_"+field))
                    driver.require_v13 = strict
                    driver._baseline_l.fill(0.)
                    driver._baseline_r.fill(0.)
                    driver._last_l.fill(0.)
                    driver._last_r.fill(0.)
                    driver.last_pair_complete = False
                    driver._has_ever_read = False
                    self._tactile_opened = False
                    last_retry_ts = 0.
            if not self._tactile_opened or not driver.is_healthy:
                now = time.monotonic()
                if not self.force_mock and (now - last_retry_ts) >= retry_interval_s:
                    last_retry_ts = now
                    try:
                        driver.open()
                        if not strict:
                            driver.tare(samples=5)
                        self._tactile_opened = True
                        reconnect_fail_logged = False
                        log_hub_event(
                            "sensor_daemon",
                            "tactile_reconnected",
                            level="INFO",
                            summary="SEN0705 tactile sensors reconnected",
                            data={
                                "ports": getattr(driver, "active_ports", {}),
                                "resolved": getattr(driver, "resolved_ports", {}),
                                "chips": getattr(driver, "adapter_chips", {}),
                            },
                        )
                    except Exception as exc:
                        self._tactile_opened = False
                        if not reconnect_fail_logged:
                            reconnect_fail_logged = True
                            log_hub_event(
                                "sensor_daemon",
                                "tactile_reconnect_failed",
                                level="WARNING",
                                summary=f"SEN0705 tactile reconnect failed (muting further retries until reconnected): {exc}",
                            )

            if self._tare_requested.is_set():
                self._tare_requested.clear()
                try:
                    if not self._tactile_opened:
                        raise RuntimeError("触觉离线")
                    driver.tare(samples=15)
                except Exception as exc:
                    self._tare_error = str(exc)
                finally:
                    self._tare_done_id = getattr(self, "_tare_req_id", 0)
                    self._tare_done.set()
            if self._tactile_opened:
                try:
                    l_arr, r_arr = driver.read_raw_arrays()
                    healthy = bool(driver.is_healthy)
                    if self.profile.assembly.end_effector == "tactile_gripper_v13" and isinstance(driver, SEN0705TactileDriver):
                        # Partial reads may contain the previous pressure array from one finger.
                        healthy = healthy and driver.last_pair_complete
                        if not healthy:
                            l_arr, r_arr = zeros, zeros
                    if not healthy:
                        reconnect_fail_logged = False
                except Exception:
                    l_arr, r_arr = zeros, zeros
                    healthy = False
                    self._tactile_opened = False
                    reconnect_fail_logged = False
            else:
                l_arr, r_arr = zeros, zeros
                healthy = False

            seq += 1
            tf = compute_tactile_features(
                l_arr,
                r_arr,
                robot_id=self.robot_id,
                seq=seq,
                prev_cop_left=prev_cop_l,
                prev_cop_right=prev_cop_r,
                prev_total=prev_total,
                sensor_ok=healthy,
            )
            if strict:
                if not healthy:
                    self._verified_pair = False
                    self._pair_epoch += 1
                    self._pair_stage = "tare"
                    self.robot_cfg.calibration_status.tactile_stale = True
                tf.v13_verified = self._verified_pair and healthy
                tf.slip_detected = monitor.update(tf)
            prev_cop_l = tf.cop_left_rc
            prev_cop_r = tf.cop_right_rc
            prev_total = tf.total_force_adc
            try:
                channel.write(tf)
            except Exception:
                pass
            rem = period - (time.perf_counter() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)

    def get_camera_hardware_info(self) -> dict[str, dict[str, Any]]:
        with self._cam_lock:
            return {cid: dict(info) for cid, info in self.camera_hardware_info.items()}

    def _start_cameras_locked(
        self,
        cameras: list[CameraConfig],
        *,
        allow_required_skip: bool = False,
        skip_manual_bind: bool = False,
    ) -> dict[str, Any]:
        self._cam_stop_evt = threading.Event()
        self.active_cameras.clear()
        self.skipped_optional_cameras.clear()
        self.pending_manual_cameras.clear()
        self.camera_errors.clear()
        self.camera_hardware_info.clear()
        for cam_cfg in cameras:
            if (
                skip_manual_bind
                and not cam_cfg.required
                and cam_cfg.driver == "uvc"
                and (cam_cfg.manual_bind_on_startup or cam_cfg.mount_slot in ("front", "side"))
            ):
                self.pending_manual_cameras.append(cam_cfg.cam_id)
                self.skipped_optional_cameras.append(cam_cfg.cam_id)
                log_hub_event(
                    "sensor_daemon",
                    "camera_awaiting_manual_bind",
                    level="INFO",
                    summary=f"External UVC camera {cam_cfg.cam_id} awaits manual selection on startup",
                    data={"cam_id": cam_cfg.cam_id, "mount_slot": cam_cfg.mount_slot, "serial": cam_cfg.serial},
                )
                continue
            try:
                drv = create_camera_driver(cam_cfg, force_mock=self.force_mock)
                drv.open()
                hw = (drv.hardware_info() if hasattr(drv, "hardware_info") else {}) or {}
                if isinstance(hw, dict) and hw:
                    self.camera_hardware_info[cam_cfg.cam_id] = dict(hw)
                    if not self.force_mock:
                        det_model = str(hw.get("detected_model") or "").strip()
                        if det_model:
                            cam_cfg.product_name = det_model
                        det_serial = str(hw.get("serial") or "").strip()
                        if det_serial and not cam_cfg.serial:
                            cam_cfg.serial = det_serial
                        det_dev = str(hw.get("device") or "").strip()
                        if det_dev:
                            cam_cfg.device = det_dev
                        det_port = str(hw.get("usb_port") or "").strip()
                        if det_port:
                            cam_cfg.usb_port = det_port
                log_hub_event(
                    "sensor_daemon",
                    "camera_opened",
                    level="INFO",
                    summary=f"Camera {cam_cfg.cam_id} opened ({cam_cfg.driver} requested={cam_cfg.width}x{cam_cfg.height}@{cam_cfg.fps}, color={hw.get('color_profile')}, depth={hw.get('depth_profile')}, mock={self.force_mock})",
                    data={
                        "cam_id": cam_cfg.cam_id,
                        "driver": cam_cfg.driver,
                        "detected_model": (hw.get("detected_model") if isinstance(hw, dict) else "") or cam_cfg.product_name,
                        "device": cam_cfg.device,
                        "serial": cam_cfg.serial,
                        "usb_port": cam_cfg.usb_port,
                        "mock": self.force_mock,
                    },
                )
            except Exception as exc:
                self.camera_errors[cam_cfg.cam_id] = str(exc)
                if cam_cfg.required and not allow_required_skip:
                    log_hub_event(
                        "sensor_daemon",
                        "camera_open_failed",
                        level="ERROR",
                        summary=f"Camera {cam_cfg.cam_id} open failed (required={cam_cfg.required}): {exc}",
                        data={"cam_id": cam_cfg.cam_id, "driver": cam_cfg.driver, "device": cam_cfg.device, "serial": cam_cfg.serial},
                        exc=exc,
                    )
                    raise
                log_hub_event(
                    "sensor_daemon",
                    "camera_optional_skipped",
                    level="INFO",
                    summary=f"Optional camera {cam_cfg.cam_id} not connected (skipped): {exc}",
                    data={"cam_id": cam_cfg.cam_id, "driver": cam_cfg.driver, "device": cam_cfg.device, "serial": cam_cfg.serial},
                )
                self.skipped_optional_cameras.append(cam_cfg.cam_id)
                continue
            ring = ShmCameraRingBuffer(
                cam_cfg.cam_id,
                width=cam_cfg.width,
                height=cam_cfg.height,
                slots=4,
                create=True,
                prefix=f"{self._shm_prefix}_cam",
            )
            self._cam_drivers[cam_cfg.cam_id] = drv
            self.cam_rings[cam_cfg.cam_id] = ring
            self.active_cameras.append(cam_cfg.cam_id)
            t = threading.Thread(
                target=self._camera_loop,
                args=(cam_cfg, drv, ring, self._cam_stop_evt),
                daemon=True,
                name=f"rebot-cam-{cam_cfg.cam_id}",
            )
            t.start()
            self._cam_threads.append(t)
        return {
            "ok": True,
            "active_cameras": list(self.active_cameras),
            "skipped_optional_cameras": list(self.skipped_optional_cameras),
            "errors": dict(self.camera_errors),
        }

    def _stop_cameras_locked(self) -> None:
        self._cam_stop_evt.set()
        alive_threads = []
        for t in self._cam_threads:
            t.join(timeout=3.0)
            if t.is_alive():
                alive_threads.append(t)
        self._cam_threads.clear()
        if not alive_threads:
            for drv in self._cam_drivers.values():
                try:
                    drv.close()
                except Exception:
                    pass
            for ring in self.cam_rings.values():
                try:
                    ring.close()
                    ring.unlink()
                except Exception:
                    pass
        else:
            log_hub_event(
                "sensor_daemon",
                "camera_join_timeout",
                level="WARNING",
                summary=f"{len(alive_threads)} camera thread(s) still busy on stop; deferring close/unlink",
            )
        self._palm_sessions.clear()
        self.capture_stats.clear()
        self.camera_warming.clear()
        self._cam_drivers.clear()
        self.cam_rings.clear()
        self.active_cameras.clear()
        self.camera_hardware_info.clear()

    def rebind_cameras(self, cameras: list[CameraConfig], *, skip_manual_bind: bool = False) -> dict[str, Any]:
        """Hot-swap active camera drivers & POSIX SHM rings without restarting gateway."""
        with self._cam_lock:
            self._stop_cameras_locked()
            self.profile.cameras = list(cameras)
            self.reload_handeye()
            return self._start_cameras_locked(
                self.profile.cameras,
                allow_required_skip=True,
                skip_manual_bind=skip_manual_bind,
            )

    def start(self) -> None:
        self._stop_evt.clear()
        self._ensure_state_reader()

        try:
            with self._cam_lock:
                self._start_cameras_locked(
                    self.profile.cameras,
                    allow_required_skip=False,
                    skip_manual_bind=not self.force_mock,
                )

            # Start tactile sensor thread (non-fatal on real HW if SEN0705 dongle is unplugged)
            if self.robot_cfg.end_effector.tactile_sensor:
                if self.tactile_driver is None:
                    ee_cfg = self.robot_cfg.end_effector
                    self.tactile_driver = (
                        MockTactileDriver(self.robot_id)
                        if self.force_mock
                        else SEN0705TactileDriver(
                            port=ee_cfg.tactile_port,
                            baudrate=ee_cfg.tactile_baudrate,
                            left_port=ee_cfg.tactile_left_port,
                            right_port=ee_cfg.tactile_right_port,
                            left_gain=ee_cfg.tactile_left_gain,
                            right_gain=ee_cfg.tactile_right_gain,
                            left_flip_length=ee_cfg.tactile_left_flip_length,
                            left_flip_width=ee_cfg.tactile_left_flip_width,
                            right_flip_length=ee_cfg.tactile_right_flip_length,
                            right_flip_width=ee_cfg.tactile_right_flip_width,
                        )
                    )
                try:
                    from rebot_contracts import v13
                    strict = v13.installed(self.profile) and not self.force_mock
                    self._verified_pair = False
                    self._pair_stage = "tare"
                    if strict:
                        self.robot_cfg.calibration_status.tactile_stale = True
                        self.tactile_driver.require_v13 = True
                        self.tactile_driver.left_gain, self.tactile_driver.right_gain = v13.GAINS
                    self.tactile_driver.open()
                    if not strict:
                        self.tactile_driver.tare(samples=3 if self.force_mock else 10)
                    self._tactile_opened = True
                    log_hub_event(
                        "sensor_daemon",
                        "tactile_opened",
                        level="INFO",
                        summary=f"Tactile driver ready ({type(self.tactile_driver).__name__}, mock={self.force_mock})",
                        data={
                            "ports": getattr(self.tactile_driver, "active_ports", {}),
                            "resolved": getattr(self.tactile_driver, "resolved_ports", {}),
                            "chips": getattr(self.tactile_driver, "adapter_chips", {}),
                            "device_info": getattr(self.tactile_driver, "device_info", {}),
                        },
                    )
                except Exception as exc:
                    log_hub_event(
                        "sensor_daemon",
                        "tactile_open_failed",
                        level="ERROR" if self.force_mock else "WARNING",
                        summary=f"Tactile sensor open failed (will auto-retry): {exc}",
                        exc=exc if self.force_mock else None,
                    )
                    if self.force_mock:
                        raise
                    self._tactile_opened = False
                try:
                    self.shm_tactile = ShmTactileChannel(
                        self.robot_id, create=False, prefix=f"{self._shm_prefix}_tactile"
                    )
                    self._tactile_owns_shm = False
                except FileNotFoundError:
                    self.shm_tactile = ShmTactileChannel(
                        self.robot_id, create=True, prefix=f"{self._shm_prefix}_tactile"
                    )
                    self._tactile_owns_shm = True
                self._tactile_thread = threading.Thread(
                    target=self._tactile_loop,
                    args=(self.tactile_driver, self.shm_tactile),
                    daemon=True,
                    name="rebot-tactile",
                )
                self._tactile_thread.start()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        self._stop_evt.set()
        with self._cam_lock:
            self._stop_cameras_locked()
        if self._tactile_thread is not None:
            self._tactile_thread.join(timeout=1.0)
            self._tactile_thread = None
        if self.tactile_driver is not None:
            try:
                self.tactile_driver.close()
            except Exception:
                pass
            self._tactile_opened = False
        if self.shm_tactile is not None:
            try:
                self.shm_tactile.close()
                if self._tactile_owns_shm:
                    self.shm_tactile.unlink()
            except Exception:
                pass
            self.shm_tactile = None
        if self._shm_state_reader is not None:
            try:
                self._shm_state_reader.close()
            except Exception:
                pass
            self._shm_state_reader = None
