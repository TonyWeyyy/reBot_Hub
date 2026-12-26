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
from .camera_discovery import scan_usb_cameras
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

    camera = fixed("j_attach_" + profile.assembly.wrist_mount)
    if root.find("joint[@name='j_attach_wrist_camera']") is not None:
        camera = camera @ fixed("j_attach_wrist_camera")
    camera = camera @ fixed("j_cam_color_optical")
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
        self.background_cameras = False
        self.camera_starting = set()
        self._camera_openers = []
        self._cam_stop_evt = threading.Event()
        # Only lifecycle callers take this lock. A capture may still need _cam_lock
        # to publish its last frame while rebind/stop waits for it to exit.
        self._cam_lifecycle_lock = threading.Lock()
        self._cam_lock = threading.RLock()
        self._cam_join_timeout_s = 3.0
        self._cleanup_pending: threading.Event | None = None
        self._camera_epoch = 0
        self._bound_cameras: list[CameraConfig] = []
        self._cam_threads: list[threading.Thread] = []
        self._cam_stop_evts: dict[str, threading.Event] = {}
        self._cam_threads_by_id: dict[str, threading.Thread] = {}
        self._exclusively_released: dict[str, CameraConfig] = {}
        self._tactile_thread: threading.Thread | None = None
        self._palm_sessions: dict[str, threading.Event] = {}
        self._cam_frame_conds: dict[str, threading.Condition] = {}
        self._cam_frame_seqs: dict[str, int] = {}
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
        self._tactile_stop = threading.Event()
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
        self._joint_samples = deque(maxlen=40)
        self._joint_lock = threading.Lock()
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

    def sample_joints(self, state):
        with self._joint_lock:
            if not self._joint_samples or state.monotonic_ns > self._joint_samples[-1].monotonic_ns:
                self._joint_samples.append(state)

    def joint_at_exposure(self, timestamp_ns, latest):
        """Nearest real sample, within both freshness bounds and the same safety epoch."""
        if latest is not None:
            self.sample_joints(latest)
            if latest.m6_fault_latched or latest.estop_latched:
                return latest
        now = time.monotonic_ns()
        with self._joint_lock:
            if not self._joint_samples:
                return None
            current = self._joint_samples[-1]
            return min((j for j in self._joint_samples
                        if 0 <= now-j.monotonic_ns < 100_000_000
                        and abs(timestamp_ns-j.monotonic_ns) <= 100_000_000
                        and j.active_mode == current.active_mode
                        and j.safety_fault_epoch == current.safety_fault_epoch
                        and j.m6_fault_latched == current.m6_fault_latched
                        and j.estop_latched == current.estop_latched),
                       key=lambda j: abs(timestamp_ns-j.monotonic_ns), default=None)

    def _read_live_t_cam2base(self, cam_cfg: CameraConfig, timestamp_ns=None) -> list[float]:
        if cam_cfg.role == "eye_in_hand":
            T_cam2tcp = self._load_t_cam2tcp(cam_cfg).copy()
            comp = self._t_comp_cache.get(cam_cfg.cam_id)
            reader = self._ensure_state_reader()
            if reader is not None:
                st = reader.read()
                if timestamp_ns is not None and self.background_cameras:
                    st = self.joint_at_exposure(timestamp_ns, st)
                if st is not None and 0 <= time.monotonic_ns()-st.monotonic_ns < 100_000_000:
                    T_tcp2base = np.asarray(_quat_pos_to_mat4(st.tcp_pos_m, st.tcp_quat_wxyz), dtype=np.float64).reshape(4, 4)
                    T_cam2base = T_tcp2base @ T_cam2tcp
                    if comp is not None:
                        # Apply hand-eye residual compensation in BASE frame (matches rebot_grasp camera_utils.py)
                        T_cam2base[:3, 3] += comp
                    return T_cam2base.flatten().tolist()
            # A camera-to-TCP transform cannot substitute for camera-to-base.
            return np.eye(4).flatten().tolist()
        if cam_cfg.role == "eye_to_hand":
            T_cam2base = self._load_t_cam2base_static(cam_cfg).copy()
            comp = self._t_comp_cache.get(cam_cfg.cam_id)
            if comp is not None:
                T_cam2base[:3, 3] += comp
            return T_cam2base.flatten().tolist()
        return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def _get_cam_cond(self, cam_id: str) -> threading.Condition:
        with self._cam_lock:
            cond = self._cam_frame_conds.get(cam_id)
            if cond is None:
                cond = threading.Condition()
                self._cam_frame_conds[cam_id] = cond
            return cond

    def wait_for_camera_frame(self, cam_id: str, last_seq: int, timeout_s: float = 0.015) -> int:
        cond = self._get_cam_cond(cam_id)
        with cond:
            cur = self._cam_frame_seqs.get(cam_id, 0)
            if cur == last_seq and not self._stop_evt.is_set():
                cond.wait(timeout=max(0.0, float(timeout_s)))
                cur = self._cam_frame_seqs.get(cam_id, 0)
            return cur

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
        palm_fast_failed_evt: threading.Event | None = None
        palm_mode_backoff_until = 0.0
        while not self._stop_evt.is_set() and not stop_evt.is_set():
            t0 = time.perf_counter()
            epoch = self._camera_epoch
            frame = None
            try:
                if self.camera_switching(cam_cfg.cam_id):
                    event = self._palm_sessions.get(cam_cfg.cam_id)
                    live = event is not None and not event.is_set()
                    if live and event is palm_fast_failed_evt:
                        driver.palm_session_active = True
                        driver._palm_session_evt = event
                    elif time.monotonic() >= palm_mode_backoff_until:
                        with self._cam_lock:
                            self.camera_warming.add(cam_cfg.cam_id)
                        try:
                            driver.set_palm_mode(live)
                        except Exception:
                            palm_mode_backoff_until = time.monotonic() + 1.0
                            raise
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
                        if not live:
                            palm_fast_failed_evt = None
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

            if stop_evt.is_set() or self._stop_evt.is_set():
                break
            if err_streak >= 15 and not self.force_mock:
                history = CaptureWindow()
                self.capture_stats.pop(cam_cfg.cam_id, None)
                window = time.monotonic()
                color_count = depth_count = 0
                with self._cam_lock:
                    self.camera_warming.add(cam_cfg.cam_id)
                if getattr(driver, "palm_fast", False):
                    try:
                        palm_fast_failed_evt = self._palm_sessions.get(cam_cfg.cam_id)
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
                # Do not repopulate an invalidated hand-eye cache from an in-flight frame.
                with self._handeye_lock:
                    if epoch != self._camera_epoch:
                        continue
                    transform = self._read_live_t_cam2base(cam_cfg, frame.monotonic_ns)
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
                    t_cam2base_flat16=transform,
                    seq=seq,
                    monotonic_ns=frame.monotonic_ns,
                )
                try:
                    ring.write(frame.rgb, frame.depth_m, meta)
                    cond = self._get_cam_cond(cam_cfg.cam_id)
                    with cond:
                        self._cam_frame_seqs[cam_cfg.cam_id] = seq
                        cond.notify_all()
                    with self._cam_lock:
                        if epoch != self._camera_epoch or stop_evt.is_set():
                            continue
                        self.camera_warming.discard(cam_cfg.cam_id)
                        self.camera_errors.pop(cam_cfg.cam_id, None)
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

    def _restore_persisted_tactile_calibration(self, driver: BaseTactileDriver, *, strict: bool) -> bool:
        """Restore persisted tactile baseline & verified flag when calibration is not stale."""
        if self.robot_cfg.calibration_status.tactile_stale:
            return False
        from pathlib import Path
        import yaml
        from rebot_contracts import get_assets_root, v13

        latest = get_assets_root() / "calibrations" / self.robot_id / "tactile_l1_l6_latest.yaml"
        try:
            payload = yaml.safe_load(Path(latest).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return False
        if not isinstance(payload, dict) or payload.get("robot_id") != self.robot_id:
            return False
        if strict:
            gains = payload.get("gains")
            if (
                payload.get("model") != "V13.1"
                or payload.get("report_sha256") != v13.DIGEST
                or payload.get("calibration_version",v13.VERSION)!=v13.VERSION
                or list(payload.get("serials") or []) != list(v13.SERIALS)
                or not isinstance(gains, list)
                or len(gains) != 2
                or not all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(gains, v13.GAINS))
            ):
                return False
        raw_l = payload.get("raw_baseline_left_4x8")
        if raw_l is None:
            raw_l = payload.get("baseline_left_4x8")
        raw_r = payload.get("raw_baseline_right_4x8")
        if raw_r is None:
            raw_r = payload.get("baseline_right_4x8")
        try:
            arr_l = np.asarray(raw_l, dtype=np.float32)
            arr_r = np.asarray(raw_r, dtype=np.float32)
        except (TypeError, ValueError):
            return False
        if arr_l.shape != (4, 8) or arr_r.shape != (4, 8) or not np.isfinite([arr_l, arr_r]).all():
            return False
        if hasattr(driver, "_baseline_l") and hasattr(driver, "_baseline_r"):
            driver._baseline_l = arr_l.copy()
            driver._baseline_r = arr_r.copy()
        self._verified_pair = True
        self._pair_stage = "done"
        return True

    def request_tare(self, *, preserve_verified: bool = False):
        """Serial reads and tare must have one owner: the sensor thread."""
        with self._tare_lock:
            if not preserve_verified:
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
        start = time.monotonic()
        polls = pairs = changes = 0
        self.tactile_rates = {}
        seq = 0
        from rebot_contracts import v13
        strict = v13.installed(self.profile) and not self.force_mock
        monitor = v13.SlipMonitor()
        prev_cop_l = None
        prev_cop_r = None
        prev_total = 0.0
        retry_interval_s = max(0.01, float(getattr(self, "_tactile_retry_interval_s", 5.0)))
        last_retry_ts = time.monotonic()
        reconnect_fail_logged = False
        zeros = np.zeros((4, 8), dtype=np.float32)

        while not self._stop_evt.is_set() and not self._tactile_stop.is_set():
            t0 = time.perf_counter()
            period = 1/max(5.,min(float(self.robot_cfg.tactile_hz),getattr(driver,"effective_hz",50.)))
            if self._rebind_tactile.is_set():
                self._rebind_tactile.clear()
                strict = v13.installed(self.profile) and not self.force_mock
                self._verified_pair = False
                self._pair_stage = "tare"
                self._pair_epoch += 1
                if strict:
                    self.robot_cfg.calibration_status.tactile_stale = True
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
                if self._tactile_opened and not driver.is_healthy:
                    err_detail = str(getattr(driver, "last_error_detail", "") or "unknown")
                    fail_cnt = int(getattr(driver, "_consecutive_failures", 0) or 0)
                    log_hub_event(
                        "sensor_daemon",
                        "tactile_unhealthy",
                        level="WARNING",
                        summary=f"SEN0705 tactile marked unhealthy (failures={fail_cnt}): {err_detail}",
                        data={
                            "last_error_detail": err_detail,
                            "consecutive_failures": fail_cnt,
                            "active_ports": dict(getattr(driver, "active_ports", {}) or {}),
                            "last_pair_complete": bool(getattr(driver, "last_pair_complete", False)),
                        },
                    )
                    # Wait a short backoff after hub drop so USB has time to re-enumerate
                    self._tactile_opened = False
                    self._verified_pair = False
                    monitor.reset()
                    if self._pair_stage in ("left", "right"):
                        self._pair_epoch += 1
                        self._pair_stage = "tare"
                    last_retry_ts = max(last_retry_ts, now - max(0.0, retry_interval_s - 2.0))
                if not self.force_mock and (now - last_retry_ts) >= retry_interval_s:
                    last_retry_ts = now
                    try:
                        driver.open()
                        restored = False
                        if strict:
                            restored = self._restore_persisted_tactile_calibration(driver, strict=True)
                        else:
                            driver.tare(samples=5)
                        self._pair_epoch += 1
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
                                "calibration_restored": restored,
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
                    monitor.reset()
                    prev_cop_l = None
                    prev_cop_r = None
                    prev_total = 0.0
                except Exception as exc:
                    self._tare_error = str(exc)
                finally:
                    self._tare_done_id = getattr(self, "_tare_req_id", 0)
                    self._tare_done.set()
            if self._tactile_opened:
                try:
                    l_arr, r_arr = driver.read_raw_arrays()
                    driver_healthy = bool(driver.is_healthy)
                    pair_complete = (
                        bool(driver.last_pair_complete)
                        if (self.profile.assembly.end_effector == "tactile_gripper_v13" and isinstance(driver, SEN0705TactileDriver))
                        else True
                    )
                    frame_healthy = driver_healthy and pair_complete
                    if not frame_healthy:
                        # Partial reads may contain the previous pressure array from one finger.
                        l_arr, r_arr = zeros, zeros
                        reconnect_fail_logged = False
                except Exception:
                    l_arr, r_arr = zeros, zeros
                    driver_healthy = False
                    frame_healthy = False
                    self._tactile_opened = False
                    reconnect_fail_logged = False
            else:
                l_arr, r_arr = zeros, zeros
                driver_healthy = False
                frame_healthy = False

            seq += 1
            tf = compute_tactile_features(
                l_arr,
                r_arr,
                robot_id=self.robot_id,
                seq=seq,
                prev_cop_left=prev_cop_l,
                prev_cop_right=prev_cop_r,
                prev_total=prev_total,
                sensor_ok=frame_healthy,
            )
            if strict:
                if (not self._tactile_opened or not driver_healthy) and self._pair_stage in ("left", "right"):
                    self._pair_epoch += 1
                    self._pair_stage = "tare"
                tf.v13_verified = self._verified_pair and frame_healthy
                tf.slip_detected = monitor.observe_pair(tf, getattr(driver, "last_raw_changed", True))
            if not frame_healthy:
                detail = str(getattr(driver, "last_error_detail", ""))
                skew_lim = float(getattr(driver, "pair_skew_limit_ms", max(35.0, 2000.0 / max(1, getattr(driver, "effective_hz", 50)))))
                tf.sensor_error = (
                    "sensor_offline" if not driver_healthy else
                    "pair_skew" if getattr(driver, "pair_skew_ms", 0) > skew_lim else
                    next((s for s in ("left_missing", "right_missing", "both_missing") if detail.startswith(s)), "pair_incomplete")
                )
            tf.calibration_tag = v13.TAG
            tf.raw_changed = frame_healthy and getattr(driver,"last_raw_changed",True)
            tf.sample_fresh = tf.pair_valid = frame_healthy
            tf.pair_skew_ms = getattr(driver,"pair_skew_ms",0.)
            polls += 1
            pairs += int(frame_healthy)
            changes += int(tf.raw_changed)
            elapsed = time.monotonic()-start
            if elapsed >= 1.:
                self.tactile_rates = dict(poll_hz=polls/elapsed,pair_hz=pairs/elapsed,changed_hz=changes/elapsed,
                                          pair_skew_ms=tf.pair_skew_ms,calibration_version=v13.VERSION)
                start = time.monotonic()
                polls = pairs = changes = 0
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

    def reload_v13_calibration(self) -> bool:
        """Hot-reload V13.1 gains onto the live SEN0705 driver without closing serial ports."""
        driver = self.tactile_driver
        if driver is None:
            return False
        if hasattr(driver, "set_gains"):
            driver.set_gains(*v13.GAINS)
        elif hasattr(driver, "left_gain") and hasattr(driver, "right_gain"):
            driver.left_gain, driver.right_gain = float(v13.GAINS[0]), float(v13.GAINS[1])
        return True

    def get_camera_hardware_info(self) -> dict[str, dict[str, Any]]:
        with self._cam_lock:
            return {cid: dict(info) for cid, info in self.camera_hardware_info.items()}

    def _start_cameras_locked(
        self,
        cameras: list[CameraConfig],
        *,
        allow_required_skip: bool = False,
        skip_manual_bind: bool = False,
        background: bool = False,
    ) -> dict[str, Any]:
        self._cam_stop_evt = threading.Event()
        self.active_cameras.clear()
        self.skipped_optional_cameras.clear()
        self.pending_manual_cameras.clear()
        self.camera_errors.clear()
        with self._cam_lock:
            self.camera_hardware_info.clear()
        # Pre-scan live UVC devices once when skip_manual_bind=True so unique serials can safely auto-bind.
        live_uvc_serial_counts: dict[str, int] = {}
        configured_uvc_serial_counts: dict[str, int] = {}
        if skip_manual_bind and not self.force_mock:
            try:
                for dc in scan_usb_cameras(probe_v4l2_caps=False):
                    if not dc.has_depth and (dc.serial or "").strip():
                        s_key = dc.serial.strip()
                        live_uvc_serial_counts[s_key] = live_uvc_serial_counts.get(s_key, 0) + 1
                for cc in cameras:
                    if cc.driver == "uvc" and (cc.serial or "").strip():
                        s_key = cc.serial.strip()
                        configured_uvc_serial_counts[s_key] = configured_uvc_serial_counts.get(s_key, 0) + 1
            except Exception:
                live_uvc_serial_counts = {}
        for cam_cfg in cameras:
            if (
                skip_manual_bind
                and not self.force_mock
                and not cam_cfg.required
                and cam_cfg.driver == "uvc"
                and (
                    cam_cfg.manual_bind_on_startup
                    or cam_cfg.mount_slot in ("front", "side")
                    or (
                        not (cam_cfg.serial or "").strip()
                        and not (cam_cfg.device or "").strip()
                        and not (cam_cfg.usb_port or "").strip()
                    )
                )
            ):
                want_ser = (cam_cfg.serial or "").strip()
                unique_match = (
                    bool(want_ser)
                    and live_uvc_serial_counts.get(want_ser, 0) == 1
                    and configured_uvc_serial_counts.get(want_ser, 0) == 1
                )
                if not unique_match:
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
                log_hub_event(
                    "sensor_daemon",
                    "camera_auto_bound_by_serial",
                    level="INFO",
                    summary=f"External UVC camera {cam_cfg.cam_id} auto-bound by unique serial {want_ser}",
                    data={"cam_id": cam_cfg.cam_id, "mount_slot": cam_cfg.mount_slot, "serial": want_ser},
                )
            if background:
                self.camera_starting.add(cam_cfg.cam_id)
                t = threading.Thread(target=self._open_background, args=(cam_cfg, self._cam_stop_evt),
                                     daemon=True, name=f"open-{cam_cfg.cam_id}")
                self._camera_openers.append(t)
                t.start()
            else:
                self._attach_camera(cam_cfg, allow_required_skip)
        self._bound_cameras = [c.model_copy(deep=True) for c in cameras]
        return self._camera_result()

    def _driver(self, cfg):
        if self.background_cameras:
            from .cameras.isolated import IsolatedCamera
            stopped = self._cam_stop_evt
            return IsolatedCamera(cfg, lambda: stopped.is_set() or self._stop_evt.is_set())
        return create_camera_driver(cfg, force_mock=self.force_mock)

    def _open_background(self, cfg, stop):
        cid = cfg.cam_id
        while not stop.is_set():
            drv = self._driver(cfg)
            try:
                drv.open()
                while not stop.is_set():
                    if not self._cam_lifecycle_lock.acquire(timeout=.05):
                        continue
                    try:
                        if stop.is_set() or cid in self._exclusively_released:
                            return
                        self.camera_warming.add(cid)
                        self._attach_camera(cfg, True, drv)
                        if cid not in self.active_cameras:
                            raise RuntimeError(self.camera_errors.get(cid) or "相机尚未就绪")
                        self.camera_errors.pop(cid, None)
                        self.camera_starting.discard(cid)
                        drv = None  # ownership transferred to capture loop
                        return
                    finally:
                        self._cam_lifecycle_lock.release()
            except Exception as exc:
                if not stop.is_set():
                    msg = str(exc) or type(exc).__name__
                    if self.camera_errors.get(cid) != msg:
                        log_hub_event("sensor_daemon", "camera_open_failed", level="WARNING",
                                      summary=f"{cid}: {msg}")
                    self.camera_errors[cid] = msg
                    self.camera_starting.discard(cid)
            finally:
                if drv is not None:
                    drv.close()
            if not cfg.required and not cfg.serial:
                break
            if stop.wait(5 if cfg.required else 15):
                break

    def _attach_camera(self, cam_cfg, allow_required_skip, drv=None):
        try:
            if drv is None:
                drv = self._driver(cam_cfg)
                drv.open()
            hw = (drv.hardware_info() if hasattr(drv, "hardware_info") else {}) or {}
            if isinstance(hw, dict) and hw:
                with self._cam_lock:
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
            # SDK open may have acquired the device before failing to start a stream.
            if drv is not None:
                try:
                    drv.close()
                except Exception as close_exc:
                    self._cam_drivers[cam_cfg.cam_id] = drv
                    log_hub_event("sensor_daemon", "camera_close_failed", level="WARNING",
                                  summary=f"{cam_cfg.cam_id}: {close_exc}")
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
                "camera_open_failed" if cam_cfg.required else "camera_optional_skipped",
                level="WARNING" if cam_cfg.required else "INFO",
                summary=f"Camera {cam_cfg.cam_id} not connected (required={cam_cfg.required}): {exc}",
                data={"cam_id": cam_cfg.cam_id, "driver": cam_cfg.driver, "device": cam_cfg.device, "serial": cam_cfg.serial},
            )
            if not cam_cfg.required:
                self.skipped_optional_cameras.append(cam_cfg.cam_id)
            return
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
        cam_stop = threading.Event()
        self._cam_stop_evts[cam_cfg.cam_id] = cam_stop
        t = threading.Thread(
            target=self._camera_loop,
            args=(cam_cfg, drv, ring, cam_stop),
            daemon=True,
            name=f"rebot-cam-{cam_cfg.cam_id}",
        )
        t.start()
        self._cam_threads.append(t)
        self._cam_threads_by_id[cam_cfg.cam_id] = t

    def _camera_result(self) -> dict[str, Any]:
        missing = [c.cam_id for c in self._bound_cameras if c.required and c.cam_id not in self.active_cameras]
        result = {
            "ok": not missing,
            "active_cameras": list(self.active_cameras),
            "skipped_optional_cameras": list(self.skipped_optional_cameras),
            "errors": dict(self.camera_errors),
        }
        if missing:
            reasons = "，".join(f"{cid}（{self.camera_errors.get(cid, '未连接')}）" for cid in missing)
            result["error"] = f"无法打开必需相机 {reasons}。请检查型号、USB 连接及是否被其他程序占用"
        return result

    def _stop_cameras_locked(self) -> bool:
        """Caller owns _cam_lifecycle_lock, never _cam_lock during join."""
        self._cam_stop_evt.set()
        for ev in self._cam_stop_evts.values():
            ev.set()
        with self._cam_lock:
            conds = list(self._cam_frame_conds.values())
        for cond in conds:
            with cond:
                cond.notify_all()
        self.active_cameras.clear()
        self.camera_warming.update(self.cam_rings)
        self.camera_starting.clear()
        threads = list(dict.fromkeys([*self._camera_openers, *self._cam_threads, *self._cam_threads_by_id.values()]))
        deadline = time.monotonic() + self._cam_join_timeout_s
        for thread in threads:
            thread.join(timeout=max(0., deadline - time.monotonic()))
        busy = [t for t in threads if t.is_alive()]
        if busy:
            log_hub_event(
                "sensor_daemon", "camera_join_timeout", level="WARNING",
                summary=f"Camera still stopping: {[t.name for t in busy]}. Reopen blocked until release.",
            )
            # Keep the drivers and rings owned until the final SDK read returns.
            if self._cleanup_pending is not self._cam_stop_evt:
                self._cleanup_pending = self._cam_stop_evt
                threading.Thread(target=self._finish_camera_stop, args=(self._cam_stop_evt, busy),
                                 name="rebot-camera-cleanup", daemon=True).start()
            return False
        self._release_cameras_locked()
        return True

    def _finish_camera_stop(self, event: threading.Event, busy: list[threading.Thread]) -> None:
        for thread in busy:
            thread.join()
        with self._cam_lifecycle_lock:
            if event is self._cleanup_pending:
                self._release_cameras_locked()

    def _release_cameras_locked(self) -> None:
        self._cleanup_pending = None
        self._camera_openers.clear()
        self._cam_threads.clear()
        self._cam_threads_by_id.clear()
        self._cam_stop_evts.clear()
        self._exclusively_released.clear()
        self._bound_cameras.clear()
        for cid, drv in list(self._cam_drivers.items()):
            try:
                drv.close()
                del self._cam_drivers[cid]
            except Exception as exc:
                # Keep ownership. The next rebind must retry close before any new open.
                log_hub_event("sensor_daemon", "camera_close_failed", level="WARNING",
                              summary=f"{cid}: {exc}")
        for ring in self.cam_rings.values():
            try:
                ring.close()
                ring.unlink()
            except Exception as exc:
                log_hub_event("sensor_daemon", "camera_ring_release_failed", level="WARNING",
                              summary=str(exc))
        self._palm_sessions.clear()
        self.capture_stats.clear()
        self.cam_rings.clear()
        self.camera_warming.clear()
        self.active_cameras.clear()
        with self._cam_lock:
            self.camera_hardware_info.clear()

    def is_camera_exclusively_released(self, cam_id: str) -> bool:
        return cam_id in self._exclusively_released

    def release_camera_exclusive(self, cam_id: str, timeout_s: float = 3.0) -> CameraConfig | None:
        """Stop and close a single camera driver so a dedicated worker can open the USB device exclusively."""
        with self._cam_lifecycle_lock:
            if self.background_cameras and (cam_id in self.camera_starting or cam_id in self.camera_errors
                                            or cam_id in self.camera_warming):
                raise RuntimeError(f"{cam_id} 尚未就绪，请先恢复相机")
            existing = self._exclusively_released.get(cam_id)
            if existing is not None:
                return existing.model_copy(deep=True)
            cam_cfg = next((c for c in self._bound_cameras if c.cam_id == cam_id), None)
            if cam_cfg is None:
                cam_cfg = next((c for c in self.profile.cameras if c.cam_id == cam_id), None)
            if cam_cfg is None:
                return None
            ev = self._cam_stop_evts.pop(cam_id, None)
            if ev is not None:
                ev.set()
            with self._cam_lock:
                cond = self._cam_frame_conds.get(cam_id)
            if cond is not None:
                with cond:
                    cond.notify_all()
            t = self._cam_threads_by_id.pop(cam_id, None)
            if t is not None:
                t.join(timeout=max(0.1, float(timeout_s)))
                if t.is_alive():
                    if ev is not None:
                        self._cam_stop_evts[cam_id] = ev
                    self._cam_threads_by_id[cam_id] = t
                    raise RuntimeError(f"无法释放相机 {cam_id}：采集线程未在 {timeout_s:.1f}s 内退出")
                self._cam_threads = [th for th in self._cam_threads if th is not t]
            drv = self._cam_drivers.pop(cam_id, None)
            if drv is not None:
                try:
                    drv.close()
                except Exception as exc:
                    self._cam_drivers[cam_id] = drv
                    raise RuntimeError(f"关闭相机 {cam_id} 失败: {exc}") from exc
            if cam_id in self.active_cameras:
                self.active_cameras.remove(cam_id)
            with self._cam_lock:
                self.camera_warming.discard(cam_id)
            self.capture_stats.pop(cam_id, None)
            self._palm_sessions.pop(cam_id, None)
            saved_cfg = cam_cfg.model_copy(deep=True)
            self._exclusively_released[cam_id] = saved_cfg
            log_hub_event(
                "sensor_daemon",
                "camera_exclusive_released",
                level="INFO",
                summary=f"Camera {cam_id} exclusively released for dedicated worker",
                data={"cam_id": cam_id, "driver": cam_cfg.driver, "serial": cam_cfg.serial},
            )
            return saved_cfg.model_copy(deep=True)

    def restore_camera_exclusive(self, cam_id: str, *, retries: int = 4, retry_delay_s: float = 0.25) -> bool:
        """Reopen a previously exclusively-released camera and restart its SHM capture loop."""
        with self._cam_lifecycle_lock:
            if self._stop_evt.is_set():
                self._exclusively_released.pop(cam_id, None)
                return True
            cam_cfg = self._exclusively_released.pop(cam_id, None)
            if cam_cfg is None:
                return True
            ring = self.cam_rings.get(cam_id)
            if ring is None:
                ring = ShmCameraRingBuffer(
                    cam_cfg.cam_id,
                    width=cam_cfg.width,
                    height=cam_cfg.height,
                    slots=4,
                    create=True,
                    prefix=f"{self._shm_prefix}_cam",
                )
                self.cam_rings[cam_id] = ring

            drv: BaseCameraDriver | None = None
            last_exc: Exception | None = None
            opened = False
            attempts = max(1, int(retries))
            for attempt in range(attempts):
                drv = self._driver(cam_cfg)
                try:
                    drv.open()
                    opened = True
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < attempts:
                        try:
                            drv.close()
                        except Exception:
                            pass
                        time.sleep(max(0.0, float(retry_delay_s)))

            if drv is None:
                return False
            self._cam_drivers[cam_id] = drv
            if opened:
                hw = (drv.hardware_info() if hasattr(drv, "hardware_info") else {}) or {}
                if isinstance(hw, dict) and hw:
                    with self._cam_lock:
                        self.camera_hardware_info[cam_id] = dict(hw)
                self.camera_errors.pop(cam_id, None)
                log_hub_event(
                    "sensor_daemon",
                    "camera_exclusive_restored",
                    level="INFO",
                    summary=f"Camera {cam_id} restored after dedicated worker exit (color={hw.get('color_profile')}, depth={hw.get('depth_profile')})",
                    data={"cam_id": cam_id, "driver": cam_cfg.driver, "serial": cam_cfg.serial},
                )
            else:
                self.camera_errors[cam_id] = f"restore_failed: {last_exc}"
                log_hub_event(
                    "sensor_daemon",
                    "camera_exclusive_restore_failed",
                    level="WARNING",
                    summary=f"Camera {cam_id} restore failed after {attempts} attempts (capture loop will keep retrying): {last_exc}",
                    data={"cam_id": cam_id, "driver": cam_cfg.driver, "serial": cam_cfg.serial},
                )

            if cam_id not in self.active_cameras:
                self.active_cameras.append(cam_id)
            cam_stop = threading.Event()
            self._cam_stop_evts[cam_id] = cam_stop
            t = threading.Thread(
                target=self._camera_loop,
                args=(cam_cfg, drv, ring, cam_stop),
                daemon=True,
                name=f"rebot-cam-{cam_id}",
            )
            t.start()
            self._cam_threads.append(t)
            self._cam_threads_by_id[cam_id] = t
            return opened

    def rebind_cameras(self, cameras: list[CameraConfig], *, skip_manual_bind: bool = False,
                       reuse_unchanged: bool = False) -> dict[str, Any]:
        """Refresh assembly geometry in place, or change devices after exclusive release."""
        with self._cam_lifecycle_lock:
            if self._stop_evt.is_set():
                return {"ok": False, "error": "传感器服务正在关闭"}
            if (reuse_unchanged and cameras == self._bound_cameras and not self._cam_stop_evt.is_set()
                    and not self._exclusively_released
                    and all(t.is_alive() for t in self._cam_threads)
                    and all(c.cam_id in self.active_cameras for c in cameras if c.required)
                    and all(r.read_latest_meta(max_age_s=2.0) is not None for r in self.cam_rings.values())):
                with self._cam_lock, self._handeye_lock:
                    self._camera_epoch += 1
                    self.camera_warming.update(self.active_cameras)
                    self.profile.cameras = list(cameras)
                    self.reload_handeye()
                log_hub_event("sensor_daemon", "camera_streams_reused", level="INFO",
                              summary=f"Refreshed camera transforms without reopening {self.active_cameras}")
                return self._camera_result()
            if not self._stop_cameras_locked():
                return {"ok": False, "error": "旧相机采集线程尚未退出，已阻止重复打开设备"}
            if self._cam_drivers:
                return {"ok": False, "error": f"相机未释放，已阻止重复打开设备 {list(self._cam_drivers)}"}
            self.profile.cameras = list(cameras)
            self.reload_handeye()
            return self._start_cameras_locked(
                self.profile.cameras,
                allow_required_skip=True,
                skip_manual_bind=skip_manual_bind,
            )

    def reconfigure_tactile(self):
        """Stop the sole writer before invalidating its last frame. Keep the RT channel attached."""
        from rebot_contracts import TactileFrame
        self._tactile_stop.set()
        if self._tactile_thread:
            self._tactile_thread.join(timeout=3)
            if self._tactile_thread.is_alive():
                raise RuntimeError("触觉采集线程未退出，禁止重复打开串口")
            self._tactile_thread = None
            if self.tactile_driver:
                self.tactile_driver.close()
                self.tactile_driver = None
        self._verified_pair = self._tactile_opened = False
        self._pair_epoch += 1
        self._pair_stage = "tare"
        self._rebind_tactile.clear()
        if self.shm_tactile is None:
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
        self.shm_tactile.write(TactileFrame(robot_id=self.robot_id, sensor_ok=False))
        self._tactile_stop.clear()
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
                restored = False
                if strict:
                    self.tactile_driver.require_v13 = True
                    self.tactile_driver.left_gain, self.tactile_driver.right_gain = v13.GAINS
                self.tactile_driver.open()
                if strict:
                    restored = self._restore_persisted_tactile_calibration(self.tactile_driver, strict=True)
                    if not restored:
                        self._verified_pair = False
                        self._pair_stage = "tare"
                        self.robot_cfg.calibration_status.tactile_stale = True
                else:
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
                        "calibration_restored": restored,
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
            self._tactile_thread = threading.Thread(
                target=self._tactile_loop,
                args=(self.tactile_driver, self.shm_tactile),
                daemon=True,
                name="rebot-tactile",
            )
            self._tactile_thread.start()

    def start(self) -> None:
        self._stop_evt.clear()
        self._ensure_state_reader()

        try:
            with self._cam_lifecycle_lock:
                if self._camera_openers or self._cam_threads or self._cam_drivers:
                    raise RuntimeError("旧相机未释放，禁止重复启动")
                self._start_cameras_locked(
                    self.profile.cameras,
                    allow_required_skip=self.background_cameras,
                    skip_manual_bind=not self.force_mock,
                    background=self.background_cameras,
                )

            self.reconfigure_tactile()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        self._stop_evt.set()
        with self._cam_lock:
            conds = list(self._cam_frame_conds.values())
        for cond in conds:
            with cond:
                cond.notify_all()
        with self._cam_lifecycle_lock:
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
