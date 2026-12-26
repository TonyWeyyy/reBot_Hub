"""Dedicated isolated palm-tracking subprocess for zero-compromise 60 fps vision + 100 Hz PBVS.

Owns the Orbbec camera USB device exclusively via ``NativeOrbbecPalmCamera`` (zero resize,
zero full-frame float32 depth conversion, zero Hub GIL/SHM/MJPEG contention), renders a native
60 fps OpenCV HUD window (Space/g toggle, q/Esc or window close exit), and talks directly
to L0 200 Hz ``ReBotRTDaemon`` through existing POSIX SHM (``shm_state`` / ``shm_cmd``).

Protocol:
  - Reads one startup JSON object line from ``stdin``.
  - Reads subsequent newline-delimited JSON control commands from ``stdin``:
      ``set_lease`` / ``set_following`` / ``set_speed`` / ``stop`` / ``estop``
  - Writes newline-delimited JSON events to ``stdout``:
      ``ready`` / ``following_changed`` / ``telemetry`` / ``perf_summary`` /
      ``hard_wall_return_home`` / ``stopped`` / ``error``
  - On ``stdin`` EOF (Hub crash or exit), shuts down immediately so the USB camera is never orphaned.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_contracts import (
    ControlMode,
    RTCommandPacket,
    ShmCommandChannel,
    ShmJpegPreviewChannel,
    ShmStateChannel,
    load_profile,
    resolve_asset_path,
)

from .palm_follow_v14 import PinchGripperMapper, _load_v14_cfg_for_profile
from .v14_core import (
    DepthProtectionChain,
    FSMMode,
    LKPalmBridge,
    NativeOrbbecPalmCamera,
    Observation,
    PalmDetector,
    PalmTracker,
    RobotState,
    ServoV14Pipeline,
    ShieldedCommand,
    V14Config,
    pinch_ratio_and_px,
    pixel_to_3d,
    validate_v14_config,
)
from .v14_core.palm_detection import draw_landmarks, draw_palm

_SPEED_SCALES: dict[str, float] = {
    "low": 0.25,
    "medium": 0.50,
    "high": 0.75,
    "full": 1.0,
}
from rebot_contracts.control_parameters import PALM_SPEEDS as _GRIPPER_SPEED_RATES
_WIN_NAME = "ReBot v14 Palm Follow [60FPS Native]"

_stdout_lock = threading.Lock()


def _emit(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with _stdout_lock:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except Exception:
            pass


class _ShmWorkerBackend:
    """Direct POSIX SHM backend talking to L0 200 Hz ReBotRTDaemon (no Hub RPC in hot loop)."""

    def __init__(
        self,
        *,
        robot_id: str,
        shm_prefix: str,
        backend_name: str,
        home_joints: list[float],
        gripper_closed_deg: float,
        gripper_open_deg: float,
        urdf_path: str = "",
        joint_offset_rad: list[float] | None = None,
        tcp_frame: str = "link6",
    ) -> None:
        self.robot_id = str(robot_id)
        self.shm_prefix = str(shm_prefix)
        self.backend_name = str(backend_name)
        self.home_joints = np.asarray(home_joints, dtype=np.float64).reshape(6)
        self.gripper_closed_deg = float(gripper_closed_deg)
        self.gripper_open_deg = float(gripper_open_deg)
        self.max_joint_speed_cap = 2.50
        self._lock = threading.RLock()
        self._lease_id: str | None = None
        self._hb_seq = 0

        self._shm_state = ShmStateChannel(self.robot_id, create=False, prefix=f"{self.shm_prefix}_state")
        self._shm_cmd = ShmCommandChannel(self.robot_id, create=False, prefix=f"{self.shm_prefix}_cmd")

        self._dyn: Any = None
        self.tcp_frame = tcp_frame
        if urdf_path:
            try:
                from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

                urdf_p = resolve_asset_path(urdf_path)
                self._dyn = PinocchioDynamicsModel(
                    urdf_p,
                    tcp_frame=tcp_frame,
                    joint_offset_rad=joint_offset_rad,
                )
            except Exception:
                self._dyn = None

        st0 = self._shm_state.read()
        q0 = np.asarray(st0.q_act_rad[:6], dtype=np.float64) if st0 is not None else self.home_joints.copy()
        if self._dyn is not None:
            self._q_min = np.minimum(self._dyn.q_min, q0 - 0.03)
            self._q_max = np.maximum(self._dyn.q_max, q0 + 0.03)
        else:
            self._q_min = np.array([-2.8, -0.05, -0.05, -1.6, -1.6, -3.14], dtype=np.float64)
            self._q_max = np.array([2.8, 3.14, 3.14, 1.6, 1.6, 3.14], dtype=np.float64)

        self._q_cmd = q0.copy()
        self._gripper_deg = float(st0.gripper_deg) if st0 is not None else self.gripper_open_deg
        self._joint_speed_limits = np.full(6, self.max_joint_speed_cap, dtype=np.float64)
        self._fault_latched = False

    @property
    def q_min(self) -> np.ndarray:
        return self._q_min

    @property
    def q_max(self) -> np.ndarray:
        return self._q_max

    @property
    def last_hb_seq(self) -> int:
        with self._lock:
            return int(self._hb_seq)

    def set_lease(self, lease_id: str | None, hb_seq: int | None = None) -> None:
        with self._lock:
            self._lease_id = lease_id or None
            if hb_seq is not None and int(hb_seq) > self._hb_seq:
                self._hb_seq = int(hb_seq)

    def clear_lease(self) -> None:
        with self._lock:
            self._lease_id = None

    def read_joint_state(self) -> Any:
        return self._shm_state.read()

    def fk_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._dyn is not None:
            return self._dyn.fk_and_jacobian(np.asarray(q, dtype=np.float64))
        q = np.asarray(q, dtype=np.float64)
        r = 0.24 * math.cos(q[1]) + 0.20 * math.cos(q[1] - q[2])
        x = r * math.cos(q[0])
        y = r * math.sin(q[0])
        z = 0.22 + 0.24 * math.sin(q[1]) + 0.20 * math.sin(q[1] - q[2])
        J = np.eye(6, dtype=np.float64) * 0.25
        J[0, 0], J[1, 0] = -y, x
        return np.array([x, y, z], dtype=np.float64), np.eye(3, dtype=np.float64), J

    def fk_only(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, rot, _ = self.fk_and_jacobian(q)
        return pos, rot

    def sync_q_cmd_from_act(self) -> np.ndarray:
        st = self._shm_state.read()
        with self._lock:
            if st is not None:
                self._q_cmd = np.asarray(st.q_act_rad[:6], dtype=np.float64)
                self._gripper_deg = float(st.gripper_deg)
            return self._q_cmd.copy()

    def get_state(self, now_s: float, joint_state: Any = None) -> RobotState:
        st = joint_state if joint_state is not None else self._shm_state.read()
        with self._lock:
            if st is None:
                return RobotState(
                    timestamp_s=now_s,
                    q_cmd=self._q_cmd.copy(),
                    q_act=self._q_cmd.copy(),
                    dq_act=np.zeros(6, dtype=np.float64),
                    tau_act=np.zeros(6, dtype=np.float64),
                    feedback_valid=False,
                    feedback_age_ms=0.0,
                    t_mos_max_c=25.0,
                    supervisor_latched=self._fault_latched,
                )
            q_act = np.asarray(st.q_act_rad[:6], dtype=np.float64)
            dq_act = np.asarray(st.dq_act_rad_s[:6], dtype=np.float64)
            tau_act = np.asarray(st.tau_act_nm[:6], dtype=np.float64)
            t_mos = max(st.t_mos_c) if st.t_mos_c else 25.0
            m_ns = int(getattr(st, "monotonic_ns", 0) or 0)
            fb_age_ms = max(0.0, min(500.0, (time.monotonic_ns() - m_ns) * 1e-6)) if m_ns > 0 else 0.0
            thermal_scale = float(getattr(st, "thermal_speed_scale", 1.0))
            fault_latched = bool(st.estop_latched or st.m6_fault_latched)
            fault_reason = "ESTOP" if st.estop_latched else ("M6_FAULT" if st.m6_fault_latched else "")
            self._fault_latched = fault_latched
            if float(np.max(np.abs(self._q_cmd - q_act))) > 0.35:
                self._q_cmd = q_act.copy()
            return RobotState(
                timestamp_s=now_s,
                q_cmd=self._q_cmd.copy(),
                q_act=q_act,
                dq_act=dq_act,
                tau_act=tau_act,
                feedback_valid=True,
                feedback_age_ms=fb_age_ms,
                t_mos_max_c=float(t_mos),
                supervisor_latched=fault_latched,
                supervisor_reason=fault_reason,
                thermal_speed_scale=thermal_scale,
            )

    def _write_pkt(self, *, lease_id: str, q_des: np.ndarray, dq_des: list[float], gripper_deg: float) -> None:
        self._hb_seq += 1
        pkt = RTCommandPacket(
            robot_id=self.robot_id,
            lease_id=lease_id,
            mode=ControlMode.VISUAL_SERVO,
            q_des_rad=[float(x) for x in q_des[:6]],
            dq_des_rad_s=[float(x) for x in dq_des[:6]],
            gripper_deg=float(np.clip(gripper_deg, self.gripper_closed_deg, self.gripper_open_deg)),
            gripper_max_rate_deg_s=float(getattr(self, "gripper_max_rate_deg_s", 300.0)),
            max_speed_rad_s=float(self.max_joint_speed_cap),
            tactile_guard_enabled=True,
            tactile_force_tier=getattr(self, "force_tier", "L4_standard"),
            armed=True,
            heartbeat_seq=self._hb_seq,
            monotonic_ns=time.monotonic_ns(),
        )
        self._shm_cmd.write(pkt)

    def apply_command(self, cmd: ShieldedCommand, dt_s: float, joint_state: Any = None) -> None:
        st = joint_state if joint_state is not None else self._shm_state.read()
        if st is not None:
            if st.estop_latched or st.m6_fault_latched:
                self.clear_lease()
                return
            if self.backend_name == "real" and not st.motors_enabled:
                self.clear_lease()
                return
        with self._lock:
            lid = self._lease_id
            if not lid:
                return
            self._q_cmd = np.asarray(cmd.q_cmd_next[:6], dtype=np.float64).copy()
            dq_send = [float(x) for x in cmd.dq_ff_safe[:6]]
            self._write_pkt(lease_id=lid, q_des=self._q_cmd, dq_des=dq_send, gripper_deg=self._gripper_deg)

    def set_gripper_deg(self, angle_deg: float) -> None:
        with self._lock:
            self._gripper_deg = float(np.clip(angle_deg, self.gripper_closed_deg, self.gripper_open_deg))

    def get_gripper_deg(self) -> float:
        st = self._shm_state.read()
        return float(st.gripper_deg) if st is not None else self._gripper_deg

    def set_joint_speed_limits(self, limits_rad: np.ndarray) -> None:
        self._joint_speed_limits = np.asarray(limits_rad, dtype=np.float64).copy()

    def clear_safety_fault(self) -> bool:
        return False

    def hold(self) -> None:
        st = self._shm_state.read()
        with self._lock:
            if st is not None:
                self._q_cmd = np.asarray(st.q_act_rad[:6], dtype=np.float64)
            lid = self._lease_id
            if not lid:
                return
            if st is not None and (st.estop_latched or st.m6_fault_latched):
                return
            if st is not None and self.backend_name == "real" and not st.motors_enabled:
                return
            try:
                self._write_pkt(lease_id=lid, q_des=self._q_cmd, dq_des=[0.0] * 6, gripper_deg=self._gripper_deg)
            except Exception:
                pass

    def close(self) -> None:
        try:
            self._shm_cmd.close()
        except Exception:
            pass
        try:
            self._shm_state.close()
        except Exception:
            pass


def _build_config(startup: dict[str, Any], camera: Any) -> V14Config:
    profile_path = startup.get("profile_path")
    if profile_path and Path(str(profile_path)).is_file():
        prof = load_profile(Path(str(profile_path)))
        cfg = _load_v14_cfg_for_profile(prof)
    else:
        cfg = V14Config()

    dist_clamped = float(np.clip(float(startup.get("distance_m", 0.35)), 0.15, 0.58))
    depth_min = float(getattr(camera, "depth_min_m", cfg.depth.min_valid_m))
    depth_max = float(getattr(camera, "depth_max_m", cfg.depth.max_valid_m))
    return validate_v14_config(
        replace(
            cfg,
            pbvs=replace(cfg.pbvs, distance=dist_clamped),
            depth=replace(cfg.depth, min_valid_m=depth_min, max_valid_m=depth_max),
        )
    )


def _draw_hud(
    vis: np.ndarray,
    *,
    landmarks: Any,
    track: dict[str, Any] | None,
    cam_cx: int,
    cam_cy: int,
    pinch_p1: tuple[int, int] | None,
    pinch_p2: tuple[int, int] | None,
    pinch_ratio: float | None,
    pinch_px: float | None,
    pinch_frozen: bool,
    fsm_mode: str,
    following: bool,
    vis_fps: float,
    servo_hz: float,
    det_ms: float,
    obs_age_ms: float,
    err_norm_m: float,
    cam_res: str,
    exposure_mode: str,
) -> None:
    if landmarks is not None:
        draw_landmarks(vis, landmarks)
    if pinch_p1 is not None and pinch_p2 is not None:
        p_col = (40, 190, 255) if pinch_frozen else (140, 255, 190)
        cv2.line(vis, pinch_p1, pinch_p2, p_col, 2, cv2.LINE_AA)
        cv2.circle(vis, pinch_p1, 4, p_col, -1, cv2.LINE_AA)
        cv2.circle(vis, pinch_p2, 4, p_col, -1, cv2.LINE_AA)
        if pinch_ratio is not None and pinch_px is not None:
            mx = max(4, min(vis.shape[1] - 120, (pinch_p1[0] + pinch_p2[0]) // 2 + 6))
            my = max(40, min(vis.shape[0] - 8, (pinch_p1[1] + pinch_p2[1]) // 2 - 4))
            cv2.putText(vis, f"{pinch_ratio:.2f} ({pinch_px:.0f}px)", (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.48, p_col, 1, cv2.LINE_AA)
    draw_palm(vis, track, cam_cx, cam_cy)

    # Compact translucent top bar
    h, w = vis.shape[:2]
    bar_h = 38
    overlay = vis[:bar_h, :w]
    cv2.addWeighted(np.full_like(overlay, (20, 24, 30)), 0.72, overlay, 0.28, 0.0, dst=overlay)
    state_tag = "FOLLOW=ON" if following else "HOLD"
    state_col = (60, 245, 120) if following else (60, 200, 255)
    hud_left = (
        f"v14 [{fsm_mode}] {state_tag} | vis={vis_fps:.1f}fps servo={servo_hz:.1f}Hz "
        f"det={det_ms:.1f}ms age={obs_age_ms:.0f}ms | err={err_norm_m*100:.1f}cm"
    )
    cv2.putText(vis, hud_left, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, state_col, 2, cv2.LINE_AA)

    hud_bot = f"{cam_res} exp={exposure_mode} | [Space/G] Toggle Follow  [Q/Esc] Hold & Exit"
    cv2.putText(vis, hud_bot, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)


def run_worker(startup: dict[str, Any], *, camera_factory: Any = None, detector_factory: Any = None) -> int:
    stop_event = threading.Event()
    state_lock = threading.Lock()
    headless = bool(startup.get("headless", False))
    preview_shm_name = str(startup.get("preview_shm_name") or "").strip()
    open_cv_window = bool(startup.get("open_cv_window", (not headless and not preview_shm_name)))
    enable_gripper = bool(startup.get("enable_gripper", True))
    distance_m = float(np.clip(float(startup.get("distance_m", 0.35)), 0.15, 0.58))
    speed_level = str(startup.get("speed_level", "low"))
    if speed_level not in _SPEED_SCALES:
        speed_level = "low"
    gripper_speed_level = str(startup.get("gripper_speed_level", "medium"))
    if gripper_speed_level not in _GRIPPER_SPEED_RATES:
        gripper_speed_level = "medium"
    gripper_max_rate_deg_s = float(startup.get("gripper_max_rate_deg_s", _GRIPPER_SPEED_RATES[gripper_speed_level]))

    shared: dict[str, Any] = {
        "following": bool(startup.get("start_following", False)),
        "enable_gripper": enable_gripper,
        "distance_m": distance_m,
        "speed_level": speed_level,
        "speed_scale": _SPEED_SCALES[speed_level],
        "gripper_speed_level": gripper_speed_level,
        "gripper_max_rate_deg_s": gripper_max_rate_deg_s,
        "obs": Observation(seq=0, meas_time_s=0.0, host_time_s=0.0, visible=False, frozen=False, p_cam=None),
        "joint_speed": 0.0,
        "fsm_mode": FSMMode.IDLE,
        "err_norm": 0.0,
        "target_depth_m": 0.0,
        "visible": False,
        "frozen": False,
        "pinch_frozen": False,
        "palm_world_xyz": None,
        "tcp_xyz": None,
        "camera_ray_end_xyz": None,
        "frames_processed": 0,
        "servo_ticks": 0,
        "vision_fps": 0.0,
        "color_fps": 0.0,
        "depth_fps": 0.0,
        "servo_hz": 0.0,
        "det_avg_ms": 0.0,
        "obs_age_ms_avg": 0.0,
        "shield_flags": "ok",
        "last_error": "",
        "stop_reason": "normal",
        "last_toggle_s": 0.0,
    }

    backend: _ShmWorkerBackend | None = None
    camera: Any = None
    detector: Any = None
    pipeline: ServoV14Pipeline | None = None
    servo_thread: threading.Thread | None = None
    preview_shm: ShmJpegPreviewChannel | None = None
    preview_thread: threading.Thread | None = None
    preview_lock = threading.Lock()
    preview_evt = threading.Event()
    preview_slot: list[Any] = [None]

    def toggle_following(new_val: bool | None = None, *, from_window: bool = False) -> None:
        now = time.monotonic()
        with state_lock:
            if from_window and (now - shared["last_toggle_s"]) < 0.25:
                return
            shared["last_toggle_s"] = now
            target = (not shared["following"]) if new_val is None else bool(new_val)
            changed = target != shared["following"]
            shared["following"] = target
        if backend is not None:
            if target:
                q_now = backend.sync_q_cmd_from_act()
                if pipeline is not None:
                    pipeline.reset(keep_pose_history=True)
                    pipeline.lock_current_orientation(q_now)
            else:
                backend.hold()
        if changed or from_window:
            _emit({"event": "following_changed", "following": target})

    def stdin_loop() -> None:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                # Hub exited or closed pipe -> never stay orphaned holding camera USB device
                with state_lock:
                    if shared["stop_reason"] == "normal":
                        shared["stop_reason"] = "stdin_eof"
                stop_event.set()
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            cmd = str(msg.get("cmd") or "")
            if cmd == "set_lease":
                if backend is not None:
                    backend.set_lease(msg.get("lease_id"), msg.get("hb_seq"))
            elif cmd == "set_following":
                toggle_following(bool(msg.get("following")), from_window=False)
            elif cmd == "set_speed":
                lvl = str(msg.get("level") or "")
                if lvl in _SPEED_SCALES:
                    with state_lock:
                        shared["speed_level"] = lvl
            elif cmd == "set_enable_gripper":
                with state_lock:
                    shared["enable_gripper"] = bool(msg.get("enable_gripper", True))
            elif cmd == "set_gripper_speed":
                glvl = str(msg.get("level") or "")
                rate = float(msg.get("rate_deg_s", _GRIPPER_SPEED_RATES.get(glvl, 300.0)))
                rate = float(np.clip(rate, 30.0, 450.0))
                with state_lock:
                    if glvl in _GRIPPER_SPEED_RATES:
                        shared["gripper_speed_level"] = glvl
                    shared["gripper_max_rate_deg_s"] = rate
                if backend is not None:
                    backend.gripper_max_rate_deg_s = rate
            elif cmd == "set_distance_m":
                val = float(np.clip(float(msg.get("distance_m", 0.35)), 0.15, 0.58))
                with state_lock:
                    shared["distance_m"] = val
                if pipeline is not None:
                    try:
                        pipeline.cfg = replace(pipeline.cfg, pbvs=replace(pipeline.cfg.pbvs, distance=val))
                    except Exception:
                        pass
                if "depth_guard" in locals() and depth_guard is not None:
                    try:
                        depth_guard.target_distance_m = val
                    except Exception:
                        pass
            elif cmd in ("stop", "estop"):
                with state_lock:
                    shared["stop_reason"] = cmd
                if cmd == "estop" and backend is not None:
                    backend.clear_lease()
                stop_event.set()
                break

    stdin_thread = threading.Thread(target=stdin_loop, name="rebot-v14-worker-stdin", daemon=True)
    stdin_thread.start()

    window_created = False
    try:
        cam_cfg = startup.get("cam_cfg") or {}
        if camera_factory is not None:
            camera = camera_factory(cam_cfg)
        else:
            camera = NativeOrbbecPalmCamera(
                driver_hint=str(cam_cfg.get("driver") or "orbbec_gemini2"),
                serial=str(cam_cfg.get("serial") or ""),
                width=int(cam_cfg.get("width") or 848),
                height=int(cam_cfg.get("height") or 480),
                fps=int(startup.get("fps") or 60),
                align_to_color=True,
                color_exposure_ms=float(startup.get("color_exposure_ms", 6.0)),
                force_zero_distortion=True,
            )

        cfg = _build_config(startup, camera)
        backend = _ShmWorkerBackend(
            robot_id=str(startup["robot_id"]),
            shm_prefix=str(startup["shm_prefix"]),
            backend_name=str(startup.get("backend_name", "real")),
            home_joints=list(startup["home_joints"]),
            gripper_closed_deg=float(startup["gripper_closed_deg"]),
            gripper_open_deg=float(startup["gripper_open_deg"]),
            urdf_path=str(startup.get("urdf_path") or ""),
            joint_offset_rad=startup.get("joint_offset_rad"),
            tcp_frame=str(startup.get("tcp_frame") or "link6"),
        )

        backend.force_tier = startup.get("force_tier", "L4_standard")
        backend.gripper_max_rate_deg_s = gripper_max_rate_deg_s
        T_tcp_cam = np.asarray(startup["T_tcp_camera"], dtype=np.float64).reshape(4, 4)
        pipeline = ServoV14Pipeline(cfg=cfg, backend=backend, T_tcp_camera=T_tcp_cam)
        q_anchor = backend.sync_q_cmd_from_act()
        pipeline.lock_current_orientation(q_anchor)

        if detector_factory is not None:
            detector = detector_factory(cfg)
        else:
            detector = PalmDetector(
                backend=cfg.camera.detector_backend,
                roi_enable=cfg.camera.roi_crop_enable,
                roi_scale=cfg.camera.roi_crop_scale,
                max_infer_width=0,
            )

        det_backend_name = f"mediapipe_{getattr(detector, 'backend', 'unknown')}"
        lk_bridge = LKPalmBridge(
            enable=cfg.camera.hybrid_track_enable,
            max_frames=cfg.camera.hybrid_max_frames,
            box_half=cfg.camera.hybrid_box_half,
            max_step_px=cfg.camera.hybrid_max_step_px,
        )
        tracker = PalmTracker()
        depth_guard = DepthProtectionChain(cfg.depth, target_distance_m=distance_m)
        pinch_active = False
        gripper_mapper = PinchGripperMapper(
            closed_deg=float(startup["gripper_closed_deg"]),
            open_deg=float(startup["gripper_open_deg"]),
        )
        gripper_mapper.seed(backend.get_gripper_deg())

        if preview_shm_name:
            try:
                preview_shm = ShmJpegPreviewChannel(name=preview_shm_name, create=False)
            except Exception:
                preview_shm = None

        if preview_shm is not None:
            def preview_loop() -> None:
                p_seq = 0
                while not stop_event.is_set():
                    if not preview_evt.wait(timeout=0.05):
                        continue
                    preview_evt.clear()
                    with preview_lock:
                        item = preview_slot[0]
                        preview_slot[0] = None
                    if item is None:
                        continue
                    frame_bgr, hud_kw = item
                    try:
                        _draw_hud(frame_bgr, **hud_kw)
                        fh, fw = frame_bgr.shape[:2]
                        if fw > 960:
                            nh = max(1, int(round(fh * (960.0 / float(fw)))))
                            frame_bgr = cv2.resize(frame_bgr, (960, nh), interpolation=cv2.INTER_AREA)
                        ok_enc, enc_buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                        if ok_enc and enc_buf is not None:
                            p_seq += 1
                            preview_shm.write_jpeg(enc_buf.tobytes(), p_seq)
                    except Exception:
                        pass

            preview_thread = threading.Thread(target=preview_loop, name="rebot-v14-worker-preview", daemon=True)
            preview_thread.start()

        if open_cv_window:
            cv2.namedWindow(_WIN_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(_WIN_NAME, int(camera.width), int(camera.height))
            window_created = True

        # Signal ready BEFORE Hub acquires the L0 VISUAL_SERVO lease (no watchdog trip during warmup!)
        _emit(
            {
                "event": "ready",
                "detector_backend": det_backend_name,
                "camera_resolution": str(getattr(camera, "camera_resolution", f"{camera.width}x{camera.height}@{camera.fps}")),
                "exposure_mode": str(getattr(camera, "exposure_mode", "auto")),
                "width": int(camera.width),
                "height": int(camera.height),
                "fps": int(getattr(camera, "fps", 60)),
            }
        )

        # ── 100 Hz Servo Thread (direct POSIX SHM to L0 200 Hz RTDaemon) ──
        def servo_loop() -> None:
            dt_nom = cfg.ctrl_dt_s
            next_tick = time.perf_counter()
            last_t = time.monotonic()
            perf_t0 = last_t
            perf_ticks = 0
            perf_vis_ticks = 0
            perf_age_sum = 0.0
            perf_track_err_max = 0.0
            perf_dq_max = 0.0
            last_telem_t = 0.0

            try:
                while not stop_event.is_set():
                    t0 = time.monotonic()
                    dt = max(1e-4, min(0.05, t0 - last_t))
                    last_t = t0

                    st_js = backend.read_joint_state()
                    if st_js is not None:
                        if st_js.estop_latched or st_js.m6_fault_latched:
                            with state_lock:
                                shared["last_error"] = "estop_or_m6_latched"
                                shared["stop_reason"] = "estop_or_m6_latched"
                            stop_event.set()
                            break
                        if backend.backend_name == "real" and not st_js.motors_enabled:
                            with state_lock:
                                shared["last_error"] = "real_motors_disabled"
                                shared["stop_reason"] = "real_motors_disabled"
                            stop_event.set()
                            break

                    with state_lock:
                        obs = shared["obs"]
                        following = bool(shared["following"])
                        speed_lvl = shared["speed_level"]
                        speed_scale = float(shared["speed_scale"])

                    target_scale = _SPEED_SCALES[speed_lvl]
                    speed_scale += float(np.clip(target_scale - speed_scale, -2.0 * dt, 2.0 * dt))
                    pipeline.shield.tracking_scale = speed_scale
                    backend.max_joint_speed_cap = 2.50 * speed_scale

                    robot_state = backend.get_state(t0, joint_state=st_js)
                    shielded, telem = pipeline.step(
                        obs=obs,
                        robot_state=robot_state,
                        dt_s=dt,
                        following_enabled=following,
                        apply_to_backend=True,
                    )

                    est = pipeline._last_estimate
                    if est is not None:
                        cam_p = est.cam_pos_act
                        cam_r = est.cam_rot_act
                        tcp_p = cam_p - (cam_r @ pipeline.estimator.R_tcp_cam.T) @ pipeline.estimator.t_tcp_cam
                    else:
                        tcp_p, tcp_r = backend.fk_only(telem.q_act)
                        cam_r = tcp_r @ pipeline.estimator.R_tcp_cam
                        cam_p = tcp_p + tcp_r @ pipeline.estimator.t_tcp_cam
                    ray_end = cam_p + cam_r[:, 2] * float(shared["distance_m"])
                    pw = [round(float(x), 4) for x in telem.p_world_est] if (telem.visible and telem.kf_valid) else None

                    perf_ticks += 1
                    if telem.visible:
                        perf_vis_ticks += 1
                    perf_age_sum += float(telem.obs_age_ms)
                    perf_track_err_max = max(perf_track_err_max, float(telem.tracking_err_max_deg))
                    perf_dq_max = max(perf_dq_max, float(telem.joint_speed_max))

                    with state_lock:
                        shared["speed_scale"] = speed_scale
                        shared["servo_ticks"] += 1
                        shared["joint_speed"] = float(telem.joint_speed_max)
                        shared["fsm_mode"] = telem.mode
                        shared["err_norm"] = float(telem.error_norm_m)
                        shared["visible"] = bool(telem.visible)
                        shared["shield_flags"] = str(telem.shield_flags or "ok")
                        shared["tcp_xyz"] = [round(float(x), 4) for x in tcp_p]
                        shared["camera_ray_end_xyz"] = [round(float(x), 4) for x in ray_end]
                        shared["palm_world_xyz"] = pw
                        if perf_ticks >= 25 and shared["servo_hz"] <= 0.0:
                            shared["servo_hz"] = perf_ticks / max(1e-3, t0 - perf_t0)

                    if shielded.trigger_return_home:
                        with state_lock:
                            shared["following"] = False
                            shared["last_error"] = "hard_wall_reached"
                        backend.hold()
                        _emit({"event": "hard_wall_return_home"})

                    if (t0 - perf_t0) >= 5.0:
                        el = max(1e-3, t0 - perf_t0)
                        s_hz = perf_ticks / el
                        age_avg = perf_age_sum / max(1, perf_ticks)
                        with state_lock:
                            shared["servo_hz"] = s_hz
                            shared["obs_age_ms_avg"] = age_avg
                            v_fps = shared["vision_fps"]
                            d_ms = shared["det_avg_ms"]
                            fsm_val = shared["fsm_mode"].value
                            s_flags = shared["shield_flags"]
                        _emit(
                            {
                                "event": "perf_summary",
                                "vision_fps": round(v_fps, 1),
                                "servo_hz": round(s_hz, 1),
                                "det_avg_ms": round(d_ms, 2),
                                "detector_backend": det_backend_name,
                                "fsm_mode": fsm_val,
                                "visible_ratio": round(perf_vis_ticks / max(1, perf_ticks), 2),
                                "obs_age_ms_avg": round(age_avg, 1),
                                "joint_speed_peak": round(perf_dq_max, 3),
                                "track_err_max_deg": round(perf_track_err_max, 2),
                                "shield_flags": s_flags,
                            }
                        )
                        perf_t0 = t0
                        perf_ticks = 0
                        perf_vis_ticks = 0
                        perf_age_sum = 0.0
                        perf_track_err_max = 0.0
                        perf_dq_max = 0.0

                    if (t0 - last_telem_t) >= 0.08:
                        last_telem_t = t0
                        g_deg = round(float(backend.get_gripper_deg()), 2)
                        with state_lock:
                            _emit(
                                {
                                    "event": "telemetry",
                                    "active": True,
                                    "following": bool(shared["following"]),
                                    "fsm_mode": shared["fsm_mode"].value,
                                    "visible": bool(shared["visible"]),
                                    "frozen": bool(shared["frozen"]),
                                    "target_depth_m": round(float(shared["target_depth_m"]), 4),
                                    "error_norm_m": round(float(shared["err_norm"]), 4),
                                    "palm_world_xyz": list(shared["palm_world_xyz"]) if shared["palm_world_xyz"] else None,
                                    "tcp_xyz": list(shared["tcp_xyz"]) if shared["tcp_xyz"] else None,
                                    "camera_ray_end_xyz": list(shared["camera_ray_end_xyz"]) if shared["camera_ray_end_xyz"] else None,
                                    "gripper_deg": g_deg,
                                    "pinch_frozen": bool(shared["pinch_frozen"]),
                                    "joint_speed_max": round(float(shared["joint_speed"]), 3),
                                    "frames_processed": int(shared["frames_processed"]),
                                    "servo_ticks": int(shared["servo_ticks"]),
                                    "vision_fps": round(float(shared["vision_fps"]), 1),
                                    "color_fps": round(float(shared["color_fps"]), 1),
                                    "depth_fps": round(float(shared["depth_fps"]), 1),
                                    "servo_hz": round(float(shared["servo_hz"]), 1),
                                    "det_avg_ms": round(float(shared["det_avg_ms"]), 2),
                                    "obs_age_ms_avg": round(float(shared["obs_age_ms_avg"]), 1),
                                    "shield_flags": str(shared["shield_flags"]),
                                    "last_error": str(shared["last_error"]),
                                    "hb_seq": backend.last_hb_seq,
                                }
                            )

                    next_tick += dt_nom
                    remain = next_tick - time.perf_counter()
                    if remain > 0.0:
                        stop_event.wait(timeout=remain)
                    else:
                        next_tick = time.perf_counter()
            except Exception as exc:
                with state_lock:
                    shared["last_error"] = str(exc)
                    shared["stop_reason"] = "servo_crashed"
                stop_event.set()

        servo_thread = threading.Thread(target=servo_loop, name="rebot-v14-worker-servo", daemon=True)
        servo_thread.start()

        # ── 60 fps Native Vision + OpenCV Window Loop (Main Thread) ──
        seq = 0
        lost_streak = 0
        prev_following = bool(shared["following"])
        fps_t0 = time.monotonic()
        fps_color = 0
        fps_depth = 0
        det_ms_sum = 0.0
        obs_age_ema = 0.0

        while not stop_event.is_set():
            color_bgr, depth_raw, depth_scale, cap_mono_s = camera.get_frames(latest_only=True)
            if color_bgr is None:
                if window_created:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        with state_lock:
                            shared["stop_reason"] = "window_key_quit"
                        stop_event.set()
                        break
                    if key in (ord(" "), ord("g"), ord("G")):
                        toggle_following(from_window=True)
                    try:
                        if cv2.getWindowProperty(_WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            with state_lock:
                                shared["stop_reason"] = "window_closed"
                            stop_event.set()
                            break
                    except Exception:
                        pass
                else:
                    time.sleep(0.002)
                continue

            host_t = time.monotonic()
            t_det0 = time.perf_counter()
            u_det, v_det, landmarks = detector.detect(color_bgr)
            proc_s = max(0.0, time.perf_counter() - t_det0)
            det_ms = proc_s * 1000.0

            fps_color += 1
            if depth_raw is not None and getattr(camera, "depth_new", True):
                fps_depth += 1
            det_ms_sum += det_ms
            obs_age_ms = max(0.0, (time.monotonic() - cap_mono_s) * 1000.0)
            obs_age_ema = obs_age_ms if obs_age_ema <= 0.0 else (0.9 * obs_age_ema + 0.1 * obs_age_ms)

            if (host_t - fps_t0) >= 1.0:
                el = max(1e-3, host_t - fps_t0)
                with state_lock:
                    shared["vision_fps"] = fps_color / el
                    shared["color_fps"] = fps_color / el
                    shared["depth_fps"] = fps_depth / el
                    shared["det_avg_ms"] = det_ms_sum / max(1, fps_color)
                    shared["obs_age_ms_avg"] = obs_age_ema
                fps_t0 = host_t
                fps_color = 0
                fps_depth = 0
                det_ms_sum = 0.0

            det_uv = (u_det, v_det) if u_det is not None else None
            out_u, out_v, src = lk_bridge.update(color_bgr, det_uv)
            track = tracker.update((out_u, out_v) if out_u is not None else None)

            with state_lock:
                cur_following = bool(shared["following"])
                cur_enable_gripper = bool(shared["enable_gripper"])
                cur_js = float(shared["joint_speed"])
                shared["frames_processed"] += 1
            if cur_following and not prev_following:
                gripper_mapper.seed(backend.get_gripper_deg())
            prev_following = cur_following

            pinch_p1: tuple[int, int] | None = None
            pinch_p2: tuple[int, int] | None = None
            pinch_px_val: float | None = None
            pinch_ratio_val: float | None = None
            pinch_live = bool(backend is not None and cur_enable_gripper and cur_following and landmarks is not None and src == "det")
            if backend is not None and (pinch_live != pinch_active or (pinch_live and not gripper_mapper.frozen_by_motion and cur_js > gripper_mapper.move_speed_threshold)):
                actual = backend.get_gripper_deg()
                backend.set_gripper_deg(actual)
                gripper_mapper.seed(actual)
            pinch_active = pinch_live
            if landmarks is not None:
                pinch_ratio_val, pinch_px_val, pinch_p1, pinch_p2 = pinch_ratio_and_px(landmarks, color_bgr.shape)
                with state_lock:
                    gripper_mapper.max_rate_deg_s = float(shared.get("gripper_max_rate_deg_s", 300.0))
                if cur_enable_gripper and cur_following and src == "det":
                    was_frozen = bool(gripper_mapper.frozen_by_motion)
                    if was_frozen and cur_js <= gripper_mapper.move_speed_threshold:
                        gripper_mapper.seed(backend.get_gripper_deg())
                    g_deg = gripper_mapper.update(
                        pinch_px_val,
                        host_t,
                        cur_js,
                        pinch_ratio=pinch_ratio_val,
                    )
                    with state_lock:
                        shared["pinch_frozen"] = bool(gripper_mapper.frozen_by_motion)
                    if g_deg is not None:
                        backend.set_gripper_deg(g_deg)

            if track is not None and track["lost"] == 0:
                lost_streak = 0
                u_f, v_f = float(track["u"]), float(track["v"])
                ch, cw = color_bgr.shape[:2]
                if depth_raw is not None:
                    dh, dw = depth_raw.shape[:2]
                    if (dh, dw) != (ch, cw):
                        u_d = max(0, min(dw - 1, int(round(u_f * (dw / float(max(1, cw)))))))
                        v_d = max(0, min(dh - 1, int(round(v_f * (dh / float(max(1, ch)))))))
                    else:
                        u_d = max(0, min(cw - 1, int(round(u_f))))
                        v_d = max(0, min(ch - 1, int(round(v_f))))
                    eff_scale = float(depth_scale) if depth_scale is not None else 0.001
                    raw_z = depth_guard.extract_raw_depth(depth_raw, u_d, v_d, eff_scale)
                else:
                    raw_z = 0.0

                d_res = depth_guard.update(raw_z, host_t)
                if d_res.valid:
                    p_cam = np.asarray(
                        pixel_to_3d(u_f, v_f, d_res.z_m, camera.fx, camera.fy, camera.cx, camera.cy),
                        dtype=np.float64,
                    )
                    track["x3d"], track["y3d"], track["z3d"] = float(p_cam[0]), float(p_cam[1]), float(p_cam[2])
                    seq += 1
                    obs_new = Observation(
                        seq=seq,
                        meas_time_s=cap_mono_s,
                        host_time_s=host_t,
                        visible=True,
                        frozen=bool(d_res.frozen),
                        p_cam=p_cam,
                        processing_s=proc_s,
                        hw_time_used=False,
                    )
                    with state_lock:
                        shared["target_depth_m"] = float(d_res.z_m)
                        shared["frozen"] = bool(d_res.frozen)
                else:
                    obs_new = Observation(
                        seq=seq,
                        meas_time_s=cap_mono_s,
                        host_time_s=host_t,
                        visible=False,
                        frozen=False,
                        p_cam=None,
                        processing_s=proc_s,
                        hw_time_used=False,
                    )
                    with state_lock:
                        shared["frozen"] = False
            else:
                lost_streak += 1
                if lost_streak >= 30:
                    depth_guard.reset()
                obs_new = Observation(
                    seq=seq,
                    meas_time_s=cap_mono_s,
                    host_time_s=host_t,
                    visible=False,
                    frozen=False,
                    p_cam=None,
                    processing_s=proc_s,
                    hw_time_used=False,
                )
                with state_lock:
                    shared["frozen"] = False

            with state_lock:
                shared["obs"] = obs_new
                cur_mode = shared["fsm_mode"].value
                cur_err = float(shared["err_norm"])
                cur_vis_fps = float(shared["vision_fps"])
                cur_srv_hz = float(shared["servo_hz"])
                cur_det_ms = float(shared["det_avg_ms"])
                cur_age_ms = float(shared["obs_age_ms_avg"])
                cur_pf = bool(shared["pinch_frozen"])

            if preview_shm is not None:
                hud_kw = dict(
                    landmarks=landmarks,
                    track=dict(track) if isinstance(track, dict) else None,
                    cam_cx=int(round(camera.cx)),
                    cam_cy=int(round(camera.cy)),
                    pinch_p1=pinch_p1,
                    pinch_p2=pinch_p2,
                    pinch_ratio=pinch_ratio_val,
                    pinch_px=pinch_px_val,
                    pinch_frozen=cur_pf,
                    fsm_mode=cur_mode,
                    following=cur_following,
                    vis_fps=cur_vis_fps,
                    servo_hz=cur_srv_hz,
                    det_ms=cur_det_ms,
                    obs_age_ms=cur_age_ms,
                    err_norm_m=cur_err,
                    cam_res=str(getattr(camera, "camera_resolution", "")),
                    exposure_mode=str(getattr(camera, "exposure_mode", "")),
                )
                with preview_lock:
                    preview_slot[0] = (color_bgr.copy(), hud_kw)
                preview_evt.set()

            if window_created:
                # Never draw in-place on color_bgr because LKPalmBridge caches it as _prev_img
                vis = color_bgr.copy()
                _draw_hud(
                    vis,
                    landmarks=landmarks,
                    track=track,
                    cam_cx=int(round(camera.cx)),
                    cam_cy=int(round(camera.cy)),
                    pinch_p1=pinch_p1,
                    pinch_p2=pinch_p2,
                    pinch_ratio=pinch_ratio_val,
                    pinch_px=pinch_px_val,
                    pinch_frozen=cur_pf,
                    fsm_mode=cur_mode,
                    following=cur_following,
                    vis_fps=cur_vis_fps,
                    servo_hz=cur_srv_hz,
                    det_ms=cur_det_ms,
                    obs_age_ms=cur_age_ms,
                    err_norm_m=cur_err,
                    cam_res=str(getattr(camera, "camera_resolution", "")),
                    exposure_mode=str(getattr(camera, "exposure_mode", "")),
                )
                cv2.imshow(_WIN_NAME, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    with state_lock:
                        shared["stop_reason"] = "window_key_quit"
                    stop_event.set()
                    break
                if key in (ord(" "), ord("g"), ord("G")):
                    toggle_following(from_window=True)
                try:
                    if cv2.getWindowProperty(_WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        with state_lock:
                            shared["stop_reason"] = "window_closed"
                        stop_event.set()
                        break
                except Exception:
                    pass

        return 0
    except Exception as exc:
        with state_lock:
            shared["last_error"] = str(exc)
            shared["stop_reason"] = "error"
        _emit({"event": "error", "error": str(exc)})
        return 1
    finally:
        stop_event.set()
        if servo_thread is not None and servo_thread.is_alive():
            servo_thread.join(timeout=1.5)
        if preview_thread is not None and preview_thread.is_alive():
            preview_evt.set()
            preview_thread.join(timeout=1.0)
        if preview_shm is not None:
            try:
                preview_shm.close()
            except Exception:
                pass
        if backend is not None:
            with state_lock:
                reason = str(shared["stop_reason"])
            if "estop" not in reason:
                backend.hold()
            backend.clear_lease()
        if window_created:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        final_hb = backend.last_hb_seq if backend is not None else 0
        if backend is not None:
            backend.close()
        with state_lock:
            _emit(
                {
                    "event": "stopped",
                    "reason": str(shared["stop_reason"]),
                    "last_error": str(shared["last_error"]),
                    "hb_seq": final_hb,
                    "frames_processed": int(shared["frames_processed"]),
                    "servo_ticks": int(shared["servo_ticks"]),
                    "vision_fps": round(float(shared["vision_fps"]), 1),
                    "servo_hz": round(float(shared["servo_hz"]), 1),
                    "det_avg_ms": round(float(shared["det_avg_ms"]), 2),
                }
            )


def main() -> int:
    first_line = sys.stdin.readline()
    if not first_line:
        _emit({"event": "error", "error": "missing_startup_config"})
        return 1
    startup = json.loads(first_line)
    return run_worker(startup)


if __name__ == "__main__":
    raise SystemExit(main())
