"""PalmFollowV14Service: faithful port of `palm_follow_v14.py` + `servo_v14` inside ReBot Hub.

Runs the exact 4-layer decoupled visual servoing pipeline:
  1. Vision thread (up to 60 Hz): `bridge.read_camera()` -> MediaPipe `PalmDetector.detect_rgb`
     + `LKPalmBridge` + `PalmTracker` + 4-layer `DepthProtectionChain` + `PinchGripperMapper`.
  2. Servo thread (100 Hz): `ServoV14Pipeline` (`WorldTargetEstimator` -> `ServoFSM`
     -> `WorldPBVSController` -> `SafetyShield`) -> L0 `ControlMode.VISUAL_SERVO` (or virtual
     3D Digital Twin preview when motors are not engaged / DRY-RUN).
"""

from __future__ import annotations

from rebot_contracts.control_parameters import PALM_FREEZE_RAD_S, PALM_SPEEDS

import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import yaml
from rebot_contracts import (
    ControlMode,
    DetectedObject,
    ExecutionMode,
    HardwareProfile,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RTCommandPacket,
    RiskTier,
    get_assets_root,
    log_hub_event,
)
from rebot_core import BeliefStore, CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

from .v14_core import (
    CameraTimestampCalibrator,
    DepthProtectionChain,
    FSMMode,
    LKPalmBridge,
    MuJoCoTwinPublisher,
    Observation,
    OneEuroFilter,
    PalmDetector,
    PalmTracker,
    RobotState,
    ServoV14Pipeline,
    ShieldedCommand,
    V14Config,
    load_v14_config,
    pinch_distance_px,
    pinch_ratio_and_px,
    pixel_to_3d,
    validate_v14_config,
)

# Verified link6 -> optical camera 4x4 matrix from physical Gemini 305 hand-eye calibration (0.22 cm RMSE)
_DEFAULT_T_LINK6_CAMERA = np.array(
    [
        [-0.006614017, -0.999921695, -0.010623514, 0.062826264],
        [0.999917102, -0.006730607, 0.010976698, -0.009535301],
        [-0.011047342, -0.010550033, 0.999883320, 0.079381956],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_DEFAULT_GRIPPER_ROT_CAM = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _load_v14_cfg_for_profile(profile: HardwareProfile) -> V14Config:
    src_cfg = Path(
        "/home/tony/wey/rebot_developer/rebot_CV_control/rebot_B601_rs_palm_follow_grasp/config/v14.yaml"
    )
    if src_cfg.is_file():
        try:
            cfg = load_v14_config(str(src_cfg))
        except Exception:
            cfg = V14Config()
    else:
        cfg = V14Config()

    # Align workspace box & limits with B601-RS assembled URDF (+X forward, +/-Y lateral)
    sh = profile.primary_robot().safety_shield
    ws_min = (
        min(-0.10, float(sh.workspace_min_m[0])),
        float(sh.workspace_min_m[1]),
        max(0.03, float(sh.workspace_min_m[2])),
    )
    ws_max = (
        max(0.42, float(sh.workspace_max_m[0])),
        float(sh.workspace_max_m[1]),
        max(0.58, float(sh.workspace_max_m[2])),
    )
    max_r = min(0.42, max(0.20, float(sh.workspace_max_radius_m)))
    safety = replace(
        cfg.safety,
        max_vel=min(0.85, max(0.75, float(sh.max_tcp_vel_m_s))),
        max_vel_joints=(2.50, 2.00, 2.00, 2.50, 2.50, 2.40),
        max_vel_joint_dock=2.00,
        manipulability_threshold=float(sh.manipulability_threshold),
        min_manip_speed_scale=float(sh.min_manip_speed_scale),
        workspace_min=ws_min,
        workspace_max=ws_max,
        workspace_max_radius=max_r,
    )
    return validate_v14_config(replace(cfg, safety=safety))


def _physical_wrist_transform(profile, cam_id, backend):
    """Never use another camera's legacy extrinsic for a physical PBVS motion."""
    from rebot_contracts.camera_binding import bound_handeye
    cam = next((c for c in profile.cameras if c.cam_id == cam_id and c.mount_slot == "wrist"
                and c.role == "eye_in_hand"), None)
    record = bound_handeye(profile, cam) if cam else None
    if not record or backend._dyn is None:
        raise ValueError("请先核验当前腕部相机、装配及独立手眼标定")
    transform = np.asarray(record["t_cam2tcp_4x4"], dtype=float).copy()
    comp = getattr(profile, "hand_eye_compensation_m", None)
    if isinstance(comp, (list, tuple)) and len(comp) == 3:
        transform[:3, 3] += np.asarray(comp, dtype=float)
    if backend.tcp_frame == "gripper_end":
        return transform
    if backend.tcp_frame != "link6":
        raise ValueError("追踪坐标系不匹配")
    import pinocchio as pin
    model = backend._dyn.model
    if not all(model.existFrame(name) for name in ("gripper_end", "link6")):
        raise ValueError("装配缺少夹爪或腕部坐标系")
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    wrist = data.oMf[model.getFrameId("link6")]
    tcp = data.oMf[model.getFrameId("gripper_end")]
    return (wrist.inverse() * tcp).homogeneous @ transform


def _load_t_tcp_camera(cam_id: str, tcp_frame: str, dyn: Any = None) -> np.ndarray:
    """Load 4x4 T_tcp_camera matching the chosen kinematic frame (`link6` or `gripper_end`)."""
    shared_file = get_assets_root() / "calibrations" / "handeye" / "eye_in_hand" / f"{cam_id}_latest.yaml"
    calib_file = shared_file if shared_file.is_file() else (get_assets_root() / "calibrations" / "cameras" / f"{cam_id}_latest.yaml")
    if calib_file.is_file():
        try:
            raw = yaml.safe_load(calib_file.read_text(encoding="utf-8")) or {}
            is_sim = bool(raw.get("is_simulated")) or str(raw.get("data_source", "")) == "sim_synthetic"
            if not is_sim and bool(raw.get("calibrated", True)):
                if tcp_frame == "link6":
                    if "t_cam2link6_4x4" in raw:
                        T = np.asarray(raw["t_cam2link6_4x4"], dtype=np.float64)
                        if T.shape == (4, 4) and np.all(np.isfinite(T)):
                            return T
                    if "t_cam2tcp_4x4" in raw and dyn is not None and hasattr(dyn, "model") and dyn.model.existFrame("gripper_end") and dyn.model.existFrame("link6"):
                        T_g2c = np.asarray(raw["t_cam2tcp_4x4"], dtype=np.float64)
                        if T_g2c.shape == (4, 4) and np.all(np.isfinite(T_g2c)):
                            import pinocchio as pin

                            with dyn._lock:
                                q_zero = pin.neutral(dyn.model)
                                pin.forwardKinematics(dyn.model, dyn.data, q_zero)
                                pin.updateFramePlacements(dyn.model, dyn.data)
                                oMf_l6 = dyn.data.oMf[dyn.model.getFrameId("link6")]
                                oMf_tcp = dyn.data.oMf[dyn.model.getFrameId("gripper_end")]
                                T_l6_g = (oMf_l6.inverse() * oMf_tcp).homogeneous
                            return np.asarray(T_l6_g @ T_g2c, dtype=np.float64)
                elif "t_cam2tcp_4x4" in raw:
                    T = np.asarray(raw["t_cam2tcp_4x4"], dtype=np.float64)
                    if T.shape == (4, 4) and np.all(np.isfinite(T)):
                        return T
        except Exception:
            pass

    if tcp_frame == "link6":
        he_json = Path(
            "/home/tony/wey/rebot_developer/rebot_CV_control/rebot_B601_rs_palm_follow_grasp/config/hand_eye_calibration.json"
        )
        if he_json.is_file():
            try:
                raw = json.loads(he_json.read_text(encoding="utf-8"))
                T = np.asarray(raw["T_tcp_camera"], dtype=np.float64)
                if T.shape == (4, 4) and np.all(np.isfinite(T)):
                    return T
            except Exception:
                pass
        return _DEFAULT_T_LINK6_CAMERA.copy()

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = _DEFAULT_GRIPPER_ROT_CAM
    T_out[:3, 3] = [0.056, -0.011, 0.095]
    return T_out


class PinchGripperMapper:
    """2D pinch pixel distance -> J7 gripper target angle (deg) with auto-freeze during rapid arm motion."""

    def __init__(self, *, closed_deg: float | None = None, open_deg: float | None = None) -> None:
        self.enabled = True
        self.hold_while_moving = True
        self.move_speed_threshold = PALM_FREEZE_RAD_S
        self.closed_ratio = 0.25
        self.open_ratio = 0.82
        self.closed_px = 20.0
        self.open_px = 200.0
        self.closed_deg = 5.2
        self.open_deg = 285.2
        self.deadband_deg = 2.0
        self._oe = OneEuroFilter(min_cutoff=4.5, beta=0.08, d_cutoff=1.5)
        self._sent_deg: float | None = None
        self._last_deg: float | None = None
        self._last_ts: float | None = None
        self.max_rate_deg_s = 300.0
        self.frozen_by_motion = False

        if closed_deg is not None and open_deg is not None and float(closed_deg) < float(open_deg):
            self.closed_deg = float(closed_deg)
            self.open_deg = float(open_deg)

    def seed(self, current_deg: float) -> None:
        self._sent_deg = self._last_deg = float(current_deg)
        self._last_ts = None
        self._oe.reset()

    def update(
        self,
        pinch_px: float | None,
        timestamp_s: float,
        arm_joint_speed: float,
        *,
        pinch_ratio: float | None = None,
    ) -> float | None:
        if not self.enabled or (pinch_ratio is None and pinch_px is None):
            return None
        if self.hold_while_moving and arm_joint_speed > self.move_speed_threshold:
            self.frozen_by_motion = True
            return None
        if self.frozen_by_motion:
            # Refresh timestamp on unfreeze so dt stays bounded while keeping filter warm for snappy response.
            self._last_ts = None
        self.frozen_by_motion = False
        if pinch_ratio is not None and math.isfinite(float(pinch_ratio)):
            span_r = max(0.05, self.open_ratio - self.closed_ratio)
            ratio = float(np.clip((float(pinch_ratio) - self.closed_ratio) / span_r, 0.0, 1.0))
        else:
            if pinch_px is None or not math.isfinite(float(pinch_px)):
                return None
            span_px = max(1.0, self.open_px - self.closed_px)
            ratio = float(np.clip((float(pinch_px) - self.closed_px) / span_px, 0.0, 1.0))
        raw_deg = self.closed_deg + ratio * (self.open_deg - self.closed_deg)
        if not math.isfinite(timestamp_s) or (self._last_ts is not None and timestamp_s <= self._last_ts):
            return None
        filt_deg = float(self._oe(raw_deg, timestamp_s))
        if self._last_deg is not None:
            dt = 0.016 if self._last_ts is None else min(0.10, float(timestamp_s) - self._last_ts)
            max_step = self.max_rate_deg_s * dt
            if abs(filt_deg - self._last_deg) > max_step:
                filt_deg = self._last_deg + math.copysign(max_step, filt_deg - self._last_deg)
        self._last_ts = float(timestamp_s)
        # Integrate the slew limiter even if the output deadband suppresses this sample.
        self._last_deg = filt_deg
        if self._sent_deg is not None and abs(filt_deg - self._sent_deg) < self.deadband_deg:
            if abs(raw_deg - self._sent_deg) < self.deadband_deg or abs(filt_deg - raw_deg) > 0.01:
                return None
        self._sent_deg = filt_deg
        return filt_deg


class _HubV14RobotBackend:
    """Adapts `HubRuntimeBridge` (or pure-kinematic virtual twin) to `v14_core`'s `RobotBackend` protocol."""

    def __init__(
        self,
        bridge: Any,
        profile: HardwareProfile,
        *,
        virtual_preview: bool = False,
        max_joint_speed_cap: float = 0.85,
    ) -> None:
        self.bridge = bridge
        self.profile = profile
        self.virtual_preview = bool(virtual_preview)
        self.max_joint_speed_cap = float(np.clip(max_joint_speed_cap, 0.10, 2.5))
        self._lock = threading.RLock()
        self._lease_id: str | None = None
        self._last_js: Any = None

        robot = profile.primary_robot()
        self.home_joints = np.asarray(robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gripper_closed_deg = float(robot.end_effector.closed_deg)
        self.gripper_open_deg = float(robot.end_effector.open_deg)

        self._dyn: Any = None
        self.tcp_frame = "link6"
        try:
            from rebot_contracts import resolve_asset_path
            from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

            if robot.assets.urdf:
                urdf_p = resolve_asset_path(robot.assets.urdf)
                probe_dyn = PinocchioDynamicsModel(
                    urdf_p,
                    tcp_frame="link6",
                    joint_offset_rad=robot.joint_offset_rad,
                )
                self._dyn = probe_dyn
        except Exception:
            try:
                from rebot_contracts import resolve_asset_path
                from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

                self.tcp_frame = robot.assets.tcp_frame or "gripper_end"
                if robot.assets.urdf:
                    self._dyn = PinocchioDynamicsModel(
                        resolve_asset_path(robot.assets.urdf),
                        tcp_frame=self.tcp_frame,
                        joint_offset_rad=robot.joint_offset_rad,
                    )
            except Exception:
                self._dyn = None
                self.tcp_frame = robot.assets.tcp_frame or "gripper_end"

        st0 = bridge.read_joint_state()
        q0 = np.asarray(st0.q_act_rad, dtype=np.float64) if st0 is not None else self.home_joints.copy()
        if self._dyn is not None:
            # Allow seamless cradle-zero start without step jump
            self._q_min = np.minimum(self._dyn.q_min, q0 - 0.03)
            self._q_max = np.maximum(self._dyn.q_max, q0 + 0.03)
        else:
            self._q_min = np.array([-2.8, -0.05, -0.05, -1.6, -1.6, -3.14], dtype=np.float64)
            self._q_max = np.array([2.8, 3.14, 3.14, 1.6, 1.6, 3.14], dtype=np.float64)

        self._q_cmd = q0.copy()
        self._q_virtual = (self.home_joints.copy() if self.virtual_preview else q0.copy())
        self._dq_virtual = np.zeros(6, dtype=np.float64)
        self._gripper_deg = float(st0.gripper_deg) if st0 is not None else self.gripper_open_deg
        self._joint_speed_limits = np.full(6, self.max_joint_speed_cap, dtype=np.float64)
        self._fault_latched = False

    @property
    def q_min(self) -> np.ndarray:
        return self._q_min

    @property
    def q_max(self) -> np.ndarray:
        return self._q_max

    def fk_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._dyn is not None:
            return self._dyn.fk_and_jacobian(np.asarray(q, dtype=np.float64))
        # Lightweight 3R analytical fallback for headless unit tests without URDF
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
        st = self.bridge.read_joint_state()
        with self._lock:
            if self.virtual_preview:
                return self._q_virtual.copy()
            if st is not None:
                self._q_cmd = np.asarray(st.q_act_rad, dtype=np.float64)
                self._gripper_deg = float(st.gripper_deg)
            return self._q_cmd.copy()

    def get_state(self, now_s: float, joint_state: Any = None) -> RobotState:
        with self._lock:
            if self.virtual_preview:
                return RobotState(
                    timestamp_s=now_s,
                    q_cmd=self._q_virtual.copy(),
                    q_act=self._q_virtual.copy(),
                    dq_act=self._dq_virtual.copy(),
                    tau_act=np.zeros(6, dtype=np.float64),
                    feedback_valid=True,
                    feedback_age_ms=0.0,
                    t_mos_max_c=25.0,
                    supervisor_latched=False,
                )

        st = joint_state if joint_state is not None else self.bridge.read_joint_state()
        sf = self.bridge.get_safety_status() if st is None else None
        with self._lock:
            self._last_js = st
            if st is None:
                q_act = self._q_cmd.copy()
                dq_act = np.zeros(6, dtype=np.float64)
                tau_act = np.zeros(6, dtype=np.float64)
                t_mos = 25.0
                fb_valid = False
                fb_age_ms = 0.0
                thermal_scale = 1.0
                fault_latched = bool(sf.estop_latched or sf.m6_fault_latched) if sf is not None else False
                fault_reason = str(getattr(sf, "m6_reason", "") or ("ESTOP" if (sf and sf.estop_latched) else ""))
            else:
                q_act = np.asarray(st.q_act_rad, dtype=np.float64)
                dq_act = np.asarray(st.dq_act_rad_s, dtype=np.float64)
                tau_act = np.asarray(st.tau_act_nm, dtype=np.float64)
                t_mos = max(st.t_mos_c) if st.t_mos_c else 25.0
                fb_valid = True
                m_ns = int(getattr(st, "monotonic_ns", 0) or 0)
                fb_age_ms = max(0.0, min(500.0, (time.monotonic_ns() - m_ns) * 1e-6)) if m_ns > 0 else 0.0
                thermal_scale = float(getattr(st, "thermal_speed_scale", 1.0))
                fault_latched = bool(st.estop_latched or st.m6_fault_latched)
                fault_reason = "ESTOP" if st.estop_latched else ("M6_FAULT" if st.m6_fault_latched else "")
            self._fault_latched = fault_latched
            # Re-anchor q_cmd if external safety reset or huge divergence occurred
            if float(np.max(np.abs(self._q_cmd - q_act))) > 0.35:
                self._q_cmd = q_act.copy()
            return RobotState(
                timestamp_s=now_s,
                q_cmd=self._q_cmd.copy(),
                q_act=q_act,
                dq_act=dq_act,
                tau_act=tau_act,
                feedback_valid=fb_valid,
                feedback_age_ms=fb_age_ms,
                t_mos_max_c=float(t_mos),
                supervisor_latched=self._fault_latched,
                supervisor_reason=fault_reason,
                thermal_speed_scale=thermal_scale,
            )

    def _ensure_lease(self) -> str:
        with self._lock:
            lid = self._lease_id
        if lid is not None and hasattr(self.bridge, "leases"):
            try:
                self.bridge.leases.heartbeat(lid)
                return lid
            except RuntimeError:
                lid = None
        if lid is None:
            lease = self.bridge.acquire_motion_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
            lid = lease.lease_id
            with self._lock:
                self._lease_id = lid
        return lid

    def release_lease(self) -> None:
        with self._lock:
            lid = self._lease_id
            self._lease_id = None
        if lid:
            try:
                self.bridge.release_motion_lease(lid)
            except Exception:
                pass

    def apply_command(self, cmd: ShieldedCommand, dt_s: float, joint_state: Any = None) -> None:
        with self._lock:
            if self.virtual_preview:
                self._q_virtual = np.asarray(cmd.q_cmd_next, dtype=np.float64).copy()
                self._dq_virtual = np.asarray(cmd.dq_cmd_safe, dtype=np.float64).copy()
                return
            st = joint_state if joint_state is not None else self._last_js

        if st is not None:
            if st.estop_latched or st.m6_fault_latched:
                self.release_lease()
                return
            if getattr(self.bridge, "backend_name", "") == "real" and not st.motors_enabled:
                self.release_lease()
                return
        else:
            sf = self.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                self.release_lease()
                return
            if getattr(self.bridge, "backend_name", "") == "real" and not sf.motors_enabled:
                self.release_lease()
                return

        lid = self._ensure_lease()
        with self._lock:
            self._q_cmd = np.asarray(cmd.q_cmd_next, dtype=np.float64).copy()
            g_cmd = float(np.clip(self._gripper_deg, self.gripper_closed_deg, self.gripper_open_deg))
            dq_send = [float(x) for x in cmd.dq_ff_safe[:6]]

        self.bridge.send_rt_command(
            RTCommandPacket(
                robot_id=self.bridge.robot_id,
                lease_id=lid,
                mode=ControlMode.VISUAL_SERVO,
                q_des_rad=[float(x) for x in self._q_cmd],
                dq_des_rad_s=dq_send,
                gripper_deg=g_cmd,
                gripper_max_rate_deg_s=float(getattr(self, "gripper_max_rate_deg_s", 300.0)),
                max_speed_rad_s=self.max_joint_speed_cap,
                tactile_guard_enabled=True,
                tactile_force_tier=getattr(self, "force_tier", "L4_standard"),
                armed=True,
            )
        )

    def set_gripper_deg(self, angle_deg: float) -> None:
        with self._lock:
            self._gripper_deg = float(np.clip(angle_deg, self.gripper_closed_deg, self.gripper_open_deg))

    def get_gripper_deg(self) -> float:
        if self.virtual_preview:
            return self._gripper_deg
        st = self.bridge.read_joint_state()
        return float(st.gripper_deg) if st is not None else self._gripper_deg

    def set_joint_speed_limits(self, limits_rad: np.ndarray) -> None:
        self._joint_speed_limits = np.asarray(limits_rad, dtype=np.float64).copy()

    def clear_safety_fault(self) -> bool:
        # Only an explicit operator action may clear the safety latch.
        return False

    def move_to_joints(
        self,
        q_target: np.ndarray,
        speed_deg_s: float = 30.0,
        wait: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        q_arr = [float(x) for x in np.asarray(q_target, dtype=np.float64).reshape(6)]
        if self.virtual_preview:
            with self._lock:
                self._q_virtual = np.asarray(q_arr, dtype=np.float64)
            return
        result = self.bridge.stream_joint_trajectory(
            [q_arr],
            gripper_deg=self._gripper_deg,
            holder="palm_follow_v14_home",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=float(np.clip(math.radians(speed_deg_s), 0.15, 0.65)),
            dt_s=0.02,
            cancel_event=cancel_event,
            wait_for_arrival=wait,
            wait_in_mock=wait,
            require_arrival=wait,
            check_gripper_arrival=False,
        )
        if not result["ok"]:
            raise RuntimeError(result.get("error", "home_failed"))
        self.sync_q_cmd_from_act()

    def hold(self) -> None:
        st = self.bridge.read_joint_state()
        with self._lock:
            if self.virtual_preview:
                self._dq_virtual[:] = 0.0
                return
            if st is not None:
                self._q_cmd = np.asarray(st.q_act_rad, dtype=np.float64)
            if self._lease_id:
                try:
                    self.bridge.send_rt_command(
                        RTCommandPacket(
                            robot_id=self.bridge.robot_id,
                            lease_id=self._lease_id,
                            mode=ControlMode.VISUAL_SERVO,
                            q_des_rad=[float(x) for x in self._q_cmd],
                            dq_des_rad_s=[0.0] * 6,
                            gripper_deg=self._gripper_deg,
                            max_speed_rad_s=self.max_joint_speed_cap,
                            armed=True,
                        )
                    )
                except Exception:
                    pass

    def stop(self) -> None:
        self.hold()
        self.release_lease()


class PalmFollowV14Service:
    """ReBot Hub lifecycle manager for `palm_follow_v14` (vision + 50 Hz v14 4-layer PBVS + 3D Twin telemetry)."""

    def __init__(
        self,
        bridge: Any,
        belief: BeliefStore,
        profile: HardwareProfile,
        *,
        on_before_start: Callable[[], None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self._on_before_start = on_before_start
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._vision_thread: threading.Thread | None = None
        self._closing_vision_thread: threading.Thread | None = None
        self._servo_thread: threading.Thread | None = None
        self._backend: _HubV14RobotBackend | None = None
        self._pipeline: ServoV14Pipeline | None = None
        self._detector: PalmDetector | None = None
        self._mj_pub: MuJoCoTwinPublisher | None = None

        self._active = False
        self._following = False
        self._virtual_preview = False
        self._cam_id = "wrist_rgbd"
        self._enable_gripper = True
        self._distance_m = 0.35
        self._detector_backend = "none"
        self._last_error = ""
        self._obs = Observation(seq=0, meas_time_s=0.0, host_time_s=0.0, visible=False, frozen=False, p_cam=None)
        self._obs_lock = threading.Lock()
        self._joint_speed = 0.0
        self._fsm_mode = FSMMode.IDLE
        self._error_norm_m = 0.0
        self._target_depth_m = 0.0
        self._palm_world_xyz: list[float] | None = None
        self._tcp_xyz: list[float] | None = None
        self._camera_ray_end_xyz: list[float] | None = None
        self._pinch_frozen = False
        self._frozen = False
        self._visible = False
        self._frames_processed = 0
        self._servo_ticks = 0
        self._speed_level = "low"
        self._speed_scale = 0.25
        self._gripper_speed_level = "medium"
        self._gripper_max_rate_deg_s = 300.0
        self._depth_guard: Any = None
        self._vision_fps = 0.0
        self._last_vision_sample = 0.
        self._servo_hz = 0.0
        self._det_avg_ms = 0.0
        self._shield_flags = "ok"
        self._obs_age_ms_avg = 0.0
        self._detector_ready_evt = threading.Event()
        self._vis_lock = threading.Lock()
        self._vis_overlay: dict[str, Any] | None = None
        self._last_vis_q_virtual: list[float] | None = None

        # Dedicated isolated subprocess state (zero-compromise native camera + 60fps OpenCV window)
        self._dedicated_window: bool = False
        self._camera_resolution: str = ""
        self._exposure_mode: str = ""
        self._worker_color_fps: float = 0.0
        self._worker_depth_fps: float = 0.0
        self._worker_gripper_deg: float = 285.2
        self._worker_proc: subprocess.Popen[str] | None = None
        self._worker_mon_thread: threading.Thread | None = None
        self._worker_reaper_thread: threading.Thread | None = None
        self._worker_lease_id: str | None = None
        self._worker_cam_id: str | None = None
        self._worker_last_hb_seq: int = 0
        self._worker_stdin_lock = threading.Lock()
        self._worker_cmd_override: list[str] | None = None
        self._preview_shm: Any = None

    @property
    def dedicated_window_active(self) -> bool:
        with self._lock:
            return bool(self._active and self._dedicated_window)

    def set_before_start_hook(self, hook: Callable[[], None]) -> None:
        self._on_before_start = hook

    def refresh_profile_config(self) -> None:
        """Hot-sync updated HOME joints and gripper limits from active profile."""
        robot = self.profile.primary_robot()
        with self._lock:
            if self._backend is not None:
                self._backend.home_joints = np.asarray(
                    robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0],
                    dtype=np.float64,
                )
                self._backend.gripper_closed_deg = float(robot.end_effector.closed_deg)
                self._backend.gripper_open_deg = float(robot.end_effector.open_deg)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _resolve_camera(self, preferred: str, *, virtual_preview: bool = False) -> str | None:
        pref = preferred.strip()
        is_real = getattr(self.bridge, "backend_name", "") == "real"
        sensors = getattr(self.bridge, "sensor_daemon", None)
        if pref and sensors is not None:
            wait_end = time.monotonic() + 2.5
            while time.monotonic() < wait_end:
                switching = bool(hasattr(sensors, "camera_switching") and sensors.camera_switching(pref))
                warming = pref in getattr(sensors, "camera_warming", ())
                if not switching and not warming:
                    break
                time.sleep(0.05)
        cands: list[str] = []
        if is_real and not virtual_preview:
            for cid in (pref, "wrist_rgbd"):
                if cid and cid not in cands:
                    cands.append(cid)
        else:
            for cid in (pref, "wrist_rgbd", "front_rgb", "side_rgb"):
                if cid and cid not in cands:
                    cands.append(cid)
        deadline = time.monotonic() + 0.60
        while True:
            for cid in cands:
                if self.bridge.read_camera(cid) is not None:
                    return cid
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        return None

    def _clear_palm_overlay(self) -> None:
        try:
            remaining = [o for o in self.belief.detected_objects if o.label != "human_palm"]
            if len(remaining) != len(self.belief.detected_objects):
                self.belief.update_detections(remaining)
        except Exception:
            pass

    def _should_use_dedicated_worker(self, cam_id: str, virtual_preview: bool) -> Any:
        """Return matching CameraConfig when dedicated native-camera subprocess should be used."""
        if virtual_preview:
            return None
        if getattr(self.bridge, "mock_sensors", False):
            return None
        if os.environ.get("REBOT_PALM_DEDICATED_WORKER", "1") == "0":
            return None
        if not (
            hasattr(self.bridge, "release_camera_exclusive")
            and hasattr(self.bridge, "restore_camera_exclusive")
        ):
            return None
        cam_cfg = next((c for c in self.profile.cameras if c.cam_id == cam_id), None)
        if cam_cfg is None or cam_cfg.driver not in ("orbbec_gemini2", "orbbec_gemini305"):
            return None
        return cam_cfg

    def _close_preview_shm(self) -> None:
        with self._lock:
            shm = self._preview_shm
            self._preview_shm = None
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    def read_dedicated_preview_jpeg(self, last_seq: int = 0) -> tuple[int, bytes] | None:
        """Read latest annotated JPEG frame from the dedicated palm worker's SHM preview channel."""
        with self._lock:
            shm = self._preview_shm
        if shm is None:
            return None
        try:
            return shm.read_jpeg(last_seq=last_seq)
        except Exception:
            return None

    def _send_worker_cmd(self, payload: dict[str, Any]) -> bool:
        with self._lock:
            proc = self._worker_proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._worker_stdin_lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                return True
            except Exception:
                return False

    def _terminate_and_restore_worker(
        self,
        proc: subprocess.Popen[str] | None,
        mon_thread: threading.Thread | None,
        cam_id: str | None,
        *,
        wait_timeout_s: float = 2.5,
    ) -> None:
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.wait(timeout=max(0.2, float(wait_timeout_s)))
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        if mon_thread is not None and mon_thread.is_alive() and threading.current_thread() is not mon_thread:
            mon_thread.join(timeout=1.5)
        if cam_id and hasattr(self.bridge, "restore_camera_exclusive"):
            try:
                self.bridge.restore_camera_exclusive(cam_id)
            except Exception as exc:
                log_hub_event("palm_v14", "camera_restore_error", level="WARNING", summary=f"Failed to restore {cam_id}: {exc}")

    def _start_dedicated_worker(
        self,
        *,
        cam_cfg: Any,
        resolved_cam: str,
        T_tcp_cam: np.ndarray,
        backend: _HubV14RobotBackend,
        distance_m: float,
        enable_gripper: bool,
        start_following: bool,
        moved_home: bool,
        session_stop: threading.Event,
    ) -> dict[str, Any]:
        # Wait for any prior reaper thread to finish restoring the camera USB handle
        with self._lock:
            prior_reaper = self._worker_reaper_thread
        if prior_reaper is not None and prior_reaper.is_alive() and threading.current_thread() is not prior_reaper:
            prior_reaper.join(timeout=4.0)

        try:
            released_cfg = self.bridge.release_camera_exclusive(resolved_cam, timeout_s=3.0)
        except Exception as exc:
            summary = f"无法独占释放相机 {resolved_cam}：{exc}"
            log_hub_event("palm_v14", "exclusive_release_failed", level="WARNING", summary=summary)
            return {"ok": False, "error": "camera_release_failed", "summary": summary, "state": self.status_dict()}

        use_cfg = released_cfg if released_cfg is not None else cam_cfg
        cmd = list(self._worker_cmd_override) if self._worker_cmd_override else [sys.executable, "-m", "rebot_teleop_plugins.palm_worker"]
        env = os.environ.copy()
        robot = self.profile.primary_robot()
        profile_path = getattr(self.bridge, "profile_path", None)
        shm_prefix = str(getattr(self.bridge, "shm_prefix", "rebot_shm"))
        self._close_preview_shm()
        preview_shm_name = ""
        try:
            from rebot_contracts import ShmJpegPreviewChannel

            p_shm = ShmJpegPreviewChannel(name=f"{shm_prefix}_palm_preview", create=True)
            with self._lock:
                self._preview_shm = p_shm
            preview_shm_name = p_shm.name
        except Exception:
            preview_shm_name = ""
        startup = {
            "profile_path": str(profile_path) if profile_path else "",
            "robot_id": self.bridge.robot_id,
            "shm_prefix": shm_prefix,
            "preview_shm_name": preview_shm_name,
            "open_cv_window": False,
            "backend_name": getattr(self.bridge, "backend_name", "real"),
            "cam_cfg": {
                "cam_id": use_cfg.cam_id,
                "driver": use_cfg.driver,
                "serial": use_cfg.serial,
                "width": int(use_cfg.width),
                "height": int(use_cfg.height),
                "fps": int(use_cfg.fps),
            },
            "fps": 60,
            "color_exposure_ms": 6.0,
            "T_tcp_camera": np.asarray(T_tcp_cam, dtype=np.float64).reshape(4, 4).tolist(),
            "distance_m": float(distance_m),
            "enable_gripper": bool(enable_gripper),
            "start_following": bool(start_following),
            "speed_level": self._speed_level,
            "gripper_speed_level": self._gripper_speed_level,
            "gripper_max_rate_deg_s": float(self._gripper_max_rate_deg_s),
            "home_joints": [float(x) for x in backend.home_joints[:6]],
            "force_tier": backend.force_tier,
            "gripper_closed_deg": float(backend.gripper_closed_deg),
            "gripper_open_deg": float(backend.gripper_open_deg),
            "urdf_path": str(robot.assets.urdf or ""),
            "joint_offset_rad": [float(x) for x in (robot.joint_offset_rad or [0.0] * 6)],
            "tcp_frame": backend.tcp_frame,
            "headless": False,
        }

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
        except Exception as exc:
            self.bridge.restore_camera_exclusive(resolved_cam)
            summary = f"无法启动独立手掌追踪窗口进程：{exc}"
            log_hub_event("palm_v14", "worker_spawn_failed", level="ERROR", summary=summary)
            return {"ok": False, "error": "worker_spawn_failed", "summary": summary, "state": self.status_dict()}

        ready_evt = threading.Event()
        ready_info: dict[str, Any] = {}
        init_err: list[str] = []

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            for line in proc.stderr:
                msg = line.strip()
                if msg:
                    log_hub_event("palm_v14", "worker_stderr", level="WARNING", summary=msg[:240])

        threading.Thread(target=_drain_stderr, name="rebot-v14-worker-stderr", daemon=True).start()

        with self._lock:
            self._stop_evt = session_stop
            self._worker_proc = proc
            self._worker_cam_id = resolved_cam
            self._worker_lease_id = None
            self._worker_last_hb_seq = 0
            self._dedicated_window = True
            self._camera_resolution = ""
            self._exposure_mode = ""
            self._worker_color_fps = 0.0
            self._worker_depth_fps = 0.0
            self._worker_gripper_deg = float(backend.get_gripper_deg())
            self._backend = None
            self._pipeline = None
            self._detector = None
            self._mj_pub = None
            self._active = True
            self._following = bool(start_following)
            self._virtual_preview = False
            self._cam_id = resolved_cam
            self._enable_gripper = bool(enable_gripper)
            self._distance_m = float(distance_m)
            self._detector_backend = "initializing"
            self._last_error = ""
            self._frames_processed = 0
            self._servo_ticks = 0
            self._vision_fps = 0.0
            self._servo_hz = 0.0
            self._det_avg_ms = 0.0
            self._obs_age_ms_avg = 0.0
            self._shield_flags = "ok"
            self._visible = False
            self._frozen = False
            self._palm_world_xyz = None
            with self._vis_lock:
                self._vis_overlay = None

        def _monitor_loop() -> None:
            last_overlay_ts = 0.0
            overlay_cleared = True
            try:
                if proc.stdout is not None:
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except Exception:
                            continue
                        ev = str(msg.get("event") or "")
                        if ev == "ready":
                            ready_info.update(msg)
                            with self._lock:
                                self._detector_backend = str(msg.get("detector_backend") or "mediapipe")
                                self._camera_resolution = str(msg.get("camera_resolution") or "")
                                self._exposure_mode = str(msg.get("exposure_mode") or "")
                            ready_evt.set()
                        elif ev == "error":
                            err_s = str(msg.get("error") or "worker_error")
                            init_err.append(err_s)
                            with self._lock:
                                self._last_error = err_s
                            ready_evt.set()
                        elif ev == "following_changed":
                            val = bool(msg.get("following"))
                            with self._lock:
                                self._following = val
                            log_hub_event(
                                "palm_v14",
                                "resumed" if val else "paused",
                                level="INFO",
                                summary=("Resumed palm_follow_v14 tracking" if val else "Paused palm_follow_v14 tracking (HOLD)"),
                            )
                        elif ev == "perf_summary":
                            log_hub_event(
                                "palm_v14",
                                "perf_summary",
                                level="INFO",
                                summary=(
                                    f"v14 {msg.get('fsm_mode', 'IDLE')}: vis={msg.get('vision_fps', 0):.1f}fps, "
                                    f"servo={msg.get('servo_hz', 0):.1f}Hz, det={msg.get('det_avg_ms', 0):.1f}ms, "
                                    f"obs_age={msg.get('obs_age_ms_avg', 0):.1f}ms, "
                                    f"dq_peak={msg.get('joint_speed_peak', 0):.2f} rad/s, "
                                    f"track_err_max={msg.get('track_err_max_deg', 0):.2f} deg, "
                                    f"shield={msg.get('shield_flags', 'ok')}"
                                ),
                                data={k: v for k, v in msg.items() if k != "event"},
                            )
                        elif ev == "hard_wall_return_home":
                            log_hub_event("palm_v14", "hard_wall_return_home", level="WARNING", summary="v14 hard wall reached -> holding")
                            with self._lock:
                                self._following = False
                        elif ev == "telemetry":
                            with self._lock:
                                if not (self._stop_evt is session_stop):
                                    continue
                                self._following = bool(msg.get("following", self._following))
                                fsm_str = str(msg.get("fsm_mode") or "IDLE")
                                try:
                                    self._fsm_mode = FSMMode(fsm_str)
                                except Exception:
                                    pass
                                self._visible = bool(msg.get("visible", False))
                                self._frozen = bool(msg.get("frozen", False))
                                self._target_depth_m = float(msg.get("target_depth_m") or 0.0)
                                self._error_norm_m = float(msg.get("error_norm_m") or 0.0)
                                pw = msg.get("palm_world_xyz")
                                self._palm_world_xyz = list(pw) if isinstance(pw, list) and len(pw) == 3 else None
                                self._tcp_xyz = list(msg["tcp_xyz"]) if isinstance(msg.get("tcp_xyz"), list) else None
                                self._camera_ray_end_xyz = list(msg["camera_ray_end_xyz"]) if isinstance(msg.get("camera_ray_end_xyz"), list) else None
                                self._worker_gripper_deg = float(msg.get("gripper_deg", self._worker_gripper_deg))
                                self._pinch_frozen = bool(msg.get("pinch_frozen", False))
                                self._joint_speed = float(msg.get("joint_speed_max") or 0.0)
                                self._frames_processed = int(msg.get("frames_processed") or 0)
                                self._servo_ticks = int(msg.get("servo_ticks") or 0)
                                self._vision_fps = float(msg.get("vision_fps") or 0.0)
                                self._last_vision_sample = time.monotonic()
                                self._worker_color_fps = float(msg.get("color_fps") or 0.0)
                                self._worker_depth_fps = float(msg.get("depth_fps") or 0.0)
                                self._servo_hz = float(msg.get("servo_hz") or 0.0)
                                self._det_avg_ms = float(msg.get("det_avg_ms") or 0.0)
                                self._obs_age_ms_avg = float(msg.get("obs_age_ms_avg") or 0.0)
                                self._shield_flags = str(msg.get("shield_flags") or "ok")
                                if msg.get("last_error"):
                                    self._last_error = str(msg["last_error"])
                                hb_val = int(msg.get("hb_seq") or 0)
                                if hb_val > self._worker_last_hb_seq:
                                    self._worker_last_hb_seq = hb_val
                                lid = self._worker_lease_id
                                pw_copy = list(self._palm_world_xyz) if self._palm_world_xyz else None
                                is_vis = self._visible
                            if lid and hasattr(self.bridge, "leases"):
                                try:
                                    self.bridge.leases.heartbeat(lid)
                                except Exception:
                                    pass
                            now_t = time.monotonic()
                            if is_vis and pw_copy is not None:
                                if (now_t - last_overlay_ts) >= 0.10:
                                    last_overlay_ts = now_t
                                    overlay_cleared = False
                                    others = [o for o in self.belief.detected_objects if o.label != "human_palm"]
                                    palm_obj = DetectedObject(
                                        obj_id=99,
                                        label="human_palm",
                                        color_tag="palm",
                                        confidence=0.95,
                                        position_base_m=(pw_copy[0], pw_copy[1], pw_copy[2]),
                                        size_3d_m=(0.09, 0.09, 0.04),
                                        fragility_hint="L1_ultra_fragile",
                                        freshness_s=0.0,
                                    )
                                    self.belief.update_detections(others + [palm_obj])
                            elif not overlay_cleared:
                                self._clear_palm_overlay()
                                overlay_cleared = True
                        elif ev == "stopped":
                            hb_val = int(msg.get("hb_seq") or 0)
                            with self._lock:
                                if hb_val > self._worker_last_hb_seq:
                                    self._worker_last_hb_seq = hb_val
                                if msg.get("last_error"):
                                    self._last_error = str(msg["last_error"])
                                self._frames_processed = int(msg.get("frames_processed", self._frames_processed))
                                self._servo_ticks = int(msg.get("servo_ticks", self._servo_ticks))
                                self._vision_fps = float(msg.get("vision_fps", self._vision_fps))
                                self._servo_hz = float(msg.get("servo_hz", self._servo_hz))
                                self._det_avg_ms = float(msg.get("det_avg_ms", self._det_avg_ms))
            finally:
                ready_evt.set()
                with self._lock:
                    is_current = self._stop_evt is session_stop
                    lid = self._worker_lease_id if is_current else None
                    last_hb = self._worker_last_hb_seq
                    if is_current:
                        self._worker_lease_id = None
                        self._worker_proc = None
                        self._worker_mon_thread = None
                        self._worker_cam_id = None
                        self._active = False
                        self._following = False
                        self._dedicated_window = False
                        self._visible = False
                        self._frozen = False
                        self._fsm_mode = FSMMode.IDLE
                        self._palm_world_xyz = None
                if last_hb > 0 and hasattr(self.bridge, "bump_hb_seq"):
                    try:
                        self.bridge.bump_hb_seq(last_hb + 1)
                    except Exception:
                        pass
                if lid:
                    try:
                        self.bridge.release_motion_lease(lid)
                    except Exception:
                        pass
                if is_current:
                    self._clear_palm_overlay()
                    self._close_preview_shm()
                    try:
                        proc.wait(timeout=1.5)
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=0.8)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except Exception:
                                pass
                    try:
                        self.bridge.restore_camera_exclusive(resolved_cam)
                    except Exception as exc:
                        log_hub_event("palm_v14", "camera_restore_error", level="WARNING", summary=f"Failed to restore {resolved_cam}: {exc}")
                    log_hub_event(
                        "palm_v14",
                        "stopped",
                        level="INFO",
                        summary=(
                            f"Stopped dedicated palm_follow_v14 (frames={self._frames_processed}, "
                            f"servo_ticks={self._servo_ticks}, vis={self._vision_fps:.1f}fps, "
                            f"servo={self._servo_hz:.1f}Hz, det={self._det_avg_ms:.2f}ms, backend={self._detector_backend})"
                        ),
                        data={
                            "dedicated_window": True,
                            "frames_processed": self._frames_processed,
                            "servo_ticks": self._servo_ticks,
                            "vision_fps": round(self._vision_fps, 1),
                            "servo_hz": round(self._servo_hz, 1),
                            "det_avg_ms": round(self._det_avg_ms, 2),
                            "detector_backend": self._detector_backend,
                        },
                    )

        mon_thread = threading.Thread(target=_monitor_loop, name="rebot-v14-worker-mon", daemon=True)
        with self._lock:
            self._worker_mon_thread = mon_thread
        mon_thread.start()

        with self._worker_stdin_lock:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(startup, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception as exc:
                self._terminate_and_restore_worker(proc, mon_thread, resolved_cam, wait_timeout_s=0.5)
                return {"ok": False, "error": "worker_stdin_failed", "summary": f"发送启动参数失败：{exc}", "state": self.status_dict()}

        if not ready_evt.wait(timeout=10.0) or not ready_info or init_err:
            reason = init_err[0] if init_err else ("worker_start_timeout" if not ready_info else "worker_exited_early")
            self._send_worker_cmd({"cmd": "stop"})
            self._terminate_and_restore_worker(proc, mon_thread, resolved_cam, wait_timeout_s=1.5)
            with self._lock:
                self._active = False
                self._following = False
                self._dedicated_window = False
                self._worker_proc = None
                self._worker_mon_thread = None
                self._worker_cam_id = None
            summary = f"独立手掌追踪窗口启动失败：{reason}"
            log_hub_event("palm_v14", "start_failed", level="WARNING", summary=summary)
            return {"ok": False, "error": reason, "summary": summary, "state": self.status_dict()}

        # Acquire L0 VISUAL_SERVO lease ONLY AFTER camera warmup & MediaPipe ready!
        try:
            lease = self.bridge.acquire_motion_lease("palm_follow_v14", ControlMode.VISUAL_SERVO)
            hb_start = self.bridge.bump_hb_seq(100) if hasattr(self.bridge, "bump_hb_seq") else 100
        except Exception as exc:
            self._send_worker_cmd({"cmd": "stop"})
            self._terminate_and_restore_worker(proc, mon_thread, resolved_cam, wait_timeout_s=1.5)
            return {"ok": False, "error": "lease_acquire_failed", "summary": f"获取运动租约失败：{exc}", "state": self.status_dict()}

        with self._lock:
            self._worker_lease_id = lease.lease_id
            self._worker_last_hb_seq = hb_start

        if not self._send_worker_cmd({"cmd": "set_lease", "lease_id": lease.lease_id, "hb_seq": hb_start}):
            try:
                self.bridge.release_motion_lease(lease.lease_id)
            except Exception:
                pass
            self._terminate_and_restore_worker(proc, mon_thread, resolved_cam, wait_timeout_s=1.5)
            return {"ok": False, "error": "worker_lease_send_failed", "summary": "无法向独立窗口进程下发运动租约", "state": self.status_dict()}

        res_str = str(ready_info.get("camera_resolution") or "")
        exp_str = str(ready_info.get("exposure_mode") or "")
        follow_hint = (
            "已开启跟随。"
            if start_following
            else "机械臂已就位 HOME 并进入待命态，请在 ReBot Hub 独立手掌追踪窗口中按空格键 (Space) 开始追踪（再按 Space 暂停，Esc/关闭窗口安全退出并归还相机）。"
        )
        summary = (
            f"已在 ReBot Hub 内打开 palm_follow_v14 独立 60fps 手掌追踪窗口（{res_str}，曝光={exp_str}，"
            f"期望距离={distance_m:.2f}m，夹爪捏合={'ON' if enable_gripper else 'OFF'}）。{follow_hint}"
        )
        log_hub_event(
            "palm_v14",
            "started",
            level="INFO",
            summary=summary,
            data={
                "cam_id": resolved_cam,
                "dedicated_window": True,
                "camera_resolution": res_str,
                "exposure_mode": exp_str,
                "moved_home": moved_home,
                "following": start_following,
            },
        )
        return {"ok": True, "summary": summary, "moved_home": moved_home, "state": self.status_dict()}

    def start(
        self,
        *,
        cam_id: str = "wrist_rgbd",
        distance_m: float = 0.35,
        enable_gripper: bool = True,
        move_to_home: bool = True,
        force_tier: str | None = None,
        force_control_mode: str | None = None,
        virtual_preview: bool = False,
        udp_sync: bool = False,
        start_following: bool | None = None,
    ) -> dict[str, Any]:
        if self._on_before_start is not None:
            try:
                self._on_before_start()
            except Exception:
                pass
        self.stop()

        sf_gravity_stale = False
        if not virtual_preview and getattr(self.bridge, "backend_name", "") == "real":
            sf = self.bridge.get_safety_status()
            sf_gravity_stale = bool(getattr(sf, "gravity_stale", False))
            if sf.estop_latched or sf.m6_fault_latched:
                return {
                    "ok": False,
                    "error": "estop_or_m6_latched",
                    "summary": "无法启动 v14 手掌视觉追踪：急停或 M6 安全监督已锁存，请先解除急停。",
                    "state": self.status_dict(),
                }
            if not sf.motors_enabled:
                return {
                    "ok": False,
                    "error": "real_motors_disabled",
                    "summary": "无法启动 v14 实机手掌追踪：48V 电机未使能。请先点击「使能」，或选择「3D 孪生预演」模式。",
                    "state": self.status_dict(),
                }

        resolved_cam = self._resolve_camera(cam_id, virtual_preview=bool(virtual_preview))
        if resolved_cam is None:
            err = "no_camera_available"
            summary = "无法启动 v14 手掌追踪：未检测到可用相机画面（请检查 wrist_rgbd / USB 相机）。"
            log_hub_event("palm_v14", "start_failed", level="WARNING", summary=summary)
            return {"ok": False, "error": err, "summary": summary, "state": self.status_dict()}

        cfg = _load_v14_cfg_for_profile(self.profile)
        dist_clamped = float(np.clip(distance_m, 0.15, 0.58))
        cfg = validate_v14_config(
            replace(cfg, pbvs=replace(cfg.pbvs, distance=dist_clamped))
        )

        backend = _HubV14RobotBackend(
            self.bridge,
            self.profile,
            virtual_preview=bool(virtual_preview),
            max_joint_speed_cap=2.50,
        )

        if not virtual_preview and getattr(self.bridge, "backend_name", "") == "real":
            try:
                T_tcp_cam = _physical_wrist_transform(self.profile, resolved_cam, backend)
                frm = self.bridge.read_camera(resolved_cam, max_age_s=.15)
                if frm is None or frm[1] is None:
                    raise ValueError("腕部 RGB-D 相机尚无有效深度帧")
            except (ValueError, RuntimeError, KeyError) as exc:
                msg = str(exc)
                if sf_gravity_stale:
                    msg += "；此外当前装配重力补偿待复核（gravity_stale=True），请先完成受保护的重力验证后再执行实机手掌追踪"
                return dict(ok=False, error="wrist_camera_unverified", summary=msg, state=self.status_dict())
            if sf_gravity_stale:
                return dict(
                    ok=False,
                    error="gravity_unverified",
                    summary="当前装配重力补偿待复核（gravity_stale=True），L0 禁止启动实机手掌追踪；请先完成受保护的重力补偿验证（可先使用 3D 虚拟预演）。",
                    state=self.status_dict(),
                )
        else:
            T_tcp_cam = _load_t_tcp_camera(resolved_cam, backend.tcp_frame, dyn=backend._dyn)

        prefs = getattr(self, "force_preferences", dict)()
        from rebot_contracts.v13 import resolve_force
        backend.force_tier = resolve_force(dict(force_tier=force_tier,force_control_mode=force_control_mode),prefs)
        backend.gripper_max_rate_deg_s = self._gripper_max_rate_deg_s
        # In real/mujoco live mode, always move smoothly to HOME pose first unless already within 0.05 rad
        session_stop = threading.Event()
        with self._lock:
            self._stop_evt = session_stop
        moved_home = False
        if move_to_home and not virtual_preview:
            st_cur = self.bridge.read_joint_state()
            cur_err = (
                float(np.max(np.abs(np.asarray(st_cur.q_act_rad[:6], dtype=np.float64) - backend.home_joints)))
                if st_cur is not None
                else 999.0
            )
            if cur_err > 0.05:
                try:
                    backend.move_to_joints(backend.home_joints, speed_deg_s=30.0, wait=True, cancel_event=session_stop)
                    moved_home = True
                except Exception as exc:
                    return dict(ok=False, error="home_failed", summary=f"追踪预备位未到达，停止启动 {exc}",
                                state=self.status_dict())

        initial_following = bool(start_following) if start_following is not None else bool(virtual_preview)
        dedicated_cam_cfg = self._should_use_dedicated_worker(resolved_cam, bool(virtual_preview))
        if dedicated_cam_cfg is not None:
            return self._start_dedicated_worker(
                cam_cfg=dedicated_cam_cfg,
                resolved_cam=resolved_cam,
                T_tcp_cam=T_tcp_cam,
                backend=backend,
                distance_m=dist_clamped,
                enable_gripper=bool(enable_gripper),
                start_following=initial_following,
                moved_home=moved_home,
                session_stop=session_stop,
            )

        pipeline = ServoV14Pipeline(cfg=cfg, backend=backend, T_tcp_camera=T_tcp_cam)
        q_anchor = backend.sync_q_cmd_from_act()
        pipeline.lock_current_orientation(q_anchor)

        mj_pub = MuJoCoTwinPublisher(max_hz=100.0, enabled=bool(udp_sync)) if udp_sync else None

        with self._lock:
            closing_vt = self._closing_vision_thread
        if closing_vt is not None and closing_vt.is_alive() and threading.current_thread() is not closing_vt:
            closing_vt.join(timeout=2.5)

        sensors = getattr(self.bridge, "sensor_daemon", None)
        if hasattr(sensors, "use_palm_camera"):
            sensors.use_palm_camera(resolved_cam, session_stop)
        try:
            with self._lock:
                self._closing_vision_thread = None
                self._stop_evt = session_stop
                self._detector_ready_evt.clear()
                self._backend = backend
                self._speed_scale = self.SPEEDS[self._speed_level]
                self._pipeline = pipeline
                self._detector = None
                self._mj_pub = mj_pub
                self._active = True
                self._following = initial_following
                self._virtual_preview = bool(virtual_preview)
                self._cam_id = resolved_cam
                self._enable_gripper = bool(enable_gripper)
                self._distance_m = dist_clamped
                self._detector_backend = "initializing"
                self._last_error = ""
                self._frames_processed = 0
                self._servo_ticks = 0
                self._vision_fps = 0.0
                self._servo_hz = 0.0
                self._det_avg_ms = 0.0
                self._shield_flags = "ok"
                self._obs_age_ms_avg = 0.0
                self._visible = False
                self._frozen = False
                self._palm_world_xyz = None
                self._obs = Observation(seq=0, meas_time_s=0.0, host_time_s=0.0, visible=False, frozen=False, p_cam=None)
                with self._vis_lock:
                    self._vis_overlay = None
                    self._last_vis_q_virtual = None

                self._vision_thread = threading.Thread(
                    target=self._vision_loop,
                    args=(cfg, session_stop),
                    daemon=True,
                    name="rebot-v14-vision",
                )
                self._servo_thread = threading.Thread(
                    target=self._servo_loop,
                    args=(cfg, session_stop),
                    daemon=True,
                    name="rebot-v14-servo",
                )
                self._vision_thread.start()
                self._servo_thread.start()
        except Exception:
            session_stop.set()
            if mj_pub is not None:
                try:
                    mj_pub.close()
                except Exception:
                    pass
            raise

        # Wait briefly so GPU/CPU detector init inside vision thread populates status_dict()["detector_backend"]
        self._detector_ready_evt.wait(timeout=2.5)

        mode_str = "3D 数字孪生预演（不驱动实机电机）" if virtual_preview else f"{getattr(self.bridge, 'backend_name', 'sim')} 实时视觉伺服"
        follow_hint = (
            "已开启跟随。"
            if initial_following
            else "机械臂已就位 HOME 并进入待命态，请按空格键 (Space) 或点击「开始追踪」启动机械臂跟随（再按 Space 暂停）。"
        )
        summary = f"已启动 palm_follow_v14（{mode_str}，相机={resolved_cam}，期望距离={dist_clamped:.2f}m，夹爪捏合={'ON' if enable_gripper else 'OFF'}）。{follow_hint}"
        log_hub_event(
            "palm_v14",
            "started",
            level="INFO",
            summary=summary,
            data={"cam_id": resolved_cam, "virtual_preview": virtual_preview, "moved_home": moved_home, "following": initial_following},
        )
        return {"ok": True, "summary": summary, "moved_home": moved_home, "state": self.status_dict()}

    SPEEDS = {"low": .25, "medium": .50, "high": .75, "full": 1.0}
    GRIPPER_SPEEDS = PALM_SPEEDS

    def set_gripper_speed(self, level: str) -> dict[str, Any]:
        lvl = str(level or "").strip().lower()
        if lvl not in self.GRIPPER_SPEEDS:
            raise ValueError(f"未知夹爪速度档位: {level}（可选 slow/medium/fast）")
        rate = float(self.GRIPPER_SPEEDS[lvl])
        with self._lock:
            self._gripper_speed_level = lvl
            self._gripper_max_rate_deg_s = rate
            is_dedicated = self._active and self._dedicated_window
            be = self._backend
        if be is not None:
            be.gripper_max_rate_deg_s = rate
        if is_dedicated:
            self._send_worker_cmd({"cmd": "set_gripper_speed", "level": lvl, "rate_deg_s": rate})
        return {"ok": True, "gripper_speed_level": lvl, "gripper_max_rate_deg_s": rate, "state": self.status_dict()}

    def set_speed(self, level):
        if level not in self.SPEEDS:
            raise ValueError("未知追踪档位")
        with self._lock:
            self._speed_level = level
            if not self._active:
                self._speed_scale = self.SPEEDS[level]
            is_dedicated = self._active and self._dedicated_window
        if is_dedicated:
            self._send_worker_cmd({"cmd": "set_speed", "level": level})

    def set_enable_gripper(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._enable_gripper = bool(enabled)
            is_dedicated = self._active and self._dedicated_window
        if is_dedicated:
            self._send_worker_cmd({"cmd": "set_enable_gripper", "enable_gripper": bool(enabled)})
        return {"ok": True, "enable_gripper": bool(enabled), "state": self.status_dict()}

    def set_distance_m(self, distance_m: float) -> dict[str, Any]:
        clamped = float(np.clip(float(distance_m), 0.15, 0.58))
        with self._lock:
            self._distance_m = clamped
            is_dedicated = self._active and self._dedicated_window
            pipe = self._pipeline
            dg = self._depth_guard
        if pipe is not None:
            try:
                pipe.cfg = replace(pipe.cfg, pbvs=replace(pipe.cfg.pbvs, distance=clamped))
            except Exception:
                pass
        if dg is not None:
            try:
                dg.target_distance_m = clamped
            except Exception:
                pass
        if is_dedicated:
            self._send_worker_cmd({"cmd": "set_distance_m", "distance_m": clamped})
        return {"ok": True, "distance_m": clamped, "state": self.status_dict()}

    def set_following(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            prev = self._following
            self._following = bool(enabled)
            is_dedicated = self._active and self._dedicated_window
            if not is_dedicated and self._backend is not None:
                if self._following:
                    q_now = self._backend.sync_q_cmd_from_act()
                    if self._pipeline is not None:
                        self._pipeline.reset(keep_pose_history=True)
                        self._pipeline.lock_current_orientation(q_now)
                else:
                    self._backend.hold()
        if is_dedicated:
            self._send_worker_cmd({"cmd": "set_following", "following": bool(enabled)})
        if prev != self._following:
            log_hub_event(
                "palm_v14",
                "resumed" if self._following else "paused",
                level="INFO",
                summary=(
                    "Resumed palm_follow_v14 tracking"
                    if self._following
                    else "Paused palm_follow_v14 tracking (HOLD)"
                ),
            )
        return {"ok": True, "following": self._following, "state": self.status_dict()}

    def on_estop(self, *, reason: str = "estop_fast") -> dict[str, Any]:
        """Non-blocking instant E-Stop/Safe-Home/Stop disarm: cuts servo lease in <5 ms without waiting on GPU teardown."""
        with self._lock:
            was_active = self._active
            self._stop_evt.set()
            self._following = False
            self._active = False
            self._visible = False
            self._frozen = False
            self._fsm_mode = FSMMode.IDLE
            self._palm_world_xyz = None
            with self._vis_lock:
                self._vis_overlay = None
            is_dedicated = self._dedicated_window
            w_proc = self._worker_proc
            w_mon = self._worker_mon_thread
            w_lease = self._worker_lease_id
            w_cam = self._worker_cam_id
            w_hb = self._worker_last_hb_seq
            self._dedicated_window = False
            self._worker_proc = None
            self._worker_mon_thread = None
            self._worker_lease_id = None
            self._worker_cam_id = None
            vt = self._vision_thread
            st = self._servo_thread
            backend = self._backend
            mj_pub = self._mj_pub
            self._vision_thread = None
            self._servo_thread = None
            self._backend = None
            self._pipeline = None
            self._mj_pub = None
            if vt is not None and vt.is_alive():
                self._closing_vision_thread = vt
        if w_hb > 0 and hasattr(self.bridge, "bump_hb_seq"):
            try:
                self.bridge.bump_hb_seq(w_hb + 1)
            except Exception:
                pass
        if w_lease:
            try:
                self.bridge.release_motion_lease(w_lease)
            except Exception:
                pass
        if w_proc is not None or is_dedicated:
            if w_proc is not None and w_proc.stdin is not None and w_proc.poll() is None:
                cmd_name = "estop" if "estop" in reason else "stop"
                line = json.dumps({"cmd": cmd_name}, ensure_ascii=False) + "\n"
                with self._worker_stdin_lock:
                    try:
                        w_proc.stdin.write(line)
                        w_proc.stdin.flush()
                    except Exception:
                        pass
            reaper = threading.Thread(
                target=self._terminate_and_restore_worker,
                args=(w_proc, w_mon, w_cam),
                kwargs={"wait_timeout_s": 2.5},
                name="rebot-v14-worker-reaper",
                daemon=True,
            )
            with self._lock:
                self._worker_reaper_thread = reaper
            reaper.start()
        cur = threading.current_thread()
        if st is not None and st.is_alive() and cur is not st:
            st.join(timeout=0.15)
        if backend is not None:
            try:
                backend.release_lease()
            except Exception:
                pass
        if mj_pub is not None:
            try:
                mj_pub.close()
            except Exception:
                pass
        self._clear_palm_overlay()
        self._close_preview_shm()
        if was_active:
            log_hub_event(
                "palm_v14",
                "stopped",
                level="INFO",
                summary=(
                    f"Stopped palm_follow_v14 ({reason}, frames={self._frames_processed}, "
                    f"servo_ticks={self._servo_ticks}, backend={self._detector_backend})"
                ),
                data={
                    "reason": reason,
                    "dedicated_window": is_dedicated,
                    "frames_processed": self._frames_processed,
                    "servo_ticks": self._servo_ticks,
                    "vision_fps": round(self._vision_fps, 1),
                    "servo_hz": round(self._servo_hz, 1),
                    "det_avg_ms": round(self._det_avg_ms, 2),
                    "detector_backend": self._detector_backend,
                },
            )
        return {"ok": True, "state": self.status_dict()}

    def stop(self, *, wait_vision: bool = True) -> dict[str, Any]:
        if not wait_vision:
            return self.on_estop(reason="stop_fast")
        with self._lock:
            was_active = self._active
            self._stop_evt.set()
            vt = self._vision_thread or self._closing_vision_thread
            st = self._servo_thread
            is_dedicated = self._dedicated_window
            w_proc = self._worker_proc
            w_mon = self._worker_mon_thread
            w_lease = self._worker_lease_id
            w_cam = self._worker_cam_id
            w_hb = self._worker_last_hb_seq
            prior_reaper = self._worker_reaper_thread
            self._dedicated_window = False
            self._worker_proc = None
            self._worker_mon_thread = None
            self._worker_lease_id = None
            self._worker_cam_id = None
            self._following = False
        if w_hb > 0 and hasattr(self.bridge, "bump_hb_seq"):
            try:
                self.bridge.bump_hb_seq(w_hb + 1)
            except Exception:
                pass
        if w_lease:
            try:
                self.bridge.release_motion_lease(w_lease)
            except Exception:
                pass
        if w_proc is not None or is_dedicated:
            if w_proc is not None and w_proc.stdin is not None and w_proc.poll() is None:
                with self._worker_stdin_lock:
                    try:
                        w_proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                        w_proc.stdin.flush()
                    except Exception:
                        pass
            self._terminate_and_restore_worker(w_proc, w_mon, w_cam, wait_timeout_s=3.0)
        elif prior_reaper is not None and prior_reaper.is_alive() and threading.current_thread() is not prior_reaper:
            prior_reaper.join(timeout=4.0)
        cur = threading.current_thread()
        if vt is not None and vt.is_alive() and cur is not vt:
            vt.join(timeout=2.0)
        if st is not None and st.is_alive() and cur is not st:
            st.join(timeout=1.5)
        with self._lock:
            self._closing_vision_thread = None

        with self._lock:
            if self._backend is not None:
                try:
                    self._backend.stop()
                except Exception:
                    pass
                self._backend = None
            self._detector = None
            if self._mj_pub is not None:
                self._mj_pub.close()
                self._mj_pub = None
            self._pipeline = None
            self._vision_thread = None
            self._servo_thread = None
            self._active = False
            self._visible = False
            self._frozen = False
            self._fsm_mode = FSMMode.IDLE
            self._palm_world_xyz = None
            with self._vis_lock:
                self._vis_overlay = None
        self._clear_palm_overlay()
        self._close_preview_shm()
        if was_active:
            log_hub_event(
                "palm_v14",
                "stopped",
                level="INFO",
                summary=(
                    f"Stopped palm_follow_v14 (frames={self._frames_processed}, servo_ticks={self._servo_ticks}, "
                    f"vision_fps={self._vision_fps:.1f}, servo_hz={self._servo_hz:.1f}, det_ms={self._det_avg_ms:.2f}, "
                    f"backend={self._detector_backend})"
                ),
                data={
                    "frames_processed": self._frames_processed,
                    "servo_ticks": self._servo_ticks,
                    "vision_fps": round(self._vision_fps, 1),
                    "servo_hz": round(self._servo_hz, 1),
                    "det_avg_ms": round(self._det_avg_ms, 2),
                    "detector_backend": self._detector_backend,
                },
            )
        return {"ok": True, "state": self.status_dict()}

    def _vision_loop(self, cfg: V14Config, stop_evt: threading.Event | None = None) -> None:
        stop_evt = stop_evt or self._stop_evt
        # Instantiate and tear down PalmDetector on this exact worker thread so EGL/Vulkan GPU contexts stay thread-local
        detector: PalmDetector | None = None
        try:
            detector = PalmDetector(
                backend=cfg.camera.detector_backend,
                roi_enable=cfg.camera.roi_crop_enable,
                roi_scale=cfg.camera.roi_crop_scale,
            )
            self._detector = detector
            self._detector_backend = f"mediapipe_{detector.backend}"
        except Exception as exc:
            detector = None
            self._detector = None
            self._detector_backend = "unavailable"
            log_hub_event("palm_v14", "detector_init_failed", level="WARNING", summary=f"PalmDetector init failed: {exc}")
        finally:
            self._detector_ready_evt.set()

        backend = self._backend
        lk_bridge = LKPalmBridge(
            enable=cfg.camera.hybrid_track_enable,
            max_frames=cfg.camera.hybrid_max_frames,
            box_half=cfg.camera.hybrid_box_half,
            max_step_px=cfg.camera.hybrid_max_step_px,
        )
        tracker = PalmTracker()
        depth_guard = DepthProtectionChain(cfg.depth, target_distance_m=cfg.pbvs.distance)
        self._depth_guard = depth_guard
        ts_cal = CameraTimestampCalibrator(max_transport_s=cfg.camera.hw_max_transport_s)
        ee_cfg = self.profile.primary_robot().end_effector
        pinch_active = False
        gripper_mapper = PinchGripperMapper(closed_deg=ee_cfg.closed_deg, open_deg=ee_cfg.open_deg)
        gripper_mapper.max_rate_deg_s = float(self._gripper_max_rate_deg_s)
        if backend is not None:
            backend.gripper_max_rate_deg_s = float(self._gripper_max_rate_deg_s)
            gripper_mapper.seed(backend.get_gripper_deg())

        seq = 0
        lost_streak = 0
        last_valid_pcam: np.ndarray | None = None
        reacq_confirm = 0
        last_cam_seq = -1
        prev_following = bool(self._following)
        vis_fps_t0 = time.monotonic()
        vis_fps_frames = 0
        det_ms_sum = 0.0
        dt_vis = 1.0 / max(30.0, float(cfg.camera.fps))
        peek_fn = getattr(self.bridge, "read_camera_meta", None)
        wait_fn = getattr(self.bridge, "wait_for_camera_frame", None)
        try:
            while not stop_evt.is_set():
                t0 = time.perf_counter()
                if detector is None:
                    stop_evt.wait(timeout=0.05)
                    continue

                if callable(wait_fn) and last_cam_seq >= 0:
                    w_seq = wait_fn(self._cam_id, last_cam_seq, timeout_s=0.015)
                    if w_seq > 0 and w_seq == last_cam_seq:
                        continue
                elif callable(peek_fn):
                    meta_peek = peek_fn(self._cam_id)
                    peek_seq = int(getattr(meta_peek, "seq", 0) or 0) if meta_peek is not None else 0
                    if peek_seq > 0 and peek_seq == last_cam_seq:
                        stop_evt.wait(timeout=0.001)
                        continue

                frm = self.bridge.read_camera(self._cam_id)
                if frm is None:
                    stop_evt.wait(timeout=0.004)
                    continue
                rgb, depth_m, meta = frm
                frm_seq = int(getattr(meta, "seq", 0) or 0)
                if frm_seq > 0 and frm_seq == last_cam_seq:
                    stop_evt.wait(timeout=0.001)
                    continue
                if frm_seq > 0:
                    last_cam_seq = frm_seq

                host_ns = time.monotonic_ns()
                host_t = host_ns * 1e-9
                cap_ns = int(getattr(meta, "monotonic_ns", 0) or 0)
                if cap_ns > 0:
                    age_ns = host_ns - cap_ns
                    if not (-2_000_000 <= age_ns <= 150_000_000):
                        continue
                    cap_t = cap_ns * 1e-9
                else:
                    cap_t = host_t
                meas_t = max(host_t - 0.05, min(host_t, cap_t))
                hw_used = False

                t_det0 = time.perf_counter()
                u_det, v_det, landmarks = detector.detect_rgb(rgb)
                det_ms = (time.perf_counter() - t_det0) * 1000.0
                proc_s = max(0.0, time.perf_counter() - t_det0)
                self._frames_processed += 1
                vis_fps_frames += 1
                det_ms_sum += det_ms
                now_fps_t = time.monotonic()
                if (now_fps_t - vis_fps_t0) >= 1.0:
                    el_vis = max(1e-3, now_fps_t - vis_fps_t0)
                    self._vision_fps = vis_fps_frames / el_vis
                    self._last_vision_sample = time.monotonic()
                    self._det_avg_ms = det_ms_sum / max(1, vis_fps_frames)
                    vis_fps_t0 = now_fps_t
                    vis_fps_frames = 0
                    det_ms_sum = 0.0

                det_uv = (u_det, v_det) if u_det is not None else None
                out_u, out_v, src = lk_bridge.update_rgb(rgb, det_uv)
                track = tracker.update((out_u, out_v) if out_u is not None else None)

                cur_following = bool(self._following)
                if cur_following and not prev_following and backend is not None:
                    gripper_mapper.seed(backend.get_gripper_deg())
                prev_following = cur_following

                pinch_p1 = None
                pinch_p2 = None
                pinch_px_val = None
                pinch_ratio_val = None
                pinch_live = bool(backend is not None and self._enable_gripper and cur_following and landmarks is not None and src == "det")
                if backend is not None and (pinch_live != pinch_active or (pinch_live and not gripper_mapper.frozen_by_motion and self._joint_speed > gripper_mapper.move_speed_threshold)):
                    actual = backend.get_gripper_deg()
                    backend.set_gripper_deg(actual)
                    gripper_mapper.seed(actual)
                pinch_active = pinch_live
                if landmarks is not None:
                    pinch_ratio_val, pinch_px_val, pinch_p1, pinch_p2 = pinch_ratio_and_px(landmarks, rgb.shape)
                    gripper_mapper.max_rate_deg_s = float(self._gripper_max_rate_deg_s)
                    if self._enable_gripper and cur_following and backend is not None and src == "det":
                        was_frozen = bool(gripper_mapper.frozen_by_motion)
                        if was_frozen and self._joint_speed <= gripper_mapper.move_speed_threshold:
                            gripper_mapper.seed(backend.get_gripper_deg())
                        g_deg = gripper_mapper.update(
                            pinch_px_val,
                            host_t,
                            self._joint_speed,
                            pinch_ratio=pinch_ratio_val,
                        )
                        self._pinch_frozen = gripper_mapper.frozen_by_motion
                        if g_deg is not None:
                            backend.set_gripper_deg(g_deg)
                lm_norm = [(float(lm.x), float(lm.y)) for lm in landmarks] if landmarks is not None else None

                p_cam_vis: tuple[float, float, float] | None = None
                if track is not None and track["lost"] == 0:
                    lost_streak = 0
                    u_i, v_i = int(round(track["u"])), int(round(track["v"]))
                    if depth_m is not None:
                        d_scale = 1.0 if np.issubdtype(depth_m.dtype, np.floating) else 0.001
                        raw_z = depth_guard.extract_raw_depth(depth_m, u_i, v_i, d_scale)
                    elif not self._virtual_preview and getattr(self.bridge, "backend_name", "") == "real":
                        raw_z = 0.0  # use the depth-loss/freeze path, never synthesize a measured distance
                    else:
                        # Monocular fallback if camera has no depth channel
                        raw_z = self._distance_m
                    d_res = depth_guard.update(raw_z, host_t)
                    if d_res.valid:
                        p_cam = np.asarray(
                            pixel_to_3d(float(track["u"]), float(track["v"]), d_res.z_m, meta.fx, meta.fy, meta.cx, meta.cy),
                            dtype=np.float64,
                        )
                        if last_valid_pcam is not None and float(np.linalg.norm(p_cam - last_valid_pcam)) > 0.22 and lost_streak >= 3:
                            reacq_confirm += 1
                            if reacq_confirm < 3:
                                obs_new = Observation(
                                    seq=seq, meas_time_s=meas_t, host_time_s=host_t,
                                    visible=False, frozen=False, p_cam=None,
                                    processing_s=proc_s, hw_time_used=hw_used,
                                )
                                self._frozen = False
                                d_res = None
                            else:
                                reacq_confirm = 0
                                last_valid_pcam = p_cam.copy()
                        else:
                            reacq_confirm = 0
                            last_valid_pcam = p_cam.copy()
                    if d_res is not None and d_res.valid:
                        p_cam_vis = (float(p_cam[0]), float(p_cam[1]), float(p_cam[2]))
                        seq += 1
                        obs_new = Observation(
                            seq=seq,
                            meas_time_s=meas_t,
                            host_time_s=host_t,
                            visible=True,
                            frozen=d_res.frozen,
                            p_cam=p_cam,
                            processing_s=proc_s,
                            hw_time_used=hw_used,
                        )
                        self._target_depth_m = float(d_res.z_m)
                        self._frozen = bool(d_res.frozen)
                    elif d_res is not None:
                        obs_new = Observation(
                            seq=seq,
                            meas_time_s=meas_t,
                            host_time_s=host_t,
                            visible=False,
                            frozen=False,
                            p_cam=None,
                            processing_s=proc_s,
                            hw_time_used=hw_used,
                        )
                        self._frozen = False
                else:
                    lost_streak += 1
                    if lost_streak >= 20:
                        depth_guard.reset()
                    obs_new = Observation(
                        seq=seq,
                        meas_time_s=meas_t,
                        host_time_s=host_t,
                        visible=False,
                        frozen=False,
                        p_cam=None,
                        processing_s=proc_s,
                        hw_time_used=hw_used,
                    )
                    self._frozen = False

                vis_payload = {
                    "active": True,
                    "cam_id": self._cam_id,
                    "ts_mono": time.monotonic(),
                    "img_w": int(rgb.shape[1]),
                    "img_h": int(rgb.shape[0]),
                    "desired_uv": (int(round(float(meta.cx))), int(round(float(meta.cy)))),
                    "landmarks_norm": lm_norm,
                    "palm_uv": (float(track["u"]), float(track["v"])) if track is not None else None,
                    "palm_lost": int(track["lost"]) if track is not None else 999,
                    "src": src,
                    "xyz_cam": p_cam_vis,
                    "pinch_pts": (pinch_p1, pinch_p2) if (pinch_p1 is not None and pinch_p2 is not None) else None,
                    "pinch_px": float(pinch_px_val) if pinch_px_val is not None else None,
                    "pinch_ratio": float(pinch_ratio_val) if pinch_ratio_val is not None else None,
                    "pinch_frozen": bool(self._pinch_frozen),
                    "fsm_mode": self._fsm_mode.value,
                    "following": bool(self._following),
                    "error_norm_m": float(self._error_norm_m),
                    "target_depth_m": float(self._target_depth_m),
                    "vision_fps": float(self._vision_fps),
                }
                with self._vis_lock:
                    self._vis_overlay = vis_payload

                with self._obs_lock:
                    self._obs = obs_new

                remain = 0 if frm_seq > 0 else dt_vis - (time.perf_counter() - t0)
                if remain > 0:
                    stop_evt.wait(timeout=remain)
        finally:
            stop_evt.set()
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
            self._detector = None

    def _servo_loop(self, cfg: V14Config, stop_evt: threading.Event | None = None) -> None:
        stop_evt = stop_evt or self._stop_evt
        dt_nom = cfg.ctrl_dt_s
        next_tick = time.perf_counter()
        last_t = time.monotonic()
        last_overlay_ts = 0.0
        overlay_cleared = True
        perf_t0 = last_t
        perf_ticks = 0
        perf_vis_ticks = 0
        perf_age_sum = 0.0
        perf_track_err_max = 0.0
        perf_dq_max = 0.0

        try:
            while not stop_evt.is_set():
                t0 = time.monotonic()
                dt = max(1e-4, min(0.05, t0 - last_t))
                last_t = t0

                backend = self._backend
                pipeline = self._pipeline
                if backend is None or pipeline is None:
                    break

                st_js = self.bridge.read_joint_state() if not self._virtual_preview else None
                if not self._virtual_preview:
                    if st_js is not None:
                        if st_js.estop_latched or st_js.m6_fault_latched:
                            self._last_error = "estop_or_m6_latched"
                            break
                        if getattr(self.bridge, "backend_name", "") == "real" and not st_js.motors_enabled:
                            self._last_error = "real_motors_disabled"
                            break
                    else:
                        sf = self.bridge.get_safety_status()
                        if sf.estop_latched or sf.m6_fault_latched:
                            self._last_error = "estop_or_m6_latched"
                            break
                        if getattr(self.bridge, "backend_name", "") == "real" and not sf.motors_enabled:
                            self._last_error = "real_motors_disabled"
                            break

                with self._obs_lock:
                    obs = self._obs

                robot_state = backend.get_state(t0, joint_state=st_js)
                following = self._following
                target_scale = self.SPEEDS[self._speed_level]
                self._speed_scale += float(np.clip(target_scale - self._speed_scale, -2 * dt, 2 * dt))
                pipeline.shield.tracking_scale = self._speed_scale
                backend.max_joint_speed_cap = 2.50 * self._speed_scale
                shielded, telem = pipeline.step(
                    obs=obs,
                    robot_state=robot_state,
                    dt_s=dt,
                    following_enabled=following,
                    apply_to_backend=True,
                )
                self._servo_ticks += 1
                self._joint_speed = float(telem.joint_speed_max)
                self._fsm_mode = telem.mode
                self._error_norm_m = float(telem.error_norm_m)
                self._visible = bool(telem.visible)
                self._shield_flags = str(telem.shield_flags or "ok")

                perf_ticks += 1
                if telem.visible:
                    perf_vis_ticks += 1
                perf_age_sum += float(telem.obs_age_ms)
                perf_track_err_max = max(perf_track_err_max, float(telem.tracking_err_max_deg))
                perf_dq_max = max(perf_dq_max, float(telem.joint_speed_max))
                if (t0 - perf_t0) >= 5.0:
                    el = max(1e-3, t0 - perf_t0)
                    self._servo_hz = perf_ticks / el
                    self._obs_age_ms_avg = perf_age_sum / max(1, perf_ticks)
                    log_hub_event(
                        "palm_v14",
                        "perf_summary",
                        level="INFO",
                        summary=(
                            f"v14 {self._fsm_mode.value}: vis={self._vision_fps:.1f}fps, "
                            f"servo={self._servo_hz:.1f}Hz, det={self._det_avg_ms:.1f}ms, "
                            f"obs_age={self._obs_age_ms_avg:.1f}ms, dq_peak={perf_dq_max:.2f} rad/s, "
                            f"track_err_max={perf_track_err_max:.2f} deg, shield={self._shield_flags}"
                        ),
                        data={
                            "vision_fps": round(self._vision_fps, 1),
                            "servo_hz": round(self._servo_hz, 1),
                            "det_avg_ms": round(self._det_avg_ms, 2),
                            "detector_backend": self._detector_backend,
                            "fsm_mode": self._fsm_mode.value,
                            "visible_ratio": round(perf_vis_ticks / max(1, perf_ticks), 2),
                            "obs_age_ms_avg": round(self._obs_age_ms_avg, 1),
                            "joint_speed_peak": round(perf_dq_max, 3),
                            "track_err_max_deg": round(perf_track_err_max, 2),
                            "shield_flags": self._shield_flags,
                        },
                    )
                    perf_t0 = t0
                    perf_ticks = 0
                    perf_vis_ticks = 0
                    perf_age_sum = 0.0
                    perf_track_err_max = 0.0
                    perf_dq_max = 0.0
                elif perf_ticks >= 25 and self._servo_hz <= 0.0:
                    self._servo_hz = perf_ticks / max(1e-3, t0 - perf_t0)

                est = pipeline._last_estimate
                if est is not None:
                    cam_p = est.cam_pos_act
                    cam_r = est.cam_rot_act
                    tcp_p = cam_p - (cam_r @ pipeline.estimator.R_tcp_cam.T) @ pipeline.estimator.t_tcp_cam
                else:
                    tcp_p, tcp_r = backend.fk_only(telem.q_act)
                    cam_r = tcp_r @ pipeline.estimator.R_tcp_cam
                    cam_p = tcp_p + tcp_r @ pipeline.estimator.t_tcp_cam
                ray_end = cam_p + cam_r[:, 2] * self._distance_m
                self._tcp_xyz = [round(float(x), 4) for x in tcp_p]
                self._camera_ray_end_xyz = [round(float(x), 4) for x in ray_end]

                if telem.visible and telem.kf_valid:
                    pw = [round(float(x), 4) for x in telem.p_world_est]
                    self._palm_world_xyz = pw
                    if (t0 - last_overlay_ts) >= 0.10:
                        last_overlay_ts = t0
                        overlay_cleared = False
                        others = [o for o in self.belief.detected_objects if o.label != "human_palm"]
                        palm_obj = DetectedObject(
                            obj_id=99,
                            label="human_palm",
                            color_tag="palm",
                            confidence=0.95,
                            position_base_m=(pw[0], pw[1], pw[2]),
                            size_3d_m=(0.09, 0.09, 0.04),
                            fragility_hint="L1_ultra_fragile",
                            freshness_s=0.0,
                        )
                        self.belief.update_detections(others + [palm_obj])
                else:
                    self._palm_world_xyz = None
                    if not overlay_cleared:
                        self._clear_palm_overlay()
                        overlay_cleared = True

                if shielded.trigger_return_home and not self._virtual_preview:
                    log_hub_event("palm_v14", "hard_wall_return_home", level="WARNING", summary="v14 hard wall reached -> moving slowly HOME")
                    self._following = False
                    backend.hold()
                    backend.release_lease()
                    backend.move_to_joints(backend.home_joints, speed_deg_s=15.0, wait=True, cancel_event=stop_evt)
                    pipeline.reset(keep_pose_history=False)
                    pipeline.lock_current_orientation(backend.home_joints)
                    next_tick = time.perf_counter()

                if self._mj_pub is not None:
                    self._mj_pub.publish(
                        q_act=telem.q_act,
                        q_cmd=telem.q_cmd,
                        dq_act=telem.dq_act,
                        tau_act=telem.tau_act,
                        gripper_deg=backend.get_gripper_deg(),
                        p_world=telem.p_world_est if (telem.visible and telem.kf_valid) else None,
                        p_cam=obs.p_cam if obs.visible else None,
                        visible=telem.visible,
                        following=following,
                        mode=telem.mode.value,
                        err_norm_m=telem.error_norm_m,
                        track_err_deg=telem.tracking_err_max_deg,
                        tmos_max=robot_state.t_mos_max_c,
                        m6_fault=robot_state.supervisor_latched,
                        source="sim" if self._virtual_preview else "hw",
                    )

                next_tick += dt_nom
                remain = next_tick - time.perf_counter()
                if remain > 0:
                    stop_evt.wait(timeout=remain)
                else:
                    next_tick = time.perf_counter()
        except Exception as exc:
            self._last_error = str(exc)
            log_hub_event("palm_v14", "servo_crashed", level="ERROR", summary=f"palm_follow_v14 crashed: {exc}", exc=exc)
        finally:
            stop_evt.set()
            with self._lock:
                is_current = self._stop_evt is stop_evt
                if is_current:
                    if self._backend is not None:
                        self._backend.release_lease()
                    if self._mj_pub is not None:
                        try:
                            self._mj_pub.close()
                        except Exception:
                            pass
                        self._mj_pub = None
                    self._active = False
                    self._following = False
                    self._visible = False
                    self._palm_world_xyz = None
            if is_current:
                self._clear_palm_overlay()
                with self._vis_lock:
                    self._vis_overlay = None

    def get_vis_overlay(self, cam_id: str | None = None) -> dict[str, Any] | None:
        """Return latest lightweight 2D/3D hand landmark overlay for video stream rendering."""
        if not self._active or self._dedicated_window:
            return None
        with self._vis_lock:
            ov = self._vis_overlay
        if not ov:
            return None
        if cam_id is not None and ov.get("cam_id") != cam_id:
            return None
        if (time.monotonic() - float(ov.get("ts_mono", 0.0))) > 0.6:
            return None
        out = dict(ov)
        out["fsm_mode"] = self._fsm_mode.value
        out["following"] = bool(self._following)
        out["error_norm_m"] = float(self._error_norm_m)
        out["target_depth_m"] = float(self._target_depth_m)
        out["vision_fps"] = float(self._vision_fps)
        return out

    def fast_pose_dict(self) -> dict[str, Any] | None:
        """Minimal zero-allocation pose snapshot for high-rate /ws/twin_pose telemetry."""
        if not self._active:
            return None
        backend = self._backend
        q_virt = None
        grip_virt = None
        if self._virtual_preview and backend is not None:
            with backend._lock:
                q_virt = [round(float(x), 5) for x in backend._q_virtual]
                grip_virt = round(float(backend._gripper_deg), 2)
        return {
            "active": True,
            "following": bool(self._following),
            "virtual_preview": bool(self._virtual_preview),
            "visible": bool(self._visible),
            "fsm_mode": self._fsm_mode.value,
            "error_norm_m": round(float(self._error_norm_m), 4),
            "target_depth_m": round(float(self._target_depth_m), 4),
            "palm_world_xyz": list(self._palm_world_xyz) if self._palm_world_xyz else None,
            "tcp_xyz": list(self._tcp_xyz) if self._tcp_xyz else None,
            "camera_ray_end_xyz": list(self._camera_ray_end_xyz) if self._camera_ray_end_xyz else None,
            "q_virtual_rad": q_virt,
            "virtual_gripper_deg": grip_virt,
        }

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            backend = self._backend
            q_virt = (
                [round(float(x), 5) for x in backend._q_virtual]
                if (backend is not None and self._virtual_preview)
                else None
            )
            g_deg = (
                round(float(self._worker_gripper_deg), 2)
                if self._dedicated_window
                else (round(float(backend.get_gripper_deg()), 2) if backend is not None else 285.2)
            )
            if self._dedicated_window:
                rates = {
                    "color_fps": round(self._worker_color_fps, 1),
                    "depth_fps": round(self._worker_depth_fps, 1),
                    "palm_fast": True,
                    "camera_fallback": "",
                }
            else:
                sensors = getattr(self.bridge, "sensor_daemon", None)
                rates = dict(getattr(sensors, "capture_stats", {}).get(self._cam_id, {}))
                if time.monotonic() - rates.pop("sample_time", 0) > 2:
                    drv = getattr(sensors, "_cam_drivers", {}).get(self._cam_id)
                    rates = {
                        "color_fps": 0,
                        "depth_fps": 0,
                        "palm_fast": bool(getattr(drv, "palm_fast", False)) if drv is not None else False,
                        "camera_fallback": str(getattr(drv, "fallback_reason", "") or "") if drv is not None else "",
                    }
            mode_tag = "idle"
            if self._active:
                mode_tag = "virtual_preview" if self._virtual_preview else getattr(self.bridge, "backend_name", "sim")
            return {
                "active": self._active,
                "following": self._following,
                "virtual_preview": self._virtual_preview,
                "dedicated_window": self._dedicated_window,
                "camera_resolution": self._camera_resolution,
                "exposure_mode": self._exposure_mode,
                "mode_tag": mode_tag,
                **rates,
                "preview_fps": 0.0 if self._dedicated_window else (getattr(self.bridge, "palm_preview_fps", 0.) if time.monotonic() - getattr(self.bridge, "palm_preview_at", 0.) < 2 else 0.),
                "speed_level": self._speed_level,
                "speed_cap_rad_s": round(2.50 * self._speed_scale, 3),
                "gripper_speed_level": self._gripper_speed_level,
                "gripper_max_rate_deg_s": float(self._gripper_max_rate_deg_s),
                "fsm_mode": self._fsm_mode.value,
                "visible": self._visible,
                "frozen": self._frozen,
                "cam_id": self._cam_id,
                "enable_gripper": self._enable_gripper,
                "detector_backend": self._detector_backend,
                "distance_m": self._distance_m,
                "target_depth_m": round(self._target_depth_m, 4),
                "error_norm_m": round(self._error_norm_m, 4),
                "palm_world_xyz": list(self._palm_world_xyz) if self._palm_world_xyz else None,
                "tcp_xyz": list(self._tcp_xyz) if self._tcp_xyz else None,
                "camera_ray_end_xyz": list(self._camera_ray_end_xyz) if self._camera_ray_end_xyz else None,
                "gripper_deg": g_deg,
                "pinch_frozen": self._pinch_frozen,
                "joint_speed_max": round(self._joint_speed, 3),
                "q_virtual_rad": q_virt,
                "virtual_gripper_deg": g_deg if self._virtual_preview else None,
                "frames_processed": self._frames_processed,
                "servo_ticks": self._servo_ticks,
                "vision_fps": round(self._vision_fps, 1) if self._active and time.monotonic() - self._last_vision_sample < 2 else 0.,
                "servo_hz": round(self._servo_hz, 1) if self._active else 0.,
                "det_avg_ms": round(self._det_avg_ms, 2),
                "obs_age_ms_avg": round(self._obs_age_ms_avg, 1),
                "shield_flags": self._shield_flags,
                "last_error": self._last_error,
            }


_ACTIVE_PALM_V14_SERVICE: PalmFollowV14Service | None = None


def set_active_palm_v14_service(svc: PalmFollowV14Service | None) -> None:
    global _ACTIVE_PALM_V14_SERVICE
    _ACTIVE_PALM_V14_SERVICE = svc


def get_active_palm_v14_service() -> PalmFollowV14Service | None:
    return _ACTIVE_PALM_V14_SERVICE


def visual_servo_palm_follow_v14(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Plugin entrypoint for `visual_servo.palm_follow_v14` (start/stop/pause/resume)."""
    action = str(params.get("action", "start")).strip().lower()
    svc = _ACTIVE_PALM_V14_SERVICE
    if svc is None or getattr(svc, "bridge", None) is not ctx.bridge:
        svc = PalmFollowV14Service(ctx.bridge, ctx.belief, ctx.profile)
        set_active_palm_v14_service(svc)

    if action == "stop":
        res = svc.stop()
        return PluginResult(ok=True, summary="已停止 v14 手掌视觉追踪控制流。", data=res)
    if action == "pause":
        res = svc.set_following(False)
        return PluginResult(ok=True, summary="已暂停 v14 手掌跟随（保持相机与数字孪生画面）。", data=res)
    if action == "resume":
        res = svc.set_following(True)
        return PluginResult(ok=True, summary="已恢复 v14 手掌实时跟随。", data=res)

    virtual_preview = bool(params.get("virtual_preview", False)) or (ctx.execution_mode == ExecutionMode.REAL_DRY_RUN)
    res = svc.start(
        cam_id=str(params.get("cam_id", "wrist_rgbd")),
        distance_m=float(params.get("distance_m", 0.35)),
        enable_gripper=bool(params.get("enable_gripper", True)),
        move_to_home=bool(params.get("move_to_home", True)),
        force_control_mode=params.get("force_control_mode"), force_tier=params.get("force_tier"),
        virtual_preview=virtual_preview,
        udp_sync=bool(params.get("udp_sync", False)),
        start_following=params.get("start_following"),
    )
    return PluginResult(
        ok=bool(res.get("ok")),
        summary=str(res.get("summary", "")),
        data=res,
        error=str(res.get("error", "")),
    )


def register_palm_v14_plugins(registry: PluginRegistry) -> list[str]:
    manifest = PluginManifest(
        id="visual_servo.palm_follow_v14",
        version="0.1.0",
        domain="control",
        archetype=PluginArchetype.CONTROL_MODE,
        description="Run v14.0 4-layer MediaPipe+Depth+Kalman+WorldPBVS palm visual servoing with live 3D Digital Twin.",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=["action", "cam_id", "distance_m", "enable_gripper", "force_tier", "force_control_mode", "move_to_home", "virtual_preview", "udp_sync"],
        outputs=["active", "fsm_mode", "palm_world_xyz", "virtual_preview"],
        risk_tier=RiskTier.L2_REAL_MOTION,
        requires_lease=False,
    )
    registry.register(CallablePlugin(manifest, visual_servo_palm_follow_v14))
    return [manifest.id]
