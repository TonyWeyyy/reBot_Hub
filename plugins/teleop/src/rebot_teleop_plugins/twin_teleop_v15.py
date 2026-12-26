"""DigitalTwinTeleopV15Service: faithful port of `mujoco_teleop_v15.py` inside ReBot Hub.

Enables bidirectional 3D Digital Twin <-> B601-RS robot control:
  - Modes: `MONITOR` (read-only), `JOINT` (6-DoF + J7 sliders), `IK_3D` (3D target sphere with Pinocchio DLS IK).
  - v15 5-Line Safety Armor:
      1. <= 8.0 deg pre-arm alignment gate between virtual `q_des` and physical `q_act`;
      2. Explicit ARM / DISARM switch (always starts DISARMED);
      3. Speed cap 5..60 deg/s (J2/J3 hard clamped at L0);
      4. L0 200ms crash watchdog + Web/UDP command freshness heartbeat;
      5. Instant E-Stop / Disable disarm + optional UDP `:19870` / `:19871` MuJoCo Studio bridge.
"""

from __future__ import annotations

import math
import secrets
import threading
import time
from typing import Any, Callable, Literal

import numpy as np
from rebot_contracts import (
    ControlMode,
    HardwareProfile,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RTCommandPacket,
    RiskTier,
    log_hub_event,
    resolve_asset_path,
)
from rebot_core import BeliefStore, CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

from .twin_hold import SupersededCheck, TwinHold
from .tcp_pivot_controller import (
    VALID_TCP_PIVOT_PATTERNS,
    TcpPivotIKSolver,
    TcpPivotPattern,
    _rpy_local_to_rot,
    eval_pattern_rpy,
    get_pattern_stage_label,
    virtual_tcp_fk_and_jacobian,
)
from .v14_core import MuJoCoTeleopCmdReceiver, MuJoCoTwinPublisher

TwinMode = Literal["MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"]
PivotRunState = Literal["IDLE", "RUNNING", "PAUSED", "STOPPING"]


def _rot_err_axis_angle(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    R = R_des @ R_cur.T
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-6:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    n = float(np.linalg.norm(axis))
    return (axis / n) * ang if n > 1e-9 else np.zeros(3, dtype=np.float64)


class DigitalTwinTeleopV15Service:
    """Bidirectional 3D Digital Twin teleoperation controller for ReBot Hub & optional MuJoCo UDP bridge."""

    MAX_ALIGN_ERR_DEG = 8.0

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
        self._thread: threading.Thread | None = None
        self._lease_id: str | None = None

        robot = profile.primary_robot()
        self._home_q = np.asarray(robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)
        self._gripper_closed_deg = float(robot.end_effector.closed_deg)
        self._gripper_open_deg = float(robot.end_effector.open_deg)
        self._grip_lo = min(self._gripper_closed_deg, self._gripper_open_deg)
        self._grip_hi = max(self._gripper_closed_deg, self._gripper_open_deg)
        self._dyn: Any = None
        try:
            from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

            if robot.assets.urdf:
                self._dyn = PinocchioDynamicsModel(
                    resolve_asset_path(robot.assets.urdf),
                    tcp_frame=robot.assets.tcp_frame or "gripper_end",
                    joint_offset_rad=robot.joint_offset_rad,
                    extra_payload_mass_kg=float(robot.mit_v15.gravity_payload_mass_kg),
                    extra_payload_com_link6_m=list(robot.mit_v15.gravity_payload_com_link6_m),
                )
        except Exception:
            self._dyn = None

        if self._dyn is not None:
            self._q_min = self._dyn.q_min.copy()
            self._q_max = self._dyn.q_max.copy()
        else:
            self._q_min = np.array([-2.78, -0.05, -0.05, -1.55, -1.55, -3.12], dtype=np.float64)
            self._q_max = np.array([2.78, 3.12, 3.12, 1.55, 1.55, 3.12], dtype=np.float64)

        self.operator = TwinHold(self)
        self._last_rejection = ("", 0.)
        self._active = False
        self._mode: TwinMode = "MONITOR"
        self._armed = False
        self._arm_reason = "DISARMED"
        self._q_des_rad = self._home_q.copy()
        self._gripper_des_deg = 285.2
        self._max_speed_deg_s = 25.0
        self._ik_target_xyz = [0.28, 0.0, 0.25]
        self._ik_lock_orientation = True
        self._ik_residual_mm = 0.0
        self._R_ik_ref: np.ndarray | None = None
        self._align_err_deg = 0.0
        self._udp_bridge_enabled = False
        self._mj_pub: MuJoCoTwinPublisher | None = None
        self._cmd_rx: MuJoCoTeleopCmdReceiver | None = None
        self._last_ui_hb_mono = 0.0
        self._cmd_seq = 0
        self._last_error = ""

        # TCP_PIVOT (PolicyIK fixed-TCP multi-pose) state
        self._pivot_solver = TcpPivotIKSolver(
            self._fk,
            self._q_min,
            self._q_max,
            joint_margin_rad=float(robot.safety_shield.ik_limit_margin_rad),
        )
        self._pivot_tcp_offset_m = 0.0
        self._pivot_anchor_xyz = [0.28, 0.0, 0.25]
        self._pivot_R_anchor = np.eye(3, dtype=np.float64)
        self._pivot_q_anchor = self._home_q.copy()
        self._pivot_rpy_deg = [0.0, 0.0, 0.0]
        self._pivot_pattern: TcpPivotPattern = "multi_pose_medley"
        self._pivot_auto_running = False
        self._pivot_state: PivotRunState = "IDLE"
        self._pivot_speed_scale = 0.0
        self._pivot_env = 0.0
        self._pivot_preclose_remain_s = 0.0
        self._pivot_stop_start_rpy = [0.0, 0.0, 0.0]
        self._pivot_stop_progress = 0.0
        self._pivot_stop_duration_s = 1.2
        self._pivot_stop_settle_ticks = 0
        self._pivot_disarm_on_stop = False
        self._pivot_pitch_amp_deg = 24.0
        self._pivot_yaw_amp_deg = 24.0
        self._pivot_roll_amp_deg = 50.0
        self._pivot_period_s = 8.0
        self._pivot_phase_rad = 0.0
        self._pivot_pos_err_mm = 0.0
        self._pivot_rot_err_deg = 0.0
        self._capture_pivot_anchor(self._home_q)

    def refresh_profile_config(self) -> None:
        """Reload calibrated gripper bounds and home pose from the active HardwareProfile."""
        with self._lock:
            robot = self.profile.primary_robot()
            self._home_q = np.asarray(robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)
            self._gripper_closed_deg = float(robot.end_effector.closed_deg)
            self._gripper_open_deg = float(robot.end_effector.open_deg)
            self._grip_lo = min(self._gripper_closed_deg, self._gripper_open_deg)
            self._grip_hi = max(self._gripper_closed_deg, self._gripper_open_deg)

    def set_before_start_hook(self, hook: Callable[[], None]) -> None:
        self._on_before_start = hook

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    def solve_ik_3d(
        self,
        target_xyz: list[float] | tuple[float, float, float],
        q_seed: np.ndarray,
        *,
        lock_orientation: bool = True,
        R_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve workspace-clamped 3D Pinocchio DLS IK respecting q_min/q_max, x >= 0.08, configured Y limits, r <= 0.42m, z >= 0.05m."""
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
        tgt[0] = max(0.08, float(tgt[0]))
        tgt[1] = max(self.profile.primary_robot().safety_shield.workspace_min_m[1], float(tgt[1]))
        r_xy = math.hypot(float(tgt[0]), float(tgt[1]))
        if r_xy > 0.42:
            scale = 0.42 / r_xy
            tgt[0] *= scale
            tgt[1] *= scale
        tgt[2] = float(np.clip(tgt[2], 0.05, 0.62))

        q = np.asarray(q_seed, dtype=np.float64).reshape(6).copy()
        q_lo = np.minimum(self._q_min, q)
        q_hi = np.maximum(self._q_max, q)
        if R_ref is None:
            _, R_ref, _ = self._fk(q)

        lam = 0.035
        res_m = 0.0
        for _ in range(16):
            p, R, J = self._fk(q)
            e_pos = tgt - p
            res_m = float(np.linalg.norm(e_pos))
            if res_m < 5e-4:
                break
            if lock_orientation:
                e_ori = _rot_err_axis_angle(R_ref, R)
                e6 = np.concatenate([e_pos, 0.4 * e_ori])
                dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), e6)
            else:
                Jp = J[:3, :]
                dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + (lam * lam) * np.eye(3), e_pos)
            step_norm = float(np.max(np.abs(dq)))
            if step_norm > 0.20:
                dq *= 0.20 / step_norm
            q = np.clip(q + dq, q_lo, q_hi)
        p_final, _, _ = self._fk(q)
        res_mm = float(np.linalg.norm(tgt - p_final) * 1000.0)
        return q, round(res_mm, 2)

    def _capture_pivot_anchor(self, q_ref: np.ndarray) -> None:
        q_arr = np.asarray(q_ref, dtype=np.float64).reshape(6)
        p_v, R_v, _ = virtual_tcp_fk_and_jacobian(self._fk, q_arr, self._pivot_tcp_offset_m)
        self._pivot_anchor_xyz = [round(float(x), 4) for x in p_v]
        self._pivot_R_anchor = R_v.copy()
        self._pivot_q_anchor = q_arr.copy()
        self._pivot_rpy_deg = [0.0, 0.0, 0.0]
        self._pivot_phase_rad = 0.0
        self._pivot_env = 0.0
        self._pivot_speed_scale = 0.0
        self._pivot_preclose_remain_s = 0.0
        self._pivot_auto_running = False
        self._pivot_state = "IDLE"
        self._pivot_pos_err_mm = 0.0
        self._pivot_rot_err_deg = 0.0

    def _begin_pivot_running(
        self,
        *,
        close_gripper: bool = True,
        target_gripper_deg: float | None = None,
        reset_phase: bool = False,
    ) -> None:
        """Transition into continuous `RUNNING` state under lock, keeping gripper closed."""
        if self._mode != "TCP_PIVOT":
            self._capture_pivot_anchor(self._q_des_rad)
            self._mode = "TCP_PIVOT"
        if self._pivot_pattern == "manual":
            self._pivot_pattern = "multi_pose_medley"
        if target_gripper_deg is not None or close_gripper:
            desired_grip = (
                float(np.clip(float(target_gripper_deg), self._grip_lo, self._grip_hi))
                if target_gripper_deg is not None
                else self._gripper_closed_deg
            )
            st_cur = self.bridge.read_joint_state()
            cur_grip = float(st_cur.gripper_deg) if st_cur is not None else float(self._gripper_des_deg)
            if abs(cur_grip - desired_grip) > 2.0:
                self._pivot_preclose_remain_s = max(self._pivot_preclose_remain_s, 1.0)
            self._gripper_des_deg = desired_grip
        if reset_phase or self._pivot_state == "IDLE":
            self._pivot_phase_rad = 0.0
            self._pivot_env = 0.0
            self._pivot_speed_scale = 0.0
        self._pivot_state = "RUNNING"
        self._pivot_auto_running = True

    def _solve_pivot_pose(self, rpy_deg: list[float] | tuple[float, float, float]) -> None:
        roll_d = float(np.clip(rpy_deg[0], -120.0, 120.0))
        pitch_d = float(np.clip(rpy_deg[1], -50.0, 50.0))
        yaw_d = float(np.clip(rpy_deg[2], -50.0, 50.0))
        R_local = _rpy_local_to_rot(
            math.radians(roll_d),
            math.radians(pitch_d),
            math.radians(yaw_d),
        )
        R_des = self._pivot_R_anchor @ R_local
        res = self._pivot_solver.solve(
            self._pivot_anchor_xyz,
            R_des,
            self._q_des_rad,
            tcp_offset_m=self._pivot_tcp_offset_m,
        )
        self._q_des_rad = res.q_sol
        self._pivot_pos_err_mm = res.pos_err_mm
        self._pivot_rot_err_deg = res.rot_err_deg
        self._pivot_rpy_deg = [round(roll_d, 2), round(pitch_d, 2), round(yaw_d, 2)]
        p_raw, _, _ = self._fk(self._q_des_rad)
        self._ik_target_xyz = [round(float(x), 4) for x in p_raw]

    def _release_lease(self) -> None:
        with self._lock:
            lid = self._lease_id
            self._lease_id = None
        if lid:
            try:
                self.bridge.release_motion_lease(lid)
            except Exception:
                pass

    def _report_rejection(self, action, exc):
        now = time.monotonic()
        key = (action, str(exc))
        if self._last_rejection[0] != key or now-self._last_rejection[1] > 2.:
            self._last_rejection = key, now
            log_hub_event("twin_v15", "operator_rejected", level="WARNING",
                          summary=f"{action}: {exc}", data=dict(action=action, mode=self._mode,
                          pulse_age_ms=self.operator.pulse_age_ms, measured_deg=self.operator.measured_deg,
                          target_deg=self._gripper_des_deg))

    def operator_action(self, **req):
        with self._lock:
            tok = str(req.get("token") or "")
            action = str(req.get("action") or "")
            # A tick fault can race the browser's last heartbeat and pointer-up. Keep
            # the original diagnostic and never authorize a command on the old token.
            if (not self.operator.token and not self._armed and not self._lease_id
                    and action in ("pulse", "release", "leave") and tok
                    and secrets.compare_digest(self.operator.ended_token, tok)):
                if action == "pulse":
                    return {"ok": False, "session_ended": True,
                            "error": (self._last_error or "控制已停止") + "，请重新同步"}
                return {"ok": True, "session_ended": True}
            was_holder = bool(self.operator.token and tok and secrets.compare_digest(self.operator.token, tok))
            try:
                if (was_holder and action == "pulse" and not self._armed
                        and self._arm_reason == "REACHED"):
                    return {"ok": True, "completed": True}
                result = self.operator.request(**req)
                return {"ok": True, **result}
            except Exception as exc:
                if isinstance(exc, SupersededCheck) or (action in ("start","run","preview","home")
                        and self.operator.seq != req.get("seq")):
                    return {"ok": False, "error": "操作已被取代", "superseded": True}
                self._report_rejection(action, exc)
                # v2.0 fix: preview rejections are non-destructive (keep checked/anchor intact and emit preview_warning).
                if action == "preview":
                    return {"ok": False, "preview_warning": str(exc), "error": str(exc), "summary": str(exc)}
                # A second browser cannot interrupt the holder by sending bogus tokens.
                if was_holder:
                    self.operator.halt(str(exc))
                    self._last_error = str(exc)
                return {"ok": False, "error": str(exc), "summary": str(exc)}

    def _ensure_udp(self, enabled: bool) -> None:
        if self.operator.real:
            enabled = False
            self._udp_bridge_enabled = False
        if enabled and self._mj_pub is None:
            self._mj_pub = MuJoCoTwinPublisher(max_hz=60.0, enabled=True)
            self._cmd_rx = MuJoCoTeleopCmdReceiver(watchdog_s=0.35)
        elif not enabled:
            if self._mj_pub is not None:
                self._mj_pub.close()
                self._mj_pub = None
            if self._cmd_rx is not None:
                self._cmd_rx.close()
                self._cmd_rx = None

    def open(
        self,
        *,
        mode: TwinMode = "JOINT",
        max_speed_deg_s: float = 25.0,
        udp_bridge: bool = False,
    ) -> dict[str, Any]:
        if self._on_before_start is not None:
            try:
                self._on_before_start()
            except Exception:
                pass
        with self._lock:
            if self.operator.token and not self._armed and (time.monotonic() - self.operator.last_input) > 60:
                self.operator.halt("SESSION_EXPIRED", forget=True)
            if self.operator.token:
                return {"ok": False, "error": "控制会话已存在"}
            st = self.bridge.read_joint_state()
            # Opening the console is read-only. A live, explicit sync is still required
            # before any hardware preview/execution; never substitute Home on lost feedback.
            waiting = ""
            if self.operator.real:
                try:
                    q_act = self.operator.feedback(st)
                except ValueError as exc:
                    waiting = str(exc)
                    q_act = None
            else:
                q_act = np.asarray(st.q_act_rad, dtype=np.float64) if st is not None else self._home_q.copy()
            if q_act is not None:
                self._q_des_rad = q_act.copy()
                self._gripper_des_deg = float(st.gripper_deg) if st is not None else 285.2
                p_cur, R_cur, _ = self._fk(q_act)
                self._ik_target_xyz = [round(float(x), 4) for x in p_cur]
                self._R_ik_ref = R_cur.copy()
                self._capture_pivot_anchor(q_act)
            self._ik_residual_mm = 0.0
            self._mode = mode if mode in ("MONITOR", "JOINT", "IK_3D", "TCP_PIVOT") else "JOINT"
            self._pivot_auto_running = False
            self._pivot_disarm_on_stop = False
            if waiting:
                self._mode = "MONITOR"
            if self._mode == "TCP_PIVOT" and not self.operator.real:
                self._gripper_des_deg = self._gripper_closed_deg
            self._max_speed_deg_s = float(np.clip(max_speed_deg_s, 5.0, 60.0))
            self._armed = False
            self._arm_reason = "DISARMED"
            self._align_err_deg = 0.0
            self._udp_bridge_enabled = bool(udp_bridge)
            self._ensure_udp(self._udp_bridge_enabled)
            self._active = True
            self._last_error = waiting
            self._last_ui_hb_mono = time.monotonic()

            if self._thread is None or not self._thread.is_alive():
                self._stop_evt.clear()
                self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-v15-twin-teleop")
                self._thread.start()

        log_hub_event("twin_v15", "opened", level="INFO", summary=f"Opened v15 Digital Twin teleop (mode={self._mode}, max_speed={self._max_speed_deg_s:.0f} deg/s)")
        return {"ok": True, "summary": f"已开启 v15 双向 3D 数字孪生控制台（模式={self._mode}，当前安全待命 DISARMED，同步后可预演并按住执行）。", "state": self.status_dict()}

    def close(self) -> dict[str, Any]:
        with self._lock:
            self.operator.halt("CLOSED", forget=True)
            was_active = self._active
            self._armed = False
            self._arm_reason = "DISARMED"
            self._stop_evt.set()
            t = self._thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=1.2)
        self._release_lease()
        with self._lock:
            self._ensure_udp(False)
            self._thread = None
            self._active = False
            self._pivot_auto_running = False
            self._pivot_state = "IDLE"
            self._pivot_speed_scale = 0.0
            self._pivot_env = 0.0
            self._pivot_preclose_remain_s = 0.0
            self._pivot_disarm_on_stop = False
            self._mode = "MONITOR"
        if was_active:
            log_hub_event("twin_v15", "closed", level="INFO", summary="Closed v15 Digital Twin teleop safely")
        return {"ok": True, "state": self.status_dict()}

    def on_estop(self) -> None:
        with self._lock:
            self.operator.halt("ESTOP_LATCHED", forget=True)
            self._armed = False
            self._pivot_auto_running = False
            self._pivot_state = "IDLE"
            self._pivot_speed_scale = 0.0
            self._pivot_env = 0.0
            self._pivot_preclose_remain_s = 0.0
            self._pivot_disarm_on_stop = False
            self._arm_reason = "ESTOP_LATCHED"
        self._release_lease()

    def sync_to_real(self) -> dict[str, Any]:
        with self._lock:
            if self.operator.real or self.operator.token:
                return {"ok": False, "error": "请使用本机按住执行会话同步"}
            st = self.bridge.read_joint_state()
            q_act = np.asarray(st.q_act_rad, dtype=np.float64) if st is not None else self._home_q.copy()
            self._q_des_rad = q_act.copy()
            if self._mode == "TCP_PIVOT":
                self._gripper_des_deg = self._gripper_closed_deg
            elif st is not None:
                self._gripper_des_deg = float(st.gripper_deg)
            p_cur, R_cur, _ = self._fk(q_act)
            self._ik_target_xyz = [round(float(x), 4) for x in p_cur]
            self._R_ik_ref = R_cur.copy()
            self._ik_residual_mm = 0.0
            self._align_err_deg = 0.0
            self._pivot_auto_running = False
            self._pivot_disarm_on_stop = False
            self._capture_pivot_anchor(q_act)
            self._last_ui_hb_mono = time.monotonic()
            return {"ok": True, "state": self.status_dict()}

    def set_armed(self, armed: bool) -> dict[str, Any]:
        if armed and self._on_before_start is not None:
            try:
                self._on_before_start()
            except Exception:
                pass
        with self._lock:
            if armed and (self.operator.real or self.operator.token):
                return {"ok": False, "error": "hold_required", "summary": "请在本机孪生视图同步后按住执行"}
            if not armed:
                self.operator.halt("DISARMED", forget=True)
                self._armed = False
                self._arm_reason = "DISARMED"
                self._release_lease()
                return {"ok": True, "armed": False, "summary": "已解除数字孪生真机联动武装（SAFE HOLD）", "state": self.status_dict()}

            sf = self.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                self._arm_reason = "ESTOP_LATCHED"
                return {
                    "ok": False,
                    "armed": False,
                    "error": "estop_or_m6_latched",
                    "summary": "拒绝武装：急停或 M6 过流锁存未解除，请先点击「解除急停」。",
                    "state": self.status_dict(),
                }
            if getattr(self.bridge, "backend_name", "") == "real" and not sf.motors_enabled:
                self._arm_reason = "MOTORS_DISABLED"
                return {
                    "ok": False,
                    "armed": False,
                    "error": "real_motors_disabled",
                    "summary": "拒绝武装：48V 实机电机未使能，请先点击左侧安全栏「使能」（HOLD_GRAVITY）。",
                    "state": self.status_dict(),
                }

            st = self.bridge.read_joint_state()
            q_act = np.asarray(st.q_act_rad, dtype=np.float64) if st is not None else self._home_q.copy()
            align_deg = float(np.max(np.abs(np.rad2deg(self._q_des_rad - q_act))))
            self._align_err_deg = align_deg
            if align_deg > self.MAX_ALIGN_ERR_DEG:
                self._arm_reason = "ALIGN_REQUIRED"
                return {
                    "ok": False,
                    "armed": False,
                    "error": "pre_arm_alignment_exceeded",
                    "align_err_deg": round(align_deg, 2),
                    "summary": f"拒绝武装：虚实关节角差 {align_deg:.1f}° > {self.MAX_ALIGN_ERR_DEG:.1f}° 安全红线，请先点击「同步对齐真机」。",
                    "state": self.status_dict(),
                }

            if not self._active:
                self._active = True
                if self._thread is None or not self._thread.is_alive():
                    self._stop_evt.clear()
                    self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-v15-twin-teleop")
                    self._thread.start()
            if self._mode == "MONITOR":
                self._mode = "JOINT"
            self._armed = True
            self._arm_reason = "OK"
            self._last_ui_hb_mono = time.monotonic()
            log_hub_event("twin_v15", "armed", level="INFO", summary=f"Armed v15 Digital Twin teleop (align={align_deg:.2f} deg)")
            return {"ok": True, "armed": True, "summary": f"已武装 v15 数字孪生实时联动（对齐误差 {align_deg:.1f}° <= 8.0°）", "state": self.status_dict()}

    def start_tcp_pivot_session(
        self,
        *,
        pattern: TcpPivotPattern = "multi_pose_medley",
        pitch_amp_deg: float = 24.0,
        yaw_amp_deg: float = 24.0,
        roll_amp_deg: float = 50.0,
        tcp_offset_m: float = 0.0,
        period_s: float = 8.0,
        max_speed_deg_s: float = 25.0,
        gripper_deg: float | None = None,
        close_gripper: bool = True,
        arm_immediately: bool = True,
        disarm_on_stop: bool = True,
    ) -> dict[str, Any]:
        """Configure and launch a continuous TCP_PIVOT session with closed gripper."""
        with self._lock:
            if self.operator.real or self.operator.token:
                return {"ok": False, "error": "请使用孪生 TCP 姿态预演并按住执行"}
            need_open = not self.is_active
        if need_open:
            self.open(mode="TCP_PIVOT", max_speed_deg_s=max_speed_deg_s, udp_bridge=False)
        elif self._on_before_start is not None:
            try:
                self._on_before_start()
            except Exception:
                pass
        with self._lock:
            if self.operator.real or self.operator.token:
                return {"ok": False, "error": "请使用孪生 TCP 姿态预演并按住执行"}
            st = self.bridge.read_joint_state()
            q_act = np.asarray(st.q_act_rad, dtype=np.float64) if st is not None else self._home_q.copy()
            self._mode = "TCP_PIVOT"
            self._q_des_rad = q_act.copy()
            self._max_speed_deg_s = float(np.clip(max_speed_deg_s, 5.0, 60.0))
            self._pivot_tcp_offset_m = float(np.clip(tcp_offset_m, 0.0, 0.10))
            self._capture_pivot_anchor(q_act)
            pat_str = str(pattern).strip().lower()
            self._pivot_pattern = (
                pat_str
                if pat_str in VALID_TCP_PIVOT_PATTERNS and pat_str != "manual"
                else "multi_pose_medley"
            )  # type: ignore[assignment]
            self._pivot_pitch_amp_deg = float(np.clip(pitch_amp_deg, 0.0, 45.0))
            self._pivot_yaw_amp_deg = float(np.clip(yaw_amp_deg, 0.0, 45.0))
            self._pivot_roll_amp_deg = float(np.clip(roll_amp_deg, 0.0, 100.0))
            self._pivot_period_s = float(np.clip(period_s, 3.0, 24.0))
            target_grip = (
                float(np.clip(gripper_deg, self._grip_lo, self._grip_hi))
                if gripper_deg is not None
                else (self._gripper_closed_deg if close_gripper else (float(st.gripper_deg) if st is not None else self._gripper_closed_deg))
            )
            self._gripper_des_deg = target_grip
            self._pivot_disarm_on_stop = bool(disarm_on_stop)
            self._align_err_deg = 0.0
            self._last_ui_hb_mono = time.monotonic()

        if arm_immediately:
            arm_res = self.set_armed(True)
            if not arm_res.get("ok"):
                return arm_res

        with self._lock:
            self._last_ui_hb_mono = time.monotonic()
            self._begin_pivot_running(
                close_gripper=close_gripper,
                target_gripper_deg=target_grip,
                reset_phase=True,
            )
            return {
                "ok": True,
                "pivot_state": self._pivot_state,
                "summary": f"已启动 TCP 定点持续巡游（模式={get_pattern_stage_label(self._pivot_pattern)}，夹爪={self._gripper_des_deg:.1f}°）",
                "state": self.status_dict(),
            }

    def toggle_tcp_pivot_pause(self, running: bool | None = None) -> dict[str, Any]:
        """Toggle or explicitly set RUNNING <-> PAUSED for continuous TCP_PIVOT motion."""
        with self._lock:
            if self.operator.real or self.operator.token:
                return {"ok": False, "error": "请在本机按住执行，禁止自动巡游"}
            self._last_ui_hb_mono = time.monotonic()
            if self._pivot_state == "STOPPING":
                return {
                    "ok": True,
                    "pivot_state": self._pivot_state,
                    "summary": "正在沿定点平滑回正停止中，请稍候。",
                    "state": self.status_dict(),
                }
            want_run = (self._pivot_state != "RUNNING") if running is None else bool(running)
            if want_run:
                self._begin_pivot_running(
                    close_gripper=True,
                    reset_phase=(self._pivot_state == "IDLE"),
                )
                msg = "已继续 TCP 定点多姿态巡游（按 Space 暂停，按 Esc 平滑回正停止）。"
            else:
                if self._pivot_state == "RUNNING":
                    self._pivot_state = "PAUSED"
                self._pivot_auto_running = False
                msg = "已原地平滑暂停 TCP 定点运动（按 Space 继续，按 Esc 回正并停止）。"
            return {
                "ok": True,
                "pivot_state": self._pivot_state,
                "summary": msg,
                "state": self.status_dict(),
            }

    def stop_tcp_pivot(self, *, return_to_anchor: bool = True) -> dict[str, Any]:
        """Stop continuous TCP_PIVOT motion: smoothly return to initial anchor attitude & settle."""
        need_release = False
        with self._lock:
            if self.operator.real or self.operator.token:
                self.operator.halt("HOLD")
                return {"ok": True, "summary": "已请求停止，不自动回正或闭爪"}
            self._last_ui_hb_mono = time.monotonic()
            self._pivot_auto_running = False
            self._pivot_speed_scale = 0.0
            self._pivot_preclose_remain_s = 0.0
            self._gripper_des_deg = self._gripper_closed_deg
            max_rpy = max((abs(x) for x in self._pivot_rpy_deg), default=0.0)
            if not return_to_anchor or max_rpy < 0.5:
                self._pivot_rpy_deg = [0.0, 0.0, 0.0]
                self._pivot_phase_rad = 0.0
                self._pivot_env = 0.0
                self._pivot_state = "IDLE"
                if self._pivot_disarm_on_stop:
                    self._armed = False
                    self._arm_reason = "DISARMED"
                    self._pivot_disarm_on_stop = False
                    need_release = True
                res_state = self.status_dict()
                msg = "TCP 定点运动已停止并归零（夹爪保持闭合）。"
            else:
                self._pivot_stop_start_rpy = [float(x) for x in self._pivot_rpy_deg]
                self._pivot_stop_progress = 0.0
                self._pivot_stop_duration_s = float(np.clip(max_rpy / 35.0, 0.8, 3.0))
                self._pivot_stop_settle_ticks = 0
                self._pivot_state = "STOPPING"
                res_state = self.status_dict()
                msg = "正在沿 TCP 定点平滑回正到初始锚点姿态后停止（夹爪保持闭合）。"
        if need_release:
            self._release_lease()
        return {"ok": True, "pivot_state": res_state["pivot_state"], "summary": msg, "state": res_state}

    def update_command(
        self,
        *,
        mode: TwinMode | None = None,
        q_des_rad: list[float] | None = None,
        gripper_deg: float | None = None,
        max_speed_deg_s: float | None = None,
        ik_target_xyz: list[float] | None = None,
        ik_lock_orientation: bool | None = None,
        udp_bridge: bool | None = None,
        pivot_lock_current: bool | None = None,
        pivot_reset_attitude: bool | None = None,
        pivot_tcp_offset_m: float | None = None,
        pivot_rpy_deg: list[float] | None = None,
        pivot_pattern: TcpPivotPattern | None = None,
        pivot_auto_running: bool | None = None,
        pivot_pitch_amp_deg: float | None = None,
        pivot_yaw_amp_deg: float | None = None,
        pivot_roll_amp_deg: float | None = None,
        pivot_period_s: float | None = None,
        pivot_action: Literal["start", "pause", "resume", "toggle_pause", "stop"] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if (self.operator.real or self.operator.token) and not self.operator.editing:
                return {"ok": False, "error": "hold_session_required"}
            self._last_ui_hb_mono = time.monotonic()
            self._cmd_seq += 1
            if mode is not None and mode in ("MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"):
                if mode == "IK_3D" and self._mode != "IK_3D":
                    p_cur, R_cur, _ = self._fk(self._q_des_rad)
                    self._ik_target_xyz = [round(float(x), 4) for x in p_cur]
                    self._R_ik_ref = R_cur.copy()
                if mode == "TCP_PIVOT" and self._mode != "TCP_PIVOT":
                    self._pivot_auto_running = False
                    self._capture_pivot_anchor(self._q_des_rad)
                    if not self.operator.editing:
                        self._gripper_des_deg = self._gripper_closed_deg
                elif mode != "TCP_PIVOT":
                    self._pivot_auto_running = False
                    self._pivot_state = "IDLE"
                    self._pivot_speed_scale = 0.0
                    self._pivot_env = 0.0
                    self._pivot_preclose_remain_s = 0.0
                    self._pivot_disarm_on_stop = False
                self._mode = mode
                if mode == "MONITOR" and self._armed:
                    self._armed = False
                    self._arm_reason = "DISARMED"
                    self._release_lease()

            if max_speed_deg_s is not None and math.isfinite(float(max_speed_deg_s)):
                self._max_speed_deg_s = float(np.clip(max_speed_deg_s, 5.0, 60.0))

            if gripper_deg is not None and math.isfinite(float(gripper_deg)):
                self._gripper_des_deg = float(np.clip(gripper_deg, self._grip_lo, self._grip_hi))

            if ik_lock_orientation is not None:
                self._ik_lock_orientation = bool(ik_lock_orientation)

            if udp_bridge is not None:
                self._udp_bridge_enabled = bool(udp_bridge)
                self._ensure_udp(self._udp_bridge_enabled)

            if pivot_tcp_offset_m is not None and math.isfinite(float(pivot_tcp_offset_m)):
                new_off = float(np.clip(pivot_tcp_offset_m, 0.0, 0.10))
                if abs(new_off - self._pivot_tcp_offset_m) > 1e-6:
                    self._pivot_tcp_offset_m = new_off
                    self._capture_pivot_anchor(self._q_des_rad)

            if pivot_lock_current:
                self._capture_pivot_anchor(self._q_des_rad)

            if pivot_pitch_amp_deg is not None and math.isfinite(float(pivot_pitch_amp_deg)):
                self._pivot_pitch_amp_deg = float(np.clip(pivot_pitch_amp_deg, 0.0, 45.0))
            if pivot_yaw_amp_deg is not None and math.isfinite(float(pivot_yaw_amp_deg)):
                self._pivot_yaw_amp_deg = float(np.clip(pivot_yaw_amp_deg, 0.0, 45.0))
            if pivot_roll_amp_deg is not None and math.isfinite(float(pivot_roll_amp_deg)):
                self._pivot_roll_amp_deg = float(np.clip(pivot_roll_amp_deg, 0.0, 100.0))
            if pivot_period_s is not None and math.isfinite(float(pivot_period_s)):
                self._pivot_period_s = float(np.clip(pivot_period_s, 3.0, 24.0))

            if pivot_pattern is not None and str(pivot_pattern).strip().lower() in VALID_TCP_PIVOT_PATTERNS:
                self._pivot_pattern = str(pivot_pattern).strip().lower()  # type: ignore[assignment]
                if self._pivot_pattern == "manual":
                    self._pivot_auto_running = False
                    self._pivot_state = "IDLE"
                    self._pivot_speed_scale = 0.0

            if pivot_reset_attitude:
                self._pivot_auto_running = False
                self._pivot_state = "IDLE"
                self._pivot_phase_rad = 0.0
                self._pivot_env = 0.0
                self._pivot_speed_scale = 0.0
                self._solve_pivot_pose([0.0, 0.0, 0.0])

            if pivot_rpy_deg is not None and len(pivot_rpy_deg) == 3:
                rpy = [float(x) for x in pivot_rpy_deg]
                if all(math.isfinite(x) for x in rpy):
                    if self._mode != "TCP_PIVOT":
                        self._capture_pivot_anchor(self._q_des_rad)
                        self._mode = "TCP_PIVOT"
                    self._pivot_pattern = "manual"
                    self._pivot_auto_running = False
                    self._pivot_state = "IDLE"
                    self._pivot_speed_scale = 0.0
                    self._solve_pivot_pose(rpy)

            if pivot_auto_running is not None:
                want_auto = bool(pivot_auto_running)
                if want_auto:
                    self._begin_pivot_running(
                        close_gripper=True,
                        reset_phase=(self._pivot_state == "IDLE"),
                    )
                else:
                    if self._pivot_state == "RUNNING":
                        self._pivot_state = "PAUSED"
                    self._pivot_auto_running = False

            if pivot_action == "start":
                self._begin_pivot_running(close_gripper=True, reset_phase=True)
            elif pivot_action == "resume":
                self.toggle_tcp_pivot_pause(True)
            elif pivot_action == "pause":
                self.toggle_tcp_pivot_pause(False)
            elif pivot_action == "toggle_pause":
                self.toggle_tcp_pivot_pause(None)
            elif pivot_action == "stop":
                self.stop_tcp_pivot(return_to_anchor=True)

            if ik_target_xyz is not None and len(ik_target_xyz) == 3:
                tgt = [float(x) for x in ik_target_xyz]
                if all(math.isfinite(x) for x in tgt):
                    self._ik_target_xyz = [round(tgt[0], 4), round(tgt[1], 4), round(tgt[2], 4)]
                    if self._mode == "IK_3D":
                        q_sol, res_mm = self.solve_ik_3d(
                            tgt,
                            self._q_des_rad,
                            lock_orientation=self._ik_lock_orientation,
                            R_ref=self._R_ik_ref,
                        )
                        self._q_des_rad = q_sol
                        self._ik_residual_mm = res_mm

            if q_des_rad is not None and len(q_des_rad) == 6:
                arr = np.asarray(q_des_rad, dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    self._q_des_rad = np.clip(
                        arr,
                        np.minimum(self._q_min, self._q_des_rad),
                        np.maximum(self._q_max, self._q_des_rad),
                    )
                    p_cur, R_cur, _ = self._fk(self._q_des_rad)
                    self._ik_target_xyz = [round(float(x), 4) for x in p_cur]
                    if self._mode != "IK_3D":
                        self._R_ik_ref = R_cur.copy()

            st = self.bridge.read_joint_state()
            if st is not None:
                q_act = np.asarray(st.q_act_rad, dtype=np.float64)
                self._align_err_deg = float(np.max(np.abs(np.rad2deg(self._q_des_rad - q_act))))
            return {"ok": True, "state": self.status_dict()}

    def refresh_home_pose(self) -> None:
        robot = self.profile.primary_robot()
        with self._lock:
            self._home_q = np.asarray(robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)

    def reset_home(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        was_armed = False
        with self._lock:
            if self.operator.real or self.operator.token:
                return {"ok": False, "error": "请先同步，再预演 Home"}
            self._home_q = np.asarray(robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)
            was_armed = self._armed
            self._armed = False
            self._pivot_auto_running = False
            self._pivot_state = "IDLE"
            self._pivot_speed_scale = 0.0
            self._pivot_env = 0.0
            self._pivot_preclose_remain_s = 0.0
            self._pivot_disarm_on_stop = False
            self._arm_reason = "DISARMED"
            self._q_des_rad = self._home_q.copy()
            p_cur, R_cur, _ = self._fk(self._home_q)
            self._ik_target_xyz = [round(float(x), 4) for x in p_cur]
            self._R_ik_ref = R_cur.copy()
            self._capture_pivot_anchor(self._home_q)
        self._release_lease()
        if was_armed:
            sf = self.bridge.get_safety_status()
            if not sf.estop_latched and not sf.m6_fault_latched and (
                getattr(self.bridge, "backend_name", "") != "real" or sf.motors_enabled
            ):
                self.bridge.stream_joint_trajectory(
                    [[float(x) for x in self._home_q]],
                    gripper_deg=self._gripper_des_deg,
                    holder="twin_v15_home",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=math.radians(20.0),
                    dt_s=0.02,
                    wait_for_arrival=False,
                )
        return {"ok": True, "state": self.status_dict()}

    def _loop(self) -> None:
        dt_nom = 0.02  # 50 Hz
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            try:
                st = self.bridge.read_joint_state()
                with self._lock:
                    operator_mode = self.operator.real or bool(self.operator.token)
                    if operator_mode:
                        self.operator.tick(st)
                        if st is not None:
                            self._align_err_deg = float(np.max(np.abs(np.rad2deg(
                                self._q_des_rad - np.asarray(st.q_act_rad)))))
                if operator_mode:
                    # Dwell >=15ms after sending Tick-1 armed=False so 200Hz RT clears any local disarm latch.
                    init_ts = self.operator._initial_sent_mono
                    if init_ts:
                        dwell = 0.016 - (time.monotonic() - init_ts)
                        if dwell > 0.0:
                            self._stop_evt.wait(timeout=dwell)
                    self._stop_evt.wait(timeout=max(0., dt_nom - (time.monotonic()-t0)))
                    continue
                if st is not None:
                    q_act = np.asarray(st.q_act_rad, dtype=np.float64)
                    estop_or_m6 = bool(st.estop_latched or st.m6_fault_latched)
                    motors_on = bool(st.motors_enabled)
                    m6_fault = bool(st.m6_fault_latched)
                else:
                    sf = self.bridge.get_safety_status()
                    q_act = self._home_q.copy()
                    estop_or_m6 = bool(sf.estop_latched or sf.m6_fault_latched)
                    motors_on = bool(sf.motors_enabled)
                    m6_fault = bool(sf.m6_fault_latched)

                # Poll optional external MuJoCo Studio UDP Channel B commands
                if self._cmd_rx is not None:
                    pkt = self._cmd_rx.poll_latest(now_mono=t0)
                    if isinstance(pkt, dict) and isinstance(pkt.get("q_des"), list) and len(pkt["q_des"]) == 6:
                        self.update_command(
                            q_des_rad=[float(x) for x in pkt["q_des"]],
                            gripper_deg=float(pkt.get("gripper_deg", self._gripper_des_deg)),
                            max_speed_deg_s=float(pkt.get("max_speed_deg_s", self._max_speed_deg_s)),
                        )

                with self._lock:
                    if self._mode == "TCP_PIVOT":
                        if self._pivot_state == "RUNNING":
                            if self._pivot_preclose_remain_s > 0.0:
                                cur_g = float(st.gripper_deg) if st is not None else self._gripper_des_deg
                                if abs(cur_g - self._gripper_des_deg) <= 2.0:
                                    self._pivot_preclose_remain_s = 0.0
                                else:
                                    self._pivot_preclose_remain_s = max(0.0, self._pivot_preclose_remain_s - dt_nom)
                            if self._pivot_preclose_remain_s <= 0.0 and self._pivot_pattern != "manual":
                                self._pivot_speed_scale = min(1.0, self._pivot_speed_scale + dt_nom / 0.45)
                                self._pivot_env = min(1.0, self._pivot_env + dt_nom / 1.20)
                                env_smooth = 0.5 * (1.0 - math.cos(math.pi * self._pivot_env))
                                self._pivot_phase_rad += (
                                    self._pivot_speed_scale * (2.0 * math.pi * dt_nom) / max(3.0, self._pivot_period_s)
                                )
                                r_deg, p_deg, y_deg = eval_pattern_rpy(
                                    self._pivot_pattern,
                                    self._pivot_phase_rad,
                                    self._pivot_pitch_amp_deg,
                                    self._pivot_yaw_amp_deg,
                                    self._pivot_roll_amp_deg,
                                    env=env_smooth,
                                )
                                self._solve_pivot_pose([r_deg, p_deg, y_deg])
                        elif self._pivot_state == "PAUSED":
                            if self._pivot_speed_scale > 1e-4 and self._pivot_pattern != "manual":
                                self._pivot_speed_scale = max(0.0, self._pivot_speed_scale - dt_nom / 0.35)
                                env_smooth = 0.5 * (1.0 - math.cos(math.pi * self._pivot_env))
                                self._pivot_phase_rad += (
                                    self._pivot_speed_scale * (2.0 * math.pi * dt_nom) / max(3.0, self._pivot_period_s)
                                )
                                r_deg, p_deg, y_deg = eval_pattern_rpy(
                                    self._pivot_pattern,
                                    self._pivot_phase_rad,
                                    self._pivot_pitch_amp_deg,
                                    self._pivot_yaw_amp_deg,
                                    self._pivot_roll_amp_deg,
                                    env=env_smooth,
                                )
                                self._solve_pivot_pose([r_deg, p_deg, y_deg])
                        elif self._pivot_state == "STOPPING":
                            self._gripper_des_deg = self._gripper_closed_deg
                            if self._pivot_stop_progress < 1.0:
                                self._pivot_stop_progress = min(
                                    1.0,
                                    self._pivot_stop_progress + dt_nom / max(0.4, self._pivot_stop_duration_s),
                                )
                                s_stop = 0.5 * (1.0 - math.cos(math.pi * self._pivot_stop_progress))
                                rpy_k = [(1.0 - s_stop) * float(v) for v in self._pivot_stop_start_rpy]
                                self._solve_pivot_pose(rpy_k)
                                if self._pivot_stop_progress >= 1.0:
                                    if float(np.max(np.abs(self._pivot_q_anchor - self._q_des_rad))) <= 0.25:
                                        self._q_des_rad = self._pivot_q_anchor.copy()
                                        self._pivot_pos_err_mm = 0.0
                                        self._pivot_rot_err_deg = 0.0
                                    self._pivot_rpy_deg = [0.0, 0.0, 0.0]
                                    p_raw, _, _ = self._fk(self._q_des_rad)
                                    self._ik_target_xyz = [round(float(x), 4) for x in p_raw]
                            else:
                                self._pivot_stop_settle_ticks += 1
                                align_now = float(np.max(np.abs(np.rad2deg(self._q_des_rad - q_act))))
                                if not self._armed or align_now < 1.5 or self._pivot_stop_settle_ticks >= 18:
                                    self._pivot_state = "IDLE"
                                    self._pivot_auto_running = False
                                    self._pivot_phase_rad = 0.0
                                    self._pivot_env = 0.0
                                    self._pivot_speed_scale = 0.0
                                    if self._pivot_disarm_on_stop:
                                        self._armed = False
                                        self._arm_reason = "DISARMED"
                                        self._pivot_disarm_on_stop = False
                    self._align_err_deg = float(np.max(np.abs(np.rad2deg(self._q_des_rad - q_act))))
                    armed = self._armed
                    is_stopping_pivot = self._mode == "TCP_PIVOT" and self._pivot_state == "STOPPING"

                if armed:
                    if estop_or_m6:
                        with self._lock:
                            self._armed = False
                            self._arm_reason = "ESTOP_LATCHED"
                        self._release_lease()
                    elif getattr(self.bridge, "backend_name", "") == "real" and not motors_on:
                        with self._lock:
                            self._armed = False
                            self._arm_reason = "MOTORS_DISABLED"
                        self._release_lease()
                    elif not is_stopping_pivot and (t0 - self._last_ui_hb_mono) > 2.0:
                        with self._lock:
                            self._armed = False
                            self._arm_reason = "WATCHDOG_TIMEOUT"
                        self._release_lease()
                    else:
                        with self._lock:
                            lid = self._lease_id
                        if lid is not None and hasattr(self.bridge, "leases"):
                            try:
                                self.bridge.leases.heartbeat(lid)
                            except RuntimeError:
                                lid = None
                        if lid is None:
                            lease = self.bridge.acquire_motion_lease("digital_twin_v15", ControlMode.TELEOP_STREAM)
                            lid = lease.lease_id
                            with self._lock:
                                self._lease_id = lid
                            self.bridge.send_rt_command(
                                RTCommandPacket(
                                    robot_id=self.bridge.robot_id,
                                    lease_id=lid,
                                    mode=ControlMode.TELEOP_STREAM,
                                    q_des_rad=[float(x) for x in q_act],
                                    gripper_deg=float(self._gripper_des_deg),
                                    max_speed_rad_s=math.radians(self._max_speed_deg_s),
                                    armed=False,
                                )
                            )
                            time.sleep(0.01)

                        self.bridge.send_rt_command(
                            RTCommandPacket(
                                robot_id=self.bridge.robot_id,
                                lease_id=lid,
                                mode=ControlMode.TELEOP_STREAM,
                                q_des_rad=[float(x) for x in self._q_des_rad],
                                gripper_deg=float(self._gripper_des_deg),
                                max_speed_rad_s=math.radians(self._max_speed_deg_s),
                                armed=True,
                            )
                        )
                else:
                    if self._lease_id is not None:
                        self._release_lease()

                if self._mj_pub is not None and st is not None:
                    self._mj_pub.publish(
                        q_act=st.q_act_rad,
                        q_cmd=self._q_des_rad,
                        dq_act=st.dq_act_rad_s,
                        tau_act=st.tau_act_nm,
                        gripper_deg=float(st.gripper_deg),
                        visible=False,
                        following=self._armed,
                        mode="TELEOP_ACTIVE" if self._armed else "DISARMED",
                        track_err_deg=self._align_err_deg,
                        tmos_max=max(st.t_mos_c) if st.t_mos_c else 25.0,
                        m6_fault=m6_fault,
                        source="hw" if getattr(self.bridge, "backend_name", "") == "real" else "sim",
                        teleop_armed=self._armed,
                        teleop_mode=self._mode,
                        teleop_reason=self._arm_reason,
                        teleop_speed_deg_s=self._max_speed_deg_s,
                        cmd_seq_ack=self._cmd_seq,
                    )
            except Exception as exc:
                with self._lock:
                    self._report_rejection("tick", exc)
                    self._last_error = str(exc)
                    if self.operator.real or self.operator.token:
                        self.operator.halt(str(exc), forget=True)

            remain = dt_nom - (time.monotonic() - t0)
            if remain > 0:
                self._stop_evt.wait(timeout=remain)

    def fast_pose_dict(self) -> dict[str, Any] | None:
        """Minimal pose snapshot for high-rate /ws/twin_pose streaming."""
        if not self._active:
            return None
        with self._lock:
            return {
                "active": True,
                "mode": self._mode,
                "armed": bool(self._armed),
                "operator_synced": bool(self.operator.token),
                "pulse_age_ms": self.operator.pulse_age_ms,
                "measured_gripper_deg": self.operator.measured_deg,
                "operator_live": bool(self.operator.live),
                "q_des_rad": [round(float(x), 5) for x in self._q_des_rad],
                "gripper_des_deg": round(float(self._gripper_des_deg), 2),
                "ik_target_xyz": list(self._ik_target_xyz),
                "pivot_anchor_xyz": list(self._pivot_anchor_xyz),
                "pivot_rpy_deg": list(self._pivot_rpy_deg),
                "pivot_auto_running": self._pivot_auto_running,
                "pivot_state": self._pivot_state,
                "pivot_stage_label": get_pattern_stage_label(self._pivot_pattern, self._pivot_phase_rad),
            }

    def status_dict(self) -> dict[str, Any]:
        mit_cfg = self.profile.primary_robot().mit_v15
        dyn_ff_active = bool(mit_cfg.traj_dyn_ff_enable or mit_cfg.dynamics_identified_enable)
        with self._lock:
            return {
                "active": self._active,
                "mode": self._mode,
                "armed": self._armed,
                "arm_reason": self._arm_reason,
                "operator_synced": bool(self.operator.token),
                "preview_valid": self.operator.checked,
                "operator_live": self.operator.live,
                "pivot_anchor_rotation": self._pivot_R_anchor.flatten().tolist(),
                "preview_path": self.operator.path,
                "joint_limits": list(zip(self._q_min.tolist(), self._q_max.tolist())),
                "align_err_deg": round(self._align_err_deg, 2),
                "max_speed_deg_s": round(self._max_speed_deg_s, 1),
                "q_des_rad": [round(float(x), 5) for x in self._q_des_rad],
                "gripper_des_deg": round(float(self._gripper_des_deg), 2),
                "gripper_closed_deg": round(self._gripper_closed_deg, 2),
                "gripper_open_deg": round(self._gripper_open_deg, 2),
                "ik_target_xyz": list(self._ik_target_xyz),
                "ik_lock_orientation": self._ik_lock_orientation,
                "ik_residual_mm": self._ik_residual_mm,
                "udp_bridge_enabled": self._udp_bridge_enabled,
                "cmd_seq": self._cmd_seq,
                "last_error": self._last_error,
                "pivot_anchor_xyz": list(self._pivot_anchor_xyz),
                "pivot_tcp_offset_m": round(self._pivot_tcp_offset_m, 4),
                "pivot_rpy_deg": list(self._pivot_rpy_deg),
                "pivot_pattern": self._pivot_pattern,
                "pivot_auto_running": self._pivot_auto_running,
                "pivot_state": self._pivot_state,
                "pivot_stage_label": get_pattern_stage_label(self._pivot_pattern, self._pivot_phase_rad),
                "pivot_pitch_amp_deg": round(self._pivot_pitch_amp_deg, 1),
                "pivot_yaw_amp_deg": round(self._pivot_yaw_amp_deg, 1),
                "pivot_roll_amp_deg": round(self._pivot_roll_amp_deg, 1),
                "pivot_period_s": round(self._pivot_period_s, 1),
                "pivot_pos_err_mm": self._pivot_pos_err_mm,
                "pivot_rot_err_deg": self._pivot_rot_err_deg,
                "pivot_dyn_ff_active": dyn_ff_active,
            }


_ACTIVE_TWIN_V15_SERVICE: DigitalTwinTeleopV15Service | None = None


def set_active_twin_v15_service(svc: DigitalTwinTeleopV15Service | None) -> None:
    global _ACTIVE_TWIN_V15_SERVICE
    _ACTIVE_TWIN_V15_SERVICE = svc


def get_active_twin_v15_service() -> DigitalTwinTeleopV15Service | None:
    return _ACTIVE_TWIN_V15_SERVICE


def teleop_digital_twin_v15(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Plugin entrypoint for `teleop.digital_twin_v15` (open/close/arm/disarm/sync/home)."""
    action = str(params.get("action", "open")).strip().lower()
    svc = _ACTIVE_TWIN_V15_SERVICE
    if svc is None or getattr(svc, "bridge", None) is not ctx.bridge:
        svc = DigitalTwinTeleopV15Service(ctx.bridge, ctx.belief, ctx.profile)
        set_active_twin_v15_service(svc)

    if action == "close" or action == "stop":
        res = svc.close()
        return PluginResult(ok=True, summary="已退出 v15 双向 3D 数字孪生控制。", data=res)
    if action == "disarm":
        res = svc.set_armed(False)
        return PluginResult(ok=True, summary=str(res.get("summary", "")), data=res)
    if action == "sync":
        res = svc.sync_to_real()
        return PluginResult(ok=res["ok"], summary=res.get("error", "已同步数字孪生虚实关节位置。"), data=res)
    if action == "arm":
        if not svc.is_active:
            svc.open(
                mode=str(params.get("mode", "JOINT")).upper(),  # type: ignore[arg-type]
                max_speed_deg_s=float(params.get("max_speed_deg_s", 25.0)),
                udp_bridge=bool(params.get("udp_bridge", False)),
            )
        res = svc.set_armed(True)
        return PluginResult(ok=bool(res.get("ok")), summary=str(res.get("summary", "")), data=res, error=str(res.get("error", "")))

    mode_in = str(params.get("mode", "JOINT")).upper()
    if mode_in not in ("MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"):
        mode_in = "JOINT"
    res = svc.open(
        mode=mode_in,  # type: ignore[arg-type]
        max_speed_deg_s=float(params.get("max_speed_deg_s", 25.0)),
        udp_bridge=bool(params.get("udp_bridge", False)),
    )
    return PluginResult(ok=bool(res.get("ok")), summary=str(res.get("summary", "")), data=res)


def register_twin_v15_plugins(registry: PluginRegistry) -> list[str]:
    manifest = PluginManifest(
        id="teleop.digital_twin_v15",
        version="0.1.0",
        domain="teleop",
        archetype=PluginArchetype.CONTROL_MODE,
        description="Launch v15.0 bidirectional 3D Digital Twin teleoperation (Joint sliders / 3D IK sphere, <=8 deg gate).",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=["action", "mode", "max_speed_deg_s", "udp_bridge"],
        outputs=["active", "mode", "armed", "align_err_deg"],
        risk_tier=RiskTier.L2_REAL_MOTION,
        requires_lease=False,
    )
    registry.register(CallablePlugin(manifest, teleop_digital_twin_v15))
    return [manifest.id]
