"""L0 ReBotRTDaemon: zero-AI hard real-time safety & control daemon + Unix Socket RPC client."""

from __future__ import annotations

from collections import deque
from .stepless_guard import SteplessSession
import gc
import json
import math
import os
import signal
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from rebot_contracts import (
    HARD_MAX_FRIC_ASSIST_SCALE,
    HARD_MAX_FRICTION_COULOMB_NM,
    HARD_MAX_FRICTION_VISCOUS_NMS,
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_GRAVITY_TAU_NM,
    HARD_MAX_PAYLOAD_DELTA_INERTIAL,
    HARD_MAX_STATIC_BASE_PARAM,
    HARD_MAX_STATIC_DELTA_PARAM,
    HARD_MOTOR_PEAK_TAU_NM,
    HARD_RS00_KD_RANGE,
    HARD_RS06_KD_RANGE,
    CARTESIAN_IMPEDANCE_PRESETS,
    TCP_PIVOT_OFFSET_PRESETS,
    TCP_PIVOT_PATTERNS,
    TCP_PIVOT_PRESETS,
    ControlMode,
    HardwareProfile,
    JointState,
    LeaseInfo,
    RTCommandPacket,
    RobotConfig,
    SafetyStatus,
    ShmCommandChannel,
    ShmStateChannel,
    ShmTactileChannel,
    ShmWorldChannel,
    IncidentManager,
    bind_log_context,
    capture_log_context,
    flush_hub_logging,
    init_hub_logging,
    load_profile,
    log_health_sample,
    log_hub_event,
    register_artifact,
    resolve_asset_path,
    sanitize_ros_env,
    shutdown_hub_logging,
)

from rebot_contracts.workspace import (
    RIGHT_WALL_ENABLED,
    RightWall, gravity_digest, MotionSafetyScope, motion_scope,
    CALIBRATION_VELOCITY_NOISE, CALIBRATION_TRACKING_LEAD_S, CALIBRATION_TRACKING_OFFSET_RAD,
)
from rebot_contracts import v13, can_link
from rebot_contracts.can_maintenance import owner_alive
from .backends import ArmBackend, MockArmBackend, MuJoCoArmBackend, ParallelGripperAdapter, RealB601RSBackend
from .cbf_qp import CBFQPFilter
from .dynamic_tracking import DynamicTracker, TrackingAbort, tracking_config
from .gmo_osc import CartesianImpedanceController, GeneralizedMomentumObserver, OperationalSpaceController
from .gripper_force import RSGripperForceController
from .keyboard_safety import EvdevKeyboardSafetyAdapter, SafetyEvent, SafetyInputAdapter
from .mit_v15_core import (
    CanFaultMonitor,
    GainScheduler,
    PinocchioDynamicsModel,
    SafetySupervisor,
    compute_p1_mit_step,
)
from .safety_shield import HARD_MAX_JOINT_SPEED, ControlCommand, SafetyShield
from .tactile_guard import TactileGraspGuard
from .tcp_pivot import TCP_PIVOT_STAGE_LABELS, TcpPivotController
from .teleop_guard import SafeTeleopConfig, SafeTeleopController

# FREE_TEACH progressive speed governor & emergency runaway lock thresholds.
# Normal human hand-guiding easily reaches 85-120 deg/s (1.5-2.1 rad/s) when moving between poses;
# ramp viscous damping smoothly above ~70 deg/s and reserve hard HOLD_GRAVITY latching for true flyaways.
FREE_TEACH_VISCOUS_START_RAD_S = 1.22  # ~70 deg/s
FREE_TEACH_PITCH_RUNAWAY_RAD_S = 2.62  # ~150 deg/s
FREE_TEACH_PITCH_RUNAWAY_WINDOW_S = 0.20
FREE_TEACH_ALL_RUNAWAY_RAD_S = 3.23    # ~185 deg/s
FREE_TEACH_ALL_RUNAWAY_WINDOW_S = 0.08

# CARTESIAN_IMPEDANCE progressive speed governor & emergency runaway lock thresholds.
IMPEDANCE_VISCOUS_START_RAD_S = 2.10   # ~120 deg/s (let Q-bounce swing freely before governor engages)

# Calibration gripper jog limits: decouple calibration from saved [closed_deg, open_deg]
# while enforcing the 320 deg hard ceiling and a gentle opening torque limit.
CALIB_GRIPPER_MIN_DEG = 0.0
CALIB_GRIPPER_MAX_DEG = 320.0
CALIB_GRIPPER_OPEN_TORQUE_LIMIT_NM = 1.8
IMPEDANCE_PITCH_RUNAWAY_RAD_S = 2.80   # ~160 deg/s
IMPEDANCE_PITCH_RUNAWAY_WINDOW_S = 0.20
IMPEDANCE_ALL_RUNAWAY_RAD_S = 3.50     # ~200 deg/s
IMPEDANCE_ALL_RUNAWAY_WINDOW_S = 0.08
IMPEDANCE_NOMINAL_COULOMB_NM = np.array([0.45, 0.70, 0.70, 0.22, 0.18, 0.14], dtype=np.float64)


def _rot_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


class HomeInProgress(RuntimeError):
    """The caller must not reset a pending homing result."""


class ReBotRTDaemon:
    """Standalone zero-AI hard real-time L0 control daemon owning CAN0 / MuJoCo / Mock."""

    def __init__(
        self,
        profile: HardwareProfile,
        *,
        backend_override: str | None = None,
        backend_instance: ArmBackend | None = None,
        socket_path: str | Path | None = None,
        shm_prefix: str = "rebot_shm",
        watchdog_timeout_s: float = 0.200,
        enable_keyboard_evdev: bool = True,
        keyboard_adapter: SafetyInputAdapter | None = None,
    ) -> None:
        sanitize_ros_env()
        self.profile = profile
        self.robot_cfg: RobotConfig = profile.primary_robot()
        self.robot_id = self.robot_cfg.robot_id
        self.watchdog_timeout_s = float(watchdog_timeout_s)

        # Resolve backend BEFORE socket_path / shm_prefix so non-real runs auto-isolate IPC
        backend_kind = backend_override or self.robot_cfg.backend
        if socket_path is not None:
            self.socket_path = Path(socket_path)
        elif backend_kind == "real":
            self.socket_path = Path(f"/tmp/rebot_hub/rt_{self.robot_id}.sock")
        else:
            self.socket_path = Path(
                f"/tmp/rebot_hub/rt_{self.robot_id}_{backend_kind}_{os.getpid()}_{uuid.uuid4().hex[:6]}.sock"
            )
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if shm_prefix == "rebot_shm" and backend_kind != "real":
            self._shm_prefix = f"rb_{backend_kind[:3]}_{os.getpid()}_{uuid.uuid4().hex[:4]}"
        else:
            self._shm_prefix = shm_prefix
        self._socket_bound_by_me: bool = False

        # 1. Build backend (LazyArm: never enables motors during __init__)
        if backend_instance is not None:
            self.backend: ArmBackend = backend_instance
        elif backend_kind == "mock":
            self.backend = MockArmBackend(q_init=[0.0] * 6, dt_s=1.0 / self.robot_cfg.control_hz)
            self.backend.gripper_deg = float(self.robot_cfg.end_effector.open_deg)
        elif backend_kind == "mujoco":
            mjcf_p = resolve_asset_path(self.robot_cfg.assets.mjcf)
            self.backend = MuJoCoArmBackend(
                mjcf_p,
                # The folded zero pose has sub-millimetre link2/link5 clearance.
                # Start simulation at the configured HOME with the motors disabled.
                q_init=list(self.robot_cfg.home_joints_rad),
                closed_deg=self.robot_cfg.end_effector.closed_deg,
                open_deg=self.robot_cfg.end_effector.open_deg,
            )
        elif backend_kind == "real":
            self.backend = RealB601RSBackend(self.robot_cfg)
        else:
            raise ValueError(f"Unsupported backend: {backend_kind}")

        self.right_wall = RightWall.from_robot(self.robot_cfg)
        self._motion_scope = MotionSafetyScope.NORMAL
        self._calibration_home_inhibit = False
        self._wall_status = (None, "", None, "")
        self._wall_fault_details = {}
        self._safety_fault_epoch = time.monotonic_ns()
        self._reset_feedback_window = deque(maxlen=256)
        self._reset_feedback = None
        self._secondary_faults: list[str] = []
        self._feedback_jump_ids: list[int] = []
        self._feedback_event = {}
        self._home_status = "idle"
        self._home_error = ""
        self._home_grip_reason = ""
        self._home_j7_window = deque(maxlen=64)
        self._home_j7_lpf = 0.0
        self._home_final_deg = None
        self._home_gap = self._home_sample = None
        self._home_recovering = False
        self._grip_metrics = (None, None, "", "")
        self._grip_events = deque(maxlen=64)
        self._record_command = {}
        self._dynamic = DynamicTracker()
        # 5+ seconds ring buffer at actual RT rate (zero JSON overhead in control tick)
        _hist_cap = max(1200, int(round(max(50.0, float(self.robot_cfg.control_hz)) * 6.0)))
        self._history = deque(maxlen=_hist_cap)
        self._record_until = None
        self._motion_fault_recorded = False
        self._lease_diag_ctx: dict[str, dict[str, str]] = {}
        self._incidents = IncidentManager(pre_s=5.0, post_s=3.0, coalesce_s=3.0, sample_provider=self._export_incident_samples)
        self._tactile_ring = deque(maxlen=600)
        self._perf_overruns = 0
        if isinstance(self.backend, RealB601RSBackend):
            self.backend._rt_owned = True
            self._verify_right_wall_manifest(self.right_wall)
            status = self.robot_cfg.calibration_status
            if status.gravity_verified_digest != gravity_digest(self.right_wall.signature, self.robot_cfg.mit_v15):
                status.gravity_stale = True
        self.ee_adapter = ParallelGripperAdapter(
            closed_deg=self.robot_cfg.end_effector.closed_deg,
            open_deg=self.robot_cfg.end_effector.open_deg,
        )

        # 2. Isolated Pinocchio dynamics + v15 core + SafetyShield + GMO-OSC + CBF-QP + TactileGuard
        urdf_p = resolve_asset_path(self.robot_cfg.assets.urdf)
        self.dyn = PinocchioDynamicsModel(
            urdf_p,
            tcp_frame=self.robot_cfg.assets.tcp_frame,
            joint_offset_rad=self.robot_cfg.joint_offset_rad,
            extra_payload_mass_kg=self.robot_cfg.mit_v15.gravity_payload_mass_kg,
            extra_payload_com_link6_m=self.robot_cfg.mit_v15.gravity_payload_com_link6_m,
            asset_hash=str(self.robot_cfg.assets.compiled_hash or ""),
        )
        self.dyn.sync_runtime_dynamics_config(self.robot_cfg.mit_v15)
        kp_init = np.array([m.kp for m in self.robot_cfg.motors[:6]], dtype=np.float64)
        kd_init = np.array([m.kd for m in self.robot_cfg.motors[:6]], dtype=np.float64)
        tau_soft = [m.torque_soft_nm for m in self.robot_cfg.motors[:6]]

        self.can_monitor = CanFaultMonitor(self.robot_cfg.mit_v15.can_fault_window_s, self.robot_cfg.control_hz)
        self.gain_sched = GainScheduler(kp_init, kd_init, self.robot_cfg.mit_v15)
        self._nominal_kp = kp_init.copy()
        self._nominal_kd_near = np.asarray(self.robot_cfg.mit_v15.gain_sched_kd_near, dtype=np.float64).copy()
        self._nominal_kd_far = np.asarray(self.robot_cfg.mit_v15.gain_sched_kd_far, dtype=np.float64).copy()
        self.supervisor = SafetySupervisor(self.robot_cfg.mit_v15, tau_soft)
        self.shield = SafetyShield(self.robot_cfg.safety_shield, self.dyn.q_min, self.dyn.q_max)
        self.teleop_guard = SafeTeleopController(SafeTeleopConfig(), self.shield.q_min, self.shield.q_max)
        self.gmo = GeneralizedMomentumObserver()
        self.osc = OperationalSpaceController(self.dyn, tau_soft)
        self.cart_imp = CartesianImpedanceController(self.dyn, tau_soft)
        self.tcp_pivot = TcpPivotController(
            self.dyn,
            closed_deg=self.robot_cfg.end_effector.closed_deg,
            open_deg=self.robot_cfg.end_effector.open_deg,
            joint_margin_rad=float(self.robot_cfg.safety_shield.ik_limit_margin_rad),
        )
        self.cbf = CBFQPFilter()
        self.tactile_guard = TactileGraspGuard(
            closed_deg=self.robot_cfg.end_effector.closed_deg,
            open_deg=self.robot_cfg.end_effector.open_deg,
        )
        self.tactile_guard.v13_enabled = v13.installed(profile)
        self.tactile_guard.require_verified = profile.assembly.end_effector == "tactile_gripper_v13" and isinstance(self.backend, RealB601RSBackend)
        self._v13_held = ""
        # Separate the controller's hold torque from the unconfirmed object record.
        self._release_pending = ""
        self._v13_close_inhibited = False
        self._v13_last_block_reason = ""
        self._v13_contact_lost_ticks = 0
        self._v13_relief_seq = -1
        self._v13_relief_steps = 0
        self._v13_last_warn_mono = 0.0
        self._vs_prev_grip_fb_deg: float | None = None
        self._vs_close_stall_ticks: int = 0
        self.gripper_force = RSGripperForceController(
            closed_deg=self.robot_cfg.end_effector.closed_deg,
            open_deg=self.robot_cfg.end_effector.open_deg,
        )

        # 3. Safety input adapter (Linux evdev keyboard)
        self.keyboard_adapter: SafetyInputAdapter | None = (
            keyboard_adapter
            if keyboard_adapter is not None
            else (EvdevKeyboardSafetyAdapter() if enable_keyboard_evdev else None)
        )

        # 4. Runtime state & locks (reentrant lock prevents request_safe_home -> get_safety_status deadlock)
        self._state_lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._assembly_busy = False
        self._stop_evt = threading.Event()
        self._estop_event = threading.Event()
        self._estop_req_source = ""
        self._mode = ControlMode.STANDBY_ZERO
        self._estop_latched = False
        self._estop_source = ""
        self._watchdog_tripped = False
        self._deadman_required = False
        self._deadman_pressed = False
        self._bus_released = False
        self._can_operation = ""
        self._can_last_finished = ""
        self._can_original_ifindex = None
        self._can_recovery = ""
        self._can_error = ""
        self._can_fault_homing_triggered = False
        self._tactile_guard_active = False
        self._osc_q_null_ref = np.zeros(6, dtype=np.float64)
        self._lease = LeaseInfo(robot_id=self.robot_id)

        self._q_cmd = np.zeros(6, dtype=np.float64)
        self._dq_prev_send = np.zeros(6, dtype=np.float64)
        self._ddq_des_filt = np.zeros(6, dtype=np.float64)
        self._dq_lpf = np.zeros(6, dtype=np.float64)
        self._q_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=40)
        self._gripper_cmd_deg = self.robot_cfg.end_effector.open_deg
        self._gripper_direct_target_deg: float | None = None
        self._gripper_direct_rate_deg_s: float = 360.0
        self._last_cmd_rx_mono = 0.0
        self._last_cmd_hb_seq = -1
        self._state_seq = 0
        self._perf_step_ms: deque[float] = deque(maxlen=256)
        self._perf_last_log_mono = time.monotonic()
        self._perf_ticks = 0

        # Homing trajectory state
        self._home_start_q = np.zeros(6, dtype=np.float64)
        self._home_start_gripper_deg = 0.0
        self._home_target_gripper_deg = 0.0
        self._tiered_gap = None
        self._tactile_history = []
        self._tactile_incident = None
        self._home_gripper_blocked = False
        self._pivot_gripper_blocked = False
        self._home_start_t = 0.0
        self._home_duration_s = 3.0
        self._home_settle_since = 0.0
        self._home_disable_on_done = False
        self._home_segments: list[tuple[np.ndarray, np.ndarray, float]] = []
        self._home_seg_idx = 0
        self._home_seg_start_t = 0.0
        self._m6_logged_latched = False
        self._ft_runaway_accum_s = 0.0
        self._ft_fast_runaway_accum_s = 0.0
        self._ft_last_guard_reason = ""
        self._imp_runaway_accum_s = 0.0
        self._imp_fast_runaway_accum_s = 0.0
        self._imp_last_guard_reason = ""
        self._imp_perf_pos_err_max_mm = 0.0
        self._imp_perf_rot_err_max_deg = 0.0
        self._imp_perf_f_max_n = 0.0
        self._imp_perf_m_max_nm = 0.0
        self._imp_perf_dq_max_rad_s = 0.0
        self._imp_perf_tau_max_nm = 0.0
        self._imp_perf_sat_ticks = 0
        self._pivot_last_guard_reason = ""
        self._pivot_perf_act_err_max_mm = 0.0
        self._pivot_perf_cmd_err_max_mm = 0.0
        self._pivot_perf_act_err_samples: list[float] = []
        self._pivot_perf_vel_scale_min = 1.0
        self._pivot_perf_dq_max_rad_s = 0.0
        self._pivot_perf_tau_max_nm = 0.0
        self._pivot_perf_sat_ticks = 0
        self._calib_vel_spike_ticks = 0
        self._can_stale_ticks = 0
        self._transient_can_freeze = False
        self._dynamic_transient_hold_count = 0
        self._last_can_freeze_log_mono = 0.0
        self._saved_gc_threshold: tuple[int, int, int] | None = None
        self._last_idle_gc_mono = time.monotonic()
        self._trim_probe: dict[str, Any] | None = None
        self._trim_probe_last_result: dict[str, Any] = {
            "ok": False,
            "active": False,
            "done": False,
            "aborted": False,
            "reason": "idle",
        }
        self._wall_brake_probe: dict[str, Any] | None = None
        self._wall_brake_probe_last_result: dict[str, Any] = {
            "ok": False,
            "active": False,
            "done": False,
            "aborted": False,
            "reason": "idle",
            "phase": "idle",
        }

        # SHM channels (created on start)
        self.shm_state: ShmStateChannel | None = None
        self.shm_cmd: ShmCommandChannel | None = None
        self.shm_tactile: ShmTactileChannel | None = None
        self.shm_world: ShmWorldChannel | None = None

        # Threads
        self._ctrl_thread: threading.Thread | None = None
        self._rpc_thread: threading.Thread | None = None
        self._rpc_sock: socket.socket | None = None
        self._last_state = JointState(robot_id=self.robot_id, arm_group=self.robot_cfg.arm_group)

    # ── Safety event handler (<2 ms from evdev) ───────────────────────────
    def _on_safety_event(self, evt: SafetyEvent) -> None:
        if evt.kind == "estop":
            self._estop_req_source = f"{evt.source}:{evt.key_name}"
            self._estop_event.set()
            self.trigger_estop(source=f"{evt.source}:{evt.key_name}")
        elif evt.kind == "safe_home":
            self.request_safe_home(disable_on_done=False)
        elif evt.kind == "deadman_down":
            with self._state_lock:
                self._deadman_pressed = True
        elif evt.kind == "deadman_up":
            with self._state_lock:
                self._deadman_pressed = False

    def trigger_estop(self, source: str = "rpc") -> SafetyStatus:
        """Immediate high-damping stop -> HOLD_GRAVITY latch (never cuts torque mid-air)."""
        self._estop_req_source = source
        self._estop_event.set()
        with self._state_lock:
            if not self._estop_latched:
                self._safety_fault_epoch = time.monotonic_ns()
                self._reset_feedback_window.clear()
            if (not self._estop_latched and not source.startswith("right_wall")
                    and self._wall_fault_details.get("reason") != source):
                self._wall_fault_details = {"reason": source}
            if not self._estop_latched and self.backend.enabled and self._record_until is None:
                self._record_until = (self._state_seq + 40, source)
            if self._mode == ControlMode.SAFE_HOMING:
                self._home_status, self._home_error = "failed", source
            if self._estop_latched:
                if source != self._estop_source and source not in self._secondary_faults:
                    self._secondary_faults.append(source)
                return self.get_safety_status()
            self._estop_latched = True
            self._estop_source = source
            self._mode = ControlMode.ESTOP_LATCHED
            self._lease = LeaseInfo(robot_id=self.robot_id)
            self._v13_held = ""
            self._release_pending = ""
            self._v13_close_inhibited = False
            self._v13_last_block_reason = ""
            self._v13_contact_lost_ticks = 0
            self._v13_relief_seq = -1
            self._v13_relief_steps = 0
            self.tactile_guard.reset_v13_contact_state()
            self._gripper_direct_target_deg = None
            if not self._bus_released:
                try:
                    fb = self.backend.read_feedback()
                except Exception:
                    fb = None
                if fb is not None and fb.can_ok and np.isfinite(fb.q_act).all():
                    self._q_cmd = fb.q_act.copy()
                if fb is not None and fb.can_ok and math.isfinite(fb.gripper_deg):
                    self._gripper_cmd_deg = float(fb.gripper_deg)
            self._dq_prev_send[:] = 0.0
            self._ft_runaway_accum_s = 0.0
            self._ft_fast_runaway_accum_s = 0.0
            self._imp_runaway_accum_s = 0.0
            self._imp_fast_runaway_accum_s = 0.0
            self._calib_vel_spike_ticks = 0
            if self._trim_probe is not None:
                self._trim_probe = None
                self._trim_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": f"estop_latched:{source}",
                }
            if self._wall_brake_probe is not None:
                self._wall_brake_probe = None
                self._wall_brake_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": f"estop_latched:{source}",
                    "phase": "aborted",
                }
            self.teleop_guard.trigger_local_disarm()
            self.osc.reset()
            self.cart_imp.reset()
            self.tcp_pivot.reset()
            self.gripper_force.release()
        active_ctx = self._lease_diag_ctx.get(self._lease.lease_id) or capture_log_context()
        self._incidents.trigger_incident(
            reason_code="estop_latched",
            subsystem="rt_daemon",
            summary=f"E-Stop latched (source={source}, mode=ESTOP_LATCHED)",
            severity="CRITICAL",
            details={"source": source, "robot_id": self.robot_id, "fault_details": dict(self._wall_fault_details)},
            diag_ctx=active_ctx,
        )
        log_hub_event(
            "rt_daemon",
            "estop_latched",
            level="WARNING",
            summary=f"E-Stop latched (source={source}, mode=ESTOP_LATCHED)",
            reason_code="estop_latched",
            incident_id=self._incidents.active_incident_id(),
            data={
                "source": source,
                "robot_id": self.robot_id,
                "fault_details": dict(self._wall_fault_details),
            },
            **{k: active_ctx[k] for k in ("trace_id", "op_id", "run_id", "node_id", "plugin_id") if k in active_ctx},
        )
        return self.get_safety_status()

    def _reset_blockers(self, fb, checks=None):
        if not (self._estop_latched or self.supervisor.latched):
            return []
        real = isinstance(self.backend, RealB601RSBackend)
        if not real and not self._estop_source.startswith("right_wall"):
            return []
        reasons = []

        def require(label, ok, message):
            if checks is not None:
                checks[label] = bool(ok)
            if not ok:
                reasons.append(message)

        require("CAN 总线可用", not (self._bus_released or self._can_error),
                "请先恢复总线，核实位置后手动复位")
        fresh = fb is not None and fb.can_ok and (not real or self.backend.can_feedback_fresh)
        require("七轴反馈有效", fresh, "七轴反馈不完整或已过期")
        if real:
            if self._feedback_jump_ids:
                require("跳变后独立位置复核", fresh and not self.backend.enabled,
                        f"关节反馈跳变 {self._feedback_jump_ids}，须现场核实姿态并在可靠支撑下确认阻尼失能，重新读取七轴位置")
            window = self._reset_feedback_window
            age = .05 if self.backend.enabled else 1.
            stable = (fresh and len(window) >= 2 and window[-1][0] - window[0][0] >= .20
                      and 0 <= time.monotonic() - window[-1][0] <= age
                      and np.max(np.abs(np.r_[fb.q_act, np.deg2rad(fb.gripper_deg)] - window[0][1])) <= .005)
            require("位置连续稳定 200 ms", stable, "请等待七轴反馈和位置连续稳定至少 200 ms 后手动复位")
        still = (fresh and np.isfinite(fb.gripper_deg) and np.isfinite(fb.tau_act).all()
                 and self._is_motionless(fb))
        require("机械臂静止", still, "请确认整机已静止且七轴反馈正常")
        return reasons

    def clear_estop(self) -> SafetyStatus:
        with self._model_lock, self._state_lock:
            real = isinstance(self.backend, RealB601RSBackend)
            if real and not (self._estop_latched or self.supervisor.latched):
                return self.get_safety_status()
            fb = self.backend.read_feedback() if not self._bus_released else None
            blockers = self._reset_blockers(fb)
            if blockers:
                raise RuntimeError("；".join(blockers))
            self._secondary_faults.clear()
            self._feedback_jump_ids.clear()
            self._feedback_event = {}
            self._reset_feedback_window.clear()
            self._lease = LeaseInfo(robot_id=self.robot_id)
            self._dynamic = DynamicTracker()
            self._last_cmd_hb_seq = -1
            self._home_status, self._home_error = "idle", ""
            self._home_segments.clear()
            self._home_settle_since = 0.
            self._gripper_direct_target_deg = None
            self.gripper_force.release()
            self._ddq_des_filt.fill(0.)
            self._dq_lpf.fill(0.)
            self._q_hist.clear()
            if self._estop_latched or self.supervisor.latched:
                self._safety_fault_epoch = time.monotonic_ns()
            self._estop_latched = False
            self._estop_event.clear()
            self._estop_req_source = ""
            self._estop_source = ""
            self._wall_fault_details = {}
            self._v13_held = ""
            self._release_pending = ""
            self._v13_close_inhibited = False
            self._v13_last_block_reason = ""
            self._v13_contact_lost_ticks = 0
            self._v13_relief_seq = -1
            self._v13_relief_steps = 0
            self.tactile_guard.reset_v13_contact_state()
            self._watchdog_tripped = False
            self._can_fault_homing_triggered = False
            self._m6_logged_latched = False
            self._ft_runaway_accum_s = 0.0
            self._ft_fast_runaway_accum_s = 0.0
            self._ft_last_guard_reason = ""
            self._imp_runaway_accum_s = 0.0
            self._imp_fast_runaway_accum_s = 0.0
            self._imp_last_guard_reason = ""
            self._calib_vel_spike_ticks = 0
            self._can_stale_ticks = 0
            self._transient_can_freeze = False
            self.can_monitor.consecutive = 0
            self.supervisor.clear_fault()
            self.gmo.reset()
            self.osc.reset()
            self.cart_imp.reset()
            self.tcp_pivot.reset()
            if not self._bus_released and not isinstance(self.backend, RealB601RSBackend):
                try:
                    self.backend.clear_faults()
                except Exception as exc:
                    log_hub_event("rt_daemon", "clear_faults_warn", level="WARNING", summary=str(exc), exc=exc)
                fb = self.backend.read_feedback()
                self._q_cmd = fb.q_act.copy()
                self._gripper_cmd_deg = float(fb.gripper_deg)
                self._dq_prev_send[:] = 0.0
            elif not self._bus_released:
                # Preserve the healthy bus session and hold the newly measured pose.
                assert fb is not None
                self._q_cmd = fb.q_act.copy()
                self._gripper_cmd_deg = float(fb.gripper_deg)
                self._dq_prev_send[:] = 0.0
            self._mode = ControlMode.HOLD_GRAVITY if self.backend.enabled else ControlMode.STANDBY_ZERO
        log_hub_event("rt_daemon", "estop_cleared", level="INFO", summary=f"E-Stop cleared -> mode={self._mode.name}")
        return self.get_safety_status()

    def release_bus(self, *, operation: str, setup: bool = False) -> SafetyStatus:
        """A single client holds a live operation from release through final close."""
        with self._state_lock:
            if not operation or not owner_alive(operation) or operation == self._can_last_finished:
                raise RuntimeError("CAN 维护请求已失效")
            if self._can_operation == operation:
                return self.get_safety_status()
            if self.backend.enabled or self._bus_released or self._assembly_busy or self._lease.lease_id:
                raise RuntimeError("总线正在诊断、标定、使能或控制中")
            if self._estop_latched or self.supervisor.latched or self._stop_evt.is_set():
                raise RuntimeError("安全锁定或服务停止中，禁止维护 CAN")
            if not setup and isinstance(self.backend, RealB601RSBackend):
                if self._can_error:
                    raise RuntimeError("请先在电机页初始化 CAN")
        if not setup and isinstance(self.backend, RealB601RSBackend):
            self.backend.verify_link()
        with self._state_lock:
            if not operation or not owner_alive(operation) or operation == self._can_last_finished:
                raise RuntimeError("CAN 维护请求已失效")
            if self._can_operation == operation:
                return self.get_safety_status()
            if self.backend.enabled or self._bus_released or self._assembly_busy or self._lease.lease_id:
                raise RuntimeError("总线正在诊断、标定、使能或控制中")
            if self._estop_latched or self.supervisor.latched or self._stop_evt.is_set():
                raise RuntimeError("安全锁定或服务停止中，禁止维护 CAN")
            self._can_original_ifindex = None if setup else getattr(self.backend, "can_ifindex", None)
            self.backend.release_bus()
            self._bus_released = True
            self._can_operation = operation
            self._can_recovery = "maintenance"
            self._mode = ControlMode.STANDBY_ZERO
            threading.Thread(target=self._watch_maintenance, args=(operation, setup),
                             daemon=True, name="rebot-can-owner").start()
            return self.get_safety_status()

    def _watch_maintenance(self, operation: str, setup: bool) -> None:
        while not self._stop_evt.wait(.25):
            with self._state_lock:
                if self._can_operation != operation:
                    return
                if owner_alive(operation):
                    continue
                # A lost caller cannot confirm a setup or an adapter change.
                try:
                    self.reacquire_bus(operation=operation, failed_setup=setup, orphan=True)
                except Exception as exc:
                    log_hub_event("rt_daemon", "can_recovery_failed", level="WARNING",
                                  summary=str(exc), data={"operation": operation})
                return

    def reacquire_bus(self, *, operation: str, failed_setup: bool = False,
                      expected_ifindex: int | None = None, orphan: bool = False) -> SafetyStatus:
        with self._state_lock:
            if not operation or operation != self._can_operation or not self._bus_released:
                raise RuntimeError("CAN 维护编号不匹配或操作已结束")
            if self.backend.enabled or self._stop_evt.is_set() or self._lease.lease_id or self._assembly_busy:
                raise RuntimeError("CAN 总线正在使用或服务正在停止")
            try:
                if failed_setup:
                    self._can_error = "CAN 初始化未完成，请重试"
                else:
                    if orphan and (self._estop_latched or self.supervisor.latched):
                        raise RuntimeError("安全锁定中，禁止自动恢复 CAN")
                    if isinstance(self.backend, RealB601RSBackend) and self.robot_cfg.can_channel == "can0":
                        if not can_link._idle():
                            raise RuntimeError(can_link.MESSAGES["busy"])
                        if self._can_original_ifindex is not None:
                            expected_ifindex = self._can_original_ifindex
                        if expected_ifindex is None or self.backend.verify_link() != expected_ifindex:
                            raise RuntimeError("CAN 设备已更换，请重新初始化")
                    self.backend.reacquire_bus()
                    if expected_ifindex is not None and getattr(self.backend, "can_ifindex", None) != expected_ifindex:
                        self.backend.release_bus()
                        raise RuntimeError("CAN 设备已更换，请重新初始化")
                    self._can_error = ""
                    self._dq_lpf[:] = 0.0
                    self._q_hist.clear()
            except Exception as exc:
                self._can_error = str(exc) or "CAN 连接失败"
                raise
            finally:
                self._bus_released = False
                self._can_last_finished = operation
                self._can_operation = ""
                self._can_recovery = "retry" if self._can_error else ("recovered" if orphan else "")
        return self.get_safety_status()

    def enable_motors(self) -> SafetyStatus:
        if isinstance(self.backend, RealB601RSBackend) and not self.backend.enabled:
            self.backend.verify_link()
        with self._state_lock:
            if self._assembly_busy:
                raise RuntimeError("Hardware assembly update in progress")
            if self._estop_latched or self._estop_event.is_set():
                raise RuntimeError("Cannot enable while E-Stop is latched; clear_estop first")
            if self._bus_released or self._can_error:
                raise RuntimeError("CAN 总线未就绪或正在维护，请先在电机页检查连接")
            if self.supervisor.latched or self._feedback_jump_ids:
                raise RuntimeError("M6 或关节位置异常未解除，请核实现场后手动复位")
            if isinstance(self.backend, RealB601RSBackend) and self.backend.enabled:
                return self.get_safety_status()
            if not self.backend.bus_connected:
                self.backend.reacquire_bus()
            if isinstance(self.backend, RealB601RSBackend):
                self.backend._rt_owned = True
                self.backend.right_wall = self.right_wall
            self._set_scope(MotionSafetyScope.NORMAL)
            try:
                self.backend.enable()
            except Exception as exc:
                log_hub_event(
                    "rt_daemon",
                    "enable_failed",
                    level="WARNING",
                    summary=f"Enable motors failed on {self.robot_id}: {exc}",
                    data={"robot_id": self.robot_id, "error": str(exc)},
                )
                raise
            if self._estop_event.is_set():
                self.backend.disable(force=True)
                self._estop_latched = True
                self._estop_source = self._estop_req_source or "estop_during_enable"
                self._mode = ControlMode.ESTOP_LATCHED
                raise RuntimeError("使能过程中收到急停，已立即失能并锁定")
            fb = self.backend.read_feedback()
            if isinstance(self.backend, RealB601RSBackend) and (not fb.can_ok or not self.backend.can_feedback_fresh):
                self.trigger_estop("使能时七轴反馈异常或过期")
                raise RuntimeError("使能时七轴反馈异常，已触发急停")
            self._home_status, self._home_error = "idle", ""
            self._q_cmd = fb.q_act.copy()
            self._dq_prev_send[:] = 0.0
            self._dq_lpf[:] = 0.0
            self._q_hist.clear()
            self._gripper_direct_target_deg = None
            self._gripper_cmd_deg = fb.gripper_deg
            self._v13_held = ""
            self._release_pending = ""
            self._v13_close_inhibited = False
            self._v13_last_block_reason = ""
            self._v13_contact_lost_ticks = 0
            self._v13_relief_seq = -1
            self._v13_relief_steps = 0
            self.tactile_guard.reset_v13_contact_state()
            self._osc_q_null_ref = fb.q_act.copy()
            self._can_fault_homing_triggered = False
            self._ft_runaway_accum_s = 0.0
            self._ft_fast_runaway_accum_s = 0.0
            self._ft_last_guard_reason = ""
            self._imp_runaway_accum_s = 0.0
            self._imp_fast_runaway_accum_s = 0.0
            self._imp_last_guard_reason = ""
            self._calib_vel_spike_ticks = 0
            self._can_stale_ticks = 0
            self._transient_can_freeze = False
            self.can_monitor.consecutive = 0
            self.dyn.reset_gravity_ramp()
            self.gmo.reset()
            self.osc.reset()
            self.cart_imp.reset()
            self.tcp_pivot.reset()
            self.gripper_force.release()
            self._mode = ControlMode.HOLD_GRAVITY
        log_hub_event(
            "rt_daemon",
            "motors_enabled",
            level="INFO",
            summary=f"Motors enabled on {self.robot_id} -> HOLD_GRAVITY",
            data={"robot_id": self.robot_id, "q_init_rad": [round(float(x), 4) for x in self._q_cmd]},
        )
        return self.get_safety_status()

    def disable_motors(self, *, confirm_viscous_disable: bool = False) -> SafetyStatus:
        """Tiered drop-proof disable: direct if near zero, else safe-home or confirmed viscous brake."""
        do_direct_disable = False
        with self._state_lock:
            if not self.backend.enabled:
                self._mode = ControlMode.STANDBY_ZERO
                self._v13_held = ""
                self._release_pending = ""
                self._v13_close_inhibited = False
                self._v13_last_block_reason = ""
                self._v13_contact_lost_ticks = 0
                self._v13_relief_seq = -1
                self._v13_relief_steps = 0
                self.tactile_guard.reset_v13_contact_state()
                self._calibration_home_inhibit = False
                self._set_scope(MotionSafetyScope.NORMAL)
                return self.get_safety_status()
            fb = None
            try:
                fb = self.backend.read_feedback()
            except Exception:
                fb = None
            elevated = (
                fb is None or not fb.can_ok or bool(self._feedback_jump_ids)
                or not np.isfinite(fb.q_act).all()
                or float(np.max(np.abs(fb.q_act))) > 0.12
            )
            gravity_stale = bool(
                isinstance(self.backend, RealB601RSBackend)
                and self.robot_cfg.calibration_status.gravity_stale
            )
            locked = bool(self._estop_latched or self.supervisor.latched)
            if not elevated:
                do_direct_disable = True
            elif locked:
                if not confirm_viscous_disable:
                    raise RuntimeError(
                        "viscous_disable_confirm_required: 机械臂处于抬起状态且存在急停/M6故障锁定，"
                        "无法自动安全归零；请先人工可靠托住机械臂，再确认执行防摔阻尼失能"
                    )
                do_direct_disable = True
        if not do_direct_disable:
            try:
                return self.request_safe_home(
                    disable_on_done=True,
                    max_vel_rad_s=0.30 if gravity_stale else 0.40,
                )
            except RuntimeError as exc:
                if not confirm_viscous_disable:
                    raise RuntimeError(
                        f"viscous_disable_confirm_required: {exc}；请先人工可靠托住机械臂，再确认执行防摔阻尼失能"
                    ) from exc
                do_direct_disable = True
        with self._state_lock:
            if do_direct_disable:
                self._lease = LeaseInfo(robot_id=self.robot_id)
                self._v13_held = ""
                self._release_pending = ""
                self.tcp_pivot.reset()
                self.cart_imp.reset()
                self.osc.reset()
                self.gripper_force.release()
                self._trim_probe = None
                if self._wall_brake_probe is not None:
                    self._wall_brake_probe = None
                    self._wall_brake_probe_last_result = {
                        "ok": False,
                        "active": False,
                        "done": True,
                        "aborted": True,
                        "reason": "motors_disabled",
                        "phase": "aborted",
                    }
        if do_direct_disable:
            # Run 500ms drop-proof viscous braking outside _state_lock so evdev E-Stop is never blocked.
            self.backend.disable(force=False)
            with self._state_lock:
                self._reset_feedback_window.clear()
                self._mode = ControlMode.STANDBY_ZERO
                self._v13_held = ""
                self._release_pending = ""
                self._v13_close_inhibited = False
                self._v13_last_block_reason = ""
                self._v13_contact_lost_ticks = 0
                self._v13_relief_seq = -1
                self._v13_relief_steps = 0
                self.tactile_guard.reset_v13_contact_state()
                self._calibration_home_inhibit = False
                self._set_scope(MotionSafetyScope.NORMAL)
            log_hub_event(
                "rt_daemon",
                "motors_disabled",
                level="INFO",
                summary=f"Motors disabled on {self.robot_id} (confirm_viscous={confirm_viscous_disable})",
            )
        return self.get_safety_status()

    def _plan_safe_home_waypoints(self, q_start: np.ndarray, check_wall: bool) -> list[np.ndarray] | None:
        """Plan direct retreat waypoint from q_start back to zero (right-wall restriction removed)."""
        return [np.zeros(6, dtype=np.float64)]

    def _home_leg_ok(self, a, b, speed):
        return True

    def request_safe_home(self, disable_on_done: bool = True, max_vel_rad_s: float = .40) -> SafetyStatus:
        try:
            return self._start_safe_home(disable_on_done, max_vel_rad_s)
        except (ValueError, RuntimeError) as exc:
            with self._state_lock:
                if self._mode != ControlMode.SAFE_HOMING and not isinstance(exc, HomeInProgress):
                    self._home_status, self._home_error = "failed", str(exc)
            raise RuntimeError(str(exc)) from exc

    def _start_safe_home(self, disable_on_done: bool = True, max_vel_rad_s: float = 0.40) -> SafetyStatus:
        with self._state_lock:
            if self._estop_latched or self._estop_event.is_set() or self.supervisor.latched:
                raise RuntimeError("保护已锁存，禁止自动归位，请先排查现场与反馈并手动复位急停")
            if isinstance(self.backend, RealB601RSBackend):
                if self._home_status == "planning":
                    raise HomeInProgress("归位正在预检，请等待当前结果")
                if self._mode == ControlMode.SAFE_HOMING:
                    # Joining a running home must never restart the trajectory, erase a
                    # tactile stop, or cancel an earlier request to disable on arrival.
                    if not self.backend.enabled or not self.backend.read_feedback().can_ok or self._feedback_jump_ids:
                        raise RuntimeError("归位中七轴反馈异常，无法确认请求")
                    self._home_disable_on_done |= bool(disable_on_done)
                    return self.get_safety_status()
            self._home_final_deg = None
            self._home_grip_reason = ""
            if not self.backend.enabled:
                self._mode = ControlMode.STANDBY_ZERO
                self._home_status, self._home_error = "idle", ""
                self._calibration_home_inhibit = False
                self._set_scope(MotionSafetyScope.NORMAL)
                if isinstance(self.backend, RealB601RSBackend):
                    raise RuntimeError("机械臂未使能，归位未启动")
                return self.get_safety_status()
            else:
                fb = self.backend.read_feedback()
                is_real = isinstance(self.backend, RealB601RSBackend)
                gravity_stale = bool(is_real and self.robot_cfg.calibration_status.gravity_stale)
                if is_real and not fb.can_ok:
                    raise RuntimeError("homing:CAN 反馈异常或过期，禁止自动归位（请先确认总线正常或人工托举后阻尼失能）")
                if self.supervisor.latched:
                    raise RuntimeError("right_wall_or_m6:M6 保护未解除，禁止自动归位")
                check_wall = False
                if is_real and (not self._is_motionless(fb) or self._feedback_jump_ids):
                    raise RuntimeError("归位前须确认七轴位置可信且机械臂静止")
                epoch = self._safety_fault_epoch
                planning_lease = self._lease.lease_id
                start = fb.q_act.copy()
                self._home_status, self._home_error = "planning", ""

        # Do not stall the real-time loop during waypoint search.
        vel = max(.05, min(.30 if gravity_stale else .50, float(max_vel_rad_s)))
        waypoints = self._plan_safe_home_waypoints(start, check_wall)
        if waypoints is None:
            raise RuntimeError("归位路径规划失败，禁止自动归位")
        with self._state_lock:
            if (self._safety_fault_epoch != epoch or self._estop_latched or self._estop_event.is_set()
                    or (self._lease.lease_id and self._lease.lease_id != planning_lease)
                    or self.supervisor.latched or not self.backend.enabled):
                raise RuntimeError("归位预检期间保护状态已变化")
            if is_real:
                fb = self.backend.read_feedback()
                if (not fb.can_ok or not self._is_motionless(fb) or self._feedback_jump_ids
                        or np.max(np.abs(fb.q_act - start)) > .005):
                    raise RuntimeError("归位起点变化或反馈不可信，需重新检查")
            self._home_start_q = fb.q_act.copy()
            self._home_start_gripper_deg = float(fb.gripper_deg)
            self._home_j7_window.clear()
            self._home_j7_lpf = 0.0
            self._home_gap = self._home_sample = None
            self._home_recovering = False
            if self._v13_held or self._release_pending or self.tactile_guard.session:
                sess = self.tactile_guard.session
                active_settled_hold = bool(
                    sess is not None
                    and sess.phase in ("HOLDING", "HANDOVER_WAIT")
                    and sess.settled >= 3
                )
                if self._tactile_unloaded_verified() and not active_settled_hold:
                    self._v13_held = ""
                    self._release_pending = ""
                    self._v13_close_inhibited = False
                    self._v13_last_block_reason = ""
                    self._tiered_gap = None
                    self._home_grip_reason = ""
                    self.tactile_guard.reset_v13_contact_state()
                else:
                    self._home_grip_reason = "held"
            elif self._v13_close_inhibited:
                # Auto-clear stale failed-pick close inhibit when sensors verify an empty unloaded jaw.
                if self._tactile_unloaded_verified():
                    self._v13_close_inhibited = False
                    self._v13_last_block_reason = ""
                    self._tiered_gap = None
                    self._home_grip_reason = ""
                    self.tactile_guard.reset_v13_contact_state()
                else:
                    self._home_grip_reason = self._v13_last_block_reason or "inhibited"
            else:
                self._tiered_gap = None
                self.tactile_guard.reset_v13_contact_state()
            self._home_gripper_blocked = bool(self._home_grip_reason)
            self._home_target_gripper_deg = (
                self.ee_adapter.clamp_command(float(self.robot_cfg.end_effector.closed_deg))
                if self.tactile_guard.require_verified
                else 0.0
            )
            self._q_cmd = fb.q_act.copy()
            self._gripper_cmd_deg = self._home_start_gripper_deg
            # Restore nominal MIT gains so homing never runs on floppy calibration low-Kp.
            self.gain_sched.set_targets(self._nominal_kp, self._nominal_kd_near, self._nominal_kd_far)
            # Build smooth multi-segment trajectory (cover arm J1..J6 and gripper J7 -> 0.0 deg)
            segments: list[tuple[np.ndarray, np.ndarray, float]] = []
            q_prev_seg = fb.q_act.copy()
            for q_next in waypoints:
                seg_disp = float(np.max(np.abs(q_next - q_prev_seg)))
                seg_dur = max(.35 if seg_disp > .02 else .15, 1.5 * seg_disp / vel)
                segments.append((q_prev_seg, q_next.copy(), seg_dur))
                q_prev_seg = q_next.copy()
            self._home_segments = segments
            self._home_seg_idx = 0
            grip_disp_deg = abs(self._home_start_gripper_deg - self._home_target_gripper_deg)
            grip_dur = (1.5 * grip_disp_deg / 110.0) if grip_disp_deg > 2.0 else 0.0
            arm_total_dur = sum(d for _, _, d in segments)
            self._home_duration_s = (
                max(0.6, arm_total_dur, grip_dur)
                if (any(float(np.max(np.abs(q2 - q1))) > 0.02 for q1, q2, _ in segments) or grip_disp_deg > 2.0)
                else 0.15
            )
            self._home_start_t = time.monotonic()
            self._home_seg_start_t = self._home_start_t
            self._home_settle_since = 0.0
            self._home_disable_on_done = bool(disable_on_done)
            self._calibration_home_inhibit = False
            if self._trim_probe is not None:
                self._trim_probe = None
                self._trim_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": "safe_home_requested",
                }
            if self._wall_brake_probe is not None:
                self._wall_brake_probe = None
                self._wall_brake_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": "safe_home_requested",
                    "phase": "aborted",
                }
            self._lease = LeaseInfo(robot_id=self.robot_id)
            self.tcp_pivot.reset()
            self.gripper_force.release()
            self._home_status, self._home_error = "running", ""
            self._mode = ControlMode.SAFE_HOMING
        log_hub_event(
            "rt_daemon",
            "safe_home_requested",
            level="INFO",
            summary=f"Safe home requested (disable_on_done={disable_on_done}, mode={self._mode.name}, segments={len(self._home_segments)})",
            data={
                "disable_on_done": disable_on_done,
                "max_vel_rad_s": max_vel_rad_s,
                "start_gripper_deg": round(self._home_start_gripper_deg, 1),
                "duration_s": round(self._home_duration_s, 2),
                "segments": len(self._home_segments),
            },
        )
        return self.get_safety_status()

    @property
    def _guarded(self):
        return self._motion_scope == MotionSafetyScope.CALIBRATION

    def _set_scope(self, scope):
        self._motion_scope = scope
        self._wall_status = (None, "", None, "")
        model = getattr(self.backend, "model", None)
        if model is not None and hasattr(model, "geom"):
            try:
                model.geom("right_wall_340mm").rgba[3] = 0.
            except KeyError:
                pass  # legacy simulation assets

    def _update_motion_filter(self, fb: Any, dt_s: float, now_mono: float) -> None:
        if not (np.isfinite(fb.q_act).all() and np.isfinite(fb.dq_act).all()):
            return
        alpha = min(1.0, max(0.03, float(dt_s) / 0.08))
        self._dq_lpf = (1.0 - alpha) * self._dq_lpf + alpha * fb.dq_act
        self._q_hist.append((now_mono, fb.q_act.copy()))
        cutoff = now_mono - 0.20
        while len(self._q_hist) > 1 and self._q_hist[0][0] < cutoff:
            self._q_hist.popleft()

    def _has_motion_window(self) -> bool:
        return len(self._q_hist) >= 3 and (self._q_hist[-1][0] - self._q_hist[0][0]) >= 0.05

    def _is_motionless(
        self,
        fb: Any,
        *,
        max_disp_rad: float = 0.005,
        max_dq_lpf: float = 0.08,
        max_dq_raw: float = 0.30,
    ) -> bool:
        if not (np.isfinite(fb.q_act).all() and np.isfinite(fb.dq_act).all()):
            return False
        if float(np.max(np.abs(fb.dq_act))) > max_dq_raw:
            return False
        if self._has_motion_window():
            disp = float(np.max(np.abs(fb.q_act - self._q_hist[0][1])))
            return disp <= max_disp_rad and float(np.max(np.abs(self._dq_lpf))) <= max_dq_lpf
        return float(np.max(np.abs(fb.dq_act))) <= 0.06

    def _wall_dq_for_predict(self, fb: Any) -> np.ndarray:
        if self._has_motion_window():
            # Preserve instant single-tick E-Stop protection for real fast motion (>0.25 rad/s)
            # while filtering zero-mean RS stationary encoder velocity jitter (0.03-0.22 rad/s).
            return np.where(np.abs(fb.dq_act) > 0.25, fb.dq_act, self._dq_lpf)
        return fb.dq_act

    def _begin_scope(self, scope):
        if self._mode == ControlMode.SAFE_HOMING or self._trim_probe is not None or self._wall_brake_probe is not None:
            raise RuntimeError("运动尚未结束")
        if self._guarded and scope != MotionSafetyScope.CALIBRATION:
            fb = self.backend.read_feedback()
            if self._lease.lease_id or not self._is_motionless(fb):
                raise RuntimeError("受保护任务尚未停止")
        if scope == MotionSafetyScope.CALIBRATION:
            fb = self.backend.read_feedback()
            if not fb.can_ok or not np.isfinite(fb.q_act).all() or not np.isfinite(fb.dq_act).all():
                raise RuntimeError("起点关节反馈不可用或包含非有限值")
        self._set_scope(scope)

    def acquire_lease(self, holder: str, mode: ControlMode, scope=None, expected_safety_epoch=None) -> LeaseInfo:
        allowed_modes = {
            ControlMode.TRAJ_TRACK,
            ControlMode.GMO_OSC,
            ControlMode.VISUAL_SERVO,
            ControlMode.TELEOP_STREAM,
            ControlMode.POLICY_STREAM,
            ControlMode.FREE_TEACH,
            ControlMode.CARTESIAN_IMPEDANCE,
            ControlMode.TCP_PIVOT,
        }
        if mode not in allowed_modes:
            raise ValueError(f"Mode {mode.name} cannot be acquired as a motion lease")
        with self._state_lock:
            if expected_safety_epoch is not None and expected_safety_epoch != self._safety_fault_epoch:
                raise RuntimeError("标定期间保护状态已变化，禁止续跑")
            if self._estop_latched or self.supervisor.latched:
                raise RuntimeError("Cannot acquire lease while safety fault or E-Stop is latched")
            if not self.backend.enabled:
                raise RuntimeError("LazyArm: motors are disabled; call enable() before acquiring a motion lease")
            if isinstance(self.backend, RealB601RSBackend) and self.robot_cfg.calibration_status.gravity_stale:
                if (mode, holder) not in {(ControlMode.TRAJ_TRACK, "auto_gravity_sysid"),
                                         (ControlMode.TRAJ_TRACK, "auto_gravity_sysid_probe"),
                                         (ControlMode.TRAJ_TRACK, "gravity_comp_test"),
                                         (ControlMode.FREE_TEACH, "gravity_comp_test"),
                                         (ControlMode.TRAJ_TRACK, "calib_gripper_jog"),
                                         (ControlMode.TRAJ_TRACK, "teleop_jog"),
                                         (ControlMode.TRAJ_TRACK, "move_ready"),
                                         (ControlMode.TRAJ_TRACK, "teleop_ready")}:
                    raise RuntimeError("当前装配重力补偿待复核，仅允许受保护的重力验证或低速点动撤回")
            if self._lease.lease_id and self._lease.holder != holder:
                raise RuntimeError(f"Lease currently held by '{self._lease.holder}'")
            if self._lease.lease_id and motion_scope(holder, scope) == MotionSafetyScope.CALIBRATION:
                raise RuntimeError("标定运动租约已被占用，请等待当前运动结束")
            if self._home_status in ("arrived", "arm_arrived"):
                self._home_status, self._home_error = "idle", ""
            if holder in ("grasp_pick_close", "grasp_dynamic") and not self._v13_held and not self.tactile_guard.session:
                self._tactile_incident = None
                self._tiered_gap = None
            if holder in ("grasp_pick_close", "grasp_dynamic") and (self.tactile_guard.session or self._v13_held or self._release_pending):
                raise RuntimeError("触觉会话仍在持物或保护状态")
            req_scope = motion_scope(holder, scope)
            self._begin_scope(req_scope)
            self._home_status, self._home_error = "idle", ""
            if holder == "dynamic_sdp_sysid":
                self._dynamic = DynamicTracker()
                self._dynamic_transient_hold_count = 0
                self._ddq_des_filt[:] = 0.
            if holder in ("grasp_pick_close", "grasp_dynamic"):
                self._v13_held = ""
                self._v13_close_inhibited = False
                self._v13_last_block_reason = ""
                self._v13_contact_lost_ticks = 0
                self._v13_relief_steps = 0
                self.tactile_guard.reset_v13_contact_state()
            if mode != ControlMode.FREE_TEACH:
                self._gripper_direct_target_deg = None
            if mode == ControlMode.TELEOP_STREAM:
                self.teleop_guard.reset()
            now_ns = time.monotonic_ns()
            self._lease = LeaseInfo(
                lease_id=uuid.uuid4().hex[:16],
                holder=holder,
                robot_id=self.robot_id,
                mode=mode,
                acquired_ns=now_ns,
                last_heartbeat_ns=now_ns,
            )
            self._last_cmd_rx_mono = time.monotonic()
            self._last_cmd_hb_seq = -1
            self._watchdog_tripped = False
            self._dq_prev_send[:] = 0.0
            self._ft_runaway_accum_s = 0.0
            self._ft_fast_runaway_accum_s = 0.0
            self._imp_runaway_accum_s = 0.0
            self._imp_fast_runaway_accum_s = 0.0
            self._calib_vel_spike_ticks = 0
            if self._trim_probe is not None:
                self._trim_probe = None
                self._trim_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": f"lease_acquired:{holder}",
                }
            if self._wall_brake_probe is not None:
                self._wall_brake_probe = None
                self._wall_brake_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": f"lease_acquired:{holder}",
                    "phase": "aborted",
                }
            if mode == ControlMode.FREE_TEACH:
                self._ft_last_guard_reason = ""
            if mode == ControlMode.CARTESIAN_IMPEDANCE:
                prev_mode = self._mode
                fb = self.backend.read_feedback()
                self.cart_imp.set_equilibrium(fb.q_act, reset_ramp=True, clear_grav_trim=True)
                if prev_mode == ControlMode.HOLD_GRAVITY and float(np.max(np.abs(fb.dq_act[:6]))) < 0.05:
                    tau_hold = np.asarray(self._last_state.tau_cmd_nm[:6], dtype=np.float64)
                    tau_g_prev = np.asarray(self.dyn._grav_prev[:6], dtype=np.float64)
                    if (
                        np.all(np.isfinite(tau_hold))
                        and np.all(np.isfinite(tau_g_prev))
                        and float(np.max(np.abs(tau_hold))) > 0.05
                    ):
                        self.cart_imp.set_gravity_trim(0.60 * (tau_hold - tau_g_prev))
                self._imp_last_guard_reason = ""
                self._reset_imp_perf_peaks()
            if mode == ControlMode.TCP_PIVOT:
                fb = self.backend.read_feedback()
                self.tcp_pivot.set_anchor(
                    fb.q_act,
                    fb_gripper_deg=float(fb.gripper_deg),
                    start_motion=True,
                    reset_trace=True,
                    now_mono=time.monotonic(),
                )
                self._q_cmd = fb.q_act.copy()
                self._ddq_des_filt[:] = 0.0
                self._dq_prev_send[:] = 0.0
                self._pivot_last_guard_reason = ""
                self._pivot_gripper_blocked = False
                self._reset_pivot_perf_peaks()
            if mode == ControlMode.GMO_OSC:
                fb = self.backend.read_feedback()
                self._osc_q_null_ref = fb.q_act.copy()
                self.osc.reset()
            self._mode = mode
            return self._lease.model_copy()

    def release_lease(self, lease_id: str | None = None) -> SafetyStatus:
        # Serialize with the final actuator write: no old step may finish after
        # the operator's release has been acknowledged. Same order as model swaps.
        with self._model_lock, self._state_lock:
            if lease_id is None or self._lease.lease_id == lease_id:
                if self._lease.holder == "digital_twin_v15":
                    self.teleop_guard.reset()
                    if self._last_state.motors_enabled:
                        self._q_cmd = np.array(self._last_state.q_act_rad, dtype=float)
                        if not self._v13_held:
                            self._gripper_cmd_deg = self._last_state.gripper_deg
                if self._lease.holder == "calib_gripper_jog" and self._last_state.motors_enabled:
                    if math.isfinite(float(self._last_state.gripper_deg)):
                        self._gripper_cmd_deg = self._clamp_gripper_cmd(
                            self._last_state.gripper_deg, allow_calib_range=True
                        )
                self._lease = LeaseInfo(robot_id=self.robot_id)
                self._last_cmd_hb_seq = -1
                self._tactile_guard_active = False
                self._dq_prev_send[:] = 0.0
                self._ft_runaway_accum_s = 0.0
                self._ft_fast_runaway_accum_s = 0.0
                self._imp_runaway_accum_s = 0.0
                self._imp_fast_runaway_accum_s = 0.0
                self._calib_vel_spike_ticks = 0
                self._dynamic_transient_hold_count = 0
                self.cart_imp.reset()
                self._reset_imp_perf_peaks()
                self.tcp_pivot.reset()
                self._pivot_gripper_blocked = False
                self._reset_pivot_perf_peaks()
                if self.backend.enabled and not self._estop_latched:
                    self._mode = ControlMode.HOLD_GRAVITY
        return self.get_safety_status()

    def set_mit_gains(
        self,
        kp: list[float],
        kd_near: list[float],
        kd_far: list[float],
        *,
        update_nominal: bool = True,
    ) -> None:
        kp_arr = np.asarray(kp, dtype=np.float64)
        kd_n_arr = np.asarray(kd_near, dtype=np.float64)
        kd_f_arr = np.asarray(kd_far, dtype=np.float64)
        with self._state_lock:
            self.gain_sched.set_targets(kp_arr, kd_n_arr, kd_f_arr)
            if update_nominal:
                self._nominal_kp = kp_arr.copy()
                self._nominal_kd_near = kd_n_arr.copy()
                self._nominal_kd_far = kd_f_arr.copy()

    def get_calibration_runtime(self):
        from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS
        with self._state_lock:
            cfg = self.robot_cfg.mit_v15.model_dump(mode="json")
            return {"ok": True, "gravity": {k: cfg[k] for k in GRAVITY_RUNTIME_FIELDS},
                    "dynamic_tracking": tracking_config(self.robot_cfg),
                    "gravity_stale": self.robot_cfg.calibration_status.gravity_stale,
                    "gravity_verified_digest": self.robot_cfg.calibration_status.gravity_verified_digest,
                    "kp": self.gain_sched.kp_target.tolist(), "kd_near": self.gain_sched.kd_near.tolist(),
                    "kd_far": self.gain_sched.kd_far.tolist()}

    def start_gravity_trim_probe(
        self,
        q_target: list[float],
        direction: int = 1,
        *,
        creep_speed_rad_s: float = 0.050,
        settle_timeout_s: float = 1.6,
        capture_s: float = 0.35,
        overshoot_rad: float = 0.015,
        capture_window_rad: float = 0.010,
        max_dev_rad: float = 0.09,
        kp_probe: list[float] | None = None,
        kd_probe: list[float] | None = None,
        expected_safety_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Start a non-blocking 200 Hz monotonic constant-velocity PI gravity probe in HOLD_GRAVITY."""
        qt = np.asarray(q_target, dtype=np.float64).reshape(-1)
        if qt.size != 6 or not np.all(np.isfinite(qt)):
            return {"ok": False, "error": "invalid_q_target"}
        sgn = 1 if int(direction) >= 0 else -1
        kp_arr = np.asarray(
            kp_probe if kp_probe is not None else [45.0, 55.0, 55.0, 22.0, 20.0, 15.0],
            dtype=np.float64,
        ).reshape(-1)
        kd_arr = np.asarray(
            kd_probe if kd_probe is not None else [4.5, 5.5, 5.5, 2.0, 1.8, 1.4],
            dtype=np.float64,
        ).reshape(-1)
        if kp_arr.size != 6 or kd_arr.size != 6 or not (np.all(np.isfinite(kp_arr)) and np.all(np.isfinite(kd_arr))):
            return {"ok": False, "error": "invalid_probe_gains"}
        kp_safe = np.concatenate(
            [
                np.clip(kp_arr[:3], 15.0, 90.0),
                np.clip(kp_arr[3:6], 8.0, 40.0),
            ]
        )
        kd_safe = np.concatenate(
            [
                np.clip(kd_arr[:3], HARD_RS06_KD_RANGE[0], HARD_RS06_KD_RANGE[1]),
                np.clip(kd_arr[3:6], HARD_RS00_KD_RANGE[0], HARD_RS00_KD_RANGE[1]),
            ]
        )

        with self._state_lock:
            if expected_safety_epoch is not None and expected_safety_epoch != self._safety_fault_epoch:
                return {"ok": False, "error": "safety_epoch_changed"}
            if self._estop_latched or self.supervisor.latched:
                return {"ok": False, "error": "safety_fault_latched"}
            if self._bus_released or not self.backend.enabled:
                return {"ok": False, "error": "motors_not_enabled"}
            if self._mode != ControlMode.HOLD_GRAVITY or self._lease.lease_id:
                return {"ok": False, "error": f"invalid_mode_{self._mode.name}"}
            if self._wall_brake_probe is not None:
                return {"ok": False, "error": "wall_brake_probe_active"}
            fb = self.backend.read_feedback()
            init_disp = float(np.max(np.abs(fb.q_act - qt)))
            if init_disp > 0.18:
                return {"ok": False, "error": f"target_too_far_{init_disp:.3f}rad"}
            q_min = np.asarray(self.shield.q_min, dtype=np.float64)
            q_max = np.asarray(self.shield.q_max, dtype=np.float64)
            overshoot = float(np.clip(overshoot_rad, 0.005, 0.04))
            cap_win = float(np.clip(capture_window_rad, 0.004, 0.025))
            q_start = fb.q_act.copy()
            q_end = qt.copy()
            q_end[1:5] = np.clip(qt[1:5] + sgn * overshoot, q_min[1:5] + 0.05, q_max[1:5] - 0.05)
            span_j25 = float(np.max(np.abs(qt[1:5] - q_start[1:5])))
            base_creep = float(np.clip(creep_speed_rad_s, 0.015, 0.14))
            eff_creep = (
                max(0.015, min(base_creep, max(span_j25, 0.010) / 1.10))
                if span_j25 < 0.035
                else base_creep
            )
            eff_cap_win = (
                min(max(cap_win, 0.006), max(0.006, 0.45 * span_j25))
                if span_j25 >= 0.012
                else 0.008
            )
            self._begin_scope(MotionSafetyScope.CALIBRATION)
            total_span = max(
                float(np.max(np.abs(q_end[1:5] - q_start[1:5]))),
                float(np.max(np.abs(q_end - q_start))),
                1e-4,
            )
            now_m = time.monotonic()
            self._q_cmd = fb.q_act.copy()
            self._dq_prev_send[:] = 0.0
            self._trim_probe = {
                "q_start": q_start,
                "q_des": q_start.copy(),
                "q_end": q_end,
                "q_target": qt.copy(),
                "total_span": total_span,
                "u": 0.0,
                "direction": sgn,
                "creep_speed": eff_creep,
                "pre_trim_s": 0.65,
                "settle_timeout_s": float(np.clip(settle_timeout_s, 0.20, 2.50)),
                "capture_s": float(np.clip(capture_s, 0.08, 1.00)),
                "capture_window_rad": cap_win,
                "eff_capture_window_rad": eff_cap_win,
                "max_dev_rad": float(np.clip(max_dev_rad, 0.04, 0.14)),
                "kp_probe": kp_safe,
                "kd_probe": kd_safe,
                "ki": np.array([0.0, 300.0, 300.0, 140.0, 120.0, 0.0], dtype=np.float64),
                "tau_int": np.zeros(6, dtype=np.float64),
                "tau_int_cap": np.array([0.0, 2.5, 2.5, 1.0, 0.8, 0.0], dtype=np.float64),
                "phase": "pre_trim",
                "start_mono": now_m,
                "phase_start_mono": now_m,
                "last_poll_mono": now_m,
                "buf_q": [],
                "buf_tau_ff": [],
                "buf_tau_kp": [],
                "buf_tau_act": [],
            }
            self._trim_probe_last_result = {
                "ok": True,
                "active": True,
                "done": False,
                "aborted": False,
                "reason": "running",
                "phase": "creep",
                "direction": sgn,
                "q_target_rad": [round(float(v), 5) for v in qt],
            }
            return dict(self._trim_probe_last_result)

    def get_gravity_trim_probe(self) -> dict[str, Any]:
        """Poll current status or completed median telemetry of the active 200 Hz gravity trim probe."""
        with self._state_lock:
            probe = self._trim_probe
            if probe is not None:
                probe["last_poll_mono"] = time.monotonic()
                return {
                    "ok": True,
                    "active": True,
                    "done": False,
                    "aborted": False,
                    "reason": "running",
                    "phase": str(probe["phase"]),
                    "direction": int(probe["direction"]),
                    "q_target_rad": [round(float(v), 5) for v in probe["q_target"]],
                    "samples": len(probe["buf_q"]),
                }
            return dict(self._trim_probe_last_result)

    def stop_gravity_trim_probe(self, reason: str = "stopped_by_caller") -> dict[str, Any]:
        """Abort any active gravity trim probe and smoothly restore nominal HOLD_GRAVITY stiffness."""
        with self._state_lock:
            probe = self._trim_probe
            if probe is not None:
                fb = self.backend.read_feedback()
                self._q_cmd = fb.q_act.copy()
                self._dq_prev_send[:] = 0.0
                self.gain_sched.sync_current(probe["kp_probe"], probe["kd_probe"])
                self._trim_probe = None
                self._trim_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": str(reason),
                    "direction": int(probe["direction"]),
                    "q_target_rad": [round(float(v), 5) for v in probe["q_target"]],
                }
            return dict(self._trim_probe_last_result)

    def start_right_wall_brake_probe(
        self,
        stroke_rad: float = 0.24,
        speed_rad_s: float = 0.45,
    ) -> dict[str, Any]:
        """Run a short, strictly away-from-wall J1 acceleration and damped brake measurement."""
        with self._state_lock:
            if self._estop_latched or self.supervisor.latched:
                return {"ok": False, "error": "急停或安全故障锁存中，无法启动制动自测"}
            if self._bus_released or not self.backend.enabled:
                return {"ok": False, "error": "请先使能电机后再开始制动自测"}
            if self._assembly_busy:
                return {"ok": False, "error": "装配更新进行中，请稍后重试"}
            if (
                self._mode != ControlMode.HOLD_GRAVITY
                or self._lease.lease_id
                or self._trim_probe is not None
                or self._wall_brake_probe is not None
            ):
                return {"ok": False, "error": f"当前控制状态不可启动自测（{self._mode.name}）"}
            if isinstance(self.backend, RealB601RSBackend) and (
                self._can_error or not self.backend.can_feedback_fresh or len(self.backend.feedback_ids) != 7
            ):
                return {"ok": False, "error": "请先确认 CAN 和七轴反馈正常"}
            fb = self.backend.read_feedback()
            if not fb.can_ok or not np.isfinite(fb.q_act).all() or not np.isfinite(fb.dq_act).all():
                return {"ok": False, "error": "关节反馈不完整或异常"}
            if not self._is_motionless(fb, max_disp_rad=0.006, max_dq_lpf=0.06, max_dq_raw=0.30):
                return {"ok": False, "error": "请等待机械臂完全静止后再开始自测"}
            stroke = float(np.clip(stroke_rad, 0.14, 0.26))
            v_target = float(np.clip(speed_rad_s, 0.25, 0.55))
            direction, _, hint = self.right_wall.choose_safe_j1_brake_direction(
                fb.q_act,
                self.shield.q_min,
                self.shield.q_max,
                stroke_rad=stroke,
            )
            if direction == 0:
                return {"ok": False, "error": hint}
            now_m = time.monotonic()
            start_clear = float(self.right_wall.clearances(fb.q_act).min())
            self._q_cmd = fb.q_act.copy()
            self._dq_prev_send[:] = 0.0
            self._wall_brake_probe = {
                "q_start": fb.q_act.copy(),
                "q_des": fb.q_act.copy(),
                "q_brake_anchor": None,
                "direction": int(direction),
                "v_target": v_target,
                "accel_cmd": 1.6,
                "accel_stroke_rad": min(stroke * 0.62, 0.16),
                "max_stroke_rad": stroke + 0.08,
                "start_clearance_m": start_clear,
                "min_clearance_m": start_clear,
                "phase": "accel",
                "start_mono": now_m,
                "phase_start_mono": now_m,
                "last_poll_mono": now_m,
                "brake_cmd_mono": None,
                "dt_samples": [],
                "can_age_samples": [],
                "accel_tail": [],
                "brake_trace": [],
                "stopped_ticks": 0,
            }
            self._wall_brake_probe_last_result = {
                "ok": True,
                "active": True,
                "done": False,
                "aborted": False,
                "reason": "running",
                "phase": "accel",
                "direction": int(direction),
                "stroke_deg": 0.0,
                "min_clearance_mm": round(start_clear * 1000.0, 1),
                "signature": self.right_wall.signature,
            }
            return dict(self._wall_brake_probe_last_result)

    def get_right_wall_brake_probe(self) -> dict[str, Any]:
        """Return live progress or final result of the right-wall J1 brake probe."""
        with self._state_lock:
            probe = self._wall_brake_probe
            if probe is not None:
                probe["last_poll_mono"] = time.monotonic()
                fb = self.backend.read_feedback()
                stroke_deg = abs(float(fb.q_act[0] - probe["q_start"][0])) * 180.0 / math.pi
                return {
                    "ok": True,
                    "active": True,
                    "done": False,
                    "aborted": False,
                    "reason": "running",
                    "phase": str(probe["phase"]),
                    "direction": int(probe["direction"]),
                    "stroke_deg": round(stroke_deg, 1),
                    "min_clearance_mm": round(float(probe["min_clearance_m"]) * 1000.0, 1),
                    "signature": self.right_wall.signature,
                }
            return dict(self._wall_brake_probe_last_result)

    def stop_right_wall_brake_probe(self, reason: str = "stopped_by_caller") -> dict[str, Any]:
        """Abort any active right-wall brake probe and hold current position."""
        with self._state_lock:
            probe = self._wall_brake_probe
            if probe is not None:
                fb = self.backend.read_feedback()
                self._q_cmd = fb.q_act.copy()
                self._dq_prev_send[:] = 0.0
                self._wall_brake_probe = None
                self._wall_brake_probe_last_result = {
                    "ok": False,
                    "active": False,
                    "done": True,
                    "aborted": True,
                    "reason": str(reason),
                    "phase": "aborted",
                    "direction": int(probe["direction"]),
                    "min_clearance_mm": round(float(probe["min_clearance_m"]) * 1000.0, 1),
                    "signature": self.right_wall.signature,
                }
            return dict(self._wall_brake_probe_last_result)

    def _finalize_wall_brake_probe(self, probe: dict[str, Any], fb: Any, kp: np.ndarray, kd: np.ndarray) -> None:
        """Compute conservative latency and loaded deceleration bounds from probe telemetry."""
        self._q_cmd = fb.q_act.copy()
        self._dq_prev_send[:] = 0.0
        self.gain_sched.sync_current(kp, kd)
        self._wall_brake_probe = None
        trace: list[tuple[float, float, float]] = list(probe["brake_trace"])
        tail: list[tuple[float, float, float]] = list(probe["accel_tail"])
        stroke_deg = abs(float(fb.q_act[0] - probe["q_start"][0])) * 180.0 / math.pi
        min_clear_mm = round(float(probe["min_clearance_m"]) * 1000.0, 1)
        common = {
            "direction": int(probe["direction"]),
            "stroke_deg": round(stroke_deg, 1),
            "min_clearance_mm": min_clear_mm,
            "signature": self.right_wall.signature,
        }
        if len(trace) < 2:
            self._wall_brake_probe_last_result = {
                "ok": False,
                "active": False,
                "done": True,
                "aborted": True,
                "reason": "制动采样不足，请重试自测",
                "phase": "aborted",
                **common,
            }
            return
        brake_mono = float(probe["brake_cmd_mono"])
        candidates: list[tuple[float, float, float]] = [
            (max(0.0, t_abs - brake_mono), q0, abs(dq0)) for (t_abs, q0, dq0) in tail
        ]
        for t_rel, q0, dq0 in trace:
            if t_rel <= 0.060:
                candidates.append((float(t_rel), float(q0), abs(float(dq0))))
        if not candidates:
            candidates.append((float(trace[0][0]), float(trace[0][1]), abs(float(trace[0][2]))))
        t_peak, q_peak, v0 = max(candidates, key=lambda item: item[2])
        if v0 < 0.15:
            self._wall_brake_probe_last_result = {
                "ok": False,
                "active": False,
                "done": True,
                "aborted": True,
                "reason": "速度未达到有效测速阈值，请确认机械臂未受阻后重试",
                "phase": "aborted",
                **common,
            }
            return
        max_dt = max(probe["dt_samples"]) if probe["dt_samples"] else 0.005
        max_can_age = max(probe["can_age_samples"]) if probe["can_age_samples"] else max_dt
        onset_thresh = 0.90 * v0
        t_onset = float(trace[-1][0])
        for i, (t_rel, _, dq0) in enumerate(trace):
            if abs(dq0) <= onset_thresh:
                if i + 1 >= len(trace) or abs(trace[i + 1][2]) <= onset_thresh:
                    t_onset = float(t_rel)
                    break
        t_onset = max(t_onset, max_dt)
        measured_latency_s = max(t_onset, 2.0 * max_dt + max_can_age)
        recommended_latency_s = round(float(np.clip(max(measured_latency_s * 1.5 + 0.020, 0.045), 0.035, 0.500)), 3)
        stop_point = trace[-1]
        for t_rel, q0, dq0 in trace:
            if t_rel >= t_peak and abs(dq0) <= 0.04:
                stop_point = (t_rel, q0, dq0)
                break
        t_stop, q_stop, _ = stop_point
        delta_t = max(float(t_stop) - float(t_peak), 0.020)
        delta_theta = abs(float(q_stop) - float(q_peak))
        a_time = v0 / delta_t
        if delta_theta >= 0.004:
            a_dist = (v0 * v0) / (2.0 * delta_theta)
            measured_decel = min(a_time, a_dist)
        else:
            measured_decel = a_time
        if not np.isfinite(measured_decel) or measured_decel < 0.30:
            self._wall_brake_probe_last_result = {
                "ok": False,
                "active": False,
                "done": True,
                "aborted": True,
                "reason": "实测减速度偏低或数据异常，请检查电机状态后重试",
                "phase": "aborted",
                **common,
            }
            return
        recommended_min_decel = round(float(np.clip(measured_decel * 0.70, 0.40, 3.50)), 2)
        self._wall_brake_probe_last_result = {
            "ok": True,
            "active": False,
            "done": True,
            "aborted": False,
            "reason": "ok",
            "phase": "done",
            "v_peak_rad_s": round(float(v0), 3),
            "stop_time_ms": round(float(delta_t) * 1000.0, 1),
            "stop_dist_deg": round(float(delta_theta) * 180.0 / math.pi, 2),
            "max_loop_dt_ms": round(float(max_dt) * 1000.0, 1),
            "measured_latency_ms": round(float(measured_latency_s) * 1000.0, 1),
            "measured_decel_rad_s2": round(float(measured_decel), 2),
            "recommended_latency_s": recommended_latency_s,
            "recommended_min_decel_rad_s2": recommended_min_decel,
            **common,
        }

    def set_cbf_config(
        self,
        *,
        enabled: bool | None = None,
        safety_margin_m: float | None = None,
        alpha_gain: float | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            if enabled is not None:
                self.cbf.enabled = bool(enabled)
            if safety_margin_m is not None:
                self.cbf.safety_margin_m = max(0.005, min(0.25, float(safety_margin_m)))
            if alpha_gain is not None:
                self.cbf.alpha_gain = max(0.2, min(10.0, float(alpha_gain)))
            return {
                "ok": True,
                "enabled": self.cbf.enabled,
                "safety_margin_m": self.cbf.safety_margin_m,
                "alpha_gain": self.cbf.alpha_gain,
            }

    def _tactile_unloaded_verified(self, frame=None) -> bool:
        """Return True iff tactile feedback is live, verified, and unloaded (<40 ADC)."""
        if frame is None:
            frame = self.shm_tactile.read() if self.shm_tactile is not None else None
        if frame is None or not v13.ready(frame):
            return False
        return (
            float(frame.total_force_adc) < 40.0
            and max(
                float(frame.left_force_adc),
                float(frame.right_force_adc),
                float(frame.peak_cell_adc),
            )
            < 40.0
        )

    def set_tactile_config(
        self,
        *,
        enabled: bool | None = None,
        force_tier: str | None = None,
        **options,
    ) -> dict[str, Any]:
        with self._model_lock, self._state_lock:
            tg = self.tactile_guard
            s = tg.session
            if options.get("begin"):
                if (
                    s
                    or self._v13_held or self._release_pending
                    or self._v13_close_inhibited
                    or self._estop_latched
                    or not tg.v13_enabled
                    or self.gripper_force.is_active
                    or self._lease.holder not in ("grasp_pick_close", "grasp_dynamic")
                    or not self._lease.lease_id
                    or options.get("lease_id") != self._lease.lease_id
                    or options.get("calibration_version") != v13.VERSION
                ):
                    return {"ok": False, "error": "invalid_grasp_session"}
                dynamic = self._lease.holder == "grasp_dynamic"
                if dynamic and not self.robot_cfg.tactile_dynamic_auto:
                    return {"ok": False, "error": "dynamic_auto_disabled"}
                frame = self.shm_tactile.read() if self.shm_tactile else None
                if tg.require_verified and (not v13.ready(frame) or frame.calibration_tag != v13.TAG):
                    return {"ok": False, "error": "sensor_version_mismatch"}
                tier = v13.normalize_tier(options.get("ceiling_tier", "L4_standard"))
                s = SteplessSession(
                    uuid.uuid4().hex,
                    tier,
                    tg.closed_deg,
                    tg.open_deg,
                    prior=options.get("grasp_prior"),
                    config=options.get("auto_config"),
                    enhanced=self.robot_cfg.tactile_enhanced_limits,
                    dynamic=dynamic,
                    manual=options.get("manual_target_force_adc"),
                    gravity=self.robot_cfg.tactile_gravity_ff
                    and options.get("gravity_feedforward_enabled", False),
                )
                self._tactile_incident = None
                tg.set_tier(s.tier)
                tg.set_auto_mode(True)
                tg.session = s
                s.goal = self._gripper_cmd_deg
                return {"ok": True, "enabled": True, **s.status()}
            if s:
                if options.get("session_id") != s.id:
                    return {"ok": False, "error": "session_mismatch"}
                if options.get("handover"):
                    if s.phase != "HANDOVER_WAIT":
                        s.handover()
                    s.goal = self._gripper_cmd_deg
                elif options.get("cancel"):
                    s.fault("cancelled")
                    if not self._v13_held or self._tactile_unloaded_verified():
                        self._v13_held = ""
                        self._release_pending = ""
                        self._v13_close_inhibited = False
                        self._v13_last_block_reason = ""
                        self._tiered_gap = None
                        tg.reset_v13_contact_state()
                elif "manual_target_force_adc" in options:
                    if s.phase != "HOLDING":
                        return {"ok": False, "error": "force_change_inhibited"}
                    s.set_manual(options["manual_target_force_adc"])
                else:
                    return {"ok": False, "error": "active_grasp"}
                return {"ok": True, **s.status()}
            if options:
                return {"ok": False, "error": "no_session"}
            if enabled and not self.tactile_guard.v13_enabled:
                return {"ok": False, "enabled": False, "error": "no_tactile_sensor"}
            if enabled is not None:
                if self.tactile_guard.require_verified and enabled:
                    frame = self.shm_tactile.read() if self.shm_tactile else None
                    if not v13.ready(frame):
                        raise RuntimeError("V13 触觉未归零或未通过双指核验")
                self._tactile_guard_active = bool(enabled) and not self.tactile_guard.require_verified
            if force_tier:
                tier = v13.normalize_tier(force_tier)
                tg.set_auto_mode(tier == "auto")
                if tier != "auto":
                    tg.set_tier(tier)
                    tg._auto_target_adc = None
                    tg._auto_peak_adc = None
            return {
                "ok": True,
                "enabled": bool(
                    self._tactile_guard_active or (self.tactile_guard.require_verified and enabled is True)
                ),
                "force_tier": self.tactile_guard.active_tier,
            }

    def reload_tactile_calibration(self, version):
        with self._model_lock, self._state_lock:
            if (
                self._lease.lease_id
                or self._v13_held
                or self.tactile_guard.session
                or self._estop_latched
                or self._mode not in (ControlMode.STANDBY_ZERO, ControlMode.HOLD_GRAVITY, ControlMode.FREE_TEACH)
            ):
                return {"ok": False, "error": "calibration_busy"}
            old, path = v13.REPORT, v13.ACTIVE_CALIB_PATH
            v13.reload_calibration(self.robot_id)
            if v13.VERSION != version:
                v13._apply_report(old, path)
                return {"ok": False, "error": "calibration_mismatch"}
            return {
                "ok": True,
                "calibration_version": v13.VERSION,
                "gains": list(v13.GAINS),
                "slip_thresholds": dict(v13.SLIP_THRESHOLDS),
            }

    def payload_capture(self, session_id, baseline):
        with self._model_lock:
            s = self.tactile_guard.session
            if not s or s.id != session_id or not s.gravity or s.phase != "HOLDING" or s.settled < 3:
                return {"ok": False, "error": "payload_unavailable"}
            result = s.estimator.capture(self.dyn, self.robot_cfg.mit_v15, baseline)
            applied = not baseline and s.apply_gravity_feedforward(result)
            return {"ok": s.phase != "FAULT_HOLD", "applied": applied, **result.model_dump()}

    def _home_gripper_still(self, fb, now, dt_s):
        """Use displacement and filtered speed together, with an instantaneous overspeed veto."""
        pos, speed = float(fb.gripper_deg), float(fb.gripper_vel_rad_s)
        window = self._home_j7_window
        if not fb.can_ok or not math.isfinite(pos) or not math.isfinite(speed):
            window.clear()
            self._home_j7_lpf = 0.
            return False
        if window and now - window[-1][0] > .05:
            window.clear()
        alpha = min(1., max(.03, dt_s / .08))
        # A high raw speed always vetoes this tick. Keep the position history, but
        # restart the velocity estimate when travel ends instead of integrating a spike.
        if abs(speed) > .30:
            self._home_j7_lpf = 0.
        else:
            self._home_j7_lpf = speed if not window else self._home_j7_lpf + alpha * (speed - self._home_j7_lpf)
        window.append((now, pos))
        while window[0][0] < now - .20:
            window.popleft()
        return (abs(speed) <= .30 and abs(self._home_j7_lpf) <= .08
                and all(abs(value - pos) <= .5 for _, value in window))

    def _home_close_check(self, frame, fb, now):
        """A missed read brakes J7 immediately. Only a short gap in free air may recover."""
        if self._home_gripper_blocked and self._home_gap is None:
            return
        spec = v13.LEVELS["L4_standard"]
        reason = v13.frame_error(frame)
        if not math.isfinite(fb.gripper_torque_nm) or abs(fb.gripper_torque_nm) >= spec["torque"]:
            reason = "torque_limit"
        elif not reason:
            sample = (frame.seq, frame.monotonic_ns)
            if self._home_sample and any(a < b for a, b in zip(sample, self._home_sample)):
                reason = "sensor_restart"
            elif frame.slip_detected and not (
                float(frame.total_force_adc) < 35.0
                and max(frame.left_force_adc, frame.right_force_adc, frame.peak_cell_adc) < 25.0
            ):
                reason = "v13_slip"
            elif frame.peak_cell_adc >= spec["effective"][1] or frame.total_force_adc >= spec["effective"][2]:
                reason = "pressure_limit"
            elif max(frame.left_force_adc, frame.right_force_adc, frame.peak_cell_adc) >= spec["touch"]:
                reason = "contact"
            elif self._home_gap:
                start, first = self._home_gap
                if now - start >= .080:
                    reason = self._home_grip_reason
                elif first is None:
                    if self._home_sample is None or all(a > b for a,b in zip(sample, self._home_sample)):
                        self._home_gap = (start, sample)
                    return
                elif not all(a > b for a,b in zip(sample, first)):
                    if any(a < b for a,b in zip(sample, first)):
                        reason = "sensor_restart"
                    else:
                        return
                else:
                    self._home_recovering = True
            if not reason:
                self._home_sample = sample
                self._home_gap = None
                self._home_gripper_blocked = False
                self._home_grip_reason = ""
                return
        start = self._home_gap[0] if self._home_gap else now
        transient = reason in v13.TRANSIENT_ERRORS and now - start < .080
        self._home_gap = (start, None) if transient else None
        self._home_gripper_blocked = True
        self._home_grip_reason = reason

    def _tiered_pause(self, frame, tier, now):
        """Brake immediately on incomplete reads. Require two new, unloaded samples to resume."""
        if self._v13_close_inhibited:
            return True
        reason = v13.frame_error(frame)
        if not reason and self._tiered_gap is None:
            return False
        start, previous = self._tiered_gap or (now, None)
        self.tactile_guard._settled_ticks = 0
        if now-start >= .080:
            reason = reason or "tactile_stale"
        elif reason:
            if (
                self.tactile_guard.phase in ("APPROACH", "TOUCH_ALIGN", "FORCE_REGULATE", "HOLDING")
                and reason in v13.TRANSIENT_ERRORS
            ):
                self._tiered_gap = (start, None)
                self._v13_last_block_reason = reason
                return True
        elif (
            self.tactile_guard.phase == "APPROACH"
            and (frame.slip_detected or max(frame.left_force_adc, frame.right_force_adc, frame.peak_cell_adc) >= v13.LEVELS[tier]["touch"])
        ):
            reason = "unexpected_contact"
        elif previous is None:
            self._tiered_gap = (start,(frame.seq,frame.monotonic_ns))
            return True
        elif frame.seq < previous[0] or frame.monotonic_ns < previous[1]:
            reason = "sensor_restart"
        elif frame.seq == previous[0] or frame.monotonic_ns == previous[1]:
            return True
        else:
            self._tiered_gap = None
            self._v13_last_block_reason = ""
            return False
        self._v13_close_inhibited = True
        self._v13_last_block_reason = reason
        return True

    def _record_tactile_sample(self, f, event=""):
        seq = f.seq if f else None
        reason = event or v13.frame_error(f)
        session = self.tactile_guard.session
        if not reason and session and session.phase == "FAULT_HOLD":
            reason = session.reason
        history = self._tactile_history
        if history and (history[-1]["seq"], history[-1]["reason_code"]) == (seq, reason):
            history[-1]["repeat_polls"] += 1
            return
        def value(x):
            return round(x, 2) if math.isfinite(x) else None
        row = dict(seq=seq, reason_code=reason, repeat_polls=0, holder=self._lease.holder,
                   mono_ns=time.monotonic_ns(),
                   age_ms=round((time.monotonic_ns()-f.monotonic_ns)/1e6, 2) if f else None,
                   pair_skew_ms=value(f.pair_skew_ms) if f else None,
                   left_adc=value(f.left_force_adc) if f else None, right_adc=value(f.right_force_adc) if f else None,
                   peak_adc=value(f.peak_cell_adc) if f else None, total_adc=value(f.total_force_adc) if f else None,
                   slip=bool(f and f.slip_detected))
        self._tactile_ring.append({
            "stream": "tactile",
            "monotonic_ns": row["mono_ns"],
            "seq": seq,
            "left_adc": row["left_adc"],
            "right_adc": row["right_adc"],
            "peak_adc": row["peak_adc"],
            "total_adc": row["total_adc"],
            "age_ms": row["age_ms"],
            "pair_skew_ms": row["pair_skew_ms"],
            "slip": row["slip"],
            "reason_code": reason,
            "valid": bool(f and getattr(f, "sensor_ok", False)),
        })
        if reason and self._tactile_incident is None:
            self._tactile_incident = dict(first=row, before=history[-5:], after=[])
        elif self._tactile_incident and len(self._tactile_incident["after"]) < 5:
            self._tactile_incident["after"].append(row)
        history.append(row)
        del history[:-6]

    def get_tactile_guard_status(self) -> dict[str, Any]:
        with self._state_lock:
            tg = self.tactile_guard
            session = tg.session
            if session:
                return dict(ok=True, v13_held=self._v13_held, gripper_cmd_deg=round(float(self._gripper_cmd_deg), 3), incident=self._tactile_incident, **session.status())
            lvl = v13.LEVELS.get(tg.active_tier, v13.LEVELS["L4_standard"])
            eff_target, eff_peak, eff_hold = lvl["effective"]
            return {
                "ok": True,
                "mode": "tiered",
                "session_id": None,
                "calibration_version": v13.VERSION,
                "phase": tg.phase,
                "gripper_cmd_deg": round(float(self._gripper_cmd_deg), 3),
                "incident": self._tactile_incident,
                "auto_mode": tg._auto_mode,
                "auto_stiffness_done": tg._auto_stiffness_done,
                "auto_target_adc": tg._auto_target_adc,
                "auto_peak_adc": tg._auto_peak_adc,
                "target_force_adc": float(tg._auto_target_adc if tg._auto_target_adc is not None else eff_target),
                "max_peak_taxel_adc": float(tg._auto_peak_adc if tg._auto_peak_adc is not None else eff_peak),
                "max_hold_force_adc": float(eff_hold),
                "settled": tg._settled_ticks >= 3,
                "eccentric_warning": tg._eccentric_warning,
                "peak_limited": bool(getattr(tg, "_peak_limited", False)),
                "torque_limited": bool(getattr(tg, "_torque_limited", False)),
                "object_dropped": tg._object_dropped,
                "active_tier": tg.active_tier,
                "v13_held": self._v13_held or self._release_pending,
                "release_pending": bool(self._release_pending),
                "close_inhibited": self._v13_close_inhibited,
                "last_block_reason": self._v13_last_block_reason,
                "sample_seq": int(getattr(tg, "last_seq", -1)),
            }

    def set_cartesian_impedance_config(
        self,
        config: dict[str, Any] | None = None,
        *,
        recenter: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            fb = self.backend.read_feedback() if not self._bus_released else None
            cur_q = fb.q_act.copy() if fb is not None else np.asarray(self._last_state.q_act_rad, dtype=np.float64)
            self.cart_imp.configure(config or {}, current_q=cur_q, recenter=bool(recenter))
        return self.get_cartesian_impedance_status()

    def recenter_cartesian_impedance(self) -> dict[str, Any]:
        with self._state_lock:
            if self._bus_released:
                raise RuntimeError("Cannot recenter impedance while CAN bus is released")
            fb = self.backend.read_feedback()
            self.cart_imp.set_equilibrium(fb.q_act, reset_ramp=False)
        return self.get_cartesian_impedance_status()

    def _reset_imp_perf_peaks(self) -> None:
        self._imp_perf_pos_err_max_mm = 0.0
        self._imp_perf_rot_err_max_deg = 0.0
        self._imp_perf_f_max_n = 0.0
        self._imp_perf_m_max_nm = 0.0
        self._imp_perf_dq_max_rad_s = 0.0
        self._imp_perf_tau_max_nm = 0.0
        self._imp_perf_sat_ticks = 0

    def get_cartesian_impedance_status(self) -> dict[str, Any]:
        with self._state_lock:
            cfg = self.cart_imp.config
            tel = self.cart_imp.last_telemetry
            active = bool(self._mode == ControlMode.CARTESIAN_IMPEDANCE)
            guard_reason = str(self._imp_last_guard_reason or "")
            if not active and not self.cart_imp._eq_initialized:
                q_now = np.asarray(self._last_state.q_act_rad, dtype=np.float64)
                pos_now = tuple(round(float(v), 4) for v in self._last_state.tcp_pos_m)
                quat_now = tuple(round(float(v), 4) for v in self._last_state.tcp_quat_wxyz)
                eq_pos = pos_now
                eq_quat = quat_now
            else:
                pos_now = tuple(round(float(v), 4) for v in tel.cur_pos_m)
                eq_pos = tuple(round(float(v), 4) for v in tel.eq_pos_m)
                eq_quat = tuple(round(float(v), 4) for v in tel.eq_quat_wxyz)
            return {
                "ok": True,
                "active": active,
                "active_mode": int(self._mode),
                "motors_enabled": bool(self.backend.enabled),
                "estop_latched": bool(self._estop_latched or self.supervisor.latched),
                "config": cfg.model_dump(mode="json"),
                "telemetry": {
                    "eq_pos_m": list(eq_pos),
                    "eq_quat_wxyz": list(eq_quat),
                    "cur_pos_m": list(pos_now),
                    "pos_err_mm": [round(float(v) * 1000.0, 2) for v in tel.pos_err_m],
                    "rot_err_deg": [round(math.degrees(float(v)), 2) for v in tel.rot_err_rad],
                    "pos_err_norm_mm": round(float(tel.pos_err_norm_m) * 1000.0, 2),
                    "rot_err_norm_deg": round(math.degrees(float(tel.rot_err_norm_rad)), 2),
                    "f_cart_n": [round(float(v), 2) for v in tel.f_cart_n],
                    "m_cart_nm": [round(float(v), 3) for v in tel.m_cart_nm],
                    "f_cart_norm_n": round(float(np.linalg.norm(tel.f_cart_n)), 2),
                    "m_cart_norm_nm": round(float(np.linalg.norm(tel.m_cart_nm)), 3),
                    "d_pos_eff": [round(float(v), 2) for v in tel.d_pos_eff],
                    "d_rot_eff": [round(float(v), 3) for v in tel.d_rot_eff],
                    "k_pos_eff": [round(float(v), 1) for v in tel.k_pos_eff],
                    "k_rot_eff": [round(float(v), 2) for v in tel.k_rot_eff],
                    "kd_motor": [round(float(v), 3) for v in tel.kd_motor],
                    "tau_imp_nm": [round(float(v), 3) for v in tel.tau_imp_nm],
                    "tau_soft_limits_nm": [
                        round(float(v), 2)
                        for v in (tel.tau_soft_limits_nm or self.cart_imp.tau_limits.tolist())
                    ],
                    "dq_act_rad_s": [round(float(v), 3) for v in tel.dq_act_rad_s],
                    "f_int_n": [round(float(v), 2) for v in tel.f_int_n],
                    "m_int_nm": [round(float(v), 3) for v in tel.m_int_nm],
                    "f_int_norm_n": round(float(np.linalg.norm(tel.f_int_n)), 2),
                    "m_int_norm_nm": round(float(np.linalg.norm(tel.m_int_nm)), 3),
                    "tau_int_joint_nm": [round(float(v), 3) for v in tel.tau_int_joint_nm],
                    "tau_grav_trim_nm": [round(float(v), 3) for v in tel.tau_grav_trim_nm],
                    "q_err_max_deg": round(float(tel.q_err_max_deg), 2),
                    "ramp_alpha": round(float(tel.ramp_alpha), 3),
                    "saturated": bool(tel.saturated),
                },
                "guard_reason": guard_reason,
                "presets": [
                    {
                        "id": k,
                        "label": str(v.get("label", k)),
                        "description": str(v.get("description", "")),
                        "submode": str(v.get("submode", "impedance")),
                    }
                    for k, v in CARTESIAN_IMPEDANCE_PRESETS.items()
                ],
            }

    def _reset_pivot_perf_peaks(self) -> None:
        self._pivot_perf_act_err_max_mm = 0.0
        self._pivot_perf_cmd_err_max_mm = 0.0
        self._pivot_perf_act_err_samples.clear()
        self._pivot_perf_vel_scale_min = 1.0
        self._pivot_perf_dq_max_rad_s = 0.0
        self._pivot_perf_tau_max_nm = 0.0
        self._pivot_perf_sat_ticks = 0
        self._calib_vel_spike_ticks = 0

    def set_tcp_pivot_config(
        self,
        config: dict[str, Any] | None = None,
        *,
        recenter: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            fb = self.backend.read_feedback() if not self._bus_released else None
            cur_q = fb.q_act.copy() if fb is not None else np.asarray(self._last_state.q_act_rad, dtype=np.float64)
            self.tcp_pivot.configure(config or {}, current_q=cur_q, recenter=bool(recenter))
        return self.get_tcp_pivot_status()

    def recenter_tcp_pivot(self) -> dict[str, Any]:
        with self._state_lock:
            if self._bus_released:
                raise RuntimeError("Cannot recenter TCP_PIVOT while CAN bus is released")
            fb = self.backend.read_feedback()
            was_running = self.tcp_pivot._state == "RUNNING" or self._mode == ControlMode.TCP_PIVOT
            self._pivot_gripper_blocked = False
            self.tcp_pivot.set_anchor(
                fb.q_act,
                fb_gripper_deg=float(fb.gripper_deg),
                start_motion=was_running,
                reset_trace=False,
                now_mono=time.monotonic(),
            )
        return self.get_tcp_pivot_status()

    def toggle_tcp_pivot_pause(self, running: bool | None = None) -> dict[str, Any]:
        with self._state_lock:
            self.tcp_pivot.toggle_pause(running=running)
        return self.get_tcp_pivot_status()

    def stop_tcp_pivot(self, *, return_to_anchor: bool = True) -> dict[str, Any]:
        need_immediate_release = False
        with self._state_lock:
            if self._mode != ControlMode.TCP_PIVOT:
                self.tcp_pivot.reset()
                self._pivot_gripper_blocked = False
                return self.get_tcp_pivot_status()
            max_rpy = max((abs(float(v)) for v in self.tcp_pivot._rpy_deg), default=0.0)
            if not return_to_anchor or max_rpy < 0.5:
                need_immediate_release = True
            else:
                self.tcp_pivot.request_stop(return_to_anchor=True)
        if need_immediate_release:
            self.release_lease()
        return self.get_tcp_pivot_status()

    def get_tcp_pivot_status(self) -> dict[str, Any]:
        with self._state_lock:
            cfg = self.tcp_pivot.config
            tel = self.tcp_pivot.last_telemetry
            active = bool(self._mode == ControlMode.TCP_PIVOT)
            guard_reason = str(self._pivot_last_guard_reason or "")
            if not active and not self.tcp_pivot._initialized:
                pos_now = [round(float(v), 5) for v in self._last_state.tcp_pos_m]
                anchor_pos = list(pos_now)
                cmd_pos = list(pos_now)
            else:
                pos_now = list(tel.actual_pos_m)
                anchor_pos = list(tel.anchor_pos_m)
                cmd_pos = list(tel.cmd_pos_m)
            return {
                "ok": True,
                "active": active,
                "active_mode": int(self._mode),
                "motors_enabled": bool(self.backend.enabled),
                "estop_latched": bool(self._estop_latched or self.supervisor.latched),
                "config": cfg.model_dump(mode="json"),
                "telemetry": {
                    "state": tel.state if active else "IDLE",
                    "stage_label": tel.stage_label,
                    "phase_rad": float(tel.phase_rad),
                    "vel_scale": float(tel.vel_scale),
                    "phase_rate_rad_s": float(tel.phase_rate_rad_s),
                    "ramp_alpha": float(tel.ramp_alpha),
                    "preclose_waiting": bool(tel.preclose_waiting),
                    "anchor_pos_m": anchor_pos,
                    "cmd_pos_m": cmd_pos,
                    "actual_pos_m": pos_now,
                    "actual_pos_err_mm": [round(float(v) * 1000.0, 2) for v in tel.actual_pos_err_m],
                    "actual_pos_err_norm_mm": round(float(tel.actual_pos_err_norm_m) * 1000.0, 2),
                    "cmd_pos_err_norm_mm": round(float(tel.cmd_pos_err_norm_m) * 1000.0, 2),
                    "rot_err_deg": float(tel.rot_err_deg),
                    "rpy_deg": list(tel.rpy_deg),
                    "track_err_deg": list(tel.track_err_deg),
                    "track_err_max_deg": float(tel.track_err_max_deg),
                    "dq_cmd_rad_s": list(tel.dq_cmd_rad_s),
                    "dq_act_rad_s": list(tel.dq_act_rad_s),
                    "tau_act_nm": list(tel.tau_act_nm),
                    "kp_eff": list(tel.kp_eff),
                    "kd_eff": list(tel.kd_eff),
                    "pos_fb_offset_mm": list(tel.pos_fb_offset_mm),
                    "min_sv": float(tel.min_sv),
                    "saturated": bool(tel.saturated),
                    "gripper_deg": float(tel.gripper_deg),
                    "trace_file": str(tel.trace_file or ""),
                    "actual_err_max_mm": float(tel.actual_err_max_mm),
                    "actual_err_p95_mm": float(tel.actual_err_p95_mm),
                    "cmd_err_max_mm": float(tel.cmd_err_max_mm),
                    "sample_count": int(tel.sample_count),
                },
                "guard_reason": guard_reason,
                "presets": [
                    {
                        "id": k,
                        "label": str(v.get("label", k)),
                        "description": str(v.get("description", "")),
                        "pattern": str(v.get("pattern", "multi_pose_medley")),
                    }
                    for k, v in TCP_PIVOT_PRESETS.items()
                ],
                "offset_presets": [
                    {
                        "id": k,
                        "label": str(v.get("label", k)),
                        "description": str(v.get("description", "")),
                        "tcp_offset_xyz_m": list(v.get("tcp_offset_xyz_m", (0.0, 0.0, 0.0))),
                    }
                    for k, v in TCP_PIVOT_OFFSET_PRESETS.items()
                ],
                "patterns": [
                    {"id": p, "label": TCP_PIVOT_STAGE_LABELS.get(p, p)}
                    for p in TCP_PIVOT_PATTERNS
                ],
            }

    def _verify_right_wall_manifest(self, wall: RightWall) -> None:
        try:
            manifest = resolve_asset_path(self.robot_cfg.assets.urdf).with_name("threejs_manifest.json")
            model = json.loads(manifest.read_text())
            wall.asset_pair_ok &= (
                model["assembly_hash"] == self.robot_cfg.assets.compiled_hash
                and model["assembly"] == self.profile.assembly.model_dump(mode="json")
                and {
                    "rigid_gripper_official": "standard",
                    "soft_gripper_tpu": "soft_gripper",
                    "tactile_gripper_v13": "tactile_gripper_v13",
                }[self.profile.assembly.end_effector] == self.robot_cfg.urdf_variant
            )
        except (OSError, ValueError, KeyError, TypeError):
            wall.asset_pair_ok = False

    def _clamp_gripper_cmd(self, deg: float, *, allow_calib_range: bool = False) -> float:
        if allow_calib_range:
            return float(np.clip(float(deg), CALIB_GRIPPER_MIN_DEG, CALIB_GRIPPER_MAX_DEG))
        return float(self.ee_adapter.clamp_command(deg))

    def set_gripper_range(self, closed_deg: float, open_deg: float) -> dict[str, Any]:
        c_deg = float(closed_deg)
        o_deg = float(open_deg)
        if not (0.0 <= c_deg < o_deg <= 320.0):
            raise ValueError(f"Invalid gripper range: closed_deg={c_deg}, open_deg={o_deg} (must satisfy 0 <= closed < open <= 320)")
        with self._state_lock:
            if self._estop_latched or self.supervisor.latched:
                raise RuntimeError("急停或 M6 故障锁存中，请先解除后再保存夹爪行程")
            if self._mode == ControlMode.SAFE_HOMING or self._lease.lease_id:
                raise RuntimeError("当前存在活动运动任务，请结束后再保存夹爪行程")
            changed = (
                abs(c_deg - float(self.ee_adapter.closed_deg)) > 1e-4
                or abs(o_deg - float(self.ee_adapter.open_deg)) > 1e-4
            )
            self.robot_cfg.end_effector.closed_deg = c_deg
            self.robot_cfg.end_effector.open_deg = o_deg
            self.ee_adapter.closed_deg = c_deg
            self.ee_adapter.open_deg = o_deg
            self.tactile_guard.closed_deg = c_deg
            self.tactile_guard.open_deg = o_deg
            self.gripper_force.set_range(c_deg, o_deg)
            self.tcp_pivot.set_gripper_range(c_deg, o_deg)
            self._gripper_cmd_deg = float(np.clip(self._gripper_cmd_deg, c_deg, o_deg))
            if hasattr(self.backend, "closed_deg"):
                self.backend.closed_deg = c_deg
            if hasattr(self.backend, "open_deg"):
                self.backend.open_deg = o_deg
            rw_verified = True
            rw_sig = str(self.right_wall.signature)
            rw_reason = ""
        log_hub_event(
            "rt_daemon",
            "gripper_range_updated",
            level="INFO",
            summary=f"L0 gripper range updated: [{c_deg:.1f}°, {o_deg:.1f}°] (changed={changed})",
            data={"closed_deg": round(c_deg, 2), "open_deg": round(o_deg, 2), "changed": changed, "right_wall_verified": rw_verified},
        )
        return {
            "ok": True,
            "closed_deg": round(c_deg, 2),
            "open_deg": round(o_deg, 2),
            "changed": changed,
            "right_wall_verified": rw_verified,
            "right_wall_signature": rw_sig,
            "right_wall_reason": rw_reason,
        }

    def gripper_force_close(
        self,
        *,
        force_tier: str = "L4_standard",
        timeout_s: float = 4.5,
        close_torque_nm: float | None = None,
        hold_torque_nm: float | None = None,
        post_contact_close_rad: float | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            if self._estop_latched or self.supervisor.latched:
                return {"ok": False, "error": "safety_fault_latched"}
            if self._bus_released or not self.backend.enabled:
                return {"ok": False, "error": "motors_not_enabled"}
            fb = self.backend.read_feedback()
            if self.tactile_guard.require_verified:
                return {"ok": False, "error": "v13_requires_tactile"}
            status = self.gripper_force.start_close(
                math.radians(float(fb.gripper_deg)),
                now_mono=time.monotonic(),
                force_tier=force_tier,
                timeout_s=timeout_s,
                close_torque_nm=close_torque_nm,
                hold_torque_nm=hold_torque_nm,
                post_contact_close_rad=post_contact_close_rad,
            )
            return status

    def gripper_force_status(self) -> dict[str, Any]:
        with self._state_lock:
            fb = self.backend.read_feedback() if not self._bus_released else None
            pos_rad = math.radians(float(fb.gripper_deg)) if fb is not None else math.radians(float(self._last_state.gripper_deg))
            torq_nm = float(fb.gripper_torque_nm) if fb is not None else float(self._last_state.gripper_torque_nm)
            return self.gripper_force.status_dict(pos_rad, torq_nm)

    def gripper_force_release(self) -> dict[str, Any]:
        with self._state_lock:
            self.gripper_force.release()
            return {"ok": True, "state": self.gripper_force.state}

    def set_gripper_target(self, target_deg: float) -> dict[str, Any]:
        """Smoothly ramp J7 gripper target in FREE_TEACH or HOLD_GRAVITY without dropping the active lease."""
        val = float(target_deg)
        if not math.isfinite(val):
            raise ValueError(f"invalid_gripper_target:{target_deg}")
        with self._state_lock:
            if self._estop_latched or self.supervisor.latched:
                raise RuntimeError("estop_or_m6_latched")
            if self._bus_released or not self.backend.enabled:
                raise RuntimeError("motors_disabled")
            if self._mode not in (ControlMode.FREE_TEACH, ControlMode.HOLD_GRAVITY):
                raise RuntimeError(f"gripper_target_unsupported_in_{self._mode.name}")
            clamped = float(self.ee_adapter.clamp_command(val))
            if self.tactile_guard.require_verified and clamped < self._gripper_cmd_deg - 0.5:
                raise RuntimeError("v13_tactile_guard_requires_closed_loop_grasp")
            if self.gripper_force.is_active:
                self.gripper_force.release()
            self._gripper_direct_target_deg = clamped
            cur_deg = float(self._gripper_cmd_deg)
        return {
            "ok": True,
            "target_deg": round(clamped, 2),
            "current_deg": round(cur_deg, 2),
        }

    def get_motor_telemetry_snapshot(self) -> dict[str, Any]:
        """Read-only per-joint telemetry snapshot served by L0 so MotorStudio never opens a competing CAN0 handle."""
        with self._state_lock:
            st = self._last_state
            if isinstance(self.backend, RealB601RSBackend):
                if not self.backend.can_feedback_fresh or self._bus_released or self._can_error:
                    return {"ok": False, "error": "等待完整的七轴反馈"}
                if not self.backend.enabled:
                    # Passive polling only measures position, not effort or temperature.
                    fb = self.backend.read_feedback()
                    return {"ok": fb.can_ok, "robot_id": self.robot_id, "motors_enabled": False,
                            "bus_connected": True, "q_act_rad": fb.q_act.tolist(), "gripper_deg": fb.gripper_deg}
                if not st.motors_enabled:
                    return {"ok": False, "error": "等待使能后的首个有效状态"}
            return {
                "ok": True,
                "robot_id": self.robot_id,
                "motors_enabled": bool(self.backend.enabled),
                "bus_connected": bool(self.backend.bus_connected and not self._bus_released),
                "active_mode": int(self._mode),
                "q_act_rad": list(st.q_act_rad),
                "dq_act_rad_s": list(st.dq_act_rad_s),
                "tau_act_nm": list(st.tau_act_nm),
                "tau_cmd_nm": list(st.tau_cmd_nm),
                "tau_ff_nm": list(st.tau_ff_nm),
                "t_mos_c": list(st.t_mos_c),
                "gripper_deg": float(st.gripper_deg),
                "gripper_torque_nm": float(st.gripper_torque_nm),
                "can_consecutive_failures": int(self.can_monitor.consecutive),
                "m6_fault_latched": bool(self.supervisor.latched),
                "m6_reason": self.supervisor.reason,
                "estop_latched": bool(self._estop_latched),
            }

    def commission_right_wall(self, record: dict) -> SafetyStatus:
        """The RT service owns both the current assembly identity and enable interlock."""
        with self._state_lock:
            if not isinstance(self.backend, RealB601RSBackend):
                raise RuntimeError("仿真不能签署真机验收记录")
            if (self.backend.enabled or self._lease.lease_id or self._assembly_busy or self._bus_released
                    or self._guarded or self._stop_evt.is_set() or self._wall_brake_probe is not None):
                raise RuntimeError("请结束控制和总线维护，确认电机已失能后再验收")
            if self._estop_latched or self._estop_event.is_set() or self.supervisor.latched:
                raise RuntimeError("急停或安全故障锁存中，禁止提交验收")
            if self._can_error or not self.backend.can_feedback_fresh or len(self.backend.feedback_ids) != 7:
                raise RuntimeError("请先确认 CAN 和七轴反馈正常")
            self.right_wall.save_acceptance(self.robot_cfg, record)
            return self.get_safety_status()

    def assembly_update(self, action: str, profile: HardwareProfile | None = None) -> dict[str, Any]:
        """Hold the enable interlock through model publication, sensor restart and rollback."""
        with self._state_lock:
            if action == "finish":
                self._assembly_busy = False
                return {"ok": True}
            if self.backend.enabled or self._lease.lease_id or self._bus_released:
                raise RuntimeError("Disable motors and release control before replacing hardware")
            if action == "begin":
                if self._assembly_busy or self._estop_latched or self.supervisor.latched:
                    raise RuntimeError("Hardware busy or safety fault latched")
                self._assembly_busy = True
                return {"ok": True}
            if action != "install" or not self._assembly_busy or profile is None:
                raise RuntimeError("Invalid hardware update")
        cfg = profile.primary_robot()
        def bus_identity(r):
            return (r.robot_id, r.control_hz, r.can_channel, r.host_id, [(m.motor_id, m.model) for m in r.motors])
        if bus_identity(cfg) != bus_identity(self.robot_cfg):
            raise ValueError("CAN topology or control rate changed, restart required")
        backend = self.backend
        if isinstance(backend, MuJoCoArmBackend):
            backend = MuJoCoArmBackend(cfg.assets.mjcf, q_init=self.backend.read_feedback().q_act.tolist(),
                                       closed_deg=cfg.end_effector.closed_deg, open_deg=cfg.end_effector.open_deg)
        # Construct all dependent controllers off the RT thread, without creating IPC or opening CAN.
        fresh = ReBotRTDaemon(profile, backend_instance=backend, enable_keyboard_evdev=False)
        with self._model_lock, self._state_lock:
            if (not self._assembly_busy or self.backend.enabled or self._lease.lease_id or self._estop_latched
                    or self.supervisor.latched or self._bus_released):
                raise RuntimeError("RT state changed during model preparation")
            for attr in ("profile", "robot_cfg", "backend", "ee_adapter", "dyn", "can_monitor",
                         "gain_sched", "supervisor", "shield", "teleop_guard", "gmo", "osc",
                         "cart_imp", "tcp_pivot", "cbf", "tactile_guard", "gripper_force", "right_wall", "_wall_status",
                         "_v13_held", "_v13_close_inhibited", "_v13_last_block_reason", "_v13_contact_lost_ticks",
                         "_v13_relief_seq", "_v13_relief_steps", "_v13_last_warn_mono"):
                setattr(self, attr, getattr(fresh, attr))
            if isinstance(backend, RealB601RSBackend):
                backend.cfg = cfg
                backend._rt_owned = True
            self._tactile_guard_active = False
            self._gripper_cmd_deg = cfg.end_effector.open_deg
        return {"ok": True, "assembly_hash": cfg.assets.compiled_hash}

    def reload_dynamics(
        self,
        urdf_path: str | Path,
        *,
        extra_payload_mass_kg: float | None = None,
        extra_payload_com_link6_m: tuple[float, float, float] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Hot-reload L0 Pinocchio gravity/dynamics model and refresh shield/teleop motor-space limits."""
        urdf_p = resolve_asset_path(str(urdf_path))
        if isinstance(self.backend, RealB601RSBackend):
            if (self.backend.enabled or urdf_p != resolve_asset_path(self.robot_cfg.assets.urdf)
                    or extra_payload_mass_kg is not None or extra_payload_com_link6_m is not None):
                raise RuntimeError("真机模型或负载变更须通过装配更新与重新验收")
        mass = (
            float(extra_payload_mass_kg)
            if extra_payload_mass_kg is not None
            else float(self.robot_cfg.mit_v15.gravity_payload_mass_kg)
        )
        com = (
            tuple(float(v) for v in extra_payload_com_link6_m[:3])
            if extra_payload_com_link6_m is not None
            else tuple(self.robot_cfg.mit_v15.gravity_payload_com_link6_m)
        )
        new_dyn = PinocchioDynamicsModel(
            urdf_p,
            tcp_frame=self.robot_cfg.assets.tcp_frame,
            joint_offset_rad=self.robot_cfg.joint_offset_rad,
            extra_payload_mass_kg=mass,
            extra_payload_com_link6_m=com,
            asset_hash=str(self.robot_cfg.assets.compiled_hash or ""),
        )
        with self._state_lock:
            self.dyn = new_dyn
            self.osc.dyn = new_dyn
            self.cart_imp.dyn = new_dyn
            self.cart_imp.reset()
            self.tcp_pivot.dyn = new_dyn
            self.tcp_pivot.reset()
            self.shield.update_joint_limits(new_dyn.q_min, new_dyn.q_max)
            self.teleop_guard.update_joint_limits(self.shield.q_min, self.shield.q_max)
            self.robot_cfg.assets.urdf = str(urdf_p)
            self.robot_cfg.mit_v15.gravity_payload_mass_kg = mass
            self.robot_cfg.mit_v15.gravity_payload_com_link6_m = com
            self.dyn.sync_runtime_dynamics_config(self.robot_cfg.mit_v15)
        return {
            "ok": True,
            "urdf_path": str(urdf_p),
            "snapshot_path": str(urdf_p),
            "payload_mass_kg": mass,
            "effective_extra_payload_mass_kg": new_dyn.effective_extra_payload_mass_kg,
        }

    def set_gravity_scale(
        self,
        gravity_ff_scale: list[float],
        *,
        gravity_ff_bias_nm: list[float] | None = None,
        gravity_payload_delta_inertial: list[float] | None = None,
        gravity_static_delta: list[float] | None = None,
        gravity_static_delta_hash: str | None = None,
        gravity_model_mode: str | None = None,
        gravity_static_base_cols: list[int] | None = None,
        gravity_static_base_params: list[float] | None = None,
        gravity_static_base_offset_nm: list[float] | None = None,
        gravity_static_base_hash: str | None = None,
        gravity_stale: bool | None = None,
        gravity_verified_digest: str | None = None,
        expected_safety_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Hot-reload per-joint gravity feedforward scaling, bounded bias, payload delta, and static_base_v2 into live 200 Hz RT control."""
        if not isinstance(gravity_ff_scale, (list, tuple)) or len(gravity_ff_scale) < 6:
            raise ValueError("gravity_ff_scale must contain 6 finite numbers")
        vals = [float(x) for x in gravity_ff_scale[:6]]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("gravity_ff_scale entries must be finite")
        clamped = [
            0.0,
            round(max(0.0, min(1.45, vals[1])), 4),
            round(max(0.0, min(1.45, vals[2])), 4),
            round(max(0.0, min(1.45, vals[3])), 4),
            round(max(0.0, min(1.20, vals[4])), 4),
            round(max(0.0, min(1.20, vals[5])), 4),
        ]
        clamped_bias: list[float] | None = None
        if gravity_ff_bias_nm is not None:
            if not isinstance(gravity_ff_bias_nm, (list, tuple)) or len(gravity_ff_bias_nm) < 6:
                raise ValueError("gravity_ff_bias_nm must contain 6 finite numbers")
            bvals = [float(x) for x in gravity_ff_bias_nm[:6]]
            if not all(math.isfinite(x) for x in bvals):
                raise ValueError("gravity_ff_bias_nm entries must be finite")
            clamped_bias = [
                0.0 if i == 0 else round(max(-float(HARD_MAX_GRAVITY_BIAS_NM[i]), min(float(HARD_MAX_GRAVITY_BIAS_NM[i]), bvals[i])), 4)
                for i in range(6)
            ]
        clamped_pdelta: list[float] | None = None
        if gravity_payload_delta_inertial is not None:
            if not isinstance(gravity_payload_delta_inertial, (list, tuple)) or len(gravity_payload_delta_inertial) < 4:
                raise ValueError("gravity_payload_delta_inertial must contain 4 finite numbers")
            pvals = [float(x) for x in gravity_payload_delta_inertial[:4]]
            if not all(math.isfinite(x) for x in pvals):
                raise ValueError("gravity_payload_delta_inertial entries must be finite")
            clamped_pdelta = [
                round(max(-float(HARD_MAX_PAYLOAD_DELTA_INERTIAL[i]), min(float(HARD_MAX_PAYLOAD_DELTA_INERTIAL[i]), pvals[i])), 5)
                for i in range(4)
            ]
        clamped_sdelta: list[float] | None = None
        if gravity_static_delta is not None:
            if not isinstance(gravity_static_delta, (list, tuple)):
                raise ValueError("gravity_static_delta must be a list of finite numbers")
            svals = [float(x) for x in gravity_static_delta]
            if svals and len(svals) != int(self.dyn.n_static_params):
                raise ValueError(
                    f"gravity_static_delta length {len(svals)} != model static params {self.dyn.n_static_params}"
                )
            if not all(math.isfinite(x) and abs(x) <= HARD_MAX_STATIC_DELTA_PARAM for x in svals):
                raise ValueError("gravity_static_delta entries must be finite and bounded")
            clamped_sdelta = [round(x, 6) for x in svals]

        sb_cols: list[int] | None = None
        sb_params: list[float] | None = None
        sb_off: list[float] | None = None
        if gravity_static_base_cols is not None or gravity_static_base_params is not None:
            raw_c = list(gravity_static_base_cols or [])
            raw_p = list(gravity_static_base_params or [])
            if len(raw_c) != len(raw_p) or len(raw_c) > 24:
                raise ValueError("gravity_static_base cols/params length mismatch")
            sb_cols = [int(c) for c in raw_c]
            sb_params = [round(float(p), 6) for p in raw_p]
            if any(not (0 <= c < 24) for c in sb_cols) or any(
                not math.isfinite(p) or abs(p) > HARD_MAX_STATIC_BASE_PARAM for p in sb_params
            ):
                raise ValueError("gravity_static_base entries out of bounds")
        if gravity_static_base_offset_nm is not None:
            ovals = [float(x) for x in gravity_static_base_offset_nm[:6]]
            if len(ovals) < 6 or not all(math.isfinite(x) for x in ovals):
                raise ValueError("gravity_static_base_offset_nm must contain 6 finite numbers")
            sb_off = [
                0.0 if i == 0 else round(max(-float(HARD_MAX_GRAVITY_BIAS_NM[i]), min(float(HARD_MAX_GRAVITY_BIAS_NM[i]), ovals[i])), 4)
                for i in range(6)
            ]

        with self._state_lock:
            if expected_safety_epoch is not None and expected_safety_epoch != self._safety_fault_epoch:
                raise RuntimeError("标定期间保护状态已变化，禁止加载候选参数")
            if clamped_sdelta is not None:
                self.robot_cfg.mit_v15.gravity_static_delta = list(clamped_sdelta)
                self.robot_cfg.mit_v15.gravity_static_delta_hash = (
                    str(gravity_static_delta_hash or "") if clamped_sdelta else ""
                )
            if sb_cols is not None and sb_params is not None:
                self.robot_cfg.mit_v15.gravity_static_base_cols = list(sb_cols)
                self.robot_cfg.mit_v15.gravity_static_base_params = list(sb_params)
                self.robot_cfg.mit_v15.gravity_static_base_hash = (
                    str(gravity_static_base_hash or "") if sb_cols else ""
                )
            if sb_off is not None:
                self.robot_cfg.mit_v15.gravity_static_base_offset_nm = list(sb_off)
            if gravity_model_mode in ("legacy", "static_base_v2"):
                self.robot_cfg.mit_v15.gravity_model_mode = gravity_model_mode  # type: ignore[assignment]
            self.dyn.sync_runtime_dynamics_config(self.robot_cfg.mit_v15)
            sdelta_active = self.dyn.resolve_static_delta(
                self.robot_cfg.mit_v15.gravity_static_delta, self.robot_cfg.mit_v15.gravity_static_delta_hash
            ) is not None
            sbase_active = (
                self.robot_cfg.mit_v15.gravity_model_mode == "static_base_v2"
                and self.dyn.resolve_static_base(
                    self.robot_cfg.mit_v15.gravity_static_base_cols,
                    self.robot_cfg.mit_v15.gravity_static_base_params,
                    self.robot_cfg.mit_v15.gravity_static_base_offset_nm,
                    self.robot_cfg.mit_v15.gravity_static_base_hash,
                ) is not None
            )
            self.robot_cfg.mit_v15.gravity_ff_scale = list(clamped)
            if clamped_bias is not None:
                self.robot_cfg.mit_v15.gravity_ff_bias_nm = list(clamped_bias)
            if clamped_pdelta is not None:
                self.robot_cfg.mit_v15.gravity_payload_delta_inertial = list(clamped_pdelta)
            cur_bias = [round(float(x), 4) for x in self.robot_cfg.mit_v15.gravity_ff_bias_nm[:6]]
            cur_pdelta = [round(float(x), 5) for x in self.robot_cfg.mit_v15.gravity_payload_delta_inertial[:4]]
            is_real = isinstance(self.backend, RealB601RSBackend)
            if gravity_stale is not None:
                if is_real and not bool(gravity_stale):
                    expected_digest = gravity_digest(self.right_wall.signature, self.robot_cfg.mit_v15)
                    cand_digest = (
                        str(gravity_verified_digest)
                        if gravity_verified_digest is not None and str(gravity_verified_digest)
                        else self.robot_cfg.calibration_status.gravity_verified_digest
                    )
                    if cand_digest != expected_digest:
                        raise RuntimeError("真机重力参数未通过悬停验证摘要校验，禁止标记为已验证")
                    self.robot_cfg.calibration_status.gravity_verified_digest = expected_digest
                elif bool(gravity_stale) and gravity_verified_digest == "":
                    self.robot_cfg.calibration_status.gravity_verified_digest = ""
                self.robot_cfg.calibration_status.gravity_stale = bool(gravity_stale)
            elif is_real:
                expected_digest = gravity_digest(self.right_wall.signature, self.robot_cfg.mit_v15)
                if gravity_verified_digest is not None and str(gravity_verified_digest) == expected_digest:
                    self.robot_cfg.calibration_status.gravity_verified_digest = expected_digest
                if self.robot_cfg.calibration_status.gravity_verified_digest != expected_digest:
                    self.robot_cfg.calibration_status.gravity_stale = True
            cur_stale = bool(self.robot_cfg.calibration_status.gravity_stale)
        log_hub_event(
            "rt_daemon",
            "gravity_scale_updated",
            level="INFO",
            summary=(
                f"L0 gravity_ff_scale hot-reloaded: {clamped}, bias={cur_bias}, payload_delta={cur_pdelta}, "
                f"mode={self.robot_cfg.mit_v15.gravity_model_mode}, static_base={'active' if sbase_active else 'off'}, "
                f"static_base_delta={'active' if sdelta_active else 'off'} (gravity_stale={cur_stale})"
            ),
            data={
                "gravity_ff_scale": clamped,
                "gravity_ff_bias_nm": cur_bias,
                "gravity_payload_delta_inertial": cur_pdelta,
                "gravity_model_mode": str(self.robot_cfg.mit_v15.gravity_model_mode),
                "gravity_static_base_active": sbase_active,
                "gravity_static_delta_active": sdelta_active,
                "gravity_stale": cur_stale,
            },
        )
        return {
            "ok": True,
            "gravity_ff_scale": clamped,
            "gravity_ff_bias_nm": cur_bias,
            "gravity_payload_delta_inertial": cur_pdelta,
            "gravity_model_mode": str(self.robot_cfg.mit_v15.gravity_model_mode),
            "gravity_static_base_active": sbase_active,
            "gravity_static_delta_active": sdelta_active,
            "gravity_stale": cur_stale,
        }

    def set_dynamics_model(self, **kwargs: Any) -> dict[str, Any]:
        """Atomically validate and hot-reload two-stage static_base_v2, SDP inertias, friction, and runtime FF switches."""
        with self._state_lock:
            cand = self.robot_cfg.mit_v15.model_copy(deep=True)
            updates: dict[str, Any] = {}
            allowed = {
                "gravity_model_mode",
                "gravity_static_base_cols",
                "gravity_static_base_params",
                "gravity_static_base_offset_nm",
                "gravity_static_base_hash",
                "gravity_ff_scale",
                "gravity_ff_bias_nm",
                "gravity_payload_delta_inertial",
                "gravity_static_delta",
                "gravity_static_delta_hash",
                "dynamics_identified_enable",
                "dynamics_pi_phys",
                "dynamics_pi_phys_hash",
                "dynamics_coulomb_nm",
                "dynamics_viscous_nms_rad",
                "dynamics_coulomb_v0_rad_s",
                "free_teach_fric_assist_scale",
                "free_teach_fric_v0_rad_s",
                "traj_dyn_ff_enable",
                "traj_dyn_ff_scale",
                "traj_fric_ff_scale",
            }
            for k, v in kwargs.items():
                if k in allowed and v is not None:
                    updates[k] = v
            if updates:
                merged = cand.model_dump()
                merged.update(updates)
                validated = cand.__class__.model_validate(merged)
                if validated.dynamics_identified_enable and validated.dynamics_pi_phys:
                    if not self.dyn._validate_pi_phys_spd(np.asarray(validated.dynamics_pi_phys, dtype=np.float64)):
                        raise ValueError("dynamics_pi_phys fails strict 4x4 pseudo-inertia SPD check")
                self.robot_cfg.mit_v15 = validated
            if "gravity_stale" in kwargs and kwargs["gravity_stale"] is not None:
                is_real = isinstance(self.backend, RealB601RSBackend)
                if is_real and not bool(kwargs["gravity_stale"]):
                    expected_digest = gravity_digest(self.right_wall.signature, self.robot_cfg.mit_v15)
                    incoming_digest = kwargs.get("gravity_verified_digest")
                    cand_digest = (
                        str(incoming_digest)
                        if incoming_digest is not None and str(incoming_digest)
                        else self.robot_cfg.calibration_status.gravity_verified_digest
                    )
                    if cand_digest != expected_digest:
                        raise RuntimeError("真机动力学参数未通过验证摘要校验，禁止标记为已验证")
                    self.robot_cfg.calibration_status.gravity_verified_digest = expected_digest
                elif bool(kwargs["gravity_stale"]) and kwargs.get("gravity_verified_digest") == "":
                    self.robot_cfg.calibration_status.gravity_verified_digest = ""
                self.robot_cfg.calibration_status.gravity_stale = bool(kwargs["gravity_stale"])
            elif isinstance(self.backend, RealB601RSBackend) and any(k.startswith("gravity_") for k in updates):
                expected_digest = gravity_digest(self.right_wall.signature, self.robot_cfg.mit_v15)
                incoming_digest = kwargs.get("gravity_verified_digest")
                if incoming_digest is not None and str(incoming_digest) == expected_digest:
                    self.robot_cfg.calibration_status.gravity_verified_digest = expected_digest
                if self.robot_cfg.calibration_status.gravity_verified_digest != expected_digest:
                    self.robot_cfg.calibration_status.gravity_stale = True
            self.dyn.sync_runtime_dynamics_config(self.robot_cfg.mit_v15)
            cur = self.robot_cfg.mit_v15
            sbase_active = (
                cur.gravity_model_mode == "static_base_v2"
                and self.dyn.resolve_static_base(
                    cur.gravity_static_base_cols,
                    cur.gravity_static_base_params,
                    cur.gravity_static_base_offset_nm,
                    cur.gravity_static_base_hash,
                ) is not None
            )
            id_active = self.dyn.has_active_identified_inertias()
            res = {
                "ok": True,
                "gravity_model_mode": str(cur.gravity_model_mode),
                "gravity_static_base_active": sbase_active,
                "dynamics_identified_enable": bool(cur.dynamics_identified_enable),
                "id_inertias_active": id_active,
                "dynamics_coulomb_nm": [round(float(x), 4) for x in cur.dynamics_coulomb_nm[:6]],
                "dynamics_viscous_nms_rad": [round(float(x), 4) for x in cur.dynamics_viscous_nms_rad[:6]],
                "free_teach_fric_assist_scale": round(float(cur.free_teach_fric_assist_scale), 4),
                "traj_dyn_ff_enable": bool(cur.traj_dyn_ff_enable),
                "traj_dyn_ff_scale": round(float(cur.traj_dyn_ff_scale), 4),
                "traj_fric_ff_scale": round(float(cur.traj_fric_ff_scale), 4),
            }
        log_hub_event("rt_daemon", "dynamics_model_updated", level="INFO", summary=f"L0 dynamics model updated (static_base={sbase_active}, id_sdp={id_active})", data=res)
        return res

    def get_safety_status(self) -> SafetyStatus:
        with self._state_lock:
            evdev_count = (
                int(getattr(self.keyboard_adapter, "active_device_count", len(getattr(self.keyboard_adapter, "active_devices", []))))
                if self.keyboard_adapter is not None
                else 0
            )
            ids = getattr(self.backend, "feedback_ids", ())
            checks = {}
            blockers = self._reset_blockers(self._reset_feedback, checks)
            return SafetyStatus(
                robot_id=self.robot_id,
                can_feedback_count=len(ids),
                can_missing_ids=([m.motor_id for m in self.robot_cfg.motors if m.motor_id not in ids]
                                 if isinstance(self.backend, RealB601RSBackend) else []),
                can_last_reply_ts=getattr(self.backend, "last_reply_time", None),
                can_operation_id=self._can_operation,
                can_last_operation_id=self._can_last_finished,
                can_recovery=self._can_recovery,
                motion_safety_scope=self._motion_scope.value,
                right_clearance_m=None, limiting_link="",
                predicted_clearance_m=None, right_guard_reason="",
                right_guard_details=dict(self._wall_fault_details),
                right_wall_signature=self.right_wall.signature,
                gravity_stale=self.robot_cfg.calibration_status.gravity_stale,
                right_wall_verified=True,
                right_wall_reason="",
                right_wall_measurements=None,
                active_mode=self._mode,
                motors_enabled=self.backend.enabled,
                estop_latched=self._estop_latched,
                estop_source=self._estop_source,
                safety_fault_epoch=self._safety_fault_epoch,
                reset_ready=bool((self._estop_latched or self.supervisor.latched) and not blockers),
                reset_blockers=blockers, reset_checks=checks,
                feedback_trusted=bool(getattr(self.backend, "can_feedback_fresh", False)
                                      and self._reset_feedback is not None and self._reset_feedback.can_ok
                                      and not (self._feedback_jump_ids and self.backend.enabled)),
                feedback_jump_ids=list(self._feedback_jump_ids),
                secondary_faults=list(self._secondary_faults),
                home_status=self._home_status, home_error=self._home_error,
                home_gripper_reason=self._home_grip_reason if self._home_status != "idle" else "",
                home_gripper_deg=self._home_final_deg if self._home_status != "idle" else None,
                arm_motionless=getattr(self, "_arm_still", None),
                gripper_target_deg=self._grip_metrics[0], gripper_speed_deg_s=self._grip_metrics[1],
                gripper_limit_reason=self._grip_metrics[2], gripper_phase=self._grip_metrics[3],
                m6_fault_latched=self.supervisor.latched,
                m6_reason=self.supervisor.reason,
                watchdog_tripped=self._watchdog_tripped,
                deadman_required=self._deadman_required,
                deadman_pressed=self._deadman_pressed,
                evdev_active_devices=evdev_count,
                bus_released=self._bus_released,
                can_error=self._can_error,
                can_ifindex=getattr(self.backend, "can_ifindex", None),
                can_feedback_fresh=getattr(self.backend, "can_feedback_fresh", False),
                max_mos_temp_c=float(np.max(self._last_state.t_mos_c)),
                thermal_speed_scale=float(self._last_state.thermal_speed_scale),
                can_consecutive_failures=self.can_monitor.consecutive,
                can_total_failures=self.can_monitor.total_failures,
                free_teach_guard_reason=self._ft_last_guard_reason,
                active_lease=self._lease.model_copy(),
            )

    def _handle_can_stale_or_fault(self, fb, dt_s: float) -> str:
        if fb.can_ok:
            self._can_stale_ticks = 0
            self._transient_can_freeze = False
            return ""
        extra = dict(getattr(fb, "extra", {}) or {})
        motor_faults = dict(extra.get("motor_faults", {}) or {})
        hw_faults = dict(extra.get("hardware_faults", {}) or {})
        missing_budget = list(extra.get("missing_ids_budget", []) or [])
        missing_20ms = list(extra.get("missing_ids_20ms", []) or [])
        max_age_ms = extra.get("max_feedback_age_ms")
        stale_cap_ms = extra.get("stale_cap_ms")
        if stale_cap_ms is None:
            stale_cap_ms = 35.0
        else:
            stale_cap_ms = float(stale_cap_ms)
        detail = {
            "reason": "CAN 反馈异常或过期",
            "feedback_ids": list(getattr(self.backend, "feedback_ids", ())),
            "missing_ids_20ms": missing_20ms,
            "missing_ids_budget": missing_budget,
            "max_feedback_age_ms": max_age_ms,
            "stale_cap_ms": stale_cap_ms,
            "hardware_faults": hw_faults,
            "motor_faults": motor_faults,
            "status_codes": list(extra.get("status_codes", []) or []),
            "dt_ms": round(float(dt_s) * 1000.0, 2),
            "stale_ticks": self._can_stale_ticks + 1,
        }
        over_budget = (
            max_age_ms is None
            or not np.isfinite(float(max_age_ms))
            or float(max_age_ms) > stale_cap_ms
        )
        ds_list = list(extra.get("drive_status", []) or [])
        pure_incoherent = (
            bool(extra.get("incoherent_feedback"))
            and not motor_faults
            and not extra.get("jump_ids")
            and not missing_budget
            and not over_budget
            and len(ds_list) == 7
            and all(ds == 0x80 for ds in ds_list)
            and not (self._guarded and dt_s > 0.050)
        )
        hard_fault = (
            bool(motor_faults)
            or bool(extra.get("jump_ids"))
            or (bool(extra.get("incoherent_feedback")) and (not pure_incoherent or self._can_stale_ticks >= 1))
            or bool(missing_budget)
            or over_budget
            or (self._guarded and dt_s > 0.050)
            or self._can_stale_ticks >= 2
        )
        self._can_stale_ticks += 1
        detail["stale_ticks"] = self._can_stale_ticks
        if hard_fault:
            detail.update({k: extra[k] for k in ("feedback_age_ms", "drive_status", "jump_ids",
                           "raw_positions_rad", "incoherent_feedback") if k in extra})
            reason = "CAN 反馈跳变" if extra.get("jump_ids") else "CAN 反馈异常或过期"
            detail["reason"] = reason
            if reason not in self._secondary_faults and reason != self._estop_source:
                self._feedback_event = detail
                if self._estop_latched:
                    self._secondary_faults.append(reason)
                    self._safety_fault_epoch = time.monotonic_ns()
                    self._reset_feedback_window.clear()
                    if self._record_until is None:
                        self._record_until = (self._state_seq + 40, reason)
                    log_hub_event("rt_daemon", "secondary_feedback_fault", level="WARNING",
                                  summary=reason, data=detail)
            self._transient_can_freeze = False
            if not self._estop_latched:
                self._wall_fault_details = detail
            return reason
        self._transient_can_freeze = True
        now_m = time.monotonic()
        if (now_m - self._last_can_freeze_log_mono) >= 0.5:
            self._last_can_freeze_log_mono = now_m
            log_hub_event(
                "rt_daemon",
                "can_transient_freeze",
                level="WARNING",
                summary=(
                    f"CAN transient stale hold (tick={self._can_stale_ticks}, "
                    f"max_age={max_age_ms}ms <= {stale_cap_ms}ms, dt={detail['dt_ms']}ms)"
                ),
                data=detail,
            )
        return ""

    # ── Core 200-500 Hz Real-Time Control Loop ────────────────────────────
    def _observe_wall(self, fb, q, dq, dt):
        self._transient_can_freeze = False
        if not np.isfinite([q, dq]).all():
            return "invalid_joint_command"
        self._wall_status = (None, "", None, "")
        fault = ""
        if isinstance(self.backend, RealB601RSBackend):
            if self.backend.enabled:
                fault = self._handle_can_stale_or_fault(fb, dt)
            elif self._guarded and not self.backend.can_feedback_fresh:
                return "missing_feedback"
        else:
            self._can_stale_ticks = 0
        if (not fault and self._guarded and isinstance(self.backend, RealB601RSBackend)
              and self._lease.holder in ("auto_gravity_sysid", "auto_gravity_sysid_probe", "gravity_comp_test")
              and self._mode == ControlMode.TRAJ_TRACK):
            # Trip only on true runaway motion, not low-Kp wrist stick-slip (0.48-0.55 rad/s).
            vel_lim = 1.20
            dq_peak = float(np.max(np.abs(fb.dq_act)))
            if dq_peak > vel_lim:
                if dq_peak > 1.50 or not self._has_motion_window():
                    fault = "calibration_velocity_spike"
                else:
                    self._calib_vel_spike_ticks += 1
                    if self._calib_vel_spike_ticks >= 2:
                        fault = "calibration_velocity_spike"
            else:
                self._calib_vel_spike_ticks = 0
            if not fault and float(np.max(np.abs(q - fb.q_act))) > 0.30:
                fault = "calibration_tracking_error"
        else:
            self._calib_vel_spike_ticks = 0
        if fault and not self._estop_latched:
            wall_details = {
                "reason": fault,
                "q_actual_rad": fb.q_act.tolist(), "q_target_rad": q.tolist(),
                "velocity_rad_s": fb.dq_act.tolist(), "desired_velocity_rad_s": dq.tolist(),
            }
            if fault.startswith("CAN ") and isinstance(self._wall_fault_details, dict):
                can_keys = (
                    "jump_ids", "drive_status", "feedback_age_ms", "raw_positions_rad",
                    "missing_ids_20ms",
                    "missing_ids_budget",
                    "max_feedback_age_ms",
                    "stale_cap_ms",
                    "hardware_faults",
                    "motor_faults",
                    "status_codes",
                    "dt_ms",
                    "stale_ticks",
                    "feedback_ids",
                )
                for k in can_keys:
                    if k in self._wall_fault_details:
                        wall_details[k] = self._wall_fault_details[k]
            self._wall_fault_details = wall_details
        return fault

    def _export_incident_samples(self, w_start_ns: int, w_end_ns: int) -> list[dict[str, Any]]:
        """Snapshot RT motion & tactile ring buffers into JSON-serializable numeric records (background thread)."""
        out: list[dict[str, Any]] = []
        hist = list(self._history)
        tac = list(self._tactile_ring)
        # Downsample slightly if > 1600 ticks to keep incident gz compact (<= ~250KB)
        step = max(1, len(hist) // 1600) if len(hist) > 1600 else 1
        for row in hist[::step]:
            mono_ns = int(row[0])
            if mono_ns < w_start_ns - 100_000_000 or mono_ns > w_end_ns + 100_000_000:
                continue
            q_act = row[6].tolist() if hasattr(row[6], "tolist") else list(row[6])
            q_cmd = row[7].tolist() if hasattr(row[7], "tolist") else list(row[7])
            dq_act = row[8].tolist() if hasattr(row[8], "tolist") else list(row[8])
            tau_act = row[10].tolist() if hasattr(row[10], "tolist") else list(row[10])
            tau_ff = row[11].tolist() if hasattr(row[11], "tolist") else list(row[11])
            q_err_deg = round(max(abs(a - c) for a, c in zip(q_act, q_cmd)) * 180.0 / math.pi, 3) if (q_act and q_cmd) else None
            out.append({
                "stream": "rt_control",
                "monotonic_ns": mono_ns,
                "seq": int(row[1]),
                "mode": str(row[2]),
                "lease_id": str(row[3] or ""),
                "holder": str(row[4] or ""),
                "q_act_rad": [round(float(x), 4) for x in q_act],
                "q_cmd_rad": [round(float(x), 4) for x in q_cmd],
                "dq_act_rad_s": [round(float(x), 4) for x in dq_act],
                "tau_act_nm": [round(float(x), 3) for x in tau_act],
                "tau_ff_nm": [round(float(x), 3) for x in tau_ff],
                "track_err_deg": q_err_deg,
                "gripper_deg": round(float(self._gripper_cmd_deg), 2) if math.isfinite(self._gripper_cmd_deg) else None,
                "valid": True,
            })
        for t_row in tac:
            m_ns = int(t_row.get("monotonic_ns") or 0)
            if w_start_ns - 100_000_000 <= m_ns <= w_end_ns + 100_000_000:
                out.append(t_row)
        return out

    def _record_motion(self, fb, q, dq, tau, mode, reason):
        self._history.append((time.monotonic_ns(), self._state_seq, mode.name, self._lease.lease_id,
                              self._lease.holder, self._last_cmd_hb_seq, fb.q_act.copy(), q.copy(),
                              fb.dq_act.copy(), dq.copy(), fb.tau_act.copy(), tau.copy(), self._wall_status,
                              self._record_command, dict(getattr(fb, "extra", {}) or {})))
        if reason and self._record_until is None:
            post_ticks = max(40, int(round(max(20.0, float(self.robot_cfg.control_hz)) * 3.0)))
            self._record_until = (self._state_seq + post_ticks, reason)
            active_ctx = self._lease_diag_ctx.get(self._lease.lease_id) or {}
            self._incidents.trigger_incident(
                reason_code=str(reason)[:80],
                subsystem="rt_daemon",
                summary=f"RT motion fault: {reason}",
                severity="ERROR",
                details=dict(self._wall_fault_details or {}),
                diag_ctx=active_ctx,
            )
        if self._record_until and self._state_seq >= self._record_until[0]:
            self._flush_history()

    def _flush_history(self):
        if not self._record_until:
            return
        _, reason = self._record_until
        self._record_until = None
        samples = list(self._history)
        signature = self.right_wall.signature
        fault_details = dict(self._wall_fault_details)
        feedback_event = dict(self._feedback_event)
        active_inc_id = self._incidents.active_incident_id()
        def write():
            try:
                from rebot_contracts import get_assets_root
                folder = get_assets_root() / "safety_events" / type(self.backend).__name__
                folder.mkdir(parents=True, exist_ok=True)
                keys = "mono_ns seq mode lease holder heartbeat actual target velocity desired_velocity torque feedforward wall reference feedback".split()
                out_file = folder / f"{self.robot_id}_{time.time_ns()}.json"
                with out_file.open("w") as stream:
                    json.dump(dict(reason=reason, signature=signature,
                                   fault_details=fault_details, feedback_event=feedback_event,
                                   incident_id=active_inc_id,
                                   samples=[dict(zip(keys, row)) for row in samples]),
                              stream, default=lambda a: a.tolist())
                register_artifact("safety_event", out_file, reason_code=str(reason)[:80], incident_id=active_inc_id)
                if active_inc_id:
                    self._incidents.link_artifact(active_inc_id, out_file, "safety_event")
            except OSError:
                pass
        threading.Thread(target=write, daemon=True, name="workspace-recorder").start()

    def _control_step(self, dt_s: float) -> None:
        now_mono = time.monotonic()

        # 0. Lock-free fast-path E-Stop reaction from evdev/RPC
        if self._estop_event.is_set() and not self._estop_latched:
            self.trigger_estop(source=self._estop_req_source or "estop_event")

        # 1. Atomic snapshot of control state under _state_lock (eliminates startup/enable race)
        with self._state_lock:
            bus_released = self._bus_released or bool(self._can_error)
            enabled = self.backend.enabled and not bus_released
            mode = self._mode
            estop = self._estop_latched
            lease_id = self._lease.lease_id
            deadman_blocked = self._deadman_required and not self._deadman_pressed
            q_cmd_snap = self._q_cmd.copy()
            tactile_active = self._tactile_guard_active
            osc_q_null_ref = self._osc_q_null_ref.copy()

        if bus_released:
            self._wall_status = (None, "", None, self._can_error or "总线维护中，无有效反馈")
            if (self.backend.enabled and (self._motion_scope == MotionSafetyScope.CALIBRATION
                                          or self._calibration_home_inhibit)
                    and not self._estop_latched):
                self.trigger_estop("calibration_can_unavailable")
            # While bus is explicitly yielded to MotorStudio/AutoTuner (motors disabled), publish cached state
            return

        fb = self.backend.read_feedback()
        self._reset_feedback = fb
        if isinstance(self.backend, RealB601RSBackend):
            with self._state_lock:
                if getattr(fb, "extra", {}).get("jump_ids"):
                    self._feedback_jump_ids = list(fb.extra["jump_ids"])
                window = self._reset_feedback_window
                sample_time = self.backend.feedback_sample_time
                feedback_now = time.monotonic()
                max_gap = .05 if self.backend.enabled else 1.0
                if (not fb.can_ok or not self.backend.can_feedback_fresh
                        or not self._safety_fault_epoch * 1e-9 <= sample_time <= feedback_now
                        or sample_time <= 0 or feedback_now - sample_time > max_gap
                        or not all(np.isfinite(x).all() for x in (fb.q_act, fb.dq_act, fb.tau_act, fb.gripper_deg))):
                    window.clear()
                elif not window or sample_time > window[-1][0]:
                    if window and sample_time - window[-1][0] > max_gap:
                        window.clear()
                    positions = np.r_[fb.q_act, np.deg2rad(fb.gripper_deg)]
                    window.append((sample_time, positions))
                    while len(window) > 1 and sample_time - window[1][0] >= .20:
                        window.popleft()
                    if float(np.max(np.abs(positions - window[0][1]))) > .005:
                        window.clear()
                        window.append((sample_time, positions))
                elif sample_time < window[-1][0]:
                    window.clear()
        if not all(np.isfinite(x).all() for x in (fb.q_act, fb.dq_act, fb.tau_act, fb.gripper_deg)):
            self._wall_status = (None, "", None, "无效关节反馈")
            if enabled:
                if not self._estop_latched:
                    self.trigger_estop("invalid_feedback")
                # With no usable position, do not send a position target or release the arm.
                # Zero stiffness, damping and the last valid bounded gravity component only.
                if self._last_state.motors_enabled:
                    hold = np.asarray(self._last_state.q_act_rad)
                    gravity = self.dyn.compute_p3_gravity_tau(hold, dt_s, self.robot_cfg.mit_v15)
                    if np.isfinite(gravity).all():
                        self.backend.send_mit(hold, np.zeros(6), np.zeros(6),
                            np.array([12.,12.,12.,4.,4.,4.]), gravity, self._last_state.gripper_deg,
                            gripper_mit=(0.,0.,0.,1.,0.))
            return
        tcp_pos, tcp_rot, J = self.dyn.fk_and_jacobian(fb.q_act)
        reach_r = float(math.hypot(float(tcp_pos[0]), float(tcp_pos[1])))
        self._update_motion_filter(fb, dt_s, now_mono)

        # Disabled / STANDBY_ZERO: do NOT poison GMO or latch M6 on manual arm movement; publish passive state only
        if not enabled or mode == ControlMode.STANDBY_ZERO:
            self._observe_wall(fb, fb.q_act, np.zeros(6), dt_s)
            self._state_seq += 1
            state = JointState(
                robot_id=self.robot_id,
                arm_group=self.robot_cfg.arm_group,
                q_act_rad=fb.q_act.tolist(),
                q_cmd_rad=fb.q_act.tolist(),
                dq_act_rad_s=fb.dq_act.tolist(),
                tau_act_nm=fb.tau_act.tolist(),
                tau_cmd_nm=[0.0] * 6,
                tau_ff_nm=[0.0] * 6,
                tau_ext_gmo_nm=[0.0] * 6,
                t_mos_c=fb.t_mos_c.tolist(),
                tcp_pos_m=(float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2])),
                tcp_quat_wxyz=_rot_to_quat_wxyz(tcp_rot),
                gripper_deg=float(fb.gripper_deg),
                gripper_torque_nm=float(fb.gripper_torque_nm),
                active_mode=mode,
                motors_enabled=False,
                m6_fault_latched=self.supervisor.latched,
                estop_latched=estop,
                thermal_speed_scale=1.0,
                seq=self._state_seq,
                monotonic_ns=time.monotonic_ns(),
            )
            self._last_state = state
            if self.shm_state is not None:
                self.shm_state.write(state)
            return

        # GMO sensorless external torque update (using exact C^T dq De Luca identity)
        M, c_t_dq, g_vec = self.dyn.dynamics_for_gmo(fb.q_act, fb.dq_act)
        tau_ext_gmo, _ = self.gmo.update(M, c_t_dq, g_vec, fb.dq_act, fb.tau_act, dt_s)

        # Evaluate P4 M6 supervisor & 4-stage thermal protection
        # During FREE_TEACH / CARTESIAN_IMPEDANCE (human-guided), track error against q_act so hand-guiding
        # never false-trips M6 while thermal & peak-torque limits stay 100% enforced!
        q_sup_ref = (
            fb.q_act
            if not fb.can_ok or mode in (ControlMode.FREE_TEACH, ControlMode.CARTESIAN_IMPEDANCE)
            else q_cmd_snap
        )
        verdict = self.supervisor.evaluate(q_sup_ref, fb.q_act, fb.tau_act, fb.t_mos_c, dt_s)
        if verdict.latched and not self._m6_logged_latched:
            self._m6_logged_latched = True
            with self._state_lock:
                self._safety_fault_epoch = time.monotonic_ns()
                self._reset_feedback_window.clear()
                if self._estop_latched:
                    self._secondary_faults.append(verdict.reason)
                if mode == ControlMode.SAFE_HOMING:
                    self._home_status, self._home_error = "failed", verdict.reason
                    self._mode = mode = ControlMode.HOLD_GRAVITY
                if mode == ControlMode.TCP_PIVOT:
                    self._pivot_last_guard_reason = f"m6_latched:{verdict.reason}"
                self._q_cmd = fb.q_act.copy()
                self._dq_prev_send[:] = 0.0
                self._ddq_des_filt[:] = 0.0
                self._lease = LeaseInfo(robot_id=self.robot_id)
                self._last_cmd_hb_seq = -1
                self.tcp_pivot.reset()
                self.cart_imp.reset()
                self.osc.reset()
                self.gripper_force.release()
                if not self._estop_latched and mode != ControlMode.SAFE_HOMING:
                    self._mode = ControlMode.HOLD_GRAVITY
                    mode = ControlMode.HOLD_GRAVITY
                q_cmd_snap = self._q_cmd.copy()
            log_hub_event(
                "rt_daemon",
                "m6_fault_latched",
                level="WARNING",
                summary=f"M6 safety supervisor latched ({verdict.reason})",
                data={
                    "reason": verdict.reason,
                    "max_t_mos_c": float(np.max(fb.t_mos_c)) if fb.t_mos_c.size else 25.0,
                },
            )
        elif not verdict.latched:
            self._m6_logged_latched = False
        if verdict.thermal_action == "disconnect":
            self.backend.disable(force=True)
            with self._state_lock:
                if not self._estop_latched:
                    self._safety_fault_epoch = time.monotonic_ns()
                    self._reset_feedback_window.clear()
                self._estop_latched = True
                if self._estop_source:
                    if "thermal_disconnect_140c" not in self._secondary_faults:
                        self._secondary_faults.append("thermal_disconnect_140c")
                else:
                    self._estop_source = "thermal_disconnect_140c"
                self._mode = ControlMode.ESTOP_LATCHED
                estop = True
                mode = ControlMode.ESTOP_LATCHED
                enabled = False
        elif verdict.thermal_action == "return_zero" and mode != ControlMode.SAFE_HOMING and not estop:
            self.request_safe_home(disable_on_done=True)
            with self._state_lock:
                mode = self._mode

        # Read SHM command, tactile frame, and obstacles if available
        # Keep contention on both seqlocks well below the 5 ms servo budget.
        shm_cmd = (self.shm_cmd.read(max_wait_s=.00025) if isinstance(self.shm_cmd, ShmCommandChannel)
                   else self.shm_cmd.read() if self.shm_cmd is not None else None)
        obstacles = self.shm_world.read_obstacles() if self.shm_world is not None else None
        tactile_frame = None
        if self.tactile_guard.v13_enabled and self.shm_tactile is not None:
            tactile_frame = (self.shm_tactile.read(max_wait_s=.00025) if isinstance(self.shm_tactile, ShmTactileChannel)
                             else self.shm_tactile.read())

        watchdog_event: dict[str, Any] | None = None
        with self._state_lock:
            if self.tactile_guard.require_verified:
                self._record_tactile_sample(tactile_frame)
            mode = self._mode
            estop = self._estop_latched
            lease_id = self._lease.lease_id
            deadman_blocked = self._deadman_required and not self._deadman_pressed

            cmd_valid = bool(
                shm_cmd is not None
                and lease_id
                and shm_cmd.lease_id == lease_id
                and shm_cmd.mode == mode
            )
            if cmd_valid and shm_cmd is not None:
                if shm_cmd.heartbeat_seq != self._last_cmd_hb_seq:
                    now_ns = time.monotonic_ns()
                    pkt_age_s = (now_ns - int(shm_cmd.monotonic_ns)) * 1e-9 if shm_cmd.monotonic_ns > 0 else 0.0
                    if pkt_age_s >= -0.05 and pkt_age_s <= max(self.watchdog_timeout_s, 0.25):
                        self._last_cmd_hb_seq = shm_cmd.heartbeat_seq
                        self._last_cmd_rx_mono = now_mono - max(0.0, pkt_age_s)
                        self._lease.last_heartbeat_ns = now_ns

            # 200 ms Upper-Client Crash Watchdog -> HOLD_GRAVITY without dropping torque!
            motion_modes = {
                ControlMode.TRAJ_TRACK,
                ControlMode.GMO_OSC,
                ControlMode.VISUAL_SERVO,
                ControlMode.TELEOP_STREAM,
                ControlMode.POLICY_STREAM,
            }
            if mode in motion_modes and not estop:
                age = now_mono - self._last_cmd_rx_mono
                if age > self.watchdog_timeout_s:
                    watchdog_event = {
                        "holder": self._lease.holder,
                        "lease_id": self._lease.lease_id,
                        "prev_mode": mode.name,
                        "age_ms": round(age * 1000.0, 1),
                        "timeout_ms": round(self.watchdog_timeout_s * 1000.0, 1),
                        "last_cmd_hb_seq": int(self._last_cmd_hb_seq),
                    }
                    if self._lease.holder == "digital_twin_v15":
                        self.teleop_guard.reset()
                        self._q_cmd = fb.q_act.copy()
                        if not self._v13_held:
                            self._gripper_cmd_deg = float(fb.gripper_deg)
                    self._lease = LeaseInfo(robot_id=self.robot_id)
                    self._last_cmd_hb_seq = -1
                    self._mode = ControlMode.HOLD_GRAVITY
                    mode = ControlMode.HOLD_GRAVITY
                    cmd_valid = False
                    self._dq_prev_send[:] = 0.0
            elif mode == ControlMode.TCP_PIVOT and not estop and self._lease.lease_id:
                pivot_idle_s = (time.monotonic_ns() - self._lease.last_heartbeat_ns) * 1e-9 if self._lease.last_heartbeat_ns > 0 else 0.0
                if pivot_idle_s > 3.0:
                    watchdog_event = {
                        "holder": self._lease.holder,
                        "lease_id": self._lease.lease_id,
                        "prev_mode": mode.name,
                        "age_ms": round(pivot_idle_s * 1000.0, 1),
                        "timeout_ms": 3000.0,
                        "last_cmd_hb_seq": int(self._last_cmd_hb_seq),
                    }
                    self._pivot_last_guard_reason = "lease_heartbeat_timeout"
                    self._pivot_gripper_blocked = False
                    self.tcp_pivot.reset()
                    self._lease = LeaseInfo(robot_id=self.robot_id)
                    self._last_cmd_hb_seq = -1
                    self._q_cmd = fb.q_act.copy()
                    self._mode = ControlMode.HOLD_GRAVITY
                    mode = ControlMode.HOLD_GRAVITY
                    self._dq_prev_send[:] = 0.0

        self._arm_still = bool(fb.can_ok and self._has_motion_window() and self._is_motionless(fb))
        grip_before = self._gripper_cmd_deg
        grip_limit = ""
        # Compute actuator targets according to active mode
        if mode == ControlMode.VISUAL_SERVO:
            link6_act = self.dyn.link6_pos(fb.q_act)
            reach_r = float(math.hypot(float(link6_act[0]), float(link6_act[1])))
        kp, kd = self.gain_sched.step(reach_r, dt_s)
        q_send = self._q_cmd.copy()
        dq_send = np.zeros(6, dtype=np.float64)
        if mode not in (ControlMode.TRAJ_TRACK, ControlMode.POLICY_STREAM, ControlMode.TELEOP_STREAM, ControlMode.TCP_PIVOT):
            self._ddq_des_filt[:] = 0.0
        shutdown_mode = mode == ControlMode.SAFE_HOMING
        free_teach_scale: list[float] | None = None
        free_teach_bias: list[float] | None = None
        free_teach_pdelta: list[float] | None = None
        free_teach_sdelta: list[float] | None = None
        free_teach_use_base: bool | None = None
        if mode in (ControlMode.FREE_TEACH, ControlMode.CARTESIAN_IMPEDANCE):
            with self._state_lock:
                cfg_scale = [float(x) for x in self.robot_cfg.mit_v15.gravity_ff_scale[:6]]
                cfg_bias = [float(x) for x in self.robot_cfg.mit_v15.gravity_ff_bias_nm[:6]]
                cfg_pdelta = [float(x) for x in self.robot_cfg.mit_v15.gravity_payload_delta_inertial[:4]]
                cfg_gmode = str(getattr(self.robot_cfg.mit_v15, "gravity_model_mode", "legacy"))
                cal_stale = bool(self.robot_cfg.calibration_status.gravity_stale)
            # Use calibrated gravity scale/bias/payload_delta or static_base_v2 only once calibrated;
            # keep 0.95/0.95/0.92/0.85 fallback (zero bias & delta) while gravity_stale=True.
            if not cal_stale or self._lease.holder == "gravity_comp_test":
                free_teach_scale = [0.0, cfg_scale[1], cfg_scale[2], cfg_scale[3], cfg_scale[4], cfg_scale[5]]
                free_teach_bias = [0.0, cfg_bias[1], cfg_bias[2], cfg_bias[3], cfg_bias[4], cfg_bias[5]]
                free_teach_pdelta = [cfg_pdelta[0], cfg_pdelta[1], cfg_pdelta[2], cfg_pdelta[3]]
                free_teach_sdelta = None  # use calibrated cfg static delta (hash-checked)
                free_teach_use_base = None
            else:
                free_teach_scale = [0.0, 0.95, 0.95, 0.92, 0.85, 0.0]
                free_teach_bias = [0.0] * 6
                free_teach_pdelta = [0.0] * 4
                free_teach_sdelta = []
                free_teach_use_base = False
        tau_ff = self.dyn.compute_p3_gravity_tau(
            self._q_cmd if shutdown_mode else fb.q_act,
            dt_s,
            self.robot_cfg.mit_v15,
            shutdown_mode=shutdown_mode,
            scale_override=free_teach_scale,
            bias_override=free_teach_bias,
            payload_delta_override=free_teach_pdelta,
            static_delta_override=free_teach_sdelta,
            use_static_base_override=free_teach_use_base,
        )

        gravity_only = tau_ff.copy()
        tau_cmd_sent = np.zeros(6, dtype=np.float64)
        tau_ff_sent = np.zeros(6, dtype=np.float64)
        if enabled and self.backend.enabled:
            if estop:
                # Highest precedence: E-Stop stays strictly frozen with high damping + gravity comp
                q_send = self._q_cmd.copy()
                dq_send[:] = 0.0
                kd = np.minimum(kd * 1.35, [18.0, 18.0, 18.0, 5.0, 5.0, 5.0])
            elif mode == ControlMode.SAFE_HOMING and not verdict.latched:
                # Guarded M6 fault / deadman so thermal return_zero, disable, and stop() can ALWAYS park all 7 axes safely
                elapsed_home = max(0.0, now_mono - self._home_start_t)
                u_total = min(1.0, elapsed_home / max(self._home_duration_s, 1e-3))
                s_total = u_total * u_total * (3.0 - 2.0 * u_total)
                segs = self._home_segments
                if segs:
                    idx = min(self._home_seg_idx, len(segs) - 1)
                    q_from, q_to, seg_dur = segs[idx]
                    u_seg = min(1.0, max(0.0, now_mono - self._home_seg_start_t) / max(seg_dur, 1e-3))
                    s_seg = u_seg * u_seg * (3.0 - 2.0 * u_seg)
                    q_send = (1.0 - s_seg) * q_from + s_seg * q_to
                    if u_seg >= 1.0 and idx + 1 < len(segs):
                        self._home_seg_idx = idx + 1
                        self._home_seg_start_t = now_mono
                    on_final_done = (idx == len(segs) - 1) and (u_seg >= 1.0)
                else:
                    q_send = (1.0 - s_total) * self._home_start_q
                    on_final_done = u_total >= 1.0
                self._q_cmd = q_send.copy()
                goal = (1.0 - s_total) * self._home_start_gripper_deg + s_total * self._home_target_gripper_deg
                if self.tactile_guard.require_verified and (
                    self._home_gap or goal < grip_before - .01 or fb.gripper_deg > self._home_target_gripper_deg + 4.
                ):
                    self._home_close_check(tactile_frame, fb, now_mono)
                if self._home_gripper_blocked:
                    self._gripper_cmd_deg = max(grip_before, float(fb.gripper_deg))
                elif self._home_recovering:
                    self._gripper_cmd_deg = max(goal, grip_before - 140.*dt_s)
                    self._home_recovering = self._gripper_cmd_deg > goal + .01
                else:
                    self._gripper_cmd_deg = goal
                dq_send[:] = 0.0
                grip_still = self._home_gripper_still(fb, now_mono, dt_s)
                grip_done = (self._home_gap is None and grip_still
                             and (self._home_gripper_blocked or abs(float(fb.gripper_deg) - self._home_target_gripper_deg) <= 4.0))
                near_zero = float(np.max(np.abs(fb.q_act))) < 0.08 and grip_done
                arm_only_blocked = (
                    float(np.max(np.abs(fb.q_act))) < 0.08
                    and self._home_gripper_blocked
                    and self._home_gap is None
                    and grip_still
                )
                if on_final_done and (near_zero or arm_only_blocked) and fb.can_ok and self._is_motionless(fb):
                    if self._home_settle_since <= 0.0:
                        self._home_settle_since = now_mono
                else:
                    self._home_settle_since = 0.0
                settled = self._home_settle_since > 0.0 and (now_mono - self._home_settle_since) >= 0.25
                hard_timeout = elapsed_home >= (self._home_duration_s + 2.0)
                if hard_timeout and not settled:
                    self.trigger_estop("homing_timeout")
                    self._home_final_deg = round(float(fb.gripper_deg), 2)
                    self._home_error = (
                        f"归位超时，最大关节偏差 {math.degrees(float(np.max(np.abs(fb.q_act)))):.2f}°，"
                        f"臂速峰值 {float(np.max(np.abs(fb.dq_act))):.3f} rad/s，"
                        f"夹爪 {self._home_final_deg}°，速度 {fb.gripper_vel_rad_s:.3f} rad/s，"
                        f"滤波速度 {self._home_j7_lpf:.3f} rad/s，"
                        f"保护 {v13.FAULT_LABELS.get(self._home_grip_reason, self._home_grip_reason or '无')}"
                    )
                    if not grip_done and not self._home_gripper_blocked:
                        self._home_grip_reason = "position_lag"
                        self._home_error += "。夹爪尚未到位或未停稳，请检查机械阻力或电机反馈"
                    self._grip_events.append(("home_result", "failed", self._home_error, self._home_final_deg))
                    q_send = self._q_cmd.copy()
                    dq_send[:] = 0.
                elif settled:
                    self._home_status = "arm_arrived" if self._home_gripper_blocked else "arrived"
                    self._home_error = v13.FAULT_LABELS.get(self._home_grip_reason, self._home_grip_reason)
                    self._home_final_deg = round(float(fb.gripper_deg), 2)
                    self._grip_events.append(("home_result", self._home_status, self._home_grip_reason, self._home_final_deg))
                    disable_now = False
                    with self._state_lock:
                        self._home_settle_since = 0.0
                        self._can_fault_homing_triggered = False
                        if not self._home_gripper_blocked:
                            self._gripper_cmd_deg = self._home_target_gripper_deg
                        self._home_gripper_blocked = False
                        self._home_segments = []
                        self._home_seg_idx = 0
                        if self._home_disable_on_done:
                            disable_now = True
                            self._mode = ControlMode.STANDBY_ZERO
                            mode = ControlMode.STANDBY_ZERO
                            self._set_scope(MotionSafetyScope.NORMAL)
                        else:
                            self._mode = ControlMode.HOLD_GRAVITY
                            mode = ControlMode.HOLD_GRAVITY
                            self._set_scope(MotionSafetyScope.NORMAL)
                    if disable_now:
                        self.backend.disable()
            elif verdict.latched or deadman_blocked or mode == ControlMode.HOLD_GRAVITY:
                # High-damping hold with gravity compensation (zero drop risk),
                # or active low-Kp pure-tau_ff integral equilibrium probe when fault-free.
                with self._state_lock:
                    probe = self._trim_probe
                    brake_probe = self._wall_brake_probe
                if probe is not None and (verdict.latched or deadman_blocked or mode != ControlMode.HOLD_GRAVITY):
                    abort_why = (
                        f"m6_fault_{verdict.reason}"
                        if verdict.latched
                        else ("deadman_released" if deadman_blocked else f"mode_changed_{mode.name}")
                    )
                    self.stop_gravity_trim_probe(abort_why)
                    probe = None
                if brake_probe is not None and (verdict.latched or deadman_blocked or mode != ControlMode.HOLD_GRAVITY):
                    abort_why = (
                        f"m6_fault_{verdict.reason}"
                        if verdict.latched
                        else ("deadman_released" if deadman_blocked else f"mode_changed_{mode.name}")
                    )
                    self.stop_right_wall_brake_probe(abort_why)
                    brake_probe = None
                if probe is not None:
                    with self._state_lock:
                        probe = self._trim_probe
                        if probe is not None:
                            dev_now = float(np.max(np.abs(fb.q_act - probe["q_des"])))
                            vel_now = float(np.max(np.abs(fb.dq_act)))
                            abort_why = ""
                            if (now_mono - float(probe["last_poll_mono"])) > 1.5:
                                abort_why = "poll_watchdog_timeout"
                            elif dev_now > float(probe["max_dev_rad"]):
                                abort_why = f"deviation_limit_{dev_now:.3f}rad"
                            elif vel_now > 0.80:
                                abort_why = f"velocity_limit_{vel_now:.2f}rad_s"
                            elif (now_mono - float(probe["start_mono"])) > 6.5:
                                abort_why = "probe_timeout"

                            if abort_why:
                                self._q_cmd = fb.q_act.copy()
                                self._dq_prev_send[:] = 0.0
                                self.gain_sched.sync_current(probe["kp_probe"], probe["kd_probe"])
                                self._trim_probe = None
                                self._trim_probe_last_result = {
                                    "ok": False,
                                    "active": False,
                                    "done": True,
                                    "aborted": True,
                                    "reason": abort_why,
                                    "direction": int(probe["direction"]),
                                    "q_target_rad": [round(float(v), 5) for v in probe["q_target"]],
                                }
                                q_send = self._q_cmd.copy()
                                dq_send[:] = 0.0
                            else:
                                kp = probe["kp_probe"].copy()
                                kd = probe["kd_probe"].copy()
                                tau_ff_cap = np.minimum(
                                    np.asarray(self.robot_cfg.mit_v15.gravity_ff_max_nm, dtype=np.float64),
                                    np.asarray(HARD_MAX_GRAVITY_TAU_NM, dtype=np.float64),
                                )
                                phase = str(probe["phase"])
                                finished_now = False
                                if phase == "pre_trim":
                                    q_send = probe["q_start"].copy()
                                    dq_send[:] = 0.0
                                    probe["q_des"] = q_send.copy()
                                    err = q_send - fb.q_act
                                    probe["tau_int"] = np.clip(
                                        probe["tau_int"]
                                        + np.where(np.abs(err) > 0.0002, probe["ki"] * err * dt_s, 0.0),
                                        -probe["tau_int_cap"],
                                        probe["tau_int_cap"],
                                    )
                                    tau_ff = np.clip(tau_ff + probe["tau_int"], -tau_ff_cap, tau_ff_cap)
                                    tau_ff[0] = 0.0
                                    if (now_mono - float(probe["phase_start_mono"])) >= float(probe["pre_trim_s"]):
                                        probe["phase"] = "creep"
                                        probe["phase_start_mono"] = now_mono
                                        probe["u"] = 0.0
                                else:
                                    u_prev = float(probe["u"])
                                    du = (float(probe["creep_speed"]) * dt_s) / float(probe["total_span"])
                                    u_next = min(1.0, u_prev + du)
                                    probe["u"] = u_next
                                    q_send = (1.0 - u_next) * probe["q_start"] + u_next * probe["q_end"]
                                    dq_send = (probe["q_end"] - probe["q_start"]) * (
                                        (u_next - u_prev) / max(dt_s, 1e-4)
                                    )
                                    probe["q_des"] = q_send.copy()
                                    err = q_send - fb.q_act
                                    probe["tau_int"] = np.clip(
                                        probe["tau_int"]
                                        + np.where(np.abs(err) > 0.0002, probe["ki"] * err * dt_s, 0.0),
                                        -probe["tau_int_cap"],
                                        probe["tau_int_cap"],
                                    )
                                    tau_ff = np.clip(tau_ff + probe["tau_int"], -tau_ff_cap, tau_ff_cap)
                                    tau_ff[0] = 0.0
                                    if (
                                        u_next > 0.0
                                        and float(np.max(np.abs(fb.q_act[1:5] - probe["q_target"][1:5])))
                                        <= float(probe.get("eff_capture_window_rad", max(float(probe["capture_window_rad"]), 0.010)))
                                    ):
                                        probe["buf_q"].append(fb.q_act.copy())
                                        probe["buf_tau_ff"].append(tau_ff.copy())
                                        probe["buf_tau_kp"].append((kp * err).copy())
                                        probe["buf_tau_act"].append(fb.tau_act.copy())
                                    if u_next >= 1.0:
                                        if len(probe["buf_q"]) < 3:
                                            self._trim_probe = None
                                            self._trim_probe_last_result = dict(ok=False, active=False,
                                                done=True, aborted=True, reason="missed_capture_window")
                                            q_send = fb.q_act.copy()
                                            dq_send[:] = 0.
                                            tau_ff = gravity_only.copy()
                                        else:
                                            finished_now = True

                                self._q_cmd = q_send.copy()
                                self.gain_sched.sync_current(kp, kd)

                                if finished_now:
                                    q_med = np.median(np.asarray(probe["buf_q"], dtype=np.float64), axis=0)
                                    ff_med = np.median(np.asarray(probe["buf_tau_ff"], dtype=np.float64), axis=0)
                                    kp_med = np.median(np.asarray(probe["buf_tau_kp"], dtype=np.float64), axis=0)
                                    act_med = np.median(np.asarray(probe["buf_tau_act"], dtype=np.float64), axis=0)
                                    self._q_cmd = fb.q_act.copy()
                                    self._dq_prev_send[:] = 0.0
                                    self.gain_sched.sync_current(kp, kd)
                                    self._trim_probe = None
                                    self._trim_probe_last_result = {
                                        "ok": True,
                                        "active": False,
                                        "done": True,
                                        "aborted": False,
                                        "reason": "ok",
                                        "phase": "done",
                                        "direction": int(probe["direction"]),
                                        "q_target_rad": [round(float(v), 5) for v in probe["q_target"]],
                                        "q_act_med_rad": [round(float(v), 5) for v in q_med],
                                        "tau_ff_med_nm": [round(float(v), 5) for v in ff_med],
                                        "tau_kp_err_med_nm": [round(float(v), 5) for v in kp_med],
                                        "tau_act_med_nm": [round(float(v), 5) for v in act_med],
                                        "samples": len(probe["buf_q"]),
                                    }
                elif brake_probe is not None:
                    with self._state_lock:
                        bp = self._wall_brake_probe
                        if bp is not None:
                            cur_clear = float(self.right_wall.clearances(fb.q_act).min())
                            bp["min_clearance_m"] = min(float(bp["min_clearance_m"]), cur_clear)
                            bp["dt_samples"].append(float(dt_s))
                            can_age = float(dt_s)
                            if isinstance(self.backend, RealB601RSBackend):
                                last_reply_mono = getattr(self.backend, "last_reply_mono", None)
                                if last_reply_mono is not None:
                                    age_cand = now_mono - float(last_reply_mono)
                                    if 0.0 <= age_cand <= 0.5:
                                        can_age = age_cand
                                else:
                                    last_reply = getattr(self.backend, "last_reply_time", None)
                                    if last_reply is not None:
                                        age_cand = now_mono - float(last_reply)
                                        if 0.0 <= age_cand <= 0.5:
                                            can_age = age_cand
                            bp["can_age_samples"].append(can_age)
                            abort_why = ""
                            if not fb.can_ok:
                                abort_why = "can_feedback_lost"
                            elif (now_mono - float(bp["last_poll_mono"])) > 2.5:
                                abort_why = "poll_watchdog_timeout"
                            elif (now_mono - float(bp["start_mono"])) > 5.0:
                                abort_why = "probe_timeout"
                            elif RIGHT_WALL_ENABLED and cur_clear < max(0.105, float(bp["start_clearance_m"]) - 0.010):
                                abort_why = "right_wall_clearance_drop"
                            elif abs(float(fb.q_act[0] - bp["q_start"][0])) > float(bp["max_stroke_rad"]):
                                abort_why = "stroke_limit_exceeded"
                            elif float(np.max(np.abs(fb.q_act[1:6] - bp["q_start"][1:6]))) > 0.10:
                                abort_why = "other_joint_drift"
                            elif float(np.max(np.abs(fb.dq_act))) > 1.0:
                                abort_why = "speed_limit_exceeded"

                            if abort_why:
                                self._q_cmd = fb.q_act.copy()
                                self._dq_prev_send[:] = 0.0
                                self._wall_brake_probe = None
                                self._wall_brake_probe_last_result = {
                                    "ok": False,
                                    "active": False,
                                    "done": True,
                                    "aborted": True,
                                    "reason": abort_why,
                                    "phase": "aborted",
                                    "direction": int(bp["direction"]),
                                    "stroke_deg": round(abs(float(fb.q_act[0] - bp["q_start"][0])) * 180.0 / math.pi, 1),
                                    "min_clearance_mm": round(float(bp["min_clearance_m"]) * 1000.0, 1),
                                    "signature": self.right_wall.signature,
                                }
                                q_send = self._q_cmd.copy()
                                dq_send[:] = 0.0
                            elif str(bp["phase"]) == "accel":
                                t_phase = now_mono - float(bp["phase_start_mono"])
                                v_cmd = float(bp["direction"]) * min(
                                    float(bp["v_target"]),
                                    float(bp["accel_cmd"]) * max(t_phase, float(dt_s)),
                                )
                                q_des = bp["q_des"]
                                q_des[0] = float(
                                    np.clip(
                                        q_des[0] + v_cmd * dt_s,
                                        float(self.shield.q_min[0]) + 0.06,
                                        float(self.shield.q_max[0]) - 0.06,
                                    )
                                )
                                q_des[1:6] = bp["q_start"][1:6]
                                q_send = q_des.copy()
                                dq_send = np.array([v_cmd, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                                tau_ff = gravity_only.copy()
                                tau_ff[0] = 0.0
                                bp["accel_tail"].append((now_mono, float(fb.q_act[0]), float(fb.dq_act[0])))
                                if len(bp["accel_tail"]) > 4:
                                    del bp["accel_tail"][:-4]
                                disp0 = abs(float(fb.q_act[0] - bp["q_start"][0]))
                                spd0 = abs(float(fb.dq_act[0]))
                                if (
                                    (disp0 >= float(bp["accel_stroke_rad"]) and spd0 >= 0.20)
                                    or (t_phase >= 0.55 and spd0 >= 0.20)
                                    or t_phase >= 0.90
                                ):
                                    bp["phase"] = "brake"
                                    bp["brake_cmd_mono"] = now_mono
                                    bp["q_brake_anchor"] = fb.q_act.copy()
                                    bp["stopped_ticks"] = 0
                                self._q_cmd = q_send.copy()
                            else:
                                kp = np.array([60.0, 60.0, 60.0, 25.0, 20.0, 15.0], dtype=np.float64)
                                kd = np.array([18.0, 18.0, 18.0, 5.0, 5.0, 5.0], dtype=np.float64)
                                q_send = bp["q_brake_anchor"].copy()
                                dq_send = np.zeros(6, dtype=np.float64)
                                tau_ff = gravity_only.copy()
                                tau_ff[0] = 0.0
                                t_rel = now_mono - float(bp["brake_cmd_mono"])
                                bp["brake_trace"].append((t_rel, float(fb.q_act[0]), float(fb.dq_act[0])))
                                last_q0 = bp.get("last_q0", float(fb.q_act[0]))
                                bp["last_q0"] = float(fb.q_act[0])
                                dq0_stopped = (
                                    abs(float(self._dq_lpf[0])) <= 0.04 and abs(float(fb.q_act[0]) - last_q0) <= 0.0015
                                    if self._has_motion_window()
                                    else abs(float(fb.dq_act[0])) <= 0.03
                                )
                                if dq0_stopped:
                                    bp["stopped_ticks"] = int(bp["stopped_ticks"]) + 1
                                else:
                                    bp["stopped_ticks"] = 0
                                self._q_cmd = q_send.copy()
                                if int(bp["stopped_ticks"]) >= 6 or t_rel >= 1.5:
                                    self._finalize_wall_brake_probe(bp, fb, kp, kd)
                                    q_send = self._q_cmd.copy()
                else:
                    q_send = self._q_cmd.copy()
                    dq_send[:] = 0.0
            elif mode == ControlMode.FREE_TEACH:
                # Runaway protection: lock smoothly back into HOLD_GRAVITY if unattended flyaway velocity persists
                pitch_dq = float(np.max(np.abs(fb.dq_act[1:4])))
                all_dq = float(np.max(np.abs(fb.dq_act[:6])))
                if pitch_dq > FREE_TEACH_PITCH_RUNAWAY_RAD_S:
                    self._ft_runaway_accum_s += dt_s
                else:
                    self._ft_runaway_accum_s = max(0.0, self._ft_runaway_accum_s - 2.0 * dt_s)
                if all_dq > FREE_TEACH_ALL_RUNAWAY_RAD_S:
                    self._ft_fast_runaway_accum_s += dt_s
                else:
                    self._ft_fast_runaway_accum_s = max(0.0, self._ft_fast_runaway_accum_s - 2.0 * dt_s)

                if (
                    self._ft_runaway_accum_s >= FREE_TEACH_PITCH_RUNAWAY_WINDOW_S
                    or self._ft_fast_runaway_accum_s >= FREE_TEACH_ALL_RUNAWAY_WINDOW_S
                ):
                    worst_j = int(np.argmax(np.abs(fb.dq_act[:6]))) + 1
                    worst_deg_s = math.degrees(float(fb.dq_act[worst_j - 1]))
                    guard_reason = f"free_teach_runaway_J{worst_j}_{worst_deg_s:+.0f}deg_s"
                    with self._state_lock:
                        self._lease = LeaseInfo(robot_id=self.robot_id)
                        self._mode = ControlMode.HOLD_GRAVITY
                        mode = ControlMode.HOLD_GRAVITY
                        self._q_cmd = fb.q_act.copy()
                        self._dq_prev_send[:] = 0.0
                        self._ft_runaway_accum_s = 0.0
                        self._ft_fast_runaway_accum_s = 0.0
                        self._ft_last_guard_reason = guard_reason
                    q_send = self._q_cmd.copy()
                    dq_send[:] = 0.0
                    kd = np.minimum(kd * 1.15, [16.0, 16.0, 16.0, 5.0, 5.0, 5.0])
                    log_hub_event(
                        "rt_daemon",
                        "free_teach_runaway_guard",
                        level="WARNING",
                        summary=f"FREE_TEACH runaway guard locked to HOLD_GRAVITY ({guard_reason})",
                        data={
                            "reason": guard_reason,
                            "worst_joint": f"J{worst_j}",
                            "dq_deg_s": round(worst_deg_s, 1),
                        },
                    )
                else:
                    # High-ratio gravity comp + progressive viscous speed governor + outward joint/table cushions
                    with self._state_lock:
                        use_light_ft = bool(
                            self._lease.holder != "gravity_comp_test"
                            and not self.robot_cfg.calibration_status.gravity_stale
                            and getattr(self.robot_cfg.mit_v15, "gravity_model_mode", "legacy") == "static_base_v2"
                        )
                    if use_light_ft:
                        # Responsive zero-stiffness hand-guiding when static_base_v2 is active & validated
                        kp = np.zeros(6, dtype=np.float64)
                        kd = np.array([0.8, 1.0, 0.9, 0.35, 0.35, 0.25], dtype=np.float64)
                    else:
                        kp = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3], dtype=np.float64)
                        kd = np.array([1.8, 2.2, 2.0, 0.8, 0.8, 0.6], dtype=np.float64)
                    q_send = fb.q_act.copy()
                    for i in range(6):
                        abs_dq = abs(float(fb.dq_act[i]))
                        if abs_dq > FREE_TEACH_VISCOUS_START_RAD_S:
                            excess = abs_dq - FREE_TEACH_VISCOUS_START_RAD_S
                            kd_extra = min(9.8, 6.0 * excess) if i < 3 else min(2.4, 1.8 * excess)
                            kd[i] = float(kd[i]) + kd_extra
                    # Smooth outward viscous cushion near soft limits + restoring cushion at hard limits
                    for i in range(6):
                        dist_lo = float(fb.q_act[i] - self.dyn.q_min[i])
                        dist_hi = float(self.dyn.q_max[i] - fb.q_act[i])
                        if dist_lo < 0.10 and fb.dq_act[i] < -0.05:
                            prox = max(0.0, min(1.0, (0.10 - dist_lo) / 0.10))
                            kd[i] = max(kd[i], (5.5 if i < 3 else 2.2) * prox + kd[i] * (1.0 - prox))
                        elif dist_hi < 0.10 and fb.dq_act[i] > 0.05:
                            prox = max(0.0, min(1.0, (0.10 - dist_hi) / 0.10))
                            kd[i] = max(kd[i], (5.5 if i < 3 else 2.2) * prox + kd[i] * (1.0 - prox))

                        if fb.q_act[i] < self.dyn.q_min[i] and fb.dq_act[i] < 0.0:
                            q_send[i] = self.dyn.q_min[i]
                            kp[i] = 16.0 if i < 3 else 8.0
                        elif fb.q_act[i] > self.dyn.q_max[i] and fb.dq_act[i] > 0.0:
                            q_send[i] = self.dyn.q_max[i]
                            kp[i] = 16.0 if i < 3 else 8.0
                    # Soft table floor upward push only when TCP is actively pushed below table_z_m + clearance
                    z_min_ft = float(self.robot_cfg.safety_shield.table_z_m) + 0.025
                    if float(tcp_pos[2]) < z_min_ft and float(np.max(np.abs(fb.q_act))) > 0.15:
                        f_up = np.array([0.0, 0.0, min(14.0, 200.0 * (z_min_ft - float(tcp_pos[2])))], dtype=np.float64)
                        tau_ff = tau_ff + J[:3, :].T @ f_up
                    tau_ff = tau_ff + self.dyn.compute_free_teach_friction_assist(fb.dq_act, self.robot_cfg.mit_v15)
                    self._q_cmd = fb.q_act.copy()
                    self.gain_sched.sync_current(kp, kd)
            elif mode == ControlMode.CARTESIAN_IMPEDANCE:
                pitch_dq = float(np.max(np.abs(fb.dq_act[1:4])))
                all_dq = float(np.max(np.abs(fb.dq_act[:6])))
                if pitch_dq > IMPEDANCE_PITCH_RUNAWAY_RAD_S:
                    self._imp_runaway_accum_s += dt_s
                else:
                    self._imp_runaway_accum_s = max(0.0, self._imp_runaway_accum_s - 2.0 * dt_s)
                if all_dq > IMPEDANCE_ALL_RUNAWAY_RAD_S:
                    self._imp_fast_runaway_accum_s += dt_s
                else:
                    self._imp_fast_runaway_accum_s = max(0.0, self._imp_fast_runaway_accum_s - 2.0 * dt_s)

                if (
                    self._imp_runaway_accum_s >= IMPEDANCE_PITCH_RUNAWAY_WINDOW_S
                    or self._imp_fast_runaway_accum_s >= IMPEDANCE_ALL_RUNAWAY_WINDOW_S
                ):
                    worst_j = int(np.argmax(np.abs(fb.dq_act[:6]))) + 1
                    worst_deg_s = math.degrees(float(fb.dq_act[worst_j - 1]))
                    guard_reason = f"cartesian_impedance_runaway_J{worst_j}_{worst_deg_s:+.0f}deg_s"
                    with self._state_lock:
                        self._lease = LeaseInfo(robot_id=self.robot_id)
                        self._mode = ControlMode.HOLD_GRAVITY
                        mode = ControlMode.HOLD_GRAVITY
                        self._q_cmd = fb.q_act.copy()
                        self._dq_prev_send[:] = 0.0
                        self._imp_runaway_accum_s = 0.0
                        self._imp_fast_runaway_accum_s = 0.0
                        self._imp_last_guard_reason = guard_reason
                        self.cart_imp.reset()
                    q_send = self._q_cmd.copy()
                    dq_send[:] = 0.0
                    kd = np.minimum(kd * 1.15, [16.0, 16.0, 16.0, 5.0, 5.0, 5.0])
                    log_hub_event(
                        "rt_daemon",
                        "cartesian_impedance_runaway_guard",
                        level="WARNING",
                        summary=f"CARTESIAN_IMPEDANCE runaway guard locked to HOLD_GRAVITY ({guard_reason})",
                        data={
                            "reason": guard_reason,
                            "worst_joint": f"J{worst_j}",
                            "dq_deg_s": round(worst_deg_s, 1),
                        },
                    )
                else:
                    mit_cfg = self.robot_cfg.mit_v15
                    fc_cal = np.maximum(
                        np.asarray(getattr(mit_cfg, "dynamics_coulomb_nm", [0.0] * 6)[:6], dtype=np.float64),
                        0.0,
                    )
                    fc_cal = np.where(np.isfinite(fc_cal), fc_cal, 0.0)
                    coulomb_cal = bool(np.any(fc_cal > 1e-5))
                    if self.cart_imp.config.submode == "impedance":
                        fc_eff = fc_cal if coulomb_cal else IMPEDANCE_NOMINAL_COULOMB_NM
                        raw_scale = self.cart_imp.config.fric_assist_scale
                        fric_scale = min(
                            max(0.0, float(0.40 if raw_scale is None else raw_scale)),
                            HARD_MAX_FRIC_ASSIST_SCALE,
                        )
                        tau_fric = np.zeros(6, dtype=np.float64)
                        if fric_scale > 1e-6:
                            v_dead = 0.12
                            v_span = 0.18
                            dq_arr = np.where(np.isfinite(fb.dq_act), fb.dq_act, 0.0)
                            for i in range(6):
                                adq = abs(float(dq_arr[i]))
                                if adq > v_dead:
                                    tau_fric[i] = math.copysign(
                                        fric_scale * float(fc_eff[i]) * math.tanh((adq - v_dead) / v_span),
                                        float(dq_arr[i]),
                                    )
                            tau_fric = np.clip(tau_fric, -0.55, 0.55)
                    elif self.cart_imp.config.fric_assist_scale is not None:
                        fric_scale = min(
                            max(0.0, float(self.cart_imp.config.fric_assist_scale)),
                            HARD_MAX_FRIC_ASSIST_SCALE,
                        )
                        if fric_scale > 1e-6 and coulomb_cal:
                            v0 = max(0.02, float(getattr(mit_cfg, "free_teach_fric_v0_rad_s", 0.10)))
                            dq_arr = np.where(np.isfinite(fb.dq_act), fb.dq_act, 0.0)
                            tau_fric = fric_scale * fc_cal * np.tanh(dq_arr / v0)
                            tau_fric[0] = 0.0
                            tau_fric = np.clip(tau_fric, -1.0, 1.0)
                        else:
                            tau_fric = np.zeros(6, dtype=np.float64)
                    else:
                        tau_fric = self.dyn.compute_free_teach_friction_assist(fb.dq_act, mit_cfg)

                    tau_imp, kd_imp, tel_imp = self.cart_imp.compute_step(
                        fb.q_act,
                        fb.dq_act,
                        tau_ff,
                        tau_fric_assist=tau_fric,
                        ws_min_m=self.shield.ws_min,
                        ws_max_m=self.shield.ws_max,
                        ws_max_radius_m=float(self.robot_cfg.safety_shield.workspace_max_radius_m),
                        table_z_m=float(self.robot_cfg.safety_shield.table_z_m),
                        q_min=self.dyn.q_min,
                        q_max=self.dyn.q_max,
                        dt_s=dt_s,
                    )
                    for i in range(6):
                        abs_dq = abs(float(fb.dq_act[i]))
                        if abs_dq > IMPEDANCE_VISCOUS_START_RAD_S:
                            excess = abs_dq - IMPEDANCE_VISCOUS_START_RAD_S
                            kd_extra = min(8.0, 5.0 * excess) if i < 3 else min(2.0, 1.5 * excess)
                            kd_imp[i] = float(kd_imp[i]) + kd_extra
                    tel_imp.kd_motor = [round(float(x), 4) for x in kd_imp]
                    self._imp_perf_pos_err_max_mm = max(
                        self._imp_perf_pos_err_max_mm, float(tel_imp.pos_err_norm_m) * 1000.0
                    )
                    self._imp_perf_rot_err_max_deg = max(
                        self._imp_perf_rot_err_max_deg, math.degrees(float(tel_imp.rot_err_norm_rad))
                    )
                    self._imp_perf_f_max_n = max(self._imp_perf_f_max_n, float(np.linalg.norm(tel_imp.f_cart_n)))
                    self._imp_perf_m_max_nm = max(self._imp_perf_m_max_nm, float(np.linalg.norm(tel_imp.m_cart_nm)))
                    self._imp_perf_dq_max_rad_s = max(
                        self._imp_perf_dq_max_rad_s, float(np.max(np.abs(fb.dq_act[:6])))
                    )
                    self._imp_perf_tau_max_nm = max(
                        self._imp_perf_tau_max_nm, float(np.max(np.abs(tau_imp[:6])))
                    )
                    if tel_imp.saturated:
                        self._imp_perf_sat_ticks += 1
                    kp = np.zeros(6, dtype=np.float64)
                    kd = kd_imp
                    q_send = fb.q_act.copy()
                    dq_send[:] = 0.0
                    tau_ff = tau_imp
                    self._q_cmd = fb.q_act.copy()
                    self.gain_sched.sync_current(kp, kd)
            elif mode == ControlMode.TCP_PIVOT:
                piv_res = self.tcp_pivot.compute_step(
                    fb.q_act,
                    fb.dq_act,
                    fb.tau_act,
                    float(fb.gripper_deg),
                    kp_base=kp,
                    kd_base=kd,
                    ws_min_m=self.shield.ws_min,
                    ws_max_m=self.shield.ws_max,
                    ws_max_radius_m=float(self.robot_cfg.safety_shield.workspace_max_radius_m),
                    table_z_m=float(self.robot_cfg.safety_shield.table_z_m),
                    table_clearance_m=float(self.robot_cfg.safety_shield.table_clearance_m),
                    thermal_scale=verdict.thermal_speed_scale,
                    dt_s=dt_s,
                    now_mono=now_mono,
                )
                if piv_res.guard_reason:
                    self._pivot_last_guard_reason = piv_res.guard_reason
                q_send = piv_res.q_send
                dq_send = piv_res.dq_send
                kp = piv_res.kp
                kd = piv_res.kd
                self._q_cmd = piv_res.q_cmd_kin.copy()
                self._gripper_cmd_deg = self.ee_adapter.clamp_command(piv_res.gripper_cmd_deg)
                self.gain_sched.sync_current(kp, kd)

                raw_ddq = (dq_send - self._dq_prev_send) / max(dt_s, 1e-3)
                alpha_ddq = dt_s / (0.025 + dt_s)
                self._ddq_des_filt = np.clip(
                    self._ddq_des_filt + alpha_ddq * (raw_ddq - self._ddq_des_filt),
                    -6.0,
                    6.0,
                )
                self._dq_prev_send = dq_send.copy()
                piv_cfg = self.tcp_pivot.config
                if piv_cfg.dyn_ff_enable and float(piv_cfg.dyn_ff_scale) > 1e-6:
                    tau_ff = tau_ff + self.dyn.compute_traj_dynamic_ff(
                        fb.q_act,
                        dq_send,
                        self._ddq_des_filt,
                        self.robot_cfg.mit_v15,
                        enable_override=True,
                        dyn_scale_override=min(1.0, float(piv_cfg.dyn_ff_scale)),
                    )

                tel_p = piv_res.telemetry
                act_mm = float(tel_p.actual_pos_err_norm_m) * 1000.0
                cmd_mm = float(tel_p.cmd_pos_err_norm_m) * 1000.0
                self._pivot_perf_act_err_max_mm = max(self._pivot_perf_act_err_max_mm, act_mm)
                self._pivot_perf_cmd_err_max_mm = max(self._pivot_perf_cmd_err_max_mm, cmd_mm)
                self._pivot_perf_act_err_samples.append(act_mm)
                self._pivot_perf_vel_scale_min = min(self._pivot_perf_vel_scale_min, float(tel_p.vel_scale))
                self._pivot_perf_dq_max_rad_s = max(
                    self._pivot_perf_dq_max_rad_s, float(np.max(np.abs(fb.dq_act[:6])))
                )
                self._pivot_perf_tau_max_nm = max(
                    self._pivot_perf_tau_max_nm, float(np.max(np.abs(fb.tau_act[:6])))
                )
                if tel_p.saturated:
                    self._pivot_perf_sat_ticks += 1

                if piv_res.finished_stop:
                    with self._state_lock:
                        self._lease = LeaseInfo(robot_id=self.robot_id)
                        self._mode = ControlMode.HOLD_GRAVITY
                        mode = ControlMode.HOLD_GRAVITY
                        self._q_cmd = piv_res.q_cmd_kin.copy()
                        self._dq_prev_send[:] = 0.0
                        self._pivot_gripper_blocked = False
                        self.tcp_pivot.reset()
                    dq_send[:] = 0.0
                    log_hub_event(
                        "rt_daemon",
                        "tcp_pivot_stop_settled",
                        level="INFO",
                        summary=f"TCP_PIVOT returned to anchor and entered HOLD_GRAVITY (act_err_max={tel_p.actual_err_max_mm:.2f}mm, p95={tel_p.actual_err_p95_mm:.2f}mm)",
                        data={
                            "actual_err_max_mm": tel_p.actual_err_max_mm,
                            "actual_err_p95_mm": tel_p.actual_err_p95_mm,
                            "cmd_err_max_mm": tel_p.cmd_err_max_mm,
                            "trace_file": tel_p.trace_file,
                        },
                    )
            elif mode == ControlMode.GMO_OSC and cmd_valid and shm_cmd is not None:
                ws_lo = np.array(
                    [
                        self.shield.ws_min[0],
                        self.shield.ws_min[1],
                        max(self.shield.ws_min[2], self.robot_cfg.safety_shield.table_z_m + 0.002),
                    ],
                    dtype=np.float64,
                )
                contact = self._lease.holder in ("contact_wipe", "contact_place")
                tcp_goal = np.asarray(shm_cmd.tcp_pos_des_m, dtype=np.float64)
                feed = np.asarray(shm_cmd.osc_force_des_n, dtype=np.float64)
                blocked = False
                if contact or (shm_cmd.cbf_enabled and self.cbf.enabled):
                    try:
                        # Include the feed-forward push in the barrier test. A constrained
                        # torque target cannot be replaced by a joint velocity projection.
                        v = np.clip((tcp_goal - tcp_pos) * 10. + .004 * feed, -.08, .08)
                        dq = J[:3].T @ np.linalg.solve(J[:3] @ J[:3].T + 1e-5*np.eye(3), v)
                        cbf_res = self.cbf.filter_velocity(dq, tcp_pos, J, obstacles)
                        blocked = (not np.isfinite(dq).all() or cbf_res.active
                                   or cbf_res.solver_status not in ("nominal_safe", "no_obstacles")
                                   or cbf_res.min_clearance_m < 0.
                                   or (contact and (not shm_cmd.cbf_enabled or obstacles is None or
                                       not 0 <= time.monotonic_ns()-obstacles.monotonic_ns < 500_000_000)))
                    except Exception:
                        blocked = True
                    if blocked:
                        tcp_goal, feed = tcp_pos, np.zeros(3)
                        self.trigger_estop("osc_barrier_stop")
                tau_osc = self.osc.compute_torque(
                    fb.q_act,
                    fb.dq_act,
                    tcp_goal,
                    stiffness_xyz=shm_cmd.osc_stiffness_xyz,
                    force_ff_xyz=feed,
                    orientation_wxyz=shm_cmd.tcp_quat_des_wxyz if contact and not blocked else None,
                    q_null_ref=osc_q_null_ref,
                    ws_min_m=ws_lo,
                    ws_max_m=self.shield.ws_max,
                    q_min=self.shield.q_min,
                    q_max=self.shield.q_max,
                    dt_s=dt_s,
                )
                kp = np.zeros(6)
                kd = np.array([1.2, 1.5, 1.5, 0.8, 0.8, 0.6], dtype=np.float64)
                q_send = fb.q_act.copy()
                self._q_cmd = fb.q_act.copy()
                tau_ff = tau_osc
                if not blocked:
                    self._gripper_cmd_deg = self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                self.gain_sched.sync_current(kp, kd)
            elif mode == ControlMode.TELEOP_STREAM and cmd_valid and shm_cmd is not None:
                t_res = self.teleop_guard.step(
                    q_des_raw=np.asarray(shm_cmd.q_des_rad, dtype=np.float64),
                    armed_req=shm_cmd.armed,
                    q_cmd=self._q_cmd,
                    q_act=fb.q_act,
                    tcp_pos=tcp_pos,
                    dt_s=dt_s,
                    cmd_age_s=max(0.0, now_mono - self._last_cmd_rx_mono),
                    max_speed_deg_s=math.degrees(shm_cmd.max_speed_rad_s),
                    supervisor_latched=verdict.latched,
                    thermal_scale=verdict.thermal_speed_scale,
                    jacobian_6x6=J,
                )
                if t_res.trigger_return_home and self._lease.holder == "digital_twin_v15":
                    self.trigger_estop("v15:" + t_res.reason)
                elif t_res.trigger_return_home:
                    self._ddq_des_filt[:] = 0.0
                    self.request_safe_home(disable_on_done=False)
                else:
                    q_send = t_res.q_cmd_next
                    dq_send = t_res.dq_cmd_safe * 0.85
                    self._q_cmd = q_send.copy()
                    if t_res.armed:
                        raw_ddq = (dq_send - self._dq_prev_send) / max(dt_s, 1e-3)
                        alpha_ddq = dt_s / (0.025 + dt_s)
                        self._ddq_des_filt = np.clip(
                            self._ddq_des_filt + alpha_ddq * (raw_ddq - self._ddq_des_filt),
                            -6.0,
                            6.0,
                        )
                        self._dq_prev_send = dq_send.copy()
                        if self.robot_cfg.mit_v15.traj_dyn_ff_enable:
                            tau_ff = tau_ff + self.dyn.compute_traj_dynamic_ff(
                                fb.q_act, dq_send, self._ddq_des_filt, self.robot_cfg.mit_v15
                            )
                    else:
                        self._ddq_des_filt[:] = 0.0
                        self._dq_prev_send[:] = 0.0
                    if t_res.armed:
                        target_grip = self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                        if self.tactile_guard.require_verified and target_grip < grip_before:
                            if shm_cmd.tactile_guard_enabled and v13.ready(tactile_frame):
                                self.tactile_guard.set_tier("L4_standard")
                                dec = self.tactile_guard.step(tactile_frame, grip_before)
                                self._gripper_cmd_deg = max(target_grip, dec.gripper_deg_cmd)
                        else:
                            self._gripper_cmd_deg = target_grip
            elif mode == ControlMode.VISUAL_SERVO and cmd_valid and shm_cmd is not None:
                # VISUAL_SERVO (v14): L2 runs its own 4-layer PBVS+SafetyShield on link6;
                # L0 enforces unbypassable hard wall, table floor, joint limits, HARD_MAX_JOINT_SPEED,
                # and true 200 Hz P1+FOH backward interpolation without double-shielding or 50 Hz chopping.
                q_des = np.asarray(shm_cmd.q_des_rad, dtype=np.float64)
                dq_nom = np.asarray(shm_cmd.dq_des_rad_s, dtype=np.float64)
                if not np.all(np.isfinite(q_des)) or not np.all(np.isfinite(dq_nom)):
                    q_send = self._q_cmd.copy()
                    dq_send[:] = 0.0
                    self._dq_prev_send[:] = 0.0
                else:
                    link6_p = self.dyn.link6_pos(self._q_cmd)
                    m_hw = float(self.shield.cfg.hard_wall_margin_m)
                    in_exempt = self.shield._in_grasp_exempt_cylinder(tcp_pos, shm_cmd.exempt_grasp_center_m)
                    z_floor_hw = (
                        float(self.shield.cfg.table_z_m)
                        if in_exempt
                        else float(self.shield.ws_min[2])
                    )
                    lo_hw = np.array(
                        [
                            min(-0.10, float(self.shield.ws_min[0])) - m_hw,
                            float(self.shield.ws_min[1]) - m_hw,
                            z_floor_hw - m_hw,
                        ],
                        dtype=np.float64,
                    )
                    hi_hw = self.shield.ws_max + m_hw
                    r_link6 = float(math.hypot(float(link6_p[0]), float(link6_p[1])))
                    hard_breach = bool(
                        not np.all(np.isfinite(link6_p))
                        or np.any(link6_p < lo_hw)
                        or np.any(link6_p > hi_hw)
                        or r_link6 > float(self.shield.cfg.workspace_max_radius_m) + m_hw
                    )
                    if hard_breach:
                        self.request_safe_home(disable_on_done=False)
                    else:
                        q_lo_eff = np.minimum(self.shield.q_min, self._q_cmd)
                        q_hi_eff = np.maximum(self.shield.q_max, self._q_cmd)
                        q_des_safe = np.clip(q_des, q_lo_eff, q_hi_eff)

                        t_scale = float(np.clip(verdict.thermal_speed_scale, 0.20, 1.0))
                        req_cap = max(0.05, float(shm_cmd.max_speed_rad_s))
                        v_cap = np.minimum(HARD_MAX_JOINT_SPEED, req_cap) * t_scale

                        dq_des_safe = np.clip(dq_nom, -v_cap, v_cap)
                        outward_lo = (self._q_cmd <= self.shield.q_min + 0.005) & (dq_des_safe < 0.0)
                        outward_hi = (self._q_cmd >= self.shield.q_max - 0.005) & (dq_des_safe > 0.0)
                        dq_des_safe = np.where(outward_lo | outward_hi, 0.0, dq_des_safe)

                        if shm_cmd.cbf_enabled and self.cbf.enabled:
                            tcp_pos_cmd, _, J_cmd = self.dyn.fk_and_jacobian(self._q_cmd)
                            cbf_res = self.cbf.filter_velocity(
                                dq_des_safe,
                                tcp_pos_cmd,
                                J_cmd,
                                obstacles,
                                exempt_center_m=shm_cmd.exempt_grasp_center_m,
                                exempt_radius_m=float(self.robot_cfg.safety_shield.exempt_radius_m),
                            )
                            dq_des_safe = np.clip(cbf_res.dq_safe, -v_cap, v_cap)
                            if cbf_res.active:
                                q_des_safe = np.clip(self._q_cmd + dq_des_safe * dt_s, q_lo_eff, q_hi_eff)

                        z_floor_soft = (
                            float(self.robot_cfg.safety_shield.table_z_m) + 0.002
                            if in_exempt
                            else max(
                                float(self.shield.ws_min[2]),
                                float(self.robot_cfg.safety_shield.table_z_m)
                                + float(self.robot_cfg.safety_shield.table_clearance_m),
                            )
                        )
                        if float(tcp_pos[2]) <= z_floor_soft:
                            vz = float(J[2, :] @ dq_des_safe)
                            if vz < -1e-4:
                                jz = J[2, :]
                                denom = float(np.dot(jz, jz)) + 1e-6
                                dq_des_safe = dq_des_safe - (vz / denom) * jz
                                dq_des_safe = np.clip(dq_des_safe, -v_cap, v_cap)
                            dz_cmd = float(J[2, :] @ (q_des_safe - self._q_cmd))
                            if dz_cmd < -1e-4:
                                q_des_safe = np.clip(self._q_cmd + dq_des_safe * dt_s, q_lo_eff, q_hi_eff)

                        elapsed = max(0.0, now_mono - self._last_cmd_rx_mono)
                        q_next_p1 = np.zeros(6, dtype=np.float64)
                        dq_next_p1 = np.zeros(6, dtype=np.float64)
                        for i in range(6):
                            qi, dqi, _ = compute_p1_mit_step(
                                float(q_des_safe[i]),
                                float(self._q_cmd[i]),
                                float(dq_des_safe[i]),
                                float(self._dq_prev_send[i]),
                                max_speed=float(v_cap[i]),
                                period=dt_s,
                                elapsed=elapsed,
                                vel_ff_enable=self.robot_cfg.mit_v15.vel_ff_enable,
                                vel_ff_scale=self.robot_cfg.mit_v15.vel_ff_scale[i],
                                foh_enable=self.robot_cfg.mit_v15.foh_interp_enable,
                                foh_upper_dt_s=self.robot_cfg.mit_v15.foh_upper_dt_s,
                                watchdog_s=self.robot_cfg.mit_v15.vel_ff_watchdog_s,
                                watchdog_tau_s=self.robot_cfg.mit_v15.vel_ff_watchdog_tau_s,
                                lpf_tau_s=self.robot_cfg.mit_v15.vel_ff_lpf_tau_s,
                                mit_vel_mode=True,
                            )
                            q_next_p1[i] = qi
                            dq_next_p1[i] = dqi
                        q_send = q_next_p1
                        dq_send = dq_next_p1
                        self._q_cmd = q_send.copy()
                        self._dq_prev_send = dq_next_p1

                        target_grip = self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                        if self.tactile_guard.session:
                            self._gripper_cmd_deg = target_grip
                        elif self.tactile_guard.require_verified:
                            if target_grip < grip_before - 0.01:
                                if shm_cmd.tactile_guard_enabled and v13.ready(tactile_frame):
                                    tier_req = (
                                        shm_cmd.tactile_force_tier
                                        if shm_cmd.tactile_force_tier in v13.LEVELS
                                        else "L4_standard"
                                    )
                                    adaptive = shm_cmd.tactile_force_tier == "auto"
                                    self.tactile_guard.set_auto_mode(adaptive)
                                    self.tactile_guard.set_tier(tier_req)
                                    spec_v = v13.LEVELS[tier_req]
                                    in_free_air = (
                                        v13.free_air(tactile_frame, spec_v)
                                        and not self._v13_held
                                        and not self._v13_close_inhibited
                                        and math.isfinite(float(fb.gripper_torque_nm))
                                        and abs(float(fb.gripper_torque_nm)) < min(spec_v["torque"], v13.HARD_MAX_TORQUE_NM)
                                    )
                                    if in_free_air:
                                        # Pure symmetric free-air fast travel (no 2 deg/frame cap!)
                                        self.tactile_guard.phase = "APPROACH"
                                        self._gripper_cmd_deg = target_grip
                                    else:
                                        dec = self.tactile_guard.step(
                                            tactile_frame,
                                            grip_before,
                                            auto_probe=adaptive,
                                            allow_centering=True,
                                            allow_slip_escalate=False,
                                        )
                                        if dec.reason == "touch_brake":
                                            self._gripper_cmd_deg = self.ee_adapter.clamp_command(float(fb.gripper_deg))
                                        else:
                                            self._gripper_cmd_deg = max(
                                                target_grip, self.ee_adapter.clamp_command(dec.gripper_deg_cmd)
                                            )
                                        if dec.settled and not self._v13_held:
                                            self._v13_held = tier_req
                            else:
                                self._gripper_cmd_deg = target_grip
                        elif self.tactile_guard.v13_enabled and (shm_cmd.tactile_guard_enabled or tactile_active):
                            if shm_cmd.tactile_force_tier:
                                try:
                                    self.tactile_guard.set_tier(shm_cmd.tactile_force_tier)
                                except ValueError:
                                    pass
                            if tactile_frame is not None:
                                dec = self.tactile_guard.step(
                                    tactile_frame,
                                    self._gripper_cmd_deg,
                                    allow_centering=(
                                        mode == ControlMode.TRAJ_TRACK
                                        and self._lease.holder != "calib_gripper_jog"
                                    ),
                                )
                                self._gripper_cmd_deg = self.ee_adapter.clamp_command(dec.gripper_deg_cmd)
                        else:
                            self._gripper_cmd_deg = target_grip
            elif (mode == ControlMode.TRAJ_TRACK and self._lease.holder == "dynamic_sdp_sysid"
                  and cmd_valid and shm_cmd is not None):
                # A zero secant is a stop, never a request to catch up in a single tick.
                try:
                    if (shm_cmd.heartbeat_seq != self._last_cmd_hb_seq or shm_cmd.cbf_enabled
                            or shm_cmd.monotonic_ns <= 0):
                        raise TrackingAbort("dynamic_packet_invalid")
                    age = (time.monotonic_ns() - shm_cmd.monotonic_ns) * 1e-9
                    q_send, dq_send = self._dynamic.step(
                        self.dyn, self.shield, self.robot_cfg.mit_v15, self._q_cmd,
                        np.asarray(shm_cmd.q_des_rad), np.asarray(shm_cmd.dq_des_rad_s),
                        dt_s, age, shm_cmd.max_speed_rad_s, verdict.thermal_speed_scale)
                    self._q_cmd = q_send
                    self._dq_prev_send = dq_send
                    self._gripper_cmd_deg = self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                except TrackingAbort as exc:
                    self.trigger_estop(str(exc))
                    q_send = self._q_cmd.copy()
                    dq_send = np.zeros(6)
            elif (
                mode in (ControlMode.TRAJ_TRACK, ControlMode.POLICY_STREAM)
                and cmd_valid
                and shm_cmd is not None
            ):
                # TRAJ_TRACK / VISUAL_SERVO / POLICY_STREAM: CBF-QP + Layer 4 SafetyShield + P1 MIT step
                tcp_pos_cmd, _, J_cmd = self.dyn.fk_and_jacobian(self._q_cmd)
                q_des = np.asarray(shm_cmd.q_des_rad, dtype=np.float64)
                dq_nom = np.asarray(shm_cmd.dq_des_rad_s, dtype=np.float64)
                if float(np.linalg.norm(dq_nom)) < 1e-6:
                    dq_nom = (q_des - self._q_cmd) / max(dt_s, 1e-3)
                if shm_cmd.cbf_enabled and self.cbf.enabled:
                    cbf_res = self.cbf.filter_velocity(
                        dq_nom,
                        tcp_pos_cmd,
                        J_cmd,
                        obstacles,
                        exempt_center_m=shm_cmd.exempt_grasp_center_m,
                        exempt_radius_m=float(self.robot_cfg.safety_shield.exempt_radius_m),
                    )
                    dq_nom = cbf_res.dq_safe

                twist = J_cmd @ dq_nom
                ctrl_cmd = ControlCommand(
                    v_tcp_world=twist[:3],
                    w_tcp_world=twist[3:],
                    dq_des=dq_nom,
                    tcp_pos_cmd=tcp_pos_cmd,
                    jacobian_cmd=J_cmd,
                    exempt_grasp_center_m=shm_cmd.exempt_grasp_center_m,
                )
                traj_spd_cap = 1.5
                if (
                    isinstance(self.backend, RealB601RSBackend)
                    and self.robot_cfg.calibration_status.gravity_stale
                    and self._lease.holder in ("teleop_jog", "move_ready", "teleop_ready")
                ):
                    traj_spd_cap = 0.30
                sh_res = self.shield.filter(
                    ctrl_cmd,
                    self._q_cmd,
                    dt_s,
                    supervisor_latched=verdict.latched,
                    supervisor_reason=verdict.reason,
                    thermal_speed_scale=verdict.thermal_speed_scale,
                    max_joint_speed_cap=min(shm_cmd.max_speed_rad_s, traj_spd_cap),
                )
                if sh_res.trigger_return_home:
                    self._ddq_des_filt[:] = 0.0
                    self.request_safe_home(disable_on_done=False)
                else:
                    elapsed = max(0.0, now_mono - self._last_cmd_rx_mono)
                    q_next_p1 = np.zeros(6, dtype=np.float64)
                    dq_next_p1 = np.zeros(6, dtype=np.float64)
                    # Note: sh_res.q_cmd_next is already a 1-tick (dt_s) shielded step, so disable
                    # backward FOH extrapolation on it to prevent opposite-sign 50 Hz sawtooth reversal!
                    for i in range(6):
                        qi, dqi, _ = compute_p1_mit_step(
                            float(sh_res.q_cmd_next[i]),
                            float(self._q_cmd[i]),
                            float(sh_res.dq_ff_safe[i]),
                            float(self._dq_prev_send[i]),
                            max_speed=min(float(shm_cmd.max_speed_rad_s), traj_spd_cap),
                            period=dt_s,
                            elapsed=elapsed,
                            vel_ff_enable=self.robot_cfg.mit_v15.vel_ff_enable,
                            vel_ff_scale=self.robot_cfg.mit_v15.vel_ff_scale[i],
                            foh_enable=False,
                            foh_upper_dt_s=self.robot_cfg.mit_v15.foh_upper_dt_s,
                            watchdog_s=self.robot_cfg.mit_v15.vel_ff_watchdog_s,
                            watchdog_tau_s=self.robot_cfg.mit_v15.vel_ff_watchdog_tau_s,
                            lpf_tau_s=self.robot_cfg.mit_v15.vel_ff_lpf_tau_s,
                            mit_vel_mode=True,
                        )
                        q_next_p1[i] = qi
                        dq_next_p1[i] = dqi
                    dq_prev_cmd = self._dq_prev_send.copy()
                    raw_ddq = (dq_next_p1 - dq_prev_cmd) / max(dt_s, 1e-3)
                    alpha_ddq = dt_s / (0.025 + dt_s)
                    self._ddq_des_filt = np.clip(
                        self._ddq_des_filt + alpha_ddq * (raw_ddq - self._ddq_des_filt),
                        -6.0,
                        6.0,
                    )
                    if mode == ControlMode.TRAJ_TRACK and self.robot_cfg.mit_v15.traj_dyn_ff_enable:
                        tau_ff = tau_ff + self.dyn.compute_traj_dynamic_ff(
                            fb.q_act, dq_next_p1, self._ddq_des_filt, self.robot_cfg.mit_v15
                        )
                    self._q_cmd = q_next_p1
                    self._dq_prev_send = dq_next_p1
                    q_send = q_next_p1
                    dq_send = dq_next_p1
                    is_calib_grip_jog = (
                        mode == ControlMode.TRAJ_TRACK and self._lease.holder == "calib_gripper_jog"
                    )
                    target_grip = self._clamp_gripper_cmd(
                        shm_cmd.gripper_deg, allow_calib_range=is_calib_grip_jog
                    )
                    is_v13_grasp_holder = self._lease.holder in (
                        "grasp_pick_close",
                        "grasp_pick",
                        "grasp_pick_return",
                        "grasp_place",
                    )
                    if self.tactile_guard.session:
                        self._gripper_cmd_deg = target_grip
                    elif self.tactile_guard.v13_enabled and (shm_cmd.tactile_guard_enabled or tactile_active):
                        explicit_open = bool(
                            target_grip > grip_before + 0.01
                            and (
                                not (is_v13_grasp_holder and self._v13_held)
                                or self._lease.holder == "grasp_pick_open"
                                or target_grip >= self.ee_adapter.open_deg - 5.0
                            )
                        )
                        if explicit_open:
                            self._gripper_cmd_deg = target_grip
                        else:
                            if shm_cmd.tactile_force_tier:
                                if shm_cmd.tactile_force_tier == "auto":
                                    self.tactile_guard.set_auto_mode(True)
                                elif shm_cmd.tactile_force_tier in v13.LEVELS:
                                    self.tactile_guard.set_auto_mode(False)
                                    try:
                                        self.tactile_guard.set_tier(shm_cmd.tactile_force_tier)
                                    except ValueError:
                                        pass
                                else:
                                    try:
                                        self.tactile_guard.set_tier(shm_cmd.tactile_force_tier)
                                    except ValueError:
                                        pass
                            if tactile_frame is not None:
                                dec = self.tactile_guard.step(
                                    tactile_frame,
                                    self._gripper_cmd_deg,
                                    holding_in_air=(
                                        is_v13_grasp_holder
                                        and self._lease.holder != "grasp_pick_close"
                                        and bool(self._v13_held)
                                    ),
                                    allow_centering=(
                                        mode == ControlMode.TRAJ_TRACK
                                        and self._lease.holder != "calib_gripper_jog"
                                    ),
                                    auto_probe=(shm_cmd.tactile_force_tier == "auto"),
                                )
                                if dec.reason == "touch_brake":
                                    # Instant brake on first contact to prevent spring overshoot
                                    self._gripper_cmd_deg = self._clamp_gripper_cmd(
                                        float(fb.gripper_deg), allow_calib_range=is_calib_grip_jog
                                    )
                                elif is_v13_grasp_holder and dec.reason in ("anti_crush_relief", "slip_tighten"):
                                    self._gripper_cmd_deg = self.ee_adapter.clamp_command(dec.gripper_deg_cmd)
                                elif self._lease.holder == "calib_gripper_jog" and v13.ready(tactile_frame):
                                    spec_v = v13.LEVELS[self.tactile_guard.active_tier]
                                    in_free_air = v13.free_air(tactile_frame, spec_v)
                                    if in_free_air and dec.reason in ("closing_to_target", "duplicate"):
                                        self._gripper_cmd_deg = target_grip
                                    else:
                                        self._gripper_cmd_deg = max(
                                            target_grip,
                                            self._clamp_gripper_cmd(dec.gripper_deg_cmd, allow_calib_range=True),
                                        )
                                else:
                                    self._gripper_cmd_deg = max(
                                        target_grip,
                                        self._clamp_gripper_cmd(
                                            dec.gripper_deg_cmd, allow_calib_range=is_calib_grip_jog
                                        ),
                                    )
                                if is_v13_grasp_holder and dec.settled and not self._v13_held:
                                    self._v13_held = self.tactile_guard.active_tier
                    else:
                        self._gripper_cmd_deg = target_grip

            # Send MIT frame ONLY if motors are still enabled (SAFE_HOMING may have just disabled them!)
            if self.backend.enabled:
                with self._state_lock:
                    if (
                        enabled
                        and not estop
                        and not verdict.latched
                        and mode in (ControlMode.FREE_TEACH, ControlMode.HOLD_GRAVITY)
                    ):
                        tgt_g = self._gripper_direct_target_deg
                        if tgt_g is not None:
                            diff_g = tgt_g - self._gripper_cmd_deg
                            max_step_g = self._gripper_direct_rate_deg_s * dt_s
                            if abs(diff_g) <= max_step_g:
                                self._gripper_cmd_deg = self.ee_adapter.clamp_command(tgt_g)
                                self._gripper_direct_target_deg = None
                            else:
                                self._gripper_cmd_deg = self.ee_adapter.clamp_command(
                                    self._gripper_cmd_deg + math.copysign(max_step_g, diff_g)
                                )
                    elif self._gripper_direct_target_deg is not None:
                        self._gripper_direct_target_deg = None
                gripper_mit: tuple[float, float, float, float, float] | None = None
                with self._state_lock:
                    if (
                        not estop
                        and self.gripper_force.is_active
                        and mode not in (
                            ControlMode.SAFE_HOMING,
                            ControlMode.ESTOP_LATCHED,
                            ControlMode.FREE_TEACH,
                            ControlMode.CARTESIAN_IMPEDANCE,
                        )
                    ):
                        gripper_mit = self.gripper_force.tick(
                            math.radians(float(fb.gripper_deg)),
                            float(getattr(fb, "gripper_vel_rad_s", 0.0)),
                            float(fb.gripper_torque_nm),
                            now_mono,
                        )
                        if gripper_mit is not None and gripper_mit[2] > 0.0:
                            self._gripper_cmd_deg = self.ee_adapter.clamp_command(math.degrees(gripper_mit[0]))
                # Last gate, common to all modes including streaming, torque-only and homing.
                fault = self._observe_wall(fb, q_send, dq_send, dt_s)
                if not fault and self._lease.holder == "dynamic_sdp_sysid":
                    if self._transient_can_freeze:
                        # Allow isolated single-tick <=35 ms all-healthy 0x80 CAN jitter (offline np.interp smooths it);
                        # consecutive >=2 ticks, >35 ms over-budget, motor faults, or >10 total holds still hard E-STOP.
                        self._dynamic_transient_hold_count += 1
                        if self._can_stale_ticks >= 2 or self._dynamic_transient_hold_count > 10:
                            fault = "dynamic_feedback_gap"
                        else:
                            log_hub_event(
                                "rt_daemon",
                                "dynamic_transient_hold_absorbed",
                                level="WARNING",
                                summary=(
                                    f"Stage-2 absorbed isolated CAN stale tick "
                                    f"({self._dynamic_transient_hold_count}/10, stale_ticks={self._can_stale_ticks})"
                                ),
                                data={
                                    "count": self._dynamic_transient_hold_count,
                                    "stale_ticks": self._can_stale_ticks,
                                },
                            )
                if not (np.isfinite(tau_ff).all() and np.isfinite(kp).all() and np.isfinite(kd).all()
                        and np.isfinite(self._gripper_cmd_deg)
                        and (gripper_mit is None or np.isfinite(gripper_mit).all())):
                    fault = "nonfinite_mit"
                # Global L0 gripper slew-rate & feedback-lead cap across all active modes (prevents J7 RS-00 CAN jump faults)
                if (
                    enabled
                    and not estop
                    and mode not in (ControlMode.ESTOP_LATCHED, ControlMode.SAFE_HOMING)
                    and gripper_mit is None
                    and math.isfinite(float(self._gripper_cmd_deg))
                ):
                    cmd_rate = float(getattr(shm_cmd, "gripper_max_rate_deg_s", 0.0) or 0.0) if (cmd_valid and shm_cmd is not None) else 0.0
                    in_free_air_vs = bool(
                        mode == ControlMode.VISUAL_SERVO
                        and (
                            float(self._gripper_cmd_deg) > float(grip_before) + 0.01
                            or (
                                v13.ready(tactile_frame)
                                and v13.free_air(tactile_frame, v13.LEVELS["L4_standard"])
                            )
                        )
                    )
                    in_calib_grip_jog = bool(
                        mode == ControlMode.TRAJ_TRACK and self._lease.holder == "calib_gripper_jog"
                    )
                    allow_calib_range_now = bool(
                        in_calib_grip_jog
                        or (
                            mode == ControlMode.HOLD_GRAVITY
                            and (
                                self._gripper_cmd_deg > float(self.ee_adapter.open_deg) + 1e-4
                                or self._gripper_cmd_deg < float(self.ee_adapter.closed_deg) - 1e-4
                            )
                        )
                    )
                    max_rate_cap = 450.0 if (in_free_air_vs and cmd_rate > 280.0) else 280.0
                    eff_rate_deg_s = min(max_rate_cap, max(30.0, cmd_rate)) if cmd_rate > 0.0 else 280.0
                    max_grip_step = eff_rate_deg_s * max(1e-4, float(dt_s))
                    diff_grip = float(self._gripper_cmd_deg) - float(grip_before)
                    if abs(diff_grip) > max_grip_step:
                        grip_limit = "speed_limit"
                        self._gripper_cmd_deg = self._clamp_gripper_cmd(
                            float(grip_before) + math.copysign(max_grip_step, diff_grip),
                            allow_calib_range=allow_calib_range_now,
                        )
                    # Anchor command lead to real motor feedback so error cannot accumulate silently.
                    if in_calib_grip_jog and float(self._gripper_cmd_deg) > float(grip_before) + 0.01:
                        max_lead_deg = 12.0
                    else:
                        max_lead_deg = 32.0 if (in_free_air_vs and cmd_rate > 280.0) else 22.0
                    if fb.can_ok and math.isfinite(float(fb.gripper_deg)):
                        lead = float(self._gripper_cmd_deg) - float(fb.gripper_deg)
                        if abs(lead) > max_lead_deg:
                            grip_limit = "position_lag"
                            self._gripper_cmd_deg = self._clamp_gripper_cmd(
                                float(fb.gripper_deg) + math.copysign(max_lead_deg, lead),
                                allow_calib_range=allow_calib_range_now,
                            )
                    if (
                        in_calib_grip_jog
                        and float(self._gripper_cmd_deg) > float(grip_before) + 0.01
                        and fb.can_ok
                        and math.isfinite(float(fb.gripper_deg))
                        and (
                            not math.isfinite(float(fb.gripper_torque_nm))
                            or abs(float(fb.gripper_torque_nm)) >= CALIB_GRIPPER_OPEN_TORQUE_LIMIT_NM
                        )
                    ):
                        grip_limit = "calib_open_torque_limit"
                        self._gripper_cmd_deg = min(
                            float(self._gripper_cmd_deg),
                            self._clamp_gripper_cmd(float(fb.gripper_deg), allow_calib_range=True),
                        )
                session = self.tactile_guard.session
                if session and not self._estop_latched and not fault and not verdict.latched:
                    holder = self._lease.holder
                    opening = (
                        cmd_valid
                        and shm_cmd.gripper_deg >= self.ee_adapter.open_deg - 1.0
                        and (
                            holder in ("grasp_pick_open", "force_handover_release")
                            or holder == "teleop_gripper"
                            and not shm_cmd.tactile_guard_enabled
                            and session.phase == "FAULT_HOLD"
                            or holder == "contact_place"
                            and not shm_cmd.tactile_guard_enabled
                            or holder == "grasp_dynamic"
                            and not shm_cmd.tactile_guard_enabled
                            and session.phase == "HOLDING"
                            and session.settled >= 3
                        )
                    )
                    if opening:
                        if holder == "grasp_pick_open" and not self._tactile_unloaded_verified(tactile_frame):
                            self._release_pending = self._v13_held or session.tier
                        session.phase = "RELEASE"
                        self._v13_held = ""
                        self._v13_close_inhibited = False
                        self._v13_last_block_reason = ""
                        self.tactile_guard.reset_v13_contact_state()
                    else:
                        active = (
                            cmd_valid
                            and shm_cmd.tactile_guard_enabled
                            and (
                                (
                                    shm_cmd.tactile_force_tier == "auto"
                                    and holder
                                    in (
                                        "grasp_pick_close",
                                        "grasp_pick",
                                        "grasp_pick_return",
                                        "grasp_place",
                                        "grasp_dynamic",
                                    )
                                )
                                or (
                                    session.phase == "HOLDING"
                                    and holder in ("contact_approach", "force_handover_approach")
                                )
                            )
                        )
                        if (
                            session.phase == "HOLDING"
                            and holder in ("grasp_pick", "grasp_place", "grasp_pick_return")
                            and cmd_valid
                            and not active
                        ):
                            session.fault("session_command_mismatch")
                        if watchdog_event or not fb.can_ok or self._transient_can_freeze:
                            session.fault("feedback_or_watchdog")
                        if session.gravity:
                            session.estimator.push(
                                fb, getattr(self.backend, "feedback_sample_time", now_mono)
                            )
                        if self.tactile_guard.require_verified and (
                            tactile_frame is not None and tactile_frame.calibration_tag != v13.TAG
                        ):
                            session.fault("sensor_version_mismatch")
                        if active or session.phase in ("HOLDING", "HANDOVER_WAIT", "FAULT_HOLD"):
                            session.goal = session.tick(
                                tactile_frame,
                                session.goal,
                                float(fb.gripper_deg),
                                float(fb.gripper_torque_nm),
                                enable=active
                                or (
                                    session.phase == "HOLDING"
                                    and not self._lease.lease_id
                                    and (session.ff > 0 or session.pending_adjustment)
                                ),
                            )
                        if session.phase == "HOLDING":
                            self._v13_held = session.tier
                        self._v13_last_block_reason = session.reason
                        if session.phase == "FAULT_HOLD":
                            self._v13_close_inhibited = True
                            if holder in (
                                "grasp_pick_close",
                                "grasp_pick",
                                "grasp_pick_return",
                                "grasp_place",
                                "grasp_dynamic",
                                "contact_place",
                                "contact_approach",
                                "force_handover_approach",
                                "force_handover_wait",
                            ):
                                self._q_cmd = q_send = fb.q_act.copy()
                                dq_send = np.zeros(6)
                                self._dq_prev_send[:] = 0
                                tau_ff = gravity_only
                        rate = min(280.0, float(getattr(shm_cmd, "gripper_max_rate_deg_s", 0) or 280.0))
                        step = max(0.0, rate) * dt_s
                        goal = (
                            session.goal
                            if active or session.phase in ("HOLDING", "HANDOVER_WAIT", "FAULT_HOLD")
                            else grip_before
                        )
                        pos = grip_before + max(-step, min(step, goal - grip_before))
                        kp7 = (20.0 if self._v13_held else 12.0) * session.kp
                        lead = min(22.0, math.degrees(session.torque / kp7))
                        if session.phase == "FAULT_HOLD":
                            if (
                                self._v13_held
                                and session.reason in ("cancelled", "session_command_mismatch")
                                and fb.can_ok and abs(fb.gripper_torque_nm) < session.torque
                                and v13.ready(tactile_frame)
                                and tactile_frame.total_force_adc < session.hold
                                and tactile_frame.peak_cell_adc < session.peak
                            ):
                                # Preserve the last bounded setpoint on a task stop. Overload
                                # and feedback faults still inhibit closing against the object.
                                pos = grip_before
                            else:
                                pos = max(pos, fb.gripper_deg)
                        if session.phase == "HANDOVER_WAIT":
                            pos = max(pos, grip_before)
                        if session.reason == "pressure_limit":
                            pos = max(pos, fb.gripper_deg)
                        elif session.gap_start is not None:
                            # Hold setpoint steady during transient skew (never release grip)
                            pos = grip_before if self._v13_held else max(pos, fb.gripper_deg)
                        self._gripper_cmd_deg = self.ee_adapter.clamp_command(
                            min(fb.gripper_deg + lead, max(fb.gripper_deg - lead, pos))
                        )
                        gripper_mit = (
                            math.radians(self._gripper_cmd_deg),
                            0.0,
                            kp7,
                            2.2 if self._v13_held else 1.8,
                            0.0,
                        )
                elif (
                    not session
                    and self.tactile_guard.require_verified
                    and cmd_valid
                    and shm_cmd.tactile_guard_enabled
                    and shm_cmd.tactile_force_tier == "auto"
                    and mode != ControlMode.VISUAL_SERVO
                    and not self._estop_latched
                    and not fault
                    and not verdict.latched
                ):
                    # A delayed AUTO packet cannot restart the legacy close path after cancellation.
                    self._v13_last_block_reason = "missing_grasp_session"
                    self._gripper_cmd_deg = max(grip_before, float(fb.gripper_deg))
                    gripper_mit = (math.radians(self._gripper_cmd_deg), 0.0, 7.0, 1.8, 0.0)
                    self._q_cmd = q_send = fb.q_act.copy()
                    dq_send = np.zeros(6)
                    self._dq_prev_send[:] = 0
                    tau_ff = gravity_only
                elif self.tactile_guard.require_verified and not self._estop_latched:
                    if mode == ControlMode.VISUAL_SERVO:
                        target_grip_v13 = (
                            self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                            if (cmd_valid and shm_cmd is not None)
                            else grip_before
                        )
                        closing = bool(
                            cmd_valid
                            and shm_cmd is not None
                            and shm_cmd.tactile_guard_enabled
                            and target_grip_v13 < grip_before - 0.01
                        )
                    elif mode == ControlMode.SAFE_HOMING:
                        closing = bool(
                            not self._home_gripper_blocked
                            and self._gripper_cmd_deg < grip_before - 0.01
                        )
                    elif mode == ControlMode.TCP_PIVOT:
                        closing = bool(
                            not self._pivot_gripper_blocked
                            and self._gripper_cmd_deg < grip_before - 0.01
                        )
                    elif mode == ControlMode.TRAJ_TRACK and self._lease.holder == "calib_gripper_jog":
                        target_grip_v13 = (
                            self._clamp_gripper_cmd(shm_cmd.gripper_deg, allow_calib_range=True)
                            if (cmd_valid and shm_cmd is not None)
                            else grip_before
                        )
                        closing = bool(
                            cmd_valid
                            and shm_cmd is not None
                            and shm_cmd.tactile_guard_enabled
                            and target_grip_v13 < grip_before - 0.01
                        )
                    else:
                        target_grip_v13 = (
                            self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                            if (cmd_valid and shm_cmd is not None)
                            else grip_before
                        )
                        closing = bool(
                            cmd_valid
                            and shm_cmd is not None
                            and shm_cmd.tactile_guard_enabled
                            and target_grip_v13 <= grip_before + 0.01
                        )
                    if mode in (ControlMode.TELEOP_STREAM, ControlMode.SAFE_HOMING, ControlMode.TCP_PIVOT):
                        tier = self._v13_held or "L4_standard"
                    elif shm_cmd is not None and shm_cmd.tactile_force_tier in v13.LEVELS:
                        tier = self._v13_held or shm_cmd.tactile_force_tier
                    else:
                        tier = self._v13_held or self.tactile_guard.active_tier
                    spec = v13.LEVELS[tier]
                    if mode == ControlMode.TCP_PIVOT:
                        opening = False
                    elif self._v13_held:
                        target_open_req = (
                            self.ee_adapter.clamp_command(shm_cmd.gripper_deg)
                            if (cmd_valid and shm_cmd is not None)
                            else grip_before
                        )
                        opening = bool(
                            cmd_valid
                            and not closing
                            and (
                                target_open_req > max(grip_before, float(fb.gripper_deg)) + 3.0
                                or target_open_req >= self.ee_adapter.open_deg - 1.0
                            )
                        )
                    else:
                        opening = bool(cmd_valid and not closing and self._gripper_cmd_deg > grip_before + .01)
                    if opening:
                        if self._lease.holder == "grasp_pick_open" and self._v13_held:
                            self._release_pending = self._v13_held
                        self._tiered_gap = None
                        self._v13_held = ""
                        self._v13_close_inhibited = False
                        self._v13_last_block_reason = ""
                        self._v13_contact_lost_ticks = 0
                        self._v13_relief_steps = 0
                        self.tactile_guard.reset_v13_contact_state()
                    elif self._v13_held:
                        in_v13_grasp_stage = self._lease.holder in (
                            "grasp_pick_close",
                            "grasp_pick",
                            "grasp_pick_return",
                            "grasp_place",
                        )
                        if in_v13_grasp_stage and v13.ready(tactile_frame) and not self.tactile_guard._object_dropped:
                            self._v13_contact_lost_ticks = 0
                            # Preserve bounded slip_tighten / anti_crush_relief decisions from tactile_guard
                        elif v13.safe_contact(tactile_frame, tier):
                            self._v13_contact_lost_ticks = 0
                            self._gripper_cmd_deg = grip_before
                        else:
                            if (
                                v13.ready(tactile_frame)
                                and (
                                    tactile_frame.peak_cell_adc >= spec["effective"][1]
                                    or tactile_frame.total_force_adc >= spec["effective"][2]
                                )
                                and tactile_frame.seq != self._v13_relief_seq
                                and self._v13_relief_steps < 2
                            ):
                                self._v13_relief_seq = tactile_frame.seq
                                self._v13_relief_steps += 1
                                self._gripper_cmd_deg = self.ee_adapter.clamp_command(
                                    min(self.ee_adapter.open_deg, grip_before + 0.4)
                                )
                            else:
                                self._gripper_cmd_deg = grip_before
                            if mode == ControlMode.VISUAL_SERVO:
                                self._v13_held = ""
                                self._v13_contact_lost_ticks = 0
                            elif mode in (ControlMode.HOLD_GRAVITY, ControlMode.FREE_TEACH):
                                self._v13_contact_lost_ticks += 1
                                if self._v13_contact_lost_ticks >= 10:
                                    self._v13_held = ""
                                    self._v13_contact_lost_ticks = 0
                            else:
                                self._v13_contact_lost_ticks += 1
                                if self._v13_contact_lost_ticks >= 25:
                                    self._v13_held = ""
                                    self._v13_close_inhibited = True
                                    self._v13_last_block_reason = "v13_contact_lost"
                                    self._v13_contact_lost_ticks = 0
                                    if now_mono - self._v13_last_warn_mono >= 0.5:
                                        self._v13_last_warn_mono = now_mono
                                        active_ctx = self._lease_diag_ctx.get(self._lease.lease_id) or {}
                                        inc_id = self._incidents.trigger_incident(
                                            reason_code="v13_contact_lost",
                                            subsystem="rt_daemon",
                                            summary=f"V13 tactile contact lost during {mode.name}",
                                            severity="WARNING",
                                            details={
                                                "mode": mode.name,
                                                "tier": tier,
                                                "left_adc": round(float(tactile_frame.left_force_adc), 1) if tactile_frame is not None else None,
                                                "right_adc": round(float(tactile_frame.right_force_adc), 1) if tactile_frame is not None else None,
                                                "total_adc": round(float(tactile_frame.total_force_adc), 1) if tactile_frame is not None else None,
                                                "peak_adc": round(float(tactile_frame.peak_cell_adc), 1) if tactile_frame is not None else None,
                                                "gripper_deg": round(float(self._gripper_cmd_deg), 2),
                                            },
                                            diag_ctx=active_ctx,
                                        )
                                        log_hub_event(
                                            "rt_daemon",
                                            "v13_contact_lost",
                                            level="WARNING",
                                            reason_code="v13_contact_lost",
                                            incident_id=inc_id,
                                            summary=f"V13 tactile contact lost during {mode.name}; holding gripper & inhibiting re-close",
                                            data={
                                                "mode": mode.name,
                                                "tier": tier,
                                                "sensor_ok": bool(tactile_frame.sensor_ok) if tactile_frame is not None else False,
                                                "v13_verified": bool(tactile_frame.v13_verified) if tactile_frame is not None else False,
                                                "left_adc": round(float(tactile_frame.left_force_adc), 1) if tactile_frame is not None else 0.0,
                                                "right_adc": round(float(tactile_frame.right_force_adc), 1) if tactile_frame is not None else 0.0,
                                                "total_adc": round(float(tactile_frame.total_force_adc), 1) if tactile_frame is not None else 0.0,
                                                "peak_adc": round(float(tactile_frame.peak_cell_adc), 1) if tactile_frame is not None else 0.0,
                                                "slip_detected": bool(tactile_frame.slip_detected) if tactile_frame is not None else False,
                                                "gripper_deg": round(float(self._gripper_cmd_deg), 2),
                                            },
                                            **{k: active_ctx[k] for k in ("trace_id", "op_id", "run_id", "node_id", "plugin_id") if k in active_ctx},
                                        )
                    elif closing and self._release_pending:
                        self._gripper_cmd_deg = max(grip_before, float(fb.gripper_deg))
                        self._v13_last_block_reason = "release_pending"
                    elif closing:
                        if (mode in (ControlMode.VISUAL_SERVO, ControlMode.TELEOP_STREAM) or self._lease.holder in ("grasp_pick_close","grasp_dynamic","teleop_gripper")) and self._tiered_pause(tactile_frame,tier,now_mono):
                            self._gripper_cmd_deg = max(grip_before,float(fb.gripper_deg))
                            # An existing balanced load still needs passive holding. Do not
                            # clear the inhibit or authorize further travel until an open.
                            if mode == ControlMode.VISUAL_SERVO and v13.target_reached(tactile_frame,tier)[0]:
                                self._v13_held = tier
                                self._v13_contact_lost_ticks = 0
                        elif mode == ControlMode.SAFE_HOMING:
                            # Already checked before the settle timer and the mode transition.
                            if self._home_gripper_blocked:
                                self._gripper_cmd_deg = max(grip_before, float(fb.gripper_deg))
                        elif mode == ControlMode.TCP_PIVOT:
                            if not v13.ready(tactile_frame):
                                self._gripper_cmd_deg = grip_before
                                self._pivot_gripper_blocked = True
                            else:
                                asym = (
                                    min(tactile_frame.left_force_adc, tactile_frame.right_force_adc) <= 0
                                    and max(tactile_frame.left_force_adc, tactile_frame.right_force_adc) >= spec["touch"]
                                )
                                if (
                                    tactile_frame.slip_detected
                                    or tactile_frame.peak_cell_adc >= spec["effective"][1]
                                    or tactile_frame.total_force_adc >= spec["effective"][2]
                                    or asym
                                    or tactile_frame.total_force_adc >= .85 * spec["effective"][0]
                                ):
                                    self._gripper_cmd_deg = grip_before
                                    self._pivot_gripper_blocked = True
                        elif mode == ControlMode.VISUAL_SERVO:
                            if not v13.ready(tactile_frame):
                                self._gripper_cmd_deg = grip_before
                            elif tactile_frame.peak_cell_adc >= spec["effective"][1] or tactile_frame.total_force_adc >= spec["effective"][2]:
                                self._gripper_cmd_deg = grip_before
                            elif self.tactile_guard.phase == "HOLDING" and self.tactile_guard._settled_ticks >= 3:
                                self._v13_held = tier
                                self._gripper_cmd_deg = grip_before
                            elif (
                                v13.ready(tactile_frame)
                                and not v13.free_air(tactile_frame, spec)
                                and self.tactile_guard.phase in ("TOUCH_ALIGN", "FORCE_REGULATE")
                            ):
                                # Unified tactile controller owns post-touch alignment & regulation in VISUAL_SERVO
                                self._v13_last_block_reason = self.tactile_guard._last_block_reason
                        elif self._lease.holder == "calib_gripper_jog":
                            if not v13.ready(tactile_frame):
                                self._gripper_cmd_deg = grip_before
                            else:
                                asym = (
                                    min(tactile_frame.left_force_adc, tactile_frame.right_force_adc) <= 0
                                    and max(tactile_frame.left_force_adc, tactile_frame.right_force_adc) >= spec["touch"]
                                )
                                if (
                                    tactile_frame.slip_detected
                                    or tactile_frame.peak_cell_adc >= spec["effective"][1]
                                    or tactile_frame.total_force_adc >= spec["effective"][2]
                                    or asym
                                    or tactile_frame.total_force_adc >= .85 * spec["effective"][0]
                                ):
                                    self._gripper_cmd_deg = grip_before
                        elif self._v13_close_inhibited:
                            self._gripper_cmd_deg = grip_before
                        elif shm_cmd is None or (shm_cmd.tactile_force_tier not in v13.LEVELS and shm_cmd.tactile_force_tier != "auto"):
                            self._gripper_cmd_deg = grip_before
                            self._v13_last_block_reason = "v13_invalid_tier"
                        elif not v13.ready(tactile_frame):
                            self._gripper_cmd_deg = grip_before
                            if tactile_frame is None or not tactile_frame.sensor_ok:
                                block_r = "v13_sensor_offline"
                            elif not tactile_frame.v13_verified:
                                block_r = "v13_unverified"
                            else:
                                block_r = "v13_sensor_stale"
                            self._v13_last_block_reason = block_r
                            if now_mono - self._v13_last_warn_mono >= 0.5:
                                self._v13_last_warn_mono = now_mono
                                log_hub_event(
                                    "rt_daemon",
                                    "v13_tactile_guard_block",
                                    level="WARNING",
                                    summary=f"V13 close blocked ({block_r}); holding gripper at {grip_before:.1f} deg",
                                    data={"reason": block_r, "tier": tier, "gripper_deg": round(float(grip_before), 2)},
                                )
                        elif self._lease.holder in (
                            "grasp_pick_close",
                            "grasp_pick",
                            "grasp_pick_return",
                            "grasp_place",
                        ):
                            # Unified 4-stage V13.1 controller in tactile_guard.py owns touch-brake,
                            # generous centering, eccentric fallback, auto stiffness & anti-crush relief.
                            self._v13_last_block_reason = self.tactile_guard._last_block_reason
                            if self.tactile_guard.phase == "HOLDING":
                                self._v13_held = self.tactile_guard.active_tier
                                self._v13_contact_lost_ticks = 0
                                self._v13_relief_steps = 0
                        elif (
                            tactile_frame.peak_cell_adc >= spec["effective"][1]
                            or tactile_frame.total_force_adc >= spec["effective"][2]
                        ):
                            block_r = "v13_peak_limit" if tactile_frame.peak_cell_adc >= spec["effective"][1] else "v13_hold_limit"
                            self._v13_last_block_reason = block_r
                            if tactile_frame.seq != self._v13_relief_seq and self._v13_relief_steps < 4:
                                self._v13_relief_seq = tactile_frame.seq
                                self._v13_relief_steps += 1
                                self._gripper_cmd_deg = self.ee_adapter.clamp_command(
                                    min(self.ee_adapter.open_deg, grip_before + 1.5)
                                )
                            else:
                                self._gripper_cmd_deg = grip_before
                            if now_mono - self._v13_last_warn_mono >= 0.5:
                                self._v13_last_warn_mono = now_mono
                                log_hub_event(
                                    "rt_daemon",
                                    "v13_tactile_guard_block",
                                    level="WARNING",
                                    summary=f"V13 anti-crush ({block_r}); peak={tactile_frame.peak_cell_adc:.0f}, total={tactile_frame.total_force_adc:.0f}",
                                    data={
                                        "reason": block_r,
                                        "tier": tier,
                                        "left_adc": round(float(tactile_frame.left_force_adc), 1),
                                        "right_adc": round(float(tactile_frame.right_force_adc), 1),
                                        "total_adc": round(float(tactile_frame.total_force_adc), 1),
                                        "peak_adc": round(float(tactile_frame.peak_cell_adc), 1),
                                        "gripper_deg": round(float(self._gripper_cmd_deg), 2),
                                        "relief_steps": self._v13_relief_steps,
                                    },
                                )
                        elif tactile_frame.slip_detected:
                            self._gripper_cmd_deg = grip_before
                            self._v13_last_block_reason = "v13_slip"
                            if now_mono - self._v13_last_warn_mono >= 0.5:
                                self._v13_last_warn_mono = now_mono
                                log_hub_event(
                                    "rt_daemon",
                                    "v13_tactile_guard_block",
                                    level="WARNING",
                                    summary="V13 close paused (v13_slip)",
                                    data={
                                        "reason": "v13_slip",
                                        "tier": tier,
                                        "left_adc": round(float(tactile_frame.left_force_adc), 1),
                                        "right_adc": round(float(tactile_frame.right_force_adc), 1),
                                        "total_adc": round(float(tactile_frame.total_force_adc), 1),
                                        "peak_adc": round(float(tactile_frame.peak_cell_adc), 1),
                                        "gripper_deg": round(float(grip_before), 2),
                                    },
                                )
                        else:
                            reached, _ = v13.target_reached(tactile_frame, tier)
                            if reached:
                                self._v13_held = tier
                                self._v13_last_block_reason = ""
                                self._v13_contact_lost_ticks = 0
                                self._v13_relief_steps = 0
                                self._gripper_cmd_deg = grip_before
                            else:
                                f_min = min(float(tactile_frame.left_force_adc), float(tactile_frame.right_force_adc))
                                f_max = max(float(tactile_frame.left_force_adc), float(tactile_frame.right_force_adc))
                                asym_cap = v13.asymmetric_centering_cap(tier)
                                asym_blocked = (
                                    f_min <= 0.0
                                    and f_max >= float(spec["touch"])
                                    and (
                                        f_max >= asym_cap
                                        or float(tactile_frame.peak_cell_adc) >= 0.75 * float(spec["effective"][1])
                                        or self.tactile_guard._asym_ticks > 20
                                    )
                                ) or (
                                    float(tactile_frame.total_force_adc) >= 0.85 * float(spec["effective"][0])
                                    and not v13.safe_contact(tactile_frame, tier)
                                )
                                if asym_blocked:
                                    self._gripper_cmd_deg = grip_before
                                    self._v13_last_block_reason = "v13_asymmetric"
                                    if now_mono - self._v13_last_warn_mono >= 0.5:
                                        self._v13_last_warn_mono = now_mono
                                        log_hub_event(
                                            "rt_daemon",
                                            "v13_tactile_guard_block",
                                            level="WARNING",
                                            summary=f"V13 close paused (v13_asymmetric); L={tactile_frame.left_force_adc:.0f}, R={tactile_frame.right_force_adc:.0f}, peak={tactile_frame.peak_cell_adc:.0f}",
                                            data={
                                                "reason": "v13_asymmetric",
                                                "tier": tier,
                                                "left_adc": round(float(tactile_frame.left_force_adc), 1),
                                                "right_adc": round(float(tactile_frame.right_force_adc), 1),
                                                "total_adc": round(float(tactile_frame.total_force_adc), 1),
                                                "peak_adc": round(float(tactile_frame.peak_cell_adc), 1),
                                                "gripper_deg": round(float(grip_before), 2),
                                                "asym_ticks": self.tactile_guard._asym_ticks,
                                            },
                                        )
                                else:
                                    self._v13_last_block_reason = ""
                    elif self._gripper_cmd_deg < grip_before - .01:
                        # Never allow an unguarded closing step to bypass SEN0705.
                        self._gripper_cmd_deg = grip_before
                    if closing or self._v13_held:
                        m7 = self.robot_cfg.motors[6]
                        in_v13_tactile_pick = self._lease.holder in (
                            "grasp_pick_close",
                            "grasp_pick",
                            "grasp_pick_return",
                            "grasp_place",
                        )
                        if in_v13_tactile_pick:
                            # Compliant J7 MIT gains (aligned with original rebot_grasp soft tactile physics)
                            kp7 = (20.0 if self._v13_held else 12.0) * spec["kp"]
                            kd7 = 2.2 if self._v13_held else 1.8
                        else:
                            kp7 = m7.kp * spec["kp"]
                            kd7 = float(m7.kd)
                        if (not math.isfinite(fb.gripper_torque_nm) or
                                abs(fb.gripper_torque_nm)>=min(spec["torque"],v13.HARD_MAX_TORQUE_NM)):
                            self._gripper_cmd_deg=max(self._gripper_cmd_deg,fb.gripper_deg)
                            self._v13_last_block_reason="torque_limit"
                            self.tactile_guard._settled_ticks=0
                        elif self._v13_last_block_reason == "torque_limit" and not self._v13_close_inhibited:
                            self._v13_last_block_reason = ""
                        # Bound a stalled jaw with the same torque envelope as contact.
                        # While the jaw is actively moving in free air (e.g. L1-L3 palm
                        # closing at 300-450 deg/s), allow bounded dynamic tracking lag
                        # with torque-capped kp so closing speed matches opening speed.
                        max_delta = math.degrees(spec["torque"] / max(kp7, .001))
                        torque_deg_full = math.degrees(spec["torque"] / max(float(m7.kp), .001))
                        lag_deg = max(0.0, float(fb.gripper_deg) - float(self._gripper_cmd_deg))
                        if closing and mode == ControlMode.VISUAL_SERVO:
                            prev_fb = self._vs_prev_grip_fb_deg
                            jaw_closing_moving = bool(
                                prev_fb is not None and (prev_fb - float(fb.gripper_deg)) >= 0.05
                            )
                            self._vs_close_stall_ticks = 0 if jaw_closing_moving else (self._vs_close_stall_ticks + 1)
                            self._vs_prev_grip_fb_deg = float(fb.gripper_deg)
                        else:
                            jaw_closing_moving = False
                            self._vs_close_stall_ticks = 0
                            self._vs_prev_grip_fb_deg = None
                        allowed_lag_deg = (
                            max(max_delta, min(18.0, max(10.0, torque_deg_full * 4.0)))
                            if (jaw_closing_moving and self._vs_close_stall_ticks == 0)
                            else min(max_delta, torque_deg_full)
                        )
                        unclamped_close = self._gripper_cmd_deg < grip_before - 0.01
                        free_air_vs_sym = bool(
                            closing
                            and not self._v13_held
                            and not in_v13_tactile_pick
                            and not self._v13_close_inhibited
                            and lag_deg <= allowed_lag_deg
                            and mode == ControlMode.VISUAL_SERVO
                            and v13.ready(tactile_frame)
                            and v13.free_air(tactile_frame, spec)
                            and math.isfinite(fb.gripper_torque_nm)
                            and abs(fb.gripper_torque_nm) < min(spec["torque"], v13.HARD_MAX_TORQUE_NM)
                            and unclamped_close
                        )
                        if free_air_vs_sym:
                            # Symmetric free-air closing matching opening: low viscous drag,
                            # velocity feedforward active while moving or within strict torque envelope.
                            cmd_rate = float(getattr(shm_cmd, "gripper_max_rate_deg_s", 0.0) or 0.0) if (cmd_valid and shm_cmd is not None) else 0.0
                            eff_rate_vs = min(450.0, max(30.0, cmd_rate)) if cmd_rate > 0.0 else 280.0
                            vel_deg_s = (float(self._gripper_cmd_deg) - float(grip_before)) / max(1e-4, float(dt_s))
                            dq_ff_j7 = math.radians(max(-eff_rate_vs, min(eff_rate_vs, vel_deg_s)))
                            kp_vs = (
                                float(m7.kp)
                                if lag_deg <= torque_deg_full
                                else min(float(m7.kp), spec["torque"] / max(math.radians(lag_deg), 1e-4))
                            )
                            gripper_mit = (
                                math.radians(self._gripper_cmd_deg),
                                dq_ff_j7,
                                kp_vs,
                                min(float(m7.kd), 1.8),
                                0.0,
                            )
                        else:
                            if self._gripper_cmd_deg < fb.gripper_deg - max_delta:
                                grip_limit = "position_lag"
                            self._gripper_cmd_deg = max(self._gripper_cmd_deg, fb.gripper_deg - max_delta)
                            free_air_fast = bool(
                                closing
                                and not self._v13_held
                                and not in_v13_tactile_pick
                                and (
                                    mode in (ControlMode.SAFE_HOMING, ControlMode.TCP_PIVOT)
                                    or self._lease.holder == "calib_gripper_jog"
                                )
                                and v13.ready(tactile_frame)
                                and v13.free_air(tactile_frame, spec)
                                and unclamped_close
                            )
                            kd7 = 1.8 if free_air_fast else max(1.8, float(kd7))
                            gripper_mit = (math.radians(self._gripper_cmd_deg), 0., kp7, kd7, 0.)
                    elif (
                        opening
                        and mode == ControlMode.VISUAL_SERVO
                        and not self._estop_latched
                        and math.isfinite(float(self._gripper_cmd_deg))
                    ):
                        self._vs_prev_grip_fb_deg = None
                        self._vs_close_stall_ticks = 0
                        # Mirror free-air closing MIT tuple identically for symmetric open/close feel.
                        m7 = self.robot_cfg.motors[6]
                        cmd_rate = float(getattr(shm_cmd, "gripper_max_rate_deg_s", 0.0) or 0.0) if (cmd_valid and shm_cmd is not None) else 0.0
                        eff_rate_vs = min(450.0, max(30.0, cmd_rate)) if cmd_rate > 0.0 else 280.0
                        vel_deg_s = (float(self._gripper_cmd_deg) - float(grip_before)) / max(1e-4, float(dt_s))
                        dq_ff_j7 = math.radians(max(-eff_rate_vs, min(eff_rate_vs, vel_deg_s)))
                        gripper_mit = (
                            math.radians(self._gripper_cmd_deg),
                            dq_ff_j7,
                            float(m7.kp),
                            min(float(m7.kd), 1.8),
                            0.0,
                        )
                if self.tactile_guard.require_verified:
                    block = self._v13_last_block_reason
                    if block in ("pressure_limit","torque_limit","v13_contact_lost","v13_peak_limit","v13_hold_limit","v13_slip","unexpected_contact","sensor_version_mismatch","sensor_restart"):
                        self._record_tactile_sample(tactile_frame,block)
                        if block in ("pressure_limit", "v13_peak_limit", "v13_hold_limit", "v13_slip", "unexpected_contact") and (now_mono - self._v13_last_warn_mono >= 0.5):
                            self._v13_last_warn_mono = now_mono
                            active_ctx = self._lease_diag_ctx.get(self._lease.lease_id) or {}
                            self._incidents.trigger_incident(
                                reason_code=block,
                                subsystem="rt_daemon.tactile",
                                summary=f"Tactile protection triggered: {block}",
                                severity="WARNING",
                                details={
                                    "mode": mode.name,
                                    "left_adc": round(float(tactile_frame.left_force_adc), 1) if tactile_frame is not None else None,
                                    "right_adc": round(float(tactile_frame.right_force_adc), 1) if tactile_frame is not None else None,
                                    "peak_adc": round(float(tactile_frame.peak_cell_adc), 1) if tactile_frame is not None else None,
                                    "gripper_deg": round(float(fb.gripper_deg), 2) if math.isfinite(fb.gripper_deg) else None,
                                },
                                diag_ctx=active_ctx,
                            )
                if (self._release_pending and fb.can_ok and not fault and not self._estop_latched
                        and not verdict.latched and abs(fb.gripper_deg-self.ee_adapter.open_deg) <= 4.):
                    self._release_pending = ""
                requested = (self._home_target_gripper_deg if mode == ControlMode.SAFE_HOMING else
                             shm_cmd.gripper_deg if cmd_valid else self._gripper_cmd_deg)
                reason = (self._home_grip_reason if mode == ControlMode.SAFE_HOMING or self._home_gripper_blocked else self._v13_last_block_reason) or grip_limit
                phase = ("releasing" if self._lease.holder == "grasp_pick_open" else
                         "blocked" if self._release_pending or self._v13_close_inhibited or self._home_gripper_blocked else
                         "holding" if self._v13_held else
                         "opening" if requested > fb.gripper_deg + .5 else
                         "contact" if tactile_frame and tactile_frame.total_force_adc >= 150 else
                         "closing" if requested < fb.gripper_deg - .5 else "idle")
                if (phase == "blocked" or reason in ("torque_limit", "pressure_limit", "v13_slip")) and (
                        reason, phase) != self._grip_metrics[2:]:
                    self._grip_events.append(("gripper_protection", phase, reason, round(float(fb.gripper_deg), 2)))
                self._grip_metrics = (round(requested, 2) if math.isfinite(requested) else None,
                                      round(math.degrees(fb.gripper_vel_rad_s), 1) if math.isfinite(fb.gripper_vel_rad_s) else None,
                                      reason, phase)
                trigger = fault if not self._estop_latched else ""
                if verdict.latched and not self._motion_fault_recorded:
                    trigger = verdict.reason
                self._motion_fault_recorded = verdict.latched
                self._record_command = (
                    {"q": shm_cmd.q_des_rad, "dq": shm_cmd.dq_des_rad_s,
                     "max_speed": shm_cmd.max_speed_rad_s, "timestamp_ns": shm_cmd.monotonic_ns,
                     "shield": self._dynamic.reason if self._lease.holder == "dynamic_sdp_sysid" else "",
                     "lag_rad": self._dynamic.error if self._lease.holder == "dynamic_sdp_sysid" else None}
                    if cmd_valid and shm_cmd is not None else {})
                self._record_motion(fb, q_send, dq_send, tau_ff, mode, trigger)
                if fault and not self._estop_latched:
                    self.trigger_estop(fault)
                if self._estop_latched or fault:
                    # No inherited impedance/pivot torques or queued gripper close.
                    mode = ControlMode.ESTOP_LATCHED
                    gripper_mit = None
                    self.gripper_force.release()
                    if fault and fb.can_ok:
                        self._q_cmd = fb.q_act.copy()
                        self._gripper_cmd_deg = float(fb.gripper_deg)
                    q_send = self._q_cmd.copy()
                    dq_send = np.zeros(6)
                    kp = np.array([60., 60., 60., 25., 20., 15.])
                    kd = np.array([18.,18.,18.,5.,5.,5.])
                    tau_ff = self.dyn.compute_p3_gravity_tau(fb.q_act, dt_s, self.robot_cfg.mit_v15)
                elif self._transient_can_freeze:
                    # Safety-budget-bounded pure-stale CAN jitter: freeze motion immediately with damping.
                    self._q_cmd = fb.q_act.copy()
                    q_send = fb.q_act.copy()
                    dq_send = np.zeros(6)
                    self._dq_prev_send[:] = 0.0
                    kd = np.maximum(kd, np.array([18., 18., 18., 5., 5., 5.]))
                    tau_ff = gravity_only
                if not fb.can_ok and (self._estop_latched or self._transient_can_freeze):
                    # No restoring spring to stale coordinates. Retain damping and
                    # bounded gravity on the last complete pose, never raw partial data.
                    kp = np.zeros(6)
                    dq_send = np.zeros(6)
                    tau_ff = gravity_only
                    gripper_mit = (0., 0., 0., 1., 0.)
                with self._state_lock:
                    if (self._motion_scope != MotionSafetyScope.NORMAL and not self._estop_latched and not self._lease.lease_id
                            and self._mode == ControlMode.HOLD_GRAVITY and self._trim_probe is None
                            and self._wall_brake_probe is None
                            and self._is_motionless(fb) and not fault):
                        self._set_scope(MotionSafetyScope.NORMAL)
                kd_eff = np.minimum(
                    np.maximum(kd, 0.0),
                    np.array([HARD_RS06_KD_RANGE[1]] * 3 + [HARD_RS00_KD_RANGE[1]] * 3, dtype=np.float64),
                )
                tau_peak = np.asarray(HARD_MOTOR_PEAK_TAU_NM, dtype=np.float64)
                tau_cmd_sent = np.clip(
                    kp * (q_send - fb.q_act) + kd_eff * (dq_send - fb.dq_act) + tau_ff,
                    -tau_peak,
                    tau_peak,
                )
                tau_ff_sent = tau_ff.copy()
                if gripper_mit is not None:
                    ok = self.backend.send_mit(
                        q_send, dq_send, kp, kd, tau_ff, self._gripper_cmd_deg, gripper_mit=gripper_mit
                    )
                else:
                    ok = self.backend.send_mit(q_send, dq_send, kp, kd, tau_ff, self._gripper_cmd_deg)
                if ok:
                    self.can_monitor.record_success()
                elif self._motion_scope == MotionSafetyScope.CALIBRATION or self._calibration_home_inhibit:
                    # A failed write cannot safely be followed by a homing command.
                    self.can_monitor.record_failure()
                    if not self._estop_latched:
                        self._wall_fault_details = {
                            "reason": "calibration_can_write_failed",
                            "current_clearance_m": self._wall_status[0],
                            "predicted_clearance_m": self._wall_status[2],
                            "limiting_link": self._wall_status[1],
                            "q_actual_rad": fb.q_act.tolist(), "q_target_rad": q_send.tolist(),
                            "velocity_rad_s": fb.dq_act.tolist(), "desired_velocity_rad_s": dq_send.tolist(),
                        }
                        self.trigger_estop("calibration_can_write_failed")
                elif isinstance(self.backend, RealB601RSBackend) and self._lease.holder != "digital_twin_v15":
                    # No homing or torque cut through a failing transport.
                    if self.can_monitor.record_failure():
                        self.trigger_estop("CAN 写入失败")
                elif self._lease.holder == "digital_twin_v15":
                    self.can_monitor.record_failure()
                    self.trigger_estop("v15:can_write_failed")
                else:
                    if self.can_monitor.record_failure():
                        if self.robot_cfg.mit_v15.can_fault_action == "return_to_zero":
                            if not self._can_fault_homing_triggered and mode != ControlMode.SAFE_HOMING and not self._estop_latched:
                                self._can_fault_homing_triggered = True
                                self.request_safe_home(disable_on_done=True)
                        else:
                            self.backend.disable(force=True)
                            self.trigger_estop("can_fault_emergency")

        # Publish telemetry snapshot to POSIX SHM
        self._state_seq += 1
        state = JointState(
            robot_id=self.robot_id,
            arm_group=self.robot_cfg.arm_group,
            q_act_rad=fb.q_act.tolist(),
            q_cmd_rad=self._q_cmd.tolist(),
            dq_act_rad_s=fb.dq_act.tolist(),
            tau_act_nm=fb.tau_act.tolist(),
            tau_cmd_nm=tau_cmd_sent.tolist(),
            tau_ff_nm=tau_ff_sent.tolist(),
            tau_ext_gmo_nm=tau_ext_gmo.tolist(),
            t_mos_c=fb.t_mos_c.tolist(),
            tcp_pos_m=(float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2])),
            tcp_quat_wxyz=_rot_to_quat_wxyz(tcp_rot),
            gripper_deg=float(fb.gripper_deg),
            gripper_torque_nm=float(fb.gripper_torque_nm),
            active_mode=self._mode,
            motors_enabled=self.backend.enabled,
            m6_fault_latched=verdict.latched,
            estop_latched=self._estop_latched,
            thermal_speed_scale=float(verdict.thermal_speed_scale),
            safety_fault_epoch=int(self._safety_fault_epoch),
            seq=self._state_seq,
            monotonic_ns=time.monotonic_ns(),
        )
        self._last_state = state
        if self.shm_state is not None:
            self.shm_state.write(state)

        if watchdog_event is not None:
            # The stop and lease revocation happen immediately above. Only
            # acknowledge the transition to clients once feedback is published.
            with self._state_lock:
                if not self._lease.lease_id:
                    self._watchdog_tripped = True
            active_ctx = self._lease_diag_ctx.get(str(watchdog_event.get("lease_id") or "")) or capture_log_context()
            inc_id = self._incidents.trigger_incident(
                reason_code="watchdog_tripped",
                subsystem="rt_daemon",
                summary=(
                    f"L0 watchdog tripped in {watchdog_event['prev_mode']} "
                    f"(holder={watchdog_event['holder']}, age={watchdog_event['age_ms']}ms > {watchdog_event['timeout_ms']}ms)"
                ),
                severity="WARNING",
                details=dict(watchdog_event),
                diag_ctx=active_ctx,
            )
            log_hub_event(
                "rt_daemon",
                "watchdog_tripped",
                level="WARNING",
                reason_code="watchdog_tripped",
                incident_id=inc_id,
                summary=(
                    f"L0 watchdog tripped in {watchdog_event['prev_mode']} "
                    f"(holder={watchdog_event['holder']}, age={watchdog_event['age_ms']}ms > {watchdog_event['timeout_ms']}ms) -> HOLD_GRAVITY"
                ),
                data=watchdog_event,
                **{k: active_ctx[k] for k in ("trace_id", "op_id", "run_id", "node_id", "plugin_id") if k in active_ctx},
            )

    def _control_loop(self) -> None:
        period = 1.0 / float(self.robot_cfg.control_hz)
        next_t = time.perf_counter()
        last_t = time.monotonic()
        while not self._stop_evt.is_set():
            t_work0 = time.perf_counter()
            now = time.monotonic()
            dt = max(1e-4, min(0.05, now - last_t))
            last_t = now
            with self._model_lock:
                try:
                    self._control_step(dt)
                except Exception as exc:
                    # Latch before attempting any additional I/O. Never resume the old lease.
                    if not self._estop_latched:
                        try:
                            self.trigger_estop("control_step_failed")
                        except Exception:
                            self._mode = ControlMode.ESTOP_LATCHED
                        log_hub_event("rt_daemon", "control_step_failed", level="ERROR", summary=str(exc), exc=exc)
            step_ms = (time.perf_counter() - t_work0) * 1000.0
            self._perf_step_ms.append(step_ms)
            self._perf_ticks += 1
            if (now - self._perf_last_log_mono) >= 10.0:
                elapsed_perf = max(1e-3, now - self._perf_last_log_mono)
                with self._state_lock:
                    cur_mode = self._mode
                    motors_on = self.backend.enabled
                if motors_on and cur_mode in (
                    ControlMode.VISUAL_SERVO,
                    ControlMode.TELEOP_STREAM,
                    ControlMode.TRAJ_TRACK,
                    ControlMode.GMO_OSC,
                    ControlMode.POLICY_STREAM,
                    ControlMode.CARTESIAN_IMPEDANCE,
                    ControlMode.TCP_PIVOT,
                ):
                    samples = list(self._perf_step_ms)
                    p99_ms = float(np.percentile(samples, 99)) if samples else step_ms
                    st_snap = self._last_state
                    err_deg = float(
                        np.max(
                            np.abs(
                                np.rad2deg(
                                    np.asarray(st_snap.q_cmd_rad, dtype=np.float64)
                                    - np.asarray(st_snap.q_act_rad, dtype=np.float64)
                                )
                            )
                        )
                    )
                    hz_actual = self._perf_ticks / elapsed_perf
                    dq_send_max = float(np.max(np.abs(self._dq_prev_send)))
                    t_mos_max_c = float(max(st_snap.t_mos_c)) if st_snap.t_mos_c else 25.0
                    perf_summary = (
                        f"RT {cur_mode.name}: {hz_actual:.1f} Hz, "
                        f"step_p99={p99_ms:.2f}ms, dq_send_max={dq_send_max:.2f} rad/s, "
                        f"track_err={err_deg:.2f} deg"
                    )
                    perf_data: dict[str, Any] = {
                        "ctrl_hz_actual": round(hz_actual, 1),
                        "step_p99_ms": round(p99_ms, 2),
                        "mode": cur_mode.name,
                        "dq_send_max": round(dq_send_max, 3),
                        "track_err_max_deg": round(err_deg, 2),
                        "t_mos_max_c": round(t_mos_max_c, 1),
                        "can_fail_total": int(self.can_monitor.total_failures),
                    }
                    if cur_mode == ControlMode.CARTESIAN_IMPEDANCE:
                        with self._state_lock:
                            imp_cfg = self.cart_imp.config
                            imp_tel = self.cart_imp.last_telemetry
                            pos_err_max_mm = self._imp_perf_pos_err_max_mm
                            rot_err_max_deg = self._imp_perf_rot_err_max_deg
                            f_max_n = self._imp_perf_f_max_n
                            m_max_nm = self._imp_perf_m_max_nm
                            dq_max_act = self._imp_perf_dq_max_rad_s
                            tau_max_nm = self._imp_perf_tau_max_nm
                            sat_ticks = self._imp_perf_sat_ticks
                            self._reset_imp_perf_peaks()
                        pos_err_cur_mm = float(imp_tel.pos_err_norm_m) * 1000.0
                        rot_err_cur_deg = math.degrees(float(imp_tel.rot_err_norm_rad))
                        q_err_max_deg = float(imp_tel.q_err_max_deg)
                        f_int_norm_n = float(np.linalg.norm(imp_tel.f_int_n))
                        tau_grav_trim_nm = [round(float(v), 3) for v in imp_tel.tau_grav_trim_nm]
                        perf_summary = (
                            f"RT CARTESIAN_IMPEDANCE ({imp_cfg.preset}/{imp_cfg.submode}): "
                            f"{hz_actual:.1f} Hz, step_p99={p99_ms:.2f}ms, Kp={imp_cfg.k_pos_xyz[0]:.0f}, "
                            f"zeta={imp_cfg.damping_ratio:.2f}, cur_err={pos_err_cur_mm:.1f}mm/{rot_err_cur_deg:.1f}deg(q={q_err_max_deg:.1f}deg), "
                            f"F_int={f_int_norm_n:.1f}N, pos_err_max={pos_err_max_mm:.1f}mm, "
                            f"F_max={f_max_n:.1f}N, dq_max={dq_max_act:.2f}rad/s, "
                            f"tau_max={tau_max_nm:.2f}Nm, sat={sat_ticks}"
                        )
                        perf_data.update(
                            {
                                "preset": str(imp_cfg.preset),
                                "submode": str(imp_cfg.submode),
                                "k_pos_xyz": [round(float(v), 1) for v in imp_cfg.k_pos_xyz],
                                "k_rot_rpy": [round(float(v), 2) for v in imp_cfg.k_rot_rpy],
                                "damping_ratio": round(float(imp_cfg.damping_ratio), 3),
                                "d_pos_eff": [round(float(v), 2) for v in imp_tel.d_pos_eff],
                                "kd_motor_max": round(float(max(imp_tel.kd_motor)) if imp_tel.kd_motor else 0.0, 3),
                                "pos_err_max_mm": round(pos_err_max_mm, 2),
                                "rot_err_max_deg": round(rot_err_max_deg, 2),
                                "pos_err_cur_mm": round(pos_err_cur_mm, 2),
                                "pos_err_xyz_mm": [round(float(v) * 1000.0, 2) for v in imp_tel.pos_err_m],
                                "rot_err_cur_deg": round(rot_err_cur_deg, 2),
                                "q_err_max_deg": round(q_err_max_deg, 2),
                                "f_int_norm_n": round(f_int_norm_n, 2),
                                "tau_grav_trim_nm": tau_grav_trim_nm,
                                "return_assist_scale": round(float(imp_cfg.return_assist_scale), 3),
                                "f_cart_max_n": round(f_max_n, 2),
                                "m_cart_max_nm": round(m_max_nm, 3),
                                "dq_act_max_rad_s": round(dq_max_act, 3),
                                "tau_imp_max_nm": round(tau_max_nm, 3),
                                "saturated_ticks": int(sat_ticks),
                            }
                        )
                    elif cur_mode == ControlMode.TCP_PIVOT:
                        with self._state_lock:
                            piv_cfg = self.tcp_pivot.config
                            piv_tel = self.tcp_pivot.last_telemetry
                            act_max = self._pivot_perf_act_err_max_mm
                            cmd_max = self._pivot_perf_cmd_err_max_mm
                            act_p95 = (
                                float(np.percentile(np.asarray(self._pivot_perf_act_err_samples, dtype=np.float64), 95))
                                if self._pivot_perf_act_err_samples
                                else float(piv_tel.actual_pos_err_norm_m * 1000.0)
                            )
                            vel_s_min = self._pivot_perf_vel_scale_min
                            dq_max_act = self._pivot_perf_dq_max_rad_s
                            tau_max_nm = self._pivot_perf_tau_max_nm
                            sat_ticks = self._pivot_perf_sat_ticks
                            self._reset_pivot_perf_peaks()
                        perf_summary = (
                            f"RT TCP_PIVOT ({piv_cfg.preset}/{piv_cfg.pattern}/{piv_tel.stage_label}): "
                            f"{hz_actual:.1f} Hz, step_p99={p99_ms:.2f}ms, "
                            f"act_err_max={act_max:.2f}mm, p95={act_p95:.2f}mm, cmd_err_max={cmd_max:.2f}mm, "
                            f"track_err={err_deg:.2f}deg, vel_scale_min={vel_s_min:.2f}, "
                            f"dq_max={dq_max_act:.2f}rad/s, tau_max={tau_max_nm:.2f}Nm, sat={sat_ticks}"
                        )
                        perf_data.update(
                            {
                                "preset": str(piv_cfg.preset),
                                "pattern": str(piv_cfg.pattern),
                                "stage": str(piv_tel.stage_label),
                                "state": str(piv_tel.state),
                                "act_err_max_mm": round(act_max, 2),
                                "act_err_p95_mm": round(act_p95, 2),
                                "cmd_err_max_mm": round(cmd_max, 2),
                                "vel_scale_min": round(vel_s_min, 3),
                                "dq_act_max_rad_s": round(dq_max_act, 3),
                                "tau_act_max_nm": round(tau_max_nm, 3),
                                "saturated_ticks": int(sat_ticks),
                                "tcp_offset_xyz_mm": [round(float(v) * 1000.0, 2) for v in piv_cfg.tcp_offset_xyz_m],
                                "kp_scale": round(float(piv_cfg.kp_scale), 2),
                                "kd_scale": round(float(piv_cfg.kd_scale), 2),
                                "pos_fb_gain": round(float(piv_cfg.pos_fb_gain), 2),
                                "vel_ff_scale": round(float(piv_cfg.vel_ff_scale), 2),
                                "dyn_ff_enable": bool(piv_cfg.dyn_ff_enable),
                                "trace_file": str(piv_tel.trace_file or ""),
                            }
                        )
                    log_hub_event(
                        "rt_daemon",
                        "rt_perf",
                        level="INFO",
                        summary=perf_summary,
                        data=perf_data,
                    )
                    log_health_sample(
                        "rt_health",
                        {
                            "actual_hz": perf_data.get("hz_actual", round(hz_actual, 2)),
                            "step_p95_ms": round(float(np.percentile(np.asarray(list(self._perf_step_ms) or [0.0]), 95)), 3),
                            "step_p99_ms": round(float(p99_ms), 3),
                            "overrun_count": int(self._perf_overruns),
                            "cmd_age_ms": round((now - self._last_cmd_rx_mono) * 1000.0, 2) if self._last_cmd_rx_mono > 0 else None,
                            "track_err_deg": round(float(err_deg), 3),
                            "active_mode": cur_mode.name,
                            "motors_enabled": bool(self.backend.enabled),
                            "max_temp_c": round(float(max(self._last_state.t_mos_c)), 1) if getattr(self._last_state, "t_mos_c", None) else None,
                            "can_error": str(self._can_error or ""),
                            "estop_latched": bool(self._estop_latched),
                            "m6_fault_latched": bool(self.supervisor.latched),
                        },
                        subsystem="rt_daemon",
                    )
                    self._perf_overruns = 0
                self._perf_last_log_mono = now
                self._perf_ticks = 0
            if not self.backend.enabled and (now - self._last_idle_gc_mono) >= 60.0:
                self._last_idle_gc_mono = now
                gc.collect(0)
            next_t += period
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                self._perf_overruns += 1
                if isinstance(self.backend, RealB601RSBackend) and self.backend.enabled:
                    time.sleep(0.0015)
                next_t = time.perf_counter()

    # ── Unix Domain Socket Control Plane RPC ──────────────────────────────
    def _handle_rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        diag_ctx = req.pop("_diag_ctx", None) if isinstance(req, dict) else None
        op = req.get("op", "")
        with bind_log_context(diag_ctx if isinstance(diag_ctx, dict) else None):
            try:
                if op == "status":
                    return {"ok": True, "status": self.get_safety_status().model_dump(mode="json")}
                if op == "get_calibration_runtime":
                    return self.get_calibration_runtime()
                if op == "enable":
                    st = self.enable_motors()
                    return {"ok": True, "status": st.model_dump(mode="json")}
                if op == "disable":
                    st = self.disable_motors(confirm_viscous_disable=bool(req.get("confirm_viscous_disable", False)))
                    return {"ok": True, "status": st.model_dump(mode="json")}
                if op == "safe_home":
                    st = self.request_safe_home(disable_on_done=bool(req.get("disable_on_done", False)))
                    return {"ok": True, "status": st.model_dump(mode="json")}
                if op == "estop":
                    st = self.trigger_estop(source=str(req.get("source", "rpc")))
                    return {"ok": True, "status": st.model_dump(mode="json")}
                if op == "clear_estop":
                    st = self.clear_estop()
                    return {"ok": True, "status": st.model_dump(mode="json")}
                if op == "acquire_lease":
                    lease = self.acquire_lease(str(req["holder"]), ControlMode(int(req["mode"])), req.get("scope"),
                                               req.get("expected_safety_epoch"))
                    if isinstance(diag_ctx, dict) and diag_ctx:
                        self._lease_diag_ctx[lease.lease_id] = {str(k): str(v) for k, v in diag_ctx.items() if v}
                    return {"ok": True, "lease": lease.model_dump(mode="json")}
                if op == "release_lease":
                    lid = req.get("lease_id")
                    st = self.release_lease(lid)
                    if lid:
                        self._lease_diag_ctx.pop(str(lid), None)
                    return {"ok": True, "status": st.model_dump(mode="json")}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            try:
                if op == "set_deadman_required":
                    with self._state_lock:
                        self._deadman_required = bool(req.get("required", False))
                    return {"ok": True, "status": self.get_safety_status().model_dump(mode="json")}
                return self._handle_rpc_ext(op, req)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def _handle_rpc_ext(self, op: str, req: dict[str, Any]) -> dict[str, Any]:
        try:
            if op == "set_mit_gains":
                self.set_mit_gains(req["kp"], req["kd_near"], req["kd_far"])
                return {"ok": True}
            if op == "start_gravity_trim_probe":
                return self.start_gravity_trim_probe(
                    req["q_target"],
                    int(req.get("direction", 1)),
                    creep_speed_rad_s=float(req.get("creep_speed_rad_s", 0.050)),
                    settle_timeout_s=float(req.get("settle_timeout_s", 1.2)),
                    capture_s=float(req.get("capture_s", 0.35)),
                    overshoot_rad=float(req.get("overshoot_rad", 0.015)),
                    capture_window_rad=float(req.get("capture_window_rad", 0.010)),
                    max_dev_rad=float(req.get("max_dev_rad", 0.09)),
                    kp_probe=req.get("kp_probe"),
                    kd_probe=req.get("kd_probe"),
                    expected_safety_epoch=req.get("expected_safety_epoch"),
                )
            if op == "get_gravity_trim_probe":
                return self.get_gravity_trim_probe()
            if op == "stop_gravity_trim_probe":
                return self.stop_gravity_trim_probe(str(req.get("reason", "stopped_by_caller")))
            if op == "set_cbf_config":
                return self.set_cbf_config(
                    enabled=req.get("enabled"),
                    safety_margin_m=req.get("safety_margin_m"),
                    alpha_gain=req.get("alpha_gain"),
                )
            if op == "reload_tactile_calibration":
                return self.reload_tactile_calibration(req["version"])
            if op == "set_tactile_config":
                return self.set_tactile_config(
                    enabled=req.get("enabled"),
                    force_tier=req.get("force_tier"),
                    **(req.get("options") or {}),
                )
            if op in ("capture_payload_baseline","estimate_and_apply_gravity_ff"):
                return self.payload_capture(req["session_id"],op=="capture_payload_baseline")
            if op == "get_tactile_guard_status":
                return self.get_tactile_guard_status()
            if op == "set_cartesian_impedance_config":
                return self.set_cartesian_impedance_config(
                    req.get("config"),
                    recenter=bool(req.get("recenter", False)),
                )
            if op == "recenter_cartesian_impedance":
                return self.recenter_cartesian_impedance()
            if op == "get_cartesian_impedance_status":
                return self.get_cartesian_impedance_status()
            if op == "set_tcp_pivot_config":
                return self.set_tcp_pivot_config(
                    req.get("config"),
                    recenter=bool(req.get("recenter", False)),
                )
            if op == "recenter_tcp_pivot":
                return self.recenter_tcp_pivot()
            if op == "toggle_tcp_pivot_pause":
                return self.toggle_tcp_pivot_pause(running=req.get("running"))
            if op == "stop_tcp_pivot":
                return self.stop_tcp_pivot(return_to_anchor=bool(req.get("return_to_anchor", True)))
            if op == "get_tcp_pivot_status":
                return self.get_tcp_pivot_status()
            if op == "set_gripper_range":
                return self.set_gripper_range(float(req["closed_deg"]), float(req["open_deg"]))
            if op == "gripper_force_close":
                return self.gripper_force_close(
                    force_tier=str(req.get("force_tier") or "L4_standard"),
                    timeout_s=float(req.get("timeout_s", 4.5)),
                    close_torque_nm=req.get("close_torque_nm"),
                    hold_torque_nm=req.get("hold_torque_nm"),
                    post_contact_close_rad=req.get("post_contact_close_rad"),
                )
            if op == "gripper_force_status":
                return self.gripper_force_status()
            if op == "gripper_force_release":
                return self.gripper_force_release()
            if op == "set_gripper_target":
                return self.set_gripper_target(float(req["target_deg"]))
            if op == "release_bus":
                st = self.release_bus(operation=req.get("operation", ""), setup=bool(req.get("setup")))
                return {"ok": True, "status": st.model_dump(mode="json")}
            if op == "reacquire_bus":
                st = self.reacquire_bus(operation=req.get("operation", ""), failed_setup=bool(req.get("failed_setup")), expected_ifindex=req.get("expected_ifindex"))
                return {"ok": True, "status": st.model_dump(mode="json")}
            if op == "motor_telemetry":
                return self.get_motor_telemetry_snapshot()
            if op == "commission_right_wall":
                st = self.commission_right_wall(req["record"])
                return {"ok": True, "status": st.model_dump(mode="json")}
            if op == "start_right_wall_brake_probe":
                return self.start_right_wall_brake_probe(
                    stroke_rad=float(req.get("stroke_rad", 0.24)),
                    speed_rad_s=float(req.get("speed_rad_s", 0.45)),
                )
            if op == "get_right_wall_brake_probe":
                return self.get_right_wall_brake_probe()
            if op == "stop_right_wall_brake_probe":
                return self.stop_right_wall_brake_probe(str(req.get("reason", "stopped_by_caller")))
            if op == "assembly_update":
                profile = HardwareProfile.model_validate(req["profile"]) if req.get("profile") else None
                return self.assembly_update(req["action"], profile)
            if op == "reload_dynamics":
                return self.reload_dynamics(
                    req["urdf_path"],
                    extra_payload_mass_kg=req.get("extra_payload_mass_kg"),
                    extra_payload_com_link6_m=req.get("extra_payload_com_link6_m"),
                )
            if op == "set_gravity_scale":
                return self.set_gravity_scale(
                    req["gravity_ff_scale"],
                    gravity_ff_bias_nm=req.get("gravity_ff_bias_nm"),
                    gravity_payload_delta_inertial=req.get("gravity_payload_delta_inertial"),
                    gravity_static_delta=req.get("gravity_static_delta"),
                    gravity_static_delta_hash=req.get("gravity_static_delta_hash"),
                    gravity_model_mode=req.get("gravity_model_mode"),
                    gravity_static_base_cols=req.get("gravity_static_base_cols"),
                    gravity_static_base_params=req.get("gravity_static_base_params"),
                    gravity_static_base_offset_nm=req.get("gravity_static_base_offset_nm"),
                    gravity_static_base_hash=req.get("gravity_static_base_hash"),
                    gravity_stale=req.get("gravity_stale"),
                    gravity_verified_digest=req.get("gravity_verified_digest"),
                    expected_safety_epoch=req.get("expected_safety_epoch"),
                )
            if op == "set_dynamics_model":
                dyn_kwargs = {k: v for k, v in req.items() if k != "op"}
                return self.set_dynamics_model(**dyn_kwargs)
            if op == "shutdown":
                threading.Thread(target=self.stop, daemon=True).start()
                return {"ok": True}
            return {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _serve_rpc_conn(self, conn: socket.socket) -> None:
        with conn:
            try:
                conn.settimeout(2.0)
                chunks: list[bytes] = []
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    if b"\n" in chunk:
                        break
                    # Backward compatibility with single-packet JSON callers without newline
                    raw_try = b"".join(chunks).strip()
                    if raw_try.startswith(b"{") and raw_try.endswith(b"}"):
                        try:
                            json.loads(raw_try.decode("utf-8"))
                            break
                        except Exception:
                            pass
                raw = b"".join(chunks).strip()
                if not raw:
                    return
                req = json.loads(raw.decode("utf-8"))
                resp = self._handle_rpc(req)
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except Exception as exc:
                try:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                except Exception:
                    pass

    def _bind_rpc_socket(self) -> socket.socket:
        if self._rpc_sock is not None:
            return self._rpc_sock
        if self.socket_path.exists():
            # Probe first: if a live ReBotRTDaemon is already listening on this socket, refuse to clobber it.
            active_listener = False
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.2)
                    probe.connect(str(self.socket_path))
                    active_listener = True
            except OSError:
                active_listener = False
            if active_listener:
                raise RuntimeError(
                    f"RT daemon socket {self.socket_path} is already active (another live ReBotRTDaemon is running); refusing to overwrite."
                )
            try:
                self.socket_path.unlink()
            except FileNotFoundError:
                pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        srv.listen(16)
        srv.settimeout(0.2)
        self._rpc_sock = srv
        self._socket_bound_by_me = True
        return srv

    def _rpc_loop(self) -> None:
        srv = self._bind_rpc_socket()
        while not self._stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            # Dispatch each RPC connection concurrently so slow enable() can NEVER block estop!
            threading.Thread(target=self._serve_rpc_conn, args=(conn,), daemon=True, name="rebot-rt-rpc-req").start()

    # ── Lifecycle (Drop-Proof Teardown) ───────────────────────────────────
    def _flush_grip_events(self):
        while not self._stop_evt.wait(.1) or self._grip_events:
            while self._grip_events:
                event, status, reason, angle = self._grip_events.popleft()
                log_hub_event("rt_daemon", event, summary=f"{status}: {reason or 'ok'} ({angle}°)",
                              data=dict(status=status, reason=reason, measured_deg=angle))

    def start(self) -> None:
        try:
            self._bind_rpc_socket()
            try:
                self.backend.connect()
                self._can_error = ""
            except Exception as exc:
                if not isinstance(self.backend, RealB601RSBackend) or self.robot_cfg.can_channel != "can0":
                    raise
                # Keep RPC and the desktop alive. Only explicit bus recovery may re-open the handle.
                self._can_error = str(exc) or "CAN 连接失败"
                log_hub_event("rt_daemon", "can_pending", level="WARNING", summary=self._can_error)
            self.shm_state = ShmStateChannel(self.robot_id, create=True, prefix=f"{self._shm_prefix}_state")
            self.shm_cmd = ShmCommandChannel(self.robot_id, create=True, prefix=f"{self._shm_prefix}_cmd")
            # Attach existing tactile SHM if sensor daemon started first, else create cleanly
            try:
                self.shm_tactile = ShmTactileChannel(self.robot_id, create=False, prefix=f"{self._shm_prefix}_tactile")
            except FileNotFoundError:
                self.shm_tactile = ShmTactileChannel(self.robot_id, create=True, prefix=f"{self._shm_prefix}_tactile")
            self.shm_world = ShmWorldChannel(f"{self._shm_prefix}_world", create=True)

            if not self.robot_cfg.lazy_enable and not isinstance(self.backend, RealB601RSBackend):
                self.enable_motors()

            self._stop_evt.clear()
            if self._saved_gc_threshold is None:
                self._saved_gc_threshold = gc.get_threshold()
            gc.set_threshold(50000, 50, 50)
            if isinstance(self.backend, RealB601RSBackend):
                gc.collect()
                gc.freeze()
            if self.keyboard_adapter is not None:
                self.keyboard_adapter.start(self._on_safety_event)
            self._ctrl_thread = threading.Thread(target=self._control_loop, daemon=True, name="rebot-rt-ctrl")
            self._rpc_thread = threading.Thread(target=self._rpc_loop, daemon=True, name="rebot-rt-rpc")
            threading.Thread(target=self._flush_grip_events, name="j7-log", daemon=True).start()
            self._ctrl_thread.start()
            self._rpc_thread.start()
            log_hub_event(
                "rt_daemon",
                "started",
                level="INFO",
                summary=f"ReBotRTDaemon started (robot={self.robot_id}, backend={type(self.backend).__name__}, socket={self.socket_path})",
                data={
                    "robot_id": self.robot_id,
                    "backend": type(self.backend).__name__,
                    "control_hz": self.robot_cfg.control_hz,
                    "lazy_enable": self.robot_cfg.lazy_enable,
                    "evdev": self.keyboard_adapter is not None,
                    "evdev_active_devices": (
                        int(self.keyboard_adapter.active_device_count) if self.keyboard_adapter is not None else 0
                    ),
                },
            )
        except Exception as exc:
            log_hub_event("rt_daemon", "start_failed", level="ERROR", summary=f"ReBotRTDaemon failed to start: {exc}", exc=exc)
            self.stop()
            raise

    def stop(self) -> None:
        """Drop-proof shutdown: if enabled and elevated, smoothly park (or viscous-brake if E-Stop latched) before disabling."""
        try:
            if self.backend.enabled and not self._stop_evt.is_set():
                fb = self.backend.read_feedback()
                if float(np.max(np.abs(fb.q_act))) > 0.08 or abs(float(fb.gripper_deg)) > 8.0:
                    if not self._estop_latched:
                        try:
                            self.request_safe_home(disable_on_done=True)
                            deadline = time.monotonic() + self._home_duration_s + 2.5
                            while time.monotonic() < deadline and self.backend.enabled:
                                time.sleep(0.02)
                        except Exception as exc:
                            log_hub_event(
                                "rt_daemon",
                                "shutdown_safe_home_fallback",
                                level="WARNING",
                                summary=f"Shutdown safe_home unavailable ({exc}); falling back to viscous disable",
                            )
                    # If still enabled (e.g. E-Stop latched or safe_home unavailable), let backend.disable() viscous-brake gently
                    if self.backend.enabled:
                        self.backend.disable()
                else:
                    self.backend.disable()
        finally:
            self._stop_evt.set()
            try:
                self.tcp_pivot.reset()
            except Exception:
                pass
            if self.keyboard_adapter is not None:
                self.keyboard_adapter.stop()
            if self._ctrl_thread is not None:
                self._ctrl_thread.join(timeout=1.0)
            if self._rpc_sock is not None:
                try:
                    self._rpc_sock.close()
                except Exception:
                    pass
            if self._rpc_thread is not None:
                self._rpc_thread.join(timeout=1.0)
            self._flush_history()
            try:
                self._incidents.flush_pending(exit_reason="rt_daemon_stop")
            except Exception:
                pass
            flush_hub_logging(timeout_s=1.0)
            self.backend.close()
            if self._socket_bound_by_me and self.socket_path.exists():
                try:
                    self.socket_path.unlink()
                except Exception:
                    pass
            self._socket_bound_by_me = False
            for ch in (self.shm_state, self.shm_cmd, self.shm_tactile, self.shm_world):
                if ch is not None:
                    try:
                        ch.close()
                    except Exception:
                        pass
                    if getattr(ch, "_creator", False):
                        try:
                            ch.unlink()
                        except Exception:
                            pass
            if self._saved_gc_threshold is not None:
                try:
                    gc.set_threshold(*self._saved_gc_threshold)
                except Exception:
                    pass
                self._saved_gc_threshold = None


class RTDaemonClient:
    """Lightweight Unix Socket RPC client for talking to ReBotRTDaemon."""

    def __init__(self, socket_path: str | Path) -> None:
        self.socket_path = str(socket_path)

    def call(self, payload: dict[str, Any], timeout_s: float = 3.0) -> dict[str, Any]:
        wire = dict(payload)
        if "_diag_ctx" not in wire:
            ctx = capture_log_context()
            if ctx:
                wire["_diag_ctx"] = ctx
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            s.connect(self.socket_path)
            s.sendall((json.dumps(wire) + "\n").encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
            data = b"".join(chunks).strip()
            return json.loads(data.decode("utf-8"))


def run_daemon_cli(
    profile_path: str | Path,
    backend: str = "mock",
    socket_path: str | Path | None = None,
    shm_prefix: str = "rebot_shm",
    enable_evdev: bool = True,
) -> None:
    """Entrypoint for running rebot-rt-daemon as a standalone process with SIGINT/SIGTERM safe park."""
    init_hub_logging(
        component="rt_daemon",
        backend=backend,
        profile=str(profile_path),
        attach_uvicorn=False,
    )
    prof = load_profile(profile_path)
    daemon = ReBotRTDaemon(
        prof,
        backend_override=backend,
        socket_path=socket_path,
        shm_prefix=shm_prefix,
        enable_keyboard_evdev=enable_evdev,
    )
    stop_flag = threading.Event()

    def _sig_handler(*_: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    daemon.start()
    try:
        while not stop_flag.is_set() and not daemon._stop_evt.is_set():
            time.sleep(0.05)
    finally:
        daemon.stop()
        log_hub_event("rt_daemon", "stopped", level="INFO", summary="ReBotRTDaemon stopped cleanly")
        shutdown_hub_logging()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Standalone zero-AI L0 ReBotRTDaemon (.envs/rt)")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--backend", default="mock", choices=["mock", "mujoco", "real"])
    parser.add_argument("--socket", default=None)
    parser.add_argument("--shm-prefix", default="rebot_shm")
    parser.add_argument("--no-evdev", action="store_true")
    cli_args = parser.parse_args()
    run_daemon_cli(
        cli_args.profile,
        backend=cli_args.backend,
        socket_path=cli_args.socket,
        shm_prefix=cli_args.shm_prefix,
        enable_evdev=not cli_args.no_evdev,
    )
