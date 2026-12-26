"""L0 200 Hz closed-loop fixed-TCP multi-pose controller (`ControlMode.TCP_PIVOT`).

Strictly zero-AI: depends only on stdlib, numpy, rebot_contracts, and PinocchioDynamicsModel.
Key guarantees over L2 open-loop TELEOP_STREAM:
  1. Coupled scalar velocity scaling: when any joint approaches speed limit, phase/RPY
     advancement is scaled uniformly and IK is re-solved so J_v(q)*dq = 0 never breaks.
  2. Tracking-lag governor: throttles reference advancement when physical joints lag.
  3. Smooth 3-axis virtual TCP offset switching (+28.6mm soft fingertip default).
  4. Bounded closed-loop actual-TCP compensation (`pos_fb_gain`) + velocity/dynamics FF.
  5. Buffered 50 Hz CSV diagnostic trace inside the active `hub_log` session folder.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from rebot_contracts import (
    TCP_PIVOT_OFFSET_PRESETS,
    TCP_PIVOT_PATTERNS,
    TCP_PIVOT_PRESETS,
    TcpPivotConfig,
    get_active_log_session_dir,
)

try:
    import pinocchio as _pin  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    _pin = None

PivotStateName = Literal["IDLE", "RUNNING", "PAUSED", "STOPPING"]

HARD_PIVOT_JOINT_SPEED = np.array([1.5, 1.2, 1.2, 1.8, 1.8, 1.6], dtype=np.float64)
_WRIST_SPEED_FACTOR = np.array([1.0, 1.0, 1.0, 1.5, 1.5, 1.5], dtype=np.float64)
HARD_PIVOT_ACCEL_RAD_S2 = 6.0
HARD_PIVOT_KP_MAX = np.array([110.0, 280.0, 280.0, 80.0, 80.0, 80.0], dtype=np.float64)
HARD_PIVOT_KD_MAX = np.array([12.0, 20.0, 20.0, 9.0, 8.0, 8.0], dtype=np.float64)
MAX_COMP_POS_M = 0.012
MAX_COMP_JOINT_RAD = math.radians(3.0)
MAX_COMP_SLEW_RAD_S = math.radians(18.0)

TCP_PIVOT_MEDLEY_STAGES: tuple[str, ...] = (
    "spiral_cone",
    "sway_twist",
    "clover_star",
    "figure8",
    "hemisphere_wander",
)

TCP_PIVOT_STAGE_LABELS: dict[str, str] = {
    "manual": "手动调姿",
    "multi_pose_medley": "全姿态综合巡游",
    "spiral_cone": "螺旋变径锥面",
    "sway_twist": "左右开弓大扭转",
    "clover_star": "四叶星形多瓣",
    "figure8": "8字立体摆动",
    "hemisphere_wander": "多姿态平滑漫游",
    "cone_roll": "锥面+自转",
    "cone_sweep": "圆锥环绕",
    "axis_demo": "三轴演示",
}

_TRACE_HEADER = [
    "iso_ts",
    "t_rel_s",
    "state",
    "stage",
    "phase_rad",
    "vel_scale",
    "rpy_r_deg",
    "rpy_p_deg",
    "rpy_y_deg",
    "anchor_x_m",
    "anchor_y_m",
    "anchor_z_m",
    "cmd_x_m",
    "cmd_y_m",
    "cmd_z_m",
    "act_x_m",
    "act_y_m",
    "act_z_m",
    "act_err_x_mm",
    "act_err_y_mm",
    "act_err_z_mm",
    "act_err_mm",
    "cmd_err_mm",
    "rot_err_deg",
    "track_err_max_deg",
    "q_act_0",
    "q_act_1",
    "q_act_2",
    "q_act_3",
    "q_act_4",
    "q_act_5",
    "q_cmd_0",
    "q_cmd_1",
    "q_cmd_2",
    "q_cmd_3",
    "q_cmd_4",
    "q_cmd_5",
    "dq_cmd_max_rad_s",
    "dq_act_max_rad_s",
    "tau_max_nm",
    "gripper_deg",
    "kp_scale",
    "pos_fb_gain",
    "offset_x_mm",
    "offset_y_mm",
    "offset_z_mm",
    "saturated",
]


def get_pattern_stage_label(pattern: str, phase_rad: float = 0.0) -> str:
    """Return localized Chinese label for the current pattern or medley stage."""
    pat = str(pattern).strip().lower()
    if pat == "multi_pose_medley":
        idx = int(math.floor(max(0.0, float(phase_rad)) / (2.0 * math.pi))) % len(TCP_PIVOT_MEDLEY_STAGES)
        return TCP_PIVOT_STAGE_LABELS[TCP_PIVOT_MEDLEY_STAGES[idx]]
    return TCP_PIVOT_STAGE_LABELS.get(pat, pat)


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def _rpy_local_to_rot(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def rot_error_world(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """World-aligned SO(3) orientation error log(R_des @ R_cur^T)."""
    R_err = np.asarray(R_des, dtype=np.float64) @ np.asarray(R_cur, dtype=np.float64).T
    if _pin is not None:
        return np.asarray(_pin.log3(R_err), dtype=np.float64)
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-7:
        return 0.5 * np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=np.float64,
        )
    if ang > math.pi - 1e-4:
        diag = np.maximum(0.0, (np.diag(R_err) + 1.0) * 0.5)
        axis = np.sqrt(diag)
        if R_err[2, 1] - R_err[1, 2] < 0.0:
            axis[0] = -axis[0]
        if R_err[0, 2] - R_err[2, 0] < 0.0:
            axis[1] = -axis[1]
        if R_err[1, 0] - R_err[0, 1] < 0.0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        return (axis / max(n, 1e-9)) * ang
    axis = np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    return axis * (ang / (2.0 * math.sin(ang)))


def virtual_tcp_fk_and_jacobian_3d(
    fk_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    q: np.ndarray,
    offset_xyz_m: np.ndarray | tuple[float, float, float] | list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute virtual TCP position, orientation, and 6x6 world-aligned Jacobian at 3D offset."""
    p_tcp, R_tcp, J = fk_fn(np.asarray(q, dtype=np.float64))
    off = np.asarray(offset_xyz_m, dtype=np.float64).reshape(3)
    if float(np.linalg.norm(off)) <= 1e-9:
        return p_tcp.copy(), R_tcp.copy(), J.copy()
    r_world = R_tcp @ off
    p_v = p_tcp + r_world
    J_v = J.copy()
    J_v[:3, :] = J[:3, :] - _skew(r_world) @ J[3:, :]
    return p_v, R_tcp.copy(), J_v


def eval_pattern_rpy(
    pattern: str,
    phase_rad: float,
    pitch_amp_deg: float,
    yaw_amp_deg: float,
    roll_amp_deg: float,
    *,
    env: float = 1.0,
) -> tuple[float, float, float]:
    """Evaluate (roll_deg, pitch_deg, yaw_deg) at a given orbit phase and amplitude envelope."""
    pat = str(pattern).strip().lower()
    if pat == "manual":
        return 0.0, 0.0, 0.0
    if pat == "spiral_cone":
        r = 0.65 + 0.35 * math.sin(0.5 * phase_rad)
        pitch = env * float(pitch_amp_deg) * r * math.sin(phase_rad)
        yaw = env * float(yaw_amp_deg) * r * math.cos(phase_rad)
        roll = env * float(roll_amp_deg) * math.sin(0.5 * phase_rad + 0.7)
        return roll, pitch, yaw
    if pat == "sway_twist":
        yaw = env * float(yaw_amp_deg) * math.sin(phase_rad)
        pitch = env * float(pitch_amp_deg) * (0.70 * math.sin(2.0 * phase_rad) + 0.30 * math.cos(phase_rad))
        roll = env * float(roll_amp_deg) * math.sin(phase_rad + math.pi / 3.0)
        return roll, pitch, yaw
    if pat == "clover_star":
        rose = math.cos(2.0 * phase_rad)
        pitch = env * float(pitch_amp_deg) * rose * math.sin(phase_rad)
        yaw = env * float(yaw_amp_deg) * rose * math.cos(phase_rad)
        roll = env * float(roll_amp_deg) * math.sin(2.0 * phase_rad)
        return roll, pitch, yaw
    if pat == "hemisphere_wander":
        pitch = env * float(pitch_amp_deg) * (
            0.55 * math.sin(phase_rad)
            + 0.30 * math.sin(1.6180339 * phase_rad + 0.9)
            + 0.15 * math.cos(2.4142135 * phase_rad - 0.4)
        )
        yaw = env * float(yaw_amp_deg) * (
            0.50 * math.cos(0.85 * phase_rad + 0.3)
            + 0.35 * math.sin(1.7320508 * phase_rad + 1.8)
            + 0.15 * math.sin(2.2360679 * phase_rad)
        )
        roll = env * float(roll_amp_deg) * (
            0.60 * math.sin(0.70 * phase_rad + 0.5)
            + 0.40 * math.cos(1.4142135 * phase_rad + 1.1)
        )
        return roll, pitch, yaw
    if pat == "multi_pose_medley":
        seg = 2.0 * math.pi
        cyc_f = max(0.0, float(phase_rad)) / seg
        idx = int(math.floor(cyc_f)) % len(TCP_PIVOT_MEDLEY_STAGES)
        u_seg = cyc_f - math.floor(cyc_f)
        cur_rpy = eval_pattern_rpy(
            TCP_PIVOT_MEDLEY_STAGES[idx],
            phase_rad,
            pitch_amp_deg,
            yaw_amp_deg,
            roll_amp_deg,
            env=env,
        )
        if u_seg <= 0.80:
            return cur_rpy
        nxt_idx = (idx + 1) % len(TCP_PIVOT_MEDLEY_STAGES)
        nxt_rpy = eval_pattern_rpy(
            TCP_PIVOT_MEDLEY_STAGES[nxt_idx],
            phase_rad,
            pitch_amp_deg,
            yaw_amp_deg,
            roll_amp_deg,
            env=env,
        )
        alpha = 0.5 * (1.0 - math.cos(math.pi * (u_seg - 0.80) / 0.20))
        return (
            (1.0 - alpha) * cur_rpy[0] + alpha * nxt_rpy[0],
            (1.0 - alpha) * cur_rpy[1] + alpha * nxt_rpy[1],
            (1.0 - alpha) * cur_rpy[2] + alpha * nxt_rpy[2],
        )
    if pat == "cone_roll":
        pitch = env * float(pitch_amp_deg) * math.sin(phase_rad)
        yaw = env * float(yaw_amp_deg) * math.cos(phase_rad)
        roll = env * float(roll_amp_deg) * math.sin(0.5 * phase_rad + math.pi / 4.0)
        return roll, pitch, yaw
    if pat == "cone_sweep":
        pitch = env * float(pitch_amp_deg) * math.sin(phase_rad)
        yaw = env * float(yaw_amp_deg) * math.cos(phase_rad)
        return 0.0, pitch, yaw
    if pat == "figure8":
        pitch = env * float(pitch_amp_deg) * math.sin(2.0 * phase_rad)
        yaw = env * float(yaw_amp_deg) * math.sin(phase_rad)
        roll = env * float(roll_amp_deg) * math.sin(phase_rad)
        return roll, pitch, yaw
    if pat == "axis_demo":
        u_cyc = (phase_rad / (2.0 * math.pi)) % 1.0
        if u_cyc < (1.0 / 3.0):
            s = u_cyc * 3.0
            return 0.0, env * float(pitch_amp_deg) * math.sin(2.0 * math.pi * s), 0.0
        if u_cyc < (2.0 / 3.0):
            s = (u_cyc - (1.0 / 3.0)) * 3.0
            return 0.0, 0.0, env * float(yaw_amp_deg) * math.sin(2.0 * math.pi * s)
        s = (u_cyc - (2.0 / 3.0)) * 3.0
        return env * float(roll_amp_deg) * math.sin(2.0 * math.pi * s), 0.0, 0.0
    pitch = env * float(pitch_amp_deg) * math.sin(phase_rad)
    yaw = env * float(yaw_amp_deg) * math.cos(phase_rad)
    roll = env * float(roll_amp_deg) * math.sin(0.5 * phase_rad + math.pi / 4.0)
    return roll, pitch, yaw


@dataclass
class TcpPivotTelemetry:
    state: PivotStateName = "IDLE"
    stage_label: str = "螺旋变径锥面"
    phase_rad: float = 0.0
    vel_scale: float = 1.0
    phase_rate_rad_s: float = 0.0
    ramp_alpha: float = 0.0
    preclose_waiting: bool = False
    anchor_pos_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cmd_pos_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    actual_pos_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    actual_pos_err_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    actual_pos_err_norm_m: float = 0.0
    cmd_pos_err_norm_m: float = 0.0
    rot_err_deg: float = 0.0
    rpy_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    track_err_deg: list[float] = field(default_factory=lambda: [0.0] * 6)
    track_err_max_deg: float = 0.0
    dq_cmd_rad_s: list[float] = field(default_factory=lambda: [0.0] * 6)
    dq_act_rad_s: list[float] = field(default_factory=lambda: [0.0] * 6)
    tau_act_nm: list[float] = field(default_factory=lambda: [0.0] * 6)
    kp_eff: list[float] = field(default_factory=lambda: [0.0] * 6)
    kd_eff: list[float] = field(default_factory=lambda: [0.0] * 6)
    pos_fb_offset_mm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    min_sv: float = 1.0
    saturated: bool = False
    gripper_deg: float = 0.22
    trace_file: str = ""
    actual_err_max_mm: float = 0.0
    actual_err_p95_mm: float = 0.0
    cmd_err_max_mm: float = 0.0
    sample_count: int = 0


@dataclass
class TcpPivotStepResult:
    q_send: np.ndarray
    dq_send: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    gripper_cmd_deg: float
    q_cmd_kin: np.ndarray
    telemetry: TcpPivotTelemetry
    finished_stop: bool = False
    guard_reason: str = ""


class TcpPivotController:
    """200 Hz L0 closed-loop controller keeping the virtual TCP fixed while varying orientation."""

    def __init__(
        self,
        dyn: Any,
        *,
        closed_deg: float = 0.22,
        open_deg: float = 287.65,
        joint_margin_rad: float = 0.025,
    ) -> None:
        self.dyn = dyn
        self.config = TcpPivotConfig.from_preset("standard")
        self._closed_deg = float(closed_deg)
        self._open_deg = float(open_deg)
        self._joint_margin_rad = float(joint_margin_rad)

        self._state: PivotStateName = "IDLE"
        self._initialized = False
        self._anchor_q = np.zeros(6, dtype=np.float64)
        self._anchor_pos_m = np.zeros(3, dtype=np.float64)
        self._anchor_rot = np.eye(3, dtype=np.float64)
        self._q_cmd_kin = np.zeros(6, dtype=np.float64)
        self._dq_prev_kin = np.zeros(6, dtype=np.float64)
        self._dq_cmd_filt = np.zeros(6, dtype=np.float64)
        self._e_p_act_filt = np.zeros(3, dtype=np.float64)
        self._dq_comp = np.zeros(6, dtype=np.float64)

        self._phase_rad = 0.0
        self._env = 0.0
        self._speed_scale = 0.0
        self._amp_backoff = 1.0
        self._vel_scale_filt = 1.0
        self._joint_lo_margin = np.array([0.04, 0.055, 0.055, 0.04, 0.04, 0.04], dtype=np.float64)
        self._joint_hi_margin = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04], dtype=np.float64)
        self._rpy_deg = [0.0, 0.0, 0.0]
        self._preclose_remain_s = 0.0
        self._stop_start_rpy = [0.0, 0.0, 0.0]
        self._stop_progress = 0.0
        self._stop_duration_s = 1.2
        self._stop_settle_ticks = 0
        self._stop_return_to_anchor = True

        self._session_t0_mono = 0.0
        self._trace_tick = 0
        self._trace_path: str = ""
        self._trace_fp: Any = None
        self._trace_writer: Any = None
        self._trace_rows_since_flush = 0

        self._actual_err_history: deque[float] = deque(maxlen=4000)
        self._actual_err_max_mm = 0.0
        self._cmd_err_max_mm = 0.0
        self._sample_count = 0
        self.last_telemetry = TcpPivotTelemetry()

    def set_gripper_range(self, closed_deg: float, open_deg: float) -> None:
        self._closed_deg = float(closed_deg)
        self._open_deg = float(open_deg)

    def _safe_joint_bounds(self, q_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_lo = np.asarray(self.dyn.q_min, dtype=np.float64).reshape(6)
        q_hi = np.asarray(self.dyn.q_max, dtype=np.float64).reshape(6)
        span_safe = np.maximum(0.0, (q_hi - q_lo) * 0.25)
        lo_m = np.maximum(max(0.0, self._joint_margin_rad), self._joint_lo_margin)
        hi_m = np.maximum(max(0.0, self._joint_margin_rad), self._joint_hi_margin)
        q_lo_soft = q_lo + np.minimum(lo_m, span_safe)
        q_hi_soft = q_hi - np.minimum(hi_m, span_safe)
        # Never ratchet below URDF lower limit or above upper limit (fixes J3 elbow hard-stop slam)
        return (
            np.maximum(q_lo, np.minimum(q_lo_soft, q_ref)),
            np.minimum(q_hi, np.maximum(q_hi_soft, q_ref)),
        )

    def _close_trace_file(self) -> None:
        if self._trace_fp is not None:
            try:
                self._trace_fp.flush()
            except Exception:
                pass
            try:
                self._trace_fp.close()
            except Exception:
                pass
        self._trace_fp = None
        self._trace_writer = None
        self._trace_rows_since_flush = 0

    def _open_trace_file(self) -> None:
        self._close_trace_file()
        self._trace_path = ""
        self._trace_tick = 0
        if not self.config.record_csv_trace:
            return
        session_dir = get_active_log_session_dir()
        if session_dir is None:
            return
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = Path(session_dir) / f"tcp_pivot_trace_{stamp}.csv"
            fp = path.open("w", encoding="utf-8", newline="")
            try:
                from rebot_contracts.hub_logging import register_artifact
                register_artifact("tcp_pivot_csv", path, tag=str(stamp))
            except Exception:
                pass
            writer = csv.writer(fp)
            writer.writerow(_TRACE_HEADER)
            fp.flush()
            self._trace_fp = fp
            self._trace_writer = writer
            self._trace_path = str(path)
            self._trace_rows_since_flush = 0
        except Exception:
            self._trace_fp = None
            self._trace_writer = None
            self._trace_path = ""

    def reset(self) -> None:
        self._close_trace_file()
        self._state = "IDLE"
        self._initialized = False
        self._dq_prev_kin[:] = 0.0
        self._dq_cmd_filt[:] = 0.0
        self._e_p_act_filt[:] = 0.0
        self._dq_comp[:] = 0.0
        self._phase_rad = 0.0
        self._env = 0.0
        self._speed_scale = 0.0
        self._amp_backoff = 1.0
        self._vel_scale_filt = 1.0
        self._rpy_deg = [0.0, 0.0, 0.0]
        self._preclose_remain_s = 0.0
        self._stop_progress = 0.0
        self._stop_settle_ticks = 0

    def _desired_gripper_deg(self) -> float:
        lo = min(self._closed_deg, self._open_deg)
        hi = max(self._closed_deg, self._open_deg)
        if self.config.gripper_deg is not None:
            return float(np.clip(self.config.gripper_deg, lo, hi))
        if self.config.close_gripper:
            return float(np.clip(self._closed_deg, lo, hi))
        anchor_g = getattr(self, "_anchor_gripper_deg", self._open_deg)
        return float(np.clip(anchor_g, lo, hi))

    def set_anchor(
        self,
        q_ref: np.ndarray,
        *,
        fb_gripper_deg: float | None = None,
        start_motion: bool = True,
        reset_trace: bool = True,
        now_mono: float = 0.0,
    ) -> None:
        if fb_gripper_deg is not None and math.isfinite(float(fb_gripper_deg)):
            self._anchor_gripper_deg = float(fb_gripper_deg)
        elif not hasattr(self, "_anchor_gripper_deg"):
            self._anchor_gripper_deg = float(self._open_deg)
        q_arr = np.asarray(q_ref, dtype=np.float64).reshape(6).copy()
        p_v, R_v, _ = virtual_tcp_fk_and_jacobian_3d(
            self.dyn.fk_and_jacobian, q_arr, self.config.tcp_offset_xyz_m
        )
        self._anchor_q = q_arr.copy()
        self._anchor_pos_m = p_v.copy()
        self._anchor_rot = R_v.copy()
        self._q_cmd_kin = q_arr.copy()
        self._dq_prev_kin[:] = 0.0
        self._dq_cmd_filt[:] = 0.0
        self._e_p_act_filt[:] = 0.0
        self._dq_comp[:] = 0.0
        self._phase_rad = 0.0
        self._env = 0.0
        self._speed_scale = 0.0
        self._amp_backoff = 1.0
        self._vel_scale_filt = 1.0
        self._rpy_deg = [0.0, 0.0, 0.0]
        self._stop_progress = 0.0
        self._stop_settle_ticks = 0
        self._initialized = True

        if reset_trace:
            self._session_t0_mono = float(now_mono) if now_mono > 0.0 else 0.0
            self._actual_err_history.clear()
            self._actual_err_max_mm = 0.0
            self._cmd_err_max_mm = 0.0
            self._sample_count = 0
            self._open_trace_file()

        desired_grip = self._desired_gripper_deg()
        if start_motion:
            if (
                self.config.close_gripper
                and fb_gripper_deg is not None
                and float(fb_gripper_deg) > self._closed_deg + 10.0
                and abs(float(fb_gripper_deg) - desired_grip) > 2.5
            ):
                self._preclose_remain_s = min(
                    1.8,
                    max(0.4, abs(float(fb_gripper_deg) - self._closed_deg) / 220.0 + 0.25),
                )
            elif (
                self.config.close_gripper
                and fb_gripper_deg is not None
                and abs(float(fb_gripper_deg) - desired_grip) > 2.5
            ):
                self._preclose_remain_s = 1.0
            else:
                self._preclose_remain_s = 0.0
            self._state = "IDLE" if self.config.pattern == "manual" else "RUNNING"
        else:
            self._preclose_remain_s = 0.0
            self._state = "IDLE"

        self.last_telemetry = TcpPivotTelemetry(
            state=self._state,
            stage_label=get_pattern_stage_label(self.config.pattern, 0.0),
            anchor_pos_m=[round(float(x), 5) for x in self._anchor_pos_m],
            cmd_pos_m=[round(float(x), 5) for x in self._anchor_pos_m],
            actual_pos_m=[round(float(x), 5) for x in self._anchor_pos_m],
            gripper_deg=round(desired_grip, 2),
            trace_file=self._trace_path,
        )

    def configure(
        self,
        updates: dict[str, Any] | TcpPivotConfig,
        *,
        current_q: np.ndarray | None = None,
        recenter: bool = False,
    ) -> TcpPivotConfig:
        prev_off = tuple(float(v) for v in self.config.tcp_offset_xyz_m)
        prev_pattern = self.config.pattern
        if isinstance(updates, TcpPivotConfig):
            next_cfg = updates.model_copy(deep=True)
        else:
            raw = dict(updates)
            if "offset_preset" in raw and raw["offset_preset"] in TCP_PIVOT_OFFSET_PRESETS:
                op_key = str(raw["offset_preset"])
                if "tcp_offset_xyz_m" not in raw:
                    raw["tcp_offset_xyz_m"] = TCP_PIVOT_OFFSET_PRESETS[op_key]["tcp_offset_xyz_m"]
            if "tcp_offset_xyz_m" in raw and "offset_preset" not in raw:
                raw["offset_preset"] = "custom"
            if "preset" in raw and raw["preset"] in TCP_PIVOT_PRESETS:
                preset_name = str(raw["preset"])
                overrides = {k: v for k, v in raw.items() if k != "preset" and v is not None}
                # Preserve explicit pattern/offset unless preset explicitly chosen without overrides
                next_cfg = TcpPivotConfig.from_preset(preset_name, **overrides)
            else:
                merged = self.config.model_dump()
                for k, v in raw.items():
                    if v is not None and k in merged:
                        merged[k] = v
                if "preset" not in raw and any(
                    k in raw
                    for k in (
                        "pitch_amp_deg",
                        "yaw_amp_deg",
                        "roll_amp_deg",
                        "period_s",
                        "max_speed_deg_s",
                        "kp_scale",
                        "kd_scale",
                        "pos_fb_gain",
                        "vel_ff_scale",
                    )
                ):
                    merged["preset"] = "custom"
                next_cfg = TcpPivotConfig.model_validate(merged)

        self.config = next_cfg
        new_off = tuple(float(v) for v in next_cfg.tcp_offset_xyz_m)
        off_changed = any(abs(a - b) > 1e-6 for a, b in zip(prev_off, new_off))

        if recenter:
            ref_q = (
                np.asarray(current_q, dtype=np.float64).reshape(6)
                if current_q is not None
                else self._q_cmd_kin.copy()
            )
            self.set_anchor(ref_q, start_motion=(self._state != "IDLE"), reset_trace=False)
        elif off_changed and self._initialized:
            # Re-capture virtual anchor seamlessly at current q_cmd_kin to prevent step jump
            q_ref = self._q_cmd_kin.copy()
            p_v, R_v, _ = virtual_tcp_fk_and_jacobian_3d(
                self.dyn.fk_and_jacobian, q_ref, next_cfg.tcp_offset_xyz_m
            )
            self._anchor_pos_m = p_v.copy()
            self._anchor_rot = R_v.copy()
            self._anchor_q = q_ref.copy()
            self._rpy_deg = [0.0, 0.0, 0.0]
            self._phase_rad = 0.0
            self._env = 0.0
            self._e_p_act_filt[:] = 0.0
            self._dq_comp[:] = 0.0

        if prev_pattern != "manual" and next_cfg.pattern == "manual" and self._state == "RUNNING":
            self._state = "IDLE"
        elif prev_pattern == "manual" and next_cfg.pattern != "manual" and self._initialized and self._state == "IDLE":
            self._phase_rad = 0.0
            self._env = 0.0
            self._speed_scale = 0.0
            self._state = "RUNNING"

        return self.config

    def toggle_pause(self, running: bool | None = None) -> PivotStateName:
        if self._state == "STOPPING":
            return self._state
        want_run = (self._state != "RUNNING") if running is None else bool(running)
        if want_run:
            if self.config.pattern == "manual":
                self.config = self.config.model_copy(update={"pattern": "multi_pose_medley"})
            if self._state == "IDLE":
                self._phase_rad = 0.0
                self._env = 0.0
                self._speed_scale = 0.0
            self._state = "RUNNING"
        else:
            if self._state == "RUNNING":
                self._state = "PAUSED"
        self.last_telemetry.state = self._state
        return self._state

    def request_stop(self, *, return_to_anchor: bool = True) -> PivotStateName:
        self._stop_return_to_anchor = bool(return_to_anchor)
        max_rpy = max((abs(float(v)) for v in self._rpy_deg), default=0.0)
        if not return_to_anchor or max_rpy < 0.5:
            self._stop_start_rpy = [0.0, 0.0, 0.0]
            self._stop_progress = 1.0
            self._stop_settle_ticks = 0
            self._state = "STOPPING"
        else:
            self._stop_start_rpy = [float(v) for v in self._rpy_deg]
            self._stop_progress = 0.0
            self._stop_duration_s = float(np.clip(max_rpy / 30.0, 0.8, 3.0))
            self._stop_settle_ticks = 0
            self._state = "STOPPING"
        self.last_telemetry.state = self._state
        return self._state

    def _solve_ik_fast(
        self,
        p_anchor: np.ndarray,
        R_des: np.ndarray,
        q_seed: np.ndarray,
        offset_xyz_m: tuple[float, float, float],
        *,
        max_iters: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Warm-started fast position-priority DLS IK + strict position projection."""
        q_lo, q_hi = self._safe_joint_bounds(q_seed)
        q = np.asarray(q_seed, dtype=np.float64).reshape(6).copy()
        eye6 = np.eye(6, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        pos_w = 16.0
        rot_w = 1.0
        step_lim = 0.16

        for _ in range(max_iters):
            p_v, R_cur, J_v = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q, offset_xyz_m)
            e_p = p_anchor - p_v
            e_r = rot_error_world(R_des, R_cur)
            if float(np.linalg.norm(e_p)) <= 0.00020 and float(np.linalg.norm(e_r)) <= 0.003:
                break
            Jw = np.vstack([pos_w * J_v[:3, :], rot_w * J_v[3:, :]])
            ew = np.concatenate([pos_w * e_p, rot_w * e_r])
            sv = np.linalg.svd(Jw, compute_uv=False)
            min_sv = float(sv[-1]) if sv.size else 0.0
            lam = 0.012 + 0.07 * max(0.0, 0.05 - min_sv) / 0.05
            H = Jw.T @ Jw + ((lam * lam) + 8e-4) * eye6
            rhs = Jw.T @ ew + 8e-4 * (q_seed - q)
            dq = np.linalg.solve(H, rhs)
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > step_lim:
                dq *= step_lim / dq_norm
            q = np.clip(q + dq, q_lo, q_hi)

        # Strict position-only projection so residual command TCP error < 0.25 mm
        p_v, _, _ = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q, offset_xyz_m)
        if float(np.linalg.norm(p_anchor - p_v)) > 0.00025:
            for _ in range(5):
                p_v, _, J_v = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q, offset_xyz_m)
                e_p = p_anchor - p_v
                if float(np.linalg.norm(e_p)) <= 0.00018:
                    break
                Jp = J_v[:3, :]
                dq_p = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-4 * eye3, e_p)
                dq_p_norm = float(np.linalg.norm(dq_p))
                if dq_p_norm > step_lim:
                    dq_p *= step_lim / dq_p_norm
                q = np.clip(q + dq_p, q_lo, q_hi)

        p_f, R_f, J_f = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q, offset_xyz_m)
        pos_err_mm = float(np.linalg.norm(p_anchor - p_f) * 1000.0)
        rot_err_deg = float(math.degrees(np.linalg.norm(rot_error_world(R_des, R_f))))
        sv_f = np.linalg.svd(J_f, compute_uv=False)
        min_sv_f = float(sv_f[-1]) if sv_f.size else 0.0
        return q, p_f, J_f, pos_err_mm, rot_err_deg, min_sv_f

    def _project_position_lock(
        self,
        q_start: np.ndarray,
        offset_xyz_m: tuple[float, float, float],
        *,
        q_bound_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Keep `q_start` strictly on the virtual TCP anchor manifold without violating safe bounds."""
        bound_ref = np.asarray(self._q_cmd_kin if q_bound_ref is None else q_bound_ref, dtype=np.float64).reshape(6)
        q_lo, q_hi = self._safe_joint_bounds(bound_ref)
        q = np.clip(np.asarray(q_start, dtype=np.float64).reshape(6).copy(), q_lo, q_hi)
        eye3 = np.eye(3, dtype=np.float64)
        for _ in range(3):
            p_v, _, J_v = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q, offset_xyz_m)
            e_p = self._anchor_pos_m - p_v
            if float(np.linalg.norm(e_p)) <= 0.00020:
                break
            Jp = J_v[:3, :]
            dq_p = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-4 * eye3, e_p)
            q = np.clip(q + dq_p, q_lo, q_hi)
        return q

    def _check_safety_limits(
        self,
        q_cand: np.ndarray,
        p_v: np.ndarray,
        pos_err_mm: float,
        min_sv: float,
        *,
        ws_min_m: np.ndarray | None,
        ws_max_m: np.ndarray | None,
        ws_max_radius_m: float | None,
        table_z_m: float,
        table_clearance_m: float,
    ) -> tuple[bool, str]:
        if pos_err_mm > 3.5:
            return False, f"ik_pos_err={pos_err_mm:.2f}mm"
        if min_sv < 0.012:
            return False, f"singularity_sv={min_sv:.4f}"
        p_ee, _, _ = self.dyn.fk_and_jacobian(q_cand)
        z_floor = float(table_z_m) + float(table_clearance_m)
        if ws_min_m is not None:
            z_floor = max(z_floor, float(ws_min_m[2]))
        for pt in (p_ee, p_v):
            if float(pt[2]) < z_floor:
                return False, f"table_floor_z={float(pt[2]):.3f}m"
            if ws_min_m is not None and (
                float(pt[0]) < float(ws_min_m[0]) - 0.02
                or float(pt[1]) < float(ws_min_m[1]) - 0.02
            ):
                return False, f"ws_min_breach={pt.round(3).tolist()}"
            if ws_max_m is not None and np.any(pt > ws_max_m + 0.02):
                return False, f"ws_max_breach={pt.round(3).tolist()}"
            if ws_max_radius_m is not None and math.hypot(float(pt[0]), float(pt[1])) > float(ws_max_radius_m):
                return False, "ws_radius_breach"
        return True, ""

    def compute_step(
        self,
        q_act: np.ndarray,
        dq_act: np.ndarray,
        tau_act: np.ndarray,
        fb_gripper_deg: float,
        *,
        kp_base: np.ndarray,
        kd_base: np.ndarray,
        ws_min_m: np.ndarray | None = None,
        ws_max_m: np.ndarray | None = None,
        ws_max_radius_m: float | None = None,
        table_z_m: float = 0.0,
        table_clearance_m: float = 0.015,
        thermal_scale: float = 1.0,
        dt_s: float = 0.005,
        now_mono: float = 0.0,
    ) -> TcpPivotStepResult:
        dt = max(1e-4, min(0.05, float(dt_s)))
        q_act_arr = np.asarray(q_act, dtype=np.float64).reshape(6)
        dq_act_arr = np.asarray(dq_act, dtype=np.float64).reshape(6)
        tau_act_arr = np.asarray(tau_act, dtype=np.float64).reshape(6)

        if not self._initialized:
            self.set_anchor(
                q_act_arr,
                fb_gripper_deg=fb_gripper_deg,
                start_motion=True,
                reset_trace=True,
                now_mono=now_mono,
            )

        cfg = self.config
        off_xyz = cfg.tcp_offset_xyz_m
        desired_grip = self._desired_gripper_deg()
        preclose_waiting = False
        finished_stop = False
        guard_reason = ""
        saturated = False
        vel_scale = 1.0

        t_scale = max(0.20, min(1.0, float(thermal_scale)))
        v_lim = np.minimum(
            HARD_PIVOT_JOINT_SPEED,
            math.radians(float(cfg.max_speed_deg_s)) * _WRIST_SPEED_FACTOR,
        ) * t_scale

        lag_vec_deg = np.rad2deg(np.abs(self._q_cmd_kin - q_act_arr))
        lag_max_deg = float(np.max(lag_vec_deg))
        # Tracking-lag governor: slow down reference cleanly if real motors lag > 2.0 deg
        lag_scale = float(np.clip(1.0 - max(0.0, lag_max_deg - 2.0) / 4.0, 0.15, 1.0))

        q_next_kin = self._q_cmd_kin.copy()
        pos_err_mm = 0.0
        rot_err_deg = 0.0
        min_sv = 1.0
        rpy_target = list(self._rpy_deg)

        if self._state == "RUNNING" and self._preclose_remain_s > 0.0:
            if abs(float(fb_gripper_deg) - desired_grip) <= 2.5:
                self._preclose_remain_s = 0.0
            else:
                self._preclose_remain_s = max(0.0, self._preclose_remain_s - dt)
                preclose_waiting = True

        if not preclose_waiting:
            if self._state == "RUNNING" and cfg.pattern != "manual":
                self._speed_scale = min(1.0, self._speed_scale + dt / 0.45)
                d_env_nom = (dt / 1.20) * lag_scale
                d_phase_nom = (
                    self._speed_scale
                    * lag_scale
                    * (2.0 * math.pi * dt)
                    / max(3.5, float(cfg.period_s))
                )
                cand_env = min(1.0, self._env + d_env_nom)
                cand_phase = self._phase_rad + d_phase_nom
                env_s = 0.5 * (1.0 - math.cos(math.pi * cand_env))
                eff_env = env_s * self._amp_backoff
                rr, pp, yy = eval_pattern_rpy(
                    cfg.pattern,
                    cand_phase,
                    cfg.pitch_amp_deg,
                    cfg.yaw_amp_deg,
                    cfg.roll_amp_deg,
                    env=eff_env,
                )
                R_des = self._anchor_rot @ _rpy_local_to_rot(math.radians(rr), math.radians(pp), math.radians(yy))
                q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                    self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                )
                dq_req = (q_trial - self._q_cmd_kin) / dt
                max_v_ratio = float(np.max(np.abs(dq_req) / np.maximum(v_lim, 1e-4)))

                # Coupled scalar speed scaling with asymmetric smoothing to avoid jerky speed modulation
                if max_v_ratio > 1.0:
                    alpha_v = 0.96 / max_v_ratio
                    target_vscale = alpha_v * lag_scale
                    if target_vscale < self._vel_scale_filt:
                        self._vel_scale_filt = target_vscale
                    else:
                        self._vel_scale_filt = min(target_vscale, self._vel_scale_filt + 1.8 * dt)
                    vel_scale = self._vel_scale_filt
                    eff_alpha = min(alpha_v, vel_scale / max(lag_scale, 1e-4))
                    saturated = True
                    cand_env = min(1.0, self._env + d_env_nom * eff_alpha)
                    cand_phase = self._phase_rad + d_phase_nom * eff_alpha
                    env_s = 0.5 * (1.0 - math.cos(math.pi * cand_env))
                    eff_env = env_s * self._amp_backoff
                    rr, pp, yy = eval_pattern_rpy(
                        cfg.pattern,
                        cand_phase,
                        cfg.pitch_amp_deg,
                        cfg.yaw_amp_deg,
                        cfg.roll_amp_deg,
                        env=eff_env,
                    )
                    R_des = self._anchor_rot @ _rpy_local_to_rot(
                        math.radians(rr), math.radians(pp), math.radians(yy)
                    )
                    q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                        self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                    )
                else:
                    self._vel_scale_filt = min(lag_scale, self._vel_scale_filt + 1.8 * dt)
                    vel_scale = self._vel_scale_filt

                safe_ok, safe_reason = self._check_safety_limits(
                    q_trial,
                    p_v,
                    pos_err_mm,
                    min_sv,
                    ws_min_m=ws_min_m,
                    ws_max_m=ws_max_m,
                    ws_max_radius_m=ws_max_radius_m,
                    table_z_m=table_z_m,
                    table_clearance_m=table_clearance_m,
                )
                near_j3_limit = (
                    float(q_trial[2]) <= float(self.dyn.q_min[2]) + 0.056 and pos_err_mm > 1.2
                ) or min_sv < 0.016
                if (not safe_ok or near_j3_limit) and self._amp_backoff > 0.45:
                    # Smooth amplitude backoff so phase keeps advancing instead of stalling at vel_scale=0
                    for cand_bo in (self._amp_backoff * 0.85, self._amp_backoff * 0.65, 0.45):
                        bo_val = max(0.35, min(self._amp_backoff, float(cand_bo)))
                        rr_b, pp_b, yy_b = eval_pattern_rpy(
                            cfg.pattern,
                            cand_phase,
                            cfg.pitch_amp_deg,
                            cfg.yaw_amp_deg,
                            cfg.roll_amp_deg,
                            env=env_s * bo_val,
                        )
                        R_b = self._anchor_rot @ _rpy_local_to_rot(
                            math.radians(rr_b), math.radians(pp_b), math.radians(yy_b)
                        )
                        q_b, p_b, _, err_b, rot_b, sv_b = self._solve_ik_fast(
                            self._anchor_pos_m, R_b, self._q_cmd_kin, off_xyz
                        )
                        dq_b = (q_b - self._q_cmd_kin) / dt
                        v_ratio_b = float(np.max(np.abs(dq_b) / np.maximum(v_lim, 1e-4)))
                        ok_b, rsn_b = self._check_safety_limits(
                            q_b,
                            p_b,
                            err_b,
                            sv_b,
                            ws_min_m=ws_min_m,
                            ws_max_m=ws_max_m,
                            ws_max_radius_m=ws_max_radius_m,
                            table_z_m=table_z_m,
                            table_clearance_m=table_clearance_m,
                        )
                        if ok_b and v_ratio_b <= 1.25 and sv_b >= 0.016:
                            self._amp_backoff = max(0.35, self._amp_backoff + max(-1.5 * dt, bo_val - self._amp_backoff))
                            q_trial, p_v, pos_err_mm, rot_err_deg, min_sv = q_b, p_b, err_b, rot_b, sv_b
                            rr, pp, yy = rr_b, pp_b, yy_b
                            safe_ok, safe_reason = True, ""
                            guard_reason = f"amp_backoff={self._amp_backoff:.2f}"
                            break
                        else:
                            safe_reason = rsn_b or safe_reason
                elif safe_ok and min_sv > 0.035 and self._amp_backoff < 1.0:
                    self._amp_backoff = min(1.0, self._amp_backoff + 0.12 * dt)

                if safe_ok:
                    q_next_kin = q_trial
                    self._env = cand_env
                    self._phase_rad = cand_phase
                    rpy_target = [round(rr, 2), round(pp, 2), round(yy, 2)]
                else:
                    guard_reason = safe_reason
                    saturated = True
                    vel_scale = 0.0

            elif self._state == "PAUSED":
                if self._speed_scale > 1e-4 and cfg.pattern != "manual":
                    self._speed_scale = max(0.0, self._speed_scale - dt / 0.35)
                    d_phase_nom = (
                        self._speed_scale
                        * lag_scale
                        * (2.0 * math.pi * dt)
                        / max(3.5, float(cfg.period_s))
                    )
                    cand_phase = self._phase_rad + d_phase_nom
                    env_s = 0.5 * (1.0 - math.cos(math.pi * self._env))
                    rr, pp, yy = eval_pattern_rpy(
                        cfg.pattern,
                        cand_phase,
                        cfg.pitch_amp_deg,
                        cfg.yaw_amp_deg,
                        cfg.roll_amp_deg,
                        env=env_s,
                    )
                    R_des = self._anchor_rot @ _rpy_local_to_rot(
                        math.radians(rr), math.radians(pp), math.radians(yy)
                    )
                    q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                        self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                    )
                    dq_req = (q_trial - self._q_cmd_kin) / dt
                    max_v_ratio = float(np.max(np.abs(dq_req) / np.maximum(v_lim, 1e-4)))
                    if max_v_ratio > 1.0:
                        alpha_v = 0.96 / max_v_ratio
                        vel_scale = alpha_v * lag_scale
                        saturated = True
                        cand_phase = self._phase_rad + d_phase_nom * alpha_v
                        rr, pp, yy = eval_pattern_rpy(
                            cfg.pattern,
                            cand_phase,
                            cfg.pitch_amp_deg,
                            cfg.yaw_amp_deg,
                            cfg.roll_amp_deg,
                            env=env_s,
                        )
                        R_des = self._anchor_rot @ _rpy_local_to_rot(
                            math.radians(rr), math.radians(pp), math.radians(yy)
                        )
                        q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                            self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                        )
                    safe_ok, safe_reason = self._check_safety_limits(
                        q_trial,
                        p_v,
                        pos_err_mm,
                        min_sv,
                        ws_min_m=ws_min_m,
                        ws_max_m=ws_max_m,
                        ws_max_radius_m=ws_max_radius_m,
                        table_z_m=table_z_m,
                        table_clearance_m=table_clearance_m,
                    )
                    if safe_ok:
                        q_next_kin = q_trial
                        self._phase_rad = cand_phase
                        rpy_target = [round(rr, 2), round(pp, 2), round(yy, 2)]
                    else:
                        guard_reason = safe_reason
                        self._speed_scale = 0.0

            elif self._state == "STOPPING":
                if not self._stop_return_to_anchor:
                    finished_stop = True
                elif self._stop_progress < 1.0:
                    d_stop_nom = (dt / max(0.4, self._stop_duration_s)) * lag_scale
                    cand_stop = min(1.0, self._stop_progress + d_stop_nom)
                    s_stop = 0.5 * (1.0 - math.cos(math.pi * cand_stop))
                    rpy_k = [(1.0 - s_stop) * float(v) for v in self._stop_start_rpy]
                    R_des = self._anchor_rot @ _rpy_local_to_rot(
                        math.radians(rpy_k[0]), math.radians(rpy_k[1]), math.radians(rpy_k[2])
                    )
                    q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                        self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                    )
                    dq_req = (q_trial - self._q_cmd_kin) / dt
                    max_v_ratio = float(np.max(np.abs(dq_req) / np.maximum(v_lim, 1e-4)))
                    if max_v_ratio > 1.0:
                        alpha_v = 0.96 / max_v_ratio
                        vel_scale = alpha_v * lag_scale
                        saturated = True
                        cand_stop = min(1.0, self._stop_progress + d_stop_nom * alpha_v)
                        s_stop = 0.5 * (1.0 - math.cos(math.pi * cand_stop))
                        rpy_k = [(1.0 - s_stop) * float(v) for v in self._stop_start_rpy]
                        R_des = self._anchor_rot @ _rpy_local_to_rot(
                            math.radians(rpy_k[0]), math.radians(rpy_k[1]), math.radians(rpy_k[2])
                        )
                        q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                            self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                        )
                    self._stop_progress = cand_stop
                    q_next_kin = q_trial
                    rpy_target = [round(v, 2) for v in rpy_k]
                    if self._stop_progress >= 1.0 and float(np.max(np.abs(self._anchor_q - q_next_kin))) <= 0.12:
                        q_next_kin = self._anchor_q.copy()
                        rpy_target = [0.0, 0.0, 0.0]
                else:
                    self._stop_settle_ticks += 1
                    if lag_max_deg < 1.2 or self._stop_settle_ticks >= 40:
                        finished_stop = True

            elif cfg.pattern == "manual":
                tgt_rpy = [float(v) for v in cfg.manual_rpy_deg]
                max_diff = max(abs(tgt_rpy[i] - self._rpy_deg[i]) for i in range(3))
                if max_diff > 0.05:
                    step_deg = min(max_diff, 45.0 * dt * lag_scale)
                    alpha_m = step_deg / max(max_diff, 1e-6)
                    cand_rpy = [self._rpy_deg[i] + alpha_m * (tgt_rpy[i] - self._rpy_deg[i]) for i in range(3)]
                    R_des = self._anchor_rot @ _rpy_local_to_rot(
                        math.radians(cand_rpy[0]), math.radians(cand_rpy[1]), math.radians(cand_rpy[2])
                    )
                    q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                        self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                    )
                    dq_req = (q_trial - self._q_cmd_kin) / dt
                    max_v_ratio = float(np.max(np.abs(dq_req) / np.maximum(v_lim, 1e-4)))
                    if max_v_ratio > 1.0:
                        alpha_v = 0.96 / max_v_ratio
                        vel_scale = alpha_v * lag_scale
                        saturated = True
                        cand_rpy = [self._rpy_deg[i] + alpha_v * alpha_m * (tgt_rpy[i] - self._rpy_deg[i]) for i in range(3)]
                        R_des = self._anchor_rot @ _rpy_local_to_rot(
                            math.radians(cand_rpy[0]), math.radians(cand_rpy[1]), math.radians(cand_rpy[2])
                        )
                        q_trial, p_v, _, pos_err_mm, rot_err_deg, min_sv = self._solve_ik_fast(
                            self._anchor_pos_m, R_des, self._q_cmd_kin, off_xyz
                        )
                    safe_ok, safe_reason = self._check_safety_limits(
                        q_trial,
                        p_v,
                        pos_err_mm,
                        min_sv,
                        ws_min_m=ws_min_m,
                        ws_max_m=ws_max_m,
                        ws_max_radius_m=ws_max_radius_m,
                        table_z_m=table_z_m,
                        table_clearance_m=table_clearance_m,
                    )
                    if safe_ok:
                        q_next_kin = q_trial
                        rpy_target = [round(v, 2) for v in cand_rpy]
                    else:
                        guard_reason = safe_reason
                        saturated = True

        # Coupled acceleration slew-limiting + exact manifold projection (never breaks J_v * dq = 0)
        dq_raw = (q_next_kin - self._q_cmd_kin) / dt
        dv = dq_raw - self._dq_prev_kin
        max_dv = HARD_PIVOT_ACCEL_RAD_S2 * dt
        max_abs_dv = float(np.max(np.abs(dv)))
        if max_abs_dv > max_dv and max_abs_dv > 1e-9:
            dq_raw = self._dq_prev_kin + dv * (max_dv / max_abs_dv)
            max_v_ratio_slew = float(np.max(np.abs(dq_raw) / np.maximum(v_lim, 1e-4)))
            if max_v_ratio_slew > 1.0:
                dq_raw *= 0.98 / max_v_ratio_slew
            q_lo_step, q_hi_step = self._safe_joint_bounds(self._q_cmd_kin)
            q_slew_clipped = np.clip(self._q_cmd_kin + dq_raw * dt, q_lo_step, q_hi_step)
            q_next_kin = self._project_position_lock(q_slew_clipped, off_xyz, q_bound_ref=self._q_cmd_kin)
            dq_raw = (q_next_kin - self._q_cmd_kin) / dt

        self._q_cmd_kin = q_next_kin
        self._dq_prev_kin = dq_raw.copy()
        self._rpy_deg = rpy_target

        # Command-level FK verification
        p_cmd, _, _ = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, self._q_cmd_kin, off_xyz)
        cmd_err_m = float(np.linalg.norm(self._anchor_pos_m - p_cmd))
        cmd_err_mm = cmd_err_m * 1000.0

        # Actual TCP FK & bounded closed-loop position lock compensation (`pos_fb_gain`)
        p_act, _, J_act = virtual_tcp_fk_and_jacobian_3d(self.dyn.fk_and_jacobian, q_act_arr, off_xyz)
        e_p_act = self._anchor_pos_m - p_act
        act_err_m = float(np.linalg.norm(e_p_act))
        act_err_mm = act_err_m * 1000.0

        alpha_ep = dt / (0.045 + dt)
        self._e_p_act_filt = self._e_p_act_filt + alpha_ep * (e_p_act - self._e_p_act_filt)
        ep_norm = float(np.linalg.norm(self._e_p_act_filt))
        e_p_clamped = (
            self._e_p_act_filt * (MAX_COMP_POS_M / ep_norm)
            if ep_norm > MAX_COMP_POS_M and ep_norm > 1e-9
            else self._e_p_act_filt
        )

        if float(cfg.pos_fb_gain) > 1e-4 and lag_max_deg < 5.0 and not preclose_waiting:
            Jp_act = J_act[:3, :]
            dq_comp_tgt = Jp_act.T @ np.linalg.solve(
                Jp_act @ Jp_act.T + (0.02 * 0.02) * np.eye(3, dtype=np.float64),
                float(cfg.pos_fb_gain) * e_p_clamped,
            )
            dq_comp_tgt = np.clip(dq_comp_tgt, -MAX_COMP_JOINT_RAD, MAX_COMP_JOINT_RAD)
        else:
            dq_comp_tgt = np.zeros(6, dtype=np.float64)

        max_dcomp = MAX_COMP_SLEW_RAD_S * dt
        self._dq_comp = self._dq_comp + np.clip(dq_comp_tgt - self._dq_comp, -max_dcomp, max_dcomp)
        self._dq_comp = np.clip(self._dq_comp, -MAX_COMP_JOINT_RAD, MAX_COMP_JOINT_RAD)

        q_lo_eff = np.minimum(np.asarray(self.dyn.q_min, dtype=np.float64), q_act_arr)
        q_hi_eff = np.maximum(np.asarray(self.dyn.q_max, dtype=np.float64), q_act_arr)
        q_send = np.clip(self._q_cmd_kin + self._dq_comp, q_lo_eff, q_hi_eff)

        alpha_dq = dt / (0.010 + dt)
        self._dq_cmd_filt = self._dq_cmd_filt + alpha_dq * (dq_raw - self._dq_cmd_filt)
        dq_send = self._dq_cmd_filt * float(cfg.vel_ff_scale)

        kp_eff = np.minimum(np.asarray(kp_base, dtype=np.float64) * float(cfg.kp_scale), HARD_PIVOT_KP_MAX)
        kd_eff = np.minimum(np.asarray(kd_base, dtype=np.float64) * float(cfg.kd_scale), HARD_PIVOT_KD_MAX)

        # Rolling session accuracy stats
        self._actual_err_history.append(act_err_mm)
        self._actual_err_max_mm = max(self._actual_err_max_mm, act_err_mm)
        self._cmd_err_max_mm = max(self._cmd_err_max_mm, cmd_err_mm)
        self._sample_count += 1
        p95_mm = (
            float(np.percentile(np.fromiter(self._actual_err_history, dtype=np.float64), 95))
            if self._actual_err_history
            else act_err_mm
        )
        comp_pos_mm = (J_act[:3, :] @ self._dq_comp) * 1000.0
        phase_rate = (
            (self._speed_scale * vel_scale * 2.0 * math.pi) / max(3.5, float(cfg.period_s))
            if self._state == "RUNNING" and cfg.pattern != "manual" and not preclose_waiting
            else 0.0
        )

        tel = TcpPivotTelemetry(
            state=self._state,
            stage_label=get_pattern_stage_label(cfg.pattern, self._phase_rad),
            phase_rad=round(self._phase_rad, 4),
            vel_scale=round(vel_scale, 3),
            phase_rate_rad_s=round(phase_rate, 3),
            ramp_alpha=round(0.5 * (1.0 - math.cos(math.pi * self._env)), 3),
            preclose_waiting=preclose_waiting,
            anchor_pos_m=[round(float(x), 5) for x in self._anchor_pos_m],
            cmd_pos_m=[round(float(x), 5) for x in p_cmd],
            actual_pos_m=[round(float(x), 5) for x in p_act],
            actual_pos_err_m=[round(float(x), 6) for x in e_p_act],
            actual_pos_err_norm_m=round(act_err_m, 6),
            cmd_pos_err_norm_m=round(cmd_err_m, 6),
            rot_err_deg=round(rot_err_deg, 2),
            rpy_deg=[round(float(x), 2) for x in self._rpy_deg],
            track_err_deg=[round(float(x), 3) for x in lag_vec_deg],
            track_err_max_deg=round(lag_max_deg, 2),
            dq_cmd_rad_s=[round(float(x), 4) for x in dq_raw],
            dq_act_rad_s=[round(float(x), 4) for x in dq_act_arr],
            tau_act_nm=[round(float(x), 3) for x in tau_act_arr],
            kp_eff=[round(float(x), 2) for x in kp_eff],
            kd_eff=[round(float(x), 2) for x in kd_eff],
            pos_fb_offset_mm=[round(float(x), 2) for x in comp_pos_mm],
            min_sv=round(min_sv, 4),
            saturated=saturated,
            gripper_deg=round(desired_grip, 2),
            trace_file=self._trace_path,
            actual_err_max_mm=round(self._actual_err_max_mm, 2),
            actual_err_p95_mm=round(p95_mm, 2),
            cmd_err_max_mm=round(self._cmd_err_max_mm, 2),
            sample_count=self._sample_count,
        )
        self.last_telemetry = tel

        # 50 Hz CSV trace write (every 4th tick @ 200 Hz)
        if self._trace_writer is not None:
            self._trace_tick += 1
            if (self._trace_tick % 4) == 1:
                t_rel = (now_mono - self._session_t0_mono) if (now_mono > 0.0 and self._session_t0_mono > 0.0) else (self._trace_tick * dt)
                self._write_trace_row(
                    t_rel=t_rel,
                    tel=tel,
                    q_act=q_act_arr,
                    q_cmd=self._q_cmd_kin,
                    dq_act=dq_act_arr,
                    dq_cmd=dq_raw,
                    tau_act=tau_act_arr,
                )

        return TcpPivotStepResult(
            q_send=q_send,
            dq_send=dq_send,
            kp=kp_eff,
            kd=kd_eff,
            gripper_cmd_deg=desired_grip,
            q_cmd_kin=self._q_cmd_kin.copy(),
            telemetry=tel,
            finished_stop=finished_stop,
            guard_reason=guard_reason,
        )

    def _write_trace_row(
        self,
        *,
        t_rel: float,
        tel: TcpPivotTelemetry,
        q_act: np.ndarray,
        q_cmd: np.ndarray,
        dq_act: np.ndarray,
        dq_cmd: np.ndarray,
        tau_act: np.ndarray,
    ) -> None:
        if self._trace_writer is None:
            return
        try:
            cfg = self.config
            e_xyz = tel.actual_pos_err_m
            self._trace_writer.writerow(
                [
                    datetime.now().isoformat(timespec="milliseconds"),
                    f"{t_rel:.3f}",
                    tel.state,
                    tel.stage_label,
                    f"{tel.phase_rad:.4f}",
                    f"{tel.vel_scale:.3f}",
                    f"{tel.rpy_deg[0]:.2f}",
                    f"{tel.rpy_deg[1]:.2f}",
                    f"{tel.rpy_deg[2]:.2f}",
                    f"{tel.anchor_pos_m[0]:.5f}",
                    f"{tel.anchor_pos_m[1]:.5f}",
                    f"{tel.anchor_pos_m[2]:.5f}",
                    f"{tel.cmd_pos_m[0]:.5f}",
                    f"{tel.cmd_pos_m[1]:.5f}",
                    f"{tel.cmd_pos_m[2]:.5f}",
                    f"{tel.actual_pos_m[0]:.5f}",
                    f"{tel.actual_pos_m[1]:.5f}",
                    f"{tel.actual_pos_m[2]:.5f}",
                    f"{e_xyz[0] * 1000.0:.2f}",
                    f"{e_xyz[1] * 1000.0:.2f}",
                    f"{e_xyz[2] * 1000.0:.2f}",
                    f"{tel.actual_pos_err_norm_m * 1000.0:.2f}",
                    f"{tel.cmd_pos_err_norm_m * 1000.0:.2f}",
                    f"{tel.rot_err_deg:.2f}",
                    f"{tel.track_err_max_deg:.2f}",
                    *[f"{float(v):.5f}" for v in q_act],
                    *[f"{float(v):.5f}" for v in q_cmd],
                    f"{float(np.max(np.abs(dq_cmd))):.4f}",
                    f"{float(np.max(np.abs(dq_act))):.4f}",
                    f"{float(np.max(np.abs(tau_act))):.3f}",
                    f"{tel.gripper_deg:.2f}",
                    f"{cfg.kp_scale:.2f}",
                    f"{cfg.pos_fb_gain:.2f}",
                    f"{cfg.tcp_offset_xyz_m[0] * 1000.0:.2f}",
                    f"{cfg.tcp_offset_xyz_m[1] * 1000.0:.2f}",
                    f"{cfg.tcp_offset_xyz_m[2] * 1000.0:.2f}",
                    int(tel.saturated),
                ]
            )
            self._trace_rows_since_flush += 1
            if self._trace_rows_since_flush >= 50 and self._trace_fp is not None:
                self._trace_fp.flush()
                self._trace_rows_since_flush = 0
        except Exception:
            pass
