"""PolicyIK-style TCP Fixed-Point Multi-Pose Solver, Orbit Planner & Plugin (`teleop.tcp_pivot_orbit`).

Keeps the physical or virtual tool-tip (TCP) anchored at a fixed 3D spatial point while
continuously varying Roll / Pitch / Yaw orientations around the TCP with singularity-robust
position-priority damped least squares, C2 smooth envelopes, workspace/limit guards, and
optional L0 identified dynamics feedforward (`traj_dyn_ff_enable`).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    HardwareProfile,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
    log_hub_event,
    resolve_asset_path,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

try:
    import pinocchio as _pin  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional fallback when Pinocchio is absent
    _pin = None

TcpPivotPattern = Literal[
    "manual",
    "multi_pose_medley",
    "spiral_cone",
    "sway_twist",
    "clover_star",
    "hemisphere_wander",
    "cone_roll",
    "cone_sweep",
    "figure8",
    "axis_demo",
]
VALID_TCP_PIVOT_PATTERNS: tuple[str, ...] = (
    "manual",
    "multi_pose_medley",
    "spiral_cone",
    "sway_twist",
    "clover_star",
    "hemisphere_wander",
    "cone_roll",
    "cone_sweep",
    "figure8",
    "axis_demo",
)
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
FKFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def get_pattern_stage_label(pattern: str, phase_rad: float = 0.0) -> str:
    """Return localized human-readable label for a TCP pivot pattern (or current medley stage)."""
    pat = str(pattern).strip().lower()
    if pat == "multi_pose_medley":
        idx = int(math.floor(max(0.0, float(phase_rad)) / (2.0 * math.pi))) % len(TCP_PIVOT_MEDLEY_STAGES)
        return TCP_PIVOT_STAGE_LABELS[TCP_PIVOT_MEDLEY_STAGES[idx]]
    return TCP_PIVOT_STAGE_LABELS.get(pat, pat)

_PIVOT_DYN_CACHE_LOCK = threading.RLock()
_PIVOT_DYN_CACHE: dict[tuple[Any, ...], Any] = {}


@dataclass(frozen=True)
class TcpPivotIKResult:
    q_sol: np.ndarray
    tcp_pos_m: np.ndarray
    rot_mat: np.ndarray
    pos_err_mm: float
    rot_err_deg: float
    min_singular_value: float
    hit_joint_limit: bool


@dataclass(frozen=True)
class TcpPivotPlanResult:
    ok: bool
    pattern: TcpPivotPattern
    anchor_xyz: list[float]
    tcp_offset_m: float
    applied_scale: float
    q_traj: list[list[float]]
    tcp_traj: list[list[float]]
    rpy_traj_deg: list[list[float]]
    max_pos_err_mm: float
    mean_pos_err_mm: float
    max_rot_err_deg: float
    max_joint_jump_rad: float
    error: str = ""
    lead_count: int = 0


def _get_cached_dynamics(profile: HardwareProfile) -> Any:
    """Return cached PinocchioDynamicsModel for the profile's primary robot, or None."""
    robot = profile.primary_robot()
    if not robot.assets.urdf:
        return None
    try:
        from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

        urdf_path: Path = resolve_asset_path(robot.assets.urdf)
        mtime = urdf_path.stat().st_mtime if urdf_path.is_file() else 0.0
        key = (
            str(urdf_path),
            mtime,
            robot.assets.tcp_frame or "gripper_end",
            tuple(float(v) for v in robot.joint_offset_rad),
            float(robot.mit_v15.gravity_payload_mass_kg),
            tuple(float(v) for v in robot.mit_v15.gravity_payload_com_link6_m),
        )
        with _PIVOT_DYN_CACHE_LOCK:
            dyn = _PIVOT_DYN_CACHE.get(key)
            if dyn is None:
                dyn = PinocchioDynamicsModel(
                    urdf_path,
                    tcp_frame=robot.assets.tcp_frame or "gripper_end",
                    joint_offset_rad=list(robot.joint_offset_rad),
                    extra_payload_mass_kg=float(robot.mit_v15.gravity_payload_mass_kg),
                    extra_payload_com_link6_m=list(robot.mit_v15.gravity_payload_com_link6_m),
                )
                if len(_PIVOT_DYN_CACHE) > 8:
                    _PIVOT_DYN_CACHE.clear()
                _PIVOT_DYN_CACHE[key] = dyn
            return dyn
    except Exception:
        return None


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def _rpy_local_to_rot(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Local tool attitude matrix R_z(yaw) @ R_y(pitch) @ R_x(roll) for gripper_end (+X tool axis)."""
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
        # Robust extraction near pi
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


def virtual_tcp_fk_and_jacobian(
    fk_fn: FKFn,
    q: np.ndarray,
    tcp_offset_m: float | Sequence[float] = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute virtual TCP position, orientation, and 6x6 world-aligned Jacobian at scalar +X or 3D XYZ offset."""
    p_tcp, R_tcp, J = fk_fn(np.asarray(q, dtype=np.float64))
    if isinstance(tcp_offset_m, (Sequence, np.ndarray)) and not isinstance(tcp_offset_m, (str, bytes)):
        off_vec = np.asarray(tcp_offset_m, dtype=np.float64).reshape(3)
    else:
        off_vec = np.array([float(tcp_offset_m), 0.0, 0.0], dtype=np.float64)
    if float(np.linalg.norm(off_vec)) <= 1e-9:
        return p_tcp.copy(), R_tcp.copy(), J.copy()
    r_world = R_tcp @ off_vec
    p_v = p_tcp + r_world
    J_v = J.copy()
    J_v[:3, :] = J[:3, :] - _skew(r_world) @ J[3:, :]
    return p_v, R_tcp.copy(), J_v


class TcpPivotIKSolver:
    """Position-priority singularity-robust continuous DLS solver for TCP fixed-point pivoting."""

    def __init__(
        self,
        fk_fn: FKFn,
        q_min: Sequence[float],
        q_max: Sequence[float],
        *,
        joint_margin_rad: float = 0.025,
    ) -> None:
        self.fk_fn = fk_fn
        q_lo = np.asarray(q_min, dtype=np.float64).reshape(6)
        q_hi = np.asarray(q_max, dtype=np.float64).reshape(6)
        margin = max(0.0, float(joint_margin_rad))
        lo_margin = np.maximum(margin, np.array([0.04, 0.055, 0.055, 0.04, 0.04, 0.04], dtype=np.float64))
        hi_margin = np.maximum(margin, np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04], dtype=np.float64))
        span_safe = np.maximum(0.0, (q_hi - q_lo) * 0.25)
        self.q_min_hard = q_lo
        self.q_max_hard = q_hi
        self.q_min_safe = q_lo + np.minimum(lo_margin, span_safe)
        self.q_max_safe = q_hi - np.minimum(hi_margin, span_safe)

    def solve(
        self,
        p_anchor: Sequence[float],
        R_des: np.ndarray,
        q_seed: Sequence[float],
        *,
        tcp_offset_m: float | Sequence[float] = 0.0,
        pos_weight: float = 12.0,
        rot_weight: float = 1.0,
        max_iters: int = 32,
        pos_tol_m: float = 0.0005,
        rot_tol_rad: float = 0.005,
        step_limit_rad: float = 0.18,
    ) -> TcpPivotIKResult:
        p_tgt = np.asarray(p_anchor, dtype=np.float64).reshape(3)
        R_tgt = np.asarray(R_des, dtype=np.float64).reshape(3, 3)
        q0 = np.asarray(q_seed, dtype=np.float64).reshape(6)
        q_lo = np.maximum(self.q_min_hard, np.minimum(self.q_min_safe, q0))
        q_hi = np.minimum(self.q_max_hard, np.maximum(self.q_max_safe, q0))
        q = np.clip(q0, q_lo, q_hi)

        min_sv = 1.0
        eye6 = np.eye(6, dtype=np.float64)
        for _ in range(max(1, int(max_iters))):
            p_v, R_cur, J_v = virtual_tcp_fk_and_jacobian(self.fk_fn, q, tcp_offset_m)
            e_p = p_tgt - p_v
            e_r = rot_error_world(R_tgt, R_cur)
            pos_err = float(np.linalg.norm(e_p))
            rot_err = float(np.linalg.norm(e_r))
            if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                break

            Jw = np.vstack([float(pos_weight) * J_v[:3, :], float(rot_weight) * J_v[3:, :]])
            ew = np.concatenate([float(pos_weight) * e_p, float(rot_weight) * e_r])
            sv = np.linalg.svd(Jw, compute_uv=False)
            min_sv = float(sv[-1]) if sv.size else 0.0
            lam = 0.015 + (0.08 * max(0.0, 0.06 - min_sv) / 0.06)
            reg = (lam * lam) * eye6
            H = Jw.T @ Jw + reg + 1e-3 * eye6
            rhs = Jw.T @ ew + 1e-3 * (q0 - q)
            dq = np.linalg.solve(H, rhs)

            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > step_limit_rad:
                dq *= step_limit_rad / dq_norm
            q = np.clip(q + dq, q_lo, q_hi)

        # Strict TCP lock refinement: yield attitude if needed so TCP position never drifts
        p_v, _, _ = virtual_tcp_fk_and_jacobian(self.fk_fn, q, tcp_offset_m)
        if float(np.linalg.norm(p_tgt - p_v)) > 0.0008:
            eye3 = np.eye(3, dtype=np.float64)
            lam_p = 0.01
            for _ in range(6):
                p_v, _, J_v = virtual_tcp_fk_and_jacobian(self.fk_fn, q, tcp_offset_m)
                e_p = p_tgt - p_v
                if float(np.linalg.norm(e_p)) <= 0.0003:
                    break
                Jp = J_v[:3, :]
                dq_p = Jp.T @ np.linalg.solve(Jp @ Jp.T + (lam_p * lam_p) * eye3, e_p)
                dq_p_norm = float(np.linalg.norm(dq_p))
                if dq_p_norm > step_limit_rad:
                    dq_p *= step_limit_rad / dq_p_norm
                q = np.clip(q + dq_p, q_lo, q_hi)

        p_final, R_final, J_final = virtual_tcp_fk_and_jacobian(self.fk_fn, q, tcp_offset_m)
        pos_err_mm = float(np.linalg.norm(p_tgt - p_final) * 1000.0)
        rot_err_deg = float(math.degrees(np.linalg.norm(rot_error_world(R_tgt, R_final))))
        sv_final = np.linalg.svd(J_final, compute_uv=False)
        min_sv_final = float(sv_final[-1]) if sv_final.size else 0.0
        hit_limit = bool(np.any(q <= q_lo + 1e-4) or np.any(q >= q_hi - 1e-4))
        return TcpPivotIKResult(
            q_sol=q,
            tcp_pos_m=p_final,
            rot_mat=R_final,
            pos_err_mm=round(pos_err_mm, 3),
            rot_err_deg=round(rot_err_deg, 3),
            min_singular_value=round(min_sv_final, 5),
            hit_joint_limit=hit_limit,
        )


def _finite_envelope(u: float, ramp_frac: float = 0.14) -> float:
    """C2 cosine smoothstep fade-in and fade-out envelope on u in [0, 1]."""
    u_clamped = max(0.0, min(1.0, float(u)))
    rf = max(1e-4, min(0.49, float(ramp_frac)))
    if u_clamped < rf:
        s = u_clamped / rf
        return 0.5 * (1.0 - math.cos(math.pi * s))
    if u_clamped > 1.0 - rf:
        s = (1.0 - u_clamped) / rf
        return 0.5 * (1.0 - math.cos(math.pi * s))
    return 1.0


def eval_pattern_rpy(
    pattern: TcpPivotPattern | str,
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
    # Fallback to cone_roll for unrecognized pattern strings
    pitch = env * float(pitch_amp_deg) * math.sin(phase_rad)
    yaw = env * float(yaw_amp_deg) * math.cos(phase_rad)
    roll = env * float(roll_amp_deg) * math.sin(0.5 * phase_rad + math.pi / 4.0)
    return roll, pitch, yaw


def _make_fallback_fk() -> tuple[FKFn, np.ndarray, np.ndarray]:
    """Analytic 6-DoF kinematic fallback when URDF/Pinocchio is unavailable."""
    q_min = np.array([-2.78, 0.0, 0.0, -1.55, -1.55, -3.12], dtype=np.float64)
    q_max = np.array([2.78, 3.12, 3.12, 1.55, 1.55, 3.12], dtype=np.float64)

    def _fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        r = 0.24 * math.cos(q_arr[1]) + 0.20 * math.cos(q_arr[1] - q_arr[2]) + 0.12
        x = r * math.cos(q_arr[0])
        y = r * math.sin(q_arr[0])
        z = 0.22 + 0.24 * math.sin(q_arr[1]) + 0.20 * math.sin(q_arr[1] - q_arr[2])
        R = _rpy_local_to_rot(q_arr[5], q_arr[3], q_arr[0] + q_arr[4])
        J = np.zeros((6, 6), dtype=np.float64)
        J[0, 0], J[1, 0] = -y, x
        J[0, 1] = -0.24 * math.sin(q_arr[1]) * math.cos(q_arr[0])
        J[1, 1] = -0.24 * math.sin(q_arr[1]) * math.sin(q_arr[0])
        J[2, 1] = 0.24 * math.cos(q_arr[1])
        J[0, 2] = 0.20 * math.sin(q_arr[1] - q_arr[2]) * math.cos(q_arr[0])
        J[1, 2] = 0.20 * math.sin(q_arr[1] - q_arr[2]) * math.sin(q_arr[0])
        J[2, 2] = -0.20 * math.cos(q_arr[1] - q_arr[2])
        J[3:, 3:] = np.eye(3, dtype=np.float64)
        return np.array([x, y, z], dtype=np.float64), R, J

    return _fk, q_min, q_max


def plan_tcp_pivot_orbit(
    profile: HardwareProfile,
    q_start: Sequence[float],
    *,
    pattern: TcpPivotPattern = "multi_pose_medley",
    pitch_amp_deg: float = 24.0,
    yaw_amp_deg: float = 24.0,
    roll_amp_deg: float = 50.0,
    tcp_offset_m: float | Sequence[float] = 0.0,
    cycles: int = 1,
    steps_per_cycle: int = 60,
    anchor_pos_m: Sequence[float] | None = None,
    auto_scale_amplitude: bool = True,
    max_pos_err_tol_mm: float = 3.0,
    max_joint_jump_rad: float = 0.30,
) -> TcpPivotPlanResult:
    """Plan and pre-flight validate a continuous fixed-TCP multi-pose trajectory."""
    robot = profile.primary_robot()
    dyn = _get_cached_dynamics(profile)
    if dyn is not None:
        fk_fn: FKFn = dyn.fk_and_jacobian
        q_min = dyn.q_min.copy()
        q_max = dyn.q_max.copy()
    else:
        fk_fn, q_min, q_max = _make_fallback_fk()

    solver = TcpPivotIKSolver(
        fk_fn,
        q_min,
        q_max,
        joint_margin_rad=float(robot.safety_shield.ik_limit_margin_rad),
    )

    q0 = np.asarray(q_start, dtype=np.float64).reshape(6)
    if isinstance(tcp_offset_m, (Sequence, np.ndarray)) and not isinstance(tcp_offset_m, (str, bytes)):
        off_arr = np.asarray(tcp_offset_m, dtype=np.float64).reshape(3)
        tcp_off: float | tuple[float, float, float] = (
            float(np.clip(off_arr[0], -0.03, 0.15)),
            float(np.clip(off_arr[1], -0.04, 0.04)),
            float(np.clip(off_arr[2], -0.04, 0.04)),
        )
        tcp_off_scalar = float(tcp_off[0])
    else:
        tcp_off = float(np.clip(tcp_offset_m, -0.03, 0.15))
        tcp_off_scalar = float(tcp_off)
    p_start_v, R_start, _ = virtual_tcp_fk_and_jacobian(fk_fn, q0, tcp_off)

    ws_min = np.asarray(robot.safety_shield.workspace_min_m, dtype=np.float64)
    ws_max = np.asarray(robot.safety_shield.workspace_max_m, dtype=np.float64)
    max_r = float(robot.safety_shield.workspace_max_radius_m)
    z_floor = max(
        float(ws_min[2]),
        float(robot.safety_shield.table_z_m) + float(robot.safety_shield.table_clearance_m),
    )

    def _check_ws(q_cand: np.ndarray, p_virt: np.ndarray) -> str | None:
        p_raw, _, _ = fk_fn(q_cand)
        r_xy = math.hypot(float(p_raw[0]), float(p_raw[1]))
        if (
            float(p_raw[0]) < float(ws_min[0])
            or float(p_raw[0]) > float(ws_max[0])
            or float(p_raw[1]) < float(ws_min[1])
            or float(p_raw[1]) > float(ws_max[1])
            or float(p_raw[2]) < z_floor
            or float(p_raw[2]) > float(ws_max[2])
            or r_xy > max_r
        ):
            return f"workspace_violation(p_tcp={np.round(p_raw, 4).tolist()})"
        v_r_xy = math.hypot(float(p_virt[0]), float(p_virt[1]))
        if (
            float(p_virt[0]) < float(ws_min[0])
            or float(p_virt[0]) > float(ws_max[0])
            or float(p_virt[1]) < float(ws_min[1])
            or float(p_virt[1]) > float(ws_max[1])
            or v_r_xy > max_r
        ):
            return f"virtual_tcp_workspace_violation(p_virt={np.round(p_virt, 4).tolist()})"
        if float(p_virt[2]) < z_floor:
            return f"virtual_tcp_below_table(z={float(p_virt[2]):.4f})"
        return None

    # Optional short lead-in if an explicit anchor_pos_m is supplied
    lead_q: list[list[float]] = []
    lead_tcp: list[list[float]] = []
    lead_rpy: list[list[float]] = []
    q_anchor_start = q0.copy()
    p_anchor = p_start_v.copy()
    if anchor_pos_m is not None:
        p_req = np.asarray(anchor_pos_m, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(p_req - p_start_v)) > 0.002:
            p_anchor = p_req
            lead_steps = 12
            q_cur = q0.copy()
            for k in range(1, lead_steps + 1):
                u = k / float(lead_steps)
                s = u * u * (3.0 - 2.0 * u)
                p_k = (1.0 - s) * p_start_v + s * p_anchor
                ik_k = solver.solve(p_k, R_start, q_cur, tcp_offset_m=tcp_off)
                jump = float(np.max(np.abs(ik_k.q_sol - q_cur)))
                ws_err = _check_ws(ik_k.q_sol, ik_k.tcp_pos_m)
                if ik_k.pos_err_mm > max_pos_err_tol_mm or jump > max_joint_jump_rad or ws_err is not None:
                    return TcpPivotPlanResult(
                        ok=False,
                        pattern=pattern,
                        anchor_xyz=[round(float(v), 5) for v in p_anchor],
                        tcp_offset_m=round(tcp_off_scalar, 4),
                        applied_scale=0.0,
                        q_traj=[],
                        tcp_traj=[],
                        rpy_traj_deg=[],
                        max_pos_err_mm=ik_k.pos_err_mm,
                        mean_pos_err_mm=ik_k.pos_err_mm,
                        max_rot_err_deg=ik_k.rot_err_deg,
                        max_joint_jump_rad=round(jump, 4),
                        error=ws_err or f"anchor_lead_in_failed(err_mm={ik_k.pos_err_mm:.2f})",
                    )
                q_cur = ik_k.q_sol
                lead_q.append([round(float(v), 5) for v in q_cur])
                lead_tcp.append([round(float(v), 5) for v in ik_k.tcp_pos_m])
                lead_rpy.append([0.0, 0.0, 0.0])
            q_anchor_start = q_cur.copy()

    n_cycles = max(1, min(5, int(cycles)))
    n_per_cyc = max(24, min(180, int(steps_per_cycle)))
    if str(pattern).strip().lower() == "multi_pose_medley":
        n_stages = len(TCP_PIVOT_MEDLEY_STAGES)
        phase_span = 2.0 * math.pi * n_stages * n_cycles
        total_knots = max(n_cycles * n_per_cyc, n_cycles * n_stages * max(40, n_per_cyc))
    else:
        phase_span = 2.0 * math.pi * n_cycles
        total_knots = n_cycles * n_per_cyc

    scales = [1.0, 0.85, 0.70, 0.55, 0.40, 0.25] if auto_scale_amplitude else [1.0]
    last_err = ""
    best_fail_metrics = (0.0, 0.0, 0.0)

    for scale in scales:
        q_cur = q_anchor_start.copy()
        q_traj: list[list[float]] = list(lead_q)
        tcp_traj: list[list[float]] = list(lead_tcp)
        rpy_traj: list[list[float]] = list(lead_rpy)
        pos_errs: list[float] = []
        rot_errs: list[float] = []
        max_jump = 0.0
        failed_reason = ""

        for k in range(total_knots + 1):
            u = k / float(total_knots)
            phase = phase_span * u
            env = _finite_envelope(u)
            roll_deg, pitch_deg, yaw_deg = eval_pattern_rpy(
                pattern,
                phase,
                float(pitch_amp_deg) * scale,
                float(yaw_amp_deg) * scale,
                float(roll_amp_deg) * scale,
                env=env,
            )
            R_local = _rpy_local_to_rot(
                math.radians(roll_deg),
                math.radians(pitch_deg),
                math.radians(yaw_deg),
            )
            R_des = R_start @ R_local
            ik = solver.solve(p_anchor, R_des, q_cur, tcp_offset_m=tcp_off)
            jump = float(np.max(np.abs(ik.q_sol - q_cur)))
            max_jump = max(max_jump, jump)
            pos_errs.append(ik.pos_err_mm)
            rot_errs.append(ik.rot_err_deg)

            ws_err = _check_ws(ik.q_sol, ik.tcp_pos_m)
            if ws_err is not None:
                failed_reason = ws_err
                break
            if ik.pos_err_mm > float(max_pos_err_tol_mm):
                failed_reason = f"tcp_drift_exceeded({ik.pos_err_mm:.2f}mm > {max_pos_err_tol_mm:.2f}mm)"
                break
            if jump > float(max_joint_jump_rad):
                failed_reason = f"joint_jump_exceeded({jump:.3f}rad > {max_joint_jump_rad:.3f}rad)"
                break

            q_cur = ik.q_sol
            q_traj.append([round(float(v), 5) for v in q_cur])
            tcp_traj.append([round(float(v), 5) for v in ik.tcp_pos_m])
            rpy_traj.append([round(roll_deg, 2), round(pitch_deg, 2), round(yaw_deg, 2)])

        if not failed_reason:
            # The last knot (env=0, rpy=0) targets the exact anchor start pose: snap to its known exact
            # joint solution so the orbit returns precisely to where it started (no residual IK drift).
            if len(q_traj) >= 2:
                q_prev_knot = np.asarray(q_traj[-2], dtype=np.float64)
                if float(np.max(np.abs(q_anchor_start - q_prev_knot))) <= float(max_joint_jump_rad):
                    p_end, _, _ = virtual_tcp_fk_and_jacobian(fk_fn, q_anchor_start, tcp_off)
                    q_traj[-1] = [round(float(v), 5) for v in q_anchor_start]
                    tcp_traj[-1] = [round(float(v), 5) for v in p_end]
            max_pos = max(pos_errs) if pos_errs else 0.0
            mean_pos = float(np.mean(pos_errs)) if pos_errs else 0.0
            max_rot = max(rot_errs) if rot_errs else 0.0
            return TcpPivotPlanResult(
                ok=True,
                pattern=pattern,
                anchor_xyz=[round(float(v), 5) for v in p_anchor],
                tcp_offset_m=round(tcp_off_scalar, 4),
                applied_scale=scale,
                q_traj=q_traj,
                tcp_traj=tcp_traj,
                rpy_traj_deg=rpy_traj,
                max_pos_err_mm=round(max_pos, 3),
                mean_pos_err_mm=round(mean_pos, 3),
                max_rot_err_deg=round(max_rot, 3),
                max_joint_jump_rad=round(max_jump, 4),
                error="",
                lead_count=len(lead_q),
            )

        last_err = failed_reason
        best_fail_metrics = (
            max(pos_errs) if pos_errs else 0.0,
            max(rot_errs) if rot_errs else 0.0,
            max_jump,
        )

    return TcpPivotPlanResult(
        ok=False,
        pattern=pattern,
        anchor_xyz=[round(float(v), 5) for v in p_anchor],
        tcp_offset_m=round(tcp_off_scalar, 4),
        applied_scale=0.0,
        q_traj=[],
        tcp_traj=[],
        rpy_traj_deg=[],
        max_pos_err_mm=round(best_fail_metrics[0], 3),
        mean_pos_err_mm=round(best_fail_metrics[0], 3),
        max_rot_err_deg=round(best_fail_metrics[1], 3),
        max_joint_jump_rad=round(best_fail_metrics[2], 4),
        error=last_err or "tcp_pivot_plan_failed",
    )


def teleop_tcp_pivot_orbit(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Execute or dry-run preview a fixed-TCP multi-pose orientation orbit (`teleop.tcp_pivot_orbit`)."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_start = np.asarray(st.q_act_rad, dtype=np.float64)

    raw_pat = str(params.get("pattern", "multi_pose_medley")).strip().lower()
    if raw_pat not in VALID_TCP_PIVOT_PATTERNS or raw_pat == "manual":
        raw_pat = "multi_pose_medley"
    pattern: TcpPivotPattern = raw_pat  # type: ignore[assignment]

    pitch_amp = float(np.clip(params.get("pitch_amp_deg", 22.0), 0.0, 42.0))
    yaw_amp = float(np.clip(params.get("yaw_amp_deg", 22.0), 0.0, 42.0))
    roll_amp = float(np.clip(params.get("roll_amp_deg", 45.0), 0.0, 95.0))
    raw_offset_xyz = params.get("tcp_offset_xyz_m")
    offset_preset = str(params.get("offset_preset", "soft_fingertip")).strip().lower()
    if isinstance(raw_offset_xyz, (list, tuple)) and len(raw_offset_xyz) == 3:
        tcp_offset_xyz = (
            float(np.clip(raw_offset_xyz[0], -0.03, 0.15)),
            float(np.clip(raw_offset_xyz[1], -0.04, 0.04)),
            float(np.clip(raw_offset_xyz[2], -0.04, 0.04)),
        )
    elif params.get("tcp_offset_m") is not None:
        tcp_offset_xyz = (float(np.clip(params.get("tcp_offset_m", 0.0), -0.03, 0.15)), 0.0, 0.0)
        offset_preset = "soft_fingertip" if abs(tcp_offset_xyz[0] - 0.0286) < 1e-4 else ("grasp_center" if abs(tcp_offset_xyz[0]) < 1e-4 else "custom")
    elif offset_preset == "grasp_center":
        tcp_offset_xyz = (0.0, 0.0, 0.0)
    elif offset_preset == "extended_tool":
        tcp_offset_xyz = (0.080, 0.0, 0.0)
    else:
        offset_preset = "soft_fingertip"
        tcp_offset_xyz = (0.0286, 0.0, 0.0)
    tcp_offset_m = float(tcp_offset_xyz[0])
    cycles = max(1, min(5, int(params.get("cycles", 1))))
    period_s = float(np.clip(params.get("period_s", 9.0), 3.5, 24.0))
    speed_cap = float(np.clip(params.get("max_speed_rad_s", 0.61), 0.10, 1.31))
    max_speed_deg_s = float(np.clip(params.get("max_speed_deg_s", math.degrees(speed_cap)), 8.0, 75.0))
    preset = str(params.get("preset", "standard")).strip().lower() or "standard"
    cbf_enabled = bool(params.get("cbf_enabled", False))
    auto_scale = bool(params.get("auto_scale_amplitude", True))
    continuous = bool(params.get("continuous", True))
    close_gripper = bool(params.get("close_gripper", True))
    anchor_raw = params.get("anchor_pos_m")
    anchor_pos_m = (
        [float(x) for x in anchor_raw[:3]]
        if isinstance(anchor_raw, (list, tuple)) and len(anchor_raw) == 3
        else None
    )

    robot = ctx.profile.primary_robot()
    ee = robot.end_effector
    grip_lo = min(float(ee.closed_deg), float(ee.open_deg))
    grip_hi = max(float(ee.closed_deg), float(ee.open_deg))
    if params.get("gripper_deg") is not None:
        target_grip_deg = float(np.clip(float(params["gripper_deg"]), grip_lo, grip_hi))
    elif close_gripper:
        target_grip_deg = float(ee.closed_deg)
    else:
        target_grip_deg = float(st.gripper_deg)

    dt_s = 0.02
    steps_per_cycle = max(30, min(120, int(round(period_s / dt_s * 0.25))))
    plan = plan_tcp_pivot_orbit(
        ctx.profile,
        q_start,
        pattern=pattern,
        pitch_amp_deg=pitch_amp,
        yaw_amp_deg=yaw_amp,
        roll_amp_deg=roll_amp,
        tcp_offset_m=tcp_offset_xyz,
        cycles=cycles,
        steps_per_cycle=steps_per_cycle,
        anchor_pos_m=anchor_pos_m,
        auto_scale_amplitude=auto_scale,
    )
    if not plan.ok:
        return PluginResult(
            ok=False,
            summary=f"TCP 定点多姿态规划失败（{plan.error}，最大偏移 {plan.max_pos_err_mm:.2f} mm）",
            data={
                "pattern": pattern,
                "anchor_xyz": plan.anchor_xyz,
                "max_pos_err_mm": plan.max_pos_err_mm,
                "max_rot_err_deg": plan.max_rot_err_deg,
                "error": plan.error,
            },
            error=plan.error,
        )

    dyn_ff_active = bool(robot.mit_v15.traj_dyn_ff_enable or robot.mit_v15.dynamics_identified_enable)
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN

    if dry_run:
        ctx.belief.set_shadow_trajectory(plan.q_traj, plan.tcp_traj)
        return PluginResult(
            ok=True,
            summary=(
                f"TCP 定点多姿态影子预演已生成（模式={get_pattern_stage_label(pattern)}，锚点={plan.anchor_xyz}，"
                f"夹爪={target_grip_deg:.1f}°，最大 TCP 漂移 {plan.max_pos_err_mm:.2f} mm，缩放={plan.applied_scale:.2f}，"
                f"参数辨识前馈={'启用' if dyn_ff_active else '未启用'}）"
            ),
            data={
                "pattern": pattern,
                "anchor_xyz": plan.anchor_xyz,
                "applied_scale": plan.applied_scale,
                "max_pos_err_mm": plan.max_pos_err_mm,
                "max_rot_err_deg": plan.max_rot_err_deg,
                "waypoints": len(plan.q_traj),
                "dyn_ff_active": dyn_ff_active,
                "dry_run": True,
                "continuous": continuous,
                "gripper_deg": round(target_grip_deg, 2),
            },
            shadow_trajectory=plan.q_traj,
            shadow_tcp_path=plan.tcp_traj,
        )

    if continuous:
        from .twin_teleop_v15 import get_active_twin_v15_service

        if anchor_pos_m is not None and plan.lead_count > 0:
            lead_res = ctx.bridge.stream_joint_trajectory(
                plan.q_traj[: plan.lead_count],
                gripper_deg=target_grip_deg,
                holder="teleop_tcp_pivot_lead",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=speed_cap,
                cbf_enabled=cbf_enabled,
                dt_s=dt_s,
                dry_run=False,
                cancel_event=ctx.cancel_event,
                send_vel_ff=True,
            )
            if not bool(lead_res.get("ok", False)):
                err_l = str(lead_res.get("error", "lead_in_failed"))
                return PluginResult(
                    ok=False,
                    summary=f"TCP 定点锚点过渡失败: {err_l}",
                    data=lead_res,
                    error=err_l,
                )

        twin_svc = get_active_twin_v15_service()
        if twin_svc is not None and getattr(twin_svc, "is_active", False):
            try:
                twin_svc.close()
            except Exception:
                pass

        l0_cfg: dict[str, Any] = {
            "preset": preset,
            "pattern": pattern,
            "offset_preset": offset_preset,
            "tcp_offset_xyz_m": list(tcp_offset_xyz),
            "pitch_amp_deg": round(pitch_amp * plan.applied_scale, 2),
            "yaw_amp_deg": round(yaw_amp * plan.applied_scale, 2),
            "roll_amp_deg": round(roll_amp * plan.applied_scale, 2),
            "period_s": period_s,
            "max_speed_deg_s": round(max_speed_deg_s, 1),
            "close_gripper": close_gripper,
            "gripper_deg": round(target_grip_deg, 2),
        }
        for k in ("kp_scale", "kd_scale", "pos_fb_gain", "vel_ff_scale", "dyn_ff_enable", "dyn_ff_scale", "record_csv_trace"):
            if k in params and params[k] is not None:
                l0_cfg[k] = params[k]

        try:
            res = ctx.bridge.set_tcp_pivot(True, config=l0_cfg, holder="teleop_tcp_pivot")
        except Exception as exc:
            return PluginResult(
                ok=False,
                summary=f"L0 200Hz TCP 定点控制启动失败: {exc}",
                data={"config": l0_cfg, "error": str(exc)},
                error=str(exc),
            )
        if not bool(res.get("active", False)):
            err_c = str(res.get("error", "tcp_pivot_start_failed"))
            return PluginResult(
                ok=False,
                summary=f"L0 200Hz TCP 定点控制未激活: {err_c}",
                data=res,
                error=err_c,
            )
        tel = res.get("telemetry") or {}
        anchor_eff = tel.get("anchor_pos_m") or plan.anchor_xyz
        ctx.belief.set_shadow_trajectory(plan.q_traj, plan.tcp_traj)
        log_hub_event(
            "tcp_pivot",
            "started_continuous",
            level="INFO",
            summary=f"Started L0 200Hz TCP pivot ({pattern}, offset={tcp_offset_xyz}, scale={plan.applied_scale:.2f}, gripper={target_grip_deg:.2f}deg)",
            data={"config": res.get("config"), "anchor_pos_m": anchor_eff, "trace_file": tel.get("trace_file", "")},
        )
        return PluginResult(
            ok=True,
            summary=(
                f"已启动 L0 200Hz 闭环 TCP 定点多姿态巡游（模式={get_pattern_stage_label(pattern)}，锚点={anchor_eff}，"
                f"夹爪闭合 {target_grip_deg:.1f}°；按 Space 暂停/继续，按 Esc 或停止按钮沿定点平滑回正停止）"
            ),
            data={
                "pattern": pattern,
                "preset": preset,
                "offset_preset": offset_preset,
                "tcp_offset_xyz_m": list(tcp_offset_xyz),
                "anchor_xyz": anchor_eff,
                "applied_scale": plan.applied_scale,
                "max_pos_err_mm": plan.max_pos_err_mm,
                "max_rot_err_deg": plan.max_rot_err_deg,
                "waypoints": len(plan.q_traj),
                "dyn_ff_active": bool((res.get("config") or {}).get("dyn_ff_enable", True)),
                "dry_run": False,
                "continuous": True,
                "pivot_state": str(tel.get("state", "RUNNING")),
                "trace_file": str(tel.get("trace_file", "")),
                "gripper_deg": round(target_grip_deg, 2),
                "tcp_pivot": res,
            },
            shadow_trajectory=plan.q_traj,
            shadow_tcp_path=plan.tcp_traj,
        )

    if abs(float(st.gripper_deg) - target_grip_deg) > 1.5:
        grip_res = ctx.bridge.stream_joint_trajectory(
            [list(q_start)] * 16,
            gripper_deg=target_grip_deg,
            holder="teleop_tcp_pivot_grip",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=speed_cap,
            cbf_enabled=cbf_enabled,
            dt_s=0.025,
            dry_run=False,
            cancel_event=ctx.cancel_event,
        )
        if not bool(grip_res.get("ok", False)):
            err_g = str(grip_res.get("error", "gripper_close_failed"))
            return PluginResult(
                ok=False,
                summary=f"TCP 定点前闭合夹爪失败: {err_g}",
                data=grip_res,
                error=err_g,
            )

    res = ctx.bridge.stream_joint_trajectory(
        plan.q_traj,
        gripper_deg=target_grip_deg,
        holder="teleop_tcp_pivot",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=speed_cap,
        cbf_enabled=cbf_enabled,
        dt_s=dt_s,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        send_vel_ff=True,
    )
    ok = bool(res.get("ok", False))
    err = str(res.get("error", ""))
    log_hub_event(
        "tcp_pivot",
        "executed" if ok else "failed",
        level="INFO" if ok else "WARNING",
        summary=f"TCP pivot orbit ({pattern}, scale={plan.applied_scale:.2f}, max_err={plan.max_pos_err_mm:.2f}mm): ok={ok}",
    )
    return PluginResult(
        ok=ok,
        summary=(
            f"TCP 定点多姿态运动完成（模式={pattern}，锚点={plan.anchor_xyz}，"
            f"夹爪={target_grip_deg:.1f}°，规划最大 TCP 漂移 {plan.max_pos_err_mm:.2f} mm，缩放={plan.applied_scale:.2f}，"
            f"参数辨识前馈={'启用' if dyn_ff_active else '未启用'}）"
            if ok
            else f"TCP 定点多姿态运动中断: {err or 'execution_failed'}"
        ),
        data={
            "pattern": pattern,
            "anchor_xyz": plan.anchor_xyz,
            "applied_scale": plan.applied_scale,
            "max_pos_err_mm": plan.max_pos_err_mm,
            "max_rot_err_deg": plan.max_rot_err_deg,
            "waypoints": len(plan.q_traj),
            "dyn_ff_active": dyn_ff_active,
            "dry_run": False,
            "continuous": False,
            "gripper_deg": round(target_grip_deg, 2),
            **res,
        },
        shadow_trajectory=plan.q_traj,
        shadow_tcp_path=plan.tcp_traj,
        error=err,
    )


def register_tcp_pivot_plugins(registry: PluginRegistry) -> list[str]:
    manifest = PluginManifest(
        id="teleop.tcp_pivot_orbit",
        version="0.1.0",
        domain="teleop",
        archetype=PluginArchetype.CONTROL_MODE,
        description="Execute PolicyIK-style fixed-TCP multi-pose orientation orbit (Roll/Pitch/Yaw around anchored TCP).",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=[
            "preset",
            "pattern",
            "offset_preset",
            "tcp_offset_xyz_m",
            "pitch_amp_deg",
            "yaw_amp_deg",
            "roll_amp_deg",
            "tcp_offset_m",
            "cycles",
            "period_s",
            "max_speed_rad_s",
            "max_speed_deg_s",
            "kp_scale",
            "kd_scale",
            "pos_fb_gain",
            "vel_ff_scale",
            "dyn_ff_enable",
            "anchor_pos_m",
            "cbf_enabled",
            "auto_scale_amplitude",
            "continuous",
            "close_gripper",
            "gripper_deg",
            "record_csv_trace",
        ],
        outputs=[
            "pattern",
            "anchor_xyz",
            "applied_scale",
            "max_pos_err_mm",
            "max_rot_err_deg",
            "waypoints",
            "dyn_ff_active",
            "dry_run",
            "continuous",
            "gripper_deg",
        ],
        risk_tier=RiskTier.L2_REAL_MOTION,
        requires_lease=True,
    )
    registry.register(CallablePlugin(manifest, teleop_tcp_pivot_orbit))
    return [manifest.id]
