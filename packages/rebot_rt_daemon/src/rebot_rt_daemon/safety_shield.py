"""Layer 4 unbypassable physical SafetyShield.

Combines v14/v15 SafetyShield (NaN guard, box + 70% horizontal cylindrical soft/hard wall,
manipulability singularity damping, joint-limit active-set Jacobian column masking,
post-IK wall-leak check) with wrc_demo desktop grasp exemption cylinder and margin invariant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rebot_contracts import SafetyShieldConfig

HARD_MAX_JOINT_SPEED = np.array([2.5, 2.0, 2.0, 3.0, 3.0, 2.5], dtype=np.float64)


@dataclass
class ControlCommand:
    v_tcp_world: np.ndarray  # (3,) m/s
    w_tcp_world: np.ndarray  # (3,) rad/s
    dq_des: np.ndarray  # (6,) rad/s
    tcp_pos_cmd: np.ndarray  # (3,) m
    jacobian_cmd: np.ndarray  # (6, 6)
    ori_weight: float = 0.6
    docking: bool = False
    exempt_grasp_center_m: tuple[float, float, float] | None = None


@dataclass
class ShieldedCommand:
    q_cmd_next: np.ndarray
    dq_cmd_safe: np.ndarray
    dq_ff_safe: np.ndarray
    reach_radius_m: float
    trigger_return_home: bool
    soft_wall_active: bool
    limit_cushion_active: bool
    singularity_active: bool
    speed_clamped: bool
    manipulability: float
    shield_reason: str


def compute_manipulability(J: np.ndarray) -> float:
    det = float(np.linalg.det(J @ J.T))
    return math.sqrt(max(det, 0.0)) if math.isfinite(det) else 0.0


def weighted_damped_pseudoinverse(J: np.ndarray, row_weights: np.ndarray, damping: float) -> np.ndarray:
    W = np.diag(row_weights)
    Jw = W @ J
    JJt = Jw @ Jw.T + (damping * damping) * np.eye(6, dtype=np.float64)
    return Jw.T @ np.linalg.solve(JJt, W)


def horizontal_radial_soft_wall(
    tcp_pos: np.ndarray, v_tcp: np.ndarray, max_radius: float
) -> tuple[np.ndarray, bool]:
    r = float(math.hypot(float(tcp_pos[0]), float(tcp_pos[1])))
    if r < max_radius or r < 1e-6:
        return v_tcp, False
    n_xy = np.array([tcp_pos[0] / r, tcp_pos[1] / r], dtype=np.float64)
    outward = float(np.dot(v_tcp[:2], n_xy))
    if outward <= 0.0:
        return v_tcp, False
    v_out = v_tcp.copy()
    v_out[:2] -= outward * n_xy
    return v_out, True


def apply_joint_limit_cushion(
    q_now: np.ndarray,
    joint_vel: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    margin_rad: float,
) -> tuple[np.ndarray, bool]:
    dq = joint_vel.copy()
    active = False
    m = max(float(margin_rad), 1e-4)
    for i in range(6):
        d_lo = float(q_now[i] - q_min[i])
        d_hi = float(q_max[i] - q_now[i])
        if d_lo < m and dq[i] < 0.0:
            scale = max(0.0, min(1.0, d_lo / m))
            dq[i] *= scale
            active = True
        elif d_hi < m and dq[i] > 0.0:
            scale = max(0.0, min(1.0, d_hi / m))
            dq[i] *= scale
            active = True
    return dq, active


class SafetyShield:
    """Single-audit unbypassable safety filter between upper controllers and L0 actuators."""

    def __init__(self, cfg: SafetyShieldConfig, q_min_urdf: np.ndarray, q_max_urdf: np.ndarray) -> None:
        # Enforce strict IK > shield joint margin invariant
        if cfg.ik_limit_margin_rad <= cfg.shield_joint_margin_rad:
            raise ValueError("ik_limit_margin_rad must strictly exceed shield_joint_margin_rad")
        self.cfg = cfg
        self.q_min = np.asarray(q_min_urdf, dtype=np.float64) + cfg.shield_joint_margin_rad
        self.q_max = np.asarray(q_max_urdf, dtype=np.float64) - cfg.shield_joint_margin_rad
        self.ws_min = np.array(cfg.workspace_min_m, dtype=np.float64)
        self.ws_max = np.asarray(cfg.workspace_max_m, dtype=np.float64)
        self.hard_joint_limits = HARD_MAX_JOINT_SPEED.copy()

    def update_joint_limits(self, q_min_motor: np.ndarray, q_max_motor: np.ndarray) -> None:
        """Refresh joint limits after URDF / joint_offset hot-reload."""
        self.q_min = np.asarray(q_min_motor, dtype=np.float64) + self.cfg.shield_joint_margin_rad
        self.q_max = np.asarray(q_max_motor, dtype=np.float64) - self.cfg.shield_joint_margin_rad

    def _in_grasp_exempt_cylinder(
        self, tcp_pos: np.ndarray, exempt_center: tuple[float, float, float] | None
    ) -> bool:
        if exempt_center is None:
            return False
        dx = float(tcp_pos[0]) - float(exempt_center[0])
        dy = float(tcp_pos[1]) - float(exempt_center[1])
        return math.hypot(dx, dy) <= self.cfg.exempt_radius_m

    def _effective_max_radius(
        self, tcp_pos: np.ndarray, exempt_center: tuple[float, float, float] | None
    ) -> float:
        base_r = float(self.cfg.workspace_max_radius_m)
        if exempt_center is None or not self._in_grasp_exempt_cylinder(tcp_pos, exempt_center):
            return base_r
        r_ex = math.hypot(float(exempt_center[0]), float(exempt_center[1]))
        return max(base_r, min(0.64, r_ex + 0.02))

    def _effective_ws_max(
        self, tcp_pos: np.ndarray, exempt_center: tuple[float, float, float] | None
    ) -> np.ndarray:
        ws_hi = self.ws_max.copy()
        if exempt_center is not None and self._in_grasp_exempt_cylinder(tcp_pos, exempt_center):
            ws_hi[0] = max(float(ws_hi[0]), min(0.64, float(exempt_center[0]) + 0.02))
        return ws_hi

    def check_hard_workspace_breach(
        self, tcp_pos: np.ndarray, exempt_center: tuple[float, float, float] | None = None
    ) -> bool:
        if not np.all(np.isfinite(tcp_pos)):
            return True
        m = self.cfg.hard_wall_margin_m
        z_floor = self.cfg.table_z_m if self._in_grasp_exempt_cylinder(tcp_pos, exempt_center) else self.ws_min[2]
        lo = np.array([self.ws_min[0] - m, self.ws_min[1] - m, z_floor - m])
        hi = self._effective_ws_max(tcp_pos, exempt_center) + m
        if np.any(tcp_pos < lo) or np.any(tcp_pos > hi):
            return True
        if math.hypot(float(tcp_pos[0]), float(tcp_pos[1])) > self._effective_max_radius(tcp_pos, exempt_center) + m:
            return True
        return False

    def filter(
        self,
        cmd: ControlCommand,
        q_cmd: np.ndarray,
        dt_s: float,
        *,
        supervisor_latched: bool = False,
        supervisor_reason: str = "",
        thermal_speed_scale: float = 1.0,
        max_joint_speed_cap: float = 0.50,
    ) -> ShieldedCommand:
        dt = max(1e-4, min(0.05, float(dt_s) if math.isfinite(dt_s) else 0.01))
        q_now = np.asarray(q_cmd, dtype=np.float64)
        zero6 = np.zeros(6, dtype=np.float64)
        reasons: list[str] = []

        # 1. Non-finite fail-safe
        if (
            not np.all(np.isfinite(q_now))
            or not np.all(np.isfinite(cmd.v_tcp_world))
            or not np.all(np.isfinite(cmd.w_tcp_world))
            or not np.all(np.isfinite(cmd.tcp_pos_cmd))
            or not np.all(np.isfinite(cmd.jacobian_cmd))
        ):
            q_safe = np.clip(np.nan_to_num(q_now, nan=0.0, posinf=0.0, neginf=0.0), self.q_min, self.q_max)
            return ShieldedCommand(q_safe, zero6, zero6, 0.0, False, False, False, False, False, 0.0, "nonfinite_input")

        tcp_p = cmd.tcp_pos_cmd
        reach_r = float(math.hypot(float(tcp_p[0]), float(tcp_p[1])))
        manip = compute_manipulability(cmd.jacobian_cmd)

        # 2. M6 supervisor latch freeze
        if supervisor_latched:
            return ShieldedCommand(
                np.clip(q_now, self.q_min, self.q_max),
                zero6,
                zero6,
                reach_r,
                False,
                False,
                False,
                False,
                False,
                manip,
                f"m6_hold:{supervisor_reason}",
            )

        # 3. Hard workspace breach
        if self.check_hard_workspace_breach(tcp_p, cmd.exempt_grasp_center_m):
            return ShieldedCommand(
                np.clip(q_now, self.q_min, self.q_max),
                zero6,
                zero6,
                reach_r,
                True,
                True,
                False,
                False,
                False,
                manip,
                "hard_wall_breach",
            )

        # 4. Soft wall (XYZ + desktop clearance with grasp exemption cylinder + 70% radial wall)
        v_tcp = cmd.v_tcp_world.copy()
        w_tcp = cmd.w_tcp_world.copy()
        soft_wall_active = False
        vel_scale = 1.0

        v_norm = float(np.linalg.norm(v_tcp))
        if v_norm > self.cfg.max_tcp_vel_m_s:
            s_v = self.cfg.max_tcp_vel_m_s / v_norm
            v_tcp *= s_v
            vel_scale = min(vel_scale, s_v)
            reasons.append("max_vel_cap")
        w_norm = float(np.linalg.norm(w_tcp))
        if w_norm > self.cfg.max_tcp_ang_vel_rad_s:
            s_w = self.cfg.max_tcp_ang_vel_rad_s / w_norm
            w_tcp *= s_w
            vel_scale = min(vel_scale, s_w)
            if "max_vel_cap" not in reasons:
                reasons.append("max_vel_cap")

        in_exempt = self._in_grasp_exempt_cylinder(tcp_p, cmd.exempt_grasp_center_m)
        z_soft_min = (
            self.cfg.table_z_m + 0.002 if in_exempt else max(self.ws_min[2], self.cfg.table_z_m + self.cfg.table_clearance_m)
        )
        ws_lo_eff = np.array([self.ws_min[0], self.ws_min[1], z_soft_min])
        ws_hi_eff = self._effective_ws_max(tcp_p, cmd.exempt_grasp_center_m)
        eff_max_r = self._effective_max_radius(tcp_p, cmd.exempt_grasp_center_m)
        for axis in range(3):
            if tcp_p[axis] <= ws_lo_eff[axis] and v_tcp[axis] < 0.0:
                v_tcp[axis] = 0.0
                soft_wall_active = True
            elif tcp_p[axis] >= ws_hi_eff[axis] and v_tcp[axis] > 0.0:
                v_tcp[axis] = 0.0
                soft_wall_active = True

        v_tcp, rad_clipped = horizontal_radial_soft_wall(tcp_p, v_tcp, eff_max_r)
        if rad_clipped:
            soft_wall_active = True
        if soft_wall_active:
            reasons.append("soft_wall")

        # 5. Singularity protection
        singularity_active = False
        damping = 0.02
        manip_scale = 1.0
        if manip < self.cfg.manipulability_threshold:
            singularity_active = True
            damping = 0.02 * (1.0 + (self.cfg.manipulability_threshold - manip) * 100.0)
            manip_scale = max(self.cfg.min_manip_speed_scale, manip / max(self.cfg.manipulability_threshold, 1e-9))
            reasons.append("singularity")

        if soft_wall_active or singularity_active or not np.all(np.isfinite(cmd.dq_des)):
            row_w = np.array([1.0, 1.0, 1.0, cmd.ori_weight, cmd.ori_weight, cmd.ori_weight], dtype=np.float64)
            J_pinv = weighted_damped_pseudoinverse(cmd.jacobian_cmd, row_w, damping)
            dq = (J_pinv @ np.concatenate([v_tcp, w_tcp])) * manip_scale
        else:
            dq = cmd.dq_des.copy() * vel_scale

        # 6. Thermal derating
        t_scale = float(np.clip(thermal_speed_scale, 0.20, 1.0))
        if t_scale < 0.999:
            dq *= t_scale
            reasons.append(f"thermal_{t_scale:.2f}")

        # 7. Joint limit linear cushion + active-set Jacobian column masking re-solve
        dq_before = dq.copy()
        dq, limit_cushion_active = apply_joint_limit_cushion(
            q_now, dq, self.q_min, self.q_max, self.cfg.joint_limit_cushion_rad
        )
        cushioned_mask = np.abs(dq - dq_before) > 1e-6
        at_limit_outward = ((q_now <= self.q_min + 0.015) & (dq_before < -1e-4)) | (
            (q_now >= self.q_max - 0.015) & (dq_before > 1e-4)
        )
        if np.any(at_limit_outward):
            J_masked = cmd.jacobian_cmd.copy()
            J_masked[:, at_limit_outward] = 0.0
            ori_w_eff = min(cmd.ori_weight, 0.35)
            row_w_m = np.array([1.0, 1.0, 1.0, ori_w_eff, ori_w_eff, ori_w_eff], dtype=np.float64)
            J_pinv_m = weighted_damped_pseudoinverse(J_masked, row_w_m, max(damping, 0.025))
            dq_res = (J_pinv_m @ np.concatenate([v_tcp, w_tcp])) * manip_scale * t_scale
            dq, _ = apply_joint_limit_cushion(q_now, dq_res, self.q_min, self.q_max, self.cfg.joint_limit_cushion_rad)
            dq[at_limit_outward] = 0.0
            cushioned_mask = cushioned_mask | at_limit_outward
            limit_cushion_active = True
        if limit_cushion_active:
            reasons.append("limit_cushion")

        # 8. Hard per-joint velocity envelope
        active_cap = np.minimum(self.hard_joint_limits, np.full(6, max(0.05, float(max_joint_speed_cap))))
        max_ratio = float(np.max(np.abs(dq) / active_cap)) if dq.size else 0.0
        if max_ratio > 1.0:
            dq_safe = dq / max_ratio
            speed_clamped = True
            reasons.append("speed_clamp")
        else:
            dq_safe = dq.copy()
            speed_clamped = False
        dq_safe = np.clip(dq_safe, -active_cap, active_cap)

        # 8b. Post-IK wall-leak guard (only stop if TCP is at/beyond wall and moving strictly outward)
        v_pred = (cmd.jacobian_cmd @ dq_safe)[:3]
        wall_leak = False
        for axis in range(3):
            if tcp_p[axis] <= ws_lo_eff[axis] and v_pred[axis] < -0.005:
                wall_leak = True
            elif tcp_p[axis] >= ws_hi_eff[axis] and v_pred[axis] > 0.005:
                wall_leak = True
        if reach_r >= eff_max_r and reach_r > 1e-6:
            if (tcp_p[0] * v_pred[0] + tcp_p[1] * v_pred[1]) / reach_r > 0.005:
                wall_leak = True
        if wall_leak:
            dq_safe = zero6
            soft_wall_active = True
            reasons.append("wall_leak_stop")

        dq_ff_safe = np.where(cushioned_mask | (np.abs(dq_safe) < 1e-6), 0.0, dq_safe)
        # Smoothly prevent step jump if starting slightly outside shield margin (e.g. cradle zero q=0 < +0.020)
        q_raw_next = q_now + dq_safe * dt
        q_lo_eff = np.minimum(self.q_min, q_now)
        q_hi_eff = np.maximum(self.q_max, q_now)
        q_next = np.clip(q_raw_next, q_lo_eff, q_hi_eff)

        return ShieldedCommand(
            q_cmd_next=q_next,
            dq_cmd_safe=dq_safe,
            dq_ff_safe=dq_ff_safe,
            reach_radius_m=reach_r,
            trigger_return_home=False,
            soft_wall_active=soft_wall_active,
            limit_cushion_active=limit_cushion_active,
            singularity_active=singularity_active,
            speed_clamped=speed_clamped,
            manipulability=manip,
            shield_reason=",".join(reasons) if reasons else "ok",
        )
