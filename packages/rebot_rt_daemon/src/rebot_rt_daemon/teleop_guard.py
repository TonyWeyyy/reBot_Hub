"""v15 five-layer armed teleoperation safety gate (shared across Web, MuJoCo, Arm102, Mobile)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Conservative teleop hard joint speed envelope (rad/s): J2/J3 <= 1.2 rad/s
HARD_TELEOP_JOINT_SPEED = np.array([1.5, 1.2, 1.2, 1.8, 1.8, 1.5], dtype=np.float64)


@dataclass(frozen=True)
class SafeTeleopConfig:
    align_tol_deg: float = 8.0
    default_max_speed_deg_s: float = 25.0
    hard_max_speed_deg_s: float = 60.0
    max_joint_accel_rad_s2: float = 2.5
    workspace_max_radius_m: float = 0.42
    workspace_hard_overshoot_m: float = 0.05
    workspace_z_min_m: float = 0.05
    watchdog_s: float = 0.250
    relative_follow: bool = False


@dataclass
class TeleopStepResult:
    armed: bool
    mode: str  # DISARMED | TELEOP_ACTIVE | FAULT_HOLD | RETURN_HOME
    reason: str
    q_cmd_next: np.ndarray
    dq_cmd_safe: np.ndarray
    align_err_deg: float
    trigger_return_home: bool = False


class SafeTeleopController:
    """Enforces alignment interlock, relative re-alignment, speed/accel caps, and E-Stop disarm interlock."""

    def __init__(self, cfg: SafeTeleopConfig, q_min: np.ndarray, q_max: np.ndarray) -> None:
        self.cfg = cfg
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)
        self._armed = False
        self._local_disarm_latch = False
        self._dq_prev = np.zeros(6, dtype=np.float64)
        self._rel_offset = np.zeros(6, dtype=np.float64)

    def trigger_local_disarm(self) -> None:
        """Local E-Stop disarm: remote side must explicitly send armed=False before re-arming."""
        self._armed = False
        self._local_disarm_latch = True
        self._dq_prev[:] = 0.0

    def update_joint_limits(self, q_min: np.ndarray, q_max: np.ndarray) -> None:
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)

    def reset(self) -> None:
        self._armed = False
        self._dq_prev[:] = 0.0

    def step(
        self,
        *,
        q_des_raw: np.ndarray | None,
        armed_req: bool,
        q_cmd: np.ndarray,
        q_act: np.ndarray,
        tcp_pos: np.ndarray,
        dt_s: float,
        cmd_age_s: float,
        max_speed_deg_s: float | None = None,
        supervisor_latched: bool = False,
        thermal_scale: float = 1.0,
        jacobian_6x6: np.ndarray | None = None,
    ) -> TeleopStepResult:
        dt = max(1e-4, min(0.05, float(dt_s)))
        zero6 = np.zeros(6, dtype=np.float64)
        if (
            not np.all(np.isfinite(q_cmd))
            or not np.all(np.isfinite(q_act))
            or not np.all(np.isfinite(tcp_pos))
            or not math.isfinite(float(cmd_age_s))
            or (q_des_raw is not None and not np.all(np.isfinite(q_des_raw)))
            or (max_speed_deg_s is not None and not math.isfinite(float(max_speed_deg_s)))
        ):
            self.reset()
            safe_q = np.where(np.isfinite(q_cmd), q_cmd, np.where(np.isfinite(q_act), q_act, 0.0))
            return TeleopStepResult(False, "DISARMED", "NONFINITE_INPUT", safe_q.copy(), zero6, 0.0)
        r_curr = float(math.hypot(float(tcp_pos[0]), float(tcp_pos[1])))

        # 1. Hard workspace radial & table-Z floor breach
        if r_curr > self.cfg.workspace_max_radius_m + self.cfg.workspace_hard_overshoot_m:
            self.reset()
            return TeleopStepResult(False, "RETURN_HOME", f"HARD_WALL_r={r_curr:.3f}m", q_cmd.copy(), zero6, 0.0, True)
        if float(tcp_pos[2]) < self.cfg.workspace_z_min_m - self.cfg.workspace_hard_overshoot_m:
            self.reset()
            return TeleopStepResult(
                False, "RETURN_HOME", f"HARD_FLOOR_z={float(tcp_pos[2]):.3f}m", q_cmd.copy(), zero6, 0.0, True
            )

        # 2. M6 fault latch
        if supervisor_latched:
            self.reset()
            return TeleopStepResult(False, "FAULT_HOLD", "M6_FAULT", q_cmd.copy(), zero6, 0.0)

        # 3. Watchdog timeout
        if q_des_raw is None or cmd_age_s > self.cfg.watchdog_s:
            self.reset()
            return TeleopStepResult(False, "DISARMED", "WATCHDOG_TIMEOUT", q_cmd.copy(), zero6, 0.0)

        # 4. Local E-Stop disarm interlock (remote must clear armed_req first)
        if self._local_disarm_latch:
            if not armed_req:
                self._local_disarm_latch = False
            return TeleopStepResult(False, "DISARMED", "LOCAL_DISARM_INTERLOCK", q_cmd.copy(), zero6, 0.0)

        if not armed_req:
            self.reset()
            q_clamped = np.clip(q_des_raw, self.q_min, self.q_max)
            align_err = float(np.max(np.abs(np.rad2deg(q_clamped - q_act))))
            return TeleopStepResult(False, "DISARMED", "STANDBY_DISARMED", q_cmd.copy(), zero6, align_err)

        # 5. Alignment interlock or relative-mode zero-jump offset capture
        q_des = np.clip(q_des_raw, self.q_min, self.q_max)
        if not self._armed:
            if self.cfg.relative_follow:
                self._rel_offset = q_act - q_des
                self._armed = True
            else:
                align_err = float(np.max(np.abs(np.rad2deg(q_des - q_act))))
                if align_err > self.cfg.align_tol_deg:
                    return TeleopStepResult(False, "DISARMED", "ALIGN_REQUIRED", q_cmd.copy(), zero6, align_err)
                self._rel_offset[:] = 0.0
                self._armed = True

        q_target = np.clip(q_des + self._rel_offset, self.q_min, self.q_max)
        err = q_target - q_cmd
        align_err = float(np.max(np.abs(np.rad2deg(q_target - q_act))))

        req_spd = min(
            float(max_speed_deg_s or self.cfg.default_max_speed_deg_s),
            self.cfg.hard_max_speed_deg_s,
        )
        v_cap = np.minimum(HARD_TELEOP_JOINT_SPEED, np.deg2rad(max(5.0, req_spd))) * max(0.2, min(1.0, thermal_scale))

        # Smooth braking profile sqrt(2 * a * |e|) without overshoot
        a_max = self.cfg.max_joint_accel_rad_s2
        v_brake = np.sqrt(2.0 * a_max * np.abs(err))
        dq_des = np.sign(err) * np.minimum(v_cap, np.minimum(v_brake, np.abs(err) / dt))
        max_dv = a_max * dt
        dq_safe = self._dq_prev + np.clip(dq_des - self._dq_prev, -max_dv, max_dv)
        dq_safe = np.clip(dq_safe, -v_cap, v_cap)

        # Soft table-Z floor guard: block downward TCP motion at/below workspace_z_min_m
        if jacobian_6x6 is not None and float(tcp_pos[2]) <= self.cfg.workspace_z_min_m + 0.005:
            vz = float((jacobian_6x6[2, :] @ dq_safe))
            if vz < -1e-4:
                jz = jacobian_6x6[2, :]
                denom = float(np.dot(jz, jz)) + 1e-6
                dq_safe = dq_safe - (vz / denom) * jz
                dq_safe = np.clip(dq_safe, -v_cap, v_cap)

        self._dq_prev = dq_safe.copy()

        # Prevent instantaneous step jump when starting slightly outside shield margin (e.g. cradle zero)
        q_lo_eff = np.minimum(self.q_min, q_cmd)
        q_hi_eff = np.maximum(self.q_max, q_cmd)
        q_next = np.clip(q_cmd + dq_safe * dt, q_lo_eff, q_hi_eff)
        return TeleopStepResult(True, "TELEOP_ACTIVE", "OK", q_next, dq_safe, align_err)
