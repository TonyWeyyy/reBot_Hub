"""Sensorless Generalized Momentum Observer (GMO) & Khatib Operational Space Impedance (OSC)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pinocchio as pin

from rebot_contracts import CARTESIAN_IMPEDANCE_PRESETS, CartesianImpedanceConfig

from .mit_v15_core import PinocchioDynamicsModel


class GeneralizedMomentumObserver:
    """De Luca sensorless external joint torque observer (no joint acceleration needed).

    p = M(q) dq
    r(t) = K_O * (p(t) - p(0) - integral(tau_cmd + C^T dq - g(q) + r(t)) dt)
    """

    def __init__(
        self,
        k_o: list[float] | None = None,
        collision_threshold_nm: float = 2.2,
    ) -> None:
        self.k_o = np.asarray(k_o or [25.0, 25.0, 25.0, 30.0, 30.0, 30.0], dtype=np.float64)
        self.collision_threshold_nm = float(collision_threshold_nm)
        self._initialized = False
        self._p0 = np.zeros(6, dtype=np.float64)
        self._integral = np.zeros(6, dtype=np.float64)
        self.r_ext = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        self._initialized = False
        self._p0[:] = 0.0
        self._integral[:] = 0.0
        self.r_ext[:] = 0.0

    def update(
        self,
        M: np.ndarray,
        c_t_dq: np.ndarray,
        g: np.ndarray,
        dq: np.ndarray,
        tau_applied: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, bool]:
        if (
            not np.all(np.isfinite(M))
            or not np.all(np.isfinite(c_t_dq))
            or not np.all(np.isfinite(g))
            or not np.all(np.isfinite(dq))
            or not np.all(np.isfinite(tau_applied))
        ):
            return self.r_ext.copy(), False
        p = M @ dq
        if not self._initialized:
            self._p0 = p.copy()
            self._integral[:] = 0.0
            self.r_ext[:] = 0.0
            self._initialized = True
            return self.r_ext.copy(), False

        # Exact De Luca momentum identity with unconditionally stable implicit discrete update:
        # r_k = K_O * (p_k - p_0 - I_{k-1} - dt * (tau + C^T dq - g + r_k))
        # => r_k = K_O / (1 + K_O * dt) * (p_k - p_0 - I_{k-1} - dt * (tau + C^T dq - g))
        dt = max(1e-4, min(0.05, float(dt_s)))
        drive = tau_applied + c_t_dq - g
        rhs = p - self._p0 - self._integral - drive * dt
        self.r_ext = (self.k_o / (1.0 + self.k_o * dt)) * rhs
        self._integral += (drive + self.r_ext) * dt
        collision = float(np.linalg.norm(self.r_ext)) > self.collision_threshold_nm
        return self.r_ext.copy(), collision


class OperationalSpaceController:
    """Passivity-preserving Khatib OSC for compliant placement, wiping, and spiral insertion."""

    def __init__(self, dyn: PinocchioDynamicsModel, torque_soft_limits: list[float]) -> None:
        self.dyn = dyn
        self.tau_limits = np.asarray(torque_soft_limits[:6], dtype=np.float64)
        self._max_pos_err_m = 0.08
        self._null_kp = 8.0
        self._null_kd = 1.8
        self._last_tau = np.zeros(6, dtype=np.float64)
        self._max_tau_slew_nm_s = 40.0

    def reset(self) -> None:
        self._last_tau[:] = 0.0

    def compute_torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tcp_pos_des: np.ndarray,
        stiffness_xyz: tuple[float, float, float] = (180.0, 180.0, 140.0),
        force_ff_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        q_null_ref: np.ndarray | None = None,
        ws_min_m: np.ndarray | None = None,
        ws_max_m: np.ndarray | None = None,
        q_min: np.ndarray | None = None,
        q_max: np.ndarray | None = None,
        dt_s: float = 0.005,
        gravity_override: np.ndarray | None = None,
        orientation_wxyz=None,
    ) -> np.ndarray:
        tcp_pos, tcp_rot, J = self.dyn.fk_and_jacobian(q)
        M, c_dq, g_dyn = self.dyn.mass_matrix_and_coriolis(q, dq)
        g = np.asarray(gravity_override, dtype=np.float64) if gravity_override is not None else g_dyn

        # Clamp desired TCP position into safe workspace box
        pos_des = np.asarray(tcp_pos_des, dtype=np.float64).copy()
        if not np.all(np.isfinite(pos_des)):
            pos_des = tcp_pos.copy()
        if ws_min_m is not None and ws_max_m is not None:
            pos_des = np.clip(pos_des, ws_min_m, ws_max_m)

        J_pos = J[:3, :]
        v_pos = J_pos @ dq

        pos_err = pos_des - tcp_pos
        err_norm = float(np.linalg.norm(pos_err))
        if err_norm > self._max_pos_err_m:
            pos_err *= self._max_pos_err_m / err_norm

        kp_xyz = np.clip(np.asarray(stiffness_xyz, dtype=np.float64), 0.0, 400.0)
        # Critically damped Cartesian damping
        kd_xyz = 2.0 * 0.85 * np.sqrt(np.maximum(kp_xyz, 1.0) * 1.5)
        f_ff = np.clip(np.asarray(force_ff_xyz, dtype=np.float64), -25.0, 25.0)
        # Never push further below workspace floor
        if ws_min_m is not None and tcp_pos[2] <= float(ws_min_m[2]) + 0.004 and f_ff[2] < 0.0:
            f_ff[2] = 0.0
        f_task = kp_xyz * pos_err - kd_xyz * v_pos + f_ff

        tau_task = J_pos.T @ f_task
        if orientation_wxyz is not None:
            error = _quat_wxyz_to_mat3(orientation_wxyz) @ tcp_rot.T
            skew = (error - error.T) * .5
            axis = skew[[2, 0, 1], [1, 2, 0]]
            moment = np.clip(3. * axis - .35 * (J[3:] @ dq), -.5, .5)
            tau_task += J[3:].T @ moment

        # Dynamically consistent nullspace posture & wrist orientation damping
        M_inv = np.linalg.inv(M + 1e-4 * np.eye(6))
        lam_inv = J_pos @ M_inv @ J_pos.T + 1e-3 * np.eye(3)
        J_bar = M_inv @ J_pos.T @ np.linalg.inv(lam_inv)
        N_T = np.eye(6) - J_pos.T @ J_bar.T
        q_ref = q if q_null_ref is None else np.asarray(q_null_ref, dtype=np.float64)
        tau_null = N_T @ (self._null_kp * (q_ref - q) - self._null_kd * dq)

        # Soft joint-limit restoring barrier torque
        tau_limit = np.zeros(6, dtype=np.float64)
        if q_min is not None and q_max is not None:
            margin = 0.08
            for i in range(6):
                if q[i] < float(q_min[i]) + margin:
                    pen = (float(q_min[i]) + margin) - float(q[i])
                    tau_limit[i] = 28.0 * pen - 2.0 * min(0.0, float(dq[i]))
                elif q[i] > float(q_max[i]) - margin:
                    pen = float(q[i]) - (float(q_max[i]) - margin)
                    tau_limit[i] = -28.0 * pen - 2.0 * max(0.0, float(dq[i]))

        tau_total = tau_task + tau_null + tau_limit + g + 0.5 * c_dq
        tau_total = np.clip(tau_total, -self.tau_limits, self.tau_limits)

        # Torque slew-rate clamp to prevent step shocks
        max_step = self._max_tau_slew_nm_s * max(1e-4, min(0.05, float(dt_s)))
        if np.any(self._last_tau != 0.0):
            tau_total = self._last_tau + np.clip(tau_total - self._last_tau, -max_step, max_step)
        self._last_tau = tau_total.copy()
        return tau_total


def _mat3_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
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


def _quat_wxyz_to_mat3(quat: tuple[float, float, float, float] | list[float]) -> np.ndarray:
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass
class CartesianImpedanceTelemetry:
    """Live diagnostic state of the 6-DoF Cartesian impedance / damped-gravity controller."""

    eq_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eq_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    cur_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cur_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    pos_err_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_err_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos_err_norm_m: float = 0.0
    rot_err_norm_rad: float = 0.0
    f_cart_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m_cart_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    d_pos_eff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    d_rot_eff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k_pos_eff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k_rot_eff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kd_motor: list[float] = field(default_factory=lambda: [0.0] * 6)
    tau_imp_nm: list[float] = field(default_factory=lambda: [0.0] * 6)
    tau_soft_limits_nm: list[float] = field(default_factory=lambda: [0.0] * 6)
    dq_act_rad_s: list[float] = field(default_factory=lambda: [0.0] * 6)
    f_int_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m_int_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tau_int_joint_nm: list[float] = field(default_factory=lambda: [0.0] * 6)
    tau_grav_trim_nm: list[float] = field(default_factory=lambda: [0.0] * 6)
    q_err_max_deg: float = 0.0
    ramp_alpha: float = 1.0
    saturated: bool = False


class CartesianImpedanceController:
    """6-DoF Cartesian Impedance & Damped Gravity Compensation controller.

    Supports two hands-on modes:
    1. ``damped_gravity``: calibrated gravity + optional Coulomb friction assist +
       6-DoF Cartesian viscous damping ``tau = -J^T D_cart (J dq) + tau_g + tau_fric``
       so the arm drags smoothly in 3D and holds statically wherever released.
    2. ``impedance``: 6-DoF Cartesian spring-damper around ``(eq_pos_m, eq_rot, eq_q_rad)``
       using ``pin.log3(R_eq @ R.T)`` for SO(3) orientation error and operational-inertia
       damping ratio ``zeta`` (tunable from bouncy underdamped "QQ弹弹" to critically damped).
    """

    def __init__(self, dyn: PinocchioDynamicsModel, torque_soft_limits: list[float]) -> None:
        self.dyn = dyn
        self.tau_limits = np.asarray(torque_soft_limits[:6], dtype=np.float64)
        self.config = CartesianImpedanceConfig.from_preset("bouncy_qq")
        self._base_joint_kd = np.array([0.16, 0.22, 0.18, 0.08, 0.08, 0.06], dtype=np.float64)
        self._max_tau_slew_nm_s = np.array([65.0, 65.0, 65.0, 28.0, 28.0, 28.0], dtype=np.float64)
        self._j_boost_base_nm = np.array([0.42, 0.55, 0.55, 0.20, 0.18, 0.12], dtype=np.float64)
        self._int_joint_max_nm = np.array([1.2, 1.6, 1.6, 0.55, 0.45, 0.35], dtype=np.float64)
        self._ramp_duration_s = 0.30
        self._ramp_elapsed_s = 0.0
        self._has_last_tau = False
        self._last_tau = np.zeros(6, dtype=np.float64)
        self._int_pos_n = np.zeros(3, dtype=np.float64)
        self._int_rot_nm = np.zeros(3, dtype=np.float64)
        self._int_joint_nm = np.zeros(6, dtype=np.float64)
        self._tau_grav_trim = np.zeros(6, dtype=np.float64)

        self.eq_pos_m = np.zeros(3, dtype=np.float64)
        self.eq_rot = np.eye(3, dtype=np.float64)
        self.eq_q_rad = np.zeros(6, dtype=np.float64)
        self._eq_initialized = False
        self.last_telemetry = CartesianImpedanceTelemetry()

    def clear_integrators(self) -> None:
        self._int_pos_n[:] = 0.0
        self._int_rot_nm[:] = 0.0
        self._int_joint_nm[:] = 0.0

    def set_gravity_trim(self, tau_trim: np.ndarray | None) -> None:
        if tau_trim is None:
            self._tau_grav_trim[:] = 0.0
            return
        arr = np.asarray(tau_trim, dtype=np.float64).reshape(-1)[:6]
        if arr.size < 6:
            arr = np.pad(arr, (0, 6 - arr.size), constant_values=0.0)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        arr = np.clip(arr, -1.0, 1.0)
        arr[0] = 0.0
        arr[5] = 0.0
        self._tau_grav_trim = arr

    def reset(self) -> None:
        self._ramp_elapsed_s = 0.0
        self._has_last_tau = False
        self._last_tau[:] = 0.0
        self.clear_integrators()
        self._tau_grav_trim[:] = 0.0
        self._eq_initialized = False

    def set_equilibrium(
        self,
        q: np.ndarray,
        *,
        tcp_pos: np.ndarray | None = None,
        tcp_rot: np.ndarray | None = None,
        reset_ramp: bool = False,
        clear_grav_trim: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        if tcp_pos is None or tcp_rot is None:
            fk_pos, fk_rot, _ = self.dyn.fk_and_jacobian(q_arr)
            if tcp_pos is None:
                tcp_pos = fk_pos
            if tcp_rot is None:
                tcp_rot = fk_rot
        self.eq_pos_m = np.asarray(tcp_pos, dtype=np.float64).reshape(3).copy()
        self.eq_rot = np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3).copy()
        self.eq_q_rad = q_arr.copy()
        self._eq_initialized = True
        self.clear_integrators()
        if clear_grav_trim:
            self._tau_grav_trim[:] = 0.0
        if reset_ramp:
            self._ramp_elapsed_s = 0.0
        return self.eq_pos_m.copy(), self.eq_rot.copy()

    def configure(
        self,
        updates: dict[str, Any] | CartesianImpedanceConfig,
        *,
        current_q: np.ndarray | None = None,
        recenter: bool = False,
    ) -> CartesianImpedanceConfig:
        if isinstance(updates, CartesianImpedanceConfig):
            prev_submode = self.config.submode
            self.config = updates.model_copy(deep=True)
            if self.config.submode == "damped_gravity":
                self.clear_integrators()
                self._tau_grav_trim[:] = 0.0
            elif float(self.config.return_assist_scale) <= 1e-4:
                self.clear_integrators()
            if prev_submode != "impedance" and self.config.submode == "impedance" and current_q is not None:
                self.set_equilibrium(current_q, reset_ramp=True)
            elif recenter and current_q is not None:
                self.set_equilibrium(current_q, reset_ramp=False)
            return self.config

        raw = dict(updates)
        target_tcp_pos = raw.pop("target_tcp_pos_m", None)
        target_tcp_quat = raw.pop("target_tcp_quat_wxyz", None)
        prev_submode = self.config.submode

        if "preset" in raw and raw["preset"] in CARTESIAN_IMPEDANCE_PRESETS:
            preset_name = str(raw["preset"])
            override_fields = {k: v for k, v in raw.items() if k != "preset" and v is not None}
            next_cfg = CartesianImpedanceConfig.from_preset(preset_name, **override_fields)
        else:
            merged = self.config.model_dump()
            for k, v in raw.items():
                if v is not None and k in merged:
                    merged[k] = v
            if "preset" not in raw:
                if merged.get("submode") == "damped_gravity" and prev_submode != "damped_gravity":
                    merged["preset"] = "damped_float"
                elif any(
                    k in raw
                    for k in ("k_pos_xyz", "k_rot_rpy", "d_pos_xyz", "d_rot_rpy", "damping_ratio", "use_damping_ratio")
                ):
                    merged["preset"] = "custom"
            next_cfg = CartesianImpedanceConfig.model_validate(merged)

        self.config = next_cfg
        if next_cfg.submode == "damped_gravity":
            self.clear_integrators()
            self._tau_grav_trim[:] = 0.0
        elif float(next_cfg.return_assist_scale) <= 1e-4:
            self.clear_integrators()
        explicit_pose = target_tcp_pos is not None
        if explicit_pose:
            pos_arr = np.asarray(target_tcp_pos, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(pos_arr)):
                self.eq_pos_m = pos_arr.copy()
                if target_tcp_quat is not None:
                    self.eq_rot = _quat_wxyz_to_mat3(target_tcp_quat)
                elif current_q is not None and not self._eq_initialized:
                    _, fk_rot, _ = self.dyn.fk_and_jacobian(current_q)
                    self.eq_rot = fk_rot.copy()
                if current_q is not None and not self._eq_initialized:
                    self.eq_q_rad = np.asarray(current_q, dtype=np.float64).reshape(6).copy()
                self._eq_initialized = True
        elif (prev_submode != "impedance" and next_cfg.submode == "impedance") or recenter:
            if current_q is not None:
                self.set_equilibrium(current_q, reset_ramp=(prev_submode != "impedance"))
        return self.config

    def compute_step(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau_gravity_ff: np.ndarray,
        *,
        tau_fric_assist: np.ndarray | None = None,
        ws_min_m: np.ndarray | None = None,
        ws_max_m: np.ndarray | None = None,
        ws_max_radius_m: float | None = None,
        table_z_m: float = 0.0,
        q_min: np.ndarray | None = None,
        q_max: np.ndarray | None = None,
        dt_s: float = 0.005,
    ) -> tuple[np.ndarray, np.ndarray, CartesianImpedanceTelemetry]:
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(6)
        dt = max(1e-4, min(0.05, float(dt_s)))

        tcp_pos, tcp_rot, J = self.dyn.fk_and_jacobian(q_arr)
        if not self._eq_initialized:
            self.set_equilibrium(q_arr, tcp_pos=tcp_pos, tcp_rot=tcp_rot, reset_ramp=True)

        M, c_dq, _ = self.dyn.mass_matrix_and_coriolis(q_arr, dq_arr)
        J_pos = J[:3, :]
        J_rot = J[3:, :]
        v_pos = J_pos @ dq_arr
        w_rot = J_rot @ dq_arr

        tau_g = np.asarray(tau_gravity_ff, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(tau_g)):
            tau_g = np.zeros(6, dtype=np.float64)
        tau_fric = (
            np.zeros(6, dtype=np.float64)
            if tau_fric_assist is None
            else np.asarray(tau_fric_assist, dtype=np.float64).reshape(6)
        )
        if not np.all(np.isfinite(tau_fric)):
            tau_fric = np.zeros(6, dtype=np.float64)

        cfg = self.config
        if cfg.submode == "damped_gravity":
            self.clear_integrators()
            k_pos_eff = np.zeros(3, dtype=np.float64)
            k_rot_eff = np.zeros(3, dtype=np.float64)
            d_pos_eff = np.clip(np.asarray(cfg.d_pos_xyz, dtype=np.float64), 0.0, 80.0)
            d_rot_eff = np.clip(np.asarray(cfg.d_rot_rpy, dtype=np.float64), 0.0, 6.0)
            f_pos = -d_pos_eff * v_pos
            f_norm = float(np.linalg.norm(f_pos))
            if f_norm > 25.0:
                f_pos *= 25.0 / f_norm
            m_rot = -d_rot_eff * w_rot
            m_norm = float(np.linalg.norm(m_rot))
            if m_norm > 5.0:
                m_rot *= 5.0 / m_norm
            tau_task = J_pos.T @ f_pos + J_rot.T @ m_rot
            tau_null = -float(cfg.null_kd) * dq_arr
            tau_cor = np.zeros(6, dtype=np.float64)
            tau_g_trim_eff = np.zeros(6, dtype=np.float64)
            pos_err = np.zeros(3, dtype=np.float64)
            rot_err = np.zeros(3, dtype=np.float64)
            q_err_max_deg = 0.0
            ramp = 1.0
        else:
            self._ramp_elapsed_s = min(self._ramp_duration_s, self._ramp_elapsed_s + dt)
            ramp = min(1.0, self._ramp_elapsed_s / max(self._ramp_duration_s, 1e-3))

            eq_pos_safe = self.eq_pos_m.copy()
            if ws_min_m is not None and ws_max_m is not None:
                eq_pos_safe = np.clip(eq_pos_safe, ws_min_m, ws_max_m)

            raw_pos_err = eq_pos_safe - tcp_pos
            en_raw = float(np.linalg.norm(raw_pos_err))
            # Distance-faded passivity gate on sub-Coulomb friction assist (zero inside <=20mm)
            dist_gate = min(1.0, max(0.0, (en_raw - 0.020) / 0.025))
            tau_fric = tau_fric * dist_gate

            pos_err = raw_pos_err
            if en_raw > float(cfg.max_pos_err_m):
                pos_err = pos_err * (float(cfg.max_pos_err_m) / en_raw)

            R_err = self.eq_rot @ tcp_rot.T
            rot_err = np.asarray(pin.log3(R_err), dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(rot_err)):
                rot_err = np.zeros(3, dtype=np.float64)
            rot_err_norm = float(np.linalg.norm(rot_err))
            if rot_err_norm > float(cfg.max_rot_err_rad):
                rot_err = rot_err * (float(cfg.max_rot_err_rad) / rot_err_norm)

            q_err = self.eq_q_rad - q_arr
            q_err_max_deg = math.degrees(float(np.max(np.abs(q_err))))

            k_pos_nom = np.clip(np.asarray(cfg.k_pos_xyz, dtype=np.float64), 0.0, 400.0)
            k_rot_nom = np.clip(np.asarray(cfg.k_rot_rpy, dtype=np.float64), 0.0, 30.0)
            k_pos_eff = ramp * k_pos_nom
            k_rot_eff = ramp * k_rot_nom

            d_pos_cfg = np.clip(np.asarray(cfg.d_pos_xyz, dtype=np.float64), 0.0, 80.0)
            d_rot_cfg = np.clip(np.asarray(cfg.d_rot_rpy, dtype=np.float64), 0.0, 6.0)
            if cfg.use_damping_ratio:
                M_inv = np.linalg.inv(M + 1e-4 * np.eye(6))
                lam_pos = np.linalg.inv(J_pos @ M_inv @ J_pos.T + 2e-3 * np.eye(3))
                lam_rot = np.linalg.inv(J_rot @ M_inv @ J_rot.T + 5e-3 * np.eye(3))
                m_eff = np.clip(np.diag(lam_pos), 0.4, 6.0)
                I_eff = np.clip(np.diag(lam_rot), 0.008, 0.25)
                zeta = float(cfg.damping_ratio)
                d_pos_eff = np.array(
                    [
                        2.0 * zeta * math.sqrt(float(k_pos_eff[i]) * float(m_eff[i]))
                        if k_pos_nom[i] > 1e-3
                        else float(d_pos_cfg[i])
                        for i in range(3)
                    ],
                    dtype=np.float64,
                )
                d_rot_eff = np.array(
                    [
                        2.0 * zeta * math.sqrt(float(k_rot_eff[i]) * float(I_eff[i]))
                        if k_rot_nom[i] > 1e-3
                        else float(d_rot_cfg[i])
                        for i in range(3)
                    ],
                    dtype=np.float64,
                )
            else:
                d_pos_eff = d_pos_cfg
                d_rot_eff = d_rot_cfg

            f_ff = np.clip(np.asarray(cfg.force_ff_xyz, dtype=np.float64), -20.0, 20.0)
            if tcp_pos[2] <= float(table_z_m) + 0.025 and f_ff[2] < 0.0:
                f_ff[2] = 0.0

            pos_active = (k_pos_nom > 1e-3).astype(np.float64)
            rot_active = (k_rot_nom > 1e-3).astype(np.float64)
            all_cart_active = bool(np.all(pos_active > 0.5) and np.all(rot_active > 0.5))
            ra = ramp * max(0.0, min(2.0, float(cfg.return_assist_scale)))

            # Passive inner-zone potential well (strictly conservative centering assist)
            pos_err_act = pos_err * pos_active
            en_act = float(np.linalg.norm(pos_err_act))
            if ra > 1e-4 and en_act > 1e-6:
                f_well = (2.4 * ra) * math.tanh(en_act / 0.025) * (pos_err_act / en_act)
            else:
                f_well = np.zeros(3, dtype=np.float64)

            rot_err_act = rot_err * rot_active
            rn_act = float(np.linalg.norm(rot_err_act))
            if ra > 1e-4 and rn_act > 1e-6:
                m_well = (0.40 * ra) * math.tanh(rn_act / 0.10) * (rot_err_act / rn_act)
            else:
                m_well = np.zeros(3, dtype=np.float64)

            if ra > 1e-4 and all_cart_active:
                tau_j_well = (ra * self._j_boost_base_nm) * np.tanh(q_err / 0.12)
            else:
                tau_j_well = np.zeros(6, dtype=np.float64)

            # Deadzone-protected, velocity-gated, capture-zone-limited return-assist integrator
            vn = float(np.linalg.norm(v_pos))
            wn = float(np.linalg.norm(w_rot))
            db_p = 0.003
            db_r = 0.014
            db_q = 0.018

            if ra > 1e-4 and en_act > db_p and en_act < 0.075 and vn < 0.09:
                w = 1.0 / (1.0 + (vn / 0.03) ** 2)
                self._int_pos_n += dt * w * (80.0 * ra) * pos_err_act * ((en_act - db_p) / en_act)
            elif en_act >= 0.075 or ra <= 1e-4:
                self._int_pos_n *= math.exp(-dt / 0.25)
            for ax in range(3):
                if pos_err_act[ax] * self._int_pos_n[ax] < 0.0 and abs(float(pos_err_act[ax])) > db_p:
                    self._int_pos_n[ax] *= math.exp(-dt / 0.08)
            self._int_pos_n *= pos_active
            int_f_cap = min(10.0, 8.0 * max(1.0, ra))
            int_fn = float(np.linalg.norm(self._int_pos_n))
            if int_fn > int_f_cap and int_fn > 1e-6:
                self._int_pos_n *= int_f_cap / int_fn

            if ra > 1e-4 and rn_act > db_r and rn_act < 0.45 and wn < 0.40:
                w_r = 1.0 / (1.0 + (wn / 0.12) ** 2)
                self._int_rot_nm += dt * w_r * (5.5 * ra) * rot_err_act * ((rn_act - db_r) / rn_act)
            elif rn_act >= 0.45 or ra <= 1e-4:
                self._int_rot_nm *= math.exp(-dt / 0.25)
            for ax in range(3):
                if rot_err_act[ax] * self._int_rot_nm[ax] < 0.0 and abs(float(rot_err_act[ax])) > db_r:
                    self._int_rot_nm[ax] *= math.exp(-dt / 0.08)
            self._int_rot_nm *= rot_active
            int_m_cap = min(1.6, 1.2 * max(1.0, ra))
            int_mn = float(np.linalg.norm(self._int_rot_nm))
            if int_mn > int_m_cap and int_mn > 1e-6:
                self._int_rot_nm *= int_m_cap / int_mn

            if not all_cart_active:
                self._int_joint_nm[:] = 0.0
            elif ra <= 1e-4:
                self._int_joint_nm *= math.exp(-dt / 0.25)
            else:
                for k in range(6):
                    ae = abs(float(q_err[k]))
                    av = abs(float(dq_arr[k]))
                    if ae > db_q and ae < 0.35 and av < 0.22:
                        w_j = 1.0 / (1.0 + (av / 0.07) ** 2)
                        self._int_joint_nm[k] += dt * w_j * (2.6 * ra) * math.copysign(ae - db_q, float(q_err[k]))
                    elif ae >= 0.35:
                        self._int_joint_nm[k] *= math.exp(-dt / 0.25)
                    if q_err[k] * self._int_joint_nm[k] < 0.0 and ae > db_q:
                        self._int_joint_nm[k] *= math.exp(-dt / 0.08)
                self._int_joint_nm = np.clip(self._int_joint_nm, -self._int_joint_max_nm, self._int_joint_max_nm)

            f_pos = k_pos_eff * pos_err - d_pos_eff * v_pos + ramp * f_ff + f_well + self._int_pos_n
            f_norm = float(np.linalg.norm(f_pos))
            if f_norm > 30.0:
                f_pos *= 30.0 / f_norm

            m_rot = k_rot_eff * rot_err - d_rot_eff * w_rot + m_well + self._int_rot_nm
            m_norm = float(np.linalg.norm(m_rot))
            if m_norm > 6.0:
                m_rot *= 6.0 / m_norm

            tau_task = J_pos.T @ f_pos + J_rot.T @ m_rot + tau_j_well + self._int_joint_nm
            tau_g_trim_eff = ramp * self._tau_grav_trim

            # Dynamically consistent nullspace + bounded posture regularization
            M_inv_n = np.linalg.inv(M + 1e-4 * np.eye(6))
            if float(np.max(k_rot_nom)) < 1e-3:
                lam_inv = J_pos @ M_inv_n @ J_pos.T + 1e-3 * np.eye(3)
                J_bar = M_inv_n @ J_pos.T @ np.linalg.inv(lam_inv)
                N_T = np.eye(6) - J_pos.T @ J_bar.T
                tau_null = N_T @ (ramp * float(cfg.null_kp) * q_err - float(cfg.null_kd) * dq_arr)
            else:
                lam_inv6 = J @ M_inv_n @ J.T + 3e-3 * np.eye(6)
                J_bar6 = M_inv_n @ J.T @ np.linalg.inv(lam_inv6)
                N_T6 = np.eye(6) - J.T @ J_bar6.T
                posture_err = ramp * float(cfg.null_kp) * q_err - float(cfg.null_kd) * dq_arr
                tau_null = np.clip(N_T6 @ posture_err, -4.5, 4.5)

            tau_cor = np.clip(float(cfg.coriolis_scale) * c_dq, -4.0, 4.0)

        # Common L0 physical safety cushions (joint soft limits, tabletop floor, radial reach)
        tau_limit = np.zeros(6, dtype=np.float64)
        if q_min is not None and q_max is not None:
            margin = 0.10
            for i in range(6):
                if q_arr[i] < float(q_min[i]) + margin:
                    pen = (float(q_min[i]) + margin) - float(q_arr[i])
                    tau_limit[i] = 28.0 * pen - 2.0 * min(0.0, float(dq_arr[i]))
                elif q_arr[i] > float(q_max[i]) - margin:
                    pen = float(q_arr[i]) - (float(q_max[i]) - margin)
                    tau_limit[i] = -28.0 * pen - 2.0 * max(0.0, float(dq_arr[i]))

        tau_floor = np.zeros(6, dtype=np.float64)
        z_floor = float(table_z_m) + 0.025
        if float(tcp_pos[2]) < z_floor and float(np.max(np.abs(q_arr))) > 0.15:
            f_up = np.array([0.0, 0.0, min(14.0, 200.0 * (z_floor - float(tcp_pos[2])))], dtype=np.float64)
            tau_floor = J_pos.T @ f_up

        tau_ws = np.zeros(6, dtype=np.float64)
        if ws_max_radius_m is not None:
            r_xy = float(math.hypot(float(tcp_pos[0]), float(tcp_pos[1])))
            if r_xy > float(ws_max_radius_m) and r_xy > 1e-4:
                excess = r_xy - float(ws_max_radius_m)
                f_in = min(14.0, 180.0 * excess)
                f_rad = np.array([-f_in * float(tcp_pos[0]) / r_xy, -f_in * float(tcp_pos[1]) / r_xy, 0.0])
                tau_ws = J_pos.T @ f_rad

        tau_raw = tau_task + tau_null + tau_limit + tau_floor + tau_ws + tau_cor + tau_g + tau_g_trim_eff + tau_fric
        tau_clipped = np.clip(tau_raw, -self.tau_limits, self.tau_limits)
        saturated = bool(np.any(np.abs(tau_raw) > self.tau_limits - 1e-6))

        if not self._has_last_tau:
            self._last_tau = np.clip(tau_g, -self.tau_limits, self.tau_limits).copy()
            self._has_last_tau = True
        max_step = self._max_tau_slew_nm_s * dt
        tau_total = self._last_tau + np.clip(tau_clipped - self._last_tau, -max_step, max_step)
        self._last_tau = tau_total.copy()

        kd_motor = self._base_joint_kd * float(cfg.joint_kd_scale)
        telem = CartesianImpedanceTelemetry(
            eq_pos_m=(float(self.eq_pos_m[0]), float(self.eq_pos_m[1]), float(self.eq_pos_m[2])),
            eq_quat_wxyz=_mat3_to_quat_wxyz(self.eq_rot),
            cur_pos_m=(float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2])),
            cur_quat_wxyz=_mat3_to_quat_wxyz(tcp_rot),
            pos_err_m=(float(pos_err[0]), float(pos_err[1]), float(pos_err[2])),
            rot_err_rad=(float(rot_err[0]), float(rot_err[1]), float(rot_err[2])),
            pos_err_norm_m=float(np.linalg.norm(pos_err)),
            rot_err_norm_rad=float(np.linalg.norm(rot_err)),
            f_cart_n=(float(f_pos[0]), float(f_pos[1]), float(f_pos[2])),
            m_cart_nm=(float(m_rot[0]), float(m_rot[1]), float(m_rot[2])),
            d_pos_eff=(float(d_pos_eff[0]), float(d_pos_eff[1]), float(d_pos_eff[2])),
            d_rot_eff=(float(d_rot_eff[0]), float(d_rot_eff[1]), float(d_rot_eff[2])),
            k_pos_eff=(float(k_pos_eff[0]), float(k_pos_eff[1]), float(k_pos_eff[2])),
            k_rot_eff=(float(k_rot_eff[0]), float(k_rot_eff[1]), float(k_rot_eff[2])),
            kd_motor=[round(float(x), 4) for x in kd_motor],
            tau_imp_nm=[round(float(x), 4) for x in tau_total],
            tau_soft_limits_nm=[round(float(x), 3) for x in self.tau_limits],
            dq_act_rad_s=[round(float(x), 4) for x in dq_arr],
            f_int_n=(float(self._int_pos_n[0]), float(self._int_pos_n[1]), float(self._int_pos_n[2])),
            m_int_nm=(float(self._int_rot_nm[0]), float(self._int_rot_nm[1]), float(self._int_rot_nm[2])),
            tau_int_joint_nm=[round(float(x), 4) for x in self._int_joint_nm],
            tau_grav_trim_nm=[round(float(x), 4) for x in tau_g_trim_eff],
            q_err_max_deg=float(q_err_max_deg),
            ramp_alpha=float(ramp),
            saturated=saturated,
        )
        self.last_telemetry = telem
        return tau_total, kd_motor, telem
