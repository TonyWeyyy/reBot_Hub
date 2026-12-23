"""Battle-tested B601-RS MIT v15 real-time control primitives (P0-P4).

Distilled and upgraded from ``rebot_CV_control/rebot_B601_rs_palm_follow_grasp/rs_controller.py``:
- P0: Sliding-window CAN fault tolerance (CanFaultMonitor)
- P1: Velocity feedforward dq_des + FOH backward interpolation + 40 ms exponential watchdog
- P3: Thread-isolated Pinocchio gravity feedforward with cradle_zero_fade & reach gain scheduling
- P4: M6 active tracking/torque SafetySupervisor latch + 4-stage MOS thermal protection
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from rebot_contracts import (
    HARD_MAX_DYN_FF_TAU_NM,
    HARD_MAX_FRIC_ASSIST_SCALE,
    HARD_MAX_FRICTION_COULOMB_NM,
    HARD_MAX_FRICTION_VISCOUS_NMS,
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_GRAVITY_TAU_NM,
    HARD_MAX_PAYLOAD_DELTA_INERTIAL,
    HARD_MAX_STATIC_BASE_PARAM,
    HARD_MAX_STATIC_DELTA_PARAM,
    HARD_MAX_STATIC_DELTA_TAU_NM,
    HARD_MOTOR_PEAK_TAU_NM,
    HARD_RS00_KD_RANGE,
    HARD_RS00_KP_RANGE,
    HARD_RS06_KD_RANGE,
    HARD_RS06_KP_RANGE,
    MITv15Config,
)

ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


class CanFaultMonitor:
    """Sliding-window CAN failure monitor preventing mid-air single-frame drop faults."""

    def __init__(self, window_s: float, control_hz: float) -> None:
        rate = float(control_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("control_hz must be finite and positive")
        self.threshold = max(2, int(round(float(window_s) * rate)))
        self.consecutive = 0
        self.max_consecutive = 0
        self.total_failures = 0
        self.total_success = 0

    def record_success(self) -> None:
        self.consecutive = 0
        self.total_success += 1

    def record_failure(self) -> bool:
        self.consecutive += 1
        self.total_failures += 1
        self.max_consecutive = max(self.max_consecutive, self.consecutive)
        return self.consecutive >= self.threshold


def compute_p1_mit_step(
    target: float,
    command: float,
    dq_target: float,
    dq_prev_send: float,
    max_speed: float,
    period: float,
    elapsed: float,
    *,
    vel_ff_enable: bool,
    vel_ff_scale: float,
    foh_enable: bool,
    foh_upper_dt_s: float,
    watchdog_s: float,
    watchdog_tau_s: float,
    lpf_tau_s: float,
    mit_vel_mode: bool,
) -> tuple[float, float, bool]:
    """Single-joint MIT step with FOH backward interpolation and exponential velocity watchdog."""
    max_step = max_speed * period
    if not mit_vel_mode or not vel_ff_enable:
        error = target - command
        step = max(-max_step, min(max_step, error))
        return command + step, 0.0, False

    watchdog_active = elapsed > watchdog_s
    if watchdog_active:
        decay = math.exp(-(elapsed - watchdog_s) / max(watchdog_tau_s, 1e-4))
        dq_eff = dq_target * decay
        if abs(dq_eff) < 1e-3:
            dq_eff = 0.0
    else:
        dq_eff = dq_target

    dq_clamped = max(-max_speed, min(max_speed, dq_eff))

    # FOH backward interpolation (never extrapolates past target)
    if foh_enable:
        rem = max(0.0, foh_upper_dt_s - max(0.0, elapsed))
        q_interp = target - dq_clamped * rem
    else:
        q_interp = target

    err_total = target - command
    err_interp = q_interp - command

    # Direction conflict or stale arrival guard
    if (abs(err_total) > 0.0035 and dq_clamped * err_total < 0.0) or (
        elapsed > 1.5 * foh_upper_dt_s and abs(err_total) < 1e-4
    ):
        dq_raw = 0.0
    else:
        dq_raw = dq_clamped * max(0.0, min(1.0, vel_ff_scale))

    if lpf_tau_s > 1e-6:
        alpha = period / (lpf_tau_s + period)
        dq_send = dq_prev_send + alpha * (dq_raw - dq_prev_send)
    else:
        dq_send = dq_raw

    dq_send = max(-max_speed, min(max_speed, dq_send))
    step = max(-max_step, min(max_step, err_interp))
    return command + step, dq_send, watchdog_active


class PinocchioDynamicsModel:
    """Thread-safe Pinocchio kinematics + dynamics model with isolated gravity computation."""

    def __init__(
        self,
        urdf_path: str | Path,
        tcp_frame: str = "gripper_end",
        joint_offset_rad: list[float] | None = None,
        extra_payload_mass_kg: float = 0.0,
        extra_payload_com_link6_m: list[float] | None = None,
        asset_hash: str = "",
    ) -> None:
        self._lock = threading.Lock()
        self.asset_hash = str(asset_hash or "")
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])

        # Prevent double-counting payload mass if URDF was assembled with explicit `attach_*` links
        self._embedded_payload = any(
            str(getattr(fr, "name", "")).startswith("attach_") for fr in self.model.frames
        )
        effective_extra_mass = 0.0 if self._embedded_payload else float(extra_payload_mass_kg)
        self.effective_extra_payload_mass_kg = effective_extra_mass
        if effective_extra_mass > 1e-6:
            com = np.asarray(extra_payload_com_link6_m or [0.0, 0.0, 0.0], dtype=np.float64)
            jid6 = self.model.getJointId(ARM_JOINT_NAMES[-1])
            inertia = pin.Inertia(effective_extra_mass, com, np.zeros((3, 3), dtype=np.float64))
            self.model.appendBodyToJoint(jid6, inertia, pin.SE3.Identity())

        self.data = self.model.createData()
        self.joint_offset = np.asarray(joint_offset_rad or [0.0] * 6, dtype=np.float64)
        self._idx_q = [self.model.joints[self.model.getJointId(n)].idx_q for n in ARM_JOINT_NAMES]
        self._idx_v = [self.model.joints[self.model.getJointId(n)].idx_v for n in ARM_JOINT_NAMES]
        self._tcp_frame_id = self.model.getFrameId(tcp_frame)
        self._link6_frame_id = (
            self.model.getFrameId("link6") if self.model.existFrame("link6") else self._tcp_frame_id
        )

        # Expose motor-space joint limits (q_motor = q_urdf - joint_offset)
        self.q_min = (
            np.array([float(self.model.lowerPositionLimit[i]) for i in self._idx_q], dtype=np.float64)
            - self.joint_offset
        )
        self.q_max = (
            np.array([float(self.model.upperPositionLimit[i]) for i in self._idx_q], dtype=np.float64)
            - self.joint_offset
        )

        # Static gravity regressor columns [m, m*cx, m*cy, m*cz] for every body (joint 1..njoints-1)
        n_bodies = self.model.njoints - 1
        self._static_cols = [b * 10 + k for b in range(n_bodies) for k in range(4)]
        self.n_static_params = 4 * n_bodies
        self._v_zero = np.zeros(self.model.nv, dtype=np.float64)

        # Canonical 6-DOF reduced arm model (locks gripper/tool joints into link6 so static/dynamic base params
        # are 100% isomorphic with 6-DOF URDFs and rebot_parameter_identify .npz artifacts)
        lock_jids = [jid for jid in range(1, self.model.njoints) if self.model.names[jid] not in ARM_JOINT_NAMES]
        if lock_jids:
            self._arm6_model = pin.buildReducedModel(
                self.model, lock_jids, np.zeros(self.model.nq, dtype=np.float64)
            )
        else:
            self._arm6_model = self.model.copy()
        self._arm6_model.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        self._arm6_data = self._arm6_model.createData()
        self._arm6_idx_q = [self._arm6_model.joints[self._arm6_model.getJointId(n)].idx_q for n in ARM_JOINT_NAMES]
        self._arm6_idx_v = [self._arm6_model.joints[self._arm6_model.getJointId(n)].idx_v for n in ARM_JOINT_NAMES]
        self._arm6_static_cols = [b * 10 + k for b in range(6) for k in range(4)]
        self._arm6_v_zero = np.zeros(self._arm6_model.nv, dtype=np.float64)

        # Optional Stage-2 physically feasible identified inertial model (clones _arm6_model when active)
        self._id_arm6_model: pin.Model | None = None
        self._id_arm6_data: pin.Data | None = None
        self._id_pi_phys_hash: str = ""
        self._active_cfg: MITv15Config | None = None

        self._grav_prev = np.zeros(6, dtype=np.float64)
        self._ramp_elapsed_s = 0.0

    def nominal_static_params(self) -> np.ndarray:
        """Nominal URDF static inertial vector [m, m*cx, m*cy, m*cz] per body (local joint frame)."""
        out: list[float] = []
        for jid in range(1, self.model.njoints):
            inert = self.model.inertias[jid]
            lever = np.asarray(inert.lever, dtype=np.float64)
            out.extend([float(inert.mass), *(float(inert.mass) * lever).tolist()])
        return np.asarray(out, dtype=np.float64)

    def static_gravity_regressor(self, q6: np.ndarray) -> np.ndarray:
        """Exact (6, 4*n_bodies) static gravity regressor so that gravity(q) == Y(q) @ nominal_static_params()."""
        with self._lock:
            q_full = self._to_q_full(q6)
            Y = pin.computeJointTorqueRegressor(self.model, self.data, q_full, self._v_zero, self._v_zero)
            out = np.asarray(Y, dtype=np.float64)[np.ix_(self._idx_v, self._static_cols)].copy()
        out[0, :] = 0.0
        return out

    def resolve_static_delta(self, delta: list[float] | np.ndarray | None, delta_hash: str = "") -> np.ndarray | None:
        """Validate a static delta vector against model size, finiteness, magnitude and compiled URDF hash."""
        if delta is None:
            return None
        arr = np.asarray(delta, dtype=np.float64).reshape(-1)
        if arr.size != self.n_static_params or arr.size == 0:
            return None
        if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > HARD_MAX_STATIC_DELTA_PARAM:
            return None
        h = str(delta_hash or "")
        if self.asset_hash and h != self.asset_hash:
            return None
        if float(np.max(np.abs(arr))) < 1e-9:
            return None
        return arr

    def static_delta_tau(self, q6: np.ndarray, delta_vec: np.ndarray) -> np.ndarray:
        """Clipped per-joint torque contribution of a validated static delta."""
        tau = self.static_gravity_regressor(q6) @ delta_vec
        cap = np.asarray(HARD_MAX_STATIC_DELTA_TAU_NM, dtype=np.float64)
        tau = np.clip(tau, -cap, cap)
        tau[0] = 0.0
        return tau

    def _to_q6_arm_urdf(self, q6: np.ndarray) -> np.ndarray:
        q_in = np.asarray(q6, dtype=np.float64).reshape(6)
        q_full = np.zeros(self._arm6_model.nq, dtype=np.float64)
        for i in range(6):
            q_full[self._arm6_idx_q[i]] = float(q_in[i]) + float(self.joint_offset[i])
        return q_full

    def _to_v6_arm_urdf(self, dq6: np.ndarray) -> np.ndarray:
        v_in = np.asarray(dq6, dtype=np.float64).reshape(6)
        v_full = np.zeros(self._arm6_model.nv, dtype=np.float64)
        for i in range(6):
            v_full[self._arm6_idx_v[i]] = float(v_in[i])
        return v_full

    def arm6_nominal_inertial_params(self) -> np.ndarray:
        """Nominal 60-dim inertial parameters [m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz] for 6 reduced bodies."""
        with self._lock:
            return np.concatenate(
                [np.asarray(self._arm6_model.inertias[jid].toDynamicParameters(), dtype=np.float64) for jid in range(1, 7)]
            )

    def arm6_static_gravity_regressor(self, q6: np.ndarray) -> np.ndarray:
        """Canonical (6, 24) static gravity regressor on the 6-DOF reduced arm model."""
        with self._lock:
            q_u = self._to_q6_arm_urdf(q6)
            Y = pin.computeJointTorqueRegressor(
                self._arm6_model, self._arm6_data, q_u, self._arm6_v_zero, self._arm6_v_zero
            )
            out = np.asarray(Y, dtype=np.float64)[np.ix_(self._arm6_idx_v, self._arm6_static_cols)].copy()
        out[0, :] = 0.0
        return out

    def arm6_dynamic_regressor(self, q6: np.ndarray, dq6: np.ndarray, ddq6: np.ndarray) -> np.ndarray:
        """Canonical (6, 60) full dynamic regressor on the 6-DOF reduced arm model."""
        with self._lock:
            q_u = self._to_q6_arm_urdf(q6)
            dq_u = self._to_v6_arm_urdf(dq6)
            ddq_u = self._to_v6_arm_urdf(ddq6)
            Y = pin.computeJointTorqueRegressor(self._arm6_model, self._arm6_data, q_u, dq_u, ddq_u)
            return np.asarray(Y, dtype=np.float64)[self._arm6_idx_v, :].copy()

    def arm6_model_copy(self) -> pin.Model:
        """Return a thread-safe copy of the 6-DOF reduced Pinocchio model."""
        with self._lock:
            m = self._arm6_model.copy()
            m.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
            return m

    def resolve_static_base(
        self,
        cols: list[int] | np.ndarray | None,
        params: list[float] | np.ndarray | None,
        offset_nm: list[float] | np.ndarray | None,
        base_hash: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Validate canonical 6-DOF CPQR static gravity base parameters against bounds and URDF hash."""
        if cols is None or params is None:
            return None
        col_arr = np.asarray(cols, dtype=int).reshape(-1)
        par_arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if col_arr.size == 0 or col_arr.size > 24 or col_arr.size != par_arr.size:
            return None
        if np.any(col_arr < 0) or np.any(col_arr >= 24):
            return None
        if not np.all(np.isfinite(par_arr)) or float(np.max(np.abs(par_arr))) > HARD_MAX_STATIC_BASE_PARAM:
            return None
        h = str(base_hash or "")
        if self.asset_hash and h != self.asset_hash:
            return None
        off = np.zeros(6, dtype=np.float64)
        if offset_nm is not None:
            o_raw = np.asarray(offset_nm, dtype=np.float64).reshape(-1)[:6]
            if o_raw.size:
                off[: o_raw.size] = np.where(np.isfinite(o_raw), o_raw, 0.0)
        cap_b = np.asarray(HARD_MAX_GRAVITY_BIAS_NM, dtype=np.float64)
        off = np.clip(off, -cap_b, cap_b)
        off[0] = 0.0
        return col_arr, par_arr, off

    def eval_static_base_gravity(
        self,
        q6: np.ndarray,
        cfg: MITv15Config,
        *,
        scale_override: list[float] | np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Evaluate Stage-1 CPQR static base gravity torque (without ramp/cradle fade); returns None if inactive."""
        if getattr(cfg, "gravity_model_mode", "legacy") != "static_base_v2":
            return None
        resolved = self.resolve_static_base(
            getattr(cfg, "gravity_static_base_cols", None),
            getattr(cfg, "gravity_static_base_params", None),
            getattr(cfg, "gravity_static_base_offset_nm", None),
            str(getattr(cfg, "gravity_static_base_hash", "") or ""),
        )
        if resolved is None:
            return None
        cols, params, off = resolved
        Yg = self.arm6_static_gravity_regressor(q6)
        tau_raw = Yg[:, cols] @ params
        if scale_override is not None:
            s_arr = np.asarray(scale_override, dtype=np.float64).reshape(-1)[:6]
            if s_arr.size < 6:
                s_arr = np.pad(s_arr, (0, 6 - s_arr.size), constant_values=1.0)
        else:
            s_arr = np.asarray(cfg.gravity_ff_scale[:6], dtype=np.float64)
        s_arr = np.where(np.isfinite(s_arr), s_arr, 1.0)
        tau = tau_raw * s_arr + off
        tau[0] = 0.0
        if not np.all(np.isfinite(tau)):
            return None
        return tau

    def eval_calibrated_static_gravity(
        self,
        q6: np.ndarray,
        cfg: MITv15Config,
    ) -> np.ndarray | None:
        """Evaluate active Stage-1 static gravity (static_base_v2 OR legacy base_delta_v1/scale/bias).

        Returns None when no Stage-1 calibration is active (so default nominal CAD models stay exact).
        """
        tau_v2 = self.eval_static_base_gravity(q6, cfg)
        if tau_v2 is not None:
            return tau_v2
        sd_vec = self.resolve_static_delta(
            getattr(cfg, "gravity_static_delta", None),
            str(getattr(cfg, "gravity_static_delta_hash", "") or ""),
        )
        pdelta = np.asarray(getattr(cfg, "gravity_payload_delta_inertial", [0.0] * 4), dtype=np.float64).reshape(-1)[:4]
        if pdelta.size < 4:
            pdelta = np.pad(pdelta, (0, 4 - pdelta.size), constant_values=0.0)
        pdelta = np.where(np.isfinite(pdelta), pdelta, 0.0)
        bias = np.asarray(getattr(cfg, "gravity_ff_bias_nm", [0.0] * 6), dtype=np.float64).reshape(-1)[:6]
        if bias.size < 6:
            bias = np.pad(bias, (0, 6 - bias.size), constant_values=0.0)
        bias = np.where(np.isfinite(bias), bias, 0.0)
        scale = np.asarray(getattr(cfg, "gravity_ff_scale", [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]), dtype=np.float64).reshape(-1)[:6]
        if scale.size < 6:
            scale = np.pad(scale, (0, 6 - scale.size), constant_values=1.0)
        scale = np.where(np.isfinite(scale), scale, 1.0)

        legacy_active = bool(
            sd_vec is not None
            or float(np.max(np.abs(pdelta))) > 1e-6
            or float(np.max(np.abs(bias[1:5]))) > 1e-6
            or float(np.max(np.abs(scale[1:5] - 1.0))) > 1e-4
        )
        if not legacy_active:
            return None

        g_raw = self.gravity(q6)
        if not np.all(np.isfinite(g_raw)):
            return None
        tau_static = self.static_delta_tau(q6, sd_vec) if sd_vec is not None else np.zeros(6, dtype=np.float64)
        if not np.all(np.isfinite(tau_static)):
            tau_static = np.zeros(6, dtype=np.float64)
        hard_pdelta_cap = np.asarray(HARD_MAX_PAYLOAD_DELTA_INERTIAL, dtype=np.float64)
        pdelta = np.clip(pdelta, -hard_pdelta_cap, hard_pdelta_cap)
        if float(np.max(np.abs(pdelta))) > 1e-6:
            tau_delta = self.payload_gravity_regressor(q6) @ pdelta
            tau_delta[0] = 0.0
        else:
            tau_delta = np.zeros(6, dtype=np.float64)
        hard_bias_cap = np.asarray(HARD_MAX_GRAVITY_BIAS_NM, dtype=np.float64)
        bias = np.clip(bias, -hard_bias_cap, hard_bias_cap)
        bias[0] = 0.0
        tau = (g_raw + tau_static) * scale + tau_delta + bias
        tau[0] = 0.0
        if not np.all(np.isfinite(tau)):
            return None
        return tau

    @staticmethod
    def _validate_pi_phys_spd(pi_phys: np.ndarray, min_eig: float = 1e-7) -> bool:
        """Verify 60-dim inertial parameters define strictly positive-definite 4x4 pseudo-inertia matrices."""
        arr = np.asarray(pi_phys, dtype=np.float64).reshape(-1)
        if arr.size != 60 or not np.all(np.isfinite(arr)):
            return False
        for i in range(6):
            m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz = arr[10 * i : 10 * (i + 1)]
            if m <= 1e-4 or m > 20.0:
                return False
            half_tr = 0.5 * (Ixx + Iyy + Izz)
            J = np.array(
                [
                    [half_tr - Ixx, -Ixy, -Ixz, hx],
                    [-Ixy, half_tr - Iyy, -Iyz, hy],
                    [-Ixz, -Iyz, half_tr - Izz, hz],
                    [hx, hy, hz, m],
                ],
                dtype=np.float64,
            )
            if float(np.linalg.eigvalsh(0.5 * (J + J.T))[0]) <= min_eig:
                return False
        return True

    def apply_identified_inertias(self, pi_phys: list[float] | np.ndarray | None, pi_hash: str = "") -> bool:
        """Load validated Stage-2 60-dim pi_phys into an isolated SPD 6-DOF Pinocchio model."""
        if pi_phys is None:
            with self._lock:
                self._id_arm6_model = None
                self._id_arm6_data = None
                self._id_pi_phys_hash = ""
            return False
        arr = np.asarray(pi_phys, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            with self._lock:
                self._id_arm6_model = None
                self._id_arm6_data = None
                self._id_pi_phys_hash = ""
            return False
        h = str(pi_hash or "")
        if self.asset_hash and h != self.asset_hash:
            with self._lock:
                self._id_arm6_model = None
                self._id_arm6_data = None
                self._id_pi_phys_hash = ""
            return False
        if not self._validate_pi_phys_spd(arr):
            return False
        with self._lock:
            id_model = self._arm6_model.copy()
            id_model.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
            for idx in range(6):
                id_model.inertias[idx + 1] = pin.Inertia.FromDynamicParameters(arr[10 * idx : 10 * (idx + 1)])
            self._id_arm6_model = id_model
            self._id_arm6_data = id_model.createData()
            self._id_pi_phys_hash = h
        return True

    def sync_runtime_dynamics_config(self, cfg: MITv15Config) -> None:
        """Synchronize cached runtime config and Stage-2 identified inertia model."""
        self._active_cfg = cfg
        if getattr(cfg, "dynamics_identified_enable", False) and getattr(cfg, "dynamics_pi_phys", None):
            ok = self.apply_identified_inertias(
                cfg.dynamics_pi_phys, str(getattr(cfg, "dynamics_pi_phys_hash", "") or "")
            )
            if not ok:
                self.apply_identified_inertias(None)
        else:
            self.apply_identified_inertias(None)

    def has_active_identified_inertias(self) -> bool:
        with self._lock:
            return bool(
                self._id_arm6_model is not None
                and self._active_cfg is not None
                and getattr(self._active_cfg, "dynamics_identified_enable", False)
            )

    def compute_free_teach_friction_assist(self, dq6: np.ndarray, cfg: MITv15Config) -> np.ndarray:
        """Optional smoothed Coulomb drag assist for FREE_TEACH (skips vertical J1 to avoid limit-cycle chatter)."""
        scale = min(max(0.0, float(getattr(cfg, "free_teach_fric_assist_scale", 0.0))), HARD_MAX_FRIC_ASSIST_SCALE)
        if scale <= 1e-6:
            return np.zeros(6, dtype=np.float64)
        fc = np.maximum(np.asarray(getattr(cfg, "dynamics_coulomb_nm", [0.0] * 6)[:6], dtype=np.float64), 0.0)
        fc = np.where(np.isfinite(fc), fc, 0.0)
        v0 = max(0.02, float(getattr(cfg, "free_teach_fric_v0_rad_s", 0.10)))
        dq_arr = np.asarray(dq6, dtype=np.float64).reshape(6)
        dq_arr = np.where(np.isfinite(dq_arr), dq_arr, 0.0)
        tau = scale * fc * np.tanh(dq_arr / v0)
        tau[0] = 0.0
        return np.clip(tau, -1.0, 1.0)

    def compute_traj_dynamic_ff(
        self,
        q6: np.ndarray,
        dq_des: np.ndarray,
        ddq_des: np.ndarray,
        cfg: MITv15Config,
        *,
        enable_override: bool | None = None,
        dyn_scale_override: float | None = None,
    ) -> np.ndarray:
        """Compute Stage-2 inertia/Coriolis + friction feedforward for TRAJ_TRACK within HARD_MAX_DYN_FF_TAU_NM."""
        enabled = bool(getattr(cfg, "traj_dyn_ff_enable", False)) if enable_override is None else bool(enable_override)
        if not enabled:
            return np.zeros(6, dtype=np.float64)
        q_arr = np.asarray(q6, dtype=np.float64).reshape(6)
        dq_arr = np.asarray(dq_des, dtype=np.float64).reshape(6)
        ddq_arr = np.asarray(ddq_des, dtype=np.float64).reshape(6)
        if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(dq_arr)) and np.all(np.isfinite(ddq_arr))):
            return np.zeros(6, dtype=np.float64)

        raw_dyn_scale = float(getattr(cfg, "traj_dyn_ff_scale", 0.85)) if dyn_scale_override is None else float(dyn_scale_override)
        dyn_scale = min(max(0.0, raw_dyn_scale), 1.0)
        fric_scale = min(max(0.0, float(getattr(cfg, "traj_fric_ff_scale", 0.35))), 0.60)
        tau_dyn = np.zeros(6, dtype=np.float64)
        if dyn_scale > 1e-6:
            with self._lock:
                use_id = bool(self._id_arm6_model is not None and getattr(cfg, "dynamics_identified_enable", False))
                m = self._id_arm6_model if use_id else self._arm6_model
                d = self._id_arm6_data if use_id else self._arm6_data
                q_u = self._to_q6_arm_urdf(q_arr)
                dq_u = self._to_v6_arm_urdf(dq_arr)
                ddq_u = self._to_v6_arm_urdf(ddq_arr)
                tau_full = pin.rnea(m, d, q_u, dq_u, ddq_u)
                tau_g = pin.computeGeneralizedGravity(m, d, q_u)
                tau_dyn = dyn_scale * (tau_full - tau_g)[self._arm6_idx_v]

        tau_fric = np.zeros(6, dtype=np.float64)
        if fric_scale > 1e-6:
            fc = np.maximum(np.asarray(getattr(cfg, "dynamics_coulomb_nm", [0.0] * 6)[:6], dtype=np.float64), 0.0)
            fv = np.maximum(np.asarray(getattr(cfg, "dynamics_viscous_nms_rad", [0.0] * 6)[:6], dtype=np.float64), 0.0)
            fc = np.minimum(np.where(np.isfinite(fc), fc, 0.0), np.asarray(HARD_MAX_FRICTION_COULOMB_NM, dtype=np.float64))
            fv = np.minimum(np.where(np.isfinite(fv), fv, 0.0), np.asarray(HARD_MAX_FRICTION_VISCOUS_NMS, dtype=np.float64))
            v0 = max(0.01, float(getattr(cfg, "dynamics_coulomb_v0_rad_s", 0.05)))
            tau_fric = fric_scale * (fv * dq_arr + fc * np.tanh(dq_arr / v0))

        cap = np.asarray(HARD_MAX_DYN_FF_TAU_NM, dtype=np.float64)
        return np.clip(tau_dyn + tau_fric, -cap, cap)

    def _to_q_full(self, q6: np.ndarray) -> np.ndarray:
        q_full = np.zeros(self.model.nq, dtype=np.float64)
        for i in range(6):
            q_full[self._idx_q[i]] = float(q6[i]) + float(self.joint_offset[i])
        return q_full

    def _to_v_full(self, dq6: np.ndarray) -> np.ndarray:
        v_full = np.zeros(self.model.nv, dtype=np.float64)
        for i in range(6):
            v_full[self._idx_v[i]] = float(dq6[i])
        return v_full

    def fk_and_jacobian(self, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (tcp_pos[3], tcp_rot[3x3], J_world[6x6])."""
        with self._lock:
            q_full = self._to_q_full(q6)
            pin.forwardKinematics(self.model, self.data, q_full)
            pin.updateFramePlacements(self.model, self.data)
            pin.computeJointJacobians(self.model, self.data, q_full)
            oMf = self.data.oMf[self._tcp_frame_id]
            J_full = pin.getFrameJacobian(
                self.model, self.data, self._tcp_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            J6 = J_full[:, self._idx_v].copy()
            return oMf.translation.copy(), oMf.rotation.copy(), J6

    def link6_pos(self, q6: np.ndarray) -> np.ndarray:
        """Return base-world position of `link6` (matches v14 visual servo radial frame)."""
        with self._lock:
            q_full = self._to_q_full(q6)
            pin.forwardKinematics(self.model, self.data, q_full)
            pin.updateFramePlacements(self.model, self.data)
            return self.data.oMf[self._link6_frame_id].translation.copy()

    def gravity(self, q6: np.ndarray) -> np.ndarray:
        with self._lock:
            q_full = self._to_q_full(q6)
            g_full = pin.computeGeneralizedGravity(self.model, self.data, q_full)
            return g_full[self._idx_v].copy()

    def payload_gravity_regressor(self, q6: np.ndarray) -> np.ndarray:
        """Return exact (6, 4) linear gravity regressor for incremental link6 inertial params [dm, dm*cx, dm*cy, dm*cz]."""
        with self._lock:
            q_full = self._to_q_full(q6)
            pin.forwardKinematics(self.model, self.data, q_full)
            pin.updateFramePlacements(self.model, self.data)
            pin.computeJointJacobians(self.model, self.data, q_full)
            R6 = self.data.oMf[self._link6_frame_id].rotation
            J6 = pin.getFrameJacobian(
                self.model, self.data, self._link6_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[:, self._idx_v]
            g_up = np.array([0.0, 0.0, 9.81], dtype=np.float64)
            phi = np.zeros((6, 4), dtype=np.float64)
            phi[:, 0] = J6[:3, :].T @ g_up
            for k in range(3):
                phi[:, 1 + k] = J6[3:, :].T @ np.cross(R6[:, k], g_up)
            phi[0, :] = 0.0
            return phi

    def mass_matrix_and_coriolis(self, q6: np.ndarray, dq6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (M[6x6], C_dq[6], g[6]) for OSC (prefers identified Stage-2 inertias & Stage-1 gravity when active)."""
        cfg = self._active_cfg
        g_cal = self.eval_calibrated_static_gravity(q6, cfg) if cfg is not None else None
        with self._lock:
            use_id = bool(self._id_arm6_model is not None and cfg is not None and getattr(cfg, "dynamics_identified_enable", False))
            if use_id:
                q_u = self._to_q6_arm_urdf(q6)
                v_u = self._to_v6_arm_urdf(dq6)
                m = self._id_arm6_model
                d = self._id_arm6_data
                M_full = pin.crba(m, d, q_u)
                M_full = 0.5 * (M_full + M_full.T)
                M6 = M_full[np.ix_(self._arm6_idx_v, self._arm6_idx_v)].copy()
                pin.computeCoriolisMatrix(m, d, q_u, v_u)
                C6 = d.C[np.ix_(self._arm6_idx_v, self._arm6_idx_v)].copy()
                g6 = g_cal if g_cal is not None else pin.computeGeneralizedGravity(m, d, q_u)[self._arm6_idx_v].copy()
                return M6, C6 @ np.asarray(dq6, dtype=np.float64).reshape(6), g6
            q_full = self._to_q_full(q6)
            v_full = self._to_v_full(dq6)
            M_full = pin.crba(self.model, self.data, q_full)
            M_full = 0.5 * (M_full + M_full.T)
            M6 = M_full[np.ix_(self._idx_v, self._idx_v)].copy()
            pin.computeCoriolisMatrix(self.model, self.data, q_full, v_full)
            C6 = self.data.C[np.ix_(self._idx_v, self._idx_v)].copy()
            g6 = g_cal if g_cal is not None else pin.computeGeneralizedGravity(self.model, self.data, q_full)[self._idx_v].copy()
            return M6, C6 @ dq6, g6

    def dynamics_for_gmo(self, q6: np.ndarray, dq6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (M[6x6], C^T dq[6], g[6]) using exact De Luca transpose Coriolis identity."""
        cfg = self._active_cfg
        g_cal = self.eval_calibrated_static_gravity(q6, cfg) if cfg is not None else None
        with self._lock:
            use_id = bool(self._id_arm6_model is not None and cfg is not None and getattr(cfg, "dynamics_identified_enable", False))
            if use_id:
                q_u = self._to_q6_arm_urdf(q6)
                v_u = self._to_v6_arm_urdf(dq6)
                m = self._id_arm6_model
                d = self._id_arm6_data
                M_full = pin.crba(m, d, q_u)
                M_full = 0.5 * (M_full + M_full.T)
                M6 = M_full[np.ix_(self._arm6_idx_v, self._arm6_idx_v)].copy()
                pin.computeCoriolisMatrix(m, d, q_u, v_u)
                C6 = d.C[np.ix_(self._arm6_idx_v, self._arm6_idx_v)].copy()
                g6 = g_cal if g_cal is not None else pin.computeGeneralizedGravity(m, d, q_u)[self._arm6_idx_v].copy()
                return M6, C6.T @ np.asarray(dq6, dtype=np.float64).reshape(6), g6
            q_full = self._to_q_full(q6)
            v_full = self._to_v_full(dq6)
            M_full = pin.crba(self.model, self.data, q_full)
            M_full = 0.5 * (M_full + M_full.T)
            M6 = M_full[np.ix_(self._idx_v, self._idx_v)].copy()
            pin.computeCoriolisMatrix(self.model, self.data, q_full, v_full)
            C6 = self.data.C[np.ix_(self._idx_v, self._idx_v)].copy()
            g6 = g_cal if g_cal is not None else pin.computeGeneralizedGravity(self.model, self.data, q_full)[self._idx_v].copy()
            return M6, C6.T @ dq6, g6

    def compute_p3_gravity_tau(
        self,
        q6_eval: np.ndarray,
        dt_s: float,
        cfg: MITv15Config,
        *,
        shutdown_mode: bool = False,
        scale_override: list[float] | np.ndarray | None = None,
        bias_override: list[float] | np.ndarray | None = None,
        payload_delta_override: list[float] | np.ndarray | None = None,
        static_delta_override: list[float] | np.ndarray | None = None,
        static_delta_hash_override: str | None = None,
        use_static_base_override: bool | None = None,
    ) -> np.ndarray:
        """Compute P3 gravity feedforward supporting static_base_v2 and legacy modes with NaN guard, ramp-in, slew clamp, hard cap, and cradle_zero_fade."""
        if not cfg.gravity_ff_enable:
            self._grav_prev[:] = 0.0
            return np.zeros(6, dtype=np.float64)

        if not np.all(np.isfinite(q6_eval)):
            if not np.all(np.isfinite(self._grav_prev)):
                self._grav_prev[:] = 0.0
            return self._grav_prev.copy()

        allow_base_v2 = True if use_static_base_override is None else bool(use_static_base_override)
        tau_base_v2 = (
            self.eval_static_base_gravity(q6_eval, cfg, scale_override=scale_override)
            if allow_base_v2
            else None
        )
        if tau_base_v2 is not None:
            tau = tau_base_v2
        else:
            g_raw = self.gravity(q6_eval)
            if not np.all(np.isfinite(g_raw)):
                if not np.all(np.isfinite(self._grav_prev)):
                    self._grav_prev[:] = 0.0
                return self._grav_prev.copy()

            scale = np.asarray(scale_override if scale_override is not None else cfg.gravity_ff_scale, dtype=np.float64)
            bias_src = bias_override if bias_override is not None else cfg.gravity_ff_bias_nm
            bias = np.asarray(bias_src, dtype=np.float64).reshape(-1)[:6].copy()
            if bias.size < 6:
                bias = np.pad(bias, (0, 6 - bias.size), constant_values=0.0)
            bias = np.where(np.isfinite(bias), bias, 0.0)
            hard_bias_cap = np.asarray(HARD_MAX_GRAVITY_BIAS_NM, dtype=np.float64)
            bias = np.clip(bias, -hard_bias_cap, hard_bias_cap)
            bias[0] = 0.0

            delta_src = payload_delta_override if payload_delta_override is not None else cfg.gravity_payload_delta_inertial
            pdelta = np.asarray(delta_src, dtype=np.float64).reshape(-1)[:4].copy()
            if pdelta.size < 4:
                pdelta = np.pad(pdelta, (0, 4 - pdelta.size), constant_values=0.0)
            pdelta = np.where(np.isfinite(pdelta), pdelta, 0.0)
            hard_pdelta_cap = np.asarray(HARD_MAX_PAYLOAD_DELTA_INERTIAL, dtype=np.float64)
            pdelta = np.clip(pdelta, -hard_pdelta_cap, hard_pdelta_cap)
            if np.any(np.abs(pdelta) > 1e-6):
                tau_delta = self.payload_gravity_regressor(q6_eval) @ pdelta
                tau_delta[0] = 0.0
            else:
                tau_delta = np.zeros(6, dtype=np.float64)

            sd_src = static_delta_override if static_delta_override is not None else getattr(cfg, "gravity_static_delta", None)
            sd_hash = (
                static_delta_hash_override
                if static_delta_hash_override is not None
                else str(getattr(cfg, "gravity_static_delta_hash", "") or "")
            )
            sd_vec = self.resolve_static_delta(sd_src, sd_hash)
            tau_static = self.static_delta_tau(q6_eval, sd_vec) if sd_vec is not None else np.zeros(6, dtype=np.float64)
            if not np.all(np.isfinite(tau_static)):
                tau_static = np.zeros(6, dtype=np.float64)

            tau = (g_raw + tau_static) * scale + tau_delta + bias
            tau[0] = 0.0

        # Smooth ramp-in on startup
        self._ramp_elapsed_s += max(0.0, float(dt_s) if math.isfinite(dt_s) else 0.0)
        ramp = min(1.0, self._ramp_elapsed_s / max(cfg.gravity_ff_ramp_in_s, 1e-3))
        tau *= ramp

        # Cradle zero fade near stowed zero pose (especially during safe-homing shutdown)
        j23_norm = math.hypot(float(q6_eval[1]), float(q6_eval[2]))
        if shutdown_mode or j23_norm < 0.25:
            fade = min(1.0, max(0.0, (j23_norm - 0.04) / 0.21))
            tau *= fade

        # Double hard ceiling
        cfg_cap = np.asarray(cfg.gravity_ff_max_nm, dtype=np.float64)
        hard_cap = np.asarray(HARD_MAX_GRAVITY_TAU_NM, dtype=np.float64)
        cap = np.minimum(cfg_cap, hard_cap)
        tau = np.clip(tau, -cap, cap)

        # Slew rate clamp (Nm/s)
        max_delta = cfg.gravity_ff_slew_nm_s * max(float(dt_s) if math.isfinite(dt_s) else 1e-4, 1e-4)
        if not np.all(np.isfinite(self._grav_prev)):
            self._grav_prev[:] = 0.0
        delta = np.clip(tau - self._grav_prev, -max_delta, max_delta)
        self._grav_prev = self._grav_prev + delta
        return self._grav_prev.copy()

    def reset_gravity_ramp(self) -> None:
        self._ramp_elapsed_s = 0.0
        self._grav_prev[:] = 0.0


class GainScheduler:
    """Reach-radius adaptive kd scheduling + slew-rate-limited safe gain transitions."""

    def __init__(self, kp_init: np.ndarray, kd_init: np.ndarray, cfg: MITv15Config) -> None:
        self.cfg = cfg
        self.kp_target = self._clamp_kp(kp_init)
        self.kd_base = self._clamp_kd(kd_init)
        self.kd_near = self._clamp_kd(np.asarray(cfg.gain_sched_kd_near, dtype=np.float64))
        self.kd_far = self._clamp_kd(np.asarray(cfg.gain_sched_kd_far, dtype=np.float64))
        self.kp_curr = self.kp_target.copy()
        self.kd_curr = self.kd_base.copy()

    @staticmethod
    def _clamp_kp(kp: np.ndarray) -> np.ndarray:
        out = np.asarray(kp, dtype=np.float64).copy()
        out[:3] = np.clip(out[:3], HARD_RS06_KP_RANGE[0], HARD_RS06_KP_RANGE[1])
        out[3:6] = np.clip(out[3:6], HARD_RS00_KP_RANGE[0], HARD_RS00_KP_RANGE[1])
        return out

    @staticmethod
    def _clamp_kd(kd: np.ndarray) -> np.ndarray:
        out = np.asarray(kd, dtype=np.float64).copy()
        out[:3] = np.clip(out[:3], HARD_RS06_KD_RANGE[0], HARD_RS06_KD_RANGE[1])
        out[3:6] = np.clip(out[3:6], HARD_RS00_KD_RANGE[0], HARD_RS00_KD_RANGE[1])
        return out

    def sync_current(self, kp_curr: np.ndarray, kd_curr: np.ndarray) -> None:
        """Sync live gain state when returning from FREE_TEACH / GMO_OSC so kp/kd slew smoothly."""
        self.kp_curr = np.clip(np.asarray(kp_curr, dtype=np.float64), 0.0, 400.0).copy()
        self.kd_curr = np.clip(np.asarray(kd_curr, dtype=np.float64), 0.0, 20.0).copy()

    def set_targets(self, kp: np.ndarray, kd_near: np.ndarray, kd_far: np.ndarray) -> None:
        """Update target gains safely within hardware envelopes (slew-limited at runtime)."""
        self.kp_target = self._clamp_kp(kp)
        self.kd_near = self._clamp_kd(kd_near)
        self.kd_far = self._clamp_kd(kd_far)
        self.kd_base = self.kd_near.copy()

    def step(self, reach_radius_m: float, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg.gain_sched_enable:
            span = max(self.cfg.gain_sched_r_max_m - self.cfg.gain_sched_r_min_m, 1e-4)
            u = min(1.0, max(0.0, (reach_radius_m - self.cfg.gain_sched_r_min_m) / span))
            kd_des = self.kd_near + u * (self.kd_far - self.kd_near)
        else:
            kd_des = self.kd_base

        dt = max(dt_s, 1e-4)
        max_d = self.cfg.gain_sched_slew_per_s * dt
        # Smooth ~0.4s stiffness ramp-in (e.g. exiting FREE_TEACH 0.5 -> 216 Nm/rad without sag or single-step snap)
        max_kp_d = np.maximum(max_d * 5.0, np.abs(self.kp_target) * 2.5 * dt)
        self.kp_curr += np.clip(self.kp_target - self.kp_curr, -max_kp_d, max_kp_d)
        self.kd_curr += np.clip(kd_des - self.kd_curr, -max_d, max_d)
        return self.kp_curr.copy(), self.kd_curr.copy()


@dataclass
class SupervisorVerdict:
    latched: bool
    reason: str
    thermal_speed_scale: float
    thermal_action: str  # "ok" | "alarm" | "return_zero" | "disconnect"


class SafetySupervisor:
    """P4 M6 active safety supervisor + 4-stage MOS thermal protection."""

    def __init__(self, cfg: MITv15Config, tau_soft_limits: list[float]) -> None:
        self.cfg = cfg
        hard = np.asarray(HARD_MOTOR_PEAK_TAU_NM, dtype=np.float64)
        self.tau_limits = np.minimum(np.asarray(tau_soft_limits[:6], dtype=np.float64), hard)
        self.latched = False
        self.reason = ""
        self._track_err_accum_s = 0.0
        self._tau_over_accum_s = 0.0

    def clear_fault(self) -> None:
        self.latched = False
        self.reason = ""
        self._track_err_accum_s = 0.0
        self._tau_over_accum_s = 0.0

    def evaluate(
        self,
        q_cmd: np.ndarray,
        q_act: np.ndarray,
        tau_act: np.ndarray,
        t_mos_c: np.ndarray,
        dt_s: float,
    ) -> SupervisorVerdict:
        dt = max(float(dt_s) if math.isfinite(dt_s) else 1e-4, 1e-4)
        if (
            not np.all(np.isfinite(q_cmd))
            or not np.all(np.isfinite(q_act))
            or not np.all(np.isfinite(tau_act))
            or not np.all(np.isfinite(t_mos_c))
        ):
            self.latched = True
            self.reason = "nonfinite_telemetry"
            return SupervisorVerdict(True, self.reason, self.cfg.thermal_derate_min_scale, "alarm")

        max_temp = float(np.max(t_mos_c)) if t_mos_c.size else 25.0

        # 4-stage thermal protection
        if max_temp >= self.cfg.temp_disconnect_c:
            thermal_action = "disconnect"
            thermal_scale = self.cfg.thermal_derate_min_scale
        elif max_temp >= self.cfg.temp_return_zero_c:
            thermal_action = "return_zero"
            thermal_scale = self.cfg.thermal_derate_min_scale
        elif max_temp >= self.cfg.temp_alarm_c:
            thermal_action = "alarm"
            thermal_scale = self.cfg.thermal_derate_min_scale
        elif max_temp > self.cfg.thermal_derate_start_c:
            thermal_action = "ok"
            frac = (max_temp - self.cfg.thermal_derate_start_c) / max(
                self.cfg.thermal_derate_full_c - self.cfg.thermal_derate_start_c, 1e-3
            )
            frac = min(1.0, max(0.0, frac))
            thermal_scale = 1.0 - frac * (1.0 - self.cfg.thermal_derate_min_scale)
        else:
            thermal_action = "ok"
            thermal_scale = 1.0

        if not self.cfg.supervisor_enable:
            return SupervisorVerdict(False, "", thermal_scale, thermal_action)

        # Tracking error check (collision / stall)
        max_err_deg = float(np.max(np.abs(np.rad2deg(q_cmd - q_act))))
        if max_err_deg > self.cfg.track_err_limit_deg:
            self._track_err_accum_s += dt
        else:
            self._track_err_accum_s = max(0.0, self._track_err_accum_s - dt)

        # Torque budget check
        over_tau = np.abs(tau_act[:6]) > self.tau_limits
        if np.any(over_tau):
            self._tau_over_accum_s += dt
        else:
            self._tau_over_accum_s = max(0.0, self._tau_over_accum_s - dt)

        if not self.latched:
            if self._track_err_accum_s >= self.cfg.track_err_window_s:
                self.latched = True
                self.reason = f"track_err_{max_err_deg:.1f}deg"
            elif self._tau_over_accum_s >= self.cfg.tau_limit_window_s:
                worst_j = int(np.argmax(np.abs(tau_act[:6]) / self.tau_limits)) + 1
                self.latched = True
                self.reason = f"torque_limit_J{worst_j}"

        return SupervisorVerdict(self.latched, self.reason, thermal_scale, thermal_action)
