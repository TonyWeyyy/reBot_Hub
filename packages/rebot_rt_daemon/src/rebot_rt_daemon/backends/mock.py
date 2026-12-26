"""Deterministic 2nd-order mock B601-RS backend with fault/thermal/CAN-drop injection."""

from __future__ import annotations

import numpy as np

from .base import ArmBackend, BackendFeedback


class MockArmBackend(ArmBackend):
    """Simulates 6-DoF second-order joint dynamics + J7 gripper + injectable hardware faults."""

    def __init__(
        self,
        q_init: list[float] | None = None,
        inertia_diag: list[float] | None = None,
        damping_diag: list[float] | None = None,
        dt_s: float = 0.005,
    ) -> None:
        self._connected = False
        self._enabled = False
        self.dt_s = float(dt_s)
        self.q = np.asarray(q_init if q_init is not None else [0.0] * 6, dtype=np.float64)
        self.dq = np.zeros(6, dtype=np.float64)
        self.tau = np.zeros(6, dtype=np.float64)
        self.t_mos = np.full(7, 32.0, dtype=np.float64)
        self.gripper_deg = 285.2
        self.gripper_vel_rad_s = 0.0
        self.gripper_torque_nm = 0.0
        self.mock_grasp_contact_deg: float | None = None
        self.inertia = np.asarray(inertia_diag or [0.18, 0.35, 0.25, 0.06, 0.04, 0.03], dtype=np.float64)
        self.viscous = np.asarray(damping_diag or [0.4, 0.8, 0.6, 0.2, 0.15, 0.12], dtype=np.float64)

        # Fault-injection hooks for automated testing
        self.inject_can_fail_remaining = 0
        self.inject_external_torque = np.zeros(6, dtype=np.float64)
        self.inject_stall_mask = np.zeros(6, dtype=bool)
        self.mit_send_count = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def connect(self) -> None:
        self._connected = True

    def enable(self) -> None:
        self._connected = True
        self._enabled = True

    def disable(self, *, force: bool = False) -> None:
        _ = force
        self._enabled = False

    def read_feedback(self) -> BackendFeedback:
        return BackendFeedback(
            q_act=self.q.copy(),
            dq_act=self.dq.copy(),
            tau_act=self.tau.copy(),
            t_mos_c=self.t_mos.copy(),
            gripper_deg=float(self.gripper_deg),
            gripper_vel_rad_s=float(self.gripper_vel_rad_s),
            gripper_torque_nm=float(self.gripper_torque_nm),
            can_ok=(self.inject_can_fail_remaining <= 0),
        )

    def send_mit(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray,
        gripper_deg: float,
        gripper_mit: tuple[float, float, float, float, float] | None = None,
    ) -> bool:
        if self.inject_can_fail_remaining > 0:
            self.inject_can_fail_remaining -= 1
            return False
        if not self._enabled:
            return True

        self.mit_send_count += 1
        tau_cmd = kp * (q_des - self.q) + kd * (dq_des - self.dq) + tau_ff
        tau_cmd = np.clip(tau_cmd, [-36, -36, -36, -14, -14, -14], [36, 36, 36, 14, 14, 14])
        self.tau = tau_cmd.copy()

        # Semi-implicit Euler 2nd-order joint step
        ddq = (tau_cmd + self.inject_external_torque - self.viscous * self.dq) / self.inertia
        ddq = np.where(self.inject_stall_mask, 0.0, ddq)
        self.dq = np.where(self.inject_stall_mask, 0.0, self.dq + ddq * self.dt_s)
        self.q = self.q + self.dq * self.dt_s
        if gripper_mit is not None:
            g_pos, _g_vel, g_kp, _g_kd, g_tau = gripper_mit
            contact_deg = 110.0 if self.mock_grasp_contact_deg is None else float(self.mock_grasp_contact_deg)
            if g_kp <= 1e-6 and abs(g_tau) > 0.05:
                step = 3.0 if g_tau > 0.0 else -3.0
                nxt = self.gripper_deg + step
                if g_tau < 0.0 and nxt <= contact_deg:
                    self.gripper_deg = max(0.0, contact_deg)
                    self.gripper_vel_rad_s = 0.0
                    self.gripper_torque_nm = -g_tau
                else:
                    self.gripper_deg = float(np.clip(nxt, 0.0, 320.0))
                    self.gripper_vel_rad_s = -4.0 if g_tau < 0.0 else 4.0
                    self.gripper_torque_nm = 0.05
            else:
                tgt_deg = float(np.rad2deg(g_pos))
                nxt = self.gripper_deg + float(np.clip(tgt_deg - self.gripper_deg, -2.5, 2.5))
                if contact_deg > 10.0:
                    nxt = max(contact_deg - 3.0, nxt)
                self.gripper_vel_rad_s = float(np.deg2rad(nxt - self.gripper_deg) / max(self.dt_s, 1e-4))
                self.gripper_deg = float(np.clip(nxt, 0.0, 320.0))
                self.gripper_torque_nm = float(g_tau)
        else:
            prev_g = self.gripper_deg
            self.gripper_deg += float(np.clip(gripper_deg - self.gripper_deg, -2.5, 2.5))
            self.gripper_vel_rad_s = float(np.deg2rad(self.gripper_deg - prev_g) / max(self.dt_s, 1e-4))
            self.gripper_torque_nm = 0.0
        return True

    def close(self) -> None:
        self._enabled = False
        self._connected = False
