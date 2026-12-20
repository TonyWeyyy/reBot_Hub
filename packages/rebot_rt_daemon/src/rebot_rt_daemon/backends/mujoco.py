"""MuJoCo physics closed-loop ArmBackend for zero-risk simulation verification."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .base import ArmBackend, BackendFeedback

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


class MuJoCoArmBackend(ArmBackend):
    """Torque-actuated MuJoCo B601-RS physics backend supporting MIT PD + feedforward stepping."""

    def __init__(
        self,
        mjcf_path: str | Path,
        q_init: list[float] | None = None,
        substeps: int = 2,
        closed_deg: float = 5.2,
        open_deg: float = 285.2,
    ) -> None:
        self.mjcf_path = Path(mjcf_path).expanduser().resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.substeps = max(1, int(substeps))
        self._enabled = False
        self._closed_deg = float(closed_deg)
        self._open_deg = float(open_deg)

        self._jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self._q_idx = [int(self.model.jnt_qposadr[j]) for j in self._jids]
        self._v_idx = [int(self.model.jnt_dofadr[j]) for j in self._jids]
        self._act_idx = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor") for n in ARM_JOINTS
        ]
        self._j7_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint7")
        self._j7_act = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint7_motor")
        self.t_mos = np.full(7, 34.0, dtype=np.float64)
        self._gripper_deg = self._open_deg

        if q_init is not None:
            for i in range(6):
                self.data.qpos[self._q_idx[i]] = float(q_init[i])
        mujoco.mj_forward(self.model, self.data)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def connect(self) -> None:
        mujoco.mj_forward(self.model, self.data)

    def enable(self) -> None:
        self._enabled = True

    def disable(self, *, force: bool = False) -> None:
        _ = force
        self._enabled = False
        self.data.ctrl[:] = 0.0

    def read_feedback(self) -> BackendFeedback:
        q = np.array([float(self.data.qpos[i]) for i in self._q_idx], dtype=np.float64)
        dq = np.array([float(self.data.qvel[i]) for i in self._v_idx], dtype=np.float64)
        tau = np.array([float(self.data.ctrl[i]) for i in self._act_idx], dtype=np.float64)
        grip_deg = float(self._gripper_deg)
        grip_tau = 0.0
        if self._j7_id >= 0:
            q7 = float(self.data.qpos[self.model.jnt_qposadr[self._j7_id]])
            span = max(self._open_deg - self._closed_deg, 1e-3)
            grip_deg = float(np.clip(self._closed_deg + (q7 / 0.05) * span, self._closed_deg, self._open_deg))
        if self._j7_act >= 0:
            grip_tau = float(self.data.ctrl[self._j7_act]) * 0.02
        return BackendFeedback(
            q_act=q,
            dq_act=dq,
            tau_act=tau,
            t_mos_c=self.t_mos.copy(),
            gripper_deg=grip_deg,
            gripper_torque_nm=grip_tau,
            can_ok=True,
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
        if not self._enabled:
            return True
        if gripper_mit is not None:
            g_pos, _g_vel, g_kp, _g_kd, g_tau = gripper_mit
            if g_kp <= 1e-6 and abs(g_tau) > 0.05:
                step = -2.0 if g_tau < 0.0 else 2.0
                self._gripper_deg = float(np.clip(self._gripper_deg + step, self._closed_deg, self._open_deg))
            else:
                self._gripper_deg = float(np.clip(np.rad2deg(g_pos), self._closed_deg, self._open_deg))
            eff_deg = self._gripper_deg
        else:
            self._gripper_deg = float(gripper_deg)
            eff_deg = float(gripper_deg)
        span = max(self._open_deg - self._closed_deg, 1e-3)
        g_m = float(np.clip((eff_deg - self._closed_deg) / span * 0.05, 0.0, 0.05))
        for _ in range(self.substeps):
            q = np.array([float(self.data.qpos[i]) for i in self._q_idx], dtype=np.float64)
            dq = np.array([float(self.data.qvel[i]) for i in self._v_idx], dtype=np.float64)
            tau = kp * (q_des - q) + kd * (dq_des - dq) + tau_ff
            tau = np.clip(tau, [-36, -36, -36, -14, -14, -14], [36, 36, 36, 14, 14, 14])
            for i, aid in enumerate(self._act_idx):
                if aid >= 0:
                    self.data.ctrl[aid] = float(tau[i])
            if self._j7_id >= 0 and self._j7_act >= 0:
                q7 = float(self.data.qpos[self.model.jnt_qposadr[self._j7_id]])
                dq7 = float(self.data.qvel[self.model.jnt_dofadr[self._j7_id]])
                self.data.ctrl[self._j7_act] = float(np.clip(2500.0 * (g_m - q7) - 80.0 * dq7, -500.0, 500.0))
            mujoco.mj_step(self.model, self.data)
        return True

    def close(self) -> None:
        self._enabled = False
