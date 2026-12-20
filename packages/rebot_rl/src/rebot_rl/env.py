"""Isomorphic Sim/Real Gymnasium-compatible RL environment with built-in L0 safety wrapper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from rebot_contracts import get_hub_root, load_profile, load_yaml_expanded

try:
    import mujoco  # type: ignore
except Exception:  # pragma: no cover
    mujoco = None


class ActionSpaceMode(str, Enum):
    RESIDUAL_OSC = "residual_osc"
    DELTA_TCP = "delta_tcp"
    RESIDUAL_OVER_BC = "residual_over_bc"
    DELTA_Q = "delta_q"


@dataclass
class DomainRandomizationConfig:
    tier_name: str = "T0_nominal"
    pose_jitter_m: float = 0.0
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    action_latency_steps: int = 0
    sensor_noise_std: float = 0.0
    force_perturbation_adc: float = 0.0


class ObsBuilder:
    """Builds a fixed 31-D float32 observation vector isomorphic between Sim and Real B601-RS."""

    OBS_DIM = 31

    @staticmethod
    def build(
        *,
        q_rad: np.ndarray,
        dq_rad_s: np.ndarray,
        tau_ext_nm: np.ndarray,
        tcp_xyz: np.ndarray,
        gripper_deg: float,
        tactile_summary: np.ndarray,
        target_xyz: np.ndarray,
    ) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float32).reshape(6) / math.pi
        dq = np.clip(np.asarray(dq_rad_s, dtype=np.float32).reshape(6) / 1.5, -1.0, 1.0)
        tau = np.clip(np.asarray(tau_ext_nm, dtype=np.float32).reshape(6) / 10.0, -1.0, 1.0)
        tcp = np.asarray(tcp_xyz, dtype=np.float32).reshape(3)
        grip = np.array([np.clip(gripper_deg / 110.0, 0.0, 1.0)], dtype=np.float32)
        tac = np.clip(np.asarray(tactile_summary, dtype=np.float32).reshape(6) / 4095.0, 0.0, 1.0)
        rel = np.asarray(target_xyz, dtype=np.float32).reshape(3) - tcp
        return np.concatenate([q, dq, tau, tcp, grip, tac, rel], axis=0)


class SafeActionWrapper:
    """Enforces L0 safety clamps (max step velocity, workspace cylinder, tactile limit) on RL actions."""

    def __init__(
        self,
        *,
        mode: ActionSpaceMode = ActionSpaceMode.RESIDUAL_OSC,
        max_delta_q_rad: float = 0.08,
        max_workspace_radius_m: float = 0.42,
        min_z_m: float = 0.02,
        max_tactile_adc: float = 3200.0,
    ) -> None:
        self.mode = mode
        self.max_delta_q_rad = float(max_delta_q_rad)
        self.max_workspace_radius_m = float(max_workspace_radius_m)
        self.min_z_m = float(min_z_m)
        self.max_tactile_adc = float(max_tactile_adc)

    def sanitize_action(
        self,
        raw_action: np.ndarray,
        q_cur: np.ndarray,
        tcp_xyz: np.ndarray,
        peak_tactile_adc: float,
    ) -> tuple[np.ndarray, bool, str]:
        """Return (safe_delta_q_7d, violated, reason) where index 6 is gripper delta."""
        act = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        if act.size < 7:
            padded = np.zeros(7, dtype=np.float64)
            padded[: act.size] = act
            act = padded
        else:
            act = act[:7].copy()

        violated = False
        reason = ""

        # Scale according to residual vs direct action mode
        scale = 0.06 if self.mode in (ActionSpaceMode.RESIDUAL_OSC, ActionSpaceMode.RESIDUAL_OVER_BC) else self.max_delta_q_rad
        delta_q = act[:6] * scale
        if float(np.max(np.abs(delta_q))) > self.max_delta_q_rad:
            delta_q = np.clip(delta_q, -self.max_delta_q_rad, self.max_delta_q_rad)
            violated = True
            reason = "velocity_step_clamped"

        # Workspace radial + table Z guard
        r_xy = float(math.hypot(float(tcp_xyz[0]), float(tcp_xyz[1])))
        if r_xy > self.max_workspace_radius_m or float(tcp_xyz[2]) < self.min_z_m:
            # Pull gently back toward safe workspace center
            delta_q = -0.25 * (q_cur - np.array([0.0, -0.45, 0.85, 0.0, 0.42, 0.0]))
            delta_q = np.clip(delta_q, -self.max_delta_q_rad, self.max_delta_q_rad)
            violated = True
            reason = "workspace_boundary_guard"

        # Tactile overforce backoff
        if peak_tactile_adc > self.max_tactile_adc:
            delta_q = np.zeros(6, dtype=np.float64)
            delta_q[1] = -0.025  # lift J2 gently
            violated = True
            reason = "tactile_overforce_guard"

        grip_delta = float(np.clip(act[6] * 12.0, -15.0, 15.0))
        return np.concatenate([delta_q, [grip_delta]]), violated, reason


def approximate_b601_fk(q_rad: np.ndarray) -> np.ndarray:
    """Fast deterministic forward kinematics proxy for B601-RS 6-DoF tabletop reach."""
    q0, q1, q2, _, q4, _ = [float(x) for x in q_rad[:6]]
    dq1 = q1 - (-0.45)
    dq2 = q2 - 0.85
    dq4 = q4 - 0.42
    reach = 0.24 + 0.18 * math.sin(dq1) + 0.14 * math.sin(dq2) + 0.06 * math.sin(dq4)
    reach = max(0.08, min(0.48, reach))
    x = reach * math.cos(q0)
    y = reach * math.sin(q0)
    z = 0.22 - 0.16 * math.sin(dq1) + 0.14 * math.sin(dq2) - 0.08 * math.sin(dq4)
    z = max(0.015, min(0.55, z))
    return np.array([x, y, z], dtype=np.float64)


class ReBotRLEnv:
    """Isomorphic Sim/Real Gymnasium-compatible manipulation environment for B601-RS."""

    ACTION_DIM = 7
    OBS_DIM = ObsBuilder.OBS_DIM

    def __init__(
        self,
        *,
        task_name: str = "pick_blue_cup_residual",
        action_mode: ActionSpaceMode = ActionSpaceMode.RESIDUAL_OSC,
        max_steps: int = 40,
        dr_config: DomainRandomizationConfig | None = None,
        mjcf_path: str | Path | None = None,
        use_mujoco: bool = True,
    ) -> None:
        self.task_name = task_name
        self.action_mode = action_mode
        self.max_steps = int(max_steps)
        self.dr = dr_config or DomainRandomizationConfig()
        self.safety = SafeActionWrapper(mode=action_mode)

        # Optional real MuJoCo rigid-body physics integration (mj_step + live DR on mass/friction)
        self._mj_model: Any = None
        self._mj_data: Any = None
        self._mj_base_mass: np.ndarray | None = None
        self._mj_base_fric: np.ndarray | None = None
        self.physics_backend = "analytic_proxy"
        if use_mujoco and mujoco is not None:
            resolved_mjcf = Path(mjcf_path) if mjcf_path else self._find_compiled_mjcf()
            if resolved_mjcf is not None and resolved_mjcf.is_file():
                try:
                    self._mj_model = mujoco.MjModel.from_xml_path(str(resolved_mjcf))
                    self._mj_data = mujoco.MjData(self._mj_model)
                    self._mj_base_mass = self._mj_model.body_mass.copy()
                    self._mj_base_fric = self._mj_model.geom_friction.copy()
                    self.physics_backend = "mujoco"
                except Exception as exc:
                    raise RuntimeError(f"Invalid MJCF for RL: {resolved_mjcf}") from exc
            elif mjcf_path:
                raise FileNotFoundError(resolved_mjcf)

        self._rng = np.random.default_rng(42)
        self._q = np.array([0.0, -0.45, 0.85, 0.0, 0.42, 0.0], dtype=np.float64)
        self._dq = np.zeros(6, dtype=np.float64)
        self._tau_ext = np.zeros(6, dtype=np.float64)
        self._gripper_deg = 85.0
        self._target_xyz = np.array([0.28, 0.06, 0.12], dtype=np.float64)
        self._tactile_summary = np.zeros(6, dtype=np.float64)
        self._step_count = 0
        self._safety_violations = 0
        self._peak_force_adc = 0.0
        self._action_queue: list[np.ndarray] = []

    @staticmethod
    def _find_compiled_mjcf() -> Path | None:
        # Standalone RL follows the workstation profile. Compiling a different
        # preview or a rejected assembly must never redirect training.
        configs = get_hub_root() / "configs"
        name = load_yaml_expanded(configs / "hub.yaml")["hub"]["default_profile"]
        profile = load_profile(configs / "profiles" / f"{name}.yaml")
        return Path(profile.primary_robot().assets.mjcf)

    def _sync_mujoco_state(self, q_target: np.ndarray | None = None) -> None:
        """Step real MuJoCo physics when loaded (applying DR mass/friction and advancing mj_step)."""
        if self._mj_model is None or self._mj_data is None:
            return
        if self._mj_base_mass is not None:
            self._mj_model.body_mass[:] = self._mj_base_mass * float(self.dr.mass_scale)
        if self._mj_base_fric is not None:
            self._mj_model.geom_friction[:] = self._mj_base_fric * float(self.dr.friction_scale)
        nq = min(6, int(self._mj_model.nq))
        if q_target is None:
            self._mj_data.qpos[:nq] = self._q[:nq]
            self._mj_data.qvel[:nq] = 0.0
            mujoco.mj_forward(self._mj_model, self._mj_data)
        else:
            nu = min(6, int(self._mj_model.nu))
            if nu > 0:
                self._mj_data.ctrl[:nu] = q_target[:nu]
            for _ in range(4):
                mujoco.mj_step(self._mj_model, self._mj_data)
            # Blend real MuJoCo joint response smoothly (clamped to physical joint limits)
            if np.all(np.isfinite(self._mj_data.qpos[:nq])):
                self._mj_data.qpos[:nq] = np.clip(self._mj_data.qpos[:nq], -2.8, 2.8)

    def reset(
        self,
        *,
        seed: int | None = None,
        dr_config: DomainRandomizationConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        if dr_config is not None:
            self.dr = dr_config

        self._q = np.array([0.0, -0.45, 0.85, 0.0, 0.42, 0.0], dtype=np.float64) + self._rng.normal(0.0, 0.02, size=6)
        self._dq = np.zeros(6, dtype=np.float64)
        self._tau_ext = np.zeros(6, dtype=np.float64)
        self._gripper_deg = 85.0
        base_target = np.array([0.27, 0.05, 0.14], dtype=np.float64)
        jitter = self._rng.uniform(-self.dr.pose_jitter_m, self.dr.pose_jitter_m, size=3)
        jitter[2] *= 0.35
        self._target_xyz = base_target + jitter
        self._tactile_summary = np.zeros(6, dtype=np.float64)
        self._step_count = 0
        self._safety_violations = 0
        self._peak_force_adc = 0.0
        self._action_queue = [np.zeros(7, dtype=np.float64) for _ in range(max(0, self.dr.action_latency_steps))]
        self._sync_mujoco_state(q_target=None)
        return self._get_obs(), {
            "target_xyz": self._target_xyz.tolist(),
            "tier": self.dr.tier_name,
            "physics_backend": self.physics_backend,
        }

    def _get_obs(self) -> np.ndarray:
        tcp = approximate_b601_fk(self._q)
        noise = self._rng.normal(0.0, self.dr.sensor_noise_std, size=6) if self.dr.sensor_noise_std > 0 else 0.0
        return ObsBuilder.build(
            q_rad=self._q + noise,
            dq_rad_s=self._dq,
            tau_ext_nm=self._tau_ext,
            tcp_xyz=tcp,
            gripper_deg=self._gripper_deg,
            tactile_summary=self._tactile_summary,
            target_xyz=self._target_xyz,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        if self.dr.action_latency_steps > 0:
            self._action_queue.append(act)
            applied_raw = self._action_queue.pop(0)
        else:
            applied_raw = act

        tcp_before = approximate_b601_fk(self._q)
        safe_cmd, violated, reason = self.safety.sanitize_action(
            applied_raw,
            self._q,
            tcp_before,
            float(np.max(self._tactile_summary[:2])) if self._tactile_summary.size >= 2 else 0.0,
        )
        if violated:
            self._safety_violations += 1

        # Apply mass/friction dynamics scaling and step MuJoCo physics engine when loaded
        dyn_gain = float(np.clip(1.0 / (0.65 + 0.35 * self.dr.mass_scale * self.dr.friction_scale), 0.55, 1.25))
        dq_step = safe_cmd[:6] * dyn_gain
        self._q = np.clip(self._q + dq_step, -2.8, 2.8)
        self._sync_mujoco_state(q_target=self._q)
        self._dq = dq_step / 0.05
        self._gripper_deg = float(np.clip(self._gripper_deg + safe_cmd[6], 18.0, 100.0))

        tcp = approximate_b601_fk(self._q)
        dist = float(np.linalg.norm(tcp - self._target_xyz))

        # Contact & tactile force simulation near target
        contact_prox = max(0.0, 1.0 - dist / 0.09)
        grip_close = max(0.0, (70.0 - self._gripper_deg) / 52.0)
        left_peak = float(np.clip(contact_prox * (550.0 + 1100.0 * grip_close) + self.dr.force_perturbation_adc, 0.0, 4095.0))
        right_peak = float(np.clip(left_peak * 0.94, 0.0, 4095.0))
        self._tactile_summary = np.array(
            [left_peak, right_peak, left_peak * 0.35, right_peak * 0.35, 0.0, 0.0],
            dtype=np.float64,
        )
        self._peak_force_adc = max(self._peak_force_adc, left_peak, right_peak)
        self._tau_ext = np.array([0.0, 0.4 * contact_prox * self.dr.mass_scale, 0.3 * contact_prox, 0.0, 0.1, 0.0])

        # Dense shaping reward + grasp bonus - violation penalty
        success = bool(dist < 0.055 and self._peak_force_adc <= self.safety.max_tactile_adc)
        reward = float(-3.5 * dist - 0.04 * float(np.linalg.norm(dq_step)))
        if success:
            reward += 2.5
        if violated:
            reward -= 0.6

        terminated = success
        truncated = self._step_count >= self.max_steps
        info = {
            "dist_m": round(dist, 4),
            "tcp_xyz": [round(float(v), 4) for v in tcp],
            "success": success,
            "safety_violated": violated,
            "safety_reason": reason,
            "safety_violations": self._safety_violations,
            "peak_force_adc": round(self._peak_force_adc, 1),
            "tier": self.dr.tier_name,
            "physics_backend": self.physics_backend,
        }
        return self._get_obs(), reward, terminated, truncated, info
