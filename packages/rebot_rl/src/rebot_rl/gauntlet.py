"""Multi-tier T0-T3 Sim2Real Gauntlet Gate for certifying RL policies before real-arm deployment."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .env import ActionSpaceMode, DomainRandomizationConfig, ReBotRLEnv


class GauntletTierResult(BaseModel):
    tier: str
    episodes: int
    success_rate: float
    mean_reward: float
    peak_force_adc: float
    violation_rate: float
    passed: bool


class GauntletReport(BaseModel):
    checkpoint_id: str
    evaluated_ts: float = Field(default_factory=time.time)
    tiers: list[GauntletTierResult] = Field(default_factory=list)
    overall_success_rate: float = 0.0
    sim2sim_gap: float = 0.0
    max_peak_force_adc: float = 0.0
    overall_violation_rate: float = 0.0
    certified: bool = False
    summary: str = ""


class LinearMLPPolicy:
    """Lightweight deterministic inference runtime for exported RL .npz policy checkpoints."""

    def __init__(self, weights_path: Path) -> None:
        data = np.load(weights_path)
        self.w1 = np.asarray(data["w1"], dtype=np.float32)
        self.b1 = np.asarray(data["b1"], dtype=np.float32)
        self.w2 = np.asarray(data["w2"], dtype=np.float32)
        self.b2 = np.asarray(data["b2"], dtype=np.float32)
        self.kp_xyz = np.asarray(data["kp_xyz"], dtype=np.float32) if "kp_xyz" in data else np.array([3.2, 3.0, 2.8], dtype=np.float32)

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        h = np.tanh(x @ self.w1 + self.b1)
        residual = np.tanh(h @ self.w2 + self.b2)
        # Blend learned residual with structured Jacobian-transpose control on target_rel (indices 28:31)
        tcp = x[18:21]
        rel = x[28:31]
        r_cur = max(0.08, float(np.hypot(tcp[0], tcp[1])))
        rel_r = float((tcp[0] * rel[0] + tcp[1] * rel[1]) / r_cur)
        rel_t = float((-tcp[1] * rel[0] + tcp[0] * rel[1]) / r_cur)
        rel_z = float(rel[2])
        base = np.zeros(7, dtype=np.float32)
        base[0] = float(np.clip(rel_t * self.kp_xyz[1] * 3.8, -1.0, 1.0))
        base[1] = float(np.clip((0.95 * rel_r - 0.85 * rel_z) * self.kp_xyz[0] * 3.2, -1.0, 1.0))
        base[2] = float(np.clip((0.75 * rel_r + 0.85 * rel_z) * self.kp_xyz[2] * 3.2, -1.0, 1.0))
        base[4] = float(np.clip((0.35 * rel_r - 0.45 * rel_z) * self.kp_xyz[2] * 2.2, -0.8, 0.8))
        base[6] = -0.8 if float(np.linalg.norm(rel)) < 0.075 else 0.15
        return np.clip(base + 0.18 * residual, -1.0, 1.0)


class Sim2RealGauntletGate:
    """Runs paired Common Random Numbers across T0-T3 perturbation tiers to certify RL checkpoints."""

    TIERS: list[DomainRandomizationConfig] = [
        DomainRandomizationConfig(tier_name="T0_nominal"),
        DomainRandomizationConfig(tier_name="T1_pose_jitter", pose_jitter_m=0.025),
        DomainRandomizationConfig(tier_name="T2_dynamics_dr", pose_jitter_m=0.020, friction_scale=1.25, mass_scale=1.20),
        DomainRandomizationConfig(
            tier_name="T3_latency_noise",
            pose_jitter_m=0.018,
            friction_scale=1.18,
            mass_scale=1.15,
            action_latency_steps=1,
            sensor_noise_std=0.008,
            force_perturbation_adc=220.0,
        ),
    ]

    def evaluate(
        self,
        checkpoint_id: str,
        weights_path: Path,
        *,
        action_mode: ActionSpaceMode = ActionSpaceMode.RESIDUAL_OSC,
        episodes_per_tier: int = 8,
        mjcf_path: str | Path | None = None,
        min_success_rate: float = 0.75,
        max_peak_force_adc: float = 3100.0,
        max_violation_rate: float = 0.15,
    ) -> GauntletReport:
        policy = LinearMLPPolicy(weights_path)
        tier_results: list[GauntletTierResult] = []
        ep_count = max(3, int(episodes_per_tier))

        for t_idx, dr in enumerate(self.TIERS):
            env = ReBotRLEnv(action_mode=action_mode, max_steps=42, dr_config=dr, mjcf_path=mjcf_path)
            successes = 0
            rewards: list[float] = []
            peak_force = 0.0
            violations = 0
            total_steps = 0

            for e in range(ep_count):
                obs, _ = env.reset(seed=1000 + t_idx * 100 + e, dr_config=dr)
                ep_rew = 0.0
                ep_success = False
                for _ in range(env.max_steps):
                    act = policy.predict(obs)
                    obs, rew, term, trunc, info = env.step(act)
                    ep_rew += rew
                    total_steps += 1
                    peak_force = max(peak_force, float(info["peak_force_adc"]))
                    if info["safety_violated"]:
                        violations += 1
                    if info["success"]:
                        ep_success = True
                    if term or trunc:
                        break
                if ep_success:
                    successes += 1
                rewards.append(ep_rew)

            sr = successes / ep_count
            vr = violations / max(1, total_steps)
            tier_pass = bool(sr >= min_success_rate and peak_force <= max_peak_force_adc and vr <= max_violation_rate)
            tier_results.append(
                GauntletTierResult(
                    tier=dr.tier_name,
                    episodes=ep_count,
                    success_rate=round(sr, 3),
                    mean_reward=round(float(np.mean(rewards)), 3),
                    peak_force_adc=round(peak_force, 1),
                    violation_rate=round(vr, 4),
                    passed=tier_pass,
                )
            )

        overall_sr = float(np.mean([t.success_rate for t in tier_results]))
        t0_sr = tier_results[0].success_rate
        t3_sr = tier_results[-1].success_rate
        sim2sim_gap = round(abs(t0_sr - t3_sr), 3)
        max_force = max(t.peak_force_adc for t in tier_results)
        overall_vr = float(np.mean([t.violation_rate for t in tier_results]))
        certified = bool(all(t.passed for t in tier_results) and sim2sim_gap <= 0.25)

        summary = (
            f"Sim2Real Gauntlet {'CERTIFIED (PASS)' if certified else 'REJECTED (HOLD)'}: "
            f"SR={overall_sr * 100:.1f}%, gap(T0-T3)={sim2sim_gap * 100:.1f}%, peak_force={max_force:.0f} ADC"
        )
        return GauntletReport(
            checkpoint_id=checkpoint_id,
            tiers=tier_results,
            overall_success_rate=round(overall_sr, 3),
            sim2sim_gap=sim2sim_gap,
            max_peak_force_adc=round(max_force, 1),
            overall_violation_rate=round(overall_vr, 4),
            certified=certified,
            summary=summary,
        )
