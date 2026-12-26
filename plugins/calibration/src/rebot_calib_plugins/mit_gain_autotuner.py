"""Four-stage physics-constrained safe closed-loop MIT kp/kd auto-tuner (D16).

Upgrades ``joint_sysid.py`` (Duhamel delayed 2nd-order step identification) into an
automated, safety-locked gain synthesis and verification pipeline:
  Stage 1: Safe small-amplitude single-axis SysID at near (r=0.18m) & far (r=0.36m) reach
  Stage 2: Model-based synthesis bounded by delay phase margin + hard RS06/RS00 envelopes
  Stage 3: MuJoCo / controlled closed-loop verification with instant oscillation rollback
  Stage 4: Versioned writeback into HardwareProfile.mit_presets + comparison report
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from rebot_contracts import (
    HARD_RS00_KD_RANGE,
    HARD_RS00_KP_RANGE,
    HARD_RS06_KD_RANGE,
    HARD_RS06_KP_RANGE,
    HardwareProfile,
    MITGainPreset,
    resolve_asset_path,
    save_profile_snapshot,
)
from rebot_rt_daemon.backends import ArmBackend
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

# Safety hard limits (never exceeded regardless of user/LLM parameters)
MAX_STEP_DEG = 3.5
MAX_MOS_TEMP_C = 95.0
MIN_ZETA_FLOOR = 0.65

STYLE_TARGETS: dict[str, dict[str, float]] = {
    "soft_teleop": {"zeta": 0.90, "bw_scale": 0.72, "max_overshoot_pct": 5.0},
    "precision_grasp": {"zeta": 0.82, "bw_scale": 1.00, "max_overshoot_pct": 8.0},
    "fast_servo": {"zeta": 0.74, "bw_scale": 1.22, "max_overshoot_pct": 14.0},
}


def second_order_step_model(
    t: np.ndarray, delay_s: float, wn_rad_s: float, zeta: float, gain: float = 1.0
) -> np.ndarray:
    """Analytical delayed second-order unit step response (under/critical/over-damped)."""
    t_arr = np.asarray(t, dtype=np.float64)
    tau = t_arr - float(delay_s)
    y = np.zeros_like(t_arr, dtype=np.float64)
    mask = tau > 0.0
    if not np.any(mask):
        return y
    tm = tau[mask]
    wn = max(float(wn_rad_s), 1e-3)
    z = max(float(zeta), 0.02)
    if z < 0.999:
        wd = wn * math.sqrt(1.0 - z * z)
        env = np.exp(-z * wn * tm)
        ym = 1.0 - env * (np.cos(wd * tm) + (z / math.sqrt(1.0 - z * z)) * np.sin(wd * tm))
    elif z <= 1.001:
        env = np.exp(-wn * tm)
        ym = 1.0 - env * (1.0 + wn * tm)
    else:
        s = math.sqrt(z * z - 1.0)
        r1 = wn * (z - s)
        r2 = wn * (z + s)
        ym = 1.0 - (r2 * np.exp(-r1 * tm) - r1 * np.exp(-r2 * tm)) / (r2 - r1)
    y[mask] = float(gain) * ym
    return y


def simulate_duhamel_step(
    t: np.ndarray, u_norm: np.ndarray, delay_s: float, wn_rad_s: float, zeta: float, gain: float = 1.0
) -> np.ndarray:
    """Discrete Duhamel convolution handling finite-slew command ramps."""
    t_arr = np.asarray(t, dtype=np.float64)
    u = np.asarray(u_norm, dtype=np.float64)
    if t_arr.size < 4:
        return np.zeros_like(t_arr)
    dt = float(np.median(np.diff(t_arr)))
    t_grid = np.arange(t_arr.size, dtype=np.float64) * dt
    ir = second_order_step_model(t_grid, delay_s, wn_rad_s, zeta, gain=gain)
    du = np.diff(u, prepend=u[0])
    return np.convolve(du, ir)[: t_arr.size]


@dataclass
class JointSysIDResult:
    joint_idx: int
    ok: bool
    delay_ms: float
    wn_rad_s: float
    zeta: float
    j_eff_kgm2: float
    overshoot_pct: float
    steady_err_deg: float
    torque_rms_nm: float
    r2: float
    reason: str = "ok"


def analyze_step_response(
    t: np.ndarray,
    q_cmd: np.ndarray,
    q_act: np.ndarray,
    tau_act: np.ndarray | None,
    kp_used: float,
    joint_idx: int = 0,
    pre_s: float = 0.12,
) -> JointSysIDResult:
    """Fit a delayed second-order model via Duhamel convolution and extract J_eff and stability metrics."""
    t_arr = np.asarray(t, dtype=np.float64)
    qc = np.asarray(q_cmd, dtype=np.float64)
    qa = np.asarray(q_act, dtype=np.float64)
    if t_arr.size < 20:
        return JointSysIDResult(joint_idx, False, 0.0, 10.0, 0.7, 0.1, 0.0, 0.0, 0.0, 0.0, "insufficient_samples")

    t_arr = t_arr - t_arr[0]
    n_pre = max(5, min(int(np.searchsorted(t_arr, pre_s)), t_arr.size // 4))
    n_tail = max(5, t_arr.size // 5)

    qc0 = float(np.median(qc[:n_pre]))
    qa0 = float(np.median(qa[:n_pre]))
    qc1 = float(np.median(qc[-n_tail:]))
    qa1 = float(np.median(qa[-n_tail:]))
    delta_cmd = qc1 - qc0
    if abs(delta_cmd) < np.deg2rad(0.3):
        return JointSysIDResult(joint_idx, False, 0.0, 10.0, 0.7, 0.1, 0.0, 0.0, 0.0, 0.0, "step_too_small")

    u_norm = (qc - qc0) / delta_cmd
    y_norm = (qa - qa0) / delta_cmd

    def _resid(params: np.ndarray) -> np.ndarray:
        d_s, wn, z, g = params
        return simulate_duhamel_step(t_arr, u_norm, d_s, wn, z, g) - y_norm

    res = least_squares(
        _resid,
        x0=np.array([0.008, 18.0, 0.70, 1.0]),
        bounds=([0.0, 2.0, 0.05, 0.5], [0.08, 120.0, 2.5, 1.5]),
        max_nfev=300,
    )
    delay_s, wn, zeta, gain = (float(v) for v in res.x)
    y_hat = simulate_duhamel_step(t_arr, u_norm, delay_s, wn, zeta, gain)
    ss_res = float(np.sum((y_norm - y_hat) ** 2))
    ss_tot = float(np.sum((y_norm - np.mean(y_norm)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    j_eff = float(kp_used) / max(wn * wn, 1.0)
    peak_norm = float(np.max(y_norm))
    overshoot_pct = max(0.0, (peak_norm - max(abs(gain), 0.5)) / max(abs(gain), 0.5) * 100.0)
    steady_err_deg = float(abs(np.rad2deg(qc1 - qa1)))
    tau_rms = float(np.std(np.diff(tau_act))) if (tau_act is not None and len(tau_act) > 4) else 0.0

    return JointSysIDResult(
        joint_idx=joint_idx,
        ok=(r2 > 0.70),
        delay_ms=delay_s * 1000.0,
        wn_rad_s=wn,
        zeta=zeta,
        j_eff_kgm2=j_eff,
        overshoot_pct=overshoot_pct,
        steady_err_deg=steady_err_deg,
        torque_rms_nm=tau_rms,
        r2=r2,
        reason="ok" if r2 > 0.70 else f"low_r2_{r2:.2f}",
    )


def synthesize_mit_gains(
    sysid_near: list[JointSysIDResult],
    sysid_far: list[JointSysIDResult],
    kp_baseline: list[float],
    style: Literal["soft_teleop", "precision_grasp", "fast_servo"] = "precision_grasp",
) -> tuple[list[float], list[float], list[float]]:
    """Model-based synthesis of (kp, kd_near, kd_far) locked strictly inside RS06/RS00 ceilings."""
    spec = STYLE_TARGETS[style]
    zeta_star = spec["zeta"]
    bw_scale = spec["bw_scale"]

    kp_out: list[float] = []
    kd_near_out: list[float] = []
    kd_far_out: list[float] = []

    for i in range(6):
        kp_lo, kp_hi = HARD_RS06_KP_RANGE if i < 3 else HARD_RS00_KP_RANGE
        kd_lo, kd_hi = HARD_RS06_KD_RANGE if i < 3 else HARD_RS00_KD_RANGE

        near = sysid_near[i]
        far = sysid_far[i]
        j_near = max(near.j_eff_kgm2, 0.005)
        j_far = max(far.j_eff_kgm2, j_near)
        delay_s = max(near.delay_ms, far.delay_ms, 4.0) * 1e-3

        # Delay-limited safe bandwidth ceiling: wn_max <= 0.45 / delay_s (preserves >=45 deg phase margin)
        wn_delay_cap = 0.45 / delay_s
        wn_target = min(near.wn_rad_s * bw_scale, wn_delay_cap)
        kp_raw = j_near * wn_target * wn_target
        # Blend gently with baseline if SysID fit quality is low
        if not near.ok:
            kp_raw = kp_baseline[i] * bw_scale
        kp_i = float(np.clip(kp_raw, kp_lo, kp_hi))

        # Critical/overdamped kd with hard minimum damping floor against underdamped oscillation
        kd_near_raw = 2.0 * zeta_star * math.sqrt(kp_i * j_near)
        kd_far_raw = 2.0 * zeta_star * math.sqrt(kp_i * j_far)
        kd_floor = 2.0 * MIN_ZETA_FLOOR * math.sqrt(kp_i * j_near)

        kd_n = float(np.clip(max(kd_near_raw, kd_floor), kd_lo, kd_hi))
        kd_f = float(np.clip(max(kd_far_raw, kd_n), kd_lo, kd_hi))

        kp_out.append(round(kp_i, 3))
        kd_near_out.append(round(kd_n, 3))
        kd_far_out.append(round(kd_f, 3))

    return kp_out, kd_near_out, kd_far_out


@dataclass
class AutotuneReport:
    style: str
    accepted: bool
    rolled_back: bool
    rollback_reason: str
    kp_before: list[float]
    kd_near_before: list[float]
    kd_far_before: list[float]
    kp_after: list[float]
    kd_near_after: list[float]
    kd_far_after: list[float]
    sysid_near: list[JointSysIDResult]
    sysid_far: list[JointSysIDResult]
    verify_metrics: list[JointSysIDResult]
    snapshot_path: Path | None = None
    notes: list[str] = field(default_factory=list)


class MITGainAutoTuner:
    """Safe 4-stage closed-loop MIT kp/kd auto-tuner with oscillation auto-rollback."""

    def __init__(self, profile: HardwareProfile, backend: ArmBackend, dt_s: float | None = None) -> None:
        self.profile = profile
        self.robot_cfg = profile.primary_robot()
        self.backend = backend
        if dt_s is not None:
            self.dt_s = float(dt_s)
        elif hasattr(backend, "model") and hasattr(backend, "substeps"):
            self.dt_s = float(backend.model.opt.timestep) * int(backend.substeps)
        else:
            self.dt_s = 0.005
        urdf_p = resolve_asset_path(self.robot_cfg.assets.urdf)
        self._is_real_hw = not hasattr(backend, "inject_can_fail_remaining") and not hasattr(backend, "model")
        self._dyn: PinocchioDynamicsModel | None = (
            PinocchioDynamicsModel(
                urdf_p,
                tcp_frame=self.robot_cfg.assets.tcp_frame,
                joint_offset_rad=self.robot_cfg.joint_offset_rad,
                extra_payload_mass_kg=self.robot_cfg.mit_v15.gravity_payload_mass_kg,
                extra_payload_com_link6_m=self.robot_cfg.mit_v15.gravity_payload_com_link6_m,
            )
            if urdf_p.exists() and not hasattr(backend, "inject_can_fail_remaining")
            else None
        )

    def _gravity_ff(self, q: np.ndarray, *, shutdown_mode: bool = False) -> np.ndarray:
        if self._dyn is None:
            return np.zeros(6, dtype=np.float64)
        return self._dyn.compute_p3_gravity_tau(q, self.dt_s, self.robot_cfg.mit_v15, shutdown_mode=shutdown_mode)

    def _pace_tick(self, next_t: float) -> float:
        next_t += self.dt_s
        if self._is_real_hw:
            rem = next_t - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()
        return next_t

    def _smooth_move(
        self,
        q_target: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        duration_s: float = 0.6,
        *,
        shutdown_mode: bool = False,
    ) -> None:
        fb = self.backend.read_feedback()
        q_start = fb.q_act.copy()
        max_disp = float(np.max(np.abs(q_target - q_start)))
        min_dur = (1.5 * max_disp / 0.45) if (self._is_real_hw and max_disp > 0.02) else duration_s
        dur = max(duration_s, min_dur)
        steps = max(10, int(round(dur / self.dt_s)))
        zero6 = np.zeros(6, dtype=np.float64)
        next_t = time.perf_counter()
        for k in range(1, steps + 1):
            u = k / float(steps)
            s = u * u * (3.0 - 2.0 * u)
            q_des = (1.0 - s) * q_start + s * q_target
            self.backend.send_mit(
                q_des,
                zero6,
                kp,
                kd,
                self._gravity_ff(q_des, shutdown_mode=shutdown_mode),
                self.robot_cfg.end_effector.open_deg,
            )
            next_t = self._pace_tick(next_t)

    def _run_single_joint_step(
        self,
        joint_idx: int,
        q_base: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        step_deg: float,
        *,
        pre_s: float = 0.12,
        hold_s: float = 0.55,
        ramp_s: float = 0.025,
    ) -> tuple[JointSysIDResult, bool, str]:
        """Excite a single joint by <= MAX_STEP_DEG while holding all other 5 joints safely."""
        amp_rad = math.copysign(math.radians(min(abs(step_deg), MAX_STEP_DEG)), step_deg)
        n_pre = int(round(pre_s / self.dt_s))
        n_ramp = max(1, int(round(ramp_s / self.dt_s)))
        n_hold = int(round(hold_s / self.dt_s))
        total_steps = n_pre + n_ramp + n_hold

        t_log = np.zeros(total_steps, dtype=np.float64)
        q_cmd_log = np.zeros(total_steps, dtype=np.float64)
        q_act_log = np.zeros(total_steps, dtype=np.float64)
        tau_log = np.zeros(total_steps, dtype=np.float64)

        # Smoothly move to and settle at base pose with gravity feedforward
        zero6 = np.zeros(6, dtype=np.float64)
        self._smooth_move(q_base, kp, kd, duration_s=0.5)
        next_t = time.perf_counter()
        for _ in range(30):
            self.backend.send_mit(q_base, zero6, kp, kd, self._gravity_ff(q_base), self.robot_cfg.end_effector.open_deg)
            next_t = self._pace_tick(next_t)

        aborted = False
        abort_reason = ""
        t0 = time.perf_counter()
        next_t = t0
        for k in range(total_steps):
            q_des = q_base.copy()
            if k >= n_pre:
                u = min(1.0, (k - n_pre + 1) / float(n_ramp))
                q_des[joint_idx] = q_base[joint_idx] + u * amp_rad
            self.backend.send_mit(q_des, zero6, kp, kd, self._gravity_ff(q_des), self.robot_cfg.end_effector.open_deg)
            fb = self.backend.read_feedback()

            t_log[k] = (time.perf_counter() - t0) if self._is_real_hw else (k * self.dt_s)
            q_cmd_log[k] = q_des[joint_idx]
            q_act_log[k] = fb.q_act[joint_idx]
            tau_log[k] = fb.tau_act[joint_idx]

            # Real-time safety abort guards (MOS temp & tracking runaway)
            if float(np.max(fb.t_mos_c)) >= MAX_MOS_TEMP_C:
                aborted = True
                abort_reason = f"mos_overtemp_{float(np.max(fb.t_mos_c)):.1f}C"
                break
            err_deg = abs(math.degrees(q_des[joint_idx] - fb.q_act[joint_idx]))
            if err_deg > abs(step_deg) + 6.0:
                aborted = True
                abort_reason = f"tracking_runaway_{err_deg:.1f}deg"
                break
            next_t = self._pace_tick(next_t)

        # Smoothly return to base pose
        next_t = time.perf_counter()
        for k in range(25):
            u = 1.0 - (k + 1) / 25.0
            q_ret = q_base.copy()
            q_ret[joint_idx] = q_base[joint_idx] + u * amp_rad
            self.backend.send_mit(q_ret, zero6, kp, kd, self._gravity_ff(q_ret), self.robot_cfg.end_effector.open_deg)
            next_t = self._pace_tick(next_t)

        if aborted:
            return (
                JointSysIDResult(joint_idx, False, 0.0, 10.0, 0.5, 0.1, 99.0, 99.0, 99.0, 0.0, abort_reason),
                True,
                abort_reason,
            )
        res = analyze_step_response(t_log, q_cmd_log, q_act_log, tau_log, float(kp[joint_idx]), joint_idx=joint_idx)
        return res, False, ""

    def run(
        self,
        *,
        style: Literal["soft_teleop", "precision_grasp", "fast_servo"] = "precision_grasp",
        step_deg: float = 2.5,
        snapshot_dir: str | Path | None = None,
        candidate_override: tuple[list[float], list[float], list[float]] | None = None,
    ) -> AutotuneReport:
        """Execute all 4 stages safely, rolling back immediately and parking/disabling in finally."""
        step_safe = min(max(abs(step_deg), 1.0), MAX_STEP_DEG)
        kp_before = [float(m.kp) for m in self.robot_cfg.motors[:6]]
        kd_near_before = list(self.robot_cfg.mit_v15.gain_sched_kd_near)
        kd_far_before = list(self.robot_cfg.mit_v15.gain_sched_kd_far)

        q_near = np.asarray(self.robot_cfg.home_joints_rad, dtype=np.float64)
        q_far = q_near + np.array([0.0, 0.35, -0.25, 0.10, 0.0, 0.0], dtype=np.float64)
        kp_arr = np.asarray(kp_before, dtype=np.float64)
        kd_n_arr = np.asarray(kd_near_before, dtype=np.float64)
        kd_f_arr = np.asarray(kd_far_before, dtype=np.float64)

        if self._is_real_hw:
            raise RuntimeError("独立自整定不能绕过 RT 整机保护，请使用 MuJoCo")
        self.backend.connect()
        self.backend.enable()
        if self._dyn is not None:
            self._dyn.reset_gravity_ramp()

        try:
            # Stage 1: Dual-pose small-amplitude SysID with current stable baseline gains
            sysid_near: list[JointSysIDResult] = []
            sysid_far: list[JointSysIDResult] = []
            for j in range(6):
                r_n, ab_n, why_n = self._run_single_joint_step(j, q_near, kp_arr, kd_n_arr, step_safe)
                sysid_near.append(r_n)
                if ab_n:
                    return AutotuneReport(
                        style, False, True, f"stage1_near_J{j+1}:{why_n}",
                        kp_before, kd_near_before, kd_far_before,
                        kp_before, kd_near_before, kd_far_before,
                        sysid_near, sysid_far, [],
                    )
                r_f, ab_f, why_f = self._run_single_joint_step(j, q_far, kp_arr, kd_f_arr, step_safe)
                sysid_far.append(r_f)
                if ab_f:
                    return AutotuneReport(
                        style, False, True, f"stage1_far_J{j+1}:{why_f}",
                        kp_before, kd_near_before, kd_far_before,
                        kp_before, kd_near_before, kd_far_before,
                        sysid_near, sysid_far, [],
                    )

            # Stage 2: Physics-constrained synthesis (or explicit test candidate)
            if candidate_override is not None:
                kp_cand, kd_n_cand, kd_f_cand = candidate_override
            else:
                kp_cand, kd_n_cand, kd_f_cand = synthesize_mit_gains(sysid_near, sysid_far, kp_before, style=style)

            # Stage 3: Slew-limited closed-loop verification at BOTH q_near and q_far (bidirectional)
            verify_metrics: list[JointSysIDResult] = []
            max_os = STYLE_TARGETS[style]["max_overshoot_pct"]
            kp_c_arr = np.asarray(kp_cand, dtype=np.float64)
            kd_nc_arr = np.asarray(kd_n_cand, dtype=np.float64)
            kd_fc_arr = np.asarray(kd_f_cand, dtype=np.float64)

            for j in range(6):
                r_v, aborted, why = self._run_single_joint_step(j, q_near, kp_c_arr, kd_nc_arr, step_safe)
                r_v_neg, ab_neg, why_neg = self._run_single_joint_step(j, q_near, kp_c_arr, kd_nc_arr, -step_safe)
                r_vf, ab_f, why_f = self._run_single_joint_step(j, q_far, kp_c_arr, kd_fc_arr, step_safe)
                verify_metrics.append(r_v)
                worst_os = max(r_v.overshoot_pct, r_v_neg.overshoot_pct, r_vf.overshoot_pct)
                worst_zeta = min(r_v.zeta, r_v_neg.zeta, r_vf.zeta)
                any_abort = aborted or ab_neg or ab_f
                abort_why = why if aborted else (why_neg if ab_neg else why_f)
                oscillating = worst_os > max_os * 1.8 or worst_zeta < 0.45
                if any_abort or oscillating:
                    reason = abort_why if any_abort else f"oscillation_J{j+1}_os={worst_os:.1f}%_zeta={worst_zeta:.2f}"
                    self.backend.send_mit(
                        q_near, np.zeros(6), kp_arr, kd_n_arr, self._gravity_ff(q_near), self.robot_cfg.end_effector.open_deg
                    )
                    return AutotuneReport(
                        style=style,
                        accepted=False,
                        rolled_back=True,
                        rollback_reason=reason,
                        kp_before=kp_before,
                        kd_near_before=kd_near_before,
                        kd_far_before=kd_far_before,
                        kp_after=kp_before,
                        kd_near_after=kd_near_before,
                        kd_far_after=kd_far_before,
                        sysid_near=sysid_near,
                        sysid_far=sysid_far,
                        verify_metrics=verify_metrics,
                        notes=[f"Auto-rolled back to baseline stable gains due to: {reason}"],
                    )

            # Stage 4: Versioned writeback into HardwareProfile.mit_presets
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            preset = MITGainPreset(
                style=style,
                kp=kp_cand,
                kd_near=kd_n_cand,
                kd_far=kd_f_cand,
                created_at_utc=now_utc,
                metrics={
                    "max_overshoot_pct": round(max(m.overshoot_pct for m in verify_metrics), 2),
                    "min_zeta": round(min(m.zeta for m in verify_metrics), 3),
                    "max_steady_err_deg": round(max(m.steady_err_deg for m in verify_metrics), 3),
                },
            )
            self.robot_cfg.mit_presets[style] = preset
            self.robot_cfg.active_mit_preset = style
            for i in range(6):
                self.robot_cfg.motors[i].kp = kp_cand[i]
                self.robot_cfg.motors[i].kd = kd_n_cand[i]
            self.robot_cfg.mit_v15.gain_sched_kd_near = list(kd_n_cand)
            self.robot_cfg.mit_v15.gain_sched_kd_far = list(kd_f_cand)
            self.robot_cfg.calibration_status.mit_gains_stale = False
            self.robot_cfg.calibration_status.last_updated_utc = now_utc

            snap = save_profile_snapshot(self.profile, snapshot_dir=snapshot_dir, tag=f"autotune_{style}")
            return AutotuneReport(
                style=style,
                accepted=True,
                rolled_back=False,
                rollback_reason="",
                kp_before=kp_before,
                kd_near_before=kd_near_before,
                kd_far_before=kd_far_before,
                kp_after=kp_cand,
                kd_near_after=kd_n_cand,
                kd_far_after=kd_f_cand,
                sysid_near=sysid_near,
                sysid_far=sysid_far,
                verify_metrics=verify_metrics,
                snapshot_path=snap,
                notes=[f"Preset '{style}' verified and committed to {snap}"],
            )
        finally:
            try:
                if self.backend.enabled and self._is_real_hw:
                    self._smooth_move(np.zeros(6, dtype=np.float64), kp_arr, kd_n_arr, duration_s=1.2, shutdown_mode=True)
            except Exception:
                pass
            try:
                self.backend.disable()
            except Exception:
                pass
            try:
                self.backend.close()
            except Exception:
                pass
