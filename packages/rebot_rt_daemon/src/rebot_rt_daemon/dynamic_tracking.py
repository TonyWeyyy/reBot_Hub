"""Shared 50 Hz reference / 200 Hz safety-filtered stage-two controller."""
from __future__ import annotations

import numpy as np

from .mit_v15_core import compute_p1_mit_step
from .safety_shield import ControlCommand

REFERENCE_DT = .020
MAX_REFERENCE_GAP = .055
MAX_COMMAND_LAG = .060


def tracking_config(robot):
    """Fields consumed by the shared controller. Older daemons lack this contract."""
    mit = robot.mit_v15.model_dump(mode="json")
    return dict(version=1, reference_dt=REFERENCE_DT, control_hz=robot.control_hz,
                shield=robot.safety_shield.model_dump(mode="json"),
                velocity={k: v for k, v in mit.items() if k.startswith("vel_ff_")})


class TrackingAbort(RuntimeError):
    """The streamed reference can no longer be followed safely."""


class DynamicTracker:
    def __init__(self):
        self.velocity = np.zeros(6)
        self.request = np.zeros(6)
        self.ff = np.zeros(6)
        self.reason = ""
        self.error = 0.

    def step(self, dyn, shield, cfg, q, goal, slope, dt, age, cap, thermal=1.):
        """Interpolate the *current* packet only. Never integrate a stale slope.

        The bridge supplies the endpoint and secant velocity of a 20 ms leg.
        Correction is proportional to absolute reference error even at rest.
        The shield has final authority, including over acceleration smoothing.
        """
        if (not 0 < dt <= MAX_REFERENCE_GAP or not 0 <= age <= MAX_REFERENCE_GAP
                or not 0 < cap <= 1. or not np.isfinite([q, goal, slope]).all()):
            raise TrackingAbort("dynamic_reference_invalid")
        acc = 1.75 if cap <= .5 else 3.5
        rem = max(0., REFERENCE_DT - age - dt)
        ref = goal - slope * rem
        delta = ref - q
        self.error = float(np.max(np.abs(delta)))
        if self.error > MAX_COMMAND_LAG:
            raise TrackingAbort("dynamic_reference_lag")
        # Saturate the feedforward horizon at the endpoint, including packet loss.
        lead = slope if age < REFERENCE_DT else np.zeros(6)
        request = lead + 12. * (delta - lead * dt)
        request = np.clip(request, self.request - acc * dt, self.request + acc * dt)
        request = np.clip(request, -cap, cap)
        self.request = request
        tcp, _, jac = dyn.fk_and_jacobian(q)
        twist = jac @ request
        result = shield.filter(
            ControlCommand(twist[:3], twist[3:], request, tcp, jac), q, dt,
            thermal_speed_scale=thermal, max_joint_speed_cap=cap,
        )
        velocity = (result.q_cmd_next - q) / dt
        if (result.shield_reason == "ok" and not result.trigger_return_home
                and np.max(np.abs(velocity - self.velocity)) > acc * dt + 1e-8):
            # Exiting a damped singularity can release the entire rate constraint
            # in one tick. Recheck the slew-limited request through the shield.
            self.request = np.clip(request, self.velocity - acc * dt, self.velocity + acc * dt)
            twist = jac @ self.request
            result = shield.filter(
                ControlCommand(twist[:3], twist[3:], self.request, tcp, jac), q, dt,
                thermal_speed_scale=thermal, max_joint_speed_cap=cap,
            )
            velocity = (result.q_cmd_next - q) / dt
        self.reason = result.shield_reason
        if (result.trigger_return_home or not np.isfinite(velocity).all()
                or np.max(np.abs(velocity - self.velocity)) > acc * dt + 1e-8):
            # Do not smooth *through* a newly imposed tighter safety limit.
            raise TrackingAbort("dynamic_shield_stop:" + self.reason)
        self.velocity = velocity
        ff = np.empty(6)
        for i in range(6):
            _, ff[i], _ = compute_p1_mit_step(
                result.q_cmd_next[i], q[i], result.dq_ff_safe[i], self.ff[i],
                max_speed=cap, period=dt, elapsed=age,
                vel_ff_enable=cfg.vel_ff_enable, vel_ff_scale=cfg.vel_ff_scale[i],
                foh_enable=False, foh_upper_dt_s=cfg.foh_upper_dt_s,
                watchdog_s=cfg.vel_ff_watchdog_s, watchdog_tau_s=cfg.vel_ff_watchdog_tau_s,
                lpf_tau_s=cfg.vel_ff_lpf_tau_s, mit_vel_mode=True,
            )
        self.ff = np.clip(np.clip(ff, self.ff - acc * dt, self.ff + acc * dt), -cap, cap)
        return result.q_cmd_next, self.ff.copy()
