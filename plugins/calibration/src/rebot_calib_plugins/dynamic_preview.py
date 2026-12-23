"""Exercise the actual stage-two packet follower before taking a motor lease."""
from __future__ import annotations

import numpy as np

from rebot_rt_daemon.dynamic_tracking import DynamicTracker, REFERENCE_DT, TrackingAbort
from rebot_rt_daemon.safety_shield import SafetyShield


def replay(dyn, robot, wall, points, cap, *, jitter=False):
    shield = SafetyShield(robot.safety_shield, dyn.q_min, dyn.q_max)
    follower = DynamicTracker()
    q = np.array(points[0], float)
    min_stop = float("inf")
    peak_lag = peak_speed = peak_acc = 0.
    period = 1. / robot.control_hz
    now = 0.
    seq = 0
    tick = 0
    # Continue the final hold heartbeats through settling.
    points = np.vstack((points, np.tile(points[-1], (13, 1))))
    while seq < len(points):
        # Alternating 1-tick delivery delay; a delayed packet never advances the reference twice.
        if now + 1e-9 >= seq * REFERENCE_DT + (period if jitter and seq % 11 == 7 else 0.):
            goal = np.array(points[seq], float)
            slope = (goal - points[max(0, seq - 1)]) / REFERENCE_DT
            sent = min(now, seq * REFERENCE_DT)
            seq += 1
        dt = period * ((.96, 1.04, 1., 1.)[tick % 4] if jitter else 1.)
        previous = follower.velocity
        nxt, ff = follower.step(dyn, shield, robot.mit_v15, q, goal, slope, dt, now - sent, cap)
        velocity = follower.velocity
        peak_speed = max(peak_speed, float(np.max(np.abs(velocity))))
        peak_acc = max(peak_acc, float(np.max(np.abs(velocity - previous))) / dt)
        peak_lag = max(peak_lag, follower.error)
        # Offset and noise allowances augment, never replace, the measured L0 gate.
        gap = np.where(velocity >= 0., .020, -.020)
        _, _, stop, part = wall.predict(q - gap, np.abs(velocity) + .12, nxt, ff, dt)
        if stop <= wall.margin + .035:
            raise TrackingAbort(f"dynamic_stop:{part} ({stop*1000:.1f} mm, frame {seq})")
        min_stop = min(min_stop, stop)
        q = nxt
        tick += 1
        now += dt
    return dict(min_stop_m=min_stop, max_lag_rad=peak_lag, max_speed=peak_speed, max_acc=peak_acc)


def excitation_quality(dyn, train, cutoff, trim, coulomb_v0):
    """Evaluate the design matrix independently of unknown measured torque."""
    from .two_stage_sysid import (
        assess_dynamic_data_sufficiency, build_dynamic_regressor_matrix,
        build_structural_dynamic_base, preprocess_dynamic_series,
    )
    ctx = build_structural_dynamic_base(dyn.arm6_model_copy(), dynamic_only=True)
    ds = preprocess_dynamic_series(
        train["time"], train["q"], train["qd"], np.zeros_like(train["q"]),
        filter_cutoff_hz=cutoff, trim_edges=trim,
    )
    # Only W is used. An empty gravity coefficient vector still removes Y_gravity
    # from the regressor, exactly as for real identification with locked stage 1.
    matrix, *_ = build_dynamic_regressor_matrix(
        ctx, ds, static_gravity={"idx_g": [], "pi_g": []}, coulomb_v0=coulomb_v0,
    )
    suff = assess_dynamic_data_sufficiency(matrix, ds, ctx)
    q_span = ds["qpos"].max(axis=0) - ds["qpos"].min(axis=0)
    qd_max = np.abs(ds["qvel"]).max(axis=0)
    qdd_max = np.abs(ds["qacc"]).max(axis=0)
    suff["min_q_span_rad"] = round(float(q_span.min()), 4)
    suff["min_qd_rad_s"] = round(float(qd_max.min()), 4)
    suff["min_qdd_rad_s2"] = round(float(qdd_max.min()), 4)
    suff["per_joint_qdd_max"] = [round(float(x), 4) for x in qdd_max]
    return suff
