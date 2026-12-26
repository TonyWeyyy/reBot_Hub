"""Offline-testable differential payload estimator. Never advances P3 filter state."""

from collections import deque
import time
import numpy as np
from rebot_contracts import ArmPayloadEstimate


def estimate_weight_from_torque_delta(delta_tau, jacobian_z):
    d, j = map(lambda x: np.asarray(x, dtype=float), (delta_tau, jacobian_z))
    if d.shape != (6,) or j.shape != (6,) or not np.isfinite([d, j]).all():
        return ArmPayloadEstimate(reason="invalid_feedback")
    if np.linalg.norm(j) < 0.05:
        return ArmPayloadEstimate(reason="singular")
    weight = float(j @ d / (j @ j))
    if not 0.25 <= weight <= 25.0:
        return ArmPayloadEstimate(reason="out_of_range")
    residual = float(np.linalg.norm(d - weight * j))
    confidence = max(0.0, 1 - residual / max(0.05, float(np.linalg.norm(d))))
    valid = confidence >= 0.75 and residual <= 0.35
    return ArmPayloadEstimate(
        valid=valid,
        estimated_weight_n=weight,
        confidence=confidence,
        residual_nm=residual,
        reason="ok" if valid else "high_residual",
    )


class L0GravityPayloadEstimator:
    def __init__(self):
        self.window = deque(maxlen=16)
        self.baseline = None

    def push(self, fb, stamp):
        if (
            not fb.can_ok
            or not np.isfinite([fb.q_act, fb.tau_act, fb.dq_act]).all()
            or np.max(abs(fb.dq_act)) > 0.035
        ):
            self.window.clear()
        elif not self.window or stamp > self.window[-1][0]:
            self.window.append((stamp, fb.q_act.copy(), fb.tau_act.copy()))

    def capture(self, dyn, cfg, baseline=False):
        if baseline:
            self.baseline = None
        rows = list(self.window)
        self.window.clear()
        if (
            len(rows) != 16
            or not 0 <= time.monotonic() - rows[-1][0] <= 0.04
            or not 0.06 <= rows[-1][0] - rows[0][0] <= 0.14
        ):
            return ArmPayloadEstimate(reason="window_incomplete")
        _, q, tau = zip(*rows)
        if np.max(np.std(tau, axis=0)) > 0.12 or np.max(np.ptp(q, axis=0)) > 0.004:
            return ArmPayloadEstimate(reason="unsteady")
        q = np.mean(q, axis=0)
        g = dyn.eval_calibrated_static_gravity(q, cfg)
        if g is None or not np.isfinite(g).all():
            return ArmPayloadEstimate(reason="uncalibrated_arm")
        pos, rot, J = dyn.fk_and_jacobian(q)
        corrected = np.mean(tau, axis=0) - g
        if baseline:
            self.baseline = (pos, rot, corrected, rows[-1][0])
            return ArmPayloadEstimate(reason="baseline_ready")
        if self.baseline is None:
            return ArmPayloadEstimate(reason="missing_baseline")
        p0, r0, t0, stamp = self.baseline
        self.baseline = None
        if (
            rows[0][0] <= stamp
            or rows[-1][0] - stamp > 5
            or np.linalg.norm(pos - p0 - [0, 0, 0.02]) > 0.008
            or np.linalg.norm(rot - r0) > 0.06
        ):
            return ArmPayloadEstimate(reason="invalid_lift")
        return estimate_weight_from_torque_delta(corrected - t0, J[2])
