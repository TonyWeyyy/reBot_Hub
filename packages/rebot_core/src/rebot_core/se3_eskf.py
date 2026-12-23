"""12-DoF SE(3) Error-State Kalman Filter (ESKF) for dynamic 6D object tracking.

Ported cleanly from `04_dynamic_6d_cbf_grasping/src/dynamic_cbf/perception/se3_ekf.py`
for reBot Hub v2.0 with zero external dependencies beyond NumPy.

State layout (nominal):
    p (3): position in base frame (m)
    v (3): linear velocity in base frame (m/s)
    q (4): unit quaternion [w, x, y, z] (obj -> base)
    w (3): angular velocity in body/base frame (rad/s)

Error state (12-DoF):
    [dp(3), dv(3), dtheta(3), dw(3)]
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-9:
        return quat_normalize(np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=np.float64))
    axis = rv / angle
    half = 0.5 * angle
    s = math.sin(half)
    return quat_normalize(np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64))


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-9:
        return 2.0 * q[1:]
    angle = 2.0 * math.atan2(s, float(q[0]))
    return (q[1:] / s) * angle


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S])
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S])
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S])
    return quat_normalize(q)


def quat_to_rpy_deg(q: np.ndarray) -> Tuple[float, float, float]:
    R = quat_to_rotmat(q)
    sy = math.sqrt(max(0.0, R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    if sy > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


class SE3ESKF:
    """12-DoF Error-State Kalman Filter on SE(3) with constant linear & angular velocity."""

    def __init__(
        self,
        *,
        pos_m: np.ndarray | None = None,
        quat_wxyz: np.ndarray | None = None,
        pos_process_std: float = 0.004,
        vel_process_std: float = 0.25,
        rot_process_std: float = 0.03,
        ang_vel_process_std: float = 0.80,
        meas_pos_std: float = 0.008,
        meas_rot_std: float = 0.08,
        vel_damping_tau_s: float = 1.6,
        max_mahalanobis: float = 5.5,
    ) -> None:
        self.p = np.zeros(3, dtype=np.float64) if pos_m is None else np.asarray(pos_m, dtype=np.float64).reshape(3).copy()
        self.v = np.zeros(3, dtype=np.float64)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_wxyz is None else quat_normalize(quat_wxyz)
        self.w = np.zeros(3, dtype=np.float64)

        self.P = np.diag(
            [0.02**2] * 3 + [0.15**2] * 3 + [0.15**2] * 3 + [0.5**2] * 3
        ).astype(np.float64)
        self.Q_base = np.diag(
            [pos_process_std**2] * 3
            + [vel_process_std**2] * 3
            + [rot_process_std**2] * 3
            + [ang_vel_process_std**2] * 3
        ).astype(np.float64)
        self.R_meas = np.diag([meas_pos_std**2] * 3 + [meas_rot_std**2] * 3).astype(np.float64)
        self.vel_damping_tau_s = float(max(0.2, vel_damping_tau_s))
        self.max_mahalanobis = float(max(2.0, max_mahalanobis))
        self.initialized = pos_m is not None
        self.last_mahalanobis = 0.0
        self.rejected_updates = 0

    def reset(self, pos_m: np.ndarray, quat_wxyz: np.ndarray | None = None) -> None:
        self.p = np.asarray(pos_m, dtype=np.float64).reshape(3).copy()
        self.v = np.zeros(3, dtype=np.float64)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_wxyz is None else quat_normalize(quat_wxyz)
        self.w = np.zeros(3, dtype=np.float64)
        self.P = np.diag([0.02**2] * 3 + [0.15**2] * 3 + [0.15**2] * 3 + [0.5**2] * 3).astype(np.float64)
        self.initialized = True
        self.last_mahalanobis = 0.0

    def predict(self, dt: float) -> None:
        dt = float(np.clip(dt, 1e-4, 1.0))
        if not self.initialized:
            return
        decay = math.exp(-dt / self.vel_damping_tau_s)
        self.p = self.p + self.v * dt
        self.v = self.v * decay
        dq = rotvec_to_quat(self.w * dt)
        self.q = quat_normalize(quat_mul(dq, self.q))
        self.w = self.w * decay

        F = np.eye(12, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 3:6] = np.eye(3) * decay
        F[6:9, 6:9] = np.eye(3) - _skew(self.w * dt)
        F[6:9, 9:12] = np.eye(3) * dt
        F[9:12, 9:12] = np.eye(3) * decay

        self.P = F @ self.P @ F.T + self.Q_base * dt
        self.P = 0.5 * (self.P + self.P.T)

    def update(
        self,
        pos_meas_m: np.ndarray,
        quat_meas_wxyz: np.ndarray | None = None,
        *,
        meas_pos_std: float | None = None,
        meas_rot_std: float | None = None,
        gate: bool = True,
    ) -> bool:
        pos_meas = np.asarray(pos_meas_m, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos_meas)):
            return False
        if quat_meas_wxyz is not None:
            q_meas = quat_normalize(quat_meas_wxyz)
            if not np.all(np.isfinite(q_meas)):
                q_meas = self.q.copy()
        else:
            q_meas = self.q.copy()

        if not self.initialized:
            self.reset(pos_meas, q_meas)
            return True

        H = np.zeros((6, 12), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)

        r_pos = pos_meas - self.p
        # Align hemisphere for shortest SO(3) geodesic error
        if float(np.dot(q_meas, self.q)) < 0.0:
            q_meas = -q_meas
        q_err = quat_mul(q_meas, quat_conj(self.q))
        r_rot = quat_to_rotvec(q_err)
        if quat_meas_wxyz is None:
            r_rot[:] = 0.0
        innov = np.concatenate([r_pos, r_rot])

        R = self.R_meas.copy()
        if meas_pos_std is not None:
            R[0:3, 0:3] = np.eye(3) * (float(meas_pos_std) ** 2)
        if meas_rot_std is not None:
            R[3:6, 3:6] = np.eye(3) * (float(meas_rot_std) ** 2)
        elif quat_meas_wxyz is None:
            R[3:6, 3:6] = np.eye(3) * 1e4  # position-only update

        S = H @ self.P @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
            maha = math.sqrt(max(0.0, float(innov.T @ S_inv @ innov)))
        except np.linalg.LinAlgError:
            self.rejected_updates += 1
            return False

        self.last_mahalanobis = maha
        if gate and maha > self.max_mahalanobis:
            self.rejected_updates += 1
            return False

        K = self.P @ H.T @ S_inv
        dx = K @ innov

        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        spd = float(np.linalg.norm(self.v))
        if spd > 1.2:
            self.v *= 1.2 / spd
        self.q = quat_normalize(quat_mul(rotvec_to_quat(dx[6:9]), self.q))
        self.w = self.w + dx[9:12]
        w_spd = float(np.linalg.norm(self.w))
        if w_spd > 4.0:
            self.w *= 4.0 / w_spd

        I_KH = np.eye(12, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def predict_lead(self, lead_s: float) -> Tuple[np.ndarray, np.ndarray]:
        lead = float(np.clip(lead_s, 0.0, 1.5))
        p_lead = self.p + self.v * lead
        q_lead = quat_normalize(quat_mul(rotvec_to_quat(self.w * lead), self.q))
        return p_lead, q_lead
