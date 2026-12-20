"""100 Hz Control Barrier Function QP (CBF-QP) safety projection filter."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from rebot_contracts import ObstacleField


def _quat_wxyz_to_rot(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = float(np.sqrt(w * w + x * x + y * y + z * z))
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class CBFResult:
    dq_safe: np.ndarray
    active: bool
    min_clearance_m: float
    solver_status: str


class CBFQPFilter:
    """Projects nominal joint velocity dq_nom into the forward-invariant collision-free set.

    Solves:
        min  0.5 ||dq - dq_nom||^2
        s.t. n_k^T J_pos dq >= -alpha * h_k(q)   for each obstacle sphere / box + table plane
             -dq_max <= dq <= dq_max
    """

    def __init__(
        self,
        alpha_gain: float = 2.0,
        safety_margin_m: float = 0.03,
        tcp_radius_m: float = 0.045,
        dq_max: np.ndarray | None = None,
        enabled: bool = True,
    ) -> None:
        self.alpha_gain = float(alpha_gain)
        self.safety_margin_m = float(safety_margin_m)
        self.tcp_radius_m = float(tcp_radius_m)
        self.dq_max = np.asarray(dq_max if dq_max is not None else [1.0] * 6, dtype=np.float64)
        self.enabled = bool(enabled)
        self._last_solve_mono = 0.0
        self._last_result: CBFResult | None = None
        self._min_solve_dt_s = 0.01  # Respect 100 Hz CBF update rate

    def filter_velocity(
        self,
        dq_nom: np.ndarray,
        tcp_pos: np.ndarray,
        jacobian_6x6: np.ndarray,
        obstacles: ObstacleField | None,
        *,
        exempt_center_m: tuple[float, float, float] | None = None,
        exempt_radius_m: float = 0.14,
    ) -> CBFResult:
        dq_nom = np.asarray(dq_nom, dtype=np.float64)
        if not self.enabled:
            return CBFResult(dq_nom.copy(), False, float("inf"), "disabled")
        if obstacles is None:
            return CBFResult(dq_nom.copy(), False, float("inf"), "no_obstacles")

        now_ns = time.monotonic_ns()
        J_pos = jacobian_6x6[:3, :]
        rows_a: list[np.ndarray] = []
        rows_l: list[float] = []
        min_h = float("inf")
        exempt_arr = np.asarray(exempt_center_m, dtype=np.float64) if exempt_center_m is not None else None

        # Table plane barrier (only active when table_z_m is explicitly finite and > -0.5)
        if np.isfinite(obstacles.table_z_m) and obstacles.table_z_m > -0.5 and (obstacles.spheres or obstacles.boxes):
            h_table = float(tcp_pos[2]) - (float(obstacles.table_z_m) + self.safety_margin_m * 0.5)
            min_h = min(min_h, h_table)
            rows_a.append(np.array([0.0, 0.0, 1.0]) @ J_pos)
            rows_l.append(-self.alpha_gain * h_table)

        # Sphere obstacles
        for sph in obstacles.spheres:
            c = np.asarray(sph.center_m, dtype=np.float64)
            if exempt_arr is not None and float(np.linalg.norm(c - exempt_arr)) <= exempt_radius_m:
                continue
            diff = tcp_pos - c
            dist = float(np.linalg.norm(diff))
            r_eff = sph.radius_m + self.tcp_radius_m + self.safety_margin_m
            h = dist - r_eff
            min_h = min(min_h, h)
            if dist < 1e-6:
                normal = np.array([0.0, 0.0, 1.0])
            else:
                normal = diff / dist
            # Add dynamic obstacle velocity feedforward if moving toward robot
            v_obs_proj = float(np.dot(normal, np.asarray(sph.velocity_m_s, dtype=np.float64)))
            rows_a.append(normal @ J_pos)
            rows_l.append(-self.alpha_gain * h + v_obs_proj)

        # Oriented box obstacles with expiry check and nearest-face interior normal
        for box in obstacles.boxes:
            if box.expires_monotonic_ns > 0 and now_ns > box.expires_monotonic_ns:
                continue
            c = np.asarray(box.center_m, dtype=np.float64)
            if exempt_arr is not None and float(np.linalg.norm(c - exempt_arr)) <= exempt_radius_m:
                continue
            he = np.asarray(box.half_extents_m, dtype=np.float64)
            R = _quat_wxyz_to_rot(box.quat_wxyz)
            p_local = R.T @ (tcp_pos - c)
            closest_local = np.clip(p_local, -he, he)
            diff_local = p_local - closest_local
            dist = float(np.linalg.norm(diff_local))
            r_eff = self.tcp_radius_m + self.safety_margin_m
            if dist > 1e-6:
                h = dist - r_eff
                normal_local = diff_local / dist
            else:
                # Inside box: push out along nearest face instead of blind +Z
                pen = he - np.abs(p_local)
                ax = int(np.argmin(pen))
                sign = 1.0 if p_local[ax] >= 0.0 else -1.0
                normal_local = np.zeros(3, dtype=np.float64)
                normal_local[ax] = sign
                h = -float(pen[ax]) - r_eff
            normal = R @ normal_local
            min_h = min(min_h, h)
            rows_a.append(normal @ J_pos)
            rows_l.append(-self.alpha_gain * h)

        if not rows_a:
            return CBFResult(dq_nom.copy(), False, float("inf"), "no_obstacles")

        # Check if nominal velocity already satisfies all constraints
        A_cbf = np.vstack(rows_a)
        l_cbf = np.asarray(rows_l, dtype=np.float64)
        margins = A_cbf @ dq_nom - l_cbf
        if float(np.min(margins)) >= -1e-6:
            return CBFResult(np.clip(dq_nom, -self.dq_max, self.dq_max), False, min_h, "nominal_safe")

        # Build OSQP problem: min 0.5 dq^T I dq - dq_nom^T dq
        n = 6
        P = sparse.csc_matrix(np.eye(n, dtype=np.float64))
        q_vec = -dq_nom
        A_full = sparse.csc_matrix(np.vstack([A_cbf, np.eye(n, dtype=np.float64)]))
        l_full = np.concatenate([l_cbf, -self.dq_max])
        u_full = np.concatenate([np.full(len(l_cbf), np.inf), self.dq_max])

        prob = osqp.OSQP()
        prob.setup(
            P=P,
            q=q_vec,
            A=A_full,
            l=l_full,
            u=u_full,
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
        )
        try:
            res = prob.solve(raise_error=False)
        except TypeError:
            res = prob.solve()
        if res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
            dq_safe = np.clip(np.asarray(res.x, dtype=np.float64), -self.dq_max, self.dq_max)
            out = CBFResult(dq_safe, True, min_h, "osqp_projected")
            self._last_solve_mono = time.monotonic()
            self._last_result = out
            return out

        # Deterministic analytical retreat fallback along most-violated barrier normal
        worst = int(np.argmin(margins))
        a_w = A_cbf[worst]
        denom = float(np.dot(a_w, a_w)) + 1e-6
        dq_fb = dq_nom + ((l_cbf[worst] - float(np.dot(a_w, dq_nom))) / denom) * a_w
        dq_fb = np.clip(dq_fb, -self.dq_max, self.dq_max)
        out = CBFResult(dq_fb, True, min_h, "fallback_projected")
        self._last_solve_mono = time.monotonic()
        self._last_result = out
        return out
