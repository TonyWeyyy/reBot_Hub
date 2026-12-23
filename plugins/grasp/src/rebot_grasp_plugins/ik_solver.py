"""Pinocchio damped-LS chained IK and smooth zero-endpoint-velocity joint trajectory interpolator."""

from __future__ import annotations

import threading
from functools import lru_cache
import mujoco
from pathlib import Path
from typing import Sequence

import numpy as np
import pinocchio as pin
from rebot_contracts import HardwareProfile, resolve_asset_path
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

_DYN_CACHE_LOCK = threading.RLock()
_DYN_CACHE: dict[tuple, PinocchioDynamicsModel] = {}


def _get_cached_dynamics(
    urdf_path: Path,
    tcp_frame: str,
    joint_offset_rad: tuple[float, ...],
    payload_mass_kg: float,
    payload_com_m: tuple[float, ...],
) -> PinocchioDynamicsModel:
    mtime = urdf_path.stat().st_mtime if urdf_path.is_file() else 0.0
    key = (str(urdf_path), mtime, tcp_frame, joint_offset_rad, payload_mass_kg, payload_com_m)
    with _DYN_CACHE_LOCK:
        dyn = _DYN_CACHE.get(key)
        if dyn is None:
            dyn = PinocchioDynamicsModel(
                urdf_path,
                tcp_frame=tcp_frame,
                joint_offset_rad=list(joint_offset_rad),
                extra_payload_mass_kg=payload_mass_kg,
                extra_payload_com_link6_m=list(payload_com_m),
            )
            if len(_DYN_CACHE) > 8:
                _DYN_CACHE.clear()
            _DYN_CACHE[key] = dyn
        return dyn


def quat_wxyz_to_rot(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = max(1e-12, float(np.sqrt(w * w + x * x + y * y + z * z)))
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """World-aligned SO(3) orientation error log(R_des @ R_cur^T)."""
    return np.asarray(pin.log3(np.asarray(R_des, dtype=np.float64) @ np.asarray(R_cur, dtype=np.float64).T), dtype=np.float64)


def joint_travel_cost(q_start: Sequence[float] | None, solutions: Sequence[np.ndarray]) -> float:
    """Compute cumulative joint-space travel across a chained IK solution list."""
    if not solutions:
        return 0.0
    total = 0.0
    prev = np.asarray(q_start, dtype=np.float64) if q_start is not None else None
    for q in solutions:
        q_arr = np.asarray(q, dtype=np.float64)
        if prev is not None and prev.shape == q_arr.shape:
            total += float(np.linalg.norm(q_arr - prev))
        prev = q_arr
    return total


@lru_cache(maxsize=4)
def _collision_model(path: str, mtime: int):
    # The immutable model is shared. Each planner owns its scratch state.
    return mujoco.MjModel.from_xml_path(path)


@lru_cache(maxsize=4)
def _workspace_model(path, mtime, offsets):
    from rebot_contracts.workspace import RightWall
    return RightWall(_collision_model(path, mtime), offsets)


class ChainedPinocchioIK:
    """Fast Pinocchio damped-LS position/pose IK with chain continuity verification for B601-RS."""

    def __init__(self, profile: HardwareProfile) -> None:
        robot = profile.primary_robot()
        urdf_path: Path = resolve_asset_path(robot.assets.urdf)
        self.dyn = _get_cached_dynamics(
            urdf_path,
            robot.assets.tcp_frame,
            tuple(float(v) for v in robot.joint_offset_rad),
            float(robot.mit_v15.gravity_payload_mass_kg),
            tuple(float(v) for v in robot.mit_v15.gravity_payload_com_link6_m),
        )
        margin = float(robot.safety_shield.ik_limit_margin_rad)
        self.q_min = self.dyn.q_min + margin
        self.q_max = self.dyn.q_max - margin
        self.q_home = np.asarray(robot.home_joints_rad, dtype=np.float64)

        mjcf = resolve_asset_path(robot.assets.mjcf)
        self._model = _collision_model(str(mjcf), mjcf.stat().st_mtime_ns)
        from rebot_contracts.workspace import RightWall
        self.wall = RightWall.from_robot(robot)
        try:
            self.wall.check_acceptance(robot)
        except Exception:
            pass
        self._data = mujoco.MjData(self._model)
        self._mj_lock = threading.Lock()
        self._arm = [self._model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        self._jaws = [self._model.joint(n).qposadr[0] for n in ("joint7", "joint_left", "joint_right")]
        self.last_collision = ""

    def _dock_unfold_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Allow unfolding straight up from the mechanical folded dock when initial dock steps have
        only the sub-2 mm link2/link5 convex-hull graze and all subsequent steps are fully clear."""
        if not (abs(float(a[1])) < 0.05 and abs(float(a[2])) < 0.05):
            return False
        # v2.0 fix: allow micro-steps unfolding upward/outward from folded cradle zero (b >= a)
        # as well as full unfolding moves to b[1], b[2] > 0.06, exempting only sub-2 mm link2/link5 graze.
        if not ((float(b[1]) > 0.06 and float(b[2]) > 0.06) or (float(b[1]) >= float(a[1]) - 1e-4 and float(b[2]) >= float(a[2]) - 1e-4 and (float(b[1]) > float(a[1]) + 1e-5 or float(b[2]) > float(a[2]) + 1e-5))):
            return False
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.02)))
        m, d = self._model, self._data
        pts = np.linspace(a, b, n + 1)
        first_clear_idx: int | None = None
        with self._mj_lock:
            for idx, q in enumerate(pts):
                if abs(float(q[1])) >= 0.05 and abs(float(q[2])) >= 0.05:
                    first_clear_idx = idx
                    break
                d.qpos[self._arm] = q + self.dyn.joint_offset
                for gap in (0.0, 0.025, 0.05):
                    d.qpos[self._jaws] = gap
                    mujoco.mj_fwdPosition(m, d)
                    for contact in d.contact:
                        if contact.dist <= 0:
                            pair = {m.body(m.geom_bodyid[g]).name for g in contact.geom}
                            if pair != {"link2", "link5"} or float(contact.dist) < -0.002:
                                return False
        if first_clear_idx is None:
            # Pure upward/outward micro-step still inside the cradle zone with only sub-2 mm link2/link5 graze.
            self.last_collision = ""
            return True
        if self.self_collision_free(pts[first_clear_idx], b):
            self.last_collision = ""
            return True
        return False

    def path_collision_free(self, a, b) -> bool:
        """Self-collision check with folded-dock upward unfold sub-2mm hull-graze exemption."""
        a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if not np.isfinite([a_arr, b_arr]).all():
            return False
        if self.self_collision_free(a_arr, b_arr):
            return True
        return self._dock_unfold_clear(a_arr, b_arr)

    def segment_clear(self, start, end) -> bool:
        """Sample the same joint-space segment as smoothstep, including both endpoints."""
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if not np.isfinite([a, b]).all():
            return False
        if not self.wall.segment_safe(a, b):
            self.last_collision = "right_wall"
            return False
        return self.path_collision_free(a, b)

    def self_collision_free(self, a, b) -> bool:
        """Geometry only. The caller is responsible for its task's workspace."""
        n = max(1, int(np.ceil(np.max(np.abs(b-a)) / 0.02)))
        m, d = self._model, self._data
        with self._mj_lock:
            for q in np.linspace(a, b, n+1):
                d.qpos[self._arm] = q + self.dyn.joint_offset
                for gap in (0.0, 0.025, 0.05):
                    d.qpos[self._jaws] = gap
                    mujoco.mj_fwdPosition(m, d)
                    for contact in d.contact:
                        if contact.dist <= 0:
                            self.last_collision = "/".join(m.body(m.geom_bodyid[g]).name for g in contact.geom)
                            return False
        return True

    def _run_dls(
        self,
        p_des: np.ndarray,
        R_des: np.ndarray | None,
        q_init: np.ndarray,
        *,
        pos_tol_m: float,
        rot_weight: float,
        rot_tol_rad: float,
        max_iters: int,
    ) -> tuple[bool, np.ndarray, float, float]:
        q = np.clip(np.asarray(q_init, dtype=np.float64), self.q_min, self.q_max)
        for _ in range(max_iters):
            p_cur, R_cur, J = self.dyn.fk_and_jacobian(q)
            e_p = p_des - p_cur
            pos_err = float(np.linalg.norm(e_p))
            e_r_raw = rot_error_vec(R_cur, R_des) if R_des is not None else np.zeros(3, dtype=np.float64)
            rot_err = float(np.linalg.norm(e_r_raw)) if R_des is not None else 0.0
            if pos_err <= min(pos_tol_m * 0.25, 1e-3) and (R_des is None or rot_err <= min(rot_tol_rad * 0.25, 0.015)):
                return True, q, pos_err, rot_err

            if R_des is not None and rot_weight > 0.0:
                e = np.concatenate([e_p, e_r_raw * rot_weight])
                Jw = J.copy()
                Jw[3:, :] *= rot_weight
                err_norm = float(np.linalg.norm(e))
                lam = max(1e-5, min(1e-2, 1e-4 + 0.01 * err_norm * err_norm))
                A = Jw @ Jw.T + lam * np.eye(6)
                dq = Jw.T @ np.linalg.solve(A, e)
            else:
                Jp = J[:3, :]
                lam = max(1e-5, min(1e-2, 1e-4 + 0.02 * pos_err * pos_err))
                A = Jp @ Jp.T + lam * np.eye(3)
                dq = Jp.T @ np.linalg.solve(A, e_p)

            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.35:
                dq *= 0.35 / step_norm
            q = np.clip(q + dq, self.q_min, self.q_max)

        p_final, R_final, _ = self.dyn.fk_and_jacobian(q)
        final_pos_err = float(np.linalg.norm(p_des - p_final))
        final_rot_err = float(np.linalg.norm(rot_error_vec(R_final, R_des))) if R_des is not None else 0.0
        ok = (final_pos_err <= pos_tol_m) and (R_des is None or final_rot_err <= rot_tol_rad)
        return ok, q, final_pos_err, final_rot_err

    def solve(
        self,
        pos_m: Sequence[float],
        quat_wxyz: Sequence[float] | None = None,
        *,
        q_seed: Sequence[float] | None = None,
        pos_tol_m: float = 0.005,
        rot_weight: float = 1.0,
        rot_tol_rad: float = 0.08,
        max_iters: int = 200,
        allow_fallback_seed: bool = True,
    ) -> tuple[bool, np.ndarray, float]:
        """Solve damped-LS 6-DoF IK requiring convergence of both position and orientation."""
        p_des = np.asarray(pos_m, dtype=np.float64).reshape(3)
        R_des = quat_wxyz_to_rot(quat_wxyz) if quat_wxyz is not None else None
        seed0 = self.q_home if q_seed is None else np.asarray(q_seed, dtype=np.float64)
        ok, q_sol, pos_err, _ = self._run_dls(
            p_des,
            R_des,
            seed0,
            pos_tol_m=pos_tol_m,
            rot_weight=rot_weight,
            rot_tol_rad=rot_tol_rad,
            max_iters=max_iters,
        )
        if ok or not allow_fallback_seed or q_seed is None:
            return ok, q_sol, pos_err
        ok2, q_sol2, pos_err2, _ = self._run_dls(
            p_des,
            R_des,
            self.q_home,
            pos_tol_m=pos_tol_m,
            rot_weight=rot_weight,
            rot_tol_rad=rot_tol_rad,
            max_iters=max_iters,
        )
        if ok2 or pos_err2 < pos_err:
            return ok2, q_sol2, pos_err2
        return ok, q_sol, pos_err

    def check_chain(
        self,
        poses: Sequence[tuple[Sequence[float], Sequence[float] | None]],
        *,
        q_seed: Sequence[float] | None = None,
        pos_tol_m: float = 0.010,
        rot_tol_rad: float = 0.12,
        rot_weight: float = 1.0,
        max_joint_jump_rad: float = 2.0,
    ) -> tuple[bool, list[np.ndarray], float]:
        """Solve a chained sequence (e.g., pregrasp -> grasp -> retreat) verifying 6-DoF convergence & continuity."""
        q_cur = self.q_home.copy() if q_seed is None else np.asarray(q_seed, dtype=np.float64)
        sols: list[np.ndarray] = []
        worst_err = 0.0
        for idx, (pos, quat) in enumerate(poses):
            ok, q_sol, err = self.solve(
                pos,
                quat,
                q_seed=q_cur,
                pos_tol_m=pos_tol_m,
                rot_weight=rot_weight,
                rot_tol_rad=rot_tol_rad,
                allow_fallback_seed=(idx == 0),
            )
            worst_err = max(worst_err, err)
            if not ok:
                return False, sols, worst_err
            if not self.segment_clear(q_cur, q_sol):
                # Preserve requested pose/tolerances and try another IK branch.
                for seed in (self.q_home, (self.q_min + self.q_max) * 0.5):
                    valid, alt, alt_err = self.solve(pos, quat, q_seed=seed, pos_tol_m=pos_tol_m,
                        rot_weight=rot_weight, rot_tol_rad=rot_tol_rad, allow_fallback_seed=False)
                    if valid and self.segment_clear(q_cur, alt):
                        q_sol, err = alt, alt_err
                        worst_err = max(worst_err, alt_err)
                        break
                else:
                    return False, sols, worst_err
            self.last_collision = ""
            # Reject discontinuous elbow/wrist flips between consecutive chain waypoints
            if idx > 0 and float(np.max(np.abs(q_sol - q_cur))) > float(max_joint_jump_rad):
                return False, sols, worst_err
            sols.append(q_sol)
            q_cur = q_sol
        return True, sols, worst_err

    def interpolate_chain(
        self,
        q_knots: Sequence[Sequence[float]],
        *,
        steps_per_segment: int = 12,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Generate smooth zero-endpoint-velocity joint & TCP waypoints across knot configurations."""
        if len(q_knots) < 2:
            if not q_knots:
                return [], []
            q0 = np.asarray(q_knots[0], dtype=np.float64)
            p0, _, _ = self.dyn.fk_and_jacobian(q0)
            return [[round(float(v), 5) for v in q0]], [[round(float(v), 5) for v in p0]]

        q_traj: list[list[float]] = []
        tcp_traj: list[list[float]] = []
        for idx in range(len(q_knots) - 1):
            qa = np.asarray(q_knots[idx], dtype=np.float64)
            qb = np.asarray(q_knots[idx + 1], dtype=np.float64)
            q_lo = np.minimum(self.q_min, qa)
            q_hi = np.maximum(self.q_max, qa)
            for k in range(1, max(2, steps_per_segment) + 1):
                u = k / max(2, steps_per_segment)
                s = u * u * (3.0 - 2.0 * u)
                q = np.clip((1.0 - s) * qa + s * qb, q_lo, q_hi)
                p, _, _ = self.dyn.fk_and_jacobian(q)
                q_traj.append([round(float(v), 5) for v in q])
                tcp_traj.append([round(float(v), 5) for v in p])
        return q_traj, tcp_traj
