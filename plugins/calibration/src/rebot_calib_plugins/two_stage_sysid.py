"""Two-stage static + dynamic physical-feasibility SDP identification & .npz interop.

Distilled from `rebot_parameter_identify` and adapted to ReBot Hub's 6-DOF reduced
Pinocchio model (compiled assembled URDF with `compiled_hash` guard), MuJoCo
self-collision/envelope checking, and L0 pure-`tau_ff` probe channel alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin
from scipy.linalg import qr as scipy_qr
from scipy.signal import butter, filtfilt

from rebot_contracts import (
    HARD_MAX_FRICTION_COULOMB_NM,
    HARD_MAX_FRICTION_VISCOUS_NMS,
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_STATIC_BASE_PARAM,
    resolve_asset_path,
)

ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
INERTIAL_FIELD_NAMES = ("m", "mx", "my", "mz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz")
GRAVITY_STATIC_COLS = [10 * b + k for b in range(6) for k in range(4)]

_WRIST_CLUSTER_BODIES = {
    "link5",
    "link6",
    "gripper_end",
    "gripper_coupler",
    "gripper_left",
    "gripper_right",
    "attach_sen0705_tactile_pads",
    "attach_gemini2_v1_mount",
}

DEFAULT_HOVER_POSES: list[tuple[str, list[float]]] = [
    ("居中标准位", [0.00, 0.58, 0.68, 0.35, 0.00, 0.00]),
    ("前伸低展位", [0.00, 0.84, 0.54, -0.42, 0.00, 0.00]),
    ("高举收折位", [0.12, 0.42, 1.38, -0.50, 0.45, 0.00]),
    ("腕部侧倾位", [-0.15, 0.85, 0.95, -0.75, 0.95, 0.60]),
]


def _canonical_arm6_model(dyn: Any) -> pin.Model:
    """Return a clean 6-DOF reduced Pinocchio model matching `dyn`."""
    if hasattr(dyn, "arm6_model_copy"):
        return dyn.arm6_model_copy()
    model: pin.Model = dyn.model.copy()
    lock_jids = [jid for jid in range(1, model.njoints) if model.names[jid] not in ARM_JOINT_NAMES]
    if lock_jids:
        model = pin.buildReducedModel(model, lock_jids, np.zeros(model.nq, dtype=np.float64))
    model.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    return model


def _workspace_bounds(safety_cfg: Any | None) -> tuple[float, ...]:
    ws_min = list(getattr(safety_cfg, "workspace_min_m", [0.08, -0.38, 0.02]))
    ws_max = list(getattr(safety_cfg, "workspace_max_m", [0.55, 0.40, 0.65]))
    max_r_cfg = float(getattr(safety_cfg, "workspace_max_radius_m", 0.52))
    table_z = float(getattr(safety_cfg, "table_z_m", 0.0))

    x_min = max(0.085, float(ws_min[0]) + 0.015)
    x_max = min(0.50, float(ws_max[0]) - 0.02)
    from rebot_contracts.workspace import RIGHT_LIMIT
    y_min = max(-RIGHT_LIMIT, float(ws_min[1])) + .03
    y_max = min(.38, float(ws_max[1]) - .03)
    z_min = max(0.11, table_z + 0.11, float(ws_min[2]) + 0.06)
    z_max = min(0.62, float(ws_max[2]) - 0.02)
    max_r = min(0.49, max_r_cfg - 0.02)
    link3_z_min = max(0.14, table_z + 0.14)
    return x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min


class MuJoCoSelfCollisionChecker:
    """Checks joint margins, workspace/table/base envelope, and MuJoCo mesh self-collision."""

    def __init__(
        self,
        dyn: Any,
        mjcf_path: str | Path | None = None,
        *,
        safety_cfg: Any | None = None,
        collision_tol_m: float = 0.005,
        joint_margin_rad: float = 0.06,
        for_runtime: bool = False,
    ) -> None:
        self.dyn = dyn
        self.safety_cfg = safety_cfg
        self.collision_tol_m = float(collision_tol_m)
        self.joint_margin_rad = float(joint_margin_rad)
        self.bounds = _workspace_bounds(safety_cfg)

        q_min_raw = np.asarray(getattr(dyn, "q_min", [-2.6, 0.0, 0.0, -1.57, -1.57, -2.6]), dtype=np.float64)
        q_max_raw = np.asarray(getattr(dyn, "q_max", [2.6, 3.14, 3.14, 1.57, 1.57, 2.6]), dtype=np.float64)
        self.q_lo = np.maximum(q_min_raw + self.joint_margin_rad, np.array([-1.4, 0.06, 0.06, -1.50, -1.45, -1.60]))
        self.q_hi = np.minimum(q_max_raw - self.joint_margin_rad, np.array([1.4, 2.45, 2.45, 1.50, 1.45, 1.60]))
        if for_runtime:
            # Relax only artificial planning-crop margins for measured low-Kp sag;
            # physical limits, right-wall margin, base keepout, and mesh collisions stay strict.
            self.q_lo = np.maximum(q_min_raw + 0.015, self.q_lo - 0.14)
            self.q_hi = np.minimum(q_max_raw - 0.015, self.q_hi + 0.14)
            x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min = self.bounds
            self.bounds = (
                max(0.04, x_min - 0.04),
                x_max + 0.06,
                y_min - 0.03,
                y_max + 0.05,
                max(0.05, z_min - 0.05),
                z_max + 0.05,
                max_r + 0.06,
                max(0.08, link3_z_min - 0.05),
            )

        self.has_mujoco = False
        self._mj: Any = None
        self._mj_model: Any = None
        self._mj_data: Any = None
        self._arm_qpos: np.ndarray | None = None
        self._tool_bid: int = -1
        self._base_guard_ids: list[tuple[int, str]] = []
        self._body_names: list[str] = []
        self._adjacent: set[frozenset[int]] = set()
        self._wrist_ids: set[int] = set()

        if mjcf_path:
            try:
                resolved = resolve_asset_path(str(mjcf_path))
                if resolved.exists():
                    import mujoco  # lazy import outside RT daemon

                    m = mujoco.MjModel.from_xml_path(str(resolved))
                    d = mujoco.MjData(m)
                    qpos_ids = []
                    for jn in ARM_JOINT_NAMES:
                        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                        if jid < 0:
                            qpos_ids = []
                            break
                        qpos_ids.append(int(m.jnt_qposadr[jid]))
                    if len(qpos_ids) == 6:
                        self._mj = mujoco
                        self._mj_model = m
                        self._mj_data = d
                        self._arm_qpos = np.asarray(qpos_ids, dtype=int)
                        for bname in ("gripper_end", "link6"):
                            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
                            if bid >= 0:
                                self._tool_bid = int(bid)
                                break
                        self._body_names = [
                            str(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}")
                            for i in range(m.nbody)
                        ]
                        self._adjacent = {
                            frozenset((i, int(m.body_parentid[i]))) for i in range(m.nbody)
                        }
                        self._wrist_ids = {
                            i for i, bn in enumerate(self._body_names) if bn in _WRIST_CLUSTER_BODIES or bn.startswith("attach_")
                        }
                        self._base_guard_ids = [
                            (i, bn)
                            for i, bn in enumerate(self._body_names)
                            if bn in ("link3", "link4", "link5", "link6", "gripper_end")
                        ]
                        self.has_mujoco = True
            except Exception:
                self.has_mujoco = False

        if not self.has_mujoco:
            raise ValueError("缺少完整 MJCF，无法验证整机边界")
        from rebot_contracts.workspace import RightWall
        self.wall = RightWall(self._mj_model, getattr(dyn, "joint_offset", None))

    def fk_tcp_and_reach(self, q6: np.ndarray) -> tuple[np.ndarray, float]:
        qa = np.asarray(q6, dtype=np.float64).reshape(6)
        tcp, _, _ = self.dyn.fk_and_jacobian(qa)
        return tcp, float(np.hypot(float(tcp[0]), float(tcp[1])))

    def violation(self, q6: np.ndarray, *, extra_safety: bool = True) -> str | None:
        qa = np.asarray(q6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(qa)):
            return "nonfinite_q"
        if np.any(qa < self.q_lo) or np.any(qa > self.q_hi):
            return "joint_limit"

        x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min = self.bounds
        model = self.dyn.model
        data = self.dyn.data
        with self.dyn._lock:
            q_full = self.dyn._to_q_full(qa)
            pin.forwardKinematics(model, data, q_full)
            pin.updateFramePlacements(model, data)
            tcp = data.oMf[self.dyn._tcp_frame_id].translation.copy()
            distal_zs: list[float] = [float(tcp[2])]
            l3_z = z_min + 0.05
            base_incursion = False
            for fname in ("link3", "link4", "link5", "link6", "gripper_end", "cam_color_optical"):
                if model.existFrame(fname):
                    p = data.oMf[model.getFrameId(fname)].translation
                    distal_zs.append(float(p[2]))
                    if fname == "link3":
                        l3_z = float(p[2])
                    if float(p[2]) < 0.16 and float(np.hypot(float(p[0]), float(p[1]))) < 0.14:
                        base_incursion = True

        r_tcp = float(np.hypot(float(tcp[0]), float(tcp[1])))
        if self.wall.clearances(qa).min() <= self.wall.margin:
            return "right_wall"
        if not x_min <= tcp[0] <= x_max:
            return "workspace_x"
        if not y_min <= tcp[1] <= y_max:
            return "workspace_y"
        if float(tcp[2]) < z_min or float(tcp[2]) > z_max:
            return "workspace_z"
        if r_tcp > max_r or min(distal_zs) < z_min or l3_z < link3_z_min:
            return "clearance"
        if base_incursion:
            return "base_keepout"

        if self.has_mujoco and self._mj_model is not None and self._mj_data is not None and self._arm_qpos is not None:
            mj = self._mj
            m = self._mj_model
            d = self._mj_data
            d.qpos[:] = m.qpos0
            d.qpos[self._arm_qpos] = qa + self.wall.offset
            mj.mj_kinematics(m, d)
            mj.mj_collision(m, d)
            for c in d.contact[: d.ncon]:
                b1 = int(m.geom_bodyid[c.geom1])
                b2 = int(m.geom_bodyid[c.geom2])
                if b1 == b2 or frozenset((b1, b2)) in self._adjacent:
                    continue
                if b1 in self._wrist_ids and b2 in self._wrist_ids:
                    continue
                if float(c.dist) < -self.collision_tol_m:
                    return f"self_collision:{self._body_names[b1]}<->{self._body_names[b2]}"
        return None

    def segment_safe(self, q0: np.ndarray, q1: np.ndarray, *, steps: int = 16, extra_safety: bool = True) -> bool:
        a = np.asarray(q0, dtype=np.float64).reshape(6)
        b = np.asarray(q1, dtype=np.float64).reshape(6)
        if not self.wall.segment_safe(a, b):
            return False
        for k in range(steps + 1):
            u = k / float(steps)
            s = u * u * (3.0 - 2.0 * u)
            if self.violation((1.0 - s) * a + s * b, extra_safety=extra_safety) is not None:
                return False
        return True


# ── Stage 1: Exact 10-dim CPQR Gravity Base & Tukey Robust WLS ────────────────


def cpqr_select_base_columns(Yg: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, int, np.ndarray]:
    """Column-pivoted QR selection of full-rank gravity base columns from (M, 24) regressor."""
    Yg_arr = np.asarray(Yg, dtype=np.float64)
    if Yg_arr.ndim != 2 or Yg_arr.shape[0] == 0 or Yg_arr.shape[1] == 0:
        return np.zeros(0, dtype=int), 0, np.zeros(0, dtype=np.float64)
    _, R, piv = scipy_qr(Yg_arr, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    if diag.size == 0 or diag[0] <= 1e-12:
        return np.zeros(0, dtype=int), 0, diag
    rank = int(np.sum(diag > float(tol) * diag[0]))
    idx_g = np.asarray(piv[:rank], dtype=int)
    return idx_g, rank, diag


def solve_static_robust_wls(
    Yg_base: np.ndarray,
    tau: np.ndarray,
    *,
    use_offset: bool = True,
    joint_weights: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    row_scale_ref_tau: np.ndarray | None = None,
    c_tukey: float = 4.685,
    n_iter: int = 50,
    tol: float = 1e-8,
    lock_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Row-normalized per-joint MAD Tukey biweight IRLS for Stage-1 static gravity base + bounded offset.

    Ported cleanly from `rebot_parameter_identify/src/param_id/estimators.py`:
    - Per-joint torque-span normalization S_j so low-torque J4/J5 are not drowned by J2/J3;
    - Per-joint independent median & MAD scale in Tukey biweight updates;
    - Joint 1 bias constrained strictly to 0.0 (vertical yaw axis).
    """
    Y_in = np.asarray(Yg_base, dtype=np.float64)
    tau_mat = np.asarray(tau, dtype=np.float64)
    if tau_mat.ndim != 2 or tau_mat.shape[1] != 6:
        raise ValueError("tau must have shape (N, 6)")
    N = tau_mat.shape[0]
    nv = 6
    if Y_in.ndim == 3:
        Y_stack = Y_in.reshape(N * nv, -1)
    else:
        Y_stack = Y_in
    r_g = Y_stack.shape[1]
    if Y_stack.shape[0] != N * nv:
        raise ValueError(f"Yg_base rows {Y_stack.shape[0]} != N*6 ({N*nv})")

    # Fit joint offsets on J2..J5 when enabled and not locked
    active_bias_joints = (1, 2, 3, 4) if (use_offset and lock_offset is None) else ()
    n_off = len(active_bias_joints)
    if lock_offset is not None:
        off_fixed = np.asarray(lock_offset, dtype=np.float64).reshape(nv)
        tau_fit = tau_mat - off_fixed[None, :]
    else:
        off_fixed = np.zeros(nv, dtype=np.float64)
        tau_fit = tau_mat

    if n_off > 0:
        B_blocks = np.zeros((N, nv, n_off), dtype=np.float64)
        for bi, j in enumerate(active_bias_joints):
            B_blocks[:, j, bi] = 1.0
        Yb = np.hstack([Y_stack, B_blocks.reshape(N * nv, n_off)])
    else:
        Yb = Y_stack

    scale_src = tau_mat if row_scale_ref_tau is None else np.asarray(row_scale_ref_tau, dtype=np.float64)
    S_j = np.maximum(np.ptp(scale_src, axis=0), 0.20)
    jw = np.ones(nv, dtype=np.float64) if joint_weights is None else np.asarray(joint_weights, dtype=np.float64).reshape(nv)
    sw = np.ones(N, dtype=np.float64) if sample_weights is None else np.maximum(np.sqrt(np.asarray(sample_weights, dtype=np.float64).reshape(N)), 1e-4)
    joint_factor = jw / S_j
    base_scale = (sw[:, None] * joint_factor[None, :]).reshape(-1)

    tau_flat = tau_fit.reshape(-1)
    Yb_s = Yb * base_scale[:, None]
    tau_s = tau_flat * base_scale

    # Zero J1 residual rows (vertical yaw gravity column is zero)
    j_mask = np.tile(np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64), N)
    Yb_s = Yb_s * j_mask[:, None]
    tau_s = tau_s * j_mask

    n_cols = Yb_s.shape[1]
    theta = np.zeros(n_cols, dtype=np.float64)
    w = np.ones(N * nv, dtype=np.float64)
    reg_mat = np.diag(np.concatenate([np.full(r_g, 1e-9), np.full(n_off, 1e-4)])) if n_cols else np.zeros((0, 0))
    iters = 0
    for iters in range(1, int(n_iter) + 1):
        sw_irl = np.sqrt(w)
        A = Yb_s * sw_irl[:, None]
        b = tau_s * sw_irl
        theta_new = np.linalg.lstsq(A.T @ A + reg_mat, A.T @ b, rcond=None)[0] if n_cols else theta
        r = Yb_s @ theta_new - tau_s
        r_data = r.reshape(N, nv)
        w_data = np.ones((N, nv), dtype=np.float64)
        for j in (1, 2, 3, 4, 5):
            rj = r_data[:, j]
            med = float(np.median(rj))
            sigma = 1.4826 * float(np.median(np.abs(rj - med))) + 1e-12
            a = np.abs(rj - med) / (float(c_tukey) * sigma)
            w_data[:, j] = np.where(a < 1.0, (1.0 - a * a) ** 2, 0.0)
        w_new = w_data.reshape(-1)
        rel_chg = float(np.linalg.norm(theta_new - theta) / max(float(np.linalg.norm(theta)), 1e-12))
        theta, w = theta_new, w_new
        if rel_chg < tol:
            break

    wmap = w.reshape(N, nv)
    # Count outlier rejections only across active pitch/gravity axes (J2..J5)
    rej_map = wmap[:, 1:5] < 1e-6
    n_rejected = int(rej_map.any(axis=1).sum())
    n_rejected_per_joint = [int((wmap[:, j] < 1e-6).sum()) if j in (1, 2, 3, 4, 5) else 0 for j in range(nv)]

    pi_g = theta[:r_g].copy()
    offset = off_fixed.copy()
    for bi, j in enumerate(active_bias_joints):
        cap = float(HARD_MAX_GRAVITY_BIAS_NM[j])
        offset[j] = float(np.clip(theta[r_g + bi], -cap, cap))
    offset[0] = 0.0

    tau_hat = (Y_stack @ pi_g).reshape(N, nv) + offset[None, :]
    tau_hat[:, 0] = 0.0
    resid = tau_mat - tau_hat
    rmse_pitch = float(np.sqrt(np.mean(np.square(resid[:, 1:5]))))
    rmse_per_joint = [round(float(np.sqrt(np.mean(np.square(resid[:, j])))), 5) for j in range(nv)]

    return {
        "pi_g": pi_g,
        "offset": offset,
        "tau_hat": tau_hat,
        "resid": resid,
        "rmse": rmse_pitch,
        "rmse_per_joint": rmse_per_joint,
        "n_rejected": n_rejected,
        "n_rejected_per_joint": n_rejected_per_joint,
        "iters": iters,
        "weights_map": wmap,
    }


def _lhs_samples(n: int, lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    d = len(lo)
    pts = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        u = (perm + rng.uniform(0.0, 1.0, size=n)) / float(n)
        pts[:, j] = lo[j] + u * (hi[j] - lo[j])
    return pts


def build_static_safe_tour(
    dyn: Any,
    *,
    wall_margin_m: float = 0.0,
    mjcf_path: str | Path | None = None,
    num_poses: int = 40,
    safety_cfg: Any | None = None,
    pre_offset_rad: float = 0.10,
    seed: int = 77,
    bidirectional: bool = True,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Generate wide-workspace MuJoCo-collision-checked D-optimal 2-opt tour with CPQR gravity rank check."""
    n_target = int(np.clip(int(num_poses), 6, 100))
    checker = MuJoCoSelfCollisionChecker(dyn, mjcf_path, safety_cfg=safety_cfg)
    # Reserve buffer beyond the L0 35 mm soft-brake zone so calibration waypoints do not stall.
    base_margin = max(checker.wall.margin, wall_margin_m)
    checker.wall.margin = base_margin + 0.045 if base_margin > 0.0 else 0.045
    q_lo, q_hi = checker.q_lo, checker.q_hi
    q_center = np.clip(np.array([0.00, 0.58, 0.68, 0.15, 0.00, 0.00], dtype=np.float64), q_lo, q_hi)
    rng = np.random.default_rng(seed)

    def _bidir_ok(q: np.ndarray) -> tuple[list[float] | None, list[float] | None]:
        pre_p = q.copy()
        pre_m = q.copy()
        for j in (1, 2, 3, 4):
            pre_p[j] = float(np.clip(q[j] - pre_offset_rad, q_lo[j], q_hi[j]))
            pre_m[j] = float(np.clip(q[j] + pre_offset_rad, q_lo[j], q_hi[j]))
        if np.any(np.abs(q[1:5] - pre_p[1:5]) < 0.03) or np.any(np.abs(q[1:5] - pre_m[1:5]) < 0.03):
            return None, None
        if not (checker.segment_safe(pre_p, q, steps=4) and checker.segment_safe(q, pre_m, steps=4)
                and checker.segment_safe(q_center, pre_p, steps=12)):
            return None, None
        if checker.safety_cfg is not None:
            if not (
                _clear_of_singularity(checker, pre_p, factor=1.15)
                and _clear_of_singularity(checker, pre_m, factor=1.15)
                and _segment_clear_of_singularity(checker, q_center, pre_p, factor=1.15)
            ):
                return None, None
        return [round(float(v), 5) for v in pre_p], [round(float(v), 5) for v in pre_m]

    pool_q: list[np.ndarray] = []
    pool_pre: list[tuple[list[float] | None, list[float] | None]] = []

    def _try_add(q_raw: np.ndarray, *, extra_safety: bool = True) -> bool:
        qc = np.round(np.asarray(q_raw, dtype=np.float64).reshape(6), 3)
        if checker.violation(qc, extra_safety=extra_safety) is not None:
            return False
        if checker.safety_cfg is not None and not _clear_of_singularity(checker, qc, factor=1.15):
            return False
        if not checker.segment_safe(q_center, qc, steps=14, extra_safety=extra_safety):
            return False
        if checker.safety_cfg is not None and not _segment_clear_of_singularity(checker, q_center, qc, factor=1.15):
            return False
        if any(np.allclose(qc, ex, atol=2e-2) for ex in pool_q):
            return False
        pp, pm = _bidir_ok(qc) if bidirectional else (None, None)
        if bidirectional and (pp is None or pm is None):
            return False
        pool_q.append(qc)
        pool_pre.append((pp, pm))
        return True

    _try_add(q_center)
    hover_indices: list[int] = []
    for _, hq in DEFAULT_HOVER_POSES:
        if _try_add(np.asarray(hq, dtype=np.float64), extra_safety=True):
            hover_indices.append(len(pool_q) - 1)

    n_cand = max(1200, n_target * 40)
    cand_q = _lhs_samples(n_cand, q_lo, q_hi, rng)
    for qc in cand_q:
        _try_add(qc, extra_safety=True)
        if len(pool_q) >= max(n_target * 5, 220):
            break

    if len(pool_q) < max(6, n_target):
        # Resample without weakening any constraint.
        for qc in _lhs_samples(n_cand, q_lo, q_hi, rng):
            _try_add(qc, extra_safety=True)
            if len(pool_q) >= max(n_target * 3, 120):
                break

    if len(pool_q) < n_target:
        raise ValueError(f"安全姿态不足 {len(pool_q)}/{n_target}")
    pq = np.asarray(pool_q, dtype=np.float64)
    Y_pool = np.asarray([dyn.arm6_static_gravity_regressor(q) for q in pq], dtype=np.float64)
    Y_sub = Y_pool[:, 1:6, :].reshape(-1, 24)
    idx_g, rank_g, _ = cpqr_select_base_columns(Y_sub)
    Yb = Y_pool[:, 1:6, :][:, :, idx_g] if rank_g > 0 else Y_pool[:, 1:6, :1]

    selected: list[int] = [0]
    for hi in hover_indices:
        if hi not in selected and len(selected) < n_target:
            selected.append(hi)
    # Force J2..J5 min/max gravity extremes
    pg = np.asarray([dyn.gravity(q) for q in pq], dtype=np.float64)
    for j in (1, 2, 3, 4):
        for idx in (int(np.argmin(pg[:, j])), int(np.argmax(pg[:, j]))):
            if idx not in selected and len(selected) < n_target:
                selected.append(idx)

    YTY = np.einsum("nji,njk->nik", Yb, Yb)
    r_dim = Yb.shape[2]
    M_cur = 1e-4 * np.eye(r_dim, dtype=np.float64)
    for si in selected:
        M_cur = M_cur + YTY[si]
    sel_mask = np.zeros(len(pq), dtype=bool)
    sel_mask[selected] = True
    while len(selected) < min(n_target, len(pq)):
        _, logdets = np.linalg.slogdet(M_cur[None, :, :] + YTY)
        logdets[sel_mask] = -1e18
        best_i = int(np.argmax(logdets))
        selected.append(best_i)
        sel_mask[best_i] = True
        M_cur = M_cur + YTY[best_i]

    # Validate the actual incoming edge to each positive approach, not a
    # fictitious target-to-target edge. Both directions were checked above.
    rem = list(selected[1:])
    ordered_idx = [selected[0]]
    via_center = set()
    while rem:
        cur = pq[ordered_idx[-1]]
        cands = sorted(rem, key=lambda idx: float(np.max(np.abs(pq[idx] - cur))))
        picked = None
        for ci in cands:
            entry = pool_pre[ci][0] if bidirectional else pq[ci]
            if checker.segment_safe(cur, entry, steps=16) and (
                checker.safety_cfg is None or _segment_clear_of_singularity(checker, cur, entry, factor=1.15)
            ):
                picked = ci
                break
        if picked is None:
            picked = cands[0]
            entry = pool_pre[picked][0] if bidirectional else pq[picked]
            if not (checker.segment_safe(cur, q_center) and checker.segment_safe(q_center, entry)):
                raise ValueError("没有安全的标定过渡路径")
            via_center.add(picked)
        rem.remove(picked)
        ordered_idx.append(picked)

    keyframes = [pq[i] for i in ordered_idx]
    visits: list[dict[str, Any]] = []
    for pid, orig_i in enumerate(ordered_idx):
        tq = [round(float(v), 5) for v in pq[orig_i]]
        pp, pm = pool_pre[orig_i]
        if bidirectional and pp is not None and pm is not None:
            visits.append({"pose_id": pid, "direction": 1, "pre_q": pp, "post_q": None, "target_q": tq})
            visits.append({"pose_id": pid, "direction": -1, "pre_q": pm, "post_q": None, "target_q": tq})
        else:
            visits.append({"pose_id": pid, "direction": 1, "pre_q": None, "post_q": None, "target_q": tq})

    for v in visits:
        if v["direction"] == 1 and ordered_idx[v["pose_id"]] in via_center:
            v["via_q"] = q_center.tolist()
    Y_sel = Yb[ordered_idx].reshape(-1, r_dim)
    sv = np.linalg.svd(Y_sel, compute_uv=False)
    cond_b = round(float(sv[0] / max(sv[-1], 1e-12)), 2) if sv.size else 999.0
    if rank_g != 10 or np.linalg.matrix_rank(Y_sel) != 10 or cond_b > 800:
        raise ValueError("安全姿态的重力辨识矩阵秩不足或病态")
    g_sel = pg[ordered_idx]
    spans = [round(float(np.max(g_sel[:, j]) - np.min(g_sel[:, j])), 3) for j in range(6)]
    min_lz = min(float(checker.fk_tcp_and_reach(q)[0][2]) for q in keyframes)
    max_r = max(float(checker.fk_tcp_and_reach(q)[1]) for q in keyframes)

    diag = {
        "pose_count": len(keyframes),
        "visit_count": len(visits),
        "bidirectional": bool(bidirectional),
        "visits": visits,
        "per_joint_tau_g_span_nm": spans,
        "base_regressor_rank": int(rank_g),
        "base_regressor_cond": cond_b,
        "payload_regressor_cond": cond_b,
        "self_collision_checked": bool(checker.has_mujoco),
        "min_link_z_m": round(min_lz, 4),
        "max_reach_r_m": round(max_r, 4),
        "fk_segment_checks_passed": True,
    }
    return keyframes, diag


# ── Stage 2: Dynamic Fourier Trajectory Generator ─────────────────────────────


def _eval_quintic_transition(t: float, q_start: np.ndarray, q_end: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if duration <= 1e-9:
        z = np.zeros_like(q_start)
        return q_end.copy(), z, z
    tau = float(np.clip(t / duration, 0.0, 1.0))
    tau2 = tau * tau
    tau3 = tau2 * tau
    s = 10.0 * tau3 - 15.0 * tau3 * tau + 6.0 * tau3 * tau2
    ds = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau3 * tau) / duration
    dds = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (duration * duration)
    dq_span = q_end - q_start
    return q_start + s * dq_span, ds * dq_span, dds * dq_span


def _fourier_segment_coeffs(
    center: np.ndarray,
    amp: np.ndarray,
    period: float,
    n_harm: int,
    max_vel: float,
    max_acc: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_dof = len(center)
    k = np.arange(1, n_harm + 1, dtype=np.float64)
    k2 = k * k
    w = k * (2.0 * np.pi / float(period))
    A = rng.uniform(-1.0, 1.0, (n_dof, n_harm)) / k
    B = rng.uniform(-1.0, 1.0, (n_dof, n_harm)) / k
    if n_harm >= 2:
        A = A - np.outer(np.einsum("jk,k->j", A, k) / float(np.sum(k * k)), k)
        B = B - np.outer(np.einsum("jk,k->j", B, k2) / float(np.sum(k2 * k2)), k2)
    t = np.linspace(0.0, period, 1200, endpoint=False)
    S = np.sin(np.outer(t, w))
    C = np.cos(np.outer(t, w))
    shift = B.sum(axis=1)
    q_rel = np.einsum("nk,jk->nj", S, A) + np.einsum("nk,jk->nj", C, B) - shift[None, :]
    qd = np.einsum("nk,jk->nj", C * w[None, :], A) - np.einsum("nk,jk->nj", S * w[None, :], B)
    qdd = -np.einsum("nk,jk->nj", S * (w * w)[None, :], A) - np.einsum("nk,jk->nj", C * (w * w)[None, :], B)

    scale = np.ones(n_dof, dtype=np.float64)
    scale = np.minimum(scale, np.where(np.abs(q_rel).max(axis=0) > 1e-9, amp / np.abs(q_rel).max(axis=0), 1.0))
    scale = np.minimum(scale, np.where(np.abs(qd).max(axis=0) > 1e-9, max_vel / np.abs(qd).max(axis=0), 1.0))
    scale = np.minimum(scale, np.where(np.abs(qdd).max(axis=0) > 1e-9, max_acc / np.abs(qdd).max(axis=0), 1.0))
    A = A * scale[:, None]
    B = B * scale[:, None]
    return A, B, B.sum(axis=1), w


def _eval_fourier_point(t: float, center: np.ndarray, A: np.ndarray, B: np.ndarray, shift: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.sin(w * t)
    c = np.cos(w * t)
    q = center + np.einsum("k,jk->j", s, A) + np.einsum("k,jk->j", c, B) - shift
    qd = np.einsum("k,jk->j", w * c, A) - np.einsum("k,jk->j", w * s, B)
    qdd = -np.einsum("k,jk->j", (w * w) * s, A) - np.einsum("k,jk->j", (w * w) * c, B)
    return q, qd, qdd


def _synthesize_split_trajectory(
    checker: MuJoCoSelfCollisionChecker,
    centers: list[np.ndarray],
    *,
    period_s: float,
    sample_dt: float,
    amp_scale: float,
    max_vel: float,
    max_acc: float,
    q_home: np.ndarray,
    seed: int,
    n_harm: int = 5,
    stop_margin: float = 0.0,
    commissioning: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    lo, hi = checker.q_lo, checker.q_hi
    segments: list[dict[str, Any]] = []
    cur_t = 0.0
    trans_vel = min(0.65, max(0.15, float(max_vel)))
    trans_acc = min(2.0, max(0.4, float(max_acc)))

    def trackable(a, va, b, vb):
        if commissioning:
            # Budget tracking error and encoder noise before entering the RT soft brake zone.
            cfg = checker.safety_cfg
            twist = checker.dyn.fk_and_jacobian(a)[2] @ va
            if (np.linalg.norm(twist[:3]) > .90 * cfg.max_tcp_vel_m_s
                    or np.linalg.norm(twist[3:]) > .90 * cfg.max_tcp_ang_vel_rad_s):
                return False
            va = np.abs(va) + .12
            b = a + np.sign(b - a + 1.e-15) * (np.abs(b - a) + .020)
        return checker.wall.predict(a, va, b, vb, .005)[2] > stop_margin

    def _add_trans(qa: np.ndarray, qb: np.ndarray, dur: float) -> None:
        nonlocal cur_t
        q_delta = float(np.abs(qb - qa).max())
        dur_req = max(
            float(dur),
            1.875 * q_delta / max(trans_vel, 1e-3),
            float(np.sqrt(5.7735 * q_delta / max(trans_acc, 1e-3))),
        )
        dur_q = max(sample_dt, np.ceil(dur_req / sample_dt) * sample_dt)
        for _ in range(10):
            t_chk = np.arange(0.0, dur_q + 0.5 * sample_dt, sample_dt)
            q_prev_t = qa
            qd_prev_t = np.zeros(6, dtype=np.float64)
            safe_t = True
            for tt in t_chk[1:]:
                qt, qdt, _ = _eval_quintic_transition(float(tt), qa, qb, dur_q)
                if not trackable(q_prev_t, qd_prev_t, qt, qdt):
                    safe_t = False
                    break
                q_prev_t, qd_prev_t = qt, qdt
            if safe_t:
                break
            dur_q = np.ceil((dur_q * 1.35) / sample_dt) * sample_dt
        if not safe_t:
            raise ValueError("动态过渡段制动距离不足")
        segments.append({"kind": "transition", "t0": cur_t, "t1": cur_t + dur_q, "qa": qa.copy(), "qb": qb.copy(), "dur": dur_q})
        cur_t += dur_q

    _add_trans(q_home, centers[0], 2.0)
    t_eval = np.arange(0.0, period_s, sample_dt)

    for idx, center in enumerate(centers):
        if idx > 0:
            _add_trans(centers[idx - 1], center, 1.8)
        headroom = np.minimum(center - lo, hi - center)
        amp_init = np.minimum(0.75 * amp_scale * np.array([0.85, 0.50, 0.55, 0.70, 0.70, 0.85]), np.maximum(0.9 * headroom, 0.05))
        accepted = None
        for attempt in range(80):
            cur_amp = amp_init * (0.72 ** (attempt // 5))
            A, B, shift, w = _fourier_segment_coeffs(center, cur_amp, period_s, n_harm, max_vel, max_acc, rng)
            safe = True
            q_prev_f = center
            qd_prev_f = np.zeros(6, dtype=np.float64)
            for ts in t_eval:
                qt, qdt, _ = _eval_fourier_point(float(ts), center, A, B, shift, w)
                if (
                    checker.violation(qt, extra_safety=True) is not None
                    or (commissioning and not _clear_of_singularity(checker, qt))
                    or not trackable(q_prev_f, qd_prev_f, qt, qdt)
                ):
                    safe = False
                    break
                q_prev_f, qd_prev_f = qt, qdt
            if safe:
                accepted = (A, B, shift, w)
                break
        if accepted is None:
            raise ValueError("无法生成安全的 Fourier 激励段")
        else:
            A, B, shift, w = accepted
        segments.append({"kind": "fourier", "t0": cur_t, "t1": cur_t + period_s, "center": center.copy(), "A": A, "B": B, "shift": shift, "w": w})
        cur_t += period_s

    _add_trans(centers[-1], q_home, 2.0)
    t_grid = np.arange(0.0, cur_t + 0.5 * sample_dt, sample_dt, dtype=np.float64)
    q_arr = np.empty((len(t_grid), 6), dtype=np.float64)
    qd_arr = np.empty((len(t_grid), 6), dtype=np.float64)
    qdd_arr = np.empty((len(t_grid), 6), dtype=np.float64)
    seg_idx = 0
    for i, tt in enumerate(t_grid):
        while seg_idx + 1 < len(segments) and tt >= segments[seg_idx]["t1"] - 1e-12:
            seg_idx += 1
        seg = segments[seg_idx]
        tl = float(tt - seg["t0"])
        if seg["kind"] == "transition":
            qt, qdt, qddt = _eval_quintic_transition(tl, seg["qa"], seg["qb"], seg["dur"])
        else:
            qt, qdt, qddt = _eval_fourier_point(tl, seg["center"], seg["A"], seg["B"], seg["shift"], seg["w"])
        q_arr[i], qd_arr[i], qdd_arr[i] = qt, qdt, qddt

    return {"time": t_grid, "q": q_arr, "qd": qd_arr, "qdd": qdd_arr, "duration_s": float(cur_t)}, segments


def _clear_of_singularity(checker, q, *, factor: float = 1.05):
    from rebot_rt_daemon.safety_shield import compute_manipulability
    jac = checker.dyn.fk_and_jacobian(q)[2]
    return compute_manipulability(jac) > checker.safety_cfg.manipulability_threshold * float(factor)


def _segment_clear_of_singularity(checker, q0, q1, *, steps: int = 12, factor: float = 1.15) -> bool:
    if checker.safety_cfg is None:
        return True
    a = np.asarray(q0, dtype=np.float64).reshape(6)
    b = np.asarray(q1, dtype=np.float64).reshape(6)
    for k in range(steps + 1):
        u = k / float(max(1, steps))
        s = u * u * (3.0 - 2.0 * u)
        if not _clear_of_singularity(checker, (1.0 - s) * a + s * b, factor=factor):
            return False
    return True


def generate_fourier_excitation_trajectories(
    dyn: Any,
    *,
    wall_margin_m: float = 0.0,
    wall_delay_s: float | None = None,
    wall_decel_rad_s2: float | None = None,
    mjcf_path: str | Path | None = None,
    safety_cfg: Any | None = None,
    q_home: np.ndarray | None = None,
    n_train_segments: int = 6,
    n_val_segments: int = 2,
    sample_dt: float = 0.02,
    max_vel: float = 1.0,
    max_acc: float = 3.5,
    amp_scale: float = 0.85,
    seg_period_s: float = 7.0,
    seed: int = 42,
    commissioning: bool = False,
) -> dict[str, Any]:
    """Generate C2-continuous multi-segment Fourier train/val excitation trajectories with collision preflight."""
    checker = MuJoCoSelfCollisionChecker(dyn, mjcf_path, safety_cfg=safety_cfg)
    if wall_delay_s is not None and np.isfinite(wall_delay_s) and wall_delay_s > 0.0:
        checker.wall.delay = max(checker.wall.delay, float(wall_delay_s))
    if wall_decel_rad_s2 is not None and np.isfinite(wall_decel_rad_s2) and wall_decel_rad_s2 > 0.0:
        checker.wall.decel = min(checker.wall.decel, float(wall_decel_rad_s2))
    # Reserve buffer beyond the L0 35 mm soft-brake zone so calibration waypoints do not stall.
    base_margin = max(checker.wall.margin, wall_margin_m)
    checker.wall.margin = base_margin + 0.045 if base_margin > 0.0 else 0.045
    stop_margin = base_margin + (.050 if commissioning else .025)
    if commissioning:
        cushion = safety_cfg.shield_joint_margin_rad + safety_cfg.joint_limit_cushion_rad + .015
        checker.q_lo = np.maximum(checker.q_lo, dyn.q_min + cushion)
        checker.q_hi = np.minimum(checker.q_hi, dyn.q_max - cushion)
    lo, hi = checker.q_lo, checker.q_hi
    q0 = np.clip(
        np.array([0.0, 0.58, 0.68, 0.15, 0.0, 0.0], dtype=np.float64) if q_home is None else np.asarray(q_home, dtype=np.float64),
        lo,
        hi,
    )
    rng = np.random.default_rng(seed + 131)
    span = np.maximum(hi - lo, 1e-6)
    pool: list[tuple[np.ndarray, np.ndarray]] = []
    jw = np.array([1.0, 1.8, 1.8, 1.5, 1.0, 1.0], dtype=np.float64)
    cands = [q0] + list(_lhs_samples(600, lo + 0.04 * span, hi - 0.04 * span, rng))
    if commissioning:
        checker.safety_cfg = safety_cfg
        if not _clear_of_singularity(checker, q0):
            raise ValueError("动态辨识 HOME 过于接近奇异位形，请重新选择安全 HOME")
    for qc in cands:
        if commissioning and (not _clear_of_singularity(checker, qc)
                              or checker.wall.clearances(qc).min() < base_margin + .115):
            continue
        # Leave excitation headroom around every proposed centre.
        if (checker.violation(qc) is None and checker.wall.clearances(qc).min() > .095
                and all(checker.violation(qc + delta) is None for delta in
                        np.vstack((np.eye(6), -np.eye(6))) * .06)):
            tcp, reach = checker.fk_tcp_and_reach(qc)
            feat = np.concatenate([jw * ((qc - lo) / span), np.array([reach * 2.0, float(tcp[2]) * 2.0])])
            pool.append((qc.copy(), feat))
            if len(pool) >= 160:
                break
    if len(pool) < 2 or checker.violation(q0):
        raise ValueError("动态辨识起点或候选姿态不安全")

    def connected(a, b):
        if commissioning:
            for q in np.linspace(a, b, 33):
                if (not _clear_of_singularity(checker, q)
                        or checker.wall.clearances(q).min() < base_margin + .115):
                    return False
        return checker.segment_safe(a, b)

    # FPS selection of centers
    total_centers = max(2, int(n_train_segments) + int(n_val_segments))
    sel_centers: list[np.ndarray] = [pool[0][0]]
    sel_feats: list[np.ndarray] = [pool[0][1]]
    used = {0}
    while len(sel_centers) < total_centers and len(used) < len(pool):
        best_i = -1
        best_d = -1.0
        last_q = sel_centers[-1]
        for idx, (qc, feat) in enumerate(pool):
            if idx in used:
                continue
            d_min = min(float(np.linalg.norm(feat - sf)) for sf in sel_feats)
            if d_min > best_d and connected(last_q, qc) and connected(qc, q0):
                best_d = d_min
                best_i = idx
        if best_i < 0:
            break
        used.add(best_i)
        sel_centers.append(pool[best_i][0])
        sel_feats.append(pool[best_i][1])

    if len(sel_centers) < total_centers:
        raise ValueError("动态辨识安全姿态不足")

    train_centers = sel_centers[: int(n_train_segments)]
    val_centers = sel_centers[int(n_train_segments) : int(n_train_segments) + int(n_val_segments)]

    train_traj, _ = _synthesize_split_trajectory(
        checker,
        train_centers,
        period_s=seg_period_s,
        sample_dt=sample_dt,
        amp_scale=amp_scale,
        max_vel=max_vel,
        max_acc=max_acc,
        q_home=q0,
        seed=seed + 1,
        stop_margin=stop_margin,
        commissioning=commissioning,
    )
    val_traj, _ = _synthesize_split_trajectory(
        checker,
        val_centers,
        period_s=seg_period_s,
        sample_dt=sample_dt,
        amp_scale=amp_scale,
        max_vel=max_vel,
        max_acc=max_acc,
        q_home=q0,
        seed=seed + 2,
        stop_margin=stop_margin,
        commissioning=commissioning,
    )

    col_violations = 0
    stop_margin_violations = 0
    min_stop_clearance_m = float("inf")
    stop_check_threshold = base_margin + 0.015
    for split_traj in (train_traj, val_traj):
        previous = q0
        prev_qd = np.zeros(6, dtype=np.float64)
        for q_row, qd_row in zip(split_traj["q"], split_traj["qd"]):
            if checker.violation(q_row) is not None or not checker.wall.segment_safe(previous, q_row):
                col_violations += 1
            _, _, pred_stop, _ = checker.wall.predict(previous, prev_qd, q_row, qd_row, 0.005)
            if pred_stop < min_stop_clearance_m:
                min_stop_clearance_m = pred_stop
            if pred_stop <= stop_check_threshold:
                stop_margin_violations += 1
            previous = q_row
            prev_qd = qd_row
    all_q = np.vstack([train_traj["q"], val_traj["q"]])
    all_qd = np.vstack([train_traj["qd"], val_traj["qd"]])
    all_qdd = np.vstack([train_traj["qdd"], val_traj["qdd"]])
    min_margin = float(np.min(np.minimum(all_q - lo[None, :], hi[None, :] - all_q)))
    report = {
        "ok": col_violations == 0 and stop_margin_violations == 0,
        "self_collision_checked": bool(checker.has_mujoco),
        "self_collision_violations": col_violations,
        "stop_margin_violations": stop_margin_violations,
        "min_stop_clearance_m": round(float(min_stop_clearance_m), 4) if np.isfinite(min_stop_clearance_m) else None,
        "train_duration_s": round(float(train_traj["duration_s"]), 2),
        "val_duration_s": round(float(val_traj["duration_s"]), 2),
        "train_steps": int(len(train_traj["time"])),
        "val_steps": int(len(val_traj["time"])),
        "max_vel_rad_s": round(float(np.abs(all_qd).max()), 3),
        "max_acc_rad_s2": round(float(np.abs(all_qdd).max()), 3),
        "min_margin_rad": round(min_margin, 4),
        "n_train_segments": len(train_centers),
        "n_val_segments": len(val_centers),
    }
    return {"train": train_traj, "val": val_traj, "preflight_report": report}


# ── Stage 2: Two-Stage Physical-Feasibility SDP Dynamic Identification ──────────


def preprocess_dynamic_series(
    time_arr: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray | None,
    tau: np.ndarray,
    *,
    filter_cutoff_hz: float = 2.5,
    filter_order: int = 4,
    trim_edges: int = 80,
    vel_mode: str = "diff",
) -> dict[str, Any]:
    """Zero-phase Butterworth filter + central finite differences + edge trimming."""
    t = np.asarray(time_arr, dtype=np.float64).reshape(-1)
    qa = np.asarray(q, dtype=np.float64)
    tau_a = np.asarray(tau, dtype=np.float64)
    dqa = np.asarray(dq, dtype=np.float64) if dq is not None else None

    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t, qa, tau_a = t[keep], qa[keep], tau_a[keep]
    if dqa is not None:
        dqa = dqa[keep]
    if len(t) < 20:
        raise ValueError(f"Insufficient dynamic samples ({len(t)})")

    dt_med = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt_med, 1e-5)
    # Resample to uniform grid if jitter exceeds 2%
    if (np.diff(t).max() - np.diff(t).min()) > 0.02 * dt_med:
        n_uni = int(round((t[-1] - t[0]) / dt_med)) + 1
        t_u = np.linspace(t[0], t[-1], n_uni, dtype=np.float64)
        qa = np.column_stack([np.interp(t_u, t, qa[:, j]) for j in range(6)])
        tau_a = np.column_stack([np.interp(t_u, t, tau_a[:, j]) for j in range(6)])
        if dqa is not None:
            dqa = np.column_stack([np.interp(t_u, t, dqa[:, j]) for j in range(6)])
        t = t_u
        fs = 1.0 / float(t[1] - t[0])

    if filter_cutoff_hz > 0.0 and len(t) > 3 * filter_order + 6:
        nyq = 0.5 * fs
        wn = min(0.95, float(filter_cutoff_hz) / max(nyq, 1e-6))
        b, a = butter(filter_order, wn, btype="low")
        qa = filtfilt(b, a, qa, axis=0)
        tau_a = filtfilt(b, a, tau_a, axis=0)
        if dqa is not None and vel_mode != "diff":
            dqa = filtfilt(b, a, dqa, axis=0)

    if dqa is None or vel_mode == "diff":
        dqa = np.gradient(qa, t, axis=0, edge_order=2)
    ddqa = np.gradient(dqa, t, axis=0, edge_order=2)

    trim = min(int(trim_edges), max(0, (len(t) - 24) // 2))
    if trim > 0:
        sl = slice(trim, -trim)
        t, qa, dqa, ddqa, tau_a = t[sl], qa[sl], dqa[sl], ddqa[sl], tau_a[sl]

    return {"time": t, "qpos": qa, "qvel": dqa, "qacc": ddqa, "tau": tau_a, "fs": fs}


def build_structural_dynamic_base(
    arm6_model: pin.Model,
    *,
    n_random: int = 250,
    seed: int = 42,
    tol: float = 1e-9,
    dynamic_only: bool = True,
) -> dict[str, Any]:
    """Compute theoretical structural base parameter mapping beta = pi_1 + R_1^-1 R_2 pi_2."""
    model = arm6_model.copy()
    model.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    data = model.createData()
    nv = model.nv
    if nv != 6:
        raise ValueError(f"Expected 6-DOF reduced arm model, got nv={nv}")
    n_std = 10 * nv
    zeros = np.zeros(nv, dtype=np.float64)
    rng = np.random.default_rng(seed)
    lo = np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, -np.pi)
    hi = np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, np.pi)

    Y_rand = np.empty((n_random * nv, n_std), dtype=np.float64)
    for k in range(n_random):
        q = rng.uniform(lo, hi)
        qd = rng.uniform(-2.0, 2.0, size=nv)
        qdd = rng.uniform(-5.0, 5.0, size=nv)
        Y_full = pin.computeJointTorqueRegressor(model, data, q, qd, qdd)
        if dynamic_only:
            Y_grav = pin.computeJointTorqueRegressor(model, data, q, zeros, zeros)
            Y_rand[k * nv : (k + 1) * nv, :] = Y_full - Y_grav
        else:
            Y_rand[k * nv : (k + 1) * nv, :] = Y_full

    _, R, piv = scipy_qr(Y_rand, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    r_struct = int(np.sum(diag > float(tol) * diag[0]))
    base_cols = np.asarray(piv[:r_struct], dtype=int)
    dep_cols = np.asarray(piv[r_struct:], dtype=int)
    R1 = R[:r_struct, :r_struct]
    R2 = R[:r_struct, r_struct:]
    Kd = np.linalg.solve(R1, R2) if dep_cols.size > 0 else np.zeros((r_struct, 0), dtype=np.float64)

    pi_cad = np.concatenate([np.asarray(iner.toDynamicParameters(), dtype=np.float64) for iner in model.inertias[1:]])
    beta_cad = pi_cad[base_cols] + (Kd @ pi_cad[dep_cols] if dep_cols.size > 0 else 0.0)
    std_names = [f"link{j + 1}_{field}" for j in range(nv) for field in INERTIAL_FIELD_NAMES]
    base_names = [std_names[c] for c in base_cols]

    return {
        "model": model,
        "data": data,
        "nv": nv,
        "n_std": n_std,
        "r_struct": r_struct,
        "base_cols": base_cols,
        "dep_cols": dep_cols,
        "Kd": Kd,
        "pi_cad": pi_cad,
        "beta_cad": beta_cad,
        "std_names": std_names,
        "base_names": base_names,
        "dynamic_only": bool(dynamic_only),
    }


def _eval_static_gravity_for_dyn(
    model: pin.Model,
    data: pin.Data,
    q: np.ndarray,
    static_gravity: dict[str, Any] | None,
) -> np.ndarray:
    if not static_gravity:
        return np.zeros(6, dtype=np.float64)
    eval_fn = static_gravity.get("eval_fn")
    if callable(eval_fn):
        tg = np.asarray(eval_fn(q), dtype=np.float64).reshape(6).copy()
        tg[0] = 0.0
        return tg
    zeros = np.zeros(6, dtype=np.float64)
    Yg_full = pin.computeJointTorqueRegressor(model, data, q, zeros, zeros)
    idx_g = np.asarray(static_gravity["idx_g"], dtype=int).reshape(-1)
    pi_g = np.asarray(static_gravity["pi_g"], dtype=np.float64).reshape(-1)
    off = np.asarray(static_gravity.get("offset", np.zeros(6)), dtype=np.float64).reshape(6)
    tau_g = Yg_full[:, GRAVITY_STATIC_COLS][:, idx_g] @ pi_g + off
    tau_g[0] = 0.0
    return tau_g


def build_dynamic_regressor_matrix(
    pin_ctx: dict[str, Any],
    ds: dict[str, Any],
    *,
    static_gravity: dict[str, Any] | None = None,
    include_friction: bool = True,
    coulomb_v0: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build stacked W and target residual torque (tau_meas - tau_static)."""
    model: pin.Model = pin_ctx["model"]
    data: pin.Data = pin_ctx["data"]
    nv = 6
    base_cols = pin_ctx["base_cols"]
    r_struct = int(pin_ctx["r_struct"])
    zeros = np.zeros(nv, dtype=np.float64)

    qpos = ds["qpos"]
    qvel = ds["qvel"]
    qacc = ds["qacc"]
    tau = ds["tau"]
    n_samples = len(qpos)
    n_fric = 2 * nv if include_friction else 0
    n_params = r_struct + n_fric

    W = np.zeros((n_samples * nv, n_params), dtype=np.float64)
    tau_cad = np.empty((n_samples, nv), dtype=np.float64)
    tau_static = np.zeros((n_samples, nv), dtype=np.float64)

    for k in range(n_samples):
        row = slice(k * nv, (k + 1) * nv)
        Y_full = pin.computeJointTorqueRegressor(model, data, qpos[k], qvel[k], qacc[k])
        tau_cad[k] = Y_full @ pin_ctx["pi_cad"]
        if static_gravity is not None:
            Y_grav = pin.computeJointTorqueRegressor(model, data, qpos[k], zeros, zeros)
            W[row, :r_struct] = (Y_full - Y_grav)[:, base_cols]
            eval_fn = static_gravity.get("eval_fn")
            if callable(eval_fn):
                tg = np.asarray(eval_fn(qpos[k]), dtype=np.float64).reshape(6).copy()
            else:
                idx_g = np.asarray(static_gravity["idx_g"], dtype=int).reshape(-1)
                pi_g = np.asarray(static_gravity["pi_g"], dtype=np.float64).reshape(-1)
                off = np.asarray(static_gravity.get("offset", np.zeros(6)), dtype=np.float64).reshape(6)
                tg = Y_grav[:, GRAVITY_STATIC_COLS][:, idx_g] @ pi_g + off
            tg[0] = 0.0
            tau_static[k] = tg
        else:
            W[row, :r_struct] = Y_full[:, base_cols]

        if include_friction:
            W[row, r_struct : r_struct + nv] = np.diag(qvel[k])
            W[row, r_struct + nv : r_struct + 2 * nv] = np.diag(np.tanh(qvel[k] / float(coulomb_v0)))

    param_names = list(pin_ctx["base_names"])
    if include_friction:
        param_names += [f"fv_joint{j}" for j in range(1, 7)] + [f"fc_joint{j}" for j in range(1, 7)]
    tau_target = (tau - tau_static).reshape(-1) if static_gravity is not None else tau.reshape(-1)
    return W, tau_target, tau_cad, tau_static, param_names


def assess_dynamic_data_sufficiency(W: np.ndarray, ds: dict[str, Any], pin_ctx: dict[str, Any]) -> dict[str, Any]:
    n_samples = len(ds["time"])
    n_rows, n_params = W.shape
    r_struct = int(pin_ctx["r_struct"])

    s_raw = np.linalg.svd(W, compute_uv=False)
    rank_tol = max(n_rows, n_params) * np.finfo(np.float64).eps * s_raw[0]
    rank_actual = int(np.sum(s_raw > max(rank_tol, 1e-8 * s_raw[0])))
    cond_raw = float(s_raw[0] / s_raw[-1]) if s_raw[-1] > 1e-15 else float("inf")

    col_norms = np.linalg.norm(W, axis=0)
    W_norm = W / np.where(col_norms > 1e-12, col_norms, 1.0)
    s_norm = np.linalg.svd(W_norm, compute_uv=False)
    cond_norm = float(s_norm[0] / s_norm[-1]) if s_norm[-1] > 1e-15 else float("inf")

    s_iner = np.linalg.svd(W_norm[:, :r_struct], compute_uv=False)
    cond_iner_norm = float(s_iner[0] / s_iner[-1]) if s_iner[-1] > 1e-15 else float("inf")

    q_span = ds["qpos"].max(axis=0) - ds["qpos"].min(axis=0)
    qd_max = np.abs(ds["qvel"]).max(axis=0)
    qdd_max = np.abs(ds["qacc"]).max(axis=0)
    oversample = n_rows / float(max(n_params, 1))

    issues: list[str] = []
    if rank_actual < n_params:
        issues.append(f"regressor_rank_deficient:{rank_actual}/{n_params}")
    if oversample < 10.0:
        issues.append(f"low_oversample:{oversample:.1f}x")
    if np.any(q_span < 0.25):
        issues.append("narrow_joint_span")
    if np.any(qd_max < 0.25):
        issues.append("low_velocity_excitation")
    if np.any(qdd_max < 0.8):
        issues.append("low_accel_excitation")

    if rank_actual < n_params or cond_norm > 800.0:
        grade = "POOR"
        sufficient = False
    elif cond_norm > 200.0 or issues:
        grade = "FAIR"
        sufficient = True
    elif cond_norm > 60.0:
        grade = "GOOD"
        sufficient = True
    else:
        grade = "EXCELLENT"
        sufficient = True

    return {
        "sufficient": sufficient,
        "grade": grade,
        "n_samples": int(n_samples),
        "n_equations": int(n_rows),
        "n_params": int(n_params),
        "r_struct": r_struct,
        "rank": rank_actual,
        "oversample_ratio": round(oversample, 2),
        "cond_raw": round(cond_raw, 2) if np.isfinite(cond_raw) else 1e9,
        "cond_norm": round(cond_norm, 2) if np.isfinite(cond_norm) else 1e9,
        "cond_inertial_norm": round(cond_iner_norm, 2) if np.isfinite(cond_iner_norm) else 1e9,
        "issues": issues,
    }


def _pseudo_inertia_basis_matrix() -> np.ndarray:
    s2 = 1.0 / np.sqrt(2.0)
    M = np.zeros((10, 10), dtype=np.float64)
    M[0, 3] = 1.0
    M[1, 7] = s2
    M[2, 8] = s2
    M[3, 9] = s2
    M[4, 1] = 1.0
    M[4, 2] = 1.0
    M[6, 0] = 1.0
    M[6, 2] = 1.0
    M[9, 0] = 1.0
    M[9, 1] = 1.0
    M[5, 4] = -s2
    M[7, 5] = -s2
    M[8, 6] = -s2
    return M


def _pi_to_u(pi_10: np.ndarray) -> np.ndarray:
    m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz = pi_10
    s2 = np.sqrt(2.0)
    half_tr = 0.5 * (Ixx + Iyy + Izz)
    return np.array(
        [
            half_tr - Ixx,
            half_tr - Iyy,
            half_tr - Izz,
            m,
            -s2 * Ixy,
            -s2 * Ixz,
            -s2 * Iyz,
            s2 * hx,
            s2 * hy,
            s2 * hz,
        ],
        dtype=np.float64,
    )


def _project_u_psd(u_10: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    s2 = 1.0 / np.sqrt(2.0)
    J = np.array(
        [
            [u_10[0], u_10[4] * s2, u_10[5] * s2, u_10[7] * s2],
            [u_10[4] * s2, u_10[1], u_10[6] * s2, u_10[8] * s2],
            [u_10[5] * s2, u_10[6] * s2, u_10[2], u_10[9] * s2],
            [u_10[7] * s2, u_10[8] * s2, u_10[9] * s2, u_10[3]],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(J)
    if eigvals[0] >= eps:
        return u_10
    eigvals = np.maximum(eigvals, eps)
    Jp = (eigvecs * eigvals[None, :]) @ eigvecs.T
    r2 = np.sqrt(2.0)
    return np.array(
        [
            Jp[0, 0],
            Jp[1, 1],
            Jp[2, 2],
            Jp[3, 3],
            r2 * Jp[0, 1],
            r2 * Jp[0, 2],
            r2 * Jp[1, 2],
            r2 * Jp[0, 3],
            r2 * Jp[1, 3],
            r2 * Jp[2, 3],
        ],
        dtype=np.float64,
    )


def check_inertia_matrix_spd(pin_ctx: dict[str, Any], beta_hat: np.ndarray, n_poses: int = 60, seed: int = 0) -> dict[str, Any]:
    model: pin.Model = pin_ctx["model"]
    data: pin.Data = pin_ctx["data"]
    nv = 6
    base_cols = pin_ctx["base_cols"]
    beta_cad = pin_ctx["beta_cad"]
    zeros = np.zeros(nv, dtype=np.float64)
    lo = np.maximum(np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, -2.0), -2.0)
    hi = np.minimum(np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, 2.0), 2.0)
    rng = np.random.default_rng(seed)

    min_eigs_id: list[float] = []
    max_eigs_id: list[float] = []
    rel_diffs: list[float] = []
    eye = np.eye(nv, dtype=np.float64)
    for _ in range(int(n_poses)):
        q = rng.uniform(lo, hi)
        Yg = pin.computeJointTorqueRegressor(model, data, q, zeros, zeros)
        M_id = np.zeros((nv, nv), dtype=np.float64)
        M_cad = np.zeros((nv, nv), dtype=np.float64)
        for j in range(nv):
            Y_dyn = pin.computeJointTorqueRegressor(model, data, q, zeros, eye[j]) - Yg
            M_id[:, j] = Y_dyn[:, base_cols] @ beta_hat
            M_cad[:, j] = Y_dyn[:, base_cols] @ beta_cad
        M_id = 0.5 * (M_id + M_id.T)
        M_cad = 0.5 * (M_cad + M_cad.T)
        eig_id = np.linalg.eigvalsh(M_id)
        min_eigs_id.append(float(eig_id[0]))
        max_eigs_id.append(float(eig_id[-1]))
        rel_diffs.append(float(np.linalg.norm(M_id - M_cad) / max(float(np.linalg.norm(M_cad)), 1e-12)))

    n_spd = int(sum(e > 0.0 for e in min_eigs_id))
    return {
        "n_poses": int(n_poses),
        "n_spd": n_spd,
        "all_spd": n_spd == int(n_poses),
        "min_eig_id": float(min(min_eigs_id)),
        "max_eig_id": float(max(max_eigs_id)),
        "mean_rel_diff_pct": round(100.0 * float(np.mean(rel_diffs)), 2),
    }


def solve_physically_feasible_sdp(
    W: np.ndarray,
    tau_vec: np.ndarray,
    pin_ctx: dict[str, Any],
    *,
    method: str = "wls",
    reg: float = 0.0,
    include_friction: bool = True,
    nonneg_friction: bool = True,
    eps_psd: float = 1e-4,
    max_iter: int = 3000,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """CAD-prior-free convex FISTA SDP solver guaranteeing J_i >= eps*I_4, M(q) > 0, fv>=0, fc>=0."""
    nv = 6
    r_struct = int(pin_ctx["r_struct"])
    n_rows, n_params = W.shape
    n_samples = n_rows // nv
    n_std = 10 * nv
    n_extra = n_params - r_struct

    theta_ols = np.linalg.lstsq(W, tau_vec, rcond=None)[0]
    if method == "ols":
        row_weights = np.ones(n_rows, dtype=np.float64)
    else:
        res_ols = (tau_vec - W @ theta_ols).reshape(n_samples, nv)
        sigma_j = np.maximum(np.sqrt(np.mean(res_ols ** 2, axis=0)), 1e-6)
        inv_sigma = 1.0 / sigma_j
        inv_sigma /= np.mean(inv_sigma)
        row_weights = np.tile(inv_sigma, n_samples)

    Ww = W * row_weights[:, None]
    yw = tau_vec * row_weights

    B = np.zeros((r_struct, n_std), dtype=np.float64)
    B[np.arange(r_struct), pin_ctx["base_cols"]] = 1.0
    if pin_ctx["dep_cols"].size > 0:
        B[:, pin_ctx["dep_cols"]] = pin_ctx["Kd"]

    M_J = _pseudo_inertia_basis_matrix()
    M_all = np.zeros((n_std, n_std), dtype=np.float64)
    for i in range(nv):
        M_all[10 * i : 10 * (i + 1), 10 * i : 10 * (i + 1)] = M_J

    P_u = np.zeros((n_params, n_std + n_extra), dtype=np.float64)
    P_u[:r_struct, :n_std] = B @ M_all
    if n_extra > 0:
        P_u[r_struct:, n_std:] = np.eye(n_extra)

    H_th = Ww.T @ Ww
    g_th = Ww.T @ yw
    if reg > 0.0:
        H_th = H_th.copy()
        g_th = g_th.copy()
        H_th[:r_struct, :r_struct] += reg * np.eye(r_struct)
        g_th[:r_struct] += reg * pin_ctx["beta_cad"]

    H_u = 0.5 * ((P_u.T @ H_th @ P_u) + (P_u.T @ H_th @ P_u).T)
    g_u = P_u.T @ g_th
    H_u_reg = H_u + 1e-9 * np.eye(H_u.shape[0])
    L = float(np.linalg.eigvalsh(H_u_reg)[-1])
    step = 1.0 / max(L, 1e-9)

    fric_start = n_std
    fric_end = n_std + (2 * nv if (nonneg_friction and include_friction) else 0)

    def _project(u_vec: np.ndarray) -> np.ndarray:
        u_out = u_vec.copy()
        for i in range(nv):
            u_out[10 * i : 10 * (i + 1)] = _project_u_psd(u_out[10 * i : 10 * (i + 1)], eps=eps_psd)
        if fric_end > fric_start:
            u_out[fric_start:fric_end] = np.maximum(u_out[fric_start:fric_end], 0.0)
        return u_out

    u = np.zeros(n_std + n_extra, dtype=np.float64)
    for i in range(nv):
        u[10 * i : 10 * (i + 1)] = _pi_to_u(pin_ctx["pi_cad"][10 * i : 10 * (i + 1)])
    u = _project(u)
    y = u.copy()
    t = 1.0
    for _ in range(int(max_iter)):
        grad = H_u_reg @ y - g_u
        u_next = _project(y - step * grad)
        diff = u_next - u
        if float(np.dot(y - u_next, diff)) > 0.0:
            t = 1.0
            y = u_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = u_next + ((t - 1.0) / t_next) * diff
            t = t_next
        u = u_next
        if float(np.linalg.norm(diff)) <= tol * (1.0 + float(np.linalg.norm(u))):
            break

    pi_phys = M_all @ u[:n_std]
    theta = P_u @ u
    res_w = (tau_vec - W @ theta) * row_weights
    s2 = float(np.sum(res_w ** 2) / max(1, n_rows - n_params))
    cov = s2 * np.linalg.pinv(H_th)
    param_std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    spd_info = check_inertia_matrix_spd(pin_ctx, theta[:r_struct], n_poses=60, seed=0)

    fv = theta[r_struct : r_struct + nv].copy() if include_friction else np.zeros(nv, dtype=np.float64)
    fc = theta[r_struct + nv : r_struct + 2 * nv].copy() if include_friction else np.zeros(nv, dtype=np.float64)
    return {
        "theta_hat": theta,
        "param_std": param_std,
        "beta_inertial": theta[:r_struct].copy(),
        "pi_phys": pi_phys,
        "fv": fv,
        "fc": fc,
        "spd_info": spd_info,
    }


def _evaluate_fit_metrics(tau_true: np.ndarray, tau_pred: np.ndarray) -> dict[str, Any]:
    err = tau_true - tau_pred
    per_joint: dict[str, dict[str, float]] = {}
    for j in range(6):
        ej = err[:, j]
        yj = tau_true[:, j]
        rmse = float(np.sqrt(np.mean(ej ** 2)))
        mae = float(np.mean(np.abs(ej)))
        ptp = float(np.ptp(yj))
        ss_res = float(np.sum(ej ** 2))
        ss_tot = float(np.sum((yj - np.mean(yj)) ** 2))
        per_joint[f"joint{j + 1}"] = {
            "rmse_nm": round(rmse, 5),
            "mae_nm": round(mae, 5),
            "max_err_nm": round(float(np.max(np.abs(ej))), 5),
            "nrmse_pct": round(100.0 * rmse / ptp, 2) if ptp > 1e-6 else 0.0,
            "r2": round(1.0 - ss_res / ss_tot, 5) if ss_tot > 1e-12 else 0.0,
        }
    rmse_all = float(np.sqrt(np.mean(err ** 2)))
    ptp_all = float(np.ptp(tau_true))
    ss_res_all = float(np.sum(err ** 2))
    ss_tot_all = float(np.sum((tau_true - np.mean(tau_true)) ** 2))
    return {
        "per_joint": per_joint,
        "overall": {
            "rmse_nm": round(rmse_all, 5),
            "mae_nm": round(float(np.mean(np.abs(err))), 5),
            "max_err_nm": round(float(np.max(np.abs(err))), 5),
            "nrmse_pct": round(100.0 * rmse_all / ptp_all, 2) if ptp_all > 1e-6 else 0.0,
            "r2": round(1.0 - ss_res_all / ss_tot_all, 5) if ss_tot_all > 1e-12 else 0.0,
        },
    }


def run_two_stage_dynamic_identification(
    arm6_model: pin.Model,
    train_raw: dict[str, np.ndarray],
    val_raw: dict[str, np.ndarray],
    static_gravity: dict[str, Any] | None,
    *,
    filter_cutoff_hz: float = 2.5,
    trim_edges: int = 80,
    vel_mode: str = "diff",
    coulomb_v0: float = 0.05,
    include_friction: bool = True,
    reg: float = 0.0,
) -> dict[str, Any]:
    """End-to-end Stage-2 identification locking Stage-1 static gravity and solving CAD-free SDP inertias + friction."""
    pin_ctx = build_structural_dynamic_base(arm6_model, dynamic_only=(static_gravity is not None))
    ds_tr = preprocess_dynamic_series(
        train_raw["time"], train_raw["q"], train_raw.get("dq"), train_raw["tau"],
        filter_cutoff_hz=filter_cutoff_hz, trim_edges=trim_edges, vel_mode=vel_mode,
    )
    ds_va = preprocess_dynamic_series(
        val_raw["time"], val_raw["q"], val_raw.get("dq"), val_raw["tau"],
        filter_cutoff_hz=filter_cutoff_hz, trim_edges=trim_edges, vel_mode=vel_mode,
    )
    W_tr, y_tr, tau_cad_tr, tau_stat_tr, param_names = build_dynamic_regressor_matrix(
        pin_ctx, ds_tr, static_gravity=static_gravity, include_friction=include_friction, coulomb_v0=coulomb_v0
    )
    W_va, _, tau_cad_va, tau_stat_va, _ = build_dynamic_regressor_matrix(
        pin_ctx, ds_va, static_gravity=static_gravity, include_friction=include_friction, coulomb_v0=coulomb_v0
    )

    suff = assess_dynamic_data_sufficiency(W_tr, ds_tr, pin_ctx)
    sol = solve_physically_feasible_sdp(W_tr, y_tr, pin_ctx, method="wls", reg=reg, include_friction=include_friction)
    theta_hat = sol["theta_hat"]

    pred_tr = (W_tr @ theta_hat).reshape(-1, 6) + (tau_stat_tr if static_gravity is not None else 0.0)
    pred_va = (W_va @ theta_hat).reshape(-1, 6) + (tau_stat_va if static_gravity is not None else 0.0)
    train_metrics = _evaluate_fit_metrics(ds_tr["tau"], pred_tr)
    val_metrics = _evaluate_fit_metrics(ds_va["tau"], pred_va)
    val_cad_metrics = _evaluate_fit_metrics(ds_va["tau"], tau_cad_va)

    return {
        "two_stage": bool(static_gravity is not None),
        "param_names": param_names,
        "theta_hat": theta_hat,
        "param_std": sol["param_std"],
        "beta_inertial": sol["beta_inertial"],
        "beta_cad": pin_ctx["beta_cad"],
        "base_cols": pin_ctx["base_cols"],
        "dep_cols": pin_ctx["dep_cols"],
        "Kd": pin_ctx["Kd"],
        "pi_phys": sol["pi_phys"],
        "fv": sol["fv"],
        "fc": sol["fc"],
        "coulomb_v0": float(coulomb_v0),
        "data_sufficiency": suff,
        "spd_info": sol["spd_info"],
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_cad_metrics": val_cad_metrics,
        "static_gravity": static_gravity,
    }


# ── Bidirectional .npz Interoperability with rebot_parameter_identify ─────────


def export_param_id_npz(
    out_dir: str | Path,
    *,
    robot_id: str = "b601_rs_primary",
    compiled_hash: str = "",
    urdf_path: str = "",
    static_result: dict[str, Any] | None = None,
    dynamic_result: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Export calibration results into `rebot_parameter_identify` compatible .npz files."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    if static_result is not None and "idx_g" in static_result and "pi_g" in static_result:
        idx_g = np.asarray(static_result["idx_g"], dtype=np.int64).reshape(-1)
        pi_g = np.asarray(static_result["pi_g"], dtype=np.float64).reshape(-1)
        offset = np.asarray(static_result.get("offset", np.zeros(6)), dtype=np.float64).reshape(6)
        f_c_static = np.asarray(static_result.get("f_c_static", np.zeros(6)), dtype=np.float64).reshape(6)
        pi_hat = np.concatenate([pi_g, offset])
        static_path = d / f"{robot_id}_static_robust_wls.npz"
        np.savez(
            static_path,
            pi_hat=pi_hat,
            idx_g=idx_g,
            idx_f=np.zeros(0, dtype=np.int64),
            param_mode=np.array("base"),
            f_c_static=f_c_static,
            has_offset=np.array(bool(np.any(np.abs(offset) > 1e-9))),
            offset=offset,
            rmse=np.array(float(static_result.get("rmse", 0.0))),
            rmse_per_joint=np.asarray(static_result.get("rmse_per_joint", np.zeros(6)), dtype=np.float64),
            joint_names=np.array(list(ARM_JOINT_NAMES)),
            compiled_hash=np.array(str(compiled_hash or "")),
            urdf=np.array(str(urdf_path or "")),
        )
        exported["static_npz_path"] = str(static_path)

    if dynamic_result is not None:
        dyn_path = d / f"{robot_id}_identified_params.npz"
        sg = dynamic_result.get("static_gravity") or static_result or {}
        has_static = bool(sg and len(sg.get("idx_g", [])) > 0)
        np.savez(
            dyn_path,
            model=np.array("rs"),
            mode=np.array("real"),
            urdf=np.array(str(urdf_path or "")),
            compiled_hash=np.array(str(compiled_hash or "")),
            two_stage=np.array(bool(has_static)),
            dynamic_only_regressor=np.array(bool(has_static)),
            param_names=np.asarray(dynamic_result["param_names"]),
            theta_hat=np.asarray(dynamic_result["theta_hat"], dtype=np.float64),
            param_std=np.asarray(dynamic_result["param_std"], dtype=np.float64),
            beta_inertial=np.asarray(dynamic_result["beta_inertial"], dtype=np.float64),
            beta_cad=np.asarray(dynamic_result["beta_cad"], dtype=np.float64),
            base_cols=np.asarray(dynamic_result["base_cols"], dtype=np.int64),
            dep_cols=np.asarray(dynamic_result["dep_cols"], dtype=np.int64),
            Kd=np.asarray(dynamic_result["Kd"], dtype=np.float64),
            include_friction=np.array(True),
            include_bias=np.array(False),
            coulomb_v0=np.array(float(dynamic_result.get("coulomb_v0", 0.05))),
            fv=np.asarray(dynamic_result["fv"], dtype=np.float64),
            fc=np.asarray(dynamic_result["fc"], dtype=np.float64),
            bias=np.zeros(6, dtype=np.float64),
            pi_phys=np.asarray(dynamic_result["pi_phys"], dtype=np.float64),
            static_idx_g=np.asarray(sg.get("idx_g", np.zeros(0, dtype=np.int64)), dtype=np.int64),
            static_pi_g=np.asarray(sg.get("pi_g", np.zeros(0, dtype=np.float64)), dtype=np.float64),
            static_has_offset=np.array(has_static),
            static_offset=np.asarray(sg.get("offset", np.zeros(6)), dtype=np.float64),
        )
        exported["dynamic_npz_path"] = str(dyn_path)
    return exported


def _check_pi_phys_spd(pi_phys: np.ndarray, min_eig: float = 1e-7) -> bool:
    arr = np.asarray(pi_phys, dtype=np.float64).reshape(-1)
    if arr.size != 60 or not np.all(np.isfinite(arr)):
        return False
    for i in range(6):
        m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz = arr[10 * i : 10 * (i + 1)]
        if m <= 1e-4 or m > 20.0:
            return False
        half_tr = 0.5 * (Ixx + Iyy + Izz)
        J = np.array(
            [
                [half_tr - Ixx, -Ixy, -Ixz, hx],
                [-Ixy, half_tr - Iyy, -Iyz, hy],
                [-Ixz, -Iyz, half_tr - Izz, hz],
                [hx, hy, hz, m],
            ],
            dtype=np.float64,
        )
        if float(np.linalg.eigvalsh(0.5 * (J + J.T))[0]) <= min_eig:
            return False
    return True


def import_param_id_npz(
    npz_path: str | Path,
    dyn: Any,
    *,
    force_override: bool = False,
    mismatch_warn_nm: float = 0.35,
) -> dict[str, Any]:
    """Parse and validate a `rebot_parameter_identify` static or dynamic .npz against current assembled URDF."""
    p = Path(npz_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"NPZ file not found: {p}")

    d = np.load(p, allow_pickle=True)
    asset_hash = str(getattr(dyn, "asset_hash", "") or "")
    npz_hash = str(d["compiled_hash"].item()) if "compiled_hash" in d else ""
    if asset_hash and npz_hash and npz_hash != asset_hash:
        raise ValueError(f"辨识文件装配版本 {npz_hash} 与当前版本 {asset_hash} 不一致，请切换装配或重新辨识")

    static_cols: list[int] = []
    static_params: list[float] = []
    static_offset = [0.0] * 6
    pi_phys: list[float] = []
    fc = [0.0] * 6
    fv = [0.0] * 6
    coulomb_v0 = 0.05
    kind = "unknown"

    if "pi_phys" in d and "beta_inertial" in d:
        kind = "two_stage_dynamic" if ("two_stage" in d and bool(d["two_stage"])) else "single_stage_dynamic"
        pi_arr = np.asarray(d["pi_phys"], dtype=np.float64).reshape(-1)
        if not _check_pi_phys_spd(pi_arr):
            raise ValueError("Imported pi_phys failed strict 4x4 pseudo-inertia SPD validation")
        pi_phys = [round(float(x), 7) for x in pi_arr]
        if "fc" in d:
            fcv = np.clip(np.asarray(d["fc"], dtype=np.float64).reshape(6), 0.0, np.asarray(HARD_MAX_FRICTION_COULOMB_NM))
            fc = [round(float(x), 5) for x in fcv]
        if "fv" in d:
            fvv = np.clip(np.asarray(d["fv"], dtype=np.float64).reshape(6), 0.0, np.asarray(HARD_MAX_FRICTION_VISCOUS_NMS))
            fv = [round(float(x), 5) for x in fvv]
        if "coulomb_v0" in d:
            coulomb_v0 = float(np.clip(float(d["coulomb_v0"]), 0.01, 0.50))
        if "static_idx_g" in d and "static_pi_g" in d and len(d["static_idx_g"]) > 0:
            idx_raw = np.asarray(d["static_idx_g"], dtype=int).reshape(-1)
            pi_raw = np.asarray(d["static_pi_g"], dtype=np.float64).reshape(-1)
            if len(idx_raw) != len(pi_raw) or len(idx_raw) > 24 or np.any(idx_raw < 0) or np.any(idx_raw >= 24):
                raise ValueError("Invalid static_idx_g/static_pi_g in dynamic .npz")
            if float(np.max(np.abs(pi_raw))) > HARD_MAX_STATIC_BASE_PARAM:
                raise ValueError("static_pi_g exceeds HARD_MAX_STATIC_BASE_PARAM")
            static_cols = [int(x) for x in idx_raw]
            static_params = [round(float(x), 6) for x in pi_raw]
            if "static_offset" in d:
                ov = np.asarray(d["static_offset"], dtype=np.float64).reshape(6)
                static_offset = [
                    0.0 if j == 0 else round(float(np.clip(ov[j], -HARD_MAX_GRAVITY_BIAS_NM[j], HARD_MAX_GRAVITY_BIAS_NM[j])), 4)
                    for j in range(6)
                ]
    elif "idx_g" in d and "pi_hat" in d:
        kind = "static_gravity"
        idx_raw = np.asarray(d["idx_g"], dtype=int).reshape(-1)
        pi_all = np.asarray(d["pi_hat"], dtype=np.float64).reshape(-1)
        pi_raw = pi_all[: len(idx_raw)]
        if len(idx_raw) == 0 or len(idx_raw) > 24 or len(pi_raw) != len(idx_raw):
            raise ValueError("Invalid idx_g/pi_hat in static .npz")
        if np.any(idx_raw < 0) or np.any(idx_raw >= 24) or float(np.max(np.abs(pi_raw))) > HARD_MAX_STATIC_BASE_PARAM:
            raise ValueError("Static gravity base parameters out of valid bounds")
        static_cols = [int(x) for x in idx_raw]
        static_params = [round(float(x), 6) for x in pi_raw]
        if "offset" in d:
            ov = np.asarray(d["offset"], dtype=np.float64).reshape(6)
            static_offset = [
                0.0 if j == 0 else round(float(np.clip(ov[j], -HARD_MAX_GRAVITY_BIAS_NM[j], HARD_MAX_GRAVITY_BIAS_NM[j])), 4)
                for j in range(6)
            ]
        if "f_c_static" in d:
            fcv = np.clip(np.asarray(d["f_c_static"], dtype=np.float64).reshape(6), 0.0, np.asarray(HARD_MAX_FRICTION_COULOMB_NM))
            fc = [round(float(x), 5) for x in fcv]
    else:
        raise ValueError("Unrecognized .npz format (missing idx_g/pi_hat or pi_phys/beta_inertial)")

    # Compare imported gravity vs current assembled URDF gravity to detect bare-arm vs tool-payload mismatch
    max_diff_nm = 0.0
    per_pose_diff_nm: list[dict[str, Any]] = []
    if static_cols:
        idx_arr = np.asarray(static_cols, dtype=int)
        par_arr = np.asarray(static_params, dtype=np.float64)
        off_arr = np.asarray(static_offset, dtype=np.float64)
        for label, q_list in DEFAULT_HOVER_POSES:
            q6 = np.asarray(q_list, dtype=np.float64)
            g_cur = np.asarray(dyn.gravity(q6), dtype=np.float64)
            Yg6 = np.asarray(dyn.arm6_static_gravity_regressor(q6), dtype=np.float64)
            g_imp = Yg6[:, idx_arr] @ par_arr + off_arr
            diff_j = g_imp[1:5] - g_cur[1:5]
            d_max = float(np.max(np.abs(diff_j)))
            max_diff_nm = max(max_diff_nm, d_max)
            per_pose_diff_nm.append({"label": label, "max_abs_diff_nm": round(d_max, 4)})
    elif pi_phys:
        pi_arr = np.asarray(pi_phys, dtype=np.float64)
        for label, q_list in DEFAULT_HOVER_POSES:
            q6 = np.asarray(q_list, dtype=np.float64)
            g_cur = np.asarray(dyn.gravity(q6), dtype=np.float64)
            Yg6 = np.asarray(dyn.arm6_static_gravity_regressor(q6), dtype=np.float64)
            # Extract [m, mx, my, mz] per body (indices 0..3 inside each 10-block)
            pi_grav = np.concatenate([pi_arr[10 * i : 10 * i + 4] for i in range(6)])
            g_imp = Yg6 @ pi_grav
            diff_j = g_imp[1:5] - g_cur[1:5]
            d_max = float(np.max(np.abs(diff_j)))
            max_diff_nm = max(max_diff_nm, d_max)
            per_pose_diff_nm.append({"label": label, "max_abs_diff_nm": round(d_max, 4)})

    hash_mismatch = bool(asset_hash and npz_hash != asset_hash)
    payload_mismatch_warning = bool(max_diff_nm > float(mismatch_warn_nm) or (hash_mismatch and not npz_hash))
    requires_override = bool(payload_mismatch_warning and not force_override)

    return {
        "ok": not requires_override,
        "accepted": not requires_override,
        "requires_force_override": requires_override,
        "payload_mismatch_warning": payload_mismatch_warning,
        "warning_message": (
            f"导入参数与当前装配体 URDF 在典型姿态存在最大 {max_diff_nm:.3f} Nm 重力差异（通常源于裸臂 .npz 与夹爪/相机负载不一致）；"
            "若确认适配当前真机请勾选强制覆盖后重试。"
            if payload_mismatch_warning
            else ""
        ),
        "kind": kind,
        "path": str(p),
        "compiled_hash_in_npz": npz_hash,
        "current_asset_hash": asset_hash,
        "max_gravity_diff_nm": round(max_diff_nm, 4),
        "per_pose_diff_nm": per_pose_diff_nm,
        "static_cols": static_cols,
        "static_params": static_params,
        "static_offset_nm": static_offset,
        "pi_phys": pi_phys,
        "fc": fc,
        "fv": fv,
        "coulomb_v0": coulomb_v0,
    }
