"""Bidirectional gravity/payload scaling, incremental link6 payload (dm, dCoM), & Coulomb/viscous friction SysID calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin
import yaml

from rebot_contracts import (
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_PAYLOAD_DELTA_INERTIAL,
    HARD_MAX_STATIC_BASE_PARAM,
    HARD_MAX_STATIC_DELTA_PARAM,
    HARD_MAX_STATIC_DELTA_TAU_NM,
    get_assets_root,
)

# Representative 4-pose automated hover validation suite covering center, extended reach, high fold, and wrist tilt
# All poses satisfy Pinocchio FK workspace clearance and keep |g_J4| <= 2.35 Nm (below gravity_ff_max_nm[3]=2.5 Nm)
HOVER_TEST_DEFAULT_POSES: list[tuple[str, list[float]]] = [
    ("居中标准位", [0.00, 0.58, 0.68, 0.35, 0.00, 0.00]),
    ("前伸低展位", [0.00, 0.84, 0.54, -0.42, 0.00, 0.00]),
    ("高举收折位", [0.12, 0.42, 1.38, -0.50, 0.45, 0.00]),
    ("腕部侧倾位", [-0.15, 0.85, 0.95, -0.75, 0.95, 0.60]),
]

_FK_CLEARANCE_FRAME_NAMES = (
    "link3",
    "link4",
    "link5",
    "link6",
    "gripper_end",
    "cam_color_optical",
)


@dataclass(frozen=True)
class DynamicsCalibResult:
    gravity_scale: list[float]
    torque_bias_nm: list[float]
    coulomb_nm: list[float]
    viscous_nms_rad: list[float]
    residual_rmse_nm: float
    snapshot_path: Path | None = None
    effective_gravity_scale: list[float] | None = None
    applied_gravity_bias_nm: list[float] | None = None
    filtered_samples_per_joint: list[int] | None = None
    payload_delta_inertial: list[float] | None = None
    payload_delta_accepted: bool = False
    cv_rmse_before_payload_nm: float | None = None
    cv_rmse_after_payload_nm: float | None = None
    static_pose_count: int = 0
    gravity_excitation_span_nm: list[float] | None = None
    model_type: str = "legacy_scale"
    base_delta_accepted: bool = False
    static_delta: list[float] | None = None
    static_delta_hash: str = ""
    cv_rmse_legacy_nm: float | None = None
    cv_rmse_base_nm: float | None = None
    per_joint_cv_legacy_nm: list[float] | None = None
    per_joint_cv_base_nm: list[float] | None = None
    per_joint_rmse_after_nm: list[float] | None = None
    static_friction_est_nm: list[float] | None = None
    per_pose_diagnostics: list[dict[str, Any]] | None = None
    worst_pose_residual_nm: float | None = None
    worst_pose_info: dict[str, Any] | None = None
    torque_source: str = "tau_act_nm"
    cv_method: str = "5fold"
    tau_act_vs_cmd: list[dict[str, float]] | None = None
    trim_probe_count: int = 0
    trim_probe_rmse_nm: float | None = None
    trim_probe_worst_nm: float | None = None
    trim_probe_diagnostics: list[dict[str, Any]] | None = None
    channel_align: list[dict[str, float]] | None = None
    zero_offset_diag_deg: list[float] | None = None
    # Stage-1 canonical 6-DOF CPQR static gravity base (rebot_parameter_identify fusion)
    static_base_accepted: bool = False
    static_base_cols: list[int] | None = None
    static_base_params: list[float] | None = None
    static_base_offset_nm: list[float] | None = None
    static_base_hash: str = ""
    static_base_rank: int = 0
    tukey_rejected_count: int = 0
    tukey_rejected_per_joint: list[int] | None = None
    static_npz_path: str = ""
    deferred_payload: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    deferred_static_result: dict[str, Any] | None = field(default=None, repr=False, compare=False)


def save_deferred_dynamics_snapshot(fit: DynamicsCalibResult, directory: Path) -> Path:
    """Write a real-hardware fit only after its independent hover validation."""
    if fit.deferred_payload is None:
        raise ValueError("缺少待保存的辨识报告")
    payload = fit.deferred_payload
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"dynamics_{payload['timestamp_utc']}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    if fit.deferred_static_result is not None:
        from .two_stage_sysid import export_param_id_npz
        export_param_id_npz(directory, robot_id=payload["robot_id"],
                            compiled_hash=fit.static_base_hash, static_result=fit.deferred_static_result)
    return path


def _envelope_bounds(safety_cfg: Any | None) -> tuple[float, ...]:
    """Return (x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min) inside standard clearance margins."""
    ws_min = list(getattr(safety_cfg, "workspace_min_m", [0.08, -0.38, 0.02]))
    ws_max = list(getattr(safety_cfg, "workspace_max_m", [0.46, 0.38, 0.65]))
    max_r_cfg = float(getattr(safety_cfg, "workspace_max_radius_m", 0.42))
    table_z = float(getattr(safety_cfg, "table_z_m", 0.0))

    x_min = max(0.105, float(ws_min[0]) + 0.02)
    x_max = min(0.405, float(ws_max[0]) - 0.02)
    from rebot_contracts.workspace import RIGHT_LIMIT
    y_min = max(-RIGHT_LIMIT, float(ws_min[1])) + .04
    y_max = min(.33, float(ws_max[1]) - .04)
    z_min = max(0.125, table_z + 0.125, float(ws_min[2]) + 0.10)
    z_max = min(0.61, float(ws_max[2]) - 0.03)
    max_r = min(0.398, max_r_cfg - 0.02)
    link3_z_min = max(0.145, table_z + 0.145)
    return x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min


def _pose_fk_metrics(
    dyn: Any,
    q: np.ndarray,
    *,
    safety_cfg: Any | None = None,
) -> tuple[bool, float, float, np.ndarray]:
    """Check URDF margins + standard workspace/table clearance via Pinocchio FK across all distal frames."""
    qa = np.asarray(q, dtype=np.float64).reshape(6)
    q_min = np.asarray(getattr(dyn, "q_min", [-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]), dtype=np.float64)
    q_max = np.asarray(getattr(dyn, "q_max", [2.8, 3.14, 3.14, 1.57, 1.57, 3.14]), dtype=np.float64)
    if np.any(qa < q_min + 0.08) or np.any(qa > q_max - 0.08):
        return False, 0.0, 0.0, np.zeros(3, dtype=np.float64)
    if abs(float(qa[0])) > 0.60 or float(qa[1]) > 1.68 or float(qa[2]) > 1.88 or abs(float(qa[5])) > 1.35:
        return False, 0.0, 0.0, np.zeros(3, dtype=np.float64)

    bounds = _envelope_bounds(safety_cfg)
    x_min, x_max, y_min, y_max, z_min, z_max, max_r, link3_z_min = bounds

    model = dyn.model
    data = dyn.data
    with dyn._lock:
        q_full = dyn._to_q_full(qa)
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        tcp = data.oMf[dyn._tcp_frame_id].translation.copy()
        frame_zs: dict[str, float] = {}
        for name in _FK_CLEARANCE_FRAME_NAMES:
            if model.existFrame(name):
                fid = model.getFrameId(name)
                frame_zs[name] = float(data.oMf[fid].translation[2])

    r = float(np.hypot(float(tcp[0]), float(tcp[1])))
    min_lz = min(frame_zs.values()) if frame_zs else float(tcp[2])
    l3_z = frame_zs.get("link3", z_min + 0.05)
    ok = bool(
        x_min <= float(tcp[0]) <= x_max
        and y_min <= float(tcp[1]) <= y_max
        and z_min <= float(tcp[2]) <= z_max
        and r <= max_r
        and min_lz >= z_min
        and l3_z >= link3_z_min
    )
    return ok, min_lz, r, tcp


def _pose_manip(dyn: Any, q: np.ndarray) -> float:
    """Return full 6-DoF manipulability sqrt(det(J @ J^T)) or 1.0 if FK/Jacobian is unavailable."""
    if not hasattr(dyn, "fk_and_jacobian"):
        return 1.0
    _, _, J = dyn.fk_and_jacobian(np.asarray(q, dtype=np.float64).reshape(6))
    det = float(np.linalg.det(J @ J.T))
    return math.sqrt(max(det, 0.0)) if math.isfinite(det) else 0.0


def _check_segment_fk(
    dyn: Any,
    q0: np.ndarray,
    q1: np.ndarray,
    *,
    safety_cfg: Any | None = None,
    steps: int = 20,
    min_manip: float = 0.0,
) -> bool:
    for k in range(1, max(2, int(steps))):
        u = k / float(steps)
        s = u * u * (3.0 - 2.0 * u)
        q_mid = (1.0 - s) * q0 + s * q1
        ok, _, _, _ = _pose_fk_metrics(dyn, q_mid, safety_cfg=safety_cfg)
        if not ok:
            return False
        if min_manip > 0.0 and _pose_manip(dyn, q_mid) < min_manip:
            return False
    return True


def validate_hover_poses(
    dyn: Any,
    poses: list[tuple[str, list[float] | np.ndarray]],
    *,
    safety_cfg: Any | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Verify each candidate hover pose & smooth transition inside safe table/workspace FK bounds."""
    verified: list[tuple[str, np.ndarray]] = []
    q_min = np.asarray(getattr(dyn, "q_min", [-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]), dtype=np.float64) + 0.08
    q_max = np.asarray(getattr(dyn, "q_max", [2.8, 3.14, 3.14, 1.57, 1.57, 3.14]), dtype=np.float64) - 0.08
    for label, raw_q in poses:
        q = np.clip(np.asarray(raw_q, dtype=np.float64).reshape(6), q_min, q_max)
        ok, _, _, _ = _pose_fk_metrics(dyn, q, safety_cfg=safety_cfg)
        if not ok:
            continue
        if verified and not _check_segment_fk(dyn, verified[-1][1], q, safety_cfg=safety_cfg, steps=16):
            continue
        verified.append((str(label), q))
    if not verified:
        raise ValueError("没有可安全执行的悬停姿态")
    return verified


def _compute_static_subspace(Y_rows: np.ndarray, max_rank: int = 14) -> tuple[np.ndarray, int]:
    """Extract canonical orthonormal base parameter subspace V_base (P, r) from stacked (M, P) static regressors."""
    if Y_rows.size == 0:
        return np.zeros((0, 0), dtype=np.float64), 0
    _, S, Vt = np.linalg.svd(Y_rows, full_matrices=False)
    if S.size == 0 or S[0] <= 1e-10:
        return np.zeros((Y_rows.shape[1], 0), dtype=np.float64), 0
    rank = int(np.sum(S > 1e-4 * S[0]))
    rank = max(1, min(rank, int(max_rank), Y_rows.shape[1]))
    return Vt[:rank, :].T, rank


def build_gravity_excitation_keyframes(
    dyn: Any,
    *,
    num_poses: int = 16,
    safety_cfg: Any | None = None,
    seed: int = 77,
    bidirectional: bool = True,
    pre_approach_rad: float = 0.08,
    min_manip: float = 0.0034,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build a singularity-free FK-verified multi-pose calibration tour with D-optimal selection & bidirectional visits."""
    n_target = max(6, min(32, int(num_poses)))
    q_min = np.asarray(getattr(dyn, "q_min", [-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]), dtype=np.float64) + 0.08
    q_max = np.asarray(getattr(dyn, "q_max", [2.8, 3.14, 3.14, 1.57, 1.57, 3.14]), dtype=np.float64) - 0.08
    q_center = np.clip(np.array([0.00, 0.58, 0.68, 0.15, 0.00, 0.00], dtype=np.float64), q_min, q_max)
    hover_min_manip = min(0.0018, float(min_manip))
    pos_g2_min_manip = min(0.0024, float(min_manip))

    rng = np.random.default_rng(seed)
    q_lo = np.maximum(q_min, np.array([-0.55, 0.20, 0.18, -1.25, -1.15, -1.25], dtype=np.float64))
    q_hi = np.minimum(q_max, np.array([0.55, 1.65, 1.85, 1.20, 1.15, 1.25], dtype=np.float64))

    pool_q: list[np.ndarray] = []
    pool_g: list[np.ndarray] = []

    def _try_add_cand(q_cand: np.ndarray, *, cand_min_manip: float | None = None) -> bool:
        qc = np.round(np.asarray(q_cand, dtype=np.float64).reshape(6), 3)
        ok, _, _, _ = _pose_fk_metrics(dyn, qc, safety_cfg=safety_cfg)
        req_m = float(min_manip) if cand_min_manip is None else float(cand_min_manip)
        if not ok or _pose_manip(dyn, qc) < req_m:
            return False
        if not _check_segment_fk(dyn, q_center, qc, safety_cfg=safety_cfg, steps=16, min_manip=0.0):
            return False
        if any(np.allclose(qc, ex, atol=1e-3) for ex in pool_q):
            return False
        pool_q.append(qc)
        pool_g.append(dyn.gravity(qc))
        return True

    # Seed pool with center + all 4 hover test poses so the entire test envelope is represented
    hover_seed_indices: list[int] = []
    _try_add_cand(q_center)
    for _, hq in HOVER_TEST_DEFAULT_POSES:
        if _try_add_cand(np.asarray(hq, dtype=np.float64), cand_min_manip=hover_min_manip):
            hover_seed_indices.append(len(pool_q) - 1)

    # Sweep wrist extrema at neutral base yaw. A gravity regressor is yaw
    # invariant, so lateral clearance need not sacrifice wrist excitation.
    # Opposed J5/J6 rotations excite the lighter CAD wrist without increasing reach.
    for sign in (-1., 1.):
        _try_add_cand(np.array([0., 1.35, 1.06, -1.26, sign*1.25, sign*1.20]))
    for pitch in (-1.26, -1.15, -1.05):
        for roll in (-1.16, 1.16):
            for wrist in (-.85, .3):
                _try_add_cand(np.array([0., 1.35, 1.06, pitch, roll, wrist]))
    for _ in range(9000):
        q = np.round(rng.uniform(q_lo, q_hi), 2)
        # Base yaw has no gravity excitation. Keep random samples centered so the
        # camera and wrist do not swing right during the bidirectional approaches.
        q[0] = 0.0
        ok, _, _, _ = _pose_fk_metrics(dyn, q, safety_cfg=safety_cfg)
        if not ok:
            continue
        g_q = dyn.gravity(q)
        req_m = pos_g2_min_manip if float(g_q[1]) >= 2.0 else float(min_manip)
        if _pose_manip(dyn, q) < req_m:
            continue
        if _check_segment_fk(dyn, q_center, q, safety_cfg=safety_cfg, steps=16, min_manip=0.0):
            pool_q.append(q)
            pool_g.append(g_q)

    if len(pool_q) < max(4, n_target):
        raise ValueError("安全辨识姿态不足")

    pq = np.asarray(pool_q, dtype=np.float64)
    pg = np.asarray(pool_g, dtype=np.float64)

    has_static_reg = hasattr(dyn, "static_gravity_regressor")
    V_base = np.zeros((0, 0), dtype=np.float64)
    base_rank = 0
    Yb_pool: np.ndarray | None = None
    if has_static_reg:
        sub_idx = np.linspace(0, len(pq) - 1, min(360, len(pq)), dtype=int)
        Y_sub = np.vstack([dyn.static_gravity_regressor(pq[idx])[1:6, :] for idx in sub_idx])
        V_base, base_rank = _compute_static_subspace(Y_sub, max_rank=14)
        if base_rank > 0:
            Yb_pool = np.asarray(
                [dyn.static_gravity_regressor(q)[1:6, :] @ V_base for q in pq],
                dtype=np.float64,
            )

    selected: list[int] = [0]  # start cleanly at q_center (no duplicate later)
    for idx in hover_seed_indices:
        if idx not in selected and len(selected) < n_target:
            selected.append(idx)
    for j in (1, 2, 3, 4):
        for idx in (int(np.argmin(pg[:, j])), int(np.argmax(pg[:, j]))):
            if idx not in selected and len(selected) < n_target:
                selected.append(idx)

    if Yb_pool is not None and base_rank > 0:
        # Batch D-optimal greedy selection maximizing log det(M + Y_i^T Y_i)
        YTY_all = np.einsum("nji,njk->nik", Yb_pool, Yb_pool)
        M_cur = 1e-4 * np.eye(base_rank, dtype=np.float64)
        for s_idx in selected:
            M_cur = M_cur + YTY_all[s_idx]
        sel_mask = np.zeros(len(pq), dtype=bool)
        sel_mask[selected] = True
        while len(selected) < n_target:
            _, logdets = np.linalg.slogdet(M_cur[None, :, :] + YTY_all)
            logdets[sel_mask] = -1e18
            best_i = int(np.argmax(logdets))
            selected.append(best_i)
            sel_mask[best_i] = True
            M_cur = M_cur + YTY_all[best_i]
    else:
        feat = np.column_stack(
            [
                pg[:, 1] / 4.0,
                pg[:, 2] / 2.2,
                pg[:, 3] / 1.0,
                pg[:, 4] / 0.7,
                pg[:, 5] / 0.15,
                pq[:, 0] / 0.5,
                pq[:, 3] / 1.0,
                pq[:, 4] / 1.0,
                pq[:, 5] / 1.2,
            ]
        )
        while len(selected) < n_target:
            sel_f = feat[selected]
            dists = np.min(np.linalg.norm(feat[:, None, :] - sel_f[None, :, :], axis=2), axis=1)
            dists[selected] = -1.0
            selected.append(int(np.argmax(dists)))

    # Order unique poses starting from q_center (index 0 in selected)
    rem = [pq[i] for i in selected[1:]]
    ordered_unique: list[np.ndarray] = [pq[selected[0]]]
    while rem:
        cur = ordered_unique[-1]
        cands = sorted(range(len(rem)), key=lambda i: float(np.max(np.abs(rem[i] - cur))))
        picked: int | None = None
        for ci in cands:
            if _check_segment_fk(dyn, cur, rem[ci], safety_cfg=safety_cfg, steps=18, min_manip=0.0):
                picked = ci
                break
        if picked is not None:
            cand_q = rem.pop(picked)
        else:
            # Guaranteed hub-safe from q_center; keep unique poses only (hub transit handled per transition)
            cand_q = rem.pop(cands[0])
        if not any(np.allclose(cand_q, ex, atol=1e-3) for ex in ordered_unique):
            ordered_unique.append(cand_q)

    def _path_cost(seq: list[np.ndarray]) -> float:
        return sum(float(np.max(np.abs(seq[i] - seq[i - 1]))) for i in range(1, len(seq)))

    # 2-opt tour refinement preserving direct FK safety between neighbors
    improved = True
    iters = 0
    while improved and iters < 20 and len(ordered_unique) >= 4:
        improved = False
        iters += 1
        for i in range(1, len(ordered_unique) - 2):
            for k in range(i + 1, len(ordered_unique) - 1):
                cand = ordered_unique[:i] + ordered_unique[i : k + 1][::-1] + ordered_unique[k + 1 :]
                if _path_cost(cand) + 1e-4 < _path_cost(ordered_unique):
                    ok_edges = (
                        _check_segment_fk(
                            dyn, cand[i - 1], cand[i], safety_cfg=safety_cfg, steps=18, min_manip=0.0
                        )
                        and _check_segment_fk(
                            dyn, cand[k], cand[k + 1], safety_cfg=safety_cfg, steps=18, min_manip=0.0
                        )
                    )
                    if ok_edges:
                        ordered_unique = cand
                        improved = True

    def _compute_pre_approach(q_targ: np.ndarray, direction: int) -> list[float] | None:
        if not bidirectional or pre_approach_rad <= 1e-4:
            return None
        pre_min_manip = min(hover_min_manip, _pose_manip(dyn, q_targ) * 0.78)
        for mag in (float(pre_approach_rad), 0.06, 0.04, 0.025):
            q_pre = q_targ.copy()
            # Offset all pitch/roll calibration axes (J2..J5) opposite the target approach sign
            q_pre[1:5] = np.clip(q_targ[1:5] - float(direction) * mag, q_min[1:5], q_max[1:5])
            if float(np.max(np.abs(q_pre - q_targ))) < 0.01:
                continue
            ok_pre, _, _, _ = _pose_fk_metrics(dyn, q_pre, safety_cfg=safety_cfg)
            if not ok_pre or _pose_manip(dyn, q_pre) < pre_min_manip:
                continue
            if _check_segment_fk(dyn, q_pre, q_targ, safety_cfg=safety_cfg, steps=8, min_manip=0.0):
                return [round(float(v), 5) for v in q_pre]
        return None

    def _compute_post_approach(q_targ: np.ndarray, direction: int, post_rad: float = 0.04) -> list[float] | None:
        if not bidirectional or post_rad <= 1e-4:
            return None
        post_min_manip = min(hover_min_manip, _pose_manip(dyn, q_targ) * 0.78)
        for mag in (float(post_rad), 0.03, 0.02):
            q_post = q_targ.copy()
            q_post[1:5] = np.clip(q_targ[1:5] + float(direction) * mag, q_min[1:5], q_max[1:5])
            if float(np.max(np.abs(q_post - q_targ))) < 0.01:
                continue
            ok_post, _, _, _ = _pose_fk_metrics(dyn, q_post, safety_cfg=safety_cfg)
            if not ok_post or _pose_manip(dyn, q_post) < post_min_manip:
                continue
            if _check_segment_fk(dyn, q_targ, q_post, safety_cfg=safety_cfg, steps=8, min_manip=0.0):
                return [round(float(v), 5) for v in q_post]
        return None

    u_cnt = len(ordered_unique)
    visits: list[dict[str, Any]] = []
    # Forward pass: pose_id 0 .. U-1 (+1)
    for pid in range(u_cnt):
        qt = ordered_unique[pid]
        visits.append(
            {
                "pose_id": pid,
                "direction": 1,
                "pre_q": _compute_pre_approach(qt, 1),
                "post_q": _compute_post_approach(qt, 1),
                "target_q": [round(float(v), 5) for v in qt],
            }
        )
    # Reverse pass: (U-2 .. 0, U-1) (-1) so every unique pose has both +1 and -1 visits with zero consecutive duplicates
    if bidirectional and u_cnt >= 2:
        rev_order = list(range(u_cnt - 2, -1, -1)) + [u_cnt - 1]
        for pid in rev_order:
            qt = ordered_unique[pid]
            visits.append(
                {
                    "pose_id": pid,
                    "direction": -1,
                    "pre_q": _compute_pre_approach(qt, -1),
                    "post_q": _compute_post_approach(qt, -1),
                    "target_q": [round(float(v), 5) for v in qt],
                }
            )

    # Assemble FK-safe transition sequence for dry-run preview & backward-compatible keyframes list
    keyframes: list[np.ndarray] = []
    for v in visits:
        qt = np.asarray(v["target_q"], dtype=np.float64)
        if keyframes and not (
            _check_segment_fk(dyn, keyframes[-1], qt, safety_cfg=safety_cfg, steps=20, min_manip=0.0)
            and _check_segment_fk(dyn, keyframes[-1], qt, safety_cfg=safety_cfg, steps=24, min_manip=0.0)
        ):
            if not np.allclose(keyframes[-1], q_center, atol=1e-3):
                keyframes.append(q_center.copy())
        keyframes.append(qt)

    # Legacy excitation previews must use the same whole-arm envelope as the
    # two-stage planner. Check the approaches too, not only the displayed keys.
    source = Path(getattr(dyn, "urdf_path", ""))
    if source.name == "robot_assembled.urdf":
        import mujoco
        from rebot_contracts.workspace import RightWall
        model = mujoco.MjModel.from_xml_path(str(source.with_name("model.xml")))
        wall = RightWall(model, getattr(dyn, "joint_offset", None))
        wall.require_path(q_center, keyframes)
        travel = [v[k] for v in visits for k in ("pre_q", "target_q", "post_q") if v.get(k)]
        wall.require_path(q_center, [*travel, q_center])

    g_ord = np.array([dyn.gravity(q) for q in ordered_unique], dtype=np.float64)
    spans = [round(float(np.max(g_ord[:, j]) - np.min(g_ord[:, j])), 3) for j in range(6)]
    min_lz_all = 999.0
    max_r_all = 0.0
    min_manip_all = 999.0
    for q in ordered_unique:
        _, mlz, rr, _ = _pose_fk_metrics(dyn, q, safety_cfg=safety_cfg)
        min_lz_all = min(min_lz_all, mlz)
        max_r_all = max(max_r_all, rr)
        min_manip_all = min(min_manip_all, _pose_manip(dyn, q))
    for v in visits:
        if v["pre_q"] is not None:
            min_manip_all = min(min_manip_all, _pose_manip(dyn, np.asarray(v["pre_q"], dtype=np.float64)))

    cond_val = 999.0
    if hasattr(dyn, "payload_gravity_regressor"):
        phi_stack = np.vstack([dyn.payload_gravity_regressor(q)[1:, :] for q in ordered_unique])
        sv = np.linalg.svd(phi_stack, compute_uv=False)
        if sv.size and sv[-1] > 1e-8:
            cond_val = round(float(sv[0] / sv[-1]), 2)

    base_cond_val = 999.0
    if has_static_reg and base_rank > 0:
        Yb_ord = np.vstack([dyn.static_gravity_regressor(q)[1:6, :] @ V_base for q in ordered_unique])
        sv_b = np.linalg.svd(Yb_ord, compute_uv=False)
        if sv_b.size and sv_b[-1] > 1e-8:
            base_cond_val = round(float(sv_b[0] / sv_b[-1]), 2)

    return keyframes, {
        "pose_count": u_cnt,
        "visit_count": len(visits),
        "bidirectional": bool(bidirectional),
        "visits": visits,
        "per_joint_tau_g_span_nm": spans,
        "payload_regressor_cond": cond_val,
        "base_regressor_cond": base_cond_val,
        "base_regressor_rank": base_rank,
        "min_manipulability": round(min_manip_all, 5),
        "min_link_z_m": round(min_lz_all, 3),
        "max_reach_r_m": round(max_r_all, 3),
        "fk_segment_checks_passed": True,
    }


def select_trim_probe_poses(
    dyn: Any,
    unique_keyframes: list[np.ndarray],
    *,
    safety_cfg: Any | None = None,
    num_probes: int = 6,
    pre_offset_rad: float = 0.045,
    wall: Any | None = None,
) -> list[dict[str, Any]]:
    """Select FK-verified representative poses (4 hover poses + J2 extremes) with bidirectional creep pre-offsets."""
    n_goal = max(1, min(10, int(num_probes)))
    q_min = np.asarray(getattr(dyn, "q_min", [-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]), dtype=np.float64) + 0.08
    q_max = np.asarray(getattr(dyn, "q_max", [2.8, 3.14, 3.14, 1.57, 1.57, 3.14]), dtype=np.float64) - 0.08

    def _find_bidir_pre(qt: np.ndarray, *, strict_manip: bool = True) -> tuple[list[float], list[float]] | None:
        base_m = _pose_manip(dyn, qt)
        req_m = min(0.0014, base_m * 0.72) if strict_manip else 0.0
        for mag in (float(pre_offset_rad), 0.035, 0.025, 0.018):
            qp_pos = qt.copy()
            qp_neg = qt.copy()
            qp_pos[1:5] = np.clip(qt[1:5] - mag, q_min[1:5], q_max[1:5])
            qp_neg[1:5] = np.clip(qt[1:5] + mag, q_min[1:5], q_max[1:5])
            if float(np.max(np.abs(qt - qp_pos))) < 0.01 or float(np.max(np.abs(qt - qp_neg))) < 0.01:
                continue
            ok1, _, _, _ = _pose_fk_metrics(dyn, qp_pos, safety_cfg=safety_cfg)
            ok2, _, _, _ = _pose_fk_metrics(dyn, qp_neg, safety_cfg=safety_cfg)
            if not (ok1 and ok2):
                continue
            if req_m > 0.0 and (_pose_manip(dyn, qp_pos) < req_m or _pose_manip(dyn, qp_neg) < req_m):
                continue
            if _check_segment_fk(dyn, qp_pos, qt, safety_cfg=safety_cfg, steps=8) and _check_segment_fk(
                dyn, qp_neg, qt, safety_cfg=safety_cfg, steps=8
            ):
                if wall is not None:
                    over_p = qt.copy()
                    over_m = qt.copy()
                    over_p[1:5] += 0.015
                    over_m[1:5] -= 0.015
                    if not (
                        wall.segment_safe(qp_pos, over_p)
                        and wall.segment_safe(over_p, qt)
                        and wall.segment_safe(qp_neg, over_m)
                        and wall.segment_safe(over_m, qt)
                    ):
                        continue
                return ([round(float(v), 5) for v in qp_pos], [round(float(v), 5) for v in qp_neg])
        return None

    selected: list[dict[str, Any]] = []
    selected_qs: list[np.ndarray] = []

    def _try_append(label: str, qt_in: np.ndarray, *, allow_fallback_pre: bool = False) -> bool:
        qt = np.clip(np.asarray(qt_in, dtype=np.float64).reshape(6), q_min, q_max)
        ok, _, _, _ = _pose_fk_metrics(dyn, qt, safety_cfg=safety_cfg)
        if not ok:
            return False
        if any(float(np.max(np.abs(qt - prev))) < 0.05 for prev in selected_qs):
            return False
        if wall is not None and selected_qs and not wall.segment_safe(selected_qs[-1], qt):
            return False
        pres = _find_bidir_pre(qt, strict_manip=not allow_fallback_pre)
        if pres is None:
            return False
        selected.append(
            {
                "probe_id": len(selected),
                "label": str(label),
                "q_rad": [round(float(v), 5) for v in qt],
                "pre_q_plus": pres[0],
                "pre_q_minus": pres[1],
            }
        )
        selected_qs.append(qt)
        return True

    # 1. Include all 4 hover test poses first
    for lbl, hq in HOVER_TEST_DEFAULT_POSES:
        if len(selected) >= n_goal:
            break
        _try_append(lbl, np.asarray(hq, dtype=np.float64), allow_fallback_pre=True)

    # 2. Deduplicate candidate tour keyframes and add negative/positive J2 extremes + diverse span poses
    dedup_cands: list[np.ndarray] = []
    for raw_k in unique_keyframes:
        qc = np.asarray(raw_k, dtype=np.float64).reshape(6)
        if not any(float(np.max(np.abs(qc - ex))) < 0.06 for ex in dedup_cands):
            dedup_cands.append(qc)

    if dedup_cands and len(selected) < n_goal:
        g_cands = np.asarray([dyn.gravity(qc) for qc in dedup_cands], dtype=np.float64)
        for ext_label, order in (
            ("大伸展极值位", np.argsort(g_cands[:, 1]).tolist()),
            ("大折叠极值位", np.argsort(-g_cands[:, 1]).tolist()),
        ):
            if len(selected) >= n_goal:
                break
            for idx in order:
                if any(float(np.max(np.abs(dedup_cands[idx] - ex))) < 0.08 for ex in selected_qs):
                    continue
                if _try_append(ext_label, dedup_cands[idx], allow_fallback_pre=False):
                    break

        if len(selected) < n_goal:
            g_norm = np.column_stack(
                [g_cands[:, 1] / 4.0, g_cands[:, 2] / 2.2, g_cands[:, 3] / 1.0, g_cands[:, 4] / 0.7]
            )
            for _ in range(len(dedup_cands)):
                if len(selected) >= n_goal:
                    break
                sel_g = np.asarray(
                    [
                        [
                            dyn.gravity(sq)[1] / 4.0,
                            dyn.gravity(sq)[2] / 2.2,
                            dyn.gravity(sq)[3] / 1.0,
                            dyn.gravity(sq)[4] / 0.7,
                        ]
                        for sq in selected_qs
                    ],
                    dtype=np.float64,
                )
                dists = np.min(np.linalg.norm(g_norm[:, None, :] - sel_g[None, :, :], axis=2), axis=1)
                for order_i in np.argsort(-dists):
                    cand = dedup_cands[int(order_i)]
                    if any(float(np.max(np.abs(cand - ex))) < 0.08 for ex in selected_qs):
                        continue
                    if _try_append(f"精校补充位#{len(selected) + 1}", cand, allow_fallback_pre=False):
                        break
                else:
                    break

    return selected


def _fit_nonneg_friction(tanh_col: np.ndarray, dq_col: np.ndarray, residual: np.ndarray) -> tuple[float, float]:
    """Fit fc * tanh(dq/eps) + fv * dq ~= residual with fc in [0, 2.5], fv in [0, 2.0]."""
    c0 = tanh_col
    c1 = dq_col
    y = residual
    if float(np.max(np.abs(c1))) < 1e-4 and float(np.max(np.abs(c0))) < 1e-3:
        return 0.0, 0.0

    candidates: list[tuple[float, float]] = [(0.0, 0.0)]
    if float(np.dot(c0, c0)) > 1e-9:
        candidates.append((float(np.clip(np.dot(c0, y) / np.dot(c0, c0), 0.0, 2.5)), 0.0))
    if float(np.dot(c1, c1)) > 1e-9:
        candidates.append((0.0, float(np.clip(np.dot(c1, y) / np.dot(c1, c1), 0.0, 2.0))))
    X = np.column_stack([c0, c1])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    candidates.append((float(np.clip(theta[0], 0.0, 2.5)), float(np.clip(theta[1], 0.0, 2.0))))

    best_fc, best_fv = 0.0, 0.0
    best_sse = float("inf")
    for fc_c, fv_c in candidates:
        err = y - (fc_c * c0 + fv_c * c1)
        sse = float(np.dot(err, err))
        if sse < best_sse:
            best_sse = sse
            best_fc, best_fv = fc_c, fv_c
    return best_fc, best_fv


def _weighted_median(vals: np.ndarray, weights: np.ndarray | None = None) -> float:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    if weights is None:
        return float(np.median(arr))
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    tot = float(np.sum(w))
    if tot <= 1e-12:
        return float(np.median(arr))
    order = np.argsort(arr)
    arr_s = arr[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / tot
    idx = int(np.searchsorted(cdf, 0.5))
    return float(arr_s[min(idx, len(arr_s) - 1)])


def _fit_single_joint_static(
    tg_j: np.ndarray,
    tm_j: np.ndarray,
    prev_s: float,
    j: int,
    *,
    unlock_j5: bool = False,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Fit (s_j, s_eff_j, b_j) for joint j on quasi-static torques without friction coupling."""
    w = np.ones(len(tg_j), dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    sw = np.sqrt(w)
    w_sum = max(float(np.sum(w)), 1e-6)
    g_rms = float(np.sqrt(np.sum(w * np.square(tg_j)) / w_sum))
    g_mean = float(np.sum(w * tg_j) / w_sum)
    g_std = float(np.sqrt(np.sum(w * np.square(tg_j - g_mean)) / w_sum))
    bias_cap = float(HARD_MAX_GRAVITY_BIAS_NM[j])
    inactive = (
        j == 0
        or j >= 5
        or (j == 4 and (not unlock_j5 or g_rms < 0.20 or g_std < 0.15))
        or (j in (1, 2, 3) and g_rms < 0.08)
    )
    if inactive:
        if j == 0:
            s_j = 0.0
        else:
            s_j = float(np.clip(prev_s, 0.0, 1.2))
        b_j = (
            0.0
            if j == 0
            else float(np.clip(_weighted_median(tm_j - s_j * tg_j, w), -bias_cap, bias_cap))
        )
        return s_j, s_j, b_j

    s_max = 1.15 if j == 4 else 1.25
    X_zb = (tg_j * sw)[:, None]
    theta_zb, _, _, _ = np.linalg.lstsq(X_zb, tm_j * sw, rcond=None)
    s_eff_j = float(np.clip(theta_zb[0], 0.55, s_max))

    collinearity = abs(g_mean) / max(g_rms, 1e-6)
    if collinearity > 0.85:
        res_zb = tm_j - s_eff_j * tg_j
        b_cap_col = min(0.35, bias_cap)
        b_j = float(np.clip(_weighted_median(res_zb, w), -b_cap_col, b_cap_col))
        return s_eff_j, s_eff_j, b_j

    X = np.column_stack([tg_j * sw, sw])
    yw = tm_j * sw
    if g_std < 0.25:
        reg = np.diag([0.0, 0.05 * w_sum])
        theta, _, _, _ = np.linalg.lstsq(X.T @ X + reg, X.T @ yw, rcond=None)
    else:
        theta, _, _, _ = np.linalg.lstsq(X, yw, rcond=None)
    s_j = float(np.clip(theta[0], 0.55, s_max))
    b_j = float(np.clip(theta[1], -bias_cap, bias_cap))
    return s_j, s_eff_j, b_j


def _solve_joint_static_with_payload(
    tg_tr: np.ndarray,
    tm_tr: np.ndarray,
    phi_tr: np.ndarray,
    prev_scale: list[float],
    *,
    unlock_j5: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Jointly estimate incremental link6 payload [dm, dmx, dmy, dmz] + (scale, bias) via ridge LS."""
    k_rows = max(1, len(tg_tr))
    active_scale_joints = (1, 2, 3, 4) if unlock_j5 else (1, 2, 3)
    jw = {1: 0.40, 2: 0.60, 3: 1.00, 4: 1.40, 5: 1.50}
    rows_A: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    for j in range(1, 6):
        w = jw[j]
        A_j = np.zeros((k_rows, 12), dtype=np.float64)
        if j in active_scale_joints:
            A_j[:, j - 1] = tg_tr[:, j] * w
            A_j[:, 4 + (j - 1)] = w
        A_j[:, 8:12] = phi_tr[:, j, :] * w
        rows_A.append(A_j)
        rows_y.append(tm_tr[:, j] * w)

    A = np.vstack(rows_A)
    y = np.concatenate(rows_y)
    reg_diag = np.zeros(12, dtype=np.float64)
    for j in (1, 2, 3, 4):
        if j in active_scale_joints:
            col = tg_tr[:, j]
            coll = abs(float(np.mean(col))) / max(float(np.sqrt(np.mean(np.square(col)))), 1e-6)
            reg_diag[4 + (j - 1)] = (0.50 if coll > 0.85 else 0.005) * k_rows
        else:
            reg_diag[j - 1] = 1e4 * k_rows
            reg_diag[4 + (j - 1)] = 1e4 * k_rows
    reg_diag[8:12] = np.array([0.02, 0.05, 0.05, 0.05], dtype=np.float64) * k_rows

    th = np.linalg.lstsq(A.T @ A + np.diag(reg_diag), A.T @ y, rcond=None)[0]
    p_cap = np.asarray(HARD_MAX_PAYLOAD_DELTA_INERTIAL, dtype=np.float64)
    pdelta = np.clip(th[8:12], -p_cap, p_cap)

    tm_adj = tm_tr - np.einsum("nij,j->ni", phi_tr, pdelta)
    s_fin = np.zeros(6, dtype=np.float64)
    se_fin = np.zeros(6, dtype=np.float64)
    b_fin = np.zeros(6, dtype=np.float64)
    for j in range(6):
        sj, sej, bj = _fit_single_joint_static(tg_tr[:, j], tm_adj[:, j], prev_scale[j], j, unlock_j5=unlock_j5)
        s_fin[j] = sj
        se_fin[j] = sej
        b_fin[j] = bj
    return s_fin, se_fin, b_fin, pdelta


def _fit_base_delta(
    tg_tr: np.ndarray,
    tm_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    include_j5: bool = True,
    weights: np.ndarray | None = None,
    reg_dp_scale: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternating WLS-IRLS solver for s_j * (g_j(q) + [Y(q)@dp]_j) + b_j with joint bias and inverse-variance weights."""
    k_rows, _, n_params = Y_tr.shape
    Y_stack = Y_tr[:, 1:6, :].reshape(-1, n_params)
    V_base, r = _compute_static_subspace(Y_stack, max_rank=14)
    fit_joints = (1, 2, 3, 4) if include_j5 else (1, 2, 3)
    s_vec = np.array([0.0, 1.0, 1.0, 1.0, 1.0 if include_j5 else 0.0, 0.0], dtype=np.float64)
    b_out = np.zeros(6, dtype=np.float64)
    if r == 0:
        return np.zeros(n_params, dtype=np.float64), s_vec, b_out

    w_row = np.ones(k_rows, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    sw_row = np.sqrt(w_row)
    w_sum = max(float(np.sum(w_row)), 1e-6)

    use_j6 = float(np.std(tg_tr[:, 5])) > 0.02
    if use_j6:
        s_vec[5] = 1.0
    jw: dict[int, float] = {
        j: float(np.clip(1.0 / max(float(np.std(tg_tr[:, j])), 0.35), 0.35, 2.0)) for j in fit_joints
    }
    coll_j: dict[int, float] = {}
    for j in fit_joints:
        col = tg_tr[:, j]
        g_rms_j = max(float(np.sqrt(np.sum(w_row * np.square(col)) / w_sum)), 1e-6)
        coll_j[j] = abs(float(np.sum(w_row * col) / w_sum)) / g_rms_j

    YV_tr = [Y_tr[:, j, :] @ V_base for j in range(6)]
    delta_pi = np.zeros(n_params, dtype=np.float64)
    n_b = len(fit_joints)

    for _outer in range(6):
        # 1. Fixed s_vec & weights -> solve [V_base delta, joint biases b_j] jointly via WLS
        rows_A: list[np.ndarray] = []
        rows_y: list[np.ndarray] = []
        for idx_b, j in enumerate(fit_joints):
            w_eff = sw_row * jw[j]
            Aj = np.zeros((k_rows, r + n_b), dtype=np.float64)
            Aj[:, :r] = YV_tr[j] * (w_eff * float(s_vec[j]))[:, None]
            Aj[:, r + idx_b] = w_eff
            rows_A.append(Aj)
            rows_y.append((tm_tr[:, j] - float(s_vec[j]) * tg_tr[:, j]) * w_eff)
        if use_j6:
            w6 = sw_row * 0.5
            A6 = np.zeros((k_rows, r + n_b), dtype=np.float64)
            A6[:, :r] = YV_tr[5] * (w6 * float(s_vec[5]))[:, None]
            rows_A.append(A6)
            rows_y.append((tm_tr[:, 5] - float(s_vec[5]) * tg_tr[:, 5]) * w6)

        A = np.vstack(rows_A)
        y = np.concatenate(rows_y)
        reg_diag = np.empty(r + n_b, dtype=np.float64)
        reg_diag[:r] = float(reg_dp_scale) * w_sum
        for idx_b, j in enumerate(fit_joints):
            reg_diag[r + idx_b] = (0.50 if coll_j[j] > 0.85 else 0.04) * w_sum
        theta = np.linalg.lstsq(A.T @ A + np.diag(reg_diag), A.T @ y, rcond=None)[0]
        delta_pi = V_base @ theta[:r]
        for idx_b, j in enumerate(fit_joints):
            cap = float(HARD_MAX_GRAVITY_BIAS_NM[j])
            b_out[j] = float(np.clip(theta[r + idx_b], -cap, cap))

        # 2. Fixed delta_pi & b_out -> update per-motor Kt scales except anchored J2 (j=1)
        for j in fit_joints:
            if j == 1:
                s_vec[j] = 1.0
                continue
            g_eff_j = tg_tr[:, j] + Y_tr[:, j, :] @ delta_pi
            target_j = tm_tr[:, j] - b_out[j]
            reg_s_j = 0.35 * w_sum
            s_num = float(np.sum(w_row * g_eff_j * target_j)) + reg_s_j
            s_den = float(np.sum(w_row * g_eff_j * g_eff_j)) + reg_s_j
            s_lo, s_hi = (0.75, 1.18) if j == 4 else (0.75, 1.25)
            s_vec[j] = float(np.clip(s_num / max(s_den, 1e-9), s_lo, s_hi))

        # 3. Update inverse-variance weights across fitted axes
        inv_s: dict[int, float] = {}
        for j in fit_joints:
            res_j = tm_tr[:, j] - (float(s_vec[j]) * (tg_tr[:, j] + Y_tr[:, j, :] @ delta_pi) + b_out[j])
            sigma_j = max(0.05, float(np.sqrt(np.sum(w_row * np.square(res_j)) / w_sum)))
            inv_s[j] = 1.0 / sigma_j
        med_inv = max(float(np.median(list(inv_s.values()))), 1e-6)
        for j in fit_joints:
            jw[j] = float(np.clip(inv_s[j] / med_inv, 0.20, 2.0))

    s_out = np.array(
        [0.0, 1.0, float(s_vec[2]), float(s_vec[3]), float(s_vec[4]) if include_j5 else 0.0, 0.0],
        dtype=np.float64,
    )
    return delta_pi, s_out, b_out


def fit_gravity_and_friction(
    tau_model_g: np.ndarray,
    tau_meas: np.ndarray,
    dq_meas: np.ndarray,
    *,
    vel_eps: float = 0.03,
    ddq_meas: np.ndarray | None = None,
    max_accel_rad_s2: float = 0.60,
    robot_id: str = "b601_rs_primary",
    save_dir: str | Path | None = None,
    prev_gravity_scale: list[float] | None = None,
    write_snapshot: bool = True,
    defer_snapshot: bool = False,
    payload_regressors: np.ndarray | None = None,
    pose_ids: np.ndarray | None = None,
    static_regressors: np.ndarray | None = None,
    approach_signs: np.ndarray | None = None,
    q_meas: np.ndarray | None = None,
    static_delta_hash: str = "",
    nominal_static_params: np.ndarray | None = None,
    hover_eval_regressors: list[tuple[str, np.ndarray, np.ndarray]] | None = None,
    tau_act_meas: np.ndarray | None = None,
    tau_cmd_meas: np.ndarray | None = None,
    torque_source: str = "tau_act_nm",
    trim_probe_poses: list[dict[str, Any]] | None = None,
    gravity_jacobians: np.ndarray | None = None,
    arm6_static_regressors: np.ndarray | None = None,
    prefer_static_base_v2: bool = True,
    arm6_static_regressor_fn: Any = None,
    static_regressor_fn: Any = None,
    payload_regressor_fn: Any = None,
    gravity_fn: Any = None,
) -> DynamicsCalibResult:
    """Fit per-joint gravity scale, optional full-arm static base delta / link6 payload, bias, and friction.

    When ``pose_ids`` marks ``>= 8`` distinct steady-state poses (``pose_id >= 0``), runs a multi-stage
    decoupled solver:
      1. Bidirectional static averaging ``(tau+ + tau-)/2`` per pose to cancel stiction hysteresis.
      2. Legacy scale+bias CV vs CV-gated full-arm base gravity delta ``Y(q)@delta_pi + b`` (or link6 payload delta).
      3. Dynamic Coulomb + viscous friction fit on acceleration-filtered motion samples.
    """
    tg = np.asarray(tau_model_g, dtype=np.float64)
    tm = np.asarray(tau_meas, dtype=np.float64)
    dq = np.asarray(dq_meas, dtype=np.float64)
    if tg.shape != tm.shape or tg.shape != dq.shape or tg.ndim != 2 or tg.shape[1] != 6:
        raise ValueError("Inputs must have shape (N, 6)")

    ddq: np.ndarray | None = None
    if ddq_meas is not None:
        ddq = np.asarray(ddq_meas, dtype=np.float64)
        if ddq.shape != tg.shape:
            raise ValueError("ddq_meas must have shape (N, 6)")

    phi_all: np.ndarray | None = None
    if payload_regressors is not None:
        phi_all = np.asarray(payload_regressors, dtype=np.float64)
        if phi_all.shape != (tg.shape[0], 6, 4):
            raise ValueError("payload_regressors must have shape (N, 6, 4)")

    Y_all: np.ndarray | None = None
    if static_regressors is not None:
        Y_all = np.asarray(static_regressors, dtype=np.float64)
        if Y_all.ndim != 3 or Y_all.shape[0] != tg.shape[0] or Y_all.shape[1] != 6 or Y_all.shape[2] < 4:
            raise ValueError("static_regressors must have shape (N, 6, P)")

    Y6_all: np.ndarray | None = None
    if arm6_static_regressors is not None:
        Y6_all = np.asarray(arm6_static_regressors, dtype=np.float64)
        if Y6_all.shape != (tg.shape[0], 6, 24):
            raise ValueError("arm6_static_regressors must have shape (N, 6, 24)")

    signs_arr: np.ndarray | None = None
    if approach_signs is not None:
        signs_arr = np.asarray(approach_signs, dtype=np.int64).reshape(-1)
        if signs_arr.shape[0] != tg.shape[0]:
            raise ValueError("approach_signs length must match N")

    q_all: np.ndarray | None = None
    if q_meas is not None:
        q_all = np.asarray(q_meas, dtype=np.float64)
        if q_all.shape != tg.shape:
            raise ValueError("q_meas must have shape (N, 6)")

    ta_all: np.ndarray | None = None
    if tau_act_meas is not None:
        ta_all = np.asarray(tau_act_meas, dtype=np.float64)
        if ta_all.shape != tg.shape:
            raise ValueError("tau_act_meas must have shape (N, 6)")

    tc_all: np.ndarray | None = None
    if tau_cmd_meas is not None:
        tc_all = np.asarray(tau_cmd_meas, dtype=np.float64)
        if tc_all.shape != tg.shape:
            raise ValueError("tau_cmd_meas must have shape (N, 6)")

    prev_scale = (
        [float(prev_gravity_scale[j]) if len(prev_gravity_scale) > j else 0.0 for j in range(6)]
        if prev_gravity_scale is not None
        else [0.0, 0.90, 0.94, 0.87, 0.0, 0.0]
    )

    distinct_pids = (
        sorted({int(p) for p in np.asarray(pose_ids, dtype=np.int64).tolist() if int(p) >= 0})
        if pose_ids is not None
        else []
    )
    use_two_stage = len(distinct_pids) >= 8

    filtered_counts: list[int] = []
    residuals: list[np.ndarray] = []
    scales: list[float] = [0.0] * 6
    eff_scales: list[float] = [0.0] * 6
    biases: list[float] = [0.0] * 6
    fcs: list[float] = [0.0] * 6
    fvs: list[float] = [0.0] * 6
    payload_delta: list[float] = [0.0, 0.0, 0.0, 0.0]
    payload_accepted = False
    cv_before: float | None = None
    cv_after: float | None = None
    model_type = "legacy_scale"
    base_delta_accepted = False
    static_delta_out: list[float] | None = None
    static_delta_hash_out = ""
    cv_base: float | None = None
    per_joint_cv_legacy: list[float] | None = None
    per_joint_cv_base: list[float] | None = None
    per_joint_rmse_after: list[float] | None = None
    static_friction_est: list[float] | None = None
    per_pose_diag: list[dict[str, Any]] | None = None
    worst_pose_res: float | None = None
    worst_pose_info: dict[str, Any] | None = None
    cv_method = "5fold"
    tau_act_vs_cmd: list[dict[str, float]] | None = None
    trim_probe_count = 0
    trim_probe_rmse_nm: float | None = None
    trim_probe_worst_nm: float | None = None
    trim_probe_diag: list[dict[str, Any]] | None = None
    channel_align: list[dict[str, float]] | None = None
    zero_offset_diag_deg: list[float] | None = None
    static_base_accepted = False
    static_base_cols_out: list[int] | None = None
    static_base_params_out: list[float] | None = None
    static_base_offset_out: list[float] | None = None
    static_base_hash_out = ""
    static_base_rank = 0
    tukey_rejected_count = 0
    tukey_rejected_per_joint: list[int] | None = None
    static_npz_path_str = ""
    spans = [round(float(np.max(tg[:, j]) - np.min(tg[:, j])), 3) for j in range(6)]

    if use_two_stage and pose_ids is not None:
        pid_arr = np.asarray(pose_ids, dtype=np.int64).reshape(-1)
        tg_poses, tm_poses, phi_poses, Y_poses, Y6_poses, q_poses, ta_poses, tc_poses, jg_poses = [], [], [], [], [], [], [], [], []
        tau_plus_poses, tau_minus_poses, fc_static_poses, pid_kept = [], [], [], []
        jg_all = np.asarray(gravity_jacobians, dtype=np.float64) if gravity_jacobians is not None else None
        for pid in distinct_pids:
            p_mask = (pid_arr == pid) & np.all(np.isfinite(tg), axis=1) & np.all(np.isfinite(tm), axis=1)
            q_mask = p_mask & (np.max(np.abs(dq), axis=1) <= 0.18)
            if ddq is not None:
                q_mask = q_mask & np.all(np.isfinite(ddq), axis=1) & (np.max(np.abs(ddq), axis=1) <= 0.45)
            sel_mask = q_mask if int(np.sum(q_mask)) >= 2 else p_mask
            if not np.any(sel_mask):
                continue

            if signs_arr is not None:
                pos_mask = sel_mask & (signs_arr > 0)
                neg_mask = sel_mask & (signs_arr < 0)
                if int(np.sum(pos_mask)) < 2:
                    pos_mask = p_mask & (signs_arr > 0)
                if int(np.sum(neg_mask)) < 2:
                    neg_mask = p_mask & (signs_arr < 0)
                has_bidir = int(np.sum(pos_mask)) >= 2 and int(np.sum(neg_mask)) >= 2
            else:
                pos_mask = np.zeros_like(sel_mask, dtype=bool)
                neg_mask = np.zeros_like(sel_mask, dtype=bool)
                has_bidir = False

            if has_bidir:
                t_pos = np.median(tm[pos_mask], axis=0)
                t_neg = np.median(tm[neg_mask], axis=0)
                tm_med = 0.5 * (t_pos + t_neg)
                fc_st = 0.5 * np.abs(t_pos - t_neg)
                fc_static_poses.append(fc_st)
                tau_plus_poses.append(t_pos)
                tau_minus_poses.append(t_neg)
                q_med_cur: np.ndarray | None = None
                if q_all is not None:
                    q_med_cur = 0.5 * (np.median(q_all[pos_mask], axis=0) + np.median(q_all[neg_mask], axis=0))
                    q_poses.append(q_med_cur)
                if q_med_cur is not None and callable(gravity_fn):
                    tg_med = np.asarray(gravity_fn(q_med_cur), dtype=np.float64)
                else:
                    g_pos = np.median(tg[pos_mask], axis=0)
                    g_neg = np.median(tg[neg_mask], axis=0)
                    tg_med = 0.5 * (g_pos + g_neg)
                if phi_all is not None:
                    if q_med_cur is not None and callable(payload_regressor_fn):
                        phi_poses.append(np.asarray(payload_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        phi_poses.append(0.5 * (np.median(phi_all[pos_mask], axis=0) + np.median(phi_all[neg_mask], axis=0)))
                if Y_all is not None:
                    if q_med_cur is not None and callable(static_regressor_fn):
                        Y_poses.append(np.asarray(static_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        Y_poses.append(0.5 * (np.median(Y_all[pos_mask], axis=0) + np.median(Y_all[neg_mask], axis=0)))
                if Y6_all is not None:
                    if q_med_cur is not None and callable(arm6_static_regressor_fn):
                        Y6_poses.append(np.asarray(arm6_static_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        Y6_poses.append(0.5 * (np.median(Y6_all[pos_mask], axis=0) + np.median(Y6_all[neg_mask], axis=0)))
                if ta_all is not None:
                    ta_poses.append(0.5 * (np.median(ta_all[pos_mask], axis=0) + np.median(ta_all[neg_mask], axis=0)))
                if tc_all is not None:
                    tc_poses.append(0.5 * (np.median(tc_all[pos_mask], axis=0) + np.median(tc_all[neg_mask], axis=0)))
            else:
                tm_med = np.median(tm[sel_mask], axis=0)
                t_pos_only = np.median(tm[pos_mask], axis=0) if int(np.sum(pos_mask)) >= 1 else None
                t_neg_only = np.median(tm[neg_mask], axis=0) if int(np.sum(neg_mask)) >= 1 else None
                tau_plus_poses.append(t_pos_only)
                tau_minus_poses.append(t_neg_only)
                q_med_cur = None
                if q_all is not None:
                    q_med_cur = np.median(q_all[sel_mask], axis=0)
                    q_poses.append(q_med_cur)
                if q_med_cur is not None and callable(gravity_fn):
                    tg_med = np.asarray(gravity_fn(q_med_cur), dtype=np.float64)
                else:
                    tg_med = np.median(tg[sel_mask], axis=0)
                if phi_all is not None:
                    if q_med_cur is not None and callable(payload_regressor_fn):
                        phi_poses.append(np.asarray(payload_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        phi_poses.append(np.median(phi_all[sel_mask], axis=0))
                if Y_all is not None:
                    if q_med_cur is not None and callable(static_regressor_fn):
                        Y_poses.append(np.asarray(static_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        Y_poses.append(np.median(Y_all[sel_mask], axis=0))
                if Y6_all is not None:
                    if q_med_cur is not None and callable(arm6_static_regressor_fn):
                        Y6_poses.append(np.asarray(arm6_static_regressor_fn(q_med_cur), dtype=np.float64))
                    else:
                        Y6_poses.append(np.median(Y6_all[sel_mask], axis=0))
                if ta_all is not None:
                    ta_poses.append(np.median(ta_all[sel_mask], axis=0))
                if tc_all is not None:
                    tc_poses.append(np.median(tc_all[sel_mask], axis=0))

            if jg_all is not None and jg_all.shape == (len(distinct_pids), 6, 6) and pid < len(jg_all):
                jg_poses.append(jg_all[pid])

            pid_kept.append(pid)
            tg_poses.append(tg_med)
            tm_poses.append(tm_med)

        tg_s1 = np.asarray(tg_poses, dtype=np.float64)
        tm_s1 = np.asarray(tm_poses, dtype=np.float64)
        phi_s1 = np.asarray(phi_poses, dtype=np.float64) if (phi_all is not None and phi_poses) else None
        Y_s1 = np.asarray(Y_poses, dtype=np.float64) if (Y_all is not None and Y_poses) else None
        Y6_s1 = np.asarray(Y6_poses, dtype=np.float64) if (Y6_all is not None and Y6_poses) else None
        q_s1 = np.asarray(q_poses, dtype=np.float64) if q_poses else None

        # tau_act vs tau_cmd telemetry diagnostic
        cmd_for_diag = np.asarray(tc_poses, dtype=np.float64) if (tc_poses and len(tc_poses) == len(tm_s1)) else (tm_s1 if ta_all is not None else None)
        act_for_diag = np.asarray(ta_poses, dtype=np.float64) if (ta_poses and len(ta_poses) == len(tm_s1)) else (tm_s1 if tc_all is not None else None)
        if cmd_for_diag is not None and act_for_diag is not None and len(tm_s1) >= 3:
            tau_act_vs_cmd = []
            for j in range(6):
                cmd_j = cmd_for_diag[:, j]
                act_j = act_for_diag[:, j]
                if float(np.std(cmd_j)) > 0.05:
                    X_ac = np.column_stack([cmd_j, np.ones(len(cmd_j), dtype=np.float64)])
                    th_ac = np.linalg.lstsq(X_ac, act_j, rcond=None)[0]
                    gain_ac = float(th_ac[0])
                    off_ac = float(th_ac[1])
                else:
                    gain_ac = 1.0
                    off_ac = float(np.median(act_j - cmd_j))
                fit_rmse_ac = float(np.sqrt(np.mean(np.square(act_j - (gain_ac * cmd_j + off_ac)))))
                max_diff_ac = float(np.max(np.abs(act_j - cmd_j)))
                tau_act_vs_cmd.append(
                    {
                        "joint": f"J{j + 1}",
                        "gain": round(gain_ac, 4),
                        "offset_nm": round(off_ac, 4),
                        "rmse_nm": round(fit_rmse_ac, 4),
                        "max_abs_diff_nm": round(max_diff_ac, 4),
                    }
                )
        if fc_static_poses:
            static_friction_est = [round(float(v), 4) for v in np.median(np.asarray(fc_static_poses, dtype=np.float64), axis=0)]

        # Stage 2 ground-truth tau_ff probe integration:
        # 1) Regularized affine channel alignment (tau_ff_true ~= a_j * tm_s1 + c_j) on J2..J5
        # 2) Deduplicate overlapping Stage 1 poses (< 0.025 rad) & weight Stage 2 probes at 3.0x
        valid_probes = [
            p
            for p in (trim_probe_poses or [])
            if isinstance(p, dict) and p.get("q_rad") is not None and p.get("tau_ff_true_nm") is not None and p.get("g_model_nm") is not None
        ]
        trim_probe_count = len(trim_probe_poses or [])
        tg_s, tm_s, phi_s, Y_s, Y6_s = tg_s1, tm_s1, phi_s1, Y_s1, Y6_s1
        w_s = np.ones(len(tg_s1), dtype=np.float64)
        is_probe_row = np.zeros(len(tg_s1), dtype=bool)
        kept_s1_indices = np.arange(len(tg_s1), dtype=int)
        s1_align_gain = np.ones(6, dtype=np.float64)
        s1_align_off = np.zeros(6, dtype=np.float64)

        p_q = np.asarray([p["q_rad"] for p in valid_probes], dtype=np.float64) if valid_probes else np.zeros((0, 6))
        p_tg = np.asarray([p["g_model_nm"] for p in valid_probes], dtype=np.float64) if valid_probes else np.zeros((0, 6))
        p_tm = np.asarray([p["tau_ff_true_nm"] for p in valid_probes], dtype=np.float64) if valid_probes else np.zeros((0, 6))
        p_Y = (
            np.asarray([p["static_regressor"] for p in valid_probes], dtype=np.float64)
            if (valid_probes and Y_s1 is not None and all(p.get("static_regressor") is not None for p in valid_probes))
            else None
        )
        p_Y6 = (
            np.asarray([p["arm6_static_regressor"] for p in valid_probes], dtype=np.float64)
            if (valid_probes and Y6_s1 is not None and all(p.get("arm6_static_regressor") is not None for p in valid_probes))
            else None
        )
        p_phi = (
            np.asarray([p["payload_regressor"] for p in valid_probes], dtype=np.float64)
            if (valid_probes and phi_s1 is not None and all(p.get("payload_regressor") is not None for p in valid_probes))
            else None
        )

        if len(valid_probes) >= 3:
            # Build paired Stage-1-channel torque for each probe (prefer simultaneous tau_act_med_nm, fallback closest Stage 1 pose)
            pair_tm1: list[np.ndarray] = []
            pair_tm2: list[np.ndarray] = []
            for i_p, pr in enumerate(valid_probes):
                s1_src = pr.get("tau_act_med_nm")
                if s1_src is not None and len(s1_src) >= 6:
                    pair_tm1.append(np.asarray(s1_src[:6], dtype=np.float64))
                    pair_tm2.append(p_tm[i_p])
                elif q_s1 is not None and len(q_s1) > 0:
                    dists = np.max(np.abs(q_s1 - p_q[i_p]), axis=1)
                    b_i = int(np.argmin(dists))
                    if float(dists[b_i]) <= 0.04:
                        pair_tm1.append(tm_s1[b_i])
                        pair_tm2.append(p_tm[i_p])

            if len(pair_tm1) >= 3:
                pa1 = np.asarray(pair_tm1, dtype=np.float64)
                pa2 = np.asarray(pair_tm2, dtype=np.float64)
                channel_align = []
                for j in range(6):
                    if j in (1, 2, 3, 4):
                        x_j = pa1[:, j]
                        diff_j = pa2[:, j] - x_j
                        if float(np.std(x_j)) > 0.35:
                            X_al = np.column_stack([x_j, np.ones(len(x_j), dtype=np.float64)])
                            reg_al = np.diag([2.0, 0.35])
                            th_al = np.linalg.lstsq(X_al.T @ X_al + reg_al, X_al.T @ diff_j, rcond=None)[0]
                            a_j = float(np.clip(1.0 + th_al[0], 0.82, 1.18))
                            c_j = float(np.clip(th_al[1], -0.45, 0.45))
                        else:
                            a_j = 1.0
                            c_j = float(np.clip(float(np.sum(diff_j)) / (len(diff_j) + 0.35), -0.45, 0.45))
                        s1_align_gain[j] = a_j
                        s1_align_off[j] = c_j
                    rmse_al = float(np.sqrt(np.mean(np.square((s1_align_gain[j] * pa1[:, j] + s1_align_off[j]) - pa2[:, j]))))
                    channel_align.append(
                        {
                            "joint": f"J{j + 1}",
                            "gain": round(float(s1_align_gain[j]), 4),
                            "offset_nm": round(float(s1_align_off[j]), 4),
                            "rmse_nm": round(rmse_al, 4),
                        }
                    )

            tm_s1_aligned = tm_s1 * s1_align_gain + s1_align_off
            if q_s1 is not None and len(q_s1) == len(tg_s1):
                keep_s1 = np.array(
                    [float(np.min(np.max(np.abs(p_q - q_s1[i]), axis=1))) > 0.025 for i in range(len(q_s1))],
                    dtype=bool,
                )
            else:
                keep_s1 = np.ones(len(tg_s1), dtype=bool)
            if int(np.sum(keep_s1)) < 4:
                keep_s1[:] = True
            kept_s1_indices = np.flatnonzero(keep_s1)

            tg_s = np.vstack([tg_s1[keep_s1], p_tg])
            tm_s = np.vstack([tm_s1_aligned[keep_s1], p_tm])
            w_s = np.concatenate([np.ones(int(np.sum(keep_s1)), dtype=np.float64), np.full(len(p_tg), 5.0, dtype=np.float64)])
            is_probe_row = np.concatenate([np.zeros(int(np.sum(keep_s1)), dtype=bool), np.ones(len(p_tg), dtype=bool)])
            if phi_s1 is not None and p_phi is not None:
                phi_s = np.concatenate([phi_s1[keep_s1], p_phi], axis=0)
            else:
                phi_s = None
            if Y_s1 is not None and p_Y is not None:
                Y_s = np.concatenate([Y_s1[keep_s1], p_Y], axis=0)
            else:
                Y_s = None
            if Y6_s1 is not None and p_Y6 is not None:
                Y6_s = np.concatenate([Y6_s1[keep_s1], p_Y6], axis=0)
            elif Y6_s1 is not None:
                Y6_s = Y6_s1[keep_s1]
            else:
                Y6_s = None

        g5_rms = float(np.sqrt(np.mean(np.square(tg_s[:, 4]))))
        g5_std = float(np.std(tg_s[:, 4]))
        unlock_j5 = bool(g5_rms >= 0.20 and g5_std >= 0.15)
        eval_joints = slice(1, 5) if unlock_j5 else slice(1, 4)
        n_eval_j = 4 if unlock_j5 else 3

        # Stage 2a: baseline legacy scale+bias fit & CV (LOO when k <= 24, 5-fold otherwise)
        s_base = np.zeros(6, dtype=np.float64)
        se_base = np.zeros(6, dtype=np.float64)
        b_base = np.zeros(6, dtype=np.float64)
        for j in range(6):
            sj, sej, bj = _fit_single_joint_static(
                tg_s[:, j], tm_s[:, j], prev_scale[j], j, unlock_j5=unlock_j5, weights=w_s
            )
            s_base[j], se_base[j], b_base[j] = sj, sej, bj

        k_cnt = len(tg_s)
        cv_method = "loo" if k_cnt <= 24 else "5fold"
        n_folds = k_cnt if k_cnt <= 24 else min(5, k_cnt)
        fold_ids = np.arange(k_cnt) % max(1, n_folds)
        err_cv_mat_leg: list[np.ndarray] = []
        probe_err_cv_leg: list[np.ndarray] = []
        for f in range(n_folds):
            tr, va = fold_ids != f, fold_ids == f
            if int(np.sum(tr)) < 4 or not np.any(va):
                continue
            sf = np.zeros(6, dtype=np.float64)
            bf = np.zeros(6, dtype=np.float64)
            for j in range(1, 5):
                sf[j], _, bf[j] = _fit_single_joint_static(
                    tg_s[tr, j], tm_s[tr, j], prev_scale[j], j, unlock_j5=unlock_j5, weights=w_s[tr]
                )
            pred_va = tg_s[va, eval_joints] * sf[eval_joints] + bf[eval_joints]
            diff_va = tm_s[va, eval_joints] - pred_va
            err_cv_mat_leg.append(diff_va)
            va_probe = va & is_probe_row
            if np.any(va_probe):
                p_va = tg_s[va_probe, eval_joints] * sf[eval_joints] + bf[eval_joints]
                probe_err_cv_leg.append(tm_s[va_probe, eval_joints] - p_va)
        pj_leg: list[float] = [0.0] * 6
        if err_cv_mat_leg:
            leg_cat = np.vstack(err_cv_mat_leg)
            cv_before = round(float(np.sqrt(np.mean(np.square(leg_cat)))), 5)
            for idx_e in range(n_eval_j):
                pj_leg[1 + idx_e] = round(float(np.sqrt(np.mean(np.square(leg_cat[:, idx_e])))), 5)
            per_joint_cv_legacy = pj_leg

        # Stage 2b: CV-gated full-arm base gravity delta when static_regressors are provided
        s_use, se_use, b_use = s_base, se_base, b_base
        p_use = np.zeros(4, dtype=np.float64)
        delta_pi_use = np.zeros(Y_s.shape[2], dtype=np.float64) if Y_s is not None else np.zeros(0, dtype=np.float64)

        if Y_s is not None and k_cnt >= 8 and n_folds >= 3:
            tau_cap_arr = np.asarray(HARD_MAX_STATIC_DELTA_TAU_NM, dtype=np.float64)
            best_reg = 0.03
            best_cv_b = float("inf")
            best_cat_b: np.ndarray | None = None
            best_probe_cat_b: list[np.ndarray] = []
            for cand_reg in (0.01, 0.04, 0.15):
                err_cv_mat_b: list[np.ndarray] = []
                probe_err_cv_b: list[np.ndarray] = []
                for f in range(n_folds):
                    tr, va = fold_ids != f, fold_ids == f
                    if int(np.sum(tr)) < 6 or not np.any(va):
                        continue
                    dp_f, s_f, b_f = _fit_base_delta(
                        tg_s[tr], tm_s[tr], Y_s[tr], include_j5=unlock_j5, weights=w_s[tr], reg_dp_scale=cand_reg
                    )
                    tau_sd_va = np.clip(np.einsum("nij,j->ni", Y_s[va], dp_f), -tau_cap_arr, tau_cap_arr)
                    tau_sd_va[:, 0] = 0.0
                    pred_va_b = (tg_s[va, eval_joints] + tau_sd_va[:, eval_joints]) * s_f[eval_joints] + b_f[eval_joints]
                    err_cv_mat_b.append(tm_s[va, eval_joints] - pred_va_b)
                    va_probe = va & is_probe_row
                    if np.any(va_probe):
                        tsd_vp = np.clip(np.einsum("nij,j->ni", Y_s[va_probe], dp_f), -tau_cap_arr, tau_cap_arr)
                        tsd_vp[:, 0] = 0.0
                        pred_vp = (tg_s[va_probe, eval_joints] + tsd_vp[:, eval_joints]) * s_f[eval_joints] + b_f[eval_joints]
                        probe_err_cv_b.append(tm_s[va_probe, eval_joints] - pred_vp)
                if err_cv_mat_b:
                    cat_b = np.vstack(err_cv_mat_b)
                    rmse_cand = float(np.sqrt(np.mean(np.square(cat_b))))
                    if rmse_cand < best_cv_b:
                        best_cv_b = rmse_cand
                        best_reg = cand_reg
                        best_cat_b = cat_b
                        best_probe_cat_b = probe_err_cv_b

            if best_cat_b is not None and cv_before is not None:
                cv_base = round(best_cv_b, 5)
                pj_base = [0.0] * 6
                for idx_e in range(n_eval_j):
                    pj_base[1 + idx_e] = round(float(np.sqrt(np.mean(np.square(best_cat_b[:, idx_e])))), 5)
                per_joint_cv_base = pj_base

                dp_full, s_full, b_full = _fit_base_delta(
                    tg_s, tm_s, Y_s, include_j5=unlock_j5, weights=w_s, reg_dp_scale=best_reg
                )
                eval_joint_indices = (1, 2, 3, 4) if unlock_j5 else (1, 2, 3)
                denoms = [max(pj_leg[j], 0.05) for j in eval_joint_indices]
                norm_leg = math.sqrt(sum((pj_leg[j] / d) ** 2 for j, d in zip(eval_joint_indices, denoms)) / len(eval_joint_indices))
                norm_base = math.sqrt(sum((pj_base[j] / d) ** 2 for j, d in zip(eval_joint_indices, denoms)) / len(eval_joint_indices))
                no_joint_regress = all(pj_base[j] <= max(pj_leg[j] * 1.15, pj_leg[j] + 0.025) for j in eval_joint_indices)
                max_joint_imp = max(pj_leg[j] - pj_base[j] for j in eval_joint_indices)
                raw_cv_ok = bool(cv_base <= cv_before * 0.90 and (cv_before - cv_base) >= 0.008)
                norm_cv_ok = bool(norm_base <= norm_leg * 0.96 and max_joint_imp >= 0.015)
                j2_cv_ok = bool(pj_base[1] <= pj_leg[1] * 0.88 and (pj_leg[1] - pj_base[1]) >= 0.015)
                probe_cv_ok = True
                if probe_err_cv_leg and best_probe_cat_b:
                    p_leg_rmse = float(np.sqrt(np.mean(np.square(np.vstack(probe_err_cv_leg)))))
                    p_base_rmse = float(np.sqrt(np.mean(np.square(np.vstack(best_probe_cat_b)))))
                    probe_cv_ok = bool(p_base_rmse <= max(p_leg_rmse * 1.05, p_leg_rmse + 0.015))
                cv_ok = bool(no_joint_regress and probe_cv_ok and (raw_cv_ok or norm_cv_ok or j2_cv_ok))

                param_ok = bool(np.all(np.isfinite(dp_full)) and float(np.max(np.abs(dp_full))) <= HARD_MAX_STATIC_DELTA_PARAM)
                dm_total = abs(float(np.sum(dp_full[0::4])))
                if nominal_static_params is not None and nominal_static_params.size == dp_full.size:
                    total_nom_m = max(1.0, float(np.sum(nominal_static_params[0::4])))
                    mass_ok = dm_total <= 0.40 * total_nom_m
                else:
                    mass_ok = dm_total <= 1.8

                tau_poses_chk = np.einsum("nij,j->ni", Y_s, dp_full)
                env_ok = bool(np.all(np.abs(tau_poses_chk[:, 1:6]) <= tau_cap_arr[1:6] + 1e-6))
                if env_ok and hover_eval_regressors:
                    for _, _, Y_h in hover_eval_regressors:
                        Y_ha = np.asarray(Y_h, dtype=np.float64)
                        if Y_ha.shape == (6, dp_full.size):
                            tau_h = Y_ha @ dp_full
                            if not np.all(np.abs(tau_h[1:6]) <= tau_cap_arr[1:6] + 1e-6):
                                env_ok = False
                                break

                if cv_ok and param_ok and mass_ok and env_ok:
                    base_delta_accepted = True
                    model_type = "base_delta_v1"
                    delta_pi_use = dp_full
                    static_delta_out = [round(float(x), 6) for x in dp_full]
                    static_delta_hash_out = str(static_delta_hash or "")
                    s_use = s_full.copy()
                    if not unlock_j5:
                        s_use[4] = float(prev_scale[4])
                    se_use = s_use.copy()
                    b_use = b_full.copy()
                    cv_after = cv_base

        if (not base_delta_accepted) and (phi_s is not None) and k_cnt >= 8:
            phi_stack = np.vstack([phi_s[idx, 1:, :] for idx in range(k_cnt)])
            sv = np.linalg.svd(phi_stack, compute_uv=False)
            phi_cond = float(sv[0] / sv[-1]) if (sv.size and sv[-1] > 1e-8) else 999.0
            if phi_cond < 25.0 and n_folds >= 3:
                err_cv_p: list[np.ndarray] = []
                for f in range(n_folds):
                    tr, va = fold_ids != f, fold_ids == f
                    if int(np.sum(tr)) < 4 or not np.any(va):
                        continue
                    sp, _, bp, pp = _solve_joint_static_with_payload(
                        tg_s[tr], tm_s[tr], phi_s[tr], prev_scale, unlock_j5=unlock_j5
                    )
                    tau_p_va = np.einsum("nij,j->ni", phi_s[va], pp)
                    pred_va_p = tg_s[va, eval_joints] * sp[eval_joints] + bp[eval_joints] + tau_p_va[:, eval_joints]
                    err_cv_p.append((tm_s[va, eval_joints] - pred_va_p).ravel())
                if err_cv_p and cv_before is not None:
                    cv_after = round(float(np.sqrt(np.mean(np.square(np.concatenate(err_cv_p))))), 5)
                    sp_full, sep_full, bp_full, pp_full = _solve_joint_static_with_payload(
                        tg_s, tm_s, phi_s, prev_scale, unlock_j5=unlock_j5
                    )
                    significant_delta = abs(float(pp_full[0])) >= 0.015 or float(np.max(np.abs(pp_full[1:4]))) >= 0.0015
                    if significant_delta and (cv_before - cv_after >= 0.008):
                        s_use, se_use, b_use, p_use = sp_full, sep_full, bp_full, pp_full
                        payload_accepted = True

        # Stage 2c: Stage-1 canonical 6-DOF CPQR + row-normalized Tukey robust_wls (static_base_v2)
        static_base_res: dict[str, Any] | None = None
        if prefer_static_base_v2 and Y6_s is not None and k_cnt >= 10 and n_folds >= 3:
            from .two_stage_sysid import cpqr_select_base_columns, solve_static_robust_wls

            idx_g, rank_g, _ = cpqr_select_base_columns(Y6_s[:, 1:6, :].reshape(-1, 24))
            static_base_rank = int(rank_g)
            if rank_g >= 8:
                Y6_sub = Y6_s[:, :, idx_g]
                err_cv_sb: list[np.ndarray] = []
                probe_err_cv_sb: list[np.ndarray] = []
                for f in range(n_folds):
                    tr, va = fold_ids != f, fold_ids == f
                    if int(np.sum(tr)) < max(8, rank_g // 2 + 2) or not np.any(va):
                        continue
                    sol_f = solve_static_robust_wls(
                        Y6_sub[tr],
                        tm_s[tr],
                        use_offset=True,
                        sample_weights=w_s[tr],
                        row_scale_ref_tau=tm_s,
                    )
                    pred_va_sb = (Y6_sub[va].reshape(-1, len(idx_g)) @ sol_f["pi_g"]).reshape(-1, 6) + sol_f["offset"][None, :]
                    err_cv_sb.append(tm_s[va, eval_joints] - pred_va_sb[:, eval_joints])
                    va_probe = va & is_probe_row
                    if np.any(va_probe):
                        p_va_sb = (Y6_sub[va_probe].reshape(-1, len(idx_g)) @ sol_f["pi_g"]).reshape(-1, 6) + sol_f["offset"][None, :]
                        probe_err_cv_sb.append(tm_s[va_probe, eval_joints] - p_va_sb[:, eval_joints])

                if err_cv_sb:
                    cat_sb = np.vstack(err_cv_sb)
                    cv_sb = round(float(np.sqrt(np.mean(np.square(cat_sb)))), 5)
                    sol_full = solve_static_robust_wls(
                        Y6_sub,
                        tm_s,
                        use_offset=True,
                        sample_weights=w_s,
                        row_scale_ref_tau=tm_s,
                    )
                    pi_sb = sol_full["pi_g"]
                    off_sb = sol_full["offset"]
                    param_ok_sb = bool(
                        np.all(np.isfinite(pi_sb))
                        and float(np.max(np.abs(pi_sb))) <= float(HARD_MAX_STATIC_BASE_PARAM)
                    )
                    ref_cv = min([x for x in (cv_before, cv_base) if x is not None] or [999.0])
                    sb_cv_ok = bool(cv_sb <= max(ref_cv * 1.03, ref_cv + 0.015))
                    if probe_err_cv_leg and probe_err_cv_sb:
                        p_leg_rmse = float(np.sqrt(np.mean(np.square(np.vstack(probe_err_cv_leg)))))
                        p_sb_rmse = float(np.sqrt(np.mean(np.square(np.vstack(probe_err_cv_sb)))))
                        sb_cv_ok = bool(p_sb_rmse <= max(p_leg_rmse * 1.05, p_leg_rmse + 0.015))

                    if param_ok_sb and sb_cv_ok:
                        static_base_accepted = True
                        static_base_res = {
                            "idx_g": idx_g,
                            "pi_g": pi_sb,
                            "offset": off_sb,
                            "rmse": float(sol_full["rmse"]),
                            "rmse_per_joint": sol_full["rmse_per_joint"],
                            "f_c_static": np.asarray(static_friction_est or [0.0] * 6, dtype=np.float64),
                        }
                        model_type = "static_base_v2"
                        base_delta_accepted = False
                        static_delta_out = None
                        payload_accepted = False
                        static_base_cols_out = [int(x) for x in idx_g.tolist()]
                        static_base_params_out = [round(float(x), 6) for x in pi_sb.tolist()]
                        static_base_offset_out = [
                            0.0 if j == 0 else round(float(np.clip(off_sb[j], -HARD_MAX_GRAVITY_BIAS_NM[j], HARD_MAX_GRAVITY_BIAS_NM[j])), 4)
                            for j in range(6)
                        ]
                        static_base_hash_out = str(static_delta_hash or "")
                        tukey_rejected_count = int(sol_full["n_rejected"])
                        tukey_rejected_per_joint = list(sol_full["n_rejected_per_joint"])
                        cv_base = cv_sb
                        cv_after = cv_sb
                        pj_sb = [0.0] * 6
                        for idx_e in range(n_eval_j):
                            pj_sb[1 + idx_e] = round(float(np.sqrt(np.mean(np.square(cat_sb[:, idx_e])))), 5)
                        per_joint_cv_base = pj_sb
                        s_use = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
                        se_use = s_use.copy()
                        b_use = np.asarray(static_base_offset_out, dtype=np.float64)

        # Stage 3: Decoupled bidirectional friction fitting on accel-filtered samples
        tau_delta_all = (
            np.einsum("nij,j->ni", phi_all, p_use)
            if (payload_accepted and phi_all is not None)
            else np.zeros_like(tg)
        )
        if static_base_accepted and Y6_all is not None and static_base_cols_out and static_base_params_out:
            cols_arr = np.asarray(static_base_cols_out, dtype=int)
            par_arr = np.asarray(static_base_params_out, dtype=np.float64)
            grav_base_all = (Y6_all[:, :, cols_arr].reshape(-1, len(cols_arr)) @ par_arr).reshape(-1, 6)
            grav_base_all[:, 0] = 0.0
            tg_for_fric = grav_base_all
            tau_static_all = np.zeros_like(tg)
        elif base_delta_accepted and Y_all is not None:
            tau_cap_arr = np.asarray(HARD_MAX_STATIC_DELTA_TAU_NM, dtype=np.float64)
            tau_static_all = np.clip(np.einsum("nij,j->ni", Y_all, delta_pi_use), -tau_cap_arr, tau_cap_arr)
            tau_static_all[:, 0] = 0.0
            tg_for_fric = tg
        else:
            tau_static_all = np.zeros_like(tg)
            tg_for_fric = tg

        for j in range(6):
            if ddq is not None:
                mask = (
                    np.isfinite(tg_for_fric[:, j])
                    & np.isfinite(tm[:, j])
                    & np.isfinite(dq[:, j])
                    & np.isfinite(ddq[:, j])
                    & (np.abs(ddq[:, j]) <= float(max_accel_rad_s2))
                )
                if int(np.sum(mask)) >= 16:
                    tg_j, tm_j, dq_j = tg_for_fric[mask, j], tm[mask, j], dq[mask, j]
                    td_j = tau_delta_all[mask, j]
                    ts_j = tau_static_all[mask, j]
                else:
                    tg_j, tm_j, dq_j = tg_for_fric[:, j], tm[:, j], dq[:, j]
                    td_j = tau_delta_all[:, j]
                    ts_j = tau_static_all[:, j]
            else:
                tg_j, tm_j, dq_j = tg_for_fric[:, j], tm[:, j], dq[:, j]
                td_j = tau_delta_all[:, j]
                ts_j = tau_static_all[:, j]

            # Channel-align Stage 1 dynamic torque into tau_ff frame when Stage 2 alignment is present
            tm_j_aligned = tm_j * float(s1_align_gain[j]) + float(s1_align_off[j])
            filtered_counts.append(len(tg_j))
            tanh_col = np.tanh(dq_j / vel_eps)
            if j == 0 or (j >= 5) or (j == 4 and not unlock_j5 and not static_base_accepted):
                X_red = np.column_stack([np.ones(len(tg_j)), tanh_col, dq_j])
                y_red = tm_j_aligned - (float(s_use[j]) * (tg_j + ts_j) + td_j)
                theta_red, _, _, _ = np.linalg.lstsq(X_red, y_red, rcond=None)
                b_fin_j = float(np.clip(theta_red[0], -1.5, 1.5)) if j != 0 else float(b_use[j])
                fc_j = float(np.clip(theta_red[1], 0.0, 2.5))
                fv_j = float(np.clip(theta_red[2], 0.0, 2.0))
                if not static_base_accepted:
                    b_use[j] = b_fin_j
                grav_pred_j = float(s_use[j]) * (tg_j + ts_j) + td_j + (float(b_use[j]) if static_base_accepted else b_fin_j)
            else:
                grav_pred_j = float(s_use[j]) * (tg_j + ts_j) + td_j + float(b_use[j])
                fc_j, fv_j = _fit_nonneg_friction(tanh_col, dq_j, tm_j_aligned - grav_pred_j)

            pred_j = grav_pred_j + fc_j * tanh_col + fv_j * dq_j
            residuals.append(tm_j_aligned - pred_j)
            scales[j] = round(float(s_use[j]), 4)
            eff_scales[j] = round(float(se_use[j]), 4)
            biases[j] = round(float(b_use[j]), 4)
            fcs[j] = round(float(fc_j), 4)
            fvs[j] = round(float(fv_j), 4)

        payload_delta = [round(float(x), 5) for x in p_use]

        # Build per-pose static diagnostics (Stage 1 + Stage 2 probe evaluation) against finally applied law
        bias_dz = 0.025 if len(valid_probes) >= 3 else 0.06
        if static_base_accepted and static_base_offset_out is not None:
            active_bias_arr = np.asarray(static_base_offset_out, dtype=np.float64)
        else:
            active_bias_arr = np.array(
                [
                    0.0
                    if (j == 0 or j >= 5 or (j == 4 and not unlock_j5) or abs(biases[j]) < (0.025 if j == 4 else bias_dz))
                    else float(np.clip(biases[j], -HARD_MAX_GRAVITY_BIAS_NM[j], HARD_MAX_GRAVITY_BIAS_NM[j]))
                    for j in range(6)
                ],
                dtype=np.float64,
            )
        per_pose_diag = []
        static_res_mat = np.zeros((k_cnt, 6), dtype=np.float64)
        tau_cap_arr = np.asarray(HARD_MAX_STATIC_DELTA_TAU_NM, dtype=np.float64)
        best_worst_abs = -1.0
        for i in range(k_cnt):
            if static_base_accepted and Y6_s is not None and static_base_cols_out and static_base_params_out:
                cols_arr = np.asarray(static_base_cols_out, dtype=int)
                par_arr = np.asarray(static_base_params_out, dtype=np.float64)
                pred_i = (Y6_s[i][:, cols_arr] @ par_arr) + active_bias_arr
            else:
                tsd_i = (
                    np.clip(Y_s[i] @ delta_pi_use, -tau_cap_arr, tau_cap_arr)
                    if (base_delta_accepted and Y_s is not None)
                    else np.zeros(6, dtype=np.float64)
                )
                tsd_i[0] = 0.0
                pred_i = (tg_s[i] + tsd_i) * np.asarray(scales, dtype=np.float64) + active_bias_arr
                if payload_accepted and phi_s is not None:
                    pred_i = pred_i + phi_s[i] @ np.asarray(payload_delta, dtype=np.float64)
            pred_i[0] = 0.0
            res_i = pred_i - tm_s[i]
            static_res_mat[i] = res_i
            if (not bool(is_probe_row[i])) and i < len(kept_s1_indices):
                src_idx = int(kept_s1_indices[i])
                row_entry: dict[str, Any] = {
                    "pose_id": int(pid_kept[src_idx]),
                    "q_rad": [round(float(v), 4) for v in q_poses[src_idx]] if src_idx < len(q_poses) else None,
                    "tau_plus_nm": [round(float(v), 4) for v in tau_plus_poses[src_idx]] if tau_plus_poses[src_idx] is not None else None,
                    "tau_minus_nm": [round(float(v), 4) for v in tau_minus_poses[src_idx]] if tau_minus_poses[src_idx] is not None else None,
                    "tau_static_nm": [round(float(v), 4) for v in tm_s[i]],
                    "g_model_before_nm": [round(float(v), 4) for v in tg_s[i]],
                    "pred_after_nm": [round(float(v), 4) for v in pred_i],
                    "residual_after_nm": [round(float(v), 4) for v in res_i],
                }
                if tau_plus_poses[src_idx] is not None and tau_minus_poses[src_idx] is not None:
                    row_entry["static_friction_est_nm"] = [
                        round(float(0.5 * abs(tau_plus_poses[src_idx][j] - tau_minus_poses[src_idx][j])), 4) for j in range(6)
                    ]
                per_pose_diag.append(row_entry)
            w_idx = 1 + int(np.argmax(np.abs(res_i[1:5])))
            w_abs = abs(float(res_i[w_idx]))
            if w_abs > best_worst_abs:
                best_worst_abs = w_abs
                worst_pose_res = round(float(w_abs), 4)
                src_w = int(kept_s1_indices[i]) if (not bool(is_probe_row[i]) and i < len(kept_s1_indices)) else -1
                worst_pose_info = {
                    "pose_id": int(pid_kept[src_w]) if (src_w >= 0 and src_w < len(pid_kept)) else int(i),
                    "joint": f"J{w_idx + 1}",
                    "residual_nm": round(float(res_i[w_idx]), 4),
                    "abs_residual_nm": round(float(w_abs), 4),
                    "q_rad": (
                        [round(float(v), 4) for v in q_poses[src_w]]
                        if (src_w >= 0 and src_w < len(q_poses))
                        else (
                            [round(float(v), 4) for v in valid_probes[int(i - np.sum(~is_probe_row))]["q_rad"]]
                            if bool(is_probe_row[i]) and int(i - np.sum(~is_probe_row)) < len(valid_probes)
                            else None
                        )
                    ),
                }
        per_joint_rmse_after = [round(float(np.sqrt(np.mean(np.square(static_res_mat[:, j])))), 5) for j in range(6)]

        # Stage 2 probe evaluation metrics against applied law
        if valid_probes:
            probe_errs_list: list[np.ndarray] = []
            trim_probe_diag = []
            best_pw = -1.0
            for idx_p, pr in enumerate(valid_probes):
                tp_g = np.asarray(pr["g_model_nm"], dtype=np.float64)
                tp_true = np.asarray(pr["tau_ff_true_nm"], dtype=np.float64)
                tp_Y = np.asarray(pr["static_regressor"], dtype=np.float64) if pr.get("static_regressor") is not None else None
                tp_Y6 = np.asarray(pr["arm6_static_regressor"], dtype=np.float64) if pr.get("arm6_static_regressor") is not None else None
                tp_phi = np.asarray(pr["payload_regressor"], dtype=np.float64) if pr.get("payload_regressor") is not None else None
                if static_base_accepted and tp_Y6 is not None and static_base_cols_out and static_base_params_out:
                    cols_arr = np.asarray(static_base_cols_out, dtype=int)
                    par_arr = np.asarray(static_base_params_out, dtype=np.float64)
                    tp_pred = (tp_Y6[:, cols_arr] @ par_arr) + active_bias_arr
                else:
                    tp_sd = (
                        np.clip(tp_Y @ delta_pi_use, -tau_cap_arr, tau_cap_arr)
                        if (base_delta_accepted and tp_Y is not None)
                        else np.zeros(6, dtype=np.float64)
                    )
                    tp_sd[0] = 0.0
                    tp_pred = (tp_g + tp_sd) * np.asarray(scales, dtype=np.float64) + active_bias_arr
                    if payload_accepted and tp_phi is not None:
                        tp_pred = tp_pred + tp_phi @ np.asarray(payload_delta, dtype=np.float64)
                tp_pred[0] = 0.0
                tp_err = tp_pred - tp_true
                probe_errs_list.append(tp_err[1:5])
                best_pw = max(best_pw, float(np.max(np.abs(tp_err[1:5]))))
                trim_probe_diag.append(
                    {
                        "probe_id": int(idx_p),
                        "label": str(pr.get("label", f"probe_{idx_p}")),
                        "q_rad": [round(float(v), 4) for v in pr["q_rad"]],
                        "tau_ff_plus_nm": [round(float(v), 4) for v in pr.get("tau_ff_plus_nm", [0.0] * 6)],
                        "tau_ff_minus_nm": [round(float(v), 4) for v in pr.get("tau_ff_minus_nm", [0.0] * 6)],
                        "tau_ff_true_nm": [round(float(v), 4) for v in tp_true],
                        "fc_est_nm": [round(float(v), 4) for v in pr.get("fc_est_nm", [0.0] * 6)],
                        "kp_err_nm": [round(float(v), 4) for v in pr.get("kp_err_nm", [0.0] * 6)],
                        "pred_after_nm": [round(float(v), 4) for v in tp_pred],
                        "residual_after_nm": [round(float(v), 4) for v in tp_err],
                    }
                )
            trim_probe_rmse_nm = round(float(np.sqrt(np.mean(np.square(np.vstack(probe_errs_list))))), 4)
            trim_probe_worst_nm = round(float(best_pw), 4)

        # Read-only zero-angle offset diagnostic (never alters joint_offset_rad)
        if jg_poses and len(jg_poses) == len(tg_s1) and len(tg_s1) >= 6:
            Jg_mat = np.asarray(jg_poses, dtype=np.float64)
            tm_diag_base = tm_s1 * s1_align_gain + s1_align_off
            rows_Aq, rows_yq = [], []
            for j in range(1, 5):
                Ajq = np.zeros((len(tg_s1), 8), dtype=np.float64)
                Ajq[:, j - 1] = tg_s1[:, j]
                Ajq[:, 4:8] = Jg_mat[:, j, 1:5]
                rows_Aq.append(Ajq)
                rows_yq.append(tm_diag_base[:, j])
            Aq = np.vstack(rows_Aq)
            yq = np.concatenate(rows_yq)
            Rq = np.diag([0.0] * 4 + [0.5] * 4)
            th_q = np.linalg.lstsq(Aq.T @ Aq + Rq, Aq.T @ yq, rcond=None)[0]
            dq_deg = [0.0] + [round(float(np.clip(np.rad2deg(th_q[4 + k]), -12.0, 12.0)), 2) for k in range(4)] + [0.0]
            zero_offset_diag_deg = dq_deg
    else:
        # Legacy single-stage path (preserves full backward compatibility for existing callers/tests)
        scales_l, eff_l, biases_l, fcs_l, fvs_l = [], [], [], [], []
        for j in range(6):
            if ddq is not None:
                mask = (
                    np.isfinite(tg[:, j])
                    & np.isfinite(tm[:, j])
                    & np.isfinite(dq[:, j])
                    & np.isfinite(ddq[:, j])
                    & (np.abs(ddq[:, j]) <= float(max_accel_rad_s2))
                )
                if int(np.sum(mask)) >= 16:
                    tg_j, tm_j, dq_j = tg[mask, j], tm[mask, j], dq[mask, j]
                else:
                    tg_j, tm_j, dq_j = tg[:, j], tm[:, j], dq[:, j]
            else:
                tg_j, tm_j, dq_j = tg[:, j], tm[:, j], dq[:, j]

            n_rows = max(1, len(tg_j))
            filtered_counts.append(len(tg_j))
            tanh_col = np.tanh(dq_j / vel_eps)
            g_rms = float(np.sqrt(np.mean(np.square(tg_j))))
            g_std = float(np.std(tg_j))
            bias_cap = float(HARD_MAX_GRAVITY_BIAS_NM[j])

            if j == 0 or g_rms < 0.08:
                if j == 0:
                    s_j = 0.0
                elif prev_gravity_scale is not None and len(prev_gravity_scale) > j:
                    s_j = float(np.clip(prev_gravity_scale[j], 0.0, 1.2))
                else:
                    s_j = 0.85 if j == 4 else 0.0
                X_red = np.column_stack([np.ones(n_rows), tanh_col, dq_j])
                y_red = tm_j - s_j * (tg_j if j > 0 else 0.0)
                theta_red, _, _, _ = np.linalg.lstsq(X_red, y_red, rcond=None)
                b_j = float(np.clip(theta_red[0], -1.5, 1.5))
                fc_j = float(np.clip(theta_red[1], 0.0, 2.5))
                fv_j = float(np.clip(theta_red[2], 0.0, 2.0))
                pred = s_j * (tg_j if j > 0 else 0.0) + b_j + fc_j * tanh_col + fv_j * dq_j
                s_eff_j = s_j
            else:
                X_zb = np.column_stack([tg_j, tanh_col, dq_j])
                theta_zb, _, _, _ = np.linalg.lstsq(X_zb, tm_j, rcond=None)
                s_eff_j = float(np.clip(theta_zb[0], 0.55, 1.25))

                collinearity = abs(float(np.mean(tg_j))) / max(g_rms, 1e-6)
                if collinearity > 0.55:
                    s_j = s_eff_j
                    fc_j = float(np.clip(theta_zb[1], 0.0, 2.5))
                    fv_j = float(np.clip(theta_zb[2], 0.0, 2.0))
                    res_zb = tm_j - (s_eff_j * tg_j + fc_j * tanh_col + fv_j * dq_j)
                    b_cap_col = min(0.35, bias_cap)
                    b_j = float(np.clip(float(np.median(res_zb)), -b_cap_col, b_cap_col))
                else:
                    X = np.column_stack([tg_j, np.ones(n_rows), tanh_col, dq_j])
                    if g_std < 0.25:
                        reg = np.diag([0.0, 0.05 * n_rows, 0.0, 0.0])
                        theta, _, _, _ = np.linalg.lstsq(X.T @ X + reg, X.T @ tm_j, rcond=None)
                    else:
                        theta, _, _, _ = np.linalg.lstsq(X, tm_j, rcond=None)
                    s_j = float(np.clip(theta[0], 0.55, 1.25))
                    b_j = float(np.clip(theta[1], -bias_cap, bias_cap))
                    fc_j = float(np.clip(theta[2], 0.0, 2.5))
                    fv_j = float(np.clip(theta[3], 0.0, 2.0))
                pred = s_j * tg_j + b_j + fc_j * tanh_col + fv_j * dq_j

            residuals.append(tm_j - pred)
            scales_l.append(round(s_j, 4))
            eff_l.append(round(s_eff_j, 4))
            biases_l.append(round(b_j, 4))
            fcs_l.append(round(fc_j, 4))
            fvs_l.append(round(fv_j, 4))
        scales, eff_scales, biases, fcs, fvs = scales_l, eff_l, biases_l, fcs_l, fvs_l

    rmse = float(np.sqrt(np.mean(np.square(np.concatenate(residuals)))))
    active_bias_axes = (1, 2, 3, 4) if (use_two_stage and scales[4] > 0.05) else (1, 2, 3)
    applied_bias = [
        round(
            0.0
            if j not in active_bias_axes or abs(biases[j]) < (0.025 if (j == 4 or trim_probe_count >= 3) else 0.06)
            else float(np.clip(biases[j], -HARD_MAX_GRAVITY_BIAS_NM[j], HARD_MAX_GRAVITY_BIAS_NM[j])),
            4,
        )
        for j in range(6)
    ]
    out_path: Path | None = None
    payload = None
    if (write_snapshot or defer_snapshot) and (save_dir is not None or robot_id):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        payload: dict[str, Any] = {
            "robot_id": robot_id,
            "timestamp_utc": ts,
            "torque_source": torque_source,
            "cv_method": cv_method,
            "tau_act_vs_cmd": tau_act_vs_cmd,
            "channel_align": channel_align,
            "zero_offset_diag_deg": zero_offset_diag_deg,
            "trim_probe_count": trim_probe_count,
            "trim_probe_rmse_nm": trim_probe_rmse_nm,
            "trim_probe_worst_nm": trim_probe_worst_nm,
            "trim_probe_poses": trim_probe_diag,
            "model_type": model_type,
            "base_delta_accepted": base_delta_accepted,
            "static_pose_count": len(distinct_pids),
            "gravity_scale": scales,
            "effective_gravity_scale": eff_scales,
            "torque_bias_nm": biases,
            "applied_gravity_bias_nm": applied_bias,
            "payload_delta_inertial": payload_delta,
            "payload_delta_accepted": payload_accepted,
            "cv_rmse_before_payload_nm": cv_before,
            "cv_rmse_after_payload_nm": cv_after,
            "cv_rmse_legacy_nm": cv_before,
            "cv_rmse_base_nm": cv_base,
            "per_joint_cv_legacy_nm": per_joint_cv_legacy,
            "per_joint_cv_base_nm": per_joint_cv_base,
            "static_delta": static_delta_out or [],
            "static_delta_hash": static_delta_hash_out,
            "static_base_accepted": static_base_accepted,
            "static_base_cols": static_base_cols_out or [],
            "static_base_params": static_base_params_out or [],
            "static_base_offset_nm": static_base_offset_out or [0.0] * 6,
            "static_base_hash": static_base_hash_out,
            "static_base_rank": static_base_rank,
            "tukey_rejected_count": tukey_rejected_count,
            "static_friction_est_nm": static_friction_est,
            "per_joint_rmse_after_nm": per_joint_rmse_after,
            "worst_pose_residual_nm": worst_pose_res,
            "worst_pose": worst_pose_info,
            "coulomb_nm": fcs,
            "viscous_nms_rad": fvs,
            "residual_rmse_nm": round(rmse, 5),
            "gravity_excitation_span_nm": spans,
            "filtered_samples_per_joint": filtered_counts,
            "per_pose": per_pose_diag,
        }
        if write_snapshot:
            d = Path(save_dir) if save_dir else (get_assets_root() / "calibrations" / robot_id)
            d.mkdir(parents=True, exist_ok=True)
            out_path = d / f"dynamics_{ts}.yaml"
            out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
            (d / "dynamics_latest.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
            if static_base_accepted and static_base_res is not None:
                from .two_stage_sysid import export_param_id_npz
                npz_out = export_param_id_npz(d, robot_id=robot_id, compiled_hash=static_base_hash_out,
                                             static_result=static_base_res)
                static_npz_path_str = str(npz_out.get("static_npz_path", ""))

    return DynamicsCalibResult(
        scales,
        biases,
        fcs,
        fvs,
        rmse,
        out_path,
        effective_gravity_scale=eff_scales,
        applied_gravity_bias_nm=applied_bias,
        filtered_samples_per_joint=filtered_counts,
        payload_delta_inertial=payload_delta,
        payload_delta_accepted=payload_accepted,
        cv_rmse_before_payload_nm=cv_before,
        cv_rmse_after_payload_nm=cv_after,
        static_pose_count=len(distinct_pids),
        gravity_excitation_span_nm=spans,
        model_type=model_type,
        base_delta_accepted=base_delta_accepted,
        static_delta=static_delta_out,
        static_delta_hash=static_delta_hash_out,
        cv_rmse_legacy_nm=cv_before,
        cv_rmse_base_nm=cv_base,
        per_joint_cv_legacy_nm=per_joint_cv_legacy,
        per_joint_cv_base_nm=per_joint_cv_base,
        per_joint_rmse_after_nm=per_joint_rmse_after,
        static_friction_est_nm=static_friction_est,
        per_pose_diagnostics=per_pose_diag,
        worst_pose_residual_nm=worst_pose_res,
        worst_pose_info=worst_pose_info,
        torque_source=torque_source,
        cv_method=cv_method,
        tau_act_vs_cmd=tau_act_vs_cmd,
        trim_probe_count=trim_probe_count,
        trim_probe_rmse_nm=trim_probe_rmse_nm,
        trim_probe_worst_nm=trim_probe_worst_nm,
        trim_probe_diagnostics=trim_probe_diag,
        channel_align=channel_align,
        zero_offset_diag_deg=zero_offset_diag_deg,
        static_base_accepted=static_base_accepted,
        static_base_cols=static_base_cols_out,
        static_base_params=static_base_params_out,
        static_base_offset_nm=static_base_offset_out,
        static_base_hash=static_base_hash_out,
        static_base_rank=static_base_rank,
        tukey_rejected_count=tukey_rejected_count,
        tukey_rejected_per_joint=tukey_rejected_per_joint,
        static_npz_path=static_npz_path_str,
        deferred_payload=payload if defer_snapshot and not write_snapshot else None,
        deferred_static_result=static_base_res if defer_snapshot and not write_snapshot and static_base_accepted else None,
    )


def compute_applied_gravity_scale(
    fit: DynamicsCalibResult,
    prev_scale: list[float] | None = None,
) -> list[float]:
    """Compute safe bounded 6-axis gravity_ff_scale to apply into live RT control & profile (never mixes unbiased scale with biased intercept)."""
    if fit.static_base_accepted:
        return [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    if fit.base_delta_accepted:
        prev4 = float(prev_scale[4]) if (prev_scale is not None and len(prev_scale) > 4) else 0.0
        s1 = round(float(np.clip(fit.gravity_scale[1], 0.75, 1.25)), 4)
        s2 = round(float(np.clip(fit.gravity_scale[2], 0.75, 1.25)), 4)
        s3 = round(float(np.clip(fit.gravity_scale[3], 0.75, 1.25)), 4)
        s4_raw = float(fit.gravity_scale[4])
        s4 = s4_raw if s4_raw > 0.05 else prev4
        return [0.0, s1, s2, s3, round(float(np.clip(s4, 0.0, 1.18)), 4), 0.0]

    def _pick(j: int) -> float:
        return float(fit.gravity_scale[j])

    s1 = round(float(np.clip(_pick(1), 0.55, 1.25)), 4)
    s2 = round(float(np.clip(_pick(2), 0.55, 1.25)), 4)
    s3 = round(float(np.clip(_pick(3), 0.55, 1.25)), 4)
    prev4 = float(prev_scale[4]) if (prev_scale is not None and len(prev_scale) > 4) else 0.0
    s4_raw = float(_pick(4))
    s4 = round(float(np.clip(s4_raw if s4_raw > 0.05 else prev4, 0.0, 1.15)), 4)
    return [0.0, s1, s2, s3, s4, 0.0]


def compute_applied_gravity_bias(fit: DynamicsCalibResult) -> list[float]:
    """Compute safe bounded 6-axis static residual bias (Nm) for J2..J5 with deadzone."""
    if fit.static_base_accepted:
        return [0.0] * 6
    out = [0.0] * 6
    src = (
        fit.applied_gravity_bias_nm
        if (fit.applied_gravity_bias_nm is not None and len(fit.applied_gravity_bias_nm) >= 6)
        else fit.torque_bias_nm
    )
    dz_thr = 0.025 if fit.trim_probe_count >= 3 else 0.06
    for j in (1, 2, 3, 4):
        if j == 4 and len(fit.gravity_scale) > 4 and float(fit.gravity_scale[4]) <= 0.05:
            continue
        val = float(src[j]) if len(src) > j else 0.0
        if not np.isfinite(val) or abs(val) < (0.025 if j == 4 else dz_thr):
            out[j] = 0.0
        else:
            cap = float(HARD_MAX_GRAVITY_BIAS_NM[j])
            out[j] = round(float(np.clip(val, -cap, cap)), 4)
    return out


def compute_applied_payload_delta(fit: DynamicsCalibResult) -> list[float]:
    """Return CV-verified bounded link6 payload delta [dm, dm*cx, dm*cy, dm*cz] or zeros."""
    if not fit.payload_delta_accepted or not fit.payload_delta_inertial or len(fit.payload_delta_inertial) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    out: list[float] = []
    for i in range(4):
        val = float(fit.payload_delta_inertial[i])
        if not np.isfinite(val):
            out.append(0.0)
        else:
            cap = float(HARD_MAX_PAYLOAD_DELTA_INERTIAL[i])
            out.append(round(float(np.clip(val, -cap, cap)), 5))
    return out


def compute_applied_static_delta(fit: DynamicsCalibResult) -> tuple[list[float], str]:
    """Return CV-verified full-arm static inertial delta vector + URDF hash, or ([], '')."""
    if not fit.base_delta_accepted or not fit.static_delta:
        return [], ""
    out: list[float] = []
    for val in fit.static_delta:
        fv = float(val)
        if not np.isfinite(fv):
            return [], ""
        out.append(round(float(np.clip(fv, -HARD_MAX_STATIC_DELTA_PARAM, HARD_MAX_STATIC_DELTA_PARAM)), 6))
    return out, str(fit.static_delta_hash or "")


def compute_applied_static_base(fit: DynamicsCalibResult) -> dict[str, Any]:
    """Return Stage-1 canonical 6-DOF CPQR static base fields for MITv15Config & L0 RT."""
    if not fit.static_base_accepted or not fit.static_base_cols or not fit.static_base_params:
        return {
            "gravity_model_mode": "legacy",
            "gravity_static_base_cols": [],
            "gravity_static_base_params": [],
            "gravity_static_base_offset_nm": [0.0] * 6,
            "gravity_static_base_hash": "",
        }
    off = list(fit.static_base_offset_nm or [0.0] * 6)[:6]
    while len(off) < 6:
        off.append(0.0)
    clamped_off = [
        0.0
        if j == 0
        else round(
            float(np.clip(float(off[j]), -float(HARD_MAX_GRAVITY_BIAS_NM[j]), float(HARD_MAX_GRAVITY_BIAS_NM[j]))),
            4,
        )
        for j in range(6)
    ]
    clamped_params = [
        round(float(np.clip(float(p), -float(HARD_MAX_STATIC_BASE_PARAM), float(HARD_MAX_STATIC_BASE_PARAM))), 6)
        for p in fit.static_base_params
    ]
    return {
        "gravity_model_mode": "static_base_v2",
        "gravity_static_base_cols": [int(c) for c in fit.static_base_cols],
        "gravity_static_base_params": clamped_params,
        "gravity_static_base_offset_nm": clamped_off,
        "gravity_static_base_hash": str(fit.static_base_hash or ""),
    }
