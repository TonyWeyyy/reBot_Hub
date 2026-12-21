"""Automated Pinocchio (URDF) vs MuJoCo (MJCF) kinematics & gravity parity verifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


@dataclass(frozen=True)
class ParityReport:
    passed: bool
    samples_tested: int
    max_fk_pos_err_m: float
    max_fk_rot_err_rad: float
    max_gravity_err_nm: float
    limit_mismatches: list[str]
    thresholds: dict[str, float]
    max_inertia_err_kg_m2: float = 0.0


def _rot_angle_error_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    rel = R1.T @ R2
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.arccos(tr))


def verify_urdf_mjcf_parity(
    urdf_path: str | Path,
    mjcf_path: str | Path,
    n_samples: int = 32,
    pos_tol_m: float = 1e-3,
    rot_tol_rad: float = 1e-3,
    grav_tol_nm: float = 1e-2,
    seed: int = 42,
) -> ParityReport:
    """Verify exact kinematic (FK), gravity torque g(q), and joint-limit parity."""
    pin_model = pin.buildModelFromUrdf(str(Path(urdf_path).resolve()))
    pin_data = pin_model.createData()
    mj_model = mujoco.MjModel.from_xml_path(str(Path(mjcf_path).resolve()))
    mj_data = mujoco.MjData(mj_model)

    # Ensure identical gravity vector
    mj_model.opt.gravity[:] = [0.0, 0.0, -9.81]
    pin_model.gravity.linear = np.array([0.0, 0.0, -9.81])

    pin_q_idx = [pin_model.joints[pin_model.getJointId(n)].idx_q for n in ARM_JOINTS]
    pin_v_idx = [pin_model.joints[pin_model.getJointId(n)].idx_v for n in ARM_JOINTS]
    mj_jids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    mj_q_idx = [int(mj_model.jnt_qposadr[j]) for j in mj_jids]
    mj_v_idx = [int(mj_model.jnt_dofadr[j]) for j in mj_jids]

    limit_mismatches: list[str] = []
    q_lo = np.zeros(6)
    q_hi = np.zeros(6)
    for i, name in enumerate(ARM_JOINTS):
        p_lo = float(pin_model.lowerPositionLimit[pin_q_idx[i]])
        p_hi = float(pin_model.upperPositionLimit[pin_q_idx[i]])
        m_lo, m_hi = float(mj_model.jnt_range[mj_jids[i], 0]), float(mj_model.jnt_range[mj_jids[i], 1])
        q_lo[i], q_hi[i] = max(p_lo, m_lo), min(p_hi, m_hi)
        if abs(p_lo - m_lo) > 1e-3 or abs(p_hi - m_hi) > 1e-3:
            limit_mismatches.append(f"{name}: urdf=[{p_lo:.3f},{p_hi:.3f}] vs mjcf=[{m_lo:.3f},{m_hi:.3f}]")

    tcp_frame_id = pin_model.getFrameId("gripper_end")
    mj_tcp_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "gripper_end")

    rng = np.random.default_rng(seed)
    test_configs = [
        np.zeros(6),
        np.array([-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015]),
    ]
    for _ in range(max(0, n_samples - len(test_configs))):
        test_configs.append(rng.uniform(q_lo + 0.05, q_hi - 0.05))

    max_pos_err = 0.0
    max_rot_err = 0.0
    max_grav_err = max_inertia_err = 0.0
    mass_mat = np.empty((mj_model.nv, mj_model.nv))
    optical = [name for name in ("cam_color_optical", "cam_depth_optical") if pin_model.existFrame(name)]

    for q6 in test_configs:
        q_pin = np.zeros(pin_model.nq)
        for i in range(6):
            q_pin[pin_q_idx[i]] = q6[i]
        pin.forwardKinematics(pin_model, pin_data, q_pin)
        pin.updateFramePlacements(pin_model, pin_data)
        oMf = pin_data.oMf[tcp_frame_id]
        g_pin = pin.computeGeneralizedGravity(pin_model, pin_data, q_pin)[pin_v_idx]

        mj_data.qpos[:] = 0.0
        mj_data.qvel[:] = 0.0
        for i in range(6):
            mj_data.qpos[mj_q_idx[i]] = q6[i]
        mujoco.mj_forward(mj_model, mj_data)
        mj_pos = mj_data.xpos[mj_tcp_body_id].copy()
        mj_rot = mj_data.xmat[mj_tcp_body_id].reshape(3, 3).copy()
        g_mj = mj_data.qfrc_bias[mj_v_idx].copy()

        max_pos_err = max(max_pos_err, float(np.linalg.norm(oMf.translation - mj_pos)))
        max_rot_err = max(max_rot_err, _rot_angle_error_rad(oMf.rotation, mj_rot))
        for name in optical:
            frame = pin_data.oMf[pin_model.getFrameId(name)]
            site = mj_data.site("site_" + name)
            max_pos_err = max(max_pos_err, float(np.linalg.norm(frame.translation - site.xpos)))
            max_rot_err = max(max_rot_err, _rot_angle_error_rad(frame.rotation, site.xmat.reshape(3, 3)))
        # Compare rigid-body inertia only. MJCF also models reflected motor inertia.
        try:
            mujoco.mj_fullM(mj_model, mj_data, mass_mat)
        except TypeError:  # MuJoCo < 3.5
            mujoco.mj_fullM(mj_model, mass_mat, mj_data.qM)
        pin_arm = pin.crba(pin_model, pin_data, q_pin)[np.ix_(pin_v_idx, pin_v_idx)]
        mj_arm = mass_mat[np.ix_(mj_v_idx, mj_v_idx)] - np.diag(mj_model.dof_armature[mj_v_idx])
        max_inertia_err = max(max_inertia_err, float(np.max(np.abs(pin_arm - mj_arm))))
        max_grav_err = max(max_grav_err, float(np.max(np.abs(g_pin - g_mj))))

    passed = (
        not limit_mismatches
        and max_pos_err <= pos_tol_m
        and max_rot_err <= rot_tol_rad
        and max_grav_err <= grav_tol_nm
        and max_inertia_err <= 1e-4
    )
    return ParityReport(
        passed=passed,
        samples_tested=len(test_configs),
        max_fk_pos_err_m=max_pos_err,
        max_fk_rot_err_rad=max_rot_err,
        max_gravity_err_nm=max_grav_err,
        limit_mismatches=limit_mismatches,
        max_inertia_err_kg_m2=max_inertia_err,
        thresholds={
            "inertia_tol_kg_m2": 1e-4,
            "pos_tol_m": pos_tol_m,
            "rot_tol_rad": rot_tol_rad,
            "grav_tol_nm": grav_tol_nm,
        },
    )
