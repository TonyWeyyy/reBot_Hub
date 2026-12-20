"""Tests for 6-DoF Cartesian Impedance ('QQ弹弹') & Damped Gravity Compensation."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from rebot_contracts import (
    CARTESIAN_IMPEDANCE_PRESETS,
    CartesianImpedanceConfig,
    ControlMode,
    ExecutionMode,
    get_hub_root,
    load_profile,
)
from rebot_rt_daemon import (
    CartesianImpedanceController,
    PinocchioDynamicsModel,
    ReBotRTDaemon,
)
from rebot_rt_daemon.backends import MockArmBackend, MuJoCoArmBackend


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_cartesian_impedance_config_presets_and_bounds() -> None:
    assert set(CARTESIAN_IMPEDANCE_PRESETS.keys()) >= {
        "bouncy_qq",
        "soft_jelly",
        "compliant_std",
        "firm_precise",
        "damped_float",
    }
    qq = CartesianImpedanceConfig.from_preset("bouncy_qq")
    assert qq.submode == "impedance"
    assert qq.use_damping_ratio is True
    assert 0.15 <= qq.damping_ratio <= 0.35
    assert qq.k_pos_xyz[0] <= 90.0

    flt = CartesianImpedanceConfig.from_preset("damped_float")
    assert flt.submode == "damped_gravity"
    assert flt.k_pos_xyz == (0.0, 0.0, 0.0)

    # Bounds clamping on oversized stiffness / force
    clamped = CartesianImpedanceConfig(
        k_pos_xyz=(999.0, -50.0, 120.0),
        k_rot_rpy=(99.0, -5.0, 10.0),
        d_pos_xyz=(200.0, -10.0, 15.0),
        d_rot_rpy=(20.0, -2.0, 1.0),
        force_ff_xyz=(100.0, -100.0, 5.0),
    )
    assert clamped.k_pos_xyz == (400.0, 0.0, 120.0)
    assert clamped.k_rot_rpy == (30.0, 0.0, 10.0)
    assert clamped.d_pos_xyz == (80.0, 0.0, 15.0)
    assert clamped.d_rot_rpy == (6.0, 0.0, 1.0)
    assert clamped.force_ff_xyz == (20.0, -20.0, 5.0)


def test_cartesian_impedance_controller_damped_gravity_and_6dof_spring() -> None:
    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    dyn = PinocchioDynamicsModel(rcfg.assets.urdf, tcp_frame=rcfg.assets.tcp_frame)
    tau_soft = [m.torque_soft_nm for m in rcfg.motors[:6]]
    ctrl = CartesianImpedanceController(dyn, tau_soft)

    q_eq = np.array(rcfg.home_joints_rad, dtype=np.float64)
    q_off = q_eq + np.array([0.08, 0.06, -0.05, 0.04, 0.03, 0.05], dtype=np.float64)
    tau_g = dyn.compute_p3_gravity_tau(q_off, 0.005, rcfg.mit_v15)
    for _ in range(150):
        tau_g = dyn.compute_p3_gravity_tau(q_off, 0.005, rcfg.mit_v15)

    # 1. damped_gravity: zero spring restoring torque when static at any pose -> preserves tau_g
    ctrl.configure({"preset": "damped_float"}, current_q=q_eq)
    ctrl.set_equilibrium(q_eq)
    for _ in range(80):
        tau_out, kd_out, tel = ctrl.compute_step(q_off, np.zeros(6), tau_g, dt_s=0.005)
    assert np.allclose(tau_out, tau_g, atol=0.15)
    assert np.all(kd_out > 0.0)
    assert tel.pos_err_norm_m == 0.0

    # With joint velocity in damped_gravity, torque opposes motion (tau_damp . dq < 0)
    ctrl.reset()
    ctrl.configure({"preset": "damped_float"}, current_q=q_off)
    dq_test = np.array([0.3, -0.25, 0.2, 0.15, -0.1, 0.1], dtype=np.float64)
    for _ in range(20):
        tau_vel, _, _ = ctrl.compute_step(q_off, dq_test, tau_g, dt_s=0.005)
    assert float(np.dot(tau_vel - tau_g, dq_test)) < -0.05

    # 2. 6-DoF impedance: translational + SO(3) rotational spring + smooth ramp + damping ratio scaling
    ctrl.reset()
    ctrl.configure({"preset": "bouncy_qq"}, current_q=q_eq)
    ctrl.set_equilibrium(q_eq, reset_ramp=True)

    # First step ramps gently from tau_g without discontinuous shock
    tau_first, _, tel_first = ctrl.compute_step(q_off, np.zeros(6), tau_g, dt_s=0.005)
    assert tel_first.ramp_alpha < 0.1
    assert np.max(np.abs(tau_first - tau_g)) < 1.0

    # After full ramp-in (> 0.30 s), non-zero translational and SO(3) rotational wrench appears
    for _ in range(100):
        tau_imp, kd_bouncy, tel_imp = ctrl.compute_step(q_off, np.zeros(6), tau_g, dt_s=0.005)
    assert tel_imp.ramp_alpha == pytest.approx(1.0)
    assert np.linalg.norm(tel_imp.f_cart_n) > 1.0
    assert np.linalg.norm(tel_imp.m_cart_nm) > 0.05
    assert np.dot(tel_imp.f_cart_n, tel_imp.pos_err_m) > 0.0
    assert np.dot(tel_imp.m_cart_nm, tel_imp.rot_err_rad) > 0.0
    assert np.all(np.abs(tau_imp) <= np.asarray(tau_soft) + 1e-6)
    assert len(tel_imp.kd_motor) == 6 and len(tel_imp.tau_soft_limits_nm) == 6 and len(tel_imp.dq_act_rad_s) == 6
    assert tel_imp.k_pos_eff == pytest.approx(ctrl.config.k_pos_xyz)

    # Verify HOME total effective translational damping ratio (d_pos_eff + projected kd_motor) is underdamped (< 0.70)
    _, _, J_home = dyn.fk_and_jacobian(q_eq)
    M_home, _, _ = dyn.mass_matrix_and_coriolis(q_eq, np.zeros(6))
    M_inv_h = np.linalg.inv(M_home + 1e-4 * np.eye(6))
    lam_pos_h = np.linalg.inv(J_home[:3, :] @ M_inv_h @ J_home[:3, :].T + 2e-3 * np.eye(3))
    m_eff_h = np.clip(np.diag(lam_pos_h), 0.4, 6.0)
    J_pinv_h = np.linalg.pinv(J_home)
    d_pos_kd_h = np.diag((J_pinv_h.T @ np.diag(kd_bouncy) @ J_pinv_h)[:3, :3])
    _, _, tel_home = ctrl.compute_step(q_eq, np.zeros(6), tau_g, dt_s=0.005)
    zeta_eff_h = [
        (tel_home.d_pos_eff[i] + d_pos_kd_h[i]) / (2.0 * np.sqrt(ctrl.config.k_pos_xyz[i] * m_eff_h[i]))
        for i in range(3)
    ]
    assert max(zeta_eff_h) < 0.70

    # Higher damping ratio (compliant_std) yields larger effective damping than bouncy_qq
    d_bouncy = np.asarray(tel_imp.d_pos_eff)
    ctrl.configure({"preset": "compliant_std", "k_pos_xyz": (140.0, 140.0, 140.0)}, current_q=q_eq)
    _, _, tel_std = ctrl.compute_step(q_off, np.zeros(6), tau_g, dt_s=0.005)
    assert np.all(np.asarray(tel_std.d_pos_eff) > d_bouncy)

    # Selective zero-stiffness axis falls back to manual d_pos_xyz on that axis
    ctrl.configure({"preset": "bouncy_qq", "k_pos_xyz": (0.0, 140.0, 140.0), "d_pos_xyz": (22.0, 14.0, 14.0)})
    _, _, tel_sel = ctrl.compute_step(q_off, np.zeros(6), tau_g, dt_s=0.005)
    assert tel_sel.d_pos_eff[0] == pytest.approx(22.0)
    assert tel_sel.d_pos_eff[1] != pytest.approx(14.0)


def test_mujoco_closed_loop_damped_gravity_and_qq_bounce(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    mj_backend = MuJoCoArmBackend(
        rcfg.assets.mjcf,
        q_init=q_home.tolist(),
        closed_deg=rcfg.end_effector.closed_deg,
        open_deg=rcfg.end_effector.open_deg,
    )
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=mj_backend,
        socket_path=tmp_path / "rt_imp_mj.sock",
        shm_prefix=f"imp_mj_{uuid.uuid4().hex[:6]}",
        enable_keyboard_evdev=False,
    )
    mj_backend.connect()
    try:
        daemon.enable_motors()
        # Use nominal URDF gravity in MuJoCo so gravity matches exact MuJoCo model
        daemon.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_model_mode="legacy",
            gravity_stale=False,
        )
        # Warm up gravity ramp-in in HOLD_GRAVITY
        for _ in range(120):
            daemon._control_step(0.005)

        lease = daemon.acquire_lease("imp_mj_test", ControlMode.CARTESIAN_IMPEDANCE)
        assert daemon.get_safety_status().active_mode == ControlMode.CARTESIAN_IMPEDANCE

        # 1. Damped gravity hover: displace joints manually -> holds near displaced pose (does NOT snap back!)
        daemon.set_cartesian_impedance_config({"preset": "damped_float"})
        q_moved = q_home + np.array([0.12, 0.08, -0.06, 0.0, 0.0, 0.0], dtype=np.float64)
        for i, q_idx in enumerate(mj_backend._q_idx):
            mj_backend.data.qpos[q_idx] = float(q_moved[i])
        for i, v_idx in enumerate(mj_backend._v_idx):
            mj_backend.data.qvel[v_idx] = 0.0
        for _ in range(120):
            daemon._control_step(0.005)
        q_after_float = mj_backend.read_feedback().q_act
        assert float(np.linalg.norm(q_after_float - q_moved)) < float(np.linalg.norm(q_after_float - q_home))

        # 2. 6-DoF Impedance ('bouncy_qq'): recenter at current pose, deflect TCP, release -> springs back!
        daemon.set_cartesian_impedance_config({"preset": "bouncy_qq"}, recenter=True)
        tcp_eq, _, _ = daemon.dyn.fk_and_jacobian(mj_backend.read_feedback().q_act)

        # Simulate external push deflecting the arm away from equilibrium
        q_pushed = mj_backend.read_feedback().q_act + np.array([0.15, 0.10, -0.10, 0.08, 0.0, 0.0], dtype=np.float64)
        for i, q_idx in enumerate(mj_backend._q_idx):
            mj_backend.data.qpos[q_idx] = float(q_pushed[i])
        for i, v_idx in enumerate(mj_backend._v_idx):
            mj_backend.data.qvel[v_idx] = 0.0

        tcp_deflected, _, _ = daemon.dyn.fk_and_jacobian(q_pushed)
        initial_err = float(np.linalg.norm(tcp_deflected - tcp_eq))
        assert initial_err > 0.03

        for _ in range(420):
            daemon._control_step(0.005)

        assert daemon.get_safety_status().m6_fault_latched is False
        assert daemon.get_safety_status().active_mode == ControlMode.CARTESIAN_IMPEDANCE
        tcp_rebounded, _, _ = daemon.dyn.fk_and_jacobian(mj_backend.read_feedback().q_act)
        rebounded_err = float(np.linalg.norm(tcp_rebounded - tcp_eq))
        assert rebounded_err < initial_err * 0.45

        imp_status = daemon.get_cartesian_impedance_status()
        tel_dict = imp_status["telemetry"]
        for key in (
            "k_pos_eff",
            "k_rot_eff",
            "kd_motor",
            "tau_imp_nm",
            "tau_soft_limits_nm",
            "dq_act_rad_s",
            "f_int_n",
            "m_int_nm",
            "tau_int_joint_nm",
            "tau_grav_trim_nm",
            "q_err_max_deg",
        ):
            assert key in tel_dict
        assert len(tel_dict["kd_motor"]) == 6 and len(tel_dict["tau_imp_nm"]) == 6

        daemon.release_lease(lease.lease_id)
        assert daemon.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
    finally:
        mj_backend.disable(force=True)
        daemon.stop()


def test_mujoco_stiction_and_gravity_residual_rebound_accuracy(tmp_path: Path) -> None:
    """With realistic RS-06/RS-00 Coulomb stiction + gravity residual, arm rebounds to <6mm / <2deg without hunting."""
    import mujoco
    import pinocchio as pin

    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    stiction_nm = np.array([0.65, 0.90, 0.90, 0.30, 0.25, 0.20], dtype=np.float64)
    # Physical unmodeled gravity residual torque acting on the arm (J2, J3, J4, J5)
    grav_disturb_nm = np.array([0.0, -0.35, -0.85, 0.10, -0.12, 0.0], dtype=np.float64)

    class _DisturbedMuJoCoBackend(MuJoCoArmBackend):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.ext_wrench_tau = np.zeros(6, dtype=np.float64)

        def send_mit(self, q_des, dq_des, kp, kd, tau_ff, gripper_deg, gripper_mit=None) -> bool:
            if not self._enabled:
                return True
            self._gripper_deg = float(gripper_deg)
            span = max(self._open_deg - self._closed_deg, 1e-3)
            g_m = float(np.clip((self._gripper_deg - self._closed_deg) / span * 0.05, 0.0, 0.05))
            for _ in range(self.substeps):
                q = np.array([float(self.data.qpos[i]) for i in self._q_idx], dtype=np.float64)
                dq = np.array([float(self.data.qvel[i]) for i in self._v_idx], dtype=np.float64)
                tau = kp * (q_des - q) + kd * (dq_des - dq) + tau_ff
                tau = np.clip(tau, [-36, -36, -36, -14, -14, -14], [36, 36, 36, 14, 14, 14])
                for i, aid in enumerate(self._act_idx):
                    if aid >= 0:
                        self.data.ctrl[aid] = float(tau[i])
                self.data.qfrc_applied[:] = 0.0
                for i, v_idx in enumerate(self._v_idx):
                    tau_fric_real = -float(stiction_nm[i]) * float(np.tanh(dq[i] / 0.015))
                    self.data.qfrc_applied[v_idx] = tau_fric_real + float(grav_disturb_nm[i]) + float(self.ext_wrench_tau[i])
                if self._j7_id >= 0 and self._j7_act >= 0:
                    q7 = float(self.data.qpos[self.model.jnt_qposadr[self._j7_id]])
                    dq7 = float(self.data.qvel[self.model.jnt_dofadr[self._j7_id]])
                    self.data.ctrl[self._j7_act] = float(np.clip(2500.0 * (g_m - q7) - 80.0 * dq7, -500.0, 500.0))
                mujoco.mj_step(self.model, self.data)
            return True

    mj_backend = _DisturbedMuJoCoBackend(
        rcfg.assets.mjcf,
        q_init=q_home.tolist(),
        closed_deg=rcfg.end_effector.closed_deg,
        open_deg=rcfg.end_effector.open_deg,
    )
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=mj_backend,
        socket_path=tmp_path / "rt_imp_stiction.sock",
        shm_prefix=f"imp_stic_{uuid.uuid4().hex[:6]}",
        enable_keyboard_evdev=False,
    )
    mj_backend.connect()
    try:
        daemon.enable_motors()
        daemon.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_model_mode="legacy",
            gravity_stale=False,
        )
        # Settle in HOLD_GRAVITY so equilibrium gravity trim can capture residual holding load
        for _ in range(160):
            daemon._control_step(0.005)

        lease = daemon.acquire_lease("imp_stiction_test", ControlMode.CARTESIAN_IMPEDANCE)
        daemon.set_cartesian_impedance_config({"preset": "bouncy_qq"})
        tcp_eq, rot_eq, _ = daemon.dyn.fk_and_jacobian(q_home)
        daemon.cart_imp.set_equilibrium(q_home, tcp_pos=tcp_eq, tcp_rot=rot_eq, reset_ramp=False, clear_grav_trim=False)

        # Warm ramp to full
        for _ in range(80):
            daemon._control_step(0.005)

        # Push off equilibrium with external Cartesian force (-12N Y, -8N Z) for 0.6s
        push_force = np.array([0.0, -12.0, -8.0], dtype=np.float64)
        peak_disp_mm = 0.0
        for _ in range(120):
            q_now = mj_backend.read_feedback().q_act
            pos_now, _, J_now = daemon.dyn.fk_and_jacobian(q_now)
            mj_backend.ext_wrench_tau = J_now[:3, :].T @ push_force
            daemon._control_step(0.005)
            peak_disp_mm = max(peak_disp_mm, float(np.linalg.norm(tcp_eq - pos_now)) * 1000.0)
        assert peak_disp_mm > 30.0

        # Release and observe 4.0s rebound + settle
        mj_backend.ext_wrench_tau[:] = 0.0
        err_hist_mm: list[float] = []
        for _ in range(800):
            daemon._control_step(0.005)
            q_now = mj_backend.read_feedback().q_act
            pos_now, _, _ = daemon.dyn.fk_and_jacobian(q_now)
            err_hist_mm.append(float(np.linalg.norm(tcp_eq - pos_now)) * 1000.0)

        q_end = mj_backend.read_feedback().q_act
        pos_end, rot_end, _ = daemon.dyn.fk_and_jacobian(q_end)
        final_pos_mm = float(np.linalg.norm(tcp_eq - pos_end)) * 1000.0
        final_rot_deg = float(np.degrees(np.linalg.norm(pin.log3(rot_eq @ rot_end.T))))
        final_q_max_deg = float(np.max(np.abs(np.degrees(q_home - q_end))))
        hunt_pp_mm = float(max(err_hist_mm[-200:]) - min(err_hist_mm[-200:]))

        assert final_pos_mm < 6.0, f"rebound stalled at {final_pos_mm:.2f}mm"
        assert final_rot_deg < 2.0, f"orientation stalled at {final_rot_deg:.2f}deg"
        assert final_q_max_deg < 3.5, f"joint error {final_q_max_deg:.2f}deg"
        assert hunt_pp_mm < 2.0, f"oscillation/hunting {hunt_pp_mm:.2f}mm"

        tel = daemon.get_cartesian_impedance_status()["telemetry"]
        for key in ("f_int_n", "m_int_nm", "tau_int_joint_nm", "tau_grav_trim_nm", "q_err_max_deg"):
            assert key in tel
            assert np.all(np.isfinite(np.asarray(tel[key], dtype=np.float64)))
        assert any(abs(v) > 0.05 for v in tel["tau_grav_trim_nm"])

        daemon.release_lease(lease.lease_id)
    finally:
        mj_backend.disable(force=True)
        daemon.stop()


def test_frictionless_passivity_no_self_excitation(tmp_path: Path) -> None:
    """Even in an ideal zero-friction robot, default bouncy_qq + fric_assist must converge without limit-cycle hunting."""
    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    mj_backend = MuJoCoArmBackend(
        rcfg.assets.mjcf,
        q_init=q_home.tolist(),
        closed_deg=rcfg.end_effector.closed_deg,
        open_deg=rcfg.end_effector.open_deg,
    )
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=mj_backend,
        socket_path=tmp_path / "rt_imp_passive.sock",
        shm_prefix=f"imp_pass_{uuid.uuid4().hex[:6]}",
        enable_keyboard_evdev=False,
    )
    mj_backend.connect()
    try:
        daemon.enable_motors()
        daemon.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_model_mode="legacy",
            gravity_stale=False,
        )
        for _ in range(120):
            daemon._control_step(0.005)

        lease = daemon.acquire_lease("imp_passive_test", ControlMode.CARTESIAN_IMPEDANCE)
        daemon.set_cartesian_impedance_config({"preset": "bouncy_qq"}, recenter=True)
        tcp_eq, _, _ = daemon.dyn.fk_and_jacobian(mj_backend.read_feedback().q_act)

        q_pushed = q_home + np.array([0.14, 0.10, -0.09, 0.07, -0.05, 0.04], dtype=np.float64)
        for i, q_idx in enumerate(mj_backend._q_idx):
            mj_backend.data.qpos[q_idx] = float(q_pushed[i])
        for v_idx in mj_backend._v_idx:
            mj_backend.data.qvel[v_idx] = 0.0

        err_hist_mm: list[float] = []
        for _ in range(1000):
            daemon._control_step(0.005)
            pos_now, _, _ = daemon.dyn.fk_and_jacobian(mj_backend.read_feedback().q_act)
            err_hist_mm.append(float(np.linalg.norm(tcp_eq - pos_now)) * 1000.0)

        final_mm = err_hist_mm[-1]
        hunt_pp_mm = float(max(err_hist_mm[-200:]) - min(err_hist_mm[-200:]))
        assert final_mm < 2.0, f"frictionless rebound left {final_mm:.2f}mm"
        assert hunt_pp_mm < 0.8, f"self-excitation detected: {hunt_pp_mm:.2f}mm peak-to-peak"

        daemon.release_lease(lease.lease_id)
    finally:
        mj_backend.disable(force=True)
        daemon.stop()


def test_cartesian_impedance_runaway_guard_locks_to_hold_gravity(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    # Isolate the existing J2 governor from the new lateral stop-distance interlock.
    q_home[0] = 0.
    backend = MockArmBackend(q_init=q_home.tolist(), dt_s=0.005)
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=backend,
        socket_path=tmp_path / "rt_imp_guard.sock",
        shm_prefix=f"imp_guard_{uuid.uuid4().hex[:6]}",
        enable_keyboard_evdev=False,
    )
    backend.connect()
    try:
        daemon.enable_motors()
        daemon.acquire_lease("imp_guard_test", ControlMode.CARTESIAN_IMPEDANCE)
        # Inject sustained overspeed > 200 deg/s across steps (MockArmBackend.send_mit updates dq each step)
        for _ in range(50):
            backend.dq[:] = np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            daemon._control_step(0.005)
        st = daemon.get_safety_status()
        assert st.active_mode == ControlMode.HOLD_GRAVITY
        imp_st = daemon.get_cartesian_impedance_status()
        assert imp_st["active"] is False
        assert "cartesian_impedance_runaway_J2" in imp_st["guard_reason"]
    finally:
        backend.disable(force=True)
        daemon.stop()


def test_move_to_home_smooth_cosine_eased_speed_limited_profile() -> None:
    runtime_bridge = pytest.importorskip("rebot_core.runtime_bridge")
    prof = load_profile(_profile_path())
    q_home = np.asarray(prof.primary_robot().home_joints_rad[:6], dtype=np.float64)

    class _JointState:
        def __init__(self, q: np.ndarray) -> None:
            self.q_act_rad = q.tolist()
            self.gripper_deg = 120.0

    captured: dict = {}

    def _fake_stream(waypoints, **kwargs):
        captured.update(waypoints=waypoints, **kwargs)
        return {"ok": True, "arrived": True, "final_joint_err_rad": 0.0}

    bridge = runtime_bridge.HubRuntimeBridge.__new__(runtime_bridge.HubRuntimeBridge)
    bridge.profile = prof
    bridge.stream_joint_trajectory = _fake_stream
    q_zero = np.zeros(6, dtype=np.float64)
    bridge.read_joint_state = lambda: _JointState(q_zero)

    res = bridge.move_to_home_smooth(holder="t_home", max_speed_rad_s=0.30, dt_s=0.02)
    assert res["ok"] is True and res["moved"] is True
    assert captured["mode"] == ControlMode.TRAJ_TRACK
    assert captured["require_arrival"] is True and captured["wait_for_arrival"] is True
    assert captured["gripper_deg"] == pytest.approx(120.0)

    wps = np.asarray(captured["waypoints"], dtype=np.float64)
    assert np.allclose(wps[-1], q_home, atol=1e-9)
    steps = np.max(np.abs(np.diff(np.vstack([q_zero, wps]), axis=0)), axis=1)
    # Never exceeds the speed cap and starts/stops with near-zero velocity (cosine easing)
    assert float(steps.max()) <= 0.30 * 0.02 + 1e-9
    assert steps[0] < 0.05 * steps.max() and steps[-1] < 0.05 * steps.max()

    # Already at HOME -> no motion command at all
    captured.clear()
    bridge.read_joint_state = lambda: _JointState(q_home + 0.005)
    res_skip = bridge.move_to_home_smooth()
    assert res_skip["ok"] is True and res_skip["moved"] is False
    assert not captured


def test_gateway_api_plugin_and_skill_end_to_end(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from rebot_core import PluginExecutionContext
    from rebot_gateway import ReBotGatewayContext, create_gateway_app

    src = _profile_path()
    prof_path = tmp_path / "test_profile.yaml"
    prof_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    tag = uuid.uuid4().hex[:6]

    ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "gen_plugins",
        shm_prefix=f"t_imp_gw_{tag}",
        socket_path=tmp_path / f"rt_imp_gw_{tag}.sock",
        persist_profile_changes=False,
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        with TestClient(app) as client:
            # Skill discovery
            skills_resp = client.get("/api/skills")
            assert skills_resp.status_code == 200
            skill_names = {s["name"] for s in skills_resp.json()["skills"]}
            assert "cartesian_impedance" in skill_names

            # Enable & start impedance via REST API
            assert client.post("/api/robot/enable").status_code == 200

            # Drive the arm away from HOME so start must glide back to HOME first
            q_home = np.asarray(ctx.profile.primary_robot().home_joints_rad[:6], dtype=np.float64)
            q_away = q_home + np.array([0.15, -0.10, 0.12, 0.0, 0.0, 0.0], dtype=np.float64)
            mv = ctx.bridge.stream_joint_trajectory(
                [q_away.tolist()],
                gripper_deg=float(ctx.bridge.read_joint_state().gripper_deg),
                holder="test_away",
                max_speed_rad_s=1.0,
                wait_in_mock=True,
                check_gripper_arrival=False,
            )
            assert mv["ok"] is True
            q_before = np.asarray(ctx.bridge.read_joint_state().q_act_rad[:6], dtype=np.float64)
            assert float(np.max(np.abs(q_before - q_home))) > 0.08

            r_start = client.post("/api/impedance/start", json={"preset": "bouncy_qq"})
            assert r_start.status_code == 200, r_start.text
            body = r_start.json()
            assert body["active"] is True
            assert body["home_move"]["moved"] is True
            assert body["home_move"]["arrived"] is True
            q_after = np.asarray(ctx.bridge.read_joint_state().q_act_rad[:6], dtype=np.float64)
            assert float(np.max(np.abs(q_after - q_home))) < 0.06
            assert body["config"]["preset"] == "bouncy_qq"
            assert body["config"]["submode"] == "impedance"

            # State snapshot & status include full impedance telemetry + coulomb calibration status
            snap = client.get("/api/state").json()
            assert snap["cartesian_impedance"]["active"] is True
            assert snap["safety"]["active_mode"] == int(ControlMode.CARTESIAN_IMPEDANCE)
            st_imp = client.get("/api/impedance/status").json()
            assert st_imp["coulomb_calibrated"] is False
            assert len(st_imp["dynamics_coulomb_nm"]) == 6
            for k in ("k_pos_eff", "k_rot_eff", "kd_motor", "tau_imp_nm", "tau_soft_limits_nm", "dq_act_rad_s"):
                assert k in st_imp["telemetry"]

            # Switch live to damped_gravity
            r_upd = client.post("/api/impedance/update", json={"preset": "damped_float", "d_pos_xyz": [22.0, 22.0, 22.0]})
            assert r_upd.status_code == 200
            assert r_upd.json()["config"]["submode"] == "damped_gravity"
            assert r_upd.json()["config"]["d_pos_xyz"] == [22.0, 22.0, 22.0]

            # Recenter equilibrium & switch back to impedance
            r_rec = client.post("/api/impedance/recenter")
            assert r_rec.status_code == 200 and r_rec.json()["active"] is True

            # Stop cleanly returns to HOLD_GRAVITY
            r_stop = client.post("/api/impedance/stop")
            assert r_stop.status_code == 200
            assert r_stop.json()["active"] is False
            assert client.get("/api/state").json()["safety"]["active_mode"] == int(ControlMode.HOLD_GRAVITY)

            # Execute force.cartesian_impedance plugin directly
            pctx = PluginExecutionContext(
                bridge=ctx.bridge,
                belief=ctx.belief,
                profile=ctx.profile,
                vram=ctx.vram,
                execution_mode=ExecutionMode.SIM_RUN,
            )
            p_start = ctx.registry.execute_plugin(
                "force.cartesian_impedance",
                pctx,
                {"action": "start", "preset": "soft_jelly", "move_to_home": False},
            )
            assert p_start.ok and p_start.data["active"] is True
            assert p_start.data["home_move"] is None
            assert p_start.data["config"]["preset"] == "soft_jelly"

            # Safe home exits impedance cleanly
            assert client.post("/api/robot/safe_home").status_code == 200
            assert client.get("/api/impedance/status").json()["active"] is False
    finally:
        ctx.stop()
