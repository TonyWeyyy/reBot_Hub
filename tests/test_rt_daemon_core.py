"""Core unit & closed-loop tests for L0 rebot_rt_daemon algorithms (v15 P0-P4, SafetyShield, Teleop, GMO-OSC, CBF, Tactile)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from rebot_contracts import (
    ControlMode,
    MITv15Config,
    ObstacleField,
    ObstacleSphere,
    RTCommandPacket,
    SafetyShieldConfig,
    TactileFrame,
    get_hub_root,
    load_profile,
)
from rebot_rt_daemon import (
    CBFQPFilter,
    CanFaultMonitor,
    ControlCommand,
    GainScheduler,
    GeneralizedMomentumObserver,
    OperationalSpaceController,
    PinocchioDynamicsModel,
    ReBotRTDaemon,
    SafeTeleopConfig,
    SafeTeleopController,
    SafetyShield,
    SafetySupervisor,
    TactileGraspGuard,
    compute_p1_mit_step,
)
from rebot_rt_daemon.backends import MockArmBackend


def test_p0_can_fault_monitor_ignores_transient_and_trips_sustained() -> None:
    mon = CanFaultMonitor(window_s=0.03, control_hz=200.0)
    assert mon.threshold == 6
    # Single & burst transient drops below threshold never fault
    assert mon.record_failure() is False
    assert mon.record_failure() is False
    mon.record_success()
    assert mon.consecutive == 0
    # 6 consecutive failures (30 ms @ 200 Hz) trips fault
    tripped = [mon.record_failure() for _ in range(6)]
    assert tripped[:-1] == [False] * 5
    assert tripped[-1] is True


def test_p1_mit_step_foh_and_watchdog_decay() -> None:
    # Fresh command: FOH moves smoothly without overshooting target
    q_next, dq_send, wd = compute_p1_mit_step(
        target=0.10,
        command=0.09,
        dq_target=0.5,
        dq_prev_send=0.0,
        max_speed=1.0,
        period=0.005,
        elapsed=0.002,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.010,
        watchdog_s=0.040,
        watchdog_tau_s=0.030,
        lpf_tau_s=0.008,
        mit_vel_mode=True,
    )
    assert not wd
    assert 0.09 <= q_next <= 0.10
    assert dq_send > 0.0

    # Stale command > 40ms activates watchdog decay
    _, dq_stale, wd_stale = compute_p1_mit_step(
        target=0.10,
        command=0.09,
        dq_target=0.5,
        dq_prev_send=0.3,
        max_speed=1.0,
        period=0.005,
        elapsed=0.250,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.010,
        watchdog_s=0.040,
        watchdog_tau_s=0.030,
        lpf_tau_s=0.0,
        mit_vel_mode=True,
    )
    assert wd_stale is True
    assert abs(dq_stale) < 0.01


def test_p3_gravity_cradle_fade_and_gain_scheduler() -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    dyn = PinocchioDynamicsModel(rcfg.assets.urdf, extra_payload_mass_kg=0.095)

    # At elevated pose, gravity ff ramps up and stays within hard ceilings
    q_up = np.array([0.0, 1.1, 1.0, 0.3, 0.0, 0.0])
    tau = np.zeros(6)
    for _ in range(150):
        tau = dyn.compute_p3_gravity_tau(q_up, 0.005, rcfg.mit_v15, shutdown_mode=False)
    assert tau[0] == 0.0
    assert abs(tau[1]) > 0.5
    assert abs(tau[1]) <= 12.0

    # Near zero cradle in shutdown_mode fades smoothly toward 0
    tau_zero = dyn.compute_p3_gravity_tau(np.zeros(6), 0.5, rcfg.mit_v15, shutdown_mode=True)
    assert np.allclose(tau_zero, 0.0, atol=1e-6)

    # Gain scheduler clamps hardware ceilings and interpolates near->far kd
    sched = GainScheduler(np.array([500.0] * 6), np.array([1.0] * 6), rcfg.mit_v15)
    kp_c, kd_near = sched.step(reach_radius_m=0.18, dt_s=1.0)
    _, kd_far = sched.step(reach_radius_m=0.36, dt_s=1.0)
    assert kp_c[0] <= 260.0 and kp_c[3] <= 80.0
    assert kd_far[0] > kd_near[0]


def test_p4_supervisor_latch_and_four_stage_thermal() -> None:
    cfg = MITv15Config()
    sup = SafetySupervisor(cfg, [18, 28, 28, 10, 10, 10])
    q = np.zeros(6)
    tau = np.zeros(6)

    # Thermal 100 C -> linear derate between 1.0 and 0.40
    v_warm = sup.evaluate(q, q, tau, np.full(7, 100.0), 0.005)
    assert 0.65 <= v_warm.thermal_speed_scale <= 0.75
    assert v_warm.thermal_action == "ok"

    assert sup.evaluate(q, q, tau, np.full(7, 112.0), 0.005).thermal_action == "alarm"
    assert sup.evaluate(q, q, tau, np.full(7, 126.0), 0.005).thermal_action == "return_zero"
    assert sup.evaluate(q, q, tau, np.full(7, 141.0), 0.005).thermal_action == "disconnect"

    # Tracking error > 12 deg sustained >= 80 ms latches fault
    q_err = np.array([np.deg2rad(15.0), 0, 0, 0, 0, 0])
    verdict = None
    for _ in range(20):
        verdict = sup.evaluate(q_err, q, tau, np.full(7, 40.0), 0.005)
    assert verdict is not None and verdict.latched is True
    assert "track_err" in verdict.reason
    sup.clear_fault()
    assert sup.latched is False


def test_layer4_safety_shield_walls_exempt_cylinder_and_active_set() -> None:
    cfg = SafetyShieldConfig(workspace_max_m=[0.46, 0.38, 0.65], workspace_max_radius_m=0.42)
    q_min = np.array([-2.8, 0.0, 0.0, -1.57, -1.57, -3.14])
    q_max = np.array([2.8, 3.14, 3.14, 1.57, 1.57, 3.14])
    shield = SafetyShield(cfg, q_min, q_max)
    J = np.eye(6)

    # Radial soft wall at r=0.42 blocks outward X velocity while preserving Z
    cmd = ControlCommand(
        v_tcp_world=np.array([0.3, 0.0, 0.1]),
        w_tcp_world=np.zeros(3),
        dq_des=np.array([0.3, 0.0, 0.1, 0.0, 0.0, 0.0]),
        tcp_pos_cmd=np.array([0.425, 0.0, 0.25]),
        jacobian_cmd=J,
    )
    res = shield.filter(cmd, np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.01)
    assert res.soft_wall_active is True
    assert res.dq_cmd_safe[0] <= 1e-6

    # Desktop clearance blocks downward Z at z=0.015 outside exempt cylinder, allows inside exempt cylinder
    cmd_desk = ControlCommand(
        v_tcp_world=np.array([0.0, 0.0, -0.1]),
        w_tcp_world=np.zeros(3),
        dq_des=np.array([0.0, 0.0, -0.1, 0.0, 0.0, 0.0]),
        tcp_pos_cmd=np.array([0.25, 0.0, 0.015]),
        jacobian_cmd=J,
    )
    res_block = shield.filter(cmd_desk, np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.01)
    assert res_block.dq_cmd_safe[2] >= -1e-6

    cmd_exempt = ControlCommand(
        v_tcp_world=np.array([0.0, 0.0, -0.1]),
        w_tcp_world=np.zeros(3),
        dq_des=np.array([0.0, 0.0, -0.1, 0.0, 0.0, 0.0]),
        tcp_pos_cmd=np.array([0.25, 0.0, 0.015]),
        jacobian_cmd=J,
        exempt_grasp_center_m=(0.25, 0.0, 0.01),
    )
    res_ok = shield.filter(cmd_exempt, np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.01)
    assert res_ok.dq_cmd_safe[2] < -0.05

    # Hard wall breach (> 5cm past 0.42m) triggers return home
    cmd_breach = ControlCommand(
        v_tcp_world=np.zeros(3),
        w_tcp_world=np.zeros(3),
        dq_des=np.zeros(6),
        tcp_pos_cmd=np.array([0.50, 0.0, 0.25]),
        jacobian_cmd=J,
    )
    res_b = shield.filter(cmd_breach, np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.01)
    assert res_b.trigger_return_home is True


def test_v15_teleop_guard_alignment_relative_and_estop_interlock() -> None:
    q_min = np.full(6, -2.5)
    q_max = np.full(6, 2.5)
    ctrl = SafeTeleopController(SafeTeleopConfig(align_tol_deg=8.0), q_min, q_max)
    q_act = np.zeros(6)
    tcp = np.array([0.25, 0.0, 0.25])

    # Misaligned by 20 deg -> ALIGN_REQUIRED
    res_bad = ctrl.step(
        q_des_raw=np.array([np.deg2rad(20.0), 0, 0, 0, 0, 0]),
        armed_req=True,
        q_cmd=q_act,
        q_act=q_act,
        tcp_pos=tcp,
        dt_s=0.01,
        cmd_age_s=0.01,
    )
    assert not res_bad.armed and res_bad.reason == "ALIGN_REQUIRED"

    # Aligned within 3 deg -> armed OK
    res_ok = ctrl.step(
        q_des_raw=np.array([np.deg2rad(3.0), 0, 0, 0, 0, 0]),
        armed_req=True,
        q_cmd=q_act,
        q_act=q_act,
        tcp_pos=tcp,
        dt_s=0.01,
        cmd_age_s=0.01,
    )
    assert res_ok.armed and res_ok.reason == "OK"

    # Local E-Stop disarm blocks re-arming until remote sends armed_req=False
    ctrl.trigger_local_disarm()
    res_lock = ctrl.step(
        q_des_raw=np.zeros(6), armed_req=True, q_cmd=q_act, q_act=q_act, tcp_pos=tcp, dt_s=0.01, cmd_age_s=0.01
    )
    assert not res_lock.armed and res_lock.reason == "LOCAL_DISARM_INTERLOCK"
    ctrl.step(q_des_raw=np.zeros(6), armed_req=False, q_cmd=q_act, q_act=q_act, tcp_pos=tcp, dt_s=0.01, cmd_age_s=0.01)
    res_rearm = ctrl.step(
        q_des_raw=np.zeros(6), armed_req=True, q_cmd=q_act, q_act=q_act, tcp_pos=tcp, dt_s=0.01, cmd_age_s=0.01
    )
    assert res_rearm.armed


def test_gmo_osc_cbf_and_tactile_guard() -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    dyn = PinocchioDynamicsModel(rcfg.assets.urdf)

    # GMO detects external torque disturbance
    gmo = GeneralizedMomentumObserver(collision_threshold_nm=1.5)
    q = np.array(rcfg.home_joints_rad)
    M, c_dq, g = dyn.mass_matrix_and_coriolis(q, np.zeros(6))
    gmo.update(M, c_dq, g, np.zeros(6), g, 0.002)
    collided = False
    for _ in range(80):
        _, collided = gmo.update(M, c_dq, g, np.zeros(6), g + np.array([0, 4.0, 0, 0, 0, 0]), 0.002)
    assert collided is True

    # OSC computes finite bounded torque
    osc = OperationalSpaceController(dyn, [18, 28, 28, 10, 10, 10])
    tcp, _, J = dyn.fk_and_jacobian(q)
    tau_osc = osc.compute_torque(q, np.zeros(6), tcp + np.array([0.02, 0.0, 0.0]))
    assert np.all(np.isfinite(tau_osc))
    assert np.all(np.abs(tau_osc) <= np.array([18, 28, 28, 10, 10, 10]) + 1e-6)

    # CBF-QP blocks motion straight into obstacle sphere
    cbf = CBFQPFilter(alpha_gain=2.0, safety_margin_m=0.03, tcp_radius_m=0.045)
    obs = ObstacleField(spheres=[ObstacleSphere(center_m=(0.35, 0.0, 0.25), radius_m=0.05)])
    res_cbf = cbf.filter_velocity(
        dq_nom=np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tcp_pos=np.array([0.225, 0.0, 0.25]),
        jacobian_6x6=np.eye(6),
        obstacles=obs,
    )
    assert res_cbf.active is True
    assert res_cbf.dq_safe[0] <= 0.01

    # Tactile guard: anti-crush opens gripper; slip escalates tier
    tg = TactileGraspGuard(initial_tier="L2_fragile")
    d_crush = tg.step(TactileFrame(total_force_adc=200.0, peak_cell_adc=180.0), current_gripper_deg=100.0)
    assert d_crush.crush_clamped is True and d_crush.gripper_deg_cmd > 100.0

    d_slip = tg.step(
        TactileFrame(total_force_adc=250.0, peak_cell_adc=80.0, slip_detected=True),
        current_gripper_deg=100.0,
        holding_in_air=True,
    )
    assert d_slip.slip_escalated is True and d_slip.active_tier == "L3_soft"


def test_b601_rs_profile_no_false_singularity_throttling() -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    assert rcfg.safety_shield.manipulability_threshold <= 0.005

    dyn = PinocchioDynamicsModel(
        rcfg.assets.urdf,
        tcp_frame="link6",
        joint_offset_rad=rcfg.joint_offset_rad,
    )
    shield = SafetyShield(rcfg.safety_shield, dyn.q_min, dyn.q_max)

    for q in (
        np.array(rcfg.home_joints_rad, dtype=np.float64),
        np.array([0.0, 0.7, 0.7, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    ):
        pos, _, J = dyn.fk_and_jacobian(q)
        dq_des = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        tw = J @ dq_des
        cmd = ControlCommand(
            v_tcp_world=tw[:3],
            w_tcp_world=tw[3:],
            dq_des=dq_des,
            tcp_pos_cmd=pos,
            jacobian_cmd=J,
        )
        res = shield.filter(cmd, q, 0.01, max_joint_speed_cap=2.5)
        assert res.singularity_active is False
        assert np.allclose(res.dq_cmd_safe, dq_des, atol=1e-4)


def test_visual_servo_200hz_p1_foh_smoothness_and_hard_envelope(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    backend = MockArmBackend(q_init=q_home.tolist(), dt_s=0.005)
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=backend,
        socket_path=tmp_path / "rt_vs.sock",
        shm_prefix="rt_vs_test",
        enable_keyboard_evdev=False,
    )
    daemon.start()
    try:
        daemon.enable_motors()
        lease = daemon.acquire_lease("v14_test", ControlMode.VISUAL_SERVO)
        assert daemon.shm_cmd is not None and daemon.shm_state is not None

        # Stream a smooth 100 Hz ramp at 1.4 rad/s on J1 (previously crippled at <= 1.0 & chopped at 50 Hz)
        q_target = q_home.copy()
        dq_target = np.array([1.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q_hist: list[float] = []
        dq_send_hist: list[float] = []
        hb = 0
        for step_idx in range(36):
            if step_idx % 2 == 0:
                q_target = q_target + dq_target * 0.010
                hb += 1
                daemon.shm_cmd.write(
                    RTCommandPacket(
                        robot_id=daemon.robot_id,
                        lease_id=lease.lease_id,
                        mode=ControlMode.VISUAL_SERVO,
                        q_des_rad=q_target.tolist(),
                        dq_des_rad_s=dq_target.tolist(),
                        max_speed_rad_s=2.5,
                        armed=True,
                        heartbeat_seq=hb,
                    )
                )
            daemon._control_step(0.005)
            q_hist.append(float(daemon._q_cmd[0]))
            dq_send_hist.append(float(daemon._dq_prev_send[0]))
            time.sleep(0.005)

        diffs = np.diff(np.asarray(q_hist))
        assert np.all(diffs >= -1e-7), f"Expected monotonic J1 progress without sawtooth reversals: {diffs}"
        # Total advance over 0.18s at 1.4 rad/s should clearly exceed old 0.55..1.0 rad/s caps
        assert (q_hist[-1] - q_hist[0]) > 0.20
        # P1 velocity feedforward stays active cleanly (no 50 Hz zero chopping)
        assert min(dq_send_hist[6:]) > 0.50

        # Hardware safety envelope: even if L2 sends 5.0 rad/s on J2/J3, L0 strictly clamps <= 2.0 rad/s
        hb += 1
        daemon.shm_cmd.write(
            RTCommandPacket(
                robot_id=daemon.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.VISUAL_SERVO,
                q_des_rad=(daemon._q_cmd + np.array([0.0, 0.05, 0.05, 0.0, 0.0, 0.0])).tolist(),
                dq_des_rad_s=[0.0, 5.0, 5.0, 0.0, 0.0, 0.0],
                max_speed_rad_s=5.0,
                armed=True,
                heartbeat_seq=hb,
            )
        )
        for _ in range(10):
            daemon._control_step(0.005)
            assert abs(float(daemon._dq_prev_send[1])) <= 2.0 + 1e-6
            assert abs(float(daemon._dq_prev_send[2])) <= 2.0 + 1e-6
            time.sleep(0.005)
    finally:
        daemon.stop()


def test_safe_homing_zeros_all_7_axes_including_gripper_and_estop_freezes_j7(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    backend = MockArmBackend(q_init=q_home.tolist(), dt_s=0.005)
    backend.gripper_deg = 285.2
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=backend,
        socket_path=tmp_path / "rt_home7.sock",
        shm_prefix="rt_home7_test",
        enable_keyboard_evdev=False,
    )
    daemon.start()
    try:
        daemon.enable_motors()
        # Triggering E-Stop freezes J7 at current angle rather than jumping or drifting
        daemon._gripper_cmd_deg = 10.0
        backend.gripper_deg = 142.5
        daemon.trigger_estop(source="test_estop")
        assert abs(daemon._gripper_cmd_deg - 142.5) < 1e-3

        # Clear E-Stop, open J7 fully to 285.2 deg, then request safe home -> BOTH J1..J6 AND J7 must reach ~0
        daemon.clear_estop()
        backend.gripper_deg = 285.2
        daemon.request_safe_home(disable_on_done=True)

        deadline = time.monotonic() + 5.5
        while time.monotonic() < deadline and daemon.get_safety_status().motors_enabled:
            time.sleep(0.05)

        assert daemon.get_safety_status().motors_enabled is False
        assert float(np.max(np.abs(backend.q))) < 0.08
        assert abs(float(backend.gripper_deg)) < 5.0
    finally:
        daemon.stop()


def test_rt_daemon_l0_tcp_pivot_mode_and_perf_log(tmp_path: Path) -> None:
    from rebot_contracts import ControlMode, init_hub_logging, shutdown_hub_logging

    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    session_dir = init_hub_logging(log_root=tmp_path / "hub_log", component="rt_pivot_test", backend="mock", profile="b601_rs")
    backend = MockArmBackend(q_init=q_home.tolist(), dt_s=0.005)
    backend.gripper_deg = rcfg.end_effector.closed_deg
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=backend,
        socket_path=tmp_path / "rt_pivot_mode.sock",
        shm_prefix="rt_pivot_mode_test",
        enable_keyboard_evdev=False,
    )
    daemon.start()
    try:
        daemon.enable_motors()
        daemon.set_tcp_pivot_config({"preset": "standard", "pattern": "spiral_cone", "max_speed_deg_s": 30.0})
        lease = daemon.acquire_lease("rt_pivot_test", ControlMode.TCP_PIVOT)
        assert lease.mode == ControlMode.TCP_PIVOT
        time.sleep(0.35)

        st = daemon.get_tcp_pivot_status()
        assert st["active"] is True
        assert st["active_mode"] == int(ControlMode.TCP_PIVOT)
        assert st["telemetry"]["state"] == "RUNNING"
        assert st["telemetry"]["cmd_pos_err_norm_mm"] < 1.0
        assert st["telemetry"]["gripper_deg"] <= 1.0

        # Live RPC dispatch checks
        assert daemon._handle_rpc({"op": "toggle_tcp_pivot_pause", "running": False})["telemetry"]["state"] == "PAUSED"
        assert daemon._handle_rpc({"op": "toggle_tcp_pivot_pause", "running": True})["telemetry"]["state"] == "RUNNING"
        assert daemon._handle_rpc({"op": "recenter_tcp_pivot"})["active"] is True
        assert daemon._handle_rpc({"op": "get_tcp_pivot_status"})["active"] is True

        # Smooth stop & return to anchor -> settles into HOLD_GRAVITY
        daemon._handle_rpc({"op": "stop_tcp_pivot", "return_to_anchor": True})
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and daemon.get_tcp_pivot_status()["active"]:
            time.sleep(0.05)
        assert daemon.get_tcp_pivot_status()["active"] is False
        assert daemon.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
        traces = list(session_dir.glob("tcp_pivot_trace_*.csv"))
        assert len(traces) >= 1 and traces[0].stat().st_size > 100
    finally:
        daemon.stop()
        shutdown_hub_logging()


def test_mujoco_l0_tcp_pivot_full_physics_accuracy(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("mujoco")
    from rebot_contracts import ControlMode, resolve_asset_path
    from rebot_rt_daemon.backends import MuJoCoArmBackend

    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rcfg = prof.primary_robot()
    q_home = np.array(rcfg.home_joints_rad, dtype=np.float64)
    backend = MuJoCoArmBackend(
        resolve_asset_path(rcfg.assets.mjcf),
        q_init=q_home.tolist(),
        closed_deg=rcfg.end_effector.closed_deg,
        open_deg=rcfg.end_effector.open_deg,
    )
    daemon = ReBotRTDaemon(
        prof,
        backend_instance=backend,
        socket_path=tmp_path / "rt_mj_pivot.sock",
        shm_prefix="rt_mj_pivot_test",
        enable_keyboard_evdev=False,
    )
    daemon.start()
    try:
        daemon.enable_motors()
        time.sleep(0.7)  # Allow 0.5s gravity ramp-in to settle at HOME
        daemon.set_tcp_pivot_config(
            {
                "preset": "standard",
                "pattern": "multi_pose_medley",
                "max_speed_deg_s": 35.0,
                "record_csv_trace": False,
            }
        )
        daemon.acquire_lease("rt_mj_pivot_test", ControlMode.TCP_PIVOT)
        time.sleep(2.5)
        st = daemon.get_tcp_pivot_status()["telemetry"]
        assert st["cmd_err_max_mm"] < 0.5
        assert st["actual_err_p95_mm"] < 3.5
        assert st["track_err_max_deg"] < 2.0
        assert st["gripper_deg"] <= 1.0
    finally:
        daemon.stop()
